"""Scoped subcommand CLI for training, sweeps, and wavefront evaluation."""

from __future__ import annotations

import argparse
from typing import Sequence

from tqdm.auto import tqdm

from ultimate_project.evaluation.runners import EVAL_MODES, run_evaluation
from ultimate_project.models import MODEL_CHOICES, build_model
from ultimate_project.optics.pupil import load_or_generate_pupil
from ultimate_project.training.checkpoints import load_checkpoint
from ultimate_project.training.distributed import resolve_device
from ultimate_project.training.lr_search import run_lr_range_test, run_sobol_sweep
from ultimate_project.training.trainer import run_training

DL_MODEL_CHOICES = ("vit", "unet")
NSUBAP_CHOICES = (8, 16, 20, 32)
PRECISION_CHOICES = ("fp32", "fp16", "bf16")


def _add_dl_arch_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("model architecture overrides")
    group.add_argument("--embed-dim", type=int, default=144, help="ViT embedding dimension (default: 144).")
    group.add_argument("--encoder-depth", type=int, default=12, help="ViT encoder depth (default: 12).")
    group.add_argument("--decoder-depth", type=int, default=3, help="ViT decoder depth (default: 3).")
    group.add_argument("--num-heads", type=int, default=6, help="ViT attention heads (default: 6).")
    group.add_argument("--num-registers", type=int, default=4, help="ViT register tokens (default: 4).")
    group.add_argument("--base-ch", type=int, default=18, help="U-Net base channel count (default: 18).")


def _add_runtime_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("runtime")
    group.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, cpu, mps, or cuda[:idx] (default: auto).",
    )
    group.add_argument(
        "--precision",
        type=str,
        default="bf16",
        choices=PRECISION_CHOICES,
        help="Numerical precision (default: bf16).",
    )
    group.add_argument("--no-tqdm", action="store_true", help="Disable tqdm progress bars.")


def _add_train_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=DL_MODEL_CHOICES,
        help="Deep-learning wavefront reconstructor architecture.",
    )
    parser.add_argument("--shards", type=str, required=True, help="WebDataset training shards path or brace pattern.")
    parser.add_argument(
        "--stats-path",
        "--path-to-wds-stats",
        dest="path_to_wds_stats",
        type=str,
        required=True,
        help="Path to wds_stats.txt containing training Mean and Std.",
    )
    parser.add_argument(
        "--n-subaps",
        "--nsubaps",
        dest="n_subaps",
        type=int,
        choices=NSUBAP_CHOICES,
        required=True,
        help="Number of SHWFS subapertures per axis.",
    )
    parser.add_argument(
        "--pupil-path",
        type=str,
        default=None,
        help="Optional .npy pupil mask path; defaults to analytic Subaru AO188+IRCS pupil.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size (default: 32).")
    parser.add_argument("--val-batch-size", type=int, default=4, help="Validation batch size (default: 4).")
    parser.add_argument("--val-batches", type=int, default=20, help="Validation batches per check (default: 20).")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers (default: 4).")
    parser.add_argument("--shuffle", type=int, default=10000, help="WebDataset sample shuffle buffer (default: 10000).")
    parser.add_argument("--shardshuffle", type=int, default=64, help="WebDataset shard shuffle buffer (default: 64).")
    parser.add_argument("--clip-grad", type=float, default=0.0, help="Gradient norm clip threshold (default: 0.0).")
    parser.add_argument("--adamw-beta2", type=float, default=0.999, help="AdamW beta2 (default: 0.999).")
    parser.add_argument("--adamw-eps", type=float, default=1e-8, help="AdamW epsilon (default: 1e-8).")
    parser.add_argument("--outdir", type=str, default="checkpoints", help="Output directory (default: checkpoints).")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed (default: 1337).")
    parser.add_argument(
        "--tqdm-mininterval",
        type=float,
        default=5.0,
        help="Minimum seconds between tqdm refreshes (default: 5.0).",
    )
    _add_runtime_args(parser)
    _add_dl_arch_args(parser)


def _configure_train_parser(parser: argparse.ArgumentParser) -> None:
    _add_train_common_args(parser)
    parser.add_argument("--val-shards", type=str, default=None, help="Optional validation shards.")
    parser.add_argument("--steps-per-epoch", type=int, default=2000, help="Micro-steps per epoch (default: 2000).")
    parser.add_argument("--epochs", type=int, default=50, help="Total training epochs (default: 50).")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate (default: 3e-4).")
    parser.add_argument("--beta1", type=float, default=0.9, help="Optimizer beta1 / Muon momentum (default: 0.9).")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay (default: 1e-4).")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps (default: 1).")
    parser.add_argument("--warmup-steps", type=int, default=0, help="Linear warmup update steps (default: 0).")
    parser.add_argument("--warmup-init-lr", type=float, default=1e-6, help="Initial warmup LR (default: 1e-6).")
    parser.add_argument("--cooldown-steps", type=int, default=0, help="Linear cooldown update steps (default: 0).")
    parser.add_argument("--save-every", type=int, default=1, help="Checkpoint interval in epochs (default: 1).")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from.")
    parser.add_argument("--auto-resume", action="store_true", help="Resume from latest epoch-*.pt in --outdir.")
    parser.add_argument(
        "--no-resume-opt",
        action="store_true",
        help="Load model weights only without optimizer/scheduler/scaler/step counters.",
    )
    parser.add_argument("--resume-strict", action="store_true", help="Require strict=True on checkpoint load.")
    parser.add_argument("--tb-logdir", type=str, default=None, help="Optional TensorBoard log directory.")
    parser.add_argument("--savefigpath", type=str, default=None, help="Optional directory for training figure PNGs.")


def _configure_eval_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--eval-mode",
        type=str,
        required=True,
        choices=EVAL_MODES,
        help="Evaluation benchmark mode.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=MODEL_CHOICES,
        help="Wavefront reconstructor model to evaluate.",
    )
    parser.add_argument(
        "--test-shards",
        "--shards",
        dest="test_shards",
        type=str,
        required=True,
        help="WebDataset test shards path or brace pattern.",
    )
    parser.add_argument(
        "--output-dir",
        "--test-output-dir",
        dest="output_dir",
        type=str,
        default="test_results",
        help="Directory to write evaluation .npy outputs (default: test_results).",
    )
    parser.add_argument(
        "--n-subaps",
        "--nsubaps",
        dest="n_subaps",
        type=int,
        choices=NSUBAP_CHOICES,
        required=True,
        help="Number of SHWFS subapertures per axis.",
    )
    parser.add_argument(
        "--stats-path",
        "--path-to-wds-stats",
        dest="stats_path",
        type=str,
        default=None,
        help="Path to wds_stats.txt (required for vit and unet).",
    )
    parser.add_argument(
        "--weights-path",
        "--testing-weights-path",
        dest="weights_path",
        type=str,
        default=None,
        help="Checkpoint path for vit or unet evaluation.",
    )
    parser.add_argument(
        "--pupil-path",
        type=str,
        default=None,
        help="Optional .npy pupil mask path; defaults to analytic Subaru AO188+IRCS pupil.",
    )
    parser.add_argument("--calib-shards", type=str, default=None, help="Calibration shards for MAP interaction matrix.")
    parser.add_argument("--calib-batch-size", type=int, default=32, help="MAP calibration batch size (default: 32).")
    parser.add_argument("--map-cache", type=str, default=None, help="Optional .pt cache path for MAP calibration.")
    parser.add_argument(
        "--signal-map-cache",
        type=str,
        default=None,
        help="Optional .pt cache path for signal=True CRLB reference MAP calibration in noisetest.",
    )
    parser.add_argument("--kl-cache", type=str, default=None, help="Optional .pt cache path for KL modal basis.")
    parser.add_argument("--kl-num-modes", type=int, default=None, help="Number of KL modes for klvariance (default: 2500).")
    parser.add_argument("--map-num-modes", type=int, default=1000, help="Number of KL modes for MAP control (default: 1000).")
    parser.add_argument("--max-calib-samples", type=int, default=20000, help="Max MAP calibration samples (default: 20000).")
    parser.add_argument("--sigma-ron", type=float, default=1.6, help="Readout noise std in e-/pix (default: 1.6).")
    parser.add_argument("--threshold-sigma", type=float, default=3.0, help="TCoG threshold sigma factor (default: 3.0).")
    parser.add_argument("--threshold-fraction", type=float, default=0.05, help="TCoG peak fraction threshold (default: 0.05).")
    parser.add_argument("--save-gt", action="store_true", help="Also project and save kl_gt.npy in klvariance mode.")
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size (default: 32).")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers (default: 2).")
    _add_runtime_args(parser)
    _add_dl_arch_args(parser)


def _configure_lr_range_parser(parser: argparse.ArgumentParser) -> None:
    _add_train_common_args(parser)
    parser.add_argument("--val-shards", type=str, default=None, help="Optional validation shards.")
    parser.add_argument("--val-every", type=int, default=50, help="Validate every N steps (default: 50).")
    parser.add_argument("--lr-min", type=float, default=1e-6, help="Minimum sweep LR (default: 1e-6).")
    parser.add_argument("--lr-max", type=float, default=3e-2, help="Maximum sweep LR (default: 3e-2).")
    parser.add_argument("--lr-test-steps", type=int, default=800, help="Number of LR-range steps (default: 800).")
    parser.add_argument("--lr-beta", type=float, default=0.98, help="EMA smoothing factor (default: 0.98).")
    parser.add_argument("--diverge-factor", type=float, default=4.0, help="Early-stop divergence factor (default: 4.0).")
    parser.add_argument("--lr-log-csv", type=str, default="lr_range_test.csv", help="CSV filename under outdir.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay (default: 1e-4).")
    parser.add_argument("--beta1", type=float, default=0.9, help="Optimizer beta1 / Muon momentum (default: 0.9).")


def _configure_sobol_sweep_parser(parser: argparse.ArgumentParser) -> None:
    _add_train_common_args(parser)
    parser.add_argument("--val-shards", type=str, required=True, help="Validation shards for ranking trials.")
    parser.add_argument("--qr-draws", type=int, default=25, help="Number of scrambled Sobol trials (default: 25).")
    parser.add_argument("--sweep-steps", type=int, default=800, help="Training steps per trial (default: 800).")
    parser.add_argument("--qr-lr-min", type=float, default=None, help="Optional manual minimum LR bound.")
    parser.add_argument("--qr-lr-max", type=float, default=None, help="Optional manual maximum LR bound.")
    parser.add_argument(
        "--lr-log-csv",
        type=str,
        default="lr_range_test.csv",
        help="LR-range CSV filename under outdir used when --qr-lr-min/--qr-lr-max are omitted.",
    )
    parser.add_argument("--qr-beta1-min", type=float, default=0.85, help="Lower beta1 bound (default: 0.85).")
    parser.add_argument("--qr-beta1-max", type=float, default=0.99, help="Upper beta1 bound (default: 0.99).")
    parser.add_argument("--qr-weight-decay-min", type=float, default=1e-6, help="Lower weight decay bound (default: 1e-6).")
    parser.add_argument("--qr-weight-decay-max", type=float, default=1e-1, help="Upper weight decay bound (default: 1e-1).")
    parser.add_argument("--qr-warmup-steps", type=int, default=0, help="Trial warmup steps (default: 0).")
    parser.add_argument("--qr-warmup-init-lr", type=float, default=1e-6, help="Trial warmup start LR (default: 1e-6).")
    parser.add_argument(
        "--qr-log-csv",
        type=str,
        default="adamw_quasi_random_search.csv",
        help="Summary CSV filename under outdir.",
    )
    parser.add_argument(
        "--qr-trace-dir",
        type=str,
        default="adamw_quasi_random_search_traces",
        help="Per-trial trace CSV directory under outdir.",
    )
    parser.add_argument("--diverge-factor", type=float, default=4.0, help="Early-stop divergence factor (default: 4.0).")
    parser.add_argument("--trial-seed", type=int, default=None, help="Optional per-trial seed override.")


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level subcommand CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="ultimate-project",
        description="Single-frame Shack-Hartmann wavefront sensor reconstruction and evaluation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    _configure_train_parser(
        subparsers.add_parser("train", help="Train a ViT or U-Net wavefront reconstructor.")
    )
    _configure_eval_parser(
        subparsers.add_parser("eval", help="Evaluate ViT, U-Net, or MAP linear reconstructors.")
    )
    _configure_lr_range_parser(
        subparsers.add_parser("lr-range", help="Run exponential learning-rate range finder.")
    )
    _configure_sobol_sweep_parser(
        subparsers.add_parser("sobol-sweep", help="Run 3D scrambled Sobol hyperparameter sweep.")
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments and enforce model-specific validation rules."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "eval" and args.model in DL_MODEL_CHOICES and not args.stats_path:
        parser.error("--stats-path / --path-to-wds-stats is required when --model is 'vit' or 'unet'.")

    return args


def _has_custom_arch_overrides(args: argparse.Namespace) -> bool:
    if args.model == "vit":
        return (
            args.embed_dim != 144
            or args.encoder_depth != 12
            or args.decoder_depth != 3
            or args.num_heads != 6
            or args.num_registers != 4
        )
    if args.model == "unet":
        return args.base_ch != 18
    return False


def _run_eval_cli(args: argparse.Namespace) -> dict:
    model = None
    pupil = None
    if _has_custom_arch_overrides(args):
        dev = resolve_device(args.device)
        pupil = load_or_generate_pupil(pupil_path=args.pupil_path, device=dev)
        model = build_model(
            args.model,
            n_subaps=args.n_subaps,
            pupil=pupil,
            embed_dim=args.embed_dim,
            encoder_depth=args.encoder_depth,
            decoder_depth=args.decoder_depth,
            num_heads=args.num_heads,
            num_registers=args.num_registers,
            base_ch=args.base_ch,
            device=dev,
        )
        if args.weights_path is not None:
            load_checkpoint(
                args.weights_path,
                model=model,
                device=dev,
                load_optimizer=False,
                load_scheduler=False,
                load_scaler=False,
                strict=True,
            )

    pbar = None if args.no_tqdm else tqdm(desc=f"eval {args.eval_mode} ({args.model})", dynamic_ncols=True)
    try:
        return run_evaluation(
            eval_mode=args.eval_mode,
            model_type=args.model,
            test_shards=args.test_shards,
            output_dir=args.output_dir,
            stats_path=args.stats_path,
            weights_path=args.weights_path,
            pupil_path=args.pupil_path,
            pupil=pupil,
            n_subaps=args.n_subaps,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            precision=args.precision,
            kl_cache=args.kl_cache,
            kl_num_modes=args.kl_num_modes,
            calib_shards=args.calib_shards,
            calib_batch_size=args.calib_batch_size,
            map_cache=args.map_cache,
            signal_map_cache=args.signal_map_cache,
            map_num_modes=args.map_num_modes,
            max_calib_samples=args.max_calib_samples,
            sigma_ron=args.sigma_ron,
            threshold_sigma=args.threshold_sigma,
            threshold_fraction=args.threshold_fraction,
            save_gt=args.save_gt,
            pbar=pbar,
            model=model,
        )
    finally:
        if pbar is not None:
            pbar.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code ``0`` on success."""
    args = parse_args(argv)

    if args.command == "train":
        run_training(args)
        return 0
    if args.command == "eval":
        _run_eval_cli(args)
        return 0
    if args.command == "lr-range":
        run_lr_range_test(args)
        return 0
    if args.command == "sobol-sweep":
        run_sobol_sweep(args)
        return 0

    raise ValueError(f"Unknown CLI command: {args.command!r}")


__all__ = [
    "DL_MODEL_CHOICES",
    "NSUBAP_CHOICES",
    "PRECISION_CHOICES",
    "build_parser",
    "parse_args",
    "main",
]
