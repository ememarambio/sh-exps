"""Scoped subcommand CLI for training, sweeps, wavefront evaluation, and closed-loop PSFR."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Sequence

import torch
from tqdm.auto import tqdm

from ultimate_project.models.psfr import ExposureConfig
from ultimate_project.optics import SUBARU_DIAMETER_M
from ultimate_project.training.psfr_losses import PSF_SHAPE_LOSS_CHOICES
from ultimate_project.training.schedules import PSFR_SCHEDULE_CHOICES, validate_psfr_schedule

MODEL_CHOICES = ("vit", "unet")
EVAL_MODES = ("rmse", "klvariance")
COMMAND_MODE_CHOICES = ("real", "zero")
PSF_HEAD_CHOICES = ("pixel_softmax", "veran_otf", "unified_otf")
PSFR_OBJECTIVE_CHOICES = ("supervised", "pretrain")
COMPARE_EVAL_X_AXIS_CHOICES = ("ho_openloop", "residual_phase")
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


class _TrackExplicitAction(argparse.Action):
    """Store an option value while marking ``_<dest>_explicit = True`` when supplied on the CLI."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_{self.dest}_explicit", True)


def _add_train_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=MODEL_CHOICES,
        help="Neural wavefront reconstructor architecture.",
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
        help="Evaluation benchmark mode (rmse or klvariance).",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=MODEL_CHOICES,
        help="Neural wavefront reconstructor model to evaluate.",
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
        required=True,
        help="Path to wds_stats.txt containing training Mean and Std.",
    )
    parser.add_argument(
        "--weights-path",
        "--testing-weights-path",
        dest="weights_path",
        type=str,
        required=True,
        help="Checkpoint path (.pt) for vit or unet evaluation.",
    )
    parser.add_argument(
        "--pupil-path",
        type=str,
        default=None,
        help="Optional .npy pupil mask path; defaults to analytic Subaru AO188+IRCS pupil.",
    )
    parser.add_argument("--kl-cache", type=str, default=None, help="Optional .pt cache path for KL modal basis.")
    parser.add_argument("--kl-num-modes", type=int, default=None, help="Number of KL modes for klvariance (default: 2500).")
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


def _optional_nonempty_path(raw: str) -> Path:
    if not raw or not raw.strip():
        raise argparse.ArgumentTypeError("path must be non-empty")
    return Path(raw)


def _configure_psfr_parser(parser: argparse.ArgumentParser) -> None:
    psfr_sub = parser.add_subparsers(dest="psfr_command", required=True)

    psfr_index = psfr_sub.add_parser(
        "index",
        help="Scan sharded SPECULA .tar observation trees without untarring and emit 80/10/10 splits + offsets.",
    )
    psfr_index.add_argument(
        "observations_root",
        type=Path,
        help="Root directory containing completed SPECULA observation trees (DATASET_COMPLETE).",
    )
    psfr_index.add_argument(
        "--output-dir",
        type=Path,
        default=Path("specula_index"),
        help="Directory to write train.csv, val.csv, test.csv, and obs_stats_and_offsets.npz (default: specula_index).",
    )
    psfr_index.add_argument(
        "--seed",
        type=int,
        default=20261206,
        help="Deterministic seed for stratified 80/10/10 observation splitting (default: 20261206).",
    )
    psfr_index.add_argument(
        "--cadence-s",
        type=float,
        default=0.002,
        help="Expected detector/command frame cadence in seconds (default: 0.002).",
    )
    psfr_index.add_argument(
        "--command-delay-steps",
        type=int,
        default=1,
        help="Expected applied DM command lag relative to SHWFS timestamps in steps (default: 1).",
    )
    psfr_index.add_argument(
        "--modes",
        type=int,
        default=None,
        help="Optional expected DM mode count override (inferred from dataset when omitted).",
    )
    psfr_index.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Parallel worker processes across observation directories (default: 1).",
    )

    pretrain = psfr_sub.add_parser(
        "pretrain",
        help="Pretrain the shared closed-loop telemetry encoder on SPECULA exposures.",
    )
    pretrain.add_argument(
        "manifest",
        nargs="?",
        type=Path,
        default=None,
        help="CSV manifest listing SPECULA exposure directories (required unless --eval-only is set).",
    )
    pretrain.add_argument(
        "--val-manifest",
        type=Path,
        default=None,
        help="Optional held-out CSV manifest (required with --eval-only; must not share exposure directories or meta.json run_id with manifest).",
    )
    pretrain.add_argument(
        "--probe-exposure",
        type=Path,
        default=None,
        help="Optional SPECULA exposure directory for WSD .probes/ snapshots (defaults to first --val-manifest row).",
    )
    pretrain.add_argument(
        "--no-probes",
        action="store_true",
        help="Disable automatic <stem>.probes/step_XXXXXX.npz snapshot capture.",
    )
    pretrain.add_argument(
        "--tb-logdir",
        type=_optional_nonempty_path,
        default=None,
        help="Optional TensorBoard event directory (rank 0 only; lazy-imports tensorboard).",
    )
    pretrain.add_argument("--checkpoint", required=True, type=Path, help="Checkpoint path to write or resume.")
    pretrain.add_argument(
        "--encoder-attention",
        choices=("interleaved", "omega"),
        default="interleaved",
        help="Cross-frame attention schedule (default: interleaved).",
    )
    pretrain.add_argument("--max-wind-mps", type=float, help="Fallback for rows without max_wind_mps.")
    pretrain.add_argument(
        "--subaperture-pitch-m",
        type=float,
        default=None,
        help="Projected subaperture pitch in metres (required unless --eval-only is set).",
    )
    pretrain.add_argument("--cadence-s", type=float, default=0.002, help="Frame cadence in seconds (default: 0.002).")
    pretrain.add_argument(
        "--command-delay-steps",
        type=int,
        default=1,
        help="Expected applied DM command lag relative to SHWFS timestamps in simulation steps (default: 1).",
    )
    pretrain.add_argument("--mask-fraction", type=float, default=0.75, help="Fraction of tokens masked (default: 0.75).")
    pretrain.add_argument(
        "--source-dropout",
        type=float,
        default=0.15,
        help="Probability of hiding an entire non-image source (default: 0.15).",
    )
    pretrain.add_argument(
        "--telemetry-source",
        action="append",
        default=[],
        metavar="NAME",
        help="Optional vector source stored as NAME.npz per exposure (repeatable).",
    )
    pretrain.add_argument("--max-targets", type=int, default=256, help="Maximum hidden spot targets (default: 256).")
    pretrain.add_argument("--dim", type=int, help="Transformer hidden dimension.")
    pretrain.add_argument("--heads", type=int, help="Attention head count.")
    pretrain.add_argument("--encoder-pairs", type=int, help="Number of complete frame/cross-frame pairs.")
    pretrain.add_argument("--num-registers", type=int, help="Number of per-frame register tokens (default: 4).")
    pretrain.add_argument("--frame-chunk", type=int, help="Frame chunk size for local encoder blocks.")
    pretrain.add_argument("--epochs", type=int, default=1, help="Total number of complete passes (default: 1).")
    pretrain.add_argument(
        "--sobol-summary",
        type=_optional_nonempty_path,
        default=None,
        help="Optional psfr_sobol_summary.csv path loading top-1 non-diverged (lr, beta1, weight_decay) unless overridden on CLI.",
    )
    pretrain.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Peak learning rate for Muon and AdamW (default: 2e-4, or top-1 from --sobol-summary).",
    )
    pretrain.add_argument(
        "--beta1",
        type=float,
        default=None,
        help="AdamW first-moment exponential decay rate in betas=(beta1, 0.95) (default: 0.9, or top-1 from --sobol-summary).",
    )
    pretrain.add_argument(
        "--muon-momentum",
        type=float,
        default=0.95,
        help="Muon Nesterov momentum factor (default: 0.95).",
    )
    pretrain.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="Decoupled weight decay for Muon and AdamW decay group (default: 0.05, or top-1 from --sobol-summary).",
    )
    pretrain.add_argument(
        "--clip-grad",
        type=float,
        default=1.0,
        help="Independent per-pool gradient norm clip bound; 0 disables clipping while checking finiteness (default: 1.0).",
    )
    pretrain.add_argument(
        "--grad-accum",
        type=int,
        default=None,
        help="Microsteps per optimizer update per rank (default: ceil(16 / world_size)).",
    )
    pretrain.add_argument(
        "--schedule",
        choices=PSFR_SCHEDULE_CHOICES,
        default="wsd",
        help="Learning-rate schedule: wsd (default) or cosine (emits UserWarning).",
    )
    pretrain.add_argument(
        "--warmup-fraction",
        type=float,
        default=0.05,
        help="Fraction of total updates used for linear warmup (default: 0.05).",
    )
    pretrain.add_argument(
        "--cooldown-fraction",
        type=float,
        default=0.20,
        help="Fraction of total updates used for WSD 1 - sqrt(t) cooldown (default: 0.20).",
    )
    pretrain.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.1,
        help="Final learning-rate ratio relative to --lr (default: 0.1).",
    )
    pretrain.add_argument("--seed", type=int, default=None, help="Random seed (default: 19, or checkpoint seed under --eval-only).")
    pretrain.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader worker processes (default: 2 on CUDA with pin_memory=True, 0 on CPU/MPS).",
    )
    pretrain.add_argument(
        "--val-windows-per-obs",
        type=int,
        default=None,
        help="Optional deterministic evenly spaced validation windows per run_id.",
    )
    pretrain.add_argument(
        "--save-every-steps",
        type=int,
        default=250,
        help="Mid-epoch checkpoint save interval in optimizer updates; 0 saves only at epoch/horizon boundaries (default: 250).",
    )
    pretrain.add_argument(
        "--val-every-steps",
        type=int,
        default=0,
        help="Periodic held-out validation interval in optimizer updates; 0 validates only at epoch/horizon boundaries (default: 0).",
    )
    pretrain.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional total optimizer updates override for WSD schedule and early stopping.",
    )
    pretrain.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cpu, mps, or cuda[:idx] (default: auto).",
    )
    pretrain.add_argument("--resume", action="store_true", help="Resume at the last completed epoch.")
    pretrain.add_argument(
        "--eval-only",
        action="store_true",
        help="Run standalone DDP-sharded float64 MultiMAE + 100%% DM-dropout evaluation on --val-manifest.",
    )
    pretrain.add_argument(
        "--eval-output-dir",
        type=_optional_nonempty_path,
        default=None,
        help="Output directory for --eval-only summary.json and metrics.npz (default: psfr_pretrain_eval).",
    )

    psfr_train = psfr_sub.add_parser(
        "train",
        help="Train PSFReconstructionTransformer on supervised SPECULA exposures.",
    )
    psfr_train.add_argument("manifest", type=Path, help="CSV manifest listing supervised SPECULA exposure directories.")
    psfr_train.add_argument(
        "--val-manifest",
        type=Path,
        default=None,
        help="Optional held-out CSV manifest (must not share exposure directories or meta.json run_id with manifest).",
    )
    psfr_train.add_argument(
        "--probe-exposure",
        type=Path,
        default=None,
        help="Optional SPECULA exposure directory for WSD .probes/ snapshots (defaults to first --val-manifest row).",
    )
    psfr_train.add_argument(
        "--no-probes",
        action="store_true",
        help="Disable automatic <stem>.probes/step_XXXXXX.npz snapshot capture.",
    )
    psfr_train.add_argument(
        "--tb-logdir",
        type=_optional_nonempty_path,
        default=None,
        help="Optional TensorBoard event directory (rank 0 only; lazy-imports tensorboard).",
    )
    psfr_train.add_argument("--checkpoint", required=True, type=Path, help="Checkpoint path to write or resume.")
    psfr_train.add_argument(
        "--pretrained-encoder",
        type=Path,
        default=None,
        help="Optional pretrain checkpoint path initializing model.encoder and TelemetryAdapter target_scale.",
    )
    psfr_train.add_argument(
        "--branch-from",
        type=Path,
        default=None,
        help="Optional supervised checkpoint (e.g. <stem>.stable.pt) to branch into a new --checkpoint.",
    )
    psfr_train.add_argument("--resume", action="store_true", help="Strict preemption continuation from --checkpoint.")
    psfr_train.add_argument(
        "--encoder-attention",
        choices=("interleaved", "omega"),
        default="interleaved",
        help="Cross-frame attention schedule (default: interleaved).",
    )
    psfr_train.set_defaults(_psf_head_explicit=False)
    psfr_train.add_argument(
        "--psf-head",
        choices=PSF_HEAD_CHOICES,
        default="pixel_softmax",
        action=_TrackExplicitAction,
        help="Wide-field PSF decoder head: pixel_softmax (default), veran_otf, or unified_otf.",
    )
    psfr_train.add_argument(
        "--command-mode",
        choices=COMMAND_MODE_CHOICES,
        default="real",
        help="Applied DM command input mode: real telemetry or zeroed control retaining all 12 slots (default: real).",
    )
    psfr_train.add_argument(
        "--no-psf-commands",
        dest="psf_use_commands",
        action="store_false",
        default=True,
        help="Omit direct per-frame DM command cross-attention keys from FieldPSFDecoder.",
    )
    psfr_train.add_argument("--cadence-s", type=float, default=0.002, help="Frame cadence in seconds (default: 0.002).")
    psfr_train.add_argument(
        "--command-delay-steps",
        type=int,
        default=1,
        help="Expected applied DM command lag relative to SHWFS timestamps in simulation steps (default: 1).",
    )
    psfr_train.add_argument(
        "--telemetry-source",
        action="append",
        default=[],
        metavar="NAME",
        help="Optional vector source stored as NAME.npz per exposure (repeatable).",
    )
    psfr_train.add_argument("--dim", type=int, help="Encoder hidden dimension (divisible by 4 * heads).")
    psfr_train.add_argument(
        "--decoder-dim",
        type=int,
        help="Optional cross-attention decoder hidden dimension (divisible by 4 * heads).",
    )
    psfr_train.add_argument("--heads", type=int, help="Attention head count.")
    psfr_train.add_argument("--encoder-pairs", type=int, help="Number of complete frame/cross-frame pairs.")
    psfr_train.add_argument("--num-registers", type=int, help="Number of per-frame register tokens (default: 4).")
    psfr_train.add_argument("--phase-depth", type=int, help="Cross-attention blocks in the on-axis phase decoder.")
    psfr_train.add_argument("--psf-depth", type=int, help="Cross-attention blocks in the field PSF decoder.")
    psfr_train.add_argument("--frame-chunk", type=int, help="Frame chunk size for local blocks and propagation.")
    psfr_train.add_argument(
        "--encoder-lr-scale",
        type=float,
        default=1.0,
        help="Multiplicative learning-rate scale for model.encoder parameter groups (default: 1.0).",
    )
    psfr_train.add_argument(
        "--freeze-encoder-epochs",
        type=int,
        default=0,
        help="Initial epochs with DDP-safe frozen encoder weights and zero encoder weight decay (default: 0).",
    )
    psfr_train.add_argument("--phase-weight", type=float, default=1.0, help="Supervised phase MSE loss weight (default: 1.0).")
    psfr_train.add_argument("--shape-weight", type=float, default=1.0, help="Unit-flux PSF shape loss weight (default: 1.0).")
    psfr_train.add_argument("--flux-weight", type=float, default=1.0, help="PSF crop-flux MSE loss weight (default: 1.0).")
    psfr_train.add_argument(
        "--psf-shape-loss",
        "--shape-loss",
        dest="psf_shape_loss",
        choices=PSF_SHAPE_LOSS_CHOICES,
        default="hellinger",
        help="Unit-flux PSF shape loss objective: hellinger (default), mse, sg_chi2, or poisson_kl.",
    )
    psfr_train.add_argument(
        "--veran-phase-anchor-weight",
        type=float,
        default=0.0,
        help="Optional zero-extra-pass Stage-2 Veran on-axis coherent phase anchor weight (default: 0.0).",
    )
    psfr_train.add_argument(
        "--veran-fov-smooth-weight",
        type=float,
        default=0.0,
        help="Optional zero-extra-pass Stage-2 Veran Parseval FoV smoothness weight (default: 0.0).",
    )
    psfr_train.add_argument(
        "--consistency-weight",
        type=float,
        default=0.0,
        help="Detached on-axis Fraunhofer optical consistency loss weight (default: 0.0).",
    )
    psfr_train.add_argument(
        "--val-queries",
        type=str,
        default="64",
        help="Stratified validation field count per exposure (default: 64 -> 128 J/K queries, or 'all' -> 2,050 queries).",
    )
    psfr_train.add_argument(
        "--query-chunk",
        type=int,
        default=256,
        help="Query chunk size during validation PSF decoding (default: 256).",
    )
    psfr_train.add_argument("--epochs", type=int, default=1, help="Total number of complete passes (default: 1).")
    psfr_train.add_argument(
        "--sobol-summary",
        type=_optional_nonempty_path,
        default=None,
        help="Optional psfr_sobol_summary.csv path loading top-1 non-diverged (lr, beta1, weight_decay) unless overridden on CLI.",
    )
    psfr_train.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Peak learning rate for Muon and AdamW (default: 2e-4, or top-1 from --sobol-summary).",
    )
    psfr_train.add_argument(
        "--beta1",
        type=float,
        default=None,
        help="AdamW first-moment exponential decay rate in betas=(beta1, 0.95) (default: 0.9, or top-1 from --sobol-summary).",
    )
    psfr_train.add_argument(
        "--muon-momentum",
        type=float,
        default=0.95,
        help="Muon Nesterov momentum factor (default: 0.95).",
    )
    psfr_train.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="Decoupled weight decay for Muon and AdamW decay group (default: 0.05, or top-1 from --sobol-summary).",
    )
    psfr_train.add_argument(
        "--clip-grad",
        type=float,
        default=1.0,
        help="Independent per-pool gradient norm clip bound; 0 disables clipping while checking finiteness (default: 1.0).",
    )
    psfr_train.add_argument(
        "--grad-accum",
        type=int,
        default=None,
        help="Microsteps per optimizer update per rank (default: ceil(16 / world_size)).",
    )
    psfr_train.add_argument(
        "--schedule",
        choices=PSFR_SCHEDULE_CHOICES,
        default="wsd",
        help="Learning-rate schedule: wsd (default) or cosine (emits UserWarning).",
    )
    psfr_train.add_argument(
        "--warmup-fraction",
        type=float,
        default=0.05,
        help="Fraction of total updates used for linear warmup (default: 0.05).",
    )
    psfr_train.add_argument(
        "--cooldown-fraction",
        type=float,
        default=0.20,
        help="Fraction of total updates used for WSD 1 - sqrt(t) cooldown (default: 0.20).",
    )
    psfr_train.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.1,
        help="Final learning-rate ratio relative to --lr (default: 0.1).",
    )
    psfr_train.add_argument("--seed", type=int, default=19, help="Random seed (default: 19).")
    psfr_train.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader worker processes (default: 2 on CUDA with pin_memory=True, 0 on CPU/MPS).",
    )
    psfr_train.add_argument(
        "--val-windows-per-obs",
        type=int,
        default=None,
        help="Optional deterministic evenly spaced validation windows per run_id.",
    )
    psfr_train.add_argument(
        "--save-every-steps",
        type=int,
        default=250,
        help="Mid-epoch checkpoint save interval in optimizer updates; 0 saves only at epoch/horizon boundaries (default: 250).",
    )
    psfr_train.add_argument(
        "--val-every-steps",
        type=int,
        default=0,
        help="Periodic held-out validation interval in optimizer updates; 0 validates only at epoch/horizon boundaries (default: 0).",
    )
    psfr_train.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional total optimizer updates override for WSD schedule and early stopping.",
    )
    psfr_train.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cpu, mps, or cuda[:idx] (default: auto).",
    )

    psfr_eval = psfr_sub.add_parser(
        "eval",
        help="Evaluate wide-field PSF reconstruction wings, MTF, and optional GT propagation on SPECULA exposures.",
    )
    psfr_eval.add_argument("manifest", type=Path, help="CSV manifest listing SPECULA exposure directories to evaluate.")
    psfr_eval.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Supervised PSFR checkpoint path (.pt); required unless --check-gt-propagation is set.",
    )
    psfr_eval.add_argument(
        "--output-dir",
        type=Path,
        default=Path("psfr_eval_results"),
        help="Directory to write summary.json, metrics.npz, and optional predictions/ (default: psfr_eval_results).",
    )
    psfr_eval.add_argument(
        "--train-manifest",
        type=Path,
        default=None,
        help="Optional training CSV manifest for streaming step-mean PSF baseline comparison.",
    )
    psfr_eval.add_argument(
        "--baseline-cache",
        type=_optional_nonempty_path,
        default=None,
        help="Optional .npz cache path to reuse or atomically save the float64 training-mean PSF baseline.",
    )
    psfr_eval.add_argument(
        "--tb-logdir",
        type=_optional_nonempty_path,
        default=None,
        help="Optional TensorBoard event directory for rank-0 eval/* wide-field scalars and figure (lazy-imports tensorboard).",
    )
    psfr_eval.add_argument(
        "--filter-curve",
        type=_optional_nonempty_path,
        action="append",
        default=None,
        help="Optional custom filter throughput curve (.csv or .npz) for zero-shot on-axis polychromatic evaluation (repeatable).",
    )
    psfr_eval.add_argument(
        "--check-gt-propagation",
        action="store_true",
        help="Verify on-axis Fraunhofer propagation of residual_phase.npy against psf_j.npy and psf_k.npy.",
    )
    psfr_eval.add_argument(
        "--save-predictions",
        action="store_true",
        help="Also write per-exposure predicted PSF cubes and phase windows under output_dir/predictions/.",
    )
    psfr_eval.add_argument(
        "--require-long-exposures",
        action="store_true",
        default=False,
        help="Require dataset/long_exposures/ (sample_kind='long_psf') for all evaluated run_ids and fail if absent.",
    )
    psfr_eval.add_argument(
        "--query-chunk",
        type=int,
        default=256,
        help="Query chunk size when decoding all 2,050 J/K field queries per exposure (default: 256).",
    )
    psfr_eval.add_argument(
        "--frame-chunk",
        type=int,
        default=None,
        help="Optional frame chunk override for local encoder blocks, phase decoding, and GT propagation.",
    )
    psfr_eval.add_argument(
        "--cadence-s",
        type=float,
        default=0.002,
        help="Fallback frame cadence in seconds when absent from checkpoint settings (default: 0.002).",
    )
    psfr_eval.add_argument(
        "--command-delay-steps",
        type=int,
        default=1,
        help="Fallback applied DM command lag in steps when absent from checkpoint settings (default: 1).",
    )
    psfr_eval.add_argument(
        "--patch-grid",
        type=int,
        default=32,
        help="Fallback SHWFS subaperture grid per axis when --checkpoint is omitted (default: 32).",
    )
    psfr_eval.add_argument(
        "--diameter-m",
        type=float,
        default=SUBARU_DIAMETER_M,
        help=f"Primary aperture diameter in metres for pixel-scale fallback (default: {SUBARU_DIAMETER_M}).",
    )
    psfr_eval.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader worker processes (default: 2 on CUDA with pin_memory=True, 0 on CPU/MPS).",
    )
    psfr_eval.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cpu, mps, or cuda[:idx] (default: auto).",
    )

    psfr_compare_eval = psfr_sub.add_parser(
        "compare-eval",
        help="Compare 2..N psfr eval 10.0 s output directories on CPU without checkpoints or manifests.",
    )
    psfr_compare_eval.add_argument(
        "eval_dirs",
        nargs="+",
        type=Path,
        help="Two or more psfr eval output directories containing summary.json and metrics_10s.npz.",
    )
    psfr_compare_eval.add_argument(
        "--output-dir",
        type=Path,
        default=Path("psfr_compare_eval"),
        help="Directory for comparison_summary.json and .png/.pdf figures (default: psfr_compare_eval).",
    )
    psfr_compare_eval.add_argument(
        "--labels",
        action="extend",
        nargs="+",
        type=str,
        default=None,
        help="Optional display labels matching eval_dirs 1-to-1 (supports --labels A B or repeatable --labels A --labels B).",
    )
    psfr_compare_eval.add_argument(
        "--ref",
        type=str,
        default=None,
        help="Reference for paired Delta M(obs): 0-based index, model label/directory name, or 'mean-psf' (default: 0).",
    )
    psfr_compare_eval.add_argument(
        "--x-axis",
        choices=COMPARE_EVAL_X_AXIS_CHOICES,
        default="ho_openloop",
        help="Turbulence horizontal axis: ho_openloop (nm OPD, default) or residual_phase (1250 nm rad).",
    )
    psfr_compare_eval.add_argument(
        "--show-mean-psf",
        action="store_true",
        default=False,
        help="Overlay Mean-PSF baseline curves on top-row absolute panels (omitted by default to keep trained models zoomed).",
    )
    psfr_compare_eval.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="PNG export resolution in DPI (>= 36, default: 150).",
    )

    profile = psfr_sub.add_parser(
        "profile",
        help="Profile one closed-loop SPECULA exposure per device (CPU, MPS BF16, or CUDA).",
    )
    profile.add_argument("--dim", type=int, help="Transformer hidden dimension.")
    profile.add_argument(
        "--decoder-dim",
        type=int,
        help="Optional cross-attention decoder hidden dimension (divisible by 4 * heads).",
    )
    profile.add_argument("--heads", type=int, help="Attention head count.")
    profile.add_argument("--encoder-pairs", type=int, help="Number of complete frame/cross-frame pairs.")
    profile.add_argument("--num-registers", type=int, help="Number of per-frame register tokens (default: 4).")
    profile.add_argument(
        "--encoder-attention",
        choices=("interleaved", "omega"),
        default="interleaved",
        help="Cross-frame attention schedule (default: interleaved).",
    )
    profile.add_argument(
        "--psf-head",
        choices=PSF_HEAD_CHOICES,
        default="pixel_softmax",
        help="Wide-field PSF decoder head: pixel_softmax (default), veran_otf, or unified_otf.",
    )
    profile.add_argument(
        "--profile-frames",
        type=int,
        help="Frames per accelerator exposure, 1 to 100 (CUDA default 100, MPS default 2).",
    )
    profile.add_argument("--phase-depth", type=int, help="Cross-attention blocks in the on-axis phase decoder.")
    profile.add_argument("--psf-depth", type=int, help="Cross-attention blocks in the field PSF decoder.")
    profile.add_argument(
        "--no-psf-commands",
        dest="psf_use_commands",
        action="store_false",
        default=True,
        help="Omit direct per-frame DM command cross-attention keys from FieldPSFDecoder.",
    )
    profile.add_argument("--frame-chunk", type=int, help="Frame chunk size for local blocks and propagation.")
    profile.add_argument(
        "--steps",
        type=int,
        default=8,
        help="Measured optimizer updates after two warmups (default: 8).",
    )
    profile.add_argument(
        "--psf-shape-loss",
        "--shape-loss",
        dest="psf_shape_loss",
        choices=PSF_SHAPE_LOSS_CHOICES,
        default="hellinger",
        help="Unit-flux PSF shape loss objective: hellinger (default), mse, sg_chi2, or poisson_kl.",
    )
    profile.add_argument(
        "--consistency",
        action="store_true",
        help="Also include the on-axis optical consistency loss.",
    )
    mode = profile.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-smoke", action="store_true", help="Exercise the code with miniature CPU inputs.")
    mode.add_argument(
        "--cluster-profile",
        action="store_true",
        help="Use one CUDA GPU for full 100-frame exposures.",
    )
    mode.add_argument("--mps-bf16", action="store_true", help="Profile on Apple MPS using bfloat16 autocast.")

    def _add_psfr_sweep_common_args(sp: argparse.ArgumentParser) -> None:
        sp.set_defaults(_objective_explicit=False)
        sp.add_argument(
            "--objective",
            choices=("supervised", "pretrain"),
            default="supervised",
            action=_TrackExplicitAction,
            help="Closed-loop sweep objective: supervised (default) or pretrain.",
        )
        sp.add_argument(
            "--outdir",
            "--output-dir",
            dest="outdir",
            type=Path,
            default=Path("psfr_sweep"),
            help="Output directory for sweep CSV/JSON artifacts (default: psfr_sweep).",
        )
        sp.add_argument(
            "--tb-logdir",
            type=_optional_nonempty_path,
            default=None,
            help="Optional TensorBoard event directory (rank 0 only; lazy-imports tensorboard).",
        )
        sp.add_argument(
            "--pretrained-encoder",
            type=Path,
            default=None,
            help="Optional pretrain checkpoint path initializing model.encoder in supervised sweeps.",
        )
        sp.add_argument(
            "--encoder-attention",
            choices=("interleaved", "omega"),
            default="interleaved",
            help="Cross-frame attention schedule (default: interleaved).",
        )
        sp.add_argument(
            "--psf-head",
            choices=PSF_HEAD_CHOICES,
            default="pixel_softmax",
            help="Wide-field PSF decoder head for supervised sweeps: pixel_softmax (default), veran_otf, or unified_otf.",
        )
        sp.add_argument(
            "--command-mode",
            choices=COMMAND_MODE_CHOICES,
            default="real",
            help="Applied DM command input mode for supervised sweeps (default: real).",
        )
        sp.add_argument(
            "--no-psf-commands",
            dest="psf_use_commands",
            action="store_false",
            default=True,
            help="Omit direct per-frame DM command cross-attention keys from FieldPSFDecoder.",
        )
        sp.add_argument("--cadence-s", type=float, default=0.002, help="Frame cadence in seconds (default: 0.002).")
        sp.add_argument(
            "--command-delay-steps",
            type=int,
            default=1,
            help="Expected applied DM command lag relative to SHWFS timestamps in steps (default: 1).",
        )
        sp.add_argument(
            "--subaperture-pitch-m",
            type=float,
            default=SUBARU_DIAMETER_M / 32.0,
            help="Projected subaperture pitch in metres for pretrain objective (default: D / 32).",
        )
        sp.add_argument("--max-wind-mps", type=float, default=None, help="Fallback max wind speed for pretrain rows.")
        sp.add_argument("--mask-fraction", type=float, default=0.75, help="MultiMAE token mask fraction (default: 0.75).")
        sp.add_argument("--source-dropout", type=float, default=0.15, help="MultiMAE whole-source dropout (default: 0.15).")
        sp.add_argument("--max-targets", type=int, default=256, help="Maximum MultiMAE spot targets (default: 256).")
        sp.add_argument(
            "--telemetry-source",
            action="append",
            default=[],
            metavar="NAME",
            help="Optional vector source stored as NAME.npz per exposure (repeatable).",
        )
        sp.add_argument("--dim", type=int, help="Encoder hidden dimension.")
        sp.add_argument("--decoder-dim", type=int, help="Optional cross-attention decoder hidden dimension.")
        sp.add_argument("--heads", type=int, help="Attention head count.")
        sp.add_argument("--encoder-pairs", type=int, help="Number of complete frame/cross-frame pairs.")
        sp.add_argument("--num-registers", type=int, help="Number of per-frame register tokens (default: 4).")
        sp.add_argument("--phase-depth", type=int, help="Cross-attention blocks in the on-axis phase decoder.")
        sp.add_argument("--psf-depth", type=int, help="Cross-attention blocks in the field PSF decoder.")
        sp.add_argument("--frame-chunk", type=int, help="Frame chunk size for local blocks and propagation.")
        sp.add_argument(
            "--encoder-lr-scale",
            type=float,
            default=1.0,
            help="Multiplicative learning-rate scale for model.encoder in supervised sweeps (default: 1.0).",
        )
        sp.add_argument(
            "--freeze-encoder-epochs",
            type=int,
            default=0,
            help="Initial sweep passes with DDP-safe frozen encoder weights (default: 0).",
        )
        sp.add_argument("--phase-weight", type=float, default=1.0, help="Supervised phase MSE weight (default: 1.0).")
        sp.add_argument("--shape-weight", type=float, default=1.0, help="Supervised PSF shape weight (default: 1.0).")
        sp.add_argument("--flux-weight", type=float, default=1.0, help="Supervised PSF flux weight (default: 1.0).")
        sp.add_argument(
            "--psf-shape-loss",
            "--shape-loss",
            dest="psf_shape_loss",
            choices=PSF_SHAPE_LOSS_CHOICES,
            default="hellinger",
            help="Unit-flux PSF shape loss objective: hellinger (default), mse, sg_chi2, or poisson_kl.",
        )
        sp.add_argument(
            "--veran-phase-anchor-weight",
            type=float,
            default=0.0,
            help="Optional zero-extra-pass Stage-2 Veran on-axis coherent phase anchor weight (default: 0.0).",
        )
        sp.add_argument(
            "--veran-fov-smooth-weight",
            type=float,
            default=0.0,
            help="Optional zero-extra-pass Stage-2 Veran Parseval FoV smoothness weight (default: 0.0).",
        )
        sp.add_argument("--consistency-weight", type=float, default=0.0, help="Optical consistency weight (default: 0.0).")
        sp.add_argument("--val-queries", type=str, default="64", help="Validation field count or 'all' (default: 64).")
        sp.add_argument("--query-chunk", type=int, default=256, help="Validation query chunk size (default: 256).")
        sp.add_argument(
            "--val-windows-per-obs",
            type=int,
            default=None,
            help="Optional deterministic evenly spaced validation windows per run_id.",
        )
        sp.add_argument(
            "--grad-accum",
            type=int,
            default=None,
            help="Microsteps per optimizer update per rank (default: ceil(16 / world_size)).",
        )
        sp.add_argument(
            "--clip-grad",
            type=float,
            default=1.0,
            help="Independent per-pool gradient norm clip bound (default: 1.0).",
        )
        sp.add_argument(
            "--num-workers",
            type=int,
            default=None,
            help="DataLoader worker processes (default: 2 on CUDA, 0 on CPU/MPS).",
        )
        sp.add_argument("--seed", type=int, default=19, help="Random seed (default: 19).")
        sp.add_argument("--device", default="auto", help="Compute device: auto, cpu, mps, or cuda[:idx] (default: auto).")

    psfr_lr_range = psfr_sub.add_parser(
        "lr-range",
        help="Run closed-loop exponential LR-range finder for supervised or MultiMAE pretrain objectives.",
    )
    psfr_lr_range.add_argument(
        "manifest",
        nargs="?",
        type=Path,
        default=None,
        help="CSV manifest listing training SPECULA exposures (required unless --recompute-only is set).",
    )
    psfr_lr_range.add_argument(
        "--val-manifest",
        type=Path,
        default=None,
        help="Optional held-out CSV manifest for periodic validation during LR-range sweep.",
    )
    psfr_lr_range.add_argument(
        "--recompute-only",
        action="store_true",
        help="Recompute smooth_train_loss and psfr_lr_suggestion.json on CPU from <outdir>/<lr_log_csv> without training.",
    )
    _add_psfr_sweep_common_args(psfr_lr_range)
    psfr_lr_range.add_argument("--lr-min", type=float, default=1e-6, help="Minimum sweep LR (default: 1e-6).")
    psfr_lr_range.add_argument("--lr-max", type=float, default=3e-2, help="Maximum sweep LR (default: 3e-2).")
    psfr_lr_range.add_argument("--lr-test-steps", type=int, default=200, help="Number of LR-range updates (default: 200).")
    psfr_lr_range.add_argument("--lr-beta", type=float, default=0.90, help="EMA smoothing factor (default: 0.90).")
    psfr_lr_range.add_argument("--diverge-factor", type=float, default=4.0, help="Early-stop divergence factor (default: 4.0).")
    psfr_lr_range.add_argument("--val-every", type=int, default=0, help="Validate every N steps when > 0 (default: 0).")
    psfr_lr_range.add_argument("--weight-decay", type=float, default=0.05, help="Decoupled weight decay (default: 0.05).")
    psfr_lr_range.add_argument("--beta1", type=float, default=0.9, help="AdamW beta1 in betas=(beta1, 0.95) (default: 0.9).")
    psfr_lr_range.add_argument("--muon-momentum", type=float, default=0.95, help="Muon momentum (default: 0.95).")
    psfr_lr_range.add_argument(
        "--lr-log-csv",
        type=str,
        default="psfr_lr_range.csv",
        help="Step CSV filename under outdir (default: psfr_lr_range.csv).",
    )
    psfr_lr_range.add_argument(
        "--lr-suggestion-json",
        type=str,
        default="psfr_lr_suggestion.json",
        help="Suggested [lr_low, lr_high] JSON filename under outdir (default: psfr_lr_suggestion.json).",
    )

    psfr_sobol = psfr_sub.add_parser(
        "sobol-sweep",
        help="Run closed-loop 3D scrambled Sobol (lr, beta1, weight_decay) trials (Slurm-array friendly).",
    )
    psfr_sobol.add_argument(
        "manifest",
        nargs="?",
        type=Path,
        default=None,
        help="CSV manifest listing training SPECULA exposures (required unless --aggregate-only is set).",
    )
    psfr_sobol.add_argument(
        "--val-manifest",
        type=Path,
        default=None,
        help="Held-out validation CSV manifest (required unless --aggregate-only is set).",
    )
    _add_psfr_sweep_common_args(psfr_sobol)
    psfr_sobol.add_argument("--qr-draws", type=int, default=16, help="Number of 3D scrambled Sobol trials (default: 16).")
    psfr_sobol.add_argument("--sweep-steps", type=int, default=200, help="Optimizer updates per trial (default: 200).")
    psfr_sobol.add_argument(
        "--trial-index",
        type=int,
        default=None,
        help="Optional 0-based trial index (e.g. $SLURM_ARRAY_TASK_ID) to run a single Sobol trial atomically.",
    )
    psfr_sobol.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Merge existing <outdir>/trials/trial_*.json into psfr_sobol_summary.csv without training.",
    )
    psfr_sobol.add_argument("--qr-lr-min", type=float, default=None, help="Optional manual lower LR bound.")
    psfr_sobol.add_argument("--qr-lr-max", type=float, default=None, help="Optional manual upper LR bound.")
    psfr_sobol.add_argument(
        "--lr-suggestion-json",
        type=Path,
        default=None,
        help="Optional path to psfr_lr_suggestion.json (defaults to <outdir>/psfr_lr_suggestion.json).",
    )
    psfr_sobol.add_argument(
        "--lr-log-csv",
        type=str,
        default="psfr_lr_range.csv",
        help="Fallback LR-range CSV filename under outdir (default: psfr_lr_range.csv).",
    )
    psfr_sobol.add_argument("--qr-beta1-min", type=float, default=0.85, help="Lower AdamW beta1 bound (default: 0.85).")
    psfr_sobol.add_argument("--qr-beta1-max", type=float, default=0.98, help="Upper AdamW beta1 bound (default: 0.98).")
    psfr_sobol.add_argument(
        "--qr-weight-decay-min",
        type=float,
        default=1e-4,
        help="Lower decoupled weight-decay bound (default: 1e-4).",
    )
    psfr_sobol.add_argument(
        "--qr-weight-decay-max",
        type=float,
        default=2e-1,
        help="Upper decoupled weight-decay bound (default: 2e-1).",
    )
    psfr_sobol.add_argument("--muon-momentum", type=float, default=0.95, help="Muon momentum (default: 0.95).")
    psfr_sobol.add_argument(
        "--schedule",
        choices=PSFR_SCHEDULE_CHOICES,
        default="wsd",
        help="Per-trial learning-rate schedule (default: wsd).",
    )
    psfr_sobol.add_argument("--warmup-fraction", type=float, default=0.05, help="Trial warmup fraction (default: 0.05).")
    psfr_sobol.add_argument("--cooldown-fraction", type=float, default=0.20, help="Trial cooldown fraction (default: 0.20).")
    psfr_sobol.add_argument("--min-lr-ratio", type=float, default=0.1, help="Final trial LR ratio (default: 0.1).")
    psfr_sobol.add_argument("--diverge-factor", type=float, default=4.0, help="Early-stop divergence factor (default: 4.0).")
    psfr_sobol.add_argument("--val-every", type=int, default=0, help="Periodic mid-trial validation interval (default: 0).")
    psfr_sobol.add_argument(
        "--qr-log-csv",
        type=str,
        default="psfr_sobol_summary.csv",
        help="Ranked summary CSV filename under outdir (default: psfr_sobol_summary.csv).",
    )

    calibrate_flux = psfr_sub.add_parser(
        "calibrate-flux",
        help="Surgically recalibrate pixel_softmax psf_decoder.flux.{weight, bias} to 1x Parseval crop flux.",
    )
    calibrate_flux.add_argument(
        "manifest",
        type=Path,
        help="CSV manifest listing training SPECULA exposures (1 window sampled per unique run_id).",
    )
    calibrate_flux.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Supervised pixel_softmax PSF-Reconstruction Transformer checkpoint (.pt).",
    )
    calibrate_flux.add_argument(
        "--output",
        type=_optional_nonempty_path,
        default=None,
        help="Optional output checkpoint path (leaves --checkpoint untouched; mutually exclusive with --include-companions).",
    )
    calibrate_flux.add_argument(
        "--include-companions",
        action="store_true",
        default=False,
        help="Also recalibrate sibling <base>.pt, <base>.best.pt, and <base>.stable.pt checkpoints in place.",
    )
    calibrate_flux.add_argument(
        "--max-exposures",
        type=int,
        default=256,
        help="Maximum unique run_id exposures to sample (1 window per run_id, default: 256).",
    )
    calibrate_flux.add_argument(
        "--num-fields",
        type=int,
        default=64,
        help="Number of radially stratified catalog fields per exposure (default: 64).",
    )
    calibrate_flux.add_argument(
        "--chromatic-anchors",
        type=int,
        default=8,
        help="Number of on-axis 1170..2310 nm Fraunhofer chromatic anchor queries per exposure (default: 8).",
    )
    calibrate_flux.add_argument(
        "--ridge",
        type=float,
        default=1e-3,
        help="L2 ridge regularization weight on psf_decoder.flux.weight (default: 1e-3).",
    )
    calibrate_flux.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes (default: 0).",
    )
    calibrate_flux.add_argument(
        "--frame-chunk",
        type=int,
        default=25,
        help="Frame chunk size for local encoder blocks and Fraunhofer propagation (default: 25).",
    )
    calibrate_flux.add_argument(
        "--device",
        default=None,
        help="Compute device: auto, cpu, mps, or cuda[:idx] (default: auto when omitted).",
    )
    calibrate_flux.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for deterministic 1-window-per-run_id sampling (default: 0).",
    )

    probes = psfr_sub.add_parser(
        "probes",
        help="Export a cluster-safe (< 100 MB, zero-FFmpeg/Node) probe_bundle/ for PSF-Reconstruction Transformer figures.",
    )
    probes_src = probes.add_mutually_exclusive_group(required=True)
    probes_src.add_argument(
        "--demo",
        action="store_true",
        help="Generate a deterministic preview bundle (is_preview=true) from read-only SPECULA insets or synthetic fixture.",
    )
    probes_src.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Primary supervised PSF-Reconstruction Transformer checkpoint (.pt).",
    )
    probes.add_argument(
        "--output-dir",
        type=Path,
        default=Path("probe_bundle"),
        help="Directory to write bundle_manifest.json and figure .npz files (default: probe_bundle).",
    )
    probes.add_argument(
        "--exposure-dir",
        type=Path,
        default=None,
        help="Representative SPECULA exposure directory for checkpoint mode.",
    )
    probes.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional CSV manifest of SPECULA exposures (used for mean-PSF baseline and primary exposure fallback).",
    )
    probes.add_argument(
        "--omega-checkpoint",
        type=Path,
        default=None,
        help="Optional omega-attention supervised checkpoint for stage-(2,6,10) register attention comparison.",
    )
    probes.add_argument(
        "--veran-otf-checkpoint",
        type=Path,
        default=None,
        help="Optional Bayesian OTF + Matrix DTFT (veran_otf or unified_otf) supervised checkpoint for Fig 8 polychromatic comparison.",
    )
    probes.add_argument(
        "--zero-dm-checkpoint",
        type=Path,
        default=None,
        help="Optional --command-mode zero supervised checkpoint for 4-way science subtraction.",
    )
    probes.add_argument(
        "--pretrainer-checkpoint",
        type=Path,
        default=None,
        help="Optional TubeMaskPretrainer checkpoint for wind-tube spot and 100%% DM dropout reconstruction.",
    )
    probes.add_argument(
        "--mse-run",
        type=Path,
        default=None,
        help="Optional --psf-shape-loss mse checkpoint or .history.jsonl path for WSD waterfall comparison.",
    )
    probes.add_argument(
        "--consistency-run",
        type=Path,
        default=None,
        help="Optional .stable.pt-branched consistency checkpoint or .history.jsonl path for WSD waterfall comparison.",
    )
    probes.add_argument(
        "--eval-metrics",
        type=Path,
        default=None,
        help="Optional psfr eval output directory or metrics.npz for multi-run whisker weather maps.",
    )
    probes.add_argument(
        "--max-stack-windows",
        type=int,
        default=50,
        help="Maximum consecutive run_id-matched 0.2 s windows to stack in O(1) memory (default: 50 -> 10.0 s).",
    )
    probes.add_argument(
        "--long-psf-dir",
        type=Path,
        default=None,
        help="Optional SPECULA sample_kind='long_psf' reference directory for asymptotic 10 s stack comparison.",
    )
    probes.add_argument(
        "--insets-path",
        type=Path,
        default=None,
        help="Optional override path to specula_insets.npz in --demo mode.",
    )
    probes.add_argument(
        "--frame-chunk",
        type=int,
        default=None,
        help="Optional frame chunk override for local encoder blocks and phase decoding.",
    )
    probes.add_argument(
        "--diameter-m",
        type=float,
        default=SUBARU_DIAMETER_M,
        help=f"Primary aperture diameter in metres (default: {SUBARU_DIAMETER_M}).",
    )
    probes.add_argument(
        "--subaperture-pitch-m",
        type=float,
        default=SUBARU_DIAMETER_M / 32.0,
        help="Projected subaperture pitch in metres (default: D / 32).",
    )
    probes.add_argument("--max-wind-mps", type=float, default=19.06, help="Fallback max wind speed in m/s (default: 19.06).")
    probes.add_argument("--seed", type=int, default=19, help="Random seed (default: 19).")
    probes.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cpu, mps, or cuda[:idx] (default: auto).",
    )

    render_paper = psfr_sub.add_parser(
        "render-paper",
        help="Render all 8 journal PDF/PNG static twins + 20 fps MP4 animations and optional web companion assets.",
    )
    render_paper.add_argument(
        "bundle_dir",
        type=Path,
        help="Probe bundle directory produced by 'ultimate-project psfr probes'.",
    )
    render_paper.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper_output/figures"),
        help="Directory to write 8 .pdf/.png static twins and .mp4 animations (default: paper_output/figures).",
    )
    render_paper.add_argument(
        "--companion-dir",
        type=Path,
        default=None,
        help="Optional directory to export JSON + WebP/PNG web companion bundle (e.g. paper_companion/public/bundle).",
    )
    render_paper.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Static figure raster resolution in DPI at 7.1 in width (default: 300).",
    )
    render_paper.add_argument(
        "--fps",
        type=int,
        default=20,
        help="Animation frame rate in frames per second (default: 20).",
    )
    render_paper.add_argument(
        "--video-dpi",
        type=int,
        default=200,
        help="Animation frame raster resolution in DPI (default: 200).",
    )
    render_paper.add_argument(
        "--max-video-frames",
        type=int,
        default=None,
        help="Optional upper bound on rendered animation frames per figure for quick previews.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level subcommand CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="ultimate-project",
        description="Shack-Hartmann wavefront sensor reconstruction, evaluation, and closed-loop PSFR.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    _configure_train_parser(
        subparsers.add_parser("train", help="Train a ViT or U-Net wavefront reconstructor.")
    )
    _configure_eval_parser(
        subparsers.add_parser("eval", help="Evaluate a ViT or U-Net wavefront reconstructor.")
    )
    _configure_lr_range_parser(
        subparsers.add_parser("lr-range", help="Run exponential learning-rate range finder.")
    )
    _configure_sobol_sweep_parser(
        subparsers.add_parser("sobol-sweep", help="Run 3D scrambled Sobol hyperparameter sweep.")
    )
    _configure_psfr_parser(
        subparsers.add_parser("psfr", help="Closed-loop multi-frame PSF reconstruction workflows.")
    )
    return parser


def _validate_psfr_parsed_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Enforce post-parse validation rules for ``ultimate-project psfr`` subcommands."""
    if args.psfr_command == "compare-eval":
        eval_dirs = list(args.eval_dirs or [])
        if len(eval_dirs) < 2:
            parser.error("psfr compare-eval requires at least 2 evaluation directories")
        for d_path in eval_dirs:
            if not str(d_path).strip():
                parser.error("eval_dirs entries must be non-empty paths")
        if args.output_dir is None or not str(args.output_dir).strip():
            parser.error("--output-dir must be a non-empty path")
        if int(args.dpi) < 36:
            parser.error("--dpi must be >= 36")
        stripped_labels: list[str] | None = None
        if args.labels is not None:
            if len(args.labels) != len(eval_dirs):
                parser.error(
                    f"--labels count ({len(args.labels)}) must match eval_dirs count ({len(eval_dirs)})"
                )
            stripped_labels = []
            for raw_lbl in args.labels:
                lbl = str(raw_lbl).strip()
                if not lbl:
                    parser.error("--labels entries must be non-empty")
                if lbl.lower() in {"mean-psf", "mean_psf"}:
                    parser.error(f"--labels entry {lbl!r} collides with reserved 'mean-psf' reference")
                stripped_labels.append(lbl)
            if len(set(stripped_labels)) != len(stripped_labels):
                parser.error("--labels entries must be unique")
            args.labels = stripped_labels
        if args.ref is not None:
            ref_s = str(args.ref).strip()
            if not ref_s:
                parser.error("--ref must be non-empty when provided")
            dir_names = {d.name for d in eval_dirs}
            label_set = set(stripped_labels) if stripped_labels is not None else set()
            if ref_s.lower() not in {"mean-psf", "mean_psf"}:
                is_int_literal = (
                    ref_s.isdigit() or (len(ref_s) > 1 and ref_s[0] in "+-" and ref_s[1:].isdigit())
                )
                if is_int_literal and ref_s not in label_set and ref_s not in dir_names:
                    ref_idx = int(ref_s)
                    if not (0 <= ref_idx < len(eval_dirs)):
                        parser.error(
                            f"--ref index {ref_idx} out of range for {len(eval_dirs)} evaluation directories"
                        )
                else:
                    valid_refs = {str(i) for i in range(len(eval_dirs))} | dir_names | label_set
                    if ref_s not in valid_refs:
                        parser.error(
                            f"--ref {ref_s!r} does not match 'mean-psf', 0..{len(eval_dirs) - 1}, "
                            f"any label, or any evaluation directory name"
                        )
            args.ref = ref_s
        return

    if args.psfr_command == "index":
        if not math.isfinite(args.cadence_s) or args.cadence_s <= 0.0:
            parser.error("--cadence-s must be positive")
        if args.command_delay_steps < 0:
            parser.error("--command-delay-steps must be nonnegative")
        if args.modes is not None and args.modes < 1:
            parser.error("--modes must be positive")
        if args.num_workers < 1:
            parser.error("--num-workers must be positive")
    elif args.psfr_command == "pretrain":
        if args.eval_output_dir is not None and not args.eval_only:
            parser.error("--eval-output-dir requires --eval-only")
        if not math.isfinite(args.cadence_s) or args.cadence_s <= 0.0:
            parser.error("--cadence-s must be finite and positive")
        if args.max_wind_mps is not None and (not math.isfinite(args.max_wind_mps) or args.max_wind_mps < 0.0):
            parser.error("--max-wind-mps must be finite and nonnegative")
        if args.eval_only:
            if args.resume:
                parser.error("--eval-only and --resume are mutually exclusive")
            if args.sobol_summary is not None:
                parser.error("--eval-only and --sobol-summary are mutually exclusive")
            if args.val_manifest is None:
                parser.error("--val-manifest is required with --eval-only")
            if not args.checkpoint.is_file():
                parser.error(f"--eval-only requires an existing --checkpoint file: {args.checkpoint}")
            if args.frame_chunk is not None and args.frame_chunk < 1:
                parser.error("frame-chunk must be positive")
            if args.num_workers is not None and args.num_workers < 0:
                parser.error("--num-workers must be nonnegative")
            if args.max_targets < 1:
                parser.error("--max-targets must be positive")
            if args.val_windows_per_obs is not None and args.val_windows_per_obs < 1:
                parser.error("val-windows-per-obs must be positive")
            if args.subaperture_pitch_m is not None and (
                not math.isfinite(args.subaperture_pitch_m) or args.subaperture_pitch_m <= 0.0
            ):
                parser.error("subaperture-pitch-m must be positive")
            names = sorted(args.telemetry_source)
            if (
                len(set(names)) != len(names)
                or any(
                    not name.isidentifier()
                    or name in {"dm", "spots"}
                    or hasattr(torch.nn.ModuleDict(), name)
                    for name in names
                )
            ):
                parser.error("Telemetry source names must be distinct identifiers available as module names")
            if args.eval_output_dir is None:
                args.eval_output_dir = Path("psfr_pretrain_eval")
        else:
            if args.manifest is None:
                parser.error("manifest is required unless --eval-only is set")
            if args.subaperture_pitch_m is None:
                parser.error("--subaperture-pitch-m is required unless --eval-only is set")
            if not math.isfinite(args.subaperture_pitch_m) or args.subaperture_pitch_m <= 0.0:
                parser.error("--subaperture-pitch-m must be positive")
            if args.seed is None:
                args.seed = 19
            if args.epochs < 1 or args.max_targets < 1:
                parser.error("epochs and max-targets must be positive")
            if args.command_delay_steps < 0:
                parser.error("command-delay-steps must be nonnegative")
            if not 0 < args.mask_fraction < 1 or not 0 <= args.source_dropout <= 1:
                parser.error("Use 0 < mask-fraction < 1 and 0 <= source-dropout <= 1")
            if args.grad_accum is not None and args.grad_accum < 1:
                parser.error("grad-accum must be positive")
            if args.frame_chunk is not None and args.frame_chunk < 1:
                parser.error("frame-chunk must be positive")
            if args.num_registers is not None and args.num_registers < 1:
                parser.error("num-registers must be positive")
            if args.num_workers is not None and args.num_workers < 0:
                parser.error("num-workers must be nonnegative")
            if args.val_windows_per_obs is not None and args.val_windows_per_obs < 1:
                parser.error("val-windows-per-obs must be positive")
            if args.save_every_steps < 0:
                parser.error("save-every-steps must be nonnegative")
            if args.val_every_steps < 0:
                parser.error("val-every-steps must be nonnegative")
            if args.max_steps is not None and args.max_steps < 1:
                parser.error("max-steps must be positive")
            args._explicit_lr = args.lr is not None
            args._explicit_beta1 = args.beta1 is not None
            args._explicit_weight_decay = args.weight_decay is not None
            if args.sobol_summary is None:
                if args.lr is None:
                    args.lr = 2e-4
                if args.beta1 is None:
                    args.beta1 = 0.9
                if args.weight_decay is None:
                    args.weight_decay = 0.05
            if args.beta1 is not None and not (math.isfinite(args.beta1) and 0.0 < args.beta1 < 1.0):
                parser.error("beta1 must be in (0, 1)")
            if not (math.isfinite(args.muon_momentum) and 0.0 < args.muon_momentum < 1.0):
                parser.error("muon-momentum must be in (0, 1)")
            if args.weight_decay is not None and not (math.isfinite(args.weight_decay) and args.weight_decay >= 0.0):
                parser.error("weight-decay must be nonnegative")
            if not (math.isfinite(args.clip_grad) and args.clip_grad >= 0.0):
                parser.error("clip-grad must be nonnegative")
            try:
                validate_psfr_schedule(
                    args.schedule,
                    lr=(args.lr if args.lr is not None else 2e-4),
                    warmup_fraction=args.warmup_fraction,
                    cooldown_fraction=args.cooldown_fraction,
                    min_lr_ratio=args.min_lr_ratio,
                    warn_on_cosine=False,
                )
            except ValueError as exc:
                parser.error(str(exc))
            names = sorted(args.telemetry_source)
            if (
                len(set(names)) != len(names)
                or any(
                    not name.isidentifier()
                    or name in {"dm", "spots"}
                    or hasattr(torch.nn.ModuleDict(), name)
                    for name in names
                )
            ):
                parser.error("Telemetry source names must be distinct identifiers available as module names")
            if args.checkpoint.exists() and not args.resume:
                parser.error("Checkpoint already exists. Choose a new path or use --resume.")
            try:
                ExposureConfig(
                    **{
                        k: v
                        for k, v in vars(args).items()
                        if k in ("dim", "heads", "encoder_pairs", "frame_chunk", "num_registers") and v is not None
                    },
                    encoder_attention=args.encoder_attention,
                )
            except ValueError as exc:
                parser.error(str(exc))
    elif args.psfr_command == "train":
        if args.resume and args.pretrained_encoder is not None:
            parser.error("--pretrained-encoder and --resume are mutually exclusive")
        if args.resume and args.branch_from is not None:
            parser.error("--resume and --branch-from are mutually exclusive")
        if args.branch_from is not None and args.pretrained_encoder is not None:
            parser.error("--branch-from and --pretrained-encoder are mutually exclusive")
        if args.epochs < 1:
            parser.error("epochs must be positive")
        if not math.isfinite(args.cadence_s) or args.cadence_s <= 0.0:
            parser.error("cadence-s must be positive")
        if args.command_delay_steps < 0:
            parser.error("command-delay-steps must be nonnegative")
        if not math.isfinite(args.encoder_lr_scale) or args.encoder_lr_scale <= 0.0:
            parser.error("encoder-lr-scale must be positive")
        if args.freeze_encoder_epochs < 0:
            parser.error("freeze-encoder-epochs must be nonnegative")
        if args.grad_accum is not None and args.grad_accum < 1:
            parser.error("grad-accum must be positive")
        if args.frame_chunk is not None and args.frame_chunk < 1:
            parser.error("frame-chunk must be positive")
        if args.num_registers is not None and args.num_registers < 1:
            parser.error("num-registers must be positive")
        if args.query_chunk < 1:
            parser.error("query-chunk must be positive")
        if args.num_workers is not None and args.num_workers < 0:
            parser.error("num-workers must be nonnegative")
        if args.val_windows_per_obs is not None and args.val_windows_per_obs < 1:
            parser.error("val-windows-per-obs must be positive")
        if args.save_every_steps < 0:
            parser.error("save-every-steps must be nonnegative")
        if args.val_every_steps < 0:
            parser.error("val-every-steps must be nonnegative")
        if args.max_steps is not None and args.max_steps < 1:
            parser.error("max-steps must be positive")
        args._explicit_lr = args.lr is not None
        args._explicit_beta1 = args.beta1 is not None
        args._explicit_weight_decay = args.weight_decay is not None
        if args.sobol_summary is None:
            if args.lr is None:
                args.lr = 2e-4
            if args.beta1 is None:
                args.beta1 = 0.9
            if args.weight_decay is None:
                args.weight_decay = 0.05
        if args.beta1 is not None and not (math.isfinite(args.beta1) and 0.0 < args.beta1 < 1.0):
            parser.error("beta1 must be in (0, 1)")
        if not (math.isfinite(args.muon_momentum) and 0.0 < args.muon_momentum < 1.0):
            parser.error("muon-momentum must be in (0, 1)")
        if args.weight_decay is not None and not (math.isfinite(args.weight_decay) and args.weight_decay >= 0.0):
            parser.error("weight-decay must be nonnegative")
        if not (math.isfinite(args.clip_grad) and args.clip_grad >= 0.0):
            parser.error("clip-grad must be nonnegative")
        weights = (args.phase_weight, args.shape_weight, args.flux_weight, args.consistency_weight)
        if any(not math.isfinite(w) or w < 0.0 for w in weights) or sum(weights) <= 0.0:
            parser.error("Loss weights must be finite, nonnegative, and not all zero")
        for opt_name, opt_val in (
            ("--veran-phase-anchor-weight", args.veran_phase_anchor_weight),
            ("--veran-fov-smooth-weight", args.veran_fov_smooth_weight),
        ):
            if not math.isfinite(opt_val) or opt_val < 0.0:
                parser.error(f"{opt_name} must be finite and nonnegative")
        val_q_token = str(args.val_queries).strip().lower()
        if val_q_token != "all":
            try:
                if int(val_q_token) < 1:
                    parser.error("--val-queries must be a positive integer or 'all'")
            except ValueError:
                parser.error("--val-queries must be a positive integer or 'all'")
        try:
            validate_psfr_schedule(
                args.schedule,
                lr=(args.lr if args.lr is not None else 2e-4),
                warmup_fraction=args.warmup_fraction,
                cooldown_fraction=args.cooldown_fraction,
                min_lr_ratio=args.min_lr_ratio,
                warn_on_cosine=False,
            )
            ExposureConfig(
                **{
                    k: v
                    for k, v in vars(args).items()
                    if k in ("dim", "decoder_dim", "heads", "encoder_pairs", "phase_depth", "psf_depth", "frame_chunk", "num_registers")
                    and v is not None
                },
                encoder_attention=args.encoder_attention,
                psf_use_commands=args.psf_use_commands,
                psf_head=args.psf_head,
            )
        except ValueError as exc:
            parser.error(str(exc))
        names = sorted(args.telemetry_source)
        if (
            len(set(names)) != len(names)
            or any(
                not name.isidentifier()
                or name in {"dm", "spots"}
                or hasattr(torch.nn.ModuleDict(), name)
                for name in names
            )
        ):
            parser.error("Telemetry source names must be distinct identifiers available as module names")
        if args.branch_from is not None and args.checkpoint.resolve() == args.branch_from.resolve():
            parser.error("--branch-from requires a new --checkpoint path distinct from the source checkpoint")
        if args.checkpoint.exists() and not args.resume:
            parser.error("Checkpoint already exists. Choose a new path or use --resume.")
    elif args.psfr_command == "profile":
        if args.steps < 1:
            parser.error("--steps must be positive")
        if args.profile_frames is None:
            args.profile_frames = 100 if args.cluster_profile else 2
        if not 1 <= args.profile_frames <= 100:
            parser.error("--profile-frames must be between 1 and 100")
        if args.frame_chunk is not None and args.frame_chunk < 1:
            parser.error("--frame-chunk must be positive")
        if args.num_registers is not None and args.num_registers < 1:
            parser.error("--num-registers must be positive")
        try:
            ExposureConfig(
                **(dict(frame_size=28, patch_grid=4, modes=8, stamp=8, fft_size=64) if args.cpu_smoke else {}),
                **{
                    k: v
                    for k, v in vars(args).items()
                    if k in ("dim", "decoder_dim", "heads", "encoder_pairs", "phase_depth", "psf_depth", "frame_chunk", "num_registers")
                    and v is not None
                },
                encoder_attention=args.encoder_attention,
                psf_use_commands=args.psf_use_commands,
                psf_head=args.psf_head,
            )
        except ValueError as exc:
            parser.error(str(exc))
    elif args.psfr_command == "eval":
        if args.checkpoint is None and not args.check_gt_propagation:
            parser.error("psfr eval requires --checkpoint unless --check-gt-propagation is specified")
        if args.query_chunk < 1:
            parser.error("--query-chunk must be positive")
        if args.frame_chunk is not None and args.frame_chunk < 1:
            parser.error("--frame-chunk must be positive")
        if not math.isfinite(args.cadence_s) or args.cadence_s <= 0.0:
            parser.error("--cadence-s must be positive")
        if args.command_delay_steps < 0:
            parser.error("--command-delay-steps must be nonnegative")
        if args.patch_grid < 1:
            parser.error("--patch-grid must be positive")
        if not math.isfinite(args.diameter_m) or args.diameter_m <= 0.0:
            parser.error("--diameter-m must be positive")
        if args.num_workers is not None and args.num_workers < 0:
            parser.error("--num-workers must be nonnegative")
    elif args.psfr_command == "calibrate-flux":
        if args.output is not None and bool(args.include_companions):
            parser.error("--output and --include-companions are mutually exclusive")
        if args.output is not None and args.output.resolve() == args.checkpoint.resolve():
            parser.error("--output must differ from --checkpoint")
        if args.max_exposures < 1:
            parser.error("--max-exposures must be >= 1")
        if args.num_fields < 1:
            parser.error("--num-fields must be >= 1")
        if args.chromatic_anchors < 0:
            parser.error("--chromatic-anchors must be >= 0")
        if not math.isfinite(args.ridge) or args.ridge < 0.0:
            parser.error("--ridge must be finite and >= 0.0")
        if args.num_workers < 0:
            parser.error("--num-workers must be >= 0")
        if args.frame_chunk < 1:
            parser.error("--frame-chunk must be >= 1")
    elif args.psfr_command == "probes":
        if not args.demo and args.exposure_dir is None and args.manifest is None:
            parser.error("psfr probes with --checkpoint requires --exposure-dir or --manifest")
        if args.frame_chunk is not None and args.frame_chunk < 1:
            parser.error("--frame-chunk must be positive")
        if args.max_stack_windows < 1:
            parser.error("--max-stack-windows must be positive")
        if not math.isfinite(args.diameter_m) or args.diameter_m <= 0.0:
            parser.error("--diameter-m must be positive")
        if not math.isfinite(args.subaperture_pitch_m) or args.subaperture_pitch_m <= 0.0:
            parser.error("--subaperture-pitch-m must be positive")
        if not math.isfinite(args.max_wind_mps) or args.max_wind_mps < 0.0:
            parser.error("--max-wind-mps must be nonnegative")
    elif args.psfr_command == "render-paper":
        if args.dpi < 72:
            parser.error("--dpi must be at least 72")
        if args.fps < 1:
            parser.error("--fps must be positive")
        if args.video_dpi < 72:
            parser.error("--video-dpi must be at least 72")
        if args.max_video_frames is not None and args.max_video_frames < 1:
            parser.error("--max-video-frames must be positive")
    elif args.psfr_command in ("lr-range", "sobol-sweep"):
        is_agg = args.psfr_command == "sobol-sweep" and bool(args.aggregate_only)
        is_recompute = args.psfr_command == "lr-range" and bool(args.recompute_only)
        if is_agg and args.trial_index is not None:
            parser.error("--aggregate-only and --trial-index are mutually exclusive")
        for opt_name, opt_val in (
            ("--veran-phase-anchor-weight", args.veran_phase_anchor_weight),
            ("--veran-fov-smooth-weight", args.veran_fov_smooth_weight),
        ):
            if not math.isfinite(opt_val) or opt_val < 0.0:
                parser.error(f"{opt_name} must be finite and nonnegative")
        if is_recompute:
            if args.manifest is not None:
                parser.error("psfr lr-range --recompute-only cannot be combined with a training manifest")
            if not (math.isfinite(args.lr_beta) and 0.0 < args.lr_beta < 1.0):
                parser.error("--lr-beta must be in (0, 1)")
        elif not is_agg:
            if args.manifest is None:
                parser.error(f"psfr {args.psfr_command} requires a training manifest CSV")
            if args.psfr_command == "sobol-sweep" and args.val_manifest is None:
                parser.error("psfr sobol-sweep requires --val-manifest unless --aggregate-only is specified")
            if not math.isfinite(args.cadence_s) or args.cadence_s <= 0.0:
                parser.error("--cadence-s must be positive")
            if args.command_delay_steps < 0:
                parser.error("--command-delay-steps must be nonnegative")
            if not math.isfinite(args.subaperture_pitch_m) or args.subaperture_pitch_m <= 0.0:
                parser.error("--subaperture-pitch-m must be positive")
            if not (0.0 < args.mask_fraction < 1.0 and 0.0 <= args.source_dropout <= 1.0):
                parser.error("Use 0 < mask-fraction < 1 and 0 <= source-dropout <= 1")
            if args.max_targets < 1:
                parser.error("--max-targets must be positive")
            if args.grad_accum is not None and args.grad_accum < 1:
                parser.error("--grad-accum must be positive")
            if args.frame_chunk is not None and args.frame_chunk < 1:
                parser.error("--frame-chunk must be positive")
            if args.query_chunk < 1:
                parser.error("--query-chunk must be positive")
            if args.num_workers is not None and args.num_workers < 0:
                parser.error("--num-workers must be nonnegative")
            if args.val_windows_per_obs is not None and args.val_windows_per_obs < 1:
                parser.error("--val-windows-per-obs must be positive")
            if not math.isfinite(args.clip_grad) or args.clip_grad < 0.0:
                parser.error("--clip-grad must be nonnegative")
            if not math.isfinite(args.encoder_lr_scale) or args.encoder_lr_scale <= 0.0:
                parser.error("--encoder-lr-scale must be positive")
            if args.freeze_encoder_epochs < 0:
                parser.error("--freeze-encoder-epochs must be nonnegative")
            if not (math.isfinite(args.muon_momentum) and 0.0 < args.muon_momentum < 1.0):
                parser.error("--muon-momentum must be in (0, 1)")
            if not math.isfinite(args.diverge_factor) or args.diverge_factor <= 1.0:
                parser.error("--diverge-factor must be > 1.0")
            if args.val_every < 0:
                parser.error("--val-every must be nonnegative")
            weights = (args.phase_weight, args.shape_weight, args.flux_weight, args.consistency_weight)
            if any(not math.isfinite(w) or w < 0.0 for w in weights) or sum(weights) <= 0.0:
                parser.error("Loss weights must be finite, nonnegative, and not all zero")
            val_q_token = str(args.val_queries).strip().lower()
            if val_q_token != "all":
                try:
                    if int(val_q_token) < 1:
                        parser.error("--val-queries must be a positive integer or 'all'")
                except ValueError:
                    parser.error("--val-queries must be a positive integer or 'all'")
            names = sorted(args.telemetry_source)
            if (
                len(set(names)) != len(names)
                or any(
                    not name.isidentifier()
                    or name in {"dm", "spots"}
                    or hasattr(torch.nn.ModuleDict(), name)
                    for name in names
                )
            ):
                parser.error("Telemetry source names must be distinct identifiers available as module names")
            try:
                cfg_keys = (
                    ("dim", "heads", "encoder_pairs", "frame_chunk", "num_registers")
                    if args.objective == "pretrain"
                    else ("dim", "decoder_dim", "heads", "encoder_pairs", "phase_depth", "psf_depth", "frame_chunk", "num_registers")
                )
                ExposureConfig(
                    **{k: v for k, v in vars(args).items() if k in cfg_keys and v is not None},
                    encoder_attention=args.encoder_attention,
                    psf_use_commands=args.psf_use_commands,
                    psf_head=(args.psf_head if args.objective == "supervised" else "pixel_softmax"),
                )
            except ValueError as exc:
                parser.error(str(exc))

            if args.psfr_command == "lr-range":
                if not (math.isfinite(args.lr_min) and math.isfinite(args.lr_max) and 0.0 < args.lr_min <= args.lr_max):
                    parser.error("Expected finite 0 < --lr-min <= --lr-max")
                if args.lr_test_steps < 1:
                    parser.error("--lr-test-steps must be positive")
                if not (math.isfinite(args.lr_beta) and 0.0 < args.lr_beta < 1.0):
                    parser.error("--lr-beta must be in (0, 1)")
                if not (math.isfinite(args.beta1) and 0.0 < args.beta1 < 1.0):
                    parser.error("--beta1 must be in (0, 1)")
                if not (math.isfinite(args.weight_decay) and args.weight_decay >= 0.0):
                    parser.error("--weight-decay must be nonnegative")
            else:
                if args.qr_draws < 1:
                    parser.error("--qr-draws must be positive")
                if args.sweep_steps < 1:
                    parser.error("--sweep-steps must be positive")
                if args.trial_index is not None and not (0 <= args.trial_index < args.qr_draws):
                    parser.error(f"--trial-index must satisfy 0 <= trial-index < qr-draws ({args.qr_draws})")
                if (args.qr_lr_min is None) != (args.qr_lr_max is None):
                    parser.error("Specify both --qr-lr-min and --qr-lr-max, or omit both")
                if args.qr_lr_min is not None and args.qr_lr_max is not None:
                    if not (
                        math.isfinite(args.qr_lr_min)
                        and math.isfinite(args.qr_lr_max)
                        and 0.0 < args.qr_lr_min <= args.qr_lr_max
                    ):
                        parser.error("Expected finite 0 < --qr-lr-min <= --qr-lr-max")
                if not (0.0 < args.qr_beta1_min < args.qr_beta1_max < 1.0):
                    parser.error("Expected 0 < --qr-beta1-min < --qr-beta1-max < 1")
                if not (
                    math.isfinite(args.qr_weight_decay_min)
                    and math.isfinite(args.qr_weight_decay_max)
                    and 0.0 < args.qr_weight_decay_min <= args.qr_weight_decay_max
                ):
                    parser.error("Expected finite 0 < --qr-weight-decay-min <= --qr-weight-decay-max")
                try:
                    validate_psfr_schedule(
                        args.schedule,
                        lr=1e-4,
                        warmup_fraction=args.warmup_fraction,
                        cooldown_fraction=args.cooldown_fraction,
                        min_lr_ratio=args.min_lr_ratio,
                        warn_on_cosine=False,
                    )
                except ValueError as exc:
                    parser.error(str(exc))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments and enforce subcommand validation rules."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "psfr":
        _validate_psfr_parsed_args(parser, args)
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
    return args.base_ch != 18


def _run_eval_cli(args: argparse.Namespace) -> dict:
    from ultimate_project.evaluation.runners import run_evaluation
    from ultimate_project.models import build_model
    from ultimate_project.optics.pupil import load_or_generate_pupil
    from ultimate_project.training.checkpoints import load_checkpoint
    from ultimate_project.training.distributed import resolve_device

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
        from ultimate_project.training.trainer import run_training

        run_training(args)
        return 0
    if args.command == "eval":
        _run_eval_cli(args)
        return 0
    if args.command == "lr-range":
        from ultimate_project.training.lr_search import run_lr_range_test

        run_lr_range_test(args)
        return 0
    if args.command == "sobol-sweep":
        from ultimate_project.training.lr_search import run_sobol_sweep

        run_sobol_sweep(args)
        return 0
    if args.command == "psfr":
        if getattr(args, "tb_logdir", None) is not None:
            from ultimate_project.training.psfr_telemetry import ensure_tensorboard_available

            ensure_tensorboard_available()
        if args.psfr_command == "index":
            from ultimate_project.data.specula import run_psfr_index

            run_psfr_index(args)
            return 0
        if args.psfr_command == "pretrain":
            if bool(getattr(args, "eval_only", False)):
                from ultimate_project.training.psfr_runners import run_psfr_pretrain_eval

                run_psfr_pretrain_eval(args)
            else:
                from ultimate_project.training.psfr_runners import run_psfr_pretrain

                run_psfr_pretrain(args)
            return 0
        if args.psfr_command == "train":
            from ultimate_project.training.psfr_runners import run_psfr_train

            run_psfr_train(args)
            return 0
        if args.psfr_command == "eval":
            from ultimate_project.evaluation.psfr_eval import run_psfr_eval

            run_psfr_eval(args)
            return 0
        if args.psfr_command == "compare-eval":
            from ultimate_project.evaluation.psfr_eval import run_psfr_compare_eval

            run_psfr_compare_eval(args)
            return 0
        if args.psfr_command == "calibrate-flux":
            from ultimate_project.training.psfr_runners import run_psfr_calibrate_flux

            run_psfr_calibrate_flux(args)
            return 0
        if args.psfr_command == "profile":
            from ultimate_project.training.psfr_runners import run_psfr_profile

            run_psfr_profile(args)
            return 0
        if args.psfr_command == "lr-range":
            from ultimate_project.training.psfr_sweep import run_psfr_lr_range

            run_psfr_lr_range(args)
            return 0
        if args.psfr_command == "sobol-sweep":
            from ultimate_project.training.psfr_sweep import run_psfr_sobol_sweep

            run_psfr_sobol_sweep(args)
            return 0
        if args.psfr_command == "probes":
            from ultimate_project.visualization.psfr_probes import run_psfr_probes

            run_psfr_probes(args)
            return 0
        if args.psfr_command == "render-paper":
            from ultimate_project.visualization.digital_paper import run_psfr_render_paper

            run_psfr_render_paper(args)
            return 0
        raise ValueError(f"Unknown psfr subcommand: {args.psfr_command!r}")

    raise ValueError(f"Unknown CLI command: {args.command!r}")


__all__ = [
    "NSUBAP_CHOICES",
    "PRECISION_CHOICES",
    "build_parser",
    "parse_args",
    "main",
]
