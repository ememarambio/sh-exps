"""Pretrain the shared telemetry encoder on SPECULA exposures listed in a CSV manifest."""

import argparse
import csv
import json
import math
import os
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from dev import app


def read_exposures(path, default_wind):
    records = []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if "exposure_dir" not in (reader.fieldnames or []):
            raise ValueError("The manifest needs an exposure_dir column")
        for row in reader:
            directory = (path.parent / row["exposure_dir"]).resolve()
            wind = row.get("max_wind_mps") or default_wind
            if wind is None or not math.isfinite(float(wind)) or float(wind) < 0:
                raise ValueError(f"Supply a finite nonnegative maximum wind speed for {directory}")
            records.append((directory, float(wind)))
    if not records:
        raise ValueError("Empty exposure manifest")
    return records


def exposure_frames(directory, pupil, cadence_s):
    frames = np.load(directory / "shwfs_frames.npy", mmap_mode="r")
    if frames.ndim != 3 or not len(frames):
        raise ValueError(f"Expected [T,H,W] detector electrons in {directory}")
    if not np.array_equal(np.load(directory / "pupil.npy"), pupil):
        raise ValueError(f"The registered pupil differs in {directory}")
    tick_path = directory / "time_ticks.npy"
    if tick_path.exists():
        ticks = np.load(tick_path).reshape(-1)
        if len(ticks) != len(frames) or not np.allclose(np.diff(ticks), cadence_s * 1e9, rtol=0, atol=0.5):
            raise ValueError(f"Frame times disagree with the configured cadence in {directory}")
    return torch.from_numpy(np.array(frames, dtype=np.float32, copy=True))[None]


def validate_command_timestamps(directory, frames, cadence_s, delay_steps=1):
    """Verify dm_command_time_ticks.npy precedes time_ticks.npy by delay_steps * cadence_s."""
    if delay_steps < 0:
        raise ValueError("command_delay_steps must be nonnegative")
    meta_path = directory / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if "applied_command_delay_steps" in meta and int(meta["applied_command_delay_steps"]) != delay_steps:
            raise ValueError(
                f"meta.json applied_command_delay_steps={meta['applied_command_delay_steps']} "
                f"disagrees with configured command_delay_steps={delay_steps} in {directory}"
            )
    cmd_tick_path = directory / "dm_command_time_ticks.npy"
    if not cmd_tick_path.exists():
        return
    cmd_ticks = np.load(cmd_tick_path).reshape(-1)
    if len(cmd_ticks) != frames or not np.isfinite(cmd_ticks).all():
        raise ValueError(f"Expected {frames} finite dm_command_time_ticks in {directory}")
    step_ns = cadence_s * 1e9
    if frames > 1 and not np.allclose(np.diff(cmd_ticks), step_ns, rtol=0, atol=0.5):
        raise ValueError(f"DM command times disagree with the configured cadence in {directory}")
    tick_path = directory / "time_ticks.npy"
    if tick_path.exists():
        ticks = np.load(tick_path).reshape(-1)
        if len(ticks) != frames or not np.isfinite(ticks).all():
            raise ValueError(f"Expected {frames} finite time_ticks in {directory}")
        expected_lag = delay_steps * step_ns
        if not np.allclose(ticks - cmd_ticks, expected_lag, rtol=0, atol=0.5):
            raise ValueError(
                f"dm_command_time_ticks disagrees with expected {delay_steps}-step ({expected_lag:.0f} ns) "
                f"delay relative to time_ticks in {directory}"
            )


def exposure_readings(directory, names, modes, frames, *, cadence_s=0.002, delay_steps=1):
    validate_command_timestamps(directory, frames, cadence_s, delay_steps=delay_steps)
    commands = np.load(directory / "dm_commands.npy", mmap_mode="r")
    if commands.shape != (frames, modes):
        raise ValueError(f"Expected one applied {modes}-mode command per detector frame in {directory}")
    readings = {"dm": (commands, None)}
    for name in names:
        path = directory / f"{name}.npz"
        if path.exists():
            with np.load(path) as data:
                values, times = data["values"], data["frame_positions"]
            if values.ndim != 2 or min(values.shape) < 1 or times.shape != (len(values),):
                raise ValueError(f"Expected values [readings, features] and frame_positions [readings] in {path}")
            if not np.isfinite(times).all():
                raise ValueError(f"Nonfinite acquisition times in {path}")
            readings[name] = (values, times)
    for name, (values, _) in readings.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite {name} measurements in {directory}")
    return readings


def training_scales(records, names, modes, *, cadence_s=0.002, delay_steps=1):
    squares, samples = {}, Counter()
    for directory, _ in records:
        frames = np.load(directory / "shwfs_frames.npy", mmap_mode="r").shape[0]
        for name, (values, _) in exposure_readings(
            directory, names, modes, frames, cadence_s=cadence_s, delay_steps=delay_steps
        ).items():
            if name in squares and squares[name].size != values.shape[1]:
                raise ValueError(f"Inconsistent feature count for {name} in {directory}")
            total = np.einsum("ij,ij->j", values, values, dtype=np.float64)
            squares[name] = squares.get(name, 0) + total
            samples[name] += len(values)
    missing = set(names).difference(samples)
    if missing:
        raise ValueError(f"No training readings for {sorted(missing)}")
    scales = {}
    for name, total in squares.items():
        rms = np.sqrt(total / samples[name])
        scales[name] = np.where(rms > 0, rms, 1.0).astype(np.float32)
    return scales


def batch_tensor(array, device):
    return torch.from_numpy(np.array(array, copy=True, dtype=np.float32)).unsqueeze(0).to(device)


def encoder_training_settings(settings):
    """Compare the parameters used by the pretrainer across checkpoint formats."""
    config = settings["config"].copy()
    # MultiMAE checkpoints contain the encoder and telemetry reconstruction heads.
    config.pop("phase_depth", None)
    config.pop("psf_depth", None)
    return {**settings, "config": config}


def partition_pretrainer_parameters(trainer):
    """Split hidden 2D Linear weights in encoder and pretrainer cross blocks for Muon vs AdamW."""
    blocks = (
        list(trainer.encoder.frame_blocks)
        + list(trainer.encoder.exchange_blocks)
        + [trainer.cross]
        + [head.cross for head in trainer.source_heads.values()]
    )
    matrices = []
    matrix_ids = set()
    for block in blocks:
        for layer in block.modules():
            if isinstance(layer, torch.nn.Linear) and layer.weight.requires_grad and layer.weight.ndim == 2:
                pid = id(layer.weight)
                if pid not in matrix_ids:
                    matrix_ids.add(pid)
                    matrices.append(layer.weight)
    remaining = [p for p in trainer.parameters() if p.requires_grad and id(p) not in matrix_ids]
    return matrices, remaining


def pretrainer_optimizers(trainer):
    """Use Muon for hidden transformer block matrices and AdamW for the remaining parameters."""
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError(
            "Pretraining requires PyTorch 2.7+ with torch.optim.Muon and match_rms_adamw"
        )
    matrices, remaining = partition_pretrainer_parameters(trainer)
    muon = torch.optim.Muon(
        matrices,
        lr=2e-4,
        momentum=0.95,
        weight_decay=0.05,
        adjust_lr_fn="match_rms_adamw",
    )
    adamw = torch.optim.AdamW(
        remaining,
        lr=2e-4,
        betas=(0.9, 0.95),
        weight_decay=0.05,
    )
    return muon, adamw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--encoder-attention", choices=("interleaved", "omega"), default="interleaved")
    parser.add_argument("--max-wind-mps", type=float, help="Fallback for rows without max_wind_mps")
    parser.add_argument("--subaperture-pitch-m", type=float, required=True)
    parser.add_argument("--cadence-s", type=float, default=0.002)
    parser.add_argument("--command-delay-steps", type=int, default=1,
                        help="Expected applied DM command lag relative to SHWFS timestamps in simulation steps")
    parser.add_argument("--mask-fraction", type=float, default=0.75)
    parser.add_argument("--source-dropout", type=float, default=0.15,
                        help="Probability of hiding an entire non-image source")
    parser.add_argument("--telemetry-source", action="append", default=[], metavar="NAME",
                        help="Optional vector source stored as NAME.npz per exposure (repeatable)")
    parser.add_argument("--max-targets", type=int, default=256)
    parser.add_argument("--dim", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--encoder-pairs", type=int, help="Number of complete frame/cross-frame pairs")
    parser.add_argument("--epochs", type=int, default=1, help="Total number of complete passes")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true", help="Resume at the last completed epoch")
    args = parser.parse_args()
    if args.epochs < 1 or args.max_targets < 1:
        parser.error("epochs and max-targets must be positive")
    if args.command_delay_steps < 0:
        parser.error("command-delay-steps must be nonnegative")
    if not 0 < args.mask_fraction < 1 or not 0 <= args.source_dropout <= 1:
        parser.error("Use 0 < mask-fraction < 1 and 0 <= source-dropout <= 1")
    names = sorted(args.telemetry_source)
    if (len(set(names)) != len(names) or
            any(not name.isidentifier() or name in {"dm", "spots"} or hasattr(torch.nn.ModuleDict(), name)
                for name in names)):
        parser.error("Telemetry source names must be distinct identifiers available as module names")
    if args.checkpoint.exists() and not args.resume:
        parser.error("Checkpoint already exists. Choose a new path or use --resume.")
    records = read_exposures(args.manifest, args.max_wind_mps)
    pupil = np.load(records[0][0] / "pupil.npy")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    _, definitions = app.run()
    overrides = {k: v for k, v in vars(args).items() if k in ("dim", "heads", "encoder_pairs") and v is not None}
    cfg = definitions["ExposureConfig"](**overrides, encoder_attention=args.encoder_attention)
    scales = training_scales(
        records, names, cfg.modes, cadence_s=args.cadence_s, delay_steps=args.command_delay_steps
    )
    adapters = {name: definitions["TelemetryAdapter"](len(scales[name]), cfg.dim, target_scale=scales[name])
                for name in names}
    science = definitions["PSFReconstructionTransformer"](pupil, cfg, telemetry_adapters=adapters)
    trainer = definitions["TubeMaskPretrainer"](science, command_scale=scales["dm"]).to(device).train()
    del science
    muon, adamw = pretrainer_optimizers(trainer)
    optimizers = (muon, adamw)
    settings = dict(objective="multimae-v1", config=asdict(cfg), pitch_m=args.subaperture_pitch_m,
                    cadence_s=args.cadence_s, command_delay_steps=args.command_delay_steps,
                    source_dropout=args.source_dropout,
                    telemetry_features={name: len(scales[name]) for name in names},
                    mask_fraction=args.mask_fraction, max_targets=args.max_targets, seed=args.seed,
                    exposures=[(str(path), wind) for path, wind in records])
    start_epoch = 0
    if args.resume:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if (encoder_training_settings(saved["settings"]) != encoder_training_settings(settings)
                or not torch.equal(saved["pretrainer"]["registered_pupil"], torch.as_tensor(pupil).float())):
            raise ValueError("Checkpoint and requested training configuration or pupil differ")
        saved_opts = saved.get("optimizers")
        if not isinstance(saved_opts, dict) or not {"muon", "adamw"}.issubset(saved_opts):
            raise ValueError(
                "Checkpoint is missing hybrid Muon/AdamW 'optimizers' states; "
                "legacy single-optimizer pretraining checkpoints are incompatible"
            )
        trainer.load_state_dict(saved["pretrainer"])
        muon.load_state_dict(saved_opts["muon"])
        adamw.load_state_dict(saved_opts["adamw"])
        start_epoch = saved["epoch"]
        del saved
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, args.epochs):
        order = torch.randperm(len(records), generator=torch.Generator().manual_seed(args.seed + epoch))
        totals, counts = Counter(), Counter()
        for index in order.tolist():
            path, speed = records[index]
            frames = exposure_frames(path, pupil, args.cadence_s).to(device)
            readings = exposure_readings(
                path, names, cfg.modes, frames.shape[1],
                cadence_s=args.cadence_s, delay_steps=args.command_delay_steps,
            )
            commands = batch_tensor(readings.pop("dm")[0], device)
            telemetry = {name: (batch_tensor(values, device), batch_tensor(times, device))
                         for name, (values, times) in readings.items()}
            seed = args.seed + epoch * len(records) + index
            generator = torch.Generator(device=device).manual_seed(seed)
            backend = nullcontext()
            if device.type == "cuda":
                from torch.nn.attention import SDPBackend, sdpa_kernel
                backend = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                                       SDPBackend.CUDNN_ATTENTION])
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            with backend, torch.autocast(device.type, dtype=torch.bfloat16,
                                        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
                result = trainer(frames, speed, dm_commands=commands, telemetry=telemetry,
                                 source_dropout=args.source_dropout, subaperture_pitch_m=args.subaperture_pitch_m,
                                 cadence_s=args.cadence_s, mask_fraction=args.mask_fraction,
                                 max_targets=args.max_targets, generator=generator)
            loss = result["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainer.parameters(), 1., error_if_nonfinite=True)
            for optimizer in optimizers:
                optimizer.step()
            for name, value in result["losses"].items():
                totals[name] += value.item()
                counts[name] += 1
        state = dict(
            epoch=epoch + 1,
            settings=settings,
            pretrainer=trainer.state_dict(),
            encoder=trainer.encoder.state_dict(),
            optimizers={"muon": muon.state_dict(), "adamw": adamw.state_dict()},
        )
        temporary = args.checkpoint.with_suffix(args.checkpoint.suffix + f".{os.getpid()}.tmp")
        torch.save(state, temporary)
        os.replace(temporary, args.checkpoint)
        metrics = ", ".join(f"{name}={totals[name] / counts[name]:.6g} ({counts[name]} exposures)"
                            for name in sorted(counts))
        print(f"Epoch {epoch + 1} masked reconstruction MSE: {metrics}", flush=True)


if __name__ == "__main__":
    main()
