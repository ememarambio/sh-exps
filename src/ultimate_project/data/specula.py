"""SPECULA closed-loop exposure manifest, telemetry readers, and command-lag guards."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


def read_exposures(path: Path | str, default_wind: float | None = None) -> list[tuple[Path, float]]:
    """Read exposure directories and maximum wind speeds (m/s) from a CSV manifest."""
    manifest_path = Path(path)
    records: list[tuple[Path, float]] = []
    with manifest_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if "exposure_dir" not in (reader.fieldnames or []):
            raise ValueError("The manifest needs an exposure_dir column")
        for row in reader:
            directory = (manifest_path.parent / row["exposure_dir"]).resolve()
            wind = row.get("max_wind_mps") or default_wind
            if wind is None or not math.isfinite(float(wind)) or float(wind) < 0:
                raise ValueError(f"Supply a finite nonnegative maximum wind speed for {directory}")
            records.append((directory, float(wind)))
    if not records:
        raise ValueError("Empty exposure manifest")
    return records


def exposure_frames(directory: Path | str, pupil: np.ndarray, cadence_s: float) -> torch.Tensor:
    """Load [1, T, H, W] float32 SHWFS electron frames and validate pupil and frame cadence."""
    exp_dir = Path(directory)
    frames = np.load(exp_dir / "shwfs_frames.npy", mmap_mode="r")
    if frames.ndim != 3 or not len(frames):
        raise ValueError(f"Expected [T,H,W] detector electrons in {exp_dir}")
    if not np.array_equal(np.load(exp_dir / "pupil.npy"), pupil):
        raise ValueError(f"The registered pupil differs in {exp_dir}")
    tick_path = exp_dir / "time_ticks.npy"
    if tick_path.exists():
        ticks = np.load(tick_path).reshape(-1)
        if len(ticks) != len(frames) or not np.allclose(np.diff(ticks), cadence_s * 1e9, rtol=0, atol=0.5):
            raise ValueError(f"Frame times disagree with the configured cadence in {exp_dir}")
    return torch.from_numpy(np.array(frames, dtype=np.float32, copy=True))[None]


def validate_command_timestamps(
    directory: Path | str,
    frames: int,
    cadence_s: float,
    delay_steps: int = 1,
) -> None:
    """Verify dm_command_time_ticks.npy precedes time_ticks.npy by delay_steps * cadence_s."""
    exp_dir = Path(directory)
    if delay_steps < 0:
        raise ValueError("command_delay_steps must be nonnegative")
    meta_path = exp_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if "applied_command_delay_steps" in meta and int(meta["applied_command_delay_steps"]) != delay_steps:
            raise ValueError(
                f"meta.json applied_command_delay_steps={meta['applied_command_delay_steps']} "
                f"disagrees with configured command_delay_steps={delay_steps} in {exp_dir}"
            )
    cmd_tick_path = exp_dir / "dm_command_time_ticks.npy"
    if not cmd_tick_path.exists():
        return
    cmd_ticks = np.load(cmd_tick_path).reshape(-1)
    if len(cmd_ticks) != frames or not np.isfinite(cmd_ticks).all():
        raise ValueError(f"Expected {frames} finite dm_command_time_ticks in {exp_dir}")
    step_ns = cadence_s * 1e9
    if frames > 1 and not np.allclose(np.diff(cmd_ticks), step_ns, rtol=0, atol=0.5):
        raise ValueError(f"DM command times disagree with the configured cadence in {exp_dir}")
    tick_path = exp_dir / "time_ticks.npy"
    if tick_path.exists():
        ticks = np.load(tick_path).reshape(-1)
        if len(ticks) != frames or not np.isfinite(ticks).all():
            raise ValueError(f"Expected {frames} finite time_ticks in {exp_dir}")
        expected_lag = delay_steps * step_ns
        if not np.allclose(ticks - cmd_ticks, expected_lag, rtol=0, atol=0.5):
            raise ValueError(
                f"dm_command_time_ticks disagrees with expected {delay_steps}-step ({expected_lag:.0f} ns) "
                f"delay relative to time_ticks in {exp_dir}"
            )


def exposure_readings(
    directory: Path | str,
    names: Sequence[str],
    modes: int,
    frames: int,
    *,
    cadence_s: float = 0.002,
    delay_steps: int = 1,
) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Load applied DM commands and optional auxiliary telemetry readings for an exposure."""
    exp_dir = Path(directory)
    validate_command_timestamps(exp_dir, frames, cadence_s, delay_steps=delay_steps)
    commands = np.load(exp_dir / "dm_commands.npy", mmap_mode="r")
    if commands.shape != (frames, modes):
        raise ValueError(f"Expected one applied {modes}-mode command per detector frame in {exp_dir}")
    readings: dict[str, tuple[np.ndarray, np.ndarray | None]] = {"dm": (commands, None)}
    for name in names:
        path = exp_dir / f"{name}.npz"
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
            raise ValueError(f"Nonfinite {name} measurements in {exp_dir}")
    return readings


def training_scales(
    records: Sequence[tuple[Path | str, float]],
    names: Sequence[str],
    modes: int,
    *,
    cadence_s: float = 0.002,
    delay_steps: int = 1,
) -> dict[str, np.ndarray]:
    """Compute per-feature float32 RMS normalization scales across training exposure records."""
    squares: dict[str, np.ndarray] = {}
    samples: Counter[str] = Counter()
    for directory, _ in records:
        exp_dir = Path(directory)
        frames = np.load(exp_dir / "shwfs_frames.npy", mmap_mode="r").shape[0]
        for name, (values, _) in exposure_readings(
            exp_dir, names, modes, frames, cadence_s=cadence_s, delay_steps=delay_steps
        ).items():
            if name in squares and squares[name].size != values.shape[1]:
                raise ValueError(f"Inconsistent feature count for {name} in {exp_dir}")
            total = np.einsum("ij,ij->j", values, values, dtype=np.float64)
            squares[name] = squares[name] + total if name in squares else total
            samples[name] += len(values)
    missing = set(names).difference(samples)
    if missing:
        raise ValueError(f"No training readings for {sorted(missing)}")
    scales: dict[str, np.ndarray] = {}
    for name, total in squares.items():
        rms = np.sqrt(total / samples[name])
        scales[name] = np.where(rms > 0, rms, 1.0).astype(np.float32)
    return scales


def batch_tensor(array: np.ndarray, device: torch.device | str) -> torch.Tensor:
    """Convert an unbatched numpy array into a [1, ...] float32 tensor on ``device``."""
    return torch.from_numpy(np.array(array, copy=True, dtype=np.float32)).unsqueeze(0).to(device)


def exposure_run_id(directory: Path | str) -> str | None:
    """Return the normalized ``meta.json['run_id']`` string for an exposure directory, or ``None`` if absent."""
    exp_dir = Path(directory)
    meta_path = exp_dir / "meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if "run_id" not in meta or meta["run_id"] is None:
        return None
    raw = meta["run_id"]
    if isinstance(raw, bool) or not str(raw).strip():
        raise ValueError(f"Invalid meta.json run_id={raw!r} in {exp_dir}")
    return str(raw).strip()


def _record_dir(entry: tuple[Path | str, float] | Path | str) -> Path:
    if isinstance(entry, tuple):
        return Path(entry[0]).resolve()
    return Path(entry).resolve()


def validate_disjoint_exposure_splits(
    train_records: Sequence[tuple[Path | str, float] | Path | str],
    val_records: Sequence[tuple[Path | str, float] | Path | str],
) -> None:
    """Verify training and validation exposure splits share neither resolved directories nor ``meta.json['run_id']``."""
    train_dirs = {_record_dir(item) for item in train_records}
    val_dirs = {_record_dir(item) for item in val_records}
    shared_dirs = sorted(str(p) for p in train_dirs.intersection(val_dirs))
    if shared_dirs:
        raise ValueError(
            f"Training and validation manifests share exposure directory path(s): {shared_dirs}"
        )

    train_run_ids = {rid for d in train_dirs if (rid := exposure_run_id(d)) is not None}
    val_run_ids = {rid for d in val_dirs if (rid := exposure_run_id(d)) is not None}
    shared_run_ids = sorted(train_run_ids.intersection(val_run_ids))
    if shared_run_ids:
        raise ValueError(
            f"Training and validation manifests share SPECULA meta.json run_id(s): {shared_run_ids}"
        )


__all__ = [
    "batch_tensor",
    "exposure_frames",
    "exposure_readings",
    "exposure_run_id",
    "read_exposures",
    "training_scales",
    "validate_command_timestamps",
    "validate_disjoint_exposure_splits",
]
