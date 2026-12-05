"""SPECULA closed-loop exposure manifest, telemetry readers, and command-lag guards."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Literal, Mapping, Sequence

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
    records: Sequence[tuple[Path | str, float] | Path | str],
    names: Sequence[str],
    modes: int,
    *,
    cadence_s: float = 0.002,
    delay_steps: int = 1,
) -> dict[str, np.ndarray]:
    """Compute per-feature float32 RMS normalization scales across training exposure records."""
    squares: dict[str, np.ndarray] = {}
    samples: Counter[str] = Counter()
    for entry in records:
        exp_dir = _record_dir(entry)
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


def _load_meta(exp_dir: Path) -> dict[str, object]:
    meta_path = exp_dir / "meta.json"
    if not meta_path.exists():
        return {}
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {meta_path}")
    return data


def _validate_pupil_array(pupil: np.ndarray | torch.Tensor) -> np.ndarray:
    arr = pupil.detach().cpu().numpy() if torch.is_tensor(pupil) else np.asarray(pupil)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or not np.isfinite(arr).all() or (arr < 0).any() or not (arr > 0).any():
        raise ValueError("Supply a finite nonnegative 2D pupil array with illuminated pixels")
    return arr


def read_supervised_exposures(
    path: Path | str,
    *,
    reject_long_psf: bool = True,
) -> list[Path]:
    """Read supervised exposure directories from a CSV manifest without requiring max_wind_mps."""
    manifest_path = Path(path)
    records: list[Path] = []
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if "exposure_dir" not in (reader.fieldnames or []):
            raise ValueError("The manifest needs an exposure_dir column")
        for row in reader:
            raw_dir = (row.get("exposure_dir") or "").strip()
            if not raw_dir:
                raise ValueError(f"Manifest {manifest_path} contains an empty exposure_dir entry")
            directory = (manifest_path.parent / raw_dir).resolve()
            if reject_long_psf:
                meta = _load_meta(directory)
                if meta.get("sample_kind") == "long_psf":
                    raise ValueError(
                        f"Exposure {directory} has meta.json sample_kind='long_psf', "
                        "which is excluded from supervised training and model evaluation"
                    )
            records.append(directory)
    if not records:
        raise ValueError("Empty exposure manifest")
    return records


def exposure_bands_nm(directory: Path | str) -> tuple[float, float]:
    """Return ``(j_wavelength_nm, k_wavelength_nm)`` for an exposure directory (default ``(1250.0, 2200.0)``)."""
    exp_dir = Path(directory)
    bands_path = exp_dir / "bands_nm.npy"
    raw_pair: tuple[object, object] | None = None
    if bands_path.exists():
        arr = np.load(bands_path).reshape(-1)
        if arr.size != 2:
            raise ValueError(f"Expected 2 wavelengths in {bands_path}, got shape {arr.shape}")
        raw_pair = (float(arr[0]), float(arr[1]))
    else:
        meta = _load_meta(exp_dir)
        raw_bands = meta.get("bands_nm")
        if isinstance(raw_bands, Mapping):
            lowered = {str(k).lower(): v for k, v in raw_bands.items()}
            if "j" not in lowered or "k" not in lowered:
                raise ValueError(f"Expected J and K keys in meta.json bands_nm for {exp_dir}")
            raw_pair = (lowered["j"], lowered["k"])
        elif isinstance(raw_bands, (list, tuple)):
            if len(raw_bands) != 2:
                raise ValueError(f"Expected 2 wavelengths in meta.json bands_nm for {exp_dir}")
            raw_pair = (raw_bands[0], raw_bands[1])
        elif raw_bands is not None:
            raise ValueError(f"Unsupported meta.json bands_nm={raw_bands!r} in {exp_dir}")

    if raw_pair is None:
        return (1250.0, 2200.0)
    j_raw, k_raw = raw_pair
    if isinstance(j_raw, bool) or isinstance(k_raw, bool):
        raise ValueError(f"Invalid boolean wavelength in {exp_dir}")
    j_nm = float(j_raw)  # type: ignore[arg-type]
    k_nm = float(k_raw)  # type: ignore[arg-type]
    if not (math.isfinite(j_nm) and math.isfinite(k_nm) and j_nm > 0.0 and k_nm > 0.0):
        raise ValueError(f"Wavelengths must be finite and positive in {exp_dir}")
    return (j_nm, k_nm)


def _validate_phase_metadata(meta: Mapping[str, object], exp_dir: Path) -> None:
    if "phase_wavelength_nm" in meta and meta["phase_wavelength_nm"] is not None:
        wl = meta["phase_wavelength_nm"]
        if isinstance(wl, bool) or not math.isclose(float(wl), 1250.0, rel_tol=0.0, abs_tol=1e-3):  # type: ignore[arg-type]
            raise ValueError(
                f"Expected residual_phase at 1250 nm in {exp_dir}, got {wl!r}"
            )
    if "phase_unit" in meta and meta["phase_unit"] is not None and meta["phase_unit"] != "rad":
        raise ValueError(f"Expected residual_phase in 'rad' in {exp_dir}, got {meta['phase_unit']!r}")


def training_phase_rms(
    records: Sequence[tuple[Path | str, float] | Path | str],
    pupil: np.ndarray | torch.Tensor,
) -> float:
    """Compute piston-removed illuminated residual phase RMS (1250 nm rad) in float64 across training exposures."""
    if not records:
        raise ValueError("Cannot estimate training_phase_rms from empty exposure records")
    pupil_arr = _validate_pupil_array(pupil)
    illuminated = pupil_arr > 0
    total_sq = 0.0
    total_count = 0

    for entry in records:
        exp_dir = _record_dir(entry)
        pupil_path = exp_dir / "pupil.npy"
        if pupil_path.exists() and not np.array_equal(np.load(pupil_path), pupil_arr):
            raise ValueError(f"The registered pupil differs in {exp_dir}")
        meta = _load_meta(exp_dir)
        _validate_phase_metadata(meta, exp_dir)

        phase = np.load(exp_dir / "residual_phase.npy", mmap_mode="r")
        if phase.ndim != 3 or len(phase) < 1 or phase.shape[1:] != pupil_arr.shape:
            raise ValueError(
                f"Expected [T, {pupil_arr.shape[0]}, {pupil_arr.shape[1]}] residual_phase in {exp_dir}"
            )
        if "n_frames" in meta and meta["n_frames"] is not None and int(meta["n_frames"]) != len(phase):  # type: ignore[arg-type]
            raise ValueError(
                f"meta.json n_frames={meta['n_frames']} disagrees with residual_phase length {len(phase)} in {exp_dir}"
            )
        illum = np.asarray(phase[:, illuminated], dtype=np.float64)
        if not np.isfinite(illum).all():
            raise ValueError(f"Nonfinite residual_phase over illuminated pupil in {exp_dir}")
        demeaned = illum - illum.mean(axis=-1, keepdims=True)
        total_sq += float(np.sum(demeaned * demeaned, dtype=np.float64))
        total_count += int(demeaned.size)

    rms = math.sqrt(total_sq / total_count)
    return float(rms) if rms > 0.0 else 1.0


def _validate_field_catalog(
    field_ids: np.ndarray,
    field_xy_arcsec: np.ndarray | None = None,
    exp_dir: Path | str | None = None,
) -> int:
    where_msg = f" in {exp_dir}" if exp_dir is not None else ""
    if field_ids.ndim != 1 or len(field_ids) < 1:
        raise ValueError(f"Expected 1D nonempty field_ids{where_msg}")
    if len(np.unique(field_ids)) != len(field_ids):
        raise ValueError(f"field_ids must be distinct{where_msg}")
    on_axis_rows = np.flatnonzero(field_ids == -1)
    if len(on_axis_rows) != 1:
        raise ValueError(f"Expected exactly one on-axis field_id == -1{where_msg}")
    on_axis_idx = int(on_axis_rows[0])
    if field_xy_arcsec is not None:
        if field_xy_arcsec.shape != (len(field_ids), 2) or not np.isfinite(field_xy_arcsec).all():
            raise ValueError(f"Expected finite [N, 2] field_xy_arcsec matching field_ids{where_msg}")
        if not np.allclose(field_xy_arcsec[on_axis_idx], 0.0, rtol=0.0, atol=1e-6):
            raise ValueError(
                f"On-axis field (field_id == -1) must lie within 1e-6 arcsec of (0, 0){where_msg}, "
                f"got {field_xy_arcsec[on_axis_idx].tolist()}"
            )
    return on_axis_idx


def sample_training_field_indices(
    field_ids: np.ndarray,
    num_fields: int = 16,
    *,
    generator: torch.Generator | None = None,
) -> np.ndarray:
    """Select the on-axis field (``field_ids == -1``) plus ``num_fields - 1`` uniform distinct off-axis fields."""
    if isinstance(num_fields, bool) or int(num_fields) < 1:
        raise ValueError("num_fields must be a positive integer")
    on_axis_idx = _validate_field_catalog(np.asarray(field_ids))
    k = min(int(num_fields), len(field_ids))
    if k == 1:
        return np.array([on_axis_idx], dtype=np.int64)
    off_axis = np.flatnonzero(np.asarray(field_ids) != -1).astype(np.int64)
    gen_device = generator.device if generator is not None else torch.device("cpu")
    perm = torch.randperm(len(off_axis), generator=generator, device=gen_device)[: k - 1].cpu().numpy()
    return np.concatenate(([on_axis_idx], off_axis[perm])).astype(np.int64)


def select_stratified_field_indices(
    field_ids: np.ndarray,
    field_xy_arcsec: np.ndarray,
    num_fields: int | str = 64,
) -> np.ndarray:
    """Deterministically select ``on_axis`` plus radially stratified off-axis fields up to ``'all'``."""
    ids_arr = np.asarray(field_ids)
    xy_arr = np.asarray(field_xy_arcsec, dtype=np.float64)
    on_axis_idx = _validate_field_catalog(ids_arr, xy_arr)

    if isinstance(num_fields, str):
        token = num_fields.strip().lower()
        if token == "all":
            k = len(ids_arr)
        else:
            try:
                k = int(token)
            except ValueError as exc:
                raise ValueError(
                    f"Unsupported query panel specification {num_fields!r}; expected positive int or 'all'"
                ) from exc
            if k < 1:
                raise ValueError("num_fields must be positive")
    elif isinstance(num_fields, int) and not isinstance(num_fields, bool) and num_fields >= 1:
        k = int(num_fields)
    else:
        raise ValueError(
            f"Unsupported query panel specification {num_fields!r}; expected positive int or 'all'"
        )

    off_axis = np.flatnonzero(ids_arr != -1).astype(np.int64)
    if k >= len(ids_arr):
        return np.concatenate(([on_axis_idx], off_axis)).astype(np.int64)
    if k == 1:
        return np.array([on_axis_idx], dtype=np.int64)

    m = k - 1
    xy_off = xy_arr[off_axis]
    radii = np.hypot(xy_off[:, 0], xy_off[:, 1])
    angles = np.arctan2(xy_off[:, 1], xy_off[:, 0])
    order = np.lexsort((off_axis, angles, np.round(radii, 9)))
    sorted_off = off_axis[order]
    n_off = len(sorted_off)
    if m == 1:
        chosen = sorted_off[[n_off // 2]]
    else:
        positions = np.floor(
            np.arange(m, dtype=np.float64) * float(n_off - 1) / float(m - 1) + 0.5
        ).astype(np.int64)
        chosen = sorted_off[positions]
    return np.concatenate(([on_axis_idx], chosen)).astype(np.int64)


def exposure_phase_and_psf_queries(
    directory: Path | str,
    pupil: np.ndarray | torch.Tensor,
    *,
    mode: Literal["train", "val"] = "train",
    num_fields: int | str | None = None,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    frames_expected: int | None = None,
    flux_atol: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memory-map residual phase and J/K PSF stamps, returning ``(phase_j_rad, queries, target_stamps)``."""
    from ultimate_project.training.psfr_losses import normalize_psf_stamps

    if mode not in ("train", "val"):
        raise ValueError(f"Unsupported query mode {mode!r}; expected 'train' or 'val'")
    exp_dir = Path(directory)
    pupil_arr = _validate_pupil_array(pupil)
    pupil_path = exp_dir / "pupil.npy"
    if pupil_path.exists() and not np.array_equal(np.load(pupil_path), pupil_arr):
        raise ValueError(f"The registered pupil differs in {exp_dir}")

    meta = _load_meta(exp_dir)
    _validate_phase_metadata(meta, exp_dir)

    phase_mmap = np.load(exp_dir / "residual_phase.npy", mmap_mode="r")
    if phase_mmap.ndim != 3 or len(phase_mmap) < 1 or phase_mmap.shape[1:] != pupil_arr.shape:
        raise ValueError(
            f"Expected [T, {pupil_arr.shape[0]}, {pupil_arr.shape[1]}] residual_phase in {exp_dir}"
        )
    n_frames = int(len(phase_mmap))
    if frames_expected is not None and n_frames != int(frames_expected):
        raise ValueError(
            f"residual_phase has {n_frames} frames, expected {frames_expected} in {exp_dir}"
        )
    if "n_frames" in meta and meta["n_frames"] is not None and int(meta["n_frames"]) != n_frames:  # type: ignore[arg-type]
        raise ValueError(
            f"meta.json n_frames={meta['n_frames']} disagrees with residual_phase length {n_frames} in {exp_dir}"
        )

    field_ids = np.load(exp_dir / "field_ids.npy")
    field_xy = np.load(exp_dir / "field_xy_arcsec.npy")
    _validate_field_catalog(field_ids, field_xy, exp_dir=exp_dir)

    if mode == "train":
        panel_spec = 16 if num_fields is None else num_fields
        if isinstance(panel_spec, (str, bool)):
            raise ValueError("Training mode num_fields must be a positive integer")
        selected = sample_training_field_indices(field_ids, int(panel_spec), generator=generator)
    else:
        panel_spec_val: int | str = 64 if num_fields is None else num_fields
        selected = select_stratified_field_indices(field_ids, field_xy, panel_spec_val)

    psf_j = np.load(exp_dir / "psf_j.npy", mmap_mode="r")
    psf_k = np.load(exp_dir / "psf_k.npy", mmap_mode="r")
    if (
        psf_j.ndim != 3
        or psf_k.shape != psf_j.shape
        or psf_j.shape[0] != len(field_ids)
        or psf_j.shape[1] != psf_j.shape[2]
        or psf_j.shape[1] < 1
    ):
        raise ValueError(f"Expected matching [N_fields, S, S] psf_j.npy and psf_k.npy in {exp_dir}")

    stamp_side = int(psf_j.shape[1])
    j_sel = np.asarray(psf_j[selected], dtype=np.float32)
    k_sel = np.asarray(psf_k[selected], dtype=np.float32)
    summed = np.empty((2 * len(selected), stamp_side, stamp_side), dtype=np.float32)
    summed[0::2] = j_sel
    summed[1::2] = k_sel
    stamps = normalize_psf_stamps(
        torch.from_numpy(summed).unsqueeze(0),
        n_frames=n_frames,
        flux_atol=flux_atol,
    ).to(device)

    j_nm, k_nm = exposure_bands_nm(exp_dir)
    xy_sel = np.asarray(field_xy[selected], dtype=np.float32)
    q_arr = np.empty((2 * len(selected), 3), dtype=np.float32)
    q_arr[0::2, :2] = xy_sel
    q_arr[1::2, :2] = xy_sel
    q_arr[0::2, 2] = float(j_nm)
    q_arr[1::2, 2] = float(k_nm)
    queries = torch.from_numpy(q_arr).unsqueeze(0).to(device)

    phase_arr = np.array(phase_mmap, dtype=np.float32, copy=True)
    if not np.isfinite(phase_arr[:, pupil_arr > 0]).all():
        raise ValueError(f"Nonfinite residual_phase over illuminated pupil in {exp_dir}")
    phase = torch.from_numpy(phase_arr).unsqueeze(0).to(device)
    return phase, queries, stamps


def _resolve_exposure_n_frames(exp_dir: Path, meta: Mapping[str, object]) -> int:
    candidates: list[int] = []
    if "n_frames" in meta and meta["n_frames"] is not None:
        raw_n = meta["n_frames"]
        if isinstance(raw_n, bool) or int(raw_n) < 1:  # type: ignore[arg-type]
            raise ValueError(f"Invalid meta.json n_frames={raw_n!r} in {exp_dir}")
        candidates.append(int(raw_n))  # type: ignore[arg-type]
    for fname in ("shwfs_frames.npy", "residual_phase.npy"):
        fpath = exp_dir / fname
        if fpath.exists():
            arr = np.load(fpath, mmap_mode="r")
            if arr.ndim != 3 or len(arr) < 1:
                raise ValueError(f"Expected 3D nonempty {fname} in {exp_dir}")
            candidates.append(int(len(arr)))
    if not candidates:
        raise ValueError(
            f"Cannot determine n_frames for {exp_dir}; supply meta.json['n_frames'], "
            "shwfs_frames.npy, or residual_phase.npy"
        )
    if len(set(candidates)) != 1:
        raise ValueError(f"Inconsistent frame counts {candidates} across files in {exp_dir}")
    return candidates[0]


def streaming_mean_psf_baseline(
    records: Sequence[tuple[Path | str, float] | Path | str],
    *,
    flux_atol: float = 1e-4,
    field_chunk: int = 256,
) -> np.ndarray:
    """Stream step-mean ``[N_fields, 2, S, S]`` J/K PSF baseline stamps in float64 across ``records``."""
    from ultimate_project.training.psfr_losses import normalize_psf_stamps

    if not records:
        raise ValueError("Cannot compute streaming_mean_psf_baseline from empty exposure records")
    if isinstance(field_chunk, bool) or int(field_chunk) < 1:
        raise ValueError("field_chunk must be a positive integer")
    chunk_size = int(field_chunk)

    ref_ids: np.ndarray | None = None
    ref_xy: np.ndarray | None = None
    accum: np.ndarray | None = None

    for entry in records:
        exp_dir = _record_dir(entry)
        meta = _load_meta(exp_dir)
        n_frames = _resolve_exposure_n_frames(exp_dir, meta)

        field_ids = np.load(exp_dir / "field_ids.npy")
        field_xy = np.load(exp_dir / "field_xy_arcsec.npy")
        _validate_field_catalog(field_ids, field_xy, exp_dir=exp_dir)

        if ref_ids is None:
            ref_ids = field_ids.copy()
            ref_xy = field_xy.copy()
        else:
            assert ref_xy is not None
            if not np.array_equal(field_ids, ref_ids) or not np.allclose(
                field_xy, ref_xy, rtol=0.0, atol=1e-6
            ):
                raise ValueError(f"Field grid mismatch across baseline exposures in {exp_dir}")

        psf_j = np.load(exp_dir / "psf_j.npy", mmap_mode="r")
        psf_k = np.load(exp_dir / "psf_k.npy", mmap_mode="r")
        if (
            psf_j.ndim != 3
            or psf_k.shape != psf_j.shape
            or psf_j.shape[0] != len(field_ids)
            or psf_j.shape[1] != psf_j.shape[2]
            or psf_j.shape[1] < 1
        ):
            raise ValueError(f"Expected matching [N_fields, S, S] psf_j.npy and psf_k.npy in {exp_dir}")

        side = int(psf_j.shape[1])
        if accum is None:
            accum = np.zeros((len(field_ids), 2, side, side), dtype=np.float64)
        elif accum.shape != (len(field_ids), 2, side, side):
            raise ValueError(f"PSF stamp shape mismatch across baseline exposures in {exp_dir}")

        for start in range(0, len(field_ids), chunk_size):
            stop = min(start + chunk_size, len(field_ids))
            j_norm = normalize_psf_stamps(
                torch.from_numpy(np.array(psf_j[start:stop], dtype=np.float64, copy=True)),
                n_frames=n_frames,
                flux_atol=flux_atol,
            ).numpy()
            k_norm = normalize_psf_stamps(
                torch.from_numpy(np.array(psf_k[start:stop], dtype=np.float64, copy=True)),
                n_frames=n_frames,
                flux_atol=flux_atol,
            ).numpy()
            accum[start:stop, 0] += j_norm
            accum[start:stop, 1] += k_norm

    assert accum is not None
    accum /= float(len(records))
    return accum


__all__ = [
    "batch_tensor",
    "exposure_bands_nm",
    "exposure_frames",
    "exposure_phase_and_psf_queries",
    "exposure_readings",
    "exposure_run_id",
    "read_exposures",
    "read_supervised_exposures",
    "sample_training_field_indices",
    "select_stratified_field_indices",
    "streaming_mean_psf_baseline",
    "training_phase_rms",
    "training_scales",
    "validate_command_timestamps",
    "validate_disjoint_exposure_splits",
]
