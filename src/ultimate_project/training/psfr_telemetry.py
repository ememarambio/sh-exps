"""Default-on training history JSONL and WSD probe snapshot telemetry for PSFR runners."""

from __future__ import annotations

from contextlib import AbstractContextManager
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from ultimate_project.data.specula import (
    ExposureLike,
    batch_tensor,
    exposure_bands_nm,
    exposure_field_catalog,
    exposure_frames,
    exposure_phase_and_psf_queries,
    exposure_readings,
    select_stratified_field_indices,
)
from ultimate_project.evaluation.psfr_eval import (
    build_stamp_grid_geometry,
    evaluate_phase_window,
    evaluate_psf_stamp_batch,
    resolve_exposure_pixel_scales_mas,
)
from ultimate_project.models import PSFReconstructionTransformer, TubeMaskPretrainer
from ultimate_project.models.densevit import LayerScale
from ultimate_project.models.psfr import (
    UnifiedVeranFieldPSFDecoder,
    VeranFieldPSFDecoder,
    illuminated_subapertures,
    select_rows,
)
from ultimate_project.optics.pupil import SUBARU_DIAMETER_M

LAYERSCALE_LOG_INTERVAL: int = 50
MAX_PROBE_SNAPSHOT_BYTES: int = 1 * 1024 * 1024
MAX_PROBES_DIR_BYTES: int = 25 * 1024 * 1024
PSFR_TB_FIGURE_DPI: int = 110
PSFR_TB_LOG10_EPS: float = 1e-12
SUPERVISED_PROBE_FIGURE_TAG: str = "probes/phase_psf_mtf"
PRETRAIN_PROBE_FIGURE_TAG: str = "probes/multimae_spots_and_dm"
PRETRAIN_EVAL_MODAL_FIGURE_TAG: str = "eval/dm_mode_rmse_nm"
EVAL_WIDEFIELD_FIGURE_TAG: str = "eval/widefield_wing_and_mtf"
EVAL_WIDEFIELD_10S_FIGURE_TAG: str = "eval/widefield_wing_and_mtf_10s"
EVAL_PROBE_10S_FIGURE_TAG: str = "eval/probe_10s_phase_psf_mtf"
EVAL_POLYCHROMATIC_IRCS_10S_FIGURE_TAG: str = "eval/polychromatic_ircs_10s"
EVAL_TURBULENCE_10S_FIGURE_TAG: str = "eval/turbulence_10s"

_TERTILE_STYLE_SPECS: tuple[tuple[str, str, float, float], ...] = (
    ("Weak", ":", 1.15, 0.65),
    ("Moderate", "--", 1.35, 0.82),
    ("Strong", "-", 1.75, 1.00),
)


def _resolve_widefield_passband_mask(
    payload: Mapping[str, Any],
    u_norm: np.ndarray,
) -> np.ndarray:
    """Return strict passband mask (``u <= 1.0``) for wide-field MTF frequency centers."""
    raw_mask = payload.get("mtf_passband_mask")
    if raw_mask is not None:
        mask_arr = np.asarray(raw_mask, dtype=bool).reshape(-1)
        if mask_arr.shape == u_norm.shape and bool(mask_arr.any()):
            return mask_arr
    inferred = (u_norm > 0.0) & (u_norm <= 1.0 + 1e-6)
    return inferred if bool(inferred.any()) else np.ones(u_norm.shape, dtype=bool)


def _resolve_widefield_bin_counts(
    opt_geom: Mapping[str, Any],
    payload: Mapping[str, Any],
    *,
    n_rad: int,
    n_mtf: int,
    u_norm: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Resolve ``radial_bin_counts`` and ``mtf_bin_counts`` from payload or matching ``StampGridGeometry``."""
    rad_counts: np.ndarray | None = None
    mtf_counts: np.ndarray | None = None

    raw_rad = payload.get("radial_bin_counts")
    if raw_rad is not None:
        arr_r = np.asarray(raw_rad, dtype=np.int64).reshape(-1)
        if arr_r.shape == (n_rad,) and bool((arr_r > 0).all()):
            rad_counts = arr_r

    raw_mtf = payload.get("mtf_bin_counts")
    if raw_mtf is not None:
        arr_m = np.asarray(raw_mtf, dtype=np.int64).reshape(-1)
        if arr_m.shape == (n_mtf,) and bool((arr_m > 0).all()):
            mtf_counts = arr_m

    if rad_counts is None or mtf_counts is None:
        try:
            geom = build_stamp_grid_geometry(
                int(opt_geom.get("stamp", 128)),
                pupil_diameter_px=int(opt_geom.get("pupil_diameter_px", 256)),
                fft_size=int(opt_geom.get("fft_size", 512)),
                patch_grid=int(opt_geom.get("patch_grid", 32)),
                core_radius_lam_d=float(opt_geom.get("core_radius_lam_d", 2.44)),
            )
        except Exception:
            geom = None
        if geom is not None:
            if rad_counts is None and geom.radial_bin_counts.shape == (n_rad,):
                rad_counts = geom.radial_bin_counts
            if mtf_counts is None:
                if geom.mtf_bin_counts.shape == (n_mtf,):
                    mtf_counts = geom.mtf_bin_counts
                elif (
                    n_mtf == int(geom.mtf_passband_mask.sum())
                    and u_norm.size == n_mtf
                    and float(np.max(u_norm)) <= 1.05
                ):
                    mtf_counts = geom.mtf_bin_counts[geom.mtf_passband_mask]

    return rad_counts, mtf_counts


def _resolve_tertile_splits(
    payload: Mapping[str, Any],
    n_obs: int,
) -> list[tuple[str, np.ndarray]] | None:
    """Return ``[(label, obs_indices), ...]`` Weak/Moderate/Strong tertiles when ``N_obs >= 3``."""
    if n_obs < 3 or "target_ho_openloop_rms_nm" not in payload:
        return None
    x_ho = np.asarray(payload["target_ho_openloop_rms_nm"], dtype=np.float64).reshape(-1)
    if x_ho.shape != (n_obs,) or not bool(np.isfinite(x_ho).all()):
        return None
    order = np.argsort(x_ho, kind="mergesort")
    splits = np.array_split(order, 3)
    if any(s.size == 0 for s in splits):
        return None
    return [
        ("Weak", splits[0]),
        ("Moderate", splits[1]),
        ("Strong", splits[2]),
    ]


def _legacy_unsplit_mtf_bin_counts(
    u_norm: np.ndarray,
    u_cut: float,
    num_mtf_bins: int = 16,
) -> np.ndarray:
    """Reconstruct legacy unsplit ``[0, u_cut]`` MTF bin counts for 9-key legacy polychromatic payloads."""
    u_flat = np.asarray(u_norm, dtype=np.float64).reshape(-1)
    cutoff = float(u_cut) + 1e-12
    pass_edges = np.linspace(0.0, float(u_cut), num_mtf_bins + 1, dtype=np.float64)
    pass_knots = [float(pass_edges[i]) for i in range(num_mtf_bins)] + [cutoff]
    knots: list[tuple[float, float]] = [
        (pass_knots[i], pass_knots[i + 1]) for i in range(num_mtf_bins)
    ]
    u_max = float(u_flat.max())
    du = float(u_cut) / float(num_mtf_bins)
    if u_max > cutoff:
        n_extra = int(math.ceil((u_max - float(u_cut)) / du))
        prev_knot = cutoff
        for j in range(n_extra):
            hi_nom = float(u_cut) + (j + 1) * du
            next_knot = max(hi_nom, u_max + 1e-9) if j == n_extra - 1 else hi_nom
            if next_knot > prev_knot:
                knots.append((prev_knot, next_knot))
                prev_knot = next_knot
    counts: list[int] = []
    for knot_lo, knot_hi in knots:
        cnt = int(((u_flat > knot_lo) & (u_flat <= knot_hi)).sum())
        if cnt > 0:
            counts.append(cnt)
    return np.asarray(counts, dtype=np.int64)


def _resolve_polychromatic_filter_counts_and_cutoffs(
    opt_geom: Mapping[str, Any],
    payload: Mapping[str, Any],
    filt_names: list[str],
    eff_wls: np.ndarray,
    px_scales: np.ndarray,
    rad_centers_mat: np.ndarray,
    mtf_centers_mat: np.ndarray,
) -> tuple[list[np.ndarray | None], list[np.ndarray | None], list[np.ndarray], list[float]]:
    """Resolve per-filter radial/MTF bin counts, strict passband masks, and ``u_cut = lambda_eff / lambda_min``."""
    from ultimate_project.evaluation.psfr_eval import analytical_pixel_scale_mas
    from ultimate_project.optics.ircs_filters import ircs_h_filter, ircs_j_filter, ircs_kp_filter

    diam_m = float(opt_geom.get("diameter_m", SUBARU_DIAMETER_M))
    stamp_side = int(opt_geom.get("stamp", 128))
    pup_px = int(opt_geom.get("pupil_diameter_px", 256))
    fft_sz = int(opt_geom.get("fft_size", 512))
    p_grid = int(opt_geom.get("patch_grid", 32))
    core_r = float(opt_geom.get("core_radius_lam_d", 2.44))

    bundled_filters = {
        "IRCS_J": ircs_j_filter(diameter_m=diam_m),
        "IRCS_H": ircs_h_filter(diameter_m=diam_m),
        "IRCS_Kp": ircs_kp_filter(diameter_m=diam_m),
    }

    n_filt = len(filt_names)
    raw_rad_cnt = (
        np.asarray(payload["polychromatic_radial_bin_counts_by_filter"], dtype=np.float64)
        if "polychromatic_radial_bin_counts_by_filter" in payload
        else None
    )
    raw_mtf_cnt = (
        np.asarray(payload["polychromatic_mtf_bin_counts_by_filter"], dtype=np.float64)
        if "polychromatic_mtf_bin_counts_by_filter" in payload
        else None
    )
    raw_pb = (
        np.asarray(payload["polychromatic_mtf_passband_mask_by_filter"], dtype=bool)
        if "polychromatic_mtf_passband_mask_by_filter" in payload
        else None
    )
    raw_cut = (
        np.asarray(payload["polychromatic_mtf_cutoff_u_norm"], dtype=np.float64).reshape(-1)
        if "polychromatic_mtf_cutoff_u_norm" in payload
        else None
    )

    rad_counts_list: list[np.ndarray | None] = []
    mtf_counts_list: list[np.ndarray | None] = []
    pb_masks_list: list[np.ndarray] = []
    u_cut_list: list[float] = []

    for f_idx, fname in enumerate(filt_names):
        rad_valid = np.isfinite(rad_centers_mat[f_idx])
        mtf_valid = np.isfinite(mtf_centers_mat[f_idx])
        n_r = int(rad_valid.sum())
        n_m = int(mtf_valid.sum())
        u_f = mtf_centers_mat[f_idx, mtf_valid]

        u_cut_f: float | None = None
        if raw_cut is not None and raw_cut.shape == (n_filt,) and math.isfinite(float(raw_cut[f_idx])) and float(raw_cut[f_idx]) > 0.0:
            u_cut_f = float(raw_cut[f_idx])
        elif fname in bundled_filters:
            bf = bundled_filters[fname]
            u_cut_f = float(bf.effective_wavelength_nm) / float(bf.wavelengths_nm[0].item())
        else:
            u_cut_f = 1.0

        r_cnt_f: np.ndarray | None = None
        if (
            raw_rad_cnt is not None
            and raw_rad_cnt.shape == rad_centers_mat.shape
            and bool(np.isfinite(raw_rad_cnt[f_idx, rad_valid]).all())
            and bool((raw_rad_cnt[f_idx, rad_valid] > 0.0).all())
        ):
            r_cnt_f = np.rint(raw_rad_cnt[f_idx, rad_valid]).astype(np.int64)

        m_cnt_f: np.ndarray | None = None
        if (
            raw_mtf_cnt is not None
            and raw_mtf_cnt.shape == mtf_centers_mat.shape
            and bool(np.isfinite(raw_mtf_cnt[f_idx, mtf_valid]).all())
            and bool((raw_mtf_cnt[f_idx, mtf_valid] > 0.0).all())
        ):
            m_cnt_f = np.rint(raw_mtf_cnt[f_idx, mtf_valid]).astype(np.int64)

        pb_f: np.ndarray | None = None
        if raw_pb is not None and raw_pb.shape == mtf_centers_mat.shape:
            cand_pb = raw_pb[f_idx, mtf_valid]
            if bool(cand_pb.any()):
                pb_f = cand_pb

        if r_cnt_f is None or m_cnt_f is None or pb_f is None:
            try:
                ref_px = analytical_pixel_scale_mas(
                    float(eff_wls[f_idx]),
                    pupil_diameter_px=pup_px,
                    fft_size=fft_sz,
                    diameter_m=diam_m,
                )
                scale_ld = (float(px_scales[f_idx]) / ref_px) * (float(pup_px) / float(fft_sz))
                rebuilt = build_stamp_grid_geometry(
                    stamp_side,
                    pupil_diameter_px=pup_px,
                    fft_size=fft_sz,
                    patch_grid=p_grid,
                    core_radius_lam_d=core_r,
                    scale_lam_d_per_px=scale_ld,
                    mtf_cutoff_u_norm=u_cut_f,
                )
            except Exception:
                rebuilt = None
            if rebuilt is not None:
                if r_cnt_f is None and rebuilt.radial_bin_counts.shape == (n_r,):
                    r_cnt_f = rebuilt.radial_bin_counts
                if m_cnt_f is None:
                    if rebuilt.mtf_bin_counts.shape == (n_m,):
                        m_cnt_f = rebuilt.mtf_bin_counts
                    else:
                        legacy_cnt = _legacy_unsplit_mtf_bin_counts(rebuilt.u_norm, float(u_cut_f))
                        if legacy_cnt.shape == (n_m,):
                            m_cnt_f = legacy_cnt
                if pb_f is None and rebuilt.mtf_passband_mask.shape == (n_m,) and bool(rebuilt.mtf_passband_mask.any()):
                    pb_f = rebuilt.mtf_passband_mask

        if pb_f is None:
            inferred_pb = (u_f > 0.0) & (u_f <= min(1.0, float(u_cut_f)) + 1e-6)
            pb_f = inferred_pb if bool(inferred_pb.any()) else np.ones((n_m,), dtype=bool)

        rad_counts_list.append(r_cnt_f)
        mtf_counts_list.append(m_cnt_f)
        pb_masks_list.append(pb_f)
        u_cut_list.append(float(u_cut_f))

    return rad_counts_list, mtf_counts_list, pb_masks_list, u_cut_list

_SUPERVISED_PROBE_SCALAR_KEYS: tuple[tuple[str, str], ...] = (
    ("probe/phase_rms_rad", "phase_rms_rad"),
    ("probe/veran_phase_rms_rad", "veran_phase_rms_rad"),
    ("probe/signed_piston_rad", "signed_piston_rad"),
    ("probe/hellinger_j", "hellinger_j"),
    ("probe/hellinger_k", "hellinger_k"),
    ("probe/flux_abs_error_j", "flux_abs_error_j"),
    ("probe/flux_abs_error_k", "flux_abs_error_k"),
    ("probe/radial_dex_core_j", "radial_dex_core_j"),
    ("probe/radial_dex_ao_control_j", "radial_dex_ao_control_j"),
    ("probe/radial_dex_super_nyquist_wings_j", "radial_dex_super_nyquist_wings_j"),
    ("probe/mtf_rel_error_passband_j", "mtf_rel_error_passband_j"),
)

_PRETRAIN_PROBE_SCALAR_KEYS: tuple[tuple[str, str], ...] = (
    ("probe/spots_mse", "spots_mse"),
    ("probe/dm_mse", "dm_mse"),
    ("probe/dm_dropout_mse", "dm_dropout_mse"),
    ("probe/tube_frames", "tube_frames"),
)


def companion_history_path(checkpoint_path: Path) -> Path:
    """Return sibling ``<stem>.history.jsonl`` path for ``checkpoint_path``."""
    stem = checkpoint_path.stem if checkpoint_path.suffix else checkpoint_path.name
    return checkpoint_path.with_name(f"{stem}.history.jsonl")


def companion_probes_dir(checkpoint_path: Path) -> Path:
    """Return sibling ``<stem>.probes`` directory path for ``checkpoint_path``."""
    stem = checkpoint_path.stem if checkpoint_path.suffix else checkpoint_path.name
    return checkpoint_path.with_name(f"{stem}.probes")


def _resolve_parent_telemetry_paths(branch_path: Path) -> tuple[Path | None, Path | None]:
    """Locate read-only parent ``(.history.jsonl, .probes)`` across ``.stable.pt`` / ``.best.pt`` companions."""
    candidates = [branch_path]
    stem = branch_path.stem if branch_path.suffix else branch_path.name
    for role_suffix in (".stable", ".best"):
        if stem.endswith(role_suffix) and len(stem) > len(role_suffix):
            base_stem = stem[: -len(role_suffix)]
            suffix = branch_path.suffix or ".pt"
            candidates.append(branch_path.with_name(f"{base_stem}{suffix}"))

    hist_found: Path | None = None
    probes_found: Path | None = None
    for cand in candidates:
        h_path = companion_history_path(cand)
        if hist_found is None and h_path.is_file():
            hist_found = h_path
        p_dir = companion_probes_dir(cand)
        if probes_found is None and p_dir.is_dir():
            probes_found = p_dir
    return hist_found, probes_found


def _parse_probe_step(path: Path) -> int | None:
    name = path.name
    if not (name.startswith("step_") and name.endswith(".npz")):
        return None
    token = name[len("step_") : -len(".npz")]
    if not token.isdigit():
        return None
    return int(token)


def _read_history_prefix(path: Path | None, start_global_step: int) -> list[dict[str, Any]]:
    if path is None or not path.is_file() or start_global_step <= 0:
        return []
    by_step: dict[int, dict[str, Any]] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        step = int(rec["global_step"])
        if step < start_global_step:
            by_step[step] = rec
    return [by_step[s] for s in sorted(by_step)]


def _atomic_write_history_lines(history_path: Path, records: list[dict[str, Any]]) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = history_path.with_name(f"{history_path.name}.{os.getpid()}.tmp")
    body = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in records)
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, history_path)


def _append_history_line(history_path: Path, record: Mapping[str, Any]) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(record), sort_keys=True, allow_nan=False) + "\n"
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()


def _prepare_history_and_probes(
    checkpoint_path: Path,
    *,
    start_global_step: int,
    resume: bool,
    branch_path: Path | None,
    probes_active: bool,
    incomplete_epoch_one_based: int | None = None,
) -> tuple[Path, Path]:
    """Initialize or truncate ``<stem>.history.jsonl`` and ``<stem>.probes/`` strictly to ``< start_global_step``."""
    history_path = companion_history_path(checkpoint_path)
    probes_dir = companion_probes_dir(checkpoint_path)

    def _sanitize_incomplete_epoch(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if incomplete_epoch_one_based is None:
            return records
        cleaned: list[dict[str, Any]] = []
        for rec in records:
            if int(rec.get("epoch", -1)) == int(incomplete_epoch_one_based):
                rec_copy = dict(rec)
                for stale_key in ("epoch_end", "horizon_end", "train_epoch_losses", "val_metrics"):
                    rec_copy.pop(stale_key, None)
                cleaned.append(rec_copy)
            else:
                cleaned.append(rec)
        return cleaned

    if resume:
        prefix = _sanitize_incomplete_epoch(_read_history_prefix(history_path, start_global_step))
        _atomic_write_history_lines(history_path, prefix)
        if probes_dir.is_dir():
            for p_file in list(probes_dir.glob("step_*.npz")):
                p_step = _parse_probe_step(p_file)
                if p_step is not None and p_step >= start_global_step:
                    p_file.unlink()
        if probes_active:
            probes_dir.mkdir(parents=True, exist_ok=True)
    elif branch_path is not None:
        parent_hist, parent_probes = _resolve_parent_telemetry_paths(branch_path)
        prefix = _sanitize_incomplete_epoch(_read_history_prefix(parent_hist, start_global_step))
        _atomic_write_history_lines(history_path, prefix)
        if probes_dir.is_dir():
            for p_file in list(probes_dir.glob("step_*.npz")):
                p_file.unlink()
        if probes_active:
            probes_dir.mkdir(parents=True, exist_ok=True)
            if parent_probes is not None and start_global_step > 0:
                for src_file in sorted(parent_probes.glob("step_*.npz")):
                    p_step = _parse_probe_step(src_file)
                    if p_step is not None and p_step < start_global_step:
                        shutil.copy2(src_file, probes_dir / src_file.name)
        elif probes_dir.is_dir() and not any(probes_dir.iterdir()):
            probes_dir.rmdir()
    else:
        _atomic_write_history_lines(history_path, [])
        if probes_dir.is_dir():
            for p_file in list(probes_dir.glob("step_*.npz")):
                p_file.unlink()
        if probes_active:
            probes_dir.mkdir(parents=True, exist_ok=True)
        elif probes_dir.is_dir() and not any(probes_dir.iterdir()):
            probes_dir.rmdir()

    return history_path, probes_dir


def build_probe_step_schedule(
    total_updates: int,
    warmup_steps: int,
    cooldown_start: int,
    *,
    max_warmup: int = 8,
    max_plateau: int = 6,
    max_cooldown: int = 10,
) -> tuple[int, ...]:
    """Select ``<= 24`` 0-based update steps: log-spaced warmup, sparse plateau, dense WSD cooldown."""
    if total_updates < 1:
        raise ValueError("total_updates must be positive")
    w_end = min(max(int(warmup_steps), 0), total_updates)
    c_start = min(max(int(cooldown_start), w_end), total_updates)

    chosen: set[int] = {0, total_updates - 1}
    if w_end > 0 and max_warmup > 0:
        n_w = min(max_warmup, w_end)
        geom = np.geomspace(1.0, float(w_end), num=n_w) - 1.0
        for val in geom:
            chosen.add(min(w_end - 1, max(0, int(round(float(val))))))
        chosen.add(0)
        chosen.add(w_end - 1)

    n_plat = c_start - w_end
    if n_plat > 0 and max_plateau > 0:
        n_p = min(max_plateau, n_plat)
        lin_p = np.linspace(float(w_end), float(c_start - 1), num=n_p)
        for val in lin_p:
            chosen.add(min(c_start - 1, max(w_end, int(round(float(val))))))
        chosen.add(c_start - 1)

    n_cool = total_updates - c_start
    if n_cool > 0 and max_cooldown > 0:
        n_c = min(max_cooldown, n_cool)
        lin_c = np.linspace(float(c_start), float(total_updates - 1), num=n_c)
        for val in lin_c:
            chosen.add(min(total_updates - 1, max(c_start, int(round(float(val))))))
        chosen.add(c_start)
        chosen.add(total_updates - 1)

    return tuple(sorted(chosen))


def _step_schedule_phase(
    step_idx: int,
    warmup_steps: int,
    cooldown_start: int,
    schedule: str = "wsd",
) -> str:
    if step_idx < warmup_steps:
        return "warmup"
    if schedule == "wsd":
        return "cooldown" if step_idx >= cooldown_start else "stable"
    return "cosine"


def compute_layerscale_rms(model: torch.nn.Module) -> dict[str, float]:
    """Compute float32 RMS of ``LayerScale.gamma`` gates overall and per architectural stage."""
    buckets: dict[str, list[torch.Tensor]] = {"all": []}
    for name, module in model.named_modules():
        if isinstance(module, LayerScale):
            g = module.gamma.detach().float().reshape(-1)
            buckets["all"].append(g)
            if name.startswith("encoder.") or ".encoder." in name:
                buckets.setdefault("encoder", []).append(g)
            elif name.startswith("phase_decoder.") or ".phase_decoder." in name:
                buckets.setdefault("phase_decoder", []).append(g)
            elif name.startswith("psf_decoder.") or ".psf_decoder." in name:
                buckets.setdefault("psf_decoder", []).append(g)
            else:
                buckets.setdefault("decoder", []).append(g)
    out: dict[str, float] = {}
    for key, tensors in sorted(buckets.items()):
        if tensors:
            cat = torch.cat(tensors)
            out[key] = float(torch.sqrt(torch.mean(cat * cat)).item())
    return out


def _atomic_save_probe_npz(probes_dir: Path, step_idx: int, payload: Mapping[str, Any]) -> Path:
    probes_dir.mkdir(parents=True, exist_ok=True)
    out_path = probes_dir / f"step_{step_idx:06d}.npz"
    tmp_path = probes_dir / f"step_{step_idx:06d}.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp_path, **payload)
    snap_bytes = tmp_path.stat().st_size
    if snap_bytes > MAX_PROBE_SNAPSHOT_BYTES:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Probe snapshot step_{step_idx:06d}.npz is {snap_bytes} bytes, exceeding 1 MB limit"
        )
    existing_other = sum(
        p.stat().st_size for p in probes_dir.glob("step_*.npz") if p.name != out_path.name
    )
    if existing_other + snap_bytes >= MAX_PROBES_DIR_BYTES:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Probe directory {probes_dir} would reach {existing_other + snap_bytes} bytes (>= 25 MB cap)"
        )
    os.replace(tmp_path, out_path)
    return out_path


def _load_exposure_inputs(
    path: ExposureLike,
    pupil: np.ndarray,
    names: list[str],
    modes: int,
    cadence_s: float,
    delay_steps: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    frames = exposure_frames(path, pupil, cadence_s).to(device)
    readings = exposure_readings(
        path,
        names,
        modes,
        frames.shape[1],
        cadence_s=cadence_s,
        delay_steps=delay_steps,
    )
    commands = batch_tensor(readings.pop("dm")[0], device)
    telemetry = {
        name: (batch_tensor(values, device), batch_tensor(times, device))
        for name, (values, times) in readings.items()
    }
    return frames, commands, telemetry


def _sdpa_backend_context(device: torch.device) -> AbstractContextManager[Any]:
    from ultimate_project.training import psfr_runners

    return psfr_runners._sdpa_backend_context(device)


@torch.inference_mode()
def _capture_supervised_probe(
    base_model: PSFReconstructionTransformer,
    probe_dir: ExposureLike,
    pupil: np.ndarray,
    names: list[str],
    modes: int,
    *,
    cadence_s: float,
    command_delay_steps: int,
    command_mode: str,
    step_idx: int,
    epoch_one_based: int,
    lr: float,
    schedule_phase: str,
    device: torch.device,
    use_bf16: bool | None = None,
    query_chunk: int = 256,
) -> dict[str, Any]:
    """Capture compact float16/float32 supervised phase, PSF, radial dex, and MTF probe arrays."""
    if use_bf16 is None:
        use_bf16 = device.type == "mps" or (
            device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
    was_training = base_model.training
    base_model.eval()
    try:
        with torch.random.fork_rng(devices=[]):
            frames, commands, telemetry = _load_exposure_inputs(
                probe_dir,
                pupil,
                names,
                modes,
                cadence_s,
                command_delay_steps,
                device,
            )
            if command_mode == "zero":
                commands = torch.zeros_like(commands)
            field_ids, field_xy = exposure_field_catalog(probe_dir)
            n_panel = min(16, len(field_ids))
            target_phase, queries, target_stamps = exposure_phase_and_psf_queries(
                probe_dir,
                pupil,
                mode="val",
                num_fields=n_panel,
                device=device,
                frames_expected=frames.shape[1],
            )
            sel_indices = select_stratified_field_indices(field_ids, field_xy, n_panel)
            is_veran_decoder = isinstance(base_model.psf_decoder, VeranFieldPSFDecoder)
            is_unified_decoder = isinstance(base_model.psf_decoder, UnifiedVeranFieldPSFDecoder)
            oa_phase: torch.Tensor | None = None
            with _sdpa_backend_context(device), torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                memory = base_model.encode(frames, commands, telemetry=telemetry)
                psf_parts: list[torch.Tensor] = []
                if is_unified_decoder:
                    phase_pred_opt: torch.Tensor | None = None
                    for q_chunk in queries.split(query_chunk, dim=1):
                        if phase_pred_opt is None and bool(
                            (q_chunk[..., :2].detach().abs() <= 1e-6).all(dim=-1).any(dim=1).all()
                        ):
                            psf_chunk, oa_chunk = base_model.psf_decoder(
                                memory, q_chunk, return_on_axis_phase=True
                            )
                            psf_parts.append(psf_chunk.float())
                            phase_pred_opt = oa_chunk.float()
                        else:
                            psf_parts.append(base_model.psf_decoder(memory, q_chunk).float())
                    phase_pred = (
                        base_model.decode_phase(memory).float()
                        if phase_pred_opt is None
                        else phase_pred_opt
                    )
                else:
                    phase_pred = base_model.decode_phase(memory).float()
                    for q_chunk in queries.split(query_chunk, dim=1):
                        if is_veran_decoder and oa_phase is None:
                            psf_chunk, parity_aux = base_model.psf_decoder(
                                memory, q_chunk, return_parity_aux=True
                            )
                            psf_parts.append(psf_chunk.float())
                            cand_oa = (
                                parity_aux.get("on_axis_phase")
                                if isinstance(parity_aux, Mapping)
                                else None
                            )
                            if cand_oa is not None and cand_oa.numel() > 0:
                                oa_phase = cand_oa.float()
                        else:
                            psf_parts.append(base_model.psf_decoder(memory, q_chunk).float())
            psf_pred = torch.cat(psf_parts, dim=1).float()
            phase_pred = phase_pred.float()

            bands_nm = exposure_bands_nm(probe_dir)
            cfg = base_model.cfg

            phase_pred_np = phase_pred[0].cpu().numpy()
            phase_true_np = target_phase[0].cpu().numpy()
            phase_stats = evaluate_phase_window(phase_pred_np, phase_true_np, pupil)
            veran_phase_rms_rad: float | None = None
            if is_unified_decoder:
                unified_rms_val = float(phase_stats["phase_rms_rad"])
                if math.isfinite(unified_rms_val):
                    veran_phase_rms_rad = unified_rms_val
            elif oa_phase is not None and oa_phase.numel() > 0:
                oa_eval = oa_phase.float()
                if tuple(oa_eval.shape[-2:]) != tuple(pupil.shape):
                    oa_eval = F.interpolate(
                        oa_eval, size=tuple(pupil.shape), mode="bilinear", align_corners=False
                    )
                veran_rms_val = float(
                    evaluate_phase_window(oa_eval[0].float().cpu().numpy(), phase_true_np, pupil)[
                        "phase_rms_rad"
                    ]
                )
                if math.isfinite(veran_rms_val):
                    veran_phase_rms_rad = veran_rms_val

            psf_pred_np = psf_pred[0].cpu().numpy().reshape(len(sel_indices), 2, cfg.stamp, cfg.stamp)
            psf_true_np = target_stamps[0].cpu().numpy().reshape(len(sel_indices), 2, cfg.stamp, cfg.stamp)
            j_mas, k_mas = resolve_exposure_pixel_scales_mas(
                probe_dir,
                bands_nm,
                pupil_diameter_px=int(pupil.shape[0]),
                fft_size=cfg.fft_size,
            )
            scales_pair = np.broadcast_to(
                np.array([j_mas, k_mas], dtype=np.float64)[None, :],
                (len(sel_indices), 2),
            ).reshape(-1)
            geom = build_stamp_grid_geometry(
                cfg.stamp,
                pupil_diameter_px=int(pupil.shape[0]),
                fft_size=cfg.fft_size,
                patch_grid=cfg.patch_grid,
            )
            batch_metrics = evaluate_psf_stamp_batch(
                psf_pred_np.reshape(-1, cfg.stamp, cfg.stamp),
                psf_true_np.reshape(-1, cfg.stamp, cfg.stamp),
                pixel_scales_mas=scales_pair,
                geometry=geom,
                pupil=pupil,
            )

            rad_dex = batch_metrics["radial_dex"].reshape(len(sel_indices), 2, -1)
            rad_pred = batch_metrics["radial_pred"].reshape(len(sel_indices), 2, -1)
            rad_true = batch_metrics["radial_true"].reshape(len(sel_indices), 2, -1)
            mtf_rel = batch_metrics["mtf_rel_error_curve"].reshape(len(sel_indices), 2, -1)
            mtf_pred = batch_metrics["mtf_pred_radial"].reshape(len(sel_indices), 2, -1)
            mtf_true = batch_metrics["mtf_true_radial"].reshape(len(sel_indices), 2, -1)
            hell_arr = np.asarray(batch_metrics["hellinger"]).reshape(len(sel_indices), 2)
            flux_err_arr = np.asarray(batch_metrics["flux_abs_error"]).reshape(len(sel_indices), 2)
            dex_core_arr = np.asarray(batch_metrics["radial_dex_core"]).reshape(len(sel_indices), 2)
            dex_ao_arr = np.asarray(batch_metrics["radial_dex_ao_control"]).reshape(len(sel_indices), 2)
            dex_wings_arr = np.asarray(batch_metrics["radial_dex_super_nyquist_wings"]).reshape(len(sel_indices), 2)
            mtf_err_arr = np.asarray(batch_metrics["mtf_rel_error"]).reshape(len(sel_indices), 2)

            from ultimate_project.optics.pupil import PUPIL_SUPPORT_EPS

            t_mid = phase_pred_np.shape[0] // 2
            illum = pupil > PUPIL_SUPPORT_EPS
            p_mid = phase_pred_np[t_mid].copy()
            t_mid_arr = phase_true_np[t_mid].copy()
            p_mid[illum] = p_mid[illum] - float(np.mean(p_mid[illum]))
            t_mid_arr[illum] = t_mid_arr[illum] - float(np.mean(t_mid_arr[illum]))
            p_mid[~illum] = 0.0
            t_mid_arr[~illum] = 0.0

            outer_slot = len(sel_indices) - 1
            panel_slots = [0, outer_slot] if len(sel_indices) > 1 else [0]
            payload: dict[str, Any] = {
                "probe_kind": np.asarray("supervised"),
                "global_step": np.int64(step_idx),
                "epoch": np.int64(epoch_one_based),
                "lr": np.float32(lr),
                "schedule_phase": np.asarray(schedule_phase),
                "bands_nm": np.asarray(bands_nm, dtype=np.float32),
                "panel_field_xy_arcsec": np.asarray(field_xy[sel_indices[panel_slots]], dtype=np.float32),
                "phase_rms_rad": np.float32(phase_stats["phase_rms_rad"]),
                "signed_piston_rad": np.float32(phase_stats["signed_piston_rad"]),
                "hellinger_j": np.float32(np.mean(hell_arr[:, 0])),
                "hellinger_k": np.float32(np.mean(hell_arr[:, 1])),
                "flux_abs_error_j": np.float32(np.mean(flux_err_arr[:, 0])),
                "flux_abs_error_k": np.float32(np.mean(flux_err_arr[:, 1])),
                "radial_dex_core_j": np.float32(np.mean(dex_core_arr[:, 0])),
                "radial_dex_ao_control_j": np.float32(np.mean(dex_ao_arr[:, 0])),
                "radial_dex_super_nyquist_wings_j": np.float32(np.mean(dex_wings_arr[:, 0])),
                "mtf_rel_error_passband_j": np.float32(np.mean(mtf_err_arr[:, 0])),
                "radial_bin_centers_lam_d": geom.radial_centers_lam_d.astype(np.float32),
                "radial_bin_counts": geom.radial_bin_counts,
                "radial_dex_j": rad_dex[:, 0, :].mean(axis=0).astype(np.float32),
                "radial_dex_k": rad_dex[:, 1, :].mean(axis=0).astype(np.float32),
                "radial_pred_on_axis_j": rad_pred[0, 0, :].astype(np.float32),
                "radial_true_on_axis_j": rad_true[0, 0, :].astype(np.float32),
                "mtf_bin_centers_u_norm": geom.mtf_centers_u_norm.astype(np.float32),
                "mtf_bin_counts": geom.mtf_bin_counts,
                "mtf_passband_mask": geom.mtf_passband_mask,
                "mtf_rel_error_j": mtf_rel[:, 0, :].mean(axis=0).astype(np.float32),
                "mtf_rel_error_k": mtf_rel[:, 1, :].mean(axis=0).astype(np.float32),
                "mtf_pred_on_axis_j": mtf_pred[0, 0, :].astype(np.float32),
                "mtf_true_on_axis_j": mtf_true[0, 0, :].astype(np.float32),
                "phase_pred_mid_j_rad": p_mid.astype(np.float16),
                "phase_true_mid_j_rad": t_mid_arr.astype(np.float16),
                "psf_pred_panel": psf_pred_np[panel_slots].astype(np.float32),
                "psf_true_panel": psf_true_np[panel_slots].astype(np.float32),
            }
            if veran_phase_rms_rad is not None:
                payload["veran_phase_rms_rad"] = np.float32(veran_phase_rms_rad)
            return payload
    finally:
        if was_training:
            base_model.train()


@torch.no_grad()
def _capture_pretrain_probe(
    base_trainer: TubeMaskPretrainer,
    probe_dir: ExposureLike,
    probe_wind: float,
    pupil: np.ndarray,
    names: list[str],
    modes: int,
    *,
    subaperture_pitch_m: float,
    cadence_s: float,
    command_delay_steps: int,
    mask_fraction: float,
    source_dropout: float,
    max_targets: int,
    seed: int,
    step_idx: int,
    epoch_one_based: int,
    lr: float,
    schedule_phase: str,
    device: torch.device,
) -> dict[str, Any]:
    """Capture compact float16 sinh-inverted electron spots, 100% DM dropout OPD, and masked MSEs."""
    was_training = base_trainer.training
    base_trainer.eval()
    try:
        with torch.random.fork_rng(devices=[]):
            frames, commands, telemetry = _load_exposure_inputs(
                probe_dir,
                pupil,
                names,
                modes,
                cadence_s,
                command_delay_steps,
                device,
            )
            gen = torch.Generator(device=device).manual_seed(seed + 9_000_007)
            result = base_trainer(
                frames,
                probe_wind,
                dm_commands=commands,
                telemetry=telemetry,
                source_dropout=source_dropout,
                subaperture_pitch_m=subaperture_pitch_m,
                cadence_s=cadence_s,
                mask_fraction=mask_fraction,
                max_targets=max_targets,
                generator=gen,
            )
            cfg = base_trainer.encoder.cfg
            time_len = int(frames.shape[1])
            t_mid = time_len // 2
            mask = result["mask"]
            vis_rows = result["visible_rows"]

            active = illuminated_subapertures(base_trainer.registered_pupil, cfg.patch_grid)
            vis_mid = mask.visible[0, t_mid]
            vis_grid = torch.zeros(cfg.patch_grid * cfg.patch_grid, dtype=torch.bool, device=device)
            vis_grid[vis_mid] = True
            hid_mid = active[~vis_grid[active]]

            timeline = torch.arange(time_len, device=device).unsqueeze(0)
            spots_per_frame = int(mask.visible.shape[2])
            ctx_vis: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            key_times = [timeline.repeat_interleave(spots_per_frame, 1)]
            dm_keep = vis_rows.get("dm")
            if dm_keep is not None and dm_keep.shape[1] > 0:
                key_times.append(select_rows(timeline, dm_keep).repeat_interleave(cfg.command_tokens, 1))
            for t_name, (vals, pos) in telemetry.items():
                keep_t = vis_rows.get(t_name)
                if keep_t is not None and keep_t.shape[1] > 0:
                    ts = select_rows(pos, keep_t)
                    key_times.append(ts)
                    ctx_vis[t_name] = (select_rows(vals, keep_t), ts)

            memory = base_trainer.encoder(
                frames,
                commands,
                mask.visible,
                command_rows=dm_keep,
                telemetry=ctx_vis,
            )
            keys, key_pos = base_trainer._build_memory_and_key_pos(memory)
            key_times_cat = torch.cat(key_times, dim=1)

            recon_frame = frames[0, t_mid].detach().float().clone()
            side = cfg.frame_size // cfg.patch_grid
            if hid_mid.numel() > 0:
                q_pos_table = base_trainer.query_position.get_pos(device=device, dtype=keys.dtype)[0]
                q_hid = q_pos_table[hid_mid].unsqueeze(0)
                t_hid = torch.full((1, int(hid_mid.numel())), t_mid, dtype=torch.long, device=device)
                pred_parts = []
                for q_c, t_c in zip(q_hid.split(256, dim=1), t_hid.split(256, dim=1)):
                    dec_c = base_trainer.cross(
                        q_c,
                        keys,
                        key_pos,
                        query_times=t_c,
                        key_times=key_times_cat,
                    )
                    pred_parts.append(base_trainer.readout(dec_c).float())
                pred_electrons = torch.sinh(torch.cat(pred_parts, dim=1)[0]).reshape(-1, side, side)
                for idx_local, patch_id in enumerate(hid_mid.tolist()):
                    py = (patch_id // cfg.patch_grid) * side
                    px = (patch_id % cfg.patch_grid) * side
                    recon_frame[py : py + side, px : px + side] = pred_electrons[idx_local]

            empty_cmd_rows = timeline[:, :0]
            key_times_nodm = [timeline.repeat_interleave(spots_per_frame, 1)]
            ctx_nodm: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for t_name, (vals, pos) in telemetry.items():
                key_times_nodm.append(pos)
                ctx_nodm[t_name] = (vals, pos)
            mem_nodm = base_trainer.encoder(
                frames,
                commands,
                mask.visible,
                command_rows=empty_cmd_rows,
                telemetry=ctx_nodm,
            )
            keys_nodm, key_pos_nodm = base_trainer._build_memory_and_key_pos(mem_nodm)
            kt_nodm_cat = torch.cat(key_times_nodm, dim=1)
            dm_norm_pred = base_trainer.source_heads["dm"](
                timeline,
                keys_nodm,
                key_pos_nodm,
                kt_nodm_cat,
            ).float()
            dm_dropout_mse = float(
                F.mse_loss(dm_norm_pred, commands.float() / base_trainer.command_scale).item()
            )
            dm_recon_opd = (dm_norm_pred * base_trainer.command_scale)[0].cpu().numpy()
            dm_true_opd = commands[0].detach().float().cpu().numpy()
            t_keep = min(time_len, 100)

            payload: dict[str, Any] = {
                "probe_kind": np.asarray("pretrain"),
                "global_step": np.int64(step_idx),
                "epoch": np.int64(epoch_one_based),
                "lr": np.float32(lr),
                "schedule_phase": np.asarray(schedule_phase),
                "tube_frames": np.int64(int(mask.tube_frames[0].item())),
                "spots_mse": np.float32(float(result["losses"]["spots"].item())),
                "dm_mse": np.float32(float(result["losses"].get("dm", torch.tensor(math.nan)).item())),
                "dm_dropout_mse": np.float32(dm_dropout_mse),
                "visible_spot_mask_mid": vis_grid.reshape(cfg.patch_grid, cfg.patch_grid).cpu().numpy().astype(np.uint8),
                "spot_frame_true_electrons": frames[0, t_mid].detach().float().cpu().numpy().astype(np.float16),
                "spot_frame_recon_electrons": recon_frame.cpu().numpy().astype(np.float16),
                "dm_true_opd_nm": dm_true_opd[:t_keep].astype(np.float16),
                "dm_recon_dropout_opd_nm": dm_recon_opd[:t_keep].astype(np.float16),
            }
            for src_name, src_loss in sorted(result["losses"].items()):
                if src_name not in {"spots", "dm"}:
                    payload[f"telemetry_{src_name}_mse"] = np.float32(float(src_loss.item()))
            return payload
    finally:
        if was_training:
            base_trainer.train()


def ensure_tensorboard_available() -> Any:
    """Import and return TensorBoard ``SummaryWriter`` or fail fast with ``ImportError``."""
    try:
        import tensorboard as _tb  # noqa: F401
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise ImportError(
            "TensorBoard logging requested via --tb-logdir, but 'tensorboard' is unavailable "
            "in this Python environment. Install 'tensorboard' or omit --tb-logdir."
        ) from exc
    return SummaryWriter


def resolve_psfr_purge_step(*, resume: bool, start_global_step: int) -> int | None:
    """Return ``int(start_global_step)`` strictly when resuming past step 0, else ``None``."""
    if isinstance(start_global_step, bool) or int(start_global_step) < 0:
        raise ValueError("start_global_step must be a nonnegative integer")
    step = int(start_global_step)
    if bool(resume) and step > 0:
        return step
    return None


def create_psfr_summary_writer(
    tb_logdir: str | os.PathLike[str] | None,
    *,
    is_rank_zero: bool = True,
    purge_step: int | None = None,
    resume: bool = False,
    start_global_step: int = 0,
) -> Any:
    """Lazily initialize a rank-0 ``SummaryWriter`` when ``tb_logdir`` is provided.

    All ranks check ``tensorboard`` availability so DDP workers fail fast together
    with ``ImportError`` if ``tensorboard`` is missing, while only rank 0 creates
    ``tb_logdir`` and opens event files. ``purge_step`` is passed to ``SummaryWriter``
    strictly when positive (never ``purge_step=0`` on fresh step-0 runs).
    """
    if tb_logdir is None:
        return None
    log_dir_str = os.fspath(tb_logdir)
    if not str(log_dir_str).strip():
        raise ValueError("tb_logdir must be a non-empty path")

    summary_writer_cls = ensure_tensorboard_available()

    if purge_step is not None:
        if isinstance(purge_step, bool) or int(purge_step) < 0:
            raise ValueError("purge_step must be a nonnegative integer")
        effective_purge: int | None = int(purge_step) if int(purge_step) > 0 else None
    else:
        effective_purge = resolve_psfr_purge_step(
            resume=resume,
            start_global_step=start_global_step,
        )

    if not is_rank_zero:
        return None

    os.makedirs(log_dir_str, exist_ok=True)
    if effective_purge is not None:
        return summary_writer_cls(log_dir=log_dir_str, purge_step=effective_purge)
    return summary_writer_cls(log_dir=log_dir_str)


def _default_mplconfigdir() -> str:
    uid_token = getattr(os, "getuid", os.getpid)()
    return str(Path(tempfile.gettempdir()) / f"mpl_psfr_tb_{uid_token}")


def _import_agg_figure_tools() -> tuple[Any, Any, Any, Any]:
    os.environ.setdefault("MPLCONFIGDIR", _default_mplconfigdir())
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import matplotlib.pyplot as plt

    return matplotlib, Figure, FigureCanvasAgg, plt


def _as_float32_array(arr: Any, *, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=65504.0, neginf=-65504.0).astype(
            np.float32, copy=False
        )
    if out.dtype != np.float32:
        raise TypeError(f"{name} could not be converted to float32")
    return out


def _scalar_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    arr = np.asarray(value)
    if arr.ndim != 0:
        if arr.size != 1:
            return None
        arr = arr.reshape(())
    raw_item = arr.item()
    if raw_item is None or isinstance(raw_item, bool):
        return None
    val = float(raw_item)
    return val if math.isfinite(val) else None


def extract_supervised_probe_scalars(probe: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite ``probe/*`` scalar metrics from a supervised WSD probe dict."""
    scalars: dict[str, float] = {}
    for tag, src_key in _SUPERVISED_PROBE_SCALAR_KEYS:
        if src_key in probe:
            val = _scalar_float_or_none(probe[src_key])
            if val is not None:
                scalars[tag] = val
    return scalars


def extract_pretrain_probe_scalars(probe: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite ``probe/*`` scalar metrics from a MultiMAE pretrain WSD probe dict."""
    scalars: dict[str, float] = {}
    for tag, src_key in _PRETRAIN_PROBE_SCALAR_KEYS:
        if src_key in probe:
            val = _scalar_float_or_none(probe[src_key])
            if val is not None:
                scalars[tag] = val
    for key in sorted(probe):
        if key.startswith("telemetry_") and key.endswith("_mse"):
            val = _scalar_float_or_none(probe[key])
            if val is not None:
                scalars[f"probe/{key}"] = val
    return scalars


def render_supervised_probe_figure(
    probe: Mapping[str, Any],
    *,
    dpi: int = PSFR_TB_FIGURE_DPI,
    suptitle_override: str | None = None,
    long_exposure_10s: bool = False,
) -> Any:
    """Render an ``Agg``-safe 2x3 Matplotlib figure for ``probes/phase_psf_mtf`` or ``eval/probe_10s_phase_psf_mtf``.

    Casts all ``float16`` arrays to ``float32``, clamps PSF intensities at
    ``eps = 1e-12`` before ``log10``, labels exact physical units (``1250 nm``,
    ``2200 nm``, ``rad``, ``0.5 lam/D``, ``D = 7.92223 m``, ``lam/D``, ``dex``,
    ``u/(D/lam)``), and closes the figure on error so no figure handles leak.
    """
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")

    phase_true = _as_float32_array(probe["phase_true_mid_j_rad"], name="phase_true_mid_j_rad")
    phase_pred = _as_float32_array(probe["phase_pred_mid_j_rad"], name="phase_pred_mid_j_rad")
    if phase_true.ndim != 2 or phase_pred.shape != phase_true.shape:
        raise ValueError(
            f"Expected matching 2D pupil phase maps, got {phase_true.shape} and {phase_pred.shape}"
        )
    phase_res = (phase_pred - phase_true).astype(np.float32, copy=False)

    psf_true = _as_float32_array(probe["psf_true_panel"], name="psf_true_panel")
    psf_pred = _as_float32_array(probe["psf_pred_panel"], name="psf_pred_panel")
    if (
        psf_true.ndim != 4
        or psf_pred.shape != psf_true.shape
        or psf_true.shape[0] < 1
        or psf_true.shape[1] < 2
    ):
        raise ValueError(
            f"Expected matching [K, 2, S, S] PSF panels, got {psf_true.shape} and {psf_pred.shape}"
        )

    r_lam_d = _as_float32_array(probe["radial_bin_centers_lam_d"], name="radial_bin_centers_lam_d")
    dex_j = _as_float32_array(probe["radial_dex_j"], name="radial_dex_j")
    dex_k = _as_float32_array(probe["radial_dex_k"], name="radial_dex_k")
    u_norm = _as_float32_array(probe["mtf_bin_centers_u_norm"], name="mtf_bin_centers_u_norm")
    mtf_true_j = _as_float32_array(probe["mtf_true_on_axis_j"], name="mtf_true_on_axis_j")
    mtf_pred_j = _as_float32_array(probe["mtf_pred_on_axis_j"], name="mtf_pred_on_axis_j")
    mtf_rel_j = _as_float32_array(probe["mtf_rel_error_j"], name="mtf_rel_error_j")
    if r_lam_d.ndim != 1 or dex_j.shape != r_lam_d.shape or dex_k.shape != r_lam_d.shape:
        raise ValueError("Radial dex arrays must be 1D with matching lengths")
    if u_norm.ndim != 1 or mtf_true_j.shape != u_norm.shape or mtf_pred_j.shape != u_norm.shape or mtf_rel_j.shape != u_norm.shape:
        raise ValueError("MTF radial arrays must be 1D with matching lengths")

    bands_nm = _as_float32_array(probe.get("bands_nm", [1250.0, 2200.0]), name="bands_nm").reshape(-1)
    j_nm = float(bands_nm[0]) if bands_nm.size >= 1 else 1250.0
    k_nm = float(bands_nm[1]) if bands_nm.size >= 2 else 2200.0

    field_xy = _as_float32_array(
        probe.get("panel_field_xy_arcsec", np.zeros((psf_true.shape[0], 2), dtype=np.float32)),
        name="panel_field_xy_arcsec",
    )
    step_idx = int(np.asarray(probe.get("global_step", 0)).item())
    epoch = int(np.asarray(probe.get("epoch", 1)).item())
    lr_val = _scalar_float_or_none(probe.get("lr", 0.0)) or 0.0
    sched_phase = str(np.asarray(probe.get("schedule_phase", "wsd")).item())
    phase_rms = _scalar_float_or_none(probe.get("phase_rms_rad", 0.0)) or 0.0
    veran_rms = (
        _scalar_float_or_none(probe["veran_phase_rms_rad"])
        if "veran_phase_rms_rad" in probe
        else None
    )
    hell_j = _scalar_float_or_none(probe.get("hellinger_j", 0.0)) or 0.0
    hell_k = _scalar_float_or_none(probe.get("hellinger_k", 0.0)) or 0.0
    mtf_err_j = _scalar_float_or_none(probe.get("mtf_rel_error_passband_j", 0.0)) or 0.0

    eps_f32 = np.float32(PSFR_TB_LOG10_EPS)
    psf_true_log10 = np.log10(np.maximum(psf_true, eps_f32)).astype(np.float32, copy=False)
    psf_pred_log10 = np.log10(np.maximum(psf_pred, eps_f32)).astype(np.float32, copy=False)

    n_slots = min(2, int(psf_true_log10.shape[0]))
    stamp_h, stamp_w = int(psf_true_log10.shape[2]), int(psf_true_log10.shape[3])
    psf_rows = [
        np.concatenate(
            [
                psf_true_log10[slot_i, 0],
                psf_pred_log10[slot_i, 0],
                psf_true_log10[slot_i, 1],
                psf_pred_log10[slot_i, 1],
            ],
            axis=1,
        )
        for slot_i in range(n_slots)
    ]
    psf_mosaic = np.concatenate(psf_rows, axis=0).astype(np.float32, copy=False)

    phase_vmax = max(
        float(np.percentile(np.abs(np.concatenate([phase_true.ravel(), phase_pred.ravel()])), 99.0)),
        1e-4,
    )
    res_vmax = max(float(np.percentile(np.abs(phase_res.ravel()), 99.0)), 1e-4)
    psf_vmax = float(np.max(psf_mosaic))
    psf_vmin = max(psf_vmax - 5.5, float(np.log10(PSFR_TB_LOG10_EPS)))
    if psf_vmax <= psf_vmin:
        psf_vmin = psf_vmax - 1.0

    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(12.0, 6.8), dpi=int(dpi), constrained_layout=True)
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 3)
        try:
            im_t = axes[0, 0].imshow(
                phase_true,
                cmap="RdBu_r",
                vmin=-phase_vmax,
                vmax=phase_vmax,
                origin="lower",
                interpolation="nearest",
            )
            axes[0, 0].set_title(f"Ground-Truth Phase ({j_nm:.0f} nm, rad)")
            axes[0, 0].set_xlabel("Pupil x (px)")
            axes[0, 0].set_ylabel("Pupil y (px)")
            fig.colorbar(im_t, ax=axes[0, 0], fraction=0.046, pad=0.03, label="Phase (rad)")

            im_p = axes[0, 1].imshow(
                phase_pred,
                cmap="RdBu_r",
                vmin=-phase_vmax,
                vmax=phase_vmax,
                origin="lower",
                interpolation="nearest",
            )
            axes[0, 1].set_title(f"PSFR Pred Phase ({j_nm:.0f} nm, rad)")
            axes[0, 1].set_xlabel("Pupil x (px)")
            axes[0, 1].set_ylabel("Pupil y (px)")
            fig.colorbar(im_p, ax=axes[0, 1], fraction=0.046, pad=0.03, label="Phase (rad)")

            im_r = axes[0, 2].imshow(
                phase_res,
                cmap="RdBu_r",
                vmin=-res_vmax,
                vmax=res_vmax,
                origin="lower",
                interpolation="nearest",
            )
            axes[0, 2].set_title(
                f"Phase Residual Pred - True ({j_nm:.0f} nm, RMS={phase_rms:.3f} rad)"
            )
            axes[0, 2].set_xlabel("Pupil x (px)")
            axes[0, 2].set_ylabel("Pupil y (px)")
            fig.colorbar(im_r, ax=axes[0, 2], fraction=0.046, pad=0.03, label="Residual (rad)")

            im_psf = axes[1, 0].imshow(
                psf_mosaic,
                cmap="magma",
                vmin=psf_vmin,
                vmax=psf_vmax,
                origin="lower",
                interpolation="nearest",
            )
            for col_sep in (1, 2, 3):
                axes[1, 0].axvline(col_sep * stamp_w - 0.5, color="#FFFFFF", linewidth=0.8, alpha=0.85)
            if n_slots > 1:
                axes[1, 0].axhline(stamp_h - 0.5, color="#FFFFFF", linewidth=0.8, alpha=0.85)
            axes[1, 0].set_xticks([0.5 * stamp_w, 1.5 * stamp_w, 2.5 * stamp_w, 3.5 * stamp_w])
            axes[1, 0].set_xticklabels(
                [
                    f"GT J\n({j_nm:.0f} nm)",
                    f"PSFR J\n({j_nm:.0f} nm)",
                    f"GT K\n({k_nm:.0f} nm)",
                    f"PSFR K\n({k_nm:.0f} nm)",
                ]
            )
            y_ticks = [(row_i + 0.5) * stamp_h for row_i in range(n_slots)]
            y_labels: list[str] = []
            for row_i in range(n_slots):
                role = "On-axis" if row_i == 0 else "Outer"
                if field_xy.ndim == 2 and row_i < field_xy.shape[0] and field_xy.shape[1] >= 2:
                    fx, fy = float(field_xy[row_i, 0]), float(field_xy[row_i, 1])
                    y_labels.append(f"{role}\n({fx:+.1f},{fy:+.1f})\"")
                else:
                    y_labels.append(role)
            axes[1, 0].set_yticks(y_ticks)
            axes[1, 0].set_yticklabels(y_labels)
            axes[1, 0].set_title(
                f"log10 J/K PSFs (0.5 lam/D, D={SUBARU_DIAMETER_M:.5f} m)"
            )
            axes[1, 0].set_xlabel("Band / Source (0.5 lam/D grid)")
            fig.colorbar(im_psf, ax=axes[1, 0], fraction=0.046, pad=0.03, label="log10 PSF (eps=1e-12)")

            axes[1, 1].plot(r_lam_d, dex_j, color="#193D51", linewidth=1.5, label=f"J ({j_nm:.0f} nm)")
            axes[1, 1].plot(r_lam_d, dex_k, color="#CF7970", linewidth=1.4, label=f"K ({k_nm:.0f} nm)")
            axes[1, 1].axvline(2.44, color="#697276", linestyle="--", linewidth=0.9, label="2.44 lam/D core")
            axes[1, 1].axvline(16.0, color="#5B4685", linestyle=":", linewidth=1.0, label="16.0 lam/D Nyquist")
            axes[1, 1].set_title("1D Radial PSF Wing Error (dex)")
            axes[1, 1].set_xlabel("Angular radius (lam/D)")
            axes[1, 1].set_ylabel("Radial error (dex)")
            axes[1, 1].grid(True, alpha=0.25, linewidth=0.5)
            axes[1, 1].legend(loc="upper right", frameon=False)

            probe_rad_counts, probe_mtf_counts = _resolve_widefield_bin_counts(
                {},
                probe,
                n_rad=int(r_lam_d.shape[0]),
                n_mtf=int(u_norm.shape[0]),
                u_norm=u_norm,
            )
            if probe_rad_counts is not None:
                ax_r_cnt = axes[1, 1].twinx()
                ax_r_cnt.set_yscale("log")
                ax_r_cnt.step(
                    r_lam_d,
                    probe_rad_counts,
                    where="mid",
                    color="#8A9BA8",
                    linewidth=0.8,
                    alpha=0.45,
                )
                ax_r_cnt.fill_between(
                    r_lam_d,
                    0.8,
                    probe_rad_counts,
                    step="mid",
                    color="#8A9BA8",
                    alpha=0.14,
                )
                ax_r_cnt.set_ylim(0.8, max(2500.0, float(np.max(probe_rad_counts)) * 1.5))
                ax_r_cnt.set_ylabel("N_px(r)", color="#697276", fontsize=7.0)
                ax_r_cnt.tick_params(axis="y", colors="#697276", labelsize=6.5)
                axes[1, 1].set_zorder(ax_r_cnt.get_zorder() + 1)
                axes[1, 1].patch.set_visible(False)

            pb_mask_probe = _resolve_widefield_passband_mask(probe, u_norm)
            u_pb = u_norm[pb_mask_probe]
            axes[1, 2].plot(
                u_pb,
                mtf_true_j[pb_mask_probe],
                color="#19272E",
                linewidth=1.5,
                label=f"GT MTF ({j_nm:.0f} nm)",
            )
            axes[1, 2].plot(
                u_pb,
                mtf_pred_j[pb_mask_probe],
                color="#48B0DA",
                linestyle="--",
                linewidth=1.5,
                label=f"PSFR MTF ({j_nm:.0f} nm)",
            )
            axes[1, 2].plot(
                u_pb,
                np.clip(mtf_rel_j[pb_mask_probe], 0.0, 1.5),
                color="#CF7970",
                linestyle=":",
                linewidth=1.2,
                label="|dMTF|/MTF (J)",
            )
            axes[1, 2].axvline(1.0, color="#697276", linestyle="--", linewidth=0.8)
            axes[1, 2].set_xlim(0.0, 1.05)
            axes[1, 2].set_ylim(-0.02, 1.08)
            axes[1, 2].set_title(f"Radial MTF (passband err={mtf_err_j:.3f})")
            axes[1, 2].set_xlabel("Spatial frequency u/(D/lam)")
            axes[1, 2].set_ylabel("MTF / relative error")
            axes[1, 2].grid(True, alpha=0.25, linewidth=0.5)
            axes[1, 2].legend(loc="upper right", frameon=False)
            if probe_mtf_counts is not None:
                mtf_cnt_pb = probe_mtf_counts[pb_mask_probe]
                ax_u_cnt = axes[1, 2].twinx()
                ax_u_cnt.set_yscale("log")
                ax_u_cnt.step(
                    u_pb,
                    mtf_cnt_pb,
                    where="mid",
                    color="#8A9BA8",
                    linewidth=0.8,
                    alpha=0.45,
                )
                ax_u_cnt.fill_between(
                    u_pb,
                    0.8,
                    mtf_cnt_pb,
                    step="mid",
                    color="#8A9BA8",
                    alpha=0.14,
                )
                ax_u_cnt.set_ylim(0.8, max(2500.0, float(np.max(mtf_cnt_pb)) * 1.5))
                ax_u_cnt.set_ylabel("N_uv(u)", color="#697276", fontsize=7.0)
                ax_u_cnt.tick_params(axis="y", colors="#697276", labelsize=6.5)
                axes[1, 2].set_zorder(ax_u_cnt.get_zorder() + 1)
                axes[1, 2].patch.set_visible(False)

            if suptitle_override is not None:
                suptitle = str(suptitle_override)
            elif long_exposure_10s:
                run_id_str = str(np.asarray(probe.get("run_id", "obs_0")).item())
                n_frames_10s = int(np.asarray(probe.get("n_frames", 0)).item())
                num_win_10s = int(np.asarray(probe.get("num_windows", 0)).item())
                dur_s = _scalar_float_or_none(probe.get("exposure_duration_s"))
                dur_label = f"{dur_s:.1f} s" if dur_s is not None else "10.0 s"
                if n_frames_10s > 0 and num_win_10s > 0:
                    stack_detail = f"{dur_label}, {n_frames_10s} frames/{num_win_10s} windows"
                elif n_frames_10s > 0:
                    stack_detail = f"{dur_label}, {n_frames_10s} frames"
                else:
                    stack_detail = dur_label
                suptitle = (
                    f"PSF-Reconstruction Transformer Long-Exposure Eval Probe ({stack_detail}) | "
                    f"run_id={run_id_str} (step {step_idx}) | "
                    f"Hellinger J/K={hell_j:.4f}/{hell_k:.4f} | Phase RMS={phase_rms:.3f} rad"
                )
                if veran_rms is not None:
                    suptitle += f" | R_coh RMS={veran_rms:.3f} rad"
            else:
                suptitle = (
                    "PSF-Reconstruction Transformer WSD Probe | "
                    f"step {step_idx} (epoch {epoch}, {sched_phase}, lr={lr_val:.2e}) | "
                    f"Hellinger J/K={hell_j:.4f}/{hell_k:.4f}"
                )
                if veran_rms is not None:
                    suptitle += f" | R_coh RMS={veran_rms:.3f} rad"
            fig.suptitle(
                suptitle,
                fontsize=9.0,
                fontweight="bold",
            )
            return fig
        except Exception:
            plt.close(fig)
            raise


def render_pretrain_probe_figure(
    probe: Mapping[str, Any],
    *,
    dpi: int = PSFR_TB_FIGURE_DPI,
) -> Any:
    """Render an ``Agg``-safe 2x2 Matplotlib figure for ``probes/multimae_spots_and_dm``.

    Casts all ``float16`` arrays to ``float32``, labels ``700 nm`` ``electrons``
    SHWFS detector frames and ``100%`` DM-dropout ``nm`` OPD spectrograms, and
    closes the figure on error so no figure handles leak.
    """
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")

    vis_mask = _as_float32_array(probe["visible_spot_mask_mid"], name="visible_spot_mask_mid")
    spot_true_e = _as_float32_array(probe["spot_frame_true_electrons"], name="spot_frame_true_electrons")
    spot_recon_e = _as_float32_array(probe["spot_frame_recon_electrons"], name="spot_frame_recon_electrons")
    dm_true_nm = _as_float32_array(probe["dm_true_opd_nm"], name="dm_true_opd_nm")
    dm_recon_nm = _as_float32_array(probe["dm_recon_dropout_opd_nm"], name="dm_recon_dropout_opd_nm")

    if vis_mask.ndim != 2:
        raise ValueError(f"Expected 2D visible_spot_mask_mid, got {vis_mask.shape}")
    if spot_true_e.ndim != 2 or spot_recon_e.shape != spot_true_e.shape:
        raise ValueError(
            f"Expected matching 2D spot frames in electrons, got {spot_true_e.shape} and {spot_recon_e.shape}"
        )
    if dm_true_nm.ndim != 2 or dm_recon_nm.shape != dm_true_nm.shape:
        raise ValueError(
            f"Expected matching 2D DM OPD arrays in nm, got {dm_true_nm.shape} and {dm_recon_nm.shape}"
        )

    step_idx = int(np.asarray(probe.get("global_step", 0)).item())
    epoch = int(np.asarray(probe.get("epoch", 1)).item())
    lr_val = _scalar_float_or_none(probe.get("lr", 0.0)) or 0.0
    sched_phase = str(np.asarray(probe.get("schedule_phase", "wsd")).item())
    tube_frames = int(np.asarray(probe.get("tube_frames", 1)).item())
    spots_mse = _scalar_float_or_none(probe.get("spots_mse", 0.0)) or 0.0
    dm_drop_mse = _scalar_float_or_none(probe.get("dm_dropout_mse", 0.0)) or 0.0

    spot_pair_asinh = np.arcsinh(
        np.concatenate([spot_true_e, spot_recon_e], axis=1)
    ).astype(np.float32, copy=False)
    spot_vmin = float(np.min(spot_pair_asinh))
    spot_vmax = float(np.max(spot_pair_asinh))
    if spot_vmax <= spot_vmin:
        spot_vmax = spot_vmin + 1.0

    dm_vmax = max(
        float(np.percentile(np.abs(np.concatenate([dm_true_nm.ravel(), dm_recon_nm.ravel()])), 99.0)),
        1e-4,
    )
    w_frame = int(spot_true_e.shape[1])

    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(10.5, 6.6), dpi=int(dpi), constrained_layout=True)
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 2)
        try:
            im_mask = axes[0, 0].imshow(
                vis_mask,
                cmap="Blues",
                vmin=0.0,
                vmax=1.0,
                origin="lower",
                interpolation="nearest",
            )
            axes[0, 0].set_title(f"Visible SHWFS Mask (700 nm, tube={tube_frames} frames)")
            axes[0, 0].set_xlabel("Subaperture x")
            axes[0, 0].set_ylabel("Subaperture y")
            fig.colorbar(im_mask, ax=axes[0, 0], fraction=0.046, pad=0.03, label="Visible (1=unmasked)")

            im_spots = axes[0, 1].imshow(
                spot_pair_asinh,
                cmap="viridis",
                vmin=spot_vmin,
                vmax=spot_vmax,
                origin="lower",
                interpolation="nearest",
            )
            axes[0, 1].axvline(w_frame - 0.5, color="#FFFFFF", linewidth=0.9, alpha=0.9)
            axes[0, 1].set_xticks([0.5 * w_frame, 1.5 * w_frame])
            axes[0, 1].set_xticklabels(
                ["Ground Truth\n(700 nm electrons)", "PSFR MultiMAE\n(sinh electrons)"]
            )
            axes[0, 1].set_ylabel("Detector y (px)")
            axes[0, 1].set_title(f"SHWFS Spots (700 nm, electrons, MSE={spots_mse:.4f})")
            fig.colorbar(
                im_spots,
                ax=axes[0, 1],
                fraction=0.046,
                pad=0.03,
                label="asinh(electrons) at 700 nm",
            )

            im_dm_t = axes[1, 0].imshow(
                dm_true_nm,
                cmap="RdBu_r",
                vmin=-dm_vmax,
                vmax=dm_vmax,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
            )
            axes[1, 0].set_title(f"Applied DM Commands GT ({dm_true_nm.shape[1]} modes, nm OPD)")
            axes[1, 0].set_xlabel("DM mode index")
            axes[1, 0].set_ylabel("Frame t")
            fig.colorbar(im_dm_t, ax=axes[1, 0], fraction=0.046, pad=0.03, label="OPD (nm)")

            im_dm_r = axes[1, 1].imshow(
                dm_recon_nm,
                cmap="RdBu_r",
                vmin=-dm_vmax,
                vmax=dm_vmax,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
            )
            axes[1, 1].set_title(
                f"100% DM-Dropout PSFR Recon (MSE={dm_drop_mse:.4f}, nm OPD)"
            )
            axes[1, 1].set_xlabel("DM mode index")
            axes[1, 1].set_ylabel("Frame t")
            fig.colorbar(im_dm_r, ax=axes[1, 1], fraction=0.046, pad=0.03, label="OPD (nm)")

            fig.suptitle(
                "TubeMaskPretrainer WSD Probe | "
                f"step {step_idx} (epoch {epoch}, {sched_phase}, lr={lr_val:.2e})",
                fontsize=9.0,
                fontweight="bold",
            )
            return fig
        except Exception:
            plt.close(fig)
            raise


def log_supervised_probe_to_tensorboard(
    writer: Any,
    probe: Mapping[str, Any],
    *,
    step_idx: int | None = None,
    dpi: int = PSFR_TB_FIGURE_DPI,
) -> None:
    """Log supervised WSD probe scalars and ``probes/phase_psf_mtf`` figure cleanly."""
    if writer is None:
        return
    step = int(np.asarray(probe["global_step"]).item()) if step_idx is None else int(step_idx)
    for tag, val in extract_supervised_probe_scalars(probe).items():
        writer.add_scalar(tag, float(val), global_step=step)
    _, _, _, plt = _import_agg_figure_tools()
    fig = render_supervised_probe_figure(probe, dpi=dpi)
    try:
        writer.add_figure(SUPERVISED_PROBE_FIGURE_TAG, fig, global_step=step, close=True)
    finally:
        plt.close(fig)


def log_pretrain_probe_to_tensorboard(
    writer: Any,
    probe: Mapping[str, Any],
    *,
    step_idx: int | None = None,
    dpi: int = PSFR_TB_FIGURE_DPI,
) -> None:
    """Log MultiMAE pretrain WSD probe scalars and ``probes/multimae_spots_and_dm`` figure cleanly."""
    if writer is None:
        return
    step = int(np.asarray(probe["global_step"]).item()) if step_idx is None else int(step_idx)
    for tag, val in extract_pretrain_probe_scalars(probe).items():
        writer.add_scalar(tag, float(val), global_step=step)
    _, _, _, plt = _import_agg_figure_tools()
    fig = render_pretrain_probe_figure(probe, dpi=dpi)
    try:
        writer.add_figure(PRETRAIN_PROBE_FIGURE_TAG, fig, global_step=step, close=True)
    finally:
        plt.close(fig)


def render_pretrain_eval_modal_figure(
    summary: Mapping[str, Any],
    *,
    dpi: int = PSFR_TB_FIGURE_DPI,
) -> Any:
    """Render an ``Agg``-safe log-scale modal RMSE spectrum for ``eval/dm_mode_rmse_nm``."""
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")

    cmd_scale = _as_float32_array(summary["command_scale_nm"], name="command_scale_nm").reshape(-1)
    mm_section = summary["multimae"]
    drop_section = summary["full_dm_dropout"]
    mm_rmse = _as_float32_array(mm_section["dm_mode_rmse_nm"], name="multimae.dm_mode_rmse_nm").reshape(-1)
    drop_rmse = _as_float32_array(
        drop_section["dm_mode_rmse_nm"], name="full_dm_dropout.dm_mode_rmse_nm"
    ).reshape(-1)
    n_modes = int(cmd_scale.shape[0])
    if mm_rmse.shape != (n_modes,) or drop_rmse.shape != (n_modes,):
        raise ValueError(
            f"Expected [M={n_modes}] modal RMSE vectors, got {mm_rmse.shape} and {drop_rmse.shape}"
        )

    mode_idx = np.arange(n_modes, dtype=np.int64)
    floor_nm = 1e-6
    scale_plot = np.maximum(np.nan_to_num(cmd_scale, nan=floor_nm), floor_nm)
    mm_plot = np.maximum(np.nan_to_num(mm_rmse, nan=floor_nm), floor_nm)
    drop_plot = np.maximum(np.nan_to_num(drop_rmse, nan=floor_nm), floor_nm)

    mm_rss = _scalar_float_or_none(mm_section.get("dm_total_wavefront_rmse_nm"))
    drop_rss = _scalar_float_or_none(drop_section.get("dm_total_wavefront_rmse_nm"))
    mm_label = (
        f"MultiMAE (RSS={mm_rss:.2f} nm)" if mm_rss is not None else "MultiMAE"
    )
    drop_label = (
        f"100% DM Dropout (RSS={drop_rss:.2f} nm)" if drop_rss is not None else "100% DM Dropout"
    )
    cfg = summary.get("config", {})
    attn_mode = str(cfg.get("encoder_attention", "interleaved"))
    num_regs = int(cfg.get("num_registers", 4))
    n_exp = int(summary.get("num_exposures", 0))

    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(9.0, 4.5), dpi=int(dpi), constrained_layout=True)
        FigureCanvasAgg(fig)
        ax = fig.subplots(1, 1)
        try:
            ax.semilogy(
                mode_idx,
                scale_plot,
                color="#697276",
                linestyle="--",
                linewidth=1.1,
                alpha=0.85,
                label="Training command_scale_nm (1-sigma OPD)",
            )
            ax.semilogy(
                mode_idx,
                mm_plot,
                color="#193D51",
                linewidth=1.35,
                label=mm_label,
            )
            ax.semilogy(
                mode_idx,
                drop_plot,
                color="#CF7970",
                linewidth=1.35,
                label=drop_label,
            )
            ax.set_xlabel(f"KL / DM mode index (0..{max(0, n_modes - 1)})")
            ax.set_ylabel("Wavefront OPD RMSE (nm RMS)")
            ax.set_title(
                f"TubeMaskPretrainer Modal OPD RMSE | {attn_mode}, regs={num_regs}, "
                f"{n_modes} modes, N={n_exp} exposures"
            )
            ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
            ax.legend(loc="upper right", frameon=False)
            return fig
        except Exception:
            plt.close(fig)
            raise


def log_pretrain_eval_to_tensorboard(
    writer: Any,
    summary: Mapping[str, Any],
    *,
    step_idx: int = 0,
    dpi: int = PSFR_TB_FIGURE_DPI,
) -> None:
    """Log standalone pretrain evaluation scalars and ``eval/dm_mode_rmse_nm`` modal spectrum figure."""
    if writer is None:
        return
    step = int(step_idx)
    scalar_keys = (
        "dm_opd_rmse_nm",
        "dm_total_wavefront_rmse_nm",
        "dm_norm_mse",
        "spots_asinh_mse",
        "spots_electrons_rmse",
    )
    for regime in ("multimae", "full_dm_dropout"):
        section = summary.get(regime)
        if not isinstance(section, Mapping):
            continue
        for key in scalar_keys:
            val = _scalar_float_or_none(section.get(key))
            if val is not None:
                writer.add_scalar(f"eval/{regime}/{key}", float(val), global_step=step)
    _, _, _, plt = _import_agg_figure_tools()
    fig = render_pretrain_eval_modal_figure(summary, dpi=dpi)
    try:
        writer.add_figure(PRETRAIN_EVAL_MODAL_FIGURE_TAG, fig, global_step=step, close=True)
    finally:
        plt.close(fig)


def render_psfr_eval_figure(
    summary: Mapping[str, Any],
    npz_payload: Mapping[str, Any],
    *,
    dpi: int = PSFR_TB_FIGURE_DPI,
    suptitle_override: str | None = None,
    long_exposure_10s: bool = False,
) -> Any:
    """Render a headless ``Agg`` figure for ``eval/widefield_wing_and_mtf`` (or ``_10s``).

    When wide-field radial and MTF bin counts are present or reconstructible with matching bin
    lengths on model/baseline payloads, renders a ``GridSpec(2, 2, height_ratios=[3.6, 1.0])``
    layout with unclipped focal-plane ``dex(r)`` out to the 4 stamp corners, strict
    ``mtf_passband_mask``-masked (``u <= 1.0``) MTF & ``|dMTF|/MTF(u)`` (stratified by
    ``Weak / Moderate / Strong`` incoming turbulence tertiles when ``[N_obs, ...]`` arrays with
    ``N_obs >= 3`` are present), and synchronized shared-x bottom ``N_px(r)`` / ``N_uv(u)``
    log-scaled step-filled sample-count strips. Gracefully falls back to ``1x2`` for standalone
    ``--check-gt-propagation`` bar charts or miniature synthetic payloads.
    """
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")

    r_lam_d = _as_float32_array(
        npz_payload["radial_bin_centers_lam_d"], name="radial_bin_centers_lam_d"
    ).reshape(-1)
    u_norm = _as_float32_array(
        npz_payload["mtf_bin_centers_u_norm"], name="mtf_bin_centers_u_norm"
    ).reshape(-1)
    bands_arr = np.asarray(npz_payload.get("bands_nm", [1250.0, 2200.0]), dtype=np.float64).reshape(-1)
    j_nm = float(bands_arr[0]) if bands_arr.size >= 1 else 1250.0
    k_nm = float(bands_arr[1]) if bands_arr.size >= 2 else 2200.0

    opt_geom = summary.get("optical_geometry", {}) if isinstance(summary.get("optical_geometry"), Mapping) else {}
    core_r = float(opt_geom.get("core_radius_lam_d", 2.44))
    nyq_r = float(opt_geom.get("ao_nyquist_radius_lam_d", 16.0))
    diam_m = float(opt_geom.get("diameter_m", SUBARU_DIAMETER_M))
    n_exp = int(summary.get("num_exposures", 0))

    has_model = "model_radial_dex_by_band_zone" in npz_payload
    has_base = "baseline_radial_dex_by_band_zone" in npz_payload
    rad_counts, mtf_counts = (
        _resolve_widefield_bin_counts(
            opt_geom,
            npz_payload,
            n_rad=int(r_lam_d.shape[0]),
            n_mtf=int(u_norm.shape[0]),
            u_norm=u_norm,
        )
        if (has_model or has_base)
        else (None, None)
    )
    use_count_strips = (has_model or has_base) and (rad_counts is not None) and (mtf_counts is not None)

    m_dex_obs: np.ndarray | None = None
    m_rel_obs: np.ndarray | None = None
    tertiles: list[tuple[str, np.ndarray]] | None = None
    if has_model and "model_radial_dex_by_obs_band_zone" in npz_payload:
        cand_dex = _as_float32_array(
            npz_payload["model_radial_dex_by_obs_band_zone"], name="model_radial_dex_by_obs_band_zone"
        )
        if cand_dex.ndim == 4 and cand_dex.shape[1] >= 2 and cand_dex.shape[3] == r_lam_d.shape[0]:
            tertiles = _resolve_tertile_splits(npz_payload, int(cand_dex.shape[0]))
            if tertiles is not None:
                m_dex_obs = cand_dex
                if "model_mtf_rel_error_curve_by_obs_band_zone" in npz_payload:
                    cand_rel = _as_float32_array(
                        npz_payload["model_mtf_rel_error_curve_by_obs_band_zone"],
                        name="model_mtf_rel_error_curve_by_obs_band_zone",
                    )
                    if (
                        cand_rel.ndim == 4
                        and cand_rel.shape[0] == cand_dex.shape[0]
                        and cand_rel.shape[1] >= 2
                        and cand_rel.shape[3] == u_norm.shape[0]
                    ):
                        m_rel_obs = cand_rel

    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.8,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(
            figsize=(11.0, 5.8) if use_count_strips else (10.5, 4.4),
            dpi=int(dpi),
            constrained_layout=True,
        )
        FigureCanvasAgg(fig)
        if use_count_strips:
            gs = fig.add_gridspec(2, 2, height_ratios=[3.6, 1.0], hspace=0.06)
            ax_dex = fig.add_subplot(gs[0, 0])
            ax_mtf = fig.add_subplot(gs[0, 1])
            ax_npx = fig.add_subplot(gs[1, 0], sharex=ax_dex)
            ax_nuv = fig.add_subplot(gs[1, 1], sharex=ax_mtf)
            ax_dex.tick_params(axis="x", labelbottom=False)
            ax_mtf.tick_params(axis="x", labelbottom=False)
        else:
            axes = fig.subplots(1, 2)
            ax_dex, ax_mtf = axes[0], axes[1]
            ax_npx = None
            ax_nuv = None

        try:
            # Panel 1: Wide-field 1D radial PSF profile dex error (unclipped to all 4 corners).
            if has_model or has_base:
                if has_model:
                    if m_dex_obs is not None and tertiles is not None:
                        for (reg_label, reg_idx), (_tname, ls, lw, alpha) in zip(
                            tertiles, _TERTILE_STYLE_SPECS, strict=True
                        ):
                            j_reg = np.mean(m_dex_obs[reg_idx, 0, 0, :], axis=0)
                            k_reg = np.mean(m_dex_obs[reg_idx, 1, 0, :], axis=0)
                            ax_dex.plot(
                                r_lam_d,
                                j_reg,
                                color="#193D51",
                                linestyle=ls,
                                linewidth=lw,
                                alpha=alpha,
                                label=f"PSFR J {reg_label}",
                            )
                            ax_dex.plot(
                                r_lam_d,
                                k_reg,
                                color="#CF7970",
                                linestyle=ls,
                                linewidth=lw,
                                alpha=alpha,
                                label=f"PSFR K {reg_label}",
                            )
                    else:
                        m_dex = _as_float32_array(
                            npz_payload["model_radial_dex_by_band_zone"], name="model_radial_dex_by_band_zone"
                        )
                        ax_dex.plot(r_lam_d, m_dex[0, 0], color="#193D51", linewidth=1.6, label=f"PSFR J ({j_nm:.0f} nm)")
                        ax_dex.plot(r_lam_d, m_dex[1, 0], color="#CF7970", linewidth=1.5, label=f"PSFR K ({k_nm:.0f} nm)")
                if has_base:
                    b_dex = _as_float32_array(
                        npz_payload["baseline_radial_dex_by_band_zone"], name="baseline_radial_dex_by_band_zone"
                    )
                    ax_dex.plot(
                        r_lam_d,
                        b_dex[0, 0],
                        color="#48B0DA",
                        linestyle="-.",
                        linewidth=1.25,
                        label=f"Mean-PSF J ({j_nm:.0f} nm)",
                    )
                    ax_dex.plot(
                        r_lam_d,
                        b_dex[1, 0],
                        color="#D99B52",
                        linestyle="-.",
                        linewidth=1.25,
                        label=f"Mean-PSF K ({k_nm:.0f} nm)",
                    )
                ax_dex.axvline(core_r, color="#697276", linestyle="--", linewidth=0.9, label=f"{core_r:.2f} lam/D core")
                ax_dex.axvline(nyq_r, color="#5B4685", linestyle=":", linewidth=1.0, label=f"{nyq_r:.1f} lam/D Nyquist")
                ax_dex.set_xlim(0.0, max(float(np.max(r_lam_d)) * 1.02, 1.0))
                if not use_count_strips:
                    ax_dex.set_xlabel("Angular radius (lam/D)")
                ax_dex.set_ylabel("Wide-field 1D radial error (dex)")
                ax_dex.set_title("Wide-Field J/K Radial Wing Profile Error (dex)")
                ax_dex.grid(True, alpha=0.25, linewidth=0.5)
                ax_dex.legend(loc="upper right", frameon=False, ncol=2 if tertiles is not None else 1)
            elif isinstance(summary.get("gt_propagation"), Mapping):
                gt_bands = summary["gt_propagation"].get("by_band", {})
                x_pos = np.arange(3, dtype=np.float64)
                width = 0.35
                j_vals = [
                    float(gt_bands.get("J", {}).get(k, 0.0))
                    for k in ("radial_dex_core", "radial_dex_ao_control", "radial_dex_super_nyquist_wings")
                ]
                k_vals = [
                    float(gt_bands.get("K", {}).get(k, 0.0))
                    for k in ("radial_dex_core", "radial_dex_ao_control", "radial_dex_super_nyquist_wings")
                ]
                ax_dex.bar(x_pos - 0.5 * width, j_vals, width=width, color="#193D51", label=f"GT Prop J ({j_nm:.0f} nm)")
                ax_dex.bar(x_pos + 0.5 * width, k_vals, width=width, color="#CF7970", label=f"GT Prop K ({k_nm:.0f} nm)")
                ax_dex.set_xticks(x_pos)
                ax_dex.set_xticklabels([f"Core\n(<={core_r:.2f})", f"AO Control\n(<={nyq_r:.1f})", f"Wings\n(>{nyq_r:.1f})"])
                ax_dex.set_ylabel("On-axis GT prop radial error (dex)")
                ax_dex.set_title("GT Fraunhofer Propagation Radial Error (dex)")
                ax_dex.grid(True, axis="y", alpha=0.25, linewidth=0.5)
                ax_dex.legend(loc="upper right", frameon=False)

            # Panel 2: Wide-field J/K radial MTF & relative error masked strictly to mtf_passband_mask (u <= 1.0).
            pass_mask = _resolve_widefield_passband_mask(npz_payload, u_norm)
            u_plot = u_norm[pass_mask]
            if has_model or has_base:
                true_key = (
                    "model_mtf_true_radial_by_band_zone"
                    if "model_mtf_true_radial_by_band_zone" in npz_payload
                    else "baseline_mtf_true_radial_by_band_zone"
                )
                if true_key in npz_payload:
                    mtf_true = _as_float32_array(npz_payload[true_key], name=true_key)
                    ax_mtf.plot(
                        u_plot,
                        mtf_true[0, 0][pass_mask],
                        color="#19272E",
                        linewidth=1.4,
                        label=f"GT MTF J ({j_nm:.0f} nm)",
                    )
                    ax_mtf.plot(
                        u_plot,
                        mtf_true[1, 0][pass_mask],
                        color="#697276",
                        linewidth=1.25,
                        linestyle="-.",
                        label=f"GT MTF K ({k_nm:.0f} nm)",
                    )
                if has_model and m_rel_obs is not None and tertiles is not None:
                    for (reg_label, reg_idx), (_tname, ls, lw, alpha) in zip(
                        tertiles, _TERTILE_STYLE_SPECS, strict=True
                    ):
                        rj = np.clip(np.mean(m_rel_obs[reg_idx, 0, 0, :], axis=0)[pass_mask], 0.0, 1.5)
                        rk = np.clip(np.mean(m_rel_obs[reg_idx, 1, 0, :], axis=0)[pass_mask], 0.0, 1.5)
                        ax_mtf.plot(
                            u_plot,
                            rj,
                            color="#193D51",
                            linestyle=ls,
                            linewidth=lw,
                            alpha=alpha,
                            label=f"|dMTF|/MTF J {reg_label}",
                        )
                        ax_mtf.plot(
                            u_plot,
                            rk,
                            color="#CF7970",
                            linestyle=ls,
                            linewidth=lw,
                            alpha=alpha,
                            label=f"|dMTF|/MTF K {reg_label}",
                        )
                elif has_model and "model_mtf_pred_radial_by_band_zone" in npz_payload:
                    m_mtf = _as_float32_array(
                        npz_payload["model_mtf_pred_radial_by_band_zone"], name="model_mtf_pred_radial_by_band_zone"
                    )
                    m_rel = _as_float32_array(
                        npz_payload["model_mtf_rel_error_curve_by_band_zone"],
                        name="model_mtf_rel_error_curve_by_band_zone",
                    )
                    ax_mtf.plot(
                        u_plot, m_mtf[0, 0][pass_mask], color="#48B0DA", linestyle="--", linewidth=1.4, label="PSFR MTF J"
                    )
                    ax_mtf.plot(
                        u_plot, m_mtf[1, 0][pass_mask], color="#CF7970", linestyle="--", linewidth=1.4, label="PSFR MTF K"
                    )
                    ax_mtf.plot(
                        u_plot,
                        np.clip(m_rel[0, 0][pass_mask], 0.0, 1.5),
                        color="#193D51",
                        linestyle=":",
                        linewidth=1.2,
                        label="|dMTF|/MTF J",
                    )
                    ax_mtf.plot(
                        u_plot,
                        np.clip(m_rel[1, 0][pass_mask], 0.0, 1.5),
                        color="#A8383B",
                        linestyle=":",
                        linewidth=1.2,
                        label="|dMTF|/MTF K",
                    )
                if has_base and "baseline_mtf_rel_error_curve_by_band_zone" in npz_payload:
                    b_rel = _as_float32_array(
                        npz_payload["baseline_mtf_rel_error_curve_by_band_zone"],
                        name="baseline_mtf_rel_error_curve_by_band_zone",
                    )
                    ax_mtf.plot(
                        u_plot,
                        np.clip(b_rel[0, 0][pass_mask], 0.0, 1.5),
                        color="#48B0DA",
                        linestyle="-.",
                        linewidth=1.15,
                        label="Mean-PSF |dMTF|/MTF J",
                    )
                    ax_mtf.plot(
                        u_plot,
                        np.clip(b_rel[1, 0][pass_mask], 0.0, 1.5),
                        color="#D99B52",
                        linestyle="-.",
                        linewidth=1.15,
                        label="Mean-PSF |dMTF|/MTF K",
                    )
                ax_mtf.axvline(1.0, color="#697276", linestyle="--", linewidth=0.9, label="u = D/lam cutoff")
                ax_mtf.set_xlim(0.0, 1.03)
                ax_mtf.set_ylim(-0.02, 1.15)
                if not use_count_strips:
                    ax_mtf.set_xlabel(f"Spatial frequency u/(D/lam) (D={diam_m:.5f} m)")
                ax_mtf.set_ylabel("Radial MTF / relative error")
                ax_mtf.set_title("Wide-Field J/K Radial MTF & Relative Error")
                ax_mtf.grid(True, alpha=0.25, linewidth=0.5)
                ax_mtf.legend(loc="upper right", frameon=False, ncol=2)
            elif isinstance(summary.get("gt_propagation"), Mapping):
                gt_bands = summary["gt_propagation"].get("by_band", {})
                x_pos = np.arange(2, dtype=np.float64)
                width = 0.35
                j_vals = [
                    float(gt_bands.get("J", {}).get("mtf_rel_error", 0.0)),
                    float(gt_bands.get("J", {}).get("hellinger", 0.0)),
                ]
                k_vals = [
                    float(gt_bands.get("K", {}).get("mtf_rel_error", 0.0)),
                    float(gt_bands.get("K", {}).get("hellinger", 0.0)),
                ]
                ax_mtf.bar(x_pos - 0.5 * width, j_vals, width=width, color="#193D51", label=f"J ({j_nm:.0f} nm)")
                ax_mtf.bar(x_pos + 0.5 * width, k_vals, width=width, color="#CF7970", label=f"K ({k_nm:.0f} nm)")
                ax_mtf.set_xticks(x_pos)
                ax_mtf.set_xticklabels(["MTF rel err\n(u <= D/lam)", "Hellinger"])
                ax_mtf.set_ylabel("Discrepancy")
                ax_mtf.set_title(f"GT Propagation MTF & Hellinger (D={diam_m:.5f} m)")
                ax_mtf.grid(True, axis="y", alpha=0.25, linewidth=0.5)
                ax_mtf.legend(loc="upper right", frameon=False)

            if use_count_strips and ax_npx is not None and ax_nuv is not None:
                assert rad_counts is not None and mtf_counts is not None
                ax_npx.set_yscale("log")
                ax_npx.step(r_lam_d, rad_counts, where="mid", color="#193D51", linewidth=1.1)
                ax_npx.fill_between(r_lam_d, 0.8, rad_counts, step="mid", color="#48B0DA", alpha=0.24)
                ax_npx.axvline(core_r, color="#697276", linestyle="--", linewidth=0.8)
                ax_npx.axvline(nyq_r, color="#5B4685", linestyle=":", linewidth=0.9)
                ax_npx.set_ylim(0.8, max(2500.0, float(np.max(rad_counts)) * 1.6))
                ax_npx.set_ylabel("N_px(r)")
                ax_npx.set_xlabel("Angular radius (lam/D)")
                ax_npx.grid(True, which="both", alpha=0.2, linewidth=0.5)

                mtf_counts_pb = mtf_counts[pass_mask]
                ax_nuv.set_yscale("log")
                ax_nuv.step(u_plot, mtf_counts_pb, where="mid", color="#193D51", linewidth=1.1)
                ax_nuv.fill_between(u_plot, 0.8, mtf_counts_pb, step="mid", color="#48B0DA", alpha=0.24)
                ax_nuv.axvline(1.0, color="#697276", linestyle="--", linewidth=0.8)
                ax_nuv.set_ylim(0.8, max(2500.0, float(np.max(mtf_counts_pb)) * 1.6))
                ax_nuv.set_ylabel("N_uv(u)")
                ax_nuv.set_xlabel(f"Spatial frequency u/(D/lam) (D={diam_m:.5f} m)")
                ax_nuv.grid(True, which="both", alpha=0.2, linewidth=0.5)

            if suptitle_override is not None:
                suptitle_str = str(suptitle_override)
            else:
                if long_exposure_10s:
                    n_obs = int(summary.get("num_observations", n_exp))
                    dur_s = _scalar_float_or_none(summary.get("exposure_duration_s"))
                    tot_frames = int(summary.get("total_frames_per_observation", 0))
                    dur_str = f"{dur_s:.1f} s" if dur_s is not None else "10.0 s"
                    frames_tag = f", {tot_frames} frames/obs" if tot_frames > 0 else ""
                    title_bits = [
                        f"PSF-Reconstruction Transformer Long-Exposure Wide-Field Eval "
                        f"({dur_str}, N={n_obs} observations{frames_tag})"
                    ]
                else:
                    title_bits = [f"PSF-Reconstruction Transformer Wide-Field Eval (N={n_exp} exposures)"]
                if isinstance(summary.get("model"), Mapping):
                    m_psf = summary["model"].get("psf", {}).get("overall", {})
                    h_val = _scalar_float_or_none(m_psf.get("hellinger"))
                    p_rms = _scalar_float_or_none(summary["model"].get("phase", {}).get("phase_rms_rad"))
                    if h_val is not None:
                        title_bits.append(f"Hellinger={h_val:.4f}")
                    if p_rms is not None:
                        title_bits.append(f"Phase RMS={p_rms:.3f} rad")
                suptitle_str = " | ".join(title_bits)
            fig.suptitle(suptitle_str, fontsize=9.0, fontweight="bold")
            return fig
        except Exception:
            plt.close(fig)
            raise


def render_polychromatic_ircs_eval_figure(
    summary_block: Mapping[str, Any],
    npz_payload: Mapping[str, Any],
    *,
    dpi: int = PSFR_TB_FIGURE_DPI,
    suptitle_override: str | None = None,
) -> Any:
    """Render a headless ``Agg`` figure for ``eval/polychromatic_ircs_10s``.

    Masks ``NaN``-padded variable-bin rows per filter via ``np.isfinite(...)``, keeps focal-plane
    ``dex(r)`` unclipped out to each filter's stamp corners, strictly masks MTF curves to the
    non-straddling nominal ``mtf_passband_mask`` (``u <= 1.0`` in ``u / (D / lam_eff)``) with
    labeled ``u = D/lam_eff cutoff`` and undersampled 1D detector Nyquist markers on
    ``xlim = (0.0, 1.03)``, overlays ``Weak / Moderate / Strong`` regime curves and polychromatic
    ``Mean-PSF`` baselines when present, and pairs with color-matched shared-x log-scaled
    ``N_px(r)`` and flush bin-edge ``N_uv(u)`` bottom strips (``GridSpec(2, 2)``) whenever bin
    counts are present or reconstructible.
    """
    from ultimate_project.evaluation.psfr_eval import analytical_pixel_scale_mas

    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")

    required_keys = (
        "polychromatic_filter_names",
        "polychromatic_effective_wavelength_nm",
        "polychromatic_pixel_scale_mas",
        "polychromatic_radial_bin_centers_lam_d_by_filter",
        "polychromatic_radial_dex_by_filter",
        "polychromatic_mtf_bin_centers_u_norm_by_filter",
        "polychromatic_mtf_pred_radial_by_filter",
        "polychromatic_mtf_true_radial_by_filter",
        "polychromatic_mtf_rel_error_curve_by_filter",
    )
    missing = [k for k in required_keys if k not in npz_payload]
    if missing:
        raise ValueError(f"Missing required polychromatic NPZ arrays for IRCS figure: {missing}")

    filt_names = [str(x) for x in np.asarray(npz_payload["polychromatic_filter_names"]).reshape(-1).tolist()]
    n_filt = len(filt_names)
    if n_filt < 1:
        raise ValueError("Expected at least one polychromatic filter in polychromatic_filter_names")

    eff_wls = np.asarray(npz_payload["polychromatic_effective_wavelength_nm"], dtype=np.float64).reshape(-1)
    px_scales = np.asarray(npz_payload["polychromatic_pixel_scale_mas"], dtype=np.float64).reshape(-1)
    if eff_wls.shape != (n_filt,) or px_scales.shape != (n_filt,):
        raise ValueError(
            f"Expected [{n_filt}] wavelength/pixel-scale vectors, got {eff_wls.shape} and {px_scales.shape}"
        )

    rad_centers_mat = np.asarray(npz_payload["polychromatic_radial_bin_centers_lam_d_by_filter"], dtype=np.float64)
    rad_dex_mat = np.asarray(npz_payload["polychromatic_radial_dex_by_filter"], dtype=np.float64)
    mtf_centers_mat = np.asarray(npz_payload["polychromatic_mtf_bin_centers_u_norm_by_filter"], dtype=np.float64)
    mtf_pred_mat = np.asarray(npz_payload["polychromatic_mtf_pred_radial_by_filter"], dtype=np.float64)
    mtf_true_mat = np.asarray(npz_payload["polychromatic_mtf_true_radial_by_filter"], dtype=np.float64)
    mtf_err_mat = np.asarray(npz_payload["polychromatic_mtf_rel_error_curve_by_filter"], dtype=np.float64)

    if rad_centers_mat.ndim != 2 or rad_centers_mat.shape[0] != n_filt or rad_dex_mat.shape != rad_centers_mat.shape:
        raise ValueError(
            f"Mismatched polychromatic radial curve shapes: {rad_centers_mat.shape} vs {rad_dex_mat.shape}"
        )
    if (
        mtf_centers_mat.ndim != 2
        or mtf_centers_mat.shape[0] != n_filt
        or mtf_pred_mat.shape != mtf_centers_mat.shape
        or mtf_true_mat.shape != mtf_centers_mat.shape
        or mtf_err_mat.shape != mtf_centers_mat.shape
    ):
        raise ValueError(
            f"Mismatched polychromatic MTF curve shapes: centers={mtf_centers_mat.shape}, "
            f"pred={mtf_pred_mat.shape}, true={mtf_true_mat.shape}, err={mtf_err_mat.shape}"
        )

    opt_geom = (
        summary_block.get("optical_geometry", {})
        if isinstance(summary_block.get("optical_geometry"), Mapping)
        else {}
    )
    core_r = float(opt_geom.get("core_radius_lam_d", 2.44))
    nyq_r = float(opt_geom.get("ao_nyquist_radius_lam_d", 16.0))
    diam_m = float(opt_geom.get("diameter_m", SUBARU_DIAMETER_M))

    rad_counts_list, mtf_counts_list, pb_masks_list, u_cut_list = (
        _resolve_polychromatic_filter_counts_and_cutoffs(
            opt_geom,
            npz_payload,
            filt_names,
            eff_wls,
            px_scales,
            rad_centers_mat,
            mtf_centers_mat,
        )
    )
    use_count_strips = any(rc is not None for rc in rad_counts_list) and any(
        mc is not None for mc in mtf_counts_list
    )

    # Optional per-observation [N_obs, N_filt, B] regime tertiles.
    rad_dex_obs: np.ndarray | None = None
    mtf_err_obs: np.ndarray | None = None
    tertiles: list[tuple[str, np.ndarray]] | None = None
    if "polychromatic_radial_dex_by_obs_filter" in npz_payload:
        cand_r_obs = np.asarray(npz_payload["polychromatic_radial_dex_by_obs_filter"], dtype=np.float64)
        if cand_r_obs.ndim == 3 and cand_r_obs.shape[1] == n_filt and cand_r_obs.shape[2] == rad_centers_mat.shape[1]:
            tertiles = _resolve_tertile_splits(npz_payload, int(cand_r_obs.shape[0]))
            if tertiles is not None:
                rad_dex_obs = cand_r_obs
                if "polychromatic_mtf_rel_error_curve_by_obs_filter" in npz_payload:
                    cand_m_obs = np.asarray(
                        npz_payload["polychromatic_mtf_rel_error_curve_by_obs_filter"], dtype=np.float64
                    )
                    if (
                        cand_m_obs.ndim == 3
                        and cand_m_obs.shape[0] == cand_r_obs.shape[0]
                        and cand_m_obs.shape[1] == n_filt
                        and cand_m_obs.shape[2] == mtf_centers_mat.shape[1]
                    ):
                        mtf_err_obs = cand_m_obs

    # Optional polychromatic Mean-PSF baseline matched by filter name.
    base_rad_by_name: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    base_mtf_err_by_name: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if "baseline_polychromatic_filter_names" in npz_payload:
        b_names = [
            str(x)
            for x in np.asarray(npz_payload["baseline_polychromatic_filter_names"]).reshape(-1).tolist()
        ]
        if (
            "baseline_polychromatic_radial_bin_centers_lam_d_by_filter" in npz_payload
            and "baseline_polychromatic_radial_dex_by_filter" in npz_payload
        ):
            b_rc = np.asarray(
                npz_payload["baseline_polychromatic_radial_bin_centers_lam_d_by_filter"], dtype=np.float64
            )
            b_rd = np.asarray(npz_payload["baseline_polychromatic_radial_dex_by_filter"], dtype=np.float64)
            if b_rc.ndim == 2 and b_rc.shape == b_rd.shape and b_rc.shape[0] == len(b_names):
                for bi, bname in enumerate(b_names):
                    bv = np.isfinite(b_rc[bi]) & np.isfinite(b_rd[bi])
                    if bv.any():
                        base_rad_by_name[bname] = (b_rc[bi, bv].astype(np.float32), b_rd[bi, bv].astype(np.float32))
        if (
            "baseline_polychromatic_mtf_bin_centers_u_norm_by_filter" in npz_payload
            and "baseline_polychromatic_mtf_rel_error_curve_by_filter" in npz_payload
        ):
            b_mc = np.asarray(
                npz_payload["baseline_polychromatic_mtf_bin_centers_u_norm_by_filter"], dtype=np.float64
            )
            b_me = np.asarray(
                npz_payload["baseline_polychromatic_mtf_rel_error_curve_by_filter"], dtype=np.float64
            )
            b_pb = (
                np.asarray(npz_payload["baseline_polychromatic_mtf_passband_mask_by_filter"], dtype=bool)
                if "baseline_polychromatic_mtf_passband_mask_by_filter" in npz_payload
                else None
            )
            if b_mc.ndim == 2 and b_mc.shape == b_me.shape and b_mc.shape[0] == len(b_names):
                for bi, bname in enumerate(b_names):
                    bv = np.isfinite(b_mc[bi]) & np.isfinite(b_me[bi])
                    if b_pb is not None and b_pb.shape == b_mc.shape:
                        bv = bv & b_pb[bi]
                    if bv.any():
                        base_mtf_err_by_name[bname] = (
                            b_mc[bi, bv].astype(np.float32),
                            np.clip(b_me[bi, bv], 0.0, 1.5).astype(np.float32),
                        )

    palette = ("#193D51", "#CF7970", "#2E8B57", "#5B4685", "#D99B52", "#48B0DA")
    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.4,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(
            figsize=(11.4, 5.9) if use_count_strips else (11.2, 4.6),
            dpi=int(dpi),
            constrained_layout=True,
        )
        FigureCanvasAgg(fig)
        if use_count_strips:
            gs = fig.add_gridspec(2, 2, height_ratios=[3.6, 1.0], hspace=0.06)
            ax_dex = fig.add_subplot(gs[0, 0])
            ax_mtf = fig.add_subplot(gs[0, 1])
            ax_npx = fig.add_subplot(gs[1, 0], sharex=ax_dex)
            ax_nuv = fig.add_subplot(gs[1, 1], sharex=ax_mtf)
            ax_dex.tick_params(axis="x", labelbottom=False)
            ax_mtf.tick_params(axis="x", labelbottom=False)
        else:
            axes = fig.subplots(1, 2)
            ax_dex, ax_mtf = axes[0], axes[1]
            ax_npx = None
            ax_nuv = None

        try:
            max_r_seen = 1.0
            max_dex_seen = 0.05
            max_mtf_y_seen = 1.0
            max_rad_cnt = 1.0
            max_mtf_cnt = 1.0
            show_tertile_curves = tertiles is not None and rad_dex_obs is not None and n_filt <= 3
            undersampled_nyq_markers: list[tuple[str, float]] = []

            for f_idx, fname in enumerate(filt_names):
                col = palette[f_idx % len(palette)]
                lam_nm = float(eff_wls[f_idx])
                px_mas = float(px_scales[f_idx])
                u_cut_f = float(u_cut_list[f_idx])
                u_nom_f = min(1.0, u_cut_f)

                lam_over_d_mas = float(
                    analytical_pixel_scale_mas(
                        lam_nm,
                        pupil_diameter_px=1,
                        fft_size=1,
                        diameter_m=diam_m,
                    )
                )
                u_nyq_1d = 0.5 * lam_over_d_mas / px_mas
                if 0.0 < u_nyq_1d < 1.0 - 1e-6:
                    undersampled_nyq_markers.append((fname, u_nyq_1d))

                rad_valid = np.isfinite(rad_centers_mat[f_idx]) & np.isfinite(rad_dex_mat[f_idx])
                if not rad_valid.any():
                    raise ValueError(f"Filter {fname!r} has zero finite radial dex bins")
                r_f = rad_centers_mat[f_idx, rad_valid].astype(np.float32)
                max_r_seen = max(max_r_seen, float(np.max(r_f)))

                if show_tertile_curves:
                    assert tertiles is not None and rad_dex_obs is not None
                    for (reg_label, reg_idx), (_tname, ls, lw, alpha) in zip(
                        tertiles, _TERTILE_STYLE_SPECS, strict=True
                    ):
                        dex_reg = np.mean(rad_dex_obs[reg_idx, f_idx, :][:, rad_valid], axis=0).astype(np.float32)
                        max_dex_seen = max(max_dex_seen, float(np.max(dex_reg)))
                        lbl = (
                            f"{fname} ({lam_nm:.0f} nm, {px_mas:.2f} mas/px) {reg_label}"
                            if reg_label == "Strong"
                            else f"{fname} {reg_label}"
                        )
                        ax_dex.plot(r_f, dex_reg, color=col, linestyle=ls, linewidth=lw, alpha=alpha, label=lbl)
                else:
                    dex_f = rad_dex_mat[f_idx, rad_valid].astype(np.float32)
                    max_dex_seen = max(max_dex_seen, float(np.max(dex_f)))
                    ax_dex.plot(
                        r_f,
                        dex_f,
                        color=col,
                        linewidth=1.55,
                        label=f"{fname} ({lam_nm:.0f} nm, {px_mas:.2f} mas/px)",
                    )

                if fname in base_rad_by_name:
                    br_x, br_y = base_rad_by_name[fname]
                    max_dex_seen = max(max_dex_seen, float(np.max(br_y)))
                    ax_dex.plot(
                        br_x,
                        br_y,
                        color=col,
                        linestyle="-.",
                        linewidth=1.1,
                        alpha=0.75,
                        label=f"Mean-PSF {fname}",
                    )

                mtf_valid = (
                    np.isfinite(mtf_centers_mat[f_idx])
                    & np.isfinite(mtf_true_mat[f_idx])
                    & np.isfinite(mtf_pred_mat[f_idx])
                    & np.isfinite(mtf_err_mat[f_idx])
                )
                if not mtf_valid.any():
                    raise ValueError(f"Filter {fname!r} has zero finite MTF bins")
                u_f_all = mtf_centers_mat[f_idx, mtf_valid].astype(np.float64)
                pb_f = pb_masks_list[f_idx]
                if pb_f.shape != u_f_all.shape or not pb_f.any():
                    pb_f = (u_f_all > 0.0) & (u_f_all <= u_nom_f + 1e-6)
                    if not pb_f.any():
                        pb_f = np.ones(u_f_all.shape, dtype=bool)
                u_f_pb = u_f_all[pb_f]
                nom_sub = u_f_pb <= u_nom_f + 1e-6
                if not nom_sub.any():
                    nom_sub = np.ones(u_f_pb.shape, dtype=bool)
                pb_nom = np.zeros(u_f_all.shape, dtype=bool)
                pb_nom[np.flatnonzero(pb_f)[nom_sub]] = True
                u_f = u_f_all[pb_nom].astype(np.float32)
                mtf_t_f = mtf_true_mat[f_idx, mtf_valid][pb_nom].astype(np.float32)
                mtf_p_f = mtf_pred_mat[f_idx, mtf_valid][pb_nom].astype(np.float32)
                mtf_e_f = np.clip(mtf_err_mat[f_idx, mtf_valid][pb_nom], 0.0, 1.5).astype(np.float32)
                max_mtf_y_seen = max(max_mtf_y_seen, float(np.max(mtf_t_f)), float(np.max(mtf_e_f)))

                ax_mtf.plot(u_f, mtf_t_f, color=col, linestyle="-", linewidth=1.35, alpha=0.85, label=f"GT MTF {fname}")
                if show_tertile_curves and mtf_err_obs is not None:
                    assert tertiles is not None
                    for (reg_label, reg_idx), (_tname, ls, lw, alpha) in zip(
                        tertiles, _TERTILE_STYLE_SPECS, strict=True
                    ):
                        err_reg = np.clip(
                            np.mean(mtf_err_obs[reg_idx, f_idx, :][:, mtf_valid], axis=0)[pb_nom],
                            0.0,
                            1.5,
                        ).astype(np.float32)
                        max_mtf_y_seen = max(max_mtf_y_seen, float(np.max(err_reg)))
                        ax_mtf.plot(
                            u_f,
                            err_reg,
                            color=col,
                            linestyle=ls,
                            linewidth=lw,
                            alpha=alpha,
                            label=f"|dMTF|/MTF {fname} {reg_label}",
                        )
                else:
                    max_mtf_y_seen = max(max_mtf_y_seen, float(np.max(mtf_p_f)))
                    ax_mtf.plot(u_f, mtf_p_f, color=col, linestyle="--", linewidth=1.35, label=f"PSFR MTF {fname}")
                    ax_mtf.plot(u_f, mtf_e_f, color=col, linestyle=":", linewidth=1.2, label=f"|dMTF|/MTF {fname}")

                if fname in base_mtf_err_by_name:
                    bm_x, bm_y = base_mtf_err_by_name[fname]
                    bm_pb = bm_x <= u_nom_f + 1e-6
                    if bm_pb.any():
                        max_mtf_y_seen = max(max_mtf_y_seen, float(np.max(bm_y[bm_pb])))
                        ax_mtf.plot(
                            bm_x[bm_pb],
                            bm_y[bm_pb],
                            color=col,
                            linestyle="-.",
                            linewidth=1.05,
                            alpha=0.75,
                            label=f"Mean-PSF |dMTF|/MTF {fname}",
                        )

                if use_count_strips and ax_npx is not None and ax_nuv is not None:
                    r_cnt_f = rad_counts_list[f_idx]
                    if r_cnt_f is not None and r_cnt_f.shape == r_f.shape:
                        max_rad_cnt = max(max_rad_cnt, float(np.max(r_cnt_f)))
                        ax_npx.step(r_f, r_cnt_f, where="mid", color=col, linewidth=1.05, alpha=0.9, label=fname)
                        ax_npx.fill_between(r_f, 0.8, r_cnt_f, step="mid", color=col, alpha=0.12)
                    m_cnt_f = mtf_counts_list[f_idx]
                    if m_cnt_f is not None and m_cnt_f.shape == u_f_all.shape:
                        m_cnt_nom = m_cnt_f[pb_nom]
                        if m_cnt_nom.size > 0:
                            max_mtf_cnt = max(max_mtf_cnt, float(np.max(m_cnt_nom)))
                            edges_nom = _build_nominal_mtf_bin_edges(u_f_pb, u_cut_f, int(m_cnt_nom.size))
                            mc_step = np.append(m_cnt_nom, m_cnt_nom[-1])
                            ax_nuv.step(
                                edges_nom,
                                mc_step,
                                where="post",
                                color=col,
                                linewidth=1.05,
                                alpha=0.9,
                                label=fname,
                            )
                            ax_nuv.fill_between(edges_nom, 0.8, mc_step, step="post", color=col, alpha=0.12)

            for nyq_fname, u_nyq_val in undersampled_nyq_markers:
                ax_mtf.axvline(
                    u_nyq_val,
                    color="#5B4685",
                    linestyle=":",
                    linewidth=1.05,
                    alpha=0.9,
                    label=f"{nyq_fname} 1D Nyquist ({u_nyq_val:.2f} D/lam_eff)",
                )
                if use_count_strips and ax_nuv is not None:
                    ax_nuv.axvline(u_nyq_val, color="#5B4685", linestyle=":", linewidth=0.95, alpha=0.85)

            ax_mtf.axvline(
                1.0,
                color="#697276",
                linestyle="--",
                linewidth=0.95,
                alpha=0.85,
                label="u = D/lam_eff cutoff",
            )
            if use_count_strips and ax_nuv is not None:
                ax_nuv.axvline(1.0, color="#697276", linestyle="--", linewidth=0.85, alpha=0.8)

            ax_dex.axvline(core_r, color="#697276", linestyle="--", linewidth=0.9, label=f"{core_r:.2f} lam/D core")
            ax_dex.axvline(nyq_r, color="#5B4685", linestyle=":", linewidth=1.0, label=f"{nyq_r:.1f} lam/D Nyquist")
            ax_dex.set_xlim(0.0, max_r_seen * 1.02)
            dex_headroom = 1.34 if (show_tertile_curves and base_rad_by_name) else 1.18
            dex_top = max(0.04, max_dex_seen * dex_headroom)
            ax_dex.set_ylim(-0.025 * dex_top, dex_top)
            if not use_count_strips:
                ax_dex.set_xlabel("Angular radius (lam_eff/D)")
            ax_dex.set_ylabel("On-axis 1D radial error (dex)")
            ax_dex.set_title("On-Axis Broadband IRCS Radial Wing Profile Error (dex)")
            ax_dex.grid(True, alpha=0.25, linewidth=0.5)
            ax_dex.legend(
                loc="upper left",
                bbox_to_anchor=(0.055, 0.99),
                frameon=True,
                facecolor="#FFFFFF",
                framealpha=0.88,
                edgecolor="none",
                ncol=2 if show_tertile_curves else 1,
            )

            _, mtf_lbls = ax_mtf.get_legend_handles_labels()
            dense_mtf_leg = len(mtf_lbls) > 12
            mtf_top = max(1.38, min(1.85, 1.30 * max_mtf_y_seen)) if dense_mtf_leg else 1.18
            ax_mtf.set_xlim(0.0, 1.03)
            ax_mtf.set_ylim(-0.025 * mtf_top, mtf_top)
            if not use_count_strips:
                ax_mtf.set_xlabel(f"Spatial frequency u / (D / lam_eff) (D={diam_m:.5f} m)")
            ax_mtf.set_ylabel("Broadband radial MTF / relative error")
            ax_mtf.set_title("On-Axis Broadband IRCS Radial MTF & Relative Error")
            ax_mtf.grid(True, alpha=0.25, linewidth=0.5)
            ax_mtf.legend(
                loc="upper center" if dense_mtf_leg else "upper right",
                frameon=True,
                facecolor="#FFFFFF",
                framealpha=0.88,
                edgecolor="none",
                ncol=3 if dense_mtf_leg else 2,
                fontsize=5.8 if dense_mtf_leg else 6.4,
            )

            if use_count_strips and ax_npx is not None and ax_nuv is not None:
                ax_npx.set_yscale("log")
                ax_npx.axvline(core_r, color="#697276", linestyle="--", linewidth=0.8)
                ax_npx.axvline(nyq_r, color="#5B4685", linestyle=":", linewidth=0.9)
                ax_npx.set_ylim(0.8, max(2500.0, max_rad_cnt * 1.6))
                ax_npx.set_ylabel("N_px(r)")
                ax_npx.set_xlabel("Angular radius (lam_eff/D)")
                ax_npx.grid(True, which="both", alpha=0.2, linewidth=0.5)

                ax_nuv.set_yscale("log")
                ax_nuv.set_ylim(0.8, max(2500.0, max_mtf_cnt * 1.6))
                ax_nuv.set_ylabel("N_uv(u)")
                ax_nuv.set_xlabel(f"Spatial frequency u / (D / lam_eff) (D={diam_m:.5f} m)")
                ax_nuv.grid(True, which="both", alpha=0.2, linewidth=0.5)

            if suptitle_override is not None:
                suptitle_poly = str(suptitle_override)
            else:
                is_10s = "num_observations" in summary_block or "exposure_duration_s" in summary_block
                if is_10s:
                    n_obs = int(summary_block.get("num_observations", summary_block.get("num_exposures", 0)))
                    dur_s = _scalar_float_or_none(summary_block.get("exposure_duration_s"))
                    tot_frames = int(summary_block.get("total_frames_per_observation", 0))
                    dur_str = f"{dur_s:.1f} s" if dur_s is not None else "10.0 s"
                    frames_tag = f", {tot_frames} frames/obs" if tot_frames > 0 else ""
                    header_bits = [
                        f"PSF-Reconstruction Transformer On-Axis Broadband IRCS Eval "
                        f"({dur_str}, N={n_obs} observations{frames_tag})"
                    ]
                else:
                    n_exp_b = int(summary_block.get("num_exposures", 0))
                    header_bits = [
                        f"PSF-Reconstruction Transformer On-Axis Broadband IRCS Eval (N={n_exp_b} exposures)"
                    ]
                poly_sec = (
                    summary_block["polychromatic_on_axis"]
                    if isinstance(summary_block.get("polychromatic_on_axis"), Mapping)
                    else summary_block
                )
                poly_ov = poly_sec.get("overall", {}) if isinstance(poly_sec, Mapping) else {}
                if isinstance(poly_ov, Mapping):
                    h_ov = _scalar_float_or_none(poly_ov.get("hellinger"))
                    m_ov = _scalar_float_or_none(poly_ov.get("mtf_rel_error"))
                    if h_ov is not None:
                        header_bits.append(f"Hellinger={h_ov:.4f}")
                    if m_ov is not None:
                        header_bits.append(f"MTF err={m_ov:.3f}")
                suptitle_poly = " | ".join(header_bits)
            fig.suptitle(suptitle_poly, fontsize=9.0, fontweight="bold")
            return fig
        except Exception:
            plt.close(fig)
            raise


def _obs_mean_1d(arr: Any, n_obs: int) -> np.ndarray:
    """Reduce ``[N_obs, ...]`` metric array across trailing axes into ``[N_obs]`` float64."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1 and a.shape[0] == n_obs:
        return a
    if a.ndim >= 2 and a.shape[0] == n_obs:
        return np.mean(a.reshape(n_obs, -1), axis=-1)
    raise ValueError(f"Expected array with leading dimension N_obs={n_obs}, got shape {a.shape}")


def _tertile_trend_xy(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute sorted tertile-mean ``(x_trend, y_trend)`` (or sorted points when ``N < 3``)."""
    valid = np.isfinite(x) & np.isfinite(y)
    xv = x[valid]
    yv = y[valid]
    if xv.size == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)
    order = np.argsort(xv, kind="mergesort")
    if xv.size < 3:
        return xv[order], yv[order]
    splits = [s for s in np.array_split(order, 3) if s.size > 0]
    tx = np.asarray([float(np.mean(xv[s])) for s in splits], dtype=np.float64)
    ty = np.asarray([float(np.mean(yv[s])) for s in splits], dtype=np.float64)
    return tx, ty


def _tertile_partition_x(
    x: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, float]:
    """Partition finite ``x`` into up to 3 equal-count tertiles, returning ``(splits, tx_base, cuts, x_span)``."""
    fin_idx = np.flatnonzero(np.isfinite(x))
    if fin_idx.size == 0:
        empty = np.empty((0,), dtype=np.float64)
        return [], empty, empty, 0.0
    order = fin_idx[np.argsort(x[fin_idx], kind="mergesort")]
    x_span = float(np.ptp(x[order])) if order.size >= 2 else 0.0
    if order.size < 3:
        splits = [np.asarray([int(idx)], dtype=np.int64) for idx in order]
        tx_base = np.asarray([float(x[idx]) for idx in order], dtype=np.float64)
        return splits, tx_base, np.empty((0,), dtype=np.float64), x_span
    splits = [s.astype(np.int64) for s in np.array_split(order, 3) if s.size > 0]
    tx_base = np.asarray([float(np.mean(x[s])) for s in splits], dtype=np.float64)
    cuts = np.asarray(
        [0.5 * (float(x[splits[g][-1]]) + float(x[splits[g + 1][0]])) for g in range(len(splits) - 1)],
        dtype=np.float64,
    )
    return splits, tx_base, cuts, x_span


def _tertile_means_and_bootstrap_ci95(
    y: np.ndarray,
    splits: list[np.ndarray],
    *,
    n_boot: int = 4096,
    seed: int = 20261224,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-tertile mean and deterministic ``95%`` percentile bootstrap CI ``(valid, mean, err_lo, err_hi)``."""
    n_g = len(splits)
    if n_g == 0:
        empty = np.empty((0,), dtype=np.float64)
        return np.empty((0,), dtype=bool), empty, empty, empty
    rng = np.random.default_rng(int(seed))
    valid_g = np.zeros((n_g,), dtype=bool)
    means = np.full((n_g,), np.nan, dtype=np.float64)
    err_lo = np.zeros((n_g,), dtype=np.float64)
    err_hi = np.zeros((n_g,), dtype=np.float64)
    for g_i, s_idx in enumerate(splits):
        ys = y[s_idx]
        ys = ys[np.isfinite(ys)]
        if ys.size == 0:
            continue
        valid_g[g_i] = True
        mean_y = float(np.mean(ys))
        means[g_i] = mean_y
        if ys.size >= 2 and float(np.ptp(ys)) > 0.0:
            boot_idx = rng.integers(0, int(ys.size), size=(int(n_boot), int(ys.size)))
            boot_means = np.mean(ys[boot_idx], axis=1)
            ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
            err_lo[g_i] = max(0.0, mean_y - float(ci_lo))
            err_hi[g_i] = max(0.0, float(ci_hi) - mean_y)
    return valid_g, means, err_lo, err_hi


def _dodge_x_offset(series_idx: int, n_series: int, x_span: float) -> float:
    """Compute symmetric scale-invariant horizontal dodge offset so tertile CI caps never collide."""
    if n_series <= 1 or x_span <= 0.0:
        return 0.0
    step_x = min(0.018 * x_span, 0.076 * x_span / float(n_series - 1))
    return (float(series_idx) - 0.5 * float(n_series - 1)) * step_x


def _draw_tertile_dividers(ax: Any, cuts: np.ndarray, *, include_label: bool = False) -> None:
    """Draw subtle vertical tertile boundary dividers at the 33.3% and 66.7% turbulence splits."""
    for c_i, cut_val in enumerate(cuts):
        ax.axvline(
            float(cut_val),
            color="#7D878C",
            linestyle=":",
            linewidth=0.9,
            alpha=0.75,
            zorder=1,
            label="Tertile boundaries (33% / 67%)" if (include_label and c_i == 0) else None,
        )


def _plot_dodged_tertile_ci(
    ax: Any,
    tx_base: np.ndarray,
    y: np.ndarray,
    splits: list[np.ndarray],
    *,
    dodge_dx: float = 0.0,
    color: str,
    marker: str = "o",
    markersize: float = 5.0,
    alpha: float = 0.96,
    zorder: int = 5,
    label: str | None = None,
    seed: int = 20261224,
) -> None:
    """Plot unconnected horizontally dodged tertile means with ``95%`` bootstrap CI vertical error bars."""
    valid_g, means, err_lo, err_hi = _tertile_means_and_bootstrap_ci95(y, splits, seed=seed)
    if not valid_g.any():
        return
    unfilled = marker in ("x", "+", "|", "_")
    eb_kwargs: dict[str, Any] = {
        "linestyle": "none",
        "marker": marker,
        "markersize": markersize,
        "elinewidth": 1.25,
        "capsize": 2.6,
        "capthick": 1.05,
        "color": color,
        "alpha": alpha,
        "zorder": zorder,
        "label": label,
    }
    if not unfilled:
        eb_kwargs["markeredgecolor"] = "#FFFFFF"
        eb_kwargs["markeredgewidth"] = 0.45
    ax.errorbar(
        tx_base[valid_g] + float(dodge_dx),
        means[valid_g],
        yerr=np.vstack((err_lo[valid_g], err_hi[valid_g])),
        **eb_kwargs,
    )


def render_turbulence_eval_figure(
    summary_10s: Mapping[str, Any],
    npz_payload_10s: Mapping[str, Any],
    *,
    dpi: int = PSFR_TB_FIGURE_DPI,
    suptitle_override: str | None = None,
) -> Any:
    """Render a 2x2 headless ``Agg`` figure for ``eval/turbulence_10s`` over incoming HO open-loop OPD (nm).

    Plots per-observation ``10.0 s`` metrics against ``target_ho_openloop_rms_nm`` (Option A),
    coloring markers by ``max_wind_mps`` (with a ``viridis`` colorbar when finite wind speeds exist,
    or a clean solid fallback color when all-``NaN``) alongside tertile trends and ``Mean-PSF``
    baselines. Panel 4 displays on-axis broadband IRCS ``|dStrehl|`` / Hellinger on OTF heads or
    full-observation piston-free phase RMS (``1250 nm`` ``rad``) vs. zero-phase ``y = target_phase_rms_rad``
    on ``pixel_softmax``.
    """
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")
    if "target_ho_openloop_rms_nm" not in npz_payload_10s:
        raise ValueError("Missing required 'target_ho_openloop_rms_nm' array for turbulence_10s figure")

    x_ho = np.asarray(npz_payload_10s["target_ho_openloop_rms_nm"], dtype=np.float64).reshape(-1)
    n_obs = int(x_ho.shape[0])
    if n_obs < 1 or not bool(np.isfinite(x_ho).all()):
        raise ValueError(f"Expected non-empty finite 1D target_ho_openloop_rms_nm, got shape {x_ho.shape}")

    raw_wind = npz_payload_10s.get("max_wind_mps")
    if raw_wind is not None:
        wind_arr = np.asarray(raw_wind, dtype=np.float64).reshape(-1)
        has_wind = wind_arr.shape == (n_obs,) and bool(np.isfinite(wind_arr).any())
    else:
        wind_arr = np.full((n_obs,), np.nan, dtype=np.float64)
        has_wind = False

    opt_geom = (
        summary_10s.get("optical_geometry", {})
        if isinstance(summary_10s.get("optical_geometry"), Mapping)
        else {}
    )
    core_r = float(opt_geom.get("core_radius_lam_d", 2.44))
    nyq_r = float(opt_geom.get("ao_nyquist_radius_lam_d", 16.0))
    diam_m = float(opt_geom.get("diameter_m", SUBARU_DIAMETER_M))

    has_model = "model_hellinger" in npz_payload_10s
    has_base = "baseline_hellinger" in npz_payload_10s
    has_poly = (
        "polychromatic_filter_names" in npz_payload_10s
        and (
            "polychromatic_strehl_abs_error" in npz_payload_10s
            or "polychromatic_hellinger" in npz_payload_10s
        )
    )

    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.8,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(11.4, 7.6), dpi=int(dpi), constrained_layout=True)
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 2)
        try:
            wind_vmin = float(np.nanmin(wind_arr)) if has_wind else 0.0
            wind_vmax = float(np.nanmax(wind_arr)) if has_wind else 1.0
            if has_wind and wind_vmax <= wind_vmin:
                wind_vmax = wind_vmin + 1.0
            first_scatter = None

            def _plot_wind_scatter(ax: Any, y_vals: np.ndarray, *, label: str, marker: str = "o") -> None:
                nonlocal first_scatter
                if has_wind:
                    fin = np.isfinite(wind_arr) & np.isfinite(y_vals)
                    if fin.any():
                        sc = ax.scatter(
                            x_ho[fin],
                            y_vals[fin],
                            c=wind_arr[fin],
                            cmap="viridis",
                            vmin=wind_vmin,
                            vmax=wind_vmax,
                            s=28,
                            marker=marker,
                            edgecolors="#19272E",
                            linewidths=0.4,
                            alpha=0.9,
                            zorder=3,
                            label=label,
                        )
                        if first_scatter is None:
                            first_scatter = sc
                    nonfin = (~np.isfinite(wind_arr)) & np.isfinite(y_vals)
                    if nonfin.any():
                        ax.scatter(
                            x_ho[nonfin],
                            y_vals[nonfin],
                            color="#697276",
                            s=24,
                            marker=marker,
                            alpha=0.75,
                            zorder=3,
                        )
                else:
                    fin = np.isfinite(y_vals)
                    if fin.any():
                        ax.scatter(
                            x_ho[fin],
                            y_vals[fin],
                            color="#193D51",
                            s=28,
                            marker=marker,
                            alpha=0.88,
                            zorder=3,
                            label=label,
                        )

            x_label_ho = "Incoming HO open-loop OPD RMS (nm, modes m >= 2)"
            splits_ho, tx_ho, cuts_ho, span_ho = _tertile_partition_x(x_ho)

            # Panel (0, 0): 10.0 s Wide-Field Hellinger vs. Mean-PSF
            ax00 = axes[0, 0]
            _draw_tertile_dividers(ax00, cuts_ho, include_label=True)
            n_s00 = int(has_model) + int(has_base)
            s_i00 = 0
            if has_model:
                y_hell = _obs_mean_1d(npz_payload_10s["model_hellinger"], n_obs)
                _plot_wind_scatter(ax00, y_hell, label="PSFR obs")
                _plot_dodged_tertile_ci(
                    ax00,
                    tx_ho,
                    y_hell,
                    splits_ho,
                    dodge_dx=_dodge_x_offset(s_i00, n_s00, span_ho),
                    color="#193D51",
                    marker="s",
                    markersize=5.0,
                    label="PSFR tertile +- 95% CI",
                )
                s_i00 += 1
            if has_base:
                y_bhell = _obs_mean_1d(npz_payload_10s["baseline_hellinger"], n_obs)
                ax00.scatter(x_ho, y_bhell, color="#D99B52", marker="x", s=20, alpha=0.55, zorder=2)
                _plot_dodged_tertile_ci(
                    ax00,
                    tx_ho,
                    y_bhell,
                    splits_ho,
                    dodge_dx=_dodge_x_offset(s_i00, n_s00, span_ho),
                    color="#D99B52",
                    marker="^",
                    markersize=4.8,
                    zorder=4,
                    label="Mean-PSF +- 95% CI",
                )
            ax00.set_xlabel(x_label_ho)
            ax00.set_ylabel("Wide-field Hellinger distance")
            ax00.set_title("10.0 s Wide-Field Hellinger vs. Incoming Turbulence")
            ax00.grid(True, alpha=0.25, linewidth=0.5)
            ax00.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", framealpha=0.86, edgecolor="none")

            # Panel (0, 1): Core (<= 2.44 lam/D) vs. Super-Nyquist Wing (> 16 lam/D) dex
            ax01 = axes[0, 1]
            _draw_tertile_dividers(ax01, cuts_ho)
            has_mc_mw = (
                "model_radial_dex_core" in npz_payload_10s
                and "model_radial_dex_super_nyquist_wings" in npz_payload_10s
            )
            has_bw = "baseline_radial_dex_super_nyquist_wings" in npz_payload_10s
            has_bc = "baseline_radial_dex_core" in npz_payload_10s
            n_s01 = (2 if has_mc_mw else 0) + int(has_bw) + int(has_bc)
            s_i01 = 0
            if has_mc_mw:
                y_core = _obs_mean_1d(npz_payload_10s["model_radial_dex_core"], n_obs)
                y_wing = _obs_mean_1d(npz_payload_10s["model_radial_dex_super_nyquist_wings"], n_obs)
                _plot_wind_scatter(ax01, y_wing, label=f"PSFR Wing obs (>{nyq_r:.0f} lam/D)", marker="o")
                _plot_dodged_tertile_ci(
                    ax01,
                    tx_ho,
                    y_wing,
                    splits_ho,
                    dodge_dx=_dodge_x_offset(s_i01, n_s01, span_ho),
                    color="#CF7970",
                    marker="o",
                    markersize=5.0,
                    label=f"Wing >{nyq_r:.0f} lam/D",
                )
                s_i01 += 1
                _plot_dodged_tertile_ci(
                    ax01,
                    tx_ho,
                    y_core,
                    splits_ho,
                    dodge_dx=_dodge_x_offset(s_i01, n_s01, span_ho),
                    color="#193D51",
                    marker="s",
                    markersize=5.0,
                    label=f"Core <={core_r:.2f} lam/D",
                )
                s_i01 += 1
            if has_bw:
                yb_w = _obs_mean_1d(npz_payload_10s["baseline_radial_dex_super_nyquist_wings"], n_obs)
                _plot_dodged_tertile_ci(
                    ax01,
                    tx_ho,
                    yb_w,
                    splits_ho,
                    dodge_dx=_dodge_x_offset(s_i01, n_s01, span_ho),
                    color="#D99B52",
                    marker="^",
                    markersize=4.6,
                    zorder=4,
                    label="Mean-PSF Wing",
                )
                s_i01 += 1
            if has_bc:
                yb_c = _obs_mean_1d(npz_payload_10s["baseline_radial_dex_core"], n_obs)
                _plot_dodged_tertile_ci(
                    ax01,
                    tx_ho,
                    yb_c,
                    splits_ho,
                    dodge_dx=_dodge_x_offset(s_i01, n_s01, span_ho),
                    color="#48B0DA",
                    marker="v",
                    markersize=4.6,
                    zorder=4,
                    label="Mean-PSF Core",
                )
            ax01.set_xlabel(x_label_ho)
            ax01.set_ylabel("Radial profile error (dex)")
            ax01.set_title(f"Core (<={core_r:.2f} lam/D) vs. Super-Nyquist Wing (>{nyq_r:.0f} lam/D)")
            ax01.grid(True, alpha=0.25, linewidth=0.5)
            ax01.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", framealpha=0.86, edgecolor="none")

            # Panel (1, 0): Passband MTF Relative Error (u <= D/lam)
            ax10 = axes[1, 0]
            _draw_tertile_dividers(ax10, cuts_ho)
            has_mm = "model_mtf_rel_error" in npz_payload_10s
            has_bm = "baseline_mtf_rel_error" in npz_payload_10s
            n_s10 = int(has_mm) + int(has_bm)
            s_i10 = 0
            if has_mm:
                y_mtf = _obs_mean_1d(npz_payload_10s["model_mtf_rel_error"], n_obs)
                _plot_wind_scatter(ax10, y_mtf, label="PSFR obs")
                _plot_dodged_tertile_ci(
                    ax10,
                    tx_ho,
                    y_mtf,
                    splits_ho,
                    dodge_dx=_dodge_x_offset(s_i10, n_s10, span_ho),
                    color="#193D51",
                    marker="s",
                    markersize=5.0,
                    label="PSFR tertile +- 95% CI",
                )
                s_i10 += 1
            if has_bm:
                y_bmtf = _obs_mean_1d(npz_payload_10s["baseline_mtf_rel_error"], n_obs)
                ax10.scatter(x_ho, y_bmtf, color="#D99B52", marker="x", s=20, alpha=0.55, zorder=2)
                _plot_dodged_tertile_ci(
                    ax10,
                    tx_ho,
                    y_bmtf,
                    splits_ho,
                    dodge_dx=_dodge_x_offset(s_i10, n_s10, span_ho),
                    color="#D99B52",
                    marker="^",
                    markersize=4.8,
                    zorder=4,
                    label="Mean-PSF +- 95% CI",
                )
            ax10.set_xlabel(x_label_ho)
            ax10.set_ylabel("Passband |dMTF|/MTF (u <= D/lam)")
            ax10.set_title(f"10.0 s Passband MTF Relative Error (D={diam_m:.5f} m)")
            ax10.grid(True, alpha=0.25, linewidth=0.5)
            ax10.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", framealpha=0.86, edgecolor="none")

            # Panel (1, 1): OTF-head On-Axis Broadband IRCS |dStrehl| / Hellinger, OR Phase RMS vs. Zero-Phase
            ax11 = axes[1, 1]
            _draw_tertile_dividers(ax11, cuts_ho)
            palette = ("#193D51", "#CF7970", "#2E8B57", "#5B4685", "#D99B52")
            if has_poly:
                f_names = [
                    str(x) for x in np.asarray(npz_payload_10s["polychromatic_filter_names"]).reshape(-1).tolist()
                ]
                use_strehl = "polychromatic_strehl_abs_error" in npz_payload_10s
                metric_arr = np.asarray(
                    npz_payload_10s["polychromatic_strehl_abs_error" if use_strehl else "polychromatic_hellinger"],
                    dtype=np.float64,
                )
                base_key = (
                    "baseline_polychromatic_strehl_abs_error" if use_strehl else "baseline_polychromatic_hellinger"
                )
                base_names = (
                    [
                        str(x)
                        for x in np.asarray(npz_payload_10s["baseline_polychromatic_filter_names"])
                        .reshape(-1)
                        .tolist()
                    ]
                    if "baseline_polychromatic_filter_names" in npz_payload_10s
                    else []
                )
                base_arr = (
                    np.asarray(npz_payload_10s[base_key], dtype=np.float64)
                    if base_key in npz_payload_10s
                    else None
                )
                n_s11 = len(f_names) + sum(1 for fn in f_names if base_arr is not None and fn in base_names)
                s_i11 = 0
                for f_i, fname in enumerate(f_names):
                    col = palette[f_i % len(palette)]
                    y_f = metric_arr[:, f_i]
                    if f_i == 0:
                        _plot_wind_scatter(ax11, y_f, label=f"{fname} obs")
                    else:
                        ax11.scatter(x_ho, y_f, color=col, s=16, alpha=0.35, zorder=2)
                    _plot_dodged_tertile_ci(
                        ax11,
                        tx_ho,
                        y_f,
                        splits_ho,
                        dodge_dx=_dodge_x_offset(s_i11, n_s11, span_ho),
                        color=col,
                        marker="o",
                        markersize=4.8,
                        label=f"PSFR {fname}",
                    )
                    s_i11 += 1
                    if base_arr is not None and fname in base_names:
                        bi = base_names.index(fname)
                        _plot_dodged_tertile_ci(
                            ax11,
                            tx_ho,
                            base_arr[:, bi],
                            splits_ho,
                            dodge_dx=_dodge_x_offset(s_i11, n_s11, span_ho),
                            color=col,
                            marker="^",
                            markersize=4.5,
                            alpha=0.78,
                            zorder=4,
                            label=f"Mean-PSF {fname}",
                        )
                        s_i11 += 1
                ax11.set_ylabel("On-axis IRCS |dStrehl|" if use_strehl else "On-axis IRCS Hellinger")
                ax11.set_title("10.0 s On-Axis Broadband IRCS Error vs. Turbulence")
            else:
                has_ph = "phase_rms_rad" in npz_payload_10s
                has_tph = "target_phase_rms_rad" in npz_payload_10s
                n_s11 = int(has_ph) + int(has_tph)
                s_i11 = 0
                if has_ph:
                    y_ph = _obs_mean_1d(npz_payload_10s["phase_rms_rad"], n_obs)
                    _plot_wind_scatter(ax11, y_ph, label="PSFR Phase RMS")
                    _plot_dodged_tertile_ci(
                        ax11,
                        tx_ho,
                        y_ph,
                        splits_ho,
                        dodge_dx=_dodge_x_offset(s_i11, n_s11, span_ho),
                        color="#193D51",
                        marker="s",
                        markersize=5.0,
                        label="PSFR tertile +- 95% CI",
                    )
                    s_i11 += 1
                if has_tph:
                    y_tph = _obs_mean_1d(npz_payload_10s["target_phase_rms_rad"], n_obs)
                    ax11.scatter(x_ho, y_tph, color="#D99B52", marker="x", s=20, alpha=0.55, zorder=2)
                    _plot_dodged_tertile_ci(
                        ax11,
                        tx_ho,
                        y_tph,
                        splits_ho,
                        dodge_dx=_dodge_x_offset(s_i11, n_s11, span_ho),
                        color="#D99B52",
                        marker="^",
                        markersize=4.8,
                        zorder=4,
                        label="Zero-phase baseline (sigma_phi,true)",
                    )
                ax11.set_ylabel("Piston-free phase RMS (1250 nm rad)")
                ax11.set_title("10.0 s Full-Observation Phase RMS vs. Zero-Phase")

            ax11.set_xlabel(x_label_ho)
            ax11.grid(True, alpha=0.25, linewidth=0.5)
            ax11.legend(
                loc="upper left",
                frameon=True,
                facecolor="#FFFFFF",
                framealpha=0.86,
                edgecolor="none",
                ncol=2 if has_poly else 1,
            )

            if first_scatter is not None and has_wind:
                fig.colorbar(
                    first_scatter,
                    ax=axes.ravel().tolist(),
                    fraction=0.024,
                    pad=0.02,
                    label="Max wind speed (m/s)",
                )

            if suptitle_override is not None:
                suptitle_turb = str(suptitle_override)
            else:
                dur_s = _scalar_float_or_none(summary_10s.get("exposure_duration_s"))
                dur_str = f"{dur_s:.1f} s" if dur_s is not None else "10.0 s"
                tot_frames = int(summary_10s.get("total_frames_per_observation", 0))
                frames_tag = f", {tot_frames} frames/obs" if tot_frames > 0 else ""
                head_tag = ""
                if isinstance(summary_10s.get("model"), Mapping):
                    h_name = summary_10s["model"].get("psf_head")
                    if h_name:
                        head_tag = f" | head={h_name}"
                suptitle_turb = (
                    f"PSF-Reconstruction Transformer Turbulence Stratification "
                    f"({dur_str}, N={n_obs} observations{frames_tag}, tertile means +- 95% bootstrap CI){head_tag}"
                )
            fig.suptitle(suptitle_turb, fontsize=9.2, fontweight="bold")
            return fig
        except Exception:
            plt.close(fig)
            raise


def _atomic_save_figure_png_pdf(
    fig: Any,
    output_dir: Path,
    stem: str,
    *,
    dpi: int = 150,
) -> tuple[Path, Path]:
    """Atomically write paired ``<stem>.png`` and Type-42 ``<stem>.pdf`` into ``output_dir``."""
    matplotlib, _, _, _ = _import_agg_figure_tools()
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    tmp_png = output_dir / f".{stem}.{os.getpid()}.tmp.png"
    tmp_pdf = output_dir / f".{stem}.{os.getpid()}.tmp.pdf"
    with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(tmp_png, dpi=int(dpi), format="png")
        fig.savefig(tmp_pdf, dpi=int(dpi), format="pdf")
    os.replace(tmp_png, png_path)
    os.replace(tmp_pdf, pdf_path)
    return png_path, pdf_path


def save_psfr_eval_10s_figures(
    output_dir: Path,
    long_summary: Mapping[str, Any],
    npz_payload_10s: Mapping[str, Any],
    *,
    probe_10s_payload: Mapping[str, Any] | None = None,
    dpi: int = 150,
) -> list[Path]:
    """Write standalone rank-0 ``.png`` and Type-42 ``.pdf`` ``10.0 s`` figures into ``output_dir``."""
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")
    _, _, _, plt = _import_agg_figure_tools()
    written: list[Path] = []

    if "radial_bin_centers_lam_d" in npz_payload_10s:
        fig_wf = render_psfr_eval_figure(
            long_summary,
            npz_payload_10s,
            dpi=int(dpi),
            long_exposure_10s=True,
        )
        try:
            written.extend(_atomic_save_figure_png_pdf(fig_wf, output_dir, "widefield_wing_and_mtf_10s", dpi=int(dpi)))
        finally:
            plt.close(fig_wf)

    if "target_ho_openloop_rms_nm" in npz_payload_10s:
        fig_turb = render_turbulence_eval_figure(
            long_summary,
            npz_payload_10s,
            dpi=int(dpi),
        )
        try:
            written.extend(_atomic_save_figure_png_pdf(fig_turb, output_dir, "turbulence_10s", dpi=int(dpi)))
        finally:
            plt.close(fig_turb)

    if isinstance(probe_10s_payload, Mapping):
        fig_probe = render_supervised_probe_figure(
            probe_10s_payload,
            dpi=int(dpi),
            long_exposure_10s=True,
        )
        try:
            written.extend(_atomic_save_figure_png_pdf(fig_probe, output_dir, "probe_10s_phase_psf_mtf", dpi=int(dpi)))
        finally:
            plt.close(fig_probe)

    if (
        isinstance(long_summary.get("polychromatic_on_axis"), Mapping)
        and "polychromatic_filter_names" in npz_payload_10s
    ):
        fig_poly = render_polychromatic_ircs_eval_figure(
            long_summary,
            npz_payload_10s,
            dpi=int(dpi),
        )
        try:
            written.extend(_atomic_save_figure_png_pdf(fig_poly, output_dir, "polychromatic_ircs_10s", dpi=int(dpi)))
        finally:
            plt.close(fig_poly)

    return written


def log_psfr_eval_to_tensorboard(
    writer: Any,
    summary: Mapping[str, Any],
    npz_payload: Mapping[str, Any],
    *,
    npz_payload_10s: Mapping[str, Any] | None = None,
    probe_10s_payload: Mapping[str, Any] | None = None,
    step_idx: int = 0,
    dpi: int = PSFR_TB_FIGURE_DPI,
) -> None:
    """Log rank-0 wide-field ``0.2 s`` and stacked ``10.0 s`` ``psfr eval`` scalars and diagnostic figures."""
    if writer is None:
        return
    step = int(step_idx)
    psf_scalar_keys = (
        "hellinger",
        "hellinger_core",
        "hellinger_ao_control",
        "hellinger_super_nyquist_wings",
        "radial_dex_core",
        "radial_dex_ao_control",
        "radial_dex_super_nyquist_wings",
        "mtf_rel_error",
        "centroid_error_mas",
        "flux_abs_error",
        "wing_ellipticity_error",
    )
    outer_scalar_keys = (
        "hellinger_super_nyquist_wings",
        "radial_dex_super_nyquist_wings",
    )

    def _log_psf_report(prefix: str, report: Mapping[str, Any]) -> None:
        psf_sec = report.get("psf")
        if not isinstance(psf_sec, Mapping):
            return
        overall = psf_sec.get("overall")
        if isinstance(overall, Mapping):
            for key in psf_scalar_keys:
                val = _scalar_float_or_none(overall.get(key))
                if val is not None:
                    writer.add_scalar(f"{prefix}/psf/overall/{key}", float(val), global_step=step)
        by_band = psf_sec.get("by_band")
        if isinstance(by_band, Mapping):
            for band_name, band_tag in (("J", "j"), ("K", "k")):
                b_sec = by_band.get(band_name)
                if not isinstance(b_sec, Mapping):
                    continue
                for key in psf_scalar_keys:
                    val = _scalar_float_or_none(b_sec.get(key))
                    if val is not None:
                        writer.add_scalar(f"{prefix}/psf/{band_tag}/{key}", float(val), global_step=step)
        by_bz = psf_sec.get("by_band_and_zone")
        if isinstance(by_bz, Mapping):
            for band_name, band_tag in (("J", "j"), ("K", "k")):
                outer_sec = by_bz.get(band_name, {}).get("outer_field") if isinstance(by_bz.get(band_name), Mapping) else None
                if not isinstance(outer_sec, Mapping):
                    continue
                for key in outer_scalar_keys:
                    val = _scalar_float_or_none(outer_sec.get(key))
                    if val is not None:
                        writer.add_scalar(f"{prefix}/outer_field/{band_tag}/{key}", float(val), global_step=step)

    model_sec = summary.get("model")
    if isinstance(model_sec, Mapping):
        phase_sec = model_sec.get("phase")
        if isinstance(phase_sec, Mapping):
            for key in ("phase_rms_rad", "abs_piston_rad", "signed_piston_rad"):
                val = _scalar_float_or_none(phase_sec.get(key))
                if val is not None:
                    writer.add_scalar(f"eval/phase/{key}", float(val), global_step=step)
        _log_psf_report("eval", model_sec)

    base_sec = summary.get("baseline")
    if isinstance(base_sec, Mapping):
        _log_psf_report("eval/baseline", base_sec)

    gt_sec = summary.get("gt_propagation")
    if isinstance(gt_sec, Mapping):
        gt_keys = ("hellinger", "flux_abs_error", "mtf_rel_error")
        gt_overall = gt_sec.get("overall")
        if isinstance(gt_overall, Mapping):
            for key in gt_keys:
                val = _scalar_float_or_none(gt_overall.get(key))
                if val is not None:
                    writer.add_scalar(f"eval/gt_propagation/overall/{key}", float(val), global_step=step)
        gt_bands = gt_sec.get("by_band")
        if isinstance(gt_bands, Mapping):
            for band_name, band_tag in (("J", "j"), ("K", "k")):
                b_sec = gt_bands.get(band_name)
                if not isinstance(b_sec, Mapping):
                    continue
                for key in gt_keys:
                    val = _scalar_float_or_none(b_sec.get(key))
                    if val is not None:
                        writer.add_scalar(f"eval/gt_propagation/{band_tag}/{key}", float(val), global_step=step)

    poly_keys = (
        "hellinger",
        "hellinger_super_nyquist_wings",
        "radial_dex_core",
        "radial_dex_ao_control",
        "radial_dex_super_nyquist_wings",
        "mtf_rel_error",
        "flux_abs_error",
        "centroid_error_mas",
        "strehl",
        "strehl_abs_error",
        "fwhm_mas",
        "fwhm_over_dl",
        "ee50_mas",
        "ee50_over_dl",
    )

    def _log_polychromatic_section(prefix: str, poly_block: Mapping[str, Any]) -> None:
        poly_overall = poly_block.get("overall")
        if isinstance(poly_overall, Mapping):
            for key in poly_keys:
                val = _scalar_float_or_none(poly_overall.get(key))
                if val is not None:
                    writer.add_scalar(f"{prefix}/polychromatic/overall/{key}", float(val), global_step=step)
        poly_by_filter = poly_block.get("by_filter")
        if isinstance(poly_by_filter, Mapping):
            for filt_name, f_sec in poly_by_filter.items():
                if not isinstance(f_sec, Mapping):
                    continue
                tag = str(filt_name).lower()
                for key in poly_keys:
                    val = _scalar_float_or_none(f_sec.get(key))
                    if val is not None:
                        writer.add_scalar(f"{prefix}/polychromatic/{tag}/{key}", float(val), global_step=step)

    poly_sec = summary.get("polychromatic_on_axis")
    if isinstance(poly_sec, Mapping):
        _log_polychromatic_section("eval", poly_sec)

    _, _, _, plt = _import_agg_figure_tools()
    fig = render_psfr_eval_figure(summary, npz_payload, dpi=dpi)
    try:
        writer.add_figure(EVAL_WIDEFIELD_FIGURE_TAG, fig, global_step=step, close=True)
    finally:
        plt.close(fig)

    long_sec = summary.get("long_exposure_10s")
    if isinstance(long_sec, Mapping):
        l1_val = _scalar_float_or_none(long_sec.get("window_vs_long_psf_max_l1"))
        if l1_val is not None:
            writer.add_scalar("eval_10s/window_vs_long_psf_max_l1", float(l1_val), global_step=step)

        logged_veran_10s = False
        long_model = long_sec.get("model")
        if isinstance(long_model, Mapping):
            long_phase = long_model.get("phase")
            if isinstance(long_phase, Mapping):
                for key in ("phase_rms_rad", "abs_piston_rad", "signed_piston_rad", "veran_phase_rms_rad"):
                    val = _scalar_float_or_none(long_phase.get(key))
                    if val is not None:
                        writer.add_scalar(f"eval_10s/phase/{key}", float(val), global_step=step)
                        if key == "veran_phase_rms_rad":
                            logged_veran_10s = True
            _log_psf_report("eval_10s", long_model)

        if (
            not logged_veran_10s
            and isinstance(probe_10s_payload, Mapping)
            and "veran_phase_rms_rad" in probe_10s_payload
        ):
            v_rms_10s = _scalar_float_or_none(probe_10s_payload.get("veran_phase_rms_rad"))
            if v_rms_10s is not None:
                writer.add_scalar("eval_10s/phase/veran_phase_rms_rad", float(v_rms_10s), global_step=step)

        long_base = long_sec.get("baseline")
        if isinstance(long_base, Mapping):
            _log_psf_report("eval_10s/baseline", long_base)

        long_poly = long_sec.get("polychromatic_on_axis")
        if isinstance(long_poly, Mapping):
            _log_polychromatic_section("eval_10s", long_poly)

        if isinstance(npz_payload_10s, Mapping) and "radial_bin_centers_lam_d" in npz_payload_10s:
            fig_10s = render_psfr_eval_figure(
                long_sec,
                npz_payload_10s,
                dpi=dpi,
                long_exposure_10s=True,
            )
            try:
                writer.add_figure(EVAL_WIDEFIELD_10S_FIGURE_TAG, fig_10s, global_step=step, close=True)
            finally:
                plt.close(fig_10s)

        if isinstance(probe_10s_payload, Mapping):
            fig_probe_10s = render_supervised_probe_figure(
                probe_10s_payload,
                dpi=dpi,
                long_exposure_10s=True,
            )
            try:
                writer.add_figure(EVAL_PROBE_10S_FIGURE_TAG, fig_probe_10s, global_step=step, close=True)
            finally:
                plt.close(fig_probe_10s)

        if (
            isinstance(long_poly, Mapping)
            and isinstance(npz_payload_10s, Mapping)
            and "polychromatic_filter_names" in npz_payload_10s
        ):
            fig_poly_10s = render_polychromatic_ircs_eval_figure(
                long_sec,
                npz_payload_10s,
                dpi=dpi,
            )
            try:
                writer.add_figure(EVAL_POLYCHROMATIC_IRCS_10S_FIGURE_TAG, fig_poly_10s, global_step=step, close=True)
            finally:
                plt.close(fig_poly_10s)

        if isinstance(npz_payload_10s, Mapping) and "target_ho_openloop_rms_nm" in npz_payload_10s:
            fig_turb_10s = render_turbulence_eval_figure(
                long_sec,
                npz_payload_10s,
                dpi=dpi,
            )
            try:
                writer.add_figure(EVAL_TURBULENCE_10S_FIGURE_TAG, fig_turb_10s, global_step=step, close=True)
            finally:
                plt.close(fig_turb_10s)


def _render_compare_turbulence_figure(
    comparison_bundle: Mapping[str, Any],
    *,
    dpi: int = 150,
) -> Any:
    """Render the 2x4 cross-ablation turbulence comparison figure (absolute top row + paired Delta M bottom row)."""
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")

    labels = [str(x) for x in comparison_bundle["labels"]]
    n_models = len(labels)
    x_axis = str(comparison_bundle["x_axis"])
    x_vals = np.asarray(comparison_bundle["x_values"], dtype=np.float64).reshape(-1)
    n_obs = int(x_vals.shape[0])
    ref_label = str(comparison_bundle["ref_label"])
    show_mean_psf = bool(comparison_bundle.get("show_mean_psf", False))
    opt_geom = (
        comparison_bundle.get("optical_geometry", {})
        if isinstance(comparison_bundle.get("optical_geometry"), Mapping)
        else {}
    )
    diam_m = float(opt_geom.get("diameter_m", SUBARU_DIAMETER_M))
    wf_metrics = comparison_bundle["widefield_metrics"]

    panel_specs = (
        ("hellinger", "10.0 s Wide-Field Hellinger", "Hellinger"),
        ("radial_dex_super_nyquist_wings", "Super-Nyquist Wing (>16 lam/D)", "Wing error (dex)"),
        ("mtf_rel_error", "Passband MTF Error (u <= D/lam)", "|dMTF|/MTF"),
        ("strehl_abs_error", "Wide-Field |dStrehl|", "|dStrehl|"),
    )
    x_label = (
        "Incoming HO open-loop OPD RMS (nm, m >= 2)"
        if x_axis == "ho_openloop"
        else "Post-AO residual phase RMS (1250 nm rad)"
    )

    palette = ("#193D51", "#CF7970", "#2E8B57", "#5B4685", "#D99B52", "#48B0DA", "#8C564B", "#E377C2")
    markers = ("o", "s", "^", "D", "v", "P", "X", "*")

    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.6,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.6,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(15.6, 6.8), dpi=int(dpi), constrained_layout=True)
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 4, sharex="col")
        try:
            splits_x, tx_base, cuts_x, x_span = _tertile_partition_x(x_vals)
            n_per_tertile = int(round(float(n_obs) / float(len(splits_x)))) if splits_x else n_obs

            for col_i, (m_key, m_title, m_ylabel) in enumerate(panel_specs):
                ax_top = axes[0, col_i]
                ax_bot = axes[1, col_i]
                entry = wf_metrics.get(m_key)
                if not isinstance(entry, Mapping):
                    ax_top.set_title(m_title)
                    ax_top.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax_top.transAxes)
                    ax_bot.axhline(0.0, color="#19272E", linestyle="--", linewidth=0.9)
                    ax_bot.set_xlabel(x_label)
                    continue

                models_mat = np.asarray(entry["models"], dtype=np.float64)
                deltas_mat = np.asarray(entry["deltas"], dtype=np.float64)
                base_vec = entry.get("baseline")
                has_base_top = show_mean_psf and base_vec is not None
                n_top_series = n_models + (1 if has_base_top else 0)

                _draw_tertile_dividers(ax_top, cuts_x, include_label=(col_i == 0))
                _draw_tertile_dividers(ax_bot, cuts_x)

                for m_i in range(n_models):
                    col = palette[m_i % len(palette)]
                    mk = markers[m_i % len(markers)]
                    lbl = labels[m_i]
                    y_abs = models_mat[m_i]
                    y_del = deltas_mat[m_i]
                    fin_abs = np.isfinite(x_vals) & np.isfinite(y_abs)
                    if fin_abs.any():
                        ax_top.scatter(x_vals[fin_abs], y_abs[fin_abs], color=col, marker=mk, s=14, alpha=0.26, zorder=2)
                    _plot_dodged_tertile_ci(
                        ax_top,
                        tx_base,
                        y_abs,
                        splits_x,
                        dodge_dx=_dodge_x_offset(m_i, n_top_series, x_span),
                        color=col,
                        marker=mk,
                        markersize=5.2,
                        zorder=5,
                        label=lbl,
                    )

                    fin_del = np.isfinite(x_vals) & np.isfinite(y_del)
                    if fin_del.any():
                        ax_bot.scatter(x_vals[fin_del], y_del[fin_del], color=col, marker=mk, s=14, alpha=0.26, zorder=2)
                    _plot_dodged_tertile_ci(
                        ax_bot,
                        tx_base,
                        y_del,
                        splits_x,
                        dodge_dx=_dodge_x_offset(m_i, n_models, x_span),
                        color=col,
                        marker=mk,
                        markersize=5.2,
                        zorder=5,
                        label=lbl,
                    )

                if has_base_top:
                    b_arr = np.asarray(base_vec, dtype=np.float64).reshape(-1)
                    _plot_dodged_tertile_ci(
                        ax_top,
                        tx_base,
                        b_arr,
                        splits_x,
                        dodge_dx=_dodge_x_offset(n_models, n_top_series, x_span),
                        color="#697276",
                        marker="X",
                        markersize=5.0,
                        zorder=4,
                        label="Mean-PSF",
                    )

                ax_top.set_title(m_title)
                ax_top.set_ylabel(m_ylabel)
                ax_top.grid(True, alpha=0.25, linewidth=0.5)
                if col_i == 0:
                    ax_top.legend(
                        loc="upper left",
                        frameon=True,
                        facecolor="#FFFFFF",
                        framealpha=0.88,
                        edgecolor="none",
                    )

                ax_bot.axhline(0.0, color="#19272E", linestyle="--", linewidth=0.9, zorder=1)
                ax_bot.set_xlabel(x_label)
                ax_bot.set_ylabel(f"Delta {m_ylabel} vs {ref_label}")
                ax_bot.grid(True, alpha=0.25, linewidth=0.5)

            fig.suptitle(
                f"PSF-Reconstruction Transformer Cross-Ablation 10.0 s Turbulence Comparison "
                f"(N={n_obs} observations, tertile means +- 95% bootstrap CI [n={n_per_tertile}], "
                f"K={n_models} models, ref={ref_label}, x={x_axis}, D={diam_m:.5f} m)",
                fontsize=9.1,
                fontweight="bold",
            )
            return fig
        except Exception:
            plt.close(fig)
            raise


def _render_compare_widefield_figure(
    comparison_bundle: Mapping[str, Any],
    *,
    dpi: int = 150,
) -> Any:
    """Render cross-ablation wide-field unclipped dex(r) & passband MTF with N_px(r)/N_uv(u) strips."""
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")

    labels = [str(x) for x in comparison_bundle["labels"]]
    n_models = len(labels)
    show_mean_psf = bool(comparison_bundle.get("show_mean_psf", False))
    opt_geom = (
        comparison_bundle.get("optical_geometry", {})
        if isinstance(comparison_bundle.get("optical_geometry"), Mapping)
        else {}
    )
    core_r = float(opt_geom.get("core_radius_lam_d", 2.44))
    nyq_r = float(opt_geom.get("ao_nyquist_radius_lam_d", 16.0))
    diam_m = float(opt_geom.get("diameter_m", SUBARU_DIAMETER_M))

    wf = comparison_bundle["widefield_curves"]
    r_lam_d = np.asarray(wf["r_lam_d"], dtype=np.float64).reshape(-1)
    u_norm = np.asarray(wf["u_norm"], dtype=np.float64).reshape(-1)
    pass_mask = np.asarray(wf["mtf_passband_mask"], dtype=bool).reshape(-1)
    if pass_mask.shape != u_norm.shape or not pass_mask.any():
        pass_mask = (u_norm > 0.0) & (u_norm <= 1.0 + 1e-6)
        if not pass_mask.any():
            pass_mask = np.ones(u_norm.shape, dtype=bool)
    u_plot = u_norm[pass_mask]

    rad_counts = wf.get("radial_bin_counts")
    mtf_counts = wf.get("mtf_bin_counts")
    if rad_counts is not None:
        rad_counts = np.asarray(rad_counts, dtype=np.int64).reshape(-1)
        if rad_counts.shape != r_lam_d.shape:
            rad_counts = None
    if mtf_counts is not None:
        mtf_counts = np.asarray(mtf_counts, dtype=np.int64).reshape(-1)
        if mtf_counts.shape != u_norm.shape:
            mtf_counts = None
    use_count_strips = (rad_counts is not None) and (mtf_counts is not None)

    bands_nm = np.asarray(wf.get("bands_nm", [1250.0, 2200.0]), dtype=np.float64).reshape(-1)
    j_nm = float(bands_nm[0]) if bands_nm.size >= 1 else 1250.0
    k_nm = float(bands_nm[1]) if bands_nm.size >= 2 else 2200.0
    palette = ("#193D51", "#CF7970", "#2E8B57", "#5B4685", "#D99B52", "#48B0DA", "#8C564B", "#E377C2")

    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.5,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(
            figsize=(12.0, 6.0) if use_count_strips else (11.6, 4.7),
            dpi=int(dpi),
            constrained_layout=True,
        )
        FigureCanvasAgg(fig)
        if use_count_strips:
            gs = fig.add_gridspec(2, 2, height_ratios=[3.6, 1.0], hspace=0.06)
            ax_dex = fig.add_subplot(gs[0, 0])
            ax_mtf = fig.add_subplot(gs[0, 1])
            ax_npx = fig.add_subplot(gs[1, 0], sharex=ax_dex)
            ax_nuv = fig.add_subplot(gs[1, 1], sharex=ax_mtf)
            ax_dex.tick_params(axis="x", labelbottom=False)
            ax_mtf.tick_params(axis="x", labelbottom=False)
        else:
            axes = fig.subplots(1, 2)
            ax_dex, ax_mtf = axes[0], axes[1]
            ax_npx = None
            ax_nuv = None
        ax_err = ax_mtf.twinx()

        try:
            max_err_seen = 0.0
            gt_mtf = wf.get("gt_mtf")
            if gt_mtf is not None:
                gt_arr = np.asarray(gt_mtf, dtype=np.float64)
                # Anchor GT MTF analytically to (u = 1.0, MTF = 0.0) at the optical pupil cutoff u = D/lam.
                if u_plot.size > 0 and float(u_plot[-1]) < 1.0 - 1e-6:
                    u_gt = np.append(u_plot, 1.0)
                    gt_j = np.append(gt_arr[0][pass_mask], 0.0)
                    gt_k = np.append(gt_arr[1][pass_mask], 0.0)
                else:
                    u_gt = u_plot
                    gt_j = gt_arr[0][pass_mask]
                    gt_k = gt_arr[1][pass_mask]
                ax_mtf.plot(
                    u_gt,
                    gt_j,
                    color="#3D4A52",
                    linestyle="-.",
                    linewidth=1.1,
                    alpha=0.55,
                    label=f"GT MTF J ({j_nm:.0f} nm, left)",
                )
                ax_mtf.plot(
                    u_gt,
                    gt_k,
                    color="#697276",
                    linestyle=":",
                    linewidth=1.15,
                    alpha=0.6,
                    label=f"GT MTF K ({k_nm:.0f} nm, left)",
                )
                ax_mtf.fill_between(u_gt, 0.0, gt_k, color="#697276", alpha=0.045)

            model_dex_list = wf["model_dex"]
            model_mtf_err_list = wf["model_mtf_err"]
            for m_i in range(n_models):
                col = palette[m_i % len(palette)]
                lbl = labels[m_i]
                md = np.asarray(model_dex_list[m_i], dtype=np.float64)
                me = np.asarray(model_mtf_err_list[m_i], dtype=np.float64)
                ax_dex.plot(r_lam_d, md[0], color=col, linestyle="-", linewidth=1.55, label=f"{lbl} J")
                ax_dex.plot(r_lam_d, md[1], color=col, linestyle="--", linewidth=1.25, alpha=0.85, label=f"{lbl} K")
                err_j = np.clip(me[0][pass_mask], 0.0, 1.5)
                err_k = np.clip(me[1][pass_mask], 0.0, 1.5)
                for arr_e in (err_j, err_k):
                    fin_e = arr_e[np.isfinite(arr_e)]
                    if fin_e.size > 0:
                        max_err_seen = max(max_err_seen, float(np.max(fin_e)))
                ax_err.plot(
                    u_plot,
                    err_j,
                    color=col,
                    linestyle="-",
                    marker="o",
                    markersize=2.4,
                    linewidth=1.5,
                    label=f"{lbl} |dMTF|/MTF J",
                )
                ax_err.plot(
                    u_plot,
                    err_k,
                    color=col,
                    linestyle="--",
                    marker="s",
                    markersize=2.2,
                    linewidth=1.2,
                    alpha=0.88,
                    label=f"{lbl} |dMTF|/MTF K",
                )

            if show_mean_psf:
                b_dex = wf.get("baseline_dex")
                b_me = wf.get("baseline_mtf_err")
                if b_dex is not None:
                    bd = np.asarray(b_dex, dtype=np.float64)
                    ax_dex.plot(r_lam_d, bd[0], color="#697276", linestyle="-.", linewidth=1.25, label="Mean-PSF J")
                    ax_dex.plot(r_lam_d, bd[1], color="#697276", linestyle=":", linewidth=1.25, label="Mean-PSF K")
                if b_me is not None:
                    bm = np.asarray(b_me, dtype=np.float64)
                    berr_j = np.clip(bm[0][pass_mask], 0.0, 1.5)
                    berr_k = np.clip(bm[1][pass_mask], 0.0, 1.5)
                    for arr_be in (berr_j, berr_k):
                        fin_be = arr_be[np.isfinite(arr_be)]
                        if fin_be.size > 0:
                            max_err_seen = max(max_err_seen, float(np.max(fin_be)))
                    ax_err.plot(
                        u_plot,
                        berr_j,
                        color="#697276",
                        linestyle=(0, (5, 2, 1, 2)),
                        linewidth=1.15,
                        label="Mean-PSF |dMTF|/MTF J",
                    )
                    ax_err.plot(
                        u_plot,
                        berr_k,
                        color="#697276",
                        linestyle=":",
                        linewidth=1.15,
                        label="Mean-PSF |dMTF|/MTF K",
                    )

            ax_dex.axvline(core_r, color="#697276", linestyle="--", linewidth=0.9, label=f"{core_r:.2f} lam/D core")
            ax_dex.axvline(nyq_r, color="#5B4685", linestyle=":", linewidth=1.0, label=f"{nyq_r:.1f} lam/D Nyquist")
            ax_dex.set_xlim(0.0, max(float(np.max(r_lam_d)) * 1.02, 1.0))
            if not use_count_strips:
                ax_dex.set_xlabel("Angular radius (lam/D)")
            ax_dex.set_ylabel("Wide-field 1D radial error (dex)")
            ax_dex.set_title("Cross-Ablation Wide-Field J/K Radial Wing Error (dex)")
            ax_dex.grid(True, alpha=0.25, linewidth=0.5)
            ax_dex.legend(
                loc="upper center",
                bbox_to_anchor=(0.52, 0.99),
                frameon=True,
                facecolor="#FFFFFF",
                framealpha=0.88,
                edgecolor="none",
                ncol=2,
            )

            bot_frac = 0.025
            l_top = 1.05
            headroom = 1.50 if n_models <= 3 else 1.62
            err_base = max_err_seen if max_err_seen > 0.0 else 0.05
            r_top = max(0.02, min(1.85, headroom * err_base))
            ax_mtf.axvline(1.0, color="#697276", linestyle="--", linewidth=0.95, label="u = D/lam cutoff")
            ax_mtf.set_xlim(0.0, 1.03)
            ax_mtf.set_ylim(-bot_frac * l_top, l_top)
            ax_err.set_ylim(-bot_frac * r_top, r_top)
            if not use_count_strips:
                ax_mtf.set_xlabel(f"Spatial frequency u/(D/lam) (D={diam_m:.5f} m)")
            ax_mtf.set_ylabel("Wide-field GT radial MTF", color="#4A555B")
            ax_mtf.tick_params(axis="y", labelcolor="#4A555B")
            ax_err.set_ylabel("Passband relative error |dMTF|/MTF", color="#19272E")
            ax_err.tick_params(axis="y", labelcolor="#19272E")
            ax_mtf.set_title("Cross-Ablation Wide-Field J/K Passband MTF Error")
            ax_mtf.grid(True, alpha=0.25, linewidth=0.5)
            ax_err.grid(False)

            h_err, l_err = ax_err.get_legend_handles_labels()
            h_mtf, l_mtf = ax_mtf.get_legend_handles_labels()
            if h_err or h_mtf:
                ax_err.legend(
                    h_err + h_mtf,
                    l_err + l_mtf,
                    loc="upper right",
                    frameon=True,
                    facecolor="#FFFFFF",
                    framealpha=0.88,
                    edgecolor="none",
                    ncol=2,
                )

            if use_count_strips and ax_npx is not None and ax_nuv is not None:
                assert rad_counts is not None and mtf_counts is not None
                ax_npx.set_yscale("log")
                ax_npx.step(r_lam_d, rad_counts, where="mid", color="#193D51", linewidth=1.1)
                ax_npx.fill_between(r_lam_d, 0.8, rad_counts, step="mid", color="#48B0DA", alpha=0.24)
                ax_npx.axvline(core_r, color="#697276", linestyle="--", linewidth=0.8)
                ax_npx.axvline(nyq_r, color="#5B4685", linestyle=":", linewidth=0.9)
                ax_npx.set_ylim(0.8, max(2500.0, float(np.max(rad_counts)) * 1.6))
                ax_npx.set_ylabel("N_px(r)")
                ax_npx.set_xlabel("Angular radius (lam/D)")
                ax_npx.grid(True, which="both", alpha=0.2, linewidth=0.5)

                mtf_cnt_pb = mtf_counts[pass_mask]
                edges_wf = _build_nominal_mtf_bin_edges(u_plot, 1.0, int(mtf_cnt_pb.size))
                cnt_wf_step = np.append(mtf_cnt_pb, mtf_cnt_pb[-1])
                ax_nuv.set_yscale("log")
                ax_nuv.step(edges_wf, cnt_wf_step, where="post", color="#193D51", linewidth=1.1)
                ax_nuv.fill_between(edges_wf, 0.8, cnt_wf_step, step="post", color="#48B0DA", alpha=0.24)
                ax_nuv.axvline(1.0, color="#697276", linestyle="--", linewidth=0.85)
                ax_nuv.set_ylim(0.8, max(2500.0, float(np.max(mtf_cnt_pb)) * 1.6))
                ax_nuv.set_ylabel("N_uv(u)")
                ax_nuv.set_xlabel(f"Spatial frequency u/(D/lam) (D={diam_m:.5f} m)")
                ax_nuv.grid(True, which="both", alpha=0.2, linewidth=0.5)

            fig.suptitle(
                f"PSF-Reconstruction Transformer Cross-Ablation 10.0 s Wide-Field Wing & MTF "
                f"(K={n_models} models, D={diam_m:.5f} m)",
                fontsize=9.0,
                fontweight="bold",
            )
            return fig
        except Exception:
            plt.close(fig)
            raise


def _build_nominal_mtf_bin_edges(
    u_pb: np.ndarray,
    u_cut: float,
    k_nom: int,
) -> np.ndarray:
    """Construct strictly increasing ``[k_nom + 1]`` MTF bin edges in ``[0.0, 1.0]`` for flush ``N_uv(u)`` step strips."""
    n_pb = int(u_pb.size)
    if k_nom <= 0:
        return np.asarray([0.0, 1.0], dtype=np.float64)
    if u_cut > 0.0 and n_pb >= k_nom:
        u_nom_top = min(1.0, float(u_cut))
        candidates = [np.linspace(0.0, u_nom_top, n_pb + 1, dtype=np.float64)]
        if abs(float(u_cut) - u_nom_top) > 1e-9:
            candidates.append(np.linspace(0.0, float(u_cut), n_pb + 1, dtype=np.float64))
        for cand_edges in candidates:
            lo_ok = np.all(u_pb[:k_nom] >= cand_edges[:k_nom] - 1e-5)
            hi_ok = np.all(u_pb[:k_nom] <= cand_edges[1 : k_nom + 1] + 1e-5)
            if lo_ok and hi_ok:
                edges = cand_edges[: k_nom + 1].copy()
                edges[-1] = min(float(edges[-1]), 1.0)
                if edges[-1] <= edges[-2]:
                    edges[-1] = max(float(u_pb[k_nom - 1]), float(edges[-2]) + 1e-4)
                return edges

    u_nom = u_pb[:k_nom]
    if k_nom == 1:
        u0 = float(u_nom[0])
        lo = max(0.0, 0.5 * u0)
        hi = min(1.0, max(u0 + 0.03, 1.25 * u0))
        return np.asarray([lo, max(hi, lo + 1e-4)], dtype=np.float64)
    mids = 0.5 * (u_nom[:-1] + u_nom[1:])
    lo0 = max(0.0, float(u_nom[0]) - 0.5 * float(u_nom[1] - u_nom[0]))
    hi_last = min(1.0, float(u_nom[-1]) + 0.5 * float(u_nom[-1] - u_nom[-2]))
    hi_last = max(hi_last, float(mids[-1]) + 1e-4)
    return np.concatenate(([lo0], mids, [hi_last])).astype(np.float64)


def _render_compare_polychromatic_figure(
    comparison_bundle: Mapping[str, Any],
    *,
    dpi: int = 150,
) -> Any:
    """Render cross-ablation on-axis broadband IRCS unclipped dex(r) & twin-axis nominal passband MTF."""
    from ultimate_project.optics.ircs_filters import ircs_h_filter, ircs_j_filter, ircs_kp_filter
    from ultimate_project.optics.polychromatic import analytical_pixel_scale_mas

    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")

    poly = comparison_bundle["polychromatic"]
    if not isinstance(poly, Mapping):
        raise ValueError("Polychromatic comparison data is absent")

    model_labels = [str(x) for x in poly["model_labels"]]
    filt_names = [str(x) for x in poly["filter_names"]]
    u_cuts = [float(x) for x in poly["u_cutoffs"]]
    rad_centers = poly["rad_centers"]
    rad_counts = poly["rad_counts"]
    mtf_centers = poly["mtf_centers"]
    mtf_counts = poly["mtf_counts"]
    mtf_pb_masks = poly["mtf_pb_masks"]
    gt_mtf = poly["gt_mtf"]
    model_dex = poly["model_dex"]
    model_mtf_err = poly["model_mtf_err"]
    base_dex = poly.get("baseline_dex")
    base_mtf_err = poly.get("baseline_mtf_err")
    show_mean_psf = bool(comparison_bundle.get("show_mean_psf", False))

    opt_geom = (
        comparison_bundle.get("optical_geometry", {})
        if isinstance(comparison_bundle.get("optical_geometry"), Mapping)
        else {}
    )
    core_r = float(opt_geom.get("core_radius_lam_d", 2.44))
    nyq_r = float(opt_geom.get("ao_nyquist_radius_lam_d", 16.0))
    diam_m = float(opt_geom.get("diameter_m", SUBARU_DIAMETER_M))
    pup_px = int(opt_geom.get("pupil_diameter_px", 256))
    fft_sz = int(opt_geom.get("fft_size", 512))

    bundled_filters = {
        "IRCS_J": ircs_j_filter(diameter_m=diam_m),
        "IRCS_H": ircs_h_filter(diameter_m=diam_m),
        "IRCS_Kp": ircs_kp_filter(diameter_m=diam_m),
    }
    raw_eff_wls = poly.get("eff_wavelengths_nm")
    raw_px_scales = poly.get("pixel_scales_mas")
    eff_wls_arr = (
        np.asarray(raw_eff_wls, dtype=np.float64).reshape(-1)
        if raw_eff_wls is not None
        else None
    )
    px_scales_arr = (
        np.asarray(raw_px_scales, dtype=np.float64).reshape(-1)
        if raw_px_scales is not None
        else None
    )

    use_count_strips = any(rc is not None for rc in rad_counts) and any(mc is not None for mc in mtf_counts)
    filt_palette = ("#193D51", "#CF7970", "#2E8B57", "#5B4685", "#D99B52", "#48B0DA")
    model_styles = ("-", "--", ":", "-.")

    matplotlib, Figure, FigureCanvasAgg, plt = _import_agg_figure_tools()
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.0,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    with matplotlib.rc_context(rc):
        fig = Figure(
            figsize=(12.0, 6.0) if use_count_strips else (11.6, 4.7),
            dpi=int(dpi),
            constrained_layout=True,
        )
        FigureCanvasAgg(fig)
        if use_count_strips:
            gs = fig.add_gridspec(2, 2, height_ratios=[3.6, 1.0], hspace=0.06)
            ax_dex = fig.add_subplot(gs[0, 0])
            ax_mtf = fig.add_subplot(gs[0, 1])
            ax_npx = fig.add_subplot(gs[1, 0], sharex=ax_dex)
            ax_nuv = fig.add_subplot(gs[1, 1], sharex=ax_mtf)
            ax_dex.tick_params(axis="x", labelbottom=False)
            ax_mtf.tick_params(axis="x", labelbottom=False)
        else:
            axes = fig.subplots(1, 2)
            ax_dex, ax_mtf = axes[0], axes[1]
            ax_npx = None
            ax_nuv = None
        ax_err = ax_mtf.twinx()

        try:
            max_r_seen = 1.0
            max_rad_cnt = 1.0
            max_mtf_cnt = 1.0
            max_err_seen = 0.0
            undersampled_nyq_markers: list[tuple[str, float]] = []

            for f_i, fname in enumerate(filt_names):
                col = filt_palette[f_i % len(filt_palette)]
                r_f = np.asarray(rad_centers[f_i], dtype=np.float64).reshape(-1)
                u_f_all = np.asarray(mtf_centers[f_i], dtype=np.float64).reshape(-1)
                pb_f = np.asarray(mtf_pb_masks[f_i], dtype=bool).reshape(-1)
                u_cut_f = u_cuts[f_i] if f_i < len(u_cuts) else 1.0
                if pb_f.shape != u_f_all.shape or not pb_f.any():
                    pb_f = (u_f_all > 0.0) & (u_f_all <= u_cut_f + 1e-6)
                    if not pb_f.any():
                        pb_f = np.ones(u_f_all.shape, dtype=bool)

                # Option B1: restrict displayed passband to well-conditioned nominal u <= 1.0 (D / lam_eff).
                u_f_pb = u_f_all[pb_f]
                nom_sub = u_f_pb <= 1.0 + 1e-6
                if not nom_sub.any():
                    nom_sub = np.ones(u_f_pb.shape, dtype=bool)
                pb_nom = np.zeros(u_f_all.shape, dtype=bool)
                pb_nom[np.flatnonzero(pb_f)[nom_sub]] = True
                u_f = u_f_all[pb_nom]
                max_r_seen = max(max_r_seen, float(np.max(r_f)))

                # Resolve 1D detector Nyquist spatial frequency in units of D / lam_eff.
                lam_eff_nm: float | None = None
                if eff_wls_arr is not None and f_i < eff_wls_arr.size and math.isfinite(float(eff_wls_arr[f_i])) and float(eff_wls_arr[f_i]) > 0.0:
                    lam_eff_nm = float(eff_wls_arr[f_i])
                elif fname in bundled_filters:
                    lam_eff_nm = float(bundled_filters[fname].effective_wavelength_nm)

                px_mas: float | None = None
                if px_scales_arr is not None and f_i < px_scales_arr.size and math.isfinite(float(px_scales_arr[f_i])) and float(px_scales_arr[f_i]) > 0.0:
                    px_mas = float(px_scales_arr[f_i])
                elif fname in bundled_filters:
                    px_mas = float(bundled_filters[fname].resolve_pixel_scale_mas(pupil_diameter_px=pup_px, fft_size=fft_sz))

                if lam_eff_nm is not None and px_mas is not None:
                    lam_over_d_mas = float(
                        analytical_pixel_scale_mas(
                            lam_eff_nm,
                            pupil_diameter_px=1,
                            fft_size=1,
                            diameter_m=diam_m,
                        )
                    )
                    u_nyq_1d = 0.5 * lam_over_d_mas / px_mas
                    if 0.0 < u_nyq_1d < 1.0 - 1e-6:
                        undersampled_nyq_markers.append((fname, u_nyq_1d))

                gt_f = gt_mtf[f_i]
                if gt_f is not None:
                    gt_nom = np.asarray(gt_f, dtype=np.float64)[pb_nom]
                    ax_mtf.plot(
                        u_f,
                        gt_nom,
                        color=col,
                        linestyle="-.",
                        linewidth=1.05,
                        alpha=0.45,
                        label=f"GT MTF {fname} (left)",
                    )
                    ax_mtf.fill_between(u_f, 0.0, gt_nom, color=col, alpha=0.04)

                for m_i, mlbl in enumerate(model_labels):
                    ls = model_styles[m_i % len(model_styles)]
                    lw = 1.65 if m_i == 0 else 1.4
                    md_f = model_dex[m_i][f_i]
                    if md_f is not None:
                        ax_dex.plot(
                            r_f,
                            np.asarray(md_f, dtype=np.float64),
                            color=col,
                            linestyle=ls,
                            linewidth=lw,
                            label=f"{mlbl} {fname}",
                        )
                    me_f = model_mtf_err[m_i][f_i]
                    if me_f is not None:
                        err_nom = np.clip(np.asarray(me_f, dtype=np.float64)[pb_nom], 0.0, 1.5)
                        finite_err = err_nom[np.isfinite(err_nom)]
                        if finite_err.size > 0:
                            max_err_seen = max(max_err_seen, float(np.max(finite_err)))
                        ax_err.plot(
                            u_f,
                            err_nom,
                            color=col,
                            linestyle=ls,
                            linewidth=lw,
                            marker="o",
                            markersize=2.3,
                            label=f"{mlbl} |dMTF|/MTF {fname}",
                        )

                if show_mean_psf:
                    if base_dex is not None and base_dex[f_i] is not None:
                        ax_dex.plot(
                            r_f,
                            np.asarray(base_dex[f_i], dtype=np.float64),
                            color=col,
                            linestyle=(0, (5, 2, 1, 2)),
                            linewidth=1.1,
                            alpha=0.72,
                            label=f"Mean-PSF {fname}",
                        )
                    if base_mtf_err is not None and base_mtf_err[f_i] is not None:
                        berr_nom = np.clip(np.asarray(base_mtf_err[f_i], dtype=np.float64)[pb_nom], 0.0, 1.5)
                        finite_berr = berr_nom[np.isfinite(berr_nom)]
                        if finite_berr.size > 0:
                            max_err_seen = max(max_err_seen, float(np.max(finite_berr)))
                        ax_err.plot(
                            u_f,
                            berr_nom,
                            color=col,
                            linestyle=(0, (5, 2, 1, 2)),
                            linewidth=1.1,
                            alpha=0.72,
                            label=f"Mean-PSF |dMTF|/MTF {fname}",
                        )

                if use_count_strips and ax_npx is not None and ax_nuv is not None:
                    rc_f = rad_counts[f_i]
                    if rc_f is not None:
                        rc_arr = np.asarray(rc_f, dtype=np.int64).reshape(-1)
                        if rc_arr.shape == r_f.shape:
                            max_rad_cnt = max(max_rad_cnt, float(np.max(rc_arr)))
                            ax_npx.step(r_f, rc_arr, where="mid", color=col, linewidth=1.05, alpha=0.9, label=fname)
                            ax_npx.fill_between(r_f, 0.8, rc_arr, step="mid", color=col, alpha=0.12)
                    mc_f = mtf_counts[f_i]
                    if mc_f is not None:
                        mc_arr = np.asarray(mc_f, dtype=np.int64).reshape(-1)
                        if mc_arr.shape == u_f_all.shape:
                            mc_nom = mc_arr[pb_nom]
                            if mc_nom.size > 0:
                                max_mtf_cnt = max(max_mtf_cnt, float(np.max(mc_nom)))
                                edges_nom = _build_nominal_mtf_bin_edges(u_f_pb, u_cut_f, int(mc_nom.size))
                                mc_step = np.append(mc_nom, mc_nom[-1])
                                ax_nuv.step(
                                    edges_nom,
                                    mc_step,
                                    where="post",
                                    color=col,
                                    linewidth=1.05,
                                    alpha=0.9,
                                    label=fname,
                                )
                                ax_nuv.fill_between(edges_nom, 0.8, mc_step, step="post", color=col, alpha=0.12)

            for nyq_fname, u_nyq_val in undersampled_nyq_markers:
                ax_mtf.axvline(
                    u_nyq_val,
                    color="#5B4685",
                    linestyle=":",
                    linewidth=1.05,
                    alpha=0.9,
                    label=f"{nyq_fname} 1D Nyquist ({u_nyq_val:.2f} D/lam_eff)",
                )
                if use_count_strips and ax_nuv is not None:
                    ax_nuv.axvline(u_nyq_val, color="#5B4685", linestyle=":", linewidth=0.95, alpha=0.85)

            ax_mtf.axvline(
                1.0,
                color="#697276",
                linestyle="--",
                linewidth=0.95,
                alpha=0.85,
                label="u = D/lam_eff cutoff",
            )
            if use_count_strips and ax_nuv is not None:
                ax_nuv.axvline(1.0, color="#697276", linestyle="--", linewidth=0.85, alpha=0.8)

            ax_dex.axvline(core_r, color="#697276", linestyle="--", linewidth=0.9, label=f"{core_r:.2f} lam/D core")
            ax_dex.axvline(nyq_r, color="#5B4685", linestyle=":", linewidth=1.0, label=f"{nyq_r:.1f} lam/D Nyquist")
            ax_dex.set_xlim(0.0, max_r_seen * 1.02)
            if not use_count_strips:
                ax_dex.set_xlabel("Angular radius (lam_eff/D)")
            ax_dex.set_ylabel("On-axis 1D radial error (dex)")
            ax_dex.set_title("Cross-Ablation Broadband IRCS Radial Wing Error (dex)")
            ax_dex.grid(True, alpha=0.25, linewidth=0.5)
            ax_dex.legend(
                loc="upper left",
                bbox_to_anchor=(0.055, 0.99),
                frameon=True,
                facecolor="#FFFFFF",
                framealpha=0.88,
                edgecolor="none",
                ncol=2,
            )

            # Option A1: zero-aligned twin y-axes (GT MTF on left [0, 1.05]; auto-zoomed |dMTF|/MTF on right).
            bot_frac = 0.025
            l_top = 1.05
            headroom = 1.62 if len(model_labels) <= 2 else 1.75
            err_base = max_err_seen if max_err_seen > 0.0 else 0.05
            r_top = max(0.02, min(1.65, headroom * err_base))
            ax_mtf.set_xlim(0.0, 1.03)
            ax_mtf.set_ylim(-bot_frac * l_top, l_top)
            ax_err.set_ylim(-bot_frac * r_top, r_top)
            if not use_count_strips:
                ax_mtf.set_xlabel(f"Spatial frequency u / (D / lam_eff) (D={diam_m:.5f} m)")
            ax_mtf.set_ylabel("Broadband GT radial MTF", color="#4A555B")
            ax_mtf.tick_params(axis="y", labelcolor="#4A555B")
            ax_err.set_ylabel("Passband relative error |dMTF|/MTF", color="#19272E")
            ax_err.tick_params(axis="y", labelcolor="#19272E")
            ax_mtf.set_title("Cross-Ablation Broadband IRCS Passband MTF Error")
            ax_mtf.grid(True, alpha=0.25, linewidth=0.5)
            ax_err.grid(False)

            h_err, l_err = ax_err.get_legend_handles_labels()
            h_mtf, l_mtf = ax_mtf.get_legend_handles_labels()
            if h_err or h_mtf:
                ax_err.legend(
                    h_err + h_mtf,
                    l_err + l_mtf,
                    loc="upper right",
                    frameon=True,
                    facecolor="#FFFFFF",
                    framealpha=0.88,
                    edgecolor="none",
                    ncol=2,
                )

            if use_count_strips and ax_npx is not None and ax_nuv is not None:
                ax_npx.set_yscale("log")
                ax_npx.axvline(core_r, color="#697276", linestyle="--", linewidth=0.8)
                ax_npx.axvline(nyq_r, color="#5B4685", linestyle=":", linewidth=0.9)
                ax_npx.set_ylim(0.8, max(2500.0, max_rad_cnt * 1.6))
                ax_npx.set_ylabel("N_px(r)")
                ax_npx.set_xlabel("Angular radius (lam_eff/D)")
                ax_npx.grid(True, which="both", alpha=0.2, linewidth=0.5)

                ax_nuv.set_yscale("log")
                ax_nuv.set_ylim(0.8, max(2500.0, max_mtf_cnt * 1.6))
                ax_nuv.set_ylabel("N_uv(u)")
                ax_nuv.set_xlabel(f"Spatial frequency u / (D / lam_eff) (D={diam_m:.5f} m)")
                ax_nuv.grid(True, which="both", alpha=0.2, linewidth=0.5)

            fig.suptitle(
                f"PSF-Reconstruction Transformer Cross-Ablation 10.0 s On-Axis Broadband IRCS "
                f"(K_otf={len(model_labels)} models, D={diam_m:.5f} m)",
                fontsize=9.0,
                fontweight="bold",
            )
            return fig
        except Exception:
            plt.close(fig)
            raise


def render_psfr_compare_eval_figures(
    output_dir: Path,
    comparison_bundle: Mapping[str, Any],
    *,
    dpi: int = 150,
) -> list[Path]:
    """Atomically write cross-ablation ``.png`` and Type-42 ``.pdf`` comparison figures into ``output_dir``."""
    if int(dpi) < 36:
        raise ValueError("dpi must be >= 36")
    _, _, _, plt = _import_agg_figure_tools()
    written: list[Path] = []

    fig_turb = _render_compare_turbulence_figure(comparison_bundle, dpi=int(dpi))
    try:
        written.extend(_atomic_save_figure_png_pdf(fig_turb, output_dir, "compare_turbulence_10s", dpi=int(dpi)))
    finally:
        plt.close(fig_turb)

    fig_wf = _render_compare_widefield_figure(comparison_bundle, dpi=int(dpi))
    try:
        written.extend(
            _atomic_save_figure_png_pdf(fig_wf, output_dir, "compare_widefield_wing_and_mtf_10s", dpi=int(dpi))
        )
    finally:
        plt.close(fig_wf)

    if isinstance(comparison_bundle.get("polychromatic"), Mapping):
        fig_poly = _render_compare_polychromatic_figure(comparison_bundle, dpi=int(dpi))
        try:
            written.extend(
                _atomic_save_figure_png_pdf(fig_poly, output_dir, "compare_polychromatic_ircs_10s", dpi=int(dpi))
            )
        finally:
            plt.close(fig_poly)

    return written
