"""Wing- and super-Nyquist spatial-frequency wide-field PSF evaluator (``psfr eval``)."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import AbstractContextManager
import csv
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Sequence
import warnings
import weakref

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ultimate_project.data.specula import (
    ExposureLike,
    ExposureSampleRef,
    SpeculaEvalDataset,
    _has_member,
    _load_index_npz,
    _resolve_exposure_n_frames,
    accumulate_mean_psf_baseline_shard,
    batch_tensor,
    build_specula_dataloader,
    coerce_exposure_ref,
    exposure_bands_nm,
    exposure_campaign,
    exposure_field_catalog,
    exposure_frames,
    exposure_meta,
    exposure_psf_stamps,
    exposure_pupil,
    exposure_readings,
    exposure_residual_phase,
    exposure_run_id,
    exposure_window_sort_key,
    read_supervised_exposures,
    resolve_long_psf_exposure_ref,
    resolve_specula_num_workers,
    select_stratified_field_indices,
    streaming_mean_psf_baseline,
    validate_disjoint_exposure_splits,
)
from ultimate_project.models import (
    ExposureConfig,
    PSFReconstructionTransformer,
    TelemetryAdapter,
    UnifiedVeranFieldPSFDecoder,
    VeranFieldPSFDecoder,
)
from ultimate_project.optics import PUPIL_SUPPORT_EPS, SUBARU_DIAMETER_M
from ultimate_project.optics.polychromatic import (
    PolychromaticMeanOTFAccumulator,
    SpectralFilter,
    _dtft_pairwise_matmul,
    _ieee_fp32_matmul_context,
    _optical_autocast_disabled,
    _safe_to,
    canonical_h_filter,
    canonical_j_filter,
    canonical_ks_filter,
    chebyshev_psf_quadrature,
    coherent_pupil_lag_otf,
    integrated_polychromatic_on_axis_psf,
    ircs_h_filter,
    ircs_j_filter,
    ircs_kp_filter,
    separable_matrix_dtft,
)
from ultimate_project.optics.propagation import calibrated_amplitude, integrated_on_axis_psf
from ultimate_project.training.distributed import (
    cleanup_distributed,
    is_main_process,
    setup_distributed,
)
from ultimate_project.training.psfr_losses import normalize_psf_stamps

RADIAL_ZONES: tuple[str, str, str] = ("core", "ao_control", "super_nyquist_wings")
FIELD_ZONES: tuple[str, str, str, str, str] = (
    "all",
    "on_axis",
    "off_axis",
    "inner_field",
    "outer_field",
)
BAND_NAMES: tuple[str, str] = ("J", "K")
TURBULENCE_REGIMES: tuple[str, str, str] = ("weak", "moderate", "strong")
RADIAL_SIGNIFICANCE_FACTOR: float = 10.0  # 10 * eps == 1e-11 annular signal floor


@dataclass(frozen=True)
class StampGridGeometry:
    """Precomputed focal-plane radial and Fourier-MTF binning matrices on an ``[S, S]`` stamp."""

    stamp: int
    pupil_diameter_px: int
    fft_size: int
    patch_grid: int
    core_radius_lam_d: float
    nyquist_radius_lam_d: float
    scale_lam_d_per_px: float
    xs_px: np.ndarray                 # [S]
    ys_px: np.ndarray                 # [S]
    r_lam_d: np.ndarray               # [S, S]
    mask_core: np.ndarray             # [S, S] bool
    mask_ao: np.ndarray               # [S, S] bool
    mask_wings: np.ndarray            # [S, S] bool
    radial_edges_lam_d: np.ndarray    # [B_rad, 2]
    radial_centers_lam_d: np.ndarray  # [B_rad]
    radial_bin_counts: np.ndarray     # [B_rad] int64 (sum == stamp^2)
    radial_zones: tuple[str, ...]     # length B_rad
    radial_proj: np.ndarray           # [S*S, B_rad] column-normalized annular indicator
    u_norm: np.ndarray                # [S, S] normalized optical frequency u / (D / lambda)
    mtf_edges_u_norm: np.ndarray      # [B_mtf, 2]
    mtf_centers_u_norm: np.ndarray    # [B_mtf]
    mtf_bin_counts: np.ndarray        # [B_mtf] int64 (sum == stamp^2 - 1 excluding DC)
    mtf_passband_mask: np.ndarray     # [B_mtf] bool (True on 0 < u_norm <= min(1.0, mtf_cutoff_u_norm))
    mtf_proj: np.ndarray              # [S*S, B_mtf] column-normalized MTF indicator
    beyond_cutoff_mask: np.ndarray    # [S, S] bool (u_norm > mtf_cutoff_u_norm)


def _build_non_straddling_radial_edges(
    core_hi: float,
    ao_hi: float,
    r_max: float,
) -> list[tuple[float, float, str]]:
    """Build ~1.0 lambda/D annular edges with exact knots at ``core_hi`` and ``ao_hi``."""
    bins: list[tuple[float, float, str]] = []

    core_top = min(core_hi, r_max)
    prev = 0.0
    for edge in range(1, int(math.ceil(core_top))):
        if float(edge) < core_top - 1e-9:
            bins.append((prev, float(edge), "core"))
            prev = float(edge)
    if core_top >= prev:
        bins.append((prev, core_top, "core"))

    if ao_hi > core_hi and r_max > core_hi:
        ao_top = min(ao_hi, r_max)
        prev = core_hi
        first_int = int(math.floor(core_hi)) + 1
        for edge in range(first_int, int(math.ceil(ao_top))):
            if prev + 1e-9 < float(edge) < ao_top - 1e-9:
                bins.append((prev, float(edge), "ao_control"))
                prev = float(edge)
        if ao_top > prev + 1e-12:
            bins.append((prev, ao_top, "ao_control"))

    wing_lo = max(core_hi, ao_hi)
    if r_max > wing_lo + 1e-12:
        prev = wing_lo
        first_int = int(math.floor(wing_lo)) + 1
        top_int = int(math.ceil(r_max + 1e-9))
        for edge in range(first_int, top_int + 1):
            hi = float(edge)
            if hi > prev + 1e-12:
                bins.append((prev, hi, "super_nyquist_wings"))
                prev = hi
                if prev >= r_max:
                    break
        if prev < r_max:
            bins.append((prev, r_max + 1e-9, "super_nyquist_wings"))

    return bins


def build_stamp_grid_geometry(
    stamp: int = 128,
    *,
    pupil_diameter_px: int = 256,
    fft_size: int = 512,
    patch_grid: int = 32,
    core_radius_lam_d: float = 2.44,
    num_mtf_bins: int = 16,
    scale_lam_d_per_px: float | None = None,
    mtf_cutoff_u_norm: float = 1.0,
) -> StampGridGeometry:
    """Precompute exact focal-plane radial and MTF binning geometry on an ``[S, S]`` stamp."""
    if stamp < 2 or pupil_diameter_px < 1 or fft_size < 1 or patch_grid < 1 or num_mtf_bins < 1:
        raise ValueError("stamp >= 2 and positive optical dimensions are required")
    if not math.isfinite(core_radius_lam_d) or core_radius_lam_d <= 0.0:
        raise ValueError("core_radius_lam_d must be finite and positive")
    if scale_lam_d_per_px is not None:
        if isinstance(scale_lam_d_per_px, bool) or not math.isfinite(float(scale_lam_d_per_px)) or float(scale_lam_d_per_px) <= 0.0:
            raise ValueError("scale_lam_d_per_px must be finite and positive when provided")
    if isinstance(mtf_cutoff_u_norm, bool) or not math.isfinite(float(mtf_cutoff_u_norm)) or float(mtf_cutoff_u_norm) <= 0.0:
        raise ValueError("mtf_cutoff_u_norm must be finite and positive")

    scale_lam_d = (
        float(pupil_diameter_px) / float(fft_size)
        if scale_lam_d_per_px is None
        else float(scale_lam_d_per_px)
    )
    nyquist_lam_d = 0.5 * float(patch_grid)
    center = float(stamp // 2)
    xs_px = np.arange(stamp, dtype=np.float64) - center
    ys_px = np.arange(stamp, dtype=np.float64) - center
    r_lam_d = np.hypot(xs_px[None, :], ys_px[:, None]) * scale_lam_d

    mask_core = r_lam_d <= core_radius_lam_d
    mask_ao = (r_lam_d > core_radius_lam_d) & (r_lam_d <= nyquist_lam_d)
    mask_wings = r_lam_d > max(core_radius_lam_d, nyquist_lam_d)

    raw_rad_bins = _build_non_straddling_radial_edges(
        core_radius_lam_d,
        nyquist_lam_d,
        float(r_lam_d.max()),
    )
    r_flat = r_lam_d.reshape(-1)
    rad_edges: list[tuple[float, float]] = []
    rad_centers: list[float] = []
    rad_counts: list[int] = []
    rad_zones: list[str] = []
    rad_cols: list[np.ndarray] = []

    for idx, (lo, hi, zone) in enumerate(raw_rad_bins):
        in_bin = (r_flat >= lo) & (r_flat <= hi) if idx == 0 else (r_flat > lo) & (r_flat <= hi)
        cnt = int(in_bin.sum())
        if cnt == 0:
            continue
        rad_edges.append((lo, hi))
        rad_centers.append(float(r_flat[in_bin].mean()))
        rad_counts.append(cnt)
        rad_zones.append(zone)
        rad_cols.append(in_bin.astype(np.float64) / float(cnt))

    radial_proj = (
        np.stack(rad_cols, axis=-1)
        if rad_cols
        else np.zeros((stamp * stamp, 0), dtype=np.float64)
    )

    ky = np.fft.fftshift(np.fft.fftfreq(stamp)) * float(stamp)
    kx = np.fft.fftshift(np.fft.fftfreq(stamp)) * float(stamp)
    kr = np.hypot(kx[None, :], ky[:, None])
    u_norm = (
        kr * float(fft_size) / float(stamp * pupil_diameter_px)
        if scale_lam_d_per_px is None
        else kr / (float(stamp) * scale_lam_d)
    )
    u_flat = u_norm.reshape(-1)

    u_cut = float(mtf_cutoff_u_norm)
    cutoff = u_cut + 1e-12
    u_nom = min(1.0, u_cut)
    nom_cutoff = u_nom + 1e-12
    pass_edges = np.linspace(0.0, u_nom, num_mtf_bins + 1, dtype=np.float64)
    pass_knots = [float(pass_edges[i]) for i in range(num_mtf_bins)] + [nom_cutoff]
    raw_mtf_bins: list[tuple[float, float, float, float, bool]] = [
        (float(pass_edges[i]), float(pass_edges[i + 1]), pass_knots[i], pass_knots[i + 1], True)
        for i in range(num_mtf_bins)
    ]
    u_max = float(u_norm.max())
    du = u_nom / float(num_mtf_bins)
    if u_cut > u_nom + 1e-12 and u_max > nom_cutoff:
        n_blue = max(1, int(math.floor((u_cut - u_nom) / du + 0.5)))
        blue_edges = np.linspace(u_nom, u_cut, n_blue + 1, dtype=np.float64)
        prev_blue_knot = nom_cutoff
        for j in range(n_blue):
            next_blue_knot = cutoff if j == n_blue - 1 else float(blue_edges[j + 1])
            if next_blue_knot > prev_blue_knot:
                raw_mtf_bins.append(
                    (float(blue_edges[j]), float(blue_edges[j + 1]), prev_blue_knot, next_blue_knot, False)
                )
                prev_blue_knot = next_blue_knot
    if u_max > cutoff:
        n_extra = int(math.ceil((u_max - u_cut) / du))
        prev_knot = cutoff
        for j in range(n_extra):
            lo_nom = u_cut + j * du
            hi_nom = u_cut + (j + 1) * du
            next_knot = max(hi_nom, u_max + 1e-9) if j == n_extra - 1 else hi_nom
            if next_knot > prev_knot:
                raw_mtf_bins.append((lo_nom, hi_nom, prev_knot, next_knot, False))
                prev_knot = next_knot

    mtf_edges: list[tuple[float, float]] = []
    mtf_centers: list[float] = []
    mtf_counts: list[int] = []
    mtf_passband: list[bool] = []
    mtf_cols: list[np.ndarray] = []
    for lo_nom, hi_nom, knot_lo, knot_hi, is_pass in raw_mtf_bins:
        # Half-open (knot_lo, knot_hi] excludes DC (u_norm == 0) and guarantees disjoint bins!
        in_bin = (u_flat > knot_lo) & (u_flat <= knot_hi)
        cnt = int(in_bin.sum())
        if cnt == 0:
            continue
        mtf_edges.append((lo_nom, hi_nom))
        mtf_centers.append(float(u_flat[in_bin].mean()))
        mtf_counts.append(cnt)
        mtf_passband.append(is_pass)
        mtf_cols.append(in_bin.astype(np.float64) / float(cnt))

    mtf_proj = (
        np.stack(mtf_cols, axis=-1)
        if mtf_cols
        else np.zeros((stamp * stamp, 0), dtype=np.float64)
    )
    beyond_cutoff_mask = u_norm > cutoff

    return StampGridGeometry(
        stamp=stamp,
        pupil_diameter_px=pupil_diameter_px,
        fft_size=fft_size,
        patch_grid=patch_grid,
        core_radius_lam_d=core_radius_lam_d,
        nyquist_radius_lam_d=nyquist_lam_d,
        scale_lam_d_per_px=scale_lam_d,
        xs_px=xs_px,
        ys_px=ys_px,
        r_lam_d=r_lam_d,
        mask_core=mask_core,
        mask_ao=mask_ao,
        mask_wings=mask_wings,
        radial_edges_lam_d=np.asarray(rad_edges, dtype=np.float64),
        radial_centers_lam_d=np.asarray(rad_centers, dtype=np.float64),
        radial_bin_counts=np.asarray(rad_counts, dtype=np.int64),
        radial_zones=tuple(rad_zones),
        radial_proj=radial_proj,
        u_norm=u_norm,
        mtf_edges_u_norm=np.asarray(mtf_edges, dtype=np.float64),
        mtf_centers_u_norm=np.asarray(mtf_centers, dtype=np.float64),
        mtf_bin_counts=np.asarray(mtf_counts, dtype=np.int64),
        mtf_passband_mask=np.asarray(mtf_passband, dtype=bool),
        mtf_proj=mtf_proj,
        beyond_cutoff_mask=beyond_cutoff_mask,
    )


def analytical_pixel_scale_mas(
    wavelength_nm: float,
    *,
    pupil_diameter_px: int = 256,
    fft_size: int = 512,
    diameter_m: float = SUBARU_DIAMETER_M,
) -> float:
    """Compute focal pixel scale in milliarcseconds from ``(D_pupil_px / N_FFT) * (lambda / D)``."""
    if not (math.isfinite(wavelength_nm) and wavelength_nm > 0.0):
        raise ValueError("wavelength_nm must be finite and positive")
    if not (math.isfinite(diameter_m) and diameter_m > 0.0):
        raise ValueError("diameter_m must be finite and positive")
    if pupil_diameter_px < 1 or fft_size < 1:
        raise ValueError("pupil_diameter_px and fft_size must be positive")
    rad_per_px = (float(pupil_diameter_px) / float(fft_size)) * (wavelength_nm * 1e-9 / float(diameter_m))
    return float(rad_per_px * (180.0 * 3600.0 * 1000.0 / math.pi))


def resolve_exposure_pixel_scales_mas(
    directory: ExposureLike,
    bands_nm: tuple[float, float] = (1250.0, 2200.0),
    *,
    pupil_diameter_px: int = 256,
    fft_size: int = 512,
    diameter_m: float = SUBARU_DIAMETER_M,
) -> tuple[float, float]:
    """Read ``(j_mas, k_mas)`` from ``meta.json['pixel_scale_mas']`` with ``0.5 * lambda / D`` fallback."""
    ref = coerce_exposure_ref(directory)
    meta = exposure_meta(ref)
    if meta:
        raw = meta.get("pixel_scale_mas")
        if raw is not None:
            if isinstance(raw, Mapping):
                lowered = {str(k).lower(): v for k, v in raw.items()}
                if "j" in lowered and "k" in lowered:
                    pair = (lowered["j"], lowered["k"])
                elif "psf_j" in lowered and "psf_k" in lowered:
                    pair = (lowered["psf_j"], lowered["psf_k"])
                else:
                    raise ValueError(f"Expected J and K keys in meta.json pixel_scale_mas in {ref}")
            elif isinstance(raw, (list, tuple)) and len(raw) == 2:
                pair = (raw[0], raw[1])
            else:
                raise ValueError(f"Unsupported meta.json pixel_scale_mas={raw!r} in {ref}")
            if any(isinstance(v, bool) or not math.isfinite(float(v)) or float(v) <= 0.0 for v in pair):
                raise ValueError(f"Nonpositive or invalid pixel_scale_mas={raw!r} in {ref}")
            return (float(pair[0]), float(pair[1]))

    return (
        analytical_pixel_scale_mas(
            bands_nm[0],
            pupil_diameter_px=pupil_diameter_px,
            fft_size=fft_size,
            diameter_m=diameter_m,
        ),
        analytical_pixel_scale_mas(
            bands_nm[1],
            pupil_diameter_px=pupil_diameter_px,
            fft_size=fft_size,
            diameter_m=diameter_m,
        ),
    )


def evaluate_phase_window(
    pred_phase: torch.Tensor | np.ndarray,
    target_phase: torch.Tensor | np.ndarray,
    pupil: torch.Tensor | np.ndarray,
) -> dict[str, float]:
    """Compute per-frame piston-removed phase RMS and signed piston drift in 1250 nm radians (float64)."""
    pred_np = pred_phase.detach().cpu().numpy() if torch.is_tensor(pred_phase) else np.asarray(pred_phase)
    targ_np = target_phase.detach().cpu().numpy() if torch.is_tensor(target_phase) else np.asarray(target_phase)
    pupil_np = pupil.detach().cpu().numpy() if torch.is_tensor(pupil) else np.asarray(pupil)

    if pred_np.ndim == 4 and pred_np.shape[0] == 1:
        pred_np = pred_np[0]
    if targ_np.ndim == 4 and targ_np.shape[0] == 1:
        targ_np = targ_np[0]

    if pupil_np.ndim != 2 or not (pupil_np > PUPIL_SUPPORT_EPS).any():
        raise ValueError("Expected 2D pupil with illuminated pixels")
    if pred_np.ndim != 3 or pred_np.shape != targ_np.shape or pred_np.shape[1:] != pupil_np.shape or len(pred_np) < 1:
        raise ValueError("Predicted and target phase sequences must have matching [T, H, W] shapes")

    illum = pupil_np > PUPIL_SUPPORT_EPS
    pred_i = np.asarray(pred_np[:, illum], dtype=np.float64)
    targ_i = np.asarray(targ_np[:, illum], dtype=np.float64)
    if not (np.isfinite(pred_i).all() and np.isfinite(targ_i).all()):
        raise ValueError("Nonfinite phase values over illuminated pupil")

    pred_piston = pred_i.mean(axis=-1, keepdims=True)
    targ_zero = targ_i - targ_i.mean(axis=-1, keepdims=True)
    pred_zero = pred_i - pred_piston

    per_frame_rms = np.sqrt(np.mean((pred_zero - targ_zero) ** 2, axis=-1))
    return {
        "phase_rms_rad": float(np.mean(per_frame_rms)),
        "signed_piston_rad": float(np.mean(pred_piston)),
        "abs_piston_rad": float(np.mean(np.abs(pred_piston))),
    }


def _inscribed_wing_r2_max(
    cx_px: np.ndarray,
    cy_px: np.ndarray,
    geom: StampGridGeometry,
) -> np.ndarray:
    """Compute squared border-safe inscribed outer-wing radius (in (lam/D)^2) around (cx_px, cy_px)."""
    center = float(geom.stamp // 2)
    margin_px = (
        np.minimum(
            np.minimum(center + cx_px, (geom.stamp - 1 - center) - cx_px),
            np.minimum(center + cy_px, (geom.stamp - 1 - center) - cy_px),
        )
        + 1.0
    )
    return (np.maximum(margin_px, 0.0) * geom.scale_lam_d_per_px) ** 2 * (1.0 - 1e-12)


def _adaptive_gaussian_centroids_batch(
    shapes: np.ndarray,
    flux: np.ndarray,
    cx0_px: np.ndarray,
    cy0_px: np.ndarray,
    geom: StampGridGeometry,
    *,
    eps: float = 1e-12,
    max_iters: int = 64,
    tol_px: float = 1e-13,
) -> tuple[np.ndarray, np.ndarray]:
    """Iteratively refine core-Gaussian-weighted centroids (sigma = core_radius_lam_d) to eliminate border-truncation bias."""
    cx = cx0_px.copy()
    cy = cy0_px.copy()
    active = flux > eps
    if not active.any():
        return cx, cy
    sig2_px = (geom.core_radius_lam_d / geom.scale_lam_d_per_px) ** 2
    xs = geom.xs_px[None, None, :]
    ys = geom.ys_px[None, :, None]
    for _ in range(max_iters):
        dx = xs - cx[:, None, None]
        dy = ys - cy[:, None, None]
        w = np.exp(-0.5 * (dx * dx + dy * dy) / sig2_px) * shapes
        w_sum = w.sum(axis=(-2, -1))
        valid = active & (w_sum > eps)
        if not valid.any():
            break
        denom = np.maximum(w_sum, eps)
        next_cx = np.where(valid, (w * xs).sum(axis=(-2, -1)) / denom, cx)
        next_cy = np.where(valid, (w * ys).sum(axis=(-2, -1)) / denom, cy)
        delta = float(np.max(np.maximum(np.abs(next_cx - cx), np.abs(next_cy - cy))))
        cx, cy = next_cx, next_cy
        if delta < tol_px:
            break
    return cx, cy


def _quadrupole_moments_batch(
    shapes: np.ndarray,
    cx_px: np.ndarray,
    cy_px: np.ndarray,
    geom: StampGridGeometry,
    *,
    r2_max: np.ndarray | None = None,
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Compute core-Gaussian (sigma=2.44 lam/D) and inscribed circular outer-wing quadrupole moments."""
    dx = (geom.xs_px[None, None, :] - cx_px[:, None, None]) * geom.scale_lam_d_per_px
    dy = (geom.ys_px[None, :, None] - cy_px[:, None, None]) * geom.scale_lam_d_per_px
    dx2 = dx * dx
    dy2 = dy * dy
    dxy = dx * dy
    r2 = dx2 + dy2

    core_r2_thresh = geom.core_radius_lam_d ** 2
    r2_bound = _inscribed_wing_r2_max(cx_px, cy_px, geom) if r2_max is None else r2_max
    w_core = np.exp(-0.5 * r2 / core_r2_thresh)
    w_wing = np.where(
        r2_bound[:, None, None] > core_r2_thresh,
        (r2 > core_r2_thresh) & (r2 < r2_bound[:, None, None]),
        r2 > core_r2_thresh,
    ).astype(np.float64)

    out: dict[str, np.ndarray] = {}
    for prefix, weight in (("core", w_core), ("wing", w_wing)):
        ws = weight * shapes
        norm = ws.sum(axis=(-2, -1)) + eps
        q_xx = (ws * dx2).sum(axis=(-2, -1)) / norm
        q_yy = (ws * dy2).sum(axis=(-2, -1)) / norm
        q_xy = (ws * dxy).sum(axis=(-2, -1)) / norm
        size_r2 = q_xx + q_yy
        e1 = (q_xx - q_yy) / (size_r2 + eps)
        e2 = (2.0 * q_xy) / (size_r2 + eps)
        out[f"{prefix}_e1"] = e1
        out[f"{prefix}_e2"] = e2
        out[f"{prefix}_r2"] = size_r2
    return out


@dataclass(frozen=True)
class _DeviceStampGeometry:
    """Cached IEEE float64/bool device-resident projection tensors derived from :class:`StampGridGeometry`."""

    xs_px: torch.Tensor
    ys_px: torch.Tensor
    radial_proj: torch.Tensor
    mtf_proj: torch.Tensor
    mask_core: torch.Tensor
    mask_ao: torch.Tensor
    mask_wings: torch.Tensor
    mtf_passband_mask: torch.Tensor
    beyond_cutoff_mask: torch.Tensor
    zone_col_masks: dict[str, torch.Tensor]
    has_mtf_passband: bool
    has_beyond_cutoff: bool
    has_zone_cols: dict[str, bool]


_DEVICE_GEOM_CACHE_MAX_ENTRIES: int = 32
_DEVICE_GEOM_CACHE_LOCK = threading.Lock()
_DEVICE_GEOM_CACHE: OrderedDict[tuple[int, torch.device], tuple[weakref.ref[StampGridGeometry], _DeviceStampGeometry]] = OrderedDict()


def _resolve_stamp_metric_device(
    pred_stamps: torch.Tensor | np.ndarray,
    target_stamps: torch.Tensor | np.ndarray,
    device: torch.device | str | None,
) -> torch.device:
    """Resolve IEEE float64 reduction device (CUDA if requested/present, else CPU; MPS always falls back to CPU)."""
    if device is not None:
        req_dev = torch.device(device)
    elif torch.is_tensor(pred_stamps) and pred_stamps.device.type == "cuda":
        req_dev = pred_stamps.device
    elif torch.is_tensor(target_stamps) and target_stamps.device.type == "cuda":
        req_dev = target_stamps.device
    else:
        req_dev = torch.device("cpu")
    if req_dev.type == "mps":
        return torch.device("cpu")
    return req_dev


def _get_device_stamp_geometry(
    geom: StampGridGeometry,
    compute_device: torch.device,
) -> _DeviceStampGeometry:
    """Fetch or upload float64/bool :class:`StampGridGeometry` tensors onto ``compute_device`` (bounded weakref cache)."""
    cache_key = (id(geom), compute_device)
    with _DEVICE_GEOM_CACHE_LOCK:
        cached = _DEVICE_GEOM_CACHE.get(cache_key)
        if cached is not None:
            ref_obj, dev_geom = cached
            if ref_obj() is geom:
                _DEVICE_GEOM_CACHE.move_to_end(cache_key)
                return dev_geom
            _DEVICE_GEOM_CACHE.pop(cache_key, None)

    zone_col_np = {
        zone: np.array([z == zone for z in geom.radial_zones], dtype=bool)
        for zone in RADIAL_ZONES
    }
    dev_geom = _DeviceStampGeometry(
        xs_px=torch.from_numpy(np.ascontiguousarray(geom.xs_px, dtype=np.float64)).to(
            device=compute_device, dtype=torch.float64
        ),
        ys_px=torch.from_numpy(np.ascontiguousarray(geom.ys_px, dtype=np.float64)).to(
            device=compute_device, dtype=torch.float64
        ),
        radial_proj=torch.from_numpy(np.ascontiguousarray(geom.radial_proj, dtype=np.float64)).to(
            device=compute_device, dtype=torch.float64
        ),
        mtf_proj=torch.from_numpy(np.ascontiguousarray(geom.mtf_proj, dtype=np.float64)).to(
            device=compute_device, dtype=torch.float64
        ),
        mask_core=torch.from_numpy(np.ascontiguousarray(geom.mask_core, dtype=bool)).to(
            device=compute_device, dtype=torch.bool
        ),
        mask_ao=torch.from_numpy(np.ascontiguousarray(geom.mask_ao, dtype=bool)).to(
            device=compute_device, dtype=torch.bool
        ),
        mask_wings=torch.from_numpy(np.ascontiguousarray(geom.mask_wings, dtype=bool)).to(
            device=compute_device, dtype=torch.bool
        ),
        mtf_passband_mask=torch.from_numpy(np.ascontiguousarray(geom.mtf_passband_mask, dtype=bool)).to(
            device=compute_device, dtype=torch.bool
        ),
        beyond_cutoff_mask=torch.from_numpy(np.ascontiguousarray(geom.beyond_cutoff_mask, dtype=bool)).to(
            device=compute_device, dtype=torch.bool
        ),
        zone_col_masks={
            zone: torch.from_numpy(mask_np).to(device=compute_device, dtype=torch.bool)
            for zone, mask_np in zone_col_np.items()
        },
        has_mtf_passband=bool(geom.mtf_passband_mask.any()),
        has_beyond_cutoff=bool(geom.beyond_cutoff_mask.any()),
        has_zone_cols={zone: bool(mask_np.any()) for zone, mask_np in zone_col_np.items()},
    )

    def _evict_dead(dead_ref: weakref.ref[StampGridGeometry]) -> None:
        with _DEVICE_GEOM_CACHE_LOCK:
            cur = _DEVICE_GEOM_CACHE.get(cache_key)
            if cur is not None and cur[0] is dead_ref:
                _DEVICE_GEOM_CACHE.pop(cache_key, None)

    geom_ref = weakref.ref(geom, _evict_dead)
    with _DEVICE_GEOM_CACHE_LOCK:
        _DEVICE_GEOM_CACHE[cache_key] = (geom_ref, dev_geom)
        _DEVICE_GEOM_CACHE.move_to_end(cache_key)
        while len(_DEVICE_GEOM_CACHE) > _DEVICE_GEOM_CACHE_MAX_ENTRIES:
            _DEVICE_GEOM_CACHE.popitem(last=False)
    return dev_geom


def _inscribed_wing_r2_max_torch(
    cx_px: torch.Tensor,
    cy_px: torch.Tensor,
    geom: StampGridGeometry,
) -> torch.Tensor:
    """Device-native float64 squared border-safe inscribed outer-wing radius (in (lam/D)^2)."""
    center = float(geom.stamp // 2)
    margin_px = (
        torch.minimum(
            torch.minimum(center + cx_px, (geom.stamp - 1 - center) - cx_px),
            torch.minimum(center + cy_px, (geom.stamp - 1 - center) - cy_px),
        )
        + 1.0
    )
    return (torch.clamp(margin_px, min=0.0) * geom.scale_lam_d_per_px).square() * (1.0 - 1e-12)


def _adaptive_gaussian_centroids_batch_torch(
    shapes: torch.Tensor,
    flux: torch.Tensor,
    cx0_px: torch.Tensor,
    cy0_px: torch.Tensor,
    geom: StampGridGeometry,
    dev_geom: _DeviceStampGeometry,
    *,
    eps: float = 1e-12,
    max_iters: int = 64,
    tol_px: float = 1e-13,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Device-native float64 iterative core-Gaussian-weighted centroid refinement."""
    cx = cx0_px.clone()
    cy = cy0_px.clone()
    active = flux > eps
    if not bool(active.any().item()):
        return cx, cy
    sig2_px = (geom.core_radius_lam_d / geom.scale_lam_d_per_px) ** 2
    xs = dev_geom.xs_px[None, None, :]
    ys = dev_geom.ys_px[None, :, None]
    for _ in range(max_iters):
        dx = xs - cx[:, None, None]
        dy = ys - cy[:, None, None]
        w = torch.exp(-0.5 * (dx * dx + dy * dy) / sig2_px) * shapes
        w_sum = w.sum(dim=(-2, -1))
        valid = active & (w_sum > eps)
        if not bool(valid.any().item()):
            break
        denom = torch.clamp(w_sum, min=eps)
        next_cx = torch.where(valid, (w * xs).sum(dim=(-2, -1)) / denom, cx)
        next_cy = torch.where(valid, (w * ys).sum(dim=(-2, -1)) / denom, cy)
        delta = float(torch.maximum((next_cx - cx).abs(), (next_cy - cy).abs()).max().item())
        cx, cy = next_cx, next_cy
        if delta < tol_px:
            break
    return cx, cy


def _quadrupole_moments_batch_torch(
    shapes: torch.Tensor,
    cx_px: torch.Tensor,
    cy_px: torch.Tensor,
    geom: StampGridGeometry,
    dev_geom: _DeviceStampGeometry,
    *,
    r2_max: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Device-native float64 core-Gaussian and inscribed circular outer-wing quadrupole moments."""
    dx = (dev_geom.xs_px[None, None, :] - cx_px[:, None, None]) * geom.scale_lam_d_per_px
    dy = (dev_geom.ys_px[None, :, None] - cy_px[:, None, None]) * geom.scale_lam_d_per_px
    dx2 = dx * dx
    dy2 = dy * dy
    dxy = dx * dy
    r2 = dx2 + dy2

    core_r2_thresh = geom.core_radius_lam_d ** 2
    r2_bound = _inscribed_wing_r2_max_torch(cx_px, cy_px, geom) if r2_max is None else r2_max
    w_core = torch.exp(-0.5 * r2 / core_r2_thresh)
    r2_bound_3d = r2_bound[:, None, None]
    w_wing = torch.where(
        r2_bound_3d > core_r2_thresh,
        (r2 > core_r2_thresh) & (r2 < r2_bound_3d),
        r2 > core_r2_thresh,
    ).to(dtype=torch.float64)

    out: dict[str, torch.Tensor] = {}
    for prefix, weight in (("core", w_core), ("wing", w_wing)):
        ws = weight * shapes
        norm = ws.sum(dim=(-2, -1)) + eps
        q_xx = (ws * dx2).sum(dim=(-2, -1)) / norm
        q_yy = (ws * dy2).sum(dim=(-2, -1)) / norm
        q_xy = (ws * dxy).sum(dim=(-2, -1)) / norm
        size_r2 = q_xx + q_yy
        e1 = (q_xx - q_yy) / (size_r2 + eps)
        e2 = (2.0 * q_xy) / (size_r2 + eps)
        out[f"{prefix}_e1"] = e1
        out[f"{prefix}_e2"] = e2
        out[f"{prefix}_r2"] = size_r2
    return out


_GL8_NODES_NP, _GL8_WEIGHTS_NP = np.polynomial.legendre.leggauss(8)
_GL8_T_NP = np.ascontiguousarray(0.5 * (_GL8_NODES_NP + 1.0), dtype=np.float64)
_GL8_W_NP = np.ascontiguousarray(0.5 * _GL8_WEIGHTS_NP, dtype=np.float64)


def _circle_square_overlap_flux_torch(
    stamps: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    radii: torch.Tensor,
    xs: torch.Tensor,
    ys: torch.Tensor,
    gl_t: torch.Tensor,
    gl_w: torch.Tensor,
    *,
    cell_size: float = 1.0,
) -> torch.Tensor:
    """Compute exact-interval 8-point Gauss-Legendre circular-aperture flux on ``[B, H, W]`` pixel squares."""
    dx = xs[None, None, :] - cx[:, None, None]  # [B, 1, W]
    dy = ys[None, :, None] - cy[:, None, None]  # [B, H, 1]
    half = 0.5 * float(cell_size)
    u0 = dx - half
    u1 = dx + half
    v0 = dy - half
    v1 = dy + half
    r2 = (radii * radii)[:, None, None]

    max_u2 = torch.maximum(u0 * u0, u1 * u1)
    max_v2 = torch.maximum(v0 * v0, v1 * v1)
    min_u = torch.clamp(torch.maximum(u0, -u1), min=0.0)
    min_v = torch.clamp(torch.maximum(v0, -v1), min=0.0)

    inside = (max_u2 + max_v2) <= r2
    outside = (min_u * min_u + min_v * min_v) >= r2
    partial = (~inside) & (~outside)

    flux_in = (stamps * inside.to(dtype=torch.float64)).sum(dim=(-2, -1))
    if not bool(partial.any().item()):
        return flux_in

    b_idx, iy, ix = partial.nonzero(as_tuple=True)
    rb = radii[b_idx]
    u0_p = u0[b_idx, 0, ix]
    u1_p = u1[b_idx, 0, ix]
    v0_p = v0[b_idx, iy, 0]
    v1_p = v1[b_idx, iy, 0]

    a = torch.maximum(u0_p, -rb)
    b = torch.minimum(u1_p, rb)
    span = torch.clamp(b - a, min=0.0)
    u_q = a[:, None] + span[:, None] * gl_t[None, :]  # [N_part, 8]
    h_q = torch.sqrt(torch.clamp(rb[:, None].square() - u_q.square(), min=0.0))
    len_v = torch.clamp(torch.minimum(v1_p[:, None], h_q) - torch.maximum(v0_p[:, None], -h_q), min=0.0)
    frac = (span * (len_v * gl_w[None, :]).sum(dim=-1)) / float(cell_size * cell_size)

    flux_part = torch.zeros_like(flux_in)
    flux_part.index_add_(0, b_idx, stamps[b_idx, iy, ix] * frac)
    return flux_in + flux_part


def _evaluate_local_fourier_grid_torch(
    f_spec: torch.Tensor,
    freqs: torch.Tensor,
    nyq_mask: torch.Tensor,
    y_pts: torch.Tensor,
    x_pts: torch.Tensor,
    stamp_side: int,
) -> torch.Tensor:
    """Evaluate real trigonometric interpolant of ``[B, S, S]`` stamps at separable ``(y_pts [B, Ny], x_pts [B, Nx])``."""
    scale = (2.0 * math.pi) / float(stamp_side)
    ang_y = scale * y_pts[:, :, None] * freqs[None, None, :]
    ang_x = scale * x_pts[:, :, None] * freqs[None, None, :]
    nyq_3d = nyq_mask[None, None, :]
    ey = torch.complex(ang_y.cos(), torch.where(nyq_3d, torch.zeros_like(ang_y), ang_y.sin()))
    ex = torch.complex(ang_x.cos(), torch.where(nyq_3d, torch.zeros_like(ang_x), ang_x.sin()))
    return torch.matmul(torch.matmul(ey, f_spec), ex.transpose(-2, -1)).real / float(stamp_side * stamp_side)


def _subpixel_strehl_fwhm_ee50_batch_torch(
    stamps: torch.Tensor,
    f_spec: torch.Tensor,
    flux: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    xs: torch.Tensor,
    ys: torch.Tensor,
    dl_peaks: torch.Tensor,
    scales_mas: torch.Tensor,
    gl_t: torch.Tensor,
    gl_w: torch.Tensor,
    *,
    eps: float = 1e-12,
    nyquist_sampled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute unclamped sub-pixel Fourier-peak Strehl, continuous radial FWHM (mas), and unit-Parseval EE50 (mas)."""
    b_size, s_side, _ = stamps.shape
    dev = stamps.device
    center = float(s_side // 2)

    freqs = torch.fft.fftfreq(s_side, device=dev, dtype=torch.float64) * float(s_side)
    nyq_mask = (freqs == -0.5 * float(s_side)) if (s_side % 2 == 0) else torch.zeros(s_side, device=dev, dtype=torch.bool)

    # 1. Unclamped sub-pixel Fourier-interpolated peak Strehl (2-stage zoom + quadratic refinement).
    flat_idx = stamps.reshape(b_size, -1).argmax(dim=-1)
    y_max = (flat_idx // s_side).to(dtype=torch.float64)
    x_max = (flat_idx % s_side).to(dtype=torch.float64)
    disc_peak = stamps.reshape(b_size, -1).amax(dim=-1)

    offs1 = torch.linspace(-0.75, 0.75, 13, device=dev, dtype=torch.float64)
    p1 = _evaluate_local_fourier_grid_torch(
        f_spec, freqs, nyq_mask, y_max[:, None] + offs1[None, :], x_max[:, None] + offs1[None, :], s_side
    )
    idx1 = p1.reshape(b_size, -1).argmax(dim=-1)
    y1 = y_max + offs1[idx1 // 13]
    x1 = x_max + offs1[idx1 % 13]

    offs2 = torch.linspace(-0.125, 0.125, 9, device=dev, dtype=torch.float64)
    p2 = _evaluate_local_fourier_grid_torch(
        f_spec, freqs, nyq_mask, y1[:, None] + offs2[None, :], x1[:, None] + offs2[None, :], s_side
    )
    idx2 = p2.reshape(b_size, -1).argmax(dim=-1)
    iy2 = idx2 // 9
    ix2 = idx2 % 9
    y_sub = y1 + offs2[iy2]
    x_sub = x1 + offs2[ix2]
    peak_sub = p2.reshape(b_size, -1).amax(dim=-1)

    step2 = 0.03125
    iy_c = iy2.clamp(1, 7)
    ix_c = ix2.clamp(1, 7)
    b_ar = torch.arange(b_size, device=dev)
    vy_m, vy_0, vy_p = p2[b_ar, iy_c - 1, ix2], p2[b_ar, iy_c, ix2], p2[b_ar, iy_c + 1, ix2]
    vx_m, vx_0, vx_p = p2[b_ar, iy2, ix_c - 1], p2[b_ar, iy2, ix_c], p2[b_ar, iy2, ix_c + 1]
    denom_y = vy_m - 2.0 * vy_0 + vy_p
    denom_x = vx_m - 2.0 * vx_0 + vx_p
    dy_ref = torch.where(
        (iy2 > 0) & (iy2 < 8) & (denom_y < -1e-18),
        0.5 * (vy_m - vy_p) / torch.clamp(denom_y, max=-1e-18),
        0.0,
    ).clamp(-0.5, 0.5)
    dx_ref = torch.where(
        (ix2 > 0) & (ix2 < 8) & (denom_x < -1e-18),
        0.5 * (vx_m - vx_p) / torch.clamp(denom_x, max=-1e-18),
        0.0,
    ).clamp(-0.5, 0.5)
    y_sub = y_sub + dy_ref * step2
    x_sub = x_sub + dx_ref * step2
    peak_ref = _evaluate_local_fourier_grid_torch(
        f_spec, freqs, nyq_mask, y_sub[:, None], x_sub[:, None], s_side
    )[:, 0, 0]
    peak_final = torch.maximum(torch.maximum(peak_ref, peak_sub), disc_peak)
    strehl = torch.where(flux > eps, peak_final / dl_peaks, 0.0)

    # 2. Continuous sub-pixel radial FWHM centered on (y_sub, x_sub) (0.25 px local Fourier + outer raw shells).
    h_sub = 0.25
    fwhm_span = min(6.0, max(0.5, 0.5 * float(s_side) - 1.0))
    n_fwhm_pts = int(round((2.0 * fwhm_span) / h_sub)) + 1
    offs_f = torch.linspace(-fwhm_span, fwhm_span, n_fwhm_pts, device=dev, dtype=torch.float64)
    patch_f = _evaluate_local_fourier_grid_torch(
        f_spec, freqs, nyq_mask, y_sub[:, None] + offs_f[None, :], x_sub[:, None] + offs_f[None, :], s_side
    )
    py_g, px_g = torch.meshgrid(offs_f, offs_f, indexing="ij")
    r_g = torch.hypot(py_g, px_g).reshape(-1)
    r_bins = torch.round(r_g / h_sub).to(dtype=torch.long)
    n_bins_in = int(round(fwhm_span / h_sub)) + 1
    pf_flat = patch_f.reshape(b_size, -1)

    r_grid_cols: list[torch.Tensor] = []
    v_grid_cols: list[torch.Tensor] = []
    for k in range(n_bins_in):
        m = r_bins == k
        if bool(m.any().item()):
            r_grid_cols.append(r_g[m].mean())
            v_grid_cols.append(pf_flat[:, m].mean(dim=-1))
    r_grid_in = torch.stack(r_grid_cols, dim=0)  # [K_in]
    v_grid_in = torch.stack(v_grid_cols, dim=-1)  # [B, K_in]
    v_grid_in[:, 0] = peak_final

    half_p = 0.5 * peak_final
    below_in = v_grid_in <= half_p[:, None]
    has_cross_in = below_in.any(dim=-1)
    first_in = below_in.to(dtype=torch.long).argmax(dim=-1)  # [B]
    prev_in = (first_in - 1).clamp_min(0)
    v0_in = v_grid_in[b_ar, prev_in]
    v1_in = v_grid_in[b_ar, first_in]
    r0_in = r_grid_in[prev_in]
    r1_in = r_grid_in[first_in]
    t_in = torch.where(v0_in > v1_in, (v0_in - half_p) / torch.clamp(v0_in - v1_in, min=1e-30), 1.0)
    r_half_in = torch.where(first_in == 0, torch.zeros_like(r1_in), r0_in + t_in * (r1_in - r0_in))
    fwhm_px = torch.where((flux > eps) & (peak_final > eps), 2.0 * r_half_in, 0.0)

    need_outer = (flux > eps) & (peak_final > eps) & (~has_cross_in)
    if bool(need_outer.any().item()):
        outer_indices = need_outer.nonzero(as_tuple=False).flatten().tolist()
        last_r_in = float(r_grid_in[-1].item())
        for b_i in outer_indices:
            r_raw = torch.hypot(ys[:, None] - (y_sub[b_i] - center), xs[None, :] - (x_sub[b_i] - center)).reshape(-1)
            s_flat = stamps[b_i].reshape(-1)
            sh = torch.round(r_raw * 2.0).to(dtype=torch.long)
            max_sh = int(sh.max().item())
            start_sh = int(math.floor(last_r_in * 2.0)) + 1
            r_half_val = float(r_raw.max().item())
            prev_r = last_r_in
            prev_v = float(v_grid_in[b_i, -1].item())
            hp_val = float(half_p[b_i].item())
            for k in range(start_sh, max_sh + 1):
                mk = sh == k
                if not bool(mk.any().item()):
                    continue
                rk = float(r_raw[mk].mean().item())
                vk = float(s_flat[mk].mean().item())
                if vk <= hp_val:
                    r_half_val = (
                        prev_r + (prev_v - hp_val) / (prev_v - vk) * (rk - prev_r)
                        if prev_v > vk
                        else rk
                    )
                    break
                prev_r, prev_v = rk, vk
            fwhm_px[b_i] = 2.0 * r_half_val

    fwhm_mas = fwhm_px * scales_mas

    # 3. Unit-total-Parseval-starlight continuous-aperture EE50 (raw cumsum == 0.50; NaN if flux < 0.50).
    has_ee50 = flux >= 0.50
    ee50_px = torch.full((b_size,), float("nan"), device=dev, dtype=torch.float64)
    if bool(has_ee50.any().item()):
        idx_v = has_ee50.nonzero(as_tuple=False).flatten()
        n_v = int(idx_v.numel())
        st_v = stamps[idx_v]
        f_v = f_spec[idx_v]
        cx_v = cx[idx_v]
        cy_v = cy[idx_v]

        if nyquist_sampled:
            half_span = min(6.0, max(0.5, 0.5 * float(s_side) - 1.0))
            n_sub = max(4, int(round((2.0 * half_span) / h_sub)))
            sub_offs = (torch.arange(n_sub, device=dev, dtype=torch.float64) + 0.5 - 0.5 * float(n_sub)) * h_sub
            r_sub_max = max(0.5, half_span - 0.5)

            core_patch = _evaluate_local_fourier_grid_torch(
                f_v,
                freqs,
                nyq_mask,
                (cy_v + center)[:, None] + sub_offs[None, :],
                (cx_v + center)[:, None] + sub_offs[None, :],
                s_side,
            )
            # Only use Fourier-upsampled core when the stamp is Nyquist-sampled without Gibbs/sinc ringing.
            # Undersampled detectors (scale_lam_d_per_px > 0.5, e.g. IRCS 20.57 / 52.77 mas/px) and
            # non-bandlimited spikes fall through directly to exact 8-point Gauss-Legendre pixel-square
            # circular aperture overlap so EE50 stays smooth across all sub-pixel phases.
            is_bandlimited_core = core_patch.amin(dim=(-2, -1)) >= (-0.02 * core_patch.amax(dim=(-2, -1)))
            core_cell_flux = core_patch.clamp_min(0.0) * (h_sub * h_sub)

            z0 = torch.zeros(n_v, device=dev, dtype=torch.float64)
            e_sub_max = _circle_square_overlap_flux_torch(
                core_cell_flux,
                z0,
                z0,
                torch.full((n_v,), r_sub_max, device=dev, dtype=torch.float64),
                sub_offs,
                sub_offs,
                gl_t,
                gl_w,
                cell_size=h_sub,
            )
            use_core = is_bandlimited_core & (e_sub_max >= 0.50)
        else:
            use_core = torch.zeros((n_v,), device=dev, dtype=torch.bool)
        ee_v = torch.empty(n_v, device=dev, dtype=torch.float64)

        if bool(use_core.any().item()):
            ic = use_core.nonzero(as_tuple=False).flatten()
            zc = torch.zeros(ic.numel(), device=dev, dtype=torch.float64)
            lo = torch.zeros_like(zc)
            hi = torch.full_like(zc, r_sub_max)
            st_c = core_cell_flux[ic]
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                em = _circle_square_overlap_flux_torch(
                    st_c, zc, zc, mid, sub_offs, sub_offs, gl_t, gl_w, cell_size=h_sub
                )
                lo = torch.where(em < 0.50, mid, lo)
                hi = torch.where(em >= 0.50, mid, hi)
            ee_v[ic] = 0.5 * (lo + hi)

        use_outer = ~use_core
        if bool(use_outer.any().item()):
            io = use_outer.nonzero(as_tuple=False).flatten()
            lo = torch.zeros(io.numel(), device=dev, dtype=torch.float64)
            hi = torch.full((io.numel(),), math.hypot(float(s_side), float(s_side)), device=dev, dtype=torch.float64)
            st_o = st_v[io]
            cx_o = cx_v[io]
            cy_o = cy_v[io]
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                em = _circle_square_overlap_flux_torch(
                    st_o, cx_o, cy_o, mid, xs, ys, gl_t, gl_w, cell_size=1.0
                )
                lo = torch.where(em < 0.50, mid, lo)
                hi = torch.where(em >= 0.50, mid, hi)
            ee_v[io] = 0.5 * (lo + hi)

        ee50_px[idx_v] = ee_v

    ee50_mas = ee50_px * scales_mas
    return strehl, fwhm_mas, ee50_mas


def _resolve_dl_peaks_array(
    m_total: int,
    geom: StampGridGeometry,
    *,
    pupil: torch.Tensor | np.ndarray | None,
    dl_peaks: float | Sequence[float] | np.ndarray | None,
) -> np.ndarray:
    """Resolve diffraction-limited reference peak intensities ``[M]`` in float64."""
    if dl_peaks is not None:
        arr = np.broadcast_to(np.asarray(dl_peaks, dtype=np.float64), (m_total,)).copy()
        if not np.isfinite(arr).all() or (arr <= 0.0).any():
            raise ValueError("dl_peaks must be finite and strictly positive")
        return arr
    if pupil is not None:
        p_np = pupil.detach().cpu().numpy() if torch.is_tensor(pupil) else np.asarray(pupil)
        p_f64 = np.asarray(p_np, dtype=np.float64)
        if (
            p_f64.ndim != 2
            or not np.isfinite(p_f64).all()
            or (p_f64 < 0.0).any()
            or not (p_f64 > PUPIL_SUPPORT_EPS).any()
        ):
            raise ValueError("Supply a finite nonnegative 2D pupil amplitude with illuminated pixels")
        dl_val = float((p_f64.sum() ** 2) / ((float(geom.fft_size) ** 2) * float(np.square(p_f64).sum())))
        return np.full((m_total,), max(dl_val, 1e-12), dtype=np.float64)
    # Default filled circular aperture diffraction-limited peak (pi / 4) * (scale_lam_d_per_px)^2.
    warnings.warn(
        "evaluate_psf_stamp_batch: neither 'pupil' nor 'dl_peaks' was supplied; "
        "falling back to a filled circular aperture peak (pi/4)*scale_lam_d^2, "
        "which biases Strehl on obstructed apertures such as Subaru.",
        UserWarning,
        stacklevel=3,
    )
    dl_circ = (math.pi / 4.0) * (float(geom.scale_lam_d_per_px) ** 2)
    return np.full((m_total,), max(dl_circ, 1e-12), dtype=np.float64)


def _upsample_periodic_2d_lut(table: np.ndarray, *, factor: int = 4) -> np.ndarray:
    """Trigonometrically upsample a ``1.0 px``-periodic ``[N+1, N+1, C]`` LUT (even ``N``) to ``[U*N+1, U*N+1, C]``.

    Splits the Nyquist frequency ``N // 2`` symmetrically (``0.5`` each at ``+N // 2`` and ``-N // 2``)
    along both axes to preserve real-valued trigonometric interpolation, wraps ``[0, U*N)`` to ``[0, U*N]``,
    and pins exact rendered vertices ``[::U, ::U] = table``.
    """
    n_p1 = int(table.shape[0])
    n_per = n_p1 - 1
    u_fac = int(factor)
    if table.ndim != 3 or table.shape[0] != table.shape[1] or n_per < 2 or (n_per % 2) != 0 or u_fac < 2:
        return table.copy()
    if not bool(np.isfinite(table).all()):
        return table.copy()

    n_half = n_per // 2
    m_per = n_per * u_fac
    spec = np.fft.fft2(table[:n_per, :n_per, :], axes=(0, 1))
    pad = np.zeros((m_per, m_per, int(table.shape[2])), dtype=np.complex128)

    axis_map: tuple[tuple[slice, slice, float], ...] = (
        (slice(0, n_half), slice(0, n_half), 1.0),
        (slice(n_half + 1, n_per), slice(m_per - n_half + 1, m_per), 1.0),
        (slice(n_half, n_half + 1), slice(n_half, n_half + 1), 0.5),
        (slice(n_half, n_half + 1), slice(m_per - n_half, m_per - n_half + 1), 0.5),
    )
    for s0, d0, w0 in axis_map:
        for s1, d1, w1 in axis_map:
            pad[d0, d1, :] += (w0 * w1) * spec[s0, s1, :]

    up_per = np.fft.ifft2(pad, axes=(0, 1)).real * float(u_fac * u_fac)
    up_full = np.empty((m_per + 1, m_per + 1, int(table.shape[2])), dtype=np.float64)
    up_full[:m_per, :m_per, :] = up_per
    up_full[m_per, :m_per, :] = up_per[0, :, :]
    up_full[:m_per, m_per, :] = up_per[:, 0, :]
    up_full[m_per, m_per, :] = up_per[0, 0, :]
    up_full[::u_fac, ::u_fac, :] = table
    up_full[..., 0] = np.maximum(up_full[..., 0], 1e-12)
    return up_full


class PolychromaticDLReference:
    """Pixel-phase-matched diffraction-limited reference for a 1D :class:`SpectralFilter`.

    For Nyquist-sampled filters (``scale_lam_d_per_px <= 0.5``), the diffraction-limited peak,
    FWHM, and EE50 are sub-pixel shift-invariant and computed once at ``(0, 0)``.
    For undersampled filters (``scale_lam_d_per_px > 0.5``, e.g., IRCS ``20.57`` or ``52.77 mas/px``
    with pixel integration), an aliased pixel-integrated PSF depends strongly on sub-pixel phase;
    this helper estimates the sub-pixel shift via 5x5 windowed-centroid inversion against the
    filter's own diffraction-limited 1D pixel-phase LUT, serves interior stamps
    (``max(|iy_rel|, |ix_rel|) <= stamp // 4``) in ``O(1)`` via 2D bilinear interpolation on a
    precomputed ``[17, 17, 3]`` sub-pixel table of ``(dl_peak, dl_fwhm_mas, dl_ee50_mas)`` over
    ``[-0.5, +0.5]^2 px``, and falls back to projected ``O(Q)`` Chebyshev chunk-batched Matrix DTFT
    :meth:`render` for near-border stamps. Note that on aberrated undersampled stamps the resulting
    referenced Strehl is the pixelated peak ratio against an identically sampled diffraction-limited
    stamp rather than the continuous optical Strehl; predicted and target stamps share the same
    estimator so ``strehl_abs_error`` remains directly comparable.
    """

    def __init__(
        self,
        pupil: torch.Tensor | np.ndarray,
        spectral_filter: SpectralFilter,
        cfg: Any,
        *,
        geom: StampGridGeometry,
        pixel_scale_mas: float,
        device: torch.device | str | None = None,
        metric_device: torch.device | str | None = None,
    ) -> None:
        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.device = dev
        self.metric_device = (
            torch.device(metric_device)
            if metric_device is not None
            else (dev if dev.type == "cuda" else torch.device("cpu"))
        )
        self.geom = geom
        self.pixel_scale_mas = float(pixel_scale_mas)
        self.undersampled = bool(geom.scale_lam_d_per_px > 0.5 + 1e-6)
        self.stamp = int(cfg.stamp)
        self.ref_fft_size = int(cfg.fft_size)
        self._ref_nm = float(cfg.ref_nm)

        pupil_t = (
            _safe_to(pupil.detach(), device=dev, dtype=torch.float32)
            if torch.is_tensor(pupil)
            else _safe_to(torch.as_tensor(pupil), device=dev, dtype=torch.float32)
        )
        h_p, w_p = int(pupil_t.shape[-2]), int(pupil_t.shape[-1])
        pupil_px = max(h_p, w_p)
        self._pupil_px = pupil_px
        n_fft_otf = (
            max(self.ref_fft_size, 2 * h_p, 2 * w_p)
            if self.ref_fft_size < max(2 * h_p - 1, 2 * w_p - 1)
            else self.ref_fft_size
        )

        sf_dev = spectral_filter.to(device=dev, dtype=torch.float32)
        self._spectral_filter = sf_dev
        self._weights = sf_dev.weights.detach()
        self._gammas_f64 = sf_dev.zoom_factors(
            pupil_diameter_px=pupil_px,
            fft_size=self.ref_fft_size,
            device="cpu",
            dtype=torch.float64,
        ).detach()
        self._gammas = [float(v) for v in self._gammas_f64.tolist()]
        dar_y, dar_x = sf_dev.dar_shifts_px(
            pupil_diameter_px=pupil_px,
            fft_size=self.ref_fft_size,
            device="cpu",
            dtype=torch.float64,
        )
        self._dar_y_f64 = dar_y.detach()
        self._dar_x_f64 = dar_x.detach()
        self._dar_y = [float(v) for v in self._dar_y_f64.tolist()]
        self._dar_x = [float(v) for v in self._dar_x_f64.tolist()]
        self._max_dar_y = float(self._dar_y_f64.abs().max().item())
        self._max_dar_x = float(self._dar_x_f64.abs().max().item())
        self._max_dar = max(self._max_dar_y, self._max_dar_x)
        self._pixel_integration = bool(sf_dev.pixel_integration)

        cached_shift_bound = 0.5 + self._max_dar
        gam_q, dy_q, dx_q, w_q = self._build_quadrature_plan(
            stamp_side=self.stamp,
            max_shift_px=cached_shift_bound,
        )
        self._q_plan: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, float] = (
            gam_q,
            dy_q,
            dx_q,
            w_q,
            self.stamp,
            cached_shift_bound,
        )
        self.num_quadrature_nodes = int(gam_q.shape[0])

        with torch.inference_mode():
            zero_phase = torch.zeros((1, 1, h_p, w_p), device=dev, dtype=torch.float32)
            self._r_dl = coherent_pupil_lag_otf(
                zero_phase,
                pupil_t,
                float(sf_dev.effective_wavelength_nm),
                ref_nm=self._ref_nm,
                n_fft=n_fft_otf,
                frame_chunk=1,
            ).detach()
            self._a_dl = self._r_dl.real.to(dtype=torch.float32)
            b_cand = self._r_dl.imag.to(dtype=torch.float32) if self._r_dl.is_complex() else None
            self._has_imag = b_cand is not None and bool((b_cand != 0.0).any().item())
            self._b_dl = b_cand if self._has_imag else None

            self._lut_rad = min(2, max(1, (self.stamp - 1) // 2))
            self._grid_s = np.linspace(-0.5, 0.5, 41, dtype=np.float64)
            self._c_map_y: np.ndarray | None = None
            self._c_map_x: np.ndarray | None = None
            self._lut_2d_size: int = 17
            self._lut_2d_grid: np.ndarray = np.linspace(-0.5, 0.5, self._lut_2d_size, dtype=np.float64)
            self._lut_2d_table: np.ndarray | None = None
            self._lut_2d_lookup_table: np.ndarray | None = None

            if self.undersampled:
                g_n = self._lut_2d_size
                st_2d = self._render_2d_subpixel_lut_stamps(
                    torch.from_numpy(self._lut_2d_grid), chunk_size=32
                )
                ev_2d = evaluate_psf_stamp_batch(
                    st_2d,
                    st_2d,
                    pixel_scales_mas=self.pixel_scale_mas,
                    geometry=self.geom,
                    dl_peaks=1.0,
                    chunk_size=int(st_2d.shape[0]),
                    device=self.metric_device,
                )
                table = np.empty((g_n, g_n, 3), dtype=np.float64)
                table[..., 0] = np.maximum(
                    np.asarray(ev_2d["strehl_pred"], dtype=np.float64), 1e-12
                ).reshape(g_n, g_n)
                table[..., 1] = np.asarray(ev_2d["fwhm_pred_mas"], dtype=np.float64).reshape(g_n, g_n)
                table[..., 2] = np.asarray(ev_2d["ee50_pred_mas"], dtype=np.float64).reshape(g_n, g_n)
                self._lut_2d_table = table
                self._lut_2d_lookup_table = _upsample_periodic_2d_lut(table, factor=4)
                mid = g_n // 2
                self.dl0_peak = float(table[mid, mid, 0])
                self.dl0_fwhm_mas = float(table[mid, mid, 1])
                self.dl0_ee50_mas = float(table[mid, mid, 2])

                lut_side = min(2 * self._lut_rad + 7, self.stamp)
                if lut_side % 2 == 0 and lut_side < self.stamp:
                    lut_side += 1
                c_mid = lut_side // 2
                y0 = max(0, c_mid - self._lut_rad)
                y1 = min(lut_side, c_mid + self._lut_rad + 1)
                coords = np.arange(lut_side, dtype=np.float64) - float(c_mid)
                st_y_all, st_x_all = self._render_1d_lut_sweeps(
                    torch.from_numpy(self._grid_s), stamp_side=lut_side, chunk_size=32
                )
                st_y_np = st_y_all.float().cpu().numpy().astype(np.float64)
                st_x_np = st_x_all.float().cpu().numpy().astype(np.float64)
                sub_y = np.maximum(st_y_np[:, y0:y1, y0:y1], 0.0)
                sub_x = np.maximum(st_x_np[:, y0:y1, y0:y1], 0.0)
                cy_vals = (sub_y * coords[None, y0:y1, None]).sum(axis=(-2, -1)) / np.maximum(
                    sub_y.sum(axis=(-2, -1)), 1e-30
                )
                cx_vals = (sub_x * coords[None, None, y0:y1]).sum(axis=(-2, -1)) / np.maximum(
                    sub_x.sum(axis=(-2, -1)), 1e-30
                )
                self._c_map_y = np.maximum.accumulate(np.asarray(cy_vals, dtype=np.float64))
                self._c_map_x = np.maximum.accumulate(np.asarray(cx_vals, dtype=np.float64))
            else:
                dl0 = self.render(0.0, 0.0)
                dl0_m = evaluate_psf_stamp_batch(
                    dl0,
                    dl0,
                    pixel_scales_mas=self.pixel_scale_mas,
                    geometry=self.geom,
                    dl_peaks=1.0,
                    device=self.metric_device,
                )
                self.dl0_peak = max(float(dl0_m["strehl_pred"]), 1e-12)
                self.dl0_fwhm_mas = float(dl0_m["fwhm_pred_mas"])
                self.dl0_ee50_mas = float(dl0_m["ee50_pred_mas"])

    def _build_quadrature_plan(
        self,
        *,
        stamp_side: int,
        max_shift_px: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select projected ``O(Q)`` Chebyshev (or Brillouin-guarded exact ``M``) DL DTFT nodes."""
        wl_q_f64, w_q, _ = chebyshev_psf_quadrature(
            self._spectral_filter,
            pupil_diameter_px=self._pupil_px,
            ref_fft_size=self.ref_fft_size,
            stamp=int(stamp_side),
            max_shift_px=float(max_shift_px),
            ref_nm=self._ref_nm,
        )
        gammas_q_f64 = self._spectral_filter._zoom_factors_for_wavelengths(
            wl_q_f64,
            pupil_diameter_px=self._pupil_px,
            fft_size=self.ref_fft_size,
        ).detach()
        dar_y_q_f64, dar_x_q_f64 = self._spectral_filter._dar_shifts_for_wavelengths(
            wl_q_f64,
            pupil_diameter_px=self._pupil_px,
            fft_size=self.ref_fft_size,
        )
        w_q_dev = _safe_to(w_q.detach(), device=self.device, dtype=torch.float32)
        return gammas_q_f64, dar_y_q_f64.detach(), dar_x_q_f64.detach(), w_q_dev

    def _resolve_quadrature_plan(
        self,
        *,
        stamp_side: int,
        max_shift_px: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gam_q, dy_q, dx_q, w_q, cached_side, cached_shift = self._q_plan
        if int(stamp_side) == cached_side and float(max_shift_px) <= cached_shift + 1e-12:
            return gam_q, dy_q, dx_q, w_q
        return self._build_quadrature_plan(stamp_side=int(stamp_side), max_shift_px=float(max_shift_px))

    def _build_1d_dtft_factors(
        self,
        m_shifted_f64: torch.Tensor,
        ell_f64: torch.Tensor,
        gn_f64: torch.Tensor,
        sinc_f64: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build ``float64`` 1D cosine/sine Matrix-DTFT factors and split-cast safely to ``self.device`` ``float32``."""
        box_half = 0.5 if self._pixel_integration else 0.0
        ang = (2.0 * math.pi) * gn_f64[:, None, None] * (m_shifted_f64[:, :, None] * ell_f64[None, None, :])
        br = ((gn_f64[:, None] * (m_shifted_f64.abs() + box_half)) <= (0.5 + 1e-12)).to(dtype=torch.float64)[
            :, :, None
        ]
        cos_m = torch.cos(ang) * br
        sin_m = torch.sin(ang) * br
        if sinc_f64 is not None:
            cos_m = cos_m * sinc_f64[:, None, :]
            sin_m = sin_m * sinc_f64[:, None, :]
        return (
            _safe_to(cos_m, device=self.device, dtype=torch.float32),
            _safe_to(sin_m, device=self.device, dtype=torch.float32),
        )

    def _render_2d_subpixel_lut_stamps(
        self,
        grid_2d_f64: torch.Tensor,
        *,
        chunk_size: int = 32,
    ) -> torch.Tensor:
        """Render ``[G * G, S, S]`` DL stamps over ``grid_2d_f64 x grid_2d_f64`` via separable ``O(Q)`` DTFT."""
        side = self.stamp
        n_ref = self.ref_fft_size
        dev = self.device
        comp_dev = torch.device("cpu") if dev.type == "mps" else dev
        l_y, l_x = int(self._r_dl.shape[-2]), int(self._r_dl.shape[-1])
        g_n = int(grid_2d_f64.shape[0])
        g2d_cpu = _safe_to(grid_2d_f64.detach(), device=torch.device("cpu"), dtype=torch.float64)
        max_s = float(g2d_cpu.abs().max().item())
        g2d = _safe_to(g2d_cpu, device=comp_dev, dtype=torch.float64)
        gam_q, dy_q, dx_q, w_q = self._resolve_quadrature_plan(
            stamp_side=side,
            max_shift_px=max_s + self._max_dar,
        )
        m_1d = torch.arange(side, device=comp_dev, dtype=torch.float64) - float(side // 2)
        ell_y = torch.arange(l_y, device=comp_dev, dtype=torch.float64) - float(l_y // 2)
        ell_x = torch.arange(l_x, device=comp_dev, dtype=torch.float64) - float(l_x // 2)
        same_xy = (l_y == l_x) and bool(torch.equal(dy_q, dx_q))

        q_tot = int(gam_q.shape[0])
        step = max(1, int(chunk_size))
        c_step = max(1, min(step, 4_500_000 // max(1, g_n * side * max(l_y, l_x))))
        num_blocks = (1 << (((l_x + 31) // 32) - 1).bit_length()) if l_x > 64 else 1
        gy_step = max(1, min(g_n, 67_108_864 // max(1, c_step * num_blocks * side * g_n * side)))

        with _optical_autocast_disabled(dev), _ieee_fp32_matmul_context():
            a_mat = self._a_dl
            b_mat = self._b_dl
            has_imag = self._has_imag
            out = torch.zeros((g_n, g_n, side, side), device=dev, dtype=torch.float32)

            for s0 in range(0, q_tot, c_step):
                s1 = min(s0 + c_step, q_tot)
                c_len = s1 - s0
                g_c = _safe_to(gam_q[s0:s1], device=comp_dev, dtype=torch.float64)
                dy_c = _safe_to(dy_q[s0:s1], device=comp_dev, dtype=torch.float64)
                gn = g_c / float(n_ref)
                sinc_y = torch.sinc(gn[:, None] * ell_y[None, :]) if self._pixel_integration else None

                my_all = (m_1d[None, None, :] - (g2d[None, :, None] + dy_c[:, None, None])).reshape(c_len, g_n * side)
                cy_32, sy_32 = self._build_1d_dtft_factors(my_all, ell_y, gn, sinc_y)
                if same_xy:
                    cxt_32 = cy_32.transpose(-2, -1)
                    sxt_32 = sy_32.transpose(-2, -1)
                else:
                    dx_c = _safe_to(dx_q[s0:s1], device=comp_dev, dtype=torch.float64)
                    sinc_x = torch.sinc(gn[:, None] * ell_x[None, :]) if self._pixel_integration else None
                    mx_all = (m_1d[None, None, :] - (g2d[None, :, None] + dx_c[:, None, None])).reshape(
                        c_len, g_n * side
                    )
                    cx_32, sx_32 = self._build_1d_dtft_factors(mx_all, ell_x, gn, sinc_x)
                    cxt_32 = cx_32.transpose(-2, -1)
                    sxt_32 = sx_32.transpose(-2, -1)

                jac = _safe_to(gn * gn, device=dev, dtype=torch.float32)[:, None, None, None, None]
                w_c = w_q[s0:s1][:, None, None, None, None]

                if not has_imag:
                    cya = _dtft_pairwise_matmul(cy_32, a_mat).reshape(c_len, g_n, side, l_x)
                    sya = _dtft_pairwise_matmul(sy_32, a_mat).reshape(c_len, g_n, side, l_x)
                    for gy0 in range(0, g_n, gy_step):
                        gy1 = min(gy0 + gy_step, g_n)
                        gc = gy1 - gy0
                        cya_g = cya[:, gy0:gy1].reshape(c_len, gc * side, l_x)
                        sya_g = sya[:, gy0:gy1].reshape(c_len, gc * side, l_x)
                        raw = (
                            _dtft_pairwise_matmul(cya_g, cxt_32) - _dtft_pairwise_matmul(sya_g, sxt_32)
                        ).reshape(c_len, gc, side, g_n, side).permute(0, 1, 3, 2, 4)
                        out[gy0:gy1] = out[gy0:gy1] + (w_c * (jac * raw).clamp_min(0.0)).sum(dim=0)
                else:
                    assert b_mat is not None
                    re_y = (
                        _dtft_pairwise_matmul(cy_32, a_mat) + _dtft_pairwise_matmul(sy_32, b_mat)
                    ).reshape(c_len, g_n, side, l_x)
                    im_y = (
                        _dtft_pairwise_matmul(cy_32, b_mat) - _dtft_pairwise_matmul(sy_32, a_mat)
                    ).reshape(c_len, g_n, side, l_x)
                    for gy0 in range(0, g_n, gy_step):
                        gy1 = min(gy0 + gy_step, g_n)
                        gc = gy1 - gy0
                        re_g = re_y[:, gy0:gy1].reshape(c_len, gc * side, l_x)
                        im_g = im_y[:, gy0:gy1].reshape(c_len, gc * side, l_x)
                        raw = (
                            _dtft_pairwise_matmul(re_g, cxt_32) + _dtft_pairwise_matmul(im_g, sxt_32)
                        ).reshape(c_len, gc, side, g_n, side).permute(0, 1, 3, 2, 4)
                        out[gy0:gy1] = out[gy0:gy1] + (w_c * (jac * raw).clamp_min(0.0)).sum(dim=0)

            return out.clamp_min(0.0).reshape(g_n * g_n, side, side)

    def _render_1d_lut_sweeps(
        self,
        grid_s_f64: torch.Tensor,
        *,
        stamp_side: int,
        chunk_size: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized projected ``O(Q)`` IEEE-FP32 separable Matrix DTFT sweep over 1D sub-pixel ``grid_s_f64`` shifts."""
        side = int(stamp_side)
        n_ref = self.ref_fft_size
        dev = self.device
        comp_dev = torch.device("cpu") if dev.type == "mps" else dev
        l_y, l_x = int(self._r_dl.shape[-2]), int(self._r_dl.shape[-1])
        n_s = int(grid_s_f64.shape[0])
        gs_cpu = _safe_to(grid_s_f64.detach(), device=torch.device("cpu"), dtype=torch.float64)
        max_s = float(gs_cpu.abs().max().item())
        gs = _safe_to(gs_cpu, device=comp_dev, dtype=torch.float64)
        gam_q, dy_q, dx_q, w_q = self._resolve_quadrature_plan(
            stamp_side=side,
            max_shift_px=max_s + self._max_dar,
        )
        m_1d = torch.arange(side, device=comp_dev, dtype=torch.float64) - float(side // 2)
        ell_y = torch.arange(l_y, device=comp_dev, dtype=torch.float64) - float(l_y // 2)
        ell_x = torch.arange(l_x, device=comp_dev, dtype=torch.float64) - float(l_x // 2)
        same_xy = (l_y == l_x) and bool(torch.equal(dy_q, dx_q))

        with _optical_autocast_disabled(dev), _ieee_fp32_matmul_context():
            a_mat = self._a_dl
            b_mat = self._b_dl
            has_imag = self._has_imag
            out_y = torch.zeros((n_s, side, side), device=dev, dtype=torch.float32)
            out_x = torch.zeros((n_s, side, side), device=dev, dtype=torch.float32)
            q_tot = int(gam_q.shape[0])
            step = max(1, int(chunk_size))
            for s0 in range(0, q_tot, step):
                s1 = min(s0 + step, q_tot)
                c_len = s1 - s0
                g_c = _safe_to(gam_q[s0:s1], device=comp_dev, dtype=torch.float64)
                dy_c = _safe_to(dy_q[s0:s1], device=comp_dev, dtype=torch.float64)
                gn = g_c / float(n_ref)
                sinc_y = torch.sinc(gn[:, None] * ell_y[None, :]) if self._pixel_integration else None

                my0 = m_1d[None, :] - dy_c[:, None]
                cy0_32, sy0_32 = self._build_1d_dtft_factors(my0, ell_y, gn, sinc_y)
                my_all = (m_1d[None, None, :] - (gs[None, :, None] + dy_c[:, None, None])).reshape(c_len, n_s * side)
                cya_32, sya_32 = self._build_1d_dtft_factors(my_all, ell_y, gn, sinc_y)

                if same_xy:
                    cx0_t32 = cy0_32.transpose(-2, -1)
                    sx0_t32 = sy0_32.transpose(-2, -1)
                    cxa_t32 = cya_32.transpose(-2, -1)
                    sxa_t32 = sya_32.transpose(-2, -1)
                else:
                    dx_c = _safe_to(dx_q[s0:s1], device=comp_dev, dtype=torch.float64)
                    sinc_x = torch.sinc(gn[:, None] * ell_x[None, :]) if self._pixel_integration else None
                    mx0 = m_1d[None, :] - dx_c[:, None]
                    cx0_32, sx0_32 = self._build_1d_dtft_factors(mx0, ell_x, gn, sinc_x)
                    cx0_t32 = cx0_32.transpose(-2, -1)
                    sx0_t32 = sx0_32.transpose(-2, -1)
                    mx_all = (m_1d[None, None, :] - (gs[None, :, None] + dx_c[:, None, None])).reshape(
                        c_len, n_s * side
                    )
                    cxa_32, sxa_32 = self._build_1d_dtft_factors(mx_all, ell_x, gn, sinc_x)
                    cxa_t32 = cxa_32.transpose(-2, -1)
                    sxa_t32 = sxa_32.transpose(-2, -1)

                jac = _safe_to(gn * gn, device=dev, dtype=torch.float32)[:, None, None, None]
                w_c = w_q[s0:s1][:, None, None, None]
                if not has_imag:
                    acx0 = _dtft_pairwise_matmul(a_mat, cx0_t32)
                    asx0 = _dtft_pairwise_matmul(a_mat, sx0_t32)
                    raw_y = (
                        _dtft_pairwise_matmul(cya_32, acx0) - _dtft_pairwise_matmul(sya_32, asx0)
                    ).reshape(c_len, n_s, side, side)

                    cy0a = _dtft_pairwise_matmul(cy0_32, a_mat)
                    sy0a = _dtft_pairwise_matmul(sy0_32, a_mat)
                    raw_x = (
                        (_dtft_pairwise_matmul(cy0a, cxa_t32) - _dtft_pairwise_matmul(sy0a, sxa_t32))
                        .reshape(c_len, side, n_s, side)
                        .permute(0, 2, 1, 3)
                    )
                else:
                    assert b_mat is not None
                    acx0 = _dtft_pairwise_matmul(a_mat, cx0_t32) + _dtft_pairwise_matmul(b_mat, sx0_t32)
                    bcx0 = _dtft_pairwise_matmul(b_mat, cx0_t32) - _dtft_pairwise_matmul(a_mat, sx0_t32)
                    raw_y = (
                        _dtft_pairwise_matmul(cya_32, acx0) + _dtft_pairwise_matmul(sya_32, bcx0)
                    ).reshape(c_len, n_s, side, side)

                    re_y0 = _dtft_pairwise_matmul(cy0_32, a_mat) + _dtft_pairwise_matmul(sy0_32, b_mat)
                    im_y0 = _dtft_pairwise_matmul(cy0_32, b_mat) - _dtft_pairwise_matmul(sy0_32, a_mat)
                    raw_x = (
                        (_dtft_pairwise_matmul(re_y0, cxa_t32) + _dtft_pairwise_matmul(im_y0, sxa_t32))
                        .reshape(c_len, side, n_s, side)
                        .permute(0, 2, 1, 3)
                    )
                out_y = out_y + (w_c * (jac * raw_y).clamp_min(0.0)).sum(dim=0)
                out_x = out_x + (w_c * (jac * raw_x).clamp_min(0.0)).sum(dim=0)
            return out_y.clamp_min(0.0), out_x.clamp_min(0.0)

    def render(
        self,
        shift_y_px: float,
        shift_x_px: float,
        *,
        stamp_side: int | None = None,
        chunk_size: int = 32,
    ) -> torch.Tensor:
        """Render the diffraction-limited polychromatic stamp shifted by ``(shift_y_px, shift_x_px)``."""
        side = self.stamp if stamp_side is None else int(stamp_side)
        n_ref = self.ref_fft_size
        dev = self.device
        comp_dev = torch.device("cpu") if dev.type == "mps" else dev
        l_y, l_x = int(self._r_dl.shape[-2]), int(self._r_dl.shape[-1])
        req_shift = max(abs(float(shift_y_px)) + self._max_dar_y, abs(float(shift_x_px)) + self._max_dar_x)
        gam_q, dy_q, dx_q, w_q = self._resolve_quadrature_plan(
            stamp_side=side,
            max_shift_px=req_shift,
        )
        m_y = torch.arange(side, device=comp_dev, dtype=torch.float64) - float(side // 2)
        m_x = torch.arange(side, device=comp_dev, dtype=torch.float64) - float(side // 2)
        ell_y = torch.arange(l_y, device=comp_dev, dtype=torch.float64) - float(l_y // 2)
        ell_x = torch.arange(l_x, device=comp_dev, dtype=torch.float64) - float(l_x // 2)
        same_xy = (
            (l_y == l_x)
            and (float(shift_y_px) == float(shift_x_px))
            and bool(torch.equal(dy_q, dx_q))
        )

        with _optical_autocast_disabled(dev), _ieee_fp32_matmul_context():
            a_mat = self._a_dl
            b_mat = self._b_dl
            has_imag = self._has_imag
            out = torch.zeros((side, side), device=dev, dtype=torch.float32)
            q_tot = int(gam_q.shape[0])
            step = max(1, int(chunk_size))
            for s0 in range(0, q_tot, step):
                s1 = min(s0 + step, q_tot)
                g_c = _safe_to(gam_q[s0:s1], device=comp_dev, dtype=torch.float64)
                sy_c = float(shift_y_px) + _safe_to(dy_q[s0:s1], device=comp_dev, dtype=torch.float64)
                gn = g_c / float(n_ref)
                sinc_y = torch.sinc(gn[:, None] * ell_y[None, :]) if self._pixel_integration else None
                my_sh = m_y[None, :] - sy_c[:, None]
                cy32, sy32 = self._build_1d_dtft_factors(my_sh, ell_y, gn, sinc_y)
                if same_xy:
                    cxt32 = cy32.transpose(-2, -1)
                    sxt32 = sy32.transpose(-2, -1)
                else:
                    sx_c = float(shift_x_px) + _safe_to(dx_q[s0:s1], device=comp_dev, dtype=torch.float64)
                    sinc_x = torch.sinc(gn[:, None] * ell_x[None, :]) if self._pixel_integration else None
                    mx_sh = m_x[None, :] - sx_c[:, None]
                    cx32, sx32 = self._build_1d_dtft_factors(mx_sh, ell_x, gn, sinc_x)
                    cxt32 = cx32.transpose(-2, -1)
                    sxt32 = sx32.transpose(-2, -1)
                jac = _safe_to(gn * gn, device=dev, dtype=torch.float32)[:, None, None]
                if not has_imag:
                    raw = _dtft_pairwise_matmul(_dtft_pairwise_matmul(cy32, a_mat), cxt32) - _dtft_pairwise_matmul(
                        _dtft_pairwise_matmul(sy32, a_mat), sxt32
                    )
                else:
                    assert b_mat is not None
                    re_y = _dtft_pairwise_matmul(cy32, a_mat) + _dtft_pairwise_matmul(sy32, b_mat)
                    im_y = _dtft_pairwise_matmul(cy32, b_mat) - _dtft_pairwise_matmul(sy32, a_mat)
                    raw = _dtft_pairwise_matmul(re_y, cxt32) + _dtft_pairwise_matmul(im_y, sxt32)
                psf_c = (jac * raw).clamp_min(0.0)
                w_c = w_q[s0:s1][:, None, None]
                out = out + (w_c * psf_c).sum(dim=0)
            return out.clamp_min(0.0)

    def _lookup_2d_lut(self, frac_y: float, frac_x: float) -> tuple[float, float, float]:
        """Bilinearly interpolate ``(dl_peak, dl_fwhm_mas, dl_ee50_mas)`` from the upsampled sub-pixel LUT."""
        table = self._lut_2d_lookup_table if self._lut_2d_lookup_table is not None else self._lut_2d_table
        assert table is not None
        n_m1 = int(table.shape[0]) - 1
        fy = min(0.5, max(-0.5, float(frac_y)))
        fx = min(0.5, max(-0.5, float(frac_x)))
        uy = (fy + 0.5) * float(n_m1)
        ux = (fx + 0.5) * float(n_m1)
        i0 = min(n_m1 - 1, max(0, int(math.floor(uy))))
        j0 = min(n_m1 - 1, max(0, int(math.floor(ux))))
        i1 = i0 + 1
        j1 = j0 + 1
        ty = uy - float(i0)
        tx = ux - float(j0)
        vals = (
            (1.0 - ty) * (1.0 - tx) * table[i0, j0]
            + (1.0 - ty) * tx * table[i0, j1]
            + ty * (1.0 - tx) * table[i1, j0]
            + ty * tx * table[i1, j1]
        )
        return (max(float(vals[0]), 1e-12), float(vals[1]), float(vals[2]))

    def estimate_shift_px(self, stamp: torch.Tensor | np.ndarray) -> tuple[float, float]:
        """Estimate sub-pixel shift ``(dy_px, dx_px)`` by inverting the 5x5 windowed-centroid pixel-phase LUT."""
        arr = (
            stamp.detach().float().cpu().numpy().astype(np.float64)
            if torch.is_tensor(stamp)
            else np.asarray(stamp, dtype=np.float64)
        )
        arr = np.maximum(arr, 0.0)
        if arr.ndim != 2 or float(arr.sum()) <= 1e-12:
            return (0.0, 0.0)
        s_y, s_x = arr.shape
        cy_0 = float(s_y // 2)
        cx_0 = float(s_x // 2)
        iy_p, ix_p = np.unravel_index(int(np.argmax(arr)), arr.shape)
        rad = self._lut_rad
        y0 = max(0, int(iy_p) - rad)
        y1 = min(s_y, int(iy_p) + rad + 1)
        x0 = max(0, int(ix_p) - rad)
        x1 = min(s_x, int(ix_p) + rad + 1)
        sub = arr[y0:y1, x0:x1]
        sub_sum = float(sub.sum())
        if sub_sum <= 1e-30:
            return (0.0, 0.0)
        ys = np.arange(y0, y1, dtype=np.float64) - cy_0
        xs = np.arange(x0, x1, dtype=np.float64) - cx_0
        cy_w = float((sub * ys[:, None]).sum() / sub_sum)
        cx_w = float((sub * xs[None, :]).sum() / sub_sum)
        iy_rel = float(iy_p) - cy_0
        ix_rel = float(ix_p) - cx_0
        frac_y = cy_w - iy_rel
        frac_x = cx_w - ix_rel
        if self._c_map_y is None or self._c_map_x is None:
            return (cy_w, cx_w)
        sy = float(np.interp(frac_y, self._c_map_y, self._grid_s))
        sx = float(np.interp(frac_x, self._c_map_x, self._grid_s))
        return (iy_rel + sy, ix_rel + sx)

    def reference_for_stamp(
        self,
        stamp: torch.Tensor | np.ndarray,
        *,
        metric_device: torch.device | str | None = None,
    ) -> tuple[float, float, float]:
        """Return ``(dl_peak, dl_fwhm_mas, dl_ee50_mas)`` matched to ``stamp``'s sub-pixel phase."""
        if not self.undersampled:
            return (self.dl0_peak, self.dl0_fwhm_mas, self.dl0_ee50_mas)
        dy, dx = self.estimate_shift_px(stamp)
        iy_rel = int(round(dy))
        ix_rel = int(round(dx))
        if self._lut_2d_table is not None and max(abs(iy_rel), abs(ix_rel)) <= self.stamp // 4:
            frac_y = min(0.5, max(-0.5, dy - float(iy_rel)))
            frac_x = min(0.5, max(-0.5, dx - float(ix_rel)))
            return self._lookup_2d_lut(frac_y, frac_x)
        with torch.inference_mode():
            dl_stamp = self.render(dy, dx)
            dl_m = evaluate_psf_stamp_batch(
                dl_stamp,
                dl_stamp,
                pixel_scales_mas=self.pixel_scale_mas,
                geometry=self.geom,
                dl_peaks=1.0,
                device=self.metric_device if metric_device is None else metric_device,
            )
        return (
            max(float(dl_m["strehl_pred"]), 1e-12),
            float(dl_m["fwhm_pred_mas"]),
            float(dl_m["ee50_pred_mas"]),
        )


def _chunk_to_device_float64(
    src: torch.Tensor | np.ndarray,
    sl: slice,
    compute_device: torch.device,
) -> torch.Tensor:
    non_blocking = compute_device.type == "cuda"
    if torch.is_tensor(src):
        chunk = src[sl]
        if chunk.device.type == "mps":
            # MPS lacks float64; move to CPU first before widening to IEEE float64.
            return chunk.to(device=compute_device).to(dtype=torch.float64)
        return chunk.to(device=compute_device, dtype=torch.float64, non_blocking=non_blocking)
    return torch.from_numpy(np.ascontiguousarray(src[sl], dtype=np.float64)).to(
        device=compute_device,
        dtype=torch.float64,
        non_blocking=non_blocking,
    )


def evaluate_psf_stamp_batch(
    pred_stamps: torch.Tensor | np.ndarray,
    target_stamps: torch.Tensor | np.ndarray,
    *,
    pixel_scales_mas: float | Sequence[float] | np.ndarray,
    geometry: StampGridGeometry | None = None,
    pupil: torch.Tensor | np.ndarray | None = None,
    dl_peaks: float | Sequence[float] | np.ndarray | None = None,
    target_dl_peaks: float | Sequence[float] | np.ndarray | None = None,
    pupil_diameter_px: int = 256,
    fft_size: int = 512,
    patch_grid: int = 32,
    core_radius_lam_d: float = 2.44,
    flux_atol: float = 1e-4,
    eps: float = 1e-12,
    mtf_eps: float = 1e-6,
    num_mtf_bins: int = 16,
    chunk_size: int = 256,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate 3-regime radial dex, 2D zone Hellinger, ellipticity, MTF, and sub-pixel Strehl/FWHM/EE50 in IEEE float64."""
    pred_src: torch.Tensor | np.ndarray = pred_stamps.detach() if torch.is_tensor(pred_stamps) else np.asarray(pred_stamps)
    targ_src: torch.Tensor | np.ndarray = target_stamps.detach() if torch.is_tensor(target_stamps) else np.asarray(target_stamps)

    squeeze_single = False
    if pred_src.ndim == 2 and targ_src.ndim == 2:
        pred_src = pred_src.unsqueeze(0) if torch.is_tensor(pred_src) else pred_src[None, :, :]
        targ_src = targ_src.unsqueeze(0) if torch.is_tensor(targ_src) else targ_src[None, :, :]
        squeeze_single = True

    if (
        pred_src.ndim != 3
        or tuple(pred_src.shape) != tuple(targ_src.shape)
        or pred_src.shape[1] != pred_src.shape[2]
        or pred_src.shape[1] < 2
    ):
        raise ValueError("Expected matching [M, S, S] square predicted and target PSF stamps (S >= 2)")

    m_total = int(pred_src.shape[0])
    stamp_side = int(pred_src.shape[1])
    geom = (
        geometry
        if geometry is not None
        else build_stamp_grid_geometry(
            stamp_side,
            pupil_diameter_px=pupil_diameter_px,
            fft_size=fft_size,
            patch_grid=patch_grid,
            core_radius_lam_d=core_radius_lam_d,
            num_mtf_bins=num_mtf_bins,
        )
    )
    if geom.stamp != stamp_side:
        raise ValueError(f"Geometry stamp={geom.stamp} disagrees with stamp shape {stamp_side}")

    scales_mas = np.broadcast_to(np.asarray(pixel_scales_mas, dtype=np.float64), (m_total,)).copy()
    if not np.isfinite(scales_mas).all() or (scales_mas <= 0.0).any():
        raise ValueError("pixel_scales_mas must be finite and positive")
    dl_peaks_arr = _resolve_dl_peaks_array(m_total, geom, pupil=pupil, dl_peaks=dl_peaks)
    target_dl_peaks_arr = (
        dl_peaks_arr
        if target_dl_peaks is None
        else _resolve_dl_peaks_array(m_total, geom, pupil=None, dl_peaks=target_dl_peaks)
    )

    compute_device = _resolve_stamp_metric_device(pred_stamps, target_stamps, device)
    dev_geom = _get_device_stamp_geometry(geom, compute_device)

    n_rad = geom.radial_proj.shape[1]
    n_mtf = geom.mtf_proj.shape[1]
    sig_floor = RADIAL_SIGNIFICANCE_FACTOR * eps

    scalar_keys = (
        "flux_pred",
        "flux_true",
        "flux_abs_error",
        "flux_sq_error",
        "centroid_error_mas",
        "hellinger",
        "hellinger_sq",
        "hellinger_core",
        "hellinger_ao_control",
        "hellinger_super_nyquist_wings",
        "hellinger_sq_core",
        "hellinger_sq_ao_control",
        "hellinger_sq_super_nyquist_wings",
        "radial_dex_core",
        "radial_dex_ao_control",
        "radial_dex_super_nyquist_wings",
        "core_e1_pred",
        "core_e2_pred",
        "core_r2_pred",
        "core_e1_true",
        "core_e2_true",
        "core_r2_true",
        "core_ellipticity_error",
        "core_r2_rel_error",
        "wing_e1_pred",
        "wing_e2_pred",
        "wing_r2_pred",
        "wing_e1_true",
        "wing_e2_true",
        "wing_r2_true",
        "wing_ellipticity_error",
        "wing_r2_rel_error",
        "mtf_rel_error",
        "mtf_beyond_cutoff_pred",
        "mtf_beyond_cutoff_true",
        "strehl_pred",
        "strehl_true",
        "strehl_abs_error",
        "fwhm_pred_mas",
        "fwhm_true_mas",
        "fwhm_abs_error_mas",
        "ee50_pred_mas",
        "ee50_true_mas",
        "ee50_abs_error_mas",
    )

    step = max(1, int(chunk_size))
    with torch.no_grad(), torch.amp.autocast(compute_device.type, enabled=False):
        scales_mas_t = torch.from_numpy(scales_mas).to(device=compute_device, dtype=torch.float64)
        dl_peaks_t = torch.from_numpy(dl_peaks_arr).to(device=compute_device, dtype=torch.float64)
        target_dl_peaks_t = (
            dl_peaks_t
            if target_dl_peaks is None
            else torch.from_numpy(target_dl_peaks_arr).to(device=compute_device, dtype=torch.float64)
        )
        gl_t = torch.from_numpy(_GL8_T_NP).to(device=compute_device, dtype=torch.float64)
        gl_w = torch.from_numpy(_GL8_W_NP).to(device=compute_device, dtype=torch.float64)
        scalars_t = {
            k: torch.empty(m_total, device=compute_device, dtype=torch.float64)
            for k in scalar_keys
        }
        radial_pred_t = torch.empty((m_total, n_rad), device=compute_device, dtype=torch.float64)
        radial_true_t = torch.empty((m_total, n_rad), device=compute_device, dtype=torch.float64)
        radial_dex_t = torch.empty((m_total, n_rad), device=compute_device, dtype=torch.float64)
        mtf_pred_rad_t = torch.empty((m_total, n_mtf), device=compute_device, dtype=torch.float64)
        mtf_true_rad_t = torch.empty((m_total, n_mtf), device=compute_device, dtype=torch.float64)
        mtf_rel_curve_t = torch.empty((m_total, n_mtf), device=compute_device, dtype=torch.float64)

        xs_3d = dev_geom.xs_px[None, None, :]
        ys_3d = dev_geom.ys_px[None, :, None]

        for start in range(0, m_total, step):
            stop = min(start + step, m_total)
            sl = slice(start, stop)
            pred_c = _chunk_to_device_float64(pred_src, sl, compute_device)
            targ_c = _chunk_to_device_float64(targ_src, sl, compute_device)

            f_true = targ_c.sum(dim=(-2, -1))
            bad_pred, bad_targ, bad_flux = torch.stack(
                (
                    ~torch.isfinite(pred_c).all(),
                    (~torch.isfinite(targ_c).all()) | (targ_c < 0.0).any(),
                    (f_true > 1.0 + flux_atol).any(),
                )
            ).tolist()
            if bad_pred:
                raise ValueError("Predicted PSF stamps contain nonfinite values")
            if bad_targ:
                raise ValueError("Target PSF stamps must be finite and nonnegative")
            if bad_flux:
                raise ValueError("Target PSF stamp sum exceeds 1.0 + flux_atol; normalize by n_frames first")

            pred_c = torch.clamp(pred_c, min=0.0)
            f_pred = pred_c.sum(dim=(-2, -1))

            f_diff = f_pred - f_true
            scalars_t["flux_pred"][sl] = f_pred
            scalars_t["flux_true"][sl] = f_true
            scalars_t["flux_abs_error"][sl] = f_diff.abs()
            scalars_t["flux_sq_error"][sl] = f_diff * f_diff

            f_pred_3d = f_pred[:, None, None]
            f_true_3d = f_true[:, None, None]
            p = torch.where(f_pred_3d > eps, pred_c / torch.clamp(f_pred_3d, min=eps), 0.0)
            q = torch.where(f_true_3d > eps, targ_c / torch.clamp(f_true_3d, min=eps), 0.0)

            px_c = torch.where(f_pred > eps, (p * xs_3d).sum(dim=(-2, -1)), 0.0)
            py_c = torch.where(f_pred > eps, (p * ys_3d).sum(dim=(-2, -1)), 0.0)
            qx_c = torch.where(f_true > eps, (q * xs_3d).sum(dim=(-2, -1)), 0.0)
            qy_c = torch.where(f_true > eps, (q * ys_3d).sum(dim=(-2, -1)), 0.0)
            scalars_t["centroid_error_mas"][sl] = torch.hypot(px_c - qx_c, py_c - qy_c) * scales_mas_t[sl]

            # 1. 1D radial profile & dex error on physical step-mean intensities.
            i_pred_rad = pred_c.reshape(-1, stamp_side * stamp_side) @ dev_geom.radial_proj
            i_true_rad = targ_c.reshape(-1, stamp_side * stamp_side) @ dev_geom.radial_proj
            dex_bins = torch.abs(torch.log10((i_pred_rad + eps) / (i_true_rad + eps)))
            radial_pred_t[sl] = i_pred_rad
            radial_true_t[sl] = i_true_rad
            radial_dex_t[sl] = dex_bins

            for zone in RADIAL_ZONES:
                key = f"radial_dex_{zone}"
                if not dev_geom.has_zone_cols[zone]:
                    scalars_t[key][sl] = 0.0
                    continue
                z_mask = dev_geom.zone_col_masks[zone]
                z_dex = dex_bins[:, z_mask]
                z_true = i_true_rad[:, z_mask]
                active = z_true > sig_floor
                active_cnt = active.sum(dim=-1)
                fallback_mean = z_dex.mean(dim=-1)
                masked_mean = (z_dex * active.to(dtype=torch.float64)).sum(dim=-1) / torch.clamp(
                    active_cnt, min=1
                ).to(dtype=torch.float64)
                scalars_t[key][sl] = torch.where(active_cnt > 0, masked_mean, fallback_mean)

            # 2. 2D zone-partitioned Hellinger & core/wing quadrupole ellipticity.
            h_density = 0.5 * (torch.sqrt(p + eps) - torch.sqrt(q + eps)).square()
            h_sq_core = h_density[:, dev_geom.mask_core].sum(dim=-1)
            h_sq_ao = h_density[:, dev_geom.mask_ao].sum(dim=-1)
            h_sq_wings = h_density[:, dev_geom.mask_wings].sum(dim=-1)
            h_sq_tot = h_sq_core + h_sq_ao + h_sq_wings

            scalars_t["hellinger_sq_core"][sl] = h_sq_core
            scalars_t["hellinger_sq_ao_control"][sl] = h_sq_ao
            scalars_t["hellinger_sq_super_nyquist_wings"][sl] = h_sq_wings
            scalars_t["hellinger_sq"][sl] = h_sq_tot
            scalars_t["hellinger_core"][sl] = torch.sqrt(h_sq_core)
            scalars_t["hellinger_ao_control"][sl] = torch.sqrt(h_sq_ao)
            scalars_t["hellinger_super_nyquist_wings"][sl] = torch.sqrt(h_sq_wings)
            scalars_t["hellinger"][sl] = torch.sqrt(h_sq_tot)

            qm_px_c, qm_py_c = _adaptive_gaussian_centroids_batch_torch(
                p, f_pred, px_c, py_c, geom, dev_geom, eps=eps
            )
            qm_qx_c, qm_qy_c = _adaptive_gaussian_centroids_batch_torch(
                q, f_true, qx_c, qy_c, geom, dev_geom, eps=eps
            )
            r2_max_pred = _inscribed_wing_r2_max_torch(qm_px_c, qm_py_c, geom)
            r2_max_true = _inscribed_wing_r2_max_torch(qm_qx_c, qm_qy_c, geom)
            shared_r2_max = torch.where(f_pred > eps, torch.minimum(r2_max_pred, r2_max_true), r2_max_true)

            qm_pred = _quadrupole_moments_batch_torch(
                p, qm_px_c, qm_py_c, geom, dev_geom, r2_max=shared_r2_max, eps=eps
            )
            qm_true = _quadrupole_moments_batch_torch(
                q, qm_qx_c, qm_qy_c, geom, dev_geom, r2_max=shared_r2_max, eps=eps
            )
            for prefix in ("core", "wing"):
                scalars_t[f"{prefix}_e1_pred"][sl] = qm_pred[f"{prefix}_e1"]
                scalars_t[f"{prefix}_e2_pred"][sl] = qm_pred[f"{prefix}_e2"]
                scalars_t[f"{prefix}_r2_pred"][sl] = qm_pred[f"{prefix}_r2"]
                scalars_t[f"{prefix}_e1_true"][sl] = qm_true[f"{prefix}_e1"]
                scalars_t[f"{prefix}_e2_true"][sl] = qm_true[f"{prefix}_e2"]
                scalars_t[f"{prefix}_r2_true"][sl] = qm_true[f"{prefix}_r2"]
                scalars_t[f"{prefix}_ellipticity_error"][sl] = torch.hypot(
                    qm_pred[f"{prefix}_e1"] - qm_true[f"{prefix}_e1"],
                    qm_pred[f"{prefix}_e2"] - qm_true[f"{prefix}_e2"],
                )
                scalars_t[f"{prefix}_r2_rel_error"][sl] = torch.abs(
                    qm_pred[f"{prefix}_r2"] - qm_true[f"{prefix}_r2"]
                ) / (qm_true[f"{prefix}_r2"] + mtf_eps)

            # 3. Radial MTF relative error across u in (0, D / lambda] and diffraction cutoff audit.
            f_pred_spec = torch.fft.fft2(pred_c, dim=(-2, -1))
            f_true_spec = torch.fft.fft2(targ_c, dim=(-2, -1))
            mtf_p2d = torch.where(
                f_pred_3d > eps,
                torch.fft.fftshift(f_pred_spec, dim=(-2, -1)).abs() / torch.clamp(f_pred_3d, min=eps),
                0.0,
            )
            mtf_q2d = torch.where(
                f_true_3d > eps,
                torch.fft.fftshift(f_true_spec, dim=(-2, -1)).abs() / torch.clamp(f_true_3d, min=eps),
                0.0,
            )
            mtf_p_rad = mtf_p2d.reshape(-1, stamp_side * stamp_side) @ dev_geom.mtf_proj
            mtf_q_rad = mtf_q2d.reshape(-1, stamp_side * stamp_side) @ dev_geom.mtf_proj
            rel_curve = torch.abs(mtf_p_rad - mtf_q_rad) / (mtf_q_rad + mtf_eps)

            mtf_pred_rad_t[sl] = mtf_p_rad
            mtf_true_rad_t[sl] = mtf_q_rad
            mtf_rel_curve_t[sl] = rel_curve
            if dev_geom.has_mtf_passband:
                scalars_t["mtf_rel_error"][sl] = rel_curve[:, dev_geom.mtf_passband_mask].mean(dim=-1)
            else:
                scalars_t["mtf_rel_error"][sl] = 0.0

            if dev_geom.has_beyond_cutoff:
                scalars_t["mtf_beyond_cutoff_pred"][sl] = mtf_p2d[:, dev_geom.beyond_cutoff_mask].amax(dim=-1)
                scalars_t["mtf_beyond_cutoff_true"][sl] = mtf_q2d[:, dev_geom.beyond_cutoff_mask].amax(dim=-1)
            else:
                scalars_t["mtf_beyond_cutoff_pred"][sl] = 0.0
                scalars_t["mtf_beyond_cutoff_true"][sl] = 0.0

            # 4. Unclamped sub-pixel Fourier-peak Strehl, continuous radial FWHM (mas), and Parseval EE50 (mas).
            is_nyquist = bool(geom.scale_lam_d_per_px <= 0.5 + 1e-6)
            sr_p, fw_p, ee_p = _subpixel_strehl_fwhm_ee50_batch_torch(
                pred_c,
                f_pred_spec,
                f_pred,
                qm_px_c,
                qm_py_c,
                dev_geom.xs_px,
                dev_geom.ys_px,
                dl_peaks_t[sl],
                scales_mas_t[sl],
                gl_t,
                gl_w,
                eps=eps,
                nyquist_sampled=is_nyquist,
            )
            sr_t, fw_t, ee_t = _subpixel_strehl_fwhm_ee50_batch_torch(
                targ_c,
                f_true_spec,
                f_true,
                qm_qx_c,
                qm_qy_c,
                dev_geom.xs_px,
                dev_geom.ys_px,
                target_dl_peaks_t[sl],
                scales_mas_t[sl],
                gl_t,
                gl_w,
                eps=eps,
                nyquist_sampled=is_nyquist,
            )
            scalars_t["strehl_pred"][sl] = sr_p
            scalars_t["strehl_true"][sl] = sr_t
            scalars_t["strehl_abs_error"][sl] = (sr_p - sr_t).abs()
            scalars_t["fwhm_pred_mas"][sl] = fw_p
            scalars_t["fwhm_true_mas"][sl] = fw_t
            scalars_t["fwhm_abs_error_mas"][sl] = (fw_p - fw_t).abs()
            scalars_t["ee50_pred_mas"][sl] = ee_p
            scalars_t["ee50_true_mas"][sl] = ee_t
            scalars_t["ee50_abs_error_mas"][sl] = (ee_p - ee_t).abs()

        radial_pred = radial_pred_t.cpu().numpy()
        radial_true = radial_true_t.cpu().numpy()
        radial_dex = radial_dex_t.cpu().numpy()
        mtf_pred_rad = mtf_pred_rad_t.cpu().numpy()
        mtf_true_rad = mtf_true_rad_t.cpu().numpy()
        mtf_rel_curve = mtf_rel_curve_t.cpu().numpy()
        scalars = {k: v.cpu().numpy() for k, v in scalars_t.items()}

    result: dict[str, Any] = {
        "geometry": geom,
        "radial_pred": radial_pred[0] if squeeze_single else radial_pred,
        "radial_true": radial_true[0] if squeeze_single else radial_true,
        "radial_dex": radial_dex[0] if squeeze_single else radial_dex,
        "mtf_pred_radial": mtf_pred_rad[0] if squeeze_single else mtf_pred_rad,
        "mtf_true_radial": mtf_true_rad[0] if squeeze_single else mtf_true_rad,
        "mtf_rel_error_curve": mtf_rel_curve[0] if squeeze_single else mtf_rel_curve,
    }
    for k, arr in scalars.items():
        result[k] = float(arr[0]) if squeeze_single else arr
    return result


def compute_stamp_wing_and_mtf_metrics(
    pred_stamp: torch.Tensor | np.ndarray,
    target_stamp: torch.Tensor | np.ndarray,
    *,
    pixel_scale_mas: float = 16.27262,
    pupil: torch.Tensor | np.ndarray | None = None,
    dl_peak: float | None = None,
    pupil_diameter_px: int = 256,
    fft_size: int = 512,
    patch_grid: int = 32,
    core_radius_lam_d: float = 2.44,
    flux_atol: float = 1e-4,
    eps: float = 1e-12,
    mtf_eps: float = 1e-6,
    num_mtf_bins: int = 16,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Single-stamp convenience wrapper around :func:`evaluate_psf_stamp_batch`."""
    return evaluate_psf_stamp_batch(
        pred_stamp,
        target_stamp,
        pixel_scales_mas=pixel_scale_mas,
        pupil=pupil,
        dl_peaks=dl_peak,
        pupil_diameter_px=pupil_diameter_px,
        fft_size=fft_size,
        patch_grid=patch_grid,
        core_radius_lam_d=core_radius_lam_d,
        flux_atol=flux_atol,
        eps=eps,
        mtf_eps=mtf_eps,
        num_mtf_bins=num_mtf_bins,
        device=device,
    )


def _field_zone_masks(field_ids: np.ndarray, field_xy_arcsec: np.ndarray) -> dict[str, np.ndarray]:
    radii = np.hypot(field_xy_arcsec[:, 0], field_xy_arcsec[:, 1])
    on_axis = field_ids == -1
    off_axis = ~on_axis
    return {
        "all": np.ones(len(field_ids), dtype=bool),
        "on_axis": on_axis,
        "off_axis": off_axis,
        "inner_field": off_axis & (radii <= 7.5),
        "outer_field": off_axis & (radii > 7.5),
    }


def _safe_nanmean(values: np.ndarray) -> float | None:
    """Return finite float mean over finite entries, or ``None`` if all entries are NaN/non-finite."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    return float(np.mean(finite))


def _summarize_psf_slice(
    metrics_cube: dict[str, np.ndarray],
    mask_3d: np.ndarray,
) -> dict[str, float | int | None]:
    """Summarize ``[N_exp, N_fields, 2]`` PSF metric arrays over ``mask_3d``."""
    count = int(mask_3d.sum())
    if count == 0:
        return {"count": 0}
    summary: dict[str, float | int | None] = {"count": count}
    mean_keys = (
        "flux_abs_error",
        "centroid_error_mas",
        "hellinger",
        "hellinger_sq",
        "hellinger_core",
        "hellinger_ao_control",
        "hellinger_super_nyquist_wings",
        "hellinger_sq_core",
        "hellinger_sq_ao_control",
        "hellinger_sq_super_nyquist_wings",
        "radial_dex_core",
        "radial_dex_ao_control",
        "radial_dex_super_nyquist_wings",
        "core_e1_pred",
        "core_e2_pred",
        "core_r2_pred",
        "core_e1_true",
        "core_e2_true",
        "core_r2_true",
        "core_ellipticity_error",
        "core_r2_rel_error",
        "wing_e1_pred",
        "wing_e2_pred",
        "wing_r2_pred",
        "wing_e1_true",
        "wing_e2_true",
        "wing_r2_true",
        "wing_ellipticity_error",
        "wing_r2_rel_error",
        "mtf_rel_error",
        "strehl_pred",
        "strehl_true",
        "strehl_abs_error",
        "fwhm_pred_mas",
        "fwhm_true_mas",
        "fwhm_abs_error_mas",
    )
    for k in mean_keys:
        summary[k] = float(np.mean(metrics_cube[k][mask_3d]))
    summary["strehl"] = summary["strehl_pred"]
    summary["fwhm_mas"] = summary["fwhm_pred_mas"]

    ee50_pred_vals = metrics_cube["ee50_pred_mas"][mask_3d]
    ee50_true_vals = metrics_cube["ee50_true_mas"][mask_3d]
    ee50_err_vals = metrics_cube["ee50_abs_error_mas"][mask_3d]
    summary["ee50_pred_mas"] = _safe_nanmean(ee50_pred_vals)
    summary["ee50_true_mas"] = _safe_nanmean(ee50_true_vals)
    summary["ee50_abs_error_mas"] = _safe_nanmean(ee50_err_vals)
    summary["ee50_mas"] = summary["ee50_pred_mas"]
    summary["ee50_valid_fraction"] = float(np.mean(np.isfinite(ee50_pred_vals)))
    summary["ee50_true_valid_fraction"] = float(np.mean(np.isfinite(ee50_true_vals)))

    summary["flux_rmse"] = float(np.sqrt(np.mean(metrics_cube["flux_sq_error"][mask_3d])))
    summary["mtf_beyond_cutoff_pred"] = float(np.max(metrics_cube["mtf_beyond_cutoff_pred"][mask_3d]))
    summary["mtf_beyond_cutoff_true"] = float(np.max(metrics_cube["mtf_beyond_cutoff_true"][mask_3d]))
    return summary


def _build_stratified_psf_report(
    metrics_cube: dict[str, np.ndarray],
    zone_masks_1d: dict[str, np.ndarray],
    run_ids: list[str],
    campaigns: list[str] | None = None,
    phase_per_exp: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    n_exp, n_fields, _ = metrics_cube["hellinger"].shape
    full_mask = np.ones((n_exp, n_fields, 2), dtype=bool)
    overall = _summarize_psf_slice(metrics_cube, full_mask)

    by_band: dict[str, Any] = {}
    for b_idx, b_name in enumerate(BAND_NAMES):
        b_mask = np.zeros((n_exp, n_fields, 2), dtype=bool)
        b_mask[:, :, b_idx] = True
        by_band[b_name] = _summarize_psf_slice(metrics_cube, b_mask)

    by_zone: dict[str, Any] = {}
    for z_name in FIELD_ZONES:
        z_mask = np.broadcast_to(zone_masks_1d[z_name][None, :, None], (n_exp, n_fields, 2))
        by_zone[z_name] = _summarize_psf_slice(metrics_cube, z_mask)

    by_band_and_zone: dict[str, dict[str, Any]] = {b_name: {} for b_name in BAND_NAMES}
    for b_idx, b_name in enumerate(BAND_NAMES):
        for z_name in FIELD_ZONES:
            bz_mask = np.zeros((n_exp, n_fields, 2), dtype=bool)
            bz_mask[:, zone_masks_1d[z_name], b_idx] = True
            by_band_and_zone[b_name][z_name] = _summarize_psf_slice(metrics_cube, bz_mask)

    unique_runs = sorted(set(run_ids))
    runs_summary: dict[str, Any] = {}
    run_hellinger: list[float] = []
    run_wings_dex: list[float] = []
    run_mtf_err: list[float] = []
    run_phase_rms: list[float] = []
    run_veran_phase_rms: list[float] = []

    for rid in unique_runs:
        exp_sel = np.array([r == rid for r in run_ids], dtype=bool)
        r_mask = np.broadcast_to(exp_sel[:, None, None], (n_exp, n_fields, 2))
        r_overall = _summarize_psf_slice(metrics_cube, r_mask)
        r_bands: dict[str, Any] = {}
        for b_idx, b_name in enumerate(BAND_NAMES):
            rb_mask = np.zeros((n_exp, n_fields, 2), dtype=bool)
            rb_mask[exp_sel, :, b_idx] = True
            r_bands[b_name] = _summarize_psf_slice(metrics_cube, rb_mask)

        entry: dict[str, Any] = {
            "num_exposures": int(exp_sel.sum()),
            "psf_overall": r_overall,
            "by_band": r_bands,
        }
        if phase_per_exp is not None:
            sel_phases = [phase_per_exp[i] for i, flag in enumerate(exp_sel.tolist()) if flag]
            p_rms = float(np.mean([p["phase_rms_rad"] for p in sel_phases]))
            entry["phase"] = {
                "phase_rms_rad": p_rms,
                "signed_piston_rad": float(np.mean([p["signed_piston_rad"] for p in sel_phases])),
                "abs_piston_rad": float(np.mean([p["abs_piston_rad"] for p in sel_phases])),
            }
            sel_veran = [
                float(p["veran_phase_rms_rad"])
                for p in sel_phases
                if p.get("veran_phase_rms_rad") is not None and math.isfinite(float(p["veran_phase_rms_rad"]))
            ]
            if sel_veran:
                v_rms = float(np.mean(sel_veran))
                entry["phase"]["veran_phase_rms_rad"] = v_rms
                run_veran_phase_rms.append(v_rms)
            run_phase_rms.append(p_rms)

        runs_summary[rid] = entry
        assert isinstance(r_overall["hellinger"], float)
        assert isinstance(r_overall["radial_dex_super_nyquist_wings"], float)
        assert isinstance(r_overall["mtf_rel_error"], float)
        run_hellinger.append(r_overall["hellinger"])
        run_wings_dex.append(r_overall["radial_dex_super_nyquist_wings"])
        run_mtf_err.append(r_overall["mtf_rel_error"])

    dispersion: dict[str, Any] = {
        "num_runs": len(unique_runs),
        "hellinger_mean": float(np.mean(run_hellinger)),
        "hellinger_std": float(np.std(run_hellinger)),
        "radial_dex_super_nyquist_wings_mean": float(np.mean(run_wings_dex)),
        "radial_dex_super_nyquist_wings_std": float(np.std(run_wings_dex)),
        "mtf_rel_error_mean": float(np.mean(run_mtf_err)),
        "mtf_rel_error_std": float(np.std(run_mtf_err)),
    }
    if run_phase_rms:
        dispersion["phase_rms_rad_mean"] = float(np.mean(run_phase_rms))
        dispersion["phase_rms_rad_std"] = float(np.std(run_phase_rms))
    if run_veran_phase_rms:
        dispersion["veran_phase_rms_rad_mean"] = float(np.mean(run_veran_phase_rms))
        dispersion["veran_phase_rms_rad_std"] = float(np.std(run_veran_phase_rms))

    camp_list = campaigns if campaigns is not None else ["unknown"] * n_exp
    by_campaign: dict[str, Any] = {}
    for camp in sorted(set(camp_list)):
        c_sel = np.array([c == camp for c in camp_list], dtype=bool)
        c_mask = np.broadcast_to(c_sel[:, None, None], (n_exp, n_fields, 2))
        c_overall = _summarize_psf_slice(metrics_cube, c_mask)
        c_bands: dict[str, Any] = {}
        for b_idx, b_name in enumerate(BAND_NAMES):
            cb_mask = np.zeros((n_exp, n_fields, 2), dtype=bool)
            cb_mask[c_sel, :, b_idx] = True
            c_bands[b_name] = _summarize_psf_slice(metrics_cube, cb_mask)
        c_zones: dict[str, Any] = {}
        for z_name in FIELD_ZONES:
            cz_mask = np.zeros((n_exp, n_fields, 2), dtype=bool)
            cz_mask[np.ix_(c_sel, zone_masks_1d[z_name], np.arange(2))] = True
            c_zones[z_name] = _summarize_psf_slice(metrics_cube, cz_mask)
        c_runs = sorted({run_ids[i] for i, flag in enumerate(c_sel.tolist()) if flag})
        c_entry: dict[str, Any] = {
            "num_exposures": int(c_sel.sum()),
            "num_runs": len(c_runs),
            "overall": c_overall,
            "psf_overall": c_overall,
            "by_band": c_bands,
            "by_zone": c_zones,
        }
        if phase_per_exp is not None:
            sel_phases_c = [phase_per_exp[i] for i, flag in enumerate(c_sel.tolist()) if flag]
            c_entry["phase"] = {
                "phase_rms_rad": float(np.mean([p["phase_rms_rad"] for p in sel_phases_c])),
                "signed_piston_rad": float(np.mean([p["signed_piston_rad"] for p in sel_phases_c])),
                "abs_piston_rad": float(np.mean([p["abs_piston_rad"] for p in sel_phases_c])),
            }
            sel_veran_c = [
                float(p["veran_phase_rms_rad"])
                for p in sel_phases_c
                if p.get("veran_phase_rms_rad") is not None and math.isfinite(float(p["veran_phase_rms_rad"]))
            ]
            if sel_veran_c:
                c_entry["phase"]["veran_phase_rms_rad"] = float(np.mean(sel_veran_c))
        by_campaign[camp] = c_entry

    report: dict[str, Any] = {
        "psf": {
            "overall": overall,
            "by_band": by_band,
            "by_zone": by_zone,
            "by_band_and_zone": by_band_and_zone,
        },
        "by_campaign": by_campaign,
        "by_run_id": {
            "runs": runs_summary,
            "dispersion": dispersion,
        },
    }
    if phase_per_exp is not None:
        report["phase"] = {
            "phase_rms_rad": float(np.mean([p["phase_rms_rad"] for p in phase_per_exp])),
            "signed_piston_rad": float(np.mean([p["signed_piston_rad"] for p in phase_per_exp])),
            "abs_piston_rad": float(np.mean([p["abs_piston_rad"] for p in phase_per_exp])),
        }
        all_veran = [
            float(p["veran_phase_rms_rad"])
            for p in phase_per_exp
            if p.get("veran_phase_rms_rad") is not None and math.isfinite(float(p["veran_phase_rms_rad"]))
        ]
        if all_veran:
            report["phase"]["veran_phase_rms_rad"] = float(np.mean(all_veran))
    return report


def _atomic_write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_npz(arrays: Mapping[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _load_eval_stamps_and_phase(
    exp_dir: ExposureLike,
    pupil_np: np.ndarray,
    *,
    flux_atol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Load and validate pupil, residual_phase, field catalog, and step-mean [N_fields, 2, S, S] stamps."""
    ref = coerce_exposure_ref(exp_dir)
    loaded_p = calibrated_amplitude(exposure_pupil(ref)).numpy()
    if loaded_p.shape != pupil_np.shape or not np.allclose(loaded_p, pupil_np, rtol=0.0, atol=1e-7):
        raise ValueError(f"The registered pupil differs in {ref}")

    phase = exposure_residual_phase(ref, dtype=np.float32)
    if phase.ndim != 3 or len(phase) < 1 or phase.shape[1:] != pupil_np.shape:
        raise ValueError(f"Expected [T, {pupil_np.shape[0]}, {pupil_np.shape[1]}] residual_phase in {ref}")
    n_frames = int(len(phase))
    meta = exposure_meta(ref)
    if meta:
        if "n_frames" in meta and meta["n_frames"] is not None and int(meta["n_frames"]) != n_frames:  # type: ignore[arg-type]
            raise ValueError(f"meta.json n_frames={meta['n_frames']} disagrees with {n_frames} in {ref}")
        if "phase_wavelength_nm" in meta and meta["phase_wavelength_nm"] is not None:
            wl = meta["phase_wavelength_nm"]
            if isinstance(wl, bool) or not math.isclose(float(wl), 1250.0, rel_tol=0.0, abs_tol=1e-3):  # type: ignore[arg-type]
                raise ValueError(f"Expected residual_phase at 1250 nm in {ref}, got {wl!r}")
        if "phase_unit" in meta and meta["phase_unit"] is not None and meta["phase_unit"] != "rad":
            raise ValueError(f"Expected residual_phase in 'rad' in {ref}, got {meta['phase_unit']!r}")

    field_ids, field_xy = exposure_field_catalog(ref)
    on_axis_rows = np.flatnonzero(field_ids == -1)

    psf_j_raw, psf_k_raw = exposure_psf_stamps(ref, dtype=np.float64)
    if (
        psf_j_raw.ndim != 3
        or psf_k_raw.shape != psf_j_raw.shape
        or psf_j_raw.shape[0] != len(field_ids)
        or psf_j_raw.shape[1] != psf_j_raw.shape[2]
        or psf_j_raw.shape[1] < 2
    ):
        raise ValueError(f"Invalid psf_j.npy / psf_k.npy shapes in {ref}")

    j_norm = normalize_psf_stamps(
        torch.from_numpy(psf_j_raw),
        n_frames=n_frames,
        flux_atol=flux_atol,
    ).numpy()
    k_norm = normalize_psf_stamps(
        torch.from_numpy(psf_k_raw),
        n_frames=n_frames,
        flux_atol=flux_atol,
    ).numpy()
    true_stamps = np.stack((j_norm, k_norm), axis=1)  # [N_fields, 2, S, S] float64
    return phase, field_ids, field_xy, true_stamps, on_axis_rows, n_frames


def _format_eval_duration(seconds: float) -> str:
    """Format elapsed/ETA seconds concisely as ``XhYYmZZs``, ``YmZZs``, or ``Z.Zs``."""
    secs = max(0.0, float(seconds))
    if secs >= 3600.0:
        hours = int(secs // 3600.0)
        rem = secs - 3600.0 * hours
        mins = int(rem // 60.0)
        rem_s = int(rem - 60.0 * mins)
        return f"{hours}h{mins:02d}m{rem_s:02d}s"
    if secs >= 60.0:
        mins = int(secs // 60.0)
        rem_s = int(secs - 60.0 * mins)
        return f"{mins}m{rem_s:02d}s"
    return f"{secs:.1f}s"


def _sdpa_backend_context(device: torch.device) -> AbstractContextManager[Any]:
    from ultimate_project.training import psfr_runners

    return psfr_runners._sdpa_backend_context(device)


@dataclass(frozen=True)
class _EvalRunGroup:
    """Manifest-ordered ``run_id`` group of contiguous short-exposure window indices."""

    obs_idx: int
    run_id: str
    has_explicit_run_id: bool
    exp_indices: tuple[int, ...]


def _summarize_psf_stratified_subset(
    metrics_cube: dict[str, np.ndarray],
    zone_masks_1d: dict[str, np.ndarray],
    exp_sel: np.ndarray,
) -> dict[str, Any]:
    """Summarize ``[N_obs, N_fields, 2]`` PSF metrics over boolean observation subset ``exp_sel``."""
    n_obs, n_fields, _ = metrics_cube["hellinger"].shape
    sel_3d = np.broadcast_to(exp_sel[:, None, None], (n_obs, n_fields, 2))
    overall = _summarize_psf_slice(metrics_cube, sel_3d)
    by_band: dict[str, Any] = {}
    for b_idx, b_name in enumerate(BAND_NAMES):
        b_mask = np.zeros((n_obs, n_fields, 2), dtype=bool)
        b_mask[exp_sel, :, b_idx] = True
        by_band[b_name] = _summarize_psf_slice(metrics_cube, b_mask)
    by_zone: dict[str, Any] = {}
    for z_name in FIELD_ZONES:
        z_mask = np.zeros((n_obs, n_fields, 2), dtype=bool)
        z_mask[np.ix_(exp_sel, zone_masks_1d[z_name], np.arange(2))] = True
        by_zone[z_name] = _summarize_psf_slice(metrics_cube, z_mask)
    by_band_and_zone: dict[str, dict[str, Any]] = {b_name: {} for b_name in BAND_NAMES}
    for b_idx, b_name in enumerate(BAND_NAMES):
        for z_name in FIELD_ZONES:
            bz_mask = np.zeros((n_obs, n_fields, 2), dtype=bool)
            bz_mask[np.ix_(exp_sel, zone_masks_1d[z_name], np.array([b_idx]))] = True
            by_band_and_zone[b_name][z_name] = _summarize_psf_slice(metrics_cube, bz_mask)
    return {
        "overall": overall,
        "by_band": by_band,
        "by_zone": by_zone,
        "by_band_and_zone": by_band_and_zone,
    }


def _parse_finite_optional_float(value: Any, *, nonnegative: bool = False) -> float:
    if value is None or isinstance(value, (bool, np.bool_)):
        return float("nan")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if not math.isfinite(out) or (nonnegative and out < 0.0):
        return float("nan")
    return out


def _parse_wind_speed_mps(raw: Any) -> float:
    if raw is None or isinstance(raw, (bool, np.bool_)):
        return float("nan")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        vals = [_parse_finite_optional_float(w, nonnegative=True) for w in raw]
        vals = [v for v in vals if math.isfinite(v)]
        return float(max(vals)) if vals else float("nan")
    return _parse_finite_optional_float(raw, nonnegative=True)


def _resolve_obs_turbulence_metadata(ref: ExposureSampleRef) -> dict[str, Any]:
    """Resolve ``max_wind_mps`` and opportunistic ``<obs_dir>/observation.json`` metadata."""
    max_wind_mps = _parse_finite_optional_float(ref.max_wind_mps, nonnegative=True)
    zenith_angle_deg = float("nan")
    wind_speed_scale = float("nan")
    interpolation_alpha = float("nan")
    profile_label = ""

    obs_data: Mapping[str, Any] | None = None
    anchor = ref.exposure_dir if ref.kind == "dir" else ref.tar_path
    if anchor is not None:
        for parent in (anchor, *list(anchor.parents)[:4]):
            obs_json = parent / "observation.json"
            if obs_json.is_file():
                try:
                    loaded = json.loads(obs_json.read_text(encoding="utf-8"))
                except Exception:
                    loaded = None
                if isinstance(loaded, Mapping):
                    obs_data = loaded
                break

    if obs_data is not None:
        zenith_angle_deg = _parse_finite_optional_float(obs_data.get("zenith_angle_deg"))
        wind_speed_scale = _parse_finite_optional_float(obs_data.get("wind_speed_scale"))
        interpolation_alpha = _parse_finite_optional_float(obs_data.get("interpolation_alpha"))
        raw_plabel = obs_data.get("profile_label")
        if isinstance(raw_plabel, str) and raw_plabel.strip():
            profile_label = raw_plabel.strip()
        else:
            raw_pids = obs_data.get("profile_ids")
            if isinstance(raw_pids, str) and raw_pids.strip():
                profile_label = raw_pids.strip()
            elif isinstance(raw_pids, Sequence) and not isinstance(raw_pids, (str, bytes)):
                parts = [str(p).strip() for p in raw_pids if p is not None and str(p).strip()]
                if parts:
                    profile_label = "+".join(parts)
        if not math.isfinite(max_wind_mps):
            cand_w = _parse_wind_speed_mps(obs_data.get("wind_speed_m_s"))
            if not math.isfinite(cand_w):
                cand_w = _parse_wind_speed_mps(obs_data.get("max_wind_mps"))
            if math.isfinite(cand_w):
                max_wind_mps = cand_w

    if not math.isfinite(max_wind_mps):
        meta = exposure_meta(ref)
        if meta:
            cand_w = _parse_wind_speed_mps(meta.get("max_wind_mps"))
            if not math.isfinite(cand_w):
                cand_w = _parse_wind_speed_mps(meta.get("wind_speed_m_s"))
            if math.isfinite(cand_w):
                max_wind_mps = cand_w

    return {
        "max_wind_mps": max_wind_mps,
        "zenith_angle_deg": zenith_angle_deg,
        "wind_speed_scale": wind_speed_scale,
        "interpolation_alpha": interpolation_alpha,
        "profile_label": profile_label,
    }


@dataclass
class _ActiveRunAccumulator:
    """Single-run ``O(1)`` ``float64`` accumulator freed immediately when its ``run_id`` finishes."""

    obs_idx: int
    run_id: str
    campaign: str
    long_ref: ExposureSampleRef
    n_frames_expected: int
    num_windows_expected: int
    bands_nm: tuple[float, float]
    j_mas: float
    k_mas: float
    dl_peak_j: float
    dl_peak_k: float
    field_ids: np.ndarray
    field_xy: np.ndarray
    sum_true_stamps: torch.Tensor
    sum_pred_stamps: torch.Tensor | None
    windows_seen: int = 0
    total_frames: int = 0
    sum_phase_rms_rad: float = 0.0
    sum_signed_piston_rad: float = 0.0
    sum_abs_piston_rad: float = 0.0
    sum_veran_phase_rms_rad: float | None = None
    sum_target_phase_rms_rad: float = 0.0
    sum_dm_total_sq_nm2: float = 0.0
    sum_dm_ho_sq_nm2: float = 0.0
    dm_frames_seen: int = 0
    max_wind_mps: float = float("nan")
    zenith_angle_deg: float = float("nan")
    wind_speed_scale: float = float("nan")
    interpolation_alpha: float = float("nan")
    profile_label: str = ""
    poly_pred_sum: dict[str, torch.Tensor] | None = None
    poly_gt_sum: dict[str, torch.Tensor] | None = None
    phase_pred_mid_j_rad: np.ndarray | None = None
    phase_true_mid_j_rad: np.ndarray | None = None


def _group_eval_records_by_run_id(eval_refs: Sequence[ExposureSampleRef]) -> list[_EvalRunGroup]:
    """Group evaluation window references by ``run_id`` in manifest first-appearance order."""
    group_order: list[str] = []
    grouped: dict[str, tuple[str, bool, list[tuple[int, ExposureSampleRef]]]] = {}
    for exp_idx, ref in enumerate(eval_refs):
        explicit_rid = exposure_run_id(ref)
        if explicit_rid is not None:
            g_key = f"run:{explicit_rid}"
            label = explicit_rid
            has_explicit = True
        else:
            g_key = f"singleton:{exp_idx}"
            label = ref.name
            has_explicit = False
        if g_key not in grouped:
            group_order.append(g_key)
            grouped[g_key] = (label, has_explicit, [])
        grouped[g_key][2].append((exp_idx, ref))

    out: list[_EvalRunGroup] = []
    for obs_idx, g_key in enumerate(group_order):
        label, has_explicit, pairs = grouped[g_key]
        if len(pairs) > 1:
            pairs = sorted(pairs, key=lambda item: exposure_window_sort_key(item[1], item[0]))
        out.append(
            _EvalRunGroup(
                obs_idx=obs_idx,
                run_id=label,
                has_explicit_run_id=has_explicit,
                exp_indices=tuple(int(p[0]) for p in pairs),
            )
        )
    return out


def _assign_run_id_shards(
    run_groups: Sequence[tuple[str, Sequence[int]]] | Sequence[_EvalRunGroup],
    world_size: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Assign whole ``run_id`` window groups across ``world_size`` ranks via greedy window-count balancing.

    Iterates ``run_groups`` in manifest first-appearance order and assigns each ``run_id`` group to
    the rank with the fewest assigned windows (breaking ties by lowest rank index). Returns
    ``(rank_exp_indices, rank_obs_indices)``.
    """
    if isinstance(world_size, bool) or int(world_size) < 1:
        raise ValueError("world_size must be a positive integer")
    ws = int(world_size)
    rank_loads = [0] * ws
    rank_exp_indices: list[list[int]] = [[] for _ in range(ws)]
    rank_obs_indices: list[list[int]] = [[] for _ in range(ws)]
    for obs_idx, group in enumerate(run_groups):
        exp_indices = group.exp_indices if isinstance(group, _EvalRunGroup) else group[1]
        best_rank = min(range(ws), key=lambda r: (rank_loads[r], r))
        win_list = [int(i) for i in exp_indices]
        rank_exp_indices[best_rank].extend(win_list)
        rank_obs_indices[best_rank].append(obs_idx)
        rank_loads[best_rank] += len(win_list)
    return rank_exp_indices, rank_obs_indices


def _fast_window_n_frames(ref: ExposureSampleRef) -> int:
    """Resolve window ``n_frames`` in ``O(1)`` from hydrated ``.tar`` index slices or ``meta.json``."""
    if ref.index_file is not None and ref.index_sample_idx is not None and ref.index_file.is_file():
        idx_data = _load_index_npz(ref.index_file)
        win_cnt = idx_data["raw"].get("window_dm_frame_count")
        if win_cnt is not None and int(win_cnt[ref.index_sample_idx]) > 0:
            return int(win_cnt[ref.index_sample_idx])
    if ref.arrays is not None:
        for fname in ("residual_phase.npy", "shwfs_frames.npy"):
            sl = ref.arrays.get(fname)
            if sl is not None and len(sl.shape) == 3 and sl.shape[0] >= 1:
                return int(sl.shape[0])
    return _resolve_exposure_n_frames(ref, exposure_meta(ref))


def _is_long_psf_sample(ref: ExposureSampleRef) -> bool:
    if ref.index_file is not None and ref.index_sample_idx is not None and ref.index_file.is_file():
        idx_data = _load_index_npz(ref.index_file)
        return int(idx_data["sample_is_long_psf"][ref.index_sample_idx]) != 0
    return exposure_meta(ref).get("sample_kind") == "long_psf"


def _preflight_long_exposures(
    eval_refs: Sequence[ExposureSampleRef],
    run_groups: Sequence[_EvalRunGroup],
    *,
    eval_ref_field_ids: np.ndarray,
    eval_ref_field_xy: np.ndarray,
    require_long_exposures: bool,
    checkpoint_present: bool,
) -> dict[int, tuple[ExposureSampleRef, int]] | None:
    """Enforce tri-state ``dataset/long_exposures/`` availability and metadata/frame-count consistency."""
    if not checkpoint_present and not require_long_exposures and any(_is_long_psf_sample(r) for r in eval_refs):
        return None

    resolved_by_obs: list[ExposureSampleRef | None] = [
        resolve_long_psf_exposure_ref(eval_refs[g.exp_indices[0]]) for g in run_groups
    ]
    n_found = sum(1 for r in resolved_by_obs if r is not None)
    n_obs = len(run_groups)

    if n_found == 0:
        if require_long_exposures:
            raise ValueError(
                "dataset/long_exposures/ was not found for any evaluated run_id "
                "(--require-long-exposures is enabled)"
            )
        return None

    if n_found < n_obs:
        missing = [g.run_id for g, r in zip(run_groups, resolved_by_obs) if r is None]
        raise ValueError(
            f"Inconsistent dataset/long_exposures/ availability across evaluated run_ids; missing for: {missing}"
        )

    validated: dict[int, tuple[ExposureSampleRef, int]] = {}
    for g, long_ref in zip(run_groups, resolved_by_obs):
        assert long_ref is not None
        long_meta = exposure_meta(long_ref)
        if "sample_kind" in long_meta and long_meta["sample_kind"] is not None and long_meta["sample_kind"] != "long_psf":
            raise ValueError(
                f"Expected sample_kind='long_psf' in {long_ref}, got {long_meta['sample_kind']!r}"
            )
        raw_meta_rid = long_meta.get("run_id")
        if raw_meta_rid is not None:
            if isinstance(raw_meta_rid, bool) or not str(raw_meta_rid).strip():
                raise ValueError(f"Invalid meta.json run_id={raw_meta_rid!r} in {long_ref}")
            long_rid: str | None = str(raw_meta_rid).strip()
        else:
            long_rid = exposure_run_id(long_ref)
        if g.has_explicit_run_id and long_rid != g.run_id:
            raise ValueError(
                f"long_exposures run_id={long_rid!r} in {long_ref} disagrees with window run_id={g.run_id!r}"
            )

        raw_n_long = long_meta.get("n_frames")
        if raw_n_long is None or isinstance(raw_n_long, bool) or int(raw_n_long) < 1:  # type: ignore[arg-type]
            raise ValueError(
                f"Expected positive integer meta.json n_frames in {long_ref}, got {raw_n_long!r}"
            )
        n_frames_long = int(raw_n_long)  # type: ignore[arg-type]

        long_fids, long_fxy = exposure_field_catalog(long_ref)
        if not np.array_equal(long_fids, eval_ref_field_ids) or not np.allclose(
            long_fxy, eval_ref_field_xy, rtol=0.0, atol=1e-6
        ):
            raise ValueError(
                f"Field catalog in {long_ref} disagrees with evaluated window field catalog"
            )

        stacked_window_frames = sum(_fast_window_n_frames(eval_refs[e_i]) for e_i in g.exp_indices)
        if stacked_window_frames != n_frames_long:
            raise ValueError(
                f"Stacked window frame count ({stacked_window_frames} across {len(g.exp_indices)} windows) "
                f"disagrees with long_exposures meta.json n_frames={n_frames_long} for run_id={g.run_id!r}"
            )
        validated[g.obs_idx] = (long_ref, n_frames_long)

    return validated


def accumulate_mean_polychromatic_baseline_shard(
    records: Sequence[tuple[ExposureLike, float] | ExposureLike],
    *,
    pupil_np: np.ndarray,
    filters: Sequence[SpectralFilter],
    ref_nm: float = 1250.0,
    fft_size: int = 512,
    stamp: int = 128,
    frame_chunk: int = 4,
    device: str | torch.device | None = None,
) -> PolychromaticMeanOTFAccumulator:
    """Accumulate Chebyshev focal-power nodes across ``records`` scanning ONLY ``residual_phase.npy``."""
    pupil_t = torch.from_numpy(np.ascontiguousarray(pupil_np, dtype=np.float32))
    acc = PolychromaticMeanOTFAccumulator(
        pupil_t,
        filters,
        ref_nm=ref_nm,
        fft_size=fft_size,
        stamp=stamp,
        frame_chunk=frame_chunk,
        device=device,
    )
    validated_tar_keys: set[tuple[Path, Path]] = set()
    with torch.inference_mode():
        for entry in records:
            ref = coerce_exposure_ref(entry)
            if (
                ref.tar_path is not None
                and ref.index_file is not None
                and ref.index_file.is_file()
                and _has_member(ref, "pupil.npy")
            ):
                dedup_key = (ref.tar_path, ref.index_file)
                if dedup_key not in validated_tar_keys:
                    tr_p = calibrated_amplitude(exposure_pupil(ref)).numpy()
                    if tr_p.shape != pupil_np.shape or not np.allclose(tr_p, pupil_np, rtol=0.0, atol=1e-7):
                        raise ValueError(f"Training baseline pupil in {ref} differs from evaluation pupil")
                    validated_tar_keys.add(dedup_key)
            else:
                tr_p = calibrated_amplitude(exposure_pupil(ref)).numpy()
                if tr_p.shape != pupil_np.shape or not np.allclose(tr_p, pupil_np, rtol=0.0, atol=1e-7):
                    raise ValueError(f"Training baseline pupil in {ref} differs from evaluation pupil")

            phase = exposure_residual_phase(ref, dtype=np.float32)
            if phase.ndim != 3 or len(phase) < 1 or phase.shape[1:] != pupil_np.shape:
                raise ValueError(f"Expected [T, {pupil_np.shape[0]}, {pupil_np.shape[1]}] residual_phase in {ref}")
            meta = exposure_meta(ref)
            if meta:
                if "n_frames" in meta and meta["n_frames"] is not None and int(meta["n_frames"]) != int(len(phase)):  # type: ignore[arg-type]
                    raise ValueError(f"meta.json n_frames={meta['n_frames']} disagrees with {len(phase)} in {ref}")
                if "phase_wavelength_nm" in meta and meta["phase_wavelength_nm"] is not None:
                    wl = meta["phase_wavelength_nm"]
                    if isinstance(wl, bool) or not math.isclose(float(wl), ref_nm, rel_tol=0.0, abs_tol=1e-3):  # type: ignore[arg-type]
                        raise ValueError(f"Expected residual_phase at {ref_nm} nm in {ref}, got {wl!r}")
                if "phase_unit" in meta and meta["phase_unit"] is not None and meta["phase_unit"] != "rad":
                    raise ValueError(f"Expected residual_phase in 'rad' in {ref}, got {meta['phase_unit']!r}")
            acc.add_phase_window(torch.from_numpy(phase))
    return acc


def _evaluate_single_polychromatic_pair(
    pred_poly_t: torch.Tensor,
    gt_poly_t: torch.Tensor,
    *,
    filt_geom: StampGridGeometry,
    dl_ref: PolychromaticDLReference,
    px_mas: float,
    metric_device: torch.device,
    pred_dl_ref: tuple[float, float, float] | None = None,
    gt_dl_ref: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Evaluate one on-axis polychromatic ``(pred, gt)`` stamp pair with sub-pixel ``PolychromaticDLReference``."""
    dl_peak_p, dl_fwhm_p, dl_ee50_p = (
        dl_ref.reference_for_stamp(pred_poly_t, metric_device=metric_device)
        if pred_dl_ref is None
        else pred_dl_ref
    )
    dl_peak_t, dl_fwhm_t, dl_ee50_t = (
        dl_ref.reference_for_stamp(gt_poly_t, metric_device=metric_device)
        if gt_dl_ref is None
        else gt_dl_ref
    )
    f_metrics = evaluate_psf_stamp_batch(
        pred_poly_t,
        gt_poly_t,
        pixel_scales_mas=px_mas,
        geometry=filt_geom,
        dl_peaks=dl_peak_p,
        target_dl_peaks=dl_peak_t,
        device=metric_device,
    )
    f_metrics.pop("geometry", None)
    f_metrics["strehl"] = f_metrics["strehl_pred"]
    f_metrics["fwhm_mas"] = f_metrics["fwhm_pred_mas"]
    f_metrics["ee50_mas"] = f_metrics["ee50_pred_mas"]
    f_metrics["fwhm_over_dl"] = (
        float(f_metrics["fwhm_pred_mas"]) / dl_fwhm_p
        if (math.isfinite(dl_fwhm_p) and dl_fwhm_p > 0.0)
        else float("nan")
    )
    f_metrics["fwhm_true_over_dl"] = (
        float(f_metrics["fwhm_true_mas"]) / dl_fwhm_t
        if (math.isfinite(dl_fwhm_t) and dl_fwhm_t > 0.0)
        else float("nan")
    )
    f_metrics["ee50_over_dl"] = (
        float(f_metrics["ee50_pred_mas"]) / dl_ee50_p
        if (
            math.isfinite(float(f_metrics["ee50_pred_mas"]))
            and math.isfinite(dl_ee50_p)
            and dl_ee50_p > 0.0
        )
        else float("nan")
    )
    f_metrics["ee50_true_over_dl"] = (
        float(f_metrics["ee50_true_mas"]) / dl_ee50_t
        if (
            math.isfinite(float(f_metrics["ee50_true_mas"]))
            and math.isfinite(dl_ee50_t)
            and dl_ee50_t > 0.0
        )
        else float("nan")
    )
    return f_metrics


def run_psfr_eval(args: Any) -> dict[str, Any]:
    """Run wide-field closed-loop PSF evaluation and/or standalone GT Fraunhofer propagation audit."""
    checkpoint_arg = getattr(args, "checkpoint", None)
    check_gt_prop = bool(getattr(args, "check_gt_propagation", False))
    if checkpoint_arg is None and not check_gt_prop:
        raise ValueError("psfr eval requires --checkpoint unless --check-gt-propagation is enabled")

    raw_query_chunk = getattr(args, "query_chunk", 256)
    if isinstance(raw_query_chunk, bool) or int(raw_query_chunk) < 1:
        raise ValueError("query-chunk must be a positive integer")
    query_chunk = int(raw_query_chunk)

    raw_frame_chunk = getattr(args, "frame_chunk", None)
    frame_chunk_override: int | None = None
    if raw_frame_chunk is not None:
        if isinstance(raw_frame_chunk, bool) or int(raw_frame_chunk) < 1:
            raise ValueError("frame-chunk must be a positive integer")
        frame_chunk_override = int(raw_frame_chunk)

    cadence_s_arg = float(getattr(args, "cadence_s", 0.002))
    if isinstance(getattr(args, "cadence_s", 0.002), bool) or not math.isfinite(cadence_s_arg) or cadence_s_arg <= 0.0:
        raise ValueError("cadence-s must be finite and positive")

    delay_steps_arg = int(getattr(args, "command_delay_steps", 1))
    if isinstance(getattr(args, "command_delay_steps", 1), bool) or delay_steps_arg < 0:
        raise ValueError("command-delay-steps must be nonnegative")

    diameter_m = float(getattr(args, "diameter_m", SUBARU_DIAMETER_M))
    if isinstance(getattr(args, "diameter_m", SUBARU_DIAMETER_M), bool) or not math.isfinite(diameter_m) or diameter_m <= 0.0:
        raise ValueError("diameter-m must be finite and positive")

    raw_patch_grid = getattr(args, "patch_grid", ExposureConfig().patch_grid)
    if isinstance(raw_patch_grid, bool) or int(raw_patch_grid) < 1:
        raise ValueError("patch-grid must be a positive integer")
    patch_grid_arg = int(raw_patch_grid)

    raw_num_workers = getattr(args, "num_workers", None)
    if raw_num_workers is not None:
        resolve_specula_num_workers(raw_num_workers, "cpu")

    raw_require_long = getattr(args, "require_long_exposures", False)
    if not isinstance(raw_require_long, bool):
        raise ValueError("require-long-exposures must be a boolean")
    require_long_exposures = bool(raw_require_long)

    save_predictions = bool(getattr(args, "save_predictions", False))
    manifest_path = Path(args.manifest)
    output_dir = Path(getattr(args, "output_dir", "psfr_eval_results"))
    checkpoint_path = Path(checkpoint_arg) if checkpoint_arg is not None else None
    train_manifest_arg = getattr(args, "train_manifest", None)
    train_manifest_path = Path(train_manifest_arg) if train_manifest_arg is not None else None

    baseline_cache_arg = getattr(args, "baseline_cache", None)
    baseline_cache: Path | None = None
    if baseline_cache_arg is not None:
        if not str(os.fspath(baseline_cache_arg)).strip():
            raise ValueError("baseline-cache must be a non-empty path")
        baseline_cache = Path(baseline_cache_arg)

    tb_logdir_arg = getattr(args, "tb_logdir", None)
    tb_logdir: Path | None = None
    if tb_logdir_arg is not None:
        if not str(os.fspath(tb_logdir_arg)).strip():
            raise ValueError("tb-logdir must be a non-empty path")
        tb_logdir = Path(tb_logdir_arg)
        from ultimate_project.training.psfr_telemetry import ensure_tensorboard_available

        ensure_tensorboard_available()

    raw_filter_curves = getattr(args, "filter_curve", None)
    filter_curve_paths: list[Path] = []
    if raw_filter_curves is not None:
        if isinstance(raw_filter_curves, (str, os.PathLike)):
            raw_str = str(os.fspath(raw_filter_curves)).strip()
            if not raw_str:
                raise ValueError("filter-curve must be a non-empty path")
            filter_curve_paths.append(Path(raw_str))
        else:
            for item_p in raw_filter_curves:
                if item_p is None:
                    continue
                raw_str = str(os.fspath(item_p)).strip()
                if not raw_str:
                    raise ValueError("filter-curve must be a non-empty path")
                filter_curve_paths.append(Path(raw_str))

    custom_filters: list[tuple[str, SpectralFilter]] = []
    seen_filter_names: set[str] = {"IRCS_J", "IRCS_H", "IRCS_Kp"}
    for fc_path in filter_curve_paths:
        filt = load_filter_curve(fc_path, diameter_m=diameter_m)
        fname = filt.name or fc_path.stem
        if fname in seen_filter_names:
            suffix_idx = 2
            while f"{fname}_{suffix_idx}" in seen_filter_names:
                suffix_idx += 1
            fname = f"{fname}_{suffix_idx}"
        seen_filter_names.add(fname)
        custom_filters.append((fname, filt))

    if baseline_cache is not None and not baseline_cache.is_file() and train_manifest_path is None:
        raise ValueError(
            f"Baseline cache {baseline_cache} does not exist and --train-manifest was not supplied"
        )

    eval_records = read_supervised_exposures(manifest_path, reject_long_psf=(checkpoint_path is not None))
    eval_refs = [coerce_exposure_ref(r) for r in eval_records]
    train_records: list[ExposureLike] | None = None
    if train_manifest_path is not None:
        train_records = read_supervised_exposures(train_manifest_path, reject_long_psf=True)
        validate_disjoint_exposure_splits(train_records, eval_records)
    pupil_np = calibrated_amplitude(exposure_pupil(eval_refs[0])).numpy()
    eval_ref_field_ids, eval_ref_field_xy = exposure_field_catalog(eval_refs[0])
    run_groups = _group_eval_records_by_run_id(eval_refs)
    exp_idx_to_obs_idx: dict[int, int] = {
        exp_i: g.obs_idx for g in run_groups for exp_i in g.exp_indices
    }
    long_psf_plan = _preflight_long_exposures(
        eval_refs,
        run_groups,
        eval_ref_field_ids=eval_ref_field_ids,
        eval_ref_field_xy=eval_ref_field_xy,
        require_long_exposures=require_long_exposures,
        checkpoint_present=(checkpoint_path is not None),
    )
    enable_long_exposure_10s = long_psf_plan is not None

    distributed, rank, _local_rank, world_size, device = setup_distributed(getattr(args, "device", "auto"))
    main_process = is_main_process(rank)
    tb_writer: Any = None
    try:
        if device.type == "mps":
            from ultimate_project.training.psfr_runners import check_mps_bf16

            check_mps_bf16()
        use_bf16 = device.type == "mps" or (
            device.type == "cuda" and torch.cuda.is_bf16_supported()
        )

        model: PSFReconstructionTransformer | None = None
        ckpt_global_step = 0
        cfg: ExposureConfig
        command_mode = "real"
        cadence_s = cadence_s_arg
        command_delay_steps = delay_steps_arg
        telemetry_names: list[str] = []

        if checkpoint_path is not None:
            saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if not isinstance(saved, dict) or "model" not in saved or "settings" not in saved:
                raise ValueError(f"Checkpoint {checkpoint_path} is not a valid supervised PSFR checkpoint")
            ckpt_pupil = saved["model"]["pupil"].cpu().numpy()
            if not np.array_equal(ckpt_pupil, pupil_np):
                raise ValueError("Evaluation manifest pupil differs from checkpoint pupil")
            saved_settings = dict(saved["settings"])
            ckpt_cfg_dict = dict(saved_settings["config"])
            ckpt_cfg_dict.setdefault("num_registers", 4)
            saved_head = str(ckpt_cfg_dict.setdefault("psf_head", "pixel_softmax"))
            if ckpt_cfg_dict.get("coherent_fourier_max_cycles") is None:
                ckpt_cfg_dict["coherent_fourier_max_cycles"] = 64 if saved_head == "unified_otf" else 32
            ckpt_cfg_dict.setdefault("zernike_max_order", 6)
            if ckpt_cfg_dict.get("uncert_polar_rings") is None:
                ckpt_cfg_dict["uncert_polar_rings"] = 9 if saved_head == "unified_otf" else 6
            ckpt_cfg_dict.setdefault("otf_frame_chunk", 4)
            cfg = ExposureConfig(**ckpt_cfg_dict)
            if frame_chunk_override is not None:
                cfg = replace(cfg, frame_chunk=frame_chunk_override)
            command_mode = str(saved_settings.get("command_mode", "real"))
            cadence_s = float(saved_settings.get("cadence_s", cadence_s_arg))
            command_delay_steps = int(saved_settings.get("command_delay_steps", delay_steps_arg))
            telemetry_features = {
                str(k): int(v) for k, v in dict(saved_settings.get("telemetry_features", {})).items()
            }
            telemetry_names = sorted(telemetry_features)
            adapters = {
                name: TelemetryAdapter(telemetry_features[name], cfg.dim)
                for name in telemetry_names
            }
            model = PSFReconstructionTransformer(pupil_np, cfg, telemetry_adapters=adapters)
            model_sd = dict(saved["model"])
            model_sd.setdefault(
                "encoder.spatial.command_scale",
                torch.ones(cfg.modes, dtype=torch.float32),
            )
            model.load_state_dict(model_sd, strict=True)
            model = model.to(device).eval()
            ckpt_global_step = int(saved.get("global_step", 0))
            del saved
        else:
            # Infer stamp & fft_size from exposure metadata; never read meta['grid_size'] as patch_grid
            # because SPECULA meta['grid_size'] is the science-field PSF grid, not the SHWFS subaperture grid!
            meta0 = exposure_meta(eval_records[0])
            psf0_j, _ = exposure_psf_stamps(eval_records[0], indices=slice(0, 1), dtype=np.float32)
            stamp_side = int(meta0.get("stamp_size", psf0_j.shape[1]))  # type: ignore[arg-type]
            fft_side = int(meta0.get("full_psf_size", max(512, pupil_np.shape[0] * 2)))  # type: ignore[arg-type]
            grid_subap = patch_grid_arg
            frame_side = 7 * grid_subap
            cfg = ExposureConfig(
                frame_size=frame_side,
                patch_grid=grid_subap,
                stamp=stamp_side,
                fft_size=fft_side,
            )
            if frame_chunk_override is not None:
                cfg = replace(cfg, frame_chunk=frame_chunk_override)

        geom = build_stamp_grid_geometry(
            cfg.stamp,
            pupil_diameter_px=int(pupil_np.shape[0]),
            fft_size=cfg.fft_size,
            patch_grid=cfg.patch_grid,
        )
        metric_device = device if device.type == "cuda" else torch.device("cpu")
        pupil_poly_t = torch.from_numpy(pupil_np).to(device=device, dtype=torch.float32)
        pupil_f64 = np.asarray(pupil_np, dtype=np.float64)
        dl_peak_native = max(
            float((pupil_f64.sum() ** 2) / ((float(cfg.fft_size) ** 2) * float(np.square(pupil_f64).sum()))),
            1e-12,
        )

        default_poly_filters: list[tuple[str, SpectralFilter]] = [
            ("IRCS_J", ircs_j_filter(diameter_m=diameter_m)),
            ("IRCS_H", ircs_h_filter(diameter_m=diameter_m)),
            ("IRCS_Kp", ircs_kp_filter(diameter_m=diameter_m)),
        ]
        poly_filters: list[tuple[str, SpectralFilter]] = [
            *default_poly_filters,
            *custom_filters,
        ]
        run_poly_on_axis = model is not None and isinstance(
            model.psf_decoder, (VeranFieldPSFDecoder, UnifiedVeranFieldPSFDecoder)
        )
        pupil_px_int = int(pupil_np.shape[0])
        default_poly_names = [fname for fname, _ in default_poly_filters]
        default_poly_px_mas = np.asarray(
            [
                float(filt.resolve_pixel_scale_mas(pupil_diameter_px=pupil_px_int, fft_size=cfg.fft_size))
                for _, filt in default_poly_filters
            ],
            dtype=np.float64,
        )
        default_poly_eff_wl = np.asarray(
            [float(filt.effective_wavelength_nm) for _, filt in default_poly_filters],
            dtype=np.float64,
        )

        baseline_stamps: np.ndarray | None = None
        baseline_field_ids: np.ndarray | None = None
        baseline_field_xy: np.ndarray | None = None
        baseline_num_exposures: int = 0
        cached_default_poly_stamps: dict[str, np.ndarray] = {}
        cache_had_valid_widefield = False
        cache_had_valid_poly = False
        if baseline_cache is not None and baseline_cache.is_file():
            with np.load(baseline_cache, allow_pickle=False) as cached:
                required_cache_keys = {"mean_psf_stamps", "field_ids", "field_xy", "pupil"}
                missing_keys = sorted(required_cache_keys - set(cached.files))
                if missing_keys:
                    raise ValueError(
                        f"Baseline cache {baseline_cache} is missing required keys: {missing_keys}"
                    )
                cached_pupil = calibrated_amplitude(np.asarray(cached["pupil"], dtype=np.float32)).numpy()
                if cached_pupil.shape != pupil_np.shape or not np.allclose(
                    cached_pupil, pupil_np, rtol=0.0, atol=1e-7
                ):
                    raise ValueError(
                        f"Baseline cache pupil in {baseline_cache} differs from evaluation pupil"
                    )
                baseline_field_ids = np.asarray(cached["field_ids"], dtype=np.int64)
                baseline_field_xy = np.asarray(cached["field_xy"], dtype=np.float32)
                if not np.array_equal(baseline_field_ids, eval_ref_field_ids) or not np.allclose(
                    baseline_field_xy, eval_ref_field_xy, rtol=0.0, atol=1e-6
                ):
                    raise ValueError(
                        f"Baseline cache field catalog in {baseline_cache} differs from evaluation manifest"
                    )
                baseline_stamps = np.asarray(cached["mean_psf_stamps"], dtype=np.float64)
                if (
                    baseline_stamps.ndim != 4
                    or baseline_stamps.shape[0] != len(baseline_field_ids)
                    or baseline_stamps.shape[1] != 2
                    or baseline_stamps.shape[2] != baseline_stamps.shape[3]
                    or baseline_stamps.shape[2] < 2
                    or not np.isfinite(baseline_stamps).all()
                    or (baseline_stamps < 0.0).any()
                    or not bool((baseline_stamps.sum(axis=(-1, -2)) <= 1.0 + 1e-4).all())
                ):
                    raise ValueError(
                        f"Baseline cache {baseline_cache} contains invalid mean_psf_stamps array "
                        f"with shape {baseline_stamps.shape}"
                    )
                cache_flux_version = (
                    int(np.asarray(cached["flux_normalization_version"]).reshape(-1)[0])
                    if "flux_normalization_version" in cached.files
                    else 0
                )
                if cache_flux_version < 2:
                    eval0_ref = coerce_exposure_ref(eval_records[0])
                    eval0_meta = exposure_meta(eval0_ref)
                    eval0_n_frames = _resolve_exposure_n_frames(eval0_ref, eval0_meta)
                    on_idx = int(np.flatnonzero(eval_ref_field_ids == -1)[0])
                    eval0_j_on, eval0_k_on = exposure_psf_stamps(
                        eval0_ref, indices=slice(on_idx, on_idx + 1), dtype=np.float64
                    )
                    eval0_on_flux = np.array(
                        [
                            float(
                                normalize_psf_stamps(
                                    torch.from_numpy(eval0_j_on), n_frames=eval0_n_frames
                                )
                                .sum()
                                .item()
                            ),
                            float(
                                normalize_psf_stamps(
                                    torch.from_numpy(eval0_k_on), n_frames=eval0_n_frames
                                )
                                .sum()
                                .item()
                            ),
                        ],
                        dtype=np.float64,
                    )
                    cached_on_flux = baseline_stamps[on_idx].sum(axis=(-1, -2))
                    if any(
                        float(eval0_on_flux[b]) > 1e-3
                        and 0.0 < float(cached_on_flux[b]) < 0.1 * float(eval0_on_flux[b])
                        for b in range(2)
                    ):
                        if train_manifest_path is None:
                            raise ValueError(
                                f"Baseline cache {baseline_cache} has stale double-divided flux "
                                f"(cached on-axis J/K flux={cached_on_flux.tolist()} < 0.1x "
                                f"evaluation on-axis flux {eval0_on_flux.tolist()}); "
                                "supply --train-manifest to regenerate it"
                            )
                        baseline_stamps = None
                        baseline_field_ids = None
                        baseline_field_xy = None
                if baseline_stamps is not None:
                    cache_had_valid_widefield = True
                    baseline_num_exposures = (
                        int(np.asarray(cached["num_exposures"]).reshape(-1)[0])
                        if "num_exposures" in cached.files
                        else 0
                    )
                    if "mean_polychromatic_on_axis_stamps" in cached.files:
                        poly_meta_keys = {
                            "mean_polychromatic_filter_names",
                            "mean_polychromatic_pixel_scale_mas",
                            "mean_polychromatic_effective_wavelength_nm",
                        }
                        poly_valid = poly_meta_keys.issubset(set(cached.files))
                        if poly_valid:
                            c_poly_stamps = np.asarray(
                                cached["mean_polychromatic_on_axis_stamps"], dtype=np.float64
                            )
                            c_poly_names = [
                                str(x)
                                for x in np.asarray(cached["mean_polychromatic_filter_names"]).tolist()
                            ]
                            c_poly_px = np.asarray(
                                cached["mean_polychromatic_pixel_scale_mas"], dtype=np.float64
                            )
                            c_poly_wl = np.asarray(
                                cached["mean_polychromatic_effective_wavelength_nm"], dtype=np.float64
                            )
                            poly_valid = (
                                c_poly_stamps.ndim == 3
                                and c_poly_stamps.shape == (len(default_poly_filters), cfg.stamp, cfg.stamp)
                                and bool(np.isfinite(c_poly_stamps).all())
                                and not bool((c_poly_stamps < 0.0).any())
                                and bool((c_poly_stamps.sum(axis=(-2, -1)) <= 1.0 + 1e-4).all())
                                and c_poly_names == default_poly_names
                                and c_poly_px.shape == default_poly_px_mas.shape
                                and bool(np.allclose(c_poly_px, default_poly_px_mas, rtol=1e-5, atol=1e-5))
                                and c_poly_wl.shape == default_poly_eff_wl.shape
                                and bool(np.allclose(c_poly_wl, default_poly_eff_wl, rtol=1e-5, atol=1e-5))
                            )
                        if poly_valid:
                            cache_had_valid_poly = True
                            for f_i, fname in enumerate(default_poly_names):
                                cached_default_poly_stamps[fname] = c_poly_stamps[f_i]
                        elif train_manifest_path is None:
                            raise ValueError(
                                f"Baseline cache {baseline_cache} contains invalid or incompatible "
                                "mean_polychromatic_on_axis_stamps; supply --train-manifest to regenerate it"
                            )

        if baseline_stamps is None and train_manifest_path is not None:
            assert train_records is not None
            baseline_field_ids, baseline_field_xy = exposure_field_catalog(train_records[0])
            if not np.array_equal(baseline_field_ids, eval_ref_field_ids) or not np.allclose(
                baseline_field_xy, eval_ref_field_xy, rtol=0.0, atol=1e-6
            ):
                raise ValueError(
                    "Training baseline field catalog differs from evaluation manifest"
                )
            j0_probe, _ = exposure_psf_stamps(train_records[0], indices=slice(0, 1), dtype=np.float32)
            if j0_probe.ndim != 3 or j0_probe.shape[1] != j0_probe.shape[2] or j0_probe.shape[1] < 2:
                raise ValueError(f"Invalid psf_j.npy shape {j0_probe.shape} in {train_records[0]}")
            base_stamp_side = int(j0_probe.shape[1])

            local_train_records = train_records[rank::world_size]
            local_err: str | None = None
            local_sum: np.ndarray | None = None
            local_count = 0
            try:
                local_sum, local_count = accumulate_mean_psf_baseline_shard(
                    local_train_records,
                    pupil_np=pupil_np,
                    ref_field_ids=baseline_field_ids,
                    ref_field_xy=baseline_field_xy,
                    stamp_side=base_stamp_side,
                )
            except Exception as exc:
                local_err = f"{type(exc).__name__}: {exc}"
                if not (distributed and dist.is_available() and dist.is_initialized()):
                    raise

            if distributed and dist.is_available() and dist.is_initialized():
                gathered_errs: list[str | None] = [None for _ in range(world_size)]
                dist.all_gather_object(gathered_errs, local_err)
                first_err = next((e for e in gathered_errs if e is not None), None)
                if first_err is not None:
                    raise ValueError(first_err)
                assert local_sum is not None
                reduce_dev = device if device.type == "cuda" else torch.device("cpu")
                sum_t = torch.from_numpy(local_sum).to(device=reduce_dev, dtype=torch.float64)
                cnt_t = torch.tensor([local_count], dtype=torch.int64, device=reduce_dev)
                dist.all_reduce(sum_t, op=dist.ReduceOp.SUM)
                dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
                total_count = int(cnt_t.item())
                if total_count <= 0:
                    raise ValueError("Cannot compute mean PSF baseline from zero exposures")
                baseline_stamps = (sum_t.to(device="cpu", dtype=torch.float64) / float(total_count)).numpy()
                del sum_t, cnt_t
            else:
                assert local_sum is not None
                total_count = int(local_count)
                if total_count <= 0:
                    raise ValueError("Cannot compute mean PSF baseline from zero exposures")
                baseline_stamps = local_sum / float(total_count)
            baseline_num_exposures = total_count

        # Polychromatic Mean-PSF baseline (DDP-sharded Chebyshev OTF accumulation scanning ONLY residual_phase.npy).
        poly_baseline_by_filter: dict[str, np.ndarray] = dict(cached_default_poly_stamps)
        filters_to_compute: list[tuple[str, SpectralFilter]] = []
        if train_manifest_path is not None:
            if not cache_had_valid_poly and (run_poly_on_axis or baseline_cache is not None):
                filters_to_compute.extend(default_poly_filters)
            if run_poly_on_axis and custom_filters:
                filters_to_compute.extend(custom_filters)

        if filters_to_compute:
            assert train_records is not None
            local_train_records_poly = train_records[rank::world_size]
            local_poly_err: str | None = None
            poly_acc: PolychromaticMeanOTFAccumulator | None = None
            try:
                poly_acc = accumulate_mean_polychromatic_baseline_shard(
                    local_train_records_poly,
                    pupil_np=pupil_np,
                    filters=[filt for _, filt in filters_to_compute],
                    ref_nm=float(cfg.ref_nm),
                    fft_size=cfg.fft_size,
                    stamp=cfg.stamp,
                    frame_chunk=cfg.frame_chunk,
                    device=device,
                )
            except Exception as exc:
                local_poly_err = f"{type(exc).__name__}: {exc}"
                if not (distributed and dist.is_available() and dist.is_initialized()):
                    raise

            if distributed and dist.is_available() and dist.is_initialized():
                gathered_poly_errs: list[str | None] = [None for _ in range(world_size)]
                dist.all_gather_object(gathered_poly_errs, local_poly_err)
                first_poly_err = next((e for e in gathered_poly_errs if e is not None), None)
                if first_poly_err is not None:
                    raise ValueError(first_poly_err)
                assert poly_acc is not None
                poly_acc.all_reduce_()

            assert poly_acc is not None
            if poly_acc.total_frames <= 0:
                raise ValueError("Cannot compute polychromatic mean PSF baseline from zero frames")
            synth_poly_np = poly_acc.synthesize_mean_psfs().detach().cpu().numpy().astype(np.float64, copy=False)
            for f_i, (fname, _) in enumerate(filters_to_compute):
                poly_baseline_by_filter[fname] = synth_poly_np[f_i]
            del poly_acc

        should_write_baseline_cache = (
            baseline_cache is not None
            and baseline_stamps is not None
            and (
                not cache_had_valid_widefield
                or (
                    not cache_had_valid_poly
                    and all(fname in poly_baseline_by_filter for fname in default_poly_names)
                )
            )
        )
        if should_write_baseline_cache:
            assert (
                baseline_cache is not None
                and baseline_stamps is not None
                and baseline_field_ids is not None
                and baseline_field_xy is not None
            )
            if main_process:
                cache_payload: dict[str, np.ndarray] = {
                    "mean_psf_stamps": baseline_stamps.astype(np.float64, copy=False),
                    "field_ids": np.asarray(baseline_field_ids, dtype=np.int64),
                    "field_xy": np.asarray(baseline_field_xy, dtype=np.float32),
                    "pupil": np.asarray(pupil_np, dtype=np.float32),
                    "num_exposures": np.asarray(int(baseline_num_exposures), dtype=np.int64),
                    "flux_normalization_version": np.asarray(2, dtype=np.int64),
                }
                if all(fname in poly_baseline_by_filter for fname in default_poly_names):
                    cache_payload["mean_polychromatic_on_axis_stamps"] = np.stack(
                        [poly_baseline_by_filter[fname].astype(np.float64, copy=False) for fname in default_poly_names],
                        axis=0,
                    )
                    cache_payload["mean_polychromatic_filter_names"] = np.asarray(default_poly_names)
                    cache_payload["mean_polychromatic_pixel_scale_mas"] = default_poly_px_mas
                    cache_payload["mean_polychromatic_effective_wavelength_nm"] = default_poly_eff_wl
                _atomic_write_npz(cache_payload, baseline_cache)
            if distributed:
                dist.barrier()

        poly_filter_meta: dict[str, tuple[StampGridGeometry, PolychromaticDLReference, float]] = {}
        poly_baseline_t: dict[str, torch.Tensor] = {}
        poly_baseline_dl_ref: dict[str, tuple[float, float, float]] = {}
        baseline_poly_filters: list[tuple[str, SpectralFilter]] = []
        if run_poly_on_axis:
            with torch.inference_mode():
                for filt_name, filt in poly_filters:
                    px_mas = float(
                        filt.resolve_pixel_scale_mas(
                            pupil_diameter_px=pupil_px_int,
                            fft_size=cfg.fft_size,
                        )
                    )
                    ref_px_mas = float(
                        analytical_pixel_scale_mas(
                            filt.effective_wavelength_nm,
                            pupil_diameter_px=pupil_px_int,
                            fft_size=cfg.fft_size,
                            diameter_m=filt.diameter_m,
                        )
                    )
                    gamma_eff = px_mas / ref_px_mas
                    lam_min = float(filt.wavelengths_nm[0].item())
                    filt_geom = build_stamp_grid_geometry(
                        cfg.stamp,
                        pupil_diameter_px=pupil_px_int,
                        fft_size=cfg.fft_size,
                        patch_grid=cfg.patch_grid,
                        scale_lam_d_per_px=gamma_eff * float(pupil_px_int) / float(cfg.fft_size),
                        mtf_cutoff_u_norm=float(filt.effective_wavelength_nm) / lam_min,
                    )
                    dl_ref = PolychromaticDLReference(
                        pupil_poly_t,
                        filt,
                        cfg,
                        geom=filt_geom,
                        pixel_scale_mas=px_mas,
                        device=device,
                        metric_device=metric_device,
                    )
                    poly_filter_meta[filt_name] = (filt_geom, dl_ref, px_mas)
                    if filt_name in poly_baseline_by_filter:
                        b_stamp_t = torch.from_numpy(
                            np.ascontiguousarray(poly_baseline_by_filter[filt_name], dtype=np.float64)
                        ).to(device=metric_device, dtype=torch.float64)
                        poly_baseline_t[filt_name] = b_stamp_t
                        poly_baseline_dl_ref[filt_name] = dl_ref.reference_for_stamp(
                            b_stamp_t, metric_device=metric_device
                        )
                        baseline_poly_filters.append((filt_name, filt))

        if main_process and save_predictions and model is not None:
            (output_dir / "predictions").mkdir(parents=True, exist_ok=True)
        if distributed:
            dist.barrier()

        baseline_stamps_flat_t: torch.Tensor | None = None
        if baseline_stamps is not None:
            baseline_stamps_flat_t = torch.from_numpy(
                np.ascontiguousarray(
                    baseline_stamps.reshape(-1, baseline_stamps.shape[-2], baseline_stamps.shape[-1]),
                    dtype=np.float64,
                )
            ).to(device=metric_device, dtype=torch.float64)

        rank_exp_indices, _rank_obs_indices = _assign_run_id_shards(run_groups, world_size)
        local_indices = rank_exp_indices[rank] if rank < len(rank_exp_indices) else []
        eval_ds = SpeculaEvalDataset(
            eval_refs,
            pupil_np,
            include_model_inputs=(model is not None),
            telemetry_names=telemetry_names,
            modes=cfg.modes,
            cadence_s=cadence_s,
            command_delay_steps=command_delay_steps,
            command_mode=command_mode,
            pupil_diameter_px=int(pupil_np.shape[0]),
            fft_size=cfg.fft_size,
            diameter_m=diameter_m,
            indices=local_indices,
        )
        eval_loader = build_specula_dataloader(
            eval_ds,
            num_workers=raw_num_workers,
            device=device,
        )
        total_local = len(eval_ds)
        total_global = len(eval_records)
        log_every = max(1, min(25, max(1, total_local) // 20))
        non_blocking_dev = device.type == "cuda"
        non_blocking_metric = metric_device.type == "cuda"
        illum_pupil_mask = pupil_np > PUPIL_SUPPORT_EPS

        local_results: list[dict[str, Any]] = []
        local_10s_results: list[dict[str, Any]] = []
        local_probe_10s: dict[str, Any] | None = None
        local_eval_err: str | None = None
        active_acc: _ActiveRunAccumulator | None = None

        def _finalize_active_run_accumulator(acc: _ActiveRunAccumulator) -> None:
            nonlocal local_probe_10s
            if acc.windows_seen != acc.num_windows_expected:
                raise ValueError(
                    f"Incomplete window stack ({acc.windows_seen}/{acc.num_windows_expected}) "
                    f"for run_id={acc.run_id!r}"
                )
            if acc.total_frames != acc.n_frames_expected:
                raise ValueError(
                    f"Stacked window frame count ({acc.total_frames}) disagrees with "
                    f"long_exposures n_frames={acc.n_frames_expected} for run_id={acc.run_id!r}"
                )

            if _has_member(acc.long_ref, "pupil.npy"):
                long_p = calibrated_amplitude(exposure_pupil(acc.long_ref)).numpy()
                if long_p.shape != pupil_np.shape or not np.allclose(long_p, pupil_np, rtol=0.0, atol=1e-7):
                    raise ValueError(f"The registered pupil differs in {acc.long_ref}")

            long_j_raw, long_k_raw = exposure_psf_stamps(acc.long_ref, dtype=np.float64)
            n_fields_obs = len(acc.field_ids)
            if (
                long_j_raw.ndim != 3
                or long_k_raw.shape != long_j_raw.shape
                or long_j_raw.shape != (n_fields_obs, cfg.stamp, cfg.stamp)
            ):
                raise ValueError(
                    f"Invalid long_exposures psf_j.npy / psf_k.npy shapes {long_j_raw.shape} in {acc.long_ref}"
                )
            long_j_norm = normalize_psf_stamps(
                torch.from_numpy(long_j_raw),
                n_frames=acc.n_frames_expected,
            )
            long_k_norm = normalize_psf_stamps(
                torch.from_numpy(long_k_raw),
                n_frames=acc.n_frames_expected,
            )
            long_true_t = torch.stack((long_j_norm, long_k_norm), dim=1).to(
                device=metric_device, dtype=torch.float64
            )
            long_true_flat_t = long_true_t.reshape(-1, cfg.stamp, cfg.stamp)

            inv_frames = 1.0 / float(acc.total_frames)
            stacked_win_true_t = acc.sum_true_stamps * inv_frames
            win_vs_long_l1 = float(
                (stacked_win_true_t - long_true_t).abs().sum(dim=(-2, -1)).max().item()
            )

            obs_scales_pair = np.broadcast_to(
                np.array([acc.j_mas, acc.k_mas], dtype=np.float64)[None, :],
                (n_fields_obs, 2),
            ).reshape(-1)
            obs_dl_peaks_pair = np.broadcast_to(
                np.array([acc.dl_peak_j, acc.dl_peak_k], dtype=np.float64)[None, :],
                (n_fields_obs, 2),
            ).reshape(-1)
            obs_zones = _field_zone_masks(acc.field_ids, acc.field_xy)

            target_phase_rms_rad_obs = acc.sum_target_phase_rms_rad * inv_frames
            residual_opd_nm_obs = target_phase_rms_rad_obs * (float(cfg.ref_nm) / (2.0 * math.pi))
            if acc.dm_frames_seen == acc.total_frames and acc.total_frames > 0:
                target_dm_opd_rms_nm_obs = math.sqrt(max(acc.sum_dm_total_sq_nm2 * inv_frames, 0.0))
                dm_ho_rms_nm_obs = math.sqrt(max(acc.sum_dm_ho_sq_nm2 * inv_frames, 0.0))
            else:
                target_dm_opd_rms_nm_obs = float("nan")
                dm_ho_rms_nm_obs = 0.0
            target_ho_openloop_rms_nm_obs = math.hypot(dm_ho_rms_nm_obs, residual_opd_nm_obs)

            obs_item: dict[str, Any] = {
                "obs_idx": acc.obs_idx,
                "exp_dir": str(acc.long_ref),
                "run_id": acc.run_id,
                "campaign": acc.campaign,
                "n_frames": acc.total_frames,
                "num_windows": acc.num_windows_expected,
                "window_vs_long_psf_max_l1": win_vs_long_l1,
                "field_ids": acc.field_ids,
                "field_xy": acc.field_xy,
                "bands_nm": acc.bands_nm,
                "target_phase_rms_rad": float(target_phase_rms_rad_obs),
                "target_dm_opd_rms_nm": float(target_dm_opd_rms_nm_obs),
                "target_ho_openloop_rms_nm": float(target_ho_openloop_rms_nm_obs),
                "max_wind_mps": float(acc.max_wind_mps),
                "zenith_angle_deg": float(acc.zenith_angle_deg),
                "wind_speed_scale": float(acc.wind_speed_scale),
                "interpolation_alpha": float(acc.interpolation_alpha),
                "profile_label": str(acc.profile_label),
            }

            if model is not None:
                assert acc.sum_pred_stamps is not None
                pred_10s_t = acc.sum_pred_stamps * inv_frames
                pred_10s_flat_t = pred_10s_t.reshape(-1, cfg.stamp, cfg.stamp)
                obs_phase_metrics: dict[str, float] = {
                    "phase_rms_rad": acc.sum_phase_rms_rad * inv_frames,
                    "signed_piston_rad": acc.sum_signed_piston_rad * inv_frames,
                    "abs_piston_rad": acc.sum_abs_piston_rad * inv_frames,
                }
                veran_rms_10s = (
                    acc.sum_veran_phase_rms_rad * inv_frames
                    if acc.sum_veran_phase_rms_rad is not None
                    else None
                )
                if veran_rms_10s is not None and math.isfinite(veran_rms_10s):
                    obs_phase_metrics["veran_phase_rms_rad"] = float(veran_rms_10s)
                obs_item["phase_metrics"] = obs_phase_metrics
                obs_item["model_psf"] = _pack_exposure_psf_metrics(
                    evaluate_psf_stamp_batch(
                        pred_10s_flat_t,
                        long_true_flat_t,
                        pixel_scales_mas=obs_scales_pair,
                        geometry=geom,
                        dl_peaks=obs_dl_peaks_pair,
                        device=metric_device,
                    ),
                    n_fields_obs,
                    obs_zones,
                )

                if run_poly_on_axis:
                    assert acc.poly_pred_sum is not None and acc.poly_gt_sum is not None
                    obs_poly: dict[str, dict[str, Any]] = {}
                    obs_base_poly: dict[str, dict[str, Any]] = {}
                    for filt_name, _filt in poly_filters:
                        filt_geom, dl_ref, px_mas = poly_filter_meta[filt_name]
                        pred_poly_10s = acc.poly_pred_sum[filt_name] * inv_frames
                        gt_poly_10s = acc.poly_gt_sum[filt_name] * inv_frames
                        gt_dl_ref_tuple = dl_ref.reference_for_stamp(
                            gt_poly_10s, metric_device=metric_device
                        )
                        obs_poly[filt_name] = _evaluate_single_polychromatic_pair(
                            pred_poly_10s,
                            gt_poly_10s,
                            filt_geom=filt_geom,
                            dl_ref=dl_ref,
                            px_mas=px_mas,
                            metric_device=metric_device,
                            gt_dl_ref=gt_dl_ref_tuple,
                        )
                        if filt_name in poly_baseline_t:
                            obs_base_poly[filt_name] = _evaluate_single_polychromatic_pair(
                                poly_baseline_t[filt_name],
                                gt_poly_10s,
                                filt_geom=filt_geom,
                                dl_ref=dl_ref,
                                px_mas=px_mas,
                                metric_device=metric_device,
                                pred_dl_ref=poly_baseline_dl_ref[filt_name],
                                gt_dl_ref=gt_dl_ref_tuple,
                            )
                    obs_item["polychromatic_on_axis"] = obs_poly
                    if obs_base_poly:
                        obs_item["baseline_polychromatic_on_axis"] = obs_base_poly

                if acc.obs_idx == 0:
                    assert acc.phase_pred_mid_j_rad is not None and acc.phase_true_mid_j_rad is not None
                    n_panel = min(16, n_fields_obs)
                    sel_idx = select_stratified_field_indices(acc.field_ids, acc.field_xy, n_panel)
                    sel_idx_t = torch.from_numpy(sel_idx).to(device=metric_device, dtype=torch.long)
                    pred_16_t = pred_10s_t.index_select(0, sel_idx_t)
                    true_16_t = long_true_t.index_select(0, sel_idx_t)
                    scales_16 = np.broadcast_to(
                        np.array([acc.j_mas, acc.k_mas], dtype=np.float64)[None, :],
                        (len(sel_idx), 2),
                    ).reshape(-1)
                    dl_peaks_16 = np.broadcast_to(
                        np.array([acc.dl_peak_j, acc.dl_peak_k], dtype=np.float64)[None, :],
                        (len(sel_idx), 2),
                    ).reshape(-1)
                    probe_bm = evaluate_psf_stamp_batch(
                        pred_16_t.reshape(-1, cfg.stamp, cfg.stamp),
                        true_16_t.reshape(-1, cfg.stamp, cfg.stamp),
                        pixel_scales_mas=scales_16,
                        geometry=geom,
                        dl_peaks=dl_peaks_16,
                        device=metric_device,
                    )
                    rad_dex = np.asarray(probe_bm["radial_dex"]).reshape(len(sel_idx), 2, -1)
                    rad_pred = np.asarray(probe_bm["radial_pred"]).reshape(len(sel_idx), 2, -1)
                    rad_true = np.asarray(probe_bm["radial_true"]).reshape(len(sel_idx), 2, -1)
                    mtf_rel = np.asarray(probe_bm["mtf_rel_error_curve"]).reshape(len(sel_idx), 2, -1)
                    mtf_pred = np.asarray(probe_bm["mtf_pred_radial"]).reshape(len(sel_idx), 2, -1)
                    mtf_true = np.asarray(probe_bm["mtf_true_radial"]).reshape(len(sel_idx), 2, -1)
                    hell_arr = np.asarray(probe_bm["hellinger"]).reshape(len(sel_idx), 2)
                    flux_err_arr = np.asarray(probe_bm["flux_abs_error"]).reshape(len(sel_idx), 2)
                    dex_core_arr = np.asarray(probe_bm["radial_dex_core"]).reshape(len(sel_idx), 2)
                    dex_ao_arr = np.asarray(probe_bm["radial_dex_ao_control"]).reshape(len(sel_idx), 2)
                    dex_wings_arr = np.asarray(probe_bm["radial_dex_super_nyquist_wings"]).reshape(
                        len(sel_idx), 2
                    )
                    mtf_err_arr = np.asarray(probe_bm["mtf_rel_error"]).reshape(len(sel_idx), 2)

                    panel_slots = [0, len(sel_idx) - 1] if len(sel_idx) > 1 else [0]
                    pred_16_np = pred_16_t.detach().cpu().numpy()
                    true_16_np = true_16_t.detach().cpu().numpy()
                    probe_dict: dict[str, Any] = {
                        "probe_kind": np.asarray("long_exposure_10s"),
                        "run_id": np.asarray(acc.run_id),
                        "campaign": np.asarray(acc.campaign),
                        "num_windows": np.int64(acc.num_windows_expected),
                        "n_frames": np.int64(acc.total_frames),
                        "exposure_duration_s": np.float64(float(acc.total_frames) * float(cadence_s)),
                        "global_step": np.int64(ckpt_global_step),
                        "epoch": np.int64(0),
                        "lr": np.float32(0.0),
                        "schedule_phase": np.asarray("eval_10s"),
                        "bands_nm": np.asarray(acc.bands_nm, dtype=np.float32),
                        "selected_field_ids": np.asarray(acc.field_ids[sel_idx], dtype=np.int64),
                        "selected_field_xy_arcsec": np.asarray(acc.field_xy[sel_idx], dtype=np.float32),
                        "panel_field_xy_arcsec": np.asarray(
                            acc.field_xy[sel_idx[panel_slots]], dtype=np.float32
                        ),
                        "phase_rms_rad": np.float32(obs_phase_metrics["phase_rms_rad"]),
                        "signed_piston_rad": np.float32(obs_phase_metrics["signed_piston_rad"]),
                        "abs_piston_rad": np.float32(obs_phase_metrics["abs_piston_rad"]),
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
                        "phase_pred_mid_j_rad": acc.phase_pred_mid_j_rad,
                        "phase_true_mid_j_rad": acc.phase_true_mid_j_rad,
                        "psf_pred_panel": pred_16_np[panel_slots].astype(np.float32),
                        "psf_true_panel": true_16_np[panel_slots].astype(np.float32),
                    }
                    if veran_rms_10s is not None and math.isfinite(veran_rms_10s):
                        probe_dict["veran_phase_rms_rad"] = np.float32(veran_rms_10s)
                    local_probe_10s = probe_dict

            if baseline_stamps is not None:
                assert baseline_stamps_flat_t is not None
                obs_item["baseline_psf"] = _pack_exposure_psf_metrics(
                    evaluate_psf_stamp_batch(
                        baseline_stamps_flat_t,
                        long_true_flat_t,
                        pixel_scales_mas=obs_scales_pair,
                        geometry=geom,
                        dl_peaks=obs_dl_peaks_pair,
                        device=metric_device,
                    ),
                    n_fields_obs,
                    obs_zones,
                )

            local_10s_results.append(obs_item)

        t_eval_start = time.perf_counter()
        try:
            with torch.inference_mode():
                for done_local, batch in enumerate(eval_loader, start=1):
                    exp_idx = int(batch["exp_idx"])
                    obs_idx = exp_idx_to_obs_idx[exp_idx]
                    exp_dir_str = str(eval_records[exp_idx])
                    safe_name = str(batch["safe_name"])
                    run_id = str(batch["run_id"])
                    campaign = str(batch["campaign"])
                    on_axis_idx = int(batch["on_axis_idx"])
                    n_frames_w = int(batch["n_frames"])
                    raw_bands = batch["bands_nm"]
                    bands_nm = (float(raw_bands[0]), float(raw_bands[1]))
                    j_mas = float(batch["j_mas"])
                    k_mas = float(batch["k_mas"])
                    j_native_mas = analytical_pixel_scale_mas(
                        bands_nm[0],
                        pupil_diameter_px=int(pupil_np.shape[0]),
                        fft_size=cfg.fft_size,
                        diameter_m=diameter_m,
                    )
                    k_native_mas = analytical_pixel_scale_mas(
                        bands_nm[1],
                        pupil_diameter_px=int(pupil_np.shape[0]),
                        fft_size=cfg.fft_size,
                        diameter_m=diameter_m,
                    )
                    j_scale_ratio = j_mas / j_native_mas
                    k_scale_ratio = k_mas / k_native_mas
                    if abs(j_scale_ratio - 1.0) > 1e-3 or abs(k_scale_ratio - 1.0) > 1e-3:
                        raise ValueError(
                            f"Wide-field meta.json pixel_scale_mas=({j_mas:.5f}, {k_mas:.5f}) in {exp_dir_str} "
                            f"departs by >0.1% from native 0.5*lambda/D scales ({j_native_mas:.5f}, {k_native_mas:.5f}); "
                            "wide-field geometry and diffraction-limited reference require native sampling"
                        )
                    dl_peak_j = dl_peak_native * (j_scale_ratio ** 2)
                    dl_peak_k = dl_peak_native * (k_scale_ratio ** 2)

                    phase_gt_cpu: torch.Tensor = batch["phase_gt"]
                    phase_gt = phase_gt_cpu.numpy()
                    field_ids = batch["field_ids"].numpy()
                    field_xy = batch["field_xy"].numpy()
                    n_fields = len(field_ids)

                    true_stamps_cpu: torch.Tensor = batch["true_stamps"]
                    true_stamps_shape = tuple(true_stamps_cpu.shape)
                    true_stamps_t = true_stamps_cpu.to(
                        device=metric_device,
                        dtype=torch.float64,
                        non_blocking=non_blocking_metric,
                    )
                    true_stamps_flat_t = true_stamps_t.reshape(
                        -1, true_stamps_shape[-2], true_stamps_shape[-1]
                    )
                    scales_pair = np.broadcast_to(
                        np.array([j_mas, k_mas], dtype=np.float64)[None, :],
                        (n_fields, 2),
                    ).reshape(-1)
                    dl_peaks_pair = np.broadcast_to(
                        np.array([dl_peak_j, dl_peak_k], dtype=np.float64)[None, :],
                        (n_fields, 2),
                    ).reshape(-1)

                    if enable_long_exposure_10s:
                        assert long_psf_plan is not None
                        if active_acc is None or active_acc.obs_idx != obs_idx:
                            if active_acc is not None:
                                _finalize_active_run_accumulator(active_acc)
                                active_acc = None
                            grp = run_groups[obs_idx]
                            long_ref_obs, n_frames_long_obs = long_psf_plan[obs_idx]
                            obs_turb_meta = _resolve_obs_turbulence_metadata(eval_refs[grp.exp_indices[0]])
                            active_acc = _ActiveRunAccumulator(
                                obs_idx=obs_idx,
                                run_id=grp.run_id if grp.has_explicit_run_id else run_id,
                                campaign=campaign,
                                long_ref=long_ref_obs,
                                n_frames_expected=n_frames_long_obs,
                                num_windows_expected=len(grp.exp_indices),
                                bands_nm=bands_nm,
                                j_mas=j_mas,
                                k_mas=k_mas,
                                dl_peak_j=dl_peak_j,
                                dl_peak_k=dl_peak_k,
                                field_ids=field_ids,
                                field_xy=field_xy,
                                sum_true_stamps=torch.zeros_like(true_stamps_t),
                                sum_pred_stamps=(
                                    torch.zeros_like(true_stamps_t) if model is not None else None
                                ),
                                max_wind_mps=float(obs_turb_meta["max_wind_mps"]),
                                zenith_angle_deg=float(obs_turb_meta["zenith_angle_deg"]),
                                wind_speed_scale=float(obs_turb_meta["wind_speed_scale"]),
                                interpolation_alpha=float(obs_turb_meta["interpolation_alpha"]),
                                profile_label=str(obs_turb_meta["profile_label"]),
                                poly_pred_sum=(
                                    {
                                        fname: torch.zeros(
                                            (cfg.stamp, cfg.stamp),
                                            device=metric_device,
                                            dtype=torch.float64,
                                        )
                                        for fname, _ in poly_filters
                                    }
                                    if run_poly_on_axis
                                    else None
                                ),
                                poly_gt_sum=(
                                    {
                                        fname: torch.zeros(
                                            (cfg.stamp, cfg.stamp),
                                            device=metric_device,
                                            dtype=torch.float64,
                                        )
                                        for fname, _ in poly_filters
                                    }
                                    if run_poly_on_axis
                                    else None
                                ),
                            )
                        active_acc.sum_true_stamps.add_(true_stamps_t, alpha=float(n_frames_w))
                        targ_i_w = np.asarray(phase_gt[:, illum_pupil_mask], dtype=np.float64)
                        targ_zero_w = targ_i_w - targ_i_w.mean(axis=-1, keepdims=True)
                        target_phase_rms_w = float(
                            np.mean(np.sqrt(np.mean(targ_zero_w * targ_zero_w, axis=-1)))
                        )
                        active_acc.sum_target_phase_rms_rad += float(n_frames_w) * target_phase_rms_w
                        if bool(batch.get("has_raw_dm", False)):
                            active_acc.sum_dm_total_sq_nm2 += float(batch["dm_total_sum_sq_nm2"])
                            active_acc.sum_dm_ho_sq_nm2 += float(batch["dm_ho_sum_sq_nm2"])
                            active_acc.dm_frames_seen += n_frames_w

                    item: dict[str, Any] = {
                        "exp_idx": exp_idx,
                        "exp_dir": exp_dir_str,
                        "run_id": run_id,
                        "campaign": campaign,
                        "field_ids": field_ids,
                        "field_xy": field_xy,
                        "bands_nm": bands_nm,
                    }

                    if model is not None:
                        frames = batch["frames"].to(device=device, non_blocking=non_blocking_dev)
                        commands = batch["commands"].to(device=device, non_blocking=non_blocking_dev)
                        telemetry = {
                            name: (
                                vals.to(device=device, non_blocking=non_blocking_dev),
                                ts.to(device=device, non_blocking=non_blocking_dev),
                            )
                            for name, (vals, ts) in batch["telemetry"].items()
                        }
                        q_arr = np.empty((2 * n_fields, 3), dtype=np.float32)
                        q_arr[0::2, :2] = field_xy
                        q_arr[1::2, :2] = field_xy
                        q_arr[0::2, 2] = float(bands_nm[0])
                        q_arr[1::2, 2] = float(bands_nm[1])
                        queries_t = torch.from_numpy(q_arr).unsqueeze(0).to(
                            device=device, non_blocking=non_blocking_dev
                        )

                        # Encode once, decode phase once (reusing on-axis coherent phase with zero extra pass on
                        # unified_otf and capturing Veran R_coh on-axis phase with zero extra pass on veran_otf),
                        # and chunk-decode all 2 * N_fields queries under BF16 SDPA autocast.
                        is_unified_eval = isinstance(model.psf_decoder, UnifiedVeranFieldPSFDecoder)
                        is_veran_eval = isinstance(model.psf_decoder, VeranFieldPSFDecoder)
                        veran_oa_phase_t: torch.Tensor | None = None
                        with _sdpa_backend_context(device), torch.autocast(
                            device.type,
                            dtype=torch.bfloat16,
                            enabled=use_bf16,
                        ):
                            memory = model.encode(frames, commands, telemetry=telemetry)
                            if is_unified_eval:
                                phase_opt: torch.Tensor | None = None
                                psf_chunks: list[torch.Tensor] = []
                                for q_chunk in queries_t.split(query_chunk, dim=1):
                                    if phase_opt is None and bool(
                                        (q_chunk[..., :2].detach().abs() <= 1e-6).all(dim=-1).any(dim=1).all()
                                    ):
                                        psf_c, oa_c = model.psf_decoder(
                                            memory, q_chunk, return_on_axis_phase=True
                                        )
                                        psf_chunks.append(psf_c.float())
                                        phase_opt = oa_c.float()
                                    else:
                                        psf_chunks.append(model.psf_decoder(memory, q_chunk).float())
                                phase_pred_t = (
                                    model.decode_phase(memory).float() if phase_opt is None else phase_opt
                                )
                            elif is_veran_eval and enable_long_exposure_10s:
                                phase_pred_t = model.decode_phase(memory).float()
                                psf_chunks = []
                                for q_chunk in queries_t.split(query_chunk, dim=1):
                                    if veran_oa_phase_t is None and bool(
                                        (q_chunk[..., :2].detach().abs() <= 1e-6).all(dim=-1).any(dim=1).all()
                                    ):
                                        psf_c, parity_aux = model.psf_decoder(
                                            memory, q_chunk, return_parity_aux=True
                                        )
                                        psf_chunks.append(psf_c.float())
                                        cand_oa = (
                                            parity_aux.get("on_axis_phase")
                                            if isinstance(parity_aux, Mapping)
                                            else None
                                        )
                                        if cand_oa is not None and cand_oa.numel() > 0:
                                            veran_oa_phase_t = cand_oa.float()
                                    else:
                                        psf_chunks.append(model.psf_decoder(memory, q_chunk).float())
                            else:
                                phase_pred_t = model.decode_phase(memory).float()
                                psf_chunks = [
                                    model.psf_decoder(memory, q_chunk).float()
                                    for q_chunk in queries_t.split(query_chunk, dim=1)
                                ]
                        psf_pred_flat_t = torch.cat(psf_chunks, dim=1)[0].float()
                        phase_pred_np = phase_pred_t[0].float().cpu().numpy()

                        if save_predictions:
                            psf_pred_np = (
                                psf_pred_flat_t.cpu()
                                .numpy()
                                .reshape(n_fields, 2, cfg.stamp, cfg.stamp)
                            )
                            pred_out = output_dir / "predictions" / f"{exp_idx:04d}_{safe_name}.npz"
                            _atomic_write_npz(
                                {
                                    "psf_j": psf_pred_np[:, 0].astype(np.float32),
                                    "psf_k": psf_pred_np[:, 1].astype(np.float32),
                                    "phase_j_rad": phase_pred_np.astype(np.float32),
                                },
                                pred_out,
                            )

                        exp_zones = _field_zone_masks(field_ids, field_xy)
                        phase_metrics_w = evaluate_phase_window(phase_pred_np, phase_gt, pupil_np)
                        item["phase_metrics"] = phase_metrics_w
                        item["model_psf"] = _pack_exposure_psf_metrics(
                            evaluate_psf_stamp_batch(
                                psf_pred_flat_t,
                                true_stamps_flat_t,
                                pixel_scales_mas=scales_pair,
                                geometry=geom,
                                dl_peaks=dl_peaks_pair,
                                device=metric_device,
                            ),
                            n_fields,
                            exp_zones,
                        )

                        if active_acc is not None:
                            assert active_acc.sum_pred_stamps is not None
                            pred_w_f64 = (
                                psf_pred_flat_t.reshape(n_fields, 2, cfg.stamp, cfg.stamp)
                                .to(device=metric_device, non_blocking=non_blocking_metric)
                                .to(dtype=torch.float64)
                            )
                            active_acc.sum_pred_stamps.add_(pred_w_f64, alpha=float(n_frames_w))
                            active_acc.sum_phase_rms_rad += float(n_frames_w) * float(
                                phase_metrics_w["phase_rms_rad"]
                            )
                            active_acc.sum_signed_piston_rad += float(n_frames_w) * float(
                                phase_metrics_w["signed_piston_rad"]
                            )
                            active_acc.sum_abs_piston_rad += float(n_frames_w) * float(
                                phase_metrics_w["abs_piston_rad"]
                            )
                            if is_unified_eval:
                                prev_v = active_acc.sum_veran_phase_rms_rad or 0.0
                                active_acc.sum_veran_phase_rms_rad = prev_v + float(n_frames_w) * float(
                                    phase_metrics_w["phase_rms_rad"]
                                )
                            elif veran_oa_phase_t is not None and veran_oa_phase_t.numel() > 0:
                                oa_eval = veran_oa_phase_t
                                if tuple(oa_eval.shape[-2:]) != tuple(pupil_np.shape):
                                    oa_eval = F.interpolate(
                                        oa_eval,
                                        size=tuple(pupil_np.shape),
                                        mode="bilinear",
                                        align_corners=False,
                                    )
                                veran_rms_w = float(
                                    evaluate_phase_window(
                                        oa_eval[0].float().cpu().numpy(), phase_gt, pupil_np
                                    )["phase_rms_rad"]
                                )
                                prev_v = active_acc.sum_veran_phase_rms_rad or 0.0
                                active_acc.sum_veran_phase_rms_rad = prev_v + float(n_frames_w) * veran_rms_w

                            if (
                                active_acc.obs_idx == 0
                                and active_acc.windows_seen == (active_acc.num_windows_expected // 2)
                            ):
                                t_mid = phase_pred_np.shape[0] // 2
                                p_mid = phase_pred_np[t_mid].copy()
                                t_mid_arr = phase_gt[t_mid].copy()
                                p_mid[illum_pupil_mask] = p_mid[illum_pupil_mask] - float(
                                    np.mean(p_mid[illum_pupil_mask])
                                )
                                t_mid_arr[illum_pupil_mask] = t_mid_arr[illum_pupil_mask] - float(
                                    np.mean(t_mid_arr[illum_pupil_mask])
                                )
                                p_mid[~illum_pupil_mask] = 0.0
                                t_mid_arr[~illum_pupil_mask] = 0.0
                                active_acc.phase_pred_mid_j_rad = p_mid.astype(np.float16)
                                active_acc.phase_true_mid_j_rad = t_mid_arr.astype(np.float16)

                        # Zero-shot on-axis broadband polychromatic evaluation (veran_otf and unified_otf).
                        if run_poly_on_axis:
                            on_axis_xy_t = (
                                torch.from_numpy(field_xy[on_axis_idx : on_axis_idx + 1])
                                .unsqueeze(0)
                                .to(device=device, dtype=torch.float32, non_blocking=non_blocking_dev)
                            )
                            phase_gt_poly_t = phase_gt_cpu.unsqueeze(0).to(
                                device=device, dtype=torch.float32, non_blocking=non_blocking_dev
                            )
                            poly_exp: dict[str, dict[str, Any]] = {}
                            base_poly_exp: dict[str, dict[str, Any]] = {}
                            for filt_name, filt in poly_filters:
                                filt_geom, dl_ref, px_mas = poly_filter_meta[filt_name]
                                with _sdpa_backend_context(device), torch.autocast(
                                    device.type,
                                    dtype=torch.bfloat16,
                                    enabled=use_bf16,
                                ):
                                    pred_poly_t = model.query_filter_psf(memory, on_axis_xy_t, filt).float()[0, 0]
                                gt_poly_t = integrated_polychromatic_on_axis_psf(
                                    phase_gt_poly_t,
                                    pupil_poly_t,
                                    filt,
                                    cfg,
                                    use_chebyshev=True,
                                )[0].float()
                                gt_dl_ref_tuple = dl_ref.reference_for_stamp(
                                    gt_poly_t, metric_device=metric_device
                                )
                                poly_exp[filt_name] = _evaluate_single_polychromatic_pair(
                                    pred_poly_t,
                                    gt_poly_t,
                                    filt_geom=filt_geom,
                                    dl_ref=dl_ref,
                                    px_mas=px_mas,
                                    metric_device=metric_device,
                                    gt_dl_ref=gt_dl_ref_tuple,
                                )
                                if filt_name in poly_baseline_t:
                                    base_poly_exp[filt_name] = _evaluate_single_polychromatic_pair(
                                        poly_baseline_t[filt_name],
                                        gt_poly_t,
                                        filt_geom=filt_geom,
                                        dl_ref=dl_ref,
                                        px_mas=px_mas,
                                        metric_device=metric_device,
                                        pred_dl_ref=poly_baseline_dl_ref[filt_name],
                                        gt_dl_ref=gt_dl_ref_tuple,
                                    )
                                if active_acc is not None:
                                    assert active_acc.poly_pred_sum is not None and active_acc.poly_gt_sum is not None
                                    active_acc.poly_pred_sum[filt_name].add_(
                                        pred_poly_t.to(device=metric_device, non_blocking=non_blocking_metric).to(
                                            dtype=torch.float64
                                        ),
                                        alpha=float(n_frames_w),
                                    )
                                    active_acc.poly_gt_sum[filt_name].add_(
                                        gt_poly_t.to(device=metric_device, non_blocking=non_blocking_metric).to(
                                            dtype=torch.float64
                                        ),
                                        alpha=float(n_frames_w),
                                    )
                            item["polychromatic_on_axis"] = poly_exp
                            if base_poly_exp:
                                item["baseline_polychromatic_on_axis"] = base_poly_exp

                    if baseline_stamps is not None:
                        assert (
                            baseline_field_ids is not None
                            and baseline_field_xy is not None
                            and baseline_stamps_flat_t is not None
                        )
                        if (
                            not np.array_equal(field_ids, baseline_field_ids)
                            or not np.allclose(field_xy, baseline_field_xy, rtol=0.0, atol=1e-6)
                            or baseline_stamps.shape != true_stamps_shape
                        ):
                            raise ValueError(
                                f"Field catalog or stamp shape in {exp_dir_str} disagrees with --train-manifest baseline"
                            )
                        exp_zones_base = _field_zone_masks(field_ids, field_xy)
                        item["baseline_psf"] = _pack_exposure_psf_metrics(
                            evaluate_psf_stamp_batch(
                                baseline_stamps_flat_t,
                                true_stamps_flat_t,
                                pixel_scales_mas=scales_pair,
                                geometry=geom,
                                dl_peaks=dl_peaks_pair,
                                device=metric_device,
                            ),
                            n_fields,
                            exp_zones_base,
                        )

                    if check_gt_prop:
                        prop_dtype = torch.float32 if device.type == "mps" else torch.float64
                        phase_prop_t = phase_gt_cpu.unsqueeze(0).to(
                            device=device, dtype=prop_dtype, non_blocking=non_blocking_dev
                        )
                        prop_j = integrated_on_axis_psf(
                            phase_prop_t,
                            pupil_poly_t,
                            torch.tensor([bands_nm[0]], device=device, dtype=prop_dtype),
                            cfg,
                        )[0]
                        prop_k = integrated_on_axis_psf(
                            phase_prop_t,
                            pupil_poly_t,
                            torch.tensor([bands_nm[1]], device=device, dtype=prop_dtype),
                            cfg,
                        )[0]
                        prop_pair_t = torch.stack((prop_j, prop_k), dim=0)
                        true_on_axis_pair_t = true_stamps_t[on_axis_idx]  # [2, S, S] float64 on metric_device
                        gt_batch = evaluate_psf_stamp_batch(
                            prop_pair_t,
                            true_on_axis_pair_t,
                            pixel_scales_mas=np.array([j_mas, k_mas], dtype=np.float64),
                            geometry=geom,
                            dl_peaks=np.array([dl_peak_j, dl_peak_k], dtype=np.float64),
                            device=metric_device,
                        )
                        gt_batch.pop("geometry", None)
                        item["gt_prop"] = gt_batch

                    local_results.append(item)

                    if active_acc is not None:
                        active_acc.windows_seen += 1
                        active_acc.total_frames += n_frames_w
                        if active_acc.windows_seen == active_acc.num_windows_expected:
                            _finalize_active_run_accumulator(active_acc)
                            active_acc = None

                    if main_process and (
                        done_local == 1
                        or done_local % log_every == 0
                        or done_local == total_local
                    ):
                        elapsed_s = time.perf_counter() - t_eval_start
                        remaining = total_local - done_local
                        eta_s = (elapsed_s / float(done_local)) * float(remaining) if done_local > 0 else 0.0
                        pct = 100.0 * float(done_local) / float(total_local)
                        global_tag = (
                            f" | global ~{min(done_local * world_size, total_global)}/{total_global}"
                            if world_size > 1
                            else ""
                        )
                        print(
                            f"[psfr eval] window {done_local}/{total_local} ({pct:.1f}%){global_tag} | "
                            f"elapsed {_format_eval_duration(elapsed_s)} | ETA {_format_eval_duration(eta_s)}",
                            flush=True,
                        )
                if active_acc is not None:
                    _finalize_active_run_accumulator(active_acc)
                    active_acc = None
        except Exception as exc:
            active_acc = None
            local_eval_err = f"{type(exc).__name__}: {exc}"
            if not (distributed and dist.is_available() and dist.is_initialized()):
                raise

        if distributed and dist.is_available() and dist.is_initialized():
            gathered_eval_errs: list[str | None] = [None for _ in range(world_size)]
            dist.all_gather_object(gathered_eval_errs, local_eval_err)
            first_eval_err = next((e for e in gathered_eval_errs if e is not None), None)
            if first_eval_err is not None:
                raise ValueError(first_eval_err)
            local_bundle: dict[str, Any] = {
                "windows": local_results,
                "long_10s": local_10s_results,
                "probe_10s": local_probe_10s,
            }
            gathered_bundles: list[dict[str, Any]] = [{} for _ in range(world_size)]
            dist.all_gather_object(gathered_bundles, local_bundle)
            ordered = sorted(
                (entry for b in gathered_bundles for entry in b.get("windows", ())),
                key=lambda d: int(d["exp_idx"]),
            )
            ordered_10s = sorted(
                (entry for b in gathered_bundles for entry in b.get("long_10s", ())),
                key=lambda d: int(d["obs_idx"]),
            )
            probe_10s_payload = next(
                (b["probe_10s"] for b in gathered_bundles if b.get("probe_10s") is not None),
                None,
            )
        else:
            ordered = sorted(local_results, key=lambda d: int(d["exp_idx"]))
            ordered_10s = sorted(local_10s_results, key=lambda d: int(d["obs_idx"]))
            probe_10s_payload = local_probe_10s
            if not ordered and not main_process:
                return {}

        ref_ids = ordered[0]["field_ids"]
        ref_xy = ordered[0]["field_xy"]
        ref_bands = ordered[0]["bands_nm"]
        for entry in ordered[1:]:
            if not np.array_equal(entry["field_ids"], ref_ids) or not np.allclose(
                entry["field_xy"], ref_xy, rtol=0.0, atol=1e-6
            ):
                raise ValueError(f"Field grid mismatch across evaluated exposures in {entry['exp_dir']}")
            if not np.allclose(entry["bands_nm"], ref_bands, rtol=0.0, atol=1e-6):
                raise ValueError(f"Band wavelengths mismatch across evaluated exposures in {entry['exp_dir']}")

        zone_masks_1d = _field_zone_masks(ref_ids, ref_xy)
        run_ids = [str(entry["run_id"]) for entry in ordered]
        campaigns = [str(entry["campaign"]) for entry in ordered]
        exp_dirs = [str(entry["exp_dir"]) for entry in ordered]

        summary: dict[str, Any] = {
            "manifest": str(manifest_path.resolve()),
            "num_exposures": len(ordered),
            "checkpoint": str(checkpoint_path.resolve()) if checkpoint_path is not None else None,
            "train_manifest": str(train_manifest_path.resolve()) if train_manifest_path is not None else None,
            "baseline_cache": str(baseline_cache.resolve()) if baseline_cache is not None else None,
            "check_gt_propagation": check_gt_prop,
            "save_predictions": save_predictions and model is not None,
            "optical_geometry": {
                "stamp": geom.stamp,
                "pupil_diameter_px": geom.pupil_diameter_px,
                "fft_size": geom.fft_size,
                "patch_grid": geom.patch_grid,
                "core_radius_lam_d": geom.core_radius_lam_d,
                "ao_nyquist_radius_lam_d": geom.nyquist_radius_lam_d,
                "diameter_m": diameter_m,
            },
        }
        npz_payload: dict[str, np.ndarray] = {
            "exposure_dirs": np.asarray(exp_dirs),
            "run_ids": np.asarray(run_ids),
            "campaigns": np.asarray(campaigns),
            "field_ids": np.asarray(ref_ids, dtype=np.int64),
            "field_xy_arcsec": np.asarray(ref_xy, dtype=np.float32),
            "bands_nm": np.asarray(ordered[0]["bands_nm"], dtype=np.float64),
            "radial_bin_edges_lam_d": geom.radial_edges_lam_d,
            "radial_bin_centers_lam_d": geom.radial_centers_lam_d,
            "radial_bin_counts": geom.radial_bin_counts,
            "radial_bin_zones": np.asarray(geom.radial_zones),
            "mtf_bin_edges_u_norm": geom.mtf_edges_u_norm,
            "mtf_bin_centers_u_norm": geom.mtf_centers_u_norm,
            "mtf_bin_counts": geom.mtf_bin_counts,
            "mtf_passband_mask": geom.mtf_passband_mask,
        }

        npz_export_keys = (
            "flux_pred",
            "flux_abs_error",
            "centroid_error_mas",
            "hellinger",
            "hellinger_core",
            "hellinger_ao_control",
            "hellinger_super_nyquist_wings",
            "radial_dex_core",
            "radial_dex_ao_control",
            "radial_dex_super_nyquist_wings",
            "core_e1_pred",
            "core_e2_pred",
            "core_r2_pred",
            "core_ellipticity_error",
            "wing_e1_pred",
            "wing_e2_pred",
            "wing_r2_pred",
            "wing_ellipticity_error",
            "mtf_rel_error",
            "mtf_beyond_cutoff_pred",
            "strehl_pred",
            "strehl_abs_error",
            "fwhm_pred_mas",
            "fwhm_abs_error_mas",
            "ee50_pred_mas",
            "ee50_abs_error_mas",
        )
        target_export_source: dict[str, np.ndarray] | None = None

        if model is not None:
            phase_list = [entry["phase_metrics"] for entry in ordered]
            model_cube, model_curves = _collate_psf_cubes(
                [entry["model_psf"] for entry in ordered],
            )
            target_export_source = model_cube
            model_report = _build_stratified_psf_report(
                model_cube,
                zone_masks_1d,
                run_ids,
                campaigns=campaigns,
                phase_per_exp=phase_list,
            )
            model_report["command_mode"] = command_mode
            model_report["psf_head"] = cfg.psf_head
            if run_poly_on_axis:
                poly_report, poly_arrays = _summarize_polychromatic_on_axis(
                    ordered,
                    poly_filters,
                    campaigns=campaigns,
                    pupil_diameter_px=int(pupil_np.shape[0]),
                    fft_size=cfg.fft_size,
                    poly_filter_meta=poly_filter_meta,
                    stamp=cfg.stamp,
                    patch_grid=cfg.patch_grid,
                )
                model_report["polychromatic_on_axis"] = poly_report
                summary["polychromatic_on_axis"] = poly_report
                npz_payload.update(poly_arrays)
            summary["model"] = model_report
            summary["by_campaign"] = model_report["by_campaign"]

            npz_payload["phase_rms_rad"] = np.array([p["phase_rms_rad"] for p in phase_list], dtype=np.float64)
            npz_payload["signed_piston_rad"] = np.array([p["signed_piston_rad"] for p in phase_list], dtype=np.float64)
            npz_payload["abs_piston_rad"] = np.array([p["abs_piston_rad"] for p in phase_list], dtype=np.float64)
            for k in npz_export_keys:
                npz_payload[f"model_{k}"] = model_cube[k].astype(np.float32)
            for k, arr in model_curves.items():
                npz_payload[f"model_{k}"] = arr

        if baseline_stamps is not None:
            base_cube, base_curves = _collate_psf_cubes(
                [entry["baseline_psf"] for entry in ordered],
            )
            if target_export_source is None:
                target_export_source = base_cube
            base_report = _build_stratified_psf_report(
                base_cube,
                zone_masks_1d,
                run_ids,
                campaigns=campaigns,
                phase_per_exp=None,
            )
            if run_poly_on_axis and baseline_poly_filters:
                base_poly_report, base_poly_arrays = _summarize_polychromatic_on_axis(
                    ordered,
                    baseline_poly_filters,
                    campaigns=campaigns,
                    pupil_diameter_px=int(pupil_np.shape[0]),
                    fft_size=cfg.fft_size,
                    poly_filter_meta=poly_filter_meta,
                    stamp=cfg.stamp,
                    patch_grid=cfg.patch_grid,
                    entry_key="baseline_polychromatic_on_axis",
                    array_prefix="baseline_polychromatic_",
                )
                base_report["polychromatic_on_axis"] = base_poly_report
                npz_payload.update(base_poly_arrays)
            summary["baseline"] = base_report
            for k in npz_export_keys:
                npz_payload[f"baseline_{k}"] = base_cube[k].astype(np.float32)
            for k, arr in base_curves.items():
                npz_payload[f"baseline_{k}"] = arr

        if target_export_source is not None:
            for tk, out_name in (
                ("flux_true", "target_flux"),
                ("core_e1_true", "target_core_e1"),
                ("core_e2_true", "target_core_e2"),
                ("core_r2_true", "target_core_r2"),
                ("wing_e1_true", "target_wing_e1"),
                ("wing_e2_true", "target_wing_e2"),
                ("wing_r2_true", "target_wing_r2"),
                ("mtf_beyond_cutoff_true", "target_mtf_beyond_cutoff"),
                ("strehl_true", "target_strehl"),
                ("fwhm_true_mas", "target_fwhm_mas"),
                ("ee50_true_mas", "target_ee50_mas"),
            ):
                npz_payload[out_name] = target_export_source[tk].astype(np.float32)

        if check_gt_prop:
            gt_report, gt_arrays = _summarize_gt_propagation(ordered, exp_dirs)
            summary["gt_propagation"] = gt_report
            npz_payload.update(gt_arrays)

        npz_payload_10s: dict[str, np.ndarray] | None = None
        if enable_long_exposure_10s and ordered_10s:
            run_ids_10s = [str(entry["run_id"]) for entry in ordered_10s]
            campaigns_10s = [str(entry["campaign"]) for entry in ordered_10s]
            long_dirs_10s = [str(entry["exp_dir"]) for entry in ordered_10s]
            frames_10s = [int(entry["n_frames"]) for entry in ordered_10s]
            windows_10s = [int(entry["num_windows"]) for entry in ordered_10s]
            l1_10s = [float(entry["window_vs_long_psf_max_l1"]) for entry in ordered_10s]
            total_frames_obs = (
                int(frames_10s[0])
                if len(set(frames_10s)) == 1
                else int(round(float(np.mean(frames_10s))))
            )
            exposure_duration_s = float(np.mean([float(n_f) * float(cadence_s) for n_f in frames_10s]))

            long_summary: dict[str, Any] = {
                "num_observations": len(ordered_10s),
                "num_exposures": len(ordered_10s),
                "total_frames_per_observation": total_frames_obs,
                "exposure_duration_s": exposure_duration_s,
                "ground_truth_source": "long_exposures",
                "window_vs_long_psf_max_l1": float(max(l1_10s)),
                "optical_geometry": summary["optical_geometry"],
            }
            npz_payload_10s = {
                "exposure_dirs": np.asarray(long_dirs_10s),
                "long_exposure_dirs": np.asarray(long_dirs_10s),
                "run_ids": np.asarray(run_ids_10s),
                "campaigns": np.asarray(campaigns_10s),
                "n_frames": np.asarray(frames_10s, dtype=np.int64),
                "num_windows": np.asarray(windows_10s, dtype=np.int64),
                "window_vs_long_psf_l1": np.asarray(l1_10s, dtype=np.float64),
                "field_ids": np.asarray(ref_ids, dtype=np.int64),
                "field_xy_arcsec": np.asarray(ref_xy, dtype=np.float32),
                "bands_nm": np.asarray(ordered_10s[0]["bands_nm"], dtype=np.float64),
                "radial_bin_edges_lam_d": geom.radial_edges_lam_d,
                "radial_bin_centers_lam_d": geom.radial_centers_lam_d,
                "radial_bin_counts": geom.radial_bin_counts,
                "radial_bin_zones": np.asarray(geom.radial_zones),
                "mtf_bin_edges_u_norm": geom.mtf_edges_u_norm,
                "mtf_bin_centers_u_norm": geom.mtf_centers_u_norm,
                "mtf_bin_counts": geom.mtf_bin_counts,
                "mtf_passband_mask": geom.mtf_passband_mask,
            }
            target_export_10s: dict[str, np.ndarray] | None = None
            model_cube_10s: dict[str, np.ndarray] | None = None
            phase_list_10s: list[dict[str, float]] | None = None
            base_cube_10s: dict[str, np.ndarray] | None = None

            ho_rms_10s_f64 = np.asarray(
                [float(entry["target_ho_openloop_rms_nm"]) for entry in ordered_10s], dtype=np.float64
            )
            dm_opd_10s_f64 = np.asarray(
                [float(entry["target_dm_opd_rms_nm"]) for entry in ordered_10s], dtype=np.float64
            )
            targ_phase_rms_10s_f64 = np.asarray(
                [float(entry["target_phase_rms_rad"]) for entry in ordered_10s], dtype=np.float64
            )
            max_wind_10s_f64 = np.asarray(
                [float(entry["max_wind_mps"]) for entry in ordered_10s], dtype=np.float64
            )
            zenith_10s_f64 = np.asarray(
                [float(entry["zenith_angle_deg"]) for entry in ordered_10s], dtype=np.float64
            )
            wind_scale_10s_f64 = np.asarray(
                [float(entry["wind_speed_scale"]) for entry in ordered_10s], dtype=np.float64
            )
            interp_alpha_10s_f64 = np.asarray(
                [float(entry["interpolation_alpha"]) for entry in ordered_10s], dtype=np.float64
            )
            profile_labels_10s = [str(entry["profile_label"]) for entry in ordered_10s]

            npz_payload_10s["target_ho_openloop_rms_nm"] = ho_rms_10s_f64.astype(np.float32)
            npz_payload_10s["target_dm_opd_rms_nm"] = dm_opd_10s_f64.astype(np.float32)
            npz_payload_10s["target_phase_rms_rad"] = targ_phase_rms_10s_f64.astype(np.float32)
            npz_payload_10s["max_wind_mps"] = max_wind_10s_f64.astype(np.float32)
            npz_payload_10s["zenith_angle_deg"] = zenith_10s_f64.astype(np.float32)
            npz_payload_10s["wind_speed_scale"] = wind_scale_10s_f64.astype(np.float32)
            npz_payload_10s["interpolation_alpha"] = interp_alpha_10s_f64.astype(np.float32)
            npz_payload_10s["profile_label"] = np.asarray(profile_labels_10s)

            if model is not None:
                phase_list_10s = [entry["phase_metrics"] for entry in ordered_10s]
                model_cube_10s, model_curves_10s = _collate_psf_cubes(
                    [entry["model_psf"] for entry in ordered_10s],
                    include_per_exp_curves=True,
                )
                target_export_10s = model_cube_10s
                model_report_10s = _build_stratified_psf_report(
                    model_cube_10s,
                    zone_masks_1d,
                    run_ids_10s,
                    campaigns=campaigns_10s,
                    phase_per_exp=phase_list_10s,
                )
                model_report_10s["command_mode"] = command_mode
                model_report_10s["psf_head"] = cfg.psf_head
                if run_poly_on_axis:
                    poly_report_10s, poly_arrays_10s = _summarize_polychromatic_on_axis(
                        ordered_10s,
                        poly_filters,
                        campaigns=campaigns_10s,
                        pupil_diameter_px=int(pupil_np.shape[0]),
                        fft_size=cfg.fft_size,
                        poly_filter_meta=poly_filter_meta,
                        stamp=cfg.stamp,
                        patch_grid=cfg.patch_grid,
                        include_per_obs_curves=True,
                    )
                    model_report_10s["polychromatic_on_axis"] = poly_report_10s
                    long_summary["polychromatic_on_axis"] = poly_report_10s
                    npz_payload_10s.update(poly_arrays_10s)
                long_summary["model"] = model_report_10s
                long_summary["by_campaign"] = model_report_10s["by_campaign"]

                npz_payload_10s["phase_rms_rad"] = np.array(
                    [p["phase_rms_rad"] for p in phase_list_10s], dtype=np.float64
                )
                npz_payload_10s["signed_piston_rad"] = np.array(
                    [p["signed_piston_rad"] for p in phase_list_10s], dtype=np.float64
                )
                npz_payload_10s["abs_piston_rad"] = np.array(
                    [p["abs_piston_rad"] for p in phase_list_10s], dtype=np.float64
                )
                if all(
                    p.get("veran_phase_rms_rad") is not None and math.isfinite(float(p["veran_phase_rms_rad"]))
                    for p in phase_list_10s
                ):
                    npz_payload_10s["veran_phase_rms_rad"] = np.array(
                        [float(p["veran_phase_rms_rad"]) for p in phase_list_10s], dtype=np.float64
                    )
                for k in npz_export_keys:
                    npz_payload_10s[f"model_{k}"] = model_cube_10s[k].astype(np.float32)
                for k, arr in model_curves_10s.items():
                    npz_payload_10s[f"model_{k}"] = arr

            if baseline_stamps is not None:
                base_cube_10s, base_curves_10s = _collate_psf_cubes(
                    [entry["baseline_psf"] for entry in ordered_10s],
                    include_per_exp_curves=True,
                )
                if target_export_10s is None:
                    target_export_10s = base_cube_10s
                base_report_10s = _build_stratified_psf_report(
                    base_cube_10s,
                    zone_masks_1d,
                    run_ids_10s,
                    campaigns=campaigns_10s,
                    phase_per_exp=None,
                )
                if run_poly_on_axis and baseline_poly_filters:
                    base_poly_report_10s, base_poly_arrays_10s = _summarize_polychromatic_on_axis(
                        ordered_10s,
                        baseline_poly_filters,
                        campaigns=campaigns_10s,
                        pupil_diameter_px=int(pupil_np.shape[0]),
                        fft_size=cfg.fft_size,
                        poly_filter_meta=poly_filter_meta,
                        stamp=cfg.stamp,
                        patch_grid=cfg.patch_grid,
                        entry_key="baseline_polychromatic_on_axis",
                        array_prefix="baseline_polychromatic_",
                        include_per_obs_curves=True,
                    )
                    base_report_10s["polychromatic_on_axis"] = base_poly_report_10s
                    npz_payload_10s.update(base_poly_arrays_10s)
                long_summary["baseline"] = base_report_10s
                for k in npz_export_keys:
                    npz_payload_10s[f"baseline_{k}"] = base_cube_10s[k].astype(np.float32)
                for k, arr in base_curves_10s.items():
                    npz_payload_10s[f"baseline_{k}"] = arr

            # Turbulence-regime tertiles (weak / moderate / strong) ordered by target_ho_openloop_rms_nm.
            n_obs_10s = len(ordered_10s)
            turb_order = np.argsort(ho_rms_10s_f64, kind="mergesort")
            turb_splits = np.array_split(turb_order, len(TURBULENCE_REGIMES))
            regime_labels_10s = [""] * n_obs_10s
            by_turbulence_regime: dict[str, Any] = {}
            for reg_name, idx_arr in zip(TURBULENCE_REGIMES, turb_splits):
                if idx_arr.size == 0:
                    continue
                idx_list = [int(i) for i in idx_arr.tolist()]
                for obs_i in idx_list:
                    regime_labels_10s[obs_i] = reg_name
                reg_sel = np.zeros(n_obs_10s, dtype=bool)
                reg_sel[idx_arr] = True
                reg_ordered = [ordered_10s[i] for i in idx_list]
                reg_campaigns = [campaigns_10s[i] for i in idx_list]
                reg_entry: dict[str, Any] = {
                    "count": len(idx_list),
                    "run_ids": [run_ids_10s[i] for i in idx_list],
                    "ho_openloop_rms_nm_min": float(np.min(ho_rms_10s_f64[idx_arr])),
                    "ho_openloop_rms_nm_max": float(np.max(ho_rms_10s_f64[idx_arr])),
                    "ho_openloop_rms_nm_mean": float(np.mean(ho_rms_10s_f64[idx_arr])),
                    "target_phase_rms_rad_mean": float(np.mean(targ_phase_rms_10s_f64[idx_arr])),
                    "max_wind_mps_mean": _safe_nanmean(max_wind_10s_f64[idx_arr]),
                }
                if model_cube_10s is not None and phase_list_10s is not None:
                    reg_phases = [phase_list_10s[i] for i in idx_list]
                    reg_phase_summary: dict[str, float] = {
                        "phase_rms_rad": float(np.mean([p["phase_rms_rad"] for p in reg_phases])),
                        "signed_piston_rad": float(np.mean([p["signed_piston_rad"] for p in reg_phases])),
                        "abs_piston_rad": float(np.mean([p["abs_piston_rad"] for p in reg_phases])),
                    }
                    reg_veran = [
                        float(p["veran_phase_rms_rad"])
                        for p in reg_phases
                        if p.get("veran_phase_rms_rad") is not None
                        and math.isfinite(float(p["veran_phase_rms_rad"]))
                    ]
                    if reg_veran:
                        reg_phase_summary["veran_phase_rms_rad"] = float(np.mean(reg_veran))
                    reg_model_sec: dict[str, Any] = {
                        "phase": reg_phase_summary,
                        "psf": _summarize_psf_stratified_subset(model_cube_10s, zone_masks_1d, reg_sel),
                    }
                    if run_poly_on_axis:
                        reg_poly_rep, _ = _summarize_polychromatic_on_axis(
                            reg_ordered,
                            poly_filters,
                            campaigns=reg_campaigns,
                            pupil_diameter_px=int(pupil_np.shape[0]),
                            fft_size=cfg.fft_size,
                            poly_filter_meta=poly_filter_meta,
                            stamp=cfg.stamp,
                            patch_grid=cfg.patch_grid,
                        )
                        reg_model_sec["polychromatic_on_axis"] = reg_poly_rep
                    reg_entry["model"] = reg_model_sec
                if base_cube_10s is not None:
                    reg_base_sec: dict[str, Any] = {
                        "psf": _summarize_psf_stratified_subset(base_cube_10s, zone_masks_1d, reg_sel),
                    }
                    if run_poly_on_axis and baseline_poly_filters:
                        reg_base_poly_rep, _ = _summarize_polychromatic_on_axis(
                            reg_ordered,
                            baseline_poly_filters,
                            campaigns=reg_campaigns,
                            pupil_diameter_px=int(pupil_np.shape[0]),
                            fft_size=cfg.fft_size,
                            poly_filter_meta=poly_filter_meta,
                            stamp=cfg.stamp,
                            patch_grid=cfg.patch_grid,
                            entry_key="baseline_polychromatic_on_axis",
                            array_prefix="baseline_polychromatic_",
                        )
                        reg_base_sec["polychromatic_on_axis"] = reg_base_poly_rep
                    reg_entry["baseline"] = reg_base_sec
                by_turbulence_regime[reg_name] = reg_entry

            long_summary["by_turbulence_regime"] = by_turbulence_regime
            npz_payload_10s["turbulence_regime_labels"] = np.asarray(regime_labels_10s)

            if target_export_10s is not None:
                for tk, out_name in (
                    ("flux_true", "target_flux"),
                    ("core_e1_true", "target_core_e1"),
                    ("core_e2_true", "target_core_e2"),
                    ("core_r2_true", "target_core_r2"),
                    ("wing_e1_true", "target_wing_e1"),
                    ("wing_e2_true", "target_wing_e2"),
                    ("wing_r2_true", "target_wing_r2"),
                    ("mtf_beyond_cutoff_true", "target_mtf_beyond_cutoff"),
                    ("strehl_true", "target_strehl"),
                    ("fwhm_true_mas", "target_fwhm_mas"),
                    ("ee50_true_mas", "target_ee50_mas"),
                ):
                    npz_payload_10s[out_name] = target_export_10s[tk].astype(np.float32)

            summary["long_exposure_10s"] = long_summary

        if main_process:
            output_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(summary, output_dir / "summary.json")
            _atomic_write_npz(npz_payload, output_dir / "metrics.npz")
            if npz_payload_10s is not None:
                _atomic_write_npz(npz_payload_10s, output_dir / "metrics_10s.npz")
            if probe_10s_payload is not None:
                _atomic_write_npz(probe_10s_payload, output_dir / "probe_10s.npz")
            if npz_payload_10s is not None and isinstance(summary.get("long_exposure_10s"), Mapping):
                from ultimate_project.training.psfr_telemetry import save_psfr_eval_10s_figures

                save_psfr_eval_10s_figures(
                    output_dir,
                    summary["long_exposure_10s"],
                    npz_payload_10s,
                    probe_10s_payload=probe_10s_payload,
                )
            if tb_logdir is not None:
                from ultimate_project.training.psfr_telemetry import (
                    create_psfr_summary_writer,
                    log_psfr_eval_to_tensorboard,
                )

                tb_writer = create_psfr_summary_writer(tb_logdir, is_rank_zero=True)
                log_psfr_eval_to_tensorboard(
                    tb_writer,
                    summary,
                    npz_payload,
                    npz_payload_10s=npz_payload_10s,
                    probe_10s_payload=probe_10s_payload,
                    step_idx=ckpt_global_step,
                )
                tb_writer.flush()
            print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        if distributed:
            dist.barrier()

        return summary
    finally:
        if tb_writer is not None:
            try:
                tb_writer.flush()
            finally:
                tb_writer.close()
        cleanup_distributed(distributed)


def _pack_exposure_psf_metrics(
    batch: dict[str, Any],
    n_fields: int,
    zone_masks_1d: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Reshape scalar metrics to ``[N_fields, 2]`` and pre-stratify 1D curves to ``[2, len(FIELD_ZONES), B]``."""
    packed: dict[str, Any] = {}
    for k, val in batch.items():
        if k == "geometry":
            continue
        arr = np.asarray(val)
        if arr.ndim == 1:
            packed[k] = arr.reshape(n_fields, 2)
        elif arr.ndim == 2:
            per_field = arr.reshape(n_fields, 2, arr.shape[1])
            n_bins = per_field.shape[-1]
            strat = np.zeros((len(BAND_NAMES), len(FIELD_ZONES), n_bins), dtype=np.float64)
            for b_idx in range(len(BAND_NAMES)):
                for z_idx, z_name in enumerate(FIELD_ZONES):
                    z_sel = zone_masks_1d[z_name]
                    if z_sel.any():
                        strat[b_idx, z_idx] = per_field[z_sel, b_idx, :].mean(axis=0)
            packed[k] = strat
    return packed


def _collate_psf_cubes(
    per_exp: list[dict[str, Any]],
    *,
    include_per_exp_curves: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Stack scalar ``[N_exp, N_fields, 2]`` cubes and average ``[2, len(FIELD_ZONES), B]`` curves over exposures."""
    curve_keys = (
        "radial_pred",
        "radial_true",
        "radial_dex",
        "mtf_pred_radial",
        "mtf_true_radial",
        "mtf_rel_error_curve",
    )
    scalar_cubes: dict[str, np.ndarray] = {}
    for k in per_exp[0]:
        if k not in curve_keys:
            scalar_cubes[k] = np.stack([d[k] for d in per_exp], axis=0)

    curves_out: dict[str, np.ndarray] = {}
    for ck in curve_keys:
        curves_out[f"{ck}_by_band_zone"] = np.mean([d[ck] for d in per_exp], axis=0)
    if include_per_exp_curves:
        for ck in ("radial_dex", "mtf_rel_error_curve"):
            curves_out[f"{ck}_by_obs_band_zone"] = np.stack([d[ck] for d in per_exp], axis=0).astype(
                np.float32
            )
    return scalar_cubes, curves_out


def _summarize_gt_propagation(
    ordered: list[dict[str, Any]],
    exp_dirs: list[str],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    gt_list = [entry["gt_prop"] for entry in ordered]
    keys = (
        "hellinger",
        "hellinger_sq",
        "flux_abs_error",
        "flux_sq_error",
        "centroid_error_mas",
        "radial_dex_core",
        "radial_dex_ao_control",
        "radial_dex_super_nyquist_wings",
        "mtf_rel_error",
        "mtf_beyond_cutoff_pred",
    )
    stacked = {k: np.stack([g[k] for g in gt_list], axis=0) for k in keys}  # [N_exp, 2]

    def _agg(mask: np.ndarray) -> dict[str, float]:
        return {
            "hellinger": float(np.mean(stacked["hellinger"][mask])),
            "hellinger_sq": float(np.mean(stacked["hellinger_sq"][mask])),
            "flux_abs_error": float(np.mean(stacked["flux_abs_error"][mask])),
            "flux_mse": float(np.mean(stacked["flux_sq_error"][mask])),
            "centroid_error_mas": float(np.mean(stacked["centroid_error_mas"][mask])),
            "radial_dex_core": float(np.mean(stacked["radial_dex_core"][mask])),
            "radial_dex_ao_control": float(np.mean(stacked["radial_dex_ao_control"][mask])),
            "radial_dex_super_nyquist_wings": float(
                np.mean(stacked["radial_dex_super_nyquist_wings"][mask])
            ),
            "mtf_rel_error": float(np.mean(stacked["mtf_rel_error"][mask])),
            "mtf_beyond_cutoff_pred": float(np.max(stacked["mtf_beyond_cutoff_pred"][mask])),
        }

    full = np.ones_like(stacked["hellinger"], dtype=bool)
    by_band: dict[str, Any] = {}
    for b_idx, b_name in enumerate(BAND_NAMES):
        b_mask = np.zeros_like(full)
        b_mask[:, b_idx] = True
        by_band[b_name] = _agg(b_mask)

    per_exposure = [
        {
            "exposure_dir": exp_dirs[i],
            "J": {
                "hellinger": float(stacked["hellinger"][i, 0]),
                "flux_abs_error": float(stacked["flux_abs_error"][i, 0]),
                "centroid_error_mas": float(stacked["centroid_error_mas"][i, 0]),
            },
            "K": {
                "hellinger": float(stacked["hellinger"][i, 1]),
                "flux_abs_error": float(stacked["flux_abs_error"][i, 1]),
                "centroid_error_mas": float(stacked["centroid_error_mas"][i, 1]),
            },
        }
        for i in range(len(ordered))
    ]
    report = {
        "overall": _agg(full),
        "by_band": by_band,
        "per_exposure": per_exposure,
    }
    arrays = {
        f"gt_prop_{k}": arr for k, arr in stacked.items()
    }
    arrays["gt_prop_radial_dex"] = np.stack([g["radial_dex"] for g in gt_list], axis=0)
    arrays["gt_prop_mtf_pred_radial"] = np.stack([g["mtf_pred_radial"] for g in gt_list], axis=0)
    arrays["gt_prop_mtf_true_radial"] = np.stack([g["mtf_true_radial"] for g in gt_list], axis=0)
    return report, arrays


def load_filter_curve(
    path: str | os.PathLike[str],
    *,
    diameter_m: float = SUBARU_DIAMETER_M,
) -> SpectralFilter:
    """Load a custom ``(wavelength_nm, throughput)`` filter curve from a ``.csv`` or ``.npz`` file."""
    curve_path = Path(path)
    if not curve_path.is_file():
        raise ValueError(f"Filter curve file does not exist: {curve_path}")

    suffix = curve_path.suffix.lower()
    if suffix == ".npz":
        with np.load(curve_path, allow_pickle=False) as data:
            keys = set(data.files)
            wl_key = "wavelengths_nm" if "wavelengths_nm" in keys else ("wavelength_nm" if "wavelength_nm" in keys else None)
            if wl_key is None or "throughput" not in keys:
                raise ValueError(
                    f"Filter curve .npz {curve_path} must contain 'wavelengths_nm' (or 'wavelength_nm') and 'throughput'"
                )
            wl = np.asarray(data[wl_key], dtype=np.float64)
            tr = np.asarray(data["throughput"], dtype=np.float64)
            px_scale = None
            if "pixel_scale_mas" in keys:
                px_scale = float(np.asarray(data["pixel_scale_mas"]).item())
            px_integration: bool | None = None
            if "pixel_integration" in keys:
                px_integration = bool(np.asarray(data["pixel_integration"]).item())
            ref_spectrum = (
                str(np.asarray(data["reference_spectrum"]).item())
                if "reference_spectrum" in keys
                else "raw"
            )
            zenith_deg = (
                float(np.asarray(data["zenith_angle_deg"]).item())
                if "zenith_angle_deg" in keys
                else 0.0
            )
            pa_deg = (
                float(np.asarray(data["parallactic_angle_deg"]).item())
                if "parallactic_angle_deg" in keys
                else 0.0
            )
            rel_trim = (
                float(np.asarray(data["rel_trim_tol"]).item())
                if "rel_trim_tol" in keys
                else 1e-3
            )
            name = str(np.asarray(data["name"]).item()) if "name" in keys else curve_path.stem
        return SpectralFilter.from_throughput(
            wl,
            tr,
            pixel_scale_mas=px_scale,
            pixel_integration=px_integration,
            reference_spectrum=ref_spectrum,
            zenith_angle_deg=zenith_deg,
            parallactic_angle_deg=pa_deg,
            rel_trim_tol=rel_trim,
            diameter_m=diameter_m,
            name=name,
        )

    if suffix == ".csv":
        raw_lines = [
            ln.strip()
            for ln in curve_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if not raw_lines:
            raise ValueError(f"Filter curve .csv {curve_path} is empty")
        first_cells = [c.strip() for c in next(csv.reader([raw_lines[0]]))]
        has_header = False
        try:
            float(first_cells[0])
        except (ValueError, IndexError):
            has_header = True

        wl_vals: list[float] = []
        tr_vals: list[float] = []
        if has_header:
            reader = csv.DictReader(raw_lines)
            if reader.fieldnames is None:
                raise ValueError(f"Filter curve .csv {curve_path} is missing column headers")
            norm_map = {str(col).strip().lower(): col for col in reader.fieldnames if col is not None}
            wl_col = norm_map.get("wavelength_nm") or norm_map.get("wavelengths_nm")
            tr_col = norm_map.get("throughput")
            if wl_col is None or tr_col is None:
                raise ValueError(
                    f"Filter curve .csv {curve_path} must include 'wavelength_nm' (or 'wavelengths_nm') and 'throughput' columns"
                )
            for row in reader:
                wl_vals.append(float(row[wl_col]))
                tr_vals.append(float(row[tr_col]))
        else:
            for row_cells in csv.reader(raw_lines):
                if len(row_cells) < 2:
                    raise ValueError(f"Filter curve .csv {curve_path} rows must have at least 2 numeric columns")
                wl_vals.append(float(row_cells[0]))
                tr_vals.append(float(row_cells[1]))
        if not wl_vals:
            raise ValueError(f"Filter curve .csv {curve_path} has no data rows")
        return SpectralFilter.from_throughput(
            np.asarray(wl_vals, dtype=np.float64),
            np.asarray(tr_vals, dtype=np.float64),
            diameter_m=diameter_m,
            name=curve_path.stem,
        )

    raise ValueError(f"Unsupported filter curve format {suffix!r} for {curve_path}; expected .csv or .npz")


def _compute_stamp_fwhm_and_ee50_mas(
    stamp: np.ndarray,
    pixel_scale_mas: float,
) -> tuple[float, float]:
    """Compute physical PSF FWHM and unit-Parseval 50%-flux radius in milliarcseconds on a 2D stamp."""
    arr = np.maximum(np.asarray(stamp, dtype=np.float64), 0.0)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D PSF stamp with side >= 2, got shape {arr.shape}")
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square 2D PSF stamp, got shape {arr.shape}")
    res = evaluate_psf_stamp_batch(
        arr,
        arr,
        pixel_scales_mas=float(pixel_scale_mas),
        dl_peaks=1.0,
        flux_atol=max(1e-4, float(arr.sum())),
    )
    return float(res["fwhm_pred_mas"]), float(res["ee50_pred_mas"])


def _pad_and_stack_1d(arrays: list[np.ndarray]) -> np.ndarray:
    """Stack 1D float64 curves, NaN-padding on the right only if curve lengths differ."""
    if not arrays:
        return np.zeros((0, 0), dtype=np.float64)
    lengths = [int(a.shape[0]) for a in arrays]
    if len(set(lengths)) == 1:
        return np.stack(arrays, axis=0)
    max_len = max(lengths)
    out = np.full((len(arrays), max_len), np.nan, dtype=np.float64)
    for i, arr in enumerate(arrays):
        out[i, : arr.shape[0]] = arr
    return out


def _pad_and_stack_1d_bool(arrays: list[np.ndarray]) -> np.ndarray:
    """Stack 1D bool arrays, False-padding on the right only if lengths differ."""
    if not arrays:
        return np.zeros((0, 0), dtype=bool)
    lengths = [int(a.shape[0]) for a in arrays]
    if len(set(lengths)) == 1:
        return np.stack([np.asarray(a, dtype=bool) for a in arrays], axis=0)
    max_len = max(lengths)
    out = np.zeros((len(arrays), max_len), dtype=bool)
    for i, arr in enumerate(arrays):
        out[i, : arr.shape[0]] = np.asarray(arr, dtype=bool)
    return out


def _summarize_polychromatic_on_axis(
    ordered: list[dict[str, Any]],
    poly_filters: list[tuple[str, SpectralFilter]],
    *,
    campaigns: list[str],
    pupil_diameter_px: int,
    fft_size: int,
    poly_filter_meta: Mapping[str, tuple[StampGridGeometry, PolychromaticDLReference, float]] | None = None,
    stamp: int = 128,
    patch_grid: int = 32,
    entry_key: str = "polychromatic_on_axis",
    array_prefix: str = "polychromatic_",
    include_per_obs_curves: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Aggregate zero-shot on-axis polychromatic filter metrics across exposures and campaigns."""
    mean_keys = (
        "flux_abs_error",
        "centroid_error_mas",
        "hellinger",
        "hellinger_sq",
        "hellinger_core",
        "hellinger_ao_control",
        "hellinger_super_nyquist_wings",
        "hellinger_sq_core",
        "hellinger_sq_ao_control",
        "hellinger_sq_super_nyquist_wings",
        "radial_dex_core",
        "radial_dex_ao_control",
        "radial_dex_super_nyquist_wings",
        "core_ellipticity_error",
        "core_r2_rel_error",
        "wing_ellipticity_error",
        "wing_r2_rel_error",
        "mtf_rel_error",
        "strehl",
        "strehl_true",
        "strehl_abs_error",
        "fwhm_mas",
        "fwhm_true_mas",
        "fwhm_abs_error_mas",
        "fwhm_over_dl",
        "fwhm_true_over_dl",
        "ee50_mas",
        "ee50_true_mas",
        "ee50_abs_error_mas",
        "ee50_over_dl",
        "ee50_true_over_dl",
    )
    all_scalar_keys = mean_keys + ("flux_sq_error", "mtf_beyond_cutoff_pred", "mtf_beyond_cutoff_true")

    n_exp = len(ordered)
    n_filt = len(poly_filters)
    filt_names = [name for name, _ in poly_filters]
    stacked: dict[str, np.ndarray] = {
        k: np.empty((n_exp, n_filt), dtype=np.float64) for k in all_scalar_keys
    }

    rad_dex_by_filt: list[np.ndarray] = []
    mtf_pred_by_filt: list[np.ndarray] = []
    mtf_true_by_filt: list[np.ndarray] = []
    mtf_rel_err_by_filt: list[np.ndarray] = []
    rad_centers_by_filt: list[np.ndarray] = []
    rad_counts_by_filt: list[np.ndarray] = []
    mtf_centers_by_filt: list[np.ndarray] = []
    mtf_counts_by_filt: list[np.ndarray] = []
    mtf_passband_by_filt: list[np.ndarray] = []
    mtf_cutoff_list: list[float] = []

    for f_idx, (fname, filt) in enumerate(poly_filters):
        for e_idx, entry in enumerate(ordered):
            rec = entry[entry_key][fname]
            for k in all_scalar_keys:
                stacked[k][e_idx, f_idx] = float(rec[k])
        rad_dex_by_filt.append(
            np.mean([entry[entry_key][fname]["radial_dex"] for entry in ordered], axis=0)
        )
        mtf_pred_by_filt.append(
            np.mean([entry[entry_key][fname]["mtf_pred_radial"] for entry in ordered], axis=0)
        )
        mtf_true_by_filt.append(
            np.mean([entry[entry_key][fname]["mtf_true_radial"] for entry in ordered], axis=0)
        )
        mtf_rel_err_by_filt.append(
            np.mean(
                [entry[entry_key][fname]["mtf_rel_error_curve"] for entry in ordered],
                axis=0,
            )
        )
        lam_min = float(filt.wavelengths_nm[0].item())
        u_cut_f = float(filt.effective_wavelength_nm) / lam_min
        mtf_cutoff_list.append(u_cut_f)
        if poly_filter_meta is not None and fname in poly_filter_meta:
            f_geom = poly_filter_meta[fname][0]
        else:
            px_mas = float(filt.resolve_pixel_scale_mas(pupil_diameter_px=pupil_diameter_px, fft_size=fft_size))
            ref_px_mas = float(
                analytical_pixel_scale_mas(
                    filt.effective_wavelength_nm,
                    pupil_diameter_px=pupil_diameter_px,
                    fft_size=fft_size,
                    diameter_m=filt.diameter_m,
                )
            )
            gamma_eff = px_mas / ref_px_mas
            f_geom = build_stamp_grid_geometry(
                stamp,
                pupil_diameter_px=pupil_diameter_px,
                fft_size=fft_size,
                patch_grid=patch_grid,
                scale_lam_d_per_px=gamma_eff * float(pupil_diameter_px) / float(fft_size),
                mtf_cutoff_u_norm=u_cut_f,
            )
        rad_centers_by_filt.append(f_geom.radial_centers_lam_d)
        rad_counts_by_filt.append(f_geom.radial_bin_counts.astype(np.float64))
        mtf_centers_by_filt.append(f_geom.mtf_centers_u_norm)
        mtf_counts_by_filt.append(f_geom.mtf_bin_counts.astype(np.float64))
        mtf_passband_by_filt.append(f_geom.mtf_passband_mask)

    def _agg(mask: np.ndarray) -> dict[str, float | int | None]:
        count = int(mask.sum())
        if count == 0:
            return {"count": 0}
        out: dict[str, float | int | None] = {"count": count}
        nanmean_keys = {
            "ee50_mas",
            "ee50_true_mas",
            "ee50_abs_error_mas",
            "fwhm_over_dl",
            "fwhm_true_over_dl",
            "ee50_over_dl",
            "ee50_true_over_dl",
        }
        for k in mean_keys:
            if k in nanmean_keys:
                out[k] = _safe_nanmean(stacked[k][mask])
            else:
                out[k] = float(np.mean(stacked[k][mask]))
        out["ee50_valid_fraction"] = float(np.mean(np.isfinite(stacked["ee50_mas"][mask])))
        out["ee50_true_valid_fraction"] = float(np.mean(np.isfinite(stacked["ee50_true_mas"][mask])))
        out["flux_rmse"] = float(np.sqrt(np.mean(stacked["flux_sq_error"][mask])))
        out["mtf_beyond_cutoff_pred"] = float(np.max(stacked["mtf_beyond_cutoff_pred"][mask]))
        out["mtf_beyond_cutoff_true"] = float(np.max(stacked["mtf_beyond_cutoff_true"][mask]))
        return out

    full_mask = np.ones((n_exp, n_filt), dtype=bool)
    unique_campaigns = sorted(set(campaigns))
    camp_arr = np.asarray(campaigns)

    by_filter: dict[str, Any] = {}
    eff_wl_list: list[float] = []
    px_scale_list: list[float] = []
    for f_idx, (fname, filt) in enumerate(poly_filters):
        f_mask = np.zeros_like(full_mask)
        f_mask[:, f_idx] = True
        px_mas = float(filt.resolve_pixel_scale_mas(pupil_diameter_px=pupil_diameter_px, fft_size=fft_size))
        eff_wl = float(filt.effective_wavelength_nm)
        ref_px_mas = float(
            analytical_pixel_scale_mas(
                eff_wl,
                pupil_diameter_px=pupil_diameter_px,
                fft_size=fft_size,
                diameter_m=filt.diameter_m,
            )
        )
        scale_ld = (px_mas / ref_px_mas) * (float(pupil_diameter_px) / float(fft_size))
        is_undersampled = bool(scale_ld > 0.5 + 1e-6)
        eff_wl_list.append(eff_wl)
        px_scale_list.append(px_mas)

        f_by_camp: dict[str, Any] = {}
        for camp in unique_campaigns:
            cmask = np.zeros_like(full_mask)
            cmask[camp_arr == camp, f_idx] = True
            f_by_camp[camp] = _agg(cmask)

        by_filter[fname] = {
            "wavelength_range_nm": [float(filt.wavelengths_nm[0].item()), float(filt.wavelengths_nm[-1].item())],
            "effective_wavelength_nm": eff_wl,
            "num_wavelengths": int(filt.num_wavelengths),
            "pixel_scale_mas": px_mas,
            "mtf_cutoff_u_norm": mtf_cutoff_list[f_idx],
            "undersampled": is_undersampled,
            **_agg(f_mask),
            "by_campaign": f_by_camp,
        }

    by_campaign: dict[str, Any] = {}
    for camp in unique_campaigns:
        cmask = np.zeros_like(full_mask)
        cmask[camp_arr == camp, :] = True
        by_campaign[camp] = _agg(cmask)

    report = {
        "filters": filt_names,
        "overall": _agg(full_mask),
        "by_filter": by_filter,
        "by_campaign": by_campaign,
    }
    npz_keys = (
        "hellinger",
        "hellinger_core",
        "hellinger_ao_control",
        "hellinger_super_nyquist_wings",
        "radial_dex_core",
        "radial_dex_ao_control",
        "radial_dex_super_nyquist_wings",
        "mtf_rel_error",
        "flux_abs_error",
        "centroid_error_mas",
        "wing_ellipticity_error",
        "strehl",
        "strehl_true",
        "strehl_abs_error",
        "fwhm_mas",
        "fwhm_true_mas",
        "fwhm_abs_error_mas",
        "ee50_mas",
        "ee50_true_mas",
        "ee50_abs_error_mas",
    )
    arrays: dict[str, np.ndarray] = {
        f"{array_prefix}filter_names": np.asarray(filt_names),
        f"{array_prefix}effective_wavelength_nm": np.asarray(eff_wl_list, dtype=np.float64),
        f"{array_prefix}pixel_scale_mas": np.asarray(px_scale_list, dtype=np.float64),
        f"{array_prefix}mtf_cutoff_u_norm": np.asarray(mtf_cutoff_list, dtype=np.float64),
        f"{array_prefix}radial_bin_centers_lam_d_by_filter": _pad_and_stack_1d(rad_centers_by_filt),
        f"{array_prefix}radial_bin_counts_by_filter": _pad_and_stack_1d(rad_counts_by_filt),
        f"{array_prefix}radial_dex_by_filter": _pad_and_stack_1d(rad_dex_by_filt),
        f"{array_prefix}mtf_bin_centers_u_norm_by_filter": _pad_and_stack_1d(mtf_centers_by_filt),
        f"{array_prefix}mtf_bin_counts_by_filter": _pad_and_stack_1d(mtf_counts_by_filt),
        f"{array_prefix}mtf_passband_mask_by_filter": _pad_and_stack_1d_bool(mtf_passband_by_filt),
        f"{array_prefix}mtf_pred_radial_by_filter": _pad_and_stack_1d(mtf_pred_by_filt),
        f"{array_prefix}mtf_true_radial_by_filter": _pad_and_stack_1d(mtf_true_by_filt),
        f"{array_prefix}mtf_rel_error_curve_by_filter": _pad_and_stack_1d(mtf_rel_err_by_filt),
    }
    for k in npz_keys:
        arrays[f"{array_prefix}{k}"] = stacked[k].astype(np.float32)
    if include_per_obs_curves:
        max_rad_len = max((int(a.shape[0]) for a in rad_centers_by_filt), default=0)
        max_mtf_len = max((int(a.shape[0]) for a in mtf_centers_by_filt), default=0)
        rad_dex_by_obs = np.full((n_exp, n_filt, max_rad_len), np.nan, dtype=np.float32)
        mtf_rel_by_obs = np.full((n_exp, n_filt, max_mtf_len), np.nan, dtype=np.float32)
        for f_idx, (fname, _filt) in enumerate(poly_filters):
            for e_idx, entry in enumerate(ordered):
                r_curve = np.asarray(entry[entry_key][fname]["radial_dex"], dtype=np.float32)
                m_curve = np.asarray(entry[entry_key][fname]["mtf_rel_error_curve"], dtype=np.float32)
                rad_dex_by_obs[e_idx, f_idx, : r_curve.shape[0]] = r_curve
                mtf_rel_by_obs[e_idx, f_idx, : m_curve.shape[0]] = m_curve
        arrays[f"{array_prefix}radial_dex_by_obs_filter"] = rad_dex_by_obs
        arrays[f"{array_prefix}mtf_rel_error_curve_by_obs_filter"] = mtf_rel_by_obs
    return report, arrays


def _sanitize_json_value(value: Any) -> Any:
    """Recursively convert NumPy/Path objects and replace non-finite floats with ``None`` for RFC 8259 JSON."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _sanitize_json_value(value.item())
    if isinstance(value, np.ndarray):
        return [_sanitize_json_value(x) for x in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(x) for x in value]
    return value


def _reduce_obs_metric_f64(arr: np.ndarray, perm: np.ndarray, *, name: str) -> np.ndarray:
    """Align ``[N_obs, ...]`` metric array by ``perm`` and mean-reduce trailing dimensions in ``float64``."""
    a = np.asarray(arr, dtype=np.float64)
    n_obs = int(perm.shape[0])
    if a.ndim < 1 or a.shape[0] != n_obs:
        raise ValueError(f"Expected {name!r} with leading axis N_obs={n_obs}, got shape {a.shape}")
    aligned = a[perm]
    if aligned.ndim == 1:
        return aligned.copy()
    flat = aligned.reshape(n_obs, -1)
    fin = np.isfinite(flat)
    counts = fin.sum(axis=-1)
    sums = np.where(fin, flat, 0.0).sum(axis=-1)
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def _finite_mean_std(vals: np.ndarray) -> tuple[float | None, float | None]:
    fin = np.isfinite(vals)
    if not fin.any():
        return None, None
    v = vals[fin]
    return float(np.mean(v)), float(np.std(v))


def run_psfr_compare_eval(args: Any) -> dict[str, Any]:
    """Compare ``2..N`` ``psfr eval`` ``10.0 s`` output directories on CPU without checkpoints or manifests.

    Validates all directories and aligns observations strictly by ``run_id`` before writing any
    artifact, computes ``float64`` paired per-observation differences ``Delta M_k(obs) = M_k(obs) - M_ref(obs)``
    overall and across deterministic ``Weak / Moderate / Strong`` turbulence tertiles, writes RFC 8259
    ``comparison_summary.json`` (``allow_nan=False``), and exports standalone ``.png`` and Type-42 ``.pdf``
    cross-ablation figures into ``--output-dir``.
    """
    eval_dirs = [Path(p) for p in list(getattr(args, "eval_dirs", []))]
    if len(eval_dirs) < 2:
        raise ValueError(f"psfr compare-eval requires at least 2 evaluation directories, got {len(eval_dirs)}")
    output_dir = Path(getattr(args, "output_dir", Path("psfr_compare_eval")))
    raw_labels = getattr(args, "labels", None)
    ref_arg = getattr(args, "ref", None)
    x_axis = str(getattr(args, "x_axis", "ho_openloop"))
    if x_axis not in ("ho_openloop", "residual_phase"):
        raise ValueError(f"Unsupported --x-axis={x_axis!r}; expected 'ho_openloop' or 'residual_phase'")
    show_mean_psf = bool(getattr(args, "show_mean_psf", False))
    dpi = int(getattr(args, "dpi", 150))
    if dpi < 36:
        raise ValueError(f"--dpi must be >= 36, got {dpi}")

    # Build unique display labels matching eval_dirs 1-to-1.
    if raw_labels is not None:
        if len(raw_labels) != len(eval_dirs):
            raise ValueError(
                f"--labels count ({len(raw_labels)}) must match eval_dirs count ({len(eval_dirs)})"
            )
        labels: list[str] = []
        for raw_lbl in raw_labels:
            lbl = str(raw_lbl).strip()
            if not lbl:
                raise ValueError("--labels entries must be non-empty")
            if lbl.lower() in {"mean-psf", "mean_psf"}:
                raise ValueError(f"--labels entry {lbl!r} collides with reserved 'mean-psf' reference")
            labels.append(lbl)
        if len(set(labels)) != len(labels):
            raise ValueError(f"--labels entries must be unique, got {labels}")
    else:
        base_names = [d.name for d in eval_dirs]
        counts: dict[str, int] = {}
        for nm in base_names:
            counts[nm] = counts.get(nm, 0) + 1
        labels = []
        seen_auto: set[str] = set()
        for idx, (d, nm) in enumerate(zip(eval_dirs, base_names, strict=True)):
            cand = nm if (counts[nm] == 1 and nm.lower() not in {"mean-psf", "mean_psf"}) else f"{nm}_{idx}"
            while cand in seen_auto or cand.lower() in {"mean-psf", "mean_psf"}:
                cand = f"{nm}_{idx}"
                idx += 1
            seen_auto.add(cand)
            labels.append(cand)

    # 1. Load and validate all directories upfront BEFORE writing any file or rendering any figure.
    loaded_summaries: list[dict[str, Any]] = []
    loaded_npz: list[dict[str, np.ndarray]] = []
    raw_run_id_lists: list[list[str]] = []
    for d in eval_dirs:
        sum_path = d / "summary.json"
        npz_path = d / "metrics_10s.npz"
        if not sum_path.is_file():
            raise ValueError(f"Missing required summary.json in evaluation directory: {d}")
        if not npz_path.is_file():
            raise ValueError(f"Missing required metrics_10s.npz in evaluation directory: {d}")
        sum_obj = json.loads(sum_path.read_text(encoding="utf-8"))
        if not isinstance(sum_obj, dict):
            raise ValueError(f"Invalid summary.json root in {d}: expected JSON object")
        with np.load(npz_path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        if "run_ids" not in data:
            raise ValueError(f"Missing required 'run_ids' array in {npz_path}")
        rids = [str(x) for x in np.asarray(data["run_ids"]).reshape(-1).tolist()]
        if len(rids) < 1:
            raise ValueError(f"Empty 'run_ids' in {npz_path}")
        if any(not r.strip() for r in rids):
            raise ValueError(f"Blank run_id encountered in {npz_path}")
        if len(set(rids)) != len(rids):
            raise ValueError(f"Duplicate run_ids encountered in {npz_path}")
        loaded_summaries.append(sum_obj)
        loaded_npz.append(data)
        raw_run_id_lists.append(rids)

    ref_rid_set = set(raw_run_id_lists[0])
    for d, rids in zip(eval_dirs[1:], raw_run_id_lists[1:], strict=True):
        if set(rids) != ref_rid_set:
            missing_in_d = sorted(ref_rid_set - set(rids))
            extra_in_d = sorted(set(rids) - ref_rid_set)
            raise ValueError(
                f"Mismatched run_ids between {eval_dirs[0]} and {d}: "
                f"missing={missing_in_d[:5]}, extra={extra_in_d[:5]}"
            )

    canonical_run_ids = sorted(ref_rid_set)
    n_obs = len(canonical_run_ids)
    perms: list[np.ndarray] = []
    for rids in raw_run_id_lists:
        pos_map = {r: idx for idx, r in enumerate(rids)}
        perms.append(np.asarray([pos_map[r] for r in canonical_run_ids], dtype=np.int64))

    # Validate turbulence x-axis coordinates across all directories after run_id alignment.
    ho_aligned_list: list[np.ndarray] = []
    phase_aligned_list: list[np.ndarray | None] = []
    wind_aligned_list: list[np.ndarray | None] = []
    for d, data, perm in zip(eval_dirs, loaded_npz, perms, strict=True):
        if "target_ho_openloop_rms_nm" not in data:
            raise ValueError(f"Missing required 'target_ho_openloop_rms_nm' in {d / 'metrics_10s.npz'}")
        ho_arr = np.asarray(data["target_ho_openloop_rms_nm"], dtype=np.float64).reshape(-1)
        if ho_arr.shape != (n_obs,):
            raise ValueError(f"Expected [{n_obs}] target_ho_openloop_rms_nm in {d}, got {ho_arr.shape}")
        ho_al = ho_arr[perm]
        if not bool(np.isfinite(ho_al).all()):
            raise ValueError(f"Non-finite target_ho_openloop_rms_nm values in {d}")
        ho_aligned_list.append(ho_al)

        if "target_phase_rms_rad" in data:
            ph_arr = np.asarray(data["target_phase_rms_rad"], dtype=np.float64).reshape(-1)
            if ph_arr.shape != (n_obs,):
                raise ValueError(f"Expected [{n_obs}] target_phase_rms_rad in {d}, got {ph_arr.shape}")
            ph_al = ph_arr[perm]
            if x_axis == "residual_phase" and not bool(np.isfinite(ph_al).all()):
                raise ValueError(f"Non-finite target_phase_rms_rad values in {d} for --x-axis residual_phase")
            phase_aligned_list.append(ph_al)
        else:
            if x_axis == "residual_phase":
                raise ValueError(f"Missing required 'target_phase_rms_rad' in {d} for --x-axis residual_phase")
            phase_aligned_list.append(None)

        if "max_wind_mps" in data:
            w_arr = np.asarray(data["max_wind_mps"], dtype=np.float64).reshape(-1)
            wind_aligned_list.append(w_arr[perm] if w_arr.shape == (n_obs,) else None)
        else:
            wind_aligned_list.append(None)

    ho_rms_f64 = ho_aligned_list[0]
    for d, ho_k in zip(eval_dirs[1:], ho_aligned_list[1:], strict=True):
        if not np.allclose(ho_k, ho_rms_f64, rtol=1e-4, atol=1e-3):
            raise ValueError(
                f"Inconsistent target_ho_openloop_rms_nm after run_id alignment between {eval_dirs[0]} and {d}"
            )
    targ_phase_f64 = phase_aligned_list[0]
    if targ_phase_f64 is not None:
        for d, ph_k in zip(eval_dirs[1:], phase_aligned_list[1:], strict=True):
            if ph_k is not None and bool(np.isfinite(targ_phase_f64).all()) and bool(np.isfinite(ph_k).all()):
                if not np.allclose(ph_k, targ_phase_f64, rtol=1e-4, atol=1e-4):
                    raise ValueError(
                        f"Inconsistent target_phase_rms_rad after run_id alignment between {eval_dirs[0]} and {d}"
                    )
    x_coord_f64 = ho_rms_f64 if x_axis == "ho_openloop" else targ_phase_f64
    assert x_coord_f64 is not None
    max_wind_f64 = next((w for w in wind_aligned_list if w is not None), None)

    # Extract per-observation wide-field metrics for all K models and optional Mean-PSF baseline.
    core_wf_keys = (
        "hellinger",
        "radial_dex_super_nyquist_wings",
        "mtf_rel_error",
        "strehl_abs_error",
    )
    extra_wf_keys = (
        "radial_dex_core",
        "hellinger_super_nyquist_wings",
        "fwhm_abs_error_mas",
        "ee50_abs_error_mas",
    )
    all_wf_keys = core_wf_keys + extra_wf_keys

    wf_model_arrays: dict[str, np.ndarray] = {}
    wf_base_arrays: dict[str, np.ndarray | None] = {}
    for m_key in all_wf_keys:
        model_key = f"model_{m_key}"
        base_key = f"baseline_{m_key}"
        if all(model_key in d for d in loaded_npz):
            wf_model_arrays[m_key] = np.stack(
                [_reduce_obs_metric_f64(d[model_key], perm, name=model_key) for d, perm in zip(loaded_npz, perms, strict=True)],
                axis=0,
            )
        elif m_key in core_wf_keys:
            missing_dirs = [str(ed) for ed, d in zip(eval_dirs, loaded_npz, strict=True) if model_key not in d]
            raise ValueError(f"Missing required wide-field metric {model_key!r} in: {missing_dirs}")
        else:
            continue

        base_cand: np.ndarray | None = None
        for d, perm in zip(loaded_npz, perms, strict=True):
            if base_key in d:
                base_cand = _reduce_obs_metric_f64(d[base_key], perm, name=base_key)
                break
        wf_base_arrays[m_key] = base_cand

    if all("phase_rms_rad" in d for d in loaded_npz):
        wf_model_arrays["phase_rms_rad"] = np.stack(
            [_reduce_obs_metric_f64(d["phase_rms_rad"], perm, name="phase_rms_rad") for d, perm in zip(loaded_npz, perms, strict=True)],
            axis=0,
        )
        wf_base_arrays["phase_rms_rad"] = targ_phase_f64.copy() if targ_phase_f64 is not None else None

    # Resolve --ref strictly BEFORE creating any output directories or figures.
    dir_names_list = [d.name for d in eval_dirs]
    if ref_arg is None:
        ref_kind = "model"
        ref_idx: int | None = 0
        ref_label = labels[0]
    else:
        ref_s = str(ref_arg).strip()
        if not ref_s:
            raise ValueError("--ref must be non-empty when provided")
        if ref_s.lower() in {"mean-psf", "mean_psf"}:
            missing_base = [k for k in core_wf_keys if wf_base_arrays.get(k) is None]
            if missing_base:
                raise ValueError(
                    f"--ref mean-psf requested, but baseline wide-field metrics {missing_base} are absent from metrics_10s.npz"
                )
            ref_kind = "mean_psf"
            ref_idx = None
            ref_label = "Mean-PSF"
        elif ref_s in labels:
            ref_kind = "model"
            ref_idx = labels.index(ref_s)
            ref_label = labels[ref_idx]
        elif ref_s in dir_names_list:
            ref_kind = "model"
            ref_idx = dir_names_list.index(ref_s)
            ref_label = labels[ref_idx]
        else:
            try:
                parsed_idx = int(ref_s)
            except ValueError as exc:
                raise ValueError(f"Could not resolve --ref={ref_s!r} against labels={labels}") from exc
            if not (0 <= parsed_idx < len(eval_dirs)):
                raise ValueError(f"--ref index {parsed_idx} out of range for {len(eval_dirs)} evaluation directories")
            ref_kind = "model"
            ref_idx = parsed_idx
            ref_label = labels[ref_idx]

    # Compute paired per-observation differences Delta M_k(obs) = M_k(obs) - M_ref(obs) in float64.
    wf_delta_arrays: dict[str, np.ndarray] = {}
    for m_key, m_mat in wf_model_arrays.items():
        if ref_kind == "model":
            assert ref_idx is not None
            ref_vec = m_mat[ref_idx]
            deltas = m_mat - ref_vec[None, :]
            deltas[ref_idx] = 0.0  # Exact self-reference zero (atol=0)
        else:
            ref_base = wf_base_arrays.get(m_key)
            if ref_base is not None:
                deltas = m_mat - ref_base[None, :]
            else:
                deltas = np.full_like(m_mat, np.nan)
        wf_delta_arrays[m_key] = deltas

    # Wide-field 1D radial & MTF curves (aligned by perm when [N_obs, 2, 5, B] present).
    d0 = loaded_npz[0]
    if "radial_bin_centers_lam_d" not in d0 or "mtf_bin_centers_u_norm" not in d0:
        raise ValueError(f"Missing wide-field radial/MTF bin centers in {eval_dirs[0] / 'metrics_10s.npz'}")
    r_lam_d = np.asarray(d0["radial_bin_centers_lam_d"], dtype=np.float64).reshape(-1)
    u_norm = np.asarray(d0["mtf_bin_centers_u_norm"], dtype=np.float64).reshape(-1)
    bands_nm = np.asarray(d0.get("bands_nm", [1250.0, 2200.0]), dtype=np.float64).reshape(-1)

    opt_geom_ref: dict[str, Any] = {}
    long_sum_0 = loaded_summaries[0].get("long_exposure_10s")
    if isinstance(long_sum_0, Mapping) and isinstance(long_sum_0.get("optical_geometry"), Mapping):
        opt_geom_ref = dict(long_sum_0["optical_geometry"])
    elif isinstance(loaded_summaries[0].get("optical_geometry"), Mapping):
        opt_geom_ref = dict(loaded_summaries[0]["optical_geometry"])

    if "mtf_passband_mask" in d0 and np.asarray(d0["mtf_passband_mask"]).reshape(-1).shape == u_norm.shape:
        wf_pass_mask = np.asarray(d0["mtf_passband_mask"], dtype=bool).reshape(-1)
    else:
        wf_pass_mask = (u_norm > 0.0) & (u_norm <= 1.0 + 1e-6)
        if not wf_pass_mask.any():
            wf_pass_mask = np.ones(u_norm.shape, dtype=bool)

    wf_rad_counts: np.ndarray | None = None
    wf_mtf_counts: np.ndarray | None = None
    if "radial_bin_counts" in d0 and "mtf_bin_counts" in d0:
        rc0 = np.asarray(d0["radial_bin_counts"], dtype=np.int64).reshape(-1)
        mc0 = np.asarray(d0["mtf_bin_counts"], dtype=np.int64).reshape(-1)
        if rc0.shape == r_lam_d.shape and mc0.shape == u_norm.shape:
            wf_rad_counts, wf_mtf_counts = rc0, mc0
    if wf_rad_counts is None or wf_mtf_counts is None:
        try:
            g_fb = build_stamp_grid_geometry(
                int(opt_geom_ref.get("stamp", opt_geom_ref.get("stamp_size", 128))),
                pupil_diameter_px=int(opt_geom_ref.get("pupil_diameter_px", 256)),
                fft_size=int(opt_geom_ref.get("fft_size", 512)),
                patch_grid=int(opt_geom_ref.get("patch_grid", 32)),
            )
            if g_fb.radial_bin_counts.shape == r_lam_d.shape and g_fb.mtf_bin_counts.shape == u_norm.shape:
                wf_rad_counts, wf_mtf_counts = g_fb.radial_bin_counts, g_fb.mtf_bin_counts
        except Exception:
            pass

    wf_model_dex_list: list[np.ndarray] = []
    wf_model_mtf_err_list: list[np.ndarray] = []
    wf_gt_mtf: np.ndarray | None = None
    wf_base_dex: np.ndarray | None = None
    wf_base_mtf_err: np.ndarray | None = None
    for d_path, data, perm in zip(eval_dirs, loaded_npz, perms, strict=True):
        if "model_radial_dex_by_obs_band_zone" in data:
            md_obs = np.asarray(data["model_radial_dex_by_obs_band_zone"], dtype=np.float64)[perm]
            wf_model_dex_list.append(np.mean(md_obs[:, :2, 0, :], axis=0))
        elif "model_radial_dex_by_band_zone" in data:
            wf_model_dex_list.append(np.asarray(data["model_radial_dex_by_band_zone"], dtype=np.float64)[:2, 0, :])
        else:
            raise ValueError(f"Missing model radial dex curves in {d_path / 'metrics_10s.npz'}")

        if "model_mtf_rel_error_curve_by_obs_band_zone" in data:
            me_obs = np.asarray(data["model_mtf_rel_error_curve_by_obs_band_zone"], dtype=np.float64)[perm]
            wf_model_mtf_err_list.append(np.mean(me_obs[:, :2, 0, :], axis=0))
        elif "model_mtf_rel_error_curve_by_band_zone" in data:
            wf_model_mtf_err_list.append(
                np.asarray(data["model_mtf_rel_error_curve_by_band_zone"], dtype=np.float64)[:2, 0, :]
            )
        else:
            raise ValueError(f"Missing model MTF relative error curves in {d_path / 'metrics_10s.npz'}")

        if wf_gt_mtf is None and "model_mtf_true_radial_by_band_zone" in data:
            wf_gt_mtf = np.asarray(data["model_mtf_true_radial_by_band_zone"], dtype=np.float64)[:2, 0, :]
        if wf_base_dex is None:
            if "baseline_radial_dex_by_obs_band_zone" in data:
                wf_base_dex = np.mean(
                    np.asarray(data["baseline_radial_dex_by_obs_band_zone"], dtype=np.float64)[perm][:, :2, 0, :],
                    axis=0,
                )
            elif "baseline_radial_dex_by_band_zone" in data:
                wf_base_dex = np.asarray(data["baseline_radial_dex_by_band_zone"], dtype=np.float64)[:2, 0, :]
        if wf_base_mtf_err is None:
            if "baseline_mtf_rel_error_curve_by_obs_band_zone" in data:
                wf_base_mtf_err = np.mean(
                    np.asarray(data["baseline_mtf_rel_error_curve_by_obs_band_zone"], dtype=np.float64)[perm][:, :2, 0, :],
                    axis=0,
                )
            elif "baseline_mtf_rel_error_curve_by_band_zone" in data:
                wf_base_mtf_err = np.asarray(data["baseline_mtf_rel_error_curve_by_band_zone"], dtype=np.float64)[:2, 0, :]

    # Polychromatic on-axis subset (>= 1 OTF-capable directory).
    poly_indices = [
        idx
        for idx, data in enumerate(loaded_npz)
        if "polychromatic_filter_names" in data
        and "polychromatic_radial_bin_centers_lam_d_by_filter" in data
        and "polychromatic_radial_dex_by_filter" in data
        and "polychromatic_mtf_bin_centers_u_norm_by_filter" in data
        and "polychromatic_mtf_rel_error_curve_by_filter" in data
    ]
    poly_bundle: dict[str, Any] | None = None
    poly_summary_section: dict[str, Any] | None = None
    if poly_indices:
        p0 = loaded_npz[poly_indices[0]]
        f_names_0 = [str(x) for x in np.asarray(p0["polychromatic_filter_names"]).reshape(-1).tolist()]
        eff_wls_0 = np.asarray(p0.get("polychromatic_effective_wavelength_nm", [1250.0] * len(f_names_0)), dtype=np.float64).reshape(-1)
        px_sc_0 = np.asarray(p0.get("polychromatic_pixel_scale_mas", [20.57] * len(f_names_0)), dtype=np.float64).reshape(-1)
        rc_mat_0 = np.asarray(p0["polychromatic_radial_bin_centers_lam_d_by_filter"], dtype=np.float64)
        mc_mat_0 = np.asarray(p0["polychromatic_mtf_bin_centers_u_norm_by_filter"], dtype=np.float64)
        mt_mat_0 = (
            np.asarray(p0["polychromatic_mtf_true_radial_by_filter"], dtype=np.float64)
            if "polychromatic_mtf_true_radial_by_filter" in p0
            else None
        )
        rcnt_mat_0 = (
            np.asarray(p0["polychromatic_radial_bin_counts_by_filter"], dtype=np.float64)
            if "polychromatic_radial_bin_counts_by_filter" in p0
            else None
        )
        mcnt_mat_0 = (
            np.asarray(p0["polychromatic_mtf_bin_counts_by_filter"], dtype=np.float64)
            if "polychromatic_mtf_bin_counts_by_filter" in p0
            else None
        )
        mpb_mat_0 = (
            np.asarray(p0["polychromatic_mtf_passband_mask_by_filter"], dtype=bool)
            if "polychromatic_mtf_passband_mask_by_filter" in p0
            else None
        )
        ucut_arr_0 = (
            np.asarray(p0["polychromatic_mtf_cutoff_u_norm"], dtype=np.float64).reshape(-1)
            if "polychromatic_mtf_cutoff_u_norm" in p0
            else None
        )

        p_rad_centers: list[np.ndarray] = []
        p_rad_counts: list[np.ndarray | None] = []
        p_mtf_centers: list[np.ndarray] = []
        p_mtf_counts: list[np.ndarray | None] = []
        p_mtf_pb: list[np.ndarray] = []
        p_u_cuts: list[float] = []
        p_gt_mtf: list[np.ndarray | None] = []

        for fi, fname in enumerate(f_names_0):
            r_v = np.isfinite(rc_mat_0[fi])
            m_v = np.isfinite(mc_mat_0[fi])
            r_f = rc_mat_0[fi, r_v]
            u_f = mc_mat_0[fi, m_v]
            p_rad_centers.append(r_f)
            p_mtf_centers.append(u_f)
            u_cut_f = float(ucut_arr_0[fi]) if (ucut_arr_0 is not None and fi < ucut_arr_0.size and math.isfinite(float(ucut_arr_0[fi]))) else 1.0
            p_u_cuts.append(u_cut_f)
            if mpb_mat_0 is not None and mpb_mat_0.shape == mc_mat_0.shape:
                pb_f = mpb_mat_0[fi, m_v]
            else:
                pb_f = (u_f > 0.0) & (u_f <= min(1.0, u_cut_f) + 1e-6)
            if not pb_f.any():
                pb_f = np.ones(u_f.shape, dtype=bool)
            p_mtf_pb.append(pb_f)

            rc_f: np.ndarray | None = None
            if rcnt_mat_0 is not None and rcnt_mat_0.shape == rc_mat_0.shape:
                cand = rcnt_mat_0[fi, r_v]
                if bool(np.isfinite(cand).all()) and bool((cand >= 1).all()):
                    rc_f = np.rint(cand).astype(np.int64)
            mc_f: np.ndarray | None = None
            if mcnt_mat_0 is not None and mcnt_mat_0.shape == mc_mat_0.shape:
                cand_m = mcnt_mat_0[fi, m_v]
                if bool(np.isfinite(cand_m).all()) and bool((cand_m >= 1).all()):
                    mc_f = np.rint(cand_m).astype(np.int64)
            p_rad_counts.append(rc_f)
            p_mtf_counts.append(mc_f)
            p_gt_mtf.append(mt_mat_0[fi, m_v] if (mt_mat_0 is not None and mt_mat_0.shape == mc_mat_0.shape) else None)

        p_model_dex: list[list[np.ndarray | None]] = []
        p_model_mtf_err: list[list[np.ndarray | None]] = []
        p_base_dex: list[np.ndarray | None] = [None] * len(f_names_0)
        p_base_mtf_err: list[np.ndarray | None] = [None] * len(f_names_0)

        for m_idx in poly_indices:
            pdata = loaded_npz[m_idx]
            perm = perms[m_idx]
            pf_names = [str(x) for x in np.asarray(pdata["polychromatic_filter_names"]).reshape(-1).tolist()]
            pf_map = {fn: i for i, fn in enumerate(pf_names)}
            m_dex_per_f: list[np.ndarray | None] = []
            m_err_per_f: list[np.ndarray | None] = []
            for fi, fname in enumerate(f_names_0):
                if fname not in pf_map:
                    m_dex_per_f.append(None)
                    m_err_per_f.append(None)
                    continue
                j_f = pf_map[fname]
                rc_j = np.asarray(pdata["polychromatic_radial_bin_centers_lam_d_by_filter"], dtype=np.float64)[j_f]
                r_vj = np.isfinite(rc_j)
                if "polychromatic_radial_dex_by_obs_filter" in pdata:
                    dex_j = np.mean(
                        np.asarray(pdata["polychromatic_radial_dex_by_obs_filter"], dtype=np.float64)[perm, j_f, :][:, r_vj],
                        axis=0,
                    )
                else:
                    dex_j = np.asarray(pdata["polychromatic_radial_dex_by_filter"], dtype=np.float64)[j_f, r_vj]
                m_dex_per_f.append(dex_j if dex_j.shape == p_rad_centers[fi].shape else None)

                mc_j = np.asarray(pdata["polychromatic_mtf_bin_centers_u_norm_by_filter"], dtype=np.float64)[j_f]
                m_vj = np.isfinite(mc_j)
                if "polychromatic_mtf_rel_error_curve_by_obs_filter" in pdata:
                    err_j = np.mean(
                        np.asarray(pdata["polychromatic_mtf_rel_error_curve_by_obs_filter"], dtype=np.float64)[perm, j_f, :][:, m_vj],
                        axis=0,
                    )
                else:
                    err_j = np.asarray(pdata["polychromatic_mtf_rel_error_curve_by_filter"], dtype=np.float64)[j_f, m_vj]
                m_err_per_f.append(err_j if err_j.shape == p_mtf_centers[fi].shape else None)
            p_model_dex.append(m_dex_per_f)
            p_model_mtf_err.append(m_err_per_f)

            if "baseline_polychromatic_filter_names" in pdata:
                bf_names = [str(x) for x in np.asarray(pdata["baseline_polychromatic_filter_names"]).reshape(-1).tolist()]
                bf_map = {fn: i for i, fn in enumerate(bf_names)}
                for fi, fname in enumerate(f_names_0):
                    if fname not in bf_map:
                        continue
                    bj = bf_map[fname]
                    if p_base_dex[fi] is None and "baseline_polychromatic_radial_dex_by_filter" in pdata:
                        brc = np.asarray(pdata["baseline_polychromatic_radial_bin_centers_lam_d_by_filter"], dtype=np.float64)[bj]
                        bv = np.isfinite(brc)
                        bd_j = np.asarray(pdata["baseline_polychromatic_radial_dex_by_filter"], dtype=np.float64)[bj, bv]
                        if bd_j.shape == p_rad_centers[fi].shape:
                            p_base_dex[fi] = bd_j
                    if p_base_mtf_err[fi] is None and "baseline_polychromatic_mtf_rel_error_curve_by_filter" in pdata:
                        bmc = np.asarray(pdata["baseline_polychromatic_mtf_bin_centers_u_norm_by_filter"], dtype=np.float64)[bj]
                        bmv = np.isfinite(bmc)
                        be_j = np.asarray(pdata["baseline_polychromatic_mtf_rel_error_curve_by_filter"], dtype=np.float64)[bj, bmv]
                        if be_j.shape == p_mtf_centers[fi].shape:
                            p_base_mtf_err[fi] = be_j

        poly_bundle = {
            "model_indices": poly_indices,
            "model_labels": [labels[i] for i in poly_indices],
            "filter_names": f_names_0,
            "eff_wavelengths_nm": eff_wls_0,
            "pixel_scales_mas": px_sc_0,
            "u_cutoffs": p_u_cuts,
            "rad_centers": p_rad_centers,
            "rad_counts": p_rad_counts,
            "mtf_centers": p_mtf_centers,
            "mtf_counts": p_mtf_counts,
            "mtf_pb_masks": p_mtf_pb,
            "gt_mtf": p_gt_mtf,
            "model_dex": p_model_dex,
            "model_mtf_err": p_model_mtf_err,
            "baseline_dex": p_base_dex,
            "baseline_mtf_err": p_base_mtf_err,
        }
        poly_summary_section = {
            "models": [labels[i] for i in poly_indices],
            "filters": f_names_0,
            "mtf_cutoff_u_norm": {fn: float(uc) for fn, uc in zip(f_names_0, p_u_cuts, strict=True)},
        }

    # Deterministic tertiles ordered by target_ho_openloop_rms_nm (matching single-model psfr eval).
    turb_order = np.argsort(ho_rms_f64, kind="mergesort")
    turb_splits = np.array_split(turb_order, len(TURBULENCE_REGIMES))
    obs_regime_labels = [""] * n_obs

    def _summarize_slice(idx_arr: np.ndarray) -> dict[str, Any]:
        metrics_out: dict[str, Any] = {}
        rankings_out: dict[str, list[str]] = {}
        for m_key, m_mat in wf_model_arrays.items():
            d_mat = wf_delta_arrays[m_key]
            m_stats: dict[str, Any] = {}
            rank_pairs: list[tuple[float, int, str]] = []
            for k_i, lbl in enumerate(labels):
                mean_v, std_v = _finite_mean_std(m_mat[k_i, idx_arr])
                dmean_v, dstd_v = _finite_mean_std(d_mat[k_i, idx_arr])
                m_stats[lbl] = {
                    "mean": mean_v,
                    "std": std_v,
                    "delta_vs_ref_mean": dmean_v,
                    "delta_vs_ref_std": dstd_v,
                }
                rank_pairs.append((float("inf") if mean_v is None else mean_v, k_i, lbl))
            base_arr = wf_base_arrays.get(m_key)
            base_stats: dict[str, Any] | None = None
            if base_arr is not None:
                bmean_v, bstd_v = _finite_mean_std(base_arr[idx_arr])
                if ref_kind == "mean_psf":
                    bd_mean, bd_std = 0.0, 0.0
                else:
                    assert ref_idx is not None
                    bd_mean, bd_std = _finite_mean_std((base_arr - m_mat[ref_idx])[idx_arr])
                base_stats = {
                    "mean": bmean_v,
                    "std": bstd_v,
                    "delta_vs_ref_mean": bd_mean,
                    "delta_vs_ref_std": bd_std,
                }
            metrics_out[m_key] = {"models": m_stats, "baseline": base_stats}
            rank_pairs.sort(key=lambda t: (t[0], t[1]))
            rankings_out[m_key] = [t[2] for t in rank_pairs]
        return {"metrics": metrics_out, "rankings": rankings_out}

    all_idx = np.arange(n_obs, dtype=np.int64)
    overall_section = _summarize_slice(all_idx)

    by_turbulence_regime: dict[str, Any] = {}
    for reg_name, idx_arr in zip(TURBULENCE_REGIMES, turb_splits, strict=True):
        if idx_arr.size == 0:
            continue
        idx_int = idx_arr.astype(np.int64)
        for oi in idx_int.tolist():
            obs_regime_labels[oi] = reg_name
        reg_ho = ho_rms_f64[idx_int]
        reg_summary = _summarize_slice(idx_int)
        reg_entry: dict[str, Any] = {
            "count": int(idx_int.size),
            "run_ids": [canonical_run_ids[oi] for oi in idx_int.tolist()],
            "ho_openloop_rms_nm_min": float(np.min(reg_ho)),
            "ho_openloop_rms_nm_max": float(np.max(reg_ho)),
            "ho_openloop_rms_nm_mean": float(np.mean(reg_ho)),
            **reg_summary,
        }
        if targ_phase_f64 is not None:
            reg_entry["target_phase_rms_rad_mean"] = _finite_mean_std(targ_phase_f64[idx_int])[0]
        by_turbulence_regime[reg_name] = reg_entry

    per_obs_metrics: dict[str, Any] = {}
    for m_key, m_mat in wf_model_arrays.items():
        d_mat = wf_delta_arrays[m_key]
        base_arr = wf_base_arrays.get(m_key)
        per_obs_metrics[m_key] = {
            "models": {lbl: m_mat[k_i].tolist() for k_i, lbl in enumerate(labels)},
            "delta_vs_ref": {lbl: d_mat[k_i].tolist() for k_i, lbl in enumerate(labels)},
            "baseline": (base_arr.tolist() if base_arr is not None else None),
        }

    # Build figure bundle and render PNG + Type-42 PDF twins into output_dir.
    comparison_bundle: dict[str, Any] = {
        "labels": labels,
        "x_axis": x_axis,
        "x_values": x_coord_f64,
        "ho_openloop_rms_nm": ho_rms_f64,
        "target_phase_rms_rad": targ_phase_f64,
        "ref_kind": ref_kind,
        "ref_idx": ref_idx,
        "ref_label": ref_label,
        "show_mean_psf": show_mean_psf,
        "optical_geometry": opt_geom_ref,
        "widefield_metrics": {
            m_key: {
                "models": wf_model_arrays[m_key],
                "deltas": wf_delta_arrays[m_key],
                "baseline": wf_base_arrays.get(m_key),
            }
            for m_key in core_wf_keys
        },
        "widefield_curves": {
            "r_lam_d": r_lam_d,
            "radial_bin_counts": wf_rad_counts,
            "u_norm": u_norm,
            "mtf_bin_counts": wf_mtf_counts,
            "mtf_passband_mask": wf_pass_mask,
            "bands_nm": bands_nm,
            "gt_mtf": wf_gt_mtf,
            "model_dex": wf_model_dex_list,
            "model_mtf_err": wf_model_mtf_err_list,
            "baseline_dex": wf_base_dex,
            "baseline_mtf_err": wf_base_mtf_err,
        },
        "polychromatic": poly_bundle,
    }

    from ultimate_project.training.psfr_telemetry import render_psfr_compare_eval_figures

    output_dir.mkdir(parents=True, exist_ok=True)
    written_figs = render_psfr_compare_eval_figures(output_dir, comparison_bundle, dpi=dpi)

    models_meta: list[dict[str, Any]] = []
    for k_i, (d, lbl, sum_obj) in enumerate(zip(eval_dirs, labels, loaded_summaries, strict=True)):
        l10 = sum_obj.get("long_exposure_10s", {})
        m10 = l10.get("model", {}) if isinstance(l10, Mapping) else {}
        models_meta.append(
            {
                "index": k_i,
                "label": lbl,
                "eval_dir": str(d),
                "psf_head": m10.get("psf_head") if isinstance(m10, Mapping) else None,
                "has_polychromatic": k_i in poly_indices,
            }
        )

    comparison_summary: dict[str, Any] = _sanitize_json_value(
        {
            "schema_version": 1,
            "num_observations": n_obs,
            "x_axis": x_axis,
            "show_mean_psf": show_mean_psf,
            "reference": {
                "kind": ref_kind,
                "index": ref_idx,
                "label": ref_label,
            },
            "models": models_meta,
            "run_ids": canonical_run_ids,
            "overall": overall_section,
            "by_turbulence_regime": by_turbulence_regime,
            "polychromatic_on_axis": poly_summary_section,
            "per_observation": {
                "run_ids": canonical_run_ids,
                "turbulence_regime": obs_regime_labels,
                "target_ho_openloop_rms_nm": ho_rms_f64.tolist(),
                "target_phase_rms_rad": (targ_phase_f64.tolist() if targ_phase_f64 is not None else None),
                "max_wind_mps": (max_wind_f64.tolist() if max_wind_f64 is not None else None),
                "metrics": per_obs_metrics,
            },
            "figures": [p.name for p in written_figs],
        }
    )
    _atomic_write_json(comparison_summary, output_dir / "comparison_summary.json")
    return comparison_summary


__all__ = [
    "BAND_NAMES",
    "FIELD_ZONES",
    "PolychromaticDLReference",
    "RADIAL_ZONES",
    "StampGridGeometry",
    "TURBULENCE_REGIMES",
    "accumulate_mean_polychromatic_baseline_shard",
    "analytical_pixel_scale_mas",
    "build_stamp_grid_geometry",
    "compute_stamp_wing_and_mtf_metrics",
    "evaluate_phase_window",
    "evaluate_psf_stamp_batch",
    "load_filter_curve",
    "resolve_exposure_pixel_scales_mas",
    "run_psfr_compare_eval",
    "run_psfr_eval",
]
