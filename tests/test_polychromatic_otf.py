"""Unit tests for polychromatic filter throughput integration and Separable Matrix DTFT optics."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pytest
import torch

from ultimate_project.evaluation.psfr_eval import (
    analytical_pixel_scale_mas as eval_analytical_pixel_scale_mas,
    compute_stamp_wing_and_mtf_metrics,
)
from ultimate_project.optics import (
    SUBARU_DIAMETER_M,
    SpectralFilter,
    analytical_pixel_scale_mas,
    build_compact_hann_psd_templates,
    build_dtft_matrices,
    canonical_h_filter,
    canonical_j_filter,
    canonical_ks_filter,
    cholesky_tip_tilt_structure_function,
    coherent_pupil_lag_otf,
    compact_hann_psd_from_logits,
    de_tilted_chebyshev_coherent_otf,
    fit_exposure_mean_tilt,
    integrated_on_axis_psf,
    integrated_polychromatic_on_axis_psf,
    psd_to_structure_function,
    separable_matrix_dtft,
    uncertainty_pupil_lag_otf,
    uncertainty_structure_function_from_logits,
)
import ultimate_project.optics.polychromatic as poly_mod
from ultimate_project.optics.polychromatic import _ieee_fp32_matmul_context


@dataclass(frozen=True)
class _OpticalCfg:
    fft_size: int
    stamp: int
    ref_nm: float = 1250.0
    frame_chunk: int = 4


def _available_devices() -> list[torch.device]:
    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


def _circular_pupil(side: int, *, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    coords = torch.linspace(-1.0, 1.0, side, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    return ((xx.square() + yy.square()) <= 1.0).to(dtype=dtype)


def _psf_centroid_xy(stamp: torch.Tensor, *, window_sigma_px: float | None = 5.0) -> tuple[float, float]:
    """Compute signed (x_col, y_row) centroid in pixels relative to (stamp//2, stamp//2)."""
    s = stamp.shape[-1]
    c = float(s // 2)
    coords = torch.arange(s, dtype=torch.float64) - c
    p = stamp.detach().to(device="cpu", dtype=torch.float64)
    p = p / p.sum()
    cx = float((p * coords[None, :]).sum().item())
    cy = float((p * coords[:, None]).sum().item())
    if window_sigma_px is not None:
        sig2 = float(window_sigma_px) ** 2
        for _ in range(32):
            dx = coords[None, :] - cx
            dy = coords[:, None] - cy
            w = torch.exp(-0.5 * (dx.square() + dy.square()) / sig2) * p
            w_sum = float(w.sum().item())
            if w_sum <= 1e-12:
                break
            cx = float((w * coords[None, :]).sum().item()) / w_sum
            cy = float((w * coords[:, None]).sum().item()) / w_sum
    return cx, cy


def test_spectral_filter_validation_and_canonical_helpers() -> None:
    """SpectralFilter validates inputs strictly and exposes canonical J/H/Ks filters."""
    # Reject bools everywhere
    with pytest.raises(ValueError, match="boolean"):
        SpectralFilter.monochromatic(True)
    with pytest.raises(ValueError, match="boolean"):
        SpectralFilter.from_throughput([True, 1250.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="boolean"):
        SpectralFilter.from_throughput(torch.tensor([True]), torch.tensor([1.0]))
    with pytest.raises(ValueError, match="boolean"):
        SpectralFilter.from_throughput([1200.0, 1300.0], [True, False])
    with pytest.raises(ValueError, match="boolean"):
        SpectralFilter.from_throughput([1200.0, 1300.0], np.array([True, True]))
    with pytest.raises(ValueError, match="boolean"):
        SpectralFilter.from_throughput([1200.0, 1300.0], [1.0, 1.0], pixel_scale_mas=True)
    with pytest.raises(ValueError, match="integer"):
        SpectralFilter.from_throughput([1200.0, 1300.0], [1.0, 1.0], max_wavelengths=True)
    with pytest.raises(ValueError, match="boolean"):
        SpectralFilter.from_throughput([1200.0, 1300.0], [1.0, 1.0], diameter_m=True)
    with pytest.raises(ValueError, match="integer"):
        SpectralFilter.top_hat(1200.0, 1300.0, num_wavelengths=True)

    # Reject NaN / Inf / non-positive / unsorted / duplicate wavelengths
    for bad_wl in (
        [],
        [float("nan")],
        [float("inf")],
        [0.0, 1250.0],
        [-100.0, 1250.0],
        [1300.0, 1200.0],
        [1250.0, 1250.0],
    ):
        with pytest.raises(ValueError):
            SpectralFilter.from_throughput(bad_wl, [1.0] * len(bad_wl))

    with pytest.raises(ValueError):
        SpectralFilter.from_throughput([[1200.0, 1300.0]], [1.0, 1.0])

    # Reject invalid throughput shapes, signs, NaN/Inf, zero integrated weight
    with pytest.raises(ValueError):
        SpectralFilter.from_throughput([1200.0, 1300.0], [1.0, -0.1])
    with pytest.raises(ValueError):
        SpectralFilter.from_throughput([1200.0, 1300.0], [1.0, float("nan")])
    with pytest.raises(ValueError):
        SpectralFilter.from_throughput([1200.0, 1300.0], [0.0, 0.0])
    with pytest.raises(ValueError):
        SpectralFilter.from_throughput([1200.0, 1300.0], [[1.0, 1.0]])  # 2D rejected
    with pytest.raises(ValueError):
        SpectralFilter.from_throughput([1200.0, 1300.0], [1.0, 1.0, 1.0])  # length mismatch
    # Per-star [B, Q, N] where one star has zero weight
    bad_per_star = torch.tensor([[[1.0, 0.5], [0.0, 0.0]]])
    with pytest.raises(ValueError, match="strictly positive"):
        SpectralFilter.from_throughput([1200.0, 1300.0], bad_per_star)

    # Reject invalid pixel_scale_mas / max_wavelengths / top_hat bounds
    with pytest.raises(ValueError):
        SpectralFilter.monochromatic(1250.0, pixel_scale_mas=0.0)
    with pytest.raises(ValueError):
        SpectralFilter.monochromatic(1250.0, pixel_scale_mas=-10.0)
    with pytest.raises(ValueError):
        SpectralFilter.monochromatic(1250.0, pixel_scale_mas=float("nan"))
    with pytest.raises(ValueError):
        SpectralFilter.from_throughput([1200.0, 1300.0], [1.0, 1.0], max_wavelengths=0)
    with pytest.raises(ValueError):
        SpectralFilter.from_throughput([1200.0, 1300.0], [1.0, 1.0], max_wavelengths=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SpectralFilter.top_hat(1300.0, 1200.0, num_wavelengths=5)

    # Canonical filters & analytical_pixel_scale_mas parity with psfr_eval
    jf = canonical_j_filter()
    hf = canonical_h_filter()
    ksf = canonical_ks_filter()
    for filt, lo, hi, mid, name in (
        (jf, 1170.0, 1330.0, 1250.0, "J"),
        (hf, 1490.0, 1780.0, 1635.0, "H"),
        (ksf, 1990.0, 2310.0, 2150.0, "Ks"),
    ):
        assert filt.name == name
        assert filt.num_wavelengths == 11
        assert math.isclose(float(filt.wavelengths_nm[0]), lo, rel_tol=0.0, abs_tol=1e-5)
        assert math.isclose(float(filt.wavelengths_nm[-1]), hi, rel_tol=0.0, abs_tol=1e-5)
        assert math.isclose(filt.effective_wavelength_nm, mid, rel_tol=0.0, abs_tol=1e-5)
        assert math.isclose(float(filt.weights.sum()), 1.0, rel_tol=0.0, abs_tol=1e-6)
        assert math.isclose(
            filt.resolve_pixel_scale_mas(pupil_diameter_px=256, fft_size=512),
            eval_analytical_pixel_scale_mas(mid, pupil_diameter_px=256, fft_size=512, diameter_m=SUBARU_DIAMETER_M),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

    # Monochromatic default zoom == 1.0 exactly
    mono = SpectralFilter.monochromatic(1250.0)
    assert mono.num_wavelengths == 1
    assert torch.equal(mono.weights, torch.tensor([1.0]))
    assert torch.equal(mono.zoom_factors(pupil_diameter_px=256, fft_size=512), torch.tensor([1.0]))
    assert math.isclose(
        analytical_pixel_scale_mas(1250.0),
        eval_analytical_pixel_scale_mas(1250.0),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_spectral_filter_verbatim_trapezoidal_and_flux_preserving_resampling() -> None:
    """Zero-padding bins drop verbatim, non-uniform trapezoidal weights match, and resampling preserves flux."""
    wl = torch.tensor([950.0, 1100.0, 1180.0, 1210.0, 1265.0, 1340.0, 1500.0, 1650.0], dtype=torch.float64)
    tr = torch.tensor([0.0, 0.0, 0.25, 0.90, 1.00, 0.40, 0.0, 0.0], dtype=torch.float64)
    sf = SpectralFilter.from_throughput(wl, tr)

    expected_wl = torch.tensor([1180.0, 1210.0, 1265.0, 1340.0], dtype=torch.float64)
    expected_tr = torch.tensor([0.25, 0.90, 1.00, 0.40], dtype=torch.float64)
    assert torch.equal(sf.wavelengths_nm, expected_wl)

    # Manual trapezoidal widths on active grid
    d_lam = torch.tensor(
        [
            0.5 * (1210.0 - 1180.0),
            0.5 * (1265.0 - 1180.0),
            0.5 * (1340.0 - 1210.0),
            0.5 * (1340.0 - 1265.0),
        ],
        dtype=torch.float64,
    )
    expected_w = (expected_tr * d_lam) / (expected_tr * d_lam).sum()
    assert torch.allclose(sf.weights, expected_w, rtol=1e-12, atol=1e-12)
    assert math.isclose(sf.effective_wavelength_nm, float((expected_w * expected_wl).sum()), rel_tol=1e-12)

    # Flux-preserving resampling on dense curve
    dense_wl = torch.linspace(1490.0, 1780.0, 81, dtype=torch.float64)
    dense_tr = torch.exp(-0.5 * ((dense_wl - 1620.0) / 55.0).square()) + 0.15
    # Exact continuous trapezoidal integral & first moment of piecewise-linear curve
    dx = dense_wl[1:] - dense_wl[:-1]
    exact_flux = float((0.5 * (dense_tr[:-1] + dense_tr[1:]) * dx).sum().item())
    exact_moment1 = float(
        (
            (dx / 6.0)
            * (dense_tr[:-1] * (2.0 * dense_wl[:-1] + dense_wl[1:]) + dense_tr[1:] * (dense_wl[:-1] + 2.0 * dense_wl[1:]))
        )
        .sum()
        .item()
    )

    resampled = SpectralFilter.from_throughput(dense_wl, dense_tr, max_wavelengths=9)
    assert resampled.num_wavelengths == 9
    assert (resampled.wavelengths_nm[1:] > resampled.wavelengths_nm[:-1]).all()
    assert math.isclose(float(resampled.weights.sum()), 1.0, rel_tol=1e-12, abs_tol=1e-12)
    bin_width = (1780.0 - 1490.0) / 9.0
    resampled_flux = float((resampled.throughput * bin_width).sum().item())
    assert math.isclose(resampled_flux, exact_flux, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(resampled.effective_wavelength_nm, exact_moment1 / exact_flux, rel_tol=1e-11, abs_tol=1e-11)

    # max_wavelengths=1 collapses to single effective wavelength with unit weight
    collapsed = SpectralFilter.from_throughput(dense_wl, dense_tr, max_wavelengths=1)
    assert collapsed.num_wavelengths == 1
    assert torch.allclose(collapsed.weights, torch.tensor([1.0], dtype=torch.float64))
    assert math.isclose(float(collapsed.wavelengths_nm[0]), collapsed.effective_wavelength_nm, rel_tol=1e-12)

    # Per-star [B, Q, N] with shared zero tails and per-star flux preservation
    per_star_tr = torch.zeros((2, 3, 8), dtype=torch.float64)
    per_star_tr[0, 0, 2:6] = torch.tensor([1.0, 0.8, 0.4, 0.1], dtype=torch.float64)
    per_star_tr[0, 1, 2:6] = torch.tensor([0.1, 0.5, 0.9, 1.0], dtype=torch.float64)
    per_star_tr[0, 2, 2:6] = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    per_star_tr[1, :, 2:6] = per_star_tr[0, :, 2:6] * 2.5
    sf_pq = SpectralFilter.from_throughput(wl, per_star_tr)
    assert sf_pq.is_per_query
    assert sf_pq.num_wavelengths == 4
    assert torch.equal(sf_pq.wavelengths_nm, expected_wl)
    assert torch.allclose(sf_pq.weights.sum(dim=-1), torch.ones((2, 3), dtype=torch.float64), atol=1e-12)
    assert torch.allclose(sf_pq.weights[0, 2], torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64), atol=1e-12)

    sf_pq_resamp = SpectralFilter.from_throughput(wl, per_star_tr, max_wavelengths=2)
    assert sf_pq_resamp.num_wavelengths == 2
    assert sf_pq_resamp.weights.shape == (2, 3, 2)
    assert torch.allclose(sf_pq_resamp.weights.sum(dim=-1), torch.ones((2, 3), dtype=torch.float64), atol=1e-12)


@pytest.mark.parametrize("device", _available_devices())
@pytest.mark.parametrize("pupil_side,fft_size,stamp", [(32, 64, 16), (256, 512, 128)])
def test_monochromatic_exact_parity_with_integrated_on_axis_psf(
    device: torch.device,
    pupil_side: int,
    fft_size: int,
    stamp: int,
) -> None:
    """M=1, D_sigma2=0 OTF+DTFT matches integrated_on_axis_psf within atol=1e-6 at 1250 & 2200 nm."""
    cfg = _OpticalCfg(fft_size=fft_size, stamp=stamp, ref_nm=1250.0, frame_chunk=2)
    pupil = _circular_pupil(pupil_side, device=device, dtype=torch.float32)

    # 1. Flat phase: Airy peak at (stamp//2, stamp//2) & exact parity
    flat_phase = torch.zeros((1, 2, pupil_side, pupil_side), device=device, dtype=torch.float32)
    for lam_nm in (1250.0, 2200.0):
        sf = SpectralFilter.monochromatic(lam_nm).to(device=device)
        psf_poly = integrated_polychromatic_on_axis_psf(flat_phase, pupil, sf, cfg)
        psf_ref = integrated_on_axis_psf(
            flat_phase,
            pupil,
            torch.tensor([lam_nm], device=device, dtype=torch.float32),
            cfg,
        )
        assert psf_poly.shape == (1, stamp, stamp)
        assert torch.allclose(psf_poly, psf_ref, atol=1e-6)
        flat_idx = int(torch.argmax(psf_poly[0]).item())
        peak_row, peak_col = divmod(flat_idx, stamp)
        assert (peak_row, peak_col) == (stamp // 2, stamp // 2)

    # 2. Multi-frame turbulent phase + piston invariance + OTF lag (0, 0) == 1.0
    gen = torch.Generator(device="cpu").manual_seed(42)
    turb_phase = (0.7 * torch.randn((2, 6, pupil_side, pupil_side), generator=gen, dtype=torch.float32)).to(device)
    piston = torch.tensor([1.7, -3.1, 0.9, 4.2, -2.4, 5.5], device=device, dtype=torch.float32)[None, :, None, None]
    for lam_nm in (1250.0, 2200.0):
        r_coh = coherent_pupil_lag_otf(turb_phase, pupil, lam_nm, ref_nm=1250.0, n_fft=fft_size, frame_chunk=2)
        assert r_coh.shape == (2, 2 * pupil_side - 1, 2 * pupil_side - 1)
        center_val = r_coh[:, pupil_side - 1, pupil_side - 1]
        assert torch.allclose(center_val.real, torch.ones_like(center_val.real), atol=1e-6)
        assert torch.allclose(center_val.imag, torch.zeros_like(center_val.imag), atol=1e-6)

        sf = SpectralFilter.monochromatic(lam_nm).to(device=device)
        psf_poly = integrated_polychromatic_on_axis_psf(turb_phase, pupil, sf, cfg)
        psf_shifted_piston = integrated_polychromatic_on_axis_psf(turb_phase + piston, pupil, sf, cfg)
        psf_ref = integrated_on_axis_psf(
            turb_phase,
            pupil,
            torch.full((2,), lam_nm, device=device, dtype=torch.float32),
            cfg,
        )
        assert torch.allclose(psf_poly, psf_ref, atol=1e-6)
        assert torch.allclose(psf_poly, psf_shifted_piston, atol=1e-6)

    # 3. Pinhole Parseval flux conservation: every pixel == 1 / N_fft^2
    pinhole = torch.zeros((pupil_side, pupil_side), device=device, dtype=torch.float32)
    pinhole[pupil_side // 2, pupil_side // 2] = 1.0
    sf_1250 = SpectralFilter.monochromatic(1250.0).to(device=device)
    psf_pin = integrated_polychromatic_on_axis_psf(flat_phase, pinhole, sf_1250, cfg)
    psf_pin_ref = integrated_on_axis_psf(
        flat_phase,
        pinhole,
        torch.tensor([1250.0], device=device, dtype=torch.float32),
        cfg,
    )
    expected_pixel = 1.0 / float(fft_size * fft_size)
    assert torch.allclose(psf_pin, psf_pin_ref, atol=1e-7)
    assert torch.allclose(psf_pin, torch.full_like(psf_pin, expected_pixel), atol=1e-7)


@pytest.mark.parametrize("device", _available_devices())
def test_signed_tip_tilt_centroids_and_chromatic_scaling(device: torch.device) -> None:
    """Linear phase ramp yields signed (+8.0, 0.0) px at 1250 nm and (+4.545, 0.0) px at 2200 nm."""
    pupil_side, fft_size, stamp = 256, 512, 128
    cfg = _OpticalCfg(fft_size=fft_size, stamp=stamp, ref_nm=1250.0, frame_chunk=2)
    pupil = _circular_pupil(pupil_side, device=device, dtype=torch.float32)

    cols = torch.arange(pupil_side, device=device, dtype=torch.float32)
    rows = torch.arange(pupil_side, device=device, dtype=torch.float32)
    # Ramp phi(r, c) = +2*pi * (8 / 512) * c shifts focal peak to (+8.0, 0.0) px at 1250 nm.
    ramp_x = (2.0 * math.pi * 8.0 / float(fft_size)) * cols[None, :].expand(pupil_side, pupil_side)
    phase_x = ramp_x[None, None, :, :]

    for lam_nm, expected_dx in ((1250.0, 8.0), (2200.0, 8.0 * 1250.0 / 2200.0)):
        sf = SpectralFilter.monochromatic(lam_nm).to(device=device)
        psf_poly = integrated_polychromatic_on_axis_psf(phase_x, pupil, sf, cfg)
        psf_ref = integrated_on_axis_psf(
            phase_x,
            pupil,
            torch.tensor([lam_nm], device=device, dtype=torch.float32),
            cfg,
        )
        assert torch.allclose(psf_poly, psf_ref, atol=1e-6)
        cx, cy = _psf_centroid_xy(psf_poly[0])
        assert math.isclose(cx, expected_dx, abs_tol=2e-2)
        assert math.isclose(cy, 0.0, abs_tol=1e-3)

    # Also verify +y ramp sign convention matches integrated_on_axis_psf
    ramp_y = (2.0 * math.pi * 6.0 / float(fft_size)) * rows[:, None].expand(pupil_side, pupil_side)
    phase_y = ramp_y[None, None, :, :]
    psf_y_poly = integrated_polychromatic_on_axis_psf(
        phase_y,
        pupil,
        SpectralFilter.monochromatic(1250.0).to(device=device),
        cfg,
    )
    psf_y_ref = integrated_on_axis_psf(
        phase_y,
        pupil,
        torch.tensor([1250.0], device=device, dtype=torch.float32),
        cfg,
    )
    assert torch.allclose(psf_y_poly, psf_y_ref, atol=1e-6)
    cx_y, cy_y = _psf_centroid_xy(psf_y_poly[0])
    assert math.isclose(cx_y, 0.0, abs_tol=1e-3)
    assert math.isclose(cy_y, 6.0, abs_tol=2e-2)


@pytest.mark.parametrize("device", _available_devices())
def test_polychromatic_spectral_linearity_at_fixed_pixel_scale(device: torch.device) -> None:
    """Broadband shared [N] and per-star [B, Q, N] filters match trapezoidal monochromatic superpositions at 20.6 mas/px."""
    pupil_side, fft_size, stamp = 32, 64, 16
    cfg = _OpticalCfg(fft_size=fft_size, stamp=stamp, ref_nm=1250.0, frame_chunk=2)
    pupil = _circular_pupil(pupil_side, device=device, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(123)
    phase = (0.6 * torch.randn((2, 4, pupil_side, pupil_side), generator=gen, dtype=torch.float32)).to(device)

    # Non-uniform spacing + zero-throughput padding tails
    wl = torch.tensor([1100.0, 1200.0, 1480.0, 1550.0, 1690.0, 1810.0, 2100.0], dtype=torch.float32)
    tr_shared = torch.tensor([0.0, 0.0, 0.35, 1.00, 0.80, 0.25, 0.0], dtype=torch.float32)
    fixed_scale_mas = 20.6

    sf_shared = SpectralFilter.from_throughput(wl, tr_shared, pixel_scale_mas=fixed_scale_mas).to(device=device)
    assert sf_shared.num_wavelengths == 4  # zero tails dropped verbatim
    psf_poly_shared = integrated_polychromatic_on_axis_psf(phase, pupil, sf_shared, cfg)
    assert psf_poly_shared.shape == (2, stamp, stamp)

    # Independent monochromatic evaluations at the exact same pixel_scale_mas = 20.6
    mono_slices = []
    for lam in sf_shared.wavelengths_nm.tolist():
        mono_sf = SpectralFilter.monochromatic(lam, pixel_scale_mas=fixed_scale_mas).to(device=device)
        mono_slices.append(integrated_polychromatic_on_axis_psf(phase, pupil, mono_sf, cfg))
    mono_stack = torch.stack(mono_slices, dim=1)  # [B, M, S, S]
    expected_shared = (sf_shared.weights[None, :, None, None] * mono_stack).sum(dim=1)
    assert torch.allclose(psf_poly_shared, expected_shared, atol=1e-6)

    # Per-star [B, Q, N] SED * Filter weights at pixel_scale_mas = 20.6
    tr_pq = torch.zeros((2, 3, len(wl)), dtype=torch.float32)
    tr_pq[0, 0, 2:6] = torch.tensor([0.9, 0.7, 0.3, 0.1])  # blue star
    tr_pq[0, 1, 2:6] = torch.tensor([0.1, 0.4, 0.8, 1.0])  # red star
    tr_pq[0, 2, 2:6] = torch.tensor([0.2, 1.0, 1.0, 0.2])  # flat star
    tr_pq[1, 0, 2:6] = torch.tensor([0.5, 0.5, 0.5, 0.5])
    tr_pq[1, 1, 2:6] = torch.tensor([1.0, 0.2, 0.1, 0.0])
    tr_pq[1, 2, 2:6] = torch.tensor([0.0, 0.3, 0.9, 0.6])
    sf_pq = SpectralFilter.from_throughput(wl, tr_pq, pixel_scale_mas=fixed_scale_mas).to(device=device)
    assert sf_pq.num_wavelengths == 4
    psf_poly_pq = integrated_polychromatic_on_axis_psf(phase, pupil, sf_pq, cfg)
    assert psf_poly_pq.shape == (2, 3, stamp, stamp)

    expected_pq = torch.einsum("bqm,bmij->bqij", sf_pq.weights, mono_stack)
    assert torch.allclose(psf_poly_pq, expected_pq, atol=1e-6)


def test_radial_airy_dark_ring_scales_linearly_with_wavelength() -> None:
    """Airy first dark-ring pixel radii scale linearly as lambda_m / lambda_eff on a fixed detector scale."""
    pupil_side, fft_size, stamp = 256, 512, 128
    cfg = _OpticalCfg(fft_size=fft_size, stamp=stamp, ref_nm=1250.0, frame_chunk=1)
    pupil = _circular_pupil(pupil_side, device=torch.device("cpu"), dtype=torch.float64)
    flat_phase = torch.zeros((1, 1, pupil_side, pupil_side), dtype=torch.float64)

    hf = canonical_h_filter()
    lambda_eff = hf.effective_wavelength_nm
    # Fine fixed angular pixel scale (0.125 * lambda_eff / D) to resolve the first Airy dark ring cleanly.
    oversample = 4.0
    fixed_scale_mas = hf.resolve_pixel_scale_mas(pupil_diameter_px=pupil_side, fft_size=fft_size) / oversample

    test_wavelengths = [1250.0, 1635.0, 2200.0]
    radii_px: list[float] = []
    center = stamp // 2
    for lam_nm in test_wavelengths:
        sf = SpectralFilter.monochromatic(lam_nm, pixel_scale_mas=fixed_scale_mas)
        psf = integrated_polychromatic_on_axis_psf(flat_phase, pupil, sf, cfg)[0]
        # 1D positive horizontal cut from center -> locate first Airy dark ring minimum
        cut = psf[center, center:]
        # Theoretical first dark ring radius: 1.21967 * (fft_size / pupil_side) * oversample * (lam_nm / lambda_eff)
        expected_r = 1.21967 * (float(fft_size) / float(pupil_side)) * oversample * (lam_nm / lambda_eff)
        lo = max(1, int(math.floor(expected_r)) - 2)
        hi = min(len(cut) - 1, int(math.ceil(expected_r)) + 2)
        idx_min = lo + int(torch.argmin(cut[lo : hi + 1]).item())
        # Local linear zero-crossing of Airy amplitude sqrt(intensity) around discrete minimum
        y_m = math.sqrt(max(float(cut[idx_min - 1]), 0.0))
        y_0 = math.sqrt(max(float(cut[idx_min]), 0.0))
        y_p = math.sqrt(max(float(cut[idx_min + 1]), 0.0))
        if y_m < y_p:
            r_measured = float(idx_min) - y_0 / (y_m + y_0)
        else:
            r_measured = float(idx_min) + y_0 / (y_p + y_0)
        radii_px.append(r_measured)
        assert math.isclose(r_measured, expected_r, rel_tol=0.015, abs_tol=0.05)

    # Check linear ratio r(lam_2) / r(lam_1) == lam_2 / lam_1
    for i in range(1, len(test_wavelengths)):
        measured_ratio = radii_px[i] / radii_px[0]
        expected_ratio = test_wavelengths[i] / test_wavelengths[0]
        assert math.isclose(measured_ratio, expected_ratio, rel_tol=0.01)


@pytest.mark.parametrize("device", _available_devices())
def test_compact_hann_bochner_nonnegativity_and_diffraction_mtf_cutoff(device: torch.device) -> None:
    """Compact log-Hann + Cholesky templates are DFT-even, yield Bochner PSF >= 0, and enforce MTF == 0 past u = D / lambda."""
    pupil_side, fft_size, stamp = 64, 128, 32
    pupil = _circular_pupil(pupil_side, device=device, dtype=torch.float32)

    radial_templates, angular_harmonics = build_compact_hann_psd_templates(
        fft_size, num_rings=6, device=device, dtype=torch.float32
    )
    assert radial_templates.shape == (6, fft_size, fft_size)
    assert angular_harmonics.shape == (4, fft_size, fft_size)
    assert torch.allclose(radial_templates[:, 0, 0], torch.zeros(6, device=device), atol=0.0)
    assert torch.allclose(angular_harmonics[:, 0, 0], torch.zeros(4, device=device), atol=0.0)

    # Exact DFT reflection symmetry -> ifft2(Phi).imag == 0
    idx = (-torch.arange(fft_size, device=device)) % fft_size
    assert torch.allclose(radial_templates, radial_templates[:, idx[:, None], idx[None, :]], atol=1e-7)
    assert torch.allclose(angular_harmonics, angular_harmonics[:, idx[:, None], idx[None, :]], atol=1e-7)

    # Step-0 anti-shielding check (logits == 0, softplus_bias == -3.0) -> R_uncert > 0.90 at mid-pupil lags
    zero_logits = torch.zeros((1, 33), device=device, dtype=torch.float32)
    d_zero = uncertainty_structure_function_from_logits(
        zero_logits, (pupil_side, pupil_side), radial_templates, angular_harmonics, softplus_bias=-3.0
    )
    assert d_zero.shape == (1, 2 * pupil_side - 1, 2 * pupil_side - 1)
    assert (d_zero >= 0.0).all()
    assert float(d_zero[0, pupil_side - 1, pupil_side - 1].item()) == 0.0
    r_uncert_zero = uncertainty_pupil_lag_otf(d_zero, 1250.0, ref_nm=1250.0)
    assert float(r_uncert_zero[0, pupil_side - 1, pupil_side - 1].item()) == 1.0
    mid_lag = pupil_side // 2
    assert float(r_uncert_zero[0, pupil_side - 1, pupil_side - 1 + mid_lag].item()) > 0.90

    # Underflow guard at extreme D_sigma2
    huge_d = torch.full((1, 5, 5), 1e6, device=device, dtype=torch.float32)
    huge_d[:, 2, 2] = 0.0
    r_clamped = uncertainty_pupil_lag_otf(huge_d, 900.0, ref_nm=1250.0, max_exponent=40.0)
    assert torch.isfinite(r_clamped).all()
    assert (r_clamped > 0.0).all()
    assert math.isclose(float(r_clamped[0, 0, 0].item()), math.exp(-40.0), rel_tol=1e-4)

    # Negative PSD validation
    with pytest.raises(ValueError, match="nonnegative"):
        psd_to_structure_function(-torch.ones((fft_size, fft_size), device=device), (pupil_side, pupil_side))

    # Bochner PSF >= 0 and MTF == 0 past u = D / lambda_m for arbitrary random logits & phase
    gen = torch.Generator(device="cpu").manual_seed(7)
    phase = (0.4 * torch.randn((2, 4, pupil_side, pupil_side), generator=gen, dtype=torch.float32)).to(device)
    logits = (3.0 * torch.randn((2, 33), generator=gen, dtype=torch.float32)).to(device)
    d_sigma2 = uncertainty_structure_function_from_logits(
        logits, (pupil_side, pupil_side), radial_templates, angular_harmonics, softplus_bias=-3.0
    )

    for lam_nm in (900.0, 1250.0, 1650.0, 2200.0):
        r_coh = coherent_pupil_lag_otf(phase, pupil, lam_nm, ref_nm=1250.0, n_fft=fft_size, frame_chunk=2)
        r_unc = uncertainty_pupil_lag_otf(d_sigma2, lam_nm, ref_nm=1250.0)
        r_total = r_coh * r_unc
        psf = separable_matrix_dtft(r_total, stamp, fft_size, gamma=1.0)
        assert torch.isfinite(psf).all()
        assert (psf >= 0.0).all()
        flux = psf.sum(dim=(-2, -1))
        assert (flux > 0.0).all() and (flux <= 1.0 + 1e-5).all()

    # Verify exact diffraction bandlimit cutoff: MTF == 0 past u = D / lambda_m (atol=1e-6)
    # on uncropped stamp == fft_size (matching test_closedloop_psf.py convention) and in pupil-lag OTF support.
    lag_coords = torch.arange(2 * pupil_side - 1, device=device, dtype=torch.float32) - float(pupil_side - 1)
    lag_r = torch.hypot(lag_coords[None, :], lag_coords[:, None])
    outside_disk = lag_r > float(pupil_side - 1)
    for lam_nm in (900.0, 1250.0, 2200.0):
        r_coh = coherent_pupil_lag_otf(phase, pupil, lam_nm, ref_nm=1250.0, n_fft=fft_size, frame_chunk=2)
        r_unc = uncertainty_pupil_lag_otf(d_sigma2, lam_nm, ref_nm=1250.0)
        r_total = r_coh * r_unc
        assert r_total[:, outside_disk].abs().max().item() < 1e-6

        psf_full = separable_matrix_dtft(r_total, fft_size, fft_size, gamma=1.0)
        res = compute_stamp_wing_and_mtf_metrics(
            psf_full[0],
            psf_full[0],
            pixel_scale_mas=analytical_pixel_scale_mas(lam_nm, pupil_diameter_px=pupil_side, fft_size=fft_size),
            pupil_diameter_px=pupil_side,
            fft_size=fft_size,
            patch_grid=16,
        )
        assert res["mtf_beyond_cutoff_pred"] < 1e-6
        assert np.allclose(res["mtf_pred_radial"][~res["geometry"].mtf_passband_mask], 0.0, atol=1e-6)


def test_ieee_fp32_vs_fp64_outer_wing_precision_and_tf32_context() -> None:
    """IEEE float32 DTFT matches float64 reference below atol=1e-7 in outer wings even under bf16 autocast."""
    pupil_side, fft_size, stamp = 256, 512, 128
    pupil64 = _circular_pupil(pupil_side, device=torch.device("cpu"), dtype=torch.float64)
    gen = torch.Generator(device="cpu").manual_seed(99)
    phase64 = 0.5 * torch.randn((1, 4, pupil_side, pupil_side), generator=gen, dtype=torch.float64)

    r_coh64 = coherent_pupil_lag_otf(phase64, pupil64, 1250.0, ref_nm=1250.0, n_fft=fft_size, frame_chunk=2)
    r_coh32 = r_coh64.to(torch.complex64)

    coords = torch.arange(stamp, dtype=torch.float64) - float(stamp // 2)
    r_px = torch.hypot(coords[None, :], coords[:, None])
    outer_wings = r_px > 32.0  # > 16 lambda/D at 0.5 lambda/D sampling

    for gamma in (0.85, 1.0, 1.15):
        psf64 = separable_matrix_dtft(r_coh64, stamp, fft_size, gamma=gamma)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            psf32 = separable_matrix_dtft(r_coh32, stamp, fft_size, gamma=gamma)
        assert psf32.dtype == torch.float32
        wing_err = (psf32.to(torch.float64) - psf64).abs()[0, outer_wings].max().item()
        assert wing_err < 1e-7

        # Cached DTFT matrices match on-the-fly computation bitwise
        c_mat, s_mat = build_dtft_matrices(2 * pupil_side - 1, stamp, fft_size, gamma=gamma, dtype=torch.float32)
        psf32_cached = separable_matrix_dtft(
            r_coh32, stamp, fft_size, gamma=gamma, cos_y=c_mat, sin_y=s_mat, cos_x=c_mat, sin_x=s_mat
        )
        assert torch.equal(psf32, psf32_cached)

    # Verify _ieee_fp32_matmul_context restores allow_tf32 even if an exception occurs
    orig_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError, match="sentinel"):
            with _ieee_fp32_matmul_context():
                assert torch.backends.cuda.matmul.allow_tf32 is False
                raise RuntimeError("sentinel")
        assert torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_tf32


@pytest.mark.parametrize("device", _available_devices())
def test_autograd_backward_gradients_phase_and_compact_hann_logits(device: torch.device) -> None:
    """Both phase_j and Cholesky+Compact-Hann logits receive finite non-zero gradients through OTF + DTFT."""
    pupil_side, fft_size, stamp = 32, 64, 16
    pupil = _circular_pupil(pupil_side, device=device, dtype=torch.float32)
    radial_templates, angular_harmonics = build_compact_hann_psd_templates(
        fft_size, num_rings=6, device=device, dtype=torch.float32
    )

    gen = torch.Generator(device="cpu").manual_seed(2026)
    phase_j = (0.3 * torch.randn((2, 4, pupil_side, pupil_side), generator=gen, dtype=torch.float32)).to(device)
    phase_j.requires_grad_(True)
    logits = (0.1 * torch.randn((2, 33), generator=gen, dtype=torch.float32)).to(device)
    logits.requires_grad_(True)

    # Build a distinct target PSF (defocused) so gradients are non-trivial
    coords = torch.linspace(-1.0, 1.0, pupil_side, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    defocus = (1.5 * (xx.square() + yy.square()))[None, None, :, :].expand(2, 4, -1, -1)
    with torch.no_grad():
        target_psf = separable_matrix_dtft(
            coherent_pupil_lag_otf(defocus, pupil, 1250.0, ref_nm=1250.0, n_fft=fft_size),
            stamp,
            fft_size,
            gamma=1.0,
        )

    sf = canonical_h_filter(num_wavelengths=3).to(device=device)
    gammas = sf.zoom_factors(pupil_diameter_px=pupil_side, fft_size=fft_size, device="cpu", dtype=torch.float64)

    amp_device = device.type if device.type in ("cpu", "cuda") else "cpu"
    with torch.amp.autocast(amp_device, dtype=torch.bfloat16, enabled=(device.type in ("cpu", "cuda"))):
        d_sigma2 = uncertainty_structure_function_from_logits(
            logits, (pupil_side, pupil_side), radial_templates, angular_harmonics, softplus_bias=-3.0
        )
        psf_pred = torch.zeros((2, stamp, stamp), device=device, dtype=torch.float32)
        for m in range(sf.num_wavelengths):
            lam_m = float(sf.wavelengths_nm[m].item())
            gamma_m = float(gammas[m].item())
            r_coh = coherent_pupil_lag_otf(phase_j, pupil, lam_m, ref_nm=1250.0, n_fft=fft_size, frame_chunk=2)
            r_unc = uncertainty_pupil_lag_otf(d_sigma2, lam_m, ref_nm=1250.0)
            psf_m = separable_matrix_dtft(r_coh * r_unc, stamp, fft_size, gamma=gamma_m)
            psf_pred = psf_pred + sf.weights[m] * psf_m

        # Hellinger-style loss
        loss = (torch.sqrt(psf_pred + 1e-12) - torch.sqrt(target_psf + 1e-12)).square().mean()

    loss.backward()
    assert phase_j.grad is not None
    assert logits.grad is not None
    assert torch.isfinite(phase_j.grad).all()
    assert torch.isfinite(logits.grad).all()
    assert phase_j.grad.abs().max().item() > 0.0
    assert logits.grad.abs().max().item() > 0.0


def test_rectangular_pupil_and_input_validation_errors() -> None:
    """Rectangular [H_p, W_p] pupils work cleanly and invalid OTF/DTFT inputs fail loudly."""
    h_p, w_p = 16, 24
    pupil = torch.ones((h_p, w_p), dtype=torch.float32)
    phase = torch.zeros((1, 2, h_p, w_p), dtype=torch.float32)

    r_coh = coherent_pupil_lag_otf(phase, pupil, 1250.0, n_fft=48)
    assert r_coh.shape == (1, 2 * h_p - 1, 2 * w_p - 1)
    assert math.isclose(float(r_coh[0, h_p - 1, w_p - 1].real.item()), 1.0, abs_tol=1e-6)
    psf = separable_matrix_dtft(r_coh, (12, 16), ref_fft_size=48, gamma=1.0)
    assert psf.shape == (1, 12, 16)
    assert (psf >= 0.0).all()

    with pytest.raises(ValueError, match="n_fft"):
        coherent_pupil_lag_otf(phase, pupil, 1250.0, n_fft=46)  # < 2*24 - 1 = 47
    with pytest.raises(ValueError, match="amplitude"):
        coherent_pupil_lag_otf(phase, torch.zeros((h_p, w_p)), 1250.0, n_fft=48)
    with pytest.raises(ValueError, match="odd"):
        separable_matrix_dtft(torch.ones((1, 10, 10)), 8, 16)
    with pytest.raises(ValueError, match="Provide both cos_y and sin_y"):
        separable_matrix_dtft(r_coh, 12, 48, cos_y=torch.ones((12, 2 * h_p - 1)))


@pytest.mark.parametrize("device", _available_devices())
def test_pixel_integration_sinc_mtf_and_separable_linear_shift(device: torch.device) -> None:
    """Task 1.1: pixel_integration sinc MTF bounds coarse-pixel flux <= 1, preserves linearity, and shift_px matches exact tilt."""
    # 1. Strict boolean validation for pixel_integration and finite real float validation for shift_px
    for bad_flag in (0, 1, 1.0, "true", None, torch.tensor(True)):
        with pytest.raises(ValueError, match="boolean"):
            SpectralFilter.monochromatic(1250.0, pixel_integration=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="boolean"):
            SpectralFilter.from_throughput([1200.0, 1300.0], [1.0, 1.0], pixel_integration=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="boolean"):
            SpectralFilter.top_hat(1200.0, 1300.0, 5, pixel_integration=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="boolean"):
            canonical_j_filter(pixel_integration=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="boolean"):
            canonical_h_filter(pixel_integration=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="boolean"):
            canonical_ks_filter(pixel_integration=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="boolean"):
            build_dtft_matrices(15, 8, 16, pixel_integration=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="boolean"):
            separable_matrix_dtft(torch.ones((1, 15, 15)), 8, 16, pixel_integration=bad_flag)  # type: ignore[arg-type]

    for bad_shift in (True, False, np.bool_(True), float("nan"), float("inf"), -float("inf"), "2.0"):
        with pytest.raises(ValueError):
            build_dtft_matrices(15, 8, 16, shift_px=bad_shift)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            separable_matrix_dtft(torch.ones((1, 15, 15)), 8, 16, shift_y_px=bad_shift)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            separable_matrix_dtft(torch.ones((1, 15, 15)), 8, 16, shift_x_px=bad_shift)  # type: ignore[arg-type]

    # np.bool_ is accepted and normalized to Python bool; .to() preserves pixel_integration
    sf_np = canonical_h_filter(5, pixel_integration=np.bool_(True))
    assert sf_np.pixel_integration is True and type(sf_np.pixel_integration) is bool
    sf_moved = sf_np.to(device=device)
    assert sf_moved.pixel_integration is True
    assert SpectralFilter.monochromatic(1250.0).pixel_integration is False
    assert canonical_j_filter().pixel_integration is False
    assert canonical_ks_filter(pixel_integration=True).pixel_integration is True

    # 2. Coarse-pixel flat-wavefront flux bound <= 1.0 + 1e-5 with pixel_integration=True vs inflation without it
    pupil_side, fft_size, stamp = 64, 128, 32
    cfg = _OpticalCfg(fft_size=fft_size, stamp=stamp, ref_nm=1250.0, frame_chunk=2)
    pupil = _circular_pupil(pupil_side, device=device, dtype=torch.float32)
    flat_phase = torch.zeros((1, 2, pupil_side, pupil_side), device=device, dtype=torch.float32)

    # At 52.77 mas/px on 1250 nm (gamma ~ 3.24 >> 1), point-sampling inflates peak/total flux > 1.0,
    # whereas pixel_integration=True integrates over the square detector pixel and stays strictly <= 1.0.
    for scale_mas in (20.6, 52.77):
        for lam_nm in (1250.0, 1650.0, 2200.0):
            sf_integ = SpectralFilter.monochromatic(
                lam_nm, pixel_scale_mas=scale_mas, pixel_integration=True
            ).to(device=device)
            psf_integ = integrated_polychromatic_on_axis_psf(flat_phase, pupil, sf_integ, cfg)
            assert torch.isfinite(psf_integ).all() and (psf_integ >= 0.0).all()
            flux_integ = float(psf_integ.sum().item())
            assert 0.0 < flux_integ <= 1.0 + 1e-5

    sf_coarse_pt = SpectralFilter.monochromatic(1250.0, pixel_scale_mas=52.77, pixel_integration=False).to(device)
    psf_coarse_pt = integrated_polychromatic_on_axis_psf(flat_phase, pupil, sf_coarse_pt, cfg)
    assert float(psf_coarse_pt.sum().item()) > 1.05  # confirms aliasing flux inflation without sinc MTF

    # 3. Spectral superposition linearity with pixel_integration=True (shared [N] and per-star [B, Q, N])
    gen = torch.Generator(device="cpu").manual_seed(303)
    turb = (0.5 * torch.randn((2, 4, pupil_side, pupil_side), generator=gen, dtype=torch.float32)).to(device)
    wl = torch.tensor([1100.0, 1250.0, 1550.0, 1800.0, 2200.0, 2500.0], dtype=torch.float32)
    tr_shared = torch.tensor([0.0, 0.4, 1.0, 0.7, 0.3, 0.0], dtype=torch.float32)
    sf_bb = SpectralFilter.from_throughput(
        wl, tr_shared, pixel_scale_mas=20.6, pixel_integration=True
    ).to(device=device)
    psf_bb = integrated_polychromatic_on_axis_psf(turb, pupil, sf_bb, cfg)
    mono_stack = torch.stack(
        [
            integrated_polychromatic_on_axis_psf(
                turb,
                pupil,
                SpectralFilter.monochromatic(lam, pixel_scale_mas=20.6, pixel_integration=True).to(device),
                cfg,
            )
            for lam in sf_bb.wavelengths_nm.tolist()
        ],
        dim=1,
    )
    expected_bb = (sf_bb.weights[None, :, None, None] * mono_stack).sum(dim=1)
    assert torch.allclose(psf_bb, expected_bb, atol=1e-5)

    tr_pq = torch.zeros((2, 2, len(wl)), dtype=torch.float32)
    tr_pq[0, 0, 1:5] = torch.tensor([1.0, 0.6, 0.3, 0.1])
    tr_pq[0, 1, 1:5] = torch.tensor([0.1, 0.4, 0.8, 1.0])
    tr_pq[1, 0, 1:5] = torch.tensor([0.5, 0.5, 0.5, 0.5])
    tr_pq[1, 1, 1:5] = torch.tensor([0.2, 1.0, 0.9, 0.2])
    sf_pq = SpectralFilter.from_throughput(
        wl, tr_pq, pixel_scale_mas=20.6, pixel_integration=True
    ).to(device=device)
    psf_pq = integrated_polychromatic_on_axis_psf(turb, pupil, sf_pq, cfg)
    expected_pq = torch.einsum("bqm,bmij->bqij", sf_pq.weights, mono_stack)
    assert torch.allclose(psf_pq, expected_pq, atol=1e-5)

    # 4. Exact (shift_y_px, shift_x_px) DTFT parity vs OTF phase multiplication and tilted Fraunhofer fft2
    r_coh = coherent_pupil_lag_otf(turb, pupil, 1250.0, ref_nm=1250.0, n_fft=fft_size, frame_chunk=2)
    l_y, l_x = r_coh.shape[-2], r_coh.shape[-1]
    ell_y = torch.arange(l_y, device=device, dtype=torch.float32) - float(l_y // 2)
    ell_x = torch.arange(l_x, device=device, dtype=torch.float32) - float(l_x // 2)

    for gamma_val, sy, sx, px_int in (
        (1.0, 3.25, -4.5, False),
        (1.35, -2.75, 5.1, False),
        (1.80, 2.5, -3.0, True),
    ):
        psf_shifted_dtft = separable_matrix_dtft(
            r_coh,
            stamp,
            fft_size,
            gamma=gamma_val,
            shift_y_px=sy,
            shift_x_px=sx,
            pixel_integration=px_int,
        )
        ph_y = (2.0 * math.pi * gamma_val * sy / float(fft_size)) * ell_y
        ph_x = (2.0 * math.pi * gamma_val * sx / float(fft_size)) * ell_x
        r_tilted = (
            r_coh
            * torch.complex(ph_y.cos(), ph_y.sin())[:, None]
            * torch.complex(ph_x.cos(), ph_x.sin())[None, :]
        )
        psf_shifted_otf = separable_matrix_dtft(
            r_tilted,
            stamp,
            fft_size,
            gamma=gamma_val,
            pixel_integration=px_int,
        )
        assert torch.allclose(psf_shifted_dtft, psf_shifted_otf, atol=1e-6)

    # Explicit sign check against exact tilted Fraunhofer fft2 (propagation.py)
    shift_y_ref, shift_x_ref = -3.0, 5.0
    rows = torch.arange(pupil_side, device=device, dtype=torch.float32)
    cols = torch.arange(pupil_side, device=device, dtype=torch.float32)
    ramp = (2.0 * math.pi / float(fft_size)) * (
        shift_y_ref * rows[:, None] + shift_x_ref * cols[None, :]
    )
    psf_fft_ref = integrated_on_axis_psf(
        ramp[None, None, :, :],
        pupil,
        torch.tensor([1250.0], device=device, dtype=torch.float32),
        cfg,
    )
    r_flat = coherent_pupil_lag_otf(flat_phase[:, :1], pupil, 1250.0, ref_nm=1250.0, n_fft=fft_size)
    psf_dtft_sign = separable_matrix_dtft(
        r_flat, stamp, fft_size, gamma=1.0, shift_y_px=shift_y_ref, shift_x_px=shift_x_ref
    )
    assert torch.allclose(psf_dtft_sign, psf_fft_ref, atol=1e-6)
    cx, cy = _psf_centroid_xy(psf_dtft_sign[0])
    assert math.isclose(cx, shift_x_ref, abs_tol=5e-2)
    assert math.isclose(cy, shift_y_ref, abs_tol=5e-2)


@pytest.mark.parametrize("device", _available_devices())
def test_pruned_fft_and_detilted_adaptive_chebyshev_broadband_parity(
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 1.2: 2-step pruned FFT matches fft2 < 2e-7, and De-Tilted Chebyshev matches exact M-slice propagation with P < M."""
    # 1. Verify 2-step pruned FFT in coherent_pupil_lag_otf matches direct fft2 to < 2e-7
    gen = torch.Generator(device="cpu").manual_seed(111)
    p64 = _circular_pupil(64, device=device, dtype=torch.float32)
    ph64 = (0.9 * torch.randn((2, 4, 64, 64), generator=gen, dtype=torch.float32)).to(device)
    r_pruned = coherent_pupil_lag_otf(ph64, p64, 1550.0, ref_nm=1250.0, n_fft=128, frame_chunk=2)
    scale = 1250.0 / 1550.0
    ang = ph64 * scale
    fld = p64 * torch.complex(ang.cos(), ang.sin())
    foc2d = torch.fft.fft2(fld, s=(128, 128))
    pwr2d = (foc2d.real.square() + foc2d.imag.square()).sum(dim=1) / (4.0 * p64.square().sum())
    r_fft2_full = torch.fft.fftshift(torch.fft.ifft2(pwr2d), dim=(-2, -1))
    r_fft2 = r_fft2_full[:, 64 - 63 : 64 + 64, 64 - 63 : 64 + 64]
    assert (r_pruned - r_fft2).abs().max().item() < 2e-7

    # 2. fit_exposure_mean_tilt recovers exact (g_bar_y, g_bar_x) despite arbitrary piston & asymmetric mask
    asym_pupil = p64.clone()
    asym_pupil[:20, :20] = 0.0
    rows = torch.arange(64, device=device, dtype=torch.float32) - 32.0
    cols = torch.arange(64, device=device, dtype=torch.float32) - 32.0
    g_y_true, g_x_true = -0.37, 0.62
    piston = torch.tensor([11.0, -5.5, 2.3, -8.1], device=device)[None, :, None, None]
    pure_ramp = (g_y_true * rows[:, None] + g_x_true * cols[None, :])[None, None] + piston
    g_y_est, g_x_est, tilde_pure = fit_exposure_mean_tilt(pure_ramp, asym_pupil)
    assert math.isclose(float(g_y_est.item()), g_y_true, abs_tol=1e-5)
    assert math.isclose(float(g_x_est.item()), g_x_true, abs_tol=1e-5)
    # After removing per-frame piston, tilde_pure is zero across illuminated pixels
    illum = asym_pupil > 0
    for t in range(4):
        vals = tilde_pure[0, t, illum]
        assert (vals - vals.mean()).abs().max().item() < 1e-4

    # 3. De-Tilted Adaptive Chebyshev parity on both 64x64 and 256x256 pupils with RMS >= 0.8 rad + +24.0 px tilt
    from ultimate_project.training.psfr_losses import psf_hellinger_flux_losses

    for pupil_side, n_fft, stamp, shift_px in ((64, 128, 64, 12.0), (256, 512, 128, 24.0)):
        pupil = _circular_pupil(pupil_side, device=device, dtype=torch.float32)
        b_size, t_frames = 2, 4
        # Smooth Kolmogorov-like turbulence normalized to RMS = 0.9 rad at 1250 nm
        noise = torch.randn((b_size, t_frames, pupil_side, pupil_side), generator=gen, dtype=torch.float32)
        freqs = torch.fft.fftfreq(pupil_side, dtype=torch.float32) * float(pupil_side)
        ky, kx = torch.meshgrid(freqs, freqs, indexing="ij")
        kr = torch.hypot(ky, kx).clamp_min(1.0)
        spec_filt = kr.pow(-11.0 / 6.0)
        spec_filt[0, 0] = 0.0
        turb_cpu = torch.fft.ifft2(torch.fft.fft2(noise) * spec_filt).real
        mask_cpu = pupil.cpu() > 0
        t_mean = (turb_cpu * mask_cpu).sum(dim=(-2, -1), keepdim=True) / mask_cpu.sum()
        t_std = (((turb_cpu - t_mean).square() * mask_cpu).sum(dim=(-2, -1), keepdim=True) / mask_cpu.sum()).sqrt()
        turb_cpu = (turb_cpu - t_mean) / t_std * 0.9

        # Add large +shift_px focal-shift ramp (> 75 rad PV across D for +24 px on 256x256)
        cols_p = torch.arange(pupil_side, dtype=torch.float32) - 0.5 * float(pupil_side)
        rows_p = torch.arange(pupil_side, dtype=torch.float32) - 0.5 * float(pupil_side)
        g_x = 2.0 * math.pi * shift_px / float(n_fft)
        g_y = 2.0 * math.pi * (-0.25 * shift_px) / float(n_fft)
        ramp_p = g_y * rows_p[:, None] + g_x * cols_p[None, :]
        if pupil_side == 256:
            assert float((ramp_p[mask_cpu].max() - ramp_p[mask_cpu].min()).item()) > 75.0
        phase = (turb_cpu + ramp_p[None, None, :, :]).to(device)

        h_filter = canonical_h_filter(num_wavelengths=11).to(device=device)
        wide_filter = SpectralFilter.top_hat(900.0, 2500.0, num_wavelengths=21).to(device=device)
        cfg = _OpticalCfg(fft_size=n_fft, stamp=stamp, ref_nm=1250.0, frame_chunk=2)

        for sf in (h_filter, wide_filter):
            m_slices = sf.num_wavelengths
            called_counts: list[int] = []
            orig_coh = poly_mod.coherent_pupil_lag_otf

            def _spy_coh(*args, **kwargs):
                wl_arg = args[2] if len(args) >= 3 else kwargs["wavelength_nm"]
                n_wl = int(wl_arg.numel()) if torch.is_tensor(wl_arg) else 1
                called_counts.append(n_wl)
                return orig_coh(*args, **kwargs)

            monkeypatch.setattr(poly_mod, "coherent_pupil_lag_otf", _spy_coh)
            psf_cheb = integrated_polychromatic_on_axis_psf(phase, pupil, sf, cfg, use_chebyshev=True)
            monkeypatch.setattr(poly_mod, "coherent_pupil_lag_otf", orig_coh)

            assert len(called_counts) == 1
            assert called_counts[0] < m_slices  # strictly P < M coherent OTF sweeps!

            psf_exact = integrated_polychromatic_on_axis_psf(phase, pupil, sf, cfg, use_chebyshev=False)
            assert (psf_cheb - psf_exact).abs().max().item() < 1e-5
            h_sq, _ = psf_hellinger_flux_losses(psf_cheb, psf_exact)
            assert float(h_sq.item()) < 1e-6

            # On CPU float64, verify even sqrt(H^2) < 1e-6 and return_tilt=True separable DTFT folding parity
            if device.type == "cpu" and pupil_side == 64:
                ph64_d = phase.double()
                pup64_d = pupil.double()
                sf64 = sf.to(device="cpu", dtype=torch.float64)
                gammas = sf64.zoom_factors(pupil_diameter_px=pupil_side, fft_size=n_fft, device="cpu", dtype=torch.float64)
                r_tilde, gy_est, gx_est = de_tilted_chebyshev_coherent_otf(
                    ph64_d, pup64_d, sf64.wavelengths_nm, ref_nm=1250.0, n_fft=n_fft, frame_chunk=2, return_tilt=True
                )
                s_m = 1250.0 / sf64.wavelengths_nm
                psf_folded = torch.zeros((b_size, stamp, stamp), dtype=torch.float64)
                for b in range(b_size):
                    for m in range(m_slices):
                        g_m = float(gammas[m].item())
                        sy_m = float((s_m[m] * gy_est[b] * float(n_fft) / (2.0 * math.pi * g_m)).item())
                        sx_m = float((s_m[m] * gx_est[b] * float(n_fft) / (2.0 * math.pi * g_m)).item())
                        psf_folded[b] = psf_folded[b] + sf64.weights[m] * separable_matrix_dtft(
                            r_tilde[b, m], stamp, n_fft, gamma=g_m, shift_y_px=sy_m, shift_x_px=sx_m
                        )
                psf_exact64 = integrated_polychromatic_on_axis_psf(ph64_d, pup64_d, sf64, cfg, use_chebyshev=False)
                assert (psf_folded - psf_exact64).abs().max().item() < 1e-6
                p1 = psf_folded / psf_folded.sum(dim=(-2, -1), keepdim=True)
                p2 = psf_exact64 / psf_exact64.sum(dim=(-2, -1), keepdim=True)
                hell_dist = float((0.5 * (p1.sqrt() - p2.sqrt()).square().sum(dim=(-2, -1))).sqrt().max().item())
                assert hell_dist < 1e-6

    # 4. M <= 3 executes exact slices with zero interpolation, and autograd flows cleanly through Chebyshev
    ph_grad = ph64[:1, :2].clone().detach().requires_grad_(True)
    wl_grad = torch.linspace(1490.0, 1780.0, 9, device=device)
    r_g = de_tilted_chebyshev_coherent_otf(ph_grad, p64, wl_grad, ref_nm=1250.0, n_fft=128, frame_chunk=2)
    assert torch.is_tensor(r_g) and r_g.shape == (1, 9, 127, 127)
    (r_g.real.square() + r_g.imag.square()).mean().backward()
    assert ph_grad.grad is not None and torch.isfinite(ph_grad.grad).all()
    assert ph_grad.grad.abs().max().item() > 0.0

    wl_3 = torch.tensor([1250.0, 1650.0, 2200.0], device=device)
    r_cheb_3 = de_tilted_chebyshev_coherent_otf(ph64[:1, :2], p64, wl_3, ref_nm=1250.0, n_fft=128)
    r_exact_3 = coherent_pupil_lag_otf(ph64[:1, :2], p64, wl_3, ref_nm=1250.0, n_fft=128)
    assert torch.equal(r_cheb_3, r_exact_3)


@pytest.mark.parametrize("device", _available_devices())
def test_cholesky_tip_tilt_and_compact_hann_psd_primitives(device: torch.device) -> None:
    """Task 1.3: unit Hann ring variance, zero |kappa|==1 leakage for r>=2, non-periodic quadratic D_TT, step-0 R_uncert>0.90, Bochner >= 0, and full gradients."""
    pupil_side, n_fft, stamp = 64, 128, 32
    num_rings = 6
    pupil = _circular_pupil(pupil_side, device=device, dtype=torch.float32)

    radial_templates, angular_harmonics = build_compact_hann_psd_templates(
        n_fft, num_rings=num_rings, device=device, dtype=torch.float32
    )
    assert radial_templates.shape == (num_rings, n_fft, n_fft)
    assert angular_harmonics.shape == (4, n_fft, n_fft)
    assert (radial_templates >= 0.0).all()
    assert torch.allclose(radial_templates[:, 0, 0], torch.zeros(num_rings, device=device), atol=0.0)
    assert torch.allclose(angular_harmonics[:, 0, 0], torch.zeros(4, device=device), atol=0.0)

    # Exact DFT reflection symmetry -> ifft2(Phi).imag == 0
    idx = (-torch.arange(n_fft, device=device)) % n_fft
    assert torch.allclose(radial_templates, radial_templates[:, idx[:, None], idx[None, :]], atol=1e-7)
    assert torch.allclose(angular_harmonics, angular_harmonics[:, idx[:, None], idx[None, :]], atol=1e-7)

    # 1. Unit ring variance: 2 * B_r[0] == 1.0 (atol=1e-5) for every ring r = 0..R-1
    for r in range(num_rings):
        b_r = torch.fft.ifft2(radial_templates[r])
        assert b_r.imag.abs().max().item() < 1e-6
        assert math.isclose(float(2.0 * b_r[0, 0].real.item()), 1.0, abs_tol=1e-5)
        assert math.isclose(float(2.0 * radial_templates[r].mean().item()), 1.0, abs_tol=1e-5)

    # 2. Strictly zero leakage at |kappa| == 1 (kr <= 1.0 + 1e-9) for upper rings r >= 2 (R = 6, n_fft >= 64)
    for check_n in (64, 128, 512):
        r_tpl, _ = build_compact_hann_psd_templates(check_n, num_rings=6, device="cpu", dtype=torch.float64)
        freqs = torch.fft.fftfreq(check_n, dtype=torch.float64) * float(check_n)
        ky, kx = torch.meshgrid(freqs, freqs, indexing="ij")
        kr = torch.hypot(ky, kx)
        k1_mask = (kr > 0.0) & (kr <= 1.0 + 1e-9)
        assert k1_mask.any()
        for r in range(2, 6):
            assert float(r_tpl[r, k1_mask].abs().max().item()) == 0.0

    # 3. Non-periodic quadratic growth of D_TT all the way to |ell| = D - 1 (no 512-grid DFT turnover!)
    tt_logits = torch.tensor([[1.2, 0.7, 0.5], [-0.4, -1.1, 1.5]], device=device, dtype=torch.float32)
    d_tt = cholesky_tip_tilt_structure_function(tt_logits, (pupil_side, pupil_side), softplus_bias=-3.0)
    assert d_tt.shape == (2, 2 * pupil_side - 1, 2 * pupil_side - 1)
    assert (d_tt >= 0.0).all()
    c = pupil_side - 1
    assert torch.allclose(d_tt[:, c, c], torch.zeros(2, device=device), atol=0.0)
    # Check D_TT(2 * ell) == 4 * D_TT(ell) for horizontal, vertical, and diagonal lags out to |ell| = D - 2
    half_max = (pupil_side - 1) // 2
    for dy, dx in ((half_max, 0), (0, half_max), (half_max, half_max), (half_max, -half_max)):
        d1 = d_tt[:, c + dy, c + dx]
        d2 = d_tt[:, c + 2 * dy, c + 2 * dx]
        assert (d1 > 0.0).all()
        assert torch.allclose(d2, 4.0 * d1, rtol=1e-5, atol=1e-6)
    # Strict monotonic growth along x right up to |ell| = D - 1
    radial_x = d_tt[0, c, c:]
    assert (radial_x[1:] > radial_x[:-1]).all()

    # 4. compact_hann_psd_from_logits shape parity ([..., 5*R] vs [..., R, 5]) and exact zero-angular identity
    gen = torch.Generator(device="cpu").manual_seed(404)
    ring_logits_flat = (1.5 * torch.randn((2, 5 * num_rings), generator=gen, dtype=torch.float32)).to(device)
    ring_logits_r5 = ring_logits_flat.reshape(2, num_rings, 5)
    psd_flat = compact_hann_psd_from_logits(ring_logits_flat, radial_templates, angular_harmonics, softplus_bias=-3.0)
    psd_r5 = compact_hann_psd_from_logits(ring_logits_r5, radial_templates, angular_harmonics, softplus_bias=-3.0)
    assert torch.allclose(psd_flat, psd_r5, atol=1e-7)
    assert (psd_flat >= 0.0).all()
    assert torch.fft.ifft2(psd_flat).imag.abs().max().item() < 1e-5

    iso_logits = torch.zeros((1, num_rings, 5), device=device, dtype=torch.float32)
    iso_logits[0, :, 0] = torch.linspace(-1.0, 2.0, num_rings, device=device)
    psd_iso = compact_hann_psd_from_logits(iso_logits, radial_templates, angular_harmonics, softplus_bias=-3.0)
    expected_amps = torch.nn.functional.softplus(iso_logits[0, :, 0] - 3.0) / float(num_rings)
    expected_iso = (expected_amps[:, None, None] * radial_templates).sum(dim=0, keepdim=True)
    assert torch.allclose(psd_iso, expected_iso, atol=1e-6)

    # 5. Step-0 anti-shielding: R_uncert > 0.90 at zero logits with softplus_bias=-3.0 (invariant across R=1, 6, 12)
    for r_test in (1, 6, 12):
        rt, ah = build_compact_hann_psd_templates(n_fft, num_rings=r_test, device=device, dtype=torch.float32)
        z0 = torch.zeros((1, 3 + 5 * r_test), device=device, dtype=torch.float32)
        d0 = uncertainty_structure_function_from_logits(z0, (pupil_side, pupil_side), rt, ah, softplus_bias=-3.0)
        assert float(d0[0, c, c].item()) == 0.0
        r_unc0 = uncertainty_pupil_lag_otf(d0, 1250.0, ref_nm=1250.0)
        assert float(r_unc0[0, c, c].item()) == 1.0
        mid_lag = pupil_side // 2
        assert float(r_unc0[0, c, c + mid_lag].item()) > 0.90
        assert float(r_unc0[0, c + mid_lag, c].item()) > 0.90

    # 6. Strict Bochner PSF non-negativity (>= 0.0) and flux <= 1.0 + 1e-5 for extreme random logits across 900..2500 nm
    phase = (0.5 * torch.randn((2, 4, pupil_side, pupil_side), generator=gen, dtype=torch.float32)).to(device)
    full_logits = (3.0 * torch.randn((2, 3 + 5 * num_rings), generator=gen, dtype=torch.float32)).to(device)
    d_sigma2 = uncertainty_structure_function_from_logits(
        full_logits, (pupil_side, pupil_side), radial_templates, angular_harmonics, softplus_bias=-3.0
    )
    assert (d_sigma2 >= 0.0).all()
    assert torch.allclose(d_sigma2[:, c, c], torch.zeros(2, device=device), atol=0.0)
    for lam_nm in (900.0, 1250.0, 1650.0, 2500.0):
        r_coh = coherent_pupil_lag_otf(phase, pupil, lam_nm, ref_nm=1250.0, n_fft=n_fft, frame_chunk=2)
        r_unc = uncertainty_pupil_lag_otf(d_sigma2, lam_nm, ref_nm=1250.0)
        psf = separable_matrix_dtft(r_coh * r_unc, stamp, n_fft, gamma=1.0)
        assert torch.isfinite(psf).all() and (psf >= 0.0).all()
        fl = psf.sum(dim=(-2, -1))
        assert (fl > 0.0).all() and (fl <= 1.0 + 1e-5).all()

    # 7. Finite non-zero gradients across ALL 3 + 5*R logits under bfloat16 autocast (anisotropic target)
    logits_grad = (0.2 * torch.randn((2, 3 + 5 * num_rings), generator=gen, dtype=torch.float32)).to(device)
    logits_grad.requires_grad_(True)
    # Construct anisotropic astigmatic + tilted target so every Cholesky & angular harmonic mode has non-zero grad
    coords = torch.linspace(-1.0, 1.0, pupil_side, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    aniso_target_phase = (0.8 * xx * yy + 0.6 * (xx.square() - yy.square()) + 1.2 * xx - 0.7 * yy)[None, None]
    with torch.no_grad():
        target_psf = separable_matrix_dtft(
            coherent_pupil_lag_otf(aniso_target_phase, pupil, 1250.0, ref_nm=1250.0, n_fft=n_fft),
            stamp,
            n_fft,
            gamma=1.0,
        ).expand(2, -1, -1)

    amp_device = device.type if device.type in ("cpu", "cuda") else "cpu"
    with torch.amp.autocast(amp_device, dtype=torch.bfloat16, enabled=(device.type in ("cpu", "cuda"))):
        d_g = uncertainty_structure_function_from_logits(
            logits_grad, (pupil_side, pupil_side), radial_templates, angular_harmonics, softplus_bias=-3.0
        )
        r_coh_g = coherent_pupil_lag_otf(phase, pupil, 1250.0, ref_nm=1250.0, n_fft=n_fft, frame_chunk=2)
        r_unc_g = uncertainty_pupil_lag_otf(d_g, 1250.0, ref_nm=1250.0)
        psf_g = separable_matrix_dtft(r_coh_g * r_unc_g, stamp, n_fft, gamma=1.0)
        loss = (torch.sqrt(psf_g + 1e-12) - torch.sqrt(target_psf + 1e-12)).square().mean()
    loss.backward()
    assert logits_grad.grad is not None and torch.isfinite(logits_grad.grad).all()
    assert (logits_grad.grad.abs().max(dim=0).values > 0.0).all()

    # 8. Input validation errors
    with pytest.raises(ValueError):
        cholesky_tip_tilt_structure_function(torch.zeros((2, 2)), (pupil_side, pupil_side))
    with pytest.raises(ValueError):
        compact_hann_psd_from_logits(torch.zeros((2, 7)), radial_templates, angular_harmonics)
    with pytest.raises(ValueError):
        uncertainty_structure_function_from_logits(
            torch.zeros((2, 10)), (pupil_side, pupil_side), radial_templates, angular_harmonics
        )


def test_exposure_config_veran_otf_defaults_and_validation() -> None:
    """ExposureConfig defaults to pixel_softmax with strict veran_otf validation and models package exports."""
    import ultimate_project.models as models_pkg
    from ultimate_project.models import (
        MODEL_CHOICES,
        ExposureConfig,
        FieldPSFDecoder,
        PSFReconstructionTransformer,
        VeranFieldPSFDecoder,
    )

    cfg = ExposureConfig()
    assert cfg.psf_depth == 3
    assert cfg.psf_head == "pixel_softmax"
    assert cfg.coherent_fourier_max_cycles == 32
    assert cfg.zernike_max_order == 6
    assert cfg.uncert_polar_rings == 6
    assert MODEL_CHOICES == ("vit", "unet")
    assert hasattr(models_pkg, "VeranFieldPSFDecoder")
    assert hasattr(models_pkg, "FieldPSFDecoder")

    for bad_kwargs in (
        {"psf_head": "unknown"},
        {"psf_head": True},
        {"psf_head": 1},
        {"coherent_fourier_max_cycles": 0},
        {"coherent_fourier_max_cycles": -4},
        {"coherent_fourier_max_cycles": True},
        {"coherent_fourier_max_cycles": 4.5},
        {"zernike_max_order": 0},
        {"zernike_max_order": -2},
        {"zernike_max_order": True},
        {"zernike_max_order": 3.5},
        {"uncert_polar_rings": 0},
        {"uncert_polar_rings": -1},
        {"uncert_polar_rings": True},
        {"uncert_polar_rings": 2.5},
    ):
        with pytest.raises(ValueError):
            ExposureConfig(**bad_kwargs)  # type: ignore[arg-type]

    mini_default = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=6,
        command_tokens=3,
        dim=16,
        heads=2,
        encoder_pairs=1,
        phase_depth=1,
        frame_chunk=2,
        stamp=8,
        fft_size=64,
    )
    pupil = torch.ones((32, 32), dtype=torch.float32)
    m_default = PSFReconstructionTransformer(pupil, mini_default)
    assert isinstance(m_default.psf_decoder, FieldPSFDecoder)
    assert len(m_default.psf_decoder.blocks) == 3
    m_veran = PSFReconstructionTransformer(
        pupil,
        ExposureConfig(
            frame_size=28,
            patch_grid=4,
            modes=6,
            command_tokens=3,
            dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            frame_chunk=2,
            stamp=8,
            fft_size=64,
            psf_head="veran_otf",
        ),
    )
    assert isinstance(m_veran.psf_decoder, VeranFieldPSFDecoder)
    assert len(m_veran.psf_decoder.blocks) == 3


@pytest.mark.parametrize("device", _available_devices())
def test_psf_cross_attention_fused_sdpa_and_layerscale_depth3(device: torch.device) -> None:
    """PSFCrossAttention and PSFQueryBlock run 100% fused SDPA with LayerScale(1e-4) and no dispersion path."""
    from ultimate_project.models.psfr import ExposureConfig, PSFCrossAttention, PSFQueryBlock

    torch.manual_seed(17)
    dim, kv_dim, heads = 16, 24, 2
    attn = PSFCrossAttention(dim, heads, kv_dim=kv_dim).to(device)

    q_in = torch.randn((2, 17, dim), device=device, dtype=torch.float32, requires_grad=True)
    k_in = torch.randn((2, 10, kv_dim), device=device, dtype=torch.float32, requires_grad=True)
    v_in = torch.randn((2, 10, kv_dim), device=device, dtype=torch.float32, requires_grad=True)

    with pytest.raises(TypeError):
        attn(q_in, k_in, v_in, return_dispersion=True)  # type: ignore[call-arg]

    amp_device = device.type if device.type in ("cpu", "cuda") else "cpu"
    with torch.amp.autocast(amp_device, dtype=torch.bfloat16, enabled=(device.type in ("cpu", "cuda"))):
        out = attn(q_in, k_in, v_in)
    assert out.shape == (2, 17, dim) and torch.isfinite(out).all()
    out.float().square().sum().backward()
    for t in (q_in, k_in, v_in, attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight):
        assert t.grad is not None and torch.isfinite(t.grad).all()
        assert t.grad.abs().max().item() > 0.0

    cfg = ExposureConfig(
        frame_size=28, patch_grid=4, modes=6, command_tokens=3, dim=kv_dim, decoder_dim=dim, heads=heads,
        encoder_pairs=1, phase_depth=1, frame_chunk=2, stamp=8, fft_size=64,
    )
    assert cfg.psf_depth == 3
    blk = PSFQueryBlock(cfg).to(device)
    assert torch.allclose(blk.ls1.gamma.detach(), torch.full((dim,), 1e-4, device=device))
    assert torch.allclose(blk.ls2.gamma.detach(), torch.full((dim,), 1e-4, device=device))
    with pytest.raises(TypeError):
        blk(q_in.detach(), k_in.detach(), torch.zeros_like(k_in), return_dispersion=True)  # type: ignore[call-arg]
    out_blk = blk(q_in.detach(), k_in.detach(), torch.randn_like(k_in))
    assert out_blk.shape == (2, 17, dim) and torch.isfinite(out_blk).all()


def test_veran_decoder_subaru_256_qr_zernike_and_padded_fourier_basis() -> None:
    """256x256 Subaru-like annular+spider pupil builds 27 QR-orthonormal Zernikes (<1e-6 polynomial error) & 1.25D padded Fourier branch."""
    from ultimate_project.models import ExposureConfig, VeranFieldPSFDecoder

    side = 256
    coords = (torch.arange(side, dtype=torch.float64) + 0.5 - 0.5 * side) / (0.5 * side)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    rr = torch.hypot(yy, xx)
    # Subaru AO188+IRCS-like geometry: D = 7.92223 m, D_sec = 2.59767 m, 4 spiders at +/-51.75 deg
    r_inner = 2.59767 / SUBARU_DIAMETER_M
    pupil = (rr <= 1.0) & (rr >= r_inner)
    ang = math.radians(51.75)
    half_spider = (0.224 / SUBARU_DIAMETER_M)
    for sign in (-1.0, 1.0):
        # Asymmetric spider offset 1.278 m along x
        d_line = (yy * math.cos(sign * ang) - (xx - 2.0 * 1.278 / SUBARU_DIAMETER_M * sign * 0.25) * math.sin(sign * ang)).abs()
        pupil = pupil & (d_line >= half_spider)
    pupil_f32 = pupil.to(torch.float32)

    cfg = ExposureConfig(dim=24, decoder_dim=16, heads=2, encoder_pairs=1, phase_depth=1, psf_head="veran_otf")
    dec = VeranFieldPSFDecoder(cfg, pupil_f32)

    assert dec.query_grid == 8
    assert dec.num_spatial_tokens == 64
    assert dec.tokens_per_field == 65
    assert (dec.h_pad, dec.w_pad) == (320, 320)
    assert (dec.patch_h, dec.patch_w) == (10, 10)
    assert (dec.coarse_h, dec.coarse_w) == (80, 80)
    assert dec.zernike_max_order == 6
    assert dec.num_zernike_modes == 27
    assert dec._zernike_basis.shape == (27, 256, 256)

    mask = pupil_f32 > 0
    n_illum = int(mask.sum().item())
    q_mat = dec._zernike_basis[:, mask].double()  # [27, N_illum]

    # 1. Zero spatial mean over pupil > 0 (atol=1e-6)
    assert q_mat.mean(dim=1).abs().max().item() < 1e-6
    # 2. Exact unit orthonormal Gram matrix (Q^T Q) / N_illum == I_27 (atol=1e-5)
    gram = (q_mat @ q_mat.transpose(0, 1)) / float(n_illum)
    assert torch.allclose(gram, torch.eye(27, dtype=torch.float64), atol=1e-5)

    # 3. Exact polynomial span (< 1e-6 relative projection error on tilt, defocus, and coma without rim Gibbs ringing)
    poly_targets = {
        "tilt": 1.3 * xx - 0.7 * yy,
        "defocus": 2.0 * (xx.square() + yy.square()) - 1.0,
        "coma": (3.0 * (xx.square() + yy.square()) - 2.0) * xx,
    }
    for name, field_2d in poly_targets.items():
        v = field_2d[mask]
        v = v - v.mean()
        coeffs = (q_mat @ v) / float(n_illum)
        recon = coeffs @ q_mat
        rel_err = float((v - recon).norm().item() / v.norm().item())
        assert rel_err < 1e-6, f"QR-Zernike projection error too high on {name}: {rel_err}"

    # 4. Padded 1.25D closed-loop Fourier branch + Zernike crops cleanly to zero-piston illuminated [256, 256] phase
    torch.manual_seed(9)
    spatial_in = torch.randn((1, 2, 1, 64, 16), dtype=torch.float32)
    phase_out = dec.predict_coherent_phase(spatial_in)
    assert phase_out.shape == (1, 2, 1, 256, 256)
    assert phase_out.dtype == torch.float32 and torch.isfinite(phase_out).all()
    assert phase_out[:, :, :, ~mask].abs().max().item() == 0.0
    assert phase_out[:, :, :, mask].mean(dim=-1).abs().max().item() < 1e-6


@pytest.mark.parametrize("device", _available_devices())
def test_veran_decoder_no_conv_bochner_mtf_step0_defocus_and_muon_partition(device: torch.device) -> None:
    """VeranFieldPSFDecoder (psf_depth=3) is CNN-free, Bochner-positive, diffraction-bandlimited, unshielded at step 0, and cleanly Muon/AdamW partitioned."""
    from ultimate_project.models import ExposureConfig, PSFReconstructionTransformer, VeranFieldPSFDecoder
    from ultimate_project.training.optimizers import partition_exposure_parameters
    from ultimate_project.training.psfr_losses import psf_hellinger_flux_losses

    torch.manual_seed(31)
    pupil_side, fft_size, stamp = 32, 64, 16
    pupil = _circular_pupil(pupil_side, device=torch.device("cpu"), dtype=torch.float32)
    cfg = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=6,
        command_tokens=3,
        dim=24,
        decoder_dim=16,
        heads=2,
        encoder_pairs=1,
        phase_depth=1,
        psf_depth=3,
        frame_chunk=2,
        stamp=stamp,
        fft_size=fft_size,
        psf_head="veran_otf",
    )
    model = PSFReconstructionTransformer(pupil, cfg).to(device).train()
    dec = model.psf_decoder
    assert isinstance(dec, VeranFieldPSFDecoder)
    assert len(dec.blocks) == 3

    # 1. Zero Conv2d / ConvTranspose2d modules anywhere inside psf_decoder.
    conv_mods = [m for m in dec.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d))]
    assert conv_mods == []

    # 2. Disjoint and complete Muon + AdamW partitioning.
    muon_p, decay_p, no_decay_p = partition_exposure_parameters(model)
    muon_ids = {id(p) for p in muon_p}
    decay_ids = {id(p) for p in decay_p}
    no_decay_ids = {id(p) for p in no_decay_p}
    all_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert muon_ids.isdisjoint(decay_ids) and muon_ids.isdisjoint(no_decay_ids) and decay_ids.isdisjoint(no_decay_ids)
    assert (muon_ids | decay_ids | no_decay_ids) == all_ids
    for blk in dec.blocks:
        assert id(blk.cross.k_proj.weight) in muon_ids
        assert id(blk.cross.v_proj.weight) in muon_ids
    for p in (dec.zernike_head.weight, dec.patch_head.weight, dec.uncert_head.weight, dec.pupil_query_pos.proj.weight):
        assert id(p) in decay_ids
    for p in (
        dec.zernike_head.bias,
        dec.patch_head.bias,
        dec.uncert_head.bias,
        dec.uncert_mean_norm.weight,
        dec.uncert_std_norm.weight,
        dec.spatial_query_token,
        dec.summary_query_token,
        dec.pupil_query_pos.pos_gain,
    ):
        assert id(p) in no_decay_ids

    # 3. Step-0 anti-shielding (R_uncert > 0.90 at mid-pupil lags) and even-defocus gradient flow under bf16 autocast.
    frames = torch.rand((2, 4, 28, 28), device=device)
    commands = torch.randn((2, 4, cfg.modes), device=device)
    field_xy = torch.tensor([[[0.0, 0.0], [6.0, -4.0]]], device=device).expand(2, -1, -1)
    queries = torch.tensor(
        [[[0.0, 0.0, 1250.0], [6.0, -4.0, 2200.0]]],
        device=device,
    ).expand(2, -1, -1)

    # Construct centrosymmetric even defocus target PSF.
    coords = torch.linspace(-1.0, 1.0, pupil_side, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    defocus = (1.8 * (xx.square() + yy.square()))[None, None, :, :].expand(2, 4, -1, -1)
    with torch.no_grad():
        target_j = integrated_polychromatic_on_axis_psf(
            defocus, pupil.to(device), SpectralFilter.monochromatic(1250.0).to(device), cfg
        )
        target_k = integrated_polychromatic_on_axis_psf(
            defocus, pupil.to(device), SpectralFilter.monochromatic(2200.0).to(device), cfg
        )
        target_stamps = torch.stack((target_j, target_k), dim=1)

    amp_device = device.type if device.type in ("cpu", "cuda") else "cpu"
    with torch.amp.autocast(amp_device, dtype=torch.bfloat16, enabled=(device.type in ("cpu", "cuda"))):
        mem = model.encode(frames, commands)
        spatial_t, summary_t = dec.decode_field_latents(mem, field_xy)
        assert spatial_t.shape == (2, 4, 2, dec.num_spatial_tokens, cfg.effective_decoder_dim)
        assert summary_t.shape == (2, 4, 2, cfg.effective_decoder_dim)
        d_sigma2 = dec.predict_uncertainty_structure_function(summary_t, field_xy)
        r_uncert_step0 = uncertainty_pupil_lag_otf(d_sigma2, 1250.0, ref_nm=cfg.ref_nm)
        mid_lag = pupil_side // 2
        assert r_uncert_step0[:, :, pupil_side - 1, pupil_side - 1 + mid_lag].min().item() > 0.90

        pred_psf = dec(mem, queries)
        shape_l, flux_l = psf_hellinger_flux_losses(pred_psf, target_stamps)
        loss = shape_l + flux_l

    loss.backward()
    for head_name, head in (("zernike_head", dec.zernike_head), ("patch_head", dec.patch_head), ("uncert_head", dec.uncert_head)):
        assert head.weight.grad is not None and head.weight.grad.isfinite().all(), f"Bad grad on {head_name}"
        assert head.weight.grad.abs().max().item() > 0.0, f"Zero grad on {head_name}"
    for b_idx, blk in enumerate(dec.blocks):
        assert blk.cross.q_proj.weight.grad is not None and blk.cross.q_proj.weight.grad.abs().max().item() > 0.0, (
            f"Zero grad on block {b_idx}"
        )
    for name, p in dec.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), f"Missing/nonfinite grad on psf_decoder.{name}"

    # 4. Bochner non-negativity, flux in (0, 1 + 1e-5] (with pixel_integration False & True), and MTF == 0 past u = D / lambda_m.
    model.eval()
    with torch.no_grad():
        mem_eval = model.encode(frames[:1], commands[:1])
        for sf in (
            canonical_j_filter(5),
            canonical_h_filter(5),
            canonical_ks_filter(5),
            canonical_h_filter(5, pixel_scale_mas=52.77, pixel_integration=True),
        ):
            psf_bb = model.query_filter_psf(mem_eval, field_xy[:1], sf)
            assert torch.isfinite(psf_bb).all()
            assert (psf_bb >= 0.0).all()
            fl = psf_bb.sum(dim=(-2, -1))
            assert (fl > 0.0).all() and (fl <= 1.0 + 1e-5).all()

    # Exact diffraction cutoff check on uncropped stamp == fft_size (64x64 circular pupil -> 128x128 stamp)
    if device.type == "cpu":
        p64 = _circular_pupil(64, device=device, dtype=torch.float32)
        cfg_mtf = ExposureConfig(
            frame_size=28, patch_grid=4, modes=6, command_tokens=3, dim=16, heads=2,
            encoder_pairs=1, phase_depth=1, psf_depth=1, frame_chunk=2, stamp=128, fft_size=128,
            psf_head="veran_otf",
        )
        m_mtf = PSFReconstructionTransformer(p64, cfg_mtf).to(device).eval()
        with torch.no_grad():
            mem_m = m_mtf.encode(frames[:1], commands[:1])
            for lam_nm in (900.0, 1250.0, 1650.0, 2500.0):
                q_m = torch.tensor([[[4.0, -3.0, lam_nm]]], device=device)
                psf_m = m_mtf.psf_decoder(mem_m, q_m)
                assert torch.isfinite(psf_m).all() and (psf_m >= 0.0).all()
                fl_m = float(psf_m.sum().item())
                assert 0.0 < fl_m <= 1.0 + 1e-5
                res = compute_stamp_wing_and_mtf_metrics(
                    psf_m[0, 0],
                    psf_m[0, 0],
                    pixel_scale_mas=analytical_pixel_scale_mas(lam_nm, pupil_diameter_px=64, fft_size=128),
                    pupil_diameter_px=64,
                    fft_size=128,
                    patch_grid=16,
                )
                assert res["mtf_beyond_cutoff_pred"] < 1e-6
                assert np.allclose(res["mtf_pred_radial"][~res["geometry"].mtf_passband_mask], 0.0, atol=1e-6)

        # Miniature 8x8 and rectangular 16x24 pupils work cleanly without shape/rank errors
        for p_shape in ((8, 8), (16, 24)):
            p_small = torch.ones(p_shape, dtype=torch.float32)
            cfg_s = ExposureConfig(
                frame_size=28, patch_grid=4, modes=6, command_tokens=3, dim=16, heads=2,
                encoder_pairs=1, phase_depth=1, psf_depth=1, frame_chunk=2, stamp=8, fft_size=48,
                psf_head="veran_otf",
            )
            dec_s = VeranFieldPSFDecoder(cfg_s, p_small)
            ph_s = dec_s.predict_coherent_phase(torch.randn((1, 2, 1, dec_s.num_spatial_tokens, 16)))
            assert ph_s.shape == (1, 2, 1, *p_shape) and torch.isfinite(ph_s).all()


@pytest.mark.parametrize("device", _available_devices())
def test_veran_decoder_paired_coordinate_deduplication_parity_and_call_count(
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Paired [B, 2*Q_f, 3] J/K queries run cross-attention strictly for Q_f unique coordinates and match single-row calls."""
    from ultimate_project.models import ExposureConfig, PSFReconstructionTransformer, VeranFieldPSFDecoder

    torch.manual_seed(55)
    pupil = _circular_pupil(32, device=torch.device("cpu"), dtype=torch.float32)
    cfg = ExposureConfig(
        frame_size=28, patch_grid=4, modes=6, command_tokens=3, dim=16, heads=2,
        encoder_pairs=1, phase_depth=1, psf_depth=1, frame_chunk=2, stamp=8, fft_size=64,
        psf_head="veran_otf",
    )
    model = PSFReconstructionTransformer(pupil, cfg).to(device).eval()
    frames = torch.rand((2, 4, 28, 28), device=device)
    commands = torch.randn((2, 4, cfg.modes), device=device)

    coords = torch.tensor(
        [[0.0, 0.0], [3.5, -2.0], [-6.0, 4.5], [9.0, 8.0], [-10.0, -9.5]],
        device=device,
    )
    q_f = coords.shape[0]
    paired_j = torch.cat((coords, torch.full((q_f, 1), 1250.0, device=device)), dim=-1)
    paired_k = torch.cat((coords, torch.full((q_f, 1), 2200.0, device=device)), dim=-1)
    # Interleaved paired ordering [J0, K0, J1, K1, ...] with distinct coordinates for batch item 1.
    q_b0 = torch.stack((paired_j, paired_k), dim=1).reshape(2 * q_f, 3)
    q_b1 = q_b0.clone()
    q_b1[:, :2] = q_b1[:, :2] * 0.5 + 1.0
    paired_queries = torch.stack((q_b0, q_b1), dim=0)  # [2, 10, 3], 5 unique coords per exposure

    with torch.no_grad():
        memory = model.encode(frames, commands)

        seen_q_counts: list[int] = []
        orig_decode = VeranFieldPSFDecoder.decode_field_latents

        def _spy_decode(self, mem, field_xy, **kwargs):
            seen_q_counts.append(int(field_xy.shape[1]))
            return orig_decode(self, mem, field_xy, **kwargs)

        monkeypatch.setattr(VeranFieldPSFDecoder, "decode_field_latents", _spy_decode)
        psf_paired = model.psf_decoder(memory, paired_queries)
        monkeypatch.setattr(VeranFieldPSFDecoder, "decode_field_latents", orig_decode)

        # Cross-attention ran strictly for Q_f = 5 unique sky coordinates, NOT 2*Q_f = 10!
        assert sum(seen_q_counts) == q_f

        # Exact parity with independent single-row [B, 1, 3] evaluations
        single_rows = [
            model.psf_decoder(memory, paired_queries[:, q : q + 1, :]) for q in range(2 * q_f)
        ]
        psf_single = torch.cat(single_rows, dim=1)
        torch.testing.assert_close(psf_paired, psf_single, rtol=1e-5, atol=1e-6)

        # Also verify heterogeneous wavelengths across batch items B=2 match single-row calls
        het_queries = paired_queries.clone()
        het_queries[1, 0, 2] = 1650.0
        het_queries[1, 3, 2] = 1950.0
        psf_het = model.psf_decoder(memory, het_queries)
        psf_het_single = torch.cat(
            [model.psf_decoder(memory, het_queries[:, q : q + 1, :]) for q in range(2 * q_f)],
            dim=1,
        )
        torch.testing.assert_close(psf_het, psf_het_single, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _available_devices())
@pytest.mark.parametrize("psf_head", ["veran_otf", "pixel_softmax"])
def test_query_filter_psf_and_polychromatic_on_axis_consistency(
    device: torch.device,
    psf_head: str,
) -> None:
    """Both veran_otf and pixel_softmax answer SpectralFilter queries with linearity, permutation symmetry, and consistency."""
    from ultimate_project.models import ExposureConfig, ExposureMemory, PSFReconstructionTransformer

    torch.manual_seed(61)
    pupil = _circular_pupil(32, device=torch.device("cpu"), dtype=torch.float32)
    cfg = ExposureConfig(
        frame_size=28, patch_grid=4, modes=6, command_tokens=3, dim=16, heads=2,
        encoder_pairs=1, phase_depth=1, psf_depth=1, frame_chunk=2, stamp=8, fft_size=64,
        psf_head=psf_head,
    )
    model = PSFReconstructionTransformer(pupil, cfg).to(device).eval()
    frames = torch.rand((2, 4, 28, 28), device=device)
    commands = torch.randn((2, 4, cfg.modes), device=device)
    field_xy = torch.tensor([[[0.0, 0.0], [5.0, -3.5]]], device=device).expand(2, -1, -1)

    with torch.no_grad():
        mem = model.encode(frames, commands)

        # 1. Monochromatic SpectralFilter matches drop-in [B, Q, 3] call within atol=1e-6.
        q_mono = torch.cat((field_xy, torch.full((2, 2, 1), 1250.0, device=device)), dim=-1)
        psf_dropin = model.psf_decoder(mem, q_mono)
        psf_filter_mono = model.query_filter_psf(mem, field_xy, SpectralFilter.monochromatic(1250.0))
        torch.testing.assert_close(psf_filter_mono, psf_dropin, rtol=1e-5, atol=1e-6)

        # 2. Broadband shared [N] and per-star [B, Q, N] spectral linearity at fixed pixel_scale_mas=20.6.
        wl = torch.tensor([1400.0, 1520.0, 1650.0, 1770.0], dtype=torch.float32)
        tr_shared = torch.tensor([0.0, 0.4, 1.0, 0.6], dtype=torch.float32)
        sf_shared = SpectralFilter.from_throughput(wl, tr_shared, pixel_scale_mas=20.6)
        psf_bb_shared = model.query_filter_psf(mem, field_xy, sf_shared)
        mono_slices = [
            model.query_filter_psf(mem, field_xy, SpectralFilter.monochromatic(lam, pixel_scale_mas=20.6))
            for lam in sf_shared.wavelengths_nm.tolist()
        ]
        mono_stack = torch.stack(mono_slices, dim=2)  # [B, Q, M, S, S]
        w_dev = sf_shared.weights.to(device)
        expected_shared = (w_dev[None, None, :, None, None] * mono_stack).sum(dim=2)
        torch.testing.assert_close(psf_bb_shared, expected_shared, rtol=1e-5, atol=1e-6)

        tr_pq = torch.tensor(
            [
                [[0.0, 0.9, 0.5, 0.1], [0.0, 0.1, 0.6, 1.0]],
                [[0.0, 0.3, 1.0, 0.3], [0.0, 0.8, 0.8, 0.2]],
            ],
            dtype=torch.float32,
        )
        sf_pq = SpectralFilter.from_throughput(wl, tr_pq, pixel_scale_mas=20.6)
        psf_bb_pq = model.query_filter_psf(mem, field_xy, sf_pq)
        expected_pq = (sf_pq.weights.to(device)[..., None, None] * mono_stack).sum(dim=2)
        torch.testing.assert_close(psf_bb_pq, expected_pq, rtol=1e-5, atol=1e-6)

        # 3. Frame-order permutation invariance on polychromatic query_filter_psf.
        perm = torch.tensor([2, 0, 3, 1], device=device)
        mem_perm = ExposureMemory(
            subapertures=mem.subapertures[:, perm],
            commands=mem.commands[:, perm],
            patch_ids=mem.patch_ids[:, perm],
            context=mem.context,
        )
        hf = canonical_h_filter(num_wavelengths=3)
        psf_h_ref = model.query_filter_psf(mem, field_xy, hf)
        psf_h_perm = model.query_filter_psf(mem_perm, field_xy, hf)
        torch.testing.assert_close(psf_h_ref, psf_h_perm, rtol=1e-5, atol=1e-6)

    # 4. Polychromatic on_axis_consistency with [B, Q, 2] and [B, Q, 3] queries (detach True/False).
    model.train()
    mem_tr = model.encode(frames[:1], commands[:1])
    hf3 = canonical_h_filter(num_wavelengths=3)
    outputs = {
        "psf": model.query_filter_psf(mem_tr, field_xy[:1], hf3),
        "phase_j_rad": model.decode_phase(mem_tr),
    }
    # [B, Q, 2] queries rejected when spectral_filter is None
    with pytest.raises(ValueError, match="monochromatic queries"):
        model.on_axis_consistency(outputs, field_xy[:1], spectral_filter=None)

    # [B, Q, 2] and [B, Q, 3] queries produce identical polychromatic consistency loss
    q3_on = torch.cat((field_xy[:1], torch.full((1, 2, 1), 1250.0, device=device)), dim=-1)
    loss_det = model.on_axis_consistency(outputs, field_xy[:1], detach_propagated=True, spectral_filter=hf3)
    loss_det_q3 = model.on_axis_consistency(outputs, q3_on, detach_propagated=True, spectral_filter=hf3)
    assert torch.isfinite(loss_det) and loss_det.item() >= 0.0
    torch.testing.assert_close(loss_det, loss_det_q3, atol=1e-7, rtol=0.0)
    loss_det.backward(retain_graph=True)
    assert model.phase_decoder.phase_head.weight.grad is None

    model.zero_grad(set_to_none=True)
    loss_two = model.on_axis_consistency(outputs, field_xy[:1], detach_propagated=False, spectral_filter=hf3)
    torch.testing.assert_close(loss_two, loss_det, atol=1e-7, rtol=0.0)
    loss_two.backward()
    assert model.phase_decoder.phase_head.weight.grad is not None
    assert model.phase_decoder.phase_head.weight.grad.abs().max().item() > 0.0


@pytest.mark.parametrize("device", _available_devices())
@pytest.mark.parametrize("psf_head", ["veran_otf", "pixel_softmax"])
def test_both_psf_heads_permutation_dark_subap_and_command_ablation_invariants(
    device: torch.device,
    psf_head: str,
) -> None:
    """Both veran_otf and pixel_softmax satisfy permutation symmetry, dark-subap invariance, and psf_use_commands=False completeness."""
    from ultimate_project.models import ExposureConfig, ExposureMemory, PSFReconstructionTransformer
    from ultimate_project.training.optimizers import partition_exposure_parameters
    from ultimate_project.training.psfr_losses import supervised_losses

    torch.manual_seed(77)
    pupil = torch.ones((32, 32), dtype=torch.float32)
    pupil[:8, :8] = 0.0  # completely dark top-left subaperture

    cfg_asym = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=6,
        command_tokens=3,
        dim=24,
        decoder_dim=16,
        heads=2,
        encoder_pairs=1,
        phase_depth=1,
        psf_depth=1,
        frame_chunk=2,
        stamp=8,
        fft_size=64,
        psf_head=psf_head,
    )
    model = PSFReconstructionTransformer(pupil, cfg_asym).to(device).eval()

    frames = torch.rand((2, 4, 28, 28), device=device)
    commands = torch.randn((2, 4, cfg_asym.modes), device=device)
    queries = torch.tensor(
        [[[0.0, 0.0, 1250.0], [7.5, -5.0, 2200.0]]],
        device=device,
    ).expand(2, -1, -1)

    # 1. Dark-subaperture bitwise invariance
    perturbed_frames = frames.clone()
    perturbed_frames[:, :, :7, :7] += 500.0
    with torch.no_grad():
        out_ref = model(frames, commands, queries)
        out_pert = model(perturbed_frames, commands, queries)
    torch.testing.assert_close(out_ref["psf"], out_pert["psf"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_ref["phase_j_rad"], out_pert["phase_j_rad"], rtol=0.0, atol=0.0)

    # 2. Frame-order permutation symmetry on [B, Q, 3]
    with torch.no_grad():
        mem = model.encode(frames, commands)
        perm = torch.tensor([3, 1, 0, 2], device=device)
        mem_perm = ExposureMemory(
            mem.subapertures[:, perm],
            mem.commands[:, perm],
            mem.patch_ids[:, perm],
            mem.context,
        )
        psf_a = model.psf_decoder(mem, queries)
        psf_b = model.psf_decoder(mem_perm, queries)
    torch.testing.assert_close(psf_a, psf_b, rtol=1e-5, atol=1e-6)

    # 3. Active DM command conditioning + command_key_ids gradient flow
    model.train()
    mem_tr = model.encode(frames, commands)
    mem_cmd_pert = ExposureMemory(
        mem_tr.subapertures,
        mem_tr.commands + 2.5,
        mem_tr.patch_ids,
        mem_tr.context,
    )
    psf_cmd_a = model.psf_decoder(mem_tr, queries)
    with torch.no_grad():
        psf_cmd_b = model.psf_decoder(mem_cmd_pert, queries)
    assert (psf_cmd_a.detach() - psf_cmd_b).abs().max().item() > 0.0
    w_loss = torch.linspace(0.5, 1.5, 64, device=device).view(1, 1, 8, 8)
    (psf_cmd_a * w_loss).sum().backward()
    assert model.psf_decoder.command_key_ids is not None
    assert model.psf_decoder.command_key_ids.grad is not None
    assert model.psf_decoder.command_key_ids.grad.isfinite().all()
    assert model.psf_decoder.command_key_ids.grad.abs().max().item() > 0.0

    # 4. Asymmetric decoder_dim Muon + AdamW partitioning
    muon_p, decay_p, no_decay_p = partition_exposure_parameters(model)
    muon_ids, decay_ids, no_decay_ids = ({id(p) for p in grp} for grp in (muon_p, decay_p, no_decay_p))
    assert muon_ids.isdisjoint(decay_ids) and muon_ids.isdisjoint(no_decay_ids) and decay_ids.isdisjoint(no_decay_ids)
    assert (muon_ids | decay_ids | no_decay_ids) == {id(p) for p in model.parameters() if p.requires_grad}

    # 5. psf_use_commands=False omits command_key_ids with zero unused parameters
    cfg_no_cmd = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=6,
        command_tokens=3,
        dim=24,
        decoder_dim=16,
        heads=2,
        encoder_pairs=1,
        phase_depth=1,
        psf_depth=1,
        frame_chunk=2,
        stamp=8,
        fft_size=64,
        psf_head=psf_head,
        psf_use_commands=False,
    )
    model_nc = PSFReconstructionTransformer(pupil, cfg_no_cmd).to(device).train()
    assert model_nc.psf_decoder.command_key_ids is None
    assert "psf_decoder.command_key_ids" not in model_nc.state_dict()
    with torch.no_grad():
        mem_nc = model_nc.encode(frames, commands)
        psf_nc_a = model_nc.psf_decoder(mem_nc, queries)
        psf_nc_b = model_nc.psf_decoder(
            ExposureMemory(mem_nc.subapertures, mem_nc.commands + 10.0, mem_nc.patch_ids, mem_nc.context),
            queries,
        )
        torch.testing.assert_close(psf_nc_a, psf_nc_b, rtol=0.0, atol=0.0)

    target_phase = torch.randn((2, 4, 32, 32), device=device) * model_nc.pupil
    target_stamp = torch.full((2, 2, 8, 8), 0.75 / 64.0, device=device)
    out_nc = model_nc(frames, commands, queries)
    sum(supervised_losses(out_nc, target_phase, target_stamp, model_nc.pupil)).backward()
    for name, p in model_nc.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), f"Unused/nonfinite grad on {name} ({psf_head})"
