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
    build_dtft_matrices,
    build_polar_psd_templates,
    canonical_h_filter,
    canonical_j_filter,
    canonical_ks_filter,
    coherent_pupil_lag_otf,
    integrated_on_axis_psf,
    integrated_polychromatic_on_axis_psf,
    polar_psd_from_logits,
    psd_to_structure_function,
    separable_matrix_dtft,
    uncertainty_pupil_lag_otf,
)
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
def test_polar_psd_bochner_nonnegativity_and_diffraction_mtf_cutoff(device: torch.device) -> None:
    """Polar-PSD templates are DFT-even, yield Bochner PSF >= 0, and enforce MTF == 0 past u = D / lambda."""
    pupil_side, fft_size, stamp = 64, 128, 32
    pupil = _circular_pupil(pupil_side, device=device, dtype=torch.float32)

    templates, baseline = build_polar_psd_templates(fft_size, num_rings=6, device=device, dtype=torch.float32)
    assert templates.shape == (30, fft_size, fft_size)
    assert baseline.shape == (fft_size, fft_size)
    assert float(baseline[0, 0].item()) == 0.0
    assert torch.allclose(templates[:, 0, 0], torch.zeros(30, device=device), atol=0.0)
    assert math.isclose(float(baseline.mean().item()), 1.0, rel_tol=1e-5, abs_tol=1e-5)

    # Exact DFT reflection symmetry -> ifft2(Phi).imag == 0
    idx = (-torch.arange(fft_size, device=device)) % fft_size
    assert torch.allclose(templates, templates[:, idx[:, None], idx[None, :]], atol=1e-7)
    assert torch.allclose(baseline, baseline[idx[:, None], idx[None, :]], atol=1e-7)

    # Step-0 anti-shielding check (logits == 0, softplus_bias == -3.0) -> R_uncert > 0.90 at mid-pupil lags
    zero_logits = torch.zeros((1, 30), device=device, dtype=torch.float32)
    psd_zero = polar_psd_from_logits(zero_logits, templates, baseline, softplus_bias=-3.0)
    assert torch.fft.ifft2(psd_zero).imag.abs().max().item() < 1e-6
    d_zero = psd_to_structure_function(psd_zero, (pupil_side, pupil_side))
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
    logits = (3.0 * torch.randn((2, 30), generator=gen, dtype=torch.float32)).to(device)
    psd = polar_psd_from_logits(logits, templates, baseline, softplus_bias=-3.0)
    assert (psd >= 0.0).all()
    assert torch.fft.ifft2(psd).imag.abs().max().item() < 1e-5
    d_sigma2 = psd_to_structure_function(psd, (pupil_side, pupil_side))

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
def test_autograd_backward_gradients_phase_and_polar_psd_logits(device: torch.device) -> None:
    """Both phase_j and Polar-PSD logits receive finite non-zero gradients through OTF + DTFT."""
    pupil_side, fft_size, stamp = 32, 64, 16
    pupil = _circular_pupil(pupil_side, device=device, dtype=torch.float32)
    templates, baseline = build_polar_psd_templates(fft_size, num_rings=6, device=device, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(2026)
    phase_j = (0.3 * torch.randn((2, 4, pupil_side, pupil_side), generator=gen, dtype=torch.float32)).to(device)
    phase_j.requires_grad_(True)
    logits = (0.1 * torch.randn((2, 30), generator=gen, dtype=torch.float32)).to(device)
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
        psd = polar_psd_from_logits(logits, templates, baseline, softplus_bias=-3.0)
        d_sigma2 = psd_to_structure_function(psd, (pupil_side, pupil_side), validate=False)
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
