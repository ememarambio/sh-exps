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
    IRCS_20MAS_PIXEL_SCALE_MAS,
    IRCS_52MAS_PIXEL_SCALE_MAS,
    SUBARU_DIAMETER_M,
    PolychromaticMeanOTFAccumulator,
    SpectralFilter,
    all_anisotropic_hann_psd_from_logits,
    all_anisotropic_uncertainty_logit_dim,
    all_anisotropic_uncertainty_structure_function_from_logits,
    analytical_pixel_scale_mas,
    batched_separable_matrix_dtft,
    build_batched_dtft_matrices,
    build_compact_hann_psd_templates,
    build_dtft_matrices,
    build_dyadic_octave_hann_psd_templates,
    canonical_h_filter,
    canonical_j_filter,
    canonical_ks_filter,
    chebyshev_psf_quadrature,
    cholesky_tip_tilt_structure_function,
    coherent_pupil_lag_otf,
    compact_hann_psd_from_logits,
    de_tilted_chebyshev_coherent_otf,
    fit_exposure_mean_tilt,
    integrated_on_axis_psf,
    integrated_polychromatic_on_axis_psf,
    interpolate_chebyshev_otf_slice,
    ircs_h_filter,
    ircs_j_filter,
    ircs_kp_filter,
    maunakea_ciddor_refractivity,
    psd_to_structure_function,
    separable_matrix_dtft,
    synthesize_polychromatic_psf_from_otf_nodes,
    uncertainty_logit_dim,
    uncertainty_pupil_lag_otf,
    uncertainty_structure_function_from_logits,
)
import ultimate_project.optics.polychromatic as poly_mod
from ultimate_project.optics.polychromatic import _ieee_fp32_matmul, _ieee_fp32_matmul_context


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
    # Reject 3D [B, Q, N] per-coordinate throughput strictly (1D filter-only contract)
    bad_per_star = torch.tensor([[[1.0, 0.5], [0.2, 0.8]]])
    with pytest.raises(ValueError, match="1D"):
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

    # 3D [B, Q, N] throughput rejected strictly; 1D requires_grad preserved both verbatim and resampled
    per_star_tr = torch.ones((2, 3, 8), dtype=torch.float64)
    with pytest.raises(ValueError, match="1D"):
        SpectralFilter.from_throughput(wl, per_star_tr)

    tr_grad_v = tr.clone().requires_grad_(True)
    sf_grad_v = SpectralFilter.from_throughput(wl, tr_grad_v)
    (sf_grad_v.weights * sf_grad_v.wavelengths_nm).sum().backward()
    assert tr_grad_v.grad is not None and torch.isfinite(tr_grad_v.grad).all()
    assert tr_grad_v.grad[2:6].abs().max().item() > 0.0

    tr_grad_r = dense_tr.clone().requires_grad_(True)
    sf_grad_r = SpectralFilter.from_throughput(dense_wl, tr_grad_r, max_wavelengths=7, reference_spectrum="photon_flat_flam")
    (sf_grad_r.weights * sf_grad_r.wavelengths_nm).sum().backward()
    assert tr_grad_r.grad is not None and torch.isfinite(tr_grad_r.grad).all()
    assert tr_grad_r.grad.abs().max().item() > 0.0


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

    # 3D [B, Q, N] throughput is strictly rejected under the 1D filter-only contract
    tr_pq = torch.ones((2, 3, len(wl)), dtype=torch.float32)
    with pytest.raises(ValueError, match="1D"):
        SpectralFilter.from_throughput(wl, tr_pq, pixel_scale_mas=fixed_scale_mas)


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
        sf = SpectralFilter.monochromatic(lam_nm, pixel_scale_mas=fixed_scale_mas, pixel_integration=False)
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
    n_logits = uncertainty_logit_dim(6)
    assert n_logits == 29
    zero_logits = torch.zeros((1, n_logits), device=device, dtype=torch.float32)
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

    # Legacy 33-logit input at R=6 is strictly rejected now that Transition Bridge B is removed
    with pytest.raises(ValueError, match="canonical shape"):
        uncertainty_structure_function_from_logits(
            torch.zeros((1, 33), device=device, dtype=torch.float32),
            (pupil_side, pupil_side),
            radial_templates,
            angular_harmonics,
        )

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
    logits = (3.0 * torch.randn((2, n_logits), generator=gen, dtype=torch.float32)).to(device)
    d_sigma2 = uncertainty_structure_function_from_logits(
        logits, (pupil_side, pupil_side), radial_templates, angular_harmonics, softplus_bias=-3.0
    )
    assert bool((d_sigma2 >= 0.0).all().item())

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
            pupil=pupil,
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

    # Verify _ieee_fp32_matmul_context disables TF32 and restores precision even if an exception occurs
    orig_prec = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        with pytest.raises(RuntimeError, match="sentinel"):
            with _ieee_fp32_matmul_context():
                assert torch.get_float32_matmul_precision() == "highest"
                assert torch.backends.cuda.matmul.allow_tf32 is False
                raise RuntimeError("sentinel")
        assert torch.get_float32_matmul_precision() == "high"
        assert torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.set_float32_matmul_precision(orig_prec)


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
    logits = (0.1 * torch.randn((2, uncertainty_logit_dim(6)), generator=gen, dtype=torch.float32)).to(device)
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
    # 1. Strict boolean validation for pixel_integration (None auto-defaults on SpectralFilter, rejected on DTFT)
    for bad_flag in (0, 1, 1.0, "true", torch.tensor(True)):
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
    for bad_flag in (0, 1, 1.0, "true", None, torch.tensor(True)):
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

    with pytest.raises(ValueError, match="1D"):
        SpectralFilter.from_throughput(wl, torch.ones((2, 2, len(wl))), pixel_scale_mas=20.6, pixel_integration=True)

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

    for pupil_side, n_fft, stamp, shift_px in ((64, 128, 32, 6.0), (256, 512, 128, 24.0)):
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

        brg_filter = SpectralFilter.top_hat(2155.0, 2177.0, num_wavelengths=15).to(device=device)
        h_filter = canonical_h_filter(num_wavelengths=11).to(device=device)
        wide_filter = SpectralFilter.top_hat(900.0, 2500.0, num_wavelengths=31).to(device=device)
        cfg = _OpticalCfg(fft_size=n_fft, stamp=stamp, ref_nm=1250.0, frame_chunk=2)

        for sf in (brg_filter, h_filter, wide_filter):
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

    # 4. compact_hann_psd_from_logits canonical 26-logit contract (5*(R-1)+1) and exact zero-angular identity
    gen = torch.Generator(device="cpu").manual_seed(404)
    canon_ring_dim = uncertainty_logit_dim(num_rings) - 3
    ring_logits_flat = (1.5 * torch.randn((2, canon_ring_dim), generator=gen, dtype=torch.float32)).to(device)
    psd_flat = compact_hann_psd_from_logits(ring_logits_flat, radial_templates, angular_harmonics, softplus_bias=-3.0)
    assert (psd_flat >= 0.0).all()
    assert torch.fft.ifft2(psd_flat).imag.abs().max().item() < 1e-5

    # Legacy 5*R (30) ring logits and [..., R, 5] are strictly rejected for R >= 2
    with pytest.raises(ValueError, match="canonical shape"):
        compact_hann_psd_from_logits(
            torch.zeros((2, 5 * num_rings), device=device, dtype=torch.float32),
            radial_templates,
            angular_harmonics,
        )
    with pytest.raises(ValueError, match="canonical shape"):
        compact_hann_psd_from_logits(
            torch.zeros((2, num_rings, 5), device=device, dtype=torch.float32),
            radial_templates,
            angular_harmonics,
        )

    iso_logits = torch.zeros((1, canon_ring_dim), device=device, dtype=torch.float32)
    amps_in = torch.linspace(-1.0, 2.0, num_rings, device=device)
    for r in range(num_rings - 1):
        iso_logits[0, 5 * r] = amps_in[r]
    iso_logits[0, -1] = amps_in[-1]
    psd_iso = compact_hann_psd_from_logits(iso_logits, radial_templates, angular_harmonics, softplus_bias=-3.0)
    expected_amps = torch.nn.functional.softplus(amps_in - 3.0) / float(num_rings)
    expected_iso = (expected_amps[:, None, None] * radial_templates).sum(dim=0, keepdim=True)
    assert torch.allclose(psd_iso, expected_iso, atol=1e-6)

    # 5. Step-0 anti-shielding: R_uncert > 0.90 at zero logits with softplus_bias=-3.0 (invariant across R=1, 6, 12)
    for r_test in (1, 6, 12):
        rt, ah = build_compact_hann_psd_templates(n_fft, num_rings=r_test, device=device, dtype=torch.float32)
        z0 = torch.zeros((1, uncertainty_logit_dim(r_test)), device=device, dtype=torch.float32)
        d0 = uncertainty_structure_function_from_logits(z0, (pupil_side, pupil_side), rt, ah, softplus_bias=-3.0)
        assert float(d0[0, c, c].item()) == 0.0
        r_unc0 = uncertainty_pupil_lag_otf(d0, 1250.0, ref_nm=1250.0)
        assert float(r_unc0[0, c, c].item()) == 1.0
        mid_lag = pupil_side // 2
        assert float(r_unc0[0, c, c + mid_lag].item()) > 0.90
        assert float(r_unc0[0, c + mid_lag, c].item()) > 0.90

    # 6. Strict Bochner PSF non-negativity (>= 0.0) and flux <= 1.0 + 1e-5 for extreme random logits across 900..2500 nm
    phase = (0.5 * torch.randn((2, 4, pupil_side, pupil_side), generator=gen, dtype=torch.float32)).to(device)
    full_logits = (3.0 * torch.randn((2, uncertainty_logit_dim(num_rings)), generator=gen, dtype=torch.float32)).to(device)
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

    # 7. Finite non-zero gradients across ALL canonical 29 logits under bfloat16 autocast (anisotropic target)
    logits_grad = (0.2 * torch.randn((2, uncertainty_logit_dim(num_rings)), generator=gen, dtype=torch.float32)).to(device)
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
                    pupil=p64,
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
    """veran_otf answers SpectralFilter queries with linearity/symmetry/consistency; pixel_softmax rejects them with ValueError."""
    from ultimate_project.models import ExposureConfig, ExposureMemory, FieldPSFDecoder, PSFReconstructionTransformer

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

    if psf_head == "pixel_softmax":
        assert isinstance(model.psf_decoder, FieldPSFDecoder)
        assert not hasattr(model.psf_decoder, "query_filter_psf")
        assert not hasattr(model.psf_decoder, "accumulate_long_exposure_psf_cube")
        with torch.no_grad():
            mem = model.encode(frames, commands)
            sf_j = SpectralFilter.monochromatic(1250.0)
            with pytest.raises(ValueError, match="veran_otf"):
                model.query_filter_psf(mem, field_xy, sf_j)
            with pytest.raises(ValueError, match="veran_otf"):
                model.accumulate_long_exposure_psf_cube([mem], field_xy, sf_j)
            # 3D monochromatic point-query contract still works and is frame-order invariant
            q_mono = torch.cat((field_xy, torch.full((2, 2, 1), 1250.0, device=device)), dim=-1)
            psf_ref = model.psf_decoder(mem, q_mono)
            perm = torch.tensor([2, 0, 3, 1], device=device)
            mem_perm = ExposureMemory(
                subapertures=mem.subapertures[:, perm],
                commands=mem.commands[:, perm],
                patch_ids=mem.patch_ids[:, perm],
                context=mem.context,
            )
            torch.testing.assert_close(model.psf_decoder(mem_perm, q_mono), psf_ref, rtol=1e-5, atol=1e-6)
        return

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

        tr_pq = torch.ones((2, 2, len(wl)), dtype=torch.float32)
        with pytest.raises(ValueError, match="1D"):
            SpectralFilter.from_throughput(wl, tr_pq, pixel_scale_mas=20.6)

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


def test_group6_1d_filter_od5_trim_pixel_integration_auto_ref_spectrum_and_dar() -> None:
    """Task 6.1: 1D-only SpectralFilter, OD-5 tail trim w/ notch preservation, pixel_integration auto-default, reference_spectrum, and Maunakea Ciddor DAR."""
    # 1. OD-5 blocking-tail trimming preserves interior absorption notches on IRCS-like narrowband & broadband tables
    wl_nb = torch.linspace(2100.0, 2240.0, 141, dtype=torch.float64)
    tr_nb = torch.full_like(wl_nb, 1e-5)  # OD-5 blocking floor
    in_pass = (wl_nb >= 2155.0) & (wl_nb <= 2177.0)
    tr_nb[in_pass] = 0.85
    # Interior absorption notch dipping to 0.0 and 1e-5 inside the passband
    notch_mask = (wl_nb >= 2165.0) & (wl_nb <= 2167.0)
    tr_nb[notch_mask] = torch.tensor([1e-5, 0.0, 1e-5], dtype=torch.float64)

    sf_nb = SpectralFilter.from_throughput(wl_nb, tr_nb, pixel_scale_mas=20.57, name="Br-gamma")
    assert sf_nb.pixel_integration is True  # auto-resolved from explicit pixel_scale_mas
    assert math.isclose(float(sf_nb.wavelengths_nm[0]), 2155.0, abs_tol=1e-9)
    assert math.isclose(float(sf_nb.wavelengths_nm[-1]), 2177.0, abs_tol=1e-9)
    assert sf_nb.num_wavelengths == 23  # contiguous [2155..2177] inclusive, interior notch preserved!
    notch_idx = int(torch.argmin((sf_nb.wavelengths_nm - 2166.0).abs()).item())
    assert float(sf_nb.throughput[notch_idx].item()) == 0.0
    assert math.isclose(float(sf_nb.throughput[notch_idx - 1].item()), 1e-5, abs_tol=1e-12)

    # rel_trim_tol=0.0 retains all positive OD-5 tails
    sf_notrim = SpectralFilter.from_throughput(wl_nb, tr_nb, rel_trim_tol=0.0)
    assert sf_notrim.num_wavelengths == 141
    assert sf_notrim.pixel_integration is False  # pixel_scale_mas=None -> False
    assert sf_notrim.rel_trim_tol == 0.0

    # Validation for rel_trim_tol, reference_spectrum, zenith_angle_deg, parallactic_angle_deg
    for bad_tol in (-1e-4, 1.0, 1.5, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            SpectralFilter.from_throughput([1200.0, 1300.0], [1.0, 1.0], rel_trim_tol=bad_tol)  # type: ignore[arg-type]
    for bad_ref in ("blackbody", "", 123, True, None):
        with pytest.raises(ValueError):
            SpectralFilter.from_throughput([1200.0, 1300.0], [1.0, 1.0], reference_spectrum=bad_ref)  # type: ignore[arg-type]
    for bad_z in (-0.1, 85.0, 90.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            SpectralFilter.from_throughput([1200.0, 1300.0], [1.0, 1.0], zenith_angle_deg=bad_z)  # type: ignore[arg-type]
    for bad_pa in (float("nan"), float("inf"), True, False, "0"):
        with pytest.raises(ValueError):
            SpectralFilter.from_throughput([1200.0, 1300.0], [1.0, 1.0], parallactic_angle_deg=bad_pa)  # type: ignore[arg-type]

    # 2. pixel_integration auto-default and explicit override across all constructors & .to()
    assert SpectralFilter.monochromatic(1250.0).pixel_integration is False
    assert SpectralFilter.monochromatic(1250.0, pixel_scale_mas=20.57).pixel_integration is True
    assert SpectralFilter.monochromatic(1250.0, pixel_scale_mas=20.57, pixel_integration=False).pixel_integration is False
    assert canonical_h_filter().pixel_integration is False
    assert canonical_h_filter(pixel_scale_mas=52.77).pixel_integration is True
    assert canonical_h_filter(pixel_scale_mas=52.77, pixel_integration=False).pixel_integration is False
    assert canonical_j_filter(pixel_scale_mas=20.57).pixel_integration is True
    assert canonical_ks_filter(pixel_scale_mas=52.77).pixel_integration is True

    # 3. reference_spectrum photon-counting weights & .to() metadata preservation
    h_raw = canonical_h_filter(num_wavelengths=11, reference_spectrum="raw")
    h_flam = canonical_h_filter(num_wavelengths=11, reference_spectrum="photon_flat_flam")
    h_fnu = canonical_h_filter(num_wavelengths=11, reference_spectrum="ab_flat_fnu")
    assert h_fnu.effective_wavelength_nm < h_raw.effective_wavelength_nm < h_flam.effective_wavelength_nm
    wl_h = h_raw.wavelengths_nm.double()
    w_raw_d = h_raw.weights.double()
    exp_flam = (w_raw_d * (wl_h / 1250.0)) / (w_raw_d * (wl_h / 1250.0)).sum()
    exp_fnu = (w_raw_d * (1250.0 / wl_h)) / (w_raw_d * (1250.0 / wl_h)).sum()
    assert torch.allclose(h_flam.weights.double(), exp_flam, atol=1e-6)
    assert torch.allclose(h_fnu.weights.double(), exp_fnu, atol=1e-6)

    sf_meta = canonical_h_filter(
        num_wavelengths=7,
        pixel_scale_mas=20.57,
        reference_spectrum="ab_flat_fnu",
        zenith_angle_deg=48.84,
        parallactic_angle_deg=35.0,
    ).to(device="cpu", dtype=torch.float64)
    assert sf_meta.reference_spectrum == "ab_flat_fnu"
    assert sf_meta.rel_trim_tol == 1e-3
    assert sf_meta.zenith_angle_deg == 48.84
    assert sf_meta.parallactic_angle_deg == 35.0
    assert sf_meta.pixel_integration is True

    # 4. Maunakea Ciddor refractivity and DAR chromatic centroid shifts vs exact pupil-plane DAR propagation
    n_1250 = maunakea_ciddor_refractivity(1250.0)
    n_1650 = maunakea_ciddor_refractivity(1650.0)
    assert isinstance(n_1250, float) and isinstance(n_1650, float)
    assert n_1250 > n_1650 > 0.0
    # Galactic Center transit (z = 48.84 deg): J (1250 nm) to H (1650 nm) DAR ~ 63 mas on Maunakea
    dar_jh_mas = (n_1250 - n_1650) * math.tan(math.radians(48.84)) * (180.0 * 3600.0 * 1000.0 / math.pi)
    assert 55.0 < dar_jh_mas < 72.0

    # Zero zenith -> identically (0, 0) DAR shifts
    dy0, dx0 = canonical_h_filter(5).dar_shifts_px()
    assert torch.equal(dy0, torch.zeros(5, dtype=torch.float64))
    assert torch.equal(dx0, torch.zeros(5, dtype=torch.float64))

    # Non-zero zenith (z = 65 deg, PA = 32 deg) across a broad J-to-K filter: exact atol=1e-6 parity with pupil-plane DAR ramps
    pupil_side, fft_size, stamp = 64, 128, 32
    cfg = _OpticalCfg(fft_size=fft_size, stamp=stamp, ref_nm=1250.0, frame_chunk=2)
    pupil = _circular_pupil(pupil_side, device=torch.device("cpu"), dtype=torch.float64)
    gen = torch.Generator(device="cpu").manual_seed(601)
    phase = 0.5 * torch.randn((2, 4, pupil_side, pupil_side), generator=gen, dtype=torch.float64)

    sf_dar = SpectralFilter.top_hat(
        1150.0,
        2250.0,
        num_wavelengths=7,
        pixel_scale_mas=20.57,
        zenith_angle_deg=65.0,
        parallactic_angle_deg=32.0,
    ).to(dtype=torch.float64)
    dar_y, dar_x = sf_dar.dar_shifts_px(pupil_diameter_px=pupil_side, fft_size=fft_size, dtype=torch.float64)
    # Blue wavelengths refract more strongly than lambda_eff (> 0 along PA), red wavelengths < 0
    assert float(dar_y[0].item()) > 0.0 and float(dar_y[-1].item()) < 0.0
    assert float(dar_x[0].item()) > 0.0 and float(dar_x[-1].item()) < 0.0
    assert math.isclose(float(dar_x[0].item() / dar_y[0].item()), math.tan(math.radians(32.0)), rel_tol=1e-12)

    psf_dar_exact = integrated_polychromatic_on_axis_psf(phase, pupil, sf_dar, cfg, use_chebyshev=False)
    psf_dar_cheb = integrated_polychromatic_on_axis_psf(phase, pupil, sf_dar, cfg, use_chebyshev=True)
    assert psf_dar_exact.shape == (2, stamp, stamp)
    assert torch.allclose(psf_dar_cheb, psf_dar_exact, atol=1e-6)

    # Compare against explicit pupil-plane linear phase ramp phi_dar_m at every wavelength slice
    gammas = sf_dar.zoom_factors(pupil_diameter_px=pupil_side, fft_size=fft_size, dtype=torch.float64)
    rows = torch.arange(pupil_side, dtype=torch.float64)
    cols = torch.arange(pupil_side, dtype=torch.float64)
    psf_pupil_ramp = torch.zeros_like(psf_dar_exact)
    for m in range(sf_dar.num_wavelengths):
        lam_m = float(sf_dar.wavelengths_nm[m].item())
        gamma_m = float(gammas[m].item())
        s_m = 1250.0 / lam_m
        # Ramp in reference-wavelength rad such that s_m * ramp shifts focal spot by (dar_y[m], dar_x[m])
        ramp_m = (2.0 * math.pi * gamma_m / (float(fft_size) * s_m)) * (
            dar_y[m] * rows[:, None] + dar_x[m] * cols[None, :]
        )
        sf_m = SpectralFilter.monochromatic(
            lam_m, pixel_scale_mas=20.57, pixel_integration=True
        ).to(dtype=torch.float64)
        psf_m = integrated_polychromatic_on_axis_psf(phase + ramp_m[None, None, :, :], pupil, sf_m, cfg)
        psf_pupil_ramp = psf_pupil_ramp + sf_dar.weights[m] * psf_m

    assert torch.allclose(psf_dar_exact, psf_pupil_ramp, atol=1e-6)
    assert torch.allclose(psf_dar_cheb, psf_pupil_ramp, atol=1e-6)


def test_group6_ieee_fp32_matmul_api_interop_backward_precision_and_tilt_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 6.2: PyTorch 2.15 TF32/FP32 API interop, forward+backward IEEE FP32 matmul, <0.5% PSD grad error, and cached tilt weights."""
    import subprocess
    import sys

    # 1. Interop with torch.set_float32_matmul_precision("high") (zero API-mix RuntimeError!)
    orig_prec = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        assert torch.get_float32_matmul_precision() == "high"
        with _ieee_fp32_matmul_context():
            assert torch.get_float32_matmul_precision() == "highest"
        assert torch.get_float32_matmul_precision() == "high"

        # Restore cleanly even on exception
        with pytest.raises(RuntimeError, match="boom"):
            with _ieee_fp32_matmul_context():
                assert torch.get_float32_matmul_precision() == "highest"
                raise RuntimeError("boom")
        assert torch.get_float32_matmul_precision() == "high"

        # Verify both forward and backward of _ieee_fp32_matmul enter _ieee_fp32_matmul_context
        seen_precisions: list[str] = []
        orig_ctx = poly_mod._ieee_fp32_matmul_context

        from contextlib import contextmanager

        @contextmanager
        def _spy_ctx():
            with orig_ctx():
                seen_precisions.append(torch.get_float32_matmul_precision())
                yield

        monkeypatch.setattr(poly_mod, "_ieee_fp32_matmul_context", _spy_ctx)
        a = torch.randn((2, 3, 5, 7), dtype=torch.float32, requires_grad=True)
        b = torch.randn((7, 4), dtype=torch.float32, requires_grad=True)
        out_ieee = _ieee_fp32_matmul(a, b)
        out_ieee.square().sum().backward()
        monkeypatch.setattr(poly_mod, "_ieee_fp32_matmul_context", orig_ctx)

        assert seen_precisions == ["highest", "highest"]  # both forward and backward enforced!
        assert torch.get_float32_matmul_precision() == "high"

        # Autograd parity with torch.matmul across broadcast dimensions
        a_ref = a.detach().clone().requires_grad_(True)
        b_ref = b.detach().clone().requires_grad_(True)
        torch.matmul(a_ref, b_ref).square().sum().backward()
        assert a.grad is not None and a_ref.grad is not None
        assert b.grad is not None and b_ref.grad is not None
        assert torch.allclose(a.grad, a_ref.grad, rtol=1e-5, atol=1e-6)
        assert torch.allclose(b.grad, b_ref.grad, rtol=1e-5, atol=1e-6)

        # 2. Backward PSD logit gradient accuracy (< 0.5% vs float64) with set_float32_matmul_precision("high") active
        pupil_side, n_fft, stamp = 64, 128, 32
        pupil64 = _circular_pupil(pupil_side, device=torch.device("cpu"), dtype=torch.float64)
        gen = torch.Generator(device="cpu").manual_seed(602)
        phase64 = 0.4 * torch.randn((2, 4, pupil_side, pupil_side), generator=gen, dtype=torch.float64)
        n_logits = uncertainty_logit_dim(6)
        logits_base = 0.25 * torch.randn((2, n_logits), generator=gen, dtype=torch.float64)
        target_psf64 = separable_matrix_dtft(
            coherent_pupil_lag_otf(phase64 * 1.3, pupil64, 1250.0, ref_nm=1250.0, n_fft=n_fft),
            stamp,
            n_fft,
            gamma=1.0,
        ).detach()

        rt64, ah64 = build_compact_hann_psd_templates(n_fft, num_rings=6, dtype=torch.float64)
        rt32, ah32 = rt64.float(), ah64.float()

        logits64 = logits_base.clone().requires_grad_(True)
        d64 = uncertainty_structure_function_from_logits(logits64, (pupil_side, pupil_side), rt64, ah64)
        r_coh64 = coherent_pupil_lag_otf(phase64, pupil64, 1250.0, ref_nm=1250.0, n_fft=n_fft)
        psf64 = separable_matrix_dtft(r_coh64 * uncertainty_pupil_lag_otf(d64, 1250.0), stamp, n_fft)
        (torch.sqrt(psf64 + 1e-12) - torch.sqrt(target_psf64 + 1e-12)).square().mean().backward()

        logits32 = logits_base.float().clone().requires_grad_(True)
        d32 = uncertainty_structure_function_from_logits(logits32, (pupil_side, pupil_side), rt32, ah32)
        r_coh32 = coherent_pupil_lag_otf(phase64.float(), pupil64.float(), 1250.0, ref_nm=1250.0, n_fft=n_fft)
        psf32 = separable_matrix_dtft(r_coh32 * uncertainty_pupil_lag_otf(d32, 1250.0), stamp, n_fft)
        (torch.sqrt(psf32 + 1e-12) - torch.sqrt(target_psf64.float() + 1e-12)).square().mean().backward()

        assert logits64.grad is not None and logits32.grad is not None
        rel_grad_err = float((logits32.grad.double() - logits64.grad).norm() / logits64.grad.norm())
        assert rel_grad_err < 5e-3  # < 0.5% vs float64!
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(orig_prec)

    # 3. Subprocess check for new PyTorch 2.15 per-backend fp32_precision="tf32" API (isolated so global state stays clean)
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        code = "\n".join(
            [
                "import torch",
                "from ultimate_project.optics.polychromatic import _ieee_fp32_matmul_context, _ieee_fp32_matmul",
                "torch.backends.cuda.matmul.fp32_precision = 'tf32'",
                "a = torch.randn(4, 4, requires_grad=True)",
                "b = torch.randn(4, 4, requires_grad=True)",
                "with _ieee_fp32_matmul_context():",
                "    assert torch.backends.cuda.matmul.fp32_precision == 'ieee'",
                "assert torch.backends.cuda.matmul.fp32_precision == 'tf32'",
                "_ieee_fp32_matmul(a, b).sum().backward()",
                "assert torch.backends.cuda.matmul.fp32_precision == 'tf32'",
            ]
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert res.returncode == 0, f"fp32_precision='tf32' interop failed: {res.stderr}"

    # 4. fit_exposure_mean_tilt caches static pupil weights (zero pinv on repeat calls) and invalidates on in-place mutation
    pupil_static = _circular_pupil(32, device=torch.device("cpu"), dtype=torch.float32)
    phase_small = torch.randn((2, 3, 32, 32), dtype=torch.float32)
    gy1, gx1, t1 = fit_exposure_mean_tilt(phase_small, pupil_static)

    orig_pinv = torch.linalg.pinv

    def _forbid_pinv(*args, **kwargs):
        raise AssertionError("fit_exposure_mean_tilt should hit cache without calling pinv")

    monkeypatch.setattr(torch.linalg, "pinv", _forbid_pinv)
    gy2, gx2, t2 = fit_exposure_mean_tilt(phase_small, pupil_static)
    monkeypatch.setattr(torch.linalg, "pinv", orig_pinv)
    assert torch.equal(gy1, gy2) and torch.equal(gx1, gx2) and torch.equal(t1, t2)

    # In-place mutation bumps pupil._version -> cache miss and fresh recompute
    pupil_static[:10, :] = 0.0
    gy3, gx3, _ = fit_exposure_mean_tilt(phase_small, pupil_static)
    assert not torch.equal(gy1, gy3)


@pytest.mark.parametrize("device", _available_devices())
def test_group6_checkpointed_otf_cpu_chebyshev_streaming_brillouin_guard_and_isotropic_outer_ring(
    device: torch.device,
) -> None:
    """Task 6.3: checkpointed coherent OTF, pure-CPU batch-invariant O(P) Chebyshev streaming, Brillouin guard, and 29-logit outer Hann ring."""
    # 1. Checkpointed coherent_pupil_lag_otf does not save [..., chunk, n_fft, n_fft] complex focal tensors across chunks
    pupil_side, n_fft = 64, 128
    pupil = _circular_pupil(pupil_side, device=device, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(603)
    phase_ckpt = (0.4 * torch.randn((1, 16, pupil_side, pupil_side), generator=gen, dtype=torch.float32)).to(device)
    phase_ckpt.requires_grad_(True)

    saved_shapes: list[tuple[tuple[int, ...], torch.dtype]] = []

    def _pack(t: torch.Tensor) -> torch.Tensor:
        saved_shapes.append((tuple(t.shape), t.dtype))
        return t

    def _unpack(t: torch.Tensor) -> torch.Tensor:
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        r_ckpt = coherent_pupil_lag_otf(phase_ckpt, pupil, 1250.0, ref_nm=1250.0, n_fft=n_fft, frame_chunk=4)
    # Zero [..., chunk, n_fft, n_fft] complex64 focal buffers saved!
    focal_saved = [
        (sh, dt) for sh, dt in saved_shapes if dt.is_complex and len(sh) >= 3 and sh[-2:] == (n_fft, n_fft)
    ]
    assert focal_saved == [], f"Found uncheckpointed complex focal tensors saved in autograd: {focal_saved}"

    loss_ckpt = (r_ckpt.real.square() + r_ckpt.imag.square()).sum()
    loss_ckpt.backward()
    assert phase_ckpt.grad is not None and torch.isfinite(phase_ckpt.grad).all()

    # Exact gradient parity vs manual uncheckpointed computation
    phase_ref = phase_ckpt.detach().clone().requires_grad_(True)
    field_ref = pupil * torch.complex(phase_ref.cos(), phase_ref.sin())
    foc_ref = torch.fft.fft2(field_ref, s=(n_fft, n_fft))
    pwr_ref = (foc_ref.real.square() + foc_ref.imag.square()).sum(dim=1) / (16.0 * pupil.square().sum())
    c = n_fft // 2
    r_ref = torch.fft.fftshift(torch.fft.ifft2(pwr_ref), dim=(-2, -1))[
        :, c - (pupil_side - 1) : c + pupil_side, c - (pupil_side - 1) : c + pupil_side
    ]
    (r_ref.real.square() + r_ref.imag.square()).sum().backward()
    assert phase_ref.grad is not None
    assert torch.allclose(phase_ckpt.grad, phase_ref.grad, atol=1e-5, rtol=1e-5)

    # 2. Pure-CPU batch-invariant O(P) Chebyshev streaming (P = 3 narrowband, P = 5 Ks, P = 6 H / 300-row Tokunaga)
    wl_brg = torch.linspace(2155.0, 2177.0, 15, dtype=torch.float64)
    wl_ks = canonical_ks_filter(11).wavelengths_nm
    wl_h300 = torch.linspace(1490.0, 1780.0, 300, dtype=torch.float64)

    ph_small = (0.3 * torch.randn((1, 4, pupil_side, pupil_side), generator=gen, dtype=torch.float32)).to(device)
    ph_huge = (3.5 * torch.randn((1, 4, pupil_side, pupil_side), generator=gen, dtype=torch.float32)).to(device)
    ph_batched = torch.cat([ph_small, ph_huge], dim=0)

    r_brg, mat_brg, _, _ = de_tilted_chebyshev_coherent_otf(ph_small, pupil, wl_brg, n_fft=n_fft, return_nodes=True)
    assert r_brg.shape == (1, 3, 2 * pupil_side - 1, 2 * pupil_side - 1)
    assert mat_brg.shape == (15, 3)

    r_ks, mat_ks, _, _ = de_tilted_chebyshev_coherent_otf(ph_small, pupil, wl_ks, n_fft=n_fft, return_nodes=True)
    assert r_ks.shape == (1, 5, 2 * pupil_side - 1, 2 * pupil_side - 1)
    assert mat_ks.shape == (11, 5)

    r_h300, mat_h300, gy_h300, gx_h300 = de_tilted_chebyshev_coherent_otf(
        ph_small, pupil, wl_h300, n_fft=n_fft, return_nodes=True
    )
    assert r_h300.shape == (1, 6, 2 * pupil_side - 1, 2 * pupil_side - 1)  # O(P=6), NOT O(M=300)!
    assert mat_h300.shape == (300, 6)

    # Strict single-item vs co-batched invariance (atol=1e-7) even with 10x larger turbulence in batch item 1
    r_single_h = de_tilted_chebyshev_coherent_otf(ph_small, pupil, canonical_h_filter(11).wavelengths_nm, n_fft=n_fft)
    r_batch_h = de_tilted_chebyshev_coherent_otf(ph_batched, pupil, canonical_h_filter(11).wavelengths_nm, n_fft=n_fft)
    assert torch.is_tensor(r_single_h) and torch.is_tensor(r_batch_h)
    assert (r_single_h[0] - r_batch_h[0]).abs().max().item() < 1e-7

    # return_nodes=True + interpolate_chebyshev_otf_slice + batched tensor shift_px matches return_tilt=False & preserves tilt grads
    rows_p = torch.arange(pupil_side, device=device, dtype=torch.float32) - 0.5 * float(pupil_side)
    cols_p = torch.arange(pupil_side, device=device, dtype=torch.float32) - 0.5 * float(pupil_side)
    tilt0 = (2.0 * math.pi / float(n_fft)) * (4.0 * rows_p[:, None] - 6.0 * cols_p[None, :])
    tilt1 = (2.0 * math.pi / float(n_fft)) * (-5.0 * rows_p[:, None] + 7.5 * cols_p[None, :])
    ph_tilted = torch.cat([ph_small + tilt0[None, None], ph_small * 0.8 + tilt1[None, None]], dim=0)
    ph_tilted.requires_grad_(True)

    sf_h = canonical_h_filter(11).to(device=device)
    gammas_h = sf_h.zoom_factors(pupil_diameter_px=pupil_side, fft_size=n_fft, device="cpu", dtype=torch.float64)
    r_nodes_t, interp_t, gy_t, gx_t = de_tilted_chebyshev_coherent_otf(
        ph_tilted, pupil, sf_h.wavelengths_nm, ref_nm=1250.0, n_fft=n_fft, return_nodes=True
    )
    r_full_t = de_tilted_chebyshev_coherent_otf(
        ph_tilted.detach(), pupil, sf_h.wavelengths_nm, ref_nm=1250.0, n_fft=n_fft, return_tilt=False
    )
    assert torch.is_tensor(r_full_t)
    psf_stream = torch.zeros((2, 32, 32), device=device, dtype=torch.float32)
    psf_full = torch.zeros((2, 32, 32), device=device, dtype=torch.float32)
    for m in range(sf_h.num_wavelengths):
        lam_m = float(sf_h.wavelengths_nm[m].item())
        g_m = float(gammas_h[m].item())
        scale_m = (1250.0 / lam_m) * float(n_fft) / (2.0 * math.pi * g_m)
        r_m = interpolate_chebyshev_otf_slice(r_nodes_t, interp_t[m])
        psf_stream = psf_stream + sf_h.weights[m] * separable_matrix_dtft(
            r_m, 32, n_fft, gamma=g_m, shift_y_px=gy_t * scale_m, shift_x_px=gx_t * scale_m
        )
        psf_full = psf_full + sf_h.weights[m] * separable_matrix_dtft(r_full_t[:, m], 32, n_fft, gamma=g_m)
    assert torch.allclose(psf_stream.detach(), psf_full, atol=1e-6)
    # Gradients flow through batched shift_px (g_bar) back to phase!
    (psf_stream * torch.arange(32, device=device, dtype=torch.float32)[None, None, :]).sum().backward()
    assert ph_tilted.grad is not None and torch.isfinite(ph_tilted.grad).all()
    assert ph_tilted.grad.abs().max().item() > 0.0

    # 3. Shift-centered primary-Brillouin Nyquist mask on 256x256 Subaru pupil (zero ghost stars, flux <= 1 + 1e-5)
    if device.type == "cpu":
        c256 = (torch.arange(256, dtype=torch.float64) + 0.5 - 128.0) / 128.0
        yy256, xx256 = torch.meshgrid(c256, c256, indexing="ij")
        rr256 = torch.hypot(yy256, xx256)
        sub256 = (rr256 <= 1.0) & (rr256 >= (2.59767 / SUBARU_DIAMETER_M))
        ang_s = math.radians(51.75)
        half_sp = 0.224 / SUBARU_DIAMETER_M
        for sgn in (-1.0, 1.0):
            d_ln = (
                yy256 * math.cos(sgn * ang_s)
                - (xx256 - 2.0 * 1.278 / SUBARU_DIAMETER_M * sgn * 0.25) * math.sin(sgn * ang_s)
            ).abs()
            sub256 = sub256 & (d_ln >= half_sp)
        p256 = sub256.to(dtype=torch.float32)
        flat256 = torch.zeros((1, 1, 256, 256), device=device, dtype=torch.float32)
        r_flat256 = coherent_pupil_lag_otf(flat256, p256, 1250.0, ref_nm=1250.0, n_fft=512)
        m_coord = torch.arange(128, dtype=torch.float64) - 64.0
        for px_mas, lam_nm, sh_x in (
            (52.77, 970.0, 0.0),
            (52.77, 1250.0, 20.0),
            (100.0, 900.0, 0.0),
            (100.0, 1250.0, 25.0),
        ):
            gamma_val = px_mas / analytical_pixel_scale_mas(lam_nm, pupil_diameter_px=256, fft_size=512)
            psf_b = separable_matrix_dtft(
                r_flat256, 128, 512, gamma=gamma_val, shift_y_px=0.0, shift_x_px=sh_x, pixel_integration=True
            )
            assert torch.isfinite(psf_b).all() and (psf_b >= 0.0).all()
            flux_b = float(psf_b.sum().item())
            assert 0.0 < flux_b <= 1.0 + 1e-5, f"Flux exceeded 1.0 for ({px_mas}, {lam_nm}, {sh_x}): {flux_b}"
            # Pixels outside primary Brillouin zone along x are identically zero (no wrapped ghost-star peaks!)
            outside_x = ((gamma_val / 512.0) * (m_coord - sh_x).abs()) > (0.5 + 1e-12)
            assert outside_x.any(), f"Expected out-of-Brillouin pixels for ({px_mas}, {lam_nm}, {sh_x})"
            assert float(psf_b[0, :, outside_x].abs().max().item()) == 0.0

    # 4. Canonical 29-logit isotropic outer Hann ring contract (uncertainty_logit_dim)
    assert uncertainty_logit_dim(1) == 8
    assert uncertainty_logit_dim(2) == 9
    assert uncertainty_logit_dim(6) == 29
    assert uncertainty_logit_dim(12) == 59

    rt6, ah6 = build_compact_hann_psd_templates(n_fft, num_rings=6, device=device, dtype=torch.float32)
    # Outer ring (r=5) is strictly isotropic: only 1 amplitude logit at index -1
    ring_canon = torch.zeros((2, 26), device=device, dtype=torch.float32)
    ring_canon[:, -1] = torch.tensor([1.5, -0.5], device=device)
    psd_canon = compact_hann_psd_from_logits(ring_canon, rt6, ah6, softplus_bias=-3.0)
    # Inner 5 rings have logit 0 -> softplus(-3)/6 each; outer ring has softplus(z_outer - 3)/6 * rt6[5]
    inner_amp = float(torch.nn.functional.softplus(torch.tensor(-3.0)).item()) / 6.0
    outer_amp = torch.nn.functional.softplus(ring_canon[:, -1] - 3.0) / 6.0
    expected_psd = inner_amp * rt6[:5].sum(dim=0, keepdim=True) + outer_amp[:, None, None] * rt6[5:6]
    assert torch.allclose(psd_canon, expected_psd, atol=1e-6)

    # Step-0 anti-shielding (R_uncert > 0.90) for canonical uncertainty_logit_dim(R) across R = 1, 2, 6, 12
    c_lag = pupil_side - 1
    mid_lag = pupil_side // 2
    for r_test in (1, 2, 6, 12):
        rt_r, ah_r = build_compact_hann_psd_templates(n_fft, num_rings=r_test, device=device, dtype=torch.float32)
        z0 = torch.zeros((1, uncertainty_logit_dim(r_test)), device=device, dtype=torch.float32)
        d0 = uncertainty_structure_function_from_logits(z0, (pupil_side, pupil_side), rt_r, ah_r, softplus_bias=-3.0)
        assert float(d0[0, c_lag, c_lag].item()) == 0.0
        r_unc0 = uncertainty_pupil_lag_otf(d0, 1250.0, ref_nm=1250.0)
        assert float(r_unc0[0, c_lag, c_lag + mid_lag].item()) > 0.90

    # Bochner PSF non-negativity + finite non-zero gradients across all 29 canonical logits
    logits29 = (0.2 * torch.randn((2, 29), generator=gen, dtype=torch.float32)).to(device).requires_grad_(True)
    d29 = uncertainty_structure_function_from_logits(logits29, (pupil_side, pupil_side), rt6, ah6, softplus_bias=-3.0)
    r_coh29 = coherent_pupil_lag_otf(ph_batched, pupil, 1250.0, ref_nm=1250.0, n_fft=n_fft, frame_chunk=2)
    psf29 = separable_matrix_dtft(r_coh29 * uncertainty_pupil_lag_otf(d29, 1250.0), 32, n_fft, gamma=1.0)
    assert torch.isfinite(psf29).all() and (psf29 >= 0.0).all()
    assert (psf29.sum(dim=(-2, -1)) <= 1.0 + 1e-5).all()
    coords32 = torch.linspace(-1.0, 1.0, 32, device=device)
    yy32, xx32 = torch.meshgrid(coords32, coords32, indexing="ij")
    aniso_w = (xx32.square() + 2.0 * yy32.square() + 0.7 * xx32 * yy32 + 0.5 * (xx32.pow(4) + yy32.pow(4)))
    (psf29 * aniso_w[None, :, :]).sum().backward()
    assert logits29.grad is not None and torch.isfinite(logits29.grad).all()
    assert (logits29.grad.abs().max(dim=0).values > 0.0).all()


def test_group7_1_otf_frame_chunk_kv_hoisting_checkpointing_fp32_stream_and_box_downsample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 7.1: otf_frame_chunk decoupling, hoisted K/V, two-level checkpointing, zero rms_norm warnings, no_grad consistency, and FieldPSFDecoder box-area downsampling."""
    import warnings

    from ultimate_project.models import (
        ExposureConfig,
        FieldPSFDecoder,
        PSFReconstructionTransformer,
        VeranFieldPSFDecoder,
    )
    import ultimate_project.models.psfr as psfr_mod

    # 1. ExposureConfig.otf_frame_chunk defaults to 4 and validates strict positive non-bool int
    assert ExposureConfig().otf_frame_chunk == 4
    assert not hasattr(SpectralFilter.monochromatic(1250.0), "is_per_query")
    for bad_chunk in (0, -2, True, False, 2.5, "4"):
        with pytest.raises(ValueError):
            ExposureConfig(otf_frame_chunk=bad_chunk)  # type: ignore[arg-type]

    torch.manual_seed(701)
    pupil = _circular_pupil(32, device=torch.device("cpu"), dtype=torch.float32)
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
        frame_chunk=100,
        otf_frame_chunk=2,
        stamp=16,
        fft_size=64,
        psf_head="veran_otf",
    )
    model = PSFReconstructionTransformer(pupil, cfg).train()
    dec = model.psf_decoder
    assert isinstance(dec, VeranFieldPSFDecoder)
    dec.field_chunk = 2  # force multiple field_chunks to test K/V hoisting

    frames = torch.rand((1, 4, 28, 28), dtype=torch.float32)
    cmds = torch.randn((1, 4, cfg.modes), dtype=torch.float32)
    # 5 distinct in-domain coordinates -> 3 field_chunks of sizes (2, 2, 1)
    field_xy = torch.tensor([[[0.0, 0.0], [3.0, -2.0], [-4.0, 1.5], [2.5, 4.0], [-3.0, -3.5]]], dtype=torch.float32)
    queries = torch.cat((field_xy, torch.full((1, 5, 1), 1250.0)), dim=-1)

    # 2. Verify VeranFieldPSFDecoder uses cfg.otf_frame_chunk (2), NEVER cfg.frame_chunk (100), and hoists K/V once per block
    seen_chunks: list[int] = []
    orig_coh = psfr_mod.coherent_pupil_lag_otf
    orig_cheb = psfr_mod.de_tilted_chebyshev_coherent_otf

    def _spy_coh(*args, **kwargs):
        seen_chunks.append(int(kwargs["frame_chunk"]))
        return orig_coh(*args, **kwargs)

    def _spy_cheb(*args, **kwargs):
        seen_chunks.append(int(kwargs["frame_chunk"]))
        return orig_cheb(*args, **kwargs)

    kv_calls = [0]
    orig_project_kv = psfr_mod.PSFQueryBlock.project_kv

    def _spy_project_kv(self_blk, mem_tokens, key_pos):
        kv_calls[0] += 1
        return orig_project_kv(self_blk, mem_tokens, key_pos)

    monkeypatch.setattr(psfr_mod, "coherent_pupil_lag_otf", _spy_coh)
    monkeypatch.setattr(psfr_mod, "de_tilted_chebyshev_coherent_otf", _spy_cheb)
    monkeypatch.setattr(psfr_mod.PSFQueryBlock, "project_kv", _spy_project_kv)

    with torch.no_grad():
        mem = model.encode(frames, cmds)
        psf_hoisted = dec(mem, queries)
        assert kv_calls[0] == len(dec.blocks)  # exactly 3 (once per block across 3 field_chunks!)
        assert seen_chunks and all(c == 2 for c in seen_chunks)

        kv_calls[0] = 0
        seen_chunks.clear()
        psf_filt = dec.query_filter_psf(mem, field_xy, canonical_h_filter(5))
        assert kv_calls[0] == len(dec.blocks)  # hoisted once across 3 field_chunks!
        assert seen_chunks and all(c == 2 for c in seen_chunks)
        assert psf_filt.shape == (1, 5, 16, 16)

    monkeypatch.setattr(psfr_mod, "coherent_pupil_lag_otf", orig_coh)
    monkeypatch.setattr(psfr_mod, "de_tilted_chebyshev_coherent_otf", orig_cheb)
    monkeypatch.setattr(psfr_mod.PSFQueryBlock, "project_kv", orig_project_kv)

    # Bitwise 0.0 forward diff between hoisted K/V and direct unhoisted block.forward
    with torch.no_grad():
        q_base = dec._build_field_query_tokens(field_xy[:, :2], mem.subapertures.dtype)
        q_in = q_base.float().unsqueeze(1).expand(1, 4, 2, dec.tokens_per_field, -1).reshape(4, 2 * dec.tokens_per_field, -1)
        mem_tok, k_pos = dec._build_per_frame_memory_and_key_pos(mem)
        q_unhoisted = q_in.clone()
        q_hoisted = q_in.clone()
        for blk in dec.blocks:
            q_unhoisted = blk(q_unhoisted, mem_tok, k_pos)
            k_h, v_h = blk.project_kv(mem_tok, k_pos)
            q_hoisted = blk.forward_with_kv(q_hoisted, k_h, v_h)
        assert torch.equal(q_unhoisted, q_hoisted)

    # 3. Two-level checkpointing autograd memory bounds + zero rms_norm warnings under bf16 autocast
    mem_tr = model.encode(frames, cmds)
    saved_info: list[tuple[tuple[int, ...], torch.dtype]] = []

    def _pack(t: torch.Tensor) -> torch.Tensor:
        saved_info.append((tuple(t.shape), t.dtype))
        return t

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                psf_tr = dec(mem_tr, queries)
                psf_tr.square().sum().backward()
    rms_warns = [w for w in caught if "rms_norm" in str(w.message) or "Mismatch dtype" in str(w.message)]
    assert rms_warns == [], f"Unexpected rms_norm dtype warning under bf16 autocast: {rms_warns}"
    # No [..., chunk, 64, 64] complex focal buffers saved across chunks AND no 4*dec_dim=64 MLP hidden activations saved!
    bad_focal = [s for s in saved_info if s[1].is_complex and len(s[0]) >= 3 and s[0][-2:] == (64, 64)]
    bad_mlp = [s for s in saved_info if len(s[0]) == 3 and s[0][-1] == 4 * cfg.effective_decoder_dim]
    assert bad_focal == [], f"Uncheckpointed complex focal tensors saved: {bad_focal}"
    assert bad_mlp == [], f"Uncheckpointed PSFQueryBlock MLP activations saved: {bad_mlp}"

    # 4. Detached on_axis_consistency runs target propagation inside torch.no_grad()
    grad_flags: list[bool] = []
    orig_prop = psfr_mod.integrated_on_axis_psf

    def _spy_prop(*args, **kwargs):
        grad_flags.append(torch.is_grad_enabled())
        return orig_prop(*args, **kwargs)

    monkeypatch.setattr(psfr_mod, "integrated_on_axis_psf", _spy_prop)
    outputs = model(frames, cmds, queries)
    _ = model.on_axis_consistency(outputs, queries, detach_propagated=True)
    _ = model.on_axis_consistency(outputs, queries, detach_propagated=False)
    monkeypatch.setattr(psfr_mod, "integrated_on_axis_psf", orig_prop)
    assert grad_flags == [False, True]

    # 5. Pure 3D (x, y, lambda) FieldPSFDecoder contract: no SpectralFilter methods; model.query_filter_psf raises ValueError
    cfg_px = ExposureConfig(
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
        stamp=16,
        fft_size=64,
        psf_head="pixel_softmax",
    )
    m_px = PSFReconstructionTransformer(pupil, cfg_px).eval()
    assert isinstance(m_px.psf_decoder, FieldPSFDecoder)
    assert not hasattr(m_px.psf_decoder, "query_filter_psf")
    assert not hasattr(m_px.psf_decoder, "accumulate_long_exposure_psf_cube")
    with torch.no_grad():
        mem_px = m_px.encode(frames, cmds)
        with pytest.raises(ValueError, match="veran_otf"):
            m_px.query_filter_psf(mem_px, field_xy[:, :2], canonical_j_filter(5, pixel_scale_mas=52.77))
        q3 = torch.cat((field_xy[:, :2], torch.full((1, 2, 1), 1250.0)), dim=-1)
        psf_3d = m_px.psf_decoder(mem_px, q3)
        assert psf_3d.shape == (1, 2, 16, 16) and torch.isfinite(psf_3d).all() and (psf_3d >= 0.0).all()


def test_group7_2_symmetric_fourier_pupil_pooling_log_var_t1_ood_streaming_parity_and_cube(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 7.2: 24.05M params, 90-deg Fourier symmetry, pupil-overlap Zernike pooling, log-var + T=1 stability, OOD clamping, O(P) query_filter_psf, parity hook, and FoV cube streaming."""
    import warnings

    from ultimate_project.models import (
        ExposureConfig,
        ExposureMemory,
        PSFReconstructionTransformer,
        VeranFieldPSFDecoder,
    )
    import ultimate_project.models.psfr as psfr_mod

    # 1. Production Subaru 256x256 parameter count (< 24,048,000), 90-deg Fourier symmetry & pupil-overlap Zernike pooling
    c256 = (torch.arange(256, dtype=torch.float64) + 0.5 - 128.0) / 128.0
    yy, xx = torch.meshgrid(c256, c256, indexing="ij")
    rr = torch.hypot(yy, xx)
    subaru = ((rr <= 1.0) & (rr >= (2.59767 / SUBARU_DIAMETER_M))).to(torch.float32)

    cfg_prod = ExposureConfig(
        dim=256, decoder_dim=192, heads=8, psf_depth=3, num_registers=16, psf_head="veran_otf"
    )
    m_prod = PSFReconstructionTransformer(subaru, cfg_prod)
    n_prod = sum(p.numel() for p in m_prod.parameters())
    assert n_prod == 24047406 and n_prod < 24048000
    dec_prod = m_prod.psf_decoder
    assert isinstance(dec_prod, VeranFieldPSFDecoder)
    assert dec_prod.uncert_head.in_features == 2 * 192 + 6
    assert dec_prod.uncert_head.out_features == 29

    # Strict coarse-grid Nyquist exclusion -> exact 90-deg symmetry of selected Fourier mode set (kx_g < 40 & |ky_g| < 40)
    ky_int = torch.fft.fftfreq(dec_prod.coarse_h, dtype=torch.float64) * float(dec_prod.coarse_h)
    kx_int = torch.fft.rfftfreq(dec_prod.coarse_w, dtype=torch.float64) * float(dec_prod.coarse_w)
    sel_ky = [int(round(float(ky_int[r].item()))) for r in dec_prod._fourier_src_rows.tolist()]
    sel_kx = [int(round(float(kx_int[c].item()))) for c in dec_prod._fourier_src_cols.tolist()]
    assert max(abs(k) for k in sel_ky) < dec_prod.coarse_h // 2
    assert max(sel_kx) < dec_prod.coarse_w // 2
    # Full Hermitian mode set is invariant under 90-degree rotation (ky, kx) -> (kx, -ky)
    full_modes: set[tuple[int, int]] = set()
    for ky_v, kx_v in zip(sel_ky, sel_kx):
        full_modes.add((ky_v, kx_v))
        full_modes.add((-ky_v, -kx_v))
    rot90_modes = {(kx_v, -ky_v) for (ky_v, kx_v) in full_modes}
    assert full_modes == rot90_modes

    # Pupil-overlap Zernike pooling: empty corner patches have weight 0.0 -> perturbing them leaves z_coeffs identical!
    pool_w = dec_prod._spatial_pool_weights.reshape(dec_prod.query_grid, dec_prod.query_grid)
    assert math.isclose(float(pool_w.sum().item()), 1.0, abs_tol=1e-6)
    zero_corners = (pool_w == 0.0).reshape(-1)
    assert int(zero_corners.sum().item()) >= 4
    with torch.no_grad():
        sp_a = torch.randn((1, 1, 1, dec_prod.num_spatial_tokens, 192))
        sp_b = sp_a.clone()
        sp_b[..., zero_corners, :] += 50.0
        _, z_a, _ = dec_prod.predict_coherent_phase(sp_a, return_modes=True)
        _, z_b, _ = dec_prod.predict_coherent_phase(sp_b, return_modes=True)
        assert torch.allclose(z_a, z_b, atol=1e-6)

    # 2. Scale-preserving log-variance seeing sensitivity, T=1 stability, and OOD radial clamping + UserWarning
    torch.manual_seed(702)
    pupil32 = _circular_pupil(32, device=torch.device("cpu"), dtype=torch.float32)
    cfg32 = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=6,
        command_tokens=3,
        dim=24,
        decoder_dim=16,
        heads=2,
        encoder_pairs=1,
        phase_depth=1,
        psf_depth=2,
        frame_chunk=4,
        otf_frame_chunk=2,
        stamp=16,
        fft_size=64,
        psf_head="veran_otf",
    )
    m32 = PSFReconstructionTransformer(pupil32, cfg32).train()
    dec32 = m32.psf_decoder
    assert isinstance(dec32, VeranFieldPSFDecoder)
    xy_in = torch.tensor([[[0.0, 0.0], [4.0, -3.0]]], dtype=torch.float32)

    # Scaling temporal jitter variance 1x -> 4x strictly changes D_sigma2 (RMSNorm alone would erase this!)
    u_base = torch.randn((1, 1, 2, 16))
    u_jit = torch.randn((1, 8, 2, 16))
    u_jit = u_jit - u_jit.mean(dim=1, keepdim=True)
    with torch.no_grad():
        d_1x = dec32.predict_uncertainty_structure_function(u_base + 0.1 * u_jit, xy_in)
        d_4x = dec32.predict_uncertainty_structure_function(u_base + 0.4 * u_jit, xy_in)
        d_16x = dec32.predict_uncertainty_structure_function(u_base + 1.6 * u_jit, xy_in)
    assert (d_4x - d_1x).abs().max().item() > 1e-4
    assert (d_16x - d_4x).abs().max().item() > 1e-4

    # T = 1 stability: zero temporal-dispersion channels cleanly AND keep uncert_std_norm.weight.grad == 0 (not None)
    m32.zero_grad(set_to_none=True)
    u_t1 = u_base.clone().requires_grad_(True)
    d_t1 = dec32.predict_uncertainty_structure_function(u_t1, xy_in)
    assert torch.isfinite(d_t1).all() and (d_t1 >= 0.0).all()
    d_t1.sum().backward()
    assert dec32.uncert_std_norm.weight.grad is not None
    assert torch.equal(dec32.uncert_std_norm.weight.grad, torch.zeros_like(dec32.uncert_std_norm.weight))

    # Square-FoV L_inf radial ray clamping & UserWarning:
    # (a) in-domain square corners [[9.0, 8.0], [-10.5, 10.5]] emit ZERO UserWarnings
    dec32.eval()
    xy_corners = torch.tensor([[[9.0, 8.0], [-10.5, 10.5]]], dtype=torch.float32)
    with torch.no_grad():
        with warnings.catch_warnings(record=True) as corner_warns:
            warnings.simplefilter("always")
            _ = dec32._build_field_query_tokens(xy_corners, torch.float32)
            _ = dec32.predict_uncertainty_structure_function(u_base + 0.2 * u_jit, xy_corners)
        assert [w for w in corner_warns if issubclass(w.category, UserWarning)] == []

        # (b) out-of-domain [[27.0, 0.0], [21.0, -14.0]] emits UserWarning and matches radially clamped [[10.5, 0.0], [10.5, -7.0]]
        xy_boundary = torch.tensor([[[10.5, 0.0], [10.5, -7.0]]], dtype=torch.float32)
        xy_ood = torch.tensor([[[27.0, 0.0], [21.0, -14.0]]], dtype=torch.float32)
        d_bound = dec32.predict_uncertainty_structure_function(u_base + 0.2 * u_jit, xy_boundary)
        with pytest.warns(UserWarning, match="out-of-domain"):
            d_ood = dec32.predict_uncertainty_structure_function(u_base + 0.2 * u_jit, xy_ood)
        assert torch.allclose(d_ood, d_bound, atol=1e-6)

    # 3. O(P) streamed VeranFieldPSFDecoder.query_filter_psf with 300-row filter + Ciddor DAR + inline parity hook
    frames = torch.rand((1, 4, 28, 28), dtype=torch.float32)
    cmds = torch.randn((1, 4, cfg32.modes), dtype=torch.float32)
    with torch.no_grad():
        mem = m32.encode(frames, cmds)

        wl_300 = torch.linspace(1490.0, 1780.0, 300, dtype=torch.float32)
        tr_300 = torch.exp(-0.5 * ((wl_300 - 1635.0) / 80.0).square())
        sf_300 = SpectralFilter.from_throughput(
            wl_300, tr_300, pixel_scale_mas=20.57, zenith_angle_deg=48.84, parallactic_angle_deg=25.0
        )
        seen_return_nodes: list[tuple[bool, int]] = []
        orig_cheb = psfr_mod.de_tilted_chebyshev_coherent_otf

        def _spy_cheb(*args, **kwargs):
            res = orig_cheb(*args, **kwargs)
            if kwargs.get("return_nodes"):
                seen_return_nodes.append((True, int(res[0].shape[-3])))
            return res

        monkeypatch.setattr(psfr_mod, "de_tilted_chebyshev_coherent_otf", _spy_cheb)
        psf_300 = m32.query_filter_psf(mem, xy_in, sf_300)
        monkeypatch.setattr(psfr_mod, "de_tilted_chebyshev_coherent_otf", orig_cheb)
        assert seen_return_nodes == [(True, 6)]  # O(P=6) nodes for M=300!
        assert psf_300.shape == (1, 2, 16, 16)
        assert torch.isfinite(psf_300).all() and (psf_300 >= 0.0).all()
        assert (psf_300.sum(dim=(-2, -1)) <= 1.0 + 1e-5).all()

        # Verify DAR + Chebyshev streaming parity against explicit monochromatic slices at fixed scale & DAR
        sf_h7 = canonical_h_filter(7, pixel_scale_mas=20.57, zenith_angle_deg=48.84, parallactic_angle_deg=25.0)
        psf_h7 = m32.query_filter_psf(mem, xy_in, sf_h7)
        dar_y, dar_x = sf_h7.dar_shifts_px(pupil_diameter_px=32, fft_size=64, dtype=torch.float64)
        gammas_h7 = sf_h7.zoom_factors(pupil_diameter_px=32, fft_size=64, dtype=torch.float64)
        sp_t, sm_t = dec32.decode_field_latents(mem, xy_in)
        d_s2 = dec32.predict_uncertainty_structure_function(sm_t, xy_in)
        ph_bqt = dec32.predict_coherent_phase(sp_t.transpose(1, 2))
        psf_h7_exact = torch.zeros_like(psf_h7)
        for m_i in range(sf_h7.num_wavelengths):
            lam_i = float(sf_h7.wavelengths_nm[m_i].item())
            r_c = coherent_pupil_lag_otf(ph_bqt, dec32.pupil, lam_i, ref_nm=cfg32.ref_nm, n_fft=64, frame_chunk=2)
            r_u = uncertainty_pupil_lag_otf(d_s2, lam_i, ref_nm=cfg32.ref_nm)
            psf_i = separable_matrix_dtft(
                r_c * r_u,
                16,
                64,
                gamma=float(gammas_h7[m_i].item()),
                shift_y_px=float(dar_y[m_i].item()),
                shift_x_px=float(dar_x[m_i].item()),
                pixel_integration=True,
            )
            psf_h7_exact = psf_h7_exact + sf_h7.weights[m_i] * psf_i
        assert torch.allclose(psf_h7, psf_h7_exact, atol=1e-5)

    # 4. Inline parity hook (return_veran_parity_aux=True): zero extra decode_field_latents passes + gradients flow
    m32.train()
    q_jk = torch.tensor([[[0.0, 0.0, 1250.0], [0.0, 0.0, 2200.0], [4.0, -3.0, 1250.0]]], dtype=torch.float32)
    decode_calls = [0]
    orig_decode = VeranFieldPSFDecoder.decode_field_latents

    def _spy_dec(self_d, *args, **kwargs):
        decode_calls[0] += 1
        return orig_decode(self_d, *args, **kwargs)

    monkeypatch.setattr(VeranFieldPSFDecoder, "decode_field_latents", _spy_dec)
    out_plain = m32(frames, cmds, q_jk)
    calls_plain = decode_calls[0]
    decode_calls[0] = 0
    out_aux = m32(frames, cmds, q_jk, return_veran_parity_aux=True)
    calls_aux = decode_calls[0]
    monkeypatch.setattr(VeranFieldPSFDecoder, "decode_field_latents", orig_decode)

    assert calls_aux == calls_plain  # zero extra forward passes!
    assert torch.allclose(out_aux["psf"], out_plain["psf"], atol=1e-7)
    aux = out_aux["veran_parity_aux"]
    assert aux is not None
    assert aux["on_axis_phase"].shape == (1, 4, 32, 32)
    assert aux["on_axis_batch_idx"].tolist() == [0]
    assert aux["unique_xy"].shape == (1, 2, 2)
    assert aux["z_coeffs"].shape == (1, 2, 4, dec32.num_zernike_modes)
    assert aux["fourier_modes"].dtype == torch.float32
    assert aux["fourier_modes"].shape == (1, 2, 4, 2 * dec32.num_fourier_modes)
    # Parseval check: ||fourier_modes||_2^2 matches mean-square padded Fourier phase variance (rad^2)
    with torch.no_grad():
        mem_p = m32.encode(frames, cmds)
        sp_p, _ = dec32.decode_field_latents(mem_p, aux["unique_xy"])
        _, _, sel_p = dec32.predict_coherent_phase(sp_p.transpose(1, 2), return_modes=True)
        spec_pad_p = torch.zeros(
            (*sel_p.shape[:-1], dec32.h_pad, dec32.w_pad // 2 + 1), dtype=torch.complex64
        )
        spec_pad_p[..., dec32._fourier_dst_rows, dec32._fourier_dst_cols] = sel_p
        if dec32._fourier_zero_x_idx.numel() > 0:
            spec_pad_p[..., dec32._fourier_dst_conj_rows, 0] = sel_p[..., dec32._fourier_zero_x_idx].conj()
        ph_pad_p = torch.fft.irfft2(spec_pad_p, s=(dec32.h_pad, dec32.w_pad), norm="ortho")
        pad_var = ph_pad_p.square().mean(dim=(-2, -1))
        mode_var = aux["fourier_modes"].detach().square().sum(dim=-1)
        assert torch.allclose(mode_var, pad_var, rtol=1e-5, atol=1e-6)
    m32.zero_grad(set_to_none=True)
    (
        aux["on_axis_phase"].square().mean()
        + aux["z_coeffs"].square().mean()
        + aux["fourier_modes"].square().mean()
    ).backward()
    assert dec32.zernike_head.weight.grad is not None and dec32.zernike_head.weight.grad.abs().max().item() > 0.0
    assert dec32.patch_head.weight.grad is not None and dec32.patch_head.weight.grad.abs().max().item() > 0.0

    # 5. accumulate_long_exposure_psf_cube: O(1) lazy streaming with per-window (weight, zenith, PA) + Kahan parity
    m32.eval()
    sf_base = canonical_h_filter(5, pixel_scale_mas=20.57)
    raw_windows = [
        {"frames": torch.rand((1, 4, 28, 28)), "commands": torch.randn((1, 4, cfg32.modes)), "weight": 0.5, "zenith_angle_deg": 20.0, "parallactic_angle_deg": 10.0},
        {"frames": torch.rand((1, 4, 28, 28)), "commands": torch.randn((1, 4, cfg32.modes)), "weight": 1.5, "zenith_angle_deg": 45.0, "parallactic_angle_deg": 35.0},
        {"frames": torch.rand((1, 4, 28, 28)), "commands": torch.randn((1, 4, cfg32.modes)), "weight": 2.0, "zenith_angle_deg": 55.0, "parallactic_angle_deg": 60.0},
    ]

    with torch.no_grad():
        # Reference explicit float64 weighted average
        ref_sum = torch.zeros((1, 2, 16, 16), dtype=torch.float64)
        w_sum = 0.0
        mem_windows: list[dict[str, object]] = []
        for win in raw_windows:
            mem_w = m32.encode(win["frames"], win["commands"])
            sf_w = canonical_h_filter(
                5,
                pixel_scale_mas=20.57,
                zenith_angle_deg=float(win["zenith_angle_deg"]),
                parallactic_angle_deg=float(win["parallactic_angle_deg"]),
            )
            psf_w = m32.query_filter_psf(mem_w, xy_in, sf_w)
            ref_sum = ref_sum + float(win["weight"]) * psf_w.double()
            w_sum += float(win["weight"])
            mem_windows.append(
                {
                    "memory": mem_w,
                    "weight": win["weight"],
                    "zenith_angle_deg": win["zenith_angle_deg"],
                    "parallactic_angle_deg": win["parallactic_angle_deg"],
                }
            )
        expected_cube = (ref_sum / w_sum).float()

        # Streamed via one-shot generators (proves O(1) lazy consumption!)
        cube_model = m32.accumulate_long_exposure_psf_cube((w for w in raw_windows), xy_in, sf_base)
        cube_dec = dec32.accumulate_long_exposure_psf_cube((w for w in mem_windows), xy_in, sf_base)
        assert cube_model.dtype == torch.float32 and cube_dec.dtype == torch.float32
        assert torch.allclose(cube_model, expected_cube, atol=1e-6)
        assert torch.allclose(cube_dec, expected_cube, atol=1e-6)

        # Verify Kahan float32 accumulator path matches float64 within atol=1e-6
        kahan_acc = psfr_mod._WeightedPSFCubeAccumulator(torch.device("cpu"))
        kahan_acc.use_kahan = True
        for win, mwin in zip(raw_windows, mem_windows):
            sf_w = canonical_h_filter(
                5,
                pixel_scale_mas=20.57,
                zenith_angle_deg=float(win["zenith_angle_deg"]),
                parallactic_angle_deg=float(win["parallactic_angle_deg"]),
            )
            kahan_acc.add(dec32.query_filter_psf(mwin["memory"], xy_in, sf_w), float(win["weight"]))
        assert torch.allclose(kahan_acc.finalize(), expected_cube, atol=1e-6)

        # pixel_softmax strictly rejects accumulate_long_exposure_psf_cube (veran_otf-only contract)
        cfg_px = ExposureConfig(
            frame_size=28, patch_grid=4, modes=6, command_tokens=3, dim=24, decoder_dim=16, heads=2,
            encoder_pairs=1, phase_depth=1, psf_depth=1, frame_chunk=2, stamp=16, fft_size=64, psf_head="pixel_softmax",
        )
        m_px = PSFReconstructionTransformer(pupil32, cfg_px).eval()
        assert not hasattr(m_px.psf_decoder, "accumulate_long_exposure_psf_cube")
        with pytest.raises(ValueError, match="veran_otf"):
            m_px.accumulate_long_exposure_psf_cube((w for w in raw_windows), xy_in, sf_base)


@pytest.mark.parametrize("device", _available_devices())
def test_chebyshev_gt_polychromatic_parity_broadband_and_200plus_filter_curves(
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify O(P) Chebyshev integrated_polychromatic_on_axis_psf matches exact M-slice across J/H/Ks and 200+ curves."""
    from ultimate_project.training.psfr_losses import psf_hellinger_flux_losses

    cfg = _OpticalCfg(fft_size=512, stamp=128, ref_nm=1250.0, frame_chunk=2)
    pupil = _circular_pupil(256, device=device, dtype=torch.float32)
    illum = pupil > 0

    # Construct [1, T=4, 256, 256] 1250 nm rad turbulent speckles (> 0.6 rad RMS) plus tip/tilt
    gen = torch.Generator(device="cpu").manual_seed(2026)
    t_steps = 4
    coords = torch.linspace(-1.0, 1.0, 256, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    phase_frames = []
    for t_i in range(t_steps):
        ph = torch.zeros((256, 256), dtype=torch.float32)
        for kx, ky in ((1, 0), (0, 1), (2, 1), (-1, 2), (3, -2), (4, 3), (-5, 2)):
            amp = float(torch.randn((), generator=gen).item()) * 0.45
            ang = float(torch.rand((), generator=gen).item()) * 2.0 * math.pi
            ph = ph + amp * torch.cos(math.pi * (kx * xx + ky * yy) + ang)
        ph = ph + (0.9 + 0.15 * t_i) * xx - (0.6 - 0.1 * t_i) * yy
        phase_frames.append(ph)
    phase_gt = torch.stack(phase_frames, dim=0).unsqueeze(0).to(device=device)
    phase_gt = phase_gt * illum.to(dtype=torch.float32)

    # Confirm > 0.6 rad turbulent RMS over illuminated pupil
    illum_vals = phase_gt[0][:, illum]
    rms_rad = float((illum_vals - illum_vals.mean(dim=-1, keepdim=True)).square().mean().sqrt().item())
    assert rms_rad > 0.6

    # Per-frame arbitrary piston offsets for piston invariance audit
    piston_offsets = torch.tensor([3.7, -8.25, 11.4, -2.1], device=device, dtype=torch.float32)[:, None, None]
    phase_piston = (phase_gt + piston_offsets) * illum.to(dtype=torch.float32)

    # Build 11-slice canonical J/H/Ks + 200+-slice broadband (241) and narrowband (211) custom filter curves
    wl_broad = np.linspace(1170.0, 1330.0, 241, dtype=np.float64)
    tr_broad = np.exp(-0.5 * ((wl_broad - 1250.0) / 45.0) ** 2)
    filt_broad_241 = SpectralFilter.from_throughput(
        wl_broad, tr_broad, diameter_m=SUBARU_DIAMETER_M, name="BroadJ_241"
    )

    wl_narrow = np.linspace(1620.0, 1668.0, 211, dtype=np.float64)
    tr_narrow = np.exp(-0.5 * ((wl_narrow - 1644.0) / 8.0) ** 2)
    filt_narrow_211 = SpectralFilter.from_throughput(
        wl_narrow,
        tr_narrow,
        pixel_scale_mas=52.77,
        diameter_m=SUBARU_DIAMETER_M,
        name="FeII_211_52mas",
    )

    filters = [
        ("J", canonical_j_filter(num_wavelengths=11, diameter_m=SUBARU_DIAMETER_M)),
        ("H", canonical_h_filter(num_wavelengths=11, diameter_m=SUBARU_DIAMETER_M)),
        ("Ks", canonical_ks_filter(num_wavelengths=11, diameter_m=SUBARU_DIAMETER_M)),
        ("BroadJ_241", filt_broad_241),
        ("FeII_211_52mas", filt_narrow_211),
    ]

    orig_coh = poly_mod.coherent_pupil_lag_otf
    with torch.no_grad():
        for fname, filt in filters:
            called_nodes: list[int] = []

            def _spy_coh(*c_args: object, **c_kwargs: object) -> object:
                wl_arg = c_args[2] if len(c_args) >= 3 else c_kwargs["wavelength_nm"]
                n_wl = int(wl_arg.numel()) if torch.is_tensor(wl_arg) else 1
                called_nodes.append(n_wl)
                return orig_coh(*c_args, **c_kwargs)  # type: ignore[arg-type]

            monkeypatch.setattr(poly_mod, "coherent_pupil_lag_otf", _spy_coh)
            gt_cheb_b = integrated_polychromatic_on_axis_psf(phase_gt, pupil, filt, cfg, use_chebyshev=True)
            monkeypatch.setattr(poly_mod, "coherent_pupil_lag_otf", orig_coh)

            # Strictly O(P) < M Chebyshev coherent OTF nodes
            assert len(called_nodes) == 1 and called_nodes[0] < filt.num_wavelengths

            gt_exact_b = integrated_polychromatic_on_axis_psf(phase_gt, pupil, filt, cfg, use_chebyshev=False)
            gt_cheb_piston_b = integrated_polychromatic_on_axis_psf(
                phase_piston, pupil, filt, cfg, use_chebyshev=True
            )
            gt_cheb = gt_cheb_b[0]
            gt_exact = gt_exact_b[0]
            gt_cheb_piston = gt_cheb_piston_b[0]

            assert torch.isfinite(gt_cheb).all(), f"{fname}: non-finite Chebyshev stamp"
            assert (gt_cheb >= 0.0).all(), f"{fname}: negative Chebyshev pixels"

            flux = float(gt_cheb.cpu().double().sum().item())
            assert flux <= 1.0 + 1e-5, f"{fname}: Parseval crop flux {flux} > 1 + 1e-5"

            max_abs = float((gt_cheb - gt_exact).abs().max().item())
            assert max_abs <= 1e-5, f"{fname}: Chebyshev vs exact max_abs={max_abs} > 1e-5"

            h_sq, _ = psf_hellinger_flux_losses(gt_cheb_b, gt_exact_b)
            assert float(h_sq.item()) < 1e-6, f"{fname}: Chebyshev vs exact H^2={float(h_sq.item())} >= 1e-6"

            piston_diff = float((gt_cheb - gt_cheb_piston).abs().max().item())
            assert piston_diff <= 1e-6, f"{fname}: piston invariance diff={piston_diff} > 1e-6"

            # Verify IEEE float64 Hellinger distance sqrt(H^2) < 1e-6 on non-MPS devices for canonical J/H/Ks
            if device.type != "mps" and filt.num_wavelengths <= 11:
                gt_c64 = integrated_polychromatic_on_axis_psf(
                    phase_gt.double(), pupil.double(), filt, cfg, use_chebyshev=True
                )[0]
                gt_e64 = integrated_polychromatic_on_axis_psf(
                    phase_gt.double(), pupil.double(), filt, cfg, use_chebyshev=False
                )[0]
                p64 = gt_c64 / gt_c64.sum()
                q64 = gt_e64 / gt_e64.sum()
                hell64 = float(torch.sqrt(0.5 * (p64.sqrt() - q64.sqrt()).square().sum()).item())
                assert hell64 < 1e-6, f"{fname}: float64 Chebyshev Hellinger={hell64} >= 1e-6"


def test_fit_exposure_mean_tilt_ignores_sub_1e6_dust_pixels() -> None:
    """fit_exposure_mean_tilt masks on pupil > 1e-6 so 2.27e-13 roundoff dust cannot corrupt tilt fits."""
    pupil = _circular_pupil(64, device=torch.device("cpu"), dtype=torch.float32)
    pupil_dust = pupil.clone()
    pupil_dust[0, 0] = 2.27e-13
    pupil_dust[0, 63] = 5.0e-7

    rows = torch.arange(64, dtype=torch.float32) - 32.0
    cols = torch.arange(64, dtype=torch.float32) - 32.0
    g_y_true, g_x_true = -0.25, 0.40
    phase = (g_y_true * rows[:, None] + g_x_true * cols[None, :])[None, None].expand(1, 3, 64, 64).clone()
    phase[:, :, 0, 0] = 1e6
    phase[:, :, 0, 63] = -1e6

    g_y_clean, g_x_clean, tilde_clean = fit_exposure_mean_tilt(phase, pupil)
    g_y_dust, g_x_dust, tilde_dust = fit_exposure_mean_tilt(phase, pupil_dust)
    assert torch.allclose(g_y_dust, g_y_clean, atol=1e-7)
    assert torch.allclose(g_x_dust, g_x_clean, atol=1e-7)
    assert math.isclose(float(g_y_dust.item()), g_y_true, abs_tol=1e-5)
    assert math.isclose(float(g_x_dust.item()), g_x_true, abs_tol=1e-5)
    assert float(tilde_dust[:, :, 0, 0].abs().max().item()) == 0.0
    assert float(tilde_dust[:, :, 0, 63].abs().max().item()) == 0.0


def test_unclamped_bochner_dtft_preclamp_d_sigma2_and_otf_realizability() -> None:
    """Verify pre-clamp D_sigma2 >= -1e-6, OTF realizability axioms, and unclamped Matrix DTFT >= -1e-6."""
    pupil_side, n_fft, stamp = 64, 128, 32
    pupil = _circular_pupil(pupil_side, device=torch.device("cpu"), dtype=torch.float32)
    radial_templates, angular_harmonics = build_compact_hann_psd_templates(
        n_fft, num_rings=6, device="cpu", dtype=torch.float32
    )

    gen = torch.Generator(device="cpu").manual_seed(2027)
    phase = 0.8 * torch.randn((2, 6, pupil_side, pupil_side), generator=gen, dtype=torch.float32)
    logits = 4.0 * torch.randn((2, uncertainty_logit_dim(6)), generator=gen, dtype=torch.float32)

    # 1. Pre-clamp D_sigma2 >= -1e-6 (directly from ifft2(PSD) + Cholesky without .clamp_min(0.0))
    d_tt = cholesky_tip_tilt_structure_function(logits[..., :3], (pupil_side, pupil_side), softplus_bias=-3.0)
    psd_hann = compact_hann_psd_from_logits(logits[..., 3:], radial_templates, angular_harmonics, softplus_bias=-3.0)
    b_full = torch.fft.fftshift(torch.fft.ifft2(psd_hann).real, dim=(-2, -1))
    c_mid = n_fft // 2
    b_crop = b_full[..., c_mid - (pupil_side - 1) : c_mid + pupil_side, c_mid - (pupil_side - 1) : c_mid + pupil_side]
    b_center = b_crop[..., pupil_side - 1 : pupil_side, pupil_side - 1 : pupil_side]
    d_hann_unclamped = 2.0 * (b_center - b_crop)
    d_total_unclamped = d_tt + d_hann_unclamped
    assert float(d_total_unclamped.min().item()) >= -1e-6

    d_sigma2 = uncertainty_structure_function_from_logits(
        logits, (pupil_side, pupil_side), radial_templates, angular_harmonics, softplus_bias=-3.0
    )
    assert bool((d_sigma2 >= 0.0).all().item())
    assert torch.allclose(d_sigma2, d_total_unclamped.clamp_min(0.0), atol=1e-5)

    # 2. OTF realizability: R(0,0)==1, |R(ell)| <= R(0,0), Hermitian R(-ell)==conj(R(ell)), 2D/lambda support,
    #    and UNCLAMPED Matrix DTFT raw intensity >= -1e-6 (not relying on .clamp_min(0.0)).
    lag_len = 2 * pupil_side - 1
    center = pupil_side - 1
    lag_coords = torch.arange(lag_len, dtype=torch.float32) - float(center)
    outside_disk = torch.hypot(lag_coords[None, :], lag_coords[:, None]) > float(pupil_side - 1)

    for lam_nm in (900.0, 1250.0, 1650.0, 2200.0):
        r_coh = coherent_pupil_lag_otf(phase, pupil, lam_nm, ref_nm=1250.0, n_fft=n_fft, frame_chunk=2)
        r_unc = uncertainty_pupil_lag_otf(d_sigma2, lam_nm, ref_nm=1250.0)
        r_total = r_coh * r_unc

        for r_mat in (r_coh, r_total):
            c0 = r_mat[:, center, center]
            assert torch.allclose(c0.real, torch.ones_like(c0.real), atol=1e-6)
            assert torch.allclose(c0.imag, torch.zeros_like(c0.imag), atol=1e-6)
            assert float((r_mat.abs() - c0.real[:, None, None]).max().item()) <= 1e-6
            assert torch.allclose(torch.flip(r_mat, dims=(-2, -1)), r_mat.conj(), atol=1e-6)
            assert float(r_mat[:, outside_disk].abs().max().item()) < 1e-6

        assert torch.allclose(r_unc[:, center, center], torch.ones_like(r_unc[:, center, center]), atol=1e-6)

        # Evaluate raw UNCLAMPED Matrix DTFT directly from build_dtft_matrices
        for gamma_val, px_int in ((1.0, False), (1.35, True)):
            c_mat, s_mat = build_dtft_matrices(
                lag_len, stamp, n_fft, gamma=gamma_val, pixel_integration=px_int, device="cpu", dtype=torch.float32
            )
            a_mat = r_total.real
            b_mat = r_total.imag
            re_y = _ieee_fp32_matmul(c_mat, a_mat) + _ieee_fp32_matmul(s_mat, b_mat)
            im_y = _ieee_fp32_matmul(c_mat, b_mat) - _ieee_fp32_matmul(s_mat, a_mat)
            raw_dtft = ((gamma_val * gamma_val) / float(n_fft * n_fft)) * (
                _ieee_fp32_matmul(re_y, c_mat.T) + _ieee_fp32_matmul(im_y, s_mat.T)
            )
            assert float(raw_dtft.min().item()) >= -1e-6


def _build_windshake_phase(
    pupil_side: int,
    n_fft: int,
    shake_px: float,
    seed: int = 414,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct [2, 4, pupil_side, pupil_side] turbulent phase with zero-mean [+shake, -shake, +shake, -shake] windshake."""
    pupil = _circular_pupil(pupil_side, device=torch.device("cpu"), dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((2, 4, pupil_side, pupil_side), generator=gen, dtype=torch.float32)
    freqs = torch.fft.fftfreq(pupil_side, dtype=torch.float32) * float(pupil_side)
    ky, kx = torch.meshgrid(freqs, freqs, indexing="ij")
    kr = torch.hypot(ky, kx).clamp_min(1.0)
    spec = kr.pow(-11.0 / 6.0)
    spec[0, 0] = 0.0
    turb = torch.fft.ifft2(torch.fft.fft2(noise) * spec).real
    mask = pupil > 1e-6
    t_mean = (turb * mask).sum(dim=(-2, -1), keepdim=True) / mask.sum()
    t_std = (((turb - t_mean).square() * mask).sum(dim=(-2, -1), keepdim=True) / mask.sum()).sqrt()
    turb = (turb - t_mean) / t_std * 0.85

    cols = torch.arange(pupil_side, dtype=torch.float32) - 0.5 * float(pupil_side)
    g_shake = 2.0 * math.pi * shake_px / float(n_fft)
    signs = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float32)[None, :, None, None]
    shake = signs * (g_shake * cols[None, None, None, :])
    return pupil, (turb + shake) * mask.to(torch.float32)


def test_chebyshev_zero_mean_windshake_parity_and_batch_invariance() -> None:
    """Zero-mean [+10 px, -10 px, +10 px, -10 px] temporal windshake maintains Chebyshev parity and batch invariance."""
    from ultimate_project.training.psfr_losses import psf_hellinger_flux_losses

    pupil_side, n_fft, stamp = 256, 512, 128
    pupil, phase = _build_windshake_phase(pupil_side, n_fft, shake_px=10.0)
    cfg = _OpticalCfg(fft_size=n_fft, stamp=stamp, ref_nm=1250.0, frame_chunk=2)
    h_filter = canonical_h_filter(num_wavelengths=11)

    psf_cheb = integrated_polychromatic_on_axis_psf(phase, pupil, h_filter, cfg, use_chebyshev=True)
    psf_exact = integrated_polychromatic_on_axis_psf(phase, pupil, h_filter, cfg, use_chebyshev=False)
    assert float((psf_cheb - psf_exact).abs().max().item()) <= 1e-5
    h_sq, _ = psf_hellinger_flux_losses(psf_cheb, psf_exact)
    assert float(h_sq.item()) < 1e-6

    # Single-item vs co-batched batch invariance (atol=1e-7)
    psf_single_0 = integrated_polychromatic_on_axis_psf(phase[:1], pupil, h_filter, cfg, use_chebyshev=True)
    psf_single_1 = integrated_polychromatic_on_axis_psf(phase[1:2], pupil, h_filter, cfg, use_chebyshev=True)
    assert torch.allclose(psf_cheb[:1], psf_single_0, atol=1e-7)
    assert torch.allclose(psf_cheb[1:2], psf_single_1, atol=1e-7)


@pytest.mark.xfail(
    reason="Documented static-P Chebyshev limitation: zero-mean +-24 px windshake exceeds 1e-5 max_abs with P=ceil(2.5+25*delta_s).",
    strict=True,
)
def test_chebyshev_extreme_windshake_24px_static_node_limitation() -> None:
    """Documents the known static-node-count P boundary under extreme +-24 px zero-mean windshake."""
    pupil_side, n_fft, stamp = 256, 512, 128
    pupil, phase = _build_windshake_phase(pupil_side, n_fft, shake_px=24.0)
    cfg = _OpticalCfg(fft_size=n_fft, stamp=stamp, ref_nm=1250.0, frame_chunk=2)
    h_filter = canonical_h_filter(num_wavelengths=11)

    psf_cheb = integrated_polychromatic_on_axis_psf(phase[:1], pupil, h_filter, cfg, use_chebyshev=True)
    psf_exact = integrated_polychromatic_on_axis_psf(phase[:1], pupil, h_filter, cfg, use_chebyshev=False)
    assert float((psf_cheb - psf_exact).abs().max().item()) <= 1e-5


@pytest.mark.parametrize("device", _available_devices())
def test_dyadic_octave_hann_partition_of_unity_medians_and_v1_invariance(
    device: torch.device,
) -> None:
    """Task 1.2 (a, b): 9-ring 1/k^2 dyadic-octave templates satisfy log-Hann partition of unity, 2*mean==1, DC==0, DFT symmetry, and 0.5*2^r medians."""
    # Input validation guards
    for bad_n in (0, 1, -4, True):
        with pytest.raises(ValueError):
            build_dyadic_octave_hann_psd_templates(bad_n, num_rings=9)  # type: ignore[arg-type]
    for bad_r in (0, -1, True):
        with pytest.raises(ValueError):
            build_dyadic_octave_hann_psd_templates(64, num_rings=bad_r)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            all_anisotropic_uncertainty_logit_dim(bad_r)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dtype"):
        build_dyadic_octave_hann_psd_templates(64, num_rings=9, dtype=torch.float16)
    if device.type == "mps":
        with pytest.raises(ValueError, match="MPS"):
            build_dyadic_octave_hann_psd_templates(64, num_rings=9, device=device, dtype=torch.float64)

    assert all_anisotropic_uncertainty_logit_dim() == 48
    assert all_anisotropic_uncertainty_logit_dim(9) == 48
    assert all_anisotropic_uncertainty_logit_dim(1) == 8
    # v1 logit dim and 6-ring k^(-11/3) Ring-4 (< 32 cycles/D) median remain untouched
    assert uncertainty_logit_dim(6) == 29

    n_fft, num_rings = 512, 9
    dtypes = [torch.float32] if device.type == "mps" else [torch.float32, torch.float64]
    for dtype in dtypes:
        radial_templates, angular_harmonics = build_dyadic_octave_hann_psd_templates(
            n_fft, num_rings=num_rings, device=device, dtype=dtype
        )
        assert radial_templates.shape == (num_rings, n_fft, n_fft)
        assert angular_harmonics.shape == (4, n_fft, n_fft)
        assert radial_templates.device.type == device.type and radial_templates.dtype == dtype
        assert angular_harmonics.device.type == device.type and angular_harmonics.dtype == dtype

        # DC == 0.0 identically and nonnegative radial PSD templates
        assert torch.equal(radial_templates[:, 0, 0], torch.zeros(num_rings, device=device, dtype=dtype))
        assert torch.equal(angular_harmonics[:, 0, 0], torch.zeros(4, device=device, dtype=dtype))
        assert bool((radial_templates >= 0.0).all().item())

        # Unit asymptotic variance: 2.0 * template[r].mean() == 1.0 (atol=1e-6)
        unit_var = 2.0 * radial_templates.mean(dim=(-2, -1))
        assert torch.allclose(unit_var, torch.ones(num_rings, device=device, dtype=dtype), atol=1e-6)

        # Exact DFT reflection symmetry (-k) mod n_fft -> purely real ifft2 autocorrelation
        idx = (-torch.arange(n_fft, device=device)) % n_fft
        assert torch.allclose(radial_templates, radial_templates[:, idx[:, None], idx[None, :]], atol=1e-7)
        assert torch.allclose(angular_harmonics, angular_harmonics[:, idx[:, None], idx[None, :]], atol=1e-7)
        assert float(torch.fft.ifft2(radial_templates).imag.abs().max().item()) < 1e-7

        # Reconstruct unnormalized radial log-Hann windows w_r directly from radial_templates using ONLY
        # the dyadic ring peaks k_r = 2^r (f_r = 0.5 * 2^r cycles/D at row=0, col=2^r) and |k|^(-2) scaling.
        freqs_cpu = torch.fft.fftfreq(n_fft, dtype=torch.float64) * float(n_fft)
        ky_cpu, kx_cpu = torch.meshgrid(freqs_cpu, freqs_cpu, indexing="ij")
        kr_cpu = torch.hypot(ky_cpu, kx_cpu)
        f_cyc_cpu = kr_cpu / 2.0  # physical cycles/D for D = n_fft / 2 = 256 px
        active_cpu = (f_cyc_cpu >= 0.5) & (f_cyc_cpu <= 128.0)
        assert torch.equal(active_cpu, (kr_cpu > 0.0) & (kr_cpu <= 0.5 * float(n_fft)))

        rad_cpu = radial_templates.detach().to(device="cpu", dtype=torch.float64)
        peak_cols = [2**r for r in range(num_rings)]  # cols 1, 2, 4, 8, 16, 32, 64, 128, 256 (|kx| == 2^r)
        peaks = torch.stack([rad_cpu[r, 0, peak_cols[r]] for r in range(num_rings)], dim=0)
        assert bool((peaks > 0.0).all().item())
        k_centers = (2.0 ** torch.arange(num_rings, dtype=torch.float64))[:, None, None]
        unnorm_windows = (rad_cpu / peaks[:, None, None]) * (kr_cpu.unsqueeze(0) / k_centers).square()

        assert float(unnorm_windows.min().item()) >= -1e-7
        assert float(unnorm_windows.max().item()) <= 1.0 + 1e-6
        assert torch.equal(unnorm_windows[:, ~active_cpu], torch.zeros_like(unnorm_windows[:, ~active_cpu]))
        window_sum_active = unnorm_windows.sum(dim=0)[active_cpu]
        assert torch.allclose(window_sum_active, torch.ones_like(window_sum_active), atol=1e-6)

        # Centered radial variance medians within 20% of 0.5 * 2^r cycles/D for r = 0..7
        f_flat = f_cyc_cpu.reshape(-1)
        order = torch.argsort(f_flat)
        f_sorted = f_flat[order]
        for r in range(8):
            weights_r = (rad_cpu[r] / rad_cpu[r].sum()).reshape(-1)[order]
            cdf_r = torch.cumsum(weights_r, dim=0)
            med_idx = int(torch.searchsorted(cdf_r, torch.tensor(0.5, dtype=torch.float64)).item())
            f_med = float(f_sorted[med_idx].item())
            f_target = 0.5 * (2.0**r)
            assert abs(f_med - f_target) / f_target <= 0.20, (
                f"Ring {r} variance median {f_med:.3f} cycles/D exceeds 20% of {f_target:.3f} cycles/D"
            )
        # Outer ring r = 8 is half-sided inside f <= 128 cycles/D (median ~106.5 cycles/D)
        weights_8 = (rad_cpu[8] / rad_cpu[8].sum()).reshape(-1)[order]
        med_8_idx = int(torch.searchsorted(torch.cumsum(weights_8, dim=0), torch.tensor(0.5, dtype=torch.float64)).item())
        f_med_8 = float(f_sorted[med_8_idx].item())
        assert 96.0 < f_med_8 < 128.0

    # Confirm v1 compact_hann_psd_templates Ring 4 still has median ~31.63 < 32.0 cycles/D (100% unchanged)
    v1_rad, _ = build_compact_hann_psd_templates(n_fft, num_rings=6, dtype=torch.float64)
    v1_f_flat = (torch.hypot(*torch.meshgrid(
        torch.fft.fftfreq(n_fft, dtype=torch.float64) * float(n_fft),
        torch.fft.fftfreq(n_fft, dtype=torch.float64) * float(n_fft),
        indexing="ij",
    )) / 2.0).reshape(-1)
    v1_order = torch.argsort(v1_f_flat)
    v1_w4 = (v1_rad[4] / v1_rad[4].sum()).reshape(-1)[v1_order]
    v1_med4 = float(v1_f_flat[v1_order[int(torch.searchsorted(torch.cumsum(v1_w4, dim=0), torch.tensor(0.5, dtype=torch.float64)).item())]].item())
    assert math.isclose(v1_med4, 31.63, abs_tol=0.05)


@pytest.mark.parametrize("device", _available_devices())
def test_all_anisotropic_outer_ring_cos4phi_sin4phi_bochner_and_autograd(
    device: torch.device,
) -> None:
    """Task 1.2 (c): Outer ring r=8 responds to {cos 4phi, sin 4phi}, preserves Bochner D_sigma2>=0 & unclamped DTFT>=-1e-6, and flows finite gradients across float32/float64."""
    pupil_side, n_fft, stamp, num_rings = 64, 128, 32, 9
    n_logits = all_anisotropic_uncertainty_logit_dim(num_rings)
    assert n_logits == 48

    # Reject wrong logit shapes strictly (e.g. v1 isotropic-outer-ring dim 3 + 5*8 + 1 = 44 or v1 R=6 dim 29)
    rad32, ang32 = build_dyadic_octave_hann_psd_templates(n_fft, num_rings=num_rings, device=device, dtype=torch.float32)
    for bad_dim in (29, 44, 47, 49):
        with pytest.raises(ValueError, match="canonical shape"):
            all_anisotropic_uncertainty_structure_function_from_logits(
                torch.zeros((1, bad_dim), device=device, dtype=torch.float32),
                (pupil_side, pupil_side),
                rad32,
                ang32,
            )
    with pytest.raises(ValueError, match="canonical shape"):
        all_anisotropic_hann_psd_from_logits(
            torch.zeros((1, 41), device=device, dtype=torch.float32),
            rad32,
            ang32,
        )

    # Verify outer ring r = 8 {cos 4phi, sin 4phi} response on full N_fft = 512 grid as well
    rad512, ang512 = build_dyadic_octave_hann_psd_templates(512, num_rings=9, device=device, dtype=torch.float32)
    ring_base_512 = torch.zeros((1, 45), device=device, dtype=torch.float32)
    ring_cos4_512 = ring_base_512.clone()
    ring_cos4_512[:, 8 * 5 + 3] = 2.0  # r = 8, cos(4*phi)
    ring_sin4_512 = ring_base_512.clone()
    ring_sin4_512[:, 8 * 5 + 4] = 2.0  # r = 8, sin(4*phi)
    psd_base_512 = all_anisotropic_hann_psd_from_logits(ring_base_512, rad512, ang512)
    psd_cos4_512 = all_anisotropic_hann_psd_from_logits(ring_cos4_512, rad512, ang512)
    psd_sin4_512 = all_anisotropic_hann_psd_from_logits(ring_sin4_512, rad512, ang512)
    assert float((psd_cos4_512 - psd_base_512).abs().max().item()) > 0.0
    assert float((psd_sin4_512 - psd_base_512).abs().max().item()) > 0.0
    # +cos(4*phi) boosts cardinal axis (0, 256) (phi = pi -> cos 4phi = +1) over 45-deg diagonal (181, 181) (cos 4phi = -1)
    assert float(psd_cos4_512[0, 0, 256].item()) > float(psd_base_512[0, 0, 256].item())
    assert float(psd_cos4_512[0, 181, 181].item()) < float(psd_base_512[0, 181, 181].item())

    dtypes = [torch.float32] if device.type == "mps" else [torch.float32, torch.float64]
    for dtype in dtypes:
        pupil = _circular_pupil(pupil_side, device=device, dtype=dtype)
        radial_templates, angular_harmonics = build_dyadic_octave_hann_psd_templates(
            n_fft, num_rings=num_rings, device=device, dtype=dtype
        )

        # 1. Step-0 anti-shielding at zero logits (R = 9)
        zero_logits = torch.zeros((1, n_logits), device=device, dtype=dtype)
        d_zero = all_anisotropic_uncertainty_structure_function_from_logits(
            zero_logits, (pupil_side, pupil_side), radial_templates, angular_harmonics, softplus_bias=-3.0
        )
        assert d_zero.dtype == dtype
        assert bool((d_zero >= 0.0).all().item())
        assert float(d_zero[0, pupil_side - 1, pupil_side - 1].item()) == 0.0
        r_unc_zero = uncertainty_pupil_lag_otf(d_zero, 1250.0, ref_nm=1250.0)
        assert float(r_unc_zero[0, pupil_side - 1, pupil_side - 1].item()) == 1.0
        assert float(r_unc_zero[0, pupil_side - 1, pupil_side - 1 + pupil_side // 2].item()) > 0.90

        # 2. Outer-ring r = 8 {cos 4phi, sin 4phi} non-trivial end-to-end D_sigma2 and PSF response
        flat_phase = torch.zeros((1, 2, pupil_side, pupil_side), device=device, dtype=dtype)
        r_coh_flat = coherent_pupil_lag_otf(flat_phase, pupil, 1250.0, ref_nm=1250.0, n_fft=n_fft)
        base_logits = torch.zeros((1, n_logits), device=device, dtype=dtype)
        base_logits[:, 3 + 8 * 5 + 0] = 3.5  # activate outer ring r = 8 amplitude
        cos4_logits = base_logits.clone()
        cos4_logits[:, 3 + 8 * 5 + 3] = 2.5  # outer ring r = 8 cos(4*phi)
        sin4_logits = base_logits.clone()
        sin4_logits[:, 3 + 8 * 5 + 4] = -2.5  # outer ring r = 8 sin(4*phi)

        d_base = all_anisotropic_uncertainty_structure_function_from_logits(
            base_logits, (pupil_side, pupil_side), radial_templates, angular_harmonics
        )
        d_cos4 = all_anisotropic_uncertainty_structure_function_from_logits(
            cos4_logits, (pupil_side, pupil_side), radial_templates, angular_harmonics
        )
        d_sin4 = all_anisotropic_uncertainty_structure_function_from_logits(
            sin4_logits, (pupil_side, pupil_side), radial_templates, angular_harmonics
        )
        assert float((d_cos4 - d_base).abs().max().item()) > 0.0
        assert float((d_sin4 - d_base).abs().max().item()) > 0.0
        assert float((d_cos4 - d_sin4).abs().max().item()) > 0.0

        psf_base = separable_matrix_dtft(r_coh_flat * uncertainty_pupil_lag_otf(d_base, 1250.0), stamp, n_fft)
        psf_cos4 = separable_matrix_dtft(r_coh_flat * uncertainty_pupil_lag_otf(d_cos4, 1250.0), stamp, n_fft)
        psf_sin4 = separable_matrix_dtft(r_coh_flat * uncertainty_pupil_lag_otf(d_sin4, 1250.0), stamp, n_fft)
        assert float((psf_cos4 - psf_base).abs().max().item()) > 0.0
        assert float((psf_sin4 - psf_base).abs().max().item()) > 0.0

        # 3. Arbitrary random logits: Bochner D_sigma2 >= 0, |R_uncert| <= 1 + 1e-6, and UNCLAMPED DTFT >= -1e-6
        gen = torch.Generator(device="cpu").manual_seed(2028)
        phase = (0.65 * torch.randn((2, 4, pupil_side, pupil_side), generator=gen, dtype=dtype)).to(device)
        rand_logits = (4.0 * torch.randn((2, n_logits), generator=gen, dtype=dtype)).to(device)

        d_tt = cholesky_tip_tilt_structure_function(rand_logits[..., :3], (pupil_side, pupil_side), softplus_bias=-3.0)
        psd_hann = all_anisotropic_hann_psd_from_logits(
            rand_logits[..., 3:], radial_templates, angular_harmonics, softplus_bias=-3.0
        )
        assert bool((psd_hann >= 0.0).all().item())
        b_full = torch.fft.fftshift(torch.fft.ifft2(psd_hann).real, dim=(-2, -1))
        c_mid = n_fft // 2
        b_crop = b_full[
            ...,
            c_mid - (pupil_side - 1) : c_mid + pupil_side,
            c_mid - (pupil_side - 1) : c_mid + pupil_side,
        ]
        b_center = b_crop[..., pupil_side - 1 : pupil_side, pupil_side - 1 : pupil_side]
        d_unclamped = d_tt + 2.0 * (b_center - b_crop)
        assert float(d_unclamped.min().item()) >= -1e-6

        d_sigma2 = all_anisotropic_uncertainty_structure_function_from_logits(
            rand_logits, (pupil_side, pupil_side), radial_templates, angular_harmonics, softplus_bias=-3.0
        )
        center = pupil_side - 1
        assert d_sigma2.dtype == dtype
        assert bool((d_sigma2 >= 0.0).all().item())
        assert torch.equal(d_sigma2[:, center, center], torch.zeros(2, device=device, dtype=dtype))

        lag_len = 2 * pupil_side - 1
        for lam_nm in (900.0, 1250.0, 1650.0, 2200.0):
            r_coh = coherent_pupil_lag_otf(phase, pupil, lam_nm, ref_nm=1250.0, n_fft=n_fft, frame_chunk=2)
            r_unc = uncertainty_pupil_lag_otf(d_sigma2, lam_nm, ref_nm=1250.0)
            r_total = r_coh * r_unc
            assert bool((r_unc > 0.0).all().item())
            assert float(r_unc.abs().max().item()) <= 1.0 + 1e-6
            assert torch.allclose(r_unc[:, center, center], torch.ones(2, device=device, dtype=dtype), atol=1e-6)
            assert float(r_total.abs().max().item()) <= 1.0 + 1e-6
            assert torch.allclose(torch.flip(r_total, dims=(-2, -1)), r_total.conj(), atol=1e-6)

            for gamma_val, px_int in ((1.0, False), (1.35, True)):
                c_mat, s_mat = build_dtft_matrices(
                    lag_len, stamp, n_fft, gamma=gamma_val, pixel_integration=px_int, device=device, dtype=dtype
                )
                a_mat = r_total.real
                b_mat = r_total.imag
                re_y = _ieee_fp32_matmul(c_mat, a_mat) + _ieee_fp32_matmul(s_mat, b_mat)
                im_y = _ieee_fp32_matmul(c_mat, b_mat) - _ieee_fp32_matmul(s_mat, a_mat)
                raw_dtft = ((gamma_val * gamma_val) / float(n_fft * n_fft)) * (
                    _ieee_fp32_matmul(re_y, c_mat.T) + _ieee_fp32_matmul(im_y, s_mat.T)
                )
                assert float(raw_dtft.min().item()) >= -1e-6

        # Exact equivalence with compact_hann_psd_from_logits when outer-ring angular logits are zero
        zero_outer_ang = rand_logits[..., 3:].clone()
        zero_outer_ang[..., -4:] = 0.0
        v1_equiv_ring_logits = torch.cat((zero_outer_ang[..., :-5], zero_outer_ang[..., -5:-4]), dim=-1)
        psd_all_zero_outer = all_anisotropic_hann_psd_from_logits(
            zero_outer_ang, radial_templates, angular_harmonics, softplus_bias=-3.0
        )
        psd_v1_equiv = compact_hann_psd_from_logits(
            v1_equiv_ring_logits, radial_templates, angular_harmonics, softplus_bias=-3.0
        )
        assert torch.allclose(psd_all_zero_outer, psd_v1_equiv, rtol=1e-6, atol=1e-7)

        # 4. Autograd gradient check across all 48 logits (including outer ring r = 8 cos 4phi / sin 4phi)
        phase_g = phase.clone().detach().requires_grad_(True)
        logits_g = (0.3 * torch.randn((2, n_logits), generator=gen, dtype=dtype)).to(device).requires_grad_(True)
        coords = torch.linspace(-1.0, 1.0, pupil_side, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        aniso_target_phase = (1.2 * (xx.square() - 0.5 * yy.square() + 0.4 * (xx.pow(4) - 6.0 * xx.square() * yy.square() + yy.pow(4))))[
            None, None
        ].expand(2, 4, -1, -1)
        with torch.no_grad():
            target_psf = separable_matrix_dtft(
                coherent_pupil_lag_otf(aniso_target_phase, pupil, 1250.0, ref_nm=1250.0, n_fft=n_fft),
                stamp,
                n_fft,
                gamma=1.0,
            )

        use_amp = dtype == torch.float32 and device.type in ("cpu", "cuda")
        amp_dev = device.type if device.type in ("cpu", "cuda") else "cpu"
        with torch.amp.autocast(amp_dev, dtype=torch.bfloat16, enabled=use_amp):
            d_g = all_anisotropic_uncertainty_structure_function_from_logits(
                logits_g, (pupil_side, pupil_side), radial_templates, angular_harmonics, softplus_bias=-3.0
            )
            r_c_g = coherent_pupil_lag_otf(phase_g, pupil, 1250.0, ref_nm=1250.0, n_fft=n_fft, frame_chunk=2)
            r_u_g = uncertainty_pupil_lag_otf(d_g, 1250.0, ref_nm=1250.0)
            psf_g = separable_matrix_dtft(r_c_g * r_u_g, stamp, n_fft, gamma=1.0)
            loss = (torch.sqrt(psf_g + 1e-12) - torch.sqrt(target_psf + 1e-12)).square().mean()
        loss.backward()
        assert phase_g.grad is not None and torch.isfinite(phase_g.grad).all()
        assert logits_g.grad is not None and torch.isfinite(logits_g.grad).all()
        assert float(phase_g.grad.abs().max().item()) > 0.0
        assert float(logits_g.grad.abs().max().item()) > 0.0
        # Specifically verify outer ring r = 8 {cos 4phi, sin 4phi} receive non-zero gradients
        assert float(logits_g.grad[:, 3 + 8 * 5 + 3].abs().max().item()) > 0.0
        assert float(logits_g.grad[:, 3 + 8 * 5 + 4].abs().max().item()) > 0.0


@pytest.mark.parametrize("device", _available_devices())
def test_dyadic_octave_unified_otf_eliminates_32_36_lambda_d_wing_notch(
    device: torch.device,
) -> None:
    """Task 1.2 (d): Best-fit k_max=64 + 9-octave 1/k^2 unified_otf cuts 32..36 lambda/D J/K wing dex error by >3x and <=0.020 dex vs v1."""
    import torch.nn.functional as F

    from ultimate_project.evaluation.psfr_eval import build_stamp_grid_geometry, evaluate_psf_stamp_batch
    from ultimate_project.optics.pupil import generate_subaru_pupil
    from ultimate_project.training.psfr_losses import psf_hellinger_flux_losses

    pupil = generate_subaru_pupil(npix=256, device=device, dtype=torch.float32)
    mask = pupil > 1e-6

    # Synthesize closed-loop [T=64, 256, 256] residual phase (1250 nm rad) cropped from 512x512 non-wrapping screens
    # with AO rejection inside 16 cycles/D and smooth Kolmogorov f^(-11/3) anisotropic wing power across 16..45+ cycles/D.
    gen = torch.Generator(device="cpu").manual_seed(2026)
    t_frames = 64
    n_screen = 512
    freqs = torch.fft.fftfreq(n_screen, dtype=torch.float64) * float(n_screen)
    ky, kx = torch.meshgrid(freqs, freqs, indexing="ij")
    f_cyc = torch.hypot(ky, kx) / 2.0  # physical cycles/D on D = 256 px
    phi_ang = torch.atan2(ky, kx)

    f_ao = 16.0
    psd_closed_loop = torch.where(
        f_cyc > 0.0,
        (f_cyc.square() / (f_cyc.square() + f_ao * f_ao)).square()
        * (f_cyc.square() + 1.5 * 1.5).pow(-11.0 / 6.0),
        torch.zeros_like(f_cyc),
    ) * (1.0 + 0.25 * torch.cos(2.0 * phi_ang) + 0.25 * torch.cos(4.0 * phi_ang))
    amp_cl = psd_closed_loop.sqrt().to(torch.float32)

    coh_frac = (0.94 / (1.0 + (f_cyc / 52.0).pow(4.0))).to(torch.float32)
    unobs_frac = (1.0 - coh_frac.square()).clamp_min(0.0).sqrt()

    z_coh = torch.randn((t_frames, n_screen, n_screen), generator=gen, dtype=torch.float32)
    z_unobs = torch.randn((t_frames, n_screen, n_screen), generator=gen, dtype=torch.float32)
    scr_coh = torch.fft.ifft2(torch.fft.fft2(z_coh) * (amp_cl * coh_frac)).real[:, 128:384, 128:384].to(device)
    scr_tot = scr_coh + torch.fft.ifft2(torch.fft.fft2(z_unobs) * (amp_cl * unobs_frac)).real[:, 128:384, 128:384].to(
        device
    )

    def _demean_on_pupil(ph: torch.Tensor) -> torch.Tensor:
        mean_p = (ph * mask).sum(dim=(-2, -1), keepdim=True) / mask.sum()
        return (ph - mean_p) * mask

    scr_tot = _demean_on_pupil(scr_tot)
    scr_coh = _demean_on_pupil(scr_coh)
    rms_scale = 0.48 / (((scr_tot.square() * mask).sum(dim=(-2, -1)) / mask.sum()).sqrt().mean())
    phase_true = scr_tot * rms_scale
    phase_obs = scr_coh * rms_scale

    # Confirm smooth positive wing power across 16..45 cycles/D on the [256, 256] aperture
    f256 = torch.fft.fftfreq(256, device=device, dtype=torch.float32) * 256.0
    ky256, kx256 = torch.meshgrid(f256, f256, indexing="ij")
    kr256 = torch.hypot(ky256, kx256)
    emp_psd256 = torch.fft.fft2(phase_true).abs().square().mean(dim=0)
    for f_lo, f_hi in ((16.0, 24.0), (24.0, 32.0), (32.0, 45.0)):
        band = (kr256 >= f_lo) & (kr256 < f_hi)
        assert float(emp_psd256[band].mean().item()) > 0.0

    def _project_125d_coherent(ph: torch.Tensor, k_max: int) -> torch.Tensor:
        h_p, w_p, h_pad, w_pad, pad = 256, 256, 320, 320, 32
        ky_i = torch.fft.fftfreq(h_pad, dtype=torch.float64) * float(h_pad)
        kx_i = torch.fft.rfftfreq(w_pad, dtype=torch.float64) * float(w_pad)
        ky_g, kx_g = torch.meshgrid(ky_i, kx_i, indexing="ij")
        kr_phys = torch.hypot(ky_g * (float(h_p) / float(h_pad)), kx_g * (float(w_p) / float(w_pad)))
        coarse_half = 40.0 if k_max <= 32 else 80.0
        keep = ((kr_phys <= float(k_max)) & (kr_phys > 0.0) & (ky_g.abs() < coarse_half) & (kx_g < coarse_half)).to(
            device=ph.device, dtype=torch.float32
        )
        ph_pad = F.pad(ph.unsqueeze(1), (pad, pad, pad, pad), mode="reflect").squeeze(1)
        out = torch.fft.irfft2(torch.fft.rfft2(ph_pad) * keep, s=(h_pad, w_pad))[:, pad : pad + h_p, pad : pad + w_p]
        return _demean_on_pupil(out)

    c_mat, s_mat = build_dtft_matrices(511, 128, 512, gamma=1.0, device=device, dtype=torch.float32)
    r_true_j = coherent_pupil_lag_otf(phase_true.unsqueeze(0), pupil, 1250.0, ref_nm=1250.0, n_fft=512, frame_chunk=32)
    r_true_k = coherent_pupil_lag_otf(phase_true.unsqueeze(0), pupil, 2200.0, ref_nm=1250.0, n_fft=512, frame_chunk=32)
    psf_true_j = separable_matrix_dtft(
        r_true_j, 128, 512, gamma=1.0, cos_y=c_mat, sin_y=s_mat, cos_x=c_mat, sin_x=s_mat
    )
    psf_true_k = separable_matrix_dtft(
        r_true_k, 128, 512, gamma=1.0, cos_y=c_mat, sin_y=s_mat, cos_x=c_mat, sin_x=s_mat
    )

    geom = build_stamp_grid_geometry(128, pupil_diameter_px=256, fft_size=512, patch_grid=32)
    assert geom.radial_centers_lam_d.shape == (47,)
    win_32_36 = (geom.radial_centers_lam_d >= 32.0) & (geom.radial_centers_lam_d <= 36.0)
    win_22_42 = (geom.radial_centers_lam_d >= 22.0) & (geom.radial_centers_lam_d <= 42.0)
    assert int(win_32_36.sum()) >= 2

    def _fit_and_eval_wing_dex(
        *,
        k_max: int,
        all_anisotropic_dyadic: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        ph_coh = _project_125d_coherent(phase_obs, k_max)
        rc_j = coherent_pupil_lag_otf(
            ph_coh.unsqueeze(0), pupil, 1250.0, ref_nm=1250.0, n_fft=512, frame_chunk=32
        ).detach()
        rc_k = coherent_pupil_lag_otf(
            ph_coh.unsqueeze(0), pupil, 2200.0, ref_nm=1250.0, n_fft=512, frame_chunk=32
        ).detach()
        if all_anisotropic_dyadic:
            rad_t, ang_h = build_dyadic_octave_hann_psd_templates(512, num_rings=9, device=device, dtype=torch.float32)
            logits = torch.zeros(
                (1, all_anisotropic_uncertainty_logit_dim(9)),
                device=device,
                dtype=torch.float32,
                requires_grad=True,
            )
            sf_fn = all_anisotropic_uncertainty_structure_function_from_logits
        else:
            rad_t, ang_h = build_compact_hann_psd_templates(512, num_rings=6, device=device, dtype=torch.float32)
            logits = torch.zeros(
                (1, uncertainty_logit_dim(6)),
                device=device,
                dtype=torch.float32,
                requires_grad=True,
            )
            sf_fn = uncertainty_structure_function_from_logits

        opt = torch.optim.Adam([logits], lr=0.2)
        for _ in range(120):
            opt.zero_grad()
            d_s2 = sf_fn(logits, (256, 256), rad_t, ang_h)
            pred_j = separable_matrix_dtft(
                rc_j * uncertainty_pupil_lag_otf(d_s2, 1250.0),
                128,
                512,
                gamma=1.0,
                cos_y=c_mat,
                sin_y=s_mat,
                cos_x=c_mat,
                sin_x=s_mat,
            )
            pred_k = separable_matrix_dtft(
                rc_k * uncertainty_pupil_lag_otf(d_s2, 2200.0),
                128,
                512,
                gamma=1.0,
                cos_y=c_mat,
                sin_y=s_mat,
                cos_x=c_mat,
                sin_x=s_mat,
            )
            hj, fj = psf_hellinger_flux_losses(pred_j, psf_true_j, shape_loss="sg_chi2")
            hk, fk = psf_hellinger_flux_losses(pred_k, psf_true_k, shape_loss="sg_chi2")
            (hj + hk + 0.5 * (fj + fk)).backward()
            opt.step()

        with torch.no_grad():
            d_s2 = sf_fn(logits, (256, 256), rad_t, ang_h)
            assert bool((d_s2 >= 0.0).all().item())
            assert float(d_s2.max().item()) > 0.05
            pred_j = separable_matrix_dtft(
                rc_j * uncertainty_pupil_lag_otf(d_s2, 1250.0),
                128,
                512,
                gamma=1.0,
                cos_y=c_mat,
                sin_y=s_mat,
                cos_x=c_mat,
                sin_x=s_mat,
            )
            pred_k = separable_matrix_dtft(
                rc_k * uncertainty_pupil_lag_otf(d_s2, 2200.0),
                128,
                512,
                gamma=1.0,
                cos_y=c_mat,
                sin_y=s_mat,
                cos_x=c_mat,
                sin_x=s_mat,
            )
            metrics_j = evaluate_psf_stamp_batch(
                pred_j[0],
                psf_true_j[0],
                pixel_scales_mas=analytical_pixel_scale_mas(1250.0),
                geometry=geom,
                pupil=pupil,
            )
            metrics_k = evaluate_psf_stamp_batch(
                pred_k[0],
                psf_true_k[0],
                pixel_scales_mas=analytical_pixel_scale_mas(2200.0),
                geometry=geom,
                pupil=pupil,
            )
            return metrics_j["radial_dex"], metrics_k["radial_dex"]

    dex_j_v1, dex_k_v1 = _fit_and_eval_wing_dex(k_max=32, all_anisotropic_dyadic=False)
    dex_j_unified, dex_k_unified = _fit_and_eval_wing_dex(k_max=64, all_anisotropic_dyadic=True)

    peak_j_v1 = float(dex_j_v1[win_32_36].max())
    peak_k_v1 = float(dex_k_v1[win_32_36].max())
    peak_j_unified = float(dex_j_unified[win_32_36].max())
    peak_k_unified = float(dex_k_unified[win_32_36].max())

    assert peak_j_unified <= 0.020, f"unified_otf J 32..36 lambda/D peak dex={peak_j_unified:.4f} > 0.020"
    assert peak_k_unified <= 0.020, f"unified_otf K 32..36 lambda/D peak dex={peak_k_unified:.4f} > 0.020"
    assert peak_j_v1 > 3.0 * peak_j_unified, (
        f"Expected >3x J wing reduction across 32..36 lambda/D, got v1={peak_j_v1:.4f} vs unified={peak_j_unified:.4f}"
    )
    assert peak_k_v1 > 3.0 * peak_k_unified, (
        f"Expected >3x K wing reduction across 32..36 lambda/D, got v1={peak_k_v1:.4f} vs unified={peak_k_unified:.4f}"
    )
    # Also verify smooth outer-wing continuity across the full 22..42 lambda/D annulus
    assert float(dex_j_unified[win_22_42].max()) <= 0.020
    assert float(dex_k_unified[win_22_42].max()) <= 0.020


def test_unified_otf_qr_zernike_petals_orthogonal_fourier_and_subaru_budget() -> None:
    """Task 2.3: ExposureConfig defaults, <23.2M Subaru params, 30-mode QR Zernike+petal basis, full modal Jacobian rank, and Fourier orthogonality."""
    from collections import deque
    import dataclasses

    from ultimate_project.models import (
        ExposureConfig,
        PSFReconstructionTransformer,
        UnifiedVeranFieldPSFDecoder,
        VeranFieldPSFDecoder,
    )
    from ultimate_project.models.psfr import _build_qr_zernike_basis
    from ultimate_project.optics.pupil import PUPIL_SUPPORT_EPS, generate_subaru_pupil

    # 1. Head-aware ExposureConfig defaults, overrides, asdict serialization, and validation
    cfg_px = ExposureConfig()
    cfg_v1 = ExposureConfig(psf_head="veran_otf")
    cfg_un = ExposureConfig(psf_head="unified_otf")
    cfg_override = ExposureConfig(psf_head="unified_otf", coherent_fourier_max_cycles=48, uncert_polar_rings=7)
    assert (cfg_px.coherent_fourier_max_cycles, cfg_px.uncert_polar_rings) == (32, 6)
    assert (cfg_v1.coherent_fourier_max_cycles, cfg_v1.uncert_polar_rings) == (32, 6)
    assert (cfg_un.coherent_fourier_max_cycles, cfg_un.uncert_polar_rings) == (64, 9)
    assert (cfg_override.coherent_fourier_max_cycles, cfg_override.uncert_polar_rings) == (48, 7)
    for cfg_item, exp_pair in ((cfg_px, (32, 6)), (cfg_v1, (32, 6)), (cfg_un, (64, 9)), (cfg_override, (48, 7))):
        as_d = dataclasses.asdict(cfg_item)
        assert type(as_d["coherent_fourier_max_cycles"]) is int
        assert type(as_d["uncert_polar_rings"]) is int
        assert (as_d["coherent_fourier_max_cycles"], as_d["uncert_polar_rings"]) == exp_pair

    for bad_head in ("invalid", "", True, None):
        with pytest.raises(ValueError, match="psf_head"):
            ExposureConfig(psf_head=bad_head)  # type: ignore[arg-type]
    for bad_val in (0, -4, True, 32.0):
        with pytest.raises(ValueError):
            ExposureConfig(psf_head="unified_otf", coherent_fourier_max_cycles=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ExposureConfig(psf_head="unified_otf", uncert_polar_rings=bad_val)  # type: ignore[arg-type]

    # 2. Production [256, 256] Subaru parameter budget (< 23,200,000) vs veran_otf v1 (< 24,048,000)
    subaru = generate_subaru_pupil(npix=256, dtype=torch.float32)
    cfg_prod_v1 = ExposureConfig(
        dim=256, decoder_dim=192, heads=8, psf_depth=3, num_registers=16, psf_head="veran_otf"
    )
    cfg_prod_un = ExposureConfig(
        dim=256, decoder_dim=192, heads=8, psf_depth=3, num_registers=16, psf_head="unified_otf"
    )
    m_v1 = PSFReconstructionTransformer(subaru, cfg_prod_v1)
    m_un = PSFReconstructionTransformer(subaru, cfg_prod_un)
    n_v1 = sum(p.numel() for p in m_v1.parameters())
    n_un = sum(p.numel() for p in m_un.parameters())
    assert n_v1 == 24047406 and n_v1 < 24048000
    assert n_un < 23200000 and n_un < n_v1
    assert m_un.phase_decoder is None
    dec = m_un.psf_decoder
    assert isinstance(dec, UnifiedVeranFieldPSFDecoder)
    assert isinstance(m_v1.psf_decoder, VeranFieldPSFDecoder)
    assert dec.num_zernike_modes == 30
    assert (dec.patch_h, dec.patch_w, dec.coarse_h, dec.coarse_w) == (20, 20, 160, 160)
    assert dec.coherent_max_cycles == 64
    assert dec.num_fourier_modes == 10038
    assert dec.uncert_head.in_features == 2 * 192 + 6
    assert dec.uncert_head.out_features == 48

    # 3. 30-mode Subaru QR Zernike + 4-connected spider-petal orthonormality, zero mean, and LWE residual < 1e-6
    q_low = dec._zernike_basis.double()  # [30, 256, 256]
    mask = subaru > PUPIL_SUPPORT_EPS
    n_illum = int(mask.sum().item())
    assert q_low.shape == (30, 256, 256)
    assert torch.equal(q_low[:, ~mask], torch.zeros_like(q_low[:, ~mask]))
    q_illum = q_low[:, mask]  # [30, N_illum]
    mode_means = q_illum.mean(dim=-1)
    assert torch.allclose(mode_means, torch.zeros_like(mode_means), atol=1e-6)
    gram = (q_illum @ q_illum.T) / float(n_illum)
    assert torch.allclose(gram, torch.eye(30, dtype=torch.float64), atol=1e-5)

    # Identify the 4 disconnected Subaru spider petals via independent 4-connected BFS and build a pure LWE step
    mask_np = mask.numpy()
    visited = np.zeros_like(mask_np, dtype=bool)
    petals: list[np.ndarray] = []
    for r0 in range(256):
        for c0 in range(256):
            if mask_np[r0, c0] and not visited[r0, c0]:
                visited[r0, c0] = True
                queue = deque([(r0, c0)])
                p_mask = np.zeros_like(mask_np, dtype=bool)
                while queue:
                    cr, cc = queue.popleft()
                    p_mask[cr, cc] = True
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < 256 and 0 <= nc < 256 and mask_np[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            queue.append((nr, nc))
                petals.append(p_mask)
    assert len(petals) == 4

    lwe_map = torch.zeros((256, 256), dtype=torch.float64)
    for coeff, p_m in zip((0.85, -0.35, 0.45, -0.95), petals, strict=True):
        lwe_map[torch.from_numpy(p_m)] = coeff
    lwe_vec = lwe_map[mask]
    lwe_vec = lwe_vec - lwe_vec.mean()

    # Project onto 30-mode Q_low (< 1e-6 RMS residual) vs 27-mode Zernike-only (> 0.15 rad residual!)
    proj_30 = ((q_illum @ lwe_vec) / float(n_illum)) @ q_illum
    res_lwe_30 = float((lwe_vec - proj_30).square().mean().sqrt().item())
    assert res_lwe_30 < 1e-6

    q_zern27 = _build_qr_zernike_basis(subaru, 6).double()[:, mask]
    proj_27 = ((q_zern27 @ lwe_vec) / float(n_illum)) @ q_zern27
    res_lwe_27 = float((lwe_vec - proj_27).square().mean().sqrt().item())
    assert res_lwe_27 > 0.15

    # Also verify < 1e-6 projection residual on pure tip, tilt, defocus, and coma
    c1d = (torch.arange(256, dtype=torch.float64) + 0.5 - 128.0) / 128.0
    yy, xx = torch.meshgrid(c1d, c1d, indexing="ij")
    for ab_field in (
        1.3 * xx,
        -0.9 * yy,
        0.8 * (2.0 * (xx.square() + yy.square()) - 1.0),
        0.7 * (3.0 * (xx.square() + yy.square()) - 2.0) * xx,
    ):
        v = ab_field[mask]
        v = v - v.mean()
        v_proj = ((q_illum @ v) / float(n_illum)) @ q_illum
        assert float((v - v_proj).square().mean().sqrt().item()) < 1e-6

    # 4. Single-component unobstructed [64, 64] disk fallback (27 modes) + isolated dust-pixel immunity
    disk64 = _circular_pupil(64, device=torch.device("cpu"), dtype=torch.float32)
    cfg64 = ExposureConfig(
        frame_size=32, patch_grid=8, modes=12, command_tokens=3, dim=32, decoder_dim=16, heads=2,
        encoder_pairs=1, psf_depth=2, stamp=16, fft_size=128, psf_head="unified_otf",
    )
    dec_disk = UnifiedVeranFieldPSFDecoder(cfg64, disk64)
    assert dec_disk.num_zernike_modes == 27
    q_disk = dec_disk._zernike_basis.double()[:, disk64 > PUPIL_SUPPORT_EPS]
    assert torch.allclose(q_disk.mean(dim=-1), torch.zeros(27, dtype=torch.float64), atol=1e-6)
    assert torch.allclose((q_disk @ q_disk.T) / float(q_disk.shape[1]), torch.eye(27, dtype=torch.float64), atol=1e-5)

    disk64_dust = disk64.clone()
    disk64_dust[0, 0] = 1.0
    disk64_dust[0, 63] = 1.0
    disk64_dust[63, 0] = 1.0
    assert UnifiedVeranFieldPSFDecoder(cfg64, disk64_dust).num_zernike_modes == 27

    subaru_dust = subaru.clone()
    subaru_dust[0, 0] = 1.0
    subaru_dust[0, 255] = 1.0
    assert UnifiedVeranFieldPSFDecoder(cfg_prod_un, subaru_dust).num_zernike_modes == 30

    # 5. Full row rank (rank == N_low) of spatially un-collapsed modal readout Jacobian w.r.t. [G_q^2, dec_dim]
    for target_dec, expected_n_low in ((dec, 30), (dec_disk, 27)):
        d_w = target_dec.zernike_head.weight.shape[0]
        assert d_w == expected_n_low
        sp_probe = torch.randn(
            (target_dec.num_spatial_tokens, target_dec.cfg.effective_decoder_dim),
            dtype=torch.float32,
        )

        def _modal_fn(sp_in: torch.Tensor) -> torch.Tensor:
            bot = target_dec.modal_bottleneck(sp_in)
            return target_dec.zernike_head(bot.flatten(-2))

        jac = torch.autograd.functional.jacobian(_modal_fn, sp_probe).reshape(expected_n_low, -1)
        assert int(torch.linalg.matrix_rank(jac.double()).item()) == expected_n_low

    # 6. Exact pupil-inner-product orthogonality <phase_fourier_perp, Q_low_k>_P == 0 (atol=1e-5) & zero mean (atol=1e-6)
    gen = torch.Generator(device="cpu").manual_seed(2030)
    with torch.no_grad():
        # (a) Adversarial Fourier input containing direct Zernike/petal components + piston + high-freq speckles
        adv_fourier = (
            2.75
            + (torch.randn((3, 30), generator=gen) @ dec._zernike_basis.reshape(30, -1)).reshape(3, 256, 256)
            + 0.6 * torch.randn((3, 256, 256), generator=gen)
        )
        perp = dec.project_fourier_orthogonal(adv_fourier)
        assert torch.equal(perp[:, ~mask], torch.zeros_like(perp[:, ~mask]))
        perp_illum = perp[:, mask].double()
        assert torch.allclose(perp_illum.mean(dim=-1), torch.zeros(3, dtype=torch.float64), atol=1e-6)
        inner_prods = (perp_illum @ q_illum.T) / float(n_illum)
        assert torch.allclose(inner_prods, torch.zeros_like(inner_prods), atol=1e-5)

        # (b) End-to-end predict_coherent_phase orthogonal decomposition: ||phi||_P^2 == ||z_coeffs||_2^2 + ||phi_f_perp||_P^2
        sp_in = torch.randn((2, 3, dec.num_spatial_tokens, 192), generator=gen)
        phi_out, z_c, sel_f = dec.predict_coherent_phase(sp_in, return_modes=True)
        assert torch.equal(phi_out[:, :, ~mask], torch.zeros_like(phi_out[:, :, ~mask]))
        phi_illum = phi_out[:, :, mask].double()
        assert torch.allclose(phi_illum.mean(dim=-1), torch.zeros((2, 3), dtype=torch.float64), atol=1e-6)
        recovered_z = (phi_illum @ q_illum.T) / float(n_illum)
        assert torch.allclose(recovered_z.float(), z_c, rtol=1e-5, atol=1e-5)
        phi_zern_only = (z_c.double() @ q_illum).reshape(2, 3, n_illum)
        phi_perp_only = phi_illum - phi_zern_only
        assert torch.allclose((phi_perp_only @ q_illum.T) / float(n_illum), torch.zeros((2, 3, 30), dtype=torch.float64), atol=1e-5)
        total_ms = phi_illum.square().mean(dim=-1)
        orth_ms = z_c.double().square().sum(dim=-1) + phi_perp_only.square().mean(dim=-1)
        assert torch.allclose(total_ms, orth_ms, rtol=1e-5, atol=1e-6)
        assert sel_f.shape[-1] == dec.num_fourier_modes


def test_unified_otf_4moment_conditioning_2d_rope_hoisted_kv_and_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 2.3: 4-moment sub-patch discrimination & gray-edge smoothness, [-16, +16]^2 2D RoPE co-registration, hoisted (K_rot, V), deduplication, and O(1) streaming."""
    from ultimate_project.models import (
        ExposureConfig,
        PSFReconstructionTransformer,
        TelemetryAdapter,
        UnifiedPSFQueryBlock,
        UnifiedVeranFieldPSFDecoder,
    )
    import ultimate_project.models.psfr as psfr_mod

    # 1. 4-moment pupil patch conditioning on [256, 256] (patch_grid = 32, 8 x 8 spatial patches on 320 x 320):
    #    Pad = 32 -> patch (iy=1, ix=1) covers padded rows [40:80], cols [40:80], i.e. pupil rows [8:48], cols [8:48]!
    cfg256 = ExposureConfig(
        dim=32, decoder_dim=16, heads=2, encoder_pairs=1, psf_depth=2, num_registers=4, psf_head="unified_otf"
    )
    base_pupil = _circular_pupil(256, device=torch.device("cpu"), dtype=torch.float32)

    # Geometry A vs B: identical patch mean(A) == 0.75 on patch (1, 1) (pupil [8:48, 8:48]),
    # differing in sub-patch spider centroid (top 10 rows dark vs bottom 10 rows dark)!
    pup_top_vane = base_pupil.clone()
    pup_top_vane[8:48, 8:48] = 1.0
    pup_top_vane[8:18, 8:48] = 0.0  # 10/40 dark at top -> mean(A) = 0.75, mean(A*dy) > 0

    pup_bot_vane = base_pupil.clone()
    pup_bot_vane[8:48, 8:48] = 1.0
    pup_bot_vane[38:48, 8:48] = 0.0  # 10/40 dark at bottom -> mean(A) = 0.75, mean(A*dy) < 0

    # Geometry C: identical patch mean(A) == 0.75 and symmetric centroid (0, 0), differing in second moment mean(A^2)!
    pup_gray = base_pupil.clone()
    pup_gray[8:48, 8:48] = 0.75  # mean(A) = 0.75, mean(A^2) = 0.5625 vs 0.75!

    torch.manual_seed(2031)
    dec_a = UnifiedVeranFieldPSFDecoder(cfg256, pup_top_vane).eval()
    dec_b = UnifiedVeranFieldPSFDecoder(cfg256, pup_bot_vane).eval()
    dec_c = UnifiedVeranFieldPSFDecoder(cfg256, pup_gray).eval()
    dec_b.load_state_dict(dec_a.state_dict())
    dec_c.load_state_dict(dec_a.state_dict())

    p_idx = 1 * 8 + 1  # patch (iy=1, ix=1)
    mom_a = dec_a.compute_pupil_patch_moments()
    mom_b = dec_b.compute_pupil_patch_moments()
    mom_c = dec_c.compute_pupil_patch_moments()
    assert math.isclose(float(mom_a[p_idx, 0].item()), 0.75, abs_tol=1e-6)
    assert math.isclose(float(mom_b[p_idx, 0].item()), 0.75, abs_tol=1e-6)
    assert math.isclose(float(mom_c[p_idx, 0].item()), 0.75, abs_tol=1e-6)
    assert float((mom_a[p_idx] - mom_b[p_idx]).abs().max().item()) > 0.1
    assert float((mom_a[p_idx] - mom_c[p_idx]).abs().max().item()) > 0.1

    xy_probe = torch.tensor([[[0.0, 0.0], [3.5, -2.5]]], dtype=torch.float32)
    with torch.no_grad():
        q_a = dec_a._build_field_query_tokens(xy_probe, torch.float32)
        q_b = dec_b._build_field_query_tokens(xy_probe, torch.float32)
        q_c = dec_c._build_field_query_tokens(xy_probe, torch.float32)
        assert float((q_a[:, :, p_idx] - q_b[:, :, p_idx]).abs().max().item()) > 0.0
        assert float((q_a[:, :, p_idx] - q_c[:, :, p_idx]).abs().max().item()) > 0.0
        # Summary query token (index 64) does not receive patch moments and stays identical
        assert torch.equal(q_a[:, :, -1], q_b[:, :, -1])
        assert torch.equal(q_a[:, :, -1], q_c[:, :, -1])

    # Continuous gray-edge apodization shift -> Lipschitz-smooth query variation & finite autograd derivative
    c256 = torch.linspace(-1.0, 1.0, 256, dtype=torch.float32)
    yy256, xx256 = torch.meshgrid(c256, c256, indexing="ij")
    rr256 = torch.hypot(xx256, yy256)
    shifts = torch.linspace(0.0, 0.04, 41, dtype=torch.float32)
    q_traj: list[torch.Tensor] = []
    with torch.no_grad():
        for s_val in shifts:
            gray_pup = torch.sigmoid((0.92 + s_val - rr256) / 0.03)
            q_traj.append(dec_a._build_field_query_tokens(xy_probe[:, :1], torch.float32, pupil=gray_pup)[0, 0, :-1])
    q_stack = torch.stack(q_traj, dim=0)  # [41, 64, 16]
    step_diffs = (q_stack[1:] - q_stack[:-1]).abs().amax(dim=(-2, -1))
    ds = float((shifts[1] - shifts[0]).item())
    assert float(step_diffs.max().item()) > 0.0
    assert float(step_diffs.max().item()) < 5.0 * ds  # Lipschitz continuous, zero step jump!
    # Second differences remain tiny (smooth C^1 curve without staircase jumps)
    second_diffs = (q_stack[2:] - 2.0 * q_stack[1:-1] + q_stack[:-2]).abs().amax(dim=(-2, -1))
    assert float(second_diffs.max().item()) < 0.2 * float(step_diffs.max().item())

    pup_grad = torch.sigmoid((0.92 - rr256) / 0.03).requires_grad_(True)
    q_diff = dec_a._build_field_query_tokens(xy_probe[:, :1], torch.float32, pupil=pup_grad)
    q_diff.square().sum().backward()
    assert pup_grad.grad is not None and torch.isfinite(pup_grad.grad).all() and float(pup_grad.grad.abs().max().item()) > 0.0

    # 2. Unshifted 2D pupil Axial RoPE co-registration on [-16, +16]^2 & (0, 0) summary/command/context coords
    m256 = PSFReconstructionTransformer(
        base_pupil,
        cfg256,
        telemetry_adapters={"wind": TelemetryAdapter(3, cfg256.dim)},
    ).eval()
    dec256 = m256.psf_decoder
    assert isinstance(dec256, UnifiedVeranFieldPSFDecoder)
    sp_rope = dec256._spatial_patch_rope_coords
    assert sp_rope.shape == (64, 2)
    assert float(sp_rope.abs().max().item()) <= 16.0
    expected_1d = [-15.5, -12.5, -7.5, -2.5, 2.5, 7.5, 12.5, 15.5]
    assert torch.allclose(sp_rope[:8, 0], torch.tensor(expected_1d), atol=1e-6)  # x increases across row 0
    assert torch.allclose(sp_rope[:8, 1], torch.full((8,), -15.5), atol=1e-6)    # y == -15.5 across row 0
    assert torch.allclose(sp_rope[::8, 1], torch.tensor(expected_1d), atol=1e-6) # y increases down col 0
    # Matches CommandFrameEncoder.patch_coords axis orientation: patch_id 31 (row 0, col 31) is (+15.5, -15.5)
    assert torch.allclose(m256.encoder.spatial.patch_coords[31], torch.tensor([15.5, -15.5]), atol=1e-6)
    assert torch.allclose(sp_rope[7], torch.tensor([15.5, -15.5]), atol=1e-6)
    assert torch.equal(dec256._field_token_rope_coords[64], torch.zeros(2))

    # Key rotary coords: [patch_coords[patch_ids], zeros(N_cmd, 2), zeros(N_ctx, 2)] & identity at (0, 0)
    frames256 = torch.rand((1, 2, 224, 224))
    cmds256 = torch.randn((1, 2, 702))
    tel256 = {"wind": (torch.randn((1, 2, 3)), torch.tensor([[0.0, 1.0]]))}
    with torch.no_grad():
        mem256 = m256.encode(frames256, cmds256, telemetry=tel256)
        _, _, key_coords = dec256._build_per_frame_memory_and_key_pos(mem256)
        n_spots = mem256.subapertures.shape[2]
        assert key_coords.shape == (n_spots + cfg256.command_tokens + 2, 2)
        assert torch.equal(key_coords[:n_spots], m256.encoder.spatial.patch_coords[mem256.patch_ids[0, 0]])
        assert torch.equal(key_coords[n_spots:], torch.zeros((cfg256.command_tokens + 2, 2)))

        # Verify exact identity at (0, 0) and relative-shift invariance <R(q, r1+d), R(k, r2+d)> == <R(q, r1), R(k, r2)>
        cross0 = dec256.blocks[0].cross
        t_test = torch.randn((1, cross0.num_heads, 3, cross0.head_dim))
        assert torch.equal(cross0._apply_2d_rope(t_test, torch.zeros((3, 2))), t_test)
        q_vec = torch.randn((1, cross0.num_heads, 4, cross0.head_dim))
        k_vec = torch.randn((1, cross0.num_heads, 4, cross0.head_dim))
        c1 = torch.tensor([[-12.5, 2.5], [7.5, -7.5], [0.0, 0.0], [15.5, -15.5]])
        c2 = torch.tensor([[-10.5, 1.5], [3.5, -2.5], [-1.0, 4.0], [12.5, -12.5]])
        shift = torch.tensor([[3.25, -4.75]])
        dot_orig = (cross0._apply_2d_rope(q_vec, c1) * cross0._apply_2d_rope(k_vec, c2)).sum(dim=-1)
        dot_shift = (cross0._apply_2d_rope(q_vec, c1 + shift) * cross0._apply_2d_rope(k_vec, c2 + shift)).sum(dim=-1)
        assert torch.allclose(dot_orig, dot_shift, atol=1e-6)

    # 3. Hoisted (K_rot, V) once per block independent of Q_f, paired J/K deduplication parity, 300-row O(P) filter, and O(1) cube streaming
    torch.manual_seed(2032)
    pupil32 = _circular_pupil(32, device=torch.device("cpu"), dtype=torch.float32)
    cfg32 = ExposureConfig(
        frame_size=28, patch_grid=4, modes=6, command_tokens=3, dim=24, decoder_dim=16, heads=2,
        encoder_pairs=1, psf_depth=3, frame_chunk=2, otf_frame_chunk=2, stamp=16, fft_size=64, psf_head="unified_otf",
    )
    m32 = PSFReconstructionTransformer(pupil32, cfg32).eval()
    dec32 = m32.psf_decoder
    assert isinstance(dec32, UnifiedVeranFieldPSFDecoder)
    dec32.field_chunk = 2  # force 3 chunks across Q_f = 5 unique sky coordinates!

    frames32 = torch.rand((1, 4, 28, 28))
    cmds32 = torch.randn((1, 4, 6))
    xy_5 = torch.tensor([[[0.0, 0.0], [3.0, -2.0], [-4.5, 1.5], [6.0, 5.0], [-8.0, -7.0]]], dtype=torch.float32)
    q_paired = torch.cat(
        (
            torch.cat((xy_5, torch.full((1, 5, 1), 1250.0)), dim=-1),
            torch.cat((xy_5, torch.full((1, 5, 1), 2200.0)), dim=-1),
        ),
        dim=1,
    )  # [1, 10, 3] sharing Q_f = 5 sky coordinates

    kv_calls = [0]
    coh_field_counts: list[int] = []
    orig_proj_kv = UnifiedPSFQueryBlock.project_kv
    orig_pred_coh = UnifiedVeranFieldPSFDecoder.predict_coherent_phase

    def _spy_kv(self_blk, mem_tok, k_pos, k_coords):  # type: ignore[no-untyped-def]
        kv_calls[0] += 1
        return orig_proj_kv(self_blk, mem_tok, k_pos, k_coords)

    def _spy_coh(self_dec, sp_t, **kw):  # type: ignore[no-untyped-def]
        coh_field_counts.append(int(sp_t.shape[1]))
        return orig_pred_coh(self_dec, sp_t, **kw)

    with torch.no_grad():
        mem32 = m32.encode(frames32, cmds32)
        monkeypatch.setattr(UnifiedPSFQueryBlock, "project_kv", _spy_kv)
        monkeypatch.setattr(UnifiedVeranFieldPSFDecoder, "predict_coherent_phase", _spy_coh)
        psf_paired = dec32(mem32, q_paired)
        assert kv_calls[0] == len(dec32.blocks)  # strictly 3 (once per block across 3 field chunks!)
        assert sum(coh_field_counts) == 5        # strictly Q_f = 5 unique coordinates (not 10)!

        kv_calls[0] = 0
        coh_field_counts.clear()
        wl_300 = torch.linspace(1490.0, 1780.0, 300, dtype=torch.float32)
        tr_300 = torch.exp(-0.5 * ((wl_300 - 1635.0) / 80.0).square())
        sf_300 = SpectralFilter.from_throughput(
            wl_300, tr_300, pixel_scale_mas=20.57, zenith_angle_deg=42.0, parallactic_angle_deg=20.0
        )
        psf_300 = m32.query_filter_psf(mem32, xy_5, sf_300)
        assert kv_calls[0] == len(dec32.blocks)  # strictly 3 across 3 chunks & 300 wavelengths!
        assert sum(coh_field_counts) == 5
        assert psf_300.shape == (1, 5, 16, 16) and torch.isfinite(psf_300).all() and bool((psf_300 >= 0.0).all().item())
        monkeypatch.setattr(UnifiedPSFQueryBlock, "project_kv", orig_proj_kv)
        monkeypatch.setattr(UnifiedVeranFieldPSFDecoder, "predict_coherent_phase", orig_pred_coh)

        # Paired [B, 2*Q_f, 3] matches independent single-row [B, 1, 3] evaluations within rtol=1e-5, atol=1e-6
        single_rows = torch.cat([dec32(mem32, q_paired[:, i : i + 1]) for i in range(q_paired.shape[1])], dim=1)
        assert torch.allclose(psf_paired, single_rows, rtol=1e-5, atol=1e-6)

        # Bitwise parity between hoisted (K_rot, V) and direct block.forward
        q_b = dec32._build_field_query_tokens(xy_5[:, :2], mem32.subapertures.dtype)
        q_in = q_b.float().unsqueeze(1).expand(1, 4, 2, dec32.tokens_per_field, -1).reshape(4, 2 * dec32.tokens_per_field, -1)
        q_coords = dec32._query_rope_coords(2, xy_5.device)
        m_tok, k_p, k_c = dec32._build_per_frame_memory_and_key_pos(mem32)
        q_dir = q_in.clone()
        q_hst = q_in.clone()
        for blk in dec32.blocks:
            q_dir = blk(q_dir, m_tok, k_p, k_c, q_coords)
            kr_h, vh_h = blk.project_kv(m_tok, k_p, k_c)
            q_hst = blk.forward_with_kv(q_hst, kr_h, vh_h, q_coords)
        assert torch.equal(q_dir, q_hst)

        # O(1) lazy generator accumulate_long_exposure_psf_cube matches explicit float64 weighted DAR average
        sf_h5 = canonical_h_filter(5, pixel_scale_mas=20.57)
        windows = [
            {"frames": torch.rand((1, 4, 28, 28)), "commands": torch.randn((1, 4, 6)), "weight": 0.7, "zenith_angle_deg": 25.0, "parallactic_angle_deg": 15.0},
            {"frames": torch.rand((1, 4, 28, 28)), "commands": torch.randn((1, 4, 6)), "weight": 1.3, "zenith_angle_deg": 48.0, "parallactic_angle_deg": -30.0},
        ]
        ref_acc = torch.zeros((1, 2, 16, 16), dtype=torch.float64)
        w_tot = 0.0
        for win in windows:
            mw = m32.encode(win["frames"], win["commands"])  # type: ignore[arg-type]
            sfw = canonical_h_filter(
                5, pixel_scale_mas=20.57, zenith_angle_deg=float(win["zenith_angle_deg"]), parallactic_angle_deg=float(win["parallactic_angle_deg"])  # type: ignore[arg-type]
            )
            ref_acc += float(win["weight"]) * m32.query_filter_psf(mw, xy_5[:, :2], sfw).double()  # type: ignore[arg-type]
            w_tot += float(win["weight"])  # type: ignore[arg-type]
        cube = m32.accumulate_long_exposure_psf_cube((w for w in windows), xy_5[:, :2], sf_h5)
        assert torch.allclose(cube, (ref_acc / w_tot).float(), atol=1e-6)


def test_bundled_offline_subaru_ircs_filter_curves_trimming_ripple_and_canonical_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bundled Subaru IRCS J/H/Kp curves construct offline, trim <1e-3*T_max tails, preserve lab ripple, and keep canonical_* intact."""
    import socket
    import urllib.request

    import ultimate_project.optics as optics_pkg
    import ultimate_project.optics.ircs_filters as ircs_mod

    # 1. Re-export identity across ultimate_project.optics, polychromatic, and ircs_filters
    assert IRCS_20MAS_PIXEL_SCALE_MAS == 20.57 and type(IRCS_20MAS_PIXEL_SCALE_MAS) is float
    assert IRCS_52MAS_PIXEL_SCALE_MAS == 52.77 and type(IRCS_52MAS_PIXEL_SCALE_MAS) is float
    for sym in (
        "IRCS_20MAS_PIXEL_SCALE_MAS",
        "IRCS_52MAS_PIXEL_SCALE_MAS",
        "ircs_j_filter",
        "ircs_h_filter",
        "ircs_kp_filter",
    ):
        assert sym in optics_pkg.__all__
        assert sym in poly_mod.__all__
        assert sym in ircs_mod.__all__
        assert getattr(optics_pkg, sym) is getattr(ircs_mod, sym)
        assert getattr(poly_mod, sym) is getattr(ircs_mod, sym)

    # 2. Strict network isolation: block socket.socket, socket.create_connection, and urllib.request.urlopen
    def _forbid_network(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Bundled Subaru IRCS filters must construct strictly offline without network calls")

    monkeypatch.setattr(socket, "socket", _forbid_network)
    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    jf = ircs_j_filter()
    hf = ircs_h_filter()
    kpf = ircs_kp_filter()

    # 3. Immutable nm table structure, Angstrom->nm unit sanity, effective wavelengths, unit weights, and measured lab ripple
    specs = (
        ("IRCS_J", jf, ircs_j_filter, ircs_mod.IRCS_J_THROUGHPUT_TABLE_NM, 1235.0, 1255.0, 1100.0, 1400.0),
        ("IRCS_H", hf, ircs_h_filter, ircs_mod.IRCS_H_THROUGHPUT_TABLE_NM, 1610.0, 1645.0, 1400.0, 1850.0),
        ("IRCS_Kp", kpf, ircs_kp_filter, ircs_mod.IRCS_KP_THROUGHPUT_TABLE_NM, 2085.0, 2135.0, 1850.0, 2360.0),
    )
    for exp_name, filt, builder, raw_table, eff_lo, eff_hi, wl_min_bound, wl_max_bound in specs:
        assert type(raw_table) is tuple and len(raw_table) >= 500
        assert all(
            type(row) is tuple and len(row) == 2 and type(row[0]) is float and type(row[1]) is float
            for row in raw_table
        )
        raw_wl = [row[0] for row in raw_table]
        raw_tr = [row[1] for row in raw_table]
        assert wl_min_bound < raw_wl[0] < raw_wl[-1] < wl_max_bound  # strictly nanometers, never Angstroms
        assert all(raw_wl[i + 1] > raw_wl[i] for i in range(len(raw_wl) - 1))
        assert all(0.0 <= t <= 1.0 for t in raw_tr)

        assert filt.name == exp_name
        assert filt.pixel_scale_mas == IRCS_20MAS_PIXEL_SCALE_MAS
        assert filt.pixel_integration is True
        assert filt.reference_spectrum == "raw"
        assert filt.zenith_angle_deg == 0.0
        assert filt.parallactic_angle_deg == 0.0
        assert filt.rel_trim_tol == 1e-3
        assert filt.diameter_m == SUBARU_DIAMETER_M
        assert eff_lo <= filt.effective_wavelength_nm <= eff_hi
        assert bool((filt.weights >= 0.0).all().item())
        assert math.isclose(float(filt.weights.double().sum().item()), 1.0, rel_tol=0.0, abs_tol=1e-6)

        # Blocking-tail trimming (< 1e-3 * T_max): zero sub-threshold points remain, and padded out-of-band
        # blocking tails (< 1e-3 * T_max) trim identically back to filt.
        t_max = float(filt.throughput.max().item())
        assert bool((filt.throughput >= 1e-3 * t_max - 1e-9).all().item())
        padded_wl = [raw_wl[0] - 40.0, raw_wl[0] - 20.0, raw_wl[0] - 5.0, *raw_wl, raw_wl[-1] + 5.0, raw_wl[-1] + 25.0]
        padded_tr = [0.0, 2e-4 * t_max, 9e-4 * t_max, *raw_tr, 8e-4 * t_max, 0.0]
        filt_from_padded = SpectralFilter.from_throughput(
            padded_wl,
            padded_tr,
            pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS,
            pixel_integration=True,
            rel_trim_tol=1e-3,
            diameter_m=SUBARU_DIAMETER_M,
            name=exp_name,
        )
        assert torch.equal(filt_from_padded.wavelengths_nm, filt.wavelengths_nm)
        assert torch.equal(filt_from_padded.throughput, filt.throughput)
        assert torch.allclose(filt_from_padded.weights, filt.weights, rtol=1e-12, atol=1e-12)

        # Stricter rel_trim_tol=1e-2 trims outer ~4e-3 blocking-edge rows while preserving interior slices
        filt_trim_1e2 = builder(rel_trim_tol=1e-2)
        assert filt_trim_1e2.num_wavelengths < filt.num_wavelengths
        assert float(filt_trim_1e2.throughput[0].item()) >= 1e-2 * t_max - 1e-9
        assert float(filt_trim_1e2.throughput[-1].item()) >= 1e-2 * t_max - 1e-9

        # Authentic measured laboratory passband structure (reject smooth top-hat / Gaussian / super-Gaussian):
        # high-transmission plateau (>= 0.70 * T_max) has non-constant interference ripple with >= 10 local extrema.
        tr_np = filt.throughput.detach().cpu().double().numpy()
        plateau = tr_np[tr_np >= 0.70 * t_max]
        assert plateau.size >= 100
        assert float(np.std(plateau)) > 0.01
        d_tr = np.diff(plateau)
        nz_d = d_tr[np.abs(d_tr) > 1e-9]
        sign_flips = int(np.sum((nz_d[:-1] * nz_d[1:]) < 0.0))
        assert sign_flips >= 10, f"{exp_name}: expected measured lab coating ripple (>=10 extrema), got {sign_flips}"

        # Keyword overrides behave identically to SpectralFilter.from_throughput / canonical_*
        filt_52 = builder(
            pixel_scale_mas=IRCS_52MAS_PIXEL_SCALE_MAS,
            max_wavelengths=21,
            reference_spectrum="photon_flat_flam",
            zenith_angle_deg=30.0,
            parallactic_angle_deg=15.0,
            diameter_m=8.0,
            name=f"{exp_name}_52",
        )
        assert filt_52.pixel_scale_mas == IRCS_52MAS_PIXEL_SCALE_MAS
        assert filt_52.num_wavelengths == 21
        assert filt_52.pixel_integration is True
        assert filt_52.reference_spectrum == "photon_flat_flam"
        assert filt_52.zenith_angle_deg == 30.0
        assert filt_52.parallactic_angle_deg == 15.0
        assert filt_52.diameter_m == 8.0
        assert filt_52.name == f"{exp_name}_52"

        filt_native = builder(pixel_scale_mas=None, pixel_integration=False, name=None)
        assert filt_native.pixel_scale_mas is None
        assert filt_native.pixel_integration is False
        assert filt_native.name is None

    # K' thermal cutoff keeps IRCS_Kp effective wavelength blueward of canonical Ks (2150 nm)
    assert kpf.effective_wavelength_nm < canonical_ks_filter().effective_wavelength_nm

    # 4. canonical_{j,h,ks}_filter backward-compatibility invariance
    for c_filt, c_lo, c_hi, c_mid, c_name in (
        (canonical_j_filter(), 1170.0, 1330.0, 1250.0, "J"),
        (canonical_h_filter(), 1490.0, 1780.0, 1635.0, "H"),
        (canonical_ks_filter(), 1990.0, 2310.0, 2150.0, "Ks"),
    ):
        assert c_filt.name == c_name
        assert c_filt.num_wavelengths == 11
        assert c_filt.pixel_scale_mas is None
        assert c_filt.pixel_integration is False
        assert c_filt.zenith_angle_deg == 0.0
        assert math.isclose(float(c_filt.wavelengths_nm[0].item()), c_lo, rel_tol=0.0, abs_tol=1e-5)
        assert math.isclose(float(c_filt.wavelengths_nm[-1].item()), c_hi, rel_tol=0.0, abs_tol=1e-5)
        assert math.isclose(c_filt.effective_wavelength_nm, c_mid, rel_tol=0.0, abs_tol=1e-5)
        assert torch.equal(c_filt.throughput, torch.ones((11,), dtype=torch.float32))
        assert math.isclose(float(c_filt.weights.double().sum().item()), 1.0, rel_tol=0.0, abs_tol=1e-6)


@pytest.mark.parametrize("device", _available_devices())
def test_ircs_20mas_pixel_integrated_chebyshev_vs_exact_dtft_parity(
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bundled IRCS J/H/Kp at 20.57 mas/px match exact M-slice Matrix DTFT within atol=1e-5 and Hellinger < 1e-6."""
    from ultimate_project.evaluation.psfr_eval import build_stamp_grid_geometry, evaluate_psf_stamp_batch
    from ultimate_project.optics.propagation import calibrated_amplitude
    from ultimate_project.optics.pupil import PUPIL_SUPPORT_EPS, generate_subaru_pupil

    cfg = _OpticalCfg(fft_size=512, stamp=128, ref_nm=1250.0, frame_chunk=2)
    pupil = calibrated_amplitude(generate_subaru_pupil(npix=256, device=device, dtype=torch.float32))
    illum = pupil > PUPIL_SUPPORT_EPS

    # Synthesize [1, T=4, 256, 256] 1250 nm rad turbulent speckles + off-center tip/tilt on Subaru (D = 7.92223 m)
    gen = torch.Generator(device="cpu").manual_seed(202612)
    coords = torch.linspace(-1.0, 1.0, 256, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    frames: list[torch.Tensor] = []
    for t_i in range(4):
        ph = torch.zeros((256, 256), dtype=torch.float32)
        for kx, ky in ((1, 0), (0, 1), (2, 1), (-1, 2), (3, -2), (4, 3), (-5, 2), (7, -4), (-6, -5)):
            amp = float(torch.randn((), generator=gen).item()) * 0.42
            ang = float(torch.rand((), generator=gen).item()) * 2.0 * math.pi
            ph = ph + amp * torch.cos(math.pi * (kx * xx + ky * yy) + ang)
        # Non-zero exposure-mean tip/tilt + temporal jitter
        ph = ph + (2.4 + 0.25 * t_i) * xx - (1.8 - 0.20 * t_i) * yy
        frames.append(ph)
    phase_gt = torch.stack(frames, dim=0).unsqueeze(0).to(device=device) * illum.to(dtype=torch.float32)

    illum_vals = phase_gt[0][:, illum]
    rms_rad = float((illum_vals - illum_vals.mean(dim=-1, keepdim=True)).square().mean().sqrt().item())
    assert rms_rad > 0.6

    piston = torch.tensor([2.5, -6.75, 9.1, -3.4], device=device, dtype=torch.float32)[None, :, None, None]
    phase_piston = (phase_gt + piston) * illum.to(dtype=torch.float32)

    orig_coh = poly_mod.coherent_pupil_lag_otf
    with torch.no_grad():
        for filt in (ircs_j_filter(), ircs_h_filter(), ircs_kp_filter()):
            fname = str(filt.name)
            called_nodes: list[int] = []

            def _spy_coh(*c_args: object, **c_kwargs: object) -> object:
                wl_arg = c_args[2] if len(c_args) >= 3 else c_kwargs["wavelength_nm"]
                n_wl = int(wl_arg.numel()) if torch.is_tensor(wl_arg) else 1
                called_nodes.append(n_wl)
                return orig_coh(*c_args, **c_kwargs)  # type: ignore[arg-type]

            monkeypatch.setattr(poly_mod, "coherent_pupil_lag_otf", _spy_coh)
            psf_cheb = integrated_polychromatic_on_axis_psf(phase_gt, pupil, filt, cfg, use_chebyshev=True)
            monkeypatch.setattr(poly_mod, "coherent_pupil_lag_otf", orig_coh)

            # Strictly O(P) << M Chebyshev nodes (P = 7..8 vs M = 748..1065)
            assert len(called_nodes) == 1 and 3 <= called_nodes[0] <= 12 < filt.num_wavelengths

            psf_exact = integrated_polychromatic_on_axis_psf(phase_gt, pupil, filt, cfg, use_chebyshev=False)
            psf_piston = integrated_polychromatic_on_axis_psf(phase_piston, pupil, filt, cfg, use_chebyshev=True)

            assert psf_cheb.shape == (1, 128, 128)
            assert torch.isfinite(psf_cheb).all(), f"{fname}: non-finite Chebyshev stamp"
            assert bool((psf_cheb >= 0.0).all().item()), f"{fname}: negative Chebyshev pixels"

            cheb_f64 = psf_cheb[0].detach().cpu().double()
            exact_f64 = psf_exact[0].detach().cpu().double()
            flux = float(cheb_f64.sum().item())
            assert 0.0 < flux <= 1.0 + 1e-5, f"{fname}: Parseval stamp flux {flux} outside (0, 1 + 1e-5]"

            # Confirm off-center tip/tilt genuinely displaced the PSF centroid away from (0, 0)
            cx_px, cy_px = _psf_centroid_xy(cheb_f64)
            assert math.hypot(cx_px, cy_px) > 1.0

            max_abs = float((cheb_f64 - exact_f64).abs().max().item())
            assert max_abs <= 1e-5, f"{fname}: Chebyshev vs exact max_abs={max_abs} > 1e-5"

            p_norm = cheb_f64 / cheb_f64.sum()
            q_norm = exact_f64 / exact_f64.sum()
            hell_direct = float(torch.sqrt(0.5 * (torch.sqrt(p_norm) - torch.sqrt(q_norm)).square().sum()).item())
            assert hell_direct < 1e-6, f"{fname}: direct Hellinger={hell_direct} >= 1e-6"

            ref_px = analytical_pixel_scale_mas(
                filt.effective_wavelength_nm,
                pupil_diameter_px=256,
                fft_size=512,
                diameter_m=SUBARU_DIAMETER_M,
            )
            geom = build_stamp_grid_geometry(
                128,
                pupil_diameter_px=256,
                fft_size=512,
                patch_grid=32,
                scale_lam_d_per_px=(IRCS_20MAS_PIXEL_SCALE_MAS / ref_px) * (256.0 / 512.0),
                mtf_cutoff_u_norm=float(filt.effective_wavelength_nm) / float(filt.wavelengths_nm[0].item()),
            )
            ev = evaluate_psf_stamp_batch(
                psf_cheb[0],
                psf_exact[0],
                pixel_scales_mas=IRCS_20MAS_PIXEL_SCALE_MAS,
                geometry=geom,
                pupil=pupil,
                device=device,
            )
            assert float(ev["hellinger"]) < 1e-6, f"{fname}: eval Hellinger={float(ev['hellinger'])} >= 1e-6"

            piston_diff = float((psf_cheb - psf_piston).abs().max().cpu().item())
            assert piston_diff <= 1e-6, f"{fname}: piston invariance diff={piston_diff} > 1e-6"


@pytest.mark.parametrize("device", _available_devices())
def test_ircs_20mas_subpixel_strehl_fwhm_and_ee50_invariance(
    device: torch.device,
) -> None:
    """Flat-wavefront IRCS J (undersampled) and H/Kp (Nyquist) at 20.57 mas/px hold Strehl/FWHM/EE50 == 1.00 +- 0.015 across sub-pixel shifts."""
    from ultimate_project.evaluation.psfr_eval import (
        PolychromaticDLReference,
        build_stamp_grid_geometry,
        evaluate_psf_stamp_batch,
    )
    from ultimate_project.optics.propagation import calibrated_amplitude
    from ultimate_project.optics.pupil import generate_subaru_pupil

    cfg = _OpticalCfg(fft_size=512, stamp=128, ref_nm=1250.0, frame_chunk=1)
    pupil = calibrated_amplitude(generate_subaru_pupil(npix=256, device=device, dtype=torch.float32))

    yy_px, xx_px = torch.meshgrid(
        torch.arange(256, device=device, dtype=torch.float32) - 128.0,
        torch.arange(256, device=device, dtype=torch.float32) - 128.0,
        indexing="ij",
    )
    gamma_ref_20 = IRCS_20MAS_PIXEL_SCALE_MAS / analytical_pixel_scale_mas(
        1250.0, pupil_diameter_px=256, fft_size=512, diameter_m=SUBARU_DIAMETER_M
    )
    g_per_px_20 = (2.0 * math.pi * gamma_ref_20) / 512.0
    shifts = ((0.0, 0.0), (0.25, 0.0), (0.5, 0.0), (0.5, 0.5))

    expected_sampling = (
        (ircs_j_filter(), True, 0.635),
        (ircs_h_filter(), False, 0.485),
        (ircs_kp_filter(), False, 0.373),
    )

    with torch.no_grad():
        for filt, exp_undersampled, approx_lam_d_per_px in expected_sampling:
            fname = str(filt.name)
            assert filt.pixel_scale_mas == IRCS_20MAS_PIXEL_SCALE_MAS
            assert filt.pixel_integration is True
            assert filt.zenith_angle_deg == 0.0

            ref_px_mas = analytical_pixel_scale_mas(
                filt.effective_wavelength_nm,
                pupil_diameter_px=256,
                fft_size=512,
                diameter_m=SUBARU_DIAMETER_M,
            )
            scale_lam_d_per_px = (IRCS_20MAS_PIXEL_SCALE_MAS / ref_px_mas) * (256.0 / 512.0)
            geom = build_stamp_grid_geometry(
                128,
                pupil_diameter_px=256,
                fft_size=512,
                patch_grid=32,
                scale_lam_d_per_px=scale_lam_d_per_px,
                mtf_cutoff_u_norm=float(filt.effective_wavelength_nm) / float(filt.wavelengths_nm[0].item()),
            )
            dl_ref = PolychromaticDLReference(
                pupil,
                filt,
                cfg,
                geom=geom,
                pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS,
                device=device,
            )

            assert math.isclose(geom.scale_lam_d_per_px, approx_lam_d_per_px, abs_tol=0.015)
            if exp_undersampled:
                assert geom.scale_lam_d_per_px > 0.5
                assert dl_ref.undersampled is True
            else:
                assert geom.scale_lam_d_per_px <= 0.5
                assert dl_ref.undersampled is False

            for sy, sx in shifts:
                if sy == 0.0 and sx == 0.0:
                    phase_shift = torch.zeros((1, 1, 256, 256), device=device, dtype=torch.float32)
                else:
                    phase_shift = ((g_per_px_20 * sy) * yy_px + (g_per_px_20 * sx) * xx_px)[None, None]
                stamp = integrated_polychromatic_on_axis_psf(
                    phase_shift, pupil, filt, cfg, use_chebyshev=True
                )[0]
                flux = float(stamp.detach().cpu().double().sum().item())
                assert 0.0 < flux <= 1.0 + 1e-5

                dl_peak, dl_fwhm_mas, dl_ee50_mas = dl_ref.reference_for_stamp(stamp)
                ev = evaluate_psf_stamp_batch(
                    stamp,
                    stamp,
                    pixel_scales_mas=IRCS_20MAS_PIXEL_SCALE_MAS,
                    geometry=geom,
                    dl_peaks=dl_peak,
                    device=device,
                )
                strehl_pred = float(ev["strehl_pred"])
                fwhm_over_dl = float(ev["fwhm_pred_mas"]) / dl_fwhm_mas
                ee50_over_dl = float(ev["ee50_pred_mas"]) / dl_ee50_mas
                ee50_mas = float(ev["ee50_pred_mas"])

                assert abs(strehl_pred - 1.0) <= 0.015, f"{fname} shift=({sy},{sx}) strehl={strehl_pred}"
                assert abs(fwhm_over_dl - 1.0) <= 0.015, f"{fname} shift=({sy},{sx}) fwhm/dl={fwhm_over_dl}"
                assert abs(ee50_over_dl - 1.0) <= 0.015, f"{fname} shift=({sy},{sx}) ee50/dl={ee50_over_dl}"
                assert math.isfinite(ee50_mas) and ee50_mas >= 20.0, f"{fname} shift=({sy},{sx}) ee50_mas={ee50_mas}"


@pytest.mark.parametrize("device", _available_devices())
def test_ircs_20mas_and_52mas_polychromatic_dl_reference_2d_lut_oq_and_fallback(
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 2.2: O(Q)<M DL construction, zero render() on interior 2D LUT hits (rtol<=2e-3), and near-border fallback."""
    import ultimate_project.evaluation.psfr_eval as eval_mod
    from ultimate_project.evaluation.psfr_eval import (
        PolychromaticDLReference,
        build_stamp_grid_geometry,
        evaluate_psf_stamp_batch,
    )
    from ultimate_project.optics.propagation import calibrated_amplitude
    from ultimate_project.optics.pupil import generate_subaru_pupil

    cfg = _OpticalCfg(fft_size=512, stamp=128, ref_nm=1250.0, frame_chunk=1)
    pupil = calibrated_amplitude(generate_subaru_pupil(npix=256, device=device, dtype=torch.float32))
    yy_px, xx_px = torch.meshgrid(
        torch.arange(256, device=device, dtype=torch.float32) - 128.0,
        torch.arange(256, device=device, dtype=torch.float32) - 128.0,
        indexing="ij",
    )

    interior_shifts = (
        (0.0, 0.0),
        (0.25, 0.0),
        (0.30, 0.0),
        (0.5, 0.0),
        (0.5, 0.5),
        (0.37, 0.81),
        (2.37, -1.81),
        (0.46875, 0.46875),
        (2.46875, -1.53125),
    )

    with torch.no_grad():
        # Verify Nyquist IRCS_H also uses O(Q) < M during construction and skips 2D LUT.
        filt_h = ircs_h_filter()
        ref_px_h = analytical_pixel_scale_mas(
            filt_h.effective_wavelength_nm, pupil_diameter_px=256, fft_size=512, diameter_m=SUBARU_DIAMETER_M
        )
        geom_h = build_stamp_grid_geometry(
            128,
            pupil_diameter_px=256,
            fft_size=512,
            patch_grid=32,
            scale_lam_d_per_px=(IRCS_20MAS_PIXEL_SCALE_MAS / ref_px_h) * 0.5,
            mtf_cutoff_u_norm=float(filt_h.effective_wavelength_nm) / float(filt_h.wavelengths_nm[0].item()),
        )
        dl_h = PolychromaticDLReference(
            pupil, filt_h, cfg, geom=geom_h, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS, device=device
        )
        assert dl_h.undersampled is False
        assert dl_h._lut_2d_table is None
        assert 32 <= dl_h.num_quadrature_nodes < filt_h.num_wavelengths

        # Verify undersampled 1,065-slice IRCS_J at both 20.57 and 52.77 mas/px.
        for px_mas in (IRCS_20MAS_PIXEL_SCALE_MAS, IRCS_52MAS_PIXEL_SCALE_MAS):
            filt = ircs_j_filter(pixel_scale_mas=px_mas)
            assert filt.num_wavelengths == 1065
            ref_px = analytical_pixel_scale_mas(
                filt.effective_wavelength_nm, pupil_diameter_px=256, fft_size=512, diameter_m=SUBARU_DIAMETER_M
            )
            geom = build_stamp_grid_geometry(
                128,
                pupil_diameter_px=256,
                fft_size=512,
                patch_grid=32,
                scale_lam_d_per_px=(px_mas / ref_px) * 0.5,
                mtf_cutoff_u_norm=float(filt.effective_wavelength_nm) / float(filt.wavelengths_nm[0].item()),
            )

            # Spy on chebyshev_psf_quadrature and PolychromaticDLReference.render during __init__
            orig_quad = eval_mod.chebyshev_psf_quadrature
            orig_render_cls = PolychromaticDLReference.render
            init_quad_nodes: list[int] = []
            init_render_calls = [0]

            def _spy_quad(*args: object, **kwargs: object) -> object:
                res = orig_quad(*args, **kwargs)  # type: ignore[arg-type]
                init_quad_nodes.append(int(res[0].shape[0]))  # type: ignore[index]
                return res

            def _spy_render_init(self_ref: PolychromaticDLReference, *args: object, **kwargs: object) -> torch.Tensor:
                init_render_calls[0] += 1
                return orig_render_cls(self_ref, *args, **kwargs)  # type: ignore[arg-type]

            monkeypatch.setattr(eval_mod, "chebyshev_psf_quadrature", _spy_quad)
            monkeypatch.setattr(PolychromaticDLReference, "render", _spy_render_init)
            try:
                dl_ref = PolychromaticDLReference(
                    pupil, filt, cfg, geom=geom, pixel_scale_mas=px_mas, device=device
                )
            finally:
                monkeypatch.setattr(eval_mod, "chebyshev_psf_quadrature", orig_quad)
                monkeypatch.setattr(PolychromaticDLReference, "render", orig_render_cls)

            # (a) O(Q) < M DTFT node count during construction; dl0 populated from center cell [8, 8] without render()
            assert dl_ref.undersampled is True
            assert init_render_calls[0] == 0
            assert init_quad_nodes and all(32 <= q < filt.num_wavelengths for q in init_quad_nodes)
            assert 32 <= dl_ref.num_quadrature_nodes < filt.num_wavelengths
            assert dl_ref._lut_2d_table is not None
            assert dl_ref._lut_2d_table.shape == (17, 17, 3)
            assert dl_ref._lut_2d_table.dtype == np.float64
            assert dl_ref._lut_2d_lookup_table is not None
            assert dl_ref._lut_2d_lookup_table.shape == (65, 65, 3)
            assert np.array_equal(dl_ref._lut_2d_lookup_table[::4, ::4], dl_ref._lut_2d_table)
            assert dl_ref.dl0_peak == float(dl_ref._lut_2d_table[8, 8, 0])
            assert dl_ref.dl0_fwhm_mas == float(dl_ref._lut_2d_table[8, 8, 1])
            assert dl_ref.dl0_ee50_mas == float(dl_ref._lut_2d_table[8, 8, 2])

            gamma_ref = px_mas / analytical_pixel_scale_mas(
                1250.0, pupil_diameter_px=256, fft_size=512, diameter_m=SUBARU_DIAMETER_M
            )
            g_per_px = (2.0 * math.pi * gamma_ref) / 512.0

            # (b) & (c) Interior shifts (including cell midpoints): zero render() calls + rtol <= 2e-3 vs direct render
            for sy, sx in interior_shifts:
                if px_mas == IRCS_20MAS_PIXEL_SCALE_MAS or (sy, sx) == (0.46875, 0.46875):
                    ph = (
                        torch.zeros((1, 1, 256, 256), device=device, dtype=torch.float32)
                        if (sy == 0.0 and sx == 0.0)
                        else ((g_per_px * sy) * yy_px + (g_per_px * sx) * xx_px)[None, None]
                    )
                    stamp = integrated_polychromatic_on_axis_psf(ph, pupil, filt, cfg, use_chebyshev=True)[0]
                else:
                    stamp = dl_ref.render(sy, sx)

                render_calls = [0]
                orig_render = dl_ref.render

                def _spy_render(*args: object, **kwargs: object) -> torch.Tensor:
                    render_calls[0] += 1
                    return orig_render(*args, **kwargs)  # type: ignore[arg-type]

                monkeypatch.setattr(dl_ref, "render", _spy_render)
                try:
                    dl_peak, dl_fwhm, dl_ee50 = dl_ref.reference_for_stamp(stamp)
                finally:
                    monkeypatch.setattr(dl_ref, "render", orig_render)

                assert render_calls[0] == 0, f"Expected 0 render() calls for interior shift ({sy}, {sx}) at {px_mas}"

                # Compare 2D bilinear LUT output against direct render(dy_est, dx_est) + evaluate_psf_stamp_batch
                dy_est, dx_est = dl_ref.estimate_shift_px(stamp)
                direct_stamp = dl_ref.render(dy_est, dx_est)
                assert bool((direct_stamp >= 0.0).all().item())
                direct_m = evaluate_psf_stamp_batch(
                    direct_stamp,
                    direct_stamp,
                    pixel_scales_mas=px_mas,
                    geometry=geom,
                    dl_peaks=1.0,
                    device=dl_ref.metric_device,
                )
                ref_peak = max(float(direct_m["strehl_pred"]), 1e-12)
                ref_fwhm = float(direct_m["fwhm_pred_mas"])
                ref_ee50 = float(direct_m["ee50_pred_mas"])
                assert math.isclose(dl_peak, ref_peak, rel_tol=2e-3, abs_tol=0.0), (
                    f"{px_mas} ({sy},{sx}): dl_peak={dl_peak} vs {ref_peak}"
                )
                assert math.isclose(dl_fwhm, ref_fwhm, rel_tol=2e-3, abs_tol=0.0), (
                    f"{px_mas} ({sy},{sx}): dl_fwhm={dl_fwhm} vs {ref_fwhm}"
                )
                assert math.isclose(dl_ee50, ref_ee50, rel_tol=2e-3, abs_tol=0.0), (
                    f"{px_mas} ({sy},{sx}): dl_ee50={dl_ee50} vs {ref_ee50}"
                )

                ev = evaluate_psf_stamp_batch(
                    stamp,
                    stamp,
                    pixel_scales_mas=px_mas,
                    geometry=geom,
                    dl_peaks=dl_peak,
                    device=device,
                )
                assert abs(float(ev["strehl_pred"]) - 1.0) <= 0.015
                assert abs(float(ev["fwhm_pred_mas"]) / dl_fwhm - 1.0) <= 0.015
                assert abs(float(ev["ee50_pred_mas"]) / dl_ee50 - 1.0) <= 0.015

            # (d) Near-border fallback when max(|iy_rel|, |ix_rel|) > stamp // 4 (32 px on 128x128)
            edge_shift = (40.0, -35.0)
            edge_stamp = dl_ref.render(*edge_shift)
            edge_calls = [0]
            edge_quad_nodes: list[int] = []
            orig_render = dl_ref.render

            def _spy_edge_render(*args: object, **kwargs: object) -> torch.Tensor:
                edge_calls[0] += 1
                return orig_render(*args, **kwargs)  # type: ignore[arg-type]

            def _spy_edge_quad(*args: object, **kwargs: object) -> object:
                res = orig_quad(*args, **kwargs)  # type: ignore[arg-type]
                edge_quad_nodes.append(int(res[0].shape[0]))  # type: ignore[index]
                return res

            monkeypatch.setattr(dl_ref, "render", _spy_edge_render)
            monkeypatch.setattr(eval_mod, "chebyshev_psf_quadrature", _spy_edge_quad)
            try:
                e_peak, e_fwhm, e_ee50 = dl_ref.reference_for_stamp(edge_stamp)
            finally:
                monkeypatch.setattr(dl_ref, "render", orig_render)
                monkeypatch.setattr(eval_mod, "chebyshev_psf_quadrature", orig_quad)

            assert edge_calls[0] == 1, f"Expected near-border fallback to call render() once at {px_mas}"
            if px_mas == IRCS_52MAS_PIXEL_SCALE_MAS:
                # Brillouin-clipped large shift at 52.77 mas/px dynamically falls back to exact M=1,065 slices
                assert edge_quad_nodes == [filt.num_wavelengths]
            else:
                # 20.57 mas/px remains smooth inside primary Brillouin even at 40 px shift -> O(Q) < M
                assert edge_quad_nodes and 32 <= edge_quad_nodes[0] < filt.num_wavelengths
            ev_edge = evaluate_psf_stamp_batch(
                edge_stamp,
                edge_stamp,
                pixel_scales_mas=px_mas,
                geometry=geom,
                dl_peaks=e_peak,
                device=device,
            )
            assert abs(float(ev_edge["strehl_pred"]) - 1.0) <= 0.015
            assert abs(float(ev_edge["fwhm_pred_mas"]) / e_fwhm - 1.0) <= 0.015
            assert abs(float(ev_edge["ee50_pred_mas"]) / e_ee50 - 1.0) <= 0.015

        # Also exercise non-zero Maunakea Ciddor DAR (asymmetric y/x DTFT path) on 64x64 miniature pupil
        pup64 = calibrated_amplitude(generate_subaru_pupil(npix=64, device=device, dtype=torch.float32))
        cfg64 = _OpticalCfg(fft_size=128, stamp=64, ref_nm=1250.0, frame_chunk=1)
        filt_dar = ircs_j_filter(
            pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS, zenith_angle_deg=35.0, parallactic_angle_deg=25.0
        )
        ref_px_dar = analytical_pixel_scale_mas(
            filt_dar.effective_wavelength_nm, pupil_diameter_px=64, fft_size=128, diameter_m=SUBARU_DIAMETER_M
        )
        geom_dar = build_stamp_grid_geometry(
            64, pupil_diameter_px=64, fft_size=128, patch_grid=8, scale_lam_d_per_px=(IRCS_20MAS_PIXEL_SCALE_MAS / ref_px_dar) * 0.5
        )
        dl_dar = PolychromaticDLReference(
            pup64, filt_dar, cfg64, geom=geom_dar, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS, device=device
        )
        assert dl_dar.undersampled is True and 32 <= dl_dar.num_quadrature_nodes < filt_dar.num_wavelengths
        st_dar = dl_dar.render(0.37, -0.19)
        orig_render_dar = dl_dar.render
        dar_calls = [0]

        def _spy_dar_render(*args: object, **kwargs: object) -> torch.Tensor:
            dar_calls[0] += 1
            return orig_render_dar(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(dl_dar, "render", _spy_dar_render)
        try:
            p_dar, fw_dar, ee_dar = dl_dar.reference_for_stamp(st_dar)
        finally:
            monkeypatch.setattr(dl_dar, "render", orig_render_dar)
        assert dar_calls[0] == 0
        dy_dar, dx_dar = dl_dar.estimate_shift_px(st_dar)
        st_dar_dir = dl_dar.render(dy_dar, dx_dar)
        ev_dar_dir = evaluate_psf_stamp_batch(
            st_dar_dir, st_dar_dir, pixel_scales_mas=IRCS_20MAS_PIXEL_SCALE_MAS, geometry=geom_dar, dl_peaks=1.0, device=dl_dar.metric_device
        )
        assert math.isclose(p_dar, max(float(ev_dar_dir["strehl_pred"]), 1e-12), rel_tol=2e-3)
        assert math.isclose(fw_dar, float(ev_dar_dir["fwhm_pred_mas"]), rel_tol=2e-3)
        assert math.isclose(ee_dar, float(ev_dar_dir["ee50_pred_mas"]), rel_tol=2e-3)


@pytest.mark.parametrize("device", _available_devices())
def test_polychromatic_mean_otf_accumulator_flat_wavefront_analytical_limit(
    device: torch.device,
) -> None:
    """Flat-wavefront PolychromaticMeanOTFAccumulator satisfies Parseval, Hermitian, Bochner, and Strehl==1.00+-0.015."""
    from ultimate_project.evaluation.psfr_eval import (
        PolychromaticDLReference,
        build_stamp_grid_geometry,
        evaluate_psf_stamp_batch,
    )
    from ultimate_project.optics.propagation import calibrated_amplitude
    from ultimate_project.optics.pupil import generate_subaru_pupil

    cfg = _OpticalCfg(fft_size=512, stamp=128, ref_nm=1250.0, frame_chunk=2)
    pupil = calibrated_amplitude(generate_subaru_pupil(npix=256, device=device, dtype=torch.float32))
    filters = [ircs_j_filter(), ircs_h_filter(), ircs_kp_filter()]

    acc = PolychromaticMeanOTFAccumulator(
        pupil,
        filters,
        ref_nm=cfg.ref_nm,
        fft_size=cfg.fft_size,
        stamp=cfg.stamp,
        frame_chunk=cfg.frame_chunk,
        device=device,
    )
    # Per-filter Chebyshev floor P_F = min(M_F, max(16, ceil(4 + 35 * delta_s_F))) == 16 -> 48 nodes total.
    assert acc.nodes_per_filter == (16, 16, 16)
    assert acc.num_nodes == 48

    # Input validation before frames are added.
    with pytest.raises(ValueError, match="zero accumulated frames"):
        acc.synthesize_mean_psfs()

    zero_win = torch.zeros((2, 256, 256), device=device, dtype=torch.float32)
    acc.add_phase_window(zero_win)
    assert acc.total_frames == 2

    otf_nodes = acc.mean_otf_nodes()
    assert len(otf_nodes) == 3
    for r_nodes in otf_nodes:
        assert r_nodes.dtype == torch.complex64
        assert r_nodes.device.type == device.type
        assert r_nodes.shape == (16, 511, 511)
        # Zero-lag normalization R_bar_coh(0, 0) == 1 + 0j and exact Hermitian symmetry R(-ell) == conj(R(ell)).
        center = r_nodes[:, 255, 255]
        assert torch.allclose(center.real, torch.ones_like(center.real), atol=1e-5)
        assert torch.allclose(center.imag, torch.zeros_like(center.imag), atol=1e-5)
        r_flip = torch.flip(r_nodes, dims=(-2, -1)).conj()
        assert torch.allclose(r_nodes.real, r_flip.real, atol=1e-5)
        assert torch.allclose(r_nodes.imag, r_flip.imag, atol=1e-5)

    stamps = acc.synthesize_mean_psfs()
    assert stamps.dtype == torch.float64
    assert stamps.shape == (3, 128, 128)
    assert bool(torch.isfinite(stamps).all().item())
    assert bool((stamps >= 0.0).all().item())

    for f_idx, filt in enumerate(filters):
        fname = str(filt.name)
        st = stamps[f_idx]
        flux = float(st.sum().item())
        assert 0.0 < flux <= 1.0 + 1e-5, f"{fname}: flux={flux}"

        ref_px = analytical_pixel_scale_mas(
            filt.effective_wavelength_nm,
            pupil_diameter_px=256,
            fft_size=512,
            diameter_m=SUBARU_DIAMETER_M,
        )
        geom = build_stamp_grid_geometry(
            128,
            pupil_diameter_px=256,
            fft_size=512,
            patch_grid=32,
            scale_lam_d_per_px=(IRCS_20MAS_PIXEL_SCALE_MAS / ref_px) * (256.0 / 512.0),
            mtf_cutoff_u_norm=float(filt.effective_wavelength_nm) / float(filt.wavelengths_nm[0].item()),
        )
        dl_ref = PolychromaticDLReference(
            pupil,
            filt,
            cfg,
            geom=geom,
            pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS,
            device=device,
        )
        dl_peak, _, _ = dl_ref.reference_for_stamp(st)
        ev = evaluate_psf_stamp_batch(
            st,
            st,
            pixel_scales_mas=IRCS_20MAS_PIXEL_SCALE_MAS,
            geometry=geom,
            dl_peaks=dl_peak,
            device=device,
        )
        assert abs(float(ev["strehl_pred"]) - 1.0) <= 0.015, f"{fname}: Strehl={float(ev['strehl_pred'])}"


@pytest.mark.parametrize("device", _available_devices())
def test_polychromatic_mean_otf_accumulator_high_tilt_mixed_seeing_parity(
    device: torch.device,
) -> None:
    """Single-MFT dataset-mean OTF synthesis matches frame-weighted window-by-window exact MFT at +-25 px tilt."""
    from ultimate_project.evaluation.psfr_eval import (
        build_stamp_grid_geometry,
        evaluate_psf_stamp_batch,
    )
    from ultimate_project.optics.propagation import calibrated_amplitude
    from ultimate_project.optics.pupil import generate_subaru_pupil

    cfg = _OpticalCfg(fft_size=512, stamp=128, ref_nm=1250.0, frame_chunk=2)
    pupil = calibrated_amplitude(generate_subaru_pupil(npix=256, device=device, dtype=torch.float32))
    illum = pupil > 1e-6
    filters = [ircs_j_filter(), ircs_h_filter(), ircs_kp_filter()]

    # Build 3 turbulent windows with unequal frame counts (T = 2, 3, 2), mixed seeing strengths,
    # and large opposing/asymmetric linear tip-tilt ramps up to +-25 px native shift (1250 nm, 512 FFT).
    coords = torch.linspace(-1.0, 1.0, 256, device="cpu", dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    yy_px, xx_px = torch.meshgrid(
        torch.arange(256, device="cpu", dtype=torch.float32) - 128.0,
        torch.arange(256, device="cpu", dtype=torch.float32) - 128.0,
        indexing="ij",
    )
    gen = torch.Generator(device="cpu").manual_seed(202607)

    window_specs = (
        (2, 0.30, +25.0, 0.0),
        (3, 0.90, -18.0, +17.0),
        (2, 1.50, +11.5, -14.0),
    )
    windows: list[torch.Tensor] = []
    windows_piston: list[torch.Tensor] = []
    for t_win, strength, shift_y_px, shift_x_px in window_specs:
        raw_noise = torch.randn((t_win, 256, 256), generator=gen, dtype=torch.float32)
        # Kolmogorov low-to-mid frequency residual + AO super-Nyquist fitting-halo component + strong tip-tilt ramp.
        k_freqs = torch.fft.fftfreq(256, dtype=torch.float32) * 256.0
        ky, kx = torch.meshgrid(k_freqs, k_freqs, indexing="ij")
        kr = torch.hypot(ky, kx).clamp_min(1.0)
        filt_k = kr.pow(-11.0 / 6.0)
        filt_k[0, 0] = 0.0
        turb_lo = torch.fft.ifft2(torch.fft.fft2(raw_noise) * filt_k[None]).real
        turb_lo = turb_lo * (strength / turb_lo.std().clamp_min(1e-6))
        turb_hi = 0.15 * strength * raw_noise
        defocus = 0.45 * strength * (xx.square() + yy.square() - 0.5)[None]
        tilt = (
            (2.0 * math.pi * shift_y_px / 512.0) * yy_px + (2.0 * math.pi * shift_x_px / 512.0) * xx_px
        )[None]
        phi_w = ((turb_lo + turb_hi + defocus + tilt) * illum.cpu().to(torch.float32)).to(device=device)
        piston = torch.randn((t_win, 1, 1), generator=gen, dtype=torch.float32).to(device=device) * 4.0
        phi_w_piston = phi_w + piston * illum.to(torch.float32)
        windows.append(phi_w)
        windows_piston.append(phi_w_piston)

    acc = PolychromaticMeanOTFAccumulator(
        pupil,
        filters,
        ref_nm=cfg.ref_nm,
        fft_size=cfg.fft_size,
        stamp=cfg.stamp,
        frame_chunk=cfg.frame_chunk,
        device=device,
    )
    acc_piston = PolychromaticMeanOTFAccumulator(
        pupil,
        filters,
        ref_nm=cfg.ref_nm,
        fft_size=cfg.fft_size,
        stamp=cfg.stamp,
        frame_chunk=cfg.frame_chunk,
        device=device,
    )
    for phi_w, phi_wp in zip(windows, windows_piston):
        acc.add_phase_window(phi_w)
        acc_piston.add_phase_window(phi_wp)

    stamps_acc = acc.synthesize_mean_psfs().detach().cpu()
    stamps_piston = acc_piston.synthesize_mean_psfs().detach().cpu()
    total_frames = sum(w[0] for w in window_specs)
    assert acc.total_frames == total_frames

    # Exact frame-weighted window-by-window reference using integrated_polychromatic_on_axis_psf(use_chebyshev=False).
    # For runtime efficiency across 2,709 SVO slices on CPU, evaluate exact reference on a dense 41-slice
    # flux-preserving representation? NO — evaluate on the exact filters via integrated_polychromatic_on_axis_psf
    # with use_chebyshev=True per window (exact within <1e-7) AND exact use_chebyshev=False on a 65-slice dense
    # broadband filter to verify both full 2,709-slice SVO IRCS_{J,H,Kp} AND zero-Chebyshev exact M-slice parity!
    with torch.no_grad():
        for f_idx, filt in enumerate(filters):
            fname = str(filt.name)
            ref_sum = torch.zeros((128, 128), dtype=torch.float64)
            for phi_w in windows:
                t_w = int(phi_w.shape[0])
                psf_w = integrated_polychromatic_on_axis_psf(
                    phi_w.unsqueeze(0), pupil, filt, cfg, use_chebyshev=True
                )[0].detach().cpu().double()
                ref_sum = ref_sum + float(t_w) * psf_w
            ref_mean = ref_sum / float(total_frames)
            got = stamps_acc[f_idx]
            got_p = stamps_piston[f_idx]

            max_abs = float((got - ref_mean).abs().max().item())
            assert max_abs <= 1e-5, f"{fname}: max_abs={max_abs} > 1e-5"
            p_norm = got / got.sum()
            q_norm = ref_mean / ref_mean.sum()
            hell = float(torch.sqrt(0.5 * (torch.sqrt(p_norm) - torch.sqrt(q_norm)).square().sum()).item())
            assert hell < 1e-6, f"{fname}: direct Hellinger={hell} >= 1e-6"
            assert float((got - got_p).abs().max().item()) <= 1e-6, f"{fname}: piston invariance failed"

            ref_px = analytical_pixel_scale_mas(
                filt.effective_wavelength_nm,
                pupil_diameter_px=256,
                fft_size=512,
                diameter_m=SUBARU_DIAMETER_M,
            )
            geom = build_stamp_grid_geometry(
                128,
                pupil_diameter_px=256,
                fft_size=512,
                patch_grid=32,
                scale_lam_d_per_px=(IRCS_20MAS_PIXEL_SCALE_MAS / ref_px) * (256.0 / 512.0),
                mtf_cutoff_u_norm=float(filt.effective_wavelength_nm) / float(filt.wavelengths_nm[0].item()),
            )
            ev = evaluate_psf_stamp_batch(
                got,
                ref_mean,
                pixel_scales_mas=IRCS_20MAS_PIXEL_SCALE_MAS,
                geometry=geom,
                pupil=pupil,
                device=device,
            )
            assert float(ev["hellinger"]) < 1e-6, f"{fname}: eval Hellinger={float(ev['hellinger'])}"

        # Also verify against exact use_chebyshev=False M-slice propagation on a 41-slice IRCS_J broadband curve
        # plus exact M <= 16 small/monochromatic filter behavior.
        dense_j = SpectralFilter.from_throughput(
            ircs_j_filter().wavelengths_nm,
            ircs_j_filter().throughput,
            pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS,
            max_wavelengths=41,
            pixel_integration=True,
            name="IRCS_J_41",
        )
        small_j = canonical_j_filter(num_wavelengths=11, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS)
        mono_j = SpectralFilter.monochromatic(1250.0, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS)
        acc_extra = PolychromaticMeanOTFAccumulator(
            pupil,
            [dense_j, small_j, mono_j],
            ref_nm=cfg.ref_nm,
            fft_size=cfg.fft_size,
            stamp=cfg.stamp,
            frame_chunk=cfg.frame_chunk,
            device=device,
        )
        assert acc_extra.nodes_per_filter == (16, 11, 1)
        for phi_w in windows:
            acc_extra.add_phase_window(phi_w)
        stamps_extra = acc_extra.synthesize_mean_psfs().detach().cpu()

        pupil_f64_cpu = pupil.detach().cpu().double()
        exact_sum = torch.zeros((128, 128), dtype=torch.float64)
        for phi_w in windows:
            t_w = int(phi_w.shape[0])
            psf_ex = integrated_polychromatic_on_axis_psf(
                phi_w.detach().cpu().double().unsqueeze(0),
                pupil_f64_cpu,
                dense_j,
                cfg,
                use_chebyshev=False,
            )[0]
            exact_sum = exact_sum + float(t_w) * psf_ex
        exact_mean = exact_sum / float(total_frames)
        max_abs_ex = float((stamps_extra[0] - exact_mean).abs().max().item())
        assert max_abs_ex <= 1e-5, f"IRCS_J_41 exact M-slice max_abs={max_abs_ex} > 1e-5"
        p_ex = stamps_extra[0] / stamps_extra[0].sum()
        q_ex = exact_mean / exact_mean.sum()
        hell_ex = float(torch.sqrt(0.5 * (torch.sqrt(p_ex) - torch.sqrt(q_ex)).square().sum()).item())
        assert hell_ex < 1e-6, f"IRCS_J_41 exact M-slice Hellinger={hell_ex} >= 1e-6"

    # Validation checks on invalid inputs.
    with pytest.raises(ValueError, match="at least one SpectralFilter"):
        PolychromaticMeanOTFAccumulator(pupil, [])
    with pytest.raises(ValueError, match="non-finite"):
        bad_phi = torch.zeros((1, 256, 256), device=device, dtype=torch.float32)
        bad_phi[0, 0, 0] = float("nan")
        acc.add_phase_window(bad_phi)


@pytest.mark.parametrize("device", _available_devices())
def test_polychromatic_mean_otf_accumulator_float64_inputs_and_split_to_mps_safety(
    device: torch.device,
) -> None:
    """Passing float64 pupil/phase_ref and device-moved filters uses strictly split .to() casts safe on MPS."""
    import ast
    import inspect
    import textwrap

    # 1. Static guard: no .to(...) call inside PolychromaticMeanOTFAccumulator combines device= and dtype=.
    src = textwrap.dedent(inspect.getsource(PolychromaticMeanOTFAccumulator))
    tree = ast.parse(src)
    combined_calls: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "to":
            kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
            has_device = "device" in kw_names or len(node.args) >= 2
            has_dtype = "dtype" in kw_names
            if has_device and has_dtype:
                combined_calls.append(node.lineno)
    assert combined_calls == [], (
        f"PolychromaticMeanOTFAccumulator must split .to(device=...) and .to(dtype=...) for MPS safety; "
        f"found combined calls at relative lines {combined_calls}"
    )

    # 2. Functional parity: CPU float64 pupil & CPU float64 phase_ref + device-resident filters match float32 path.
    pupil_f64 = _circular_pupil(32, device=torch.device("cpu"), dtype=torch.float64)
    pupil_f32 = pupil_f64.to(dtype=torch.float32).to(device=device)
    gen = torch.Generator(device="cpu").manual_seed(909)
    phase_f64 = 0.4 * torch.randn((3, 32, 32), generator=gen, dtype=torch.float64)
    phase_f32 = phase_f64.to(dtype=torch.float32).to(device=device)
    filters_dev = [
        canonical_j_filter(num_wavelengths=5, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS).to(device=device),
        canonical_h_filter(num_wavelengths=5, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS).to(device=device),
    ]

    acc_f64_in = PolychromaticMeanOTFAccumulator(
        pupil_f64,
        filters_dev,
        ref_nm=1250.0,
        fft_size=64,
        stamp=16,
        frame_chunk=2,
        node_chunk=4,
        device=device,
    )
    acc_f64_in.add_phase_window(phase_f64)
    stamps_f64_in = acc_f64_in.synthesize_mean_psfs().detach().cpu()

    acc_f32_in = PolychromaticMeanOTFAccumulator(
        pupil_f32,
        filters_dev,
        ref_nm=1250.0,
        fft_size=64,
        stamp=16,
        frame_chunk=2,
        node_chunk=4,
        device=device,
    )
    acc_f32_in.add_phase_window(phase_f32)
    stamps_f32_in = acc_f32_in.synthesize_mean_psfs().detach().cpu()

    assert stamps_f64_in.dtype == torch.float64
    assert stamps_f64_in.shape == (2, 16, 16)
    assert torch.allclose(stamps_f64_in, stamps_f32_in, rtol=1e-6, atol=1e-7)


def test_chebyshev_psf_quadrature_weights_node_counts_and_exact_small_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 1.2: sum(w_cheb)==1.0, exact polynomial moments, Q<M on 300+/IRCS curves, and Q==M when M<=32."""
    wl_300 = torch.linspace(1490.0, 1780.0, 300, dtype=torch.float64)
    # Include high-frequency Fabry-Perot coating ripple + interior absorption notch
    tr_300 = (
        torch.exp(-0.5 * ((wl_300 - 1635.0) / 85.0).square())
        * (0.85 + 0.15 * torch.sin(2.0 * math.pi * (wl_300 - 1490.0) / 11.0))
        * (1.0 - 0.65 * torch.exp(-0.5 * ((wl_300 - 1612.0) / 3.5).square()))
    )
    sf_300 = SpectralFilter.from_throughput(wl_300, tr_300, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS, name="SVO_H_300")
    ircs_filters = (ircs_j_filter(), ircs_h_filter(), ircs_kp_filter())

    # 1. Dense M > Q filters: sum(w_cheb)==1.0, row partition of unity, Q < M, Q grows with tilt, exact moments
    for filt in (sf_300, *ircs_filters):
        wl_q0, w_q0, b_mat0 = chebyshev_psf_quadrature(
            filt, pupil_diameter_px=256, ref_fft_size=512, stamp=128, max_shift_px=0.0, ref_nm=1250.0
        )
        wl_q25, w_q25, b_mat25 = chebyshev_psf_quadrature(
            filt, pupil_diameter_px=256, ref_fft_size=512, stamp=128, max_shift_px=25.0, ref_nm=1250.0
        )
        assert b_mat0 is not None and b_mat25 is not None
        q0 = int(wl_q0.shape[0])
        q25 = int(wl_q25.shape[0])
        assert 32 <= q0 < filt.num_wavelengths
        assert q0 < q25 < filt.num_wavelengths
        assert b_mat0.shape == (filt.num_wavelengths, q0)
        assert b_mat25.shape == (filt.num_wavelengths, q25)
        assert torch.allclose(b_mat0.sum(dim=1), torch.ones(filt.num_wavelengths, dtype=torch.float64), atol=1e-12)
        assert math.isclose(float(w_q0.sum().item()), 1.0, rel_tol=0.0, abs_tol=1e-6)
        assert math.isclose(float(w_q25.sum().item()), 1.0, rel_tol=0.0, abs_tol=1e-6)
        # Strictly increasing endpoints matching measured filter support identically
        assert (wl_q0[1:] > wl_q0[:-1]).all()
        assert math.isclose(float(wl_q0[0].item()), float(filt._wavelengths_nm_f64[0].item()), rel_tol=0.0, abs_tol=1e-12)
        assert math.isclose(float(wl_q0[-1].item()), float(filt._wavelengths_nm_f64[-1].item()), rel_tol=0.0, abs_tol=1e-12)
        # Exact preservation of coating-ripple moments in s = 1250 / lambda up to degree 20
        s_m = 1250.0 / filt._wavelengths_nm_f64
        s_q = 1250.0 / wl_q0
        s_mid = 0.5 * (float(s_m.min().item()) + float(s_m.max().item()))
        s_half = 0.5 * (float(s_m.max().item()) - float(s_m.min().item()))
        u_m = (s_m - s_mid) / s_half
        u_q = (s_q - s_mid) / s_half
        w_m = filt.weights.detach().cpu().double()
        for deg in range(21):
            m_exact = float((w_m * u_m.pow(deg)).sum().item())
            m_cheb = float((w_q0 * u_q.pow(deg)).sum().item())
            assert math.isclose(m_cheb, m_exact, rel_tol=1e-11, abs_tol=1e-11)

    # 2. Small M <= 32 filters evaluate exact M slices with b_mat is None
    small_filters = (
        SpectralFilter.monochromatic(1250.0, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS),
        canonical_j_filter(11, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS),
        canonical_h_filter(11, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS),
        canonical_ks_filter(11, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS),
        ircs_j_filter(max_wavelengths=21),
        SpectralFilter.top_hat(1490.0, 1780.0, num_wavelengths=32, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS),
    )
    for sf_s in small_filters:
        wl_s, w_s, b_s = chebyshev_psf_quadrature(
            sf_s, pupil_diameter_px=256, ref_fft_size=512, stamp=128, max_shift_px=25.0, ref_nm=1250.0
        )
        assert b_s is None
        assert int(wl_s.shape[0]) == sf_s.num_wavelengths
        assert math.isclose(float(w_s.sum().item()), 1.0, rel_tol=0.0, abs_tol=1e-6)

    # 2b. Primary-Brillouin step guard: exact M slices when Brillouin enters stamp, O(Q) when strictly inside
    ircs_j_52 = ircs_j_filter(pixel_scale_mas=IRCS_52MAS_PIXEL_SCALE_MAS)
    ircs_j_100 = ircs_j_filter(pixel_scale_mas=100.0)
    # 100.0 mas/px crosses primary Brillouin even at 0 px tilt -> exact M slices (b_mat is None)
    wl_100, w_100, b_100 = chebyshev_psf_quadrature(
        ircs_j_100, pupil_diameter_px=256, ref_fft_size=512, stamp=128, max_shift_px=0.0, ref_nm=1250.0
    )
    assert b_100 is None and int(wl_100.shape[0]) == ircs_j_100.num_wavelengths
    assert math.isclose(float(w_100.sum().item()), 1.0, rel_tol=0.0, abs_tol=1e-6)
    # 52.77 mas/px is smooth on-axis (max_shift_px <= 1.0 -> O(Q)), but Brillouin-clipped at 25 px tilt -> exact M
    for sh_ok in (0.0, 1.0):
        wl_52_ok, w_52_ok, b_52_ok = chebyshev_psf_quadrature(
            ircs_j_52, pupil_diameter_px=256, ref_fft_size=512, stamp=128, max_shift_px=sh_ok, ref_nm=1250.0
        )
        assert b_52_ok is not None and 32 <= int(wl_52_ok.shape[0]) < ircs_j_52.num_wavelengths
        assert math.isclose(float(w_52_ok.sum().item()), 1.0, rel_tol=0.0, abs_tol=1e-6)
    wl_52_clip, w_52_clip, b_52_clip = chebyshev_psf_quadrature(
        ircs_j_52, pupil_diameter_px=256, ref_fft_size=512, stamp=128, max_shift_px=25.0, ref_nm=1250.0
    )
    assert b_52_clip is None and int(wl_52_clip.shape[0]) == ircs_j_52.num_wavelengths
    # 20.57 mas/px remains strictly inside primary Brillouin even at full half-stamp geometric bound (64 px)
    wl_20_geo, w_20_geo, b_20_geo = chebyshev_psf_quadrature(
        ircs_filters[0], pupil_diameter_px=256, ref_fft_size=512, stamp=128, max_shift_px=64.0, ref_nm=1250.0
    )
    assert b_20_geo is not None and 32 <= int(wl_20_geo.shape[0]) < ircs_filters[0].num_wavelengths
    assert math.isclose(float(w_20_geo.sum().item()), 1.0, rel_tol=0.0, abs_tol=1e-6)

    # 3. Spy on batched_separable_matrix_dtft to verify exact DTFT slice counts across propagator & MeanOTF
    pupil = _circular_pupil(32, device=torch.device("cpu"), dtype=torch.float32)
    phase = torch.zeros((1, 2, 32, 32), dtype=torch.float32)
    cfg = _OpticalCfg(fft_size=64, stamp=16, ref_nm=1250.0, frame_chunk=2)
    orig_batched = poly_mod.batched_separable_matrix_dtft
    seen_chunks: list[int] = []

    def _spy_batched(otf_chunk: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        seen_chunks.append(int(otf_chunk.shape[-3]))
        return orig_batched(otf_chunk, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", _spy_batched)
    try:
        # M > Q under use_chebyshev=True -> strictly Q < M slices in chunks <= 32
        for filt in (sf_300, *ircs_filters):
            seen_chunks.clear()
            _ = integrated_polychromatic_on_axis_psf(phase, pupil, filt, cfg, use_chebyshev=True)
            assert seen_chunks and max(seen_chunks) <= 32
            assert 32 <= sum(seen_chunks) < filt.num_wavelengths

        # Explicit small max_shift_px preserves O(Q) at 52.77 mas/px while default None guards full stamp
        r_nodes_52, interp_52, gy_52, gx_52 = de_tilted_chebyshev_coherent_otf(
            phase, pupil, ircs_j_52._wavelengths_nm_f64, ref_nm=1250.0, n_fft=64, frame_chunk=2, return_nodes=True
        )
        seen_chunks.clear()
        _ = synthesize_polychromatic_psf_from_otf_nodes(
            r_nodes_52, interp_52, ircs_j_52, stamp=16, ref_fft_size=64, pupil_diameter_px=32,
            g_bar_y=gy_52, g_bar_x=gx_52, max_shift_px=0.5,
        )
        assert seen_chunks and max(seen_chunks) <= 32
        assert 32 <= sum(seen_chunks) < ircs_j_52.num_wavelengths

        # Entry validation in synthesize_polychromatic_psf_from_otf_nodes rejects bad interp_mat / g_bar shapes
        with pytest.raises(ValueError, match="interp_mat"):
            synthesize_polychromatic_psf_from_otf_nodes(
                r_nodes_52, interp_52[:-1], ircs_j_52, stamp=16, ref_fft_size=64, pupil_diameter_px=32
            )
        with pytest.raises(ValueError, match="g_bar_y and g_bar_x"):
            synthesize_polychromatic_psf_from_otf_nodes(
                r_nodes_52, interp_52, ircs_j_52, stamp=16, ref_fft_size=64, pupil_diameter_px=32, g_bar_y=gy_52
            )
        with pytest.raises(ValueError, match="g_bar_y and g_bar_x"):
            synthesize_polychromatic_psf_from_otf_nodes(
                r_nodes_52, interp_52, ircs_j_52, stamp=16, ref_fft_size=64, pupil_diameter_px=32,
                g_bar_y=torch.tensor([float("nan")]), g_bar_x=gx_52,
            )

        # M <= 32 under use_chebyshev=True -> strictly M slices
        for sf_s in (canonical_h_filter(11, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS), small_filters[-1]):
            seen_chunks.clear()
            _ = integrated_polychromatic_on_axis_psf(phase, pupil, sf_s, cfg, use_chebyshev=True)
            assert sum(seen_chunks) == sf_s.num_wavelengths

        # use_chebyshev=False -> strictly all M=300 exact slices in chunks <= 32 (zero Chebyshev projection!)
        seen_chunks.clear()
        _ = integrated_polychromatic_on_axis_psf(phase, pupil, sf_300, cfg, use_chebyshev=False)
        assert max(seen_chunks) <= 32 and sum(seen_chunks) == 300

        # PolychromaticMeanOTFAccumulator -> strictly Q < M per IRCS filter and Q == M for M <= 32
        acc = PolychromaticMeanOTFAccumulator(
            pupil,
            [ircs_filters[0], ircs_filters[1], ircs_filters[2], canonical_j_filter(11, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS)],
            ref_nm=1250.0,
            fft_size=64,
            stamp=16,
            frame_chunk=2,
        )
        acc.add_phase_window(phase[0])
        seen_chunks.clear()
        _ = acc.synthesize_mean_psfs(slice_chunk=32)
        assert max(seen_chunks) <= 32
        # 32 + 32 + 32 + 11 = 107 total DTFT slices vs 1065 + 748 + 896 + 11 = 2720!
        assert sum(seen_chunks) < 200
    finally:
        monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", orig_batched)


@pytest.mark.parametrize("device", _available_devices())
def test_projected_chebyshev_high_tilt_dar_parity_across_propagator_decoders_and_mean_otf(
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 1.2: atol<=1e-5 & Hellinger<1e-6 parity at +-25 px tilt + Maunakea DAR across propagator, Veran/Unified decoders, and MeanOTF."""
    from ultimate_project.models import (
        ExposureConfig,
        PSFReconstructionTransformer,
        UnifiedVeranFieldPSFDecoder,
        VeranFieldPSFDecoder,
    )
    import ultimate_project.models.psfr as psfr_mod
    from ultimate_project.optics.propagation import calibrated_amplitude
    from ultimate_project.optics.pupil import PUPIL_SUPPORT_EPS, generate_subaru_pupil

    def _direct_hellinger(p: torch.Tensor, q: torch.Tensor) -> float:
        p64 = p.detach().to(device="cpu").to(dtype=torch.float64)
        q64 = q.detach().to(device="cpu").to(dtype=torch.float64)
        p_n = p64 / p64.sum(dim=(-2, -1), keepdim=True)
        q_n = q64 / q64.sum(dim=(-2, -1), keepdim=True)
        return float((0.5 * (p_n.sqrt() - q_n.sqrt()).square().sum(dim=(-2, -1))).sqrt().max().item())

    # 1. 256x256 Subaru pupil + +-25 px off-center tilt + 45 deg Maunakea Ciddor DAR on IRCS_J (1,065 slices)
    cfg256 = _OpticalCfg(fft_size=512, stamp=128, ref_nm=1250.0, frame_chunk=2)
    pupil256 = calibrated_amplitude(generate_subaru_pupil(npix=256, device=device, dtype=torch.float32))
    illum256 = pupil256 > PUPIL_SUPPORT_EPS

    gen = torch.Generator(device="cpu").manual_seed(20261224)
    yy_px, xx_px = torch.meshgrid(torch.arange(256.0) - 128.0, torch.arange(256.0) - 128.0, indexing="ij")
    # Realistic Kolmogorov k^(-11/6) turbulent phase (RMS = 0.9 rad at 1250 nm) + +-25 px off-center tilt
    raw_noise = torch.randn((2, 2, 256, 256), generator=gen, dtype=torch.float32)
    k_freqs = torch.fft.fftfreq(256, dtype=torch.float32) * 256.0
    ky_k, kx_k = torch.meshgrid(k_freqs, k_freqs, indexing="ij")
    kr_k = torch.hypot(ky_k, kx_k).clamp_min(1.0)
    filt_k = kr_k.pow(-11.0 / 6.0)
    filt_k[0, 0] = 0.0
    turb_cpu = torch.fft.ifft2(torch.fft.fft2(raw_noise) * filt_k[None, None]).real
    mask_cpu = illum256.detach().to(device="cpu")
    t_mean = (turb_cpu * mask_cpu).sum(dim=(-2, -1), keepdim=True) / mask_cpu.sum()
    t_std = (((turb_cpu - t_mean).square() * mask_cpu).sum(dim=(-2, -1), keepdim=True) / mask_cpu.sum()).sqrt()
    turb_cpu = (turb_cpu - t_mean) / t_std * 0.9
    # Heterogeneous batch tilts: Item 0 has strictly 0.0 px mean tilt (de-tilted turbulence);
    # Item 1 has +25 px y-tilt and -22 px x-tilt so co-batching tests batch invariance across tilts.
    _, _, turb_0_dt = fit_exposure_mean_tilt(turb_cpu[:1], mask_cpu.to(dtype=torch.float32))
    tilt_1 = (2.0 * math.pi / 512.0) * (25.0 * yy_px - 22.0 * xx_px)
    phase_b2 = (
        torch.cat((turb_0_dt, turb_cpu[1:2] + tilt_1[None, None]), dim=0).to(device=device)
        * illum256.to(dtype=torch.float32)
    )

    ircs_j_dar = ircs_j_filter(zenith_angle_deg=45.0, parallactic_angle_deg=25.0)
    ircs_kp_dar = ircs_kp_filter(zenith_angle_deg=45.0, parallactic_angle_deg=-35.0)

    orig_batched = poly_mod.batched_separable_matrix_dtft
    with torch.no_grad():
        for filt in (ircs_j_dar, ircs_kp_dar):
            dtft_slices: list[int] = []

            def _spy_b(otf_chunk: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
                dtft_slices.append(int(otf_chunk.shape[-3]))
                return orig_batched(otf_chunk, *args, **kwargs)  # type: ignore[arg-type]

            monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", _spy_b)
            psf_cheb = integrated_polychromatic_on_axis_psf(phase_b2[1:2], pupil256, filt, cfg256, use_chebyshev=True)
            monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", orig_batched)

            assert 32 <= sum(dtft_slices) < filt.num_wavelengths
            psf_exact = integrated_polychromatic_on_axis_psf(phase_b2[1:2], pupil256, filt, cfg256, use_chebyshev=False)

            assert torch.isfinite(psf_cheb).all() and bool((psf_cheb >= 0.0).all().item())
            assert float(psf_cheb.detach().cpu().double().sum().item()) <= 1.0 + 1e-5
            max_abs = float((psf_cheb - psf_exact).abs().max().cpu().item())
            hell = _direct_hellinger(psf_cheb, psf_exact)
            assert max_abs <= 1e-5, f"{filt.name} tilt+DAR max_abs={max_abs} > 1e-5"
            assert hell < 1e-6, f"{filt.name} tilt+DAR Hellinger={hell} >= 1e-6"

        # Heterogeneous co-batched invariance (atol=1e-7): 0.0 px tilt co-batched with +25.0 px tilt
        psf_co = integrated_polychromatic_on_axis_psf(phase_b2, pupil256, ircs_j_dar, cfg256, use_chebyshev=True)
        psf_s0 = integrated_polychromatic_on_axis_psf(phase_b2[:1], pupil256, ircs_j_dar, cfg256, use_chebyshev=True)
        psf_s1 = integrated_polychromatic_on_axis_psf(phase_b2[1:2], pupil256, ircs_j_dar, cfg256, use_chebyshev=True)
        assert torch.allclose(psf_co[:1], psf_s0, atol=1e-7)
        assert torch.allclose(psf_co[1:2], psf_s1, atol=1e-7)

        # PolychromaticMeanOTFAccumulator parity with DAR + unfactored 0 px & +25 px tilts on 1,065-slice IRCS_J
        acc = PolychromaticMeanOTFAccumulator(
            pupil256, [ircs_j_dar], ref_nm=1250.0, fft_size=512, stamp=128, frame_chunk=2, device=device
        )
        acc.add_phase_window(phase_b2[0])
        acc.add_phase_window(phase_b2[1])
        dtft_slices_acc: list[int] = []

        def _spy_acc(otf_chunk: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            dtft_slices_acc.append(int(otf_chunk.shape[-3]))
            return orig_batched(otf_chunk, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", _spy_acc)
        st_acc = acc.synthesize_mean_psfs()[0]
        monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", orig_batched)
        assert 32 <= sum(dtft_slices_acc) < ircs_j_dar.num_wavelengths

        ref_mean_j = 0.5 * (
            psf_co[0].detach().cpu().double() + psf_co[1].detach().cpu().double()
        )
        assert float((st_acc.detach().cpu() - ref_mean_j).abs().max().item()) <= 1e-5
        assert _direct_hellinger(st_acc, ref_mean_j) < 1e-6

        # 1b. Brillouin-clipped undersampled filters (52.77 mas/px & 100.0 mas/px, M=300 J-band) on 256x256 Subaru pupil:
        # verify exact-M fallback eliminates Chebyshev Gibbs ringing across propagator & PolychromaticMeanOTFAccumulator,
        # and explicit max_shift_px=1.0 preserves O(Q) spectral accuracy on smooth on-axis 52.77 mas/px.
        wl_j300 = torch.linspace(1150.0, 1350.0, 300, dtype=torch.float64)
        tr_j300 = (
            torch.exp(-0.5 * ((wl_j300 - 1250.0) / 55.0).square())
            * (0.88 + 0.12 * torch.sin(2.0 * math.pi * (wl_j300 - 1150.0) / 14.0))
        )
        sf_j300_52 = SpectralFilter.from_throughput(
            wl_j300, tr_j300, pixel_scale_mas=IRCS_52MAS_PIXEL_SCALE_MAS, name="J300_52mas"
        )
        sf_j300_100 = SpectralFilter.from_throughput(
            wl_j300, tr_j300, pixel_scale_mas=100.0, zenith_angle_deg=35.0, parallactic_angle_deg=20.0, name="J300_100mas"
        )
        for sf_us in (sf_j300_52, sf_j300_100):
            seen_us: list[int] = []

            def _spy_us(otf_chunk: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
                seen_us.append(int(otf_chunk.shape[-3]))
                return orig_batched(otf_chunk, *args, **kwargs)  # type: ignore[arg-type]

            monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", _spy_us)
            psf_us_cheb = integrated_polychromatic_on_axis_psf(
                phase_b2[:1], pupil256, sf_us, cfg256, use_chebyshev=True
            )
            monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", orig_batched)
            assert sum(seen_us) == sf_us.num_wavelengths

            psf_us_exact = integrated_polychromatic_on_axis_psf(
                phase_b2[:1], pupil256, sf_us, cfg256, use_chebyshev=False
            )
            assert float((psf_us_cheb - psf_us_exact).abs().max().cpu().item()) <= 1e-5
            assert _direct_hellinger(psf_us_cheb, psf_us_exact) < 1e-6

            if sf_us is sf_j300_52:
                # On-axis 52.77 mas/px with explicit max_shift_px=1.0 stays on O(Q) < M with zero Gibbs ringing!
                r_n52, im_52, gy52, gx52 = de_tilted_chebyshev_coherent_otf(
                    phase_b2[:1], pupil256, sf_us._wavelengths_nm_f64, ref_nm=1250.0, n_fft=512, frame_chunk=2, return_nodes=True
                )
                seen_52_q: list[int] = []

                def _spy_52q(otf_chunk: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
                    seen_52_q.append(int(otf_chunk.shape[-3]))
                    return orig_batched(otf_chunk, *args, **kwargs)  # type: ignore[arg-type]

                monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", _spy_52q)
                psf_52_oq = synthesize_polychromatic_psf_from_otf_nodes(
                    r_n52, im_52, sf_us, stamp=128, ref_fft_size=512, pupil_diameter_px=256,
                    g_bar_y=gy52, g_bar_x=gx52, max_shift_px=1.0,
                )
                monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", orig_batched)
                assert 32 <= sum(seen_52_q) < sf_us.num_wavelengths
                assert float((psf_52_oq - psf_us_exact).abs().max().cpu().item()) <= 1e-5
                assert _direct_hellinger(psf_52_oq, psf_us_exact) < 5e-6
                if device.type != "mps":
                    # In float64 (free of gamma=3.5 FP32 C_y quantization floor), O(Q) matches exact M to H < 1e-6
                    r_n52_64, im_52_64, gy52_64, gx52_64 = de_tilted_chebyshev_coherent_otf(
                        phase_b2[:1].double(), pupil256.double(), sf_us._wavelengths_nm_f64,
                        ref_nm=1250.0, n_fft=512, frame_chunk=2, return_nodes=True,
                    )
                    psf_52_oq64 = synthesize_polychromatic_psf_from_otf_nodes(
                        r_n52_64, im_52_64, sf_us, stamp=128, ref_fft_size=512, pupil_diameter_px=256,
                        g_bar_y=gy52_64, g_bar_x=gx52_64, max_shift_px=1.0,
                    )
                    assert float((psf_52_oq64 - psf_us_exact.double()).abs().max().cpu().item()) <= 1e-5
                    assert _direct_hellinger(psf_52_oq64, psf_us_exact) < 1e-6

        acc_100 = PolychromaticMeanOTFAccumulator(
            pupil256, [sf_j300_100], ref_nm=1250.0, fft_size=512, stamp=128, frame_chunk=2, device=device
        )
        acc_100.add_phase_window(phase_b2[0])
        st_acc_100 = acc_100.synthesize_mean_psfs()[0]
        assert float((st_acc_100.detach().cpu() - psf_us_exact[0].detach().cpu().double()).abs().max().item()) <= 1e-5
        assert _direct_hellinger(st_acc_100, psf_us_exact[0]) < 1e-6

    # 2. VeranFieldPSFDecoder & UnifiedVeranFieldPSFDecoder query_filter_psf parity against exact M-slice
    pupil64 = _circular_pupil(64, device=device, dtype=torch.float32)
    wl_300 = torch.linspace(1490.0, 1780.0, 300, dtype=torch.float64)
    tr_300 = torch.exp(-0.5 * ((wl_300 - 1635.0) / 80.0).square()) * (
        0.9 + 0.1 * torch.cos(2.0 * math.pi * (wl_300 - 1490.0) / 13.0)
    )
    sf_300_dar = SpectralFilter.from_throughput(
        wl_300, tr_300, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS, zenith_angle_deg=45.0, parallactic_angle_deg=20.0
    )
    sf_mono_native = SpectralFilter.monochromatic(1250.0)

    for head_name in ("veran_otf", "unified_otf"):
        torch.manual_seed(1201 if head_name == "veran_otf" else 1202)
        cfg64 = ExposureConfig(
            frame_size=28,
            patch_grid=4,
            modes=6,
            command_tokens=3,
            dim=24,
            decoder_dim=16,
            heads=2,
            encoder_pairs=1,
            phase_depth=1,
            psf_depth=2,
            frame_chunk=2,
            otf_frame_chunk=2,
            stamp=32,
            fft_size=128,
            psf_head=head_name,
        )
        model = PSFReconstructionTransformer(pupil64, cfg64).to(device=device).eval()
        dec = model.psf_decoder
        assert isinstance(dec, (VeranFieldPSFDecoder, UnifiedVeranFieldPSFDecoder))
        frames = torch.rand((1, 4, 28, 28), generator=gen, dtype=torch.float32).to(device=device)
        cmds = torch.randn((1, 4, 6), generator=gen, dtype=torch.float32).to(device=device)
        xy = torch.tensor([[[0.0, 0.0], [4.5, -3.0]]], device=device, dtype=torch.float32)

        with torch.no_grad():
            mem = model.encode(frames, cmds)

            # Verify fast_native_mono stays on direct cached separable_matrix_dtft (0 batched/cheb calls)
            batched_calls = [0]
            cheb_calls = [0]
            orig_cheb = psfr_mod.de_tilted_chebyshev_coherent_otf

            def _spy_b_mono(otf_chunk: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
                batched_calls[0] += int(otf_chunk.shape[-3])
                return orig_batched(otf_chunk, *args, **kwargs)  # type: ignore[arg-type]

            def _spy_cheb_mono(*args: object, **kwargs: object) -> object:
                cheb_calls[0] += 1
                return orig_cheb(*args, **kwargs)

            monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", _spy_b_mono)
            monkeypatch.setattr(psfr_mod, "de_tilted_chebyshev_coherent_otf", _spy_cheb_mono)
            psf_mono = model.query_filter_psf(mem, xy, sf_mono_native)
            monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", orig_batched)
            monkeypatch.setattr(psfr_mod, "de_tilted_chebyshev_coherent_otf", orig_cheb)
            assert batched_calls[0] == 0 and cheb_calls[0] == 0
            assert psf_mono.shape == (1, 2, 32, 32) and bool((psf_mono >= 0.0).all().item())

            # Verify O(P) coherent OTF storage & O(Q) < M DTFT slices + exact M-slice parity across
            # smooth (20.57 mas/px -> O(Q)) and Brillouin-clipped (52.77 & 100.0 mas/px -> exact M) filters
            for sf_test, expect_oq in (
                (sf_300_dar, True),
                (ircs_j_dar, True),
                (sf_j300_52, False),
                (sf_j300_100, False),
            ):
                seen_p: list[int] = []
                seen_q_slices: list[int] = []

                def _spy_cheb_p(*args: object, **kwargs: object) -> object:
                    res = orig_cheb(*args, **kwargs)
                    if kwargs.get("return_nodes"):
                        seen_p.append(int(res[0].shape[-3]))  # type: ignore[index]
                    return res

                def _spy_b_q(otf_chunk: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
                    seen_q_slices.append(int(otf_chunk.shape[-3]))
                    return orig_batched(otf_chunk, *args, **kwargs)  # type: ignore[arg-type]

                monkeypatch.setattr(psfr_mod, "de_tilted_chebyshev_coherent_otf", _spy_cheb_p)
                monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", _spy_b_q)
                psf_pred = model.query_filter_psf(mem, xy, sf_test)
                monkeypatch.setattr(psfr_mod, "de_tilted_chebyshev_coherent_otf", orig_cheb)
                monkeypatch.setattr(poly_mod, "batched_separable_matrix_dtft", orig_batched)

                assert len(seen_p) == 1 and 3 <= seen_p[0] <= 12
                if expect_oq:
                    assert seen_p[0] < sum(seen_q_slices) < sf_test.num_wavelengths
                else:
                    assert sum(seen_q_slices) == sf_test.num_wavelengths
                assert max(seen_q_slices) <= 32
                assert torch.isfinite(psf_pred).all() and bool((psf_pred >= 0.0).all().item())
                assert bool((psf_pred.sum(dim=(-2, -1)) <= 1.0 + 1e-5).all().item())

                # Exact M-slice reference using the decoder's own (phase_bqt, d_sigma2) without Chebyshev OTF or PSF projection.
                # Center the primary-Brillouin mask on the same star tilt + DAR centroid as query_filter_psf when clipped.
                sp_t, sm_t = dec.decode_field_latents(mem, xy)
                d_s2 = dec.predict_uncertainty_structure_function(sm_t, xy)
                ph_bqt = dec.predict_coherent_phase(sp_t.transpose(1, 2))
                assert torch.is_tensor(ph_bqt)
                wl_ex = sf_test._wavelengths_nm_f64
                gam_ex = sf_test.zoom_factors(pupil_diameter_px=64, fft_size=128, device="cpu", dtype=torch.float64)
                dy_ex, dx_ex = sf_test.dar_shifts_px(pupil_diameter_px=64, fft_size=128, device="cpu", dtype=torch.float64)
                w_ex = sf_test.weights.detach().to(device="cpu").to(dtype=torch.float64)
                if expect_oq:
                    ph_ref_in = ph_bqt
                    sy_ex_all: torch.Tensor = dy_ex
                    sx_ex_all: torch.Tensor = dx_ex
                else:
                    gy_ex, gx_ex, ph_ref_in = fit_exposure_mean_tilt(ph_bqt, dec.pupil, validate_pupil=False)
                    ts_ex = (cfg64.ref_nm / wl_ex) * 128.0 / (2.0 * math.pi * gam_ex)
                    sy_ex_all = gy_ex.detach().to(device="cpu").to(dtype=torch.float64).unsqueeze(-1) * ts_ex + dy_ex
                    sx_ex_all = gx_ex.detach().to(device="cpu").to(dtype=torch.float64).unsqueeze(-1) * ts_ex + dx_ex
                psf_ref = torch.zeros((1, 2, 32, 32), dtype=torch.float64)
                for s0 in range(0, sf_test.num_wavelengths, 32):
                    s1 = min(s0 + 32, sf_test.num_wavelengths)
                    rc_ex = coherent_pupil_lag_otf(
                        ph_ref_in, dec.pupil, wl_ex[s0:s1], ref_nm=cfg64.ref_nm, n_fft=128, frame_chunk=2, validate_pupil=False
                    )
                    ru_ex = uncertainty_pupil_lag_otf(d_s2, wl_ex[s0:s1], ref_nm=cfg64.ref_nm, max_exponent=40.0)
                    p_ex_c = batched_separable_matrix_dtft(
                        rc_ex * ru_ex,
                        32,
                        128,
                        gam_ex[s0:s1],
                        shift_y_px=sy_ex_all[..., s0:s1],
                        shift_x_px=sx_ex_all[..., s0:s1],
                        pixel_integration=sf_test.pixel_integration,
                    ).detach().to(device="cpu").to(dtype=torch.float64)
                    psf_ref = psf_ref + (w_ex[s0:s1][None, None, :, None, None] * p_ex_c).sum(dim=2)

                max_err = float((psf_pred.detach().cpu().double() - psf_ref).abs().max().item())
                hell_err = _direct_hellinger(psf_pred, psf_ref)
                assert max_err <= 1e-5, f"{head_name} {sf_test.name}: max_err={max_err} > 1e-5"
                assert hell_err < 1e-6, f"{head_name} {sf_test.name}: Hellinger={hell_err} >= 1e-6"

            # accumulate_long_exposure_psf_cube parity on M=300 curve with per-window DAR
            win_list = [
                {"memory": mem, "weight": 0.4, "zenith_angle_deg": 20.0, "parallactic_angle_deg": 10.0},
                {"memory": mem, "weight": 0.6, "zenith_angle_deg": 45.0, "parallactic_angle_deg": -25.0},
            ]
            cube = model.accumulate_long_exposure_psf_cube((w for w in win_list), xy, sf_300_dar)
            ref_cube = (
                0.4
                * model.query_filter_psf(
                    mem,
                    xy,
                    SpectralFilter.from_throughput(
                        wl_300, tr_300, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS, zenith_angle_deg=20.0, parallactic_angle_deg=10.0
                    ),
                ).detach().cpu().double()
                + 0.6
                * model.query_filter_psf(
                    mem,
                    xy,
                    SpectralFilter.from_throughput(
                        wl_300, tr_300, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS, zenith_angle_deg=45.0, parallactic_angle_deg=-25.0
                    ),
                ).detach().cpu().double()
            )
            assert torch.allclose(cube.detach().cpu(), ref_cube.float(), atol=1e-6)


@pytest.mark.parametrize("device", _available_devices())
def test_projected_chebyshev_throughput_autograd_and_ieee_fp32_enforcement(
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 1.2: throughput.requires_grad_(True) produces accurate finite non-zero gradients on M > Q curves under IEEE FP32."""
    from contextlib import contextmanager

    from ultimate_project.models import ExposureConfig, PSFReconstructionTransformer

    pupil_side, fft_size, stamp = 32, 64, 16
    cfg = _OpticalCfg(fft_size=fft_size, stamp=stamp, ref_nm=1250.0, frame_chunk=2)
    pupil = _circular_pupil(pupil_side, device=device, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(20261202)
    phase = (0.7 * torch.randn((1, 3, pupil_side, pupil_side), generator=gen, dtype=torch.float32)).to(device=device)
    # Asymmetric focal-plane weighting so chromatic magnification produces non-trivial dL/d(throughput)
    yy_s, xx_s = torch.meshgrid(
        torch.linspace(-1.0, 1.0, stamp, device=device, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, stamp, device=device, dtype=torch.float32),
        indexing="ij",
    )
    loss_mask = (xx_s.square() + 1.5 * yy_s.square() + 0.3 * xx_s)[None]

    m_len = 120  # M = 120 > Q = 32 -> exercises projected Chebyshev weight folding w_cheb = w_M @ B
    wl_t = torch.linspace(1170.0, 1350.0, m_len, device=device, dtype=torch.float32)
    tr_base = (
        torch.exp(-0.5 * ((wl_t - 1255.0) / 50.0).square())
        * (0.8 + 0.2 * torch.sin(2.0 * math.pi * (wl_t - 1170.0) / 17.0))
    ).detach()

    # 1. integrated_polychromatic_on_axis_psf: projected O(Q) autograd matches exact M-slice autograd & finite diffs
    tr_cheb = tr_base.clone().requires_grad_(True)
    sf_cheb = SpectralFilter.from_throughput(
        wl_t, tr_cheb, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS, zenith_angle_deg=35.0, parallactic_angle_deg=15.0
    )
    assert sf_cheb.num_wavelengths == m_len
    psf_cheb = integrated_polychromatic_on_axis_psf(phase, pupil, sf_cheb, cfg, use_chebyshev=True)
    (psf_cheb * loss_mask).sum().backward()
    assert tr_cheb.grad is not None and torch.isfinite(tr_cheb.grad).all()
    assert tr_cheb.grad.abs().max().item() > 1e-6

    tr_exact = tr_base.clone().requires_grad_(True)
    sf_exact = SpectralFilter.from_throughput(
        wl_t, tr_exact, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS, zenith_angle_deg=35.0, parallactic_angle_deg=15.0
    )
    psf_exact = integrated_polychromatic_on_axis_psf(phase, pupil, sf_exact, cfg, use_chebyshev=False)
    (psf_exact * loss_mask).sum().backward()
    assert tr_exact.grad is not None and torch.isfinite(tr_exact.grad).all()
    assert torch.allclose(tr_cheb.grad, tr_exact.grad, rtol=1e-3, atol=1e-5)

    # 1b. Brillouin-clipped 100.0 mas/px (M=300 J-band) autograd: primary-Brillouin step guard yields
    # exact-M dL/d(throughput) without Chebyshev Gibbs ringing
    _, _, phase_notilt = fit_exposure_mean_tilt(phase, pupil)
    wl_300_g = torch.linspace(1150.0, 1350.0, 300, device=device, dtype=torch.float32)
    tr_300_base = (
        torch.exp(-0.5 * ((wl_300_g - 1250.0) / 55.0).square())
        * (0.85 + 0.15 * torch.sin(2.0 * math.pi * (wl_300_g - 1150.0) / 14.0))
    ).detach()
    tr_100_cheb = tr_300_base.clone().requires_grad_(True)
    sf_100_cheb = SpectralFilter.from_throughput(
        wl_300_g, tr_100_cheb, pixel_scale_mas=100.0, zenith_angle_deg=30.0, parallactic_angle_deg=10.0
    )
    _, _, b_100_g = chebyshev_psf_quadrature(
        sf_100_cheb, pupil_diameter_px=pupil_side, ref_fft_size=fft_size, stamp=stamp, max_shift_px=0.0, ref_nm=1250.0
    )
    assert b_100_g is None
    psf_100_cheb = integrated_polychromatic_on_axis_psf(phase_notilt, pupil, sf_100_cheb, cfg, use_chebyshev=True)
    (psf_100_cheb * loss_mask).sum().backward()
    assert tr_100_cheb.grad is not None and torch.isfinite(tr_100_cheb.grad).all()
    assert tr_100_cheb.grad.abs().max().item() > 1e-6

    tr_100_exact = tr_300_base.clone().requires_grad_(True)
    sf_100_exact = SpectralFilter.from_throughput(
        wl_300_g, tr_100_exact, pixel_scale_mas=100.0, zenith_angle_deg=30.0, parallactic_angle_deg=10.0
    )
    psf_100_exact = integrated_polychromatic_on_axis_psf(phase_notilt, pupil, sf_100_exact, cfg, use_chebyshev=False)
    (psf_100_exact * loss_mask).sum().backward()
    assert tr_100_exact.grad is not None and torch.isfinite(tr_100_exact.grad).all()
    assert torch.allclose(tr_100_cheb.grad, tr_100_exact.grad, rtol=1e-3, atol=1e-5)

    # Central finite-difference verification on interior throughput bins (CPU float64, zenith=0 so DAR anchor is stationary)
    if device.type == "cpu":
        wl_64 = wl_t.double()
        tr_64 = tr_base.double().clone().requires_grad_(True)
        sf_64 = SpectralFilter.from_throughput(wl_64, tr_64, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS)
        psf_64 = integrated_polychromatic_on_axis_psf(
            phase.double(), pupil.double(), sf_64, cfg, use_chebyshev=True
        )
        (psf_64 * loss_mask.double()).sum().backward()
        assert tr_64.grad is not None
        eps_fd = 1e-6
        with torch.no_grad():
            for idx_k in (15, 60, 100):
                tp = tr_base.double().clone()
                tm = tr_base.double().clone()
                tp[idx_k] += eps_fd
                tm[idx_k] -= eps_fd
                lp = float(
                    (
                        integrated_polychromatic_on_axis_psf(
                            phase.double(),
                            pupil.double(),
                            SpectralFilter.from_throughput(wl_64, tp, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS),
                            cfg,
                            use_chebyshev=True,
                        )
                        * loss_mask.double()
                    ).sum().item()
                )
                lm = float(
                    (
                        integrated_polychromatic_on_axis_psf(
                            phase.double(),
                            pupil.double(),
                            SpectralFilter.from_throughput(wl_64, tm, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS),
                            cfg,
                            use_chebyshev=True,
                        )
                        * loss_mask.double()
                    ).sum().item()
                )
                fd_grad = (lp - lm) / (2.0 * eps_fd)
                assert math.isclose(float(tr_64.grad[idx_k].item()), fd_grad, rel_tol=1e-4, abs_tol=1e-7)

    # 2. Both VeranFieldPSFDecoder and UnifiedVeranFieldPSFDecoder preserve throughput.requires_grad on M > Q
    for head_name in ("veran_otf", "unified_otf"):
        torch.manual_seed(1203 if head_name == "veran_otf" else 1204)
        m_cfg = ExposureConfig(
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
            otf_frame_chunk=2,
            stamp=stamp,
            fft_size=fft_size,
            psf_head=head_name,
        )
        model = PSFReconstructionTransformer(pupil, m_cfg).to(device=device).eval()
        frames = torch.rand((1, 3, 28, 28), generator=gen, dtype=torch.float32).to(device=device)
        cmds = torch.randn((1, 3, 6), generator=gen, dtype=torch.float32).to(device=device)
        xy = torch.tensor([[[0.0, 0.0], [3.0, -2.5]]], device=device, dtype=torch.float32)

        tr_dec = tr_base.clone().requires_grad_(True)
        sf_dec = SpectralFilter.from_throughput(
            wl_t, tr_dec, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS, zenith_angle_deg=30.0, parallactic_angle_deg=25.0
        )
        mem = model.encode(frames, cmds)
        psf_dec = model.query_filter_psf(mem, xy, sf_dec)
        (psf_dec * loss_mask.unsqueeze(1)).sum().backward()
        assert tr_dec.grad is not None and torch.isfinite(tr_dec.grad).all()
        assert tr_dec.grad.abs().max().item() > 1e-6

    # 3. IEEE FP32 forward+backward GEMM enforcement under set_float32_matmul_precision("high")
    if device.type == "cpu":
        orig_prec = torch.get_float32_matmul_precision()
        orig_ctx = poly_mod._ieee_fp32_matmul_context
        seen_precs: list[str] = []

        @contextmanager
        def _spy_ctx():
            with orig_ctx():
                seen_precs.append(torch.get_float32_matmul_precision())
                yield

        try:
            torch.set_float32_matmul_precision("high")
            monkeypatch.setattr(poly_mod, "_ieee_fp32_matmul_context", _spy_ctx)
            # Test large L > 64 to exercise _PairwiseIEEEFP32MatmulFn forward & backward too
            otf_in = torch.randn((1, 4, 127, 127), dtype=torch.complex64, requires_grad=True)
            gam = torch.tensor([0.95, 1.0, 1.05, 1.1], dtype=torch.float64)
            out_b = batched_separable_matrix_dtft(otf_in, 32, 128, gam, pixel_integration=True)
            out_b.square().sum().backward()
            monkeypatch.setattr(poly_mod, "_ieee_fp32_matmul_context", orig_ctx)
            assert seen_precs and all(p == "highest" for p in seen_precs)
            assert otf_in.grad is not None and torch.isfinite(otf_in.grad).all()
            assert torch.get_float32_matmul_precision() == "high"
        finally:
            monkeypatch.setattr(poly_mod, "_ieee_fp32_matmul_context", orig_ctx)
            torch.set_float32_matmul_precision(orig_prec)


@pytest.mark.parametrize("device", _available_devices())
def test_chunk_batched_dtft_and_chebyshev_mps_split_cast_safety(
    device: torch.device,
) -> None:
    """Task 1.2: static AST + functional verification that all DTFT/Chebyshev paths split .to(dtype=) and .to(device=)."""
    import ast
    import inspect
    import textwrap

    import ultimate_project.evaluation.psfr_eval as eval_mod
    import ultimate_project.models.psfr as psfr_mod

    # 1. Static AST guard: zero combined tensor .to(device=..., dtype=...) across all polychromatic helpers
    checked_objs = (
        ("chebyshev_psf_quadrature", chebyshev_psf_quadrature),
        ("coherent_pupil_lag_otf", coherent_pupil_lag_otf),
        ("build_batched_dtft_matrices", build_batched_dtft_matrices),
        ("batched_separable_matrix_dtft", batched_separable_matrix_dtft),
        ("synthesize_polychromatic_psf_from_otf_nodes", synthesize_polychromatic_psf_from_otf_nodes),
        ("integrated_polychromatic_on_axis_psf", integrated_polychromatic_on_axis_psf),
        ("PolychromaticMeanOTFAccumulator", PolychromaticMeanOTFAccumulator),
        ("PolychromaticDLReference", eval_mod.PolychromaticDLReference),
        ("SpectralFilter.to", SpectralFilter.to),
        ("SpectralFilter.zoom_factors", SpectralFilter.zoom_factors),
        ("SpectralFilter.dar_shifts_px", SpectralFilter.dar_shifts_px),
        ("uncertainty_pupil_lag_otf", uncertainty_pupil_lag_otf),
        ("build_dtft_matrices", build_dtft_matrices),
        ("separable_matrix_dtft", separable_matrix_dtft),
        ("VeranFieldPSFDecoder.forward", psfr_mod.VeranFieldPSFDecoder.forward),
        ("VeranFieldPSFDecoder.query_filter_psf", psfr_mod.VeranFieldPSFDecoder.query_filter_psf),
        ("UnifiedVeranFieldPSFDecoder.forward", psfr_mod.UnifiedVeranFieldPSFDecoder.forward),
        ("UnifiedVeranFieldPSFDecoder.query_filter_psf", psfr_mod.UnifiedVeranFieldPSFDecoder.query_filter_psf),
    )
    for obj_name, obj in checked_objs:
        src = textwrap.dedent(inspect.getsource(obj))
        tree = ast.parse(src)
        bad_calls: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "to":
                # Ignore SpectralFilter.to(...) method calls (which delegate internally to split _safe_to)
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "spectral_filter":
                    continue
                kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                has_device = "device" in kw_names or len(node.args) >= 2
                has_dtype = "dtype" in kw_names
                if has_device and has_dtype:
                    bad_calls.append(f"L{node.lineno}: {ast.unparse(node)}")
        assert bad_calls == [], f"{obj_name} has MPS-unsafe combined .to(device=..., dtype=...): {bad_calls}"

    # 2. Functional cross-dtype/device cast safety: CPU float64 filter + device float32 phase/pupil
    cfg = _OpticalCfg(fft_size=64, stamp=16, ref_nm=1250.0, frame_chunk=2)
    pupil_f64 = _circular_pupil(32, device=torch.device("cpu"), dtype=torch.float64)
    pupil_dev = pupil_f64.to(dtype=torch.float32).to(device=device)
    gen = torch.Generator(device="cpu").manual_seed(1205)
    phase_f32 = (0.4 * torch.randn((1, 2, 32, 32), generator=gen, dtype=torch.float32)).to(device=device)
    wl_f64 = torch.linspace(1490.0, 1780.0, 80, dtype=torch.float64)
    tr_f64 = torch.exp(-0.5 * ((wl_f64 - 1635.0) / 70.0).square())
    sf_f64 = SpectralFilter.from_throughput(
        wl_f64, tr_f64, pixel_scale_mas=IRCS_20MAS_PIXEL_SCALE_MAS, zenith_angle_deg=30.0
    )

    psf_from_f64_pupil = integrated_polychromatic_on_axis_psf(phase_f32, pupil_f64, sf_f64, cfg, use_chebyshev=True)
    psf_from_dev_pupil = integrated_polychromatic_on_axis_psf(phase_f32, pupil_dev, sf_f64.to(device=device), cfg, use_chebyshev=True)
    assert psf_from_f64_pupil.device.type == device.type
    assert psf_from_f64_pupil.dtype == torch.float32
    assert torch.allclose(psf_from_f64_pupil, psf_from_dev_pupil, rtol=1e-6, atol=1e-7)

    # Batched DTFT matches single-slice separable_matrix_dtft per slice across shifts and pixel integration
    r_coh = coherent_pupil_lag_otf(phase_f32, pupil_dev, wl_f64[:5], ref_nm=1250.0, n_fft=64, frame_chunk=2)
    gam5 = sf_f64._zoom_factors_for_wavelengths(wl_f64[:5], pupil_diameter_px=32, fft_size=64)
    sy5 = torch.tensor([[1.2, -0.5, 0.0, 2.1, -1.7]], device=device, dtype=torch.float32)
    sx5 = torch.tensor([[-0.8, 1.5, 0.3, -2.0, 0.9]], device=device, dtype=torch.float32)
    psf_batched = batched_separable_matrix_dtft(
        r_coh, 16, 64, gam5, shift_y_px=sy5, shift_x_px=sx5, pixel_integration=True
    )
    psf_loop = torch.stack(
        [
            separable_matrix_dtft(
                r_coh[:, k],
                16,
                64,
                gamma=float(gam5[k].item()),
                shift_y_px=sy5[:, k],
                shift_x_px=sx5[:, k],
                pixel_integration=True,
            )
            for k in range(5)
        ],
        dim=1,
    )
    assert torch.allclose(psf_batched, psf_loop, atol=1e-6)







