"""Unit tests for ultimate_project.optics (pupil geometry and KL basis)."""

from __future__ import annotations

import math
from pathlib import Path
import types

import numpy as np
import pytest
from scipy.special import gamma as scipy_gamma
import torch

from ultimate_project.optics import (
    DEFAULT_PUPIL_GRID,
    PUPIL_SUPPORT_EPS,
    SPIDER_ANGLE_DEG,
    SPIDER_OFFSET_M,
    SUBARU_DIAMETER_M,
    SUBARU_SECONDARY_M,
    build_kl_modes,
    cov_matrix,
    generate_subaru_pupil,
    integrated_on_axis_psf,
    load_or_generate_pupil,
    save_pupil,
)

REPO_PUPIL_PATH = Path(__file__).resolve().parents[1] / "pupil.npy"


def test_pupil_generation_and_round_trip(tmp_path: Path) -> None:
    """Canonical 320x320 Subaru pupil matches valid properties and .npy round-trip."""
    pupil = generate_subaru_pupil(npix=DEFAULT_PUPIL_GRID, device="cpu", dtype=torch.float32)
    assert pupil.shape == (320, 320)
    assert pupil.dtype == torch.float32
    assert torch.isfinite(pupil).all()
    assert (pupil >= 0.0).all()
    assert (pupil > 0.0).sum().item() > 0

    pupil_file = tmp_path / "subaru_pupil.npy"
    save_pupil(pupil, pupil_file)
    reloaded = load_or_generate_pupil(pupil_path=pupil_file, device="cpu", dtype=torch.float32)
    assert torch.equal(pupil, reloaded)

    if REPO_PUPIL_PATH.exists():
        repo_pupil = load_or_generate_pupil(pupil_path=REPO_PUPIL_PATH, device="cpu", dtype=torch.float32)
        assert repo_pupil.shape == (320, 320)
        assert torch.allclose(pupil, repo_pupil, atol=1e-6)


def test_pupil_validation_rejects_invalid_inputs(tmp_path: Path) -> None:
    """Invalid pupil arrays fail loudly on load or save."""
    bad_path = tmp_path / "bad.npy"
    np.save(bad_path, np.zeros((32, 32), dtype=np.float32))
    with pytest.raises(ValueError, match="positive illuminated pixel"):
        load_or_generate_pupil(pupil_path=bad_path)

    with pytest.raises(ValueError, match="nonnegative"):
        save_pupil(torch.tensor([[-1.0, 1.0], [1.0, 1.0]]), tmp_path / "neg.npy")

    with pytest.raises(ValueError, match="2D"):
        save_pupil(torch.ones((1, 4, 4)), tmp_path / "dim3.npy")


def test_kl_cov_matrix_properties() -> None:
    """von Karman covariance is symmetric, positive at r=0, and monotonically decreasing."""
    r = torch.tensor([[0.0, 0.5, 2.0], [0.5, 0.0, 1.5], [2.0, 1.5, 0.0]], dtype=torch.float64)
    cov = cov_matrix(r, r0=0.118, L0=20.0, device="cpu")
    assert cov.dtype == torch.float64
    assert torch.allclose(cov, cov.T, atol=1e-12)
    assert cov[0, 0] > cov[0, 1] > cov[0, 2] > 0.0

    if torch.backends.mps.is_available():
        r_mps = r.to(device="mps", dtype=torch.float32)
        cov_mps = cov_matrix(r_mps, r0=0.118, L0=20.0)
        assert cov_mps.device.type == "mps"
        assert cov_mps.dtype == torch.float32
        assert torch.allclose(cov_mps.cpu(), cov.to(torch.float32), rtol=1e-4, atol=1e-4)


def test_kl_modes_orthonormality_zero_piston_and_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Synthesized KL modes are orthonormal on pupil, piston-free, zero outside, and cacheable."""
    pupil = generate_subaru_pupil(npix=64, device="cpu", dtype=torch.float32)
    cache_path = tmp_path / "kl_cache.pt"

    kl_modes, eigenvalues_um2 = build_kl_modes(
        pupil=pupil,
        num_modes=16,
        r0=0.118,
        L0=20.0,
        wavelength_um=0.658,
        low_res_n=32,
        diameter_m=SUBARU_DIAMETER_M,
        device="cpu",
        cache_path=cache_path,
    )

    assert kl_modes.shape == (16, 64, 64)
    assert kl_modes.dtype == torch.float32
    assert eigenvalues_um2.shape == (16,)
    assert eigenvalues_um2.dtype == torch.float32
    assert (eigenvalues_um2 > 0.0).all()
    assert torch.all(eigenvalues_um2[:-1] >= eigenvalues_um2[1:])

    support = pupil > 0.0
    assert torch.equal(kl_modes[:, ~support], torch.zeros_like(kl_modes[:, ~support]))

    q = kl_modes[:, support].T  # [N_high, 16]
    gram = q.T @ q
    assert torch.allclose(gram, torch.eye(16, dtype=torch.float32), atol=1e-5)
    assert q.mean(dim=0).abs().max().item() < 1e-6

    # Reload from cache without recomputing covariance.
    def _fail_if_called(*args, **kwargs):
        raise AssertionError("cov_matrix should not be called on cache hit")

    monkeypatch.setattr("ultimate_project.optics.kl_modes.cov_matrix", _fail_if_called)
    kl_cached, evals_cached = build_kl_modes(
        pupil=pupil,
        num_modes=8,
        r0=0.118,
        L0=20.0,
        wavelength_um=0.658,
        low_res_n=32,
        diameter_m=SUBARU_DIAMETER_M,
        device="cpu",
        cache_path=cache_path,
    )
    assert kl_cached.shape == (8, 64, 64)
    assert torch.equal(kl_cached, kl_modes[:8])
    assert torch.equal(evals_cached, eigenvalues_um2[:8])

    # Metadata mismatch on cache reload raises descriptive ValueError.
    with pytest.raises(ValueError, match="metadata mismatch"):
        build_kl_modes(
            pupil=pupil,
            num_modes=8,
            r0=0.15,
            L0=20.0,
            wavelength_um=0.658,
            low_res_n=32,
            diameter_m=SUBARU_DIAMETER_M,
            device="cpu",
            cache_path=cache_path,
        )


def test_kl_modes_nystrom_upsampling_and_mps_portability() -> None:
    """Verify Nystrom upsampling + QR on a 96x96 grid and MPS portability when available."""
    pupil_96 = generate_subaru_pupil(npix=96, device="cpu", dtype=torch.float32)
    kl_96, evals_96 = build_kl_modes(
        pupil=pupil_96,
        num_modes=12,
        low_res_n=32,
        device="cpu",
    )
    assert kl_96.shape == (12, 96, 96)
    assert evals_96.shape == (12,)
    support = pupil_96 > 0.0
    q = kl_96[:, support].T
    assert torch.allclose(q.T @ q, torch.eye(12, dtype=torch.float32), atol=1e-5)
    assert q.mean(dim=0).abs().max().item() < 1e-6

    if torch.backends.mps.is_available():
        pupil_64 = generate_subaru_pupil(npix=64, device="mps", dtype=torch.float32)
        kl_mps, evals_mps = build_kl_modes(
            pupil=pupil_64,
            num_modes=8,
            low_res_n=16,
            device="mps",
        )
        assert kl_mps.device.type == "mps"
        assert evals_mps.device.type == "mps"
        assert kl_mps.shape == (8, 64, 64)
        q_mps = kl_mps.cpu()[:, (pupil_64.cpu() > 0.0)].T
        assert torch.allclose(q_mps.T @ q_mps, torch.eye(8, dtype=torch.float32), atol=1e-5)
        assert q_mps.mean(dim=0).abs().max().item() < 1e-6


@pytest.mark.slow
def test_kl_modes_320_canonical_grid() -> None:
    """Full-resolution 320x320 KL synthesis from 64x64 eigensolve (~30s on CPU)."""
    pupil_320 = generate_subaru_pupil(npix=320, device="cpu", dtype=torch.float32)
    kl_320, evals_320 = build_kl_modes(
        pupil=pupil_320,
        num_modes=12,
        low_res_n=64,
        device="cpu",
    )
    assert kl_320.shape == (12, 320, 320)
    assert evals_320.shape == (12,)
    support = pupil_320 > PUPIL_SUPPORT_EPS
    q = kl_320[:, support].T
    assert torch.allclose(q.T @ q, torch.eye(12, dtype=torch.float32), atol=1e-5)
    assert q.mean(dim=0).abs().max().item() < 1e-6


@pytest.mark.parametrize("npix", [256, 320])
def test_subaru_pupil_physical_geometry_and_zero_roundoff_dust(npix: int) -> None:
    """Subaru AO188+IRCS pupil has exact obscuration, offset 51.75 deg spiders, area fraction, and zero <1e-7 dust."""
    pupil = generate_subaru_pupil(npix=npix, device="cpu", dtype=torch.float32)
    assert pupil.shape == (npix, npix)
    assert PUPIL_SUPPORT_EPS == pytest.approx(1e-6, rel=0.0, abs=0.0)
    assert int(((pupil > 0.0) & (pupil < 1e-7)).sum().item()) == 0

    dx = SUBARU_DIAMETER_M / float(npix)
    coords = ((torch.arange(npix, dtype=torch.float64) + 0.5) - 0.5 * float(npix)) * dx
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    rr = torch.hypot(xx, yy)

    # Secondary obscuration & exterior primary are strictly 0.0
    assert float(pupil[rr < 0.96 * (SUBARU_SECONDARY_M / 2.0)].max().item()) == 0.0
    assert float(pupil[rr > 1.02 * (SUBARU_DIAMETER_M / 2.0)].max().item()) == 0.0

    # All four +-0.639 m offset 51.75 deg spider centerlines (poppy CCW from +y convention) are strictly 0.0
    angles_deg = (
        90.0 - SPIDER_ANGLE_DEG,
        90.0 + SPIDER_ANGLE_DEG,
        270.0 - SPIDER_ANGLE_DEG,
        270.0 + SPIDER_ANGLE_DEG,
    )
    offsets_x = (
        -SPIDER_OFFSET_M / 2.0,
        -SPIDER_OFFSET_M / 2.0,
        SPIDER_OFFSET_M / 2.0,
        SPIDER_OFFSET_M / 2.0,
    )
    sampled = 0
    for ang_deg, x0 in zip(angles_deg, offsets_x):
        ang_rad = math.radians(ang_deg)
        for t_m in (1.5, 2.0, 2.5, 3.0):
            px_m = x0 - t_m * math.sin(ang_rad)
            py_m = t_m * math.cos(ang_rad)
            if math.hypot(px_m, py_m) < 0.95 * (SUBARU_DIAMETER_M / 2.0):
                ix = int(round(px_m / dx + 0.5 * float(npix) - 0.5))
                iy = int(round(py_m / dx + 0.5 * float(npix) - 0.5))
                assert float(pupil[iy, ix].item()) == 0.0
                sampled += 1
    assert sampled >= 12

    # Clear-aperture intensity fraction mean(A^2)/(pi/4) in [0.80, 0.85] and active support in [0.660, 0.680]
    clear_frac = float(pupil.square().mean().item()) / (math.pi / 4.0)
    active_frac = float((pupil > PUPIL_SUPPORT_EPS).to(torch.float32).mean().item())
    assert 0.80 <= clear_frac <= 0.85
    assert 0.660 <= active_frac <= 0.680


def test_propagation_nyquist_stamp_guards_gray_pupil_and_bimodal_tilt() -> None:
    """Propagation enforces Nyquist fft_size >= 2*max(H,W)-1, stamp<=fft_size, gray peak, and bimodal opposing tilt."""
    pupil16 = torch.ones((16, 16), dtype=torch.float32)
    phase16 = torch.zeros((1, 1, 16, 16), dtype=torch.float32)
    wl_j = torch.tensor([1250.0], dtype=torch.float32)

    # Sub-Nyquist fft_size=30 (< 2*16 - 1 = 31) rejected; exact Nyquist fft_size=31 succeeds with DC at stamp//2
    with pytest.raises(ValueError, match="Nyquist"):
        integrated_on_axis_psf(
            phase16, pupil16, wl_j, types.SimpleNamespace(fft_size=30, stamp=8, frame_chunk=1, ref_nm=1250.0)
        )
    psf_nyq = integrated_on_axis_psf(
        phase16, pupil16, wl_j, types.SimpleNamespace(fft_size=31, stamp=8, frame_chunk=1, ref_nm=1250.0)
    )[0]
    assert divmod(int(psf_nyq.argmax().item()), 8) == (4, 4)

    # stamp > fft_size rejected
    with pytest.raises(ValueError, match="stamp"):
        integrated_on_axis_psf(
            phase16, pupil16, wl_j, types.SimpleNamespace(fft_size=32, stamp=34, frame_chunk=1, ref_nm=1250.0)
        )

    # Gray-apodized pupil (0 < A < 1 so A^2 != A) exact Parseval peak (sum A)^2 / (N_fft^2 * sum A^2)
    n_pupil, n_fft, stamp = 256, 512, 128
    coords = ((torch.arange(n_pupil, dtype=torch.float32) + 0.5) - 0.5 * float(n_pupil)) / (0.5 * float(n_pupil))
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    rr = torch.hypot(xx, yy)
    gray_pupil = torch.where(rr <= 1.0, 0.25 + 0.70 * torch.exp(-1.5 * rr.square()), torch.zeros_like(rr))
    assert not torch.allclose(gray_pupil, gray_pupil.square())
    cfg_512 = types.SimpleNamespace(fft_size=n_fft, stamp=stamp, frame_chunk=2, ref_nm=1250.0)
    psf_gray = integrated_on_axis_psf(torch.zeros((1, 1, n_pupil, n_pupil)), gray_pupil, wl_j, cfg_512)[0]
    assert divmod(int(psf_gray.argmax().item()), stamp) == (64, 64)
    expected_gray_peak = float((gray_pupil.sum().square() / ((n_fft**2) * gray_pupil.square().sum())).item())
    assert float(psf_gray[64, 64].item()) == pytest.approx(expected_gray_peak, rel=1e-6, abs=0.0)

    # T=2 opposing tilt [+4 px, -4 px] (mean phase == 0 identically) -> bimodal incoherent PSF, NOT single Airy core
    circ = (rr <= 1.0).to(torch.float32)
    cols = torch.arange(n_pupil, dtype=torch.float32)
    ramp_4px = (2.0 * math.pi * 4.0 / float(n_fft)) * cols[None, :].expand(n_pupil, n_pupil) * circ
    opposing_phase = torch.stack([ramp_4px, -ramp_4px], dim=0).unsqueeze(0)  # [1, 2, 256, 256]
    assert float(opposing_phase.mean(dim=1).abs().max().item()) == 0.0
    psf_dl = integrated_on_axis_psf(torch.zeros((1, 1, n_pupil, n_pupil)), circ, wl_j, cfg_512)[0]
    i_dl = float(psf_dl[64, 64].item())
    psf_bimodal = integrated_on_axis_psf(opposing_phase, circ, wl_j, cfg_512)[0]
    assert float(psf_bimodal[64, 68].item()) == pytest.approx(0.5 * i_dl, rel=2e-2)
    assert float(psf_bimodal[64, 60].item()) == pytest.approx(0.5 * i_dl, rel=2e-2)
    assert float(psf_bimodal[64, 64].item()) < 0.02 * i_dl


def test_kl_analytical_von_karman_kolmogorov_achromatic_symmetry_and_cache(tmp_path: Path) -> None:
    """Verify analytical von Karman C(0), Kolmogorov limit, achromatic OPD eigenvalues, symmetry, Rayleigh residual, and cache guards."""
    r0 = 0.118
    L0 = 20.0
    expected_c0 = (
        (scipy_gamma(11.0 / 6.0) * scipy_gamma(5.0 / 6.0) / (2.0 * (math.pi ** (8.0 / 3.0))))
        * (((24.0 / 5.0) * scipy_gamma(6.0 / 5.0)) ** (5.0 / 6.0))
        * ((L0 / r0) ** (5.0 / 3.0))
    )
    c0 = float(cov_matrix(torch.tensor([0.0], dtype=torch.float64), r0=r0, L0=L0, device="cpu").item())
    assert c0 == pytest.approx(expected_c0, rel=1e-11, abs=0.0)

    c0_double_r0 = float(cov_matrix(torch.tensor([0.0], dtype=torch.float64), r0=2.0 * r0, L0=L0, device="cpu").item())
    assert (c0_double_r0 / c0) == pytest.approx(2.0 ** (-5.0 / 3.0), rel=1e-11, abs=0.0)

    # Kolmogorov small-lag structure function limit at L0 = 1e6 m
    r_vals = torch.tensor([0.01, 0.05, 0.1, 0.25, 0.5], dtype=torch.float64)
    c0_kolm = cov_matrix(torch.tensor([0.0], dtype=torch.float64), r0=r0, L0=1e6, device="cpu")
    cr_kolm = cov_matrix(r_vals, r0=r0, L0=1e6, device="cpu")
    d_phi = 2.0 * (c0_kolm - cr_kolm)
    expected_d_phi = 6.883877 * ((r_vals / r0) ** (5.0 / 3.0))
    assert torch.allclose(d_phi, expected_d_phi, rtol=2e-2, atol=0.0)

    # Centered circular [64, 64] pupil, low_res_n=16: achromatic eigenvalues, 90/180 deg Tip+Tilt symmetry, Rayleigh residual < 0.05
    n_grid = 64
    low_res_n = 16
    dx = SUBARU_DIAMETER_M / float(n_grid)
    coords = ((torch.arange(n_grid, dtype=torch.float64) + 0.5) - 0.5 * float(n_grid)) * dx
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    circ_pupil = ((xx.square() + yy.square()) <= (SUBARU_DIAMETER_M / 2.0) ** 2).to(torch.float32)

    # Inject sub-1e-6 dust outside the circle and verify KL ignores it (0.0 strictly outside pupil > 1e-6)
    circ_with_dust = circ_pupil.clone()
    circ_with_dust[0, 0] = 2.27e-13

    kl_ref, evals_ref = build_kl_modes(
        pupil=circ_with_dust,
        num_modes=16,
        r0=r0,
        L0=L0,
        wavelength_um=0.500,
        low_res_n=low_res_n,
        diameter_m=SUBARU_DIAMETER_M,
        device="cpu",
    )
    assert float(kl_ref[:, 0, 0].abs().max().item()) == 0.0

    for wl_um in (0.658, 1.250, 2.200):
        _, evals_wl = build_kl_modes(
            pupil=circ_pupil,
            num_modes=16,
            r0=r0,
            L0=L0,
            wavelength_um=wl_um,
            low_res_n=low_res_n,
            diameter_m=SUBARU_DIAMETER_M,
            device="cpu",
        )
        assert torch.allclose(evals_wl, evals_ref, rtol=1e-6, atol=0.0)

    # Tip+Tilt power symmetry under 180 deg inversion and 90 deg rotation
    tt_power = kl_ref[0].square() + kl_ref[1].square()
    tt_max = float(tt_power.max().item())
    assert float((tt_power - torch.flip(tt_power, dims=[0, 1])).abs().max().item()) / tt_max < 1e-3
    assert float((tt_power - torch.rot90(tt_power, 1, dims=[0, 1])).abs().max().item()) / tt_max < 1e-3

    # High-res Rayleigh diagonalization residual < 0.05
    support = circ_pupil > PUPIL_SUPPORT_EPS
    yh, xh = torch.where(support)
    xh_p = ((xh.to(torch.float64) + 0.5) - 0.5 * float(n_grid)) * dx
    yh_p = ((yh.to(torch.float64) + 0.5) - 0.5 * float(n_grid)) * dx
    r_high = torch.hypot(xh_p[:, None] - xh_p[None, :], yh_p[:, None] - yh_p[None, :])
    c_high = cov_matrix(r_high, r0=r0, L0=L0, device="cpu")
    c_high_c = c_high - c_high.mean(dim=0, keepdim=True) - c_high.mean(dim=1, keepdim=True) + c_high.mean()
    q_mat = kl_ref[:, support].T.to(torch.float64)
    proj = q_mat.T @ c_high_c @ q_mat
    off_diag = proj - torch.diag(torch.diag(proj))
    rayleigh_residual = float((torch.linalg.norm(off_diag) / torch.linalg.norm(proj)).item())
    assert rayleigh_residual < 0.05

    # Cache validation rejects mismatched low_res_n, pupil_B, L0, diameter_m, and stale missing pupil_sha256
    cache_path = tmp_path / "kl_checked.pt"
    kl_a, ev_a = build_kl_modes(
        pupil=circ_pupil,
        num_modes=8,
        r0=r0,
        L0=L0,
        low_res_n=16,
        diameter_m=SUBARU_DIAMETER_M,
        device="cpu",
        cache_path=cache_path,
    )
    kl_a2, ev_a2 = build_kl_modes(
        pupil=circ_pupil,
        num_modes=8,
        r0=r0,
        L0=L0,
        low_res_n=16,
        diameter_m=SUBARU_DIAMETER_M,
        device="cpu",
        cache_path=cache_path,
    )
    assert torch.equal(kl_a, kl_a2) and torch.equal(ev_a, ev_a2)

    with pytest.raises(ValueError, match="low_res_n"):
        build_kl_modes(pupil=circ_pupil, num_modes=8, r0=r0, L0=L0, low_res_n=32, cache_path=cache_path)

    pupil_b = circ_pupil.clone()
    pupil_b[30:34, 30:34] = 0.0
    with pytest.raises(ValueError, match="pupil_sha256"):
        build_kl_modes(pupil=pupil_b, num_modes=8, r0=r0, L0=L0, low_res_n=16, cache_path=cache_path)

    with pytest.raises(ValueError, match="L0"):
        build_kl_modes(pupil=circ_pupil, num_modes=8, r0=r0, L0=30.0, low_res_n=16, cache_path=cache_path)

    with pytest.raises(ValueError, match="diameter_m"):
        build_kl_modes(pupil=circ_pupil, num_modes=8, r0=r0, L0=L0, low_res_n=16, diameter_m=8.2, cache_path=cache_path)

    # Legacy cache missing pupil_sha256 fails loudly
    stale = torch.load(cache_path, map_location="cpu", weights_only=True)
    stale["metadata"].pop("pupil_sha256")
    stale_path = tmp_path / "kl_stale.pt"
    torch.save(stale, stale_path)
    with pytest.raises(ValueError, match="pupil_sha256"):
        build_kl_modes(pupil=circ_pupil, num_modes=8, r0=r0, L0=L0, low_res_n=16, cache_path=stale_path)
