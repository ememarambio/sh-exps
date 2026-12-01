"""Unit tests for ultimate_project.optics (pupil geometry and KL basis)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ultimate_project.optics import (
    DEFAULT_PUPIL_GRID,
    SUBARU_DIAMETER_M,
    build_kl_modes,
    cov_matrix,
    generate_subaru_pupil,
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
    support = pupil_320 > 0.0
    q = kl_320[:, support].T
    assert torch.allclose(q.T @ q, torch.eye(12, dtype=torch.float32), atol=1e-5)
    assert q.mean(dim=0).abs().max().item() < 1e-6
