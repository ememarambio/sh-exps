"""Unit tests for ultimate_project.evaluation runners and orchestrator."""

from __future__ import annotations

import io
import math
from pathlib import Path
import tarfile

import numpy as np
import pytest
import torch
import torch.nn as nn

import ultimate_project.evaluation as eval_pkg
from ultimate_project.data.loaders import build_linear_test_loader, build_test_loader
from ultimate_project.data.stats import WAVELENGTH_UM, DatasetStats
from ultimate_project.evaluation import (
    EVAL_MODES,
    calculate_marechal_strehl,
    calculate_piston_removed_mse,
    evaluate_klvariance,
    evaluate_noisetest,
    evaluate_rmse,
    predict_opd,
    run_evaluation,
)
from ultimate_project.models import build_model
from ultimate_project.training.checkpoints import save_checkpoint
import ultimate_project.evaluation.runners as runners_mod


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _make_ring_pupil(size: int = 32, inner_r: float = 0.25, outer_r: float = 0.85) -> torch.Tensor:
    coords = torch.linspace(-1.0, 1.0, size)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    rr = torch.sqrt(xx * xx + yy * yy)
    return ((rr >= inner_r) & (rr <= outer_r)).to(torch.float32)


def _make_orthonormal_kl_modes(pupil: torch.Tensor, num_modes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Create piston-free orthonormal KL modes on active pupil pixels and decaying variances."""
    h, w = pupil.shape
    active = pupil > 0
    n_active = int(active.sum().item())
    torch.manual_seed(123)
    raw = torch.randn(n_active, num_modes + 1, dtype=torch.float32)
    raw = raw - raw.mean(dim=0, keepdim=True)
    # Prepend constant piston vector so QR enforces zero mean over active pixels.
    piston = torch.full((n_active, 1), 1.0 / math.sqrt(n_active), dtype=torch.float32)
    q_aug, _ = torch.linalg.qr(torch.cat([piston, raw], dim=1), mode="reduced")
    q = q_aug[:, 1 : num_modes + 1]  # [n_active, num_modes]

    modes = torch.zeros((num_modes, h, w), dtype=torch.float32)
    modes[:, active] = q.T
    variances = torch.linspace(1.0, 0.1, num_modes, dtype=torch.float32)
    return modes, variances


def _make_gaussian_spots(
    batch_size: int,
    n_subaps: int,
    subap_size: int,
    shifts: torch.Tensor,
    flux: float = 1000.0,
    bg: float = 0.0,
) -> torch.Tensor:
    n_sa = n_subaps * n_subaps
    coords = torch.arange(subap_size, dtype=torch.float32)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    center = (subap_size - 1) / 2.0

    dx = shifts[:, :, 0].view(batch_size, n_sa, 1, 1)
    dy = shifts[:, :, 1].view(batch_size, n_sa, 1, 1)
    sigma = 1.1
    spot = torch.exp(
        -(
            (gx.view(1, 1, subap_size, subap_size) - (center + dx)) ** 2
            + (gy.view(1, 1, subap_size, subap_size) - (center + dy)) ** 2
        )
        / (2.0 * sigma**2)
    )
    spot = spot / spot.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12) * flux + bg
    return (
        spot.view(batch_size, n_subaps, n_subaps, subap_size, subap_size)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch_size, 1, n_subaps * subap_size, n_subaps * subap_size)
    )


def _write_phase_shard(
    tar_path: Path,
    frames_u16: np.ndarray,
    phases_rad: np.ndarray,
    signal_frames_u16: np.ndarray | None = None,
) -> None:
    """Write a synthetic WebDataset .tar shard from arrays of shape [N, H, W] and [N, 1, Hp, Wp]."""
    with tarfile.open(tar_path, "w") as tf:
        for idx in range(frames_u16.shape[0]):
            key = f"{idx:06d}"
            fields = [
                ("frame.npy", frames_u16[idx]),
                ("phase.npy", phases_rad[idx]),
            ]
            if signal_frames_u16 is not None:
                fields.append(("signal_frame.npy", signal_frames_u16[idx]))
            for suffix, arr in fields:
                payload = _npy_bytes(arr)
                info = tarfile.TarInfo(name=f"{key}.{suffix}")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))


class _DummyViTModel(nn.Module):
    """Returns a linear multiple of input spatial mean scaled onto a fixed pattern."""

    def __init__(self, pattern: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("pattern", pattern)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.mean(dim=(1, 2, 3), keepdim=True)
        return scale * self.pattern.unsqueeze(0).unsqueeze(0)


class _DummyUNetModel(nn.Module):
    """Checks batched pupil argument matches batch size and returns pupil-masked prediction."""

    def __init__(self, pattern: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("pattern", pattern)

    def forward(self, x: torch.Tensor, pupil: torch.Tensor) -> torch.Tensor:
        assert pupil.shape[0] == x.shape[0]
        assert pupil.shape[-2:] == self.pattern.shape[-2:]
        scale = x.mean(dim=(1, 2, 3), keepdim=True)
        mask = (pupil > 0).unsqueeze(1).to(dtype=x.dtype)
        return scale * self.pattern.unsqueeze(0).unsqueeze(0) * mask


class _DummyMAPModel(nn.Module):
    """Returns (coeffs, phase_opd) matching MAP reconstructor signature."""

    def __init__(self, pattern: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("pattern", pattern)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = x.mean(dim=(1, 2, 3), keepdim=True)
        phase = scale * self.pattern.unsqueeze(0).unsqueeze(0)
        return scale.reshape(x.shape[0], 1), phase


class _DummyPbar:
    def __init__(self) -> None:
        self.updates = 0
        self.postfixes: list[dict] = []

    def set_postfix(self, **kwargs) -> None:
        self.postfixes.append(kwargs)

    def update(self, n: int = 1) -> None:
        self.updates += n


def test_evaluation_exports_and_no_cuda_hardcoding() -> None:
    assert set(EVAL_MODES) == {"rmse", "noisetest", "klvariance"}
    for name in (
        "predict_opd",
        "evaluate_rmse",
        "evaluate_noisetest",
        "evaluate_klvariance",
        "run_evaluation",
        "calculate_piston_removed_mse",
        "calculate_marechal_strehl",
    ):
        assert hasattr(eval_pkg, name)

    source = Path(runners_mod.__file__).read_text(encoding="utf-8")
    for forbidden in (
        '.to("cuda")',
        ".to('cuda')",
        'device="cuda"',
        "device='cuda'",
        'torch.device("cuda")',
        "torch.device('cuda')",
        "torch.cuda.mem_get_info",
    ):
        assert forbidden not in source


def test_predict_opd_all_four_model_types() -> None:
    pupil = _make_ring_pupil(16)
    pattern = torch.ones((16, 16), dtype=torch.float32)
    frames = torch.full((3, 1, 16, 16), 2.0, dtype=torch.float32)

    for mtype, model in [
        ("vit", _DummyViTModel(pattern)),
        ("unet", _DummyUNetModel(pattern)),
        ("map_twcog", _DummyMAPModel(pattern)),
        ("map_crlb", _DummyMAPModel(pattern)),
    ]:
        out = predict_opd(model, mtype, frames, pupil)
        assert out.shape == (3, 1, 16, 16)

    with pytest.raises(ValueError, match="Unsupported model_type"):
        predict_opd(_DummyViTModel(pattern), "unknown", frames, pupil)


def test_evaluate_rmse_retains_all_17_samples_with_batch_size_4(tmp_path: Path) -> None:
    """17 samples with batch_size=4 yields 5 batches (4, 4, 4, 4, 1) and saves shape (17,)."""
    n_samples = 17
    grid = 16
    pupil = _make_ring_pupil(grid)
    active = pupil > 0

    # Pattern with zero outside pupil and known spatial variance on active pixels.
    coords = torch.linspace(-1.0, 1.0, grid)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    pattern = torch.where(active, xx, torch.zeros_like(xx))
    pattern_var = float(torch.var(pattern[active], unbiased=False).item())

    # Frames have integer values (100 + idx) so standardized with mean=100, std=1 -> idx.
    frames_u16 = np.stack(
        [np.full((8, 8), 100 + idx, dtype=np.uint16) for idx in range(n_samples)], axis=0
    )
    # Zero target phase so residual == pred == idx * pattern + piston.
    phases_rad = np.zeros((n_samples, 1, grid, grid), dtype=np.float32)
    shard_path = tmp_path / "rmse_17.tar"
    _write_phase_shard(shard_path, frames_u16, phases_rad)

    stats = DatasetStats(mean=100.0, std=1.0, wavelength_um=WAVELENGTH_UM)
    loader = build_test_loader(
        shard_path, stats=stats, batch_size=4, num_workers=0, partial=True, pin_memory=False
    )

    pbar = _DummyPbar()
    out_dir = tmp_path / "rmse_out"
    model = _DummyUNetModel(pattern)
    res = evaluate_rmse(
        model=model,
        model_type="unet",
        pupil=pupil,
        loader=loader,
        output_dir=out_dir,
        device="cpu",
        precision="fp32",
        wavelength_um=WAVELENGTH_UM,
        pbar=pbar,
    )

    assert pbar.updates == 5  # ceil(17 / 4) = 5 batches including trailing size-1 batch
    assert res["num_samples"] == n_samples

    mse = np.load(out_dir / "mse.npy")
    rmse = np.load(out_dir / "rmse.npy")
    sr = np.load(out_dir / "sr.npy")
    assert mse.shape == (n_samples,) and mse.dtype == np.float32
    assert rmse.shape == (n_samples,) and rmse.dtype == np.float32
    assert sr.shape == (n_samples,) and sr.dtype == np.float32

    expected_mse = np.array([(idx**2) * pattern_var for idx in range(n_samples)], dtype=np.float32)
    expected_rmse = np.sqrt(expected_mse)
    expected_sr = np.exp(-expected_mse * ((2.0 * math.pi / WAVELENGTH_UM) ** 2)).astype(np.float32)

    assert np.allclose(mse, expected_mse, atol=1e-5, rtol=1e-5)
    assert np.allclose(rmse, expected_rmse, atol=1e-5, rtol=1e-5)
    assert np.allclose(sr, expected_sr, atol=1e-5, rtol=1e-5)


def test_evaluate_noisetest_pupil_masked_measurement_variance(tmp_path: Path) -> None:
    """sigma^2_meas is computed strictly over valid pupil pixels (not diluted by full grid)."""
    grid = 32
    pupil = _make_ring_pupil(grid)
    active = pupil > 0
    pupil_frac = float(active.sum().item()) / float(grid * grid)
    assert pupil_frac < 0.7  # ring pupil leaves >30% outside pixels

    # Non-constant pattern inside pupil, zero outside.
    coords = torch.linspace(-1.0, 1.0, grid)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    pattern = torch.where(active, xx + 0.5 * yy, torch.zeros_like(xx))

    # Build 6 samples with batch_size=4 (batches of 4 and 2).
    n_samples = 6
    frames_u16 = np.stack(
        [np.full((8, 8), 100 + 2 * idx + 1, dtype=np.uint16) for idx in range(n_samples)], axis=0
    )
    sig_frames_u16 = np.stack(
        [np.full((8, 8), 100 + idx, dtype=np.uint16) for idx in range(n_samples)], axis=0
    )
    # Phase in radians corresponding to pattern_opd = (idx + 0.5) * pattern.
    rad_per_um = (2.0 * math.pi) / WAVELENGTH_UM
    phases_rad = np.stack(
        [((idx + 0.5) * pattern.numpy())[None, :, :] * rad_per_um for idx in range(n_samples)],
        axis=0,
    ).astype(np.float32)

    shard_path = tmp_path / "noisetest.tar"
    _write_phase_shard(shard_path, frames_u16, phases_rad, signal_frames_u16=sig_frames_u16)

    stats = DatasetStats(mean=100.0, std=1.0, wavelength_um=WAVELENGTH_UM)
    loader = build_test_loader(
        shard_path,
        stats=stats,
        batch_size=4,
        num_workers=0,
        triplet=True,
        partial=True,
        pin_memory=False,
    )

    out_dir = tmp_path / "noisetest_out"
    model = _DummyViTModel(pattern)
    res = evaluate_noisetest(
        model=model,
        model_type="vit",
        pupil=pupil,
        loader=loader,
        output_dir=out_dir,
        device="cpu",
        precision="fp32",
    )
    assert res["num_samples"] == n_samples

    meas_mse = np.load(out_dir / "meas" / "mse.npy")
    full_mse = np.load(out_dir / "full" / "mse.npy")
    sig_mse = np.load(out_dir / "signal" / "mse.npy")
    assert meas_mse.shape == (n_samples,)
    assert full_mse.shape == (n_samples,)
    assert sig_mse.shape == (n_samples,)

    # For sample idx: frame scale = 2*idx+1, sig scale = idx -> (pred - sig_pred) = (idx+1) * pattern.
    # Unmasked 32x32 variance would be strictly smaller (diluted by outside-pupil zeros).
    pattern_var_pupil = float(torch.var(pattern[active], unbiased=False).item())
    pattern_var_unmasked = float(torch.var(pattern, unbiased=False).item())
    assert pattern_var_pupil > pattern_var_unmasked * 1.3

    expected_meas = np.array(
        [((idx + 1) ** 2) * pattern_var_pupil for idx in range(n_samples)], dtype=np.float32
    )
    unmasked_meas = np.array(
        [((idx + 1) ** 2) * pattern_var_unmasked for idx in range(n_samples)], dtype=np.float32
    )
    assert np.allclose(meas_mse, expected_meas, atol=1e-5, rtol=1e-5)
    assert not np.allclose(meas_mse, unmasked_meas, rtol=1e-2)

    # Full error = (2*idx+1) - (idx+0.5) = idx + 0.5; signal error = idx - (idx+0.5) = -0.5.
    expected_full = np.array(
        [((idx + 0.5) ** 2) * pattern_var_pupil for idx in range(n_samples)], dtype=np.float32
    )
    expected_sig = np.full((n_samples,), 0.25 * pattern_var_pupil, dtype=np.float32)
    assert np.allclose(full_mse, expected_full, atol=1e-5, rtol=1e-5)
    assert np.allclose(sig_mse, expected_sig, atol=1e-5, rtol=1e-5)


def test_evaluate_noisetest_map_pairing_requires_signal_and_runs_end_to_end(tmp_path: Path) -> None:
    """MAP noisetest pairs noisy map_twcog/map_crlb with signal=True, CRLB=True reference MAP."""
    n_subaps = 8
    subap_size = 8
    grid = 32
    num_modes = 3
    pupil = _make_ring_pupil(grid)
    kl_modes, variances = _make_orthonormal_kl_modes(pupil, num_modes)

    # Synthesize 9 triplet samples quantized cleanly to uint16.
    torch.manual_seed(99)
    n_samples = 9
    n_sa = n_subaps * n_subaps
    coefs = 0.25 * torch.randn(n_samples, num_modes)
    phases_um = torch.tensordot(coefs, kl_modes, dims=([1], [0])).unsqueeze(1)  # [N, 1, 32, 32]
    phases_rad = (phases_um * (2.0 * math.pi / WAVELENGTH_UM)).numpy().astype(np.float32)

    shifts = torch.zeros((n_samples, n_sa, 2), dtype=torch.float32)
    shifts[:, :, 0] = 0.6 * coefs[:, 0:1]
    shifts[:, :, 1] = 0.6 * coefs[:, 1:2]
    sig_frames = _make_gaussian_spots(n_samples, n_subaps, subap_size, shifts=shifts, flux=2000.0, bg=0.0)
    noisy_frames = (sig_frames + 10.0 + 1.5 * torch.randn_like(sig_frames)).clamp_min(0.0)

    sig_u16 = sig_frames.squeeze(1).round().numpy().astype(np.uint16)
    noisy_u16 = noisy_frames.squeeze(1).round().numpy().astype(np.uint16)

    shard_path = tmp_path / "map_triplet.tar"
    _write_phase_shard(shard_path, noisy_u16, phases_rad, signal_frames_u16=sig_u16)

    # Missing signal_model raises ValueError for direct evaluate_noisetest with MAP.
    dummy_loader = build_linear_test_loader(
        shard_path, batch_size=4, num_workers=0, triplet=True, partial=True, pin_memory=False
    )
    with pytest.raises(ValueError, match="signal_model"):
        evaluate_noisetest(
            model=_DummyMAPModel(torch.zeros((grid, grid))),
            model_type="map_twcog",
            pupil=pupil,
            loader=dummy_loader,
            output_dir=tmp_path / "should_fail",
            device="cpu",
            precision="fp32",
        )

    out_dir = tmp_path / "map_noisetest"
    map_cache = tmp_path / "map_twcog_cache.pt"
    sig_cache = tmp_path / "map_sig_crlb_cache.pt"

    res = run_evaluation(
        eval_mode="noisetest",
        model_type="map_twcog",
        test_shards=shard_path,
        calib_shards=shard_path,
        output_dir=out_dir,
        pupil=pupil,
        n_subaps=n_subaps,
        batch_size=4,
        calib_batch_size=5,
        num_workers=0,
        device="cpu",
        precision="fp32",
        kl_modes=kl_modes,
        kl_variances=variances,
        map_cache=map_cache,
        signal_map_cache=sig_cache,
        map_num_modes=num_modes,
        max_calib_samples=n_samples,
        pin_memory=False,
    )

    assert res["num_samples"] == n_samples
    assert map_cache.exists()
    assert sig_cache.exists()

    # Validate signal cache metadata confirms signal=True, crlb=True pairing.
    sig_payload = torch.load(sig_cache, map_location="cpu", weights_only=True)
    assert sig_payload["metadata"]["signal"] is True
    assert sig_payload["metadata"]["crlb"] is True

    main_payload = torch.load(map_cache, map_location="cpu", weights_only=True)
    assert main_payload["metadata"]["signal"] is False
    assert main_payload["metadata"]["crlb"] is False

    for sub in ("full", "signal", "meas"):
        for metric in ("mse", "rmse", "sr"):
            arr = np.load(out_dir / sub / f"{metric}.npy")
            assert arr.shape == (n_samples,)
            assert arr.dtype == np.float32
            assert np.all(np.isfinite(arr))


def test_evaluate_klvariance_recovers_exact_modal_amplitudes_and_removes_piston(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N=11 samples (batch_size=4) recovers exact [M, 11] KL coefficients despite piston & outside-pupil noise."""
    grid = 24
    num_modes = 5
    n_samples = 11
    pupil = _make_ring_pupil(grid)
    active = pupil > 0
    kl_modes, _ = _make_orthonormal_kl_modes(pupil, num_modes)

    torch.manual_seed(2026)
    true_coeffs = torch.randn(num_modes, n_samples, dtype=torch.float32)  # [M, 11]
    pistons = torch.linspace(-5.0, 5.0, n_samples, dtype=torch.float32)

    # Synthesize gt_opd = -(true_coeffs^T @ kl_modes) + piston + outside-pupil garbage,
    # and make dummy model output zeros so residual (pred - gt) = true_coeffs^T @ kl_modes - piston.
    gt_opd = -torch.tensordot(true_coeffs.T, kl_modes, dims=([1], [0])).unsqueeze(1)  # [N, 1, H, W]
    for idx in range(n_samples):
        gt_opd[idx, 0, active] += pistons[idx]
        gt_opd[idx, 0, ~active] = 1234.5 * (idx + 1)

    rad_per_um = (2.0 * math.pi) / WAVELENGTH_UM
    phases_rad = (gt_opd * rad_per_um).numpy().astype(np.float32)
    frames_u16 = np.zeros((n_samples, 8, 8), dtype=np.uint16)

    shard_path = tmp_path / "kl_11.tar"
    _write_phase_shard(shard_path, frames_u16, phases_rad)

    stats = DatasetStats(mean=0.0, std=1.0, wavelength_um=WAVELENGTH_UM)
    loader = build_test_loader(
        shard_path, stats=stats, batch_size=4, num_workers=0, partial=True, pin_memory=False
    )

    zero_model = _DummyViTModel(torch.zeros((grid, grid), dtype=torch.float32))
    out_dir = tmp_path / "kl_out"

    res = evaluate_klvariance(
        model=zero_model,
        model_type="vit",
        pupil=pupil,
        loader=loader,
        kl_modes_2d=kl_modes,
        output_dir=out_dir,
        device="cpu",
        precision="fp32",
        save_gt=True,
    )

    assert res["num_modes"] == num_modes
    assert res["num_samples"] == n_samples

    saved_kl = np.load(out_dir / "kl_vit.npy")
    saved_gt = np.load(out_dir / "kl_gt.npy")
    assert saved_kl.shape == (num_modes, n_samples) and saved_kl.dtype == np.float32
    assert saved_gt.shape == (num_modes, n_samples) and saved_gt.dtype == np.float32

    assert np.allclose(saved_kl, true_coeffs.numpy(), atol=1e-4, rtol=1e-4)
    assert np.allclose(saved_gt, -true_coeffs.numpy(), atol=1e-4, rtol=1e-4)

    # Verify MPS NotImplementedError fallback path in _safe_lstsq.
    real_lstsq = torch.linalg.lstsq
    call_count = 0

    def _flaky_lstsq(a: torch.Tensor, b: torch.Tensor):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise NotImplementedError("Simulated MPS lstsq gap")
        return real_lstsq(a, b)

    monkeypatch.setattr(torch.linalg, "lstsq", _flaky_lstsq)
    a_small = torch.eye(4, 2)
    b_small = torch.tensor([[1.0], [2.0], [0.0], [0.0]])
    sol = runners_mod._safe_lstsq(a_small, b_small)
    assert call_count == 2
    assert torch.allclose(sol, torch.tensor([[1.0], [2.0]]))


def test_run_evaluation_unet_checkpoint_rmse_and_klvariance_with_kl_cache(tmp_path: Path) -> None:
    """End-to-end run_evaluation for unet loads checkpoint, stats_path, and kl_cache."""
    pupil = _make_ring_pupil(320)
    n_subaps = 8
    n_samples = 5
    num_modes = 4

    model = build_model("unet", n_subaps=n_subaps, pupil=pupil, device="cpu")
    ckpt_path = tmp_path / "unet_ckpt.pt"
    save_checkpoint(ckpt_path, model=model, epoch=1, global_step=10)

    stats_path = tmp_path / "wds_stats.txt"
    stats_path.write_text("Mean: 10.0, Std: 2.0\n", encoding="utf-8")

    rng = np.random.default_rng(7)
    frames_u16 = rng.integers(5, 20, size=(n_samples, 8 * n_subaps, 8 * n_subaps), dtype=np.uint16)
    phases_rad = rng.normal(0.0, 0.5, size=(n_samples, 1, 320, 320)).astype(np.float32)
    shard_path = tmp_path / "unet_eval.tar"
    _write_phase_shard(shard_path, frames_u16, phases_rad)

    rmse_dir = tmp_path / "run_rmse"
    rmse_res = run_evaluation(
        eval_mode="rmse",
        model_type="unet",
        test_shards=shard_path,
        output_dir=rmse_dir,
        stats_path=stats_path,
        weights_path=ckpt_path,
        pupil=pupil,
        n_subaps=n_subaps,
        batch_size=2,
        num_workers=0,
        device="cpu",
        precision="fp32",
        pin_memory=False,
    )
    assert rmse_res["num_samples"] == n_samples
    assert np.load(rmse_dir / "mse.npy").shape == (n_samples,)

    # Pre-populate a valid KL cache and verify run_evaluation reloads and uses it.
    kl_modes, kl_vars = _make_orthonormal_kl_modes(pupil, num_modes)
    kl_cache_path = tmp_path / "kl_cache.pt"
    torch.save(
        {
            "kl_modes": kl_modes,
            "eigenvalues_um2": kl_vars,
            "metadata": {
                "r0": 0.118,
                "L0": 20.0,
                "wavelength_um": WAVELENGTH_UM,
                "grid_size": 320,
                "low_res_n": 64,
                "diameter_m": 7.92223,
                "num_modes": num_modes,
            },
        },
        kl_cache_path,
    )

    kl_dir = tmp_path / "run_kl"
    kl_res = run_evaluation(
        eval_mode="klvariance",
        model_type="unet",
        test_shards=shard_path,
        output_dir=kl_dir,
        stats_path=stats_path,
        weights_path=ckpt_path,
        pupil=pupil,
        n_subaps=n_subaps,
        batch_size=2,
        num_workers=0,
        device="cpu",
        precision="fp32",
        kl_cache=kl_cache_path,
        kl_num_modes=num_modes,
        save_gt=True,
        pin_memory=False,
    )
    assert kl_res["num_modes"] == num_modes
    assert kl_res["num_samples"] == n_samples
    assert np.load(kl_dir / "kl_unet.npy").shape == (num_modes, n_samples)
    assert np.load(kl_dir / "kl_gt.npy").shape == (num_modes, n_samples)

