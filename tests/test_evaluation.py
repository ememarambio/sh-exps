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
from ultimate_project.data.loaders import build_test_loader
from ultimate_project.data.stats import WAVELENGTH_UM, DatasetStats
from ultimate_project.evaluation import (
    EVAL_MODES,
    calculate_marechal_strehl,
    calculate_piston_removed_mse,
    evaluate_klvariance,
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


def _make_orthonormal_kl_modes(
    pupil: torch.Tensor, num_modes: int
) -> tuple[torch.Tensor, torch.Tensor]:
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


def _write_phase_shard(
    tar_path: Path,
    frames_u16: np.ndarray,
    phases_rad: np.ndarray,
) -> None:
    """Write a synthetic WebDataset .tar shard from arrays of shape [N, H, W] and [N, 1, Hp, Wp]."""
    with tarfile.open(tar_path, "w") as tf:
        for idx in range(frames_u16.shape[0]):
            key = f"{idx:06d}"
            for suffix, arr in (
                ("frame.npy", frames_u16[idx]),
                ("phase.npy", phases_rad[idx]),
            ):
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


class _DummyPbar:
    def __init__(self) -> None:
        self.updates = 0
        self.postfixes: list[dict] = []

    def set_postfix(self, **kwargs) -> None:
        self.postfixes.append(kwargs)

    def update(self, n: int = 1) -> None:
        self.updates += n


def test_evaluation_exports_and_no_cuda_hardcoding() -> None:
    assert EVAL_MODES == ("rmse", "klvariance")
    assert not hasattr(eval_pkg, "evaluate_noisetest")
    assert not hasattr(runners_mod, "evaluate_noisetest")
    for name in (
        "predict_opd",
        "evaluate_rmse",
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


def test_predict_opd_neural_models_and_rejected_linear_types() -> None:
    pupil = _make_ring_pupil(16)
    pattern = torch.ones((16, 16), dtype=torch.float32)
    frames = torch.full((3, 1, 16, 16), 2.0, dtype=torch.float32)

    for mtype, model in [
        ("vit", _DummyViTModel(pattern)),
        ("unet", _DummyUNetModel(pattern)),
    ]:
        out = predict_opd(model, mtype, frames, pupil)
        assert out.shape == (3, 1, 16, 16)

    for bad_mtype in ("map_twcog", "map_crlb", "shvit", "unknown"):
        with pytest.raises(ValueError, match="Unsupported model_type"):
            predict_opd(_DummyViTModel(pattern), bad_mtype, frames, pupil)


def test_evaluate_rmse_retains_all_17_samples_with_batch_size_4(tmp_path: Path) -> None:
    """17 samples with batch_size=4 yields 5 batches (4, 4, 4, 4, 1) and saves shape (17,)."""
    n_samples = 17
    grid = 16
    pupil = _make_ring_pupil(grid)
    active = pupil > 0

    coords = torch.linspace(-1.0, 1.0, grid)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    pattern = torch.where(active, xx, torch.zeros_like(xx))
    pattern_var = float(torch.var(pattern[active], unbiased=False).item())

    frames_u16 = np.stack(
        [np.full((8, 8), 100 + idx, dtype=np.uint16) for idx in range(n_samples)], axis=0
    )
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


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []),
)
def test_evaluate_klvariance_recovers_exact_modal_amplitudes_and_removes_piston(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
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

    gt_opd = -torch.tensordot(true_coeffs.T, kl_modes, dims=([1], [0])).unsqueeze(1)  # [N, 1, H, W]
    for idx in range(n_samples):
        gt_opd[idx, 0, active] += pistons[idx]
        gt_opd[idx, 0, ~active] = 1234.5 * (idx + 1)

    rad_per_um = (2.0 * math.pi) / WAVELENGTH_UM
    phases_rad = (gt_opd * rad_per_um).numpy().astype(np.float32)
    frames_u16 = np.zeros((n_samples, 8, 8), dtype=np.uint16)

    shard_path = tmp_path / f"kl_11_{device}.tar"
    _write_phase_shard(shard_path, frames_u16, phases_rad)

    stats = DatasetStats(mean=0.0, std=1.0, wavelength_um=WAVELENGTH_UM)
    loader = build_test_loader(
        shard_path, stats=stats, batch_size=4, num_workers=0, partial=True, pin_memory=False
    )

    zero_model = _DummyViTModel(torch.zeros((grid, grid), dtype=torch.float32))
    out_dir = tmp_path / f"kl_out_{device}"

    res = evaluate_klvariance(
        model=zero_model,
        model_type="vit",
        pupil=pupil,
        loader=loader,
        kl_modes_2d=kl_modes,
        output_dir=out_dir,
        device=device,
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

    if device == "cpu":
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


def test_run_evaluation_unet_checkpoint_rmse_klvariance_and_rejections(tmp_path: Path) -> None:
    """End-to-end run_evaluation for unet loads checkpoint, stats_path, and kl_cache and rejects removed modes."""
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

    with pytest.raises(ValueError, match="Unsupported eval_mode"):
        run_evaluation(
            eval_mode="noisetest",
            model_type="unet",
            test_shards=shard_path,
            output_dir=tmp_path / "bad_mode",
            stats_path=stats_path,
            weights_path=ckpt_path,
        )

    with pytest.raises(ValueError, match="Unsupported model_type"):
        run_evaluation(
            eval_mode="rmse",
            model_type="map_twcog",
            test_shards=shard_path,
            output_dir=tmp_path / "bad_model",
            stats_path=stats_path,
            weights_path=ckpt_path,
        )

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

    from ultimate_project.optics.kl_modes import R0_REFERENCE_WAVELENGTH_UM, _pupil_sha256
    from ultimate_project.optics.pupil import _validate_pupil_tensor

    kl_modes, kl_vars = _make_orthonormal_kl_modes(pupil, num_modes)
    pupil_sha = _pupil_sha256(_validate_pupil_tensor(pupil.detach().to(device="cpu", dtype=torch.float32)))
    kl_cache_path = tmp_path / "kl_cache.pt"
    torch.save(
        {
            "kl_modes": kl_modes,
            "eigenvalues_um2": kl_vars,
            "metadata": {
                "r0": 0.118,
                "L0": 20.0,
                "r0_wavelength_um": R0_REFERENCE_WAVELENGTH_UM,
                "wavelength_um": WAVELENGTH_UM,
                "grid_size": 320,
                "low_res_n": 64,
                "diameter_m": 7.92223,
                "num_modes": num_modes,
                "pupil_sha256": pupil_sha,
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
