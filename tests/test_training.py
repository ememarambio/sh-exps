"""Unit and miniature CPU integration tests for schedules, optimizers, checkpoints, training, and sweeps."""

from __future__ import annotations

from contextlib import nullcontext
import csv
import io
import math
from pathlib import Path
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from ultimate_project.data.loaders import build_val_loader
from ultimate_project.data.stats import DatasetStats
from ultimate_project.training.checkpoints import (
    find_latest_checkpoint,
    load_checkpoint,
    resolve_resume_path,
    save_checkpoint,
)
from ultimate_project.training.distributed import (
    cleanup_distributed,
    get_cuda_mem_gb,
    is_main_process,
    make_batched_pupil,
    resolve_device,
    seed_everything,
    setup_distributed,
    unwrap_model,
)
from ultimate_project.training.lr_search import (
    run_lr_range_test,
    run_short_trial,
    run_sobol_sweep,
    sobol_sample_adamw,
)
from ultimate_project.training.optimizers import (
    build_hybrid_optimizers,
    build_optimizers,
    get_lr,
    set_all_lrs,
    set_lr,
    split_muon_adamw_params,
    step_optimizers,
    zero_optimizers,
)
from ultimate_project.training.precision import autocast_context, make_scaler
from ultimate_project.training.schedules import (
    compute_update_counts,
    exp_lr,
    linear_cooldown_lr,
    linear_warmup_lr,
    load_lr_test_records,
    resolve_qr_lr_bounds,
    suggest_lr_window,
)
from ultimate_project.training.trainer import (
    LOG_FIG_EVERY,
    LOG_HIST_EVERY,
    LOG_SCALARS_EVERY,
    _build_dl_model,
    create_summary_writer,
    evaluate_validation,
    forward_dl_model,
    run_training,
)
from ultimate_project.visualization.training_plots import (
    log_model_histograms,
    log_validation_figure_from_batch,
    show_batch_training,
)


# ---------------------------------------------------------------------------
# Toy Modules & Synthetic Fixtures
# ---------------------------------------------------------------------------


class _ToyViT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=True)
        self.norm = nn.LayerNorm(8)
        self.conv = nn.Conv2d(1, 2, kernel_size=3, padding=1)
        self.frozen = nn.Linear(8, 4, bias=False)
        self.frozen.weight.requires_grad_(False)
        self.extra_token = nn.Parameter(torch.zeros(1, 8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x)) + self.extra_token


class _ToyUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.head = nn.Linear(4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(x).mean(dim=(-2, -1))
        return self.head(y)


class _ScalarDivergingUNet(nn.Module):
    """Minimal 1-parameter model matching (frame, pupil_batch) -> [B, 1, 320, 320] for fast divergence tests."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, frame: torch.Tensor, pupil_batch: torch.Tensor) -> torch.Tensor:
        val = frame.mean(dim=(-2, -1), keepdim=True) + 1.0  # [B, 1, 1, 1]
        return self.scale * val * pupil_batch.unsqueeze(1)


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _make_circular_pupil(size: int = 320, inner_r: float = 0.3, outer_r: float = 0.9) -> np.ndarray:
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)
    return ((rr >= inner_r) & (rr <= outer_r)).astype(np.float32)


def _write_synthetic_shard(
    tar_path: Path,
    num_samples: int = 4,
    n_subap: int = 8,
    smooth_target: bool = False,
    seed: int = 42,
) -> None:
    h = 8 * n_subap
    rng = np.random.default_rng(seed)
    coords = np.linspace(-1.0, 1.0, 320, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    pupil = _make_circular_pupil(320)

    with tarfile.open(tar_path, "w") as tf:
        for idx in range(num_samples):
            key = f"{idx:06d}"
            if smooth_target:
                c64 = np.linspace(-1.0, 1.0, h, dtype=np.float32)
                y64, x64 = np.meshgrid(c64, c64, indexing="ij")
                frame = np.clip(140.0 + 35.0 * x64 - 25.0 * y64, 10.0, 250.0).astype(np.uint16)
                phase = ((1.5 * xx - 1.0 * yy + 0.8) * pupil)[None, :, :].astype(np.float32)
            else:
                frame = rng.integers(80, 200, size=(h, h), dtype=np.uint16)
                phase = rng.normal(loc=0.0, scale=0.5, size=(1, 320, 320)).astype(np.float32)
            for suffix, arr in (("frame.npy", frame), ("phase.npy", phase)):
                payload = _npy_bytes(arr)
                info = tarfile.TarInfo(name=f"{key}.{suffix}")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))


def _make_mini_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    train_shard = tmp_path / "train.tar"
    val_shard = tmp_path / "val.tar"
    stats_path = tmp_path / "wds_stats.txt"
    pupil_path = tmp_path / "pupil.npy"

    _write_synthetic_shard(train_shard, num_samples=4, n_subap=8)
    _write_synthetic_shard(val_shard, num_samples=3, n_subap=8)
    stats_path.write_text("Mean: 140.0, Std: 35.0\n", encoding="utf-8")
    np.save(pupil_path, _make_circular_pupil(320))
    return train_shard, val_shard, stats_path, pupil_path


def _base_cfg(
    train_shard: Path,
    val_shard: Path,
    stats_path: Path,
    pupil_path: Path,
    outdir: Path,
    model_type: str,
) -> SimpleNamespace:
    return SimpleNamespace(
        model=model_type,
        n_subaps=8,
        shards=str(train_shard),
        val_shards=str(val_shard),
        path_to_wds_stats=str(stats_path),
        pupil_path=str(pupil_path),
        outdir=str(outdir),
        device="cpu",
        precision="fp32",
        batch_size=2,
        val_batch_size=2,
        steps_per_epoch=2,
        epochs=2,
        num_workers=0,
        shuffle=0,
        shardshuffle=False,
        grad_accum=1,
        clip_grad=1.0,
        lr=1e-3,
        beta1=0.9,
        adamw_beta2=0.999,
        adamw_eps=1e-8,
        weight_decay=1e-4,
        warmup_steps=1,
        warmup_init_lr=1e-5,
        cooldown_steps=1,
        val_batches=2,
        save_every=1,
        seed=123,
        resume=None,
        auto_resume=False,
        no_resume_opt=False,
        resume_strict=True,
        tb_logdir=None,
        savefigpath=None,
        no_tqdm=True,
        tqdm_mininterval=10.0,
        embed_dim=16,
        encoder_depth=1,
        decoder_depth=1,
        num_heads=2,
        num_registers=4,
        mlp_ratio=2.0,
        base_ch=4,
    )


# ---------------------------------------------------------------------------
# Core Primitives: Schedules, Optimizers, Checkpoints, Distributed, Precision
# ---------------------------------------------------------------------------


def test_compute_update_counts_no_double_grad_accum_division() -> None:
    assert compute_update_counts(100, 10, 4) == (25, 250)
    assert compute_update_counts(101, 3, 4) == (26, 78)
    with pytest.raises(ValueError):
        compute_update_counts(0, 10, 4)


def test_warmup_cooldown_and_exp_schedules() -> None:
    assert linear_warmup_lr(0, 5, 1e-6, 1e-3) == pytest.approx(1e-6)
    assert linear_warmup_lr(4, 5, 1e-6, 1e-3) == pytest.approx(1e-3)
    assert linear_warmup_lr(0, 0, 1e-6, 1e-3) == pytest.approx(1e-3)

    # Final cooldown step reaches 1e-12 (not 0.0)
    assert linear_cooldown_lr(250, 240, 10) == pytest.approx(1e-6)
    assert linear_cooldown_lr(250, 249, 10) == pytest.approx(1e-12)
    mid_lr = linear_cooldown_lr(100, 94, 11, lr_peak=1e-6, lr_end=1e-12)
    assert mid_lr == pytest.approx(0.5 * (1e-6 + 1e-12))

    assert exp_lr(0, 5, 1e-5, 1e-1) == pytest.approx(1e-5)
    assert exp_lr(4, 5, 1e-5, 1e-1) == pytest.approx(1e-1)


def test_lr_bounds_from_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "lr_range_test.csv"
    lines = ["step,lr,train_loss,smooth_train_loss,val_loss"]
    for i in range(12):
        lr = 1e-5 * (2**i)
        val = abs(i - 5) + 0.1
        lines.append(f"{i},{lr},{val},{val},{val}")
    csv_path.write_text("\n".join(lines) + "\n")

    records = load_lr_test_records(csv_path)
    assert len(records) == 12
    suggestion = suggest_lr_window(records)
    assert suggestion is not None
    assert suggestion["anchor_lr"] == pytest.approx(1e-5 * (2**5))

    low, high = resolve_qr_lr_bounds(outdir=tmp_path, lr_log_csv="lr_range_test.csv")
    assert low == pytest.approx(suggestion["anchor_lr"] / 4.0)
    assert high == pytest.approx(suggestion["anchor_lr"] * 2.0)

    explicit = resolve_qr_lr_bounds(SimpleNamespace(qr_lr_min=1e-4, qr_lr_max=1e-3))
    assert explicit == (1e-4, 1e-3)


def test_split_and_build_optimizers_vit_vs_unet(monkeypatch: pytest.MonkeyPatch) -> None:
    vit = _ToyViT()
    muon_params, adamw_params, muon_names, adamw_names = split_muon_adamw_params(vit)

    assert muon_names == ["proj.weight"]
    assert set(adamw_names) == {
        "proj.bias",
        "norm.weight",
        "norm.bias",
        "conv.weight",
        "conv.bias",
        "extra_token",
    }
    assert set(muon_names).isdisjoint(set(adamw_names))
    trainable_ids = {id(p) for p in vit.parameters() if p.requires_grad}
    assert {id(p) for p in muon_params} | {id(p) for p in adamw_params} == trainable_ids
    assert {id(p) for p in muon_params}.isdisjoint({id(p) for p in adamw_params})

    muon_opt, adamw_opt, m_names, a_names = build_optimizers(vit, "vit", lr=3e-4)
    assert muon_opt is not None
    assert isinstance(muon_opt, torch.optim.Muon)
    assert isinstance(adamw_opt, torch.optim.AdamW)
    assert m_names == ["proj.weight"]
    assert len(a_names) == len(adamw_names)

    # Step ViT optimizers on CPU
    x = torch.randn(3, 8)
    loss = vit(x).pow(2).mean()
    loss.backward()
    step_optimizers(
        vit, muon_opt, adamw_opt, scaler=make_scaler(torch.device("cpu"), "fp16"), clip_grad=1.0
    )
    assert get_lr(adamw_opt) == pytest.approx(3e-4)
    set_all_lrs(1e-4, muon_opt, adamw_opt)
    assert get_lr(muon_opt) == pytest.approx(1e-4)
    assert get_lr(adamw_opt) == pytest.approx(1e-4)
    set_lr(adamw_opt, 2e-4)
    assert get_lr(adamw_opt) == pytest.approx(2e-4)

    # UNet uses AdamW only and does not require torch.optim.Muon
    unet = _ToyUNet()
    monkeypatch.delattr(torch.optim, "Muon", raising=False)
    u_muon, u_adamw, u_m_names, u_a_names = build_optimizers(unet, "unet", lr=5e-4)
    assert u_muon is None
    assert u_m_names == []
    assert isinstance(u_adamw, torch.optim.AdamW)
    assert set(u_a_names) == {"conv1.weight", "conv1.bias", "head.weight", "head.bias"}

    # Namespace wrapper build_hybrid_optimizers also works for unet
    ns = SimpleNamespace(
        model="unet", lr=5e-4, beta1=0.9, adamw_beta2=0.999, adamw_eps=1e-8, weight_decay=1e-4
    )
    h_muon, h_adamw, _, _ = build_hybrid_optimizers(unet, ns)
    assert h_muon is None
    assert isinstance(h_adamw, torch.optim.AdamW)

    # Stepping when muon_optimizer is None (even with a mock enabled scaler) does not crash
    img = torch.randn(2, 1, 4, 4)
    u_loss = unet(img).pow(2).mean()
    u_loss.backward()

    class _FakeEnabledScaler:
        def __init__(self) -> None:
            self.unscaled = []
            self.stepped = []
            self.updated = False

        def is_enabled(self) -> bool:
            return True

        def unscale_(self, opt) -> None:
            self.unscaled.append(opt)

        def step(self, opt) -> None:
            self.stepped.append(opt)

        def update(self) -> None:
            self.updated = True

    fake_scaler = _FakeEnabledScaler()
    step_optimizers(unet, u_muon, u_adamw, scaler=fake_scaler, clip_grad=1.0)
    assert fake_scaler.unscaled == [u_adamw]
    assert fake_scaler.stepped == [u_adamw]
    assert fake_scaler.updated is True
    zero_optimizers(u_muon, u_adamw)

    # ViT raises clear RuntimeError when torch.optim.Muon is absent
    with pytest.raises(RuntimeError, match="torch.optim.Muon"):
        build_optimizers(vit, "vit", lr=3e-4)


def test_checkpoints_save_omit_flops_and_load_legacy(tmp_path: Path) -> None:
    model = _ToyUNet()
    _, adamw_opt, _, _ = build_optimizers(model, "unet", lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(adamw_opt, T_max=10)

    # Perform one step so optimizer has populated state
    loss = model(torch.randn(2, 1, 4, 4)).pow(2).mean()
    loss.backward()
    step_optimizers(model, None, adamw_opt)
    scheduler.step()

    ckpt_path = tmp_path / "epoch-0001.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        muon_optimizer=None,
        adamw_optimizer=adamw_opt,
        scheduler=scheduler,
        scaler=None,
        epoch=1,
        global_step=12,
    )

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "cumulativeflops" not in raw_ckpt
    assert raw_ckpt["global_step"] == 12
    assert raw_ckpt["epoch"] == 1

    # Verify find_latest_checkpoint and resolve_resume_path
    ckpt2 = tmp_path / "epoch-0002.pt"
    save_checkpoint(ckpt2, model=model, epoch=2, global_step=24)
    assert find_latest_checkpoint(tmp_path) == str(ckpt2)
    assert (
        resolve_resume_path(SimpleNamespace(resume=None, auto_resume=True, outdir=str(tmp_path)))
        == str(ckpt2)
    )

    # Synthetic legacy checkpoint with globalstep, cumulativeflops, and single optimizer key
    legacy_model = _ToyUNet()
    with torch.no_grad():
        for p in legacy_model.parameters():
            p.fill_(0.42)
    _, legacy_opt, _, _ = build_optimizers(legacy_model, "unet", lr=2e-3)
    legacy_loss = legacy_model(torch.randn(2, 1, 4, 4)).pow(2).mean()
    legacy_loss.backward()
    step_optimizers(legacy_model, None, legacy_opt)

    legacy_path = tmp_path / "legacy.pt"
    torch.save(
        {
            "model": legacy_model.state_dict(),
            "globalstep": 42,
            "epoch": 3,
            "cumulativeflops": 1.23e18,
            "optimizer": legacy_opt.state_dict(),
        },
        legacy_path,
    )

    target_model = _ToyUNet()
    _, target_opt, _, _ = build_optimizers(target_model, "unet", lr=1e-4)
    resumed = load_checkpoint(
        legacy_path,
        model=target_model,
        adamw_optimizer=target_opt,
        device="cpu",
    )
    assert resumed == {"start_epoch": 3, "global_step": 42}
    for p_loaded, p_expected in zip(target_model.parameters(), legacy_model.parameters()):
        assert torch.allclose(p_loaded, p_expected)
    assert len(target_opt.state) > 0

    # reset_global_step flag zeros epoch and step
    resumed_reset = load_checkpoint(legacy_path, model=target_model, reset_global_step=True)
    assert resumed_reset == {"start_epoch": 0, "global_step": 0}


def test_distributed_and_precision_cpu_helpers() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    auto_dev = resolve_device("auto")
    assert isinstance(auto_dev, torch.device)

    distributed, rank, local_rank, world_size, dev = setup_distributed("cpu")
    assert (distributed, rank, local_rank, world_size, dev) == (
        False,
        0,
        0,
        1,
        torch.device("cpu"),
    )
    assert is_main_process(rank) is True
    cleanup_distributed(distributed)

    seed_everything(123, rank=0)
    assert get_cuda_mem_gb(torch.device("cpu")) is None
    assert get_cuda_mem_gb(torch.device("mps")) is None

    pupil = torch.ones((4, 4))
    batched = make_batched_pupil(pupil, batch_size=3)
    assert batched.shape == (3, 4, 4)

    m = _ToyUNet()
    assert unwrap_model(m) is m

    assert isinstance(autocast_context(torch.device("cpu"), "bf16"), nullcontext)
    assert isinstance(autocast_context(torch.device("cpu"), "fp32"), nullcontext)
    scaler = make_scaler(torch.device("cpu"), "fp16")
    assert scaler.is_enabled() is False


# ---------------------------------------------------------------------------
# End-to-End Miniature Training, Convergence, Visualization, & Sweeps
# ---------------------------------------------------------------------------


def test_trainer_constants_and_lazy_tensorboard_writer() -> None:
    assert LOG_SCALARS_EVERY == 100
    assert LOG_FIG_EVERY == 500
    assert LOG_HIST_EVERY == 10_000
    assert create_summary_writer(None) is None

    with pytest.raises(ValueError, match="Unsupported model_type"):
        forward_dl_model(torch.nn.Identity(), "shvit", torch.zeros(1), torch.zeros(1))


@pytest.mark.parametrize("model_type", ["unet", "vit"])
def test_run_training_and_resume_cpu(tmp_path: Path, model_type: str) -> None:
    train_shard, val_shard, stats_path, pupil_path = _make_mini_fixture(tmp_path)
    outdir = tmp_path / f"ckpt_{model_type}"
    fig_dir = tmp_path / f"figs_{model_type}"

    cfg = _base_cfg(train_shard, val_shard, stats_path, pupil_path, outdir, model_type)
    cfg.epochs = 1
    cfg.savefigpath = str(fig_dir)

    summary_1 = run_training(cfg)
    assert summary_1["epochs_completed"] == 1
    assert summary_1["global_step"] == 2
    assert math.isfinite(summary_1["last_train_loss"])
    assert math.isfinite(summary_1["last_val_loss"])

    ckpt_0 = outdir / "epoch-0000.pt"
    assert ckpt_0.exists()
    assert find_latest_checkpoint(outdir) == str(ckpt_0)
    assert list(fig_dir.glob("*.png"))

    raw_ckpt_0 = torch.load(ckpt_0, map_location="cpu", weights_only=False)
    assert raw_ckpt_0["epoch"] == 1
    assert raw_ckpt_0["global_step"] == 2
    weights_after_ep1 = {k: v.clone() for k, v in raw_ckpt_0["model"].items()}

    # Resume from epoch-0000.pt through epoch 2
    cfg.epochs = 2
    cfg.auto_resume = True
    summary_2 = run_training(cfg)
    assert summary_2["epochs_completed"] == 1
    assert summary_2["global_step"] == 4
    assert math.isfinite(summary_2["last_train_loss"])
    assert math.isfinite(summary_2["last_val_loss"])

    ckpt_1 = outdir / "epoch-0001.pt"
    assert ckpt_1.exists()
    raw_ckpt_1 = torch.load(ckpt_1, map_location="cpu", weights_only=False)
    assert raw_ckpt_1["epoch"] == 2
    assert raw_ckpt_1["global_step"] == 4

    # Verify model weights actually updated during resumed epoch
    changed = any(
        not torch.equal(weights_after_ep1[k], raw_ckpt_1["model"][k])
        for k, v in weights_after_ep1.items()
        if v.is_floating_point()
    )
    assert changed


@pytest.mark.parametrize("model_type", ["unet", "vit"])
def test_single_batch_overfit_reduces_loss(tmp_path: Path, model_type: str) -> None:
    """Both U-Net (AdamW) and ViT (Muon+AdamW) materially decrease pupil-masked MSE on a single batch."""
    seed_everything(123, rank=0)
    shard_path = tmp_path / "single_batch.tar"
    stats_path = tmp_path / "wds_stats.txt"
    pupil_path = tmp_path / "pupil.npy"
    outdir = tmp_path / f"overfit_{model_type}"

    _write_synthetic_shard(shard_path, num_samples=2, n_subap=8, smooth_target=True, seed=123)
    stats_path.write_text("Mean: 140.0, Std: 35.0\n", encoding="utf-8")
    pupil_np = _make_circular_pupil(320)
    np.save(pupil_path, pupil_np)

    cfg = _base_cfg(shard_path, shard_path, stats_path, pupil_path, outdir, model_type)
    cfg.epochs = 1
    cfg.steps_per_epoch = 12 if model_type == "unet" else 36
    cfg.warmup_steps = 0
    cfg.cooldown_steps = 0
    cfg.lr = 5e-3 if model_type == "unet" else 3e-2
    cfg.weight_decay = 0.0

    seed_everything(cfg.seed, rank=0)
    pupil_t = torch.from_numpy(pupil_np)
    stats = DatasetStats.from_file(stats_path)
    val_loader = build_val_loader(shard_path, stats=stats, batch_size=2, num_workers=0)
    init_model = _build_dl_model(cfg, model_type, n_subaps=8, pupil=pupil_t, device=torch.device("cpu"))
    init_val = evaluate_validation(
        init_model, model_type, pupil_t, val_loader, device="cpu", precision="fp32"
    )
    assert init_val is not None
    initial_loss = float(init_val["val_loss"])

    summary = run_training(cfg)
    final_loss = float(summary["last_val_loss"])
    assert final_loss < 0.5 * initial_loss


def test_visualization_noop_writers_and_show_batch(tmp_path: Path) -> None:
    from ultimate_project.models import build_model

    pupil = torch.from_numpy(_make_circular_pupil(320))
    model = build_model("unet", n_subaps=8, base_ch=4)
    inputs = torch.randn(2, 1, 64, 64)
    labels = torch.randn(2, 1, 320, 320)

    # No-op when writer is None
    log_model_histograms(None, model, global_step=1)
    log_validation_figure_from_batch(
        None, model, pupil, (inputs, labels), device="cpu", global_step=1, model_type="unet"
    )

    fig_dir = tmp_path / "plots"
    fig, rmse = show_batch_training(
        model,
        inputs,
        labels,
        pupil,
        device="cpu",
        model_type="unet",
        precision="fp32",
        n_subaps=8,
        savefigpath=fig_dir,
        global_step=7,
    )
    assert math.isfinite(rmse)
    assert len(fig.axes) == 5
    assert (fig_dir / "8x8_unet_7.png").exists()

    # evaluate_validation with None loader returns None
    assert evaluate_validation(model, "unet", pupil, None, device="cpu") is None

    # Mock writer verifies log_validation_figure_from_batch and log_model_histograms
    class _FakeWriter:
        def __init__(self) -> None:
            self.figures: list[tuple[str, int]] = []
            self.scalars: list[tuple[str, float, int]] = []
            self.histograms: list[tuple[str, int]] = []

        def add_figure(self, tag: str, fig, global_step: int, close: bool = True) -> None:
            del fig, close
            self.figures.append((tag, global_step))

        def add_scalar(self, tag: str, value: float, global_step: int) -> None:
            self.scalars.append((tag, float(value), global_step))

        def add_histogram(self, tag: str, tensor, global_step: int) -> None:
            del tensor
            self.histograms.append((tag, global_step))

    fake_writer = _FakeWriter()
    loss = model(inputs, pupil.unsqueeze(0).expand(2, -1, -1)).pow(2).mean()
    loss.backward()
    log_model_histograms(fake_writer, model, global_step=5)
    log_validation_figure_from_batch(
        fake_writer, model, pupil, (inputs, labels), device="cpu", global_step=5, model_type="unet"
    )
    assert any(tag.startswith("params/") for tag, _ in fake_writer.histograms)
    assert any(tag.startswith("grads/") for tag, _ in fake_writer.histograms)
    assert fake_writer.figures == [("val/dense_example", 5)]
    assert len(fake_writer.scalars) == 1 and fake_writer.scalars[0][0] == "val/dense_rmse_subset"


def test_run_training_grad_accum_and_cooldown_cpu(tmp_path: Path) -> None:
    train_shard, val_shard, stats_path, pupil_path = _make_mini_fixture(tmp_path)
    outdir = tmp_path / "ckpt_accum"
    cfg = _base_cfg(train_shard, val_shard, stats_path, pupil_path, outdir, "unet")
    cfg.steps_per_epoch = 3
    cfg.grad_accum = 2
    cfg.epochs = 1
    cfg.warmup_steps = 0
    cfg.cooldown_steps = 1

    summary = run_training(cfg)
    assert summary["global_step"] == 2
    ckpt = torch.load(outdir / "epoch-0000.pt", map_location="cpu", weights_only=False)
    assert ckpt["global_step"] == 2
    assert ckpt["optimizer_adamw"]["param_groups"][0]["lr"] == pytest.approx(1e-12)


@pytest.mark.parametrize("model_type", ["unet", "vit"])
def test_run_lr_range_test_cpu(tmp_path: Path, model_type: str) -> None:
    train_shard, val_shard, stats_path, pupil_path = _make_mini_fixture(tmp_path)
    outdir = tmp_path / f"lr_{model_type}"

    cfg = _base_cfg(train_shard, val_shard, stats_path, pupil_path, outdir, model_type)
    cfg.lr_min = 1e-5
    cfg.lr_max = 1e-2
    cfg.lr_test_steps = 4
    cfg.lr_beta = 0.9
    cfg.val_every = 2
    cfg.diverge_factor = 100.0
    cfg.lr_log_csv = "lr_range_test.csv"

    records = run_lr_range_test(cfg)
    assert len(records) == 4

    csv_path = outdir / "lr_range_test.csv"
    assert csv_path.exists()
    with open(csv_path, "r", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 4
    assert list(rows[0].keys()) == ["step", "lr", "train_loss", "smooth_train_loss", "val_loss"]
    for row in rows:
        assert math.isfinite(float(row["lr"]))
        assert math.isfinite(float(row["train_loss"]))
        assert math.isfinite(float(row["smooth_train_loss"]))
    assert math.isfinite(float(rows[0]["val_loss"]))
    assert math.isfinite(float(rows[-1]["val_loss"]))


def test_lr_range_and_short_trial_divergence_early_stopping(tmp_path: Path) -> None:
    """Verify early stopping when smoothed loss diverges in both lr-range and Sobol short trials."""
    train_shard, val_shard, stats_path, pupil_path = _make_mini_fixture(tmp_path)
    pupil_t = torch.from_numpy(np.load(pupil_path))

    # 1. run_lr_range_test stops early right after step > 30 when LR explodes
    outdir_lr = tmp_path / "lr_diverge"
    cfg_lr = _base_cfg(train_shard, None, stats_path, pupil_path, outdir_lr, "unet")
    cfg_lr.val_shards = None
    cfg_lr.lr_min = 1e-4
    cfg_lr.lr_max = 1e8
    cfg_lr.lr_test_steps = 60
    cfg_lr.lr_beta = 0.5
    cfg_lr.diverge_factor = 2.0
    cfg_lr.clip_grad = 0.0

    lr_records = run_lr_range_test(
        cfg_lr,
        model=_ScalarDivergingUNet(),
        pupil=pupil_t,
        device="cpu",
    )
    assert 31 < len(lr_records) < 60

    # 2. run_short_trial stops early after step > 100 and records penalty valloss == 1e5
    outdir_trial = tmp_path / "trial_diverge"
    cfg_trial = _base_cfg(train_shard, val_shard, stats_path, pupil_path, outdir_trial, "unet")
    cfg_trial.sweep_steps = 150
    cfg_trial.qr_warmup_steps = 50
    cfg_trial.qr_warmup_init_lr = 1e-4
    cfg_trial.diverge_factor = 2.0
    cfg_trial.clip_grad = 0.0

    trial_result = run_short_trial(
        cfg_trial,
        lr=1e6,
        beta1=0.9,
        weight_decay=0.0,
        device="cpu",
        model_ctor=lambda: (_ScalarDivergingUNet(), pupil_t),
    )
    assert trial_result["valloss"] == pytest.approx(1e5)
    assert trial_result["records"][-1]["step"] < 149
    assert trial_result["records"][-1]["valloss"] == pytest.approx(1e5)


def test_run_sobol_sweep_cpu_and_reproducibility(tmp_path: Path) -> None:
    train_shard, val_shard, stats_path, pupil_path = _make_mini_fixture(tmp_path)

    draws_a = sobol_sample_adamw(
        draws=2,
        lr_low=1e-4,
        lr_high=1e-2,
        beta1_low=0.85,
        beta1_high=0.95,
        weight_decay_low=1e-5,
        weight_decay_high=1e-2,
        seed=77,
    )
    draws_b = sobol_sample_adamw(
        draws=2,
        lr_low=1e-4,
        lr_high=1e-2,
        beta1_low=0.85,
        beta1_high=0.95,
        weight_decay_low=1e-5,
        weight_decay_high=1e-2,
        seed=77,
    )
    assert draws_a == draws_b

    for run_idx, model_type in enumerate(("unet", "vit")):
        outdir = tmp_path / f"sweep_{model_type}_{run_idx}"
        cfg = _base_cfg(train_shard, val_shard, stats_path, pupil_path, outdir, model_type)
        cfg.qr_draws = 2
        cfg.sweep_steps = 3
        cfg.qr_lr_min = 1e-4
        cfg.qr_lr_max = 1e-2
        cfg.qr_beta1_min = 0.85
        cfg.qr_beta1_max = 0.95
        cfg.qr_weight_decay_min = 1e-5
        cfg.qr_weight_decay_max = 1e-2
        cfg.qr_warmup_steps = 1
        cfg.qr_warmup_init_lr = 1e-5
        cfg.qr_log_csv = "sobol_summary.csv"
        cfg.qr_trace_dir = "traces"
        cfg.trial_seed = 99
        cfg.seed = 77

        results = run_sobol_sweep(cfg)
        assert len(results) == 2

        summary_csv = outdir / "sobol_summary.csv"
        assert summary_csv.exists()
        with open(summary_csv, "r", newline="") as handle:
            summary_rows = list(csv.DictReader(handle))

        assert len(summary_rows) == 2
        assert list(summary_rows[0].keys()) == [
            "trial",
            "lr",
            "beta1",
            "weight_decay",
            "trainlossema",
            "valloss",
        ]
        # Summary CSV ranks validation loss ascending
        assert float(summary_rows[0]["valloss"]) <= float(summary_rows[1]["valloss"])

        # Reproducible Sobol hyperparameters match sobol_sample_adamw
        by_trial = {int(r["trial"]): r for r in summary_rows}
        for expected in draws_a:
            t_idx = int(expected["trial"])
            assert float(by_trial[t_idx]["lr"]) == pytest.approx(float(expected["lr"]))
            assert float(by_trial[t_idx]["beta1"]) == pytest.approx(float(expected["beta1"]))
            assert float(by_trial[t_idx]["weight_decay"]) == pytest.approx(
                float(expected["weight_decay"])
            )

            trace_csv = outdir / "traces" / f"trial-{t_idx:03d}.csv"
            assert trace_csv.exists()
            with open(trace_csv, "r", newline="") as handle:
                trace_rows = list(csv.DictReader(handle))
            assert len(trace_rows) == 1
            assert math.isfinite(float(trace_rows[0]["valloss"]))
