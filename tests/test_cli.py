"""CLI parsing, end-to-end miniature CPU execution, and legacy cleanup tests."""

from __future__ import annotations

import csv
import io
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pytest
import torch

import ultimate_project
from ultimate_project.cli import build_parser, main, parse_args
from ultimate_project.data.stats import WAVELENGTH_UM
from ultimate_project.optics.pupil import SUBARU_DIAMETER_M

from conftest import subprocess_env_with_src


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _make_ring_pupil(size: int = 320, inner_r: float = 0.25, outer_r: float = 0.85) -> torch.Tensor:
    coords = torch.linspace(-1.0, 1.0, size)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    rr = torch.sqrt(xx * xx + yy * yy)
    return ((rr >= inner_r) & (rr <= outer_r)).to(torch.float32)


def _make_orthonormal_kl_modes(pupil: torch.Tensor, num_modes: int) -> tuple[torch.Tensor, torch.Tensor]:
    h, w = pupil.shape
    active = pupil > 0
    n_active = int(active.sum().item())
    torch.manual_seed(42)
    raw = torch.randn(n_active, num_modes + 1, dtype=torch.float32)
    raw = raw - raw.mean(dim=0, keepdim=True)
    piston = torch.full((n_active, 1), 1.0 / math.sqrt(n_active), dtype=torch.float32)
    q_aug, _ = torch.linalg.qr(torch.cat([piston, raw], dim=1), mode="reduced")
    q = q_aug[:, 1 : num_modes + 1]

    modes = torch.zeros((num_modes, h, w), dtype=torch.float32)
    modes[:, active] = q.T
    variances = torch.linspace(1.0, 0.2, num_modes, dtype=torch.float32)
    return modes, variances


def _save_kl_cache(cache_path: Path, pupil: torch.Tensor, num_modes: int = 4) -> None:
    from ultimate_project.optics.kl_modes import R0_REFERENCE_WAVELENGTH_UM, _pupil_sha256
    from ultimate_project.optics.pupil import _validate_pupil_tensor

    kl_modes, kl_vars = _make_orthonormal_kl_modes(pupil, num_modes)
    pupil_sha = _pupil_sha256(_validate_pupil_tensor(pupil.detach().to(device="cpu", dtype=torch.float32)))
    torch.save(
        {
            "kl_modes": kl_modes,
            "eigenvalues_um2": kl_vars,
            "metadata": {
                "r0": 0.118,
                "L0": 20.0,
                "r0_wavelength_um": R0_REFERENCE_WAVELENGTH_UM,
                "wavelength_um": WAVELENGTH_UM,
                "grid_size": int(pupil.shape[0]),
                "low_res_n": 64,
                "diameter_m": SUBARU_DIAMETER_M,
                "num_modes": num_modes,
                "pupil_sha256": pupil_sha,
            },
        },
        cache_path,
    )


def _make_gaussian_spots(
    batch_size: int,
    n_subaps: int = 8,
    subap_size: int = 8,
    flux: float = 1500.0,
) -> torch.Tensor:
    n_sa = n_subaps * n_subaps
    coords = torch.arange(subap_size, dtype=torch.float32)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    center = (subap_size - 1) / 2.0

    torch.manual_seed(7)
    shifts = 0.2 * torch.randn(batch_size, n_sa, 2)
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
    spot = spot / spot.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12) * flux
    return (
        spot.view(batch_size, n_subaps, n_subaps, subap_size, subap_size)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch_size, n_subaps * subap_size, n_subaps * subap_size)
    )


def _write_synthetic_shard(
    tar_path: Path,
    num_samples: int = 4,
    n_subap: int = 8,
) -> None:
    sig = _make_gaussian_spots(num_samples, n_subaps=n_subap, subap_size=8, flux=1500.0)
    torch.manual_seed(99)
    noisy = (sig + 10.0 + 1.5 * torch.randn_like(sig)).clamp_min(0.0)
    phases = 0.3 * torch.randn((num_samples, 1, 320, 320), dtype=torch.float32)

    noisy_u16 = noisy.round().numpy().astype(np.uint16)
    phases_f32 = phases.numpy().astype(np.float32)

    with tarfile.open(tar_path, "w") as tf:
        for idx in range(num_samples):
            key = f"{idx:06d}"
            for suffix, arr in (
                ("frame.npy", noisy_u16[idx]),
                ("phase.npy", phases_f32[idx]),
            ):
                payload = _npy_bytes(arr)
                info = tarfile.TarInfo(name=f"{key}.{suffix}")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))


def _make_cli_fixture(tmp_path: Path) -> dict[str, Path]:
    train_shard = tmp_path / "train.tar"
    val_shard = tmp_path / "val.tar"
    test_shard = tmp_path / "test.tar"
    stats_path = tmp_path / "wds_stats.txt"
    pupil_path = tmp_path / "pupil.npy"
    kl_cache_path = tmp_path / "kl_cache.pt"

    _write_synthetic_shard(train_shard, num_samples=4, n_subap=8)
    _write_synthetic_shard(val_shard, num_samples=3, n_subap=8)
    _write_synthetic_shard(test_shard, num_samples=5, n_subap=8)
    stats_path.write_text("Mean: 25.0, Std: 40.0\n", encoding="utf-8")

    pupil = _make_ring_pupil(320)
    np.save(pupil_path, pupil.numpy())
    _save_kl_cache(kl_cache_path, pupil, num_modes=4)

    return {
        "train": train_shard,
        "val": val_shard,
        "test": test_shard,
        "stats": stats_path,
        "pupil": pupil_path,
        "kl_cache": kl_cache_path,
    }


def test_parse_args_validation_and_scoping() -> None:
    parser = build_parser()
    assert parser is not None

    # Reject deleted / unknown models and deleted eval modes.
    for cmd_args in (
        ["train", "--model", "shvit", "--shards", "a.tar", "--stats-path", "s.txt", "--n-subaps", "8"],
        ["train", "--model", "map_twcog", "--shards", "a.tar", "--stats-path", "s.txt", "--n-subaps", "8"],
        ["train", "--model", "map_crlb", "--shards", "a.tar", "--stats-path", "s.txt", "--n-subaps", "8"],
        ["eval", "--eval-mode", "rmse", "--model", "shvit", "--test-shards", "a.tar", "--stats-path", "s.txt", "--weights-path", "w.pt", "--n-subaps", "8"],
        ["eval", "--eval-mode", "rmse", "--model", "map_twcog", "--test-shards", "a.tar", "--stats-path", "s.txt", "--weights-path", "w.pt", "--n-subaps", "8"],
        ["eval", "--eval-mode", "rmse", "--model", "map_crlb", "--test-shards", "a.tar", "--stats-path", "s.txt", "--weights-path", "w.pt", "--n-subaps", "8"],
        ["eval", "--eval-mode", "noisetest", "--model", "unet", "--test-shards", "a.tar", "--stats-path", "s.txt", "--weights-path", "w.pt", "--n-subaps", "8"],
        ["lr-range", "--model", "shvit", "--shards", "a.tar", "--stats-path", "s.txt", "--n-subaps", "8"],
        ["lr-range", "--model", "map_twcog", "--shards", "a.tar", "--stats-path", "s.txt", "--n-subaps", "8"],
        [
            "sobol-sweep",
            "--model",
            "map_crlb",
            "--shards",
            "a.tar",
            "--val-shards",
            "v.tar",
            "--stats-path",
            "s.txt",
            "--n-subaps",
            "8",
        ],
    ):
        with pytest.raises(SystemExit):
            parse_args(cmd_args)

    # Reject subcommand-inappropriate and removed MAP flags.
    base_eval = [
        "eval",
        "--eval-mode",
        "rmse",
        "--model",
        "unet",
        "--test-shards",
        "a.tar",
        "--stats-path",
        "s.txt",
        "--weights-path",
        "w.pt",
        "--n-subaps",
        "8",
    ]
    inappropriate = [
        ["train", "--model", "unet", "--shards", "a.tar", "--stats-path", "s.txt", "--n-subaps", "8", "--eval-mode", "rmse"],
        base_eval + ["--epochs", "5"],
        ["lr-range", "--model", "unet", "--shards", "a.tar", "--stats-path", "s.txt", "--n-subaps", "8", "--qr-draws", "4"],
        [
            "sobol-sweep",
            "--model",
            "unet",
            "--shards",
            "a.tar",
            "--val-shards",
            "v.tar",
            "--stats-path",
            "s.txt",
            "--n-subaps",
            "8",
            "--lr-test-steps",
            "10",
        ],
    ]
    for removed_map_flag in (
        ["--calib-shards", "c.tar"],
        ["--calib-batch-size", "16"],
        ["--map-cache", "m.pt"],
        ["--signal-map-cache", "sm.pt"],
        ["--map-num-modes", "100"],
        ["--max-calib-samples", "1000"],
        ["--sigma-ron", "1.6"],
        ["--threshold-sigma", "3.0"],
        ["--threshold-fraction", "0.05"],
    ):
        inappropriate.append(base_eval + removed_map_flag)

    for cmd_args in inappropriate:
        with pytest.raises(SystemExit):
            parse_args(cmd_args)

    # eval requires BOTH --stats-path and --weights-path for vit and unet.
    for dl_model in ("vit", "unet"):
        with pytest.raises(SystemExit):
            parse_args(
                ["eval", "--eval-mode", "rmse", "--model", dl_model, "--test-shards", "a.tar", "--weights-path", "w.pt", "--n-subaps", "8"]
            )
        with pytest.raises(SystemExit):
            parse_args(
                ["eval", "--eval-mode", "rmse", "--model", dl_model, "--test-shards", "a.tar", "--stats-path", "s.txt", "--n-subaps", "8"]
            )

    ns_dl = parse_args(
        [
            "eval",
            "--eval-mode",
            "rmse",
            "--model",
            "vit",
            "--shards",
            "a.tar",
            "--path-to-wds-stats",
            "s.txt",
            "--nsubaps",
            "8",
            "--test-output-dir",
            "out",
            "--testing-weights-path",
            "w.pt",
        ]
    )
    assert ns_dl.test_shards == "a.tar"
    assert ns_dl.stats_path == "s.txt"
    assert ns_dl.n_subaps == 8
    assert ns_dl.output_dir == "out"
    assert ns_dl.weights_path == "w.pt"


def test_parse_args_psfr_validation_and_scoping(tmp_path: Path) -> None:
    existing_ckpt = tmp_path / "existing.pt"
    existing_ckpt.write_bytes(b"placeholder")
    new_ckpt = tmp_path / "new.pt"
    manifest = tmp_path / "manifest.csv"

    ns_idx = parse_args(["psfr", "index", str(tmp_path / "obs_root"), "--output-dir", str(tmp_path / "idx_out")])
    assert ns_idx.command == "psfr"
    assert ns_idx.psfr_command == "index"
    assert ns_idx.seed == 20261206
    assert ns_idx.num_workers == 1

    ns_idx_w8 = parse_args(["psfr", "index", str(tmp_path / "obs_root"), "--num-workers", "8"])
    assert ns_idx_w8.num_workers == 8
    for bad_idx_w in ("0", "-2"):
        with pytest.raises(SystemExit):
            parse_args(["psfr", "index", str(tmp_path / "obs_root"), "--num-workers", bad_idx_w])

    ns_pre = parse_args(
        [
            "psfr",
            "pretrain",
            str(manifest),
            "--checkpoint",
            str(new_ckpt),
            "--subaperture-pitch-m",
            "0.24757",
        ]
    )
    assert ns_pre.command == "psfr"
    assert ns_pre.psfr_command == "pretrain"
    assert ns_pre.device == "auto"
    assert ns_pre.encoder_attention == "interleaved"
    assert ns_pre.command_delay_steps == 1
    assert ns_pre.val_manifest is None
    assert ns_pre.lr == pytest.approx(2e-4)
    assert ns_pre.beta1 == pytest.approx(0.9)
    assert ns_pre.muon_momentum == pytest.approx(0.95)
    assert ns_pre.save_every_steps == 250
    assert ns_pre.max_steps is None
    assert ns_pre.num_workers is None
    assert ns_pre.val_windows_per_obs is None
    assert ns_pre.weight_decay == pytest.approx(0.05)
    assert ns_pre.clip_grad == pytest.approx(1.0)
    assert ns_pre.grad_accum is None
    assert ns_pre.frame_chunk is None
    assert ns_pre.schedule == "wsd"
    assert ns_pre.warmup_fraction == pytest.approx(0.05)
    assert ns_pre.cooldown_fraction == pytest.approx(0.20)
    assert ns_pre.min_lr_ratio == pytest.approx(0.1)
    assert ns_pre.tb_logdir is None

    ns_pre_fc = parse_args(
        [
            "psfr",
            "pretrain",
            str(manifest),
            "--checkpoint",
            str(new_ckpt),
            "--subaperture-pitch-m",
            "0.24757",
            "--frame-chunk",
            "50",
            "--beta1",
            "0.88",
            "--muon-momentum",
            "0.93",
            "--save-every-steps",
            "100",
            "--max-steps",
            "500",
            "--num-workers",
            "2",
            "--val-windows-per-obs",
            "2",
            "--tb-logdir",
            str(tmp_path / "tb_pre"),
        ]
    )
    assert ns_pre_fc.frame_chunk == 50
    assert ns_pre_fc.beta1 == pytest.approx(0.88)
    assert ns_pre_fc.muon_momentum == pytest.approx(0.93)
    assert ns_pre_fc.save_every_steps == 100
    assert ns_pre_fc.max_steps == 500
    assert ns_pre_fc.num_workers == 2
    assert ns_pre_fc.val_windows_per_obs == 2
    assert ns_pre_fc.tb_logdir == tmp_path / "tb_pre"
    assert ns_pre_fc.val_every_steps == 0
    assert ns_pre_fc.sobol_summary is None
    assert ns_pre_fc.lr == pytest.approx(2e-4)
    assert ns_pre_fc.weight_decay == pytest.approx(0.05)

    sobol_csv = tmp_path / "psfr_sobol_summary.csv"
    ns_pre_sobol = parse_args(
        [
            "psfr",
            "pretrain",
            str(manifest),
            "--checkpoint",
            str(new_ckpt),
            "--subaperture-pitch-m",
            "0.24757",
            "--val-every-steps",
            "250",
            "--sobol-summary",
            str(sobol_csv),
        ]
    )
    assert ns_pre_sobol.val_every_steps == 250
    assert ns_pre_sobol.sobol_summary == sobol_csv
    assert ns_pre_sobol.lr is None
    assert ns_pre_sobol.beta1 is None
    assert ns_pre_sobol.weight_decay is None
    assert ns_pre_sobol._explicit_lr is False
    assert ns_pre_sobol._explicit_beta1 is False
    assert ns_pre_sobol._explicit_weight_decay is False

    ns_pre_sobol_override = parse_args(
        [
            "psfr",
            "pretrain",
            str(manifest),
            "--checkpoint",
            str(new_ckpt),
            "--subaperture-pitch-m",
            "0.24757",
            "--sobol-summary",
            str(sobol_csv),
            "--lr",
            "5e-4",
        ]
    )
    assert ns_pre_sobol_override.lr == pytest.approx(5e-4)
    assert ns_pre_sobol_override._explicit_lr is True
    assert ns_pre_sobol_override.beta1 is None
    assert ns_pre_sobol_override.weight_decay is None

    ns_pre_eval_def = parse_args(
        [
            "psfr",
            "pretrain",
            "--eval-only",
            "--checkpoint",
            str(existing_ckpt),
            "--val-manifest",
            str(manifest),
        ]
    )
    assert ns_pre_eval_def.eval_only is True
    assert ns_pre_eval_def.manifest is None
    assert ns_pre_eval_def.subaperture_pitch_m is None
    assert ns_pre_eval_def.seed is None
    assert ns_pre_eval_def.eval_output_dir == Path("psfr_pretrain_eval")

    ns_pre_eval_custom = parse_args(
        [
            "psfr",
            "pretrain",
            "--eval-only",
            "--checkpoint",
            str(existing_ckpt),
            "--val-manifest",
            str(manifest),
            "--eval-output-dir",
            str(tmp_path / "pre_eval_out"),
            "--tb-logdir",
            str(tmp_path / "pre_eval_tb"),
        ]
    )
    assert ns_pre_eval_custom.eval_output_dir == tmp_path / "pre_eval_out"
    assert ns_pre_eval_custom.tb_logdir == tmp_path / "pre_eval_tb"

    ns_psfr_lrr = parse_args(
        [
            "psfr",
            "lr-range",
            str(manifest),
            "--objective",
            "pretrain",
            "--lr-test-steps",
            "20",
            "--outdir",
            str(tmp_path / "lrr_out"),
        ]
    )
    assert ns_psfr_lrr.psfr_command == "lr-range"
    assert ns_psfr_lrr.objective == "pretrain"
    assert ns_psfr_lrr._objective_explicit is True
    assert ns_psfr_lrr.recompute_only is False
    assert ns_psfr_lrr.lr_beta == pytest.approx(0.90)
    assert ns_psfr_lrr.lr_test_steps == 20
    assert ns_psfr_lrr.tb_logdir is None
    ns_psfr_lrr_default = parse_args(["psfr", "lr-range", str(manifest)])
    assert ns_psfr_lrr_default.objective == "supervised"
    assert ns_psfr_lrr_default._objective_explicit is False
    assert ns_psfr_lrr_default.lr_beta == pytest.approx(0.90)
    ns_psfr_lrr_recomp = parse_args(["psfr", "lr-range", "--recompute-only", "--outdir", str(tmp_path / "lrr_out")])
    assert ns_psfr_lrr_recomp.recompute_only is True
    assert ns_psfr_lrr_recomp.manifest is None
    assert ns_psfr_lrr_recomp._objective_explicit is False
    assert ns_psfr_lrr_recomp.lr_beta == pytest.approx(0.90)
    ns_single_lrr = parse_args(
        ["lr-range", "--model", "vit", "--shards", "a.tar", "--stats-path", "s.txt", "--n-subaps", "8"]
    )
    assert ns_single_lrr.lr_beta == pytest.approx(0.98)
    ns_psfr_lrr_tb = parse_args(
        [
            "psfr",
            "lr-range",
            str(manifest),
            "--tb-logdir",
            str(tmp_path / "tb_lrr"),
        ]
    )
    assert ns_psfr_lrr_tb.tb_logdir == tmp_path / "tb_lrr"

    ns_psfr_sobol = parse_args(
        [
            "psfr",
            "sobol-sweep",
            str(manifest),
            "--val-manifest",
            str(manifest),
            "--objective",
            "supervised",
            "--qr-draws",
            "8",
            "--trial-index",
            "3",
            "--outdir",
            str(tmp_path / "sobol_out"),
        ]
    )
    assert ns_psfr_sobol.psfr_command == "sobol-sweep"
    assert ns_psfr_sobol.trial_index == 3
    assert ns_psfr_sobol.aggregate_only is False
    assert ns_psfr_sobol.tb_logdir is None
    ns_psfr_sobol_tb = parse_args(
        [
            "psfr",
            "sobol-sweep",
            str(manifest),
            "--val-manifest",
            str(manifest),
            "--tb-logdir",
            str(tmp_path / "tb_sobol"),
        ]
    )
    assert ns_psfr_sobol_tb.tb_logdir == tmp_path / "tb_sobol"

    ns_psfr_agg = parse_args(["psfr", "sobol-sweep", "--aggregate-only", "--outdir", str(tmp_path / "sobol_out")])
    assert ns_psfr_agg.aggregate_only is True
    assert ns_psfr_agg.manifest is None

    for bad_sweep_argv in (
        ["psfr", "lr-range"],  # missing manifest without --recompute-only
        ["psfr", "lr-range", str(manifest), "--recompute-only"],  # manifest + --recompute-only conflict
        ["psfr", "lr-range", "--recompute-only", "--lr-beta", "1.0"],  # invalid --lr-beta under --recompute-only
        ["psfr", "lr-range", "--recompute-only", "--lr-beta", "0.0"],  # invalid --lr-beta under --recompute-only
        ["psfr", "sobol-sweep", str(manifest)],  # missing --val-manifest without --aggregate-only
        ["psfr", "sobol-sweep", "--aggregate-only", "--trial-index", "0"],  # mutually exclusive
        ["psfr", "sobol-sweep", str(manifest), "--val-manifest", str(manifest), "--qr-draws", "4", "--trial-index", "4"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--beta1", "1.0"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--muon-momentum", "0.0"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--save-every-steps", "-1"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--max-steps", "0"],
    ):
        with pytest.raises(SystemExit):
            parse_args(bad_sweep_argv)

    ns_prof_cuda = parse_args(["psfr", "profile", "--cluster-profile"])
    assert ns_prof_cuda.command == "psfr"
    assert ns_prof_cuda.psfr_command == "profile"
    assert ns_prof_cuda.profile_frames == 100

    ns_prof_cpu = parse_args(
        [
            "psfr",
            "profile",
            "--cpu-smoke",
            "--dim",
            "24",
            "--decoder-dim",
            "16",
            "--heads",
            "2",
            "--num-registers",
            "16",
            "--no-psf-commands",
            "--steps",
            "1",
            "--consistency",
        ]
    )
    assert ns_prof_cpu.profile_frames == 2
    assert ns_prof_cpu.consistency is True
    assert ns_prof_cpu.dim == 24
    assert ns_prof_cpu.decoder_dim == 16
    assert ns_prof_cpu.num_registers == 16
    assert ns_prof_cpu.psf_use_commands is False
    assert ns_prof_cuda.num_registers is None

    for ok_reg_argv in (
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--num-registers", "16"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--num-registers", "16"],
        ["psfr", "lr-range", str(manifest), "--num-registers", "16"],
        ["psfr", "sobol-sweep", str(manifest), "--val-manifest", str(manifest), "--num-registers", "16"],
    ):
        ns_reg = parse_args(ok_reg_argv)
        assert ns_reg.num_registers == 16

    ns_psfr_train = parse_args(
        [
            "psfr",
            "train",
            str(manifest),
            "--checkpoint",
            str(new_ckpt),
        ]
    )
    assert ns_psfr_train.command == "psfr"
    assert ns_psfr_train.psfr_command == "train"
    assert ns_psfr_train.command_mode == "real"
    assert ns_psfr_train.tb_logdir is None
    ns_psfr_train_tb = parse_args(
        [
            "psfr",
            "train",
            str(manifest),
            "--checkpoint",
            str(new_ckpt),
            "--tb-logdir",
            str(tmp_path / "tb_train"),
        ]
    )
    assert ns_psfr_train_tb.tb_logdir == tmp_path / "tb_train"

    # Reject empty/whitespace --tb-logdir / --baseline-cache and reject them on unsupported psfr subcommands.
    for bad_tb_argv in (
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--tb-logdir", ""],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--tb-logdir", "   "],
        ["psfr", "eval", str(manifest), "--check-gt-propagation", "--tb-logdir", ""],
        ["psfr", "eval", str(manifest), "--check-gt-propagation", "--baseline-cache", "   "],
        ["psfr", "lr-range", str(manifest), "--tb-logdir", ""],
        ["psfr", "sobol-sweep", str(manifest), "--val-manifest", str(manifest), "--tb-logdir", ""],
        ["psfr", "index", str(tmp_path / "obs_root"), "--tb-logdir", str(tmp_path / "tb")],
        ["psfr", "profile", "--cpu-smoke", "--tb-logdir", str(tmp_path / "tb")],
        ["psfr", "probes", "--demo", "--tb-logdir", str(tmp_path / "tb")],
        ["psfr", "render-paper", str(tmp_path / "bundle"), "--tb-logdir", str(tmp_path / "tb")],
        ["psfr", "index", str(tmp_path / "obs_root"), "--baseline-cache", str(tmp_path / "b.npz")],
        ["psfr", "profile", "--cpu-smoke", "--baseline-cache", str(tmp_path / "b.npz")],
        ["psfr", "probes", "--demo", "--baseline-cache", str(tmp_path / "b.npz")],
        ["psfr", "render-paper", str(tmp_path / "bundle"), "--baseline-cache", str(tmp_path / "b.npz")],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--baseline-cache", str(tmp_path / "b.npz")],
        ["psfr", "index", str(tmp_path / "obs_root"), "--require-long-exposures"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--require-long-exposures"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--require-long-exposures"],
        ["psfr", "profile", "--cpu-smoke", "--require-long-exposures"],
        ["psfr", "probes", "--demo", "--require-long-exposures"],
        ["psfr", "lr-range", str(manifest), "--require-long-exposures"],
        ["psfr", "sobol-sweep", str(manifest), "--val-manifest", str(manifest), "--require-long-exposures"],
        ["psfr", "render-paper", str(tmp_path / "bundle"), "--require-long-exposures"],
    ):
        with pytest.raises(SystemExit):
            parse_args(bad_tb_argv)
    assert ns_psfr_train.psf_use_commands is True
    assert ns_psfr_train.encoder_lr_scale == pytest.approx(1.0)
    assert ns_psfr_train.freeze_encoder_epochs == 0
    assert ns_psfr_train.psf_shape_loss == "hellinger"
    assert ns_psfr_train.consistency_weight == pytest.approx(0.0)
    assert ns_psfr_train.val_queries == "64"
    assert ns_psfr_train.query_chunk == 256
    assert ns_psfr_train.schedule == "wsd"
    assert ns_psfr_train.val_every_steps == 0
    assert ns_psfr_train.sobol_summary is None
    assert ns_psfr_train.lr == pytest.approx(2e-4)
    assert ns_psfr_train.beta1 == pytest.approx(0.9)
    assert ns_psfr_train.weight_decay == pytest.approx(0.05)

    ns_psfr_train_sobol = parse_args(
        [
            "psfr",
            "train",
            str(manifest),
            "--checkpoint",
            str(new_ckpt),
            "--val-every-steps",
            "500",
            "--sobol-summary",
            str(sobol_csv),
        ]
    )
    assert ns_psfr_train_sobol.val_every_steps == 500
    assert ns_psfr_train_sobol.sobol_summary == sobol_csv
    assert ns_psfr_train_sobol.lr is None
    assert ns_psfr_train_sobol.beta1 is None
    assert ns_psfr_train_sobol.weight_decay is None
    assert ns_psfr_train_sobol._explicit_lr is False
    assert ns_psfr_train_sobol._explicit_beta1 is False
    assert ns_psfr_train_sobol._explicit_weight_decay is False

    ns_psfr_train_sobol_ov = parse_args(
        [
            "psfr",
            "train",
            str(manifest),
            "--checkpoint",
            str(new_ckpt),
            "--sobol-summary",
            str(sobol_csv),
            "--lr",
            "6e-4",
            "--weight-decay",
            "0.02",
        ]
    )
    assert ns_psfr_train_sobol_ov.lr == pytest.approx(6e-4)
    assert ns_psfr_train_sobol_ov._explicit_lr is True
    assert ns_psfr_train_sobol_ov.beta1 is None
    assert ns_psfr_train_sobol_ov._explicit_beta1 is False
    assert ns_psfr_train_sobol_ov.weight_decay == pytest.approx(0.02)
    assert ns_psfr_train_sobol_ov._explicit_weight_decay is True

    ns_psfr_eval = parse_args(
        [
            "psfr",
            "eval",
            str(manifest),
            "--checkpoint",
            str(existing_ckpt),
        ]
    )
    assert ns_psfr_eval.command == "psfr"
    assert ns_psfr_eval.psfr_command == "eval"
    assert ns_psfr_eval.checkpoint == existing_ckpt
    assert ns_psfr_eval.output_dir == Path("psfr_eval_results")
    assert ns_psfr_eval.train_manifest is None
    assert ns_psfr_eval.baseline_cache is None
    assert ns_psfr_eval.tb_logdir is None
    assert ns_psfr_eval.check_gt_propagation is False
    assert ns_psfr_eval.save_predictions is False
    assert ns_psfr_eval.require_long_exposures is False
    assert ns_psfr_eval.query_chunk == 256
    assert ns_psfr_eval.frame_chunk is None
    assert ns_psfr_eval.cadence_s == pytest.approx(0.002)
    assert ns_psfr_eval.command_delay_steps == 1
    assert ns_psfr_eval.patch_grid == 32
    assert ns_psfr_eval.diameter_m == pytest.approx(7.92223)
    assert ns_psfr_eval.device == "auto"

    ns_psfr_eval_cache_tb = parse_args(
        [
            "psfr",
            "eval",
            str(manifest),
            "--checkpoint",
            str(existing_ckpt),
            "--baseline-cache",
            str(tmp_path / "mean_psf_cache.npz"),
            "--tb-logdir",
            str(tmp_path / "tb_eval"),
            "--require-long-exposures",
        ]
    )
    assert ns_psfr_eval_cache_tb.baseline_cache == tmp_path / "mean_psf_cache.npz"
    assert ns_psfr_eval_cache_tb.tb_logdir == tmp_path / "tb_eval"
    assert ns_psfr_eval_cache_tb.require_long_exposures is True

    ns_psfr_gt = parse_args(
        [
            "psfr",
            "eval",
            str(manifest),
            "--check-gt-propagation",
            "--frame-chunk",
            "25",
            "--require-long-exposures",
        ]
    )
    assert ns_psfr_gt.checkpoint is None
    assert ns_psfr_gt.check_gt_propagation is True
    assert ns_psfr_gt.frame_chunk == 25
    assert ns_psfr_gt.require_long_exposures is True

    ns_probes = parse_args(
        [
            "psfr",
            "probes",
            "--demo",
            "--max-stack-windows",
            "25",
            "--long-psf-dir",
            str(tmp_path / "long_psf"),
            "--veran-otf-checkpoint",
            str(tmp_path / "veran_otf.best.pt"),
        ]
    )
    assert ns_probes.command == "psfr"
    assert ns_probes.psfr_command == "probes"
    assert ns_probes.demo is True
    assert ns_probes.max_stack_windows == 25
    assert ns_probes.long_psf_dir == tmp_path / "long_psf"
    assert ns_probes.veran_otf_checkpoint == tmp_path / "veran_otf.best.pt"

    bad_psfr = (
        ["psfr"],
        ["psfr", "profile"],
        ["psfr", "profile", "--cpu-smoke", "--cluster-profile"],
        ["psfr", "profile", "--cpu-smoke", "--steps", "0"],
        ["psfr", "profile", "--cpu-smoke", "--profile-frames", "0"],
        ["psfr", "profile", "--cpu-smoke", "--profile-frames", "101"],
        ["psfr", "profile", "--cpu-smoke", "--decoder-dim", "0"],
        ["psfr", "profile", "--cpu-smoke", "--frame-chunk", "0"],
        ["psfr", "profile", "--cpu-smoke", "--num-registers", "0"],
        ["psfr", "profile", "--cpu-smoke", "--num-registers", "-1"],
        ["psfr", "profile", "--cpu-smoke", "--dim", "24", "--decoder-dim", "18", "--heads", "2"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--epochs", "0"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--val-every-steps", "-1"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--sobol-summary", ""],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--sobol-summary", str(sobol_csv), "--lr", "0.0"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--sobol-summary", str(sobol_csv), "--beta1", "1.0"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--sobol-summary", str(sobol_csv), "--weight-decay", "-0.1"],
        ["psfr", "pretrain", "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757"],  # missing manifest without --eval-only
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt)],  # missing --subaperture-pitch-m without --eval-only
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--eval-output-dir", str(tmp_path / "eo")],
        ["psfr", "pretrain", "--eval-only", "--checkpoint", str(existing_ckpt), "--val-manifest", str(manifest), "--resume"],
        ["psfr", "pretrain", "--eval-only", "--checkpoint", str(existing_ckpt), "--val-manifest", str(manifest), "--sobol-summary", str(sobol_csv)],
        ["psfr", "pretrain", "--eval-only", "--checkpoint", str(existing_ckpt)],  # missing --val-manifest
        ["psfr", "pretrain", "--eval-only", "--checkpoint", str(new_ckpt), "--val-manifest", str(manifest)],  # missing checkpoint file
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--num-registers", "0"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--num-registers", "-1"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--num-registers", "0"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--num-registers", "-1"],
        ["psfr", "lr-range", str(manifest), "--num-registers", "0"],
        ["psfr", "lr-range", str(manifest), "--num-registers", "-1"],
        ["psfr", "sobol-sweep", str(manifest), "--val-manifest", str(manifest), "--num-registers", "0"],
        ["psfr", "sobol-sweep", str(manifest), "--val-manifest", str(manifest), "--num-registers", "-1"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--frame-chunk", "0"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--frame-chunk", "-2"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--max-targets", "0"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--command-delay-steps", "-1"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--mask-fraction", "1.0"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--source-dropout", "1.5"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--telemetry-source", "dm"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--telemetry-source", "spots"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--telemetry-source", "a", "--telemetry-source", "a"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--grad-accum", "0"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--lr", "0.0"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--weight-decay", "-0.01"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--clip-grad", "-0.5"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--schedule", "linear"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--warmup-fraction", "0.7", "--cooldown-fraction", "0.5"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(existing_ckpt), "--subaperture-pitch-m", "0.24757"],
        ["psfr", "train", str(manifest), "--checkpoint", str(existing_ckpt), "--resume", "--branch-from", str(existing_ckpt)],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--branch-from", str(existing_ckpt), "--pretrained-encoder", str(existing_ckpt)],
        ["psfr", "train", str(manifest), "--checkpoint", str(existing_ckpt), "--branch-from", str(existing_ckpt)],
        ["psfr", "train", str(manifest), "--checkpoint", str(existing_ckpt)],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--command-mode", "fake"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--psf-shape-loss", "l1"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--encoder-lr-scale", "0.0"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--encoder-lr-scale", "-0.2"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--freeze-encoder-epochs", "-1"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--phase-weight", "0", "--shape-weight", "0", "--flux-weight", "0"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--consistency-weight", "-0.1"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--val-queries", "0"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--val-queries", "invalid"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--query-chunk", "0"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--frame-chunk", "0"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--dim", "24", "--decoder-dim", "18", "--heads", "2"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--telemetry-source", "dm"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--no-consistency-detach"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--val-every-steps", "-1"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--sobol-summary", ""],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--sobol-summary", str(sobol_csv), "--lr", "0.0"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--sobol-summary", str(sobol_csv), "--beta1", "1.0"],
        ["psfr", "train", str(manifest), "--checkpoint", str(new_ckpt), "--sobol-summary", str(sobol_csv), "--weight-decay", "-0.01"],
        ["psfr", "eval", str(manifest)],
        ["psfr", "eval", str(manifest), "--check-gt-propagation", "--query-chunk", "0"],
        ["psfr", "eval", str(manifest), "--check-gt-propagation", "--frame-chunk", "0"],
        ["psfr", "eval", str(manifest), "--checkpoint", str(existing_ckpt), "--frame-chunk", "-1"],
        ["psfr", "eval", str(manifest), "--check-gt-propagation", "--cadence-s", "0.0"],
        ["psfr", "eval", str(manifest), "--check-gt-propagation", "--command-delay-steps", "-1"],
        ["psfr", "eval", str(manifest), "--check-gt-propagation", "--patch-grid", "0"],
        ["psfr", "eval", str(manifest), "--check-gt-propagation", "--diameter-m", "-1.0"],
        ["psfr", "eval", str(manifest), "--check-gt-propagation", "--eval-mode", "rmse"],
        ["psfr", "probes", "--demo", "--max-stack-windows", "0"],
    )
    for cmd_args in bad_psfr:
        with pytest.raises(SystemExit):
            parse_args(cmd_args)

    ns_resume = parse_args(
        [
            "psfr",
            "pretrain",
            str(manifest),
            "--checkpoint",
            str(existing_ckpt),
            "--subaperture-pitch-m",
            "0.24757",
            "--resume",
        ]
    )
    assert ns_resume.resume is True


def test_cli_train_and_eval_end_to_end_cpu(tmp_path: Path) -> None:
    fx = _make_cli_fixture(tmp_path)
    ckpt_dir = tmp_path / "ckpts_unet"

    # 1. train (saving checkpoint in tmp_path)
    rc = main(
        [
            "train",
            "--model",
            "unet",
            "--shards",
            str(fx["train"]),
            "--val-shards",
            str(fx["val"]),
            "--stats-path",
            str(fx["stats"]),
            "--n-subaps",
            "8",
            "--pupil-path",
            str(fx["pupil"]),
            "--base-ch",
            "4",
            "--batch-size",
            "2",
            "--val-batch-size",
            "2",
            "--val-batches",
            "2",
            "--steps-per-epoch",
            "2",
            "--epochs",
            "1",
            "--num-workers",
            "0",
            "--shuffle",
            "0",
            "--outdir",
            str(ckpt_dir),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--no-tqdm",
        ]
    )
    assert rc == 0
    ckpt_path = ckpt_dir / "epoch-0000.pt"
    assert ckpt_path.exists()

    # 2. eval --eval-mode rmse (unet loading saved checkpoint with custom --base-ch)
    rmse_unet_dir = tmp_path / "eval_rmse_unet"
    rc = main(
        [
            "eval",
            "--eval-mode",
            "rmse",
            "--model",
            "unet",
            "--test-shards",
            str(fx["test"]),
            "--stats-path",
            str(fx["stats"]),
            "--weights-path",
            str(ckpt_path),
            "--n-subaps",
            "8",
            "--pupil-path",
            str(fx["pupil"]),
            "--base-ch",
            "4",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--output-dir",
            str(rmse_unet_dir),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--no-tqdm",
        ]
    )
    assert rc == 0
    assert np.load(rmse_unet_dir / "rmse.npy").shape == (5,)

    # 3. eval --eval-mode klvariance (pre-cached miniature KL .pt file)
    kl_dir = tmp_path / "eval_kl"
    rc = main(
        [
            "eval",
            "--eval-mode",
            "klvariance",
            "--model",
            "unet",
            "--test-shards",
            str(fx["test"]),
            "--stats-path",
            str(fx["stats"]),
            "--weights-path",
            str(ckpt_path),
            "--n-subaps",
            "8",
            "--pupil-path",
            str(fx["pupil"]),
            "--base-ch",
            "4",
            "--kl-cache",
            str(fx["kl_cache"]),
            "--kl-num-modes",
            "4",
            "--save-gt",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--output-dir",
            str(kl_dir),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--no-tqdm",
        ]
    )
    assert rc == 0
    assert np.load(kl_dir / "kl_unet.npy").shape == (4, 5)
    assert np.load(kl_dir / "kl_gt.npy").shape == (4, 5)


def test_cli_lr_range_and_sobol_sweep_cpu(tmp_path: Path) -> None:
    fx = _make_cli_fixture(tmp_path)
    sweep_dir = tmp_path / "sweeps"

    # 1. lr-range
    rc = main(
        [
            "lr-range",
            "--model",
            "unet",
            "--shards",
            str(fx["train"]),
            "--val-shards",
            str(fx["val"]),
            "--stats-path",
            str(fx["stats"]),
            "--n-subaps",
            "8",
            "--pupil-path",
            str(fx["pupil"]),
            "--base-ch",
            "4",
            "--batch-size",
            "2",
            "--val-batch-size",
            "2",
            "--val-batches",
            "2",
            "--val-every",
            "2",
            "--lr-min",
            "1e-5",
            "--lr-max",
            "1e-2",
            "--lr-test-steps",
            "3",
            "--diverge-factor",
            "100.0",
            "--num-workers",
            "0",
            "--shuffle",
            "0",
            "--outdir",
            str(sweep_dir),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--no-tqdm",
        ]
    )
    assert rc == 0
    assert (sweep_dir / "lr_range_test.csv").exists()

    # 2. sobol-sweep
    rc = main(
        [
            "sobol-sweep",
            "--model",
            "unet",
            "--shards",
            str(fx["train"]),
            "--val-shards",
            str(fx["val"]),
            "--stats-path",
            str(fx["stats"]),
            "--n-subaps",
            "8",
            "--pupil-path",
            str(fx["pupil"]),
            "--base-ch",
            "4",
            "--batch-size",
            "2",
            "--val-batch-size",
            "2",
            "--val-batches",
            "2",
            "--qr-draws",
            "2",
            "--sweep-steps",
            "2",
            "--qr-lr-min",
            "1e-4",
            "--qr-lr-max",
            "1e-2",
            "--num-workers",
            "0",
            "--shuffle",
            "0",
            "--outdir",
            str(sweep_dir),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--no-tqdm",
        ]
    )
    assert rc == 0
    summary_csv = sweep_dir / "adamw_quasi_random_search.csv"
    assert summary_csv.exists()
    with open(summary_csv, "r", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2


def test_cli_entrypoints_and_legacy_cleanup() -> None:
    import tomllib

    repo_root = Path(__file__).resolve().parents[1]

    # Legacy directories and deleted modules must not exist.
    assert not (repo_root / "ultimate_project").exists()
    assert not (repo_root / "scripts").exists()
    assert not (repo_root / "tests" / "test_scaffold.py").exists()
    src_pkg = repo_root / "src" / "ultimate_project"
    assert src_pkg.is_dir()
    for deleted_file in ("shvit.py", "linear.py", "decoding.py", "flops.py", "constants.py"):
        assert not list(src_pkg.rglob(deleted_file))

    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    opt_deps = pyproject["project"]["optional-dependencies"]
    assert opt_deps["dev"] == ["pytest", "pytest-timeout"]
    assert opt_deps["notebook"] == ["marimo"]
    assert opt_deps["paper"] == ["pillow", "imageio-ffmpeg"]
    pytest_ini = pyproject["tool"]["pytest"]["ini_options"]
    assert "--strict-markers" in pytest_ini["addopts"]
    assert any(m.startswith("ddp:") for m in pytest_ini["markers"])
    assert "error::UserWarning:ultimate_project.*" in pytest_ini["filterwarnings"]

    expected_exports = {
        "optics",
        "data",
        "models",
        "training",
        "evaluation",
        "visualization",
        "cli",
    }
    assert set(ultimate_project.__all__) == expected_exports
    for name in expected_exports:
        assert hasattr(ultimate_project, name)

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    src_str = str(repo_root / "src")
    env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing_pp}" if existing_pp else src_str

    proc_mod = subprocess.run(
        [sys.executable, "-m", "ultimate_project", "--help"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_mod.returncode == 0, proc_mod.stderr
    assert "sobol-sweep" in proc_mod.stdout
    assert "psfr" in proc_mod.stdout

    proc_psfr = subprocess.run(
        [sys.executable, "-m", "ultimate_project", "psfr", "--help"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_psfr.returncode == 0, proc_psfr.stderr
    assert "pretrain" in proc_psfr.stdout
    assert "train" in proc_psfr.stdout
    assert "eval" in proc_psfr.stdout
    assert "profile" in proc_psfr.stdout
    assert "probes" in proc_psfr.stdout
    assert "render-paper" in proc_psfr.stdout

    proc_psfr_probes_help = subprocess.run(
        [sys.executable, "-m", "ultimate_project", "psfr", "probes", "--help"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_psfr_probes_help.returncode == 0, proc_psfr_probes_help.stderr
    for expected_probe_flag in (
        "--demo",
        "--checkpoint",
        "--output-dir",
        "--exposure-dir",
        "--manifest",
        "--omega-checkpoint",
        "--veran-otf-checkpoint",
        "--zero-dm-checkpoint",
        "--pretrainer-checkpoint",
        "--mse-run",
        "--consistency-run",
        "--eval-metrics",
    ):
        assert expected_probe_flag in proc_psfr_probes_help.stdout

    proc_psfr_render_help = subprocess.run(
        [sys.executable, "-m", "ultimate_project", "psfr", "render-paper", "--help"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_psfr_render_help.returncode == 0, proc_psfr_render_help.stderr
    for expected_render_flag in (
        "bundle_dir",
        "--output-dir",
        "--companion-dir",
        "--dpi",
        "--fps",
        "--video-dpi",
        "--max-video-frames",
    ):
        assert expected_render_flag in proc_psfr_render_help.stdout

    proc_psfr_pre_help = subprocess.run(
        [sys.executable, "-m", "ultimate_project", "psfr", "pretrain", "--help"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_psfr_pre_help.returncode == 0, proc_psfr_pre_help.stderr
    assert "--frame-chunk" in proc_psfr_pre_help.stdout
    assert "--probe-exposure" in proc_psfr_pre_help.stdout
    assert "--no-probes" in proc_psfr_pre_help.stdout

    proc_psfr_train_help = subprocess.run(
        [sys.executable, "-m", "ultimate_project", "psfr", "train", "--help"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_psfr_train_help.returncode == 0, proc_psfr_train_help.stderr
    for expected_flag in (
        "--val-manifest",
        "--probe-exposure",
        "--no-probes",
        "--pretrained-encoder",
        "--branch-from",
        "--resume",
        "--command-mode",
        "--no-psf-commands",
        "--decoder-dim",
        "--frame-chunk",
        "--encoder-lr-scale",
        "--freeze-encoder-epochs",
        "--psf-shape-loss",
        "--consistency-weight",
        "--val-queries",
    ):
        assert expected_flag in proc_psfr_train_help.stdout

    proc_psfr_prof_help = subprocess.run(
        [sys.executable, "-m", "ultimate_project", "psfr", "profile", "--help"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_psfr_prof_help.returncode == 0, proc_psfr_prof_help.stderr
    assert "--decoder-dim" in proc_psfr_prof_help.stdout
    assert "--no-psf-commands" in proc_psfr_prof_help.stdout
    assert "--frame-chunk" in proc_psfr_prof_help.stdout

    proc_psfr_eval_help = subprocess.run(
        [sys.executable, "-m", "ultimate_project", "psfr", "eval", "--help"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_psfr_eval_help.returncode == 0, proc_psfr_eval_help.stderr
    for expected_eval_flag in (
        "--checkpoint",
        "--output-dir",
        "--train-manifest",
        "--check-gt-propagation",
        "--save-predictions",
        "--query-chunk",
        "--frame-chunk",
        "--cadence-s",
        "--command-delay-steps",
        "--patch-grid",
        "--diameter-m",
        "--device",
    ):
        assert expected_eval_flag in proc_psfr_eval_help.stdout
    assert "encircled" not in proc_psfr_eval_help.stdout.lower()

    # Verify every documented `psfr {pretrain,train,eval,profile}` CLI invocation in fenced sh blocks
    # of docs/specula-training-recipe.md parses cleanly against build_parser()!
    import shlex

    recipe_text = (repo_root / "docs" / "specula-training-recipe.md").read_text(encoding="utf-8")
    joined_lines: list[str] = []
    in_sh_block = False
    acc = ""
    for raw_line in recipe_text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```sh"):
            in_sh_block = True
            acc = ""
            continue
        if in_sh_block and stripped.startswith("```"):
            if acc.strip():
                joined_lines.append(acc.strip())
            in_sh_block = False
            acc = ""
            continue
        if not in_sh_block or not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            acc += stripped[:-1] + " "
        else:
            acc += stripped
            joined_lines.append(acc.strip())
            acc = ""

    checked_cmds = 0
    for cmd_line in joined_lines:
        normalized_line = cmd_line.replace("ultimate-project psfr ", "ultimate_project psfr ")
        if any(
            f"ultimate_project psfr {sub}" in normalized_line
            for sub in (
                "index",
                "pretrain",
                "train",
                "eval",
                "calibrate-flux",
                "profile",
                "lr-range",
                "sobol-sweep",
                "probes",
                "render-paper",
            )
        ):
            idx = normalized_line.index("ultimate_project ") + len("ultimate_project ")
            raw_tail = (
                normalized_line[idx:]
                .rstrip("'")
                .replace("$PITCH_M", "0.24757")
                .replace("$SLURM_ARRAY_TASK_ID", "0")
                .replace("${CFCA_USER:-$USER}", "researcher")
                .replace("$USER", "researcher")
            )
            tokens = shlex.split(raw_tail)
            test_tokens = list(tokens)
            if "--checkpoint" in test_tokens and test_tokens[1] in ("pretrain", "train"):
                c_idx = test_tokens.index("--checkpoint") + 1
                test_tokens[c_idx] = (
                    str(repo_root / "pyproject.toml")
                    if ("--resume" in test_tokens or "--eval-only" in test_tokens)
                    else str(repo_root / "nonexistent_doc_check.pt")
                )
            if "--branch-from" in test_tokens:
                b_idx = test_tokens.index("--branch-from") + 1
                test_tokens[b_idx] = str(repo_root / "README.md")
            parse_args(test_tokens)
            checked_cmds += 1
    assert checked_cmds >= 38

    console_script = Path(sys.executable).parent / "ultimate-project"
    if console_script.exists():
        proc_bin = subprocess.run(
            [str(console_script), "--help"],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bin.returncode == 0, proc_bin.stderr
        assert "eval" in proc_bin.stdout
        assert "psfr" in proc_bin.stdout


def test_psfr_lazy_imports_and_optional_dependency_isolation(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    gitignore_lines = {
        line.strip()
        for line in (repo_root / ".gitignore").read_text(encoding="utf-8").splitlines()
    }
    assert {"dev.py", "presentation/", "paper_companion/", "slurm/"} <= gitignore_lines
    slurm_dir = repo_root / "slurm"
    if slurm_dir.is_dir():
        assert (slurm_dir / "logs").is_dir()
        slurm_files = sorted(slurm_dir.glob("*.slurm"))
        assert len(slurm_files) == 8
        for slurm_file in slurm_files:
            body = slurm_file.read_text(encoding="utf-8")
            assert "#SBATCH --output=slurm/logs/" in body
            if slurm_file.name == "00_index.slurm":
                assert "#SBATCH --time=" not in body
                assert "--num-workers" in body
            else:
                assert "#SBATCH --time=" in body
            is_preemptable_train = slurm_file.name in ("04_pretrain.slurm", "05_train.slurm")
            assert ("#SBATCH --signal=B:USR1@300" in body) is is_preemptable_train
            if is_preemptable_train:
                assert "exec apptainer" not in body
                assert "pgrep -f" not in body
                assert "pkill -f" not in body
                assert "pgrep -P" in body
                assert "signal_psfr_descendants" in body
                assert "trap 'forward_preempt' USR1 TERM" in body
                assert 'wait "${APPTAINER_PID}"' in body
            is_tb_slurm = slurm_file.name in (
                "02_lr_range.slurm",
                "03_sobol_sweep.slurm",
                "04_pretrain.slurm",
                "05_train.slurm",
            )
            if is_tb_slurm:
                assert 'TB_ROOT="${TB_ROOT:-${DATA_ROOT}/runs/tb}"' in body
                assert 'ENABLE_TB="${ENABLE_TB:-1}"' in body
                assert 'PYTHONUSERBASE=/cfca-work/${CFCA_USER}/.local' in body
                assert "--tb-logdir" in body
            if slurm_file.name == "03_sobol_sweep.slurm":
                assert "AGGREGATE_ONLY" not in body
            if slurm_file.name == "03b_sobol_summary.slurm":
                assert "#SBATCH --time=00:05:00" in body
                assert "--aggregate-only" in body
                assert "--tb-logdir" not in body
            chk = subprocess.run(["bash", "-n", str(slurm_file)], capture_output=True, text=True, check=False)
            assert chk.returncode == 0, chk.stderr

    env = os.environ.copy()
    src_str = str(repo_root / "src")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing_pp}" if existing_pp else src_str
    env["MPLCONFIGDIR"] = str(tmp_path / "mpl")

    demo_bundle = tmp_path / "isolated_demo_bundle"
    script = f"""
import sys
blocked = (
    "webdataset",
    "poppy",
    "tensorboard",
    "torch.utils.tensorboard",
    "marimo",
    "imageio_ffmpeg",
)
for name in blocked:
    sys.modules[name] = None

import ultimate_project
from ultimate_project.optics import SUBARU_DIAMETER_M
from ultimate_project.cli import main, parse_args
from ultimate_project.training import sobol_sample_adamw
import ultimate_project.data.specula
import ultimate_project.evaluation.psfr_eval
import ultimate_project.training.psfr_runners
import ultimate_project.training.psfr_sweep
import ultimate_project.visualization.psfr_probes
import ultimate_project.visualization.digital_paper

assert abs(SUBARU_DIAMETER_M - 7.92223) < 1e-9
assert len(sobol_sample_adamw(2, 1e-5, 1e-3, 0.85, 0.98, 1e-4, 1e-1, seed=7)) == 2
assert "ultimate_project.data.loaders" not in sys.modules
assert "ultimate_project.training.trainer" not in sys.modules
assert "ultimate_project.training.lr_search" not in sys.modules
assert "ultimate_project.evaluation.runners" not in sys.modules

assert main([
    "psfr",
    "probes",
    "--demo",
    "--insets-path",
    {str(tmp_path / "nonexistent_insets.npz")!r},
    "--max-stack-windows",
    "2",
    "--output-dir",
    {str(demo_bundle)!r},
]) == 0

for name in blocked:
    assert sys.modules.get(name) is None

try:
    main(["psfr", "profile", "--cpu-smoke", "--dim", "16", "--heads", "2", "--encoder-pairs", "1", "--steps", "1"])
except ImportError:
    pass
else:
    raise AssertionError("Expected ImportError when poppy is blocked during psfr profile")

from ultimate_project.training.psfr_telemetry import create_psfr_summary_writer
assert create_psfr_summary_writer(None, is_rank_zero=True) is None
assert create_psfr_summary_writer(None, is_rank_zero=False) is None
for name in blocked:
    assert sys.modules.get(name) is None

missing_tb_dir = {str(tmp_path / "blocked_tb_dir")!r}
for is_r0 in (True, False):
    try:
        create_psfr_summary_writer(missing_tb_dir, is_rank_zero=is_r0)
    except ImportError:
        pass
    else:
        raise AssertionError(f"Expected ImportError for is_rank_zero={{is_r0}} when tensorboard is blocked")

for tb_cli in (
    ["psfr", "pretrain", {str(tmp_path / "m.csv")!r}, "--checkpoint", {str(tmp_path / "c1.pt")!r}, "--subaperture-pitch-m", "0.24757", "--tb-logdir", missing_tb_dir],
    ["psfr", "train", {str(tmp_path / "m.csv")!r}, "--checkpoint", {str(tmp_path / "c2.pt")!r}, "--tb-logdir", missing_tb_dir],
    ["psfr", "eval", {str(tmp_path / "m.csv")!r}, "--check-gt-propagation", "--tb-logdir", missing_tb_dir],
    ["psfr", "lr-range", {str(tmp_path / "m.csv")!r}, "--tb-logdir", missing_tb_dir],
    ["psfr", "sobol-sweep", {str(tmp_path / "m.csv")!r}, "--val-manifest", {str(tmp_path / "v.csv")!r}, "--tb-logdir", missing_tb_dir],
):
    try:
        main(tb_cli)
    except ImportError:
        pass
    else:
        raise AssertionError(f"Expected ImportError for {{tb_cli}}")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\\n{proc.stdout}\\nSTDERR:\\n{proc.stderr}"
    assert (demo_bundle / "bundle_manifest.json").is_file()

    # Verify psfr profile succeeds with poppy available while notebook/video/wds/tb stay blocked,
    # reporting the exact Subaru AO188+IRCS illuminated subapertures (16 at patch_grid=4, 788 at patch_grid=32).
    profile_script = """
import io
import json
import sys
from contextlib import redirect_stdout

non_poppy_blocked = (
    "webdataset",
    "tensorboard",
    "torch.utils.tensorboard",
    "marimo",
    "imageio_ffmpeg",
)
for name in non_poppy_blocked:
    sys.modules[name] = None

import torch
from ultimate_project.cli import main
from ultimate_project.models.psfr import illuminated_subapertures
from ultimate_project.optics.pupil import generate_subaru_pupil

buf = io.StringIO()
with redirect_stdout(buf):
    rc = main([
        "psfr", "profile", "--cpu-smoke",
        "--dim", "16", "--heads", "2", "--encoder-pairs", "1",
        "--num-registers", "16", "--steps", "1",
    ])
assert rc == 0
report = json.loads(buf.getvalue())
assert report["illuminated_subapertures"] == 16
assert report["num_registers"] == 16

pupil_256 = generate_subaru_pupil(256, dtype=torch.float32)
assert int(illuminated_subapertures(pupil_256, 32).numel()) == 788

for name in non_poppy_blocked:
    assert sys.modules.get(name) is None
"""
    proc_prof = subprocess.run(
        [sys.executable, "-c", profile_script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_prof.returncode == 0, f"STDOUT:\n{proc_prof.stdout}\nSTDERR:\n{proc_prof.stderr}"


def test_slurm_pid_tree_sigusr1_forwarding_isolates_sibling_jobs(tmp_path: Path) -> None:
    import signal
    import time

    try:
        probe = subprocess.run(["pgrep", "-P", str(os.getpid())], capture_output=True, text=True, check=False)
        probe_ps = subprocess.run(["ps", "-p", str(os.getpid()), "-o", "args="], capture_output=True, text=True, check=False)
    except OSError:
        pytest.skip("Sandbox restricts pgrep/ps process table inspection; runs in unsandboxed pytest")
    if probe.returncode not in (0, 1) or probe_ps.returncode != 0:
        pytest.skip("Sandbox restricts pgrep/ps process table inspection; runs in unsandboxed pytest")

    repo_root = Path(__file__).resolve().parents[1]
    slurm_pre = repo_root / "slurm" / "04_pretrain.slurm"
    if slurm_pre.is_file():
        pre_lines = slurm_pre.read_text(encoding="utf-8").splitlines()
        start_i = next(i for i, l in enumerate(pre_lines) if l.startswith("signal_psfr_descendants()"))
        end_i = next(i for i, l in enumerate(pre_lines) if l.startswith("trap 'forward_preempt'"))
        helper_fn_block = "\n".join(pre_lines[start_i : end_i + 1])
    else:
        helper_fn_block = """
signal_psfr_descendants() {
    local parent="$1" child cmd
    for child in $(pgrep -P "${parent}" 2>/dev/null || true); do
        cmd="$(ps -p "${child}" -o args= 2>/dev/null || true)"
        if [[ -n "${cmd}" && "${cmd}" == *"ultimate_project"* && "${cmd}" != *torchrun* && "${cmd}" != *apptainer* ]]; then
            kill -USR1 "${child}" 2>/dev/null || true
        else
            signal_psfr_descendants "${child}"
        fi
    done
}
forward_preempt() {
    if [[ -n "${APPTAINER_PID}" ]]; then
        signal_psfr_descendants "${APPTAINER_PID}"
    fi
}
trap 'forward_preempt' USR1 TERM
"""

    dl_child = tmp_path / "mock_dl_child.py"
    dl_child.write_text(
        """import signal, sys, time
from pathlib import Path

p = Path(sys.argv[1])
signal.signal(signal.SIGUSR1, lambda s, f: p.write_text("dl_usr1\\n", encoding="utf-8"))
time.sleep(15)
""",
        encoding="utf-8",
    )

    # Mock Python worker script whose argv contains 'ultimate_project psfr train' (without 'torchrun' or 'apptainer').
    worker_py = tmp_path / "mock_worker.py"
    worker_py.write_text(
        f"""import os, signal, subprocess, sys, time
from pathlib import Path

role = sys.argv[1]
ready_path = Path(sys.argv[2])
usr1_path = Path(sys.argv[3])
stop_path = Path(sys.argv[4])
dl_usr1_path = Path(sys.argv[5])

got_usr1 = False
def _on_usr1(signum, _frame):
    global got_usr1
    got_usr1 = True
    usr1_path.write_text(f"usr1:{{os.getpid()}}\\n", encoding="utf-8")

signal.signal(signal.SIGUSR1, _on_usr1)

# Spawn a mock DataLoader child under the rank worker to verify recursion stops at the rank worker!
dl_proc = subprocess.Popen([{sys.executable!r}, {str(dl_child)!r}, str(dl_usr1_path), "ultimate_project", "dataloader_worker"])
ready_path.write_text(f"{{os.getpid()}}\\n", encoding="utf-8")
try:
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if got_usr1 and role == "tree_a":
            time.sleep(0.1)
            sys.exit(0)
        if stop_path.exists():
            sys.exit(0)
        time.sleep(0.05)
    sys.exit(2)
finally:
    dl_proc.terminate()
    try:
        dl_proc.wait(timeout=2)
    except Exception:
        dl_proc.kill()
""",
        encoding="utf-8",
    )

    # Mock launcher chain matching real CfCA argv hierarchy:
    #   apptainer wrapper ('apptainer ... torchrun ... ultimate_project psfr train')
    #     -> torchrun wrapper ('torchrun ... -m ultimate_project psfr train')
    #       -> worker_py ('-m ultimate_project psfr train')
    mock_torchrun = tmp_path / "mock_torchrun_wrapper.py"
    mock_torchrun.write_text(
        f"""import subprocess, sys
# Default SIGUSR1 disposition (no handler): if forward_preempt mistakenly signals torchrun, this process dies with -SIGUSR1!
proc = subprocess.Popen([{sys.executable!r}, {str(worker_py)!r}, *sys.argv[1:6], "-m", "ultimate_project", "psfr", "train"])
sys.exit(proc.wait())
""",
        encoding="utf-8",
    )
    mock_apptainer = tmp_path / "mock_apptainer_wrapper.py"
    mock_apptainer.write_text(
        f"""import subprocess, sys
# Default SIGUSR1 disposition (no handler): if forward_preempt mistakenly signals apptainer, this process dies with -SIGUSR1!
proc = subprocess.Popen([{sys.executable!r}, {str(mock_torchrun)!r}, *sys.argv[1:6], "torchrun", "-m", "ultimate_project", "psfr", "train"])
sys.exit(proc.wait())
""",
        encoding="utf-8",
    )

    def _batch_script_for(prefix: str) -> Path:
        sh_path = tmp_path / f"batch_{prefix}.sh"
        sh_path.write_text(
            f"""#!/bin/bash
set -euo pipefail
APPTAINER_PID=""
{helper_fn_block}
{sys.executable!r} {str(mock_apptainer)!r} {prefix} \\
    {str(tmp_path / f"{prefix}_ready")!r} \\
    {str(tmp_path / f"{prefix}_usr1")!r} \\
    {str(tmp_path / f"{prefix}_stop")!r} \\
    {str(tmp_path / f"{prefix}_dl_usr1")!r} \\
    apptainer ultimate_project psfr train &
APPTAINER_PID=$!

RC=0
while kill -0 "${{APPTAINER_PID}}" 2>/dev/null; do
    set +e
    wait "${{APPTAINER_PID}}"
    RC=$?
    set -e
    if ! kill -0 "${{APPTAINER_PID}}" 2>/dev/null; then
        break
    fi
done
exit "${{RC}}"
""",
            encoding="utf-8",
        )
        return sh_path

    sh_a = _batch_script_for("tree_a")
    sh_b = _batch_script_for("tree_b")

    proc_b = subprocess.Popen(["bash", str(sh_b)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    proc_a = subprocess.Popen(["bash", str(sh_a)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if (tmp_path / "tree_a_ready").is_file() and (tmp_path / "tree_b_ready").is_file():
                break
            time.sleep(0.05)
        assert (tmp_path / "tree_a_ready").is_file(), "Tree A worker failed to start"
        assert (tmp_path / "tree_b_ready").is_file(), "Tree B worker failed to start"

        # Deliver Slurm B:USR1 to Tree A's batch bash PID ONLY!
        os.kill(proc_a.pid, signal.SIGUSR1)
        out_a, err_a = proc_a.communicate(timeout=10)
        assert proc_a.returncode == 0, f"Tree A failed rc={proc_a.returncode}: out={out_a} err={err_a}"
        assert (tmp_path / "tree_a_usr1").is_file(), "Tree A worker did not receive forwarded SIGUSR1"
        assert not (tmp_path / "tree_a_dl_usr1").exists(), "Tree A DataLoader child should not receive SIGUSR1"

        # Sibling job Tree B on the same node MUST remain running and untouched!
        time.sleep(0.2)
        assert proc_b.poll() is None, "Sibling job Tree B exited unexpectedly!"
        assert not (tmp_path / "tree_b_usr1").exists(), "Cross-job bug: sibling Tree B received Tree A's SIGUSR1!"

        (tmp_path / "tree_b_stop").write_text("stop\n", encoding="utf-8")
        out_b, err_b = proc_b.communicate(timeout=10)
        assert proc_b.returncode == 0, f"Tree B clean stop failed rc={proc_b.returncode}: out={out_b} err={err_b}"
    finally:
        for p in (proc_a, proc_b):
            if p.poll() is None:
                p.kill()
                p.wait()


def test_tb_g00_and_tb_tunnel_scripts_port_collision_timeout_and_username_hygiene(
    tmp_path: Path,
) -> None:
    import json
    import shutil
    import socket
    import stat

    repo_root = Path(__file__).resolve().parents[1]

    # 1. Zero personal CfCA usernames in tracked non-archived source/test/doc/spec files!
    personal_token = "marambio" + "mt"
    checked_tracked = 0
    for target in (
        *(repo_root / "src").rglob("*.py"),
        *(repo_root / "tests").rglob("*.py"),
        *(repo_root / "docs").rglob("*.md"),
        repo_root / "README.md",
        *(repo_root / "openspec" / "specs").rglob("*.md"),
        *(repo_root / "openspec" / "changes").rglob("*.md"),
    ):
        if not target.is_file():
            continue
        rel = target.relative_to(repo_root).as_posix()
        if rel.startswith("openspec/changes/archive/"):
            continue
        text = target.read_text(encoding="utf-8")
        assert personal_token not in text, f"Found personal username in tracked file {rel}"
        checked_tracked += 1
    assert checked_tracked >= 20
    assert '"${CFCA_USER:-$USER}@g00.cfca.nao.ac.jp"' in (repo_root / "README.md").read_text(encoding="utf-8")

    # 2. Verify slurm/tb_g00.sh and slurm/tb_tunnel.sh syntax, permissions, and live mock behavior
    tb_g00 = repo_root / "slurm" / "tb_g00.sh"
    tb_tunnel = repo_root / "slurm" / "tb_tunnel.sh"
    if not tb_g00.is_file() or not tb_tunnel.is_file():
        pytest.skip("Gitignored slurm/tb_g00.sh and slurm/tb_tunnel.sh absent on clean checkout")

    for script_path in (tb_g00, tb_tunnel):
        assert os.access(script_path, os.X_OK), f"{script_path} must be executable"
        syn = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True, check=False)
        assert syn.returncode == 0, syn.stderr

    g00_body = tb_g00.read_text(encoding="utf-8")
    tunnel_body = tb_tunnel.read_text(encoding="utf-8")
    forbidden_public_flag = "--bind" + "_all"
    assert forbidden_public_flag not in g00_body
    assert forbidden_public_flag not in tunnel_body
    assert "--host 127.0.0.1" in g00_body
    assert "SO_REUSEADDR" in g00_body
    assert "connect_ex" in g00_body
    assert "OMP_NUM_THREADS=1" in g00_body
    assert "--reload_interval" in g00_body
    assert 'images=8,scalars=1000' in g00_body
    assert "--load_fast=false" in g00_body
    assert "ssh -t" in tunnel_body
    assert "ExitOnForwardFailure=yes" in tunnel_body
    assert "ServerAliveInterval=60" in tunnel_body
    assert "127.0.0.1:" in tunnel_body

    # Prepare a mock TB_VENV with mock tensorboard executable + symlinked python
    mock_venv = tmp_path / "mock_tb_venv"
    (mock_venv / "bin").mkdir(parents=True)
    os.symlink(sys.executable, mock_venv / "bin" / "python")
    tb_record_json = tmp_path / "mock_tb_invocation.json"
    mock_tb_bin = mock_venv / "bin" / "tensorboard"
    mock_tb_bin.write_text(
        f"""#!{sys.executable}
import json, os, sys, time
from pathlib import Path

Path(os.environ["MOCK_TB_RECORD"]).write_text(
    json.dumps({{"argv": sys.argv[1:], "omp": os.environ.get("OMP_NUM_THREADS")}}),
    encoding="utf-8",
)
if os.environ.get("MOCK_TB_SLEEP") == "1":
    time.sleep(30.0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_tb_bin.chmod(mock_tb_bin.stat().st_mode | stat.S_IXUSR)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free_sock:
        free_sock.bind(("127.0.0.1", 0))
        free_port = int(free_sock.getsockname()[1])

    tb_logs_dir = tmp_path / "tb_logs"
    base_env = os.environ.copy()
    for scrub_key in (
        "COMMAND_MODE",
        "OBJECTIVE",
        "PSF_HEAD",
        "SHAPE_LOSS",
        "VERAN_PHASE_ANCHOR_WEIGHT",
        "VERAN_FOV_SMOOTH_WEIGHT",
        "FORCE_SWEEP",
        "EVAL_ONLY",
        "SOBOL_SUMMARY",
        "LR",
        "BETA1",
        "WEIGHT_DECAY",
        "BRANCH_FROM",
    ):
        base_env.pop(scrub_key, None)
    base_env.update(
        {
            "TB_VENV": str(mock_venv),
            "TB_ROOT": str(tb_logs_dir),
            "TB_REMOTE_PORT": str(free_port),
            "TB_RELOAD_SEC": "30",
            "TB_MAX_HOURS": "2",
            "TB_PYTHON": sys.executable,
            "MOCK_TB_RECORD": str(tb_record_json),
        }
    )

    # 2a. Clean launch passes exact loopback & memory-bounded flags with OMP_NUM_THREADS=1
    res_ok = subprocess.run(
        ["bash", str(tb_g00)],
        env=base_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert res_ok.returncode == 0, f"STDOUT:\\n{res_ok.stdout}\\nSTDERR:\\n{res_ok.stderr}"
    recorded = json.loads(tb_record_json.read_text(encoding="utf-8"))
    assert recorded["omp"] == "1"
    assert recorded["argv"] == [
        "--logdir",
        str(tb_logs_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(free_port),
        "--reload_interval",
        "30",
        "--samples_per_plugin",
        "images=8,scalars=1000",
        "--load_fast=false",
    ]

    # 2b. Loopback port collision (active listener) fails fast BEFORE launching tensorboard,
    #     whereas a closed TIME_WAIT socket after client disconnect is NOT falsely rejected!
    collision_json = tmp_path / "collision_should_not_exist.json"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held_sock:
        held_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        held_sock.bind(("127.0.0.1", 0))
        held_sock.listen(1)
        held_port = int(held_sock.getsockname()[1])
        coll_env = dict(base_env)
        coll_env["TB_REMOTE_PORT"] = str(held_port)
        coll_env["MOCK_TB_RECORD"] = str(collision_json)
        res_coll = subprocess.run(
            ["bash", str(tb_g00)],
            env=coll_env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    assert res_coll.returncode == 98
    assert "already in use" in res_coll.stderr
    assert not collision_json.exists()

    tw_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tw_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    tw_srv.bind(("127.0.0.1", 0))
    tw_srv.listen(1)
    tw_port = int(tw_srv.getsockname()[1])
    try:
        with socket.create_connection(("127.0.0.1", tw_port), timeout=0.5) as tw_cli:
            tw_conn, _ = tw_srv.accept()
            # Server closes first so 127.0.0.1:tw_port enters kernel TIME_WAIT!
            tw_conn.close()
            tw_srv.close()
            tw_cli.close()
    except OSError:
        tw_srv.close()

    tw_record_json = tmp_path / "tw_tb_invocation.json"
    tw_env = dict(base_env)
    tw_env["TB_REMOTE_PORT"] = str(tw_port)
    tw_env["MOCK_TB_RECORD"] = str(tw_record_json)
    res_tw = subprocess.run(
        ["bash", str(tb_g00)],
        env=tw_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert res_tw.returncode == 0, f"TIME_WAIT port falsely rejected: {res_tw.stderr}"
    assert tw_record_json.is_file()

    # 2c. Portable TB_MAX_HOURS timeout reaps sleeping tensorboard with exit code 124
    #     both with system PATH AND with timeout binary stripped (exercising Python fallback)!
    no_timeout_bin = tmp_path / "no_timeout_bin"
    no_timeout_bin.mkdir()
    for tool_name in ("bash", "mkdir", "dirname"):
        resolved = shutil.which(tool_name)
        if resolved is not None:
            os.symlink(resolved, no_timeout_bin / tool_name)

    for path_override in (base_env.get("PATH", ""), str(no_timeout_bin)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_to:
            s_to.bind(("127.0.0.1", 0))
            to_port = int(s_to.getsockname()[1])
        to_record = tmp_path / f"to_rec_{to_port}.json"
        to_env = dict(base_env)
        to_env.update(
            {
                "PATH": path_override,
                "TB_REMOTE_PORT": str(to_port),
                "TB_MAX_HOURS": "0.0001",
                "MOCK_TB_SLEEP": "1",
                "MOCK_TB_RECORD": str(to_record),
            }
        )
        bash_exe = shutil.which("bash") or "/bin/bash"
        res_to = subprocess.run(
            [bash_exe, str(tb_g00)],
            env=to_env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert res_to.returncode == 124, f"Expected timeout rc=124, got {res_to.returncode}: {res_to.stderr}"
        assert to_record.is_file()

    # 2d. Verify slurm/tb_tunnel.sh SSH command-line flags via mock ssh executable
    mock_ssh_dir = tmp_path / "mock_ssh_bin"
    mock_ssh_dir.mkdir()
    ssh_record = tmp_path / "mock_ssh_record.json"
    mock_ssh = mock_ssh_dir / "ssh"
    mock_ssh.write_text(
        f"""#!{sys.executable}
import json, os, sys
from pathlib import Path

Path(os.environ["MOCK_SSH_RECORD"]).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_ssh.chmod(mock_ssh.stat().st_mode | stat.S_IXUSR)
    tunnel_env = os.environ.copy()
    tunnel_env["PATH"] = f"{mock_ssh_dir}{os.pathsep}{tunnel_env.get('PATH', '')}"
    tunnel_env["CFCA_USER"] = "researcher"
    tunnel_env["MOCK_SSH_RECORD"] = str(ssh_record)
    res_tun = subprocess.run(
        ["bash", str(tb_tunnel)],
        env=tunnel_env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert res_tun.returncode == 0, res_tun.stderr
    ssh_argv = json.loads(ssh_record.read_text(encoding="utf-8"))
    assert "-t" in ssh_argv
    assert "ExitOnForwardFailure=yes" in ssh_argv
    assert "ServerAliveInterval=60" in ssh_argv
    assert "6006:127.0.0.1:16006" in ssh_argv
    assert "researcher@g00.cfca.nao.ac.jp" in ssh_argv
    assert "tb_g00.sh" in ssh_argv[-1]


def test_cli_psf_head_filter_curve_profile_and_slurm_ablation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --psf-head scoping, --filter-curve parsing, veran_otf profile JSON, and Slurm PSF_HEAD paths."""
    import json
    from ultimate_project.cli import main, parse_args

    repo_root = Path(__file__).resolve().parents[1]
    untracked_sentinels = [repo_root / p for p in ("dev.py", "presentation", "paper_companion", "slurm")]
    mtimes_before = {p: p.stat().st_mtime_ns for p in untracked_sentinels if p.exists()}

    # 1. --psf-head is accepted with default pixel_softmax on train/profile/lr-range/sobol-sweep
    for argv, expected_head in (
        (["psfr", "train", "train.csv", "--checkpoint", str(tmp_path / "m.pt")], "pixel_softmax"),
        (["psfr", "train", "train.csv", "--checkpoint", str(tmp_path / "m.pt"), "--psf-head", "veran_otf"], "veran_otf"),
        (["psfr", "train", "train.csv", "--checkpoint", str(tmp_path / "m.pt"), "--psf-head", "unified_otf"], "unified_otf"),
        (["psfr", "profile", "--cpu-smoke"], "pixel_softmax"),
        (["psfr", "profile", "--cpu-smoke", "--psf-head", "veran_otf"], "veran_otf"),
        (["psfr", "profile", "--cpu-smoke", "--psf-head", "unified_otf"], "unified_otf"),
        (["psfr", "lr-range", "train.csv"], "pixel_softmax"),
        (["psfr", "lr-range", "train.csv", "--objective", "supervised", "--psf-head", "veran_otf"], "veran_otf"),
        (["psfr", "lr-range", "train.csv", "--objective", "supervised", "--psf-head", "unified_otf"], "unified_otf"),
        (["psfr", "sobol-sweep", "train.csv", "--val-manifest", "val.csv"], "pixel_softmax"),
        (
            ["psfr", "sobol-sweep", "train.csv", "--val-manifest", "val.csv", "--objective", "supervised", "--psf-head", "veran_otf"],
            "veran_otf",
        ),
        (
            ["psfr", "sobol-sweep", "train.csv", "--val-manifest", "val.csv", "--objective", "supervised", "--psf-head", "unified_otf"],
            "unified_otf",
        ),
    ):
        parsed = parse_args(argv)
        assert parsed.psf_head == expected_head

    assert (
        parse_args(["psfr", "train", "train.csv", "--checkpoint", str(tmp_path / "m.pt"), "--psf-head", "unified_otf"])._psf_head_explicit
        is True
    )

    # Invalid --psf-head bogus rejected with SystemExit(2) across all 4 subcommands
    for bad_head_argv in (
        ["psfr", "train", "train.csv", "--checkpoint", str(tmp_path / "m.pt"), "--psf-head", "bogus"],
        ["psfr", "profile", "--cpu-smoke", "--psf-head", "bogus"],
        ["psfr", "lr-range", "train.csv", "--psf-head", "bogus"],
        ["psfr", "sobol-sweep", "train.csv", "--val-manifest", "val.csv", "--psf-head", "bogus"],
    ):
        with pytest.raises(SystemExit) as exc_bad:
            parse_args(bad_head_argv)
        assert exc_bad.value.code == 2

    # --psf-head MUST NOT be registered on pretrain, index, eval, calibrate-flux, probes, or render-paper
    for forbidden_argv in (
        ["psfr", "pretrain", "train.csv", "--subaperture-pitch-m", "0.25", "--checkpoint", str(tmp_path / "p.pt"), "--psf-head", "unified_otf"],
        ["psfr", "index", str(tmp_path), "--output-dir", str(tmp_path / "idx"), "--psf-head", "unified_otf"],
        ["psfr", "eval", "val.csv", "--check-gt-propagation", "--psf-head", "unified_otf"],
        ["psfr", "calibrate-flux", "val.csv", "--checkpoint", str(tmp_path / "p.pt"), "--psf-head", "unified_otf"],
        ["psfr", "probes", "--demo", "--output-dir", str(tmp_path / "pb"), "--psf-head", "unified_otf"],
        ["psfr", "render-paper", str(tmp_path / "pb"), "--output-dir", str(tmp_path / "figs"), "--psf-head", "unified_otf"],
    ):
        with pytest.raises(SystemExit) as exc_forb:
            parse_args(forbidden_argv)
        assert exc_forb.value.code == 2

    # 2. --filter-curve parsing on psfr eval (single, repeatable, and empty-path rejection)
    ev_none = parse_args(["psfr", "eval", "val.csv", "--check-gt-propagation"])
    assert ev_none.filter_curve is None
    ev_multi = parse_args(
        [
            "psfr",
            "eval",
            "val.csv",
            "--check-gt-propagation",
            "--filter-curve",
            str(tmp_path / "f1.csv"),
            "--filter-curve",
            str(tmp_path / "f2.npz"),
        ]
    )
    assert ev_multi.filter_curve == [tmp_path / "f1.csv", tmp_path / "f2.npz"]
    with pytest.raises(SystemExit) as exc_empty_fc:
        parse_args(["psfr", "eval", "val.csv", "--check-gt-propagation", "--filter-curve", "   "])
    assert exc_empty_fc.value.code == 2

    # 3. Live psfr profile --cpu-smoke --psf-head {veran_otf, unified_otf} reports psf_head and illuminated_subapertures
    for head_choice in ("veran_otf", "unified_otf"):
        capsys.readouterr()
        rc = main(
            [
                "psfr",
                "profile",
                "--cpu-smoke",
                "--psf-head",
                head_choice,
                "--dim",
                "24",
                "--decoder-dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--steps",
                "1",
                "--consistency",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["psf_head"] == head_choice
        assert payload["illuminated_subapertures"] == 16
        assert payload["consistency"] is True
        assert payload["last_loss"] > 0.0
        assert payload["last_muon_grad_norm"] > 0.0
        assert payload["last_adamw_grad_norm"] > 0.0

    # 4. Verify gitignored slurm/ PSF_HEAD collision-free suffix logic when present
    slurm_dir = repo_root / "slurm"
    if slurm_dir.is_dir():
        for fname in ("01_profile.slurm", "02_lr_range.slurm", "03_sobol_sweep.slurm", "03b_sobol_summary.slurm", "05_train.slurm"):
            body = (slurm_dir / fname).read_text(encoding="utf-8")
            assert 'PSF_HEAD="${PSF_HEAD:-pixel_softmax}"' in body
            if fname != "03b_sobol_summary.slurm":
                assert '--psf-head "${PSF_HEAD}"' in body

    # 5. Verify untracked/gitignored repo-root paths were never mutated by CLI invocation
    for p, prev_mtime in mtimes_before.items():
        assert p.stat().st_mtime_ns == prev_mtime


def test_psfr_shape_loss_and_veran_parity_cli_flags(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify --shape-loss/--psf-shape-loss Bregman choices and Veran parity regularizer CLI flags."""
    import json

    # 1. Both --shape-loss and --psf-shape-loss work across train, profile, lr-range, sobol-sweep
    for loss_name in ("hellinger", "mse", "sg_chi2", "poisson_kl"):
        for flag in ("--shape-loss", "--psf-shape-loss"):
            ns_tr = parse_args(["psfr", "train", "train.csv", "--checkpoint", "ckpt.pt", flag, loss_name])
            assert ns_tr.psf_shape_loss == loss_name
            assert ns_tr._psf_head_explicit is False

            ns_pr = parse_args(["psfr", "profile", "--cpu-smoke", flag, loss_name])
            assert ns_pr.psf_shape_loss == loss_name

            ns_lr = parse_args(["psfr", "lr-range", "train.csv", "--objective", "supervised", flag, loss_name])
            assert ns_lr.psf_shape_loss == loss_name

            ns_sb = parse_args(
                [
                    "psfr",
                    "sobol-sweep",
                    "train.csv",
                    "--val-manifest",
                    "val.csv",
                    "--objective",
                    "supervised",
                    flag,
                    loss_name,
                ]
            )
            assert ns_sb.psf_shape_loss == loss_name

    # Invalid shape loss rejected
    for argv in (
        ["psfr", "train", "train.csv", "--checkpoint", "ckpt.pt", "--shape-loss", "l1"],
        ["psfr", "profile", "--cpu-smoke", "--psf-shape-loss", "l1"],
    ):
        with pytest.raises(SystemExit) as exc_bad_loss:
            parse_args(argv)
        assert exc_bad_loss.value.code == 2

    # 2. --psf-head explicit tracking and Veran parity weights on psfr train
    ns_exp_pix = parse_args(["psfr", "train", "train.csv", "--checkpoint", "ckpt.pt", "--psf-head", "pixel_softmax"])
    assert ns_exp_pix.psf_head == "pixel_softmax"
    assert ns_exp_pix._psf_head_explicit is True

    ns_exp_veran = parse_args(
        [
            "psfr",
            "train",
            "train.csv",
            "--checkpoint",
            "ckpt.pt",
            "--psf-head",
            "veran_otf",
            "--veran-phase-anchor-weight",
            "0.05",
            "--veran-fov-smooth-weight",
            "0.02",
        ]
    )
    assert ns_exp_veran.psf_head == "veran_otf"
    assert ns_exp_veran._psf_head_explicit is True
    assert ns_exp_veran.veran_phase_anchor_weight == pytest.approx(0.05)
    assert ns_exp_veran.veran_fov_smooth_weight == pytest.approx(0.02)

    ns_def = parse_args(["psfr", "train", "train.csv", "--checkpoint", "ckpt.pt"])
    assert ns_def.veran_phase_anchor_weight == 0.0
    assert ns_def.veran_fov_smooth_weight == 0.0

    ns_lr_def = parse_args(["psfr", "lr-range", "train.csv"])
    assert ns_lr_def.veran_phase_anchor_weight == 0.0
    assert ns_lr_def.veran_fov_smooth_weight == 0.0

    ns_lr_veran = parse_args(
        [
            "psfr",
            "lr-range",
            "train.csv",
            "--psf-head",
            "veran_otf",
            "--veran-phase-anchor-weight",
            "0.05",
            "--veran-fov-smooth-weight",
            "0.01",
        ]
    )
    assert ns_lr_veran.veran_phase_anchor_weight == pytest.approx(0.05)
    assert ns_lr_veran.veran_fov_smooth_weight == pytest.approx(0.01)

    ns_sb_def = parse_args(["psfr", "sobol-sweep", "train.csv", "--val-manifest", "val.csv"])
    assert ns_sb_def.veran_phase_anchor_weight == 0.0
    assert ns_sb_def.veran_fov_smooth_weight == 0.0

    ns_sb_veran = parse_args(
        [
            "psfr",
            "sobol-sweep",
            "train.csv",
            "--val-manifest",
            "val.csv",
            "--psf-head",
            "veran_otf",
            "--shape-loss",
            "sg_chi2",
            "--veran-phase-anchor-weight",
            "0.05",
            "--veran-fov-smooth-weight",
            "0.01",
        ]
    )
    assert ns_sb_veran.veran_phase_anchor_weight == pytest.approx(0.05)
    assert ns_sb_veran.veran_fov_smooth_weight == pytest.approx(0.01)

    for forbidden_parity_argv in (
        ["psfr", "pretrain", "train.csv", "--subaperture-pitch-m", "0.25", "--checkpoint", "p.pt", "--veran-phase-anchor-weight", "0.05"],
        ["psfr", "profile", "--cpu-smoke", "--veran-phase-anchor-weight", "0.05"],
        ["psfr", "eval", "val.csv", "--check-gt-propagation", "--veran-fov-smooth-weight", "0.01"],
        ["psfr", "probes", "--demo", "--veran-phase-anchor-weight", "0.05"],
    ):
        with pytest.raises(SystemExit) as exc_forb_p:
            parse_args(forbidden_parity_argv)
        assert exc_forb_p.value.code == 2

    for bad_parity_argv in (
        ["psfr", "train", "train.csv", "--checkpoint", "ckpt.pt", "--veran-phase-anchor-weight", "-0.01"],
        ["psfr", "train", "train.csv", "--checkpoint", "ckpt.pt", "--veran-fov-smooth-weight", "-0.1"],
        ["psfr", "train", "train.csv", "--checkpoint", "ckpt.pt", "--veran-phase-anchor-weight", "nan"],
        ["psfr", "train", "train.csv", "--checkpoint", "ckpt.pt", "--veran-fov-smooth-weight", "inf"],
    ):
        with pytest.raises(SystemExit) as exc_bad_p:
            parse_args(bad_parity_argv)
        assert exc_bad_p.value.code == 2

    # 3. Live psfr profile --cpu-smoke exercises both Bregman shape losses end-to-end
    for loss_name in ("sg_chi2", "poisson_kl"):
        rc = main(
            [
                "psfr",
                "profile",
                "--cpu-smoke",
                "--psf-head",
                "veran_otf",
                "--shape-loss",
                loss_name,
                "--dim",
                "16",
                "--heads",
                "2",
                "--encoder-pairs",
                "1",
                "--phase-depth",
                "1",
                "--psf-depth",
                "1",
                "--steps",
                "1",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["psf_shape_loss"] == loss_name
        assert payload["otf_frame_chunk"] == 4
        assert payload["last_loss"] > 0.0


def test_psfr_eval_num_workers_cli_and_dependency_isolation(tmp_path: Path) -> None:
    """Verify --num-workers on psfr eval, --help output, optional dependency isolation, and untracked path safety."""
    import json

    repo_root = Path(__file__).resolve().parent.parent
    protected_paths = [
        repo_root / name
        for name in ("dev.py", "slurm", "output", "__marimo__", ".agents", "presentation", "paper_companion")
        if (repo_root / name).exists()
    ]
    mtimes_before = {p: p.stat().st_mtime_ns for p in protected_paths}

    # 1. Argument parsing & negative rejection
    ns_def = parse_args(["psfr", "eval", "val.csv", "--check-gt-propagation"])
    assert ns_def.num_workers is None
    assert parse_args(["psfr", "eval", "val.csv", "--check-gt-propagation", "--num-workers", "0"]).num_workers == 0
    assert parse_args(["psfr", "eval", "val.csv", "--check-gt-propagation", "--num-workers", "2"]).num_workers == 2
    with pytest.raises(SystemExit) as exc_neg:
        parse_args(["psfr", "eval", "val.csv", "--check-gt-propagation", "--num-workers", "-1"])
    assert exc_neg.value.code == 2

    # 2. --help lists --num-workers
    proc_help = subprocess.run(
        [sys.executable, "-m", "ultimate_project", "psfr", "eval", "--help"],
        capture_output=True,
        text=True,
        check=True,
        env=subprocess_env_with_src(),
    )
    assert "--num-workers" in proc_help.stdout

    # 3. Direct run_psfr_eval validation rejects negative / bool num_workers
    from types import SimpleNamespace
    from ultimate_project.evaluation.psfr_eval import run_psfr_eval

    for bad_nw in (-1, True):
        with pytest.raises(ValueError, match="num-workers"):
            run_psfr_eval(
                SimpleNamespace(
                    manifest=tmp_path / "missing.csv",
                    checkpoint=None,
                    check_gt_propagation=True,
                    output_dir=tmp_path / "out",
                    num_workers=bad_nw,
                    device="cpu",
                )
            )

    # 4. Isolated subprocess execution without marimo, imageio-ffmpeg, webdataset, poppy, or tensorboard
    exp_dir = tmp_path / "iso_exp"
    exp_dir.mkdir()
    pupil = np.zeros((32, 32), dtype=np.float32)
    pupil[8:24, 8:24] = 1.0
    np.save(exp_dir / "pupil.npy", pupil)
    phase = np.zeros((2, 32, 32), dtype=np.float32)
    np.save(exp_dir / "residual_phase.npy", phase)
    np.save(exp_dir / "field_ids.npy", np.array([-1], dtype=np.int64))
    np.save(exp_dir / "field_xy_arcsec.npy", np.array([[0.0, 0.0]], dtype=np.float32))
    stamp = np.full((1, 8, 8), 2.0 / 64.0, dtype=np.float32)
    np.save(exp_dir / "psf_j.npy", stamp)
    np.save(exp_dir / "psf_k.npy", stamp)
    (exp_dir / "meta.json").write_text(
        json.dumps({"run_id": "iso_run", "n_frames": 2, "phase_wavelength_nm": 1250.0, "phase_unit": "rad"}),
        encoding="utf-8",
    )
    val_csv = tmp_path / "val.csv"
    val_csv.write_text(f"exposure_dir\n{exp_dir}\n", encoding="utf-8")
    out_dir = tmp_path / "iso_out"

    script = (
        "import sys\n"
        "for mod in ('marimo', 'imageio', 'imageio_ffmpeg', 'webdataset', 'poppy', 'tensorboard'):\n"
        "    sys.modules[mod] = None\n"
        "from ultimate_project.cli import main\n"
        f"rc = main(['psfr', 'eval', {str(val_csv)!r}, '--check-gt-propagation', '--num-workers', '0', "
        f"'--patch-grid', '4', '--output-dir', {str(out_dir)!r}, '--device', 'cpu'])\n"
        "assert rc == 0\n"
    )
    proc_iso = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, env=subprocess_env_with_src()
    )
    assert "[psfr eval] window 1/1 (100.0%)" in proc_iso.stdout
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "metrics.npz").is_file()

    # 5. Untracked/gitignored repo-root paths remain unmodified
    for p, prev_mtime in mtimes_before.items():
        assert p.stat().st_mtime_ns == prev_mtime


def test_psfr_calibrate_flux_cli_parsing_and_dependency_isolation(tmp_path: Path) -> None:
    """Verify psfr calibrate-flux CLI flags/errors, optional dependency isolation, and sentinel mtime safety."""
    import json
    from dataclasses import asdict
    from ultimate_project.models import ExposureConfig, PSFReconstructionTransformer

    repo_root = Path(__file__).resolve().parent.parent
    protected_paths = [
        repo_root / name
        for name in ("dev.py", "slurm", "output", "__marimo__", ".agents", "presentation", "paper_companion")
        if (repo_root / name).exists()
    ]
    mtimes_before = {p: p.stat().st_mtime_ns for p in protected_paths}

    manifest = tmp_path / "train.csv"
    ckpt = tmp_path / "model.pt"
    out_ckpt = tmp_path / "model_cal.pt"

    # 1. Defaults and explicit flag parsing
    ns_def = parse_args(["psfr", "calibrate-flux", str(manifest), "--checkpoint", str(ckpt)])
    assert ns_def.command == "psfr"
    assert ns_def.psfr_command == "calibrate-flux"
    assert ns_def.manifest == manifest
    assert ns_def.checkpoint == ckpt
    assert ns_def.output is None
    assert ns_def.include_companions is False
    assert ns_def.max_exposures == 256
    assert ns_def.num_fields == 64
    assert ns_def.chromatic_anchors == 8
    assert ns_def.ridge == pytest.approx(1e-3)
    assert ns_def.num_workers == 0
    assert ns_def.frame_chunk == 25
    assert ns_def.device is None
    assert ns_def.seed == 0

    ns_custom = parse_args(
        [
            "psfr",
            "calibrate-flux",
            str(manifest),
            "--checkpoint",
            str(ckpt),
            "--output",
            str(out_ckpt),
            "--max-exposures",
            "16",
            "--num-fields",
            "8",
            "--chromatic-anchors",
            "4",
            "--ridge",
            "5e-4",
            "--num-workers",
            "2",
            "--frame-chunk",
            "10",
            "--device",
            "cpu",
            "--seed",
            "7",
        ]
    )
    assert ns_custom.output == out_ckpt
    assert ns_custom.max_exposures == 16
    assert ns_custom.num_fields == 8
    assert ns_custom.chromatic_anchors == 4
    assert ns_custom.ridge == pytest.approx(5e-4)
    assert ns_custom.num_workers == 2
    assert ns_custom.frame_chunk == 10
    assert ns_custom.device == "cpu"
    assert ns_custom.seed == 7

    ns_comp = parse_args(
        ["psfr", "calibrate-flux", str(manifest), "--checkpoint", str(ckpt), "--include-companions"]
    )
    assert ns_comp.include_companions is True

    # 2. Invalid argument combinations & ranges fail with exit code 2
    for bad_argv in (
        ["psfr", "calibrate-flux", str(manifest)],  # missing --checkpoint
        ["psfr", "calibrate-flux", str(manifest), "--checkpoint", str(ckpt), "--output", str(out_ckpt), "--include-companions"],
        ["psfr", "calibrate-flux", str(manifest), "--checkpoint", str(ckpt), "--output", "   "],
        ["psfr", "calibrate-flux", str(manifest), "--checkpoint", str(ckpt), "--max-exposures", "0"],
        ["psfr", "calibrate-flux", str(manifest), "--checkpoint", str(ckpt), "--num-fields", "0"],
        ["psfr", "calibrate-flux", str(manifest), "--checkpoint", str(ckpt), "--chromatic-anchors", "-1"],
        ["psfr", "calibrate-flux", str(manifest), "--checkpoint", str(ckpt), "--ridge", "-0.1"],
        ["psfr", "calibrate-flux", str(manifest), "--checkpoint", str(ckpt), "--ridge", "nan"],
        ["psfr", "calibrate-flux", str(manifest), "--checkpoint", str(ckpt), "--num-workers", "-1"],
        ["psfr", "calibrate-flux", str(manifest), "--checkpoint", str(ckpt), "--frame-chunk", "0"],
    ):
        with pytest.raises(SystemExit) as exc_bad:
            parse_args(bad_argv)
        assert exc_bad.value.code == 2

    # 3. --help documents calibrate-flux flags
    proc_help = subprocess.run(
        [sys.executable, "-m", "ultimate_project", "psfr", "calibrate-flux", "--help"],
        capture_output=True,
        text=True,
        check=True,
        env=subprocess_env_with_src(),
    )
    for flag in ("--checkpoint", "--output", "--include-companions", "--chromatic-anchors", "--ridge"):
        assert flag in proc_help.stdout

    # 4. Isolated subprocess execution without marimo, imageio-ffmpeg, webdataset, poppy, or tensorboard
    exp_dir = tmp_path / "cal_exp0"
    exp_dir.mkdir()
    pupil = np.zeros((32, 32), dtype=np.float32)
    pupil[8:24, 8:24] = 1.0
    t_steps = 3
    step_ns = 2_000_000
    ticks = np.arange(t_steps, dtype=np.int64) * step_ns + 10 * step_ns
    np.save(exp_dir / "pupil.npy", pupil)
    np.save(exp_dir / "shwfs_frames.npy", np.ones((t_steps, 28, 28), dtype=np.float32) * 5.0)
    np.save(exp_dir / "dm_commands.npy", np.zeros((t_steps, 6), dtype=np.float32))
    np.save(exp_dir / "time_ticks.npy", ticks)
    np.save(exp_dir / "dm_command_time_ticks.npy", ticks - step_ns)
    np.save(exp_dir / "residual_phase.npy", np.zeros((t_steps, 32, 32), dtype=np.float32))
    np.save(exp_dir / "field_ids.npy", np.array([-1, 0], dtype=np.int64))
    np.save(exp_dir / "field_xy_arcsec.npy", np.array([[0.0, 0.0], [5.0, -5.0]], dtype=np.float32))
    stamp_j = np.full((2, 8, 8), 0.94 / 64.0, dtype=np.float32)
    stamp_k = np.full((2, 8, 8), 0.96 / 64.0, dtype=np.float32)
    np.save(exp_dir / "psf_j.npy", stamp_j)
    np.save(exp_dir / "psf_k.npy", stamp_k)
    (exp_dir / "meta.json").write_text(
        json.dumps(
            {
                "run_id": "cal_iso_run",
                "sample_kind": "training",
                "n_frames": t_steps,
                "applied_command_delay_steps": 1,
                "bands_nm": [1250.0, 2200.0],
                "phase_wavelength_nm": 1250.0,
                "phase_unit": "rad",
            }
        ),
        encoding="utf-8",
    )
    manifest.write_text(f"exposure_dir\n{exp_dir}\n", encoding="utf-8")

    cfg = ExposureConfig(
        frame_size=28,
        patch_grid=4,
        modes=6,
        command_tokens=3,
        dim=16,
        heads=2,
        encoder_pairs=1,
        phase_depth=1,
        psf_depth=1,
        frame_chunk=3,
        stamp=8,
        fft_size=64,
        psf_head="pixel_softmax",
    )
    mdl = PSFReconstructionTransformer(pupil, cfg)
    with torch.no_grad():
        mdl.psf_decoder.flux.bias.fill_(-4.5)
    torch.save(
        {
            "model": mdl.state_dict(),
            "settings": {
                "config": asdict(cfg),
                "command_mode": "real",
                "cadence_s": 0.002,
                "command_delay_steps": 1,
                "telemetry_features": {},
                "encoder_lr_scale": 1.0,
            },
            "schedule": {"name": "wsd"},
        },
        ckpt,
    )

    script = (
        "import sys\n"
        "for mod in ('marimo', 'imageio', 'imageio_ffmpeg', 'webdataset', 'poppy', 'tensorboard'):\n"
        "    sys.modules[mod] = None\n"
        "from ultimate_project.cli import main\n"
        f"rc = main(['psfr', 'calibrate-flux', {str(manifest)!r}, '--checkpoint', {str(ckpt)!r}, "
        f"'--output', {str(out_ckpt)!r}, '--num-fields', '2', '--chromatic-anchors', '4', '--device', 'cpu'])\n"
        "assert rc == 0\n"
    )
    proc_iso = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, env=subprocess_env_with_src()
    )
    assert "[psfr calibrate-flux]" in proc_iso.stdout
    assert out_ckpt.is_file()

    # 5. Untracked/gitignored repo-root paths remain unmodified
    for p, prev_mtime in mtimes_before.items():
        assert p.stat().st_mtime_ns == prev_mtime

def test_cli_module_type_hints_resolve_without_name_error() -> None:
    """typing.get_type_hints resolves every annotated callable and Action method defined in ultimate_project.cli."""
    import inspect
    import typing

    import ultimate_project.cli as cli_mod

    checked = 0
    for name, obj in vars(cli_mod).items():
        if getattr(obj, "__module__", None) != cli_mod.__name__:
            continue
        if inspect.isfunction(obj):
            typing.get_type_hints(obj)
            checked += 1
        elif inspect.isclass(obj):
            typing.get_type_hints(obj)
            for meth_name, meth in vars(obj).items():
                if inspect.isfunction(meth):
                    typing.get_type_hints(meth)
                    checked += 1
    assert checked >= 5
    for entry in (cli_mod.main, cli_mod.parse_args, cli_mod.build_parser, cli_mod._TrackExplicitAction.__call__):
        hints = typing.get_type_hints(entry)
        assert "return" in hints


_PSFR_PRE = ["psfr", "pretrain", "{tmp}/train.csv", "--checkpoint", "{tmp}/new_pre.pt", "--subaperture-pitch-m", "0.25"]
_PSFR_PRE_EVAL = ["psfr", "pretrain", "--eval-only", "--checkpoint", "{ckpt}", "--val-manifest", "{tmp}/val.csv"]
_PSFR_TRAIN = ["psfr", "train", "{tmp}/train.csv", "--checkpoint", "{tmp}/new_sup.pt"]
_PSFR_LR = ["psfr", "lr-range", "{tmp}/train.csv", "--subaperture-pitch-m", "0.25"]
_PSFR_SOBOL = ["psfr", "sobol-sweep", "{tmp}/train.csv", "--val-manifest", "{tmp}/val.csv", "--subaperture-pitch-m", "0.25"]
_PSFR_CAL = ["psfr", "calibrate-flux", "{tmp}/val.csv", "--checkpoint", "{ckpt}"]
_PSFR_EVAL = ["psfr", "eval", "{tmp}/val.csv", "--checkpoint", "{ckpt}"]

PSFR_REJECTION_TABLE: list[tuple[list[str], str]] = [
    # psfr index
    (["psfr", "index", "{tmp}/obs", "--cadence-s", "0"], "--cadence-s must be positive"),
    (["psfr", "index", "{tmp}/obs", "--cadence-s", "nan"], "--cadence-s must be positive"),
    (["psfr", "index", "{tmp}/obs", "--command-delay-steps", "-1"], "--command-delay-steps must be nonnegative"),
    (["psfr", "index", "{tmp}/obs", "--modes", "0"], "--modes must be positive"),
    (["psfr", "index", "{tmp}/obs", "--num-workers", "0"], "--num-workers must be positive"),
    # psfr pretrain (training mode)
    ([*_PSFR_PRE, "--cadence-s", "0"], "--cadence-s must be finite and positive"),
    ([*_PSFR_PRE, "--cadence-s", "nan"], "--cadence-s must be finite and positive"),
    ([*_PSFR_PRE, "--max-wind-mps", "-3"], "--max-wind-mps must be finite and nonnegative"),
    ([*_PSFR_PRE, "--max-wind-mps", "inf"], "--max-wind-mps must be finite and nonnegative"),
    ([*_PSFR_PRE, "--eval-output-dir", "{tmp}/eo"], "--eval-output-dir requires --eval-only"),
    (["psfr", "pretrain", "--checkpoint", "{tmp}/new_pre.pt", "--subaperture-pitch-m", "0.25"], "manifest is required unless --eval-only"),
    (["psfr", "pretrain", "{tmp}/train.csv", "--checkpoint", "{tmp}/new_pre.pt"], "--subaperture-pitch-m is required"),
    (["psfr", "pretrain", "{tmp}/train.csv", "--checkpoint", "{tmp}/new_pre.pt", "--subaperture-pitch-m", "0"], "--subaperture-pitch-m must be positive"),
    ([*_PSFR_PRE, "--epochs", "0"], "epochs and max-targets must be positive"),
    ([*_PSFR_PRE, "--max-targets", "0"], "epochs and max-targets must be positive"),
    ([*_PSFR_PRE, "--command-delay-steps", "-1"], "command-delay-steps must be nonnegative"),
    ([*_PSFR_PRE, "--mask-fraction", "1.0"], "Use 0 < mask-fraction < 1"),
    ([*_PSFR_PRE, "--grad-accum", "0"], "grad-accum must be positive"),
    ([*_PSFR_PRE, "--frame-chunk", "0"], "frame-chunk must be positive"),
    ([*_PSFR_PRE, "--num-registers", "0"], "num-registers must be positive"),
    ([*_PSFR_PRE, "--num-workers", "-1"], "num-workers must be nonnegative"),
    ([*_PSFR_PRE, "--val-windows-per-obs", "0"], "val-windows-per-obs must be positive"),
    ([*_PSFR_PRE, "--save-every-steps", "-1"], "save-every-steps must be nonnegative"),
    ([*_PSFR_PRE, "--val-every-steps", "-1"], "val-every-steps must be nonnegative"),
    ([*_PSFR_PRE, "--max-steps", "0"], "max-steps must be positive"),
    ([*_PSFR_PRE, "--beta1", "1.0"], "beta1 must be in (0, 1)"),
    ([*_PSFR_PRE, "--muon-momentum", "1.0"], "muon-momentum must be in (0, 1)"),
    ([*_PSFR_PRE, "--weight-decay", "-1"], "weight-decay must be nonnegative"),
    ([*_PSFR_PRE, "--clip-grad", "-1"], "clip-grad must be nonnegative"),
    ([*_PSFR_PRE, "--telemetry-source", "dm"], "Telemetry source names must be distinct identifiers"),
    ([*_PSFR_PRE, "--dim", "18", "--heads", "2"], "divisible by 4 * heads"),
    # psfr pretrain --eval-only
    ([*_PSFR_PRE_EVAL, "--resume"], "--eval-only and --resume are mutually exclusive"),
    (["psfr", "pretrain", "--eval-only", "--checkpoint", "{ckpt}"], "--val-manifest is required with --eval-only"),
    (["psfr", "pretrain", "--eval-only", "--checkpoint", "{tmp}/missing.pt", "--val-manifest", "{tmp}/val.csv"], "--eval-only requires an existing --checkpoint"),
    ([*_PSFR_PRE_EVAL, "--frame-chunk", "0"], "frame-chunk must be positive"),
    ([*_PSFR_PRE_EVAL, "--val-windows-per-obs", "0"], "val-windows-per-obs must be positive"),
    ([*_PSFR_PRE_EVAL, "--subaperture-pitch-m", "0"], "subaperture-pitch-m must be positive"),
    ([*_PSFR_PRE_EVAL, "--num-workers", "-1"], "--num-workers must be nonnegative"),
    ([*_PSFR_PRE_EVAL, "--max-targets", "0"], "--max-targets must be positive"),
    ([*_PSFR_PRE_EVAL, "--telemetry-source", "dm"], "Telemetry source names must be distinct identifiers"),
    ([*_PSFR_PRE_EVAL, "--cadence-s", "-0.002"], "--cadence-s must be finite and positive"),
    ([*_PSFR_PRE_EVAL, "--max-wind-mps", "-1"], "--max-wind-mps must be finite and nonnegative"),
    # psfr train
    ([*_PSFR_TRAIN, "--pretrained-encoder", "{ckpt}", "--resume"], "--pretrained-encoder and --resume are mutually exclusive"),
    ([*_PSFR_TRAIN, "--resume", "--branch-from", "{ckpt}"], "--resume and --branch-from are mutually exclusive"),
    ([*_PSFR_TRAIN, "--branch-from", "{ckpt}", "--pretrained-encoder", "{ckpt}"], "--branch-from and --pretrained-encoder"),
    ([*_PSFR_TRAIN, "--epochs", "0"], "epochs must be positive"),
    ([*_PSFR_TRAIN, "--cadence-s", "0"], "cadence-s must be positive"),
    ([*_PSFR_TRAIN, "--command-delay-steps", "-1"], "command-delay-steps must be nonnegative"),
    ([*_PSFR_TRAIN, "--encoder-lr-scale", "0"], "encoder-lr-scale must be positive"),
    ([*_PSFR_TRAIN, "--freeze-encoder-epochs", "-1"], "freeze-encoder-epochs must be nonnegative"),
    ([*_PSFR_TRAIN, "--grad-accum", "0"], "grad-accum must be positive"),
    ([*_PSFR_TRAIN, "--frame-chunk", "0"], "frame-chunk must be positive"),
    ([*_PSFR_TRAIN, "--num-registers", "0"], "num-registers must be positive"),
    ([*_PSFR_TRAIN, "--query-chunk", "0"], "query-chunk must be positive"),
    ([*_PSFR_TRAIN, "--num-workers", "-1"], "num-workers must be nonnegative"),
    ([*_PSFR_TRAIN, "--val-windows-per-obs", "0"], "val-windows-per-obs must be positive"),
    ([*_PSFR_TRAIN, "--save-every-steps", "-1"], "save-every-steps must be nonnegative"),
    ([*_PSFR_TRAIN, "--val-every-steps", "-1"], "val-every-steps must be nonnegative"),
    ([*_PSFR_TRAIN, "--max-steps", "0"], "max-steps must be positive"),
    ([*_PSFR_TRAIN, "--beta1", "0"], "beta1 must be in (0, 1)"),
    ([*_PSFR_TRAIN, "--muon-momentum", "0"], "muon-momentum must be in (0, 1)"),
    ([*_PSFR_TRAIN, "--weight-decay", "-1"], "weight-decay must be nonnegative"),
    ([*_PSFR_TRAIN, "--clip-grad", "-1"], "clip-grad must be nonnegative"),
    (
        [*_PSFR_TRAIN, "--phase-weight", "0", "--shape-weight", "0", "--flux-weight", "0", "--consistency-weight", "0"],
        "Loss weights must be finite, nonnegative, and not all zero",
    ),
    ([*_PSFR_TRAIN, "--veran-phase-anchor-weight", "-1"], "--veran-phase-anchor-weight must be finite and nonnegative"),
    ([*_PSFR_TRAIN, "--veran-fov-smooth-weight", "nan"], "--veran-fov-smooth-weight must be finite and nonnegative"),
    ([*_PSFR_TRAIN, "--val-queries", "0"], "--val-queries must be a positive integer or 'all'"),
    ([*_PSFR_TRAIN, "--val-queries", "abc"], "--val-queries must be a positive integer or 'all'"),
    ([*_PSFR_TRAIN, "--telemetry-source", "spots"], "Telemetry source names must be distinct identifiers"),
    (["psfr", "train", "{tmp}/train.csv", "--checkpoint", "{ckpt}", "--branch-from", "{ckpt}"], "--branch-from requires a new --checkpoint"),
    (["psfr", "train", "{tmp}/train.csv", "--checkpoint", "{ckpt}"], "Checkpoint already exists"),
    # psfr profile
    (["psfr", "profile", "--cpu-smoke", "--steps", "0"], "--steps must be positive"),
    (["psfr", "profile", "--cpu-smoke", "--profile-frames", "101"], "--profile-frames must be between 1 and 100"),
    (["psfr", "profile", "--cpu-smoke", "--frame-chunk", "0"], "--frame-chunk must be positive"),
    (["psfr", "profile", "--cpu-smoke", "--num-registers", "0"], "--num-registers must be positive"),
    # psfr eval
    (["psfr", "eval", "{tmp}/val.csv"], "psfr eval requires --checkpoint unless --check-gt-propagation"),
    ([*_PSFR_EVAL, "--query-chunk", "0"], "--query-chunk must be positive"),
    ([*_PSFR_EVAL, "--frame-chunk", "0"], "--frame-chunk must be positive"),
    ([*_PSFR_EVAL, "--cadence-s", "0"], "--cadence-s must be positive"),
    ([*_PSFR_EVAL, "--command-delay-steps", "-1"], "--command-delay-steps must be nonnegative"),
    ([*_PSFR_EVAL, "--patch-grid", "0"], "--patch-grid must be positive"),
    ([*_PSFR_EVAL, "--diameter-m", "0"], "--diameter-m must be positive"),
    ([*_PSFR_EVAL, "--num-workers", "-1"], "--num-workers must be nonnegative"),
    # psfr calibrate-flux
    ([*_PSFR_CAL, "--output", "{tmp}/cal.pt", "--include-companions"], "--output and --include-companions are mutually exclusive"),
    ([*_PSFR_CAL, "--max-exposures", "0"], "--max-exposures must be >= 1"),
    ([*_PSFR_CAL, "--num-fields", "0"], "--num-fields must be >= 1"),
    ([*_PSFR_CAL, "--chromatic-anchors", "-1"], "--chromatic-anchors must be >= 0"),
    ([*_PSFR_CAL, "--ridge", "-1"], "--ridge must be finite and >= 0.0"),
    ([*_PSFR_CAL, "--num-workers", "-1"], "--num-workers must be >= 0"),
    ([*_PSFR_CAL, "--frame-chunk", "0"], "--frame-chunk must be >= 1"),
    ([*_PSFR_CAL, "--output", "{ckpt}"], "--output must differ from --checkpoint"),
    ([*_PSFR_CAL, "--output", "{tmp}/./ckpt.pt"], "--output must differ from --checkpoint"),
    # psfr probes
    (["psfr", "probes", "--checkpoint", "{ckpt}"], "psfr probes with --checkpoint requires --exposure-dir or --manifest"),
    (["psfr", "probes", "--demo", "--frame-chunk", "0"], "--frame-chunk must be positive"),
    (["psfr", "probes", "--demo", "--max-stack-windows", "0"], "--max-stack-windows must be positive"),
    (["psfr", "probes", "--demo", "--diameter-m", "0"], "--diameter-m must be positive"),
    (["psfr", "probes", "--demo", "--subaperture-pitch-m", "nan"], "--subaperture-pitch-m must be positive"),
    (["psfr", "probes", "--demo", "--max-wind-mps", "-1"], "--max-wind-mps must be nonnegative"),
    # psfr render-paper
    (["psfr", "render-paper", "{tmp}/bundle", "--dpi", "50"], "--dpi must be at least 72"),
    (["psfr", "render-paper", "{tmp}/bundle", "--fps", "0"], "--fps must be positive"),
    (["psfr", "render-paper", "{tmp}/bundle", "--video-dpi", "50"], "--video-dpi must be at least 72"),
    (["psfr", "render-paper", "{tmp}/bundle", "--max-video-frames", "0"], "--max-video-frames must be positive"),
    # psfr lr-range
    (["psfr", "lr-range", "{tmp}/train.csv", "--recompute-only"], "psfr lr-range --recompute-only cannot be combined"),
    (["psfr", "lr-range", "--recompute-only", "--lr-beta", "1.0"], "--lr-beta must be in (0, 1)"),
    (["psfr", "lr-range", "--subaperture-pitch-m", "0.25"], "psfr lr-range requires a training manifest CSV"),
    ([*_PSFR_LR, "--cadence-s", "0"], "--cadence-s must be positive"),
    ([*_PSFR_LR, "--command-delay-steps", "-1"], "--command-delay-steps must be nonnegative"),
    (["psfr", "lr-range", "{tmp}/train.csv", "--subaperture-pitch-m", "0"], "--subaperture-pitch-m must be positive"),
    ([*_PSFR_LR, "--mask-fraction", "0"], "Use 0 < mask-fraction < 1"),
    ([*_PSFR_LR, "--max-targets", "0"], "--max-targets must be positive"),
    ([*_PSFR_LR, "--grad-accum", "0"], "--grad-accum must be positive"),
    ([*_PSFR_LR, "--frame-chunk", "0"], "--frame-chunk must be positive"),
    ([*_PSFR_LR, "--query-chunk", "0"], "--query-chunk must be positive"),
    ([*_PSFR_LR, "--num-workers", "-1"], "--num-workers must be nonnegative"),
    ([*_PSFR_LR, "--val-windows-per-obs", "0"], "--val-windows-per-obs must be positive"),
    ([*_PSFR_LR, "--clip-grad", "-1"], "--clip-grad must be nonnegative"),
    ([*_PSFR_LR, "--encoder-lr-scale", "0"], "--encoder-lr-scale must be positive"),
    ([*_PSFR_LR, "--freeze-encoder-epochs", "-1"], "--freeze-encoder-epochs must be nonnegative"),
    ([*_PSFR_LR, "--muon-momentum", "1.0"], "--muon-momentum must be in (0, 1)"),
    ([*_PSFR_LR, "--diverge-factor", "1.0"], "--diverge-factor must be > 1.0"),
    ([*_PSFR_LR, "--val-every", "-1"], "--val-every must be nonnegative"),
    (
        [*_PSFR_LR, "--phase-weight", "0", "--shape-weight", "0", "--flux-weight", "0", "--consistency-weight", "0"],
        "Loss weights must be finite, nonnegative, and not all zero",
    ),
    ([*_PSFR_LR, "--val-queries", "-2"], "--val-queries must be a positive integer or 'all'"),
    ([*_PSFR_LR, "--val-queries", "abc"], "--val-queries must be a positive integer or 'all'"),
    ([*_PSFR_LR, "--telemetry-source", "dm"], "Telemetry source names must be distinct identifiers"),
    ([*_PSFR_LR, "--dim", "18", "--heads", "2"], "divisible by 4 * heads"),
    ([*_PSFR_LR, "--lr-min", "1e-2", "--lr-max", "1e-4"], "Expected finite 0 < --lr-min <= --lr-max"),
    ([*_PSFR_LR, "--lr-test-steps", "0"], "--lr-test-steps must be positive"),
    ([*_PSFR_LR, "--lr-beta", "1.0"], "--lr-beta must be in (0, 1)"),
    ([*_PSFR_LR, "--beta1", "1.0"], "--beta1 must be in (0, 1)"),
    ([*_PSFR_LR, "--weight-decay", "-1"], "--weight-decay must be nonnegative"),
    ([*_PSFR_LR, "--veran-phase-anchor-weight", "-0.01"], "--veran-phase-anchor-weight must be finite and nonnegative"),
    ([*_PSFR_LR, "--veran-phase-anchor-weight", "nan"], "--veran-phase-anchor-weight must be finite and nonnegative"),
    ([*_PSFR_LR, "--veran-fov-smooth-weight", "-1"], "--veran-fov-smooth-weight must be finite and nonnegative"),
    ([*_PSFR_LR, "--veran-fov-smooth-weight", "inf"], "--veran-fov-smooth-weight must be finite and nonnegative"),
    # psfr sobol-sweep
    (["psfr", "sobol-sweep", "--aggregate-only", "--trial-index", "0"], "--aggregate-only and --trial-index are mutually exclusive"),
    (["psfr", "sobol-sweep", "{tmp}/train.csv", "--subaperture-pitch-m", "0.25"], "psfr sobol-sweep requires --val-manifest"),
    ([*_PSFR_SOBOL, "--veran-phase-anchor-weight", "-0.05"], "--veran-phase-anchor-weight must be finite and nonnegative"),
    ([*_PSFR_SOBOL, "--veran-phase-anchor-weight", "inf"], "--veran-phase-anchor-weight must be finite and nonnegative"),
    ([*_PSFR_SOBOL, "--veran-fov-smooth-weight", "-0.01"], "--veran-fov-smooth-weight must be finite and nonnegative"),
    ([*_PSFR_SOBOL, "--veran-fov-smooth-weight", "nan"], "--veran-fov-smooth-weight must be finite and nonnegative"),
    ([*_PSFR_SOBOL, "--max-targets", "0"], "--max-targets must be positive"),
    ([*_PSFR_SOBOL, "--qr-draws", "0"], "--qr-draws must be positive"),
    ([*_PSFR_SOBOL, "--sweep-steps", "0"], "--sweep-steps must be positive"),
    ([*_PSFR_SOBOL, "--qr-draws", "4", "--trial-index", "4"], "--trial-index must satisfy 0 <= trial-index < qr-draws"),
    ([*_PSFR_SOBOL, "--qr-lr-min", "1e-4"], "Specify both --qr-lr-min and --qr-lr-max, or omit both"),
    ([*_PSFR_SOBOL, "--qr-lr-min", "1e-2", "--qr-lr-max", "1e-4"], "Expected finite 0 < --qr-lr-min <= --qr-lr-max"),
    ([*_PSFR_SOBOL, "--qr-beta1-min", "0.98", "--qr-beta1-max", "0.85"], "Expected 0 < --qr-beta1-min < --qr-beta1-max < 1"),
    (
        [*_PSFR_SOBOL, "--qr-weight-decay-min", "0.5", "--qr-weight-decay-max", "0.1"],
        "Expected finite 0 < --qr-weight-decay-min <= --qr-weight-decay-max",
    ),
    ([*_PSFR_SOBOL, "--warmup-fraction", "0.7", "--cooldown-fraction", "0.5"], "warmup_fraction + cooldown_fraction"),
]


@pytest.mark.parametrize(
    "argv_template, expected_substr",
    PSFR_REJECTION_TABLE,
    ids=[f"{i:03d}-{argv[1]}" for i, (argv, _msg) in enumerate(PSFR_REJECTION_TABLE)],
)
def test_psfr_parse_args_rejection_table_exit_code_and_stderr(
    argv_template: list[str],
    expected_substr: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every psfr post-parse rejection branch exits with SystemExit(2) and a descriptive stderr diagnostic."""
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"placeholder")
    argv = [tok.replace("{tmp}", str(tmp_path)).replace("{ckpt}", str(ckpt)) for tok in argv_template]
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_info:
        parse_args(argv)
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert expected_substr in err, f"argv={argv}\nstderr={err}"


def test_subaru_pupil_constants_single_source_of_truth() -> None:
    """SUBARU_DIAMETER_M and SUBARU_SECONDARY_M are imported from optics.pupil without numeric duplication."""
    import ultimate_project.optics as optics_pkg
    import ultimate_project.optics.pupil as pupil_mod
    import ultimate_project.visualization.psfr_probes as probes_mod

    assert optics_pkg.SUBARU_DIAMETER_M == pupil_mod.SUBARU_DIAMETER_M == probes_mod.SUBARU_DIAMETER_M
    assert optics_pkg.SUBARU_SECONDARY_M == pupil_mod.SUBARU_SECONDARY_M == probes_mod.SUBARU_SECONDARY_M
    optics_init_src = Path(optics_pkg.__file__).read_text(encoding="utf-8")
    probes_src = Path(probes_mod.__file__).read_text(encoding="utf-8")
    assert "7.92223" not in optics_init_src
    assert "2.59767" not in optics_init_src
    assert "2.59767" not in probes_src


def test_psfr_lr_range_and_sobol_sweep_veran_parity_slurm_scripts(tmp_path: Path) -> None:
    """Verify Slurm 02_lr_range, 03_sobol_sweep, and 05_train inline Sobol forwarding for Veran OTF."""
    import json
    import stat

    repo_root = Path(__file__).resolve().parents[1]
    slurm_dir = repo_root / "slurm"
    if not slurm_dir.is_dir():
        pytest.skip("gitignored slurm/ directory not present")

    mtimes_before = {p: p.stat().st_mtime_ns for p in sorted(slurm_dir.glob("*.slurm"))}

    lr_script = slurm_dir / "02_lr_range.slurm"
    sobol_script = slurm_dir / "03_sobol_sweep.slurm"
    train_script = slurm_dir / "05_train.slurm"

    lr_body = lr_script.read_text(encoding="utf-8")
    assert 'PSF_HEAD="${PSF_HEAD:-pixel_softmax}"' in lr_body
    assert 'SHAPE_LOSS="${SHAPE_LOSS:-hellinger}"' in lr_body
    assert '--psf-head "${PSF_HEAD}"' in lr_body
    assert '--shape-loss "${SHAPE_LOSS}"' in lr_body
    assert "sg_chi2" not in lr_body

    sobol_body = sobol_script.read_text(encoding="utf-8")
    assert 'VERAN_PHASE_ANCHOR_WEIGHT="0.05"' in sobol_body
    assert 'VERAN_PHASE_ANCHOR_WEIGHT="0.0"' in sobol_body
    assert 'VERAN_FOV_SMOOTH_WEIGHT="0.01"' in sobol_body
    assert 'VERAN_FOV_SMOOTH_WEIGHT="0.0"' in sobol_body
    assert '--veran-phase-anchor-weight "${VERAN_PHASE_ANCHOR_WEIGHT}"' in sobol_body
    assert '--veran-fov-smooth-weight "${VERAN_FOV_SMOOTH_WEIGHT}"' in sobol_body

    train_body = train_script.read_text(encoding="utf-8")
    assert train_body.count('--veran-phase-anchor-weight "${VERAN_PHASE_ANCHOR_WEIGHT}"') == 2
    assert train_body.count('--veran-fov-smooth-weight "${VERAN_FOV_SMOOTH_WEIGHT}"') == 2

    for sf in (lr_script, sobol_script, train_script):
        chk = subprocess.run(["bash", "-n", str(sf)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, chk.stderr

    # Execute 02_lr_range.slurm, 03_sobol_sweep.slurm, and 05_train.slurm against a mock apptainer
    # inside tmp_path (never touching repo_root/slurm) and validate emitted CLI tokens via parse_args!
    mock_bin = tmp_path / "mock_bin"
    mock_bin.mkdir()
    sif_file = tmp_path / "dummy.sif"
    sif_file.write_bytes(b"sif")
    data_root = tmp_path / "data"
    (data_root / "manifests" / "specula_600obs").mkdir(parents=True)
    record_jsonl = tmp_path / "apptainer_calls.jsonl"

    mock_apptainer = mock_bin / "apptainer"
    mock_apptainer.write_text(
        f"""#!{sys.executable}
import json, os, sys
from pathlib import Path

argv = sys.argv[1:]
rec_path = Path(os.environ["MOCK_APPTAINER_JSONL"])
with rec_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")

if "-m" in argv:
    m_idx = argv.index("-m")
    cli_tail = argv[m_idx + 2 :]
    if len(cli_tail) >= 2 and cli_tail[0] == "psfr" and cli_tail[1] == "sobol-sweep":
        outdir = Path(cli_tail[cli_tail.index("--outdir") + 1])
        if "--aggregate-only" in cli_tail:
            (outdir / "psfr_sobol_summary.csv").write_text("trial,val_loss\\n0,0.5\\n", encoding="utf-8")
        elif "--trial-index" in cli_tail:
            t_idx = int(cli_tail[cli_tail.index("--trial-index") + 1])
            (outdir / "trials").mkdir(parents=True, exist_ok=True)
            (outdir / "trials" / f"trial_{{t_idx:04d}}.json").write_text('{{"trial": 0}}', encoding="utf-8")
sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_apptainer.chmod(mock_apptainer.stat().st_mode | stat.S_IXUSR)

    def _extract_psfr_argv(apptainer_argv: list[str]) -> list[str]:
        m_idx = apptainer_argv.index("-m")
        assert apptainer_argv[m_idx + 1] == "ultimate_project"
        return apptainer_argv[m_idx + 2 :]

    base_env = os.environ.copy()
    for scrub_key in (
        "COMMAND_MODE",
        "OBJECTIVE",
        "PSF_HEAD",
        "SHAPE_LOSS",
        "VERAN_PHASE_ANCHOR_WEIGHT",
        "VERAN_FOV_SMOOTH_WEIGHT",
        "FORCE_SWEEP",
        "EVAL_ONLY",
        "SOBOL_SUMMARY",
        "LR",
        "BETA1",
        "WEIGHT_DECAY",
        "BRANCH_FROM",
    ):
        base_env.pop(scrub_key, None)
    base_env.update(
        {
            "PATH": f"{mock_bin}{os.pathsep}{base_env.get('PATH', '')}",
            "SIF": str(sif_file),
            "DATA_ROOT": str(data_root),
            "SLURM_SUBMIT_DIR": str(tmp_path),
            "MOCK_APPTAINER_JSONL": str(record_jsonl),
            "PRETRAINED_ENCODER": "none",
            "SOBOL_PRETRAINED_ENCODER": "none",
        }
    )

    def _run_slurm_script(script_path: Path, env: dict[str, str], timeout: int = 15) -> subprocess.CompletedProcess[str]:
        # macOS /bin/bash is Bash 3.2, which treats empty "${ARR[@]}" as unbound under `set -u`
        # (fixed in Bash >= 4.4 on CfCA Linux); strip `-u` from `set -euo pipefail` via shell wrapper.
        runner = (
            'set() { local a=(); local x; for x in "$@"; do '
            'if [[ "$x" == "-euo" ]]; then a+=("-eo"); else a+=("$x"); fi; '
            'done; builtin set "${a[@]}"; }; source "$1"'
        )
        return subprocess.run(
            ["bash", "-c", runner, "_", str(script_path)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    # 1. 02_lr_range.slurm with PSF_HEAD=veran_otf defaults SHAPE_LOSS to hellinger
    record_jsonl.write_text("", encoding="utf-8")
    env_lr = {**base_env, "OBJECTIVE": "supervised", "PSF_HEAD": "veran_otf"}
    res_lr = _run_slurm_script(lr_script, env_lr, timeout=15)
    assert res_lr.returncode == 0, res_lr.stderr
    calls_lr = [json.loads(line) for line in record_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(calls_lr) == 1
    ns_lr = parse_args(_extract_psfr_argv(calls_lr[0]))
    assert ns_lr.psfr_command == "lr-range"
    assert ns_lr.psf_head == "veran_otf"
    assert ns_lr.psf_shape_loss == "hellinger"

    # 2. 03_sobol_sweep.slurm on veran_otf vs pixel_softmax
    for head_name, exp_loss, exp_anc, exp_fov in (
        ("veran_otf", "sg_chi2", 0.05, 0.01),
        ("pixel_softmax", "hellinger", 0.0, 0.0),
    ):
        record_jsonl.write_text("", encoding="utf-8")
        env_sb = {
            **base_env,
            "OBJECTIVE": "supervised",
            "PSF_HEAD": head_name,
            "SLURM_ARRAY_TASK_ID": "0",
            "FORCE_SWEEP": "1",
        }
        res_sb = _run_slurm_script(sobol_script, env_sb, timeout=15)
        assert res_sb.returncode == 0, res_sb.stderr
        calls_sb = [json.loads(line) for line in record_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(calls_sb) == 1
        ns_sb = parse_args(_extract_psfr_argv(calls_sb[0]))
        assert ns_sb.psfr_command == "sobol-sweep"
        assert ns_sb.psf_head == head_name
        assert ns_sb.psf_shape_loss == exp_loss
        assert ns_sb.veran_phase_anchor_weight == pytest.approx(exp_anc)
        assert ns_sb.veran_fov_smooth_weight == pytest.approx(exp_fov)

    # 3. 05_train.slurm inline Sobol worker + psfr train launch on veran_otf
    sweep_veran_dir = data_root / "runs" / "sweeps" / "supervised_interleaved_veran_otf"
    sweep_veran_dir.mkdir(parents=True, exist_ok=True)
    (sweep_veran_dir / "trials" / "trial_0000.json").unlink(missing_ok=True)
    (sweep_veran_dir / "psfr_lr_suggestion.json").write_text(
        '{"lr_low": 0.001, "lr_high": 0.005}\n', encoding="utf-8"
    )
    record_jsonl.write_text("", encoding="utf-8")
    env_tr = {
        **base_env,
        "PSF_HEAD": "veran_otf",
        "NPROC": "1",
        "GRAD_ACCUM": "16",
        "QR_DRAWS": "1",
        "EVAL_AFTER_TRAIN": "0",
    }
    res_tr = _run_slurm_script(train_script, env_tr, timeout=20)
    assert res_tr.returncode == 0, res_tr.stderr
    calls_tr = [json.loads(line) for line in record_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(calls_tr) == 3  # trial 0 sobol-sweep, --aggregate-only sobol-sweep, and psfr train
    ns_inline_sobol = parse_args(_extract_psfr_argv(calls_tr[0]))
    assert ns_inline_sobol.psfr_command == "sobol-sweep"
    assert ns_inline_sobol.psf_head == "veran_otf"
    assert ns_inline_sobol.psf_shape_loss == "sg_chi2"
    assert ns_inline_sobol.veran_phase_anchor_weight == pytest.approx(0.05)
    assert ns_inline_sobol.veran_fov_smooth_weight == pytest.approx(0.01)

    ns_agg = parse_args(_extract_psfr_argv(calls_tr[1]))
    assert ns_agg.psfr_command == "sobol-sweep" and ns_agg.aggregate_only is True

    ns_final_train = parse_args(_extract_psfr_argv(calls_tr[2]))
    assert ns_final_train.psfr_command == "train"
    assert ns_final_train.psf_head == "veran_otf"
    assert ns_final_train.psf_shape_loss == "sg_chi2"
    assert ns_final_train.veran_phase_anchor_weight == pytest.approx(0.05)
    assert ns_final_train.veran_fov_smooth_weight == pytest.approx(0.01)

    for p, prev_mtime in mtimes_before.items():
        assert p.stat().st_mtime_ns == prev_mtime


def test_psfr_unified_otf_slurm_scripts_and_standalone_launcher(tmp_path: Path) -> None:
    """Verify PSF_HEAD=unified_otf across Slurm 01..06 scripts and standalone submit_unified_otf.sh."""
    import json
    import stat

    repo_root = Path(__file__).resolve().parents[1]
    slurm_dir = repo_root / "slurm"
    launcher = slurm_dir / "submit_unified_otf.sh"
    if not slurm_dir.is_dir() or not launcher.is_file():
        pytest.skip("gitignored slurm/ directory or submit_unified_otf.sh not present")

    tracked_slurm = sorted([*slurm_dir.glob("*.slurm"), launcher, slurm_dir / "submit_campaign.sh"])
    mtimes_before = {p: p.stat().st_mtime_ns for p in tracked_slurm if p.is_file()}

    assert os.access(launcher, os.X_OK), "slurm/submit_unified_otf.sh must be executable"
    campaign_script = slurm_dir / "submit_campaign.sh"
    if campaign_script.is_file():
        assert "unified_otf" not in campaign_script.read_text(encoding="utf-8")

    profile_script = slurm_dir / "01_profile.slurm"
    lr_script = slurm_dir / "02_lr_range.slurm"
    sobol_script = slurm_dir / "03_sobol_sweep.slurm"
    train_script = slurm_dir / "05_train.slurm"
    eval_script = slurm_dir / "06_eval.slurm"

    for sf in (profile_script, lr_script, sobol_script, train_script, eval_script, launcher):
        chk = subprocess.run(["bash", "-n", str(sf)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"{sf.name}: {chk.stderr}"

    mock_bin = tmp_path / "mock_bin"
    mock_bin.mkdir()
    sif_file = tmp_path / "dummy.sif"
    sif_file.write_bytes(b"sif")
    data_root = tmp_path / "data"
    runs_root = data_root / "runs"
    manifest_dir = data_root / "manifests" / "specula_600obs"
    manifest_dir.mkdir(parents=True)
    (manifest_dir / "val.csv").write_text("obs_id,exposure_dir\n0,obs_000.tar\n", encoding="utf-8")
    (manifest_dir / "train.csv").write_text("obs_id,exposure_dir\n1,obs_001.tar\n", encoding="utf-8")
    record_jsonl = tmp_path / "apptainer_calls.jsonl"

    mock_apptainer = mock_bin / "apptainer"
    mock_apptainer.write_text(
        f"""#!{sys.executable}
import json, os, sys
from pathlib import Path

argv = sys.argv[1:]
rec_path = Path(os.environ["MOCK_APPTAINER_JSONL"])
with rec_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")

if "-m" in argv:
    m_idx = argv.index("-m")
    cli_tail = argv[m_idx + 2 :]
    if len(cli_tail) >= 2 and cli_tail[0] == "psfr" and cli_tail[1] == "sobol-sweep":
        outdir = Path(cli_tail[cli_tail.index("--outdir") + 1])
        if "--aggregate-only" in cli_tail:
            (outdir / "psfr_sobol_summary.csv").write_text("trial,val_loss\\n0,0.4\\n", encoding="utf-8")
        elif "--trial-index" in cli_tail:
            t_idx = int(cli_tail[cli_tail.index("--trial-index") + 1])
            (outdir / "trials").mkdir(parents=True, exist_ok=True)
            (outdir / "trials" / f"trial_{{t_idx:04d}}.json").write_text('{{"trial": 0}}', encoding="utf-8")
sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_apptainer.chmod(mock_apptainer.stat().st_mode | stat.S_IXUSR)

    def _extract_psfr_argv(apptainer_argv: list[str]) -> list[str]:
        m_idx = apptainer_argv.index("-m")
        assert apptainer_argv[m_idx + 1] == "ultimate_project"
        return apptainer_argv[m_idx + 2 :]

    base_env = os.environ.copy()
    for scrub_key in (
        "ATTN_MODE",
        "COMMAND_MODE",
        "OBJECTIVE",
        "PSF_HEAD",
        "PROFILE_BOTH_HEADS",
        "PROFILE_ALL_HEADS",
        "SHAPE_LOSS",
        "VERAN_PHASE_ANCHOR_WEIGHT",
        "VERAN_FOV_SMOOTH_WEIGHT",
        "FORCE_SWEEP",
        "EVAL_ONLY",
        "SOBOL_SUMMARY",
        "LR",
        "BETA1",
        "WEIGHT_DECAY",
        "BRANCH_FROM",
        "CKPT",
        "OMEGA_CKPT",
        "VERAN_OTF_CKPT",
        "PRETRAINER_CKPT",
    ):
        base_env.pop(scrub_key, None)
    base_env.update(
        {
            "PATH": f"{mock_bin}{os.pathsep}{base_env.get('PATH', '')}",
            "CFCA_USER": "testuser",
            "SIF": str(sif_file),
            "DATA_ROOT": str(data_root),
            "RUNS_ROOT": str(runs_root),
            "MANIFEST_DIR": str(manifest_dir),
            "SLURM_SUBMIT_DIR": str(tmp_path),
            "MOCK_APPTAINER_JSONL": str(record_jsonl),
            "PRETRAINED_ENCODER": "none",
            "SOBOL_PRETRAINED_ENCODER": "none",
        }
    )

    def _run_slurm_script(script_path: Path, env: dict[str, str], timeout: int = 15) -> subprocess.CompletedProcess[str]:
        runner = (
            'set() { local a=(); local x; for x in "$@"; do '
            'if [[ "$x" == "-euo" ]]; then a+=("-eo"); else a+=("$x"); fi; '
            'done; builtin set "${a[@]}"; }; source "$1"'
        )
        return subprocess.run(
            ["bash", "-c", runner, "_", str(script_path)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    # 1. 01_profile.slurm on PSF_HEAD=unified_otf profiles unified_otf with sg_chi2; invalid PSF_HEAD exits 2.
    record_jsonl.write_text("", encoding="utf-8")
    res_prof = _run_slurm_script(profile_script, {**base_env, "PSF_HEAD": "unified_otf"}, timeout=15)
    assert res_prof.returncode == 0, res_prof.stderr
    calls_prof = [json.loads(line) for line in record_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(calls_prof) == 4  # {interleaved, omega} x {50, 100}
    for call_p in calls_prof:
        ns_p = parse_args(_extract_psfr_argv(call_p))
        assert ns_p.psfr_command == "profile"
        assert ns_p.psf_head == "unified_otf"
        assert ns_p.psf_shape_loss == "sg_chi2"

    res_bad = _run_slurm_script(profile_script, {**base_env, "PSF_HEAD": "bogus_head"}, timeout=10)
    assert res_bad.returncode == 2

    # 2. 02_lr_range.slurm on PSF_HEAD=unified_otf routes to supervised_interleaved_unified_otf.
    record_jsonl.write_text("", encoding="utf-8")
    res_lr = _run_slurm_script(
        lr_script,
        {**base_env, "OBJECTIVE": "supervised", "PSF_HEAD": "unified_otf"},
        timeout=15,
    )
    assert res_lr.returncode == 0, res_lr.stderr
    calls_lr = [json.loads(line) for line in record_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(calls_lr) == 1
    ns_lr = parse_args(_extract_psfr_argv(calls_lr[0]))
    assert ns_lr.psfr_command == "lr-range"
    assert ns_lr.psf_head == "unified_otf"
    assert ns_lr.psf_shape_loss == "hellinger"
    assert Path(ns_lr.outdir).name == "supervised_interleaved_unified_otf"

    # 3. 03_sobol_sweep.slurm on PSF_HEAD=unified_otf defaults to sg_chi2 + 0.0 anchor/fov_smooth and honors overrides.
    record_jsonl.write_text("", encoding="utf-8")
    res_sb = _run_slurm_script(
        sobol_script,
        {
            **base_env,
            "OBJECTIVE": "supervised",
            "PSF_HEAD": "unified_otf",
            "SLURM_ARRAY_TASK_ID": "0",
            "FORCE_SWEEP": "1",
        },
        timeout=15,
    )
    assert res_sb.returncode == 0, res_sb.stderr
    ns_sb = parse_args(_extract_psfr_argv(json.loads(record_jsonl.read_text(encoding="utf-8").splitlines()[0])))
    assert ns_sb.psfr_command == "sobol-sweep"
    assert ns_sb.psf_head == "unified_otf"
    assert ns_sb.psf_shape_loss == "sg_chi2"
    assert ns_sb.veran_phase_anchor_weight == pytest.approx(0.0)
    assert ns_sb.veran_fov_smooth_weight == pytest.approx(0.0)

    record_jsonl.write_text("", encoding="utf-8")
    res_sb_ov = _run_slurm_script(
        sobol_script,
        {
            **base_env,
            "OBJECTIVE": "supervised",
            "PSF_HEAD": "unified_otf",
            "SHAPE_LOSS": "hellinger",
            "VERAN_FOV_SMOOTH_WEIGHT": "0.02",
            "SLURM_ARRAY_TASK_ID": "0",
            "FORCE_SWEEP": "1",
        },
        timeout=15,
    )
    assert res_sb_ov.returncode == 0, res_sb_ov.stderr
    ns_sb_ov = parse_args(_extract_psfr_argv(json.loads(record_jsonl.read_text(encoding="utf-8").splitlines()[0])))
    assert ns_sb_ov.psf_shape_loss == "hellinger"
    assert ns_sb_ov.veran_fov_smooth_weight == pytest.approx(0.02)

    # 4. 05_train.slurm inline Sobol + DDP psfr train on PSF_HEAD=unified_otf.
    sweep_uni_dir = runs_root / "sweeps" / "supervised_interleaved_unified_otf"
    sweep_uni_dir.mkdir(parents=True, exist_ok=True)
    (sweep_uni_dir / "trials" / "trial_0000.json").unlink(missing_ok=True)
    (sweep_uni_dir / "psfr_lr_suggestion.json").write_text('{"lr_low": 0.001, "lr_high": 0.005}\n', encoding="utf-8")
    record_jsonl.write_text("", encoding="utf-8")
    res_tr = _run_slurm_script(
        train_script,
        {
            **base_env,
            "PSF_HEAD": "unified_otf",
            "NPROC": "1",
            "GRAD_ACCUM": "16",
            "QR_DRAWS": "1",
            "EVAL_AFTER_TRAIN": "0",
        },
        timeout=20,
    )
    assert res_tr.returncode == 0, res_tr.stderr
    calls_tr = [json.loads(line) for line in record_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(calls_tr) == 3
    for idx_call, expected_cmd in ((0, "sobol-sweep"), (2, "train")):
        ns_c = parse_args(_extract_psfr_argv(calls_tr[idx_call]))
        assert ns_c.psfr_command == expected_cmd
        assert ns_c.psf_head == "unified_otf"
        assert ns_c.psf_shape_loss == "sg_chi2"
        assert ns_c.veran_phase_anchor_weight == pytest.approx(0.0)
        assert ns_c.veran_fov_smooth_weight == pytest.approx(0.0)
    ns_tr_final = parse_args(_extract_psfr_argv(calls_tr[2]))
    assert Path(ns_tr_final.checkpoint).name == "supervised_interleaved_real_unified_otf.pt"

    # 5. 06_eval.slurm on PSF_HEAD=unified_otf resolves unified_otf primary + omega checkpoints without self-veran dup.
    (runs_root / "supervised_interleaved_real_unified_otf.best.pt").write_bytes(b"ckpt")
    (runs_root / "supervised_omega_real_unified_otf.best.pt").write_bytes(b"ckpt")
    (runs_root / "pretrain_interleaved.best.pt").write_bytes(b"ckpt")
    record_jsonl.write_text("", encoding="utf-8")
    res_ev = _run_slurm_script(
        eval_script,
        {**base_env, "PSF_HEAD": "unified_otf", "ATTN_MODE": "interleaved", "NPROC": "2"},
        timeout=15,
    )
    assert res_ev.returncode == 0, res_ev.stderr
    calls_ev = [json.loads(line) for line in record_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(calls_ev) == 2
    ns_eval = parse_args(_extract_psfr_argv(calls_ev[0]))
    assert ns_eval.psfr_command == "eval"
    assert Path(ns_eval.checkpoint).name == "supervised_interleaved_real_unified_otf.best.pt"
    ns_probes = parse_args(_extract_psfr_argv(calls_ev[1]))
    assert ns_probes.psfr_command == "probes"
    assert Path(ns_probes.checkpoint).name == "supervised_interleaved_real_unified_otf.best.pt"
    assert Path(ns_probes.omega_checkpoint).name == "supervised_omega_real_unified_otf.best.pt"
    assert Path(ns_probes.pretrainer_checkpoint).name == "pretrain_interleaved.best.pt"
    assert ns_probes.veran_otf_checkpoint is None

    # 6. Standalone submit_unified_otf.sh --dry-run, --status, and missing Stage-1 encoder guard.
    launcher_env = {**base_env}
    launcher_env.pop("PRETRAINED_ENCODER", None)
    dry_proc = subprocess.run(
        [str(launcher), "--dry-run", "--with-profile"],
        cwd=repo_root,
        env=launcher_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    dry_out = dry_proc.stderr + dry_proc.stdout
    for expected_frag in (
        "slurm/01_profile.slurm",
        "slurm/02_lr_range.slurm",
        "slurm/03_sobol_sweep.slurm",
        "slurm/03b_sobol_summary.slurm",
        "slurm/05_train.slurm",
        "slurm/06_eval.slurm",
        "PSF_HEAD=unified_otf",
        "ATTN_MODE=interleaved",
        "ATTN_MODE=omega",
        "supervised_interleaved_real_unified_otf.best.pt",
        "supervised_omega_real_unified_otf.best.pt",
    ):
        assert expected_frag in dry_out, f"Missing {expected_frag!r} in dry-run output"

    status_proc = subprocess.run(
        [str(launcher), "--status"],
        cwd=repo_root,
        env=launcher_env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert status_proc.returncode == 0
    assert "CfCA Partition & Node State" in status_proc.stdout

    # Missing Stage-1 pretrain_omega.best.pt fails fast in live mode without invoking sbatch.
    missing_stage1_proc = subprocess.run(
        [str(launcher), "--attn", "omega"],
        cwd=repo_root,
        env=launcher_env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert missing_stage1_proc.returncode == 1
    assert "Stage-1 pretrained encoder not found" in missing_stage1_proc.stderr

    for p, prev_mtime in mtimes_before.items():
        assert p.stat().st_mtime_ns == prev_mtime


def test_ltao_glao_roadmap_links_and_unified_otf_todo_checklist() -> None:
    """Verify docs/ltao-glao-roadmap/*.md relative links resolve on disk and record unified_otf + LTAO/GLAO todos."""
    import re

    repo_root = Path(__file__).resolve().parents[1]
    roadmap_dir = repo_root / "docs" / "ltao-glao-roadmap"
    md_files = sorted(roadmap_dir.glob("*.md"))
    assert len(md_files) >= 5

    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    checked_links = 0
    for md_path in md_files:
        txt = md_path.read_text(encoding="utf-8")
        for raw_target in link_re.findall(txt):
            target = raw_target.split("#", 1)[0].strip()
            if not target or "://" in target:
                continue
            resolved = (md_path.parent / target).resolve()
            assert resolved.exists(), f"Broken relative link in {md_path.name}: {raw_target} -> {resolved}"
            checked_links += 1
    assert checked_links >= 12

    readme_txt = (roadmap_dir / "README.md").read_text(encoding="utf-8")
    doc02_txt = (roadmap_dir / "02-tomographic-parallax-rope-and-query-attention.md").read_text(encoding="utf-8")
    doc03_txt = (roadmap_dir / "03-nonstationary-uncertainty-and-glao-optics.md").read_text(encoding="utf-8")
    for required_term in ("unified_otf", "k_max = 64", "+alpha_h * theta_xy", "s^2 + s^4", "- [ ]"):
        assert required_term in readme_txt
    assert "+alpha_h * theta_xy" in doc02_txt and "- [ ]" in doc02_txt
    assert "R_total" in doc03_txt and "- [ ]" in doc03_txt


def test_cli_psfr_compare_eval_parse_validation_optional_dep_isolation_and_06_eval_slurm_freshness(
    tmp_path: Path,
) -> None:
    """Task 4.1: psfr compare-eval CLI typing/parse/exit-2 validation, optional-dep isolation, and 06_eval.slurm freshness guard."""
    import json
    import os
    import subprocess
    import sys
    import typing
    import numpy as np
    import ultimate_project.cli as cli_mod
    from ultimate_project.evaluation.psfr_eval import build_stamp_grid_geometry, run_psfr_compare_eval
    from ultimate_project.optics import SUBARU_DIAMETER_M

    # 1. typing.get_type_hints resolves public CLI callables and run_psfr_compare_eval cleanly
    for fn in (cli_mod.build_parser, cli_mod.parse_args, cli_mod.main, run_psfr_compare_eval):
        hints = typing.get_type_hints(fn)
        assert isinstance(hints, dict)

    # 2. Valid psfr compare-eval flag combinations
    ns_def = parse_args(["psfr", "compare-eval", "dir_a", "dir_b"])
    assert ns_def.command == "psfr" and ns_def.psfr_command == "compare-eval"
    assert ns_def.eval_dirs == [Path("dir_a"), Path("dir_b")]
    assert ns_def.output_dir == Path("psfr_compare_eval")
    assert ns_def.labels is None
    assert ns_def.ref is None
    assert ns_def.x_axis == "ho_openloop"
    assert ns_def.show_mean_psf is False
    assert ns_def.dpi == 150

    ns_full = parse_args(
        [
            "psfr",
            "compare-eval",
            "dir_a",
            "dir_b",
            "dir_c",
            "--labels",
            "Pix",
            "Veran",
            "--labels",
            "Unified",
            "--ref",
            "Veran",
            "--x-axis",
            "residual_phase",
            "--show-mean-psf",
            "--dpi",
            "200",
            "--output-dir",
            str(tmp_path / "cmp_out"),
        ]
    )
    assert ns_full.labels == ["Pix", "Veran", "Unified"]
    assert ns_full.ref == "Veran"
    assert ns_full.x_axis == "residual_phase"
    assert ns_full.show_mean_psf is True
    assert ns_full.dpi == 200
    assert parse_args(["psfr", "compare-eval", "dir_a", "dir_b", "--ref", "mean-psf"]).ref == "mean-psf"
    assert parse_args(["psfr", "compare-eval", "dir_a", "dir_b", "--ref", "1"]).ref == "1"
    assert parse_args(["psfr", "compare-eval", "dir_a", "dir_b", "--ref", "dir_b"]).ref == "dir_b"

    # 3. Fail-fast SystemExit(2) parse validation
    bad_argvs = [
        ["psfr", "compare-eval", "only_one_dir"],
        ["psfr", "compare-eval", "d1", "d2", "--labels", "A", "B", "C"],
        ["psfr", "compare-eval", "d1", "d2", "--labels", "A", "A"],
        ["psfr", "compare-eval", "d1", "d2", "--labels", "A", "mean-psf"],
        ["psfr", "compare-eval", "d1", "d2", "--labels", "A", "   "],
        ["psfr", "compare-eval", "d1", "d2", "--x-axis", "bogus"],
        ["psfr", "compare-eval", "d1", "d2", "--dpi", "24"],
        ["psfr", "compare-eval", "d1", "d2", "--ref", "5"],
        ["psfr", "compare-eval", "d1", "d2", "--ref", "-1"],
        ["psfr", "compare-eval", "d1", "d2", "--ref", "nonexistent"],
        ["psfr", "compare-eval", "d1", "d2", "--ref", "   "],
    ]
    for argv in bad_argvs:
        with pytest.raises(SystemExit) as exc_info:
            parse_args(argv)
        assert exc_info.value.code == 2, f"Expected exit code 2 for {argv}"

    # 4. Isolated subprocess execution with marimo, imageio-ffmpeg, webdataset, poppy, and tensorboard blocked
    geom = build_stamp_grid_geometry(128, pupil_diameter_px=256, fft_size=512, patch_grid=32)
    n_rad = int(geom.radial_centers_lam_d.shape[0])
    n_mtf = int(geom.mtf_centers_u_norm.shape[0])
    for d_name, shift in (("iso_a", 0.0), ("iso_b", -0.01)):
        dd = tmp_path / d_name
        dd.mkdir()
        (dd / "summary.json").write_text(
            json.dumps({"long_exposure_10s": {"optical_geometry": {"diameter_m": SUBARU_DIAMETER_M}, "model": {"psf_head": "pixel_softmax"}}}),
            encoding="utf-8",
        )
        np.savez_compressed(
            dd / "metrics_10s.npz",
            run_ids=np.asarray(["r0", "r1", "r2"]),
            target_ho_openloop_rms_nm=np.asarray([120.0, 220.0, 360.0], dtype=np.float32),
            target_phase_rms_rad=np.asarray([0.3, 0.5, 0.7], dtype=np.float32),
            radial_bin_centers_lam_d=geom.radial_centers_lam_d,
            radial_bin_counts=geom.radial_bin_counts,
            mtf_bin_centers_u_norm=geom.mtf_centers_u_norm,
            mtf_bin_counts=geom.mtf_bin_counts,
            mtf_passband_mask=geom.mtf_passband_mask,
            model_hellinger=np.full((3, 2, 2), 0.05 + shift, dtype=np.float32),
            model_radial_dex_super_nyquist_wings=np.full((3, 2, 2), 0.06 + shift, dtype=np.float32),
            model_mtf_rel_error=np.full((3, 2, 2), 0.07 + shift, dtype=np.float32),
            model_strehl_abs_error=np.full((3, 2, 2), 0.04 + shift, dtype=np.float32),
            model_radial_dex_by_band_zone=np.full((2, 5, n_rad), 0.05 + shift, dtype=np.float32),
            model_mtf_true_radial_by_band_zone=np.full((2, 5, n_mtf), 0.5, dtype=np.float32),
            model_mtf_rel_error_curve_by_band_zone=np.full((2, 5, n_mtf), 0.06 + shift, dtype=np.float32),
        )

    iso_out = tmp_path / "iso_cmp_out"
    repo_root = Path(__file__).resolve().parents[1]
    iso_script = (
        "import sys\n"
        "for mod in ('marimo', 'imageio', 'imageio_ffmpeg', 'webdataset', 'poppy', 'tensorboard'):\n"
        "    sys.modules[mod] = None\n"
        "from ultimate_project.cli import main\n"
        f"rc = main(['psfr', 'compare-eval', {str(tmp_path / 'iso_a')!r}, {str(tmp_path / 'iso_b')!r}, "
        f"'--labels', 'A', 'B', '--output-dir', {str(iso_out)!r}, '--dpi', '96'])\n"
        "assert rc == 0\n"
    )
    iso_env = {**os.environ, "PYTHONPATH": str(repo_root / "src"), "MPLCONFIGDIR": str(tmp_path / "mpl_iso")}
    iso_proc = subprocess.run(
        [sys.executable, "-c", iso_script],
        cwd=repo_root,
        env=iso_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert iso_proc.returncode == 0, iso_proc.stderr
    assert (iso_out / "comparison_summary.json").is_file()
    assert (iso_out / "compare_turbulence_10s.png").is_file()
    assert (iso_out / "compare_turbulence_10s.pdf").is_file()
    assert (iso_out / "compare_widefield_wing_and_mtf_10s.png").is_file()
    assert (iso_out / "compare_widefield_wing_and_mtf_10s.pdf").is_file()

    # 5. slurm/06_eval.slurm SKIP_EVAL_IF_FRESH=1 guard checks metrics_10s.npz iff LONG_PSF_DIR exists
    eval_script = repo_root / "slurm" / "06_eval.slurm"
    if not eval_script.is_file():
        pytest.skip("Optional gitignored slurm/06_eval.slurm absent in this checkout")

    mock_bin = tmp_path / "mock_bin"
    mock_bin.mkdir()
    record_jsonl = tmp_path / "apptainer_calls.jsonl"
    mock_apptainer = mock_bin / "apptainer"
    mock_apptainer.write_text(
        f"#!/usr/bin/env python3\n"
        f"import json, sys\n"
        f"with open({str(record_jsonl)!r}, 'a', encoding='utf-8') as fh:\n"
        f"    fh.write(json.dumps(sys.argv[1:]) + '\\n')\n",
        encoding="utf-8",
    )
    mock_apptainer.chmod(0o755)

    sif_file = tmp_path / "mock.sif"
    sif_file.write_bytes(b"sif")
    data_root = tmp_path / "data"
    runs_root = data_root / "runs"
    man_dir = data_root / "manifests" / "specula_600obs"
    tar_dir = data_root / "obs0" / "dataset"
    eval_out = runs_root / "eval_fresh_test"
    for p in (runs_root, man_dir, tar_dir, eval_out):
        p.mkdir(parents=True, exist_ok=True)
    tar_path = tar_dir / "data-000000.tar"
    tar_path.write_bytes(b"tar")
    (man_dir / "val.csv").write_text(f"sample_id,tar_path\n0,{tar_path}\n", encoding="utf-8")
    (man_dir / "train.csv").write_text(f"sample_id,tar_path\n0,{tar_path}\n", encoding="utf-8")

    ckpt = runs_root / "supervised_interleaved_real_unified_otf.best.pt"
    ckpt.write_bytes(b"ckpt")
    summary_p = eval_out / "summary.json"
    metrics_p = eval_out / "metrics.npz"
    metrics_10s_p = eval_out / "metrics_10s.npz"
    summary_p.write_text("{}", encoding="utf-8")
    metrics_p.write_bytes(b"npz")

    t_old = 1_700_000_000.0
    t_ckpt = t_old + 100.0
    t_fresh = t_ckpt + 100.0
    os.utime(ckpt, (t_ckpt, t_ckpt))
    os.utime(summary_p, (t_fresh, t_fresh))
    os.utime(metrics_p, (t_fresh, t_fresh))

    base_slurm_env = {
        **os.environ,
        "PATH": f"{mock_bin}:{os.environ.get('PATH', '')}",
        "DATA_ROOT": str(data_root),
        "RUNS_ROOT": str(runs_root),
        "MANIFEST_DIR": str(man_dir),
        "SIF": str(sif_file),
        "CKPT": str(ckpt),
        "EVAL_OUT": str(eval_out),
        "PROBES_OUT": str(runs_root / "probes_fresh_test"),
        "PSF_HEAD": "unified_otf",
        "SKIP_EVAL_IF_FRESH": "1",
        "ENABLE_TB": "0",
        "NPROC": "1",
    }

    def _run_eval_slurm() -> list[list[str]]:
        record_jsonl.write_text("", encoding="utf-8")
        # macOS /bin/bash is Bash 3.2, which treats empty "${ARR[@]}" as unbound under `set -u`.
        runner = (
            'set() { local a=(); local x; for x in "$@"; do '
            'if [[ "$x" == "-euo" ]]; then a+=("-eo"); else a+=("$x"); fi; '
            'done; builtin set "${a[@]}"; }; source "$1"'
        )
        proc = subprocess.run(
            ["bash", "-c", runner, "_", str(eval_script)],
            cwd=tmp_path,
            env=base_slurm_env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        return [json.loads(ln) for ln in record_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Case (a): LONG_PSF_DIR absent -> skips psfr eval (only 1 call: psfr probes)
    calls_a = _run_eval_slurm()
    assert len(calls_a) == 1 and "probes" in calls_a[0]

    # Case (b): LONG_PSF_DIR exists, metrics_10s.npz missing -> MUST re-run psfr eval (2 calls: eval + probes)
    long_dir = tar_dir / "long_exposures"
    long_dir.mkdir()
    calls_b = _run_eval_slurm()
    assert len(calls_b) == 2 and "eval" in calls_b[0] and "probes" in calls_b[1]

    # Case (c): LONG_PSF_DIR exists, metrics_10s.npz stale (older than CKPT) -> MUST re-run psfr eval
    metrics_10s_p.write_bytes(b"stale")
    os.utime(metrics_10s_p, (t_old, t_old))
    calls_c = _run_eval_slurm()
    assert len(calls_c) == 2 and "eval" in calls_c[0] and "probes" in calls_c[1]

    # Case (d): LONG_PSF_DIR exists, metrics_10s.npz non-empty & fresh -> skips psfr eval (1 call: probes only)
    os.utime(metrics_10s_p, (t_fresh, t_fresh))
    calls_d = _run_eval_slurm()
    assert len(calls_d) == 1 and "probes" in calls_d[0]


def test_conftest_device_selection_policy_and_pyproject_addopts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 3.2: best_test_device (cuda>mps>cpu), configured_test_devices default vs --all-devices/env, and pyproject addopts."""
    import tomllib
    import types

    import conftest

    # 1. pyproject.toml retains addopts = "-m 'not slow' --strict-markers", markers, and UserWarning error filter
    pyproject = tomllib.loads((conftest.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pytest_ini = pyproject["tool"]["pytest"]["ini_options"]
    assert pytest_ini["addopts"] == "-m 'not slow' --strict-markers"
    assert "error::UserWarning:ultimate_project.*" in pytest_ini["filterwarnings"]
    assert any(m.startswith("ddp:") for m in pytest_ini["markers"])
    assert any(m.startswith("slow:") for m in pytest_ini["markers"])

    # 2. Verify pytest_addoption registers --all-devices cleanly
    recorded_opts: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class _DummyParser:
        def addoption(self, *args: object, **kwargs: object) -> None:
            recorded_opts.append((args, kwargs))

    conftest.pytest_addoption(_DummyParser())  # type: ignore[arg-type]
    assert len(recorded_opts) == 1
    assert recorded_opts[0][0] == ("--all-devices",)
    assert recorded_opts[0][1]["action"] == "store_true"
    assert recorded_opts[0][1]["default"] is False

    # 3. best_test_device() priority (cuda > mps > cpu) & configured_test_devices() across default / env / CLI modes
    monkeypatch.setattr(conftest, "_ALL_DEVICES_CLI_FLAG", False)
    monkeypatch.delenv(conftest.ALL_DEVICES_ENV_VAR, raising=False)

    matrix = (
        # (cuda_avail, mps_avail, expected_best, expected_all)
        (False, False, "cpu", ["cpu"]),
        (False, True, "mps", ["cpu", "mps"]),
        (True, False, "cuda", ["cpu", "cuda"]),
        (True, True, "cuda", ["cpu", "mps", "cuda"]),
    )

    for cuda_ok, mps_ok, exp_best, exp_all in matrix:
        monkeypatch.setattr(torch.cuda, "is_available", lambda _v=cuda_ok: _v)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda _v=mps_ok: _v)

        best = conftest.best_test_device()
        assert isinstance(best, torch.device) and best.type == exp_best

        # Default (unset, "0", "false", "") -> single best device only
        for off_val in (None, "0", "false", "no", ""):
            if off_val is None:
                monkeypatch.delenv(conftest.ALL_DEVICES_ENV_VAR, raising=False)
            else:
                monkeypatch.setenv(conftest.ALL_DEVICES_ENV_VAR, off_val)
            monkeypatch.setattr(conftest, "_ALL_DEVICES_CLI_FLAG", False)
            assert conftest.configured_test_devices(as_str=True) == [exp_best]
            devs_t = conftest.configured_test_devices(as_str=False)
            assert devs_t == [torch.device(exp_best)]
            assert all(isinstance(d, torch.device) for d in devs_t)

        # ULTIMATE_TEST_ALL_DEVICES truthy variants -> deduplicated ["cpu", ...]
        for on_val in ("1", "true", "TRUE", "yes", " On "):
            monkeypatch.setenv(conftest.ALL_DEVICES_ENV_VAR, on_val)
            monkeypatch.setattr(conftest, "_ALL_DEVICES_CLI_FLAG", False)
            assert conftest.configured_test_devices(as_str=True) == exp_all
            assert conftest.configured_test_devices(as_str=False) == [torch.device(d) for d in exp_all]

        # --all-devices CLI flag via pytest_configure overrides unset / "0" env and resets in pytest_unconfigure
        monkeypatch.setenv(conftest.ALL_DEVICES_ENV_VAR, "0")
        fake_cfg = types.SimpleNamespace(
            getoption=lambda name, default=False: True if name == "--all-devices" else default,
            _tmp_path_factory=None,
            _env_timeout=None,
            pluginmanager=types.SimpleNamespace(hasplugin=lambda _n: False),
        )
        prev_owned = conftest._SANDBOX_ROOT_OWNED
        monkeypatch.setattr(conftest, "_SANDBOX_ROOT_OWNED", False)
        conftest.pytest_configure(fake_cfg)  # type: ignore[arg-type]
        try:
            assert conftest._ALL_DEVICES_CLI_FLAG is True
            assert conftest.configured_test_devices(as_str=True) == exp_all
            assert conftest.configured_test_devices(as_str=False) == [torch.device(d) for d in exp_all]
        finally:
            conftest.pytest_unconfigure(fake_cfg)  # type: ignore[arg-type]
            monkeypatch.setattr(conftest, "_SANDBOX_ROOT_OWNED", prev_owned)
        assert conftest._ALL_DEVICES_CLI_FLAG is False
        assert conftest.configured_test_devices(as_str=True) == [exp_best]

    # 4. Real pytest CLI recognizes --all-devices without usage error
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--help"],
        cwd=conftest.REPO_ROOT,
        env=subprocess_env_with_src(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--all-devices" in proc.stdout


