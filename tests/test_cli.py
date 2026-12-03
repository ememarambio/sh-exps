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
    kl_modes, kl_vars = _make_orthonormal_kl_modes(pupil, num_modes)
    torch.save(
        {
            "kl_modes": kl_modes,
            "eigenvalues_um2": kl_vars,
            "metadata": {
                "r0": 0.118,
                "L0": 20.0,
                "wavelength_um": WAVELENGTH_UM,
                "grid_size": int(pupil.shape[0]),
                "low_res_n": 64,
                "diameter_m": SUBARU_DIAMETER_M,
                "num_modes": num_modes,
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
    triplet: bool = False,
) -> None:
    sig = _make_gaussian_spots(num_samples, n_subaps=n_subap, subap_size=8, flux=1500.0)
    torch.manual_seed(99)
    noisy = (sig + 10.0 + 1.5 * torch.randn_like(sig)).clamp_min(0.0)
    phases = 0.3 * torch.randn((num_samples, 1, 320, 320), dtype=torch.float32)

    sig_u16 = sig.round().numpy().astype(np.uint16)
    noisy_u16 = noisy.round().numpy().astype(np.uint16)
    phases_f32 = phases.numpy().astype(np.float32)

    with tarfile.open(tar_path, "w") as tf:
        for idx in range(num_samples):
            key = f"{idx:06d}"
            fields = [
                ("frame.npy", noisy_u16[idx]),
                ("phase.npy", phases_f32[idx]),
            ]
            if triplet:
                fields.append(("signal_frame.npy", sig_u16[idx]))
            for suffix, arr in fields:
                payload = _npy_bytes(arr)
                info = tarfile.TarInfo(name=f"{key}.{suffix}")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))


def _make_cli_fixture(tmp_path: Path) -> dict[str, Path]:
    train_shard = tmp_path / "train.tar"
    val_shard = tmp_path / "val.tar"
    test_triplet_shard = tmp_path / "test_triplet.tar"
    stats_path = tmp_path / "wds_stats.txt"
    pupil_path = tmp_path / "pupil.npy"
    kl_cache_path = tmp_path / "kl_cache.pt"

    _write_synthetic_shard(train_shard, num_samples=4, n_subap=8, triplet=False)
    _write_synthetic_shard(val_shard, num_samples=3, n_subap=8, triplet=False)
    _write_synthetic_shard(test_triplet_shard, num_samples=5, n_subap=8, triplet=True)
    stats_path.write_text("Mean: 25.0, Std: 40.0\n", encoding="utf-8")

    pupil = _make_ring_pupil(320)
    np.save(pupil_path, pupil.numpy())
    _save_kl_cache(kl_cache_path, pupil, num_modes=4)

    return {
        "train": train_shard,
        "val": val_shard,
        "test": test_triplet_shard,
        "stats": stats_path,
        "pupil": pupil_path,
        "kl_cache": kl_cache_path,
    }


def test_parse_args_validation_and_scoping() -> None:
    parser = build_parser()
    assert parser is not None

    # Reject deleted / unknown models.
    for cmd_args in (
        ["train", "--model", "shvit", "--shards", "a.tar", "--stats-path", "s.txt", "--n-subaps", "8"],
        ["train", "--model", "map_twcog", "--shards", "a.tar", "--stats-path", "s.txt", "--n-subaps", "8"],
        ["eval", "--eval-mode", "rmse", "--model", "shvit", "--test-shards", "a.tar", "--n-subaps", "8"],
        ["lr-range", "--model", "shvit", "--shards", "a.tar", "--stats-path", "s.txt", "--n-subaps", "8"],
        [
            "sobol-sweep",
            "--model",
            "shvit",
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

    # Reject subcommand-inappropriate flags.
    inappropriate = (
        ["train", "--model", "unet", "--shards", "a.tar", "--stats-path", "s.txt", "--n-subaps", "8", "--eval-mode", "rmse"],
        ["eval", "--eval-mode", "rmse", "--model", "map_twcog", "--test-shards", "a.tar", "--n-subaps", "8", "--epochs", "5"],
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
    )
    for cmd_args in inappropriate:
        with pytest.raises(SystemExit):
            parse_args(cmd_args)

    # eval requires --stats-path for vit/unet, but allows map_twcog/map_crlb without it.
    for dl_model in ("vit", "unet"):
        with pytest.raises(SystemExit):
            parse_args(
                ["eval", "--eval-mode", "rmse", "--model", dl_model, "--test-shards", "a.tar", "--n-subaps", "8"]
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

    ns_map = parse_args(
        ["eval", "--eval-mode", "rmse", "--model", "map_twcog", "--test-shards", "a.tar", "--n-subaps", "8"]
    )
    assert ns_map.stats_path is None
    assert ns_map.model == "map_twcog"


def test_parse_args_psfr_validation_and_scoping(tmp_path: Path) -> None:
    existing_ckpt = tmp_path / "existing.pt"
    existing_ckpt.write_bytes(b"placeholder")
    new_ckpt = tmp_path / "new.pt"
    manifest = tmp_path / "manifest.csv"

    # Valid psfr pretrain parse with defaults (--device defaults to 'auto').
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

    # Valid psfr profile parse (CUDA default profile_frames=100, CPU/MPS default=2).
    ns_prof_cuda = parse_args(["psfr", "profile", "--cluster-profile"])
    assert ns_prof_cuda.command == "psfr"
    assert ns_prof_cuda.psfr_command == "profile"
    assert ns_prof_cuda.profile_frames == 100

    ns_prof_cpu = parse_args(["psfr", "profile", "--cpu-smoke", "--steps", "1", "--consistency"])
    assert ns_prof_cpu.profile_frames == 2
    assert ns_prof_cpu.consistency is True

    # Reject missing psfr subcommand, mutually exclusive profile modes, invalid bounds,
    # reserved/duplicate telemetry sources, and existing checkpoint without --resume.
    bad_psfr = (
        ["psfr"],
        ["psfr", "profile"],
        ["psfr", "profile", "--cpu-smoke", "--cluster-profile"],
        ["psfr", "profile", "--cpu-smoke", "--steps", "0"],
        ["psfr", "profile", "--cpu-smoke", "--profile-frames", "0"],
        ["psfr", "profile", "--cpu-smoke", "--profile-frames", "101"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--epochs", "0"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--max-targets", "0"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--command-delay-steps", "-1"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--mask-fraction", "1.0"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--source-dropout", "1.5"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--telemetry-source", "dm"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--telemetry-source", "spots"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(new_ckpt), "--subaperture-pitch-m", "0.24757", "--telemetry-source", "a", "--telemetry-source", "a"],
        ["psfr", "pretrain", str(manifest), "--checkpoint", str(existing_ckpt), "--subaperture-pitch-m", "0.24757"],
    )
    for cmd_args in bad_psfr:
        with pytest.raises(SystemExit):
            parse_args(cmd_args)

    # Existing checkpoint IS accepted when --resume is passed.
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

    # 2a. eval --eval-mode rmse (unet loading saved checkpoint with custom --base-ch)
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

    # 2b. eval --eval-mode rmse (map_twcog without --stats-path)
    rmse_map_dir = tmp_path / "eval_rmse_map"
    map_cache = tmp_path / "map_twcog.pt"
    rc = main(
        [
            "eval",
            "--eval-mode",
            "rmse",
            "--model",
            "map_twcog",
            "--test-shards",
            str(fx["test"]),
            "--calib-shards",
            str(fx["test"]),
            "--n-subaps",
            "8",
            "--pupil-path",
            str(fx["pupil"]),
            "--kl-cache",
            str(fx["kl_cache"]),
            "--map-cache",
            str(map_cache),
            "--map-num-modes",
            "4",
            "--max-calib-samples",
            "4",
            "--calib-batch-size",
            "2",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--output-dir",
            str(rmse_map_dir),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--no-tqdm",
        ]
    )
    assert rc == 0
    assert map_cache.exists()
    assert np.load(rmse_map_dir / "rmse.npy").shape == (5,)

    # 3a. eval --eval-mode noisetest (unet)
    noise_unet_dir = tmp_path / "eval_noise_unet"
    rc = main(
        [
            "eval",
            "--eval-mode",
            "noisetest",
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
            str(noise_unet_dir),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--no-tqdm",
        ]
    )
    assert rc == 0
    for sub in ("full", "signal", "meas"):
        assert np.load(noise_unet_dir / sub / "mse.npy").shape == (5,)

    # 3b. eval --eval-mode noisetest (map_twcog)
    noise_map_dir = tmp_path / "eval_noise_map"
    sig_map_cache = tmp_path / "map_sig_crlb.pt"
    rc = main(
        [
            "eval",
            "--eval-mode",
            "noisetest",
            "--model",
            "map_twcog",
            "--test-shards",
            str(fx["test"]),
            "--calib-shards",
            str(fx["test"]),
            "--n-subaps",
            "8",
            "--pupil-path",
            str(fx["pupil"]),
            "--kl-cache",
            str(fx["kl_cache"]),
            "--map-cache",
            str(map_cache),
            "--signal-map-cache",
            str(sig_map_cache),
            "--map-num-modes",
            "4",
            "--max-calib-samples",
            "4",
            "--calib-batch-size",
            "2",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--output-dir",
            str(noise_map_dir),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--no-tqdm",
        ]
    )
    assert rc == 0
    assert sig_map_cache.exists()
    for sub in ("full", "signal", "meas"):
        assert np.load(noise_map_dir / sub / "mse.npy").shape == (5,)

    # 4. eval --eval-mode klvariance (pre-cached miniature KL .pt file)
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

    # 5a. lr-range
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

    # 5b. sobol-sweep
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

    # Legacy directories and deleted prototype modules must not exist.
    assert not (repo_root / "ultimate_project").exists()
    assert not (repo_root / "scripts").exists()
    src_pkg = repo_root / "src" / "ultimate_project"
    assert src_pkg.is_dir()
    assert not list(src_pkg.rglob("shvit.py"))
    assert not list(src_pkg.rglob("flops.py"))
    assert not list(src_pkg.rglob("constants.py"))

    # Verify optional-dependencies hygiene in pyproject.toml.
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    opt_deps = pyproject["project"]["optional-dependencies"]
    assert opt_deps["dev"] == ["pytest"]
    assert opt_deps["notebook"] == ["marimo"]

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
    assert "profile" in proc_psfr.stdout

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
