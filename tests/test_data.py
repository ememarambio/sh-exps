"""Unit tests for ultimate_project.data (stats, transforms, and 2-tuple WebDataset loaders)."""

from __future__ import annotations

import io
import math
from pathlib import Path
import tarfile

import numpy as np
import pytest
import torch

import ultimate_project.data as data_pkg
from ultimate_project.data import (
    WAVELENGTH_UM,
    DatasetStats,
    PhaseRadToMicrons,
    StandardizeFrame,
    TupleTransform,
    build_epoch_train_loader,
    build_test_loader,
    build_train_loader,
    build_val_loader,
)
import ultimate_project.data.transforms as transforms_mod


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _write_synthetic_shard(
    tar_path: Path,
    num_samples: int,
    n_subap: int = 8,
    include_signal: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Create a synthetic WebDataset .tar shard with uint16 frames and float32 phases."""
    h = 8 * n_subap
    frames: list[np.ndarray] = []
    signal_frames: list[np.ndarray] = []
    phases: list[np.ndarray] = []

    with tarfile.open(tar_path, "w") as tf:
        for idx in range(num_samples):
            key = f"{idx:06d}"
            frame = np.full((h, h), 100 + idx * 10, dtype=np.uint16)
            sig = np.full((h, h), 50 + idx * 5, dtype=np.uint16)
            phase = np.full((1, 320, 320), (idx + 1) * (2.0 * math.pi), dtype=np.float32)

            frames.append(frame)
            signal_frames.append(sig)
            phases.append(phase)

            fields = [("frame.npy", frame), ("phase.npy", phase)]
            if include_signal:
                fields.append(("signal_frame.npy", sig))

            for suffix, arr in fields:
                payload = _npy_bytes(arr)
                info = tarfile.TarInfo(name=f"{key}.{suffix}")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))

    return frames, signal_frames, phases


def test_removed_decoding_and_linear_loader_exports() -> None:
    data_dir = Path(data_pkg.__file__).resolve().parent
    assert not (data_dir / "decoding.py").exists()
    for removed in (
        "decoding",
        "decode_pair",
        "decode_triplet",
        "build_linear_calib_loader",
        "build_linear_test_loader",
    ):
        assert not hasattr(data_pkg, removed)


def test_dataset_stats_parsing_and_dynamic_isolation(tmp_path: Path) -> None:
    """Two loaders in the same process use distinct wds_stats.txt values independently."""
    stats_file_a = tmp_path / "stats_a.txt"
    stats_file_b = tmp_path / "stats_b.txt"
    stats_file_a.write_text("Mean: 20.0, Std: 5.0\n", encoding="utf-8")
    stats_file_b.write_text("Mean: 100.0, Std: 25.0\n", encoding="utf-8")

    stats_a = DatasetStats.from_file(stats_file_a)
    stats_b = DatasetStats.from_file(stats_file_b)
    assert stats_a.mean == 20.0 and stats_a.std == 5.0
    assert stats_b.mean == 100.0 and stats_b.std == 25.0
    assert stats_a.wavelength_um == WAVELENGTH_UM

    shard_path = tmp_path / "pair.tar"
    _write_synthetic_shard(shard_path, num_samples=2, n_subap=8, include_signal=False)

    loader_a = build_test_loader(shard_path, stats=stats_a, batch_size=2, num_workers=0)
    loader_b = build_test_loader(shard_path, stats=stats_b, batch_size=2, num_workers=0)
    assert loader_a is not None and loader_b is not None

    frame_a, _ = next(iter(loader_a))
    frame_b, _ = next(iter(loader_b))
    # Sample 0 raw frame = 100.0 -> (100 - 20)/5 = 16.0 vs (100 - 100)/25 = 0.0
    assert torch.allclose(frame_a[0], torch.full_like(frame_a[0], 16.0), atol=1e-6)
    assert torch.allclose(frame_b[0], torch.full_like(frame_b[0], 0.0), atol=1e-6)

    bad_stats = tmp_path / "bad.txt"
    bad_stats.write_text("Mean: 10.0, Std: 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="std must be finite and > 0"):
        DatasetStats.from_file(bad_stats)

    malformed = tmp_path / "malformed.txt"
    malformed.write_text("garbage\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid stats format"):
        DatasetStats.from_file(malformed)


def test_phase_rad_to_microns_and_strict_two_tuple_transform() -> None:
    """2*pi rad converts to 0.658 um in float32 and TupleTransform rejects non-2-tuples."""
    assert not hasattr(data_pkg, "PhaseMicronsToRad")
    assert not hasattr(transforms_mod, "PhaseMicronsToRad")

    tf = PhaseRadToMicrons(wavelength_um=0.658)
    phase_rad = torch.full((1, 4, 4), 2.0 * math.pi, dtype=torch.float32)
    opd_um = tf(phase_rad)
    assert opd_um.dtype == torch.float32
    assert torch.allclose(opd_um, torch.full((1, 4, 4), 0.658, dtype=torch.float32), atol=1e-6)

    std_tf = StandardizeFrame(mean=10.0, std=2.0)
    pair_tf = TupleTransform(input_transform=std_tf, target_transform=tf)
    frame_in = torch.full((1, 8, 8), 14.0)
    f_out, p_out = pair_tf((frame_in, phase_rad))
    assert torch.allclose(f_out, torch.full((1, 8, 8), 2.0), atol=1e-6)
    assert torch.allclose(p_out, torch.full((1, 4, 4), 0.658), atol=1e-6)

    for bad_tuple in ((frame_in,), (frame_in, frame_in, phase_rad)):
        with pytest.raises(ValueError, match="Expected a 2-tuple sample"):
            pair_tf(bad_tuple)


def test_pair_loading_across_two_and_three_field_shards(tmp_path: Path) -> None:
    """Standardized 2-tuple loaders read 2-field and legacy 3-field shards cleanly."""
    stats = DatasetStats(mean=100.0, std=10.0)
    shard_2 = tmp_path / "two_field.tar"
    shard_3 = tmp_path / "three_field.tar"
    _write_synthetic_shard(shard_2, num_samples=3, n_subap=16, include_signal=False)
    _write_synthetic_shard(shard_3, num_samples=3, n_subap=16, include_signal=True)

    for shard in (shard_2, shard_3):
        loader = build_test_loader(shard, stats=stats, batch_size=3, num_workers=0)
        assert loader is not None
        batch = next(iter(loader))
        assert len(batch) == 2
        frames, phases = batch
        assert frames.shape == (3, 1, 128, 128)
        assert phases.shape == (3, 1, 320, 320)
        assert frames.dtype == torch.float32
        assert phases.dtype == torch.float32
        assert torch.allclose(frames[0], torch.zeros_like(frames[0]), atol=1e-6)
        assert torch.allclose(
            phases[0], torch.full((1, 320, 320), 0.658, dtype=torch.float32), atol=1e-6
        )

    with pytest.raises(TypeError, match="triplet"):
        build_test_loader(shard_2, stats=stats, batch_size=2, num_workers=0, triplet=True)  # type: ignore[call-arg]

    # Missing required field raises ValueError during iteration.
    incomplete_shard = tmp_path / "missing_phase.tar"
    with tarfile.open(incomplete_shard, "w") as tf:
        payload = _npy_bytes(np.zeros((64, 64), dtype=np.uint16))
        info = tarfile.TarInfo(name="000000.frame.npy")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    bad_loader = build_test_loader(incomplete_shard, stats=stats, batch_size=1, num_workers=0)
    assert bad_loader is not None
    with pytest.raises(ValueError, match="missing required 'phase.npy'"):
        next(iter(bad_loader))


def test_partial_batch_retention_and_training_loaders(tmp_path: Path) -> None:
    """Validation/test loaders retain partial tail batches; train loaders bound or stream cleanly."""
    shard_7 = tmp_path / "seven.tar"
    _write_synthetic_shard(shard_7, num_samples=7, n_subap=8, include_signal=True)
    stats = DatasetStats(mean=100.0, std=10.0)

    val_loader = build_val_loader(shard_7, stats=stats, batch_size=4, num_workers=0)
    test_loader = build_test_loader(shard_7, stats=stats, batch_size=4, num_workers=0)
    assert val_loader is not None and test_loader is not None

    val_batches = list(val_loader)
    test_batches = list(test_loader)
    assert [b[0].shape[0] for b in val_batches] == [4, 3]
    assert [b[0].shape[0] for b in test_batches] == [4, 3]
    # Last sample idx=6: raw=160 -> (160 - 100)/10 = 6.0; phase=(7*2*pi) -> 7*0.658 um.
    assert torch.allclose(test_batches[1][0][-1], torch.full((1, 64, 64), 6.0), atol=1e-6)
    assert torch.allclose(test_batches[1][1][-1], torch.full((1, 320, 320), 7 * 0.658), atol=1e-5)

    epoch_loader = build_epoch_train_loader(
        shard_7, stats=stats, batch_size=3, steps_per_epoch=2, num_workers=0, shuffle=0
    )
    epoch_batches_1 = list(epoch_loader)
    epoch_batches_2 = list(epoch_loader)
    assert len(epoch_batches_1) == 2
    assert len(epoch_batches_2) == 2
    assert all(b[0].shape == (3, 1, 64, 64) for b in epoch_batches_1)
    assert all(b[0].shape == (3, 1, 64, 64) for b in epoch_batches_2)

    with pytest.raises(ValueError, match="steps_per_epoch"):
        build_epoch_train_loader(
            shard_7, stats=stats, batch_size=3, steps_per_epoch=0, num_workers=0, shuffle=0
        )

    stream_loader = build_train_loader(
        shard_7, stats=stats, batch_size=3, num_workers=0, shuffle=0
    )
    first_batch = next(iter(stream_loader))
    assert first_batch[0].shape == (3, 1, 64, 64)
