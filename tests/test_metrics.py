"""Unit tests for pupil-masked training MSE and piston-removed evaluation metrics."""

from __future__ import annotations

import math

import pytest
import torch

from ultimate_project.evaluation.metrics import (
    calculate_marechal_strehl,
    calculate_mse,
    calculate_piston_removed_mse,
    pupil_masked_mse,
    reduce_mean,
    reduce_sum_count,
)


def _make_ring_pupil(height: int = 6, width: int = 6) -> torch.Tensor:
    pupil = torch.zeros((height, width), dtype=torch.float32)
    pupil[1:5, 1:5] = 1.0
    pupil[2, 2] = 0.0  # central obscuration pixel
    return pupil


def test_pupil_masked_mse_ignores_outside_pupil_and_penalizes_piston() -> None:
    pupil = _make_ring_pupil()
    target = torch.zeros((2, 1, 6, 6), dtype=torch.float32)
    pred = torch.zeros((2, 1, 6, 6), dtype=torch.float32)

    # Constant piston offset c = 0.25 inside pupil, huge garbage outside pupil.
    c = 0.25
    pred[:, 0, pupil > 0] = c
    pred[:, 0, pupil <= 0] = 9876.5

    loss = pupil_masked_mse(pred, target, pupil)
    assert loss.dtype == torch.float32
    assert loss.ndim == 0
    assert torch.isclose(loss, torch.tensor(c**2, dtype=torch.float32), atol=1e-7)


def test_pupil_masked_mse_preserves_float32_gradients() -> None:
    pupil = _make_ring_pupil()
    target = torch.ones((2, 6, 6), dtype=torch.float32)
    pred_base = torch.zeros((2, 6, 6), dtype=torch.float32, requires_grad=True)
    loss = pupil_masked_mse(pred_base, target, pupil)
    assert loss.dtype == torch.float32
    loss.backward()
    assert pred_base.grad is not None
    assert pred_base.grad.dtype == torch.float32
    # Outside-pupil gradient must be strictly zero; inside-pupil gradient nonzero.
    assert torch.all(pred_base.grad[:, pupil <= 0] == 0.0)
    assert torch.all(pred_base.grad[:, pupil > 0] != 0.0)

    # Even with bfloat16 inputs, loss stays float32.
    pred_bf16 = torch.zeros((2, 1, 6, 6), dtype=torch.bfloat16, requires_grad=True)
    loss_bf16 = pupil_masked_mse(pred_bf16, target.unsqueeze(1), pupil)
    assert loss_bf16.dtype == torch.float32
    loss_bf16.backward()
    assert pred_bf16.grad is not None


def test_pupil_masked_mse_raises_on_empty_pupil() -> None:
    empty_pupil = torch.zeros((4, 4), dtype=torch.float32)
    pred = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    target = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="zero valid pixels"):
        pupil_masked_mse(pred, target, empty_pupil)


def test_piston_removed_mse_hand_computed_and_piston_invariant() -> None:
    # 4 valid pixels in a 3x3 grid: values [0, 2, 4, 6] -> mean=3, E[x^2]=56/4=14, var=14-9=5
    pupil = torch.tensor(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    target = torch.zeros((1, 1, 3, 3), dtype=torch.float32)
    pred = torch.zeros((1, 1, 3, 3), dtype=torch.float32)
    pred[0, 0, pupil > 0] = torch.tensor([0.0, 2.0, 4.0, 6.0], dtype=torch.float32)
    pred[0, 0, pupil <= 0] = -1234.0

    mse_1 = calculate_piston_removed_mse(pred, target, pupil)
    assert mse_1.shape == (1,)
    assert mse_1.dtype == torch.float32
    assert torch.isclose(mse_1[0], torch.tensor(5.0, dtype=torch.float32), atol=1e-6)
    assert calculate_mse is calculate_piston_removed_mse

    # 2D input returns [1]
    mse_2d = calculate_piston_removed_mse(pred[0, 0], target[0, 0], pupil)
    assert mse_2d.shape == (1,)
    assert torch.isclose(mse_2d[0], mse_1[0], atol=1e-6)


def test_piston_removed_mse_batch_consistency_and_piston_offsets() -> None:
    torch.manual_seed(0)
    pupil = _make_ring_pupil(8, 8)
    B = 5
    pred = torch.randn((B, 1, 8, 8), dtype=torch.float32)
    target = torch.randn((B, 1, 8, 8), dtype=torch.float32)

    batched_var = calculate_piston_removed_mse(pred, target, pupil)
    assert batched_var.shape == (B,)
    assert batched_var.dtype == torch.float32

    # Matches single-sample (B=1) evaluation identically.
    singles = torch.cat(
        [calculate_piston_removed_mse(pred[b : b + 1], target[b : b + 1], pupil) for b in range(B)]
    )
    assert torch.allclose(batched_var, singles, atol=1e-6)

    # Invariant to arbitrary per-sample piston offsets on valid pixels and garbage outside pupil.
    offsets = torch.tensor([0.5, -3.2, 10.0, -0.01, 4.7], dtype=torch.float32)
    pred_shifted = pred.clone()
    for b in range(B):
        pred_shifted[b, 0, pupil > 0] += offsets[b]
        pred_shifted[b, 0, pupil <= 0] = 1e4 * (b + 1)

    shifted_var = calculate_piston_removed_mse(pred_shifted, target, pupil)
    assert torch.allclose(shifted_var, batched_var, atol=1e-5)

    # Also test 3D [B, H, W] input.
    var_3d = calculate_piston_removed_mse(pred.squeeze(1), target.squeeze(1), pupil)
    assert var_3d.shape == (B,)
    assert torch.allclose(var_3d, batched_var, atol=1e-6)


def test_marechal_strehl_at_0658_um() -> None:
    mse = torch.tensor([0.0, 0.01], dtype=torch.float32)
    strehl = calculate_marechal_strehl(mse, wavelength_um=0.658)
    expected_01 = math.exp(-0.01 * (2.0 * math.pi / 0.658) ** 2)
    assert strehl.dtype == torch.float32
    assert torch.isclose(strehl[0], torch.tensor(1.0, dtype=torch.float32), atol=1e-7)
    assert torch.isclose(strehl[1], torch.tensor(expected_01, dtype=torch.float32), atol=1e-6)


def test_non_distributed_reductions() -> None:
    val = torch.tensor(2.5, dtype=torch.float32)
    assert torch.equal(reduce_mean(val, distributed=False), val)
    total, count = reduce_sum_count(12.5, 5, device=torch.device("cpu"), distributed=False)
    assert total == pytest.approx(12.5)
    assert count == 5
