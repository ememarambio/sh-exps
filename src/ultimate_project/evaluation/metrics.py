"""Wavefront evaluation and pupil-masked training metrics."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist


def _normalize_phase_and_pupil(
    pred: torch.Tensor,
    target: torch.Tensor,
    pupil: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize phase tensors to ``[B, H, W]`` and pupil mask to ``[H, W]`` or ``[B, H, W]``."""
    if pred.dim() == 4:
        if pred.shape[1] != 1:
            raise ValueError(f"Expected single-channel pred [B, 1, H, W], got {tuple(pred.shape)}")
        pred_bhw = pred[:, 0, :, :]
    elif pred.dim() == 3:
        pred_bhw = pred
    elif pred.dim() == 2:
        pred_bhw = pred.unsqueeze(0)
    else:
        raise ValueError(f"Unsupported pred tensor shape: {tuple(pred.shape)}")

    if target.dim() == 4:
        if target.shape[1] != 1:
            raise ValueError(f"Expected single-channel target [B, 1, H, W], got {tuple(target.shape)}")
        target_bhw = target[:, 0, :, :]
    elif target.dim() == 3:
        target_bhw = target
    elif target.dim() == 2:
        target_bhw = target.unsqueeze(0)
    else:
        raise ValueError(f"Unsupported target tensor shape: {tuple(target.shape)}")

    if pred_bhw.shape != target_bhw.shape:
        raise ValueError(
            f"Shape mismatch between pred {tuple(pred.shape)} and target {tuple(target.shape)}"
        )

    batch_size, height, width = pred_bhw.shape

    if pupil.dim() == 4:
        if pupil.shape[1] != 1:
            raise ValueError(f"Expected single-channel pupil [B, 1, H, W], got {tuple(pupil.shape)}")
        pupil_norm = pupil[:, 0, :, :]
    elif pupil.dim() in (2, 3):
        pupil_norm = pupil
    else:
        raise ValueError(f"Unsupported pupil tensor shape: {tuple(pupil.shape)}")

    if pupil_norm.shape[-2:] != (height, width):
        raise ValueError(
            f"Pupil spatial shape {tuple(pupil_norm.shape[-2:])} does not match "
            f"phase spatial shape {(height, width)}"
        )

    pupil_bool = (pupil_norm > 0).to(device=pred.device)
    if pupil_bool.dim() == 3:
        if pupil_bool.shape[0] == 1:
            pupil_bool = pupil_bool.squeeze(0)
        elif pupil_bool.shape[0] != batch_size:
            raise ValueError(
                f"Pupil batch size {pupil_bool.shape[0]} does not match pred batch size {batch_size}"
            )

    return pred_bhw, target_bhw, pupil_bool


def pupil_masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    pupil: torch.Tensor,
) -> torch.Tensor:
    """Compute differentiable float32 MSE strictly over valid pupil pixels (``pupil > 0``).

    Does NOT remove piston; intended for training, validation, and hyperparameter sweeps.
    Supports ``[B, 1, H, W]``, ``[B, H, W]``, and ``[H, W]`` inputs.
    Raises ``ValueError`` if ``pupil > 0`` contains zero pixels.
    """
    pred_bhw, target_bhw, pupil_bool = _normalize_phase_and_pupil(pred, target, pupil)

    if pupil_bool.dim() == 2:
        if not torch.any(pupil_bool):
            raise ValueError("Pupil mask has zero valid pixels (pupil > 0).")
        diff = pred_bhw[:, pupil_bool].to(torch.float32) - target_bhw[:, pupil_bool].to(torch.float32)
        return (diff * diff).mean()

    counts = pupil_bool.sum(dim=(-2, -1))
    if torch.any(counts == 0):
        raise ValueError("Pupil mask has zero valid pixels (pupil > 0) for at least one sample.")
    diff = pred_bhw.to(torch.float32) - target_bhw.to(torch.float32)
    sq = torch.where(pupil_bool, diff * diff, torch.zeros_like(diff))
    return sq.sum() / counts.sum().to(torch.float32)


@torch.no_grad()
def calculate_piston_removed_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    pupil: torch.Tensor,
) -> torch.Tensor:
    """Compute vectorized per-sample piston-removed pupil variance in ``float32`` (um^2).

    Returns a 1D tensor of shape ``[B]`` for any ``B >= 1`` (with ``[H, W]`` treated
    as ``B = 1`` and returning shape ``[1]``).
    Raises ``ValueError`` if ``pupil > 0`` contains zero pixels.
    """
    pred_bhw, target_bhw, pupil_bool = _normalize_phase_and_pupil(pred, target, pupil)

    if pupil_bool.dim() == 2:
        if not torch.any(pupil_bool):
            raise ValueError("Pupil mask has zero valid pixels (pupil > 0).")
        opl = pred_bhw[:, pupil_bool].to(torch.float32) - target_bhw[:, pupil_bool].to(torch.float32)
        var = (opl * opl).mean(dim=-1) - opl.mean(dim=-1).square()
        return var.clamp_min(0.0)

    counts = pupil_bool.sum(dim=(-2, -1))
    if torch.any(counts == 0):
        raise ValueError("Pupil mask has zero valid pixels (pupil > 0) for at least one sample.")
    counts_f = counts.to(torch.float32)
    diff = pred_bhw.to(torch.float32) - target_bhw.to(torch.float32)
    opl = torch.where(pupil_bool, diff, torch.zeros_like(diff))
    mean_opl = opl.sum(dim=(-2, -1)) / counts_f
    mean_sq = (opl * opl).sum(dim=(-2, -1)) / counts_f
    return (mean_sq - mean_opl.square()).clamp_min(0.0)


calculate_mse = calculate_piston_removed_mse


def calculate_marechal_strehl(
    mse_um2: torch.Tensor | float,
    wavelength_um: float = 0.658,
) -> torch.Tensor:
    """Compute Marechal approximated Strehl ratio ``exp(-sigma^2 * (2*pi / lambda)^2)``."""
    mse = (
        mse_um2.to(torch.float32)
        if isinstance(mse_um2, torch.Tensor)
        else torch.tensor(mse_um2, dtype=torch.float32)
    )
    phase_factor = (2.0 * math.pi / float(wavelength_um)) ** 2
    return torch.exp(-mse * phase_factor)


@torch.no_grad()
def reduce_mean(value: torch.Tensor, distributed: bool) -> torch.Tensor:
    """Average a tensor across distributed ranks if active."""
    if not distributed or not dist.is_available() or not dist.is_initialized():
        return value
    reduced = value.clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= dist.get_world_size()
    return reduced


@torch.no_grad()
def reduce_sum_count(
    value_sum: float,
    count: int,
    device: torch.device | str,
    distributed: bool,
) -> tuple[float, int]:
    """Sum ``(value_sum, count)`` across distributed ranks without MPS float64 allocations."""
    if not distributed or not dist.is_available() or not dist.is_initialized():
        return float(value_sum), int(count)
    dev = torch.device(device)
    dtype = torch.float32 if dev.type == "mps" else torch.float64
    stats = torch.tensor([float(value_sum), float(count)], device=dev, dtype=dtype)
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    return float(stats[0].item()), int(stats[1].item())


__all__ = [
    "pupil_masked_mse",
    "calculate_piston_removed_mse",
    "calculate_mse",
    "calculate_marechal_strehl",
    "reduce_mean",
    "reduce_sum_count",
]
