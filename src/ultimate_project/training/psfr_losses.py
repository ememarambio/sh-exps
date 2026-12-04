"""Supervised exposure losses and PSF stamp normalization for closed-loop PSFR."""

from __future__ import annotations

import math
from typing import Literal, Mapping

import torch

PSF_SHAPE_LOSS_CHOICES: tuple[str, str] = ("hellinger", "mse")


class _UnitSumNormalize(torch.autograd.Function):
    """Normalize nonnegative stamps [..., S, S] to unit sum with conditioned radial-free backward."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor, eps: float) -> torch.Tensor:
        flux = x.sum((-1, -2), keepdim=True)
        valid = flux > eps
        safe_flux = torch.where(valid, flux, torch.ones_like(flux))
        shape = torch.where(valid, x / safe_flux, torch.zeros_like(x))
        ctx.save_for_backward(shape, safe_flux, valid)
        return shape

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        shape, safe_flux, valid = ctx.saved_tensors
        acc_dtype = torch.float32 if grad_output.device.type == "mps" else torch.float64
        g = grad_output.to(acc_dtype)
        s = shape.to(acc_dtype)
        denom = safe_flux.to(acc_dtype)
        radial = (g * s).sum((-1, -2), keepdim=True)
        grad_x = torch.where(valid, (g - radial) / denom, torch.zeros_like(g)).to(grad_output.dtype)
        return grad_x, None


def normalize_psf_stamps(
    summed_stamps: torch.Tensor,
    n_frames: int | float,
    *,
    flux_atol: float = 1e-4,
) -> torch.Tensor:
    """Convert n_frames-summed unit-flux PSF stamps to mean flux per step in >= float32."""
    if isinstance(n_frames, bool) or not math.isfinite(float(n_frames)) or float(n_frames) <= 0:
        raise ValueError("n_frames must be a finite positive number")
    dtype = torch.float64 if summed_stamps.dtype == torch.float64 else torch.float32
    stamps = summed_stamps.to(dtype) / float(n_frames)
    if stamps.ndim < 2 or stamps.shape[-1] != stamps.shape[-2]:
        raise ValueError("Expected square PSF stamps [..., S, S]")
    if not stamps.isfinite().all() or (stamps < 0).any():
        raise ValueError("PSF stamps must be finite and nonnegative")
    if (stamps.sum((-1, -2)) > 1.0 + flux_atol).any():
        raise ValueError("Normalized PSF stamp flux exceeds 1.0; verify n_frames and unit-flux scaling")
    return stamps


def psf_hellinger_flux_losses(
    predicted_psf: torch.Tensor,
    target_psf: torch.Tensor,
    *,
    flux_atol: float = 1e-4,
    eps: float = 1e-12,
    shape_loss: Literal["hellinger", "mse"] = "hellinger",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dimensionless unit-flux PSF shape loss ('hellinger' or 'mse') and crop-flux MSE in float32."""
    if shape_loss not in PSF_SHAPE_LOSS_CHOICES:
        raise ValueError(
            f"Unsupported shape_loss {shape_loss!r}; expected one of {PSF_SHAPE_LOSS_CHOICES}"
        )
    if (
        predicted_psf.shape != target_psf.shape
        or predicted_psf.ndim < 2
        or predicted_psf.shape[-1] != predicted_psf.shape[-2]
    ):
        raise ValueError("Expected matching square predicted and target PSF stamps [..., S, S]")
    predicted = predicted_psf.float()
    target = target_psf.float()
    if not target.isfinite().all() or (target < 0).any():
        raise ValueError("Target PSF stamps must be finite and nonnegative")
    true_flux = target.sum((-1, -2), keepdim=True)
    if (true_flux > 1.0 + flux_atol).any():
        raise ValueError(
            "Target PSF stamp flux exceeds 1.0 + flux_atol; divide summed SPECULA cubes by n_frames"
        )
    pred_flux = predicted.sum((-1, -2), keepdim=True)
    valid = true_flux > eps
    if shape_loss == "hellinger":
        pred_shape = predicted / pred_flux.clamp_min(eps)
        true_shape = target / true_flux.clamp_min(eps)
        root_error = (pred_shape + eps).sqrt() - (true_shape + eps).sqrt()
        distance = 0.5 * root_error.square().sum((-1, -2), keepdim=True)
    else:
        pred_shape = _UnitSumNormalize.apply(predicted, eps)
        safe_true_flux = torch.where(valid, true_flux, torch.ones_like(true_flux))
        true_shape = torch.where(valid, target / safe_true_flux, torch.zeros_like(target))
        distance = (pred_shape - true_shape).square().sum((-1, -2), keepdim=True)
    shape = (distance * valid).sum() / valid.sum().clamp_min(1)
    flux = (pred_flux - true_flux).square().mean()
    return shape, flux


def supervised_losses(
    output: Mapping[str, torch.Tensor],
    target_phase: torch.Tensor,
    target_stamp: torch.Tensor,
    pupil: torch.Tensor,
    phase_rms: float = 1.0,
    *,
    flux_atol: float = 1e-4,
    shape_loss: Literal["hellinger", "mse"] = "hellinger",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 supervised phase MSE (auto-demeaning target piston) plus unit-flux shape and crop-flux MSE."""
    if isinstance(phase_rms, bool) or not math.isfinite(float(phase_rms)) or float(phase_rms) <= 0:
        raise ValueError("phase_rms must be finite and positive")
    illuminated = pupil > 0
    if not illuminated.any():
        raise ValueError("Pupil mask must contain at least one illuminated pixel")
    pred_phase = output["phase_j_rad"]
    if pred_phase.shape != target_phase.shape or target_phase.shape[-2:] != pupil.shape:
        raise ValueError("Predicted and target phases must match the calibrated pupil shape")
    pred_illum = pred_phase[..., illuminated].float()
    target_illum = target_phase[..., illuminated].float()
    if not target_illum.isfinite().all():
        raise ValueError("Target phase must be finite over illuminated pupil pixels")
    # Remove per-frame spatial mean piston from targets while preserving predicted piston penalties.
    target_zero_piston = target_illum - target_illum.mean(dim=-1, keepdim=True)
    phase = ((pred_illum - target_zero_piston) / float(phase_rms)).square().mean()
    shape, flux = psf_hellinger_flux_losses(
        output["psf"],
        target_stamp,
        flux_atol=flux_atol,
        shape_loss=shape_loss,
    )
    return phase, shape, flux


__all__ = [
    "PSF_SHAPE_LOSS_CHOICES",
    "normalize_psf_stamps",
    "psf_hellinger_flux_losses",
    "supervised_losses",
]
