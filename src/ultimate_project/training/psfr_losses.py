"""Supervised exposure losses and PSF stamp normalization for closed-loop PSFR."""

from __future__ import annotations

import math
import numbers
from typing import Literal, Mapping

import torch
import torch.nn.functional as F

from ultimate_project.optics.pupil import PUPIL_SUPPORT_EPS

PSF_SHAPE_LOSS_CHOICES: tuple[str, str, str, str] = ("hellinger", "mse", "sg_chi2", "poisson_kl")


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
    """Normalize step-averaged or n_frames-summed unit-flux PSF stamps to mean flux per step in >= float32.

    Already step-averaged cubes (every stamp satisfies ``0 <= sum <= 1.0 + flux_atol``) are preserved
    un-divided at ``1x`` in ``float32`` (or ``float64`` when ``summed_stamps.dtype == torch.float64``).
    Cubes with any stamp exceeding ``1.0 + flux_atol`` are treated as ``n_frames``-summed exports and
    divided uniformly across the entire tensor by ``float(n_frames)``; post-division fluxes exceeding
    ``1.0 + flux_atol`` raise ``ValueError``.
    """
    if isinstance(n_frames, bool) or not isinstance(n_frames, numbers.Real):
        raise ValueError("n_frames must be a finite positive number")
    n_frames_f = float(n_frames)
    if not math.isfinite(n_frames_f) or n_frames_f <= 0.0:
        raise ValueError("n_frames must be a finite positive number")

    if isinstance(flux_atol, bool) or not isinstance(flux_atol, numbers.Real):
        raise ValueError("flux_atol must be a finite nonnegative number")
    flux_atol_f = float(flux_atol)
    if not math.isfinite(flux_atol_f) or flux_atol_f < 0.0:
        raise ValueError("flux_atol must be a finite nonnegative number")

    if (
        summed_stamps.ndim < 2
        or summed_stamps.shape[-1] <= 0
        or summed_stamps.shape[-1] != summed_stamps.shape[-2]
    ):
        raise ValueError("Expected nonempty square PSF stamps [..., S, S]")

    dtype = torch.float64 if summed_stamps.dtype == torch.float64 else torch.float32
    raw = summed_stamps.to(dtype=dtype)
    if not bool(torch.isfinite(raw).all()) or not bool((raw >= 0.0).all()):
        raise ValueError("PSF stamps must be finite and nonnegative")

    max_flux = 1.0 + flux_atol_f
    raw_flux = raw.sum(dim=(-1, -2))
    if raw.ndim >= 4:
        # Decide 1x vs 1 / n_frames independently per leading exposure cube (dim -3 is queries Q).
        cube_exceeds = (raw_flux > max_flux).any(dim=-1)
        if not bool(cube_exceeds.any()):
            return raw
        scale = torch.where(
            cube_exceeds,
            torch.full_like(cube_exceeds, 1.0 / n_frames_f, dtype=dtype),
            torch.ones_like(cube_exceeds, dtype=dtype),
        )
        stamps = raw * scale[..., None, None, None]
        if not bool((stamps.sum(dim=(-1, -2)) <= max_flux).all()):
            raise ValueError(
                "Normalized PSF stamp flux exceeds 1.0 + flux_atol; verify n_frames and unit-flux scaling"
            )
        return stamps

    if bool((raw_flux <= max_flux).all()):
        return raw

    stamps = raw / n_frames_f
    if not bool((stamps.sum(dim=(-1, -2)) <= max_flux).all()):
        raise ValueError(
            "Normalized PSF stamp flux exceeds 1.0 + flux_atol; verify n_frames and unit-flux scaling"
        )
    return stamps


def psf_hellinger_flux_losses(
    predicted_psf: torch.Tensor,
    target_psf: torch.Tensor,
    *,
    flux_atol: float = 1e-4,
    eps: float = 1e-12,
    shape_loss: Literal["hellinger", "mse", "sg_chi2", "poisson_kl"] = "hellinger",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dimensionless unit-flux PSF shape loss ('hellinger', 'mse', 'sg_chi2', or 'poisson_kl') and crop-flux MSE in float32."""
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
    if not predicted.isfinite().all() or (predicted < -float(flux_atol)).any():
        raise ValueError("Predicted PSF stamps must be finite and nonnegative")
    if not target.isfinite().all() or (target < 0).any():
        raise ValueError("Target PSF stamps must be finite and nonnegative")
    pred_nonneg = predicted.clamp_min(0.0)
    true_flux = target.sum((-1, -2), keepdim=True)
    if (true_flux > 1.0 + flux_atol).any():
        raise ValueError(
            "Target PSF stamp flux exceeds 1.0 + flux_atol; divide summed SPECULA cubes by n_frames"
        )
    pred_flux = pred_nonneg.sum((-1, -2), keepdim=True)
    valid = true_flux > eps
    pred_shape = _UnitSumNormalize.apply(pred_nonneg, eps)
    safe_true_flux = torch.where(valid, true_flux, torch.ones_like(true_flux))
    true_shape = torch.where(valid, target / safe_true_flux, torch.zeros_like(target))
    if shape_loss == "hellinger":
        root_error = (pred_shape + eps).sqrt() - (true_shape + eps).sqrt()
        distance = 0.5 * root_error.square().sum((-1, -2), keepdim=True)
    elif shape_loss == "mse":
        distance = (pred_shape - true_shape).square().sum((-1, -2), keepdim=True)
    elif shape_loss == "sg_chi2":
        bregman_eps = max(float(eps), 1e-9)
        denom = pred_shape.detach().clamp_min(0.0) + bregman_eps
        distance = 0.25 * ((pred_shape - true_shape).square() / denom).sum((-1, -2), keepdim=True)
    else:
        bregman_eps = max(float(eps), 1e-9)
        p_eps = pred_shape.clamp_min(0.0) + bregman_eps
        q_eps = true_shape.clamp_min(0.0) + bregman_eps
        distance = (
            q_eps * (torch.log(q_eps) - torch.log(p_eps)) - (q_eps - p_eps)
        ).sum((-1, -2), keepdim=True).clamp_min(0.0)
    shape = (distance * valid).sum() / valid.sum().clamp_min(1)
    flux = (pred_flux - true_flux).square().mean()
    return shape, flux


def veran_parity_regularizers(
    parity_aux: Mapping[str, torch.Tensor | None] | None,
    target_phase: torch.Tensor,
    pupil: torch.Tensor,
    *,
    phase_rms: float = 1.0,
    fov_scale_arcsec: float = 5.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute zero-extra-pass Stage-2 Veran on-axis phase anchor and Parseval FoV smoothness losses."""
    if isinstance(phase_rms, bool) or not math.isfinite(float(phase_rms)) or float(phase_rms) <= 0.0:
        raise ValueError("phase_rms must be finite and positive")
    if (
        isinstance(fov_scale_arcsec, bool)
        or not math.isfinite(float(fov_scale_arcsec))
        or float(fov_scale_arcsec) <= 0.0
    ):
        raise ValueError("fov_scale_arcsec must be finite and positive")

    zero = target_phase.new_zeros((), dtype=torch.float32)
    if parity_aux is None:
        return zero, zero

    oa_phase = parity_aux.get("on_axis_phase")
    oa_batch = parity_aux.get("on_axis_batch_idx")
    if oa_phase is not None and oa_batch is not None and oa_phase.numel() > 0:
        illuminated = (pupil > PUPIL_SUPPORT_EPS).to(device=target_phase.device)
        if not illuminated.any():
            raise ValueError("Pupil mask must contain at least one illuminated pixel")
        targ_sel = target_phase[oa_batch][..., illuminated].float()
        targ_zero = targ_sel - targ_sel.mean(dim=-1, keepdim=True)
        oa_f = oa_phase.float()
        if oa_f.shape[-2:] != pupil.shape:
            oa_f = F.interpolate(oa_f, size=pupil.shape, mode="bilinear", align_corners=False)
            pred_sel = oa_f[..., illuminated]
            pred_sel = pred_sel - pred_sel.mean(dim=-1, keepdim=True)
        else:
            pred_sel = oa_f[..., illuminated]
        phase_anchor_loss = ((pred_sel - targ_zero) / float(phase_rms)).square().mean()
    else:
        phase_anchor_loss = zero

    unique_xy = parity_aux.get("unique_xy")
    z_coeffs = parity_aux.get("z_coeffs")
    fourier_modes = parity_aux.get("fourier_modes")
    if (
        unique_xy is not None
        and z_coeffs is not None
        and fourier_modes is not None
        and unique_xy.shape[1] >= 2
    ):
        dev_type = z_coeffs.device.type if z_coeffs.device.type in ("cpu", "cuda", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            modes = torch.cat((z_coeffs.float(), fourier_modes.float()), dim=-1)  # [B, Q_f, T, K]
            t_frames = float(modes.shape[2])
            m_flat = modes.flatten(2)  # [B, Q_f, T*K]
            xy_f = unique_xy.float()
            dist_sq = (xy_f.unsqueeze(2) - xy_f.unsqueeze(1)).square().sum(dim=-1)
            q_f = int(unique_xy.shape[1])
            off_diag = (~torch.eye(q_f, device=unique_xy.device, dtype=torch.bool)).unsqueeze(0).to(dtype=torch.float32)
            w = torch.exp(-0.5 * dist_sq / (float(fov_scale_arcsec) ** 2)) * off_diag
            inv_norm = 1.0 / (t_frames * (float(phase_rms) ** 2))
            if q_f <= 16:
                diff_sq = (m_flat.unsqueeze(2) - m_flat.unsqueeze(1)).square().sum(dim=-1) * inv_norm
                fov_smooth_loss = (w * diff_sq).sum() / w.sum().clamp_min(1e-12)
            else:
                weighted_sum = m_flat.new_zeros(())
                for i in range(q_f):
                    diff_i = (m_flat[:, i : i + 1, :] - m_flat).square().sum(dim=-1) * inv_norm
                    weighted_sum = weighted_sum + (w[:, i, :] * diff_i).sum()
                fov_smooth_loss = weighted_sum / w.sum().clamp_min(1e-12)
    else:
        fov_smooth_loss = zero

    return phase_anchor_loss, fov_smooth_loss


def supervised_losses(
    output: Mapping[str, torch.Tensor],
    target_phase: torch.Tensor,
    target_stamp: torch.Tensor,
    pupil: torch.Tensor,
    phase_rms: float = 1.0,
    *,
    flux_atol: float = 1e-4,
    shape_loss: Literal["hellinger", "mse", "sg_chi2", "poisson_kl"] = "hellinger",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 supervised phase MSE (auto-demeaning target piston) plus unit-flux shape and crop-flux MSE."""
    if isinstance(phase_rms, bool) or not math.isfinite(float(phase_rms)) or float(phase_rms) <= 0:
        raise ValueError("phase_rms must be finite and positive")
    illuminated = pupil > PUPIL_SUPPORT_EPS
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
    "veran_parity_regularizers",
]
