"""Fraunhofer on-axis optical propagation and calibrated pupil amplitude validation."""

from __future__ import annotations

from typing import Any

import torch

from ultimate_project.optics.pupil import PUPIL_SUPPORT_EPS


def calibrated_amplitude(values: Any) -> torch.Tensor:
    """Validate and return a cloned float32 2D calibrated pupil amplitude tensor."""
    pupil = torch.as_tensor(values, dtype=torch.float32).detach().clone()
    if pupil.ndim != 2 or not pupil.isfinite().all() or (pupil < 0).any() or not (pupil > PUPIL_SUPPORT_EPS).any():
        raise ValueError("Supply a finite nonnegative 2D amplitude calibration with illuminated pixels")
    return pupil


def integrated_on_axis_psf(
    phase_j: torch.Tensor,
    pupil: torch.Tensor,
    wavelength_nm: torch.Tensor,
    cfg: Any,
) -> torch.Tensor:
    """[B,T,H,W] J-band radians and [B] wavelengths -> [B,S,S] mean intensities."""
    if pupil.ndim != 2 or not pupil.isfinite().all() or (pupil < 0).any() or not (pupil > PUPIL_SUPPORT_EPS).any():
        raise ValueError("Supply a finite nonnegative 2D amplitude calibration with illuminated pixels")
    if phase_j.ndim != 4 or phase_j.shape[-2:] != pupil.shape or phase_j.shape[1] == 0:
        raise ValueError("Expected a nonempty phase window on the calibrated pupil grid")
    if wavelength_nm.shape != phase_j.shape[:1] or not wavelength_nm.isfinite().all() or (wavelength_nm <= 0).any():
        raise ValueError("Supply one finite positive wavelength in nm per exposure")
    n = int(cfg.fft_size)
    stamp = int(cfg.stamp)
    min_fft = 2 * max(pupil.shape) - 1
    if n < min_fft:
        raise ValueError(
            f"FFT grid (fft_size={n}) must be at least Nyquist 2 * max(pupil.shape) - 1 = {min_fft}"
        )
    if stamp <= 0 or stamp > n:
        raise ValueError(f"PSF stamp size ({stamp}) must satisfy 1 <= stamp <= fft_size ({n})")
    start = (n // 2) - (stamp // 2)
    crop = slice(start, start + stamp)
    dtype = torch.float64 if phase_j.dtype == torch.float64 else torch.float32
    scale = cfg.ref_nm / wavelength_nm.to(dtype)[:, None, None, None]
    total = phase_j.new_zeros((phase_j.shape[0], stamp, stamp), dtype=dtype)
    for chunk in phase_j.split(cfg.frame_chunk, dim=1):
        angle = chunk.to(dtype) * scale
        field = pupil.to(dtype) * torch.complex(angle.cos(), angle.sin())
        focal = torch.fft.fft2(field, s=(n, n))
        intensity = torch.fft.fftshift(focal.abs().square(), dim=(-2, -1))
        flux = intensity.sum(dim=(-2, -1), keepdim=True)
        total = total + (intensity[..., crop, crop] / flux).sum(dim=1)
    return total / phase_j.shape[1]


__all__ = [
    "calibrated_amplitude",
    "integrated_on_axis_psf",
]
