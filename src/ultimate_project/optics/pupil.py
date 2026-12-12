"""Subaru AO188+IRCS pupil geometry generation and I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import torch

SUBARU_DIAMETER_M = 7.92223
SUBARU_SECONDARY_M = 2.59767
SPIDER_OFFSET_M = 1.278
SPIDER_ANGLE_DEG = 51.75
SPIDER_THICK_M = 0.224
DEFAULT_PUPIL_GRID = 320
PUPIL_SUPPORT_EPS = 1e-6

PathLike = Union[str, Path]


def _validate_pupil_tensor(pupil: torch.Tensor) -> torch.Tensor:
    """Validate that pupil is a 2D finite nonnegative tensor with positive support."""
    if pupil.ndim != 2:
        raise ValueError(f"Expected a 2D pupil tensor, got shape {tuple(pupil.shape)}.")
    if not torch.isfinite(pupil).all():
        raise ValueError("Pupil tensor contains non-finite (NaN or Inf) values.")
    if (pupil < 0).any():
        raise ValueError("Pupil tensor must be nonnegative.")
    if not (pupil > PUPIL_SUPPORT_EPS).any():
        raise ValueError("Pupil tensor must have at least one positive illuminated pixel (> 1e-6).")
    return pupil


def generate_subaru_pupil(
    npix: int = DEFAULT_PUPIL_GRID,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate the analytic Subaru AO188+IRCS pupil amplitude map via poppy."""
    if npix <= 0:
        raise ValueError(f"npix must be positive, got {npix}.")

    import astropy.units as u
    import poppy

    ap = poppy.CircularAperture(radius=(SUBARU_DIAMETER_M / 2.0) * u.m)
    sec = poppy.AsymmetricSecondaryObscuration(
        secondary_radius=(SUBARU_SECONDARY_M / 2.0) * u.m,
        support_angle=(
            90.0 - SPIDER_ANGLE_DEG,
            90.0 + SPIDER_ANGLE_DEG,
            270.0 - SPIDER_ANGLE_DEG,
            270.0 + SPIDER_ANGLE_DEG,
        ),
        support_width=[SPIDER_THICK_M] * 4,
        support_offset_x=[
            -SPIDER_OFFSET_M / 2.0,
            -SPIDER_OFFSET_M / 2.0,
            SPIDER_OFFSET_M / 2.0,
            SPIDER_OFFSET_M / 2.0,
        ],
    )
    optic = poppy.CompoundAnalyticOptic(opticslist=[ap, sec], name="AO188+IRCS")
    mask = optic.sample(npix=int(npix), grid_size=SUBARU_DIAMETER_M, what="amplitude")

    mask_arr = np.asarray(mask)
    mask_arr = np.where((mask_arr >= 0.0) & (mask_arr < 1e-7), 0.0, mask_arr)
    pupil = torch.as_tensor(mask_arr, dtype=dtype)
    if device is not None:
        pupil = pupil.to(device=torch.device(device))
    return _validate_pupil_tensor(pupil)


def load_or_generate_pupil(
    pupil_path: PathLike | None = None,
    npix: int = DEFAULT_PUPIL_GRID,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Load a pupil mask from a .npy file or generate the canonical Subaru pupil."""
    if pupil_path is None:
        return generate_subaru_pupil(npix=npix, device=device, dtype=dtype)

    path = Path(pupil_path)
    arr = np.load(path, allow_pickle=False)
    pupil = torch.as_tensor(np.asarray(arr), dtype=dtype)
    if device is not None:
        pupil = pupil.to(device=torch.device(device))
    return _validate_pupil_tensor(pupil)


def save_pupil(pupil: torch.Tensor | np.ndarray, path: PathLike) -> None:
    """Validate and save a 2D pupil mask to a .npy file."""
    tensor = pupil if torch.is_tensor(pupil) else torch.as_tensor(np.asarray(pupil))
    tensor = _validate_pupil_tensor(tensor.detach().to(device="cpu", dtype=torch.float32))
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, tensor.numpy())
