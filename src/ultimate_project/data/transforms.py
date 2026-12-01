"""Tensor transforms for Shack-Hartmann frames and phase targets."""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import torch

from ultimate_project.data.stats import WAVELENGTH_UM


class PhaseRadToMicrons:
    """Convert optical phase in radians at ``wavelength_um`` to OPD in micrometers."""

    def __init__(self, wavelength_um: float = WAVELENGTH_UM) -> None:
        if not math.isfinite(wavelength_um) or wavelength_um <= 0.0:
            raise ValueError(f"wavelength_um must be finite and > 0, got {wavelength_um}.")
        self.wavelength_um = float(wavelength_um)
        self._scale = self.wavelength_um / (2.0 * math.pi)

    def __call__(self, phase: torch.Tensor) -> torch.Tensor:
        tensor = (
            phase.to(dtype=torch.float32)
            if torch.is_tensor(phase)
            else torch.as_tensor(phase, dtype=torch.float32)
        )
        return tensor * self._scale

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(wavelength_um={self.wavelength_um})"


class StandardizeFrame:
    """Standardize detector counts via ``(frame - mean) / std`` in ``float32``."""

    def __init__(self, mean: float, std: float) -> None:
        if not math.isfinite(mean):
            raise ValueError(f"mean must be finite, got {mean}.")
        if not math.isfinite(std) or std <= 0.0:
            raise ValueError(f"std must be finite and > 0, got {std}.")
        self.mean = float(mean)
        self.std = float(std)

    def __call__(self, frame: torch.Tensor) -> torch.Tensor:
        tensor = (
            frame.to(dtype=torch.float32)
            if torch.is_tensor(frame)
            else torch.as_tensor(frame, dtype=torch.float32)
        )
        return (tensor - self.mean) / self.std

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(mean={self.mean}, std={self.std})"


class TupleTransform:
    """Apply input/target transforms to 2-tuple or 3-tuple decoded samples."""

    def __init__(
        self,
        input_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        target_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        self.input_transform = input_transform
        self.target_transform = target_transform

    def __call__(self, sample: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
        if len(sample) == 2:
            frame, phase = sample
            if self.input_transform is not None:
                frame = self.input_transform(frame)
            if self.target_transform is not None:
                phase = self.target_transform(phase)
            return frame, phase

        if len(sample) == 3:
            frame, signal_frame, phase = sample
            if self.input_transform is not None:
                frame = self.input_transform(frame)
                signal_frame = self.input_transform(signal_frame)
            if self.target_transform is not None:
                phase = self.target_transform(phase)
            return frame, signal_frame, phase

        raise ValueError(f"Expected a 2-tuple or 3-tuple sample, got length {len(sample)}.")
