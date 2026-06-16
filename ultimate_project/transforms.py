# src/ultimate_project/transforms.py

import torch

class PhaseRadToMicrons:
    def __init__(self, wavelength_um: float):
        if wavelength_um <= 0:
            raise ValueError("wavelength_um must be > 0")
        self.wavelength_um = float(wavelength_um)

    def __call__(self, phase: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(phase):
            phase = torch.as_tensor(phase, dtype=torch.float32)
        return phase * (self.wavelength_um / (2 * torch.pi))


class PhaseMicronsToRad:
    """Convert OPD in micrometers to optical phase in radians.
    
    Input:
        opd_um: torch.Tensor
    Args:
    wavelength_um: wavelength in micrometers
    """
    def __init__(self, wavelength_um: float):
        if wavelength_um <= 0:
            raise ValueError("wavelength_um must be > 0")
        self.wavelength_um = float(wavelength_um)

    def __call__(self, opd_um: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(opd_um):
            opd_um = torch.as_tensor(opd_um, dtype=torch.float32)
        return opd_um * (2 * torch.pi / self.wavelength_um)

    def __repr__(self):
        return f"{self.__class__.__name__}(wavelength_um={self.wavelength_um})"


class TupleTransform:
    def __init__(self, input_transform=None, target_transform=None):
        self.input_transform = input_transform
        self.target_transform = target_transform

    def __call__(self, sample):
        if len(sample) == 2:
            x, z = sample
        elif len(sample) == 3:
            x, y, z = sample
        if self.input_transform is not None:
            x = self.input_transform(x)
            if len(sample) == 3:
                y = self.input_transform(y)
        if self.target_transform is not None:
            z = self.target_transform(z)
        if len(sample) == 2:
            return x, z
        if len(sample) == 3:
            return x, y, z
