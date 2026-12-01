"""Dataset statistics parsing and wavelength constants."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Union

WAVELENGTH_UM = 0.658

_STATS_PATTERN = re.compile(
    r"^\s*Mean\s*:\s*([^,\s]+)\s*,\s*Std\s*:\s*([^\s]+)\s*$"
)
PathLike = Union[str, Path]


@dataclass(frozen=True)
class DatasetStats:
    """Immutable detector-frame normalization statistics and WFS wavelength."""

    mean: float
    std: float
    wavelength_um: float = WAVELENGTH_UM

    def __post_init__(self) -> None:
        if not math.isfinite(self.mean):
            raise ValueError(f"DatasetStats.mean must be finite, got {self.mean}.")
        if not math.isfinite(self.std) or self.std <= 0.0:
            raise ValueError(f"DatasetStats.std must be finite and > 0, got {self.std}.")
        if not math.isfinite(self.wavelength_um) or self.wavelength_um <= 0.0:
            raise ValueError(
                f"DatasetStats.wavelength_um must be finite and > 0, got {self.wavelength_um}."
            )

    @classmethod
    def from_file(
        cls,
        path: PathLike,
        wavelength_um: float = WAVELENGTH_UM,
    ) -> DatasetStats:
        """Parse ``Mean: <float>, Std: <float>`` from ``wds_stats.txt``."""
        stats_path = Path(path)
        text = stats_path.read_text(encoding="utf-8")
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
        match = _STATS_PATTERN.match(first_line)
        if match is None:
            raise ValueError(
                f"Invalid stats format in {stats_path}: expected 'Mean: <float>, Std: <float>', "
                f"got {first_line!r}."
            )
        mean = float(match.group(1))
        std = float(match.group(2))
        return cls(mean=mean, std=std, wavelength_um=float(wavelength_um))
