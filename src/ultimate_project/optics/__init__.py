"""Optical pupil modeling, Karhunen-Loeve modal basis synthesis, and Fraunhofer propagation."""

from __future__ import annotations

import importlib
from typing import Any

DEFAULT_PUPIL_GRID = 320
SPIDER_ANGLE_DEG = 51.75
SPIDER_OFFSET_M = 1.278
SPIDER_THICK_M = 0.224
SUBARU_DIAMETER_M = 7.92223
SUBARU_SECONDARY_M = 2.59767

_EXPORTS: dict[str, str] = {
    "build_kl_modes": "ultimate_project.optics.kl_modes",
    "calibrated_amplitude": "ultimate_project.optics.propagation",
    "cov_matrix": "ultimate_project.optics.kl_modes",
    "generate_subaru_pupil": "ultimate_project.optics.pupil",
    "integrated_on_axis_psf": "ultimate_project.optics.propagation",
    "load_or_generate_pupil": "ultimate_project.optics.pupil",
    "save_pupil": "ultimate_project.optics.pupil",
}

__all__ = [
    "DEFAULT_PUPIL_GRID",
    "SPIDER_ANGLE_DEG",
    "SPIDER_OFFSET_M",
    "SPIDER_THICK_M",
    "SUBARU_DIAMETER_M",
    "SUBARU_SECONDARY_M",
    "build_kl_modes",
    "calibrated_amplitude",
    "cov_matrix",
    "generate_subaru_pupil",
    "integrated_on_axis_psf",
    "load_or_generate_pupil",
    "save_pupil",
]


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
