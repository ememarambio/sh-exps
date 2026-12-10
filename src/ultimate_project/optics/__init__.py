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
    "SpectralFilter": "ultimate_project.optics.polychromatic",
    "analytical_pixel_scale_mas": "ultimate_project.optics.polychromatic",
    "build_dtft_matrices": "ultimate_project.optics.polychromatic",
    "build_kl_modes": "ultimate_project.optics.kl_modes",
    "build_polar_psd_templates": "ultimate_project.optics.polychromatic",
    "calibrated_amplitude": "ultimate_project.optics.propagation",
    "canonical_h_filter": "ultimate_project.optics.polychromatic",
    "canonical_j_filter": "ultimate_project.optics.polychromatic",
    "canonical_ks_filter": "ultimate_project.optics.polychromatic",
    "coherent_pupil_lag_otf": "ultimate_project.optics.polychromatic",
    "cov_matrix": "ultimate_project.optics.kl_modes",
    "generate_subaru_pupil": "ultimate_project.optics.pupil",
    "integrated_on_axis_psf": "ultimate_project.optics.propagation",
    "integrated_polychromatic_on_axis_psf": "ultimate_project.optics.polychromatic",
    "load_or_generate_pupil": "ultimate_project.optics.pupil",
    "polar_psd_from_logits": "ultimate_project.optics.polychromatic",
    "psd_to_structure_function": "ultimate_project.optics.polychromatic",
    "save_pupil": "ultimate_project.optics.pupil",
    "separable_matrix_dtft": "ultimate_project.optics.polychromatic",
    "uncertainty_pupil_lag_otf": "ultimate_project.optics.polychromatic",
}

__all__ = [
    "DEFAULT_PUPIL_GRID",
    "SPIDER_ANGLE_DEG",
    "SPIDER_OFFSET_M",
    "SPIDER_THICK_M",
    "SUBARU_DIAMETER_M",
    "SUBARU_SECONDARY_M",
    "SpectralFilter",
    "analytical_pixel_scale_mas",
    "build_dtft_matrices",
    "build_kl_modes",
    "build_polar_psd_templates",
    "calibrated_amplitude",
    "canonical_h_filter",
    "canonical_j_filter",
    "canonical_ks_filter",
    "coherent_pupil_lag_otf",
    "cov_matrix",
    "generate_subaru_pupil",
    "integrated_on_axis_psf",
    "integrated_polychromatic_on_axis_psf",
    "load_or_generate_pupil",
    "polar_psd_from_logits",
    "psd_to_structure_function",
    "save_pupil",
    "separable_matrix_dtft",
    "uncertainty_pupil_lag_otf",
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
