"""Optical pupil modeling, Karhunen-Loeve modal basis synthesis, and Fraunhofer propagation."""

from ultimate_project.optics.kl_modes import build_kl_modes, cov_matrix
from ultimate_project.optics.propagation import (
    calibrated_amplitude,
    integrated_on_axis_psf,
)
from ultimate_project.optics.pupil import (
    DEFAULT_PUPIL_GRID,
    SPIDER_ANGLE_DEG,
    SPIDER_OFFSET_M,
    SPIDER_THICK_M,
    SUBARU_DIAMETER_M,
    SUBARU_SECONDARY_M,
    generate_subaru_pupil,
    load_or_generate_pupil,
    save_pupil,
)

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
