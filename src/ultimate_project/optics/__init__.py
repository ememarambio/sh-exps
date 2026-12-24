"""Optical pupil modeling, Karhunen-Loeve modal basis synthesis, and Fraunhofer propagation."""

from __future__ import annotations

import importlib
from typing import Any

from ultimate_project.optics.pupil import (
    DEFAULT_PUPIL_GRID,
    PUPIL_SUPPORT_EPS,
    SPIDER_ANGLE_DEG,
    SPIDER_OFFSET_M,
    SPIDER_THICK_M,
    SUBARU_DIAMETER_M,
    SUBARU_SECONDARY_M,
)

_EXPORTS: dict[str, str] = {
    "IRCS_20MAS_PIXEL_SCALE_MAS": "ultimate_project.optics.ircs_filters",
    "IRCS_52MAS_PIXEL_SCALE_MAS": "ultimate_project.optics.ircs_filters",
    "PolychromaticMeanOTFAccumulator": "ultimate_project.optics.polychromatic",
    "SpectralFilter": "ultimate_project.optics.polychromatic",
    "all_anisotropic_hann_psd_from_logits": "ultimate_project.optics.polychromatic",
    "all_anisotropic_uncertainty_logit_dim": "ultimate_project.optics.polychromatic",
    "all_anisotropic_uncertainty_structure_function_from_logits": "ultimate_project.optics.polychromatic",
    "analytical_pixel_scale_mas": "ultimate_project.optics.polychromatic",
    "batched_separable_matrix_dtft": "ultimate_project.optics.polychromatic",
    "build_batched_dtft_matrices": "ultimate_project.optics.polychromatic",
    "build_compact_hann_psd_templates": "ultimate_project.optics.polychromatic",
    "build_dtft_matrices": "ultimate_project.optics.polychromatic",
    "build_dyadic_octave_hann_psd_templates": "ultimate_project.optics.polychromatic",
    "build_kl_modes": "ultimate_project.optics.kl_modes",
    "calibrated_amplitude": "ultimate_project.optics.propagation",
    "canonical_h_filter": "ultimate_project.optics.polychromatic",
    "canonical_j_filter": "ultimate_project.optics.polychromatic",
    "canonical_ks_filter": "ultimate_project.optics.polychromatic",
    "chebyshev_psf_quadrature": "ultimate_project.optics.polychromatic",
    "cholesky_tip_tilt_structure_function": "ultimate_project.optics.polychromatic",
    "coherent_pupil_lag_otf": "ultimate_project.optics.polychromatic",
    "compact_hann_psd_from_logits": "ultimate_project.optics.polychromatic",
    "cov_matrix": "ultimate_project.optics.kl_modes",
    "de_tilted_chebyshev_coherent_otf": "ultimate_project.optics.polychromatic",
    "fit_exposure_mean_tilt": "ultimate_project.optics.polychromatic",
    "generate_subaru_pupil": "ultimate_project.optics.pupil",
    "integrated_on_axis_psf": "ultimate_project.optics.propagation",
    "integrated_polychromatic_on_axis_psf": "ultimate_project.optics.polychromatic",
    "interpolate_chebyshev_otf_slice": "ultimate_project.optics.polychromatic",
    "ircs_h_filter": "ultimate_project.optics.ircs_filters",
    "ircs_j_filter": "ultimate_project.optics.ircs_filters",
    "ircs_kp_filter": "ultimate_project.optics.ircs_filters",
    "load_or_generate_pupil": "ultimate_project.optics.pupil",
    "maunakea_ciddor_refractivity": "ultimate_project.optics.polychromatic",
    "psd_to_structure_function": "ultimate_project.optics.polychromatic",
    "save_pupil": "ultimate_project.optics.pupil",
    "separable_matrix_dtft": "ultimate_project.optics.polychromatic",
    "synthesize_polychromatic_psf_from_otf_nodes": "ultimate_project.optics.polychromatic",
    "uncertainty_logit_dim": "ultimate_project.optics.polychromatic",
    "uncertainty_pupil_lag_otf": "ultimate_project.optics.polychromatic",
    "uncertainty_structure_function_from_logits": "ultimate_project.optics.polychromatic",
}

__all__ = [
    "DEFAULT_PUPIL_GRID",
    "IRCS_20MAS_PIXEL_SCALE_MAS",
    "IRCS_52MAS_PIXEL_SCALE_MAS",
    "PUPIL_SUPPORT_EPS",
    "SPIDER_ANGLE_DEG",
    "SPIDER_OFFSET_M",
    "SPIDER_THICK_M",
    "SUBARU_DIAMETER_M",
    "SUBARU_SECONDARY_M",
    "PolychromaticMeanOTFAccumulator",
    "SpectralFilter",
    "all_anisotropic_hann_psd_from_logits",
    "all_anisotropic_uncertainty_logit_dim",
    "all_anisotropic_uncertainty_structure_function_from_logits",
    "analytical_pixel_scale_mas",
    "batched_separable_matrix_dtft",
    "build_batched_dtft_matrices",
    "build_compact_hann_psd_templates",
    "build_dtft_matrices",
    "build_dyadic_octave_hann_psd_templates",
    "build_kl_modes",
    "calibrated_amplitude",
    "canonical_h_filter",
    "canonical_j_filter",
    "canonical_ks_filter",
    "chebyshev_psf_quadrature",
    "cholesky_tip_tilt_structure_function",
    "coherent_pupil_lag_otf",
    "compact_hann_psd_from_logits",
    "cov_matrix",
    "de_tilted_chebyshev_coherent_otf",
    "fit_exposure_mean_tilt",
    "generate_subaru_pupil",
    "integrated_on_axis_psf",
    "integrated_polychromatic_on_axis_psf",
    "interpolate_chebyshev_otf_slice",
    "ircs_h_filter",
    "ircs_j_filter",
    "ircs_kp_filter",
    "load_or_generate_pupil",
    "maunakea_ciddor_refractivity",
    "psd_to_structure_function",
    "save_pupil",
    "separable_matrix_dtft",
    "synthesize_polychromatic_psf_from_otf_nodes",
    "uncertainty_logit_dim",
    "uncertainty_pupil_lag_otf",
    "uncertainty_structure_function_from_logits",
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
