"""Evaluation metrics and benchmark runners."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "BAND_NAMES": "ultimate_project.evaluation.psfr_eval",
    "EVAL_MODES": "ultimate_project.evaluation.runners",
    "FIELD_ZONES": "ultimate_project.evaluation.psfr_eval",
    "PolychromaticDLReference": "ultimate_project.evaluation.psfr_eval",
    "RADIAL_ZONES": "ultimate_project.evaluation.psfr_eval",
    "StampGridGeometry": "ultimate_project.evaluation.psfr_eval",
    "analytical_pixel_scale_mas": "ultimate_project.evaluation.psfr_eval",
    "build_stamp_grid_geometry": "ultimate_project.evaluation.psfr_eval",
    "calculate_marechal_strehl": "ultimate_project.evaluation.metrics",
    "calculate_mse": "ultimate_project.evaluation.metrics",
    "calculate_piston_removed_mse": "ultimate_project.evaluation.metrics",
    "compute_stamp_wing_and_mtf_metrics": "ultimate_project.evaluation.psfr_eval",
    "evaluate_klvariance": "ultimate_project.evaluation.runners",
    "evaluate_phase_window": "ultimate_project.evaluation.psfr_eval",
    "evaluate_psf_stamp_batch": "ultimate_project.evaluation.psfr_eval",
    "evaluate_rmse": "ultimate_project.evaluation.runners",
    "predict_opd": "ultimate_project.evaluation.runners",
    "pupil_masked_mse": "ultimate_project.evaluation.metrics",
    "reduce_mean": "ultimate_project.evaluation.metrics",
    "reduce_sum_count": "ultimate_project.evaluation.metrics",
    "resolve_exposure_pixel_scales_mas": "ultimate_project.evaluation.psfr_eval",
    "run_evaluation": "ultimate_project.evaluation.runners",
    "run_psfr_compare_eval": "ultimate_project.evaluation.psfr_eval",
    "run_psfr_eval": "ultimate_project.evaluation.psfr_eval",
}

__all__ = sorted(_EXPORTS)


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
