"""Evaluation metrics and benchmark runners."""

from ultimate_project.evaluation.metrics import (
    calculate_marechal_strehl,
    calculate_mse,
    calculate_piston_removed_mse,
    pupil_masked_mse,
    reduce_mean,
    reduce_sum_count,
)
from ultimate_project.evaluation.psfr_eval import (
    BAND_NAMES,
    FIELD_ZONES,
    RADIAL_ZONES,
    StampGridGeometry,
    analytical_pixel_scale_mas,
    build_stamp_grid_geometry,
    compute_stamp_wing_and_mtf_metrics,
    evaluate_phase_window,
    evaluate_psf_stamp_batch,
    resolve_exposure_pixel_scales_mas,
    run_psfr_eval,
)
from ultimate_project.evaluation.runners import (
    EVAL_MODES,
    evaluate_klvariance,
    evaluate_rmse,
    predict_opd,
    run_evaluation,
)

__all__ = [
    "BAND_NAMES",
    "EVAL_MODES",
    "FIELD_ZONES",
    "RADIAL_ZONES",
    "StampGridGeometry",
    "analytical_pixel_scale_mas",
    "build_stamp_grid_geometry",
    "calculate_marechal_strehl",
    "calculate_mse",
    "calculate_piston_removed_mse",
    "compute_stamp_wing_and_mtf_metrics",
    "evaluate_klvariance",
    "evaluate_phase_window",
    "evaluate_psf_stamp_batch",
    "evaluate_rmse",
    "predict_opd",
    "pupil_masked_mse",
    "reduce_mean",
    "reduce_sum_count",
    "resolve_exposure_pixel_scales_mas",
    "run_evaluation",
    "run_psfr_eval",
]

