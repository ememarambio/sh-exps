"""Training plots, TensorBoard helpers, ViT attention rollout, and PSFR digital-paper visualizations."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "DEFAULT_DPI": "ultimate_project.visualization.digital_paper",
    "DEFAULT_FPS": "ultimate_project.visualization.digital_paper",
    "DEFAULT_SPECULA_INSETS_PATH": "ultimate_project.visualization.psfr_probes",
    "JOURNAL_WIDTH_IN": "ultimate_project.visualization.digital_paper",
    "MAX_PHASE_SLICED_TILES": "ultimate_project.visualization.psfr_probes",
    "MAX_PROBE_BUNDLE_BYTES": "ultimate_project.visualization.psfr_probes",
    "MAX_PSF_SLICED_QUERIES": "ultimate_project.visualization.psfr_probes",
    "MODEL_DISPLAY_NAME": "ultimate_project.visualization.psfr_probes",
    "PALETTE": "ultimate_project.visualization.digital_paper",
    "PAPER_FIGURE_STEMS": "ultimate_project.visualization.digital_paper",
    "SIMULATOR_DISPLAY_NAME": "ultimate_project.visualization.psfr_probes",
    "compute_attention_rollout": "ultimate_project.visualization.attention",
    "decode_full_frame_multimae_probes": "ultimate_project.visualization.psfr_probes",
    "export_web_companion_bundle": "ultimate_project.visualization.digital_paper",
    "extract_encoder_pca_and_register_probes": "ultimate_project.visualization.psfr_probes",
    "extract_phase_query_sliced_attention": "ultimate_project.visualization.psfr_probes",
    "extract_psf_query_sliced_attention": "ultimate_project.visualization.psfr_probes",
    "log_line": "ultimate_project.visualization.training_plots",
    "log_model_histograms": "ultimate_project.visualization.training_plots",
    "log_validation_figure_from_batch": "ultimate_project.visualization.training_plots",
    "plot_q2s_attention": "ultimate_project.visualization.attention",
    "project_tokens_pca_rgb": "ultimate_project.visualization.psfr_probes",
    "render_paper_suite": "ultimate_project.visualization.digital_paper",
    "run_psfr_probes": "ultimate_project.visualization.psfr_probes",
    "run_psfr_render_paper": "ultimate_project.visualization.digital_paper",
    "show_batch_training": "ultimate_project.visualization.training_plots",
    "spin2_whisker_endpoints": "ultimate_project.visualization.digital_paper",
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
