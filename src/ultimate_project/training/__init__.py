"""Training orchestration, optimizers, schedules, checkpoints, precision, and LR sweeps."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "LAYERSCALE_LOG_INTERVAL": "ultimate_project.training.psfr_telemetry",
    "LOG_FIG_EVERY": "ultimate_project.training.trainer",
    "LOG_HIST_EVERY": "ultimate_project.training.trainer",
    "LOG_SCALARS_EVERY": "ultimate_project.training.trainer",
    "MAX_PROBES_DIR_BYTES": "ultimate_project.training.psfr_telemetry",
    "MAX_PROBE_SNAPSHOT_BYTES": "ultimate_project.training.psfr_telemetry",
    "PRETRAIN_EVAL_MODAL_FIGURE_TAG": "ultimate_project.training.psfr_telemetry",
    "PRETRAIN_PROBE_FIGURE_TAG": "ultimate_project.training.psfr_telemetry",
    "PSFR_TB_FIGURE_DPI": "ultimate_project.training.psfr_telemetry",
    "PSFR_TB_LOG10_EPS": "ultimate_project.training.psfr_telemetry",
    "SUPERVISED_PROBE_FIGURE_TAG": "ultimate_project.training.psfr_telemetry",
    "COMMAND_MODE_CHOICES": "ultimate_project.training.psfr_runners",
    "EVAL_POLYCHROMATIC_IRCS_10S_FIGURE_TAG": "ultimate_project.training.psfr_telemetry",
    "EVAL_PROBE_10S_FIGURE_TAG": "ultimate_project.training.psfr_telemetry",
    "EVAL_WIDEFIELD_10S_FIGURE_TAG": "ultimate_project.training.psfr_telemetry",
    "EVAL_WIDEFIELD_FIGURE_TAG": "ultimate_project.training.psfr_telemetry",
    "PSFR_SCHEDULE_CHOICES": "ultimate_project.training.schedules",
    "PSF_SHAPE_LOSS_CHOICES": "ultimate_project.training.psfr_losses",
    "accumulate_pretrain_eval_step": "ultimate_project.training.psfr_runners",
    "autocast_context": "ultimate_project.training.precision",
    "broadcast_object": "ultimate_project.training.distributed",
    "build_exposure_optimizers": "ultimate_project.training.optimizers",
    "build_hybrid_optimizers": "ultimate_project.training.optimizers",
    "build_optimizers": "ultimate_project.training.optimizers",
    "build_pretrainer_optimizers": "ultimate_project.training.optimizers",
    "build_probe_step_schedule": "ultimate_project.training.psfr_telemetry",
    "check_mps_bf16": "ultimate_project.training.psfr_runners",
    "cleanup_distributed": "ultimate_project.training.distributed",
    "clear_encoder_grads": "ultimate_project.training.optimizers",
    "clip_psfr_grad_norms": "ultimate_project.training.optimizers",
    "companion_checkpoint_path": "ultimate_project.training.psfr_runners",
    "companion_history_path": "ultimate_project.training.psfr_telemetry",
    "companion_probes_dir": "ultimate_project.training.psfr_telemetry",
    "compute_layerscale_rms": "ultimate_project.training.psfr_telemetry",
    "compute_update_counts": "ultimate_project.training.schedules",
    "create_psfr_summary_writer": "ultimate_project.training.psfr_telemetry",
    "create_summary_writer": "ultimate_project.training.trainer",
    "encoder_training_settings": "ultimate_project.training.psfr_runners",
    "ensure_tensorboard_available": "ultimate_project.training.psfr_telemetry",
    "evaluate_validation": "ultimate_project.training.trainer",
    "exp_lr": "ultimate_project.training.schedules",
    "extract_pretrain_probe_scalars": "ultimate_project.training.psfr_telemetry",
    "extract_supervised_probe_scalars": "ultimate_project.training.psfr_telemetry",
    "find_latest_checkpoint": "ultimate_project.training.checkpoints",
    "forward_dl_model": "ultimate_project.training.trainer",
    "freeze_encoder_for_step": "ultimate_project.training.optimizers",
    "get_cuda_mem_gb": "ultimate_project.training.distributed",
    "get_lr": "ultimate_project.training.optimizers",
    "is_main_process": "ultimate_project.training.distributed",
    "linear_cooldown_lr": "ultimate_project.training.schedules",
    "linear_warmup_lr": "ultimate_project.training.schedules",
    "load_checkpoint": "ultimate_project.training.checkpoints",
    "load_lr_test_records": "ultimate_project.training.schedules",
    "log_pretrain_eval_to_tensorboard": "ultimate_project.training.psfr_telemetry",
    "log_pretrain_probe_to_tensorboard": "ultimate_project.training.psfr_telemetry",
    "log_psfr_eval_to_tensorboard": "ultimate_project.training.psfr_telemetry",
    "log_supervised_probe_to_tensorboard": "ultimate_project.training.psfr_telemetry",
    "make_batched_pupil": "ultimate_project.training.distributed",
    "make_scaler": "ultimate_project.training.precision",
    "normalize_psf_stamps": "ultimate_project.training.psfr_losses",
    "optimizer_to_device": "ultimate_project.training.distributed",
    "partition_exposure_encoder_decoder_parameters": "ultimate_project.training.optimizers",
    "partition_exposure_parameters": "ultimate_project.training.optimizers",
    "partition_pretrainer_parameters": "ultimate_project.training.optimizers",
    "psf_hellinger_flux_losses": "ultimate_project.training.psfr_losses",
    "psfr_schedule_bounds": "ultimate_project.training.schedules",
    "psfr_schedule_lr": "ultimate_project.training.schedules",
    "render_polychromatic_ircs_eval_figure": "ultimate_project.training.psfr_telemetry",
    "render_pretrain_eval_modal_figure": "ultimate_project.training.psfr_telemetry",
    "render_pretrain_probe_figure": "ultimate_project.training.psfr_telemetry",
    "render_psfr_eval_figure": "ultimate_project.training.psfr_telemetry",
    "render_supervised_probe_figure": "ultimate_project.training.psfr_telemetry",
    "resolve_device": "ultimate_project.training.distributed",
    "resolve_pretrain_sobol_hyperparams": "ultimate_project.training.psfr_runners",
    "resolve_psfr_purge_step": "ultimate_project.training.psfr_telemetry",
    "resolve_qr_lr_bounds": "ultimate_project.training.schedules",
    "resolve_resume_path": "ultimate_project.training.checkpoints",
    "run_const_lr_sweep": "ultimate_project.training.lr_search",
    "run_lr_range_test": "ultimate_project.training.lr_search",
    "run_psfr_calibrate_flux": "ultimate_project.training.psfr_runners",
    "run_psfr_lr_range": "ultimate_project.training.psfr_sweep",
    "run_psfr_pretrain": "ultimate_project.training.psfr_runners",
    "run_psfr_pretrain_eval": "ultimate_project.training.psfr_runners",
    "run_psfr_profile": "ultimate_project.training.psfr_runners",
    "run_psfr_sobol_sweep": "ultimate_project.training.psfr_sweep",
    "run_psfr_train": "ultimate_project.training.psfr_runners",
    "run_short_adamw_trial": "ultimate_project.training.lr_search",
    "run_short_trial": "ultimate_project.training.lr_search",
    "run_sobol_sweep": "ultimate_project.training.lr_search",
    "run_training": "ultimate_project.training.trainer",
    "save_checkpoint": "ultimate_project.training.checkpoints",
    "seed_everything": "ultimate_project.training.distributed",
    "set_all_lrs": "ultimate_project.training.optimizers",
    "set_lr": "ultimate_project.training.optimizers",
    "setup_distributed": "ultimate_project.training.distributed",
    "sobol_sample_adamw": "ultimate_project.training.schedules",
    "split_muon_adamw_params": "ultimate_project.training.optimizers",
    "step_hybrid_optimizers": "ultimate_project.training.optimizers",
    "step_optimizers": "ultimate_project.training.optimizers",
    "suggest_lr_window": "ultimate_project.training.schedules",
    "supervised_losses": "ultimate_project.training.psfr_losses",
    "unwrap_model": "ultimate_project.training.distributed",
    "validate_psfr_schedule": "ultimate_project.training.schedules",
    "zero_optimizers": "ultimate_project.training.optimizers",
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
