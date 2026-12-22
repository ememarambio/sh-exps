"""WebDataset transforms, statistics, loader builders, and SPECULA readers."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "DatasetStats": "ultimate_project.data.stats",
    "ExposureSampleRef": "ultimate_project.data.specula",
    "PhaseRadToMicrons": "ultimate_project.data.transforms",
    "SpeculaEvalDataset": "ultimate_project.data.specula",
    "SpeculaPretrainDataset": "ultimate_project.data.specula",
    "SpeculaSupervisedDataset": "ultimate_project.data.specula",
    "StandardizeFrame": "ultimate_project.data.transforms",
    "TarArraySlice": "ultimate_project.data.specula",
    "TupleTransform": "ultimate_project.data.transforms",
    "WAVELENGTH_UM": "ultimate_project.data.stats",
    "batch_tensor": "ultimate_project.data.specula",
    "build_epoch_train_loader": "ultimate_project.data.loaders",
    "build_specula_dataloader": "ultimate_project.data.specula",
    "build_test_loader": "ultimate_project.data.loaders",
    "build_train_loader": "ultimate_project.data.loaders",
    "build_val_loader": "ultimate_project.data.loaders",
    "coerce_exposure_ref": "ultimate_project.data.specula",
    "exposure_bands_nm": "ultimate_project.data.specula",
    "exposure_campaign": "ultimate_project.data.specula",
    "exposure_controller_commands": "ultimate_project.data.specula",
    "exposure_field_catalog": "ultimate_project.data.specula",
    "exposure_frames": "ultimate_project.data.specula",
    "exposure_meta": "ultimate_project.data.specula",
    "exposure_phase_and_psf_queries": "ultimate_project.data.specula",
    "exposure_psf_stamps": "ultimate_project.data.specula",
    "exposure_pupil": "ultimate_project.data.specula",
    "exposure_readings": "ultimate_project.data.specula",
    "exposure_residual_phase": "ultimate_project.data.specula",
    "exposure_run_id": "ultimate_project.data.specula",
    "exposure_window_sort_key": "ultimate_project.data.specula",
    "fold_sample_seed": "ultimate_project.data.specula",
    "read_exposures": "ultimate_project.data.specula",
    "read_supervised_exposures": "ultimate_project.data.specula",
    "resolve_long_psf_exposure_ref": "ultimate_project.data.specula",
    "resolve_specula_num_workers": "ultimate_project.data.specula",
    "run_psfr_index": "ultimate_project.data.specula",
    "sample_training_field_indices": "ultimate_project.data.specula",
    "select_stratified_field_indices": "ultimate_project.data.specula",
    "streaming_mean_psf_baseline": "ultimate_project.data.specula",
    "subsample_validation_records": "ultimate_project.data.specula",
    "training_phase_rms": "ultimate_project.data.specula",
    "training_scales": "ultimate_project.data.specula",
    "validate_command_timestamps": "ultimate_project.data.specula",
    "validate_disjoint_exposure_splits": "ultimate_project.data.specula",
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
