# Proposal

## Why

With the repository advancing toward deep-learning wavefront and Subaru/ULTIMATE closed-loop wide-field PSF reconstruction, carrying the SPIE 2026 modal MAP linear baselines (`map_twcog`, `map_crlb`), thresholded WCoG centroiding, and 3-field `noisetest` noise-decomposition pipeline adds ~1,200 lines of calibration, covariance, CLI, and unstandardized/triplet loader complexity that is no longer part of active development. Preserving the complete refactored SPIE 2026 benchmark on a dedicated `spie2026-refactor` branch (at `main` `3ae6c85`) lets the active codebase focus cleanly on neural reconstructors (`vit`, `unet`, and `psfr`) while retaining full Karhunen-Loève modal evaluation (`kl_modes.py`).

## What Changes

- **Preserve refactored SPIE 2026 benchmark branch**: Keep `spie2026` (`1dadd48`) untouched and create + push `spie2026-refactor` at `main` (`3ae6c85` -> `origin/spie2026-refactor`) before removing linear-model code, preserving MAP reconstructors, `noisetest`, and historical SPIE 2026 checkpoint compatibility.
- **BREAKING — Remove MAP linear reconstructors and TWCoG slope estimator**: Delete `src/ultimate_project/models/linear.py` (`SHWFSModalMAPLiveReconstructor`, `SHWFSWeightedCentroid`, `build_map_reconstructor`, `calculate_average_frame`, `compute_subap_mask`, `extract_subapertures`), narrow `MODEL_CHOICES` in `ultimate_project.models` to `("vit", "unet")`, and drop MAP-only keyword arguments plus the unused `subap_mask` argument from `build_model()` and `denseViT5` (preserving `vit` and `unet` `state_dict` formats unchanged).
- **BREAKING — Remove standalone `data/decoding.py`, linear loaders, and 3-field triplet decoding**: Delete `src/ultimate_project/data/decoding.py` (`decode_pair`, `decode_triplet`) and remove `build_linear_calib_loader` and `build_linear_test_loader` from `ultimate_project.data`. Inline 2-field `(frame.npy, phase.npy)` WebDataset decoding directly into `src/ultimate_project/data/loaders.py` (ignoring any extra tar keys such as `signal_frame.npy`) and restrict `TupleTransform` in `src/ultimate_project/data/transforms.py` to standardized 2-tuples `(frame, phase)`.
- **BREAKING — Remove `noisetest` evaluation mode and MAP CLI flags**: Remove `evaluate_noisetest` from `ultimate_project.evaluation`, narrowing `EVAL_MODES` to `("rmse", "klvariance")` while retaining `src/ultimate_project/optics/kl_modes.py` (`build_kl_modes`) for `klvariance`. Tighten `ultimate-project eval` in `src/ultimate_project/cli.py` to require both `--stats-path` and `--weights-path`, and remove the nine MAP-only CLI flags (`--calib-shards`, `--calib-batch-size`, `--map-cache`, `--signal-map-cache`, `--map-num-modes`, `--max-calib-samples`, `--sigma-ron`, `--threshold-sigma`, `--threshold-fraction`).
- **Update documentation and test suite**: Remove MAP and `noisetest` sections/cases across `README.md`, `tests/test_models.py`, `tests/test_data.py`, `tests/test_evaluation.py`, `tests/test_cli.py`, and `tests/test_closedloop_psf.py`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `wavefront-reconstructors`: Remove TWCoG slope estimation and modal MAP (`map_twcog`, `map_crlb`) requirements, narrow the single-frame model registry to `("vit", "unet")`, and drop the unused `subap_mask` constructor parameter on `denseViT5`.
- `wavefront-evaluation-and-cli`: Remove the `noisetest` noise-decomposition requirement, narrow `rmse` and `klvariance` model support to `vit` and `unet`, require `--stats-path` and `--weights-path` on CLI `eval`, and drop MAP-specific CLI flags.
- `shwfs-data-and-optics`: Replace dual-schema pair/triplet decoding and unstandardized MAP loader requirements with strictly standardized 2-tuple `(frame, phase)` WebDataset loading (tolerant of extra tar entries) while keeping Subaru pupil and KL modal basis synthesis intact.
- `closedloop-psf-reconstructors`: Update the single-frame registry preservation check in package integration scenarios from `("vit", "unet", "map_twcog", "map_crlb")` to `("vit", "unet")`.

## Impact

- **Deleted modules**: `src/ultimate_project/models/linear.py`, `src/ultimate_project/data/decoding.py`.
- **Modified package modules**: `src/ultimate_project/models/__init__.py`, `src/ultimate_project/models/densevit.py`, `src/ultimate_project/data/__init__.py`, `src/ultimate_project/data/loaders.py`, `src/ultimate_project/data/transforms.py`, `src/ultimate_project/evaluation/__init__.py`, `src/ultimate_project/evaluation/runners.py`, `src/ultimate_project/cli.py`.
- **Untouched subsystems & checkpoints**: All `vit` (`denseViT5`), `unet` (`DensePhaseUNet` including historical SPIE 2026 `.pt` checkpoints), `optics/pupil.py`, `optics/kl_modes.py`, `optics/propagation.py`, `data/specula.py`, and closed-loop `PSFReconstructionTransformer` / `TubeMaskPretrainer` modules and `state_dict` layouts remain unchanged.
- **Git branches**: Adds `spie2026-refactor` at `3ae6c85` (`main`) and pushes `origin/spie2026-refactor`; leaves `spie2026` (`1dadd48`) unmodified.
