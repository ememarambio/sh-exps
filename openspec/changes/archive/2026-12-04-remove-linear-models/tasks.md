# Tasks

## 1. Preserve Refactored SPIE 2026 Benchmark Branch

- [x] 1.1 Verify `spie2026` points to `1dadd48` and `main` points to `3ae6c85`, create `spie2026-refactor` at `3ae6c85`, push `origin/spie2026-refactor`, and verify with `git rev-parse spie2026 spie2026-refactor origin/spie2026-refactor`

## 2. Remove Linear Reconstructors and Narrow Model Registry

- [x] 2.1 Delete `src/ultimate_project/models/linear.py`, drop `subap_mask` from `denseViT5.__init__` in `src/ultimate_project/models/densevit.py`, narrow `MODEL_CHOICES` to `("vit", "unet")`, and remove MAP/TWCoG exports and keyword arguments from `src/ultimate_project/models/__init__.py`, verifying `python -c "import ultimate_project.models as m; assert m.MODEL_CHOICES == ('vit', 'unet') and not hasattr(m, 'SHWFSModalMAPLiveReconstructor')"`
- [x] 2.2 Update `tests/test_models.py` and `tests/test_closedloop_psf.py` to remove MAP/TWCoG test cases, assert `MODEL_CHOICES == ("vit", "unet")`, rejection of `"map_twcog"`/`"map_crlb"`/`"shvit"`, and `TypeError` on `subap_mask`, and verify `pytest tests/test_models.py tests/test_closedloop_psf.py` passes (including strict `state_dict` round-trips, SPIE 2026 `unet` checkpoint loading, outside-pupil zero masking, and Fraunhofer Parseval/Maréchal invariants)

## 3. Inline Two-Field WebDataset Loading and Remove Triplet/Linear Loaders

- [x] 3.1 Delete `src/ultimate_project/data/decoding.py`, inline 2-field `(frame.npy, phase.npy)` `.npy` decoding into `src/ultimate_project/data/loaders.py` (ignoring extra shard keys such as `signal_frame.npy`), remove `build_linear_calib_loader`, `build_linear_test_loader`, and `triplet` arguments from `loaders.py` and `src/ultimate_project/data/__init__.py`, and restrict `TupleTransform` in `src/ultimate_project/data/transforms.py` to 2-tuples, verifying `python -c "import ultimate_project.data as d; assert not hasattr(d, 'decode_pair') and not hasattr(d, 'build_linear_test_loader')"`
- [x] 3.2 Update `tests/test_data.py` to verify standardized 2-tuple `(frame, phase)` loading across both 2-field and legacy 3-field `.tar` shards, `ValueError` on non-2-tuple `TupleTransform` inputs, independent `wds_stats.txt` `(frame - mean) / std` normalization, and `2*pi rad -> 0.658 um` OPD conversion via `pytest tests/test_data.py`

## 4. Remove Noisetest Evaluation, Tighten CLI Eval, and Update Docs

- [x] 4.1 Remove `evaluate_noisetest` and all MAP calibration, `signal_model`, and 3-tuple batch branches from `src/ultimate_project/evaluation/runners.py` and `src/ultimate_project/evaluation/__init__.py` so `EVAL_MODES == ("rmse", "klvariance")` while keeping `src/ultimate_project/optics/kl_modes.py` intact; update `tests/test_evaluation.py` and verify `pytest tests/test_evaluation.py tests/test_metrics.py tests/test_optics.py` passes (covering piston invariance, Maréchal Strehl, dynamic-length `rmse`, and orthonormal von Kármán KL modal projection across target devices)
- [x] 4.2 Update `src/ultimate_project/cli.py`, `tests/test_cli.py`, and `README.md` to require both `--stats-path` and `--weights-path` on `ultimate-project eval`, remove the nine MAP-only CLI flags (`--calib-shards`, `--calib-batch-size`, `--map-cache`, `--signal-map-cache`, `--map-num-modes`, `--max-calib-samples`, `--sigma-ron`, `--threshold-sigma`, `--threshold-fraction`), update single-frame documentation in `README.md` to reflect `vit`/`unet` and `{rmse, klvariance}`, and verify `pytest tests/test_cli.py` passes

## 5. End-to-End Integration Verification

- [x] 5.1 Run `pytest -v`, verify zero stale references to `models.linear`, `data.decoding`, `map_twcog`, `map_crlb`, or `evaluate_noisetest` remain in `src/`, `tests/`, and `README.md`, verify untracked paths (`output/`, `__marimo__/`, `presentation/`) remain untouched, and run `openspec validate remove-linear-models --strict`

## Workflow follow-up

- Sync delta specs and archive `remove-linear-models` once implementation and test verification pass (`openspec archive remove-linear-models`).
