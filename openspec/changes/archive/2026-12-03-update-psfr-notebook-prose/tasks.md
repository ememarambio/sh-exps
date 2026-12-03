# Tasks

## 1. Encoder and Decoder Prose Synchronization (`dev.py`)

- [x] 1.1 Update `telemetry_notes` in `dev.py` (following `docs/marimo-editor-recovery.md` cell replacement if a live Marimo session is attached, or direct file edit otherwise) to note `asinh` electron compression before the `7 × 7` subaperture projection, describe `OnAxisPhaseDecoder` per frame `t` across all `T` frames instead of `"frame 20"`, and clarify that auxiliary telemetry timestamps apply inside the encoder while `FieldPSFDecoder` reads time-invariant `memory.context` keys/values; verify with `python -c "from dev import app; app.run()"`
- [x] 1.2 Update `interleaved_notes`, `omega_notes`, and the one-line docstrings on `telemetry_times` and `InterleavedExposureEncoder` in `dev.py` so auxiliary instrument readings are described as full global self-attention tokens (bypassing register-only stages in `"omega"` mode and feeding `FieldPSFDecoder` via `memory.context`) and `(t, 0)` rotary packing covers all cross-frame encoder tokens; verify with `python -m scripts.check_exposure_notebook --attention-schedule`

## 2. Loss Helpers, Usage Example, and Pretraining Notes (`dev.py`)

- [x] 2.1 Update `phase_notes`, `psf_notes`, and `usage` in `dev.py` to reference `normalize_psf_stamps` and `supervised_losses(outputs, residual_phase, target_stamps, model.pupil, phase_rms=...)` (including automatic per-frame illuminated-pupil target piston removal, preserved predicted piston penalty, squared Hellinger shape + crop-flux MSE, un-divided stamp `ValueError` guard, and `memory.context` in `ExposureMemory`); verify all static Markdown strings parse cleanly via `python -c "import ast, pathlib; ast.parse(pathlib.Path('dev.py').read_text())"` and `python -m scripts.check_exposure_notebook`
- [x] 2.2 Update `pretraining_notes` in `dev.py` so `source_dropout` (`0.15`) explicitly covers every non-image source including applied DM commands (`"dm"`) and reconstruction prose reflects `KeyPosRotaryCrossBlock` (`K`-only 2D pupil Fourier + `{spot, dm_0..11, context}` embeddings, unshifted `V`, and relative 1D frame-time RoPE across hidden spots and all `TelemetryReadout` heads); verify `wind_pretraining_check` passes via `python -c "from dev import app; _, defs = app.run(); assert 'passed' in defs['wind_pretraining_check']"`

## 3. End-to-End Verification

- [x] 3.1 Run `git diff dev.py` to confirm only Markdown literals and docstrings changed, and run `pytest tests/test_closedloop_psf.py` plus `python -m scripts.check_exposure_notebook --attention-schedule` on CPU to verify all analytical Fraunhofer diffraction, tip/tilt, Maréchal, MultiMAE leakage, and encoder schedule invariants pass unchanged

## Workflow follow-up

- Run `openspec validate "update-psfr-notebook-prose"` and archive the change after implementation review is complete.
