# Proposal

## Why

Several Markdown cells, inline usage snippets, and docstrings in the closed-loop PSF-reconstruction transformer notebook (`dev.py`) lag behind the `2026-12-02` and `2026-12-03` conditioning, MultiMAE pretraining, and loss-guard refactors—or contain misleading phrasing (such as describing per-frame phase decoding in terms of "frame 20" and restricting `source_dropout` to "additional" sources rather than all non-image sources including applied DM commands). Synchronizing `dev.py` prose with the implemented `PSFReconstructionTransformer`, `TubeMaskPretrainer`, and `supervised_losses` code eliminates reader traps without altering any runtime behavior, model weights, or CLI contracts.

## What Changes

- Clarify `telemetry_notes` in `dev.py`:
  - Mention `asinh` electron compression in `CommandFrameEncoder.embed_visible` before the learned `7 × 7` subaperture linear projection.
  - Rewrite the on-axis phase decoder summary directly in terms of each frame `t` across all `T` frames (`1,024` `8 × 8` pupil-patch queries attending strictly to frame `t`'s `A` illuminated subaperture vectors) instead of the concrete `"frame 20"` stand-in.
  - Clarify that auxiliary telemetry timestamps position readings inside the encoder's global cross-frame blocks, whereas `FieldPSFDecoder` receives one time-invariant key/value per native reading in `memory.context` to preserve frame-order permutation symmetry.
- Align `interleaved_notes` and `omega_notes` in `dev.py`:
  - State accurately that each registered auxiliary instrument reading enters full global self-attention as a complete token (query, key, and value), bypasses register-only cross-frame stages in `"omega"` mode alongside spot and command vectors, exits normalized in `memory.context`, and is passed to `FieldPSFDecoder`.
- Synchronize `phase_notes`, `psf_notes`, and `usage` in `dev.py` with `exposure_losses`:
  - Reference `normalize_psf_stamps` and `supervised_losses` in `phase_notes` and `psf_notes`.
  - Replace the manual piston-sensitive `F.mse_loss` snippet in `usage` with `normalize_psf_stamps` + `supervised_losses(outputs, residual_phase, target_stamps, model.pupil, phase_rms=...)`, noting that `supervised_losses` automatically demeans `target_phase` per frame over `pupil > 0` while preserving predicted piston penalties and rejects un-divided (`sum > 1 + 1e-4`) PSF cubes, and mention `memory.context` alongside `memory.subapertures`, `memory.patch_ids`, and `memory.commands`.
- Update `pretraining_notes` in `dev.py` to match `TubeMaskPretrainer` and `TelemetryReadout`:
  - State that `source_dropout` (`0.15`) applies independently to every non-image source, including applied DM commands (`"dm"`), not only optional auxiliary instruments.
  - Describe `KeyPosRotaryCrossBlock` conditioning across both hidden-spot reconstruction and all `TelemetryReadout` heads (`"dm"` plus any registered auxiliary sources): `K`-only 2D pupil Fourier + `{spot, dm_0..11, context}` modality/slot embeddings (`V` unshifted after `RMSNorm`) paired with relative 1D frame-time RoPE.
- Tighten two one-line docstrings in `dev.py`:
  - `telemetry_times`: document packing 1D frame coordinates as `(t, 0)` for all tokens in cross-frame encoder blocks (`exchange_registers` and `exchange_global`).
  - `InterleavedExposureEncoder`: reflect both `"interleaved"` and `"omega"` cross-frame schedules and per-frame register participation across encoder pairs before exit removal.

## Capabilities

### New Capabilities
<!-- None: pure prose and docstring synchronization in dev.py. -->

### Modified Capabilities
<!-- None: runtime behavior already matches closedloop-psf-reconstructors; skip_specs: true applies. -->

## Impact

- **Notebook (`dev.py`)**: Updates static `mo.md(...)` cells (`telemetry_notes`, `interleaved_notes`, `omega_notes`, `phase_notes`, `psf_notes`, `usage`, `pretraining_notes`) and docstrings on `telemetry_times` and `InterleavedExposureEncoder`. Zero changes to executable tensor math, module parameters, `state_dict` keys, or saved checkpoints (`32x32_shwfs/{vit,unet}/epoch-0011.pt` and MultiMAE pretraining checkpoints).
- **Packages, Scripts, and CLI (`src/ultimate_project/`, `scripts/`)**: Untouched; no CLI, API, or layout breaking changes.
- **Verification**: Validated via `python -m scripts.check_exposure_notebook --attention-schedule` and `pytest tests/test_closedloop_psf.py` (plus Marimo cell synchronization if a live `marimo` session is attached to `dev.py`).
