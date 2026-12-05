# Proposal

## Why

Change 1 (`upgrade-psfr-optimizer-and-pretrain`) completed hybrid `Muon` + 2-group `AdamW` optimization, WSD scheduling with `.stable.pt` branching, and MultiMAE telemetry pretraining (`psfr pretrain`), leaving the closed-loop pipeline without a production supervised exposure trainer (`psfr train`), architecture/telemetry ablation controls, or a wing- and spatial-frequency-aware wide-field evaluator (`psfr eval`). Adding end-to-end supervised training and wide-field PSF wing/frequency evaluation unlocks the planned Subaru/ULTIMATE SPECULA ablation suite, pretrained encoder transfer, optical consistency branching, and high-spatial-frequency halo verification beyond the $32 \times 32$ SHWFS Nyquist limit.

## What Changes

- **Architecture & Telemetry Ablation Controls (`ExposureConfig` & `PSFReconstructionTransformer` in `ultimate_project.models.psfr`)**:
  - Add `psf_use_commands: bool = True` (`--no-psf-commands`) to `ExposureConfig` so `FieldPSFDecoder` can cleanly omit `command_key_ids` and direct per-frame DM command cross-attention keys without leaving unused DDP/`AdamW` parameters.
  - Add `decoder_dim: int | None = None` (`--decoder-dim`, validated divisible by `4 * heads`) inside `ultimate_project.models.psfr` so `OnAxisPhaseDecoder` and `FieldPSFDecoder` support asymmetric K/V projections (`dim -> decoder_dim`, e.g., `192 -> 144`) while leaving `ultimate_project.models.densevit` untouched and preserving bitwise `state_dict` parity with `dev.py` at default `decoder_dim=None`.
  - Add `--command-mode {real,zero}` (persisted in checkpoint `settings`) to supply `torch.zeros_like(commands)` in training and evaluation while keeping all `12` command slots, learned identities, and attention paths active.
  - Expose `--decoder-dim` and `--no-psf-commands` on `ultimate-project psfr profile`.
- **SPECULA Supervised Exposure Readers & Query Sampling (`ultimate_project.data.specula`)**:
  - Add supervised manifest and target loaders (`read_supervised_exposures`, `exposure_phase_and_psf_queries`, `training_phase_rms`, `streaming_mean_psf_baseline`) that omit the `max_wind_mps` requirement, reject `meta.json["sample_kind"] == "long_psf"` in training, enforce `validate_disjoint_exposure_splits` (`exposure_dir` and `meta.json["run_id"]`), fit piston-removed illuminated `phase_rms` (`rad` at `1250 nm`) in `float64`, memory-map `psf_j.npy` and `psf_k.npy`, and normalize stamps via `normalize_psf_stamps`.
- **Configurable Supervised Losses & Encoder Transfer Optimizer Scaling (`ultimate_project.training.psfr_losses` & `ultimate_project.training.optimizers`)**:
  - Extend `psf_hellinger_flux_losses` and `supervised_losses` with `shape_loss: Literal["hellinger", "mse"] = "hellinger"` (`--psf-shape-loss {hellinger,mse}`) alongside configurable `--phase-weight`, `--shape-weight`, and `--flux-weight` (`1.0` defaults).
  - Extend `build_exposure_optimizers` and `set_all_lrs` to support optional `encoder_lr_scale: float = 1.0` (retaining 1-group `Muon` and 2-group `AdamW` when `encoder_lr_scale == 1.0` for full backwards compatibility, and splitting encoder vs. decoder parameter groups with per-group `"lr_scale"` when `encoder_lr_scale != 1.0`) plus DDP-safe `--freeze-encoder-epochs`.
- **Production Supervised Exposure Driver (`ultimate-project psfr train`)**:
  - Train `PSFReconstructionTransformer` across `cpu`, validated `mps` `bfloat16`, and single- or multi-GPU `torchrun` `cuda` DDP with `--grad-accum` (default `ceil(16 / world_size)`, exact partial-tail scaling), independent per-pool gradient clipping (`--clip-grad 1.0`), and `--schedule {wsd,cosine}` (`wsd` default writing `<stem>.stable.pt` prior to `1 - sqrt(tau)` cooldown; `cosine` emitting `UserWarning`).
  - Sample `1` on-axis (`field_ids == -1`) + `15` uniform distinct off-axis fields × `{1250 nm, 2200 nm}` (`32` queries) per training visit, and evaluate `--val-manifest` on a deterministic stratified fixed query panel (default `64` fields = `128` queries, configurable up to `all` `1,025` fields = `2,050` queries), selecting `<stem>.best.pt` via the canonical unweighted reference validation sum (`L_phase + L_hellinger + L_flux`).
  - Support `--pretrained-encoder PATH` (validating pupil and encoder config via `encoder_training_settings` and preserving pretrained `TelemetryAdapter.target_scale` buffers), `--branch-from PATH` (restoring model, `Muon`/`AdamW`, `epoch`, `global_step`, and `phase_rms` into a new `--checkpoint` while permitting `--consistency-weight` and `--epochs` updates), strict `--resume` for preemption, and detached on-axis optical consistency (`--consistency-weight`, default `0.0`, `detach_propagated=True`).
- **Wing- & Spatial-Frequency-Focused Wide-Field Evaluator (`ultimate-project psfr eval` in `ultimate_project.evaluation.psfr_eval`)**:
  - Encode each exposure once, decode `[1, T, 256, 256]` phase once, and decode all `1,025` fields × `2` bands (`2,050` queries) in chunks under `torch.inference_mode()` across single-process or `torchrun` DDP ranks.
  - Compute phase piston-removed RMS (`rad` at `1250 nm`) and mean signed piston (`rad`), PSF crop-flux error, centroid error (`mas` from `meta.json["pixel_scale_mas"]` with `0.5 * lambda / D` Subaru `D = 7.92223 m` fallback), and three wing/spatial-frequency diagnostics (omitting cumulative encircled energy):
    1. **1D radial profile & `dex` error** across `core` (`r <= 2.44 lambda/D`), `ao_control` (`2.44 < r <= 16 lambda/D`, inside $32 \times 32$ SHWFS Nyquist), and `super_nyquist_wings` (`r > 16 lambda/D`, above $32 \times 32$ SHWFS Nyquist),
    2. **2D zone-partitioned Hellinger + core/wing quadrupole ellipticity** `(e1, e2, R^2)`, and
    3. **Radial MTF relative error** across optical transfer frequencies $u \in [0, D/\lambda]$.
  - Stratify results by band (`J`, `K`), field zone (`on_axis`, `off_axis`, `inner_field` `0 < r <= 7.5"`, `outer_field` `r > 7.5"`), and simulation `run_id` dispersion; support optional `--train-manifest` step-mean PSF baseline comparison and standalone or paired `--check-gt-propagation`; write `summary.json` and compact `metrics.npz` (with opt-in `--save-predictions`).
- **Documentation (`docs/specula-training-recipe.md`)**:
  - Document `psfr train` and `psfr eval` CLI workflows, `.stable.pt` consistency/horizon branching, ablation flags, and the wing/spatial-frequency evaluation suite.

## Capabilities

### New Capabilities
<!-- None; extends existing closed-loop PSFR and evaluation/CLI capabilities. -->

### Modified Capabilities
- `closedloop-psf-reconstructors`: Extend closed-loop exposure architecture, optimizer group scaling, supervised loss modes, multi-exposure/DDP WSD supervised training (`psfr train` with pretrained transfer and `.stable.pt` branching), and wing/spatial-frequency wide-field PSF evaluation (`psfr eval` and standalone GT propagation audit).
- `wavefront-evaluation-and-cli`: Extend nested `psfr` subcommand CLI contract from `psfr {pretrain, profile}` to `psfr {pretrain, profile, train, eval}` (plus `--decoder-dim` and `--no-psf-commands` on `psfr profile`) while keeping single-frame reconstructor subcommands and untracked workspace paths untouched.

## Impact

- **Code**: `src/ultimate_project/models/psfr.py`, `src/ultimate_project/data/specula.py`, `src/ultimate_project/data/__init__.py`, `src/ultimate_project/training/optimizers.py`, `src/ultimate_project/training/psfr_losses.py`, `src/ultimate_project/training/psfr_runners.py`, `src/ultimate_project/training/__init__.py`, new `src/ultimate_project/evaluation/psfr_eval.py`, `src/ultimate_project/evaluation/__init__.py`, and `src/ultimate_project/cli.py`.
- **Untouched Scope**: Single-frame SPIE 2026 reconstructor modules (`densevit.py`, `unet.py`, `trainer.py`, `lr_search.py`, `evaluation/runners.py`, `MODEL_CHOICES == ("vit", "unet")`) and default `PSFReconstructionTransformer` `state_dict` parity with `dev.py` remain strictly unchanged (`no breaking changes`).
- **Tests & Docs**: `tests/test_closedloop_psf.py`, `tests/test_cli.py`, and `docs/specula-training-recipe.md`.
- **Dependencies**: No new third-party dependencies (uses existing PyTorch 2.7+ `torch.optim.Muon`, `torch.fft`, and NumPy).
