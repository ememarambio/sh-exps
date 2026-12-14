# Proposal

## Why

Live CfCA Stage-2 supervised runs with `psf_head="veran_otf"` and `--shape-loss sg_chi2` failed to reconstruct pupil phase (`val/loss_phase = 1.022`, `probe/phase_rms_rad = 0.753 rad` at step 500 vs. `0.429 rad` on `pixel_softmax`) because `psfr lr-range` stepped on raw `sg_chi2` (`~2.2–3.1` at step 0 due to `VeranFieldPSFDecoder`'s anti-shielded Airy dark-ring denominators) and locked onto `uncert_head`'s `~1e-4` seeing-halo drop (`anchor_lr = 1.46e-4` vs. `6.39e-3`), starving all `LayerScale(1e-4)` + `Muon` cross-attention blocks by ~25x. At the same time, `psfr sobol-sweep` omitted `psfr train`'s zero-pass Veran parity regularizers (`--veran-phase-anchor-weight`, `--veran-fov-smooth-weight`), and TensorBoard/WSD probes omitted `train/loss_veran_*` and `VeranFieldPSFDecoder`'s internal `(0, 0)` coherent phase RMS ($R_{\text{coh}}$).

## What Changes

- **Canonical `V_ref` Stepping & Scoring in Supervised `psfr lr-range`**: Under `--objective supervised`, `run_psfr_lr_range` (`src/ultimate_project/training/psfr_sweep.py`) steps and scores strictly with canonical unweighted `V_ref = L_phase + L_hellinger + L_flux` (`shape_loss="hellinger"`, unit weights `1.0`, zero consistency/parity weights) regardless of `--shape-loss` / `--psf-shape-loss` or custom weight flags—matching how `psfr sobol-sweep` and `.best.pt` already rank validation checkpoints and keeping `[lr_low, lr_high]` immune to step-0 Bregman (`sg_chi2`, `poisson_kl`) readout cliffs (`slurm/02_lr_range.slurm` aligned accordingly).
- **Stage-2 Veran Parity Regularizer Parity in `psfr sobol-sweep`**: Add `--veran-phase-anchor-weight` and `--veran-fov-smooth-weight` (`0.0` default, nonnegative finite validation) to `psfr sobol-sweep` (`src/ultimate_project/cli.py`, `src/ultimate_project/training/psfr_sweep.py`, `slurm/03_sobol_sweep.slurm`, and inline Sobol in `slurm/05_train.slurm`, defaulting to `0.05` and `0.01` when `PSF_HEAD=veran_otf`) so 200-step `veran_otf` Sobol trials optimize the exact 10,000-step training objective at zero extra forward passes while still ranking trials by unweighted held-out `V_ref`.
- **Veran Coherent-Phase TensorBoard & WSD Probe Observability**:
  - Log `train/loss_veran_phase_anchor` and `train/loss_veran_fov_smooth` in `_log_supervised_step_tb` (`src/ultimate_project/training/psfr_runners.py`) whenever present in `train_losses`.
  - In `_capture_supervised_probe` and `render_supervised_probe_figure` (`src/ultimate_project/training/psfr_telemetry.py`), capture zero-extra-pass on-axis `(0, 0)` `VeranFieldPSFDecoder` coherent phase (`return_parity_aux=True`) when `psf_head == "veran_otf"`, record `veran_phase_rms_rad` (`1250 nm` `rad`, piston-removed over `pupil > 1e-6`) in `step_*.npz` and TensorBoard `probe/veran_phase_rms_rad`, and display `R_coh RMS` in the figure suptitle while keeping the 2x3 figure layout and saved `.pt` checkpoint format (`settings`, `schedule`, `state_dict()`) 100% compatible with `--resume` and `psfr probes`.

## Capabilities

### New Capabilities
<!-- None; all changes refine existing closed-loop PSFR sweep and telemetry requirements. -->

### Modified Capabilities
- `closedloop-psf-reconstructors`: Require canonical unweighted `V_ref = L_phase + L_hellinger + L_flux` stepping/scoring in supervised `psfr lr-range` (invariant to `--shape-loss` / weight flags), add `--veran-phase-anchor-weight` and `--veran-fov-smooth-weight` support to `psfr sobol-sweep`, and emit `train/loss_veran_*` plus held-out `veran_phase_rms_rad` (`probe/veran_phase_rms_rad` and WSD probe title `R_coh RMS`) for `veran_otf` runs.

## Impact

- **Affected Source Modules**:
  - `src/ultimate_project/cli.py` (`psfr sobol-sweep` `--veran-phase-anchor-weight` / `--veran-fov-smooth-weight` arguments and post-parse nonnegative finite validation)
  - `src/ultimate_project/training/psfr_sweep.py` (`_prepare_closedloop_context`, `_run_accumulated_step`, `run_psfr_lr_range`, `run_psfr_sobol_sweep`)
  - `src/ultimate_project/training/psfr_runners.py` (`_log_supervised_step_tb`)
  - `src/ultimate_project/training/psfr_telemetry.py` (`_SUPERVISED_PROBE_SCALAR_KEYS`, `_capture_supervised_probe`, `render_supervised_probe_figure`)
- **Affected Cluster Scripts**: `slurm/02_lr_range.slurm`, `slurm/03_sobol_sweep.slurm`, `slurm/05_train.slurm` (gitignored operational runbook scripts).
- **Affected Test Suites**: `tests/test_closedloop_psf.py`, `tests/test_cli.py`.
- **Saved Checkpoints & Resume Compatibility**: Zero changes to `PSFReconstructionTransformer` architecture, `state_dict()`, `settings`, `schedule`, or `pixel_softmax` probe payloads; existing `.pt` / `.stable.pt` / `.best.pt` checkpoints `--resume` and evaluate unchanged.
