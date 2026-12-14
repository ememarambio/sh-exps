# Tasks

## 1. Canonical `V_ref` Supervised `psfr lr-range` and Veran Parity `psfr sobol-sweep`

- [x] 1.1 Add `--veran-phase-anchor-weight` and `--veran-fov-smooth-weight` (`default=0.0`, finite `>= 0.0` post-parse validation) to `_add_psfr_sweep_common_args` and `_validate_psfr_parsed_args` in `src/ultimate_project/cli.py`, align `slurm/02_lr_range.slurm` (`--shape-loss hellinger`), `slurm/03_sobol_sweep.slurm`, and inline Sobol in `slurm/05_train.slurm` (`0.05` / `0.01` on `veran_otf`), and verify CLI parser, `SystemExit(2)` rejection cases, and Slurm script checks pass via `.venv/bin/pytest tests/test_cli.py`.
- [x] 1.2 Update `_prepare_closedloop_context`, `_run_accumulated_step`, `run_psfr_lr_range`, and `run_psfr_sobol_sweep` in `src/ultimate_project/training/psfr_sweep.py` so supervised `psfr lr-range` steps and logs canonical unweighted `V_ref = L_phase + L_hellinger + L_flux` regardless of `--shape-loss` / weight overrides while supervised `psfr sobol-sweep` steps `veran_otf` trials with zero-extra-pass `veran_parity_regularizers` and logs per-term `sweep/loss_*` TensorBoard scalars, and verify bitwise `lr-range` invariance (`sg_chi2` vs `hellinger`, `rtol=0, atol=0`) and Sobol parity trace/TensorBoard outputs across target devices (`cpu`/`cuda`/`mps`) in `tests/test_closedloop_psf.py`.

## 2. Veran Coherent-Phase TensorBoard and WSD Probe Observability

- [ ] 2.1 Update `_log_supervised_step_tb` in `src/ultimate_project/training/psfr_runners.py` and `_SUPERVISED_PROBE_SCALAR_KEYS`, `_capture_supervised_probe`, and `render_supervised_probe_figure` in `src/ultimate_project/training/psfr_telemetry.py` to log `train/loss_veran_phase_anchor` and `train/loss_veran_fov_smooth` when active, capture zero-extra-pass piston-free `(0, 0)` `VeranFieldPSFDecoder` coherent phase RMS `veran_phase_rms_rad` (`1250 nm` `rad` over `pupil > 1e-6`), log `probe/veran_phase_rms_rad`, and annotate `R_coh RMS` in the 2x3 WSD probe suptitle, verifying `step_*.npz` remains `< 1 MB` and `pixel_softmax` outputs remain unchanged.
- [ ] 2.2 Add analytical piston-invariance and TensorBoard/WSD-probe round-trip tests in `tests/test_closedloop_psf.py` verifying `veran_phase_rms_rad` equals closed-form piston-removed RMS (`atol=1e-6` under arbitrary per-frame spatial piston offsets), emits `train/loss_veran_*`, `probe/veran_phase_rms_rad`, and `R_coh RMS` suptitle strictly on `veran_otf`, omits `veran_phase_rms_rad` cleanly when `(0, 0)` is absent or `psf_head == "pixel_softmax"`, and preserves `--resume` continuity via `.venv/bin/pytest tests/test_closedloop_psf.py -k "veran"`.

## 3. End-to-End Integration Verification

- [ ] 3.1 Run the full `pytest` suite (`.venv/bin/pytest`) and `openspec validate "fix-veran-otf-sweep-and-telemetry" --strict` to confirm all unit, physical-invariant, CLI, and OpenSpec schema checks pass with zero regressions.

## Workflow follow-up

- Sync delta specs and archive `fix-veran-otf-sweep-and-telemetry` once implementation and review are complete.
