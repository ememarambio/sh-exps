# Tasks

## 1. Zero-Phase Steepest-Descent-to-Knee Window Estimator and Trace EMA Calibration

- [x] 1.1 Implement `float64` zero-phase `log(lr)` Gaussian smoothing and steepest-descent-to-knee `[lr_low, lr_high]` selection in `_suggest_psfr_lr_window` (preserving step-0 divergence, `< 10`-step trace, and `val_loss` upper-ceiling guards) and update `run_psfr_lr_range` default `lr_beta` to `0.90` in `src/ultimate_project/training/psfr_sweep.py`; verify existing closed-loop sweep tests in `tests/test_closedloop_psf.py` pass via `pytest`.
- [x] 1.2 Add analytical `pytest` checks in `tests/test_closedloop_psf.py` testing `_suggest_psfr_lr_window` on closed-form sigmoid-to-flat-shelf MultiMAE trajectories (`4.64 -> 2.30` over `1e-6 .. 3e-2` with steepest descent at `6e-4`), asserting `lr_low <= 6e-4 <= lr_high <= 1e-2`, `anchor_lr == sqrt(lr_low * lr_high)` (`rtol=1e-6`), positive affine loss-rescaling invariance (`a * L(lr) + b`, `a > 0`, `rtol=1e-6`), high-LR flat-shelf extension invariance (`3e-2 -> 1e-1`, `rtol=5e-2`), `val_loss` minimum capping, and non-regression of single-frame `suggest_lr_window` in `tests/test_training.py`.

## 2. Manifest-Free CLI `--recompute-only` Refresh and Runbook Documentation

- [ ] 2.1 Update `psfr lr-range` CLI arguments in `src/ultimate_project/cli.py` (optional positional `manifest` required unless `--recompute-only` is set, `--recompute-only` flag, `--lr-beta` default `0.90`) and implement CPU CSV-to-JSON recomputation in `run_psfr_lr_range` (recomputing `float64` `smooth_train_loss` while preserving all per-term loss and `Muon`/`AdamW` gradient-norm CSV columns plus existing or header-inferred `objective` and `diverged` metadata, and logging optional `--tb-logdir` summary scalars only when explicitly requested); verify CLI validation and `--recompute-only` round-trip tests pass in `tests/test_cli.py` and `tests/test_closedloop_psf.py`.
- [ ] 2.2 Document the `--lr-beta 0.90` default and login-node `psfr lr-range --recompute-only` CSV/JSON refresh workflow in `docs/specula-training-recipe.md` and `slurm/README.md` (keeping `slurm/03_sobol_sweep.slurm` untouched); verify Slurm runbook/script contract tests in `tests/test_cli.py` pass via `pytest`.

## 3. Cross-Device Integration Verification

- [ ] 3.1 Run end-to-end `psfr lr-range` (live and `--recompute-only`) into `psfr sobol-sweep` across available target devices (`cpu` and `mps`/`cuda` where available), execute `openspec validate fix-psfr-lr-range-window --strict`, and run the full `pytest` suite to verify zero regressions.
