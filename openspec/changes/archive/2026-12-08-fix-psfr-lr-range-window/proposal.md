# Proposal

## Why

Closed-loop `ultimate-project psfr lr-range` currently pairs a 200-step sweep default with a 50-step causal EMA (`--lr-beta 0.98`, producing >1 decade of LR lag) and an `argmin(smooth_train_loss)` `[anchor / 4, anchor * 2]` heuristic, pinning `psfr_lr_suggestion.json` against `lr_max` (`[7.5e-3, 3.0e-2]`) whenever `Muon` (`match_rms_adamw`), `QK-RMSNorm`, and `clip_grad=1.0` stabilize high-LR steps into a flat noisy shelf rather than diverging. Fixing window estimation and trace smoothing inside `psfr lr-range`—and adding a CPU `--recompute-only` refresh from existing `psfr_lr_range.csv` logs—lets downstream `psfr sobol-sweep` (`slurm/03_sobol_sweep.slurm`) consume calibrated `[lr_low, lr_high]` bounds out of the box without script edits or wasted GPU reruns.

## What Changes

- Replace `_suggest_psfr_lr_window`'s delegation to `argmin(smooth_train_loss)` + `[center / 4, center * 2]` in `ultimate_project.training.psfr_sweep` with zero-phase (symmetric Gaussian in `log(lr)`) smoothing over raw `train_loss` and steepest-descent-to-knee windowing: bracket `lr_low` from the steepest downward log-LR slope (`max(-dL_hat / d log lr)`) and `lr_high` at the ~95%-drop valley knee strictly capped by the smoothed valley minimum (and by `argmin(val_loss)` whenever periodic validation is enabled), with `anchor_lr = sqrt(lr_low * lr_high)` and clean fallbacks for immediate step-0 divergence and short (`< 10`-step) smoke traces.
- Change the closed-loop `psfr lr-range` default `--lr-beta` from `0.98` to `0.90` (`tau = 10` steps, ~5% of the default `200`-step sweep) in `ultimate_project.cli` and `run_psfr_lr_range` so logged `smooth_train_loss` curves and `diverge_factor` early stopping track the active sweep without decade-scale phase lag (explicit `--lr-beta` CLI overrides remain honored).
- Add `--recompute-only` to `ultimate-project psfr lr-range` (making positional `manifest` optional when `--recompute-only` is set, mirroring `psfr sobol-sweep --aggregate-only`) to read an existing `<outdir>/<lr_log_csv>` on CPU, recompute `smooth_train_loss` under `--lr-beta` while preserving all per-term loss and `Muon`/`AdamW` gradient-norm columns, and atomically rewrite `<outdir>/<lr_log_csv>` and `<outdir>/<lr_suggestion_json>`.
- Keep `slurm/03_sobol_sweep.slurm`, saved `.pt` checkpoint formats, and legacy SPIE 2026 single-frame `ultimate_project.training.schedules.suggest_lr_window` untouched.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `closedloop-psf-reconstructors`: Update requirement `Closed-loop exponential LR finder and Slurm-array Sobol hyperparameter sweep` to specify `--lr-beta 0.90` default smoothing, zero-phase steepest-descent-to-knee `[lr_low, lr_high]` window selection immune to flat high-LR plateaus, and manifest-free `--recompute-only` CSV/JSON refresh.

## Impact

- **Code & CLI**:
  - `src/ultimate_project/training/psfr_sweep.py`: `_suggest_psfr_lr_window`, `run_psfr_lr_range` (`lr_beta=0.90` default and `--recompute-only` CPU path), and CSV column-preserving reload helper.
  - `src/ultimate_project/cli.py`: `psfr lr-range` argument parser (`manifest` `nargs="?"`, `--recompute-only`, `--lr-beta` default `0.90`).
- **Tests & Docs**:
  - `tests/test_closedloop_psf.py` and `tests/test_cli.py`: analytical sigmoid-plus-flat-shelf window tests (verifying immunity to high-LR plateau boundary pinning and `lr_beta` lag), `--recompute-only` round-trip column/JSON tests, and CLI validation tests.
  - `docs/specula-training-recipe.md` and `slurm/README.md`: document `--lr-beta 0.90` default and `--recompute-only` refresh usage.
- **Compatibility**: Zero breaking changes to `.pt` checkpoints, `psfr_lr_range.csv` / `psfr_lr_suggestion.json` schemas, `slurm/03_sobol_sweep.slurm`, or single-frame `ultimate-project lr-range`.
