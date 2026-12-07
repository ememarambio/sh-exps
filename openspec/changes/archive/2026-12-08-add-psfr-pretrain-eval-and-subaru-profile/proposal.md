# Proposal

## Why

Stage-1 closed-loop MultiMAE pretraining experiments (`interleaved` vs. `omega` encoder attention at `dim=256`, `heads=8`, `frame_chunk=100`, with VGGT-Omega-aligned `16` per-frame register tokens on a `4 x 4` virtual 2D-RoPE grid) on the 600-observation sharded SPECULA dataset (`788` illuminated Subaru AO188+IRCS subapertures, `702` controlled DM modes) expose four concrete gaps in the current CLI and pretraining runner:

1. `psfr profile` currently uses an artificial `1,024`-subaperture all-ones square pupil (`104,000` global tokens instead of `80,400`/`81,600` on the real `788`-subaperture Subaru pupil), overestimating 40 GB A100 VRAM when sizing wider encoders (`dim=256, decoder_dim=192, heads=8, psf_depth=3`).
2. `ExposureConfig` hardcodes `num_registers = 4` (`1,024` BF16 floats/frame at `dim=256`, inherited from single-frame `denseViT5`), starving `omega`'s register-only cross-frame stages `(2, 6, 10)` relative to VGGT-Omega's `16` scene tokens (`4 x 4` spatial register grid, `4,096` floats/frame across `702` DM modes).
3. `psfr pretrain` lacks mid-epoch validation (`--val-every-steps`), top-1 Sobol hyperparameter auto-loading (`--sobol-summary`), and idempotent completed-horizon `--resume` (currently raising `ValueError` when an `afterany` Slurm continuation slot resumes a checkpoint already at `global_step == total_updates`, canceling downstream `afterok` jobs).
4. `psfr eval` rejects `TubeMaskPretrainer` checkpoints, leaving no standalone full-`val.csv` evaluation to compare `pretrain_interleaved.best.pt` vs. `pretrain_omega.best.pt` on per-mode `[702]` `nm` RMS wavefront OPD RMSE, `100%` DM-dropout reconstruction, and campaign stratification (`reference_profile` vs. `intermediate_profile`).

## What Changes

- **Configurable per-frame register count (`ExposureConfig`, `CommandFrameEncoder`, `cli`, `psfr_runners`, `psfr_sweep`)**:
  - Add `num_registers: int = 4` to `ExposureConfig` (`src/ultimate_project/models/psfr.py`, validated as a positive integer and passed into `CommandFrameEncoder`), preserving default `4` for backward compatibility with existing unit tests and checkpoints (`config.setdefault("num_registers", 4)` in `encoder_training_settings` and `_branch_compatible_settings`).
  - Expose `--num-registers` across `psfr {pretrain, train, profile, lr-range, sobol-sweep}` and emit `num_registers` in `psfr profile` JSON reports.
- **Analytic `poppy` Subaru AO188+IRCS pupil in `psfr profile` (`psfr_runners`, `wavefront-evaluation-and-cli`)**:
  - **BREAKING (dependency scope for `psfr profile` only):** Replace the synthetic all-ones square pupil in `run_psfr_profile` with `generate_subaru_pupil(8 * cfg.patch_grid, dtype=torch.float32)` (`poppy`, `788` illuminated subapertures at `patch_grid = 32` / `256 x 256` on `D = 7.92223 m`, `16` at `--cpu-smoke` `patch_grid = 4` / `32 x 32`) as the sole profiler pupil, and report `illuminated_subapertures` in the JSON output. Dataset-backed closed-loop subcommands (`psfr {index, pretrain, lr-range, sobol-sweep, train, eval, probes, render-paper}`) remain strictly `poppy`-free.
- **Pretraining mid-epoch validation, Sobol hand-off, and idempotent `--resume` (`cli`, `psfr_runners`)**:
  - Add `--val-every-steps <N>` (default `0` = epoch/horizon boundaries only) to `psfr pretrain` to run held-out validation every `N` updates, update `<stem>.best.pt`, record `val_metrics` in `<stem>.history.jsonl`, and stream `val/*` scalars to TensorBoard without duplicating validation on epoch-closing steps.
  - Add `--sobol-summary <csv>` (default `None`) to `psfr pretrain` to load the top-1 non-diverged finite `val_loss` trial `(lr, beta1, weight_decay)` from `psfr_sobol_summary.csv` unless explicitly overridden via `--lr`, `--beta1`, or `--weight-decay`, failing fast with `ValueError` if no finite non-diverged trial exists and remaining strictly compatible with `--resume`.
  - Make `psfr pretrain --resume` idempotent at horizon completion: when a resumed checkpoint matches the requested config/schedule and already has `global_step == total_updates`, print a completion notice and return cleanly (`exit 0`) without mutating `<stem>.pt`, `<stem>.best.pt`, `<stem>.stable.pt`, `<stem>.history.jsonl`, `<stem>.probes/`, or `--tb-logdir`.
- **Standalone MultiMAE pretraining evaluation with per-mode `[702]` `nm` OPD RMSE (`cli`, `psfr_runners`, `psfr_telemetry`)**:
  - Add `--eval-only` and `--eval-output-dir <dir>` to `psfr pretrain` (requiring an existing `--checkpoint` and `--val-manifest`, mutually exclusive with `--resume`, not requiring a training manifest).
  - Run DDP-sharded `torch.inference_mode()` `float64` sufficient-statistic evaluation over `--val-manifest` (all windows unless `--val-windows-per-obs` is explicitly passed) under **both** deterministic MultiMAE (`mask_fraction`, `source_dropout`) and **`100%` DM-dropout (`0` visible DM frames, visible wind-tube SHWFS spots only)** regimes on matched `(seed, sample_idx)` masks.
  - Write `summary.json` and `metrics.npz` containing `[702]` per-mode `dm_mode_rmse_nm` (`nm` RMS wavefront OPD), `[702]` `dm_mode_norm_rmse`, `[702]` `command_scale_nm`, scalar `dm_opd_rmse_nm`, `dm_total_wavefront_rmse_nm` (`sqrt(sum_m MSE_m)`), `dm_norm_mse`, `spots_asinh_mse`, physical `spots_electrons_rmse` (`sinh`-inverted `700 nm` `electrons`), `by_campaign` breakdowns (`reference_profile`, `intermediate_profile`, including per-campaign `[702]` per-mode `nm` OPD RMSE), and a compact rank-0 `Agg` TensorBoard modal-RMSE spectrum figure (`eval/dm_mode_rmse_nm`) when `--tb-logdir` is supplied.
- **Stage-1 pretraining documentation & gitignored CfCA Slurm alignment (`docs/specula-training-recipe.md`, gitignored `slurm/01..04.slurm` & `slurm/README.md`)**:
  - Update `docs/specula-training-recipe.md` (generic `${CFCA_USER:-$USER}`, `ensurepip`-free `g00` TensorBoard bootstrap, `poppy` Subaru `psfr profile`, `dim=256 / heads=8 / num_registers=16 / frame_chunk=100`, `--val-every-steps`, `--sobol-summary`, idempotent `--resume`, and `psfr pretrain --eval-only`).
  - Align gitignored `slurm/{01_profile,02_lr_range,03_sobol_sweep,04_pretrain}.slurm` and `slurm/README.md` for the `interleaved` vs. `omega` pretraining experiments (`slurm/05_train.slurm` and `slurm/06_eval.slurm` are intentionally deferred to Stage 2).

## Capabilities

### New Capabilities

<!-- None: extends existing closed-loop and CLI capabilities -->

### Modified Capabilities

- `closedloop-psf-reconstructors`: Add configurable `ExposureConfig.num_registers`, `poppy`-backed Subaru AO188+IRCS pupil profiling in `psfr profile`, generalized `[S_reg, heads, num_registers*T, num_registers*T]` register probe dimensions, pretraining `--val-every-steps` / `--sobol-summary` / idempotent completed-horizon `--resume`, and standalone DDP-sharded `psfr pretrain --eval-only` with per-mode `[702]` `nm` OPD RMSE and `by_campaign` stratification.
- `wavefront-evaluation-and-cli`: Update `Standard src-layout packaging and subcommand CLI` to add `--num-registers` across closed-loop subcommands, `--val-every-steps`/`--sobol-summary`/`--eval-only`/`--eval-output-dir` on `psfr pretrain`, and document that `psfr profile` directly calls `generate_subaru_pupil` (`poppy`) while dataset-backed `psfr` subcommands remain `poppy`-free.

## Impact

- **Code**: `src/ultimate_project/models/psfr.py`, `src/ultimate_project/cli.py`, `src/ultimate_project/training/psfr_runners.py`, `src/ultimate_project/training/psfr_sweep.py`, `src/ultimate_project/training/psfr_telemetry.py`.
- **Tests**: `tests/test_closedloop_psf.py`, `tests/test_cli.py`, `tests/test_digital_paper.py`.
- **Docs & Local Scripts**: `docs/specula-training-recipe.md` (generic `${CFCA_USER:-$USER}`), plus gitignored `slurm/{01_profile,02_lr_range,03_sobol_sweep,04_pretrain}.slurm` and `slurm/README.md` (`slurm/05_train.slurm` and `slurm/06_eval.slurm` untouched).
- **Checkpoints & Dependencies**: `ExposureConfig` adds `num_registers: int = 4` (serialized in `settings["config"]` with backward-compatible default `4` on older checkpoints); `poppy` and `astropy` are already declared in `pyproject.toml` dependencies and are now invoked directly by `psfr profile`.
