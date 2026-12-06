# Proposal

## Why

While `psfr pretrain` and `psfr train` record rank-0 step history in `<stem>.history.jsonl` and compact WSD probe snapshots in `<stem>.probes/step_*.npz`, monitoring multi-day CfCA Slurm jobs (`lr-range`, 16-trial Slurm-array `sobol-sweep`, `pretrain`, and `train`) currently lacks live interactive TensorBoard visualization and a CfCA-compliant `g00` SSH localhost port-forwarding workflow. Adding opt-in, rank-0 lazy `--tb-logdir` streaming (scalars, zero-extra-forward WSD probe figures, and Sobol `HParams` without heavy weight histograms) plus foreground/auto-timeout `g00` SSH port-forwarding scripts enables live dashboard monitoring from `localhost:6006` while keeping `g00` memory and runtime strictly bounded.

## What Changes

- **Opt-in rank-0 TensorBoard writer across closed-loop training & sweeps (`ultimate_project.cli`, `psfr_telemetry`, `psfr_runners`, `psfr_sweep`)**:
  - Add `--tb-logdir <dir>` (default `None`) to `ultimate-project psfr pretrain`, `psfr train`, `psfr lr-range`, and `psfr sobol-sweep`.
  - Never import `tensorboard` when `--tb-logdir` is omitted; when `--tb-logdir` is provided, fail fast with a clear `ImportError` if `tensorboard` is unavailable in the runtime environment, construct `SummaryWriter` on DDP rank 0 only (`None` on non-zero ranks), pass `purge_step=start_global_step` when resuming (`--resume` with `start_global_step > 0`) for clean `SIGUSR1` walltime chaining, log from `start_global_step` onward on `--branch-from` without mutating parent logs, and always `flush()`/`close()` cleanly.
- **SSH-friendly TensorBoard telemetry panels (zero extra GPU forward passes, no heavy parameter/gradient histograms)**:
  - `psfr pretrain`: per-step scalars (`train/loss_total`, `train/loss_spots`, `train/loss_dm`, auxiliary telemetry MSEs, `optim/lr`, `optim/muon_grad_norm`, `optim/adamw_grad_norm`, periodic `model/layerscale_rms`), epoch validation scalars (`val/loss_mean`, per-source MSEs), and WSD probe step scalars + compact Matplotlib figure (`probes/multimae_spots_and_dm`) rendered directly from the in-memory `_capture_pretrain_probe` payload (`electrons` SHWFS spots + `100%` DM-dropout `nm` OPD).
  - `psfr train`: per-step scalars (`train/loss_total`, `train/loss_phase`, `train/loss_shape`, `train/loss_flux`, `train/loss_consistency`, `optim/lr`, `optim/muon_grad_norm`, `optim/adamw_grad_norm`, periodic `model/layerscale_rms`), epoch validation scalars (`val/loss_ref_total`, `val/loss_phase`, `val/loss_hellinger`, `val/loss_flux`), and WSD probe step scalars (`probe/phase_rms_rad`, `probe/signed_piston_rad`, `probe/hellinger_{j,k}`, `probe/flux_abs_error_{j,k}`, `probe/radial_dex_{core,ao_control,super_nyquist_wings}_j`, `probe/mtf_rel_error_passband_j`) + compact Matplotlib figure (`probes/phase_psf_mtf`) rendered directly from `_capture_supervised_probe` (`rad` J-band pupil phase/residual, on-axis & outer-field `log10` J/K PSFs, 1D `lam/D` `dex`, and `u/(D/lam)` MTF).
  - `psfr lr-range`: per-step `lr_range/*` scalars (`lr`, `raw_train_loss`, `smooth_train_loss`, per-term losses, `muon_grad_norm`, `adamw_grad_norm`, periodic `val_loss`) plus suggested `[lr_low, lr_high]` window summary scalars/text.
  - `psfr sobol-sweep`: disjoint per-trial `<tb_logdir>/trial_{idx:04d}/` subdirectories (collision-free across Slurm `--array` tasks) logging step scalars (`sweep/*`) and `add_hparams` (`lr`, `beta1`, `weight_decay`, `objective` -> `hparam/best_val_loss`, `hparam/final_train_loss`, `hparam/diverged`) without creating empty trial writers in `--aggregate-only` mode.
- **CfCA `g00` SSH port-forwarding workflow & Slurm integration (`docs/specula-training-recipe.md`, `README.md`, gitignored `slurm/`)**:
  - Wire `TB_ROOT="${TB_ROOT:-${DATA_ROOT}/runs/tb}"` (gated by `ENABLE_TB="${ENABLE_TB:-1}"`) into gitignored `slurm/02_lr_range.slurm`, `03_sobol_sweep.slurm`, `04_pretrain.slurm`, and `05_train.slurm`.
  - Add gitignored `slurm/tb_g00.sh` (bootstraps `/cfca-work/${CFCA_USER}/.venvs/tb` on first use since `g00` lacks `squashfuse`, verifies loopback `TB_REMOTE_PORT` `16006` is free, sets `OMP_NUM_THREADS=1`, and runs `exec timeout "${TB_MAX_HOURS:-2}h" tensorboard --host 127.0.0.1 --port 16006 --reload_interval 30 --samples_per_plugin "images=8,scalars=1000" --load_fast=false`) and Mac-side `slurm/tb_tunnel.sh` (`ssh -t -o ExitOnForwardFailure=yes -o ServerAliveInterval=60 -L 6006:127.0.0.1:16006` for clean `Ctrl+C`/disconnect SIGHUP teardown).
  - Document generic `$USER` SSH port-forwarding commands and CfCA login-node resource etiquette in `docs/specula-training-recipe.md` and `README.md` (zero personal usernames in tracked files; saved `.pt` checkpoint schema unchanged).

## Capabilities

### New Capabilities

<!-- None: extends existing closed-loop and CLI capabilities -->

### Modified Capabilities

- `closedloop-psf-reconstructors`: Add requirement for opt-in rank-0 closed-loop TensorBoard telemetry across `psfr pretrain`, `psfr train`, `psfr lr-range`, and `psfr sobol-sweep` (including `purge_step` `--resume` continuity, `--branch-from` offset continuity, zero-extra-forward WSD probe figures, Sobol `HParams`, and fail-fast `ImportError` when `tensorboard` is unavailable).
- `wavefront-evaluation-and-cli`: Update `Standard src-layout packaging and subcommand CLI` so `psfr {pretrain, train, lr-range, sobol-sweep}` accept `--tb-logdir` while preserving strict lazy `tensorboard` import isolation when `--tb-logdir` is omitted.

## Impact

- **Code**: `src/ultimate_project/cli.py`, `src/ultimate_project/training/psfr_telemetry.py`, `src/ultimate_project/training/psfr_runners.py`, `src/ultimate_project/training/psfr_sweep.py`.
- **Tests**: `tests/test_cli.py`, `tests/test_closedloop_psf.py`.
- **Docs & Local Scripts**: `docs/specula-training-recipe.md`, `README.md` (generic `$USER`), and gitignored `slurm/{02_lr_range.slurm,03_sobol_sweep.slurm,04_pretrain.slurm,05_train.slurm,tb_g00.sh,tb_tunnel.sh}`.
- **Checkpoints & Dependencies**: No changes to `.pt` checkpoint dicts, `.history.jsonl`, or `.probes/` schemas; `tensorboard` is already declared in `pyproject.toml` and remains strictly lazy-imported.
