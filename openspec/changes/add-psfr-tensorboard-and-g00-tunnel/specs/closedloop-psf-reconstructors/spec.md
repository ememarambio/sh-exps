# closedloop-psf-reconstructors Spec Delta

## ADDED Requirements

### Requirement: Opt-in rank-0 closed-loop TensorBoard telemetry and Sobol HParams
Closed-loop `psfr pretrain`, `train`, `lr-range`, and `sobol-sweep` SHALL accept optional `--tb-logdir`, lazily initializing a rank-0 TensorBoard writer (raising `ImportError` only when `--tb-logdir` is set and `tensorboard` is missing, setting `purge_step=start_global_step` on `--resume`, and omitting parameter/gradient histograms) to stream scalars, zero-extra-forward WSD probe figures, and per-trial Sobol `HParams`.

#### Scenario: Rank-0 TensorBoard scalars, WSD probe figures, and resume/branch continuity
- **GIVEN** miniature SPECULA exposures (`[B, T, 224, 224]` `electrons` at `700 nm`, `1`-step delayed `[B, T, 702]` DM commands in `nm` OPD, `1250 nm` `rad` `residual_phase`, and `128 x 128` `0.5 * lambda / D` J/K PSFs at `1250/2200 nm` across `±10.5 arcsec` on `D = 7.92223 m`)
- **WHEN** `psfr pretrain` and `psfr train` execute with `--tb-logdir` across initial training, mid-epoch `--resume`, and `--branch-from <stem>.stable.pt`
- **THEN** rank 0 writes valid TensorBoard event files containing finite step losses, `lr`, `Muon`/`AdamW` gradient norms, periodic `LayerScale` RMS, epoch validation scalars, and WSD probe figures (`rad` piston-removed J-band pupil phase/residual, `log10` J/K PSFs, `lam/D` `dex` + `u/(D/lam)` MTF for `psfr train`; `sinh`-inverted `electrons` spots + `100%` DM-dropout `nm` OPD for `psfr pretrain`) with zero `params/*` or `grads/*` histogram tags, `--resume` sets `purge_step=start_global_step` so post-resume scalar steps match `<stem>.history.jsonl`, `--branch-from` logs strictly steps `>= start_global_step` without mutating the parent `--tb-logdir`, and non-zero DDP ranks create zero event files

#### Scenario: LR-range and Slurm-array Sobol HParams TensorBoard logging and fail-fast ImportError
- **GIVEN** miniature indexed SPECULA `train.csv` and `val.csv` manifests
- **WHEN** `psfr lr-range` and `psfr sobol-sweep` (`--trial-index` and multi-trial, plus `--aggregate-only`) execute with `--tb-logdir` when `tensorboard` is installed versus when `sys.modules["tensorboard"] = None`
- **THEN** `psfr lr-range` logs `lr_range/*` step curves and suggested `[lr_low, lr_high]` scalars, `psfr sobol-sweep` writes each trial `k` into disjoint `<tb_logdir>/trial_{k:04d}/` with `sweep/*` scalars and `HParams` (`lr`, `beta1`, `weight_decay`, `objective` mapped to `hparam/best_val_loss`, `hparam/final_train_loss`, `hparam/diverged`) while `--aggregate-only` leaves existing trial event files untouched, and passing `--tb-logdir` with `tensorboard` blocked raises `ImportError` before allocating GPU updates
