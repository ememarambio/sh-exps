# Tasks

## 1. CLI `--tb-logdir` Flags, Lazy Rank-0 Writer, and WSD Probe Figure Builders

- [ ] 1.1 Add `--tb-logdir` (default `None`) to `psfr pretrain`, `psfr train`, `psfr lr-range`, and `psfr sobol-sweep` in `src/ultimate_project/cli.py`, implement lazy `create_psfr_summary_writer` (all-rank fail-fast `ImportError` when `--tb-logdir` is passed and `tensorboard` is unavailable, zero `tensorboard` import when omitted, `purge_step` support, and rank-0-only directory/file creation) plus `Agg`-safe Matplotlib WSD probe figure/scalar helpers (`probes/phase_psf_mtf` and `probes/multimae_spots_and_dm` with physical units and `plt.close`) in `src/ultimate_project/training/psfr_telemetry.py`, and verify with CLI/import-isolation tests in `tests/test_cli.py` and writer/figure unit tests in `tests/test_closedloop_psf.py`.

## 2. Closed-Loop `psfr pretrain` and `psfr train` TensorBoard Streaming & Continuity

- [ ] 2.1 Integrate rank-0 TensorBoard step scalar, `LayerScale` RMS, epoch validation, and zero-extra-forward WSD probe figure logging into `run_psfr_pretrain` and `run_psfr_train` (`src/ultimate_project/training/psfr_runners.py`) with `try ... finally` `flush()`/`close()`, `purge_step=start_global_step` continuity on `--resume` (including `SIGUSR1`), `>= start_global_step` non-mutating offset logging on `--branch-from <stem>.stable.pt`, scalar-only logging under `--no-probes`, zero `params/*` or `grads/*` histogram tags, and zero event files from non-zero DDP ranks, verified via `EventAccumulator` and 2-rank `gloo` DDP tests in `tests/test_closedloop_psf.py`.

## 3. Closed-Loop `psfr lr-range` and Slurm-Array `psfr sobol-sweep` TensorBoard & `HParams`

- [ ] 3.1 Integrate rank-0 TensorBoard logging into `run_psfr_lr_range` (`lr_range/*` step curves and suggested `[lr_low, lr_high]` scalars) and `run_psfr_sobol_sweep` (`<tb_logdir>/trial_{idx:04d}/` disjoint trial directories, `sweep/*` scalars, finite-guarded `add_hparams(..., run_name=".")` across healthy and diverged trials, and no trial-writer mutation under `--aggregate-only`) in `src/ultimate_project/training/psfr_sweep.py`, verified via `EventAccumulator` single-trial, multi-trial, diverged-trial, and `--aggregate-only` tests in `tests/test_closedloop_psf.py`.

## 4. CfCA `g00` SSH Port-Forwarding Scripts, Slurm Integration, and Documentation

- [ ] 4.1 Wire `TB_ROOT`/`ENABLE_TB` into gitignored `slurm/{02_lr_range,03_sobol_sweep,04_pretrain,05_train}.slurm`, add executable gitignored `slurm/tb_g00.sh` (`/cfca-work/${CFCA_USER}/.venvs/tb` bootstrap, Python loopback `127.0.0.1:16006` port-availability check, `OMP_NUM_THREADS=1`, `exec timeout "${TB_MAX_HOURS:-2}h" tensorboard --host 127.0.0.1 --port 16006 --reload_interval 30 --samples_per_plugin "images=8,scalars=1000" --load_fast=false`) and Mac-side `slurm/tb_tunnel.sh` (`ssh -t -o ExitOnForwardFailure=yes -o ServerAliveInterval=60 -L 6006:127.0.0.1:16006`), document generic `$USER` SSH port-forwarding and CfCA login-node etiquette in `docs/specula-training-recipe.md` and `README.md`, and verify with `bash -n`, live mock `tb_g00.sh` port-collision/timeout subprocess tests in `tests/test_cli.py`, zero personal usernames in tracked files, and `openspec validate add-psfr-tensorboard-and-g00-tunnel --type change --strict`.

## Workflow follow-up

- Sync delta specs and archive `add-psfr-tensorboard-and-g00-tunnel` after Coordinator Audit sign-off.
