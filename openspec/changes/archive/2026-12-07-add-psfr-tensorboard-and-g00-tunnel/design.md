# Design

## Context

See `proposal.md` for motivation. Closed-loop `psfr pretrain` and `psfr train` already compute post-step scalar records in `<stem>.history.jsonl` and rank-0 WSD probe arrays in `<stem>.probes/step_*.npz` (`psfr_telemetry.py`), while `psfr lr-range` and `psfr sobol-sweep` emit CSV/JSON artifacts (`psfr_sweep.py`). On NAOJ CfCA (`g00.cfca.nao.ac.jp`), compute jobs run inside Apptainer `.sif` containers mounting `/cfca-work` Lustre, whereas the shared login node `g00` lacks `squashfuse` (cannot execute `.sif`), restricts inbound VPN ports (`--bind_all` unreachable), and enforces responsible login-node memory and runtime hygiene.

## Goals / Non-Goals

**Goals:**
- Provide opt-in `--tb-logdir <dir>` across `psfr pretrain`, `psfr train`, `psfr lr-range`, and `psfr sobol-sweep` with strict lazy `tensorboard` importing and fail-fast `ImportError` when `--tb-logdir` is passed without `tensorboard`.
- Stream FP32 scalar curves, zero-extra-forward Matplotlib WSD probe figures (preserving Subaru `D = 7.92223 m`, `700 nm` `electrons`, `1250 nm` `rad`, `nm` OPD, `lam/D` `dex`, and `u/(D/lam)` MTF physical units), and Sobol `HParams` on DDP rank 0 while keeping Lustre event files compact (`< ~10 MB`/run).
- Provide CfCA-compliant `g00` localhost TensorBoard launching and Mac SSH port-forwarding scripts (`slurm/tb_g00.sh`, `slurm/tb_tunnel.sh`) with memory caps, 30 s Lustre polling, `ssh -t` SIGHUP teardown, and a configurable 2-hour `timeout` cap.

**Non-Goals:**
- Logging full parameter/gradient histograms (`add_histogram` across 24 Transformer blocks), which bloats Lustre event files and degrades SSH latency.
- Adding a standalone `.history.jsonl -> event` replay CLI subcommand or silent fallback when `--tb-logdir` is requested without `tensorboard`.
- Persistent `nohup`/`tmux` login-node daemons on `g00`.

## Decisions

### 1. Lazy Rank-0 `SummaryWriter` Lifecycle and `SIGUSR1` Resume Continuity
- **Choice**: Add `create_psfr_summary_writer(tb_logdir, *, is_rank_zero, purge_step=None)` in `psfr_telemetry.py`. When `tb_logdir is None`, return `None` without importing `tensorboard`. When `tb_logdir is not None`:
  - Import `SummaryWriter` from `torch.utils.tensorboard` **before** heavy GPU training begins on all ranks (or check availability before constructing on rank 0) so missing `tensorboard` inside `.sif` fails fast with a clear `ImportError` at startup rather than silently skipping or desynchronizing DDP ranks.
  - Only DDP rank 0 (`is_rank_zero=True`) instantiates `SummaryWriter(log_dir=..., purge_step=purge_step)` and creates directories; non-zero ranks get `None` so multi-GPU `torchrun` never races on shared Lustre event files.
  - On `--resume` with `start_global_step > 0`, pass `purge_step=int(start_global_step)` so TensorBoard cleanly discards any uncommitted steps `>= start_global_step` after `SIGUSR1` preemption.
  - On `--branch-from <stem>.stable.pt`, pass `purge_step=None` into the branch's new `--tb-logdir` and log strictly from `start_global_step` onward so branched runs fork off the parent curve at the exact cooldown boundary without mutating parent event files.
  - Always `writer.flush()` at periodic checkpoints, validation boundaries, and before returning, and `writer.close()` inside a `try ... finally` block so `SIGUSR1` exits flush clean trailing CRC records on Lustre.
- **Alternatives considered**: Silent `UserWarning` fallback when `tensorboard` is missing -> rejected per user preference for explicit fail-fast container verification.

### 2. Zero-Extra-Forward FP32 Telemetry & Probe Figures (`psfr_telemetry.py`)
- **Choice**: Piggyback directly on existing rank-0 FP32 scalar reductions and in-memory WSD probe dicts (`_capture_supervised_probe` and `_capture_pretrain_probe`, up to `24` steps per run) without running any extra model forward pass:
  - **Scalars (`float32` / Python `float`)**:
    - `psfr pretrain`: `train/loss_total`, `train/loss_spots`, `train/loss_dm` (+ `train/loss_<aux>`), `optim/lr`, `optim/muon_grad_norm`, `optim/adamw_grad_norm`, periodic `model/layerscale_rms`, epoch `val/loss_mean` + `val/loss_<src>`, and probe `probe/spots_mse`, `probe/dm_mse`, `probe/dm_dropout_mse`, `probe/tube_frames`.
    - `psfr train`: `train/loss_total`, `train/loss_phase`, `train/loss_shape`, `train/loss_flux`, `train/loss_consistency`, `optim/lr`, `optim/muon_grad_norm`, `optim/adamw_grad_norm`, periodic `model/layerscale_rms`, epoch `val/loss_ref_total`, `val/loss_phase`, `val/loss_hellinger`, `val/loss_flux`, and probe `probe/phase_rms_rad`, `probe/signed_piston_rad`, `probe/hellinger_j`, `probe/hellinger_k`, `probe/flux_abs_error_j`, `probe/flux_abs_error_k`, `probe/radial_dex_core_j`, `probe/radial_dex_ao_control_j`, `probe/radial_dex_super_nyquist_wings_j`, `probe/mtf_rel_error_passband_j`.
  - **Compact Matplotlib Probe Figures (`Agg`-safe, `dpi=110`, `writer.add_figure(..., close=True)` + explicit `plt.close(fig)`)**:
    - Supervised `probes/phase_psf_mtf`: 2x3 compact diagnostic grid cast to `float32` (`eps = 1e-12` before `log10` PSF display): piston-removed J-band (`1250 nm`) pupil phase `true`, `pred`, and `pred - true` (`rad`), on-axis & outer-field J-band `log10` step-mean PSF comparison (`0.5 * lambda / D`, `D = 7.92223 m`), and 1D radial `dex` (`lam/D`, marking `2.44` core and `16.0` SHWFS Nyquist) + radial MTF (`u / (D / lambda)`).
    - Pretrain `probes/multimae_spots_and_dm`: 2x2 compact grid cast to `float32`: mid-frame `[32, 32]` visible subaperture mask, `asinh`-compressed/linear `700 nm` SHWFS `electrons` true vs. reconstructed frame (`[224, 224]`), and `100%` DM-dropout `702`-mode `[T, 702]` `nm` OPD true vs. reconstructed spectrograms.
- **Note when `--no-probes` is passed**: Scalars still log to TensorBoard every step; only probe figures/scalars are skipped.

### 3. Sweep Logging & Disjoint Slurm-Array `HParams` (`psfr_sweep.py`)
- **Choice**:
  - `psfr lr-range`: Write to `--tb-logdir` on rank 0 (`lr_range/lr`, `lr_range/raw_train_loss`, `lr_range/smooth_train_loss`, per-term `lr_range/loss_*`, `lr_range/muon_grad_norm`, `lr_range/adamw_grad_norm`, periodic `lr_range/val_loss`, plus `lr_range/suggested_lr_low`, `lr_range/suggested_lr_high`, `lr_range/anchor_lr`).
  - `psfr sobol-sweep`: Each trial `idx` opens its own isolated writer at `Path(tb_logdir) / f"trial_{idx:04d}"` so concurrent Slurm `--array=0-15%4` jobs never contend on directories or files. Log `sweep/train_loss`, `sweep/lr`, `sweep/muon_grad_norm`, `sweep/adamw_grad_norm`, and `sweep/val_loss`, then record `writer.add_hparams({"lr": float(lr), "beta1": float(beta1), "weight_decay": float(wd), "objective": str(objective)}, {"hparam/best_val_loss": finite_or_sentinel, "hparam/final_train_loss": finite_or_sentinel, "hparam/diverged": float(1.0 if diverged else 0.0)}, run_name=".")` (using `run_name="."` or trial-local layout so `add_hparams` does not spawn nested timestamp subdirectories, and sanitizing `inf`/`nan` on diverged trials so protobuf serialization never raises or drops the row). `--aggregate-only` skips creating trial writers.

### 4. CfCA `g00` Loopback Server & Mac SSH Tunnel (`slurm/`, `docs/specula-training-recipe.md`)
- **Choice**:
  - `slurm/02_lr_range.slurm`, `03_sobol_sweep.slurm`, `04_pretrain.slurm`, `05_train.slurm`: Define `TB_ROOT="${TB_ROOT:-${DATA_ROOT}/runs/tb}"` and `ENABLE_TB="${ENABLE_TB:-1}"`, appending `--tb-logdir "${TB_ROOT}/<run_slug>"` when `ENABLE_TB == 1` (skipping `--tb-logdir` in `03_sobol_sweep.slurm` when `AGGREGATE_ONLY == 1`).
  - `slurm/tb_g00.sh`: Bootstraps `/cfca-work/${CFCA_USER}/.venvs/tb` (`python3 -m venv` + `pip install --upgrade pip tensorboard`) if missing, checks `127.0.0.1:${TB_REMOTE_PORT:-16006}` via Python `socket.bind(("127.0.0.1", port))` before launching so it never collides with another NAOJ user, exports `OMP_NUM_THREADS=1`, and runs `exec timeout "${TB_MAX_HOURS:-2}h" "${TB_VENV}/bin/tensorboard" --logdir "${TB_ROOT}" --host 127.0.0.1 --port "${TB_REMOTE_PORT:-16006}" --reload_interval "${TB_RELOAD_SEC:-30}" --samples_per_plugin "images=8,scalars=1000" --load_fast=false`.
  - `slurm/tb_tunnel.sh`: Runs on macOS/Linux laptop (`ssh -t -o ExitOnForwardFailure=yes -o ServerAliveInterval=60 -L "${TB_LOCAL_PORT:-6006}:127.0.0.1:${TB_REMOTE_PORT:-16006}" "${CFCA_USER}@${CFCA_HOST:-g00.cfca.nao.ac.jp}" ...`), ensuring `Ctrl+C`, terminal close, VPN drop (`SIGHUP`), or `TB_MAX_HOURS` cleanly terminates the remote process.

## Risks / Trade-offs

- **[Risk] Diverged Sobol trial passing `NaN`/`Inf` into `add_hparams` or scalar summaries** -> Mitigation: Guard non-finite metrics before `add_hparams` (recording `diverged=1.0` and a finite fallback/clamped metric or skipping non-finite step scalars while preserving the `HParams` trial row) and test explicit diverged trials via `EventAccumulator`.
- **[Risk] `SummaryWriter.add_hparams` creating nested timestamp subdirectories that clutter TensorBoard run names** -> Mitigation: Pass `run_name="."` (supported in PyTorch `SummaryWriter.add_hparams`) and verify directory structure and `EventAccumulator` scalar/hparam tags in unit tests.
- **[Risk] Multi-rank DDP race if non-zero ranks import/check differently from rank 0** -> Mitigation: Validate `tensorboard` import availability identically on all ranks at startup before DDP collectives so all ranks fail fast together if `tensorboard` is missing, while only rank 0 opens files.
