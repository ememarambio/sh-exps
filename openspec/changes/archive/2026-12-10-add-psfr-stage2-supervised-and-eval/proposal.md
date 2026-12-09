# Proposal

## Why

Stage-1 closed-loop MultiMAE pretraining on the 600-observation Subaru/ULTIMATE SPECULA dataset (`788` illuminated SHWFS subapertures at `700 nm`, `702` controlled KL/DM modes in `nm` RMS wavefront OPD, `dim=256, heads=8, num_registers=16, frame_chunk=100`) has completed, showing that `16`-register `omega` matches `interleaved` within `0.039 electrons` on masked SHWFS spots (`1197.50` vs. `1199.43 nm` MultiMAE DM RSS) while profiled full-token Stage-2 updates (`81,600` unmasked tokens + `32` J/K queries) run `21.2%` faster (`2.65 s` vs. `3.37 s`) and use `3.2 GiB` less VRAM (`29.13` vs. `32.32 GiB` on 40 GB A100). Moving into the full Stage-2 supervised wide-field PSF reconstruction comparison (`[S1] interleaved` vs. `[S2] omega`) exposes six concrete gaps across `psfr train`, `psfr eval`, and the Stage-2 Slurm runbook (`slurm/02..06.slurm`):

1. `psfr train` (`src/ultimate_project/cli.py`, `psfr_runners.py`) lacks Stage-1's operational parity flags: `--val-every-steps` (leaving a `1,500`-update validation blind spot per `24,000`-window epoch), `--sobol-summary` top-1 `(lr, beta1, weight_decay)` resolution, and idempotent exit-`0` `--resume` at horizon completion (`global_step == total_updates`).
2. Both `run_psfr_train` and `run_psfr_pretrain` enforce exact `grad_accum` equality on `--resume` (`psfr_runners.py`) even when `effective_batch = world_size * grad_accum` and `updates_per_epoch` are unchanged, blocking mid-epoch checkpoints started on `4` GPUs (`grad_accum=4`) from resuming on `8` GPUs (`grad_accum=2`) across fragmented cluster partitions.
3. Supervised inference paths—`_evaluate_supervised_validation` (`psfr_runners.py`), `_capture_supervised_probe` (`psfr_telemetry.py`), and `run_psfr_eval` (`psfr_eval.py`)—execute `model.encode(...)` on all `81,600` tokens in `float32` without `_sdpa_backend_context(device)` + `bfloat16` autocast, disabling FlashAttention-2 (`4x-8x` slower and risking VRAM spikes right after `32.3 GiB` training steps).
4. `psfr eval --train-manifest` (`psfr_eval.py`) scans all `24,000` `train.csv` `[1025, 128, 128]` J/K PSF stamps (`3.22 TB`) serially on **every** DDP rank prior to `setup_distributed()`, with no DDP sharding or reusable disk cache across `[S1] interleaved` and `[S2] omega` evaluations, and lacks `--tb-logdir` TensorBoard scalar/figure reporting.
5. `slurm/02_lr_range.slurm` and `slurm/03_sobol_sweep.slurm` do not wire `--pretrained-encoder`, `--encoder-lr-scale` (`0.3`), `--command-mode`, or `--consistency-weight` for Stage-2 supervised sweeps, and restrict single-GPU sweeps to `any-1gpu` (`--cpus-per-task=6`, `--time=06:00:00`, `--array=0-15%2`) instead of harvesting multi-partition backfill slots (`any-1gpu,ga40-1gpu,ga80-1gpu,dgx-full`, `--cpus-per-task=4`, `--time=04:30:00`, `--array=0-15%8`).
6. Legacy `slurm/05_train.slurm` and `slurm/06_eval.slurm` omit the Stage-1 architecture (`--dim 256 --decoder-dim 192 --heads 8 --psf-depth 3 --num-registers 16 --frame-chunk 100`), differential encoder LR (`--encoder-lr-scale 0.3`), automatic `NPROC` / `GRAD_ACCUM = 16 / NPROC` scaling, post-training `val.csv` evaluation, collision-free `EVAL_OUT` / `PROBES_OUT` paths, and `--omega-checkpoint` + `--pretrainer-checkpoint` comparative `probe_bundle/` wiring.

## What Changes

- **Stage-2 operational parity & cross-GPU `effective_batch`-invariant `--resume` (`cli`, `psfr_runners`)**:
  - Add `--val-every-steps <N>` (default `0` = epoch/horizon boundaries only) and `--sobol-summary <csv>` (default `None`, with explicit `--lr`, `--beta1`, and `--weight-decay` CLI override precedence) to `psfr train`.
  - Make `psfr train --resume` idempotent (`exit 0`, zero file/TensorBoard mutation) when a checkpoint already matches config/schedule and satisfies `global_step == total_updates`.
  - Allow cross-GPU mid-epoch `--resume` in both `run_psfr_train` and `run_psfr_pretrain` whenever `effective_batch = world_size * grad_accum` and `updates_per_epoch` match (`1x16 <-> 2x8 <-> 4x4 <-> 8x2`), rescaling saved per-rank `window_cursor` cleanly via `(raw_cursor // saved_grad_accum) * grad_accum`.
- **BF16 FlashAttention-2 supervised inference with FP32/FP64 metric reductions (`psfr_runners`, `psfr_telemetry`, `psfr_eval`, `psfr_sweep`)**:
  - Execute `encode`, `decode_phase`, and chunked `psf_decoder` under `@torch.inference_mode()` with `_sdpa_backend_context(device)` + `torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16)` on CUDA/MPS inside `_evaluate_supervised_validation`, `_capture_supervised_probe`, and `run_psfr_eval`, casting decoded phase (`rad` at `1250 nm`) and PSF stamps immediately to `float32`/`float64` so all loss, Hellinger, `dex`, quadrupole `(e1, e2, R^2)`, and MTF reductions retain full precision.
- **DDP-sharded & disk-cached `mean_psf_baseline` plus `--tb-logdir` on `psfr eval` (`cli`, `psfr_eval`, `psfr_telemetry`, `specula`)**:
  - Initialize distributed execution before `--train-manifest` baseline computation in `run_psfr_eval`, shard baseline stamp accumulation across DDP ranks (`train_records[rank::world_size]`) reduced in `float64` via `dist.all_reduce(..., SUM)`, and add `--baseline-cache <npz>` to atomically save/reuse the validated `[N_fields, 2, S, S]` `float64` mean-PSF baseline (`field_ids`, `field_xy`, `num_train_exposures`, `pupil_sha256` / exact `pupil` array check) across `[S1]` and `[S2]` evaluations.
  - Add optional `--tb-logdir` to `psfr eval`, logging rank-0 `eval/*` wide-field J/K scalars (`phase_rms_rad`, `hellinger`, `radial_dex_{core,ao_control,super_nyquist_wings}`, `mtf_rel_error`, `wing_ellipticity_error`, plus `eval/baseline/*` when `--train-manifest` or `--baseline-cache` is supplied) and a headless `Agg` J/K radial wing-`dex` & MTF comparison figure (`eval/widefield_wing_and_mtf`).
- **Stage-2 Slurm pipeline & documentation alignment (`docs/specula-training-recipe.md`, gitignored `slurm/{02,03,03b,05,06}.slurm` & `slurm/README.md`)**:
  - Update `slurm/02_lr_range.slurm`, `slurm/03_sobol_sweep.slurm`, and `slurm/03b_sobol_summary.slurm` for multi-partition 1-GPU backfill (`any-1gpu,ga40-1gpu,ga80-1gpu,dgx-full`, `--cpus-per-task=4`, `--time=04:30:00`, `--array=0-15%8`) and Stage-2 supervised transfer flags (`PRETRAINED_ENCODER`, `ENCODER_LR_SCALE=0.3`, `COMMAND_MODE=real`, `CONSISTENCY_WEIGHT=0.0`).
  - Update `slurm/05_train.slurm` (`dgx-full` `8x A100` default with auto `NPROC` / `GRAD_ACCUM = 16 / NPROC`, `DIM=256`, `DECODER_DIM=192`, `HEADS=8`, `PSF_DEPTH=3`, `NUM_REGISTERS=16`, `FRAME_CHUNK=100`, `ENCODER_LR_SCALE=0.3`, `CONSISTENCY_WEIGHT=0.0`, `MAX_STEPS=10000`, `VAL_EVERY_STEPS=500`, `--sobol-summary`, `PREEMPTED`-guarded post-train DDP `psfr eval` on `val.csv`, and `EVAL_ONLY=1`) and `slurm/06_eval.slurm` (`ga40-2gpu,ga80-2gpu,dgx-full`, collision-free `EVAL_OUT` / `PROBES_OUT`, `--baseline-cache`, `--tb-logdir`, and automatic `--omega-checkpoint` + `--pretrainer-checkpoint` `probe_bundle/` wiring), alongside `slurm/README.md` and `docs/specula-training-recipe.md`.

## Capabilities

### New Capabilities

<!-- None: extends existing closed-loop and CLI capabilities -->

### Modified Capabilities

- `closedloop-psf-reconstructors`: Extend `psfr train` with `--val-every-steps`, `--sobol-summary`, and idempotent completed-horizon `--resume`; enable `effective_batch`-invariant cross-GPU mid-epoch `--resume` across `psfr train` and `psfr pretrain`; execute supervised validation, WSD probes, and `psfr eval` under CUDA/MPS `bfloat16` SDPA autocast with `float32`/`float64` metric reductions; and add DDP-sharded `--baseline-cache` plus rank-0 `--tb-logdir` wide-field diagnostics to `psfr eval`.
- `wavefront-evaluation-and-cli`: Update `Standard src-layout packaging and subcommand CLI` to register `--val-every-steps` and `--sobol-summary` on `psfr train` and `--baseline-cache` and `--tb-logdir` on `psfr eval` while keeping `psfr eval` strictly `tensorboard`-free whenever `--tb-logdir` is omitted.

## Impact

- **Code**: `src/ultimate_project/cli.py`, `src/ultimate_project/training/psfr_runners.py`, `src/ultimate_project/training/psfr_sweep.py`, `src/ultimate_project/training/psfr_telemetry.py`, `src/ultimate_project/evaluation/psfr_eval.py`, `src/ultimate_project/data/specula.py`.
- **Tests**: `tests/test_closedloop_psf.py`, `tests/test_cli.py`.
- **Docs & Local Scripts**: `docs/specula-training-recipe.md`, plus gitignored `slurm/{02_lr_range,03_sobol_sweep,03b_sobol_summary,05_train,06_eval}.slurm` and `slurm/README.md` (gitignored `slurm/` files are updated during implementation while respecting CLI tests' untracked-path non-mutation invariants).
- **Checkpoints & Compatibility**: Fully backward-compatible with existing Stage-1 (`pretrain_{interleaved,omega}.best.pt`) and Stage-2 checkpoints; zero new third-party dependencies.
