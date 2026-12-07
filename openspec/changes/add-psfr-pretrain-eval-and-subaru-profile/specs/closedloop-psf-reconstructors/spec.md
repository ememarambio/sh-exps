# closedloop-psf-reconstructors Spec Delta

## MODIFIED Requirements

### Requirement: Closed-loop architecture and telemetry ablation controls
The exposure model SHALL support asymmetric decoder width `decoder_dim`, configurable per-frame `num_registers` (default `4`, backward-compatible on legacy checkpoints), optional omission of direct PSF DM command keys (`psf_use_commands=False`), zeroed-command telemetry (`--command-mode zero`), and `poppy`-backed Subaru AO188+IRCS pupil profiling in `psfr profile` (`788` illuminated subapertures at `256 x 256`), matching `dev.py` `state_dict` bitwise at default settings.

#### Scenario: Asymmetric encoder-to-decoder cross-attention width and default bitwise parity
- **GIVEN** an exposure configuration with `dim=24, decoder_dim=16, heads=2` versus default `decoder_dim=None` on miniature `[B, T, 28, 28]` SHWFS frames (`electrons`), `[B, T, M]` DM commands, `[32, 32]` pupil, and `[B, Q, 3]` `1250/2200 nm` queries
- **WHEN** forward and backward passes execute and `partition_exposure_parameters` inspects trainable weights
- **THEN** `decoder_dim=16` produces `[B, T, 24]` encoder tokens, `[16, 24]` cross-attention `k_proj`/`v_proj` weights routed to `Muon` with finite gradients across all parameters, whereas `decoder_dim=None` matches `dev.py` `state_dict` keys and outputs bitwise (`rtol=0, atol=0`)

#### Scenario: Direct PSF command-key exclusion leaves zero unused parameters and preserves command-mode zero slots
- **GIVEN** an exposure model with `psf_use_commands=False` alongside a model run under `--command-mode zero` (`psf_use_commands=True`)
- **WHEN** a supervised loss is backpropagated on `psf_use_commands=False`, and `encode` runs under `--command-mode zero`
- **THEN** `psf_use_commands=False` omits `command_key_ids` from `state_dict()` so every trainable parameter receives a non-None gradient, while `--command-mode zero` feeds zeroed DM coefficients yet retains `[B, T, 12, dim]` command tokens and learned slot identities in both encoder and PSF decoder

#### Scenario: Configurable VGGT-Omega register count and poppy Subaru pupil profiling
- **GIVEN** an exposure configuration with `num_registers=16` (`4 x 4` virtual `10^3`-base 2D-RoPE grid) versus a legacy checkpoint config omitting `"num_registers"`, and `psfr profile` invoked with `--cpu-smoke` (`patch_grid = 4`, `32 x 32`) or full `patch_grid = 32` (`256 x 256` on Subaru `D = 7.92223 m`, `D_sec = 2.59767 m`, `51.75 deg` asymmetric `0.224 m` spiders)
- **WHEN** `omega` register attention is evaluated at `num_registers=16`, legacy checkpoint settings pass through `encoder_training_settings`, and `psfr profile` executes
- **THEN** `num_registers=16` produces `[S_reg, heads, 16*T, 16*T]` `float32` register attention rows summing to `1.0` (`atol=1e-6`), legacy checkpoint configs default `"num_registers"` to `4` without mismatch errors, and `psfr profile` constructs the Subaru AO188+IRCS pupil via `poppy` (`generate_subaru_pupil`), reporting `num_registers` and `illuminated_subapertures` (`788` at `patch_grid = 32`, `16` at `--cpu-smoke` `patch_grid = 4`) in JSON

### Requirement: Memory-bounded query-sliced probe bundle export
The `psfr probes` workflow SHALL export a `< 100 MB` `probe_bundle/` on `cpu`, `mps`, or `cuda` without FFmpeg or Node in `--demo` or checkpoint mode, stacking `run_id`-matched `0.2 s` windows (`--max-stack-windows`, `--long-psf-dir`) in `O(1)` memory per window while extracting `float32` query-sliced cross-attention (`<= 32` PSF queries, `<= 8` phase tiles), `omega` register maps, and top-3 PCA RGB tokens without `[heads, N_all, N_all]` allocation.

#### Scenario: Exact float32 query-sliced attention parity without full-exposure matrix materialization
- **GIVEN** a **PSF-Reconstruction Transformer** (`encoder_pairs >= 1`) on an exposure with `T` frames, `A` illuminated subapertures (`32 x 32` grid on `D = 7.92223 m`), `num_registers >= 1` per-frame registers (default `4`, e.g., `16`), and `12` DM command tokens per frame (`702` modes in `nm` RMS wavefront OPD)
- **WHEN** query-sliced attention extraction runs for `N_sel <= 32` `(x_arcsec, y_arcsec, wavelength_nm)` PSF queries (`±10.5 arcsec`, `1250..2200 nm`), `N_sel <= 8` `8 x 8` pupil-tile phase queries, and up to `min(3, encoder_pairs)` register stages (`(2, 6, 10)` at `encoder_pairs = 12`)
- **THEN** extracted `float32` query-row probabilities `softmax((q_sel @ k.transpose(-2, -1)) / sqrt(head_dim))` sum to `1.0` (`atol=1e-6`), match row slices of dense reference attention on miniature `T` within `rtol=1e-5, atol=1e-6`, produce `[S_reg, heads, num_registers*T, num_registers*T]` (`400 x 400` at default `num_registers = 4, T = 100`; `1600 x 1600` at `num_registers = 16, T = 100`) register maps, and never allocate `[heads, N_all, N_all]`

#### Scenario: Demo preview seeding, O(1) multi-window long-exposure stacking, and progressive ablation export
- **GIVEN** either `--demo` mode (`50 x 0.2 s = 10.0 s` windows seeded from read-only `presentation/data/specula_insets.npz` when present or synthetic fallback) or checkpoint mode with one primary `--checkpoint`, `W >= 1` consecutive `run_id`-matched `0.2 s` windows (up to `--max-stack-windows`, default `50`), and optional `--long-psf-dir`, `--omega-checkpoint`, `--zero-dm-checkpoint`, `--pretrainer-checkpoint`, `--mse-run`, `--consistency-run`, and `--eval-metrics`
- **WHEN** `ultimate-project psfr probes` executes on `cpu`
- **THEN** total `probe_bundle/` size is `< 100 MB` with zero unread `.npz` keys, multi-window stacking accumulates frame-weighted `I_hat_{1:k} = sum(N_w * I_hat_w) / sum(N_w)` sequentially in `O(1)` memory per window (matching `--long-psf-dir` `sample_kind="long_psf"` stamps when all `W` windows of that `run_id` are stacked), `--demo` sets `bundle_manifest.json["is_preview"] == true` with `0.2 -> 10.0 s` stacked telemetry/PSFs, single-checkpoint mode succeeds without optional checkpoints while recording `has_pretrained_readout == false`, and supplying optional ablation paths populates comparative arrays cleanly

### Requirement: Mid-epoch checkpointing, preemption signal recovery, and max-steps WSD horizons
Closed-loop `psfr pretrain` and `psfr train` SHALL support `--save-every-steps`, `SIGUSR1`/`SIGTERM` checkpointing, exact mid-epoch `--resume`, and `--max-steps` WSD horizons, while `psfr pretrain` SHALL additionally support periodic `--val-every-steps`, `--sobol-summary` top-1 `(lr, beta1, weight_decay)` loading, and idempotent exit-`0` `--resume` at `global_step == total_updates`.

#### Scenario: Exact mid-epoch resume parity, signal-triggered checkpoint save, and max-steps WSD trajectory
- **GIVEN** a supervised or MultiMAE closed-loop run with `--max-steps 6`, `--grad-accum 2`, and `--save-every-steps 2` on miniature SPECULA exposures
- **WHEN** Run A executes all `6` updates uninterrupted (saving `.stable.pt` prior to cooldown step `4`), while Run B stops after step `2` (or receives `SIGUSR1` during step `3`, completing that update, writing `<stem>.pt` with `window_cursor` and `global_step`, and exiting `0`) and finishes via `--resume`
- **THEN** Run B skips completed microstep windows in the active epoch without rescanning `residual_phase.npy` on disk, writes strictly monotonic `0..5` `global_step` records in `<stem>.history.jsonl`, matches Run A's final model weights, `Muon`/`AdamW` states, and scheduled WSD learning rates (`5%` warmup, `75%` plateau, `20%` `1 - sqrt(t)` cooldown over `total_updates = 6`) within `rtol=0, atol=0` on CPU, and saves `<stem>.stable.pt` at identical step `4`

#### Scenario: Pretraining mid-epoch validation, Sobol top-1 resolution, and idempotent completed-horizon resume
- **GIVEN** miniature indexed SPECULA `train.csv` and `val.csv` manifests (`700 nm` `electrons`, `1`-step delayed DM commands in `nm` OPD, `2 ms` cadence), a `psfr_sobol_summary.csv` containing ranked healthy and diverged trials, and an all-diverged `psfr_sobol_summary.csv`
- **WHEN** `psfr pretrain` runs with `--sobol-summary <csv> --val-every-steps 2 --max-steps 4` (with and without explicit `--lr` override), then is re-invoked with `--resume --max-steps 4` after completing all `4` updates, and is also invoked with the all-diverged Sobol CSV
- **THEN** `--sobol-summary` resolves the top-1 non-diverged finite `val_loss` row's `(lr, beta1, weight_decay)` while honoring any explicit `--lr`/`--beta1`/`--weight-decay` CLI override (and raises `ValueError` on the all-diverged CSV), `--val-every-steps 2` validates at mid-epoch update `2` and horizon-end update `4` without duplicating epoch-closing validation (updating `<stem>.best.pt`, `<stem>.history.jsonl`, and TensorBoard `val/*`), and `--resume --max-steps 4` on the completed checkpoint exits `0` without mutating `<stem>.pt`, `<stem>.best.pt`, `<stem>.stable.pt`, `<stem>.history.jsonl`, `<stem>.probes/`, or `--tb-logdir`

## ADDED Requirements

### Requirement: Standalone MultiMAE pretraining evaluation and per-mode DM OPD diagnostics
Closed-loop `psfr pretrain --eval-only` SHALL evaluate a saved `TubeMaskPretrainer` checkpoint over `--val-manifest` under single-process or DDP `torch.inference_mode()` with `float64` reductions across both MultiMAE and `100%` DM-dropout regimes, emitting `summary.json`, `metrics.npz` (with `[702]` per-mode `nm` RMS wavefront OPD RMSE, physical `electrons` spot RMSE, and `by_campaign` breakdowns), and an optional rank-0 TensorBoard modal-RMSE figure.

#### Scenario: Per-mode nm OPD RMSE analytical perturbation sensitivity, regime separation, and DDP parity
- **GIVEN** a saved `TubeMaskPretrainer` checkpoint and a multi-campaign held-out `val.csv` manifest (`reference_profile` and `intermediate_profile`) containing `[B, T, 224, 224]` `700 nm` SHWFS frames (`electrons`) and `[B, T, M]` (`M = 702` on Subaru, miniature `M` in unit tests) `1`-step delayed DM commands in `nm` RMS wavefront OPD (`D = 7.92223 m`, `2 ms` cadence)
- **WHEN** `psfr pretrain --eval-only --checkpoint <ckpt> --val-manifest val.csv --eval-output-dir <out>` executes on 1 process versus 2-rank `gloo` DDP (with optional `--tb-logdir`), and when a known constant offset `+delta_nm` is added purely to predicted DM mode `m_0`
- **THEN** `summary.json` and `metrics.npz` record finite `multimae` and `full_dm_dropout` (`0` visible DM frames, visible wind-tube spots only) metrics including `[M]` `dm_mode_rmse_nm`, `[M]` `dm_mode_norm_rmse` (`dm_mode_rmse_nm / command_scale_nm`), `[M]` `command_scale_nm`, scalar `dm_opd_rmse_nm`, `dm_total_wavefront_rmse_nm == sqrt(sum_m dm_mode_rmse_nm[m]^2)` (`rtol=1e-6, atol=1e-7`), `dm_norm_mse`, `spots_asinh_mse`, physical `sinh`-inverted `spots_electrons_rmse`, and `by_campaign` breakdowns (`reference_profile`, `intermediate_profile`, including per-campaign `[M]` `dm_mode_rmse_nm`), perturbing mode `m_0` shifts `dm_mode_rmse_nm[m_0]` while leaving all modes `m != m_0` invariant within `atol=1e-7`, 1-rank and 2-rank DDP outputs agree within `rtol=1e-6, atol=1e-7`, and rank 0 logs `eval/dm_mode_rmse_nm` to TensorBoard when `--tb-logdir` is passed
