# Training the PSF-reconstruction transformer

Use **12 frame/cross-frame pairs in the encoder and three cross-attention blocks in both the phase and PSF decoders** (`phase_depth=3`, `psf_depth=3`). Use six heads as the dense `dim=144` baseline and start with the information supplied by the telemetry. Introduce a second encoder dimension early enough to check whether conclusions about that information depend on capacity. Train both decoders and the shared encoder on their direct phase and PSF targets. Add the optional on-axis loss only after checking the propagation against SPECULA.

## Choosing the model size

Marambio-Jimenez et al. used a 144-dimensional ViT with six heads, four spatial register tokens, 12 spatial self-attention blocks and three phase-decoder cross-attention blocks. Their open-loop, single-frame experiment found the lowest overall residual phase variance among the tested reconstructors. On the 32 × 32 SHWFS, the modal analysis also favored the ViT over the U-Net. This establishes a successful configuration for the spatial reconstruction problem. The study did not isolate the contribution of depth at fixed `dim`. [Conference paper, §§3.2, 4 and Fig. 5](https://arxiv.org/abs/2611.29991)

For the exposure model, keep that spatial depth and phase-decoder depth together as the reference point. The paper used one query per output pupil pixel. This model uses one query per 8 × 8 pupil tile and predicts all 64 phase pixels from it. The 100-frame interleaved encoder, mirror-command tokens and field-dependent PSF decoder also belong to the new experiment. The exposure baseline alternates frame-local and full-exposure attention over 12 pairs.

Each exposure is encoded once. Both decoders reuse the telemetry, and the same memory serves every PSF field and wavelength. Increasing the encoder dimension tests whether each subaperture and command token can carry more information for both tasks while preserving the spatial processing depth that worked for SHWFS reconstruction. D4RT motivates this division of work. Its encoder-size ablation varied backbone configurations, so it provides no direct comparison of dimension against depth for this exposure model. [D4RT, §§2 and 4.4](https://arxiv.org/html/2512.08924v1)

| Experiment | Encoder dim | Phase / PSF decoder dim | Heads / Registers | What the comparison measures |
|---|---:|---:|---|---|
| Baseline | 144 | 144 / 144 | 6 / 4 | Transfer of the established spatial design to joint phase and PSF supervision |
| Encoder-dimension comparison | 192 | 144 / 144 | 6 / 4 | Value of a richer shared telemetry representation at fixed decoder capacity |
| Optional follow-up | 192 | 192 / 192 | 6 / 4 | Additional value of increasing decoder capacity with the encoder held at 192 |
| CfCA A100-40GB Stage-1/2 target | 256 | 192 / 192 | 8 / 16 | Hardware-aligned `head_dim=32` (`hdim32` FlashAttention-2, `[256, 1024]` BF16 Tensor Core / `Muon` tiles) with `psf_depth=3`, `phase_depth=3`, `frame_chunk=100`, and VGGT-Omega-aligned `16` (`4 x 4`) spatial register tokens |

Both `psfr profile` and `psfr train` accept `--dim` and optional `--decoder-dim` (both divisible by `4 * heads`, defaulting `--decoder-dim` to `--dim` when omitted), and all closed-loop training/profiling/sweep subcommands (`psfr {pretrain, train, profile, lr-range, sobol-sweep}`) accept `--num-registers` (`ExposureConfig.num_registers`, default `4` for backward compatibility with legacy checkpoints, `16` for the VGGT-Omega `4 x 4` virtual `10^3`-base 2D-RoPE register grid). The middle row uses `--dim 192 --decoder-dim 144`: each cross-attention layer in `OnAxisPhaseDecoder` (`AsymmetricPhaseCrossBlock`) and `FieldPSFDecoder` (`PSFCrossAttention`) projects 192-dimensional encoder memory tokens to 144-dimensional keys and values (routed as rectangular `[144, 192]` matrices to `Muon` with `match_rms_adamw`), while keeping 144-dimensional queries, pupil-patch projections, and phase/PSF output heads. The CfCA A100-40GB Stage-1/2 target (`--dim 256 --decoder-dim 192 --heads 8 --phase-depth 3 --psf-depth 3 --num-registers 16 --frame-chunk 100`) aligns `head_dim = 32` to native FlashAttention-2 `hdim32` tiles and power-of-2 `[256, 1024]` MLP/QKV GEMMs while keeping the `144`/`192` ablations available under identical CLI flags. Passing `--dim 192` without `--decoder-dim` corresponds to the third row (`192 / 192`), which also widens the linear map generating all 16,384 PSF pixel logits.

Keep the exposures, query draws, effective batch and optimizer updates matched. At fixed token count, increasing the encoder dimension from 144 to 192 increases the stored encoder features by one third. Dense projections with both input and output equal to the encoder dimension require about 1.78 times as many multiply-adds. Measure full-exposure GPU-hours and peak memory on the cluster. Compare held-out phase RMS and J/K PSF errors across the field at both equal updates and equal GPU-hours. A six-pair encoder is a later cost comparison if throughput becomes the limiting factor.

## Main ablation of encoder attention

At `dim=144`, compare two PSF-reconstruction transformers with the same real telemetry, six heads, 24 encoder blocks, three phase-decoder blocks and one PSF cross-attention layer. Use the same data split, field draws, initialization and effective batch. The encoder schedule is selected by `ExposureConfig(encoder_attention=...)`.

| Encoder mode | What one patch can read directly | Training-recipe schedule |
|---|---|---|
| `interleaved` (default) | Each frame block reads its frame. Each global block reads all patches, commands and registers from all frames of the same exposure. | 12 repetitions of one frame block followed by one global block |
| `omega` | Every frame block reads its frame. Nine cross-frame blocks read the entire exposure. In the other three, only the registers exchange information between frames. | 12 frame/cross-frame pairs, with register-only exchange in cross-frame stages 2, 6 and 10 (counting from 1) |

Both modes accept the same initial state dictionary. In both encoders, `encoder_pairs` counts complete pairs, so the encoder has exactly `2 * encoder_pairs` blocks. The two science heads have independent depths; the default `ExposureConfig()` sets `phase_depth=3` and `psf_depth=3` (keeping `LayerScale(1e-4)` across all fused SDPA `PSFQueryBlock`s). Frame blocks use the existing spatial positional encoding. Each cross-frame block applies rotary encoding of the frame index to the tokens it receives. Registers stay with their frames until the decoder boundary. In both alternating encoders, the command vectors passed to the PSF head can carry information from other frames. [VGGT frame/global aggregator](https://github.com/facebookresearch/vggt/blob/main/vggt/models/aggregator.py) · [D4RT query decoder](https://arxiv.org/abs/2512.08924)

Compare `omega` directly with `interleaved` from identical starting weights. Their frame blocks, per-frame registers (`--num-registers`, default `4` on a `2 x 2` virtual `10^3`-base 2D-RoPE grid for backward compatibility with legacy checkpoints, or `--num-registers 16` on a `4 x 4` virtual `10^3`-base 2D-RoPE grid matching VGGT-Ω's 16 scene tokens in `arXiv:2605.15195` §3.1.2), time encoding, and both decoders match. For a 100-frame exposure, all `100 * num_registers` registers (`400` at default `num_registers=4`; `1,600` at `num_registers=16`, yielding `[3, heads, 1600, 1600]` register attention maps across stages `2, 6, 10`) traverse each register-only block together. The patch and command vectors bypass it and can read the updated registers in the next frame block. The paper describes replacing approximately 25% of global blocks; at 12 pairs, three of the 12 cross-frame blocks use register-only attention. [VGGT-Ω, §3.1.2](https://arxiv.org/html/2605.15195) · [Official aggregator](https://github.com/facebookresearch/vggt-omega/blob/main/vggt_omega/models/aggregator.py)

On the real Subaru AO188+IRCS pupil (`D = 7.92223 m`, `D_sec = 2.59767 m`, `51.75 deg` asymmetric `0.224 m` spiders, generated analytically via `poppy` in `generate_subaru_pupil`), `A = 788` of `1,024` subapertures are illuminated at `256 x 256`, giving **81,600 global tokens** at `T = 100, num_registers = 16` (`80,400` at `num_registers = 4`, vs. the `104,000` all-ones square upper bound). `psfr profile` directly calls `generate_subaru_pupil(8 * cfg.patch_grid, dtype=torch.float32)` (reporting both `num_registers` and `illuminated_subapertures` — `788` at `patch_grid = 32` and `16` at `--cpu-smoke` `patch_grid = 4` — in its JSON output), while all dataset-backed `psfr` subcommands (`index`, `pretrain`, `lr-range`, `sobol-sweep`, `train`, `eval`, `probes`, `render-paper`) remain strictly `poppy`-free. Fused SDPA avoids materializing quadratic score arrays, and both alternating CUDA probes request fused SDPA and report an unsupported backend if the device or dtype is incompatible. On an allocated GPU, first measure a shorter exposure, then the full 100 frames on the target architecture:

```sh
srun python -m ultimate_project psfr profile --cluster-profile --encoder-attention interleaved \
  --dim 256 --decoder-dim 192 --heads 8 --psf-depth 3 --num-registers 16 --frame-chunk 100 --profile-frames 10
srun python -m ultimate_project psfr profile --cluster-profile --encoder-attention interleaved \
  --dim 256 --decoder-dim 192 --heads 8 --psf-depth 3 --num-registers 16 --frame-chunk 100 --profile-frames 100 --consistency
srun python -m ultimate_project psfr profile --cluster-profile --encoder-attention omega \
  --dim 256 --decoder-dim 192 --heads 8 --psf-depth 3 --num-registers 16 --frame-chunk 100 --profile-frames 100 --consistency
```

Use the same 100 frames for the science comparison. Report both error at equal updates and error at equal GPU-hours, plus peak memory and exposures per second. If full-global training exceeds the allocation, record that result for the main ablation. A short-window or sparse-global experiment addresses a different question.

## MultiMAE pretraining with wind-based spot masking

Create a CSV manifest with an `exposure_dir` column and an optional `max_wind_mps` column. Paths are relative to the manifest. Use one row per training exposure, all with a common registered `pupil.npy`. Keep held-out atmospheric realizations out of this file. Fill in the maximum atmospheric layer speed from each run's simulation configuration, or supply a common value with `--max-wind-mps`. Each exposure must contain detector electrons in `shwfs_frames.npy` and the applied modal coefficients in `dm_commands.npy`, in matching frame order. In closed loop, the newly emitted controller command may differ from the command that shaped that image. The driver also checks `time_ticks.npy` when present. Supply the physical projected subaperture pitch in metres.

```sh
# Stage-1 MultiMAE pretraining (interleaved vs. omega, dim=256, heads=8, num_registers=16)
# Auto-loads top-1 non-diverged (lr, beta1, weight_decay) from --sobol-summary unless overridden on CLI
srun torchrun --standalone --nproc_per_node=8 -m ultimate_project psfr pretrain train.csv \
  --val-manifest val.csv --val-windows-per-obs 2 --encoder-attention interleaved \
  --dim 256 --heads 8 --num-registers 16 --subaperture-pitch-m "$PITCH_M" --frame-chunk 100 \
  --sobol-summary sweeps/pretrain_interleaved/psfr_sobol_summary.csv \
  --val-every-steps 500 --save-every-steps 250 --max-steps 5000 \
  --checkpoint runs/pretrain_interleaved.pt --tb-logdir runs/tb/pretrain_interleaved

srun torchrun --standalone --nproc_per_node=8 -m ultimate_project psfr pretrain train.csv \
  --val-manifest val.csv --val-windows-per-obs 2 --encoder-attention omega \
  --dim 256 --heads 8 --num-registers 16 --subaperture-pitch-m "$PITCH_M" --frame-chunk 100 \
  --sobol-summary sweeps/pretrain_interleaved/psfr_sobol_summary.csv \
  --val-every-steps 500 --save-every-steps 250 --max-steps 5000 \
  --checkpoint runs/pretrain_omega.pt --tb-logdir runs/tb/pretrain_omega

# Standalone DDP-sharded float64 full-val evaluation (multimae + 100% DM-dropout, [702] per-mode nm OPD RMSE)
srun torchrun --standalone --nproc_per_node=8 -m ultimate_project psfr pretrain \
  --eval-only --checkpoint runs/pretrain_interleaved.best.pt --val-manifest val.csv \
  --frame-chunk 100 --eval-output-dir runs/eval_pretrain_interleaved_val \
  --tb-logdir runs/tb/pretrain_interleaved_eval
```

Both runs use the same per-exposure, per-epoch seeds for every mask. The MultiMAE objective asks the shared encoder to explain hidden measurements from whichever telemetry remains visible. Each source has its own input projection and temporary reconstruction head. Fine-tuning retains the input projections and encoder. [MultiMAE paper](https://arxiv.org/abs/2204.01678)

- **Mask allocation.** By default, 25% of the available measurement tokens are budgeted as visible. The sampler draws symmetric Dirichlet shares with concentration 1 and converts them to feasible counts of whole readings. An illuminated spot costs one token and an applied command costs 12 at the baseline configuration. Each detector frame keeps an equal number of spots, with at least one visible and one hidden. Rounding and whole-source dropout can leave part of the budget unused. The four registers per frame are additional.
- **Detector spots.** Hide the same illuminated positions for approximately twice the fastest layer’s subaperture crossing time, rounded to frames and clipped to the exposure. Zero wind uses a full-exposure tube. A position can stay hidden across adjacent tubes. Sample up to 256 hidden spots for reconstruction and compute MSE over their 49 asinh-transformed pixel values.
- **Applied commands.** Divide each mode by its registered `[702]` `float32` `command_scale` RMS over the training manifest (`1.0` for any identically zero mode) in both `CommandFrameEncoder.embed_visible` (input projection) and the MultiMAE DM target. Sample visible frame indices and project only those scaled command vectors. A command that is withheld has all 702 coefficients hidden together; a query at that frame predicts the RMS-normalized coefficients from the visible encoder memory, and one mean MSE is computed over the hidden commands and modes.
- **Objective.** Sum the source means with equal weight. Each non-image source additionally has a 0.15 probability of being hidden for the whole exposure in this one-exposure driver. The decoder can then learn to infer that source from the remaining telemetry. A measured source contributes a loss only when at least one reading is hidden. An instrument that did not record the exposure supplies neither input nor target. The driver reports the number of contributing exposures alongside each mean.
- **Attention ablation.** Pretrain each attention schedule separately with matched weights at initialization, data order, telemetry and masks. Compare held-out spot and command reconstruction separately on identical masks. Then fine-tune each pretrained encoder with the same phase and PSF supervision to measure transfer. A model can be good at predicting a slowly varying mirror command without improving field-dependent PSFs.

The driver defaults to an effective batch of 16 exposures per update (`--grad-accum ceil(16 / world_size)` across single-device or `torchrun` multi-GPU DDP, with exact `1 / k_window` normalization on partial epoch tails), hybrid Muon + 2-group AdamW at `--lr 2e-4` (`Muon` with `momentum=0.95`, `nesterov=True`, `weight_decay=0.05`, and `adjust_lr_fn="match_rms_adamw"` on hidden 2D linear weights inside `encoder.frame_blocks`, `encoder.exchange_blocks`, `trainer.cross`, and `trainer.source_heads[*].cross` `[R1, R2, R4]`; `AdamW` with `betas=(0.9, 0.95)` split into a `decay` group at `--weight-decay 0.05` on non-block `Linear`/`Conv2d` weights and a `no_decay` group at `0.0` on `RMSNorm`, `LayerScale`, `pos_gain`, biases, and learned register/slot/modality/query tokens `[R6–R11]`), independent per-pool gradient norm clipping at `--clip-grad 1.0`, validated CUDA and Apple MPS `bfloat16` autocast, and the default `--schedule wsd` (`--warmup-fraction 0.05`, `75%` constant plateau, `--cooldown-fraction 0.20` `1 - sqrt(t)` cooldown to `--min-lr-ratio 0.1` `[R12–R14]`; passing `--schedule cosine` emits a `UserWarning`). Pass `--sobol-summary <csv>` to resolve the top-1 non-diverged finite-`val_loss` trial `(lr, beta1, weight_decay)` directly from `psfr_sobol_summary.csv` unless explicitly overridden by `--lr`, `--beta1`, or `--weight-decay` on the CLI (failing fast with `ValueError` if every trial diverged). When `--val-manifest` is supplied, startup verifies strictly disjoint exposure paths and `meta.json["run_id"]` simulation IDs against `train.csv`, optionally subsamples validation to `K` evenly spaced windows per `run_id` via `--val-windows-per-obs K` (persisted in checkpoint `settings` for fast in-training validation while keeping `val.csv` canonical), evaluates deterministic held-out per-source masked MSE at epoch/horizon boundaries and every `--val-every-steps N` updates (default `0`; e.g., `--val-every-steps 500` on a `5,000`-step run to update `<stem>.best.pt`, fold `val_metrics` into `<stem>.history.jsonl`, and log `val/*` to TensorBoard without duplicating validation on epoch- or horizon-closing steps). Training exposures stream through a map-style PyTorch `DataLoader` controlled by `--num-workers` (default `2` on CUDA with `pin_memory=True`, `0` on CPU/MPS) with `(seed, epoch, sample_index)`-folded MultiMAE wind-tube and Dirichlet masks that are strictly invariant to worker count. Checkpoints save atomically every `--save-every-steps` updates (default `250`, or `0` for epoch/horizon boundaries only) as well as at epoch/horizon boundaries (`optimizers={"muon", "adamw"}`, `epoch`, `window_cursor`, `global_step`, `schedule`), on Slurm pre-timeout `SIGUSR1`/`SIGTERM` signals (`#SBATCH --signal=B:USR1@300`, synchronized across DDP ranks via `dist.all_reduce(..., MAX)` after completing the active update), and at `<stem>.stable.pt` right before WSD cooldown begins so longer budgets can resume cleanly along the stable plateau; optional `--max-steps N` overrides `total_updates = N` (`effective_epochs = ceil(N / updates_per_epoch)`). On `--resume`, completed microstep windows in the active epoch (`rank_indices[:window_cursor]`) and cached `command_scale` / `TelemetryAdapter.target_scale` buffers are reused directly without rescanning `.tar` shards; resuming across different GPU counts (`world_size`) is supported mid-epoch whenever `effective_batch = world_size * grad_accum` and `updates_per_epoch` are unchanged (`1x16 <-> 2x8 <-> 4x4 <-> 8x2`), rescaling per-rank `window_cursor` via `(raw_cursor // saved_grad_accum) * grad_accum` cleanly. Moreover, `--resume` is **idempotent at horizon completion**—when a resumed checkpoint matches the requested config/schedule and already satisfies `global_step == total_updates`, the runner logs a completion notice and exits `0` without mutating `<stem>.pt`, `<stem>.best.pt`, `<stem>.stable.pt`, `<stem>.history.jsonl`, `<stem>.probes/`, or `--tb-logdir`, so Slurm `--dependency=afterany` continuation slots exit `0` cleanly when an earlier slot finishes. Legacy 1-group `AdamW` checkpoints fail fast on `--resume`, while legacy checkpoints omitting `num_registers` default cleanly to `4`. Pass `--frame-chunk` (default `4`; `100` is the Stage-1 target on A100-40GB once confirmed by [Size the job on the cluster](#size-the-job-on-the-cluster), since only ~25% of spots are visible and no phase decoder executes) to batch per-frame local encoder blocks; `encoder_training_settings` ignores `frame_chunk` (and `--resume` inherits the checkpoint's saved `frame_chunk` whenever `--frame-chunk` is omitted), so both `psfr pretrain --resume` and downstream `psfr train --pretrained-encoder` can adjust `--frame-chunk` freely.

### Standalone MultiMAE pretraining evaluation (`psfr pretrain --eval-only`)

Before starting Stage-2 supervised fine-tuning, compare pretrained encoders (`pretrain_interleaved.best.pt` vs. `pretrain_omega.best.pt`) directly over the full held-out `val.csv` via `psfr pretrain --eval-only` (mutually exclusive with `--resume` and `--sobol-summary`; requires `--checkpoint` and `--val-manifest` without requiring a training manifest or `--subaperture-pitch-m`, and evaluates all validation windows without inheriting checkpoint `val_windows_per_obs` unless explicitly passed on the CLI). Under single-process or `torchrun` DDP `torch.inference_mode()` with `float64` sufficient-statistic reductions, `--eval-only` evaluates both deterministic **MultiMAE (`multimae`)** and **`100%` DM-dropout (`full_dm_dropout`, `0` visible DM frames on matched wind-tube SHWFS spots)** regimes and atomically writes `<eval_output_dir>/summary.json` and `<eval_output_dir>/metrics.npz` containing `[702]` per-mode `nm` RMS wavefront OPD RMSE (`dm_mode_rmse_nm`), `[702]` `dm_mode_norm_rmse`, `[702]` `command_scale_nm`, scalar `dm_opd_rmse_nm`, RSS `dm_total_wavefront_rmse_nm = sqrt(sum_m dm_mode_rmse_nm[m]^2)`, `dm_norm_mse`, `spots_asinh_mse`, physical `sinh`-inverted `spots_electrons_rmse` (`700 nm` `electrons`), low/mid/high `modal_bands`, `by_campaign` breakdowns (`reference_profile`, `intermediate_profile`, including per-campaign `[702]` modal RMSE), and a rank-0 headless `Agg` TensorBoard modal OPD spectrum figure (`eval/dm_mode_rmse_nm`) when `--tb-logdir` is supplied. For supervised fine-tuning, pass `--pretrained-encoder runs/pretrain_interleaved.best.pt` to `psfr train` (with optional `--encoder-lr-scale` and `--freeze-encoder-epochs`), which validates the shared encoder configuration and `pupil.npy`, loads `saved["encoder"]` into `model.encoder`, and preserves the pretrained `encoder.spatial.command_scale` and `TelemetryAdapter.target_scale` buffers bitwise.

### Adding a telemetry source

The default recipe needs only detector frames and applied commands as telemetry. For an additional vector measurement, store `NAME.npz` in each exposure directory where it was measured. Include `values` shaped `[readings, features]` and `frame_positions` shaped `[readings]`, using the detector frame as the unit and the first frame as position zero. Fractional positions are supported. An exposure-level measurement has a single row at its assigned measurement time. The driver accepts repeated `--telemetry-source NAME` options, infers each source’s feature count and fits its per-feature RMS exclusively on the training manifest.

In Python, pass `telemetry_adapters={name: TelemetryAdapter(features, cfg.dim, target_scale=scale)}` to `PSFReconstructionTransformer`. The default adapter scales the input and applies a learned linear projection. Subclass it and override `forward(values)` to supply an instrument-specific embedding. Return one vector of length `cfg.dim` per reading. Pass the batched `telemetry={name: (values, frame_positions)}` to either the science model or the pretrainer. Both use the same adapter weights. Sparse readings enter full global attention at their native cadence. In the omega schedule they bypass the register-only exchange. The pretrainer generates the corresponding time-query reconstruction head from the feature count.

## Order of ablations

For a PSF decoder depth comparison, run `psf_depth=1` and `psf_depth=2` with the same encoder initialization, phase decoder depth, field queries, and training budget. The second block refines each query by attending to the same exposure again. Compare held-out PSF shape and crop-flux errors using the same fields and wavelengths. The profiler accepts `--psf-depth` to measure the cost of the extra pass.


**First runs.** Use the real-command interleaved run as the common baseline for both the encoder comparison above and the telemetry comparison below. At `dim=144`, train the current SHWFS + applied-command model and a paired control that receives the same frames and all-zero command coefficients in training and validation. Keep all command slots, learned identities and attention paths in both runs. The difference measures the value of the measured command values given the SHWFS history, while keeping the computational role of the slots available to both models. An inference-only removal answers a different question about sensitivity to a missing input.

| Order | Comparison | Decision |
|---|---|---|
| 1. Telemetry at 144 | Real versus zeroed applied commands. For another measured telemetry stream, introduce it separately with its physical timestamp and alignment. | Decide which measurements improve phase RMS, J/K PSF wing `dex` / zone Hellinger / radial MTF, or both on independent simulations. |
| 2. Fusion at 144 | For the same real commands and the same joint spatial encoder, compare PSF decoding with and without direct access to the 12 retained command vectors per frame. The subaperture vectors carry fused information in both runs. | Decide whether the direct path earns its cost. If both designs fail to exploit a physically promising input, try another encoding before dropping that measurement. |
| 3. Early dimension check | Repeat the most consequential pair at encoder `dim=192`, with both decoders at 144 and all depths fixed. Start with the real/zero command pair if the scientific question is the value of DM telemetry. | Compare the change in error due to commands at 144 with the same change at 192. A reversal or meaningful change in magnitude warrants taking both variants forward. |
| 4. Loss and activation | On the retained dense architecture, compare one loss choice at a time. For example, compare Hellinger and pixel MSE on the unit-flux PSF shape, keeping separate phase and crop-flux supervision. Give both objectives comparable loss-weight tuning. Then try GELU versus SiLU in otherwise identical feed-forward layers. | Select using the same physical validation metrics across objectives. Recheck a consequential or close result at the other dimension. |
| 5. Sparse experts | Once the dense baseline is competitive, replace a specified encoder feed-forward block with a top-1 mixture of experts. Keep the telemetry, losses and decoder fixed. | Compare against a dense model at similar active compute per token. Also report total parameters, actual GPU-hours, peak memory, routing balance and any dropped tokens. [Switch Transformer](https://www.jmlr.org/papers/v23/21-0998.html) |

The real/zero pair at 144 and the same pair at 192 form a four-configuration experiment. Completing it costs two additional configurations once the first pair is trained. The middle row of the dimension table above describes the required model interface. If GPU time is tight, spend it first on repeating the key comparison with paired seeds at 144. Defer the dimension interaction and qualify the conclusion as applying to 144. [Two-factor experimental designs](https://www.itl.nist.gov/div898/handbook/pri/section3/pri333.htm)

Use matched data order, field queries, training budgets and seed sets across paired runs. Compare each pair on the same held-out atmospheric realizations. Report differences per realization and training-seed variation separately. Use short runs to screen major failures, then confirm the leading pair at the intended training budget with multiple seeds (three is a practical starting point). If the nominal improvement is smaller than run-to-run variation, budget another repeat before promoting it. Reserve the test split for the final selection.

A 144/192 pair estimates a local capacity effect. If a scaling law becomes a research goal, freeze the telemetry, fusion, objective and dense architecture family, measure several well-separated sizes across explicit data or compute budgets, and check whether a fitted trend predicts a held-out size. Keep dense and sparse model families identifiable in that analysis.

## Define one training example

- Use all 100 consecutive 224 × 224 SHWFS frames and the 100 corresponding **applied** 702-mode commands for the same 0.2 s exposure. The notebook already applies `asinh` to detector electrons. Keep the input cadence, modal ordering, units and sign used to export the training set.
- Supply the registered 256 × 256 pupil once. Its 8 × 8 patches and the detector's 7 × 7 patches have the same 32 × 32 centers. Use a batch with a common calibrated pupil for the current model, which stores the calibration as a model buffer.
- Split by independent atmospheric realization before selecting windows or field queries. Keep every window, field and band from one realization in the same split. If realizations have unique run IDs, an 80/10/10 split by run is a reasonable start. Group runs sharing a phase screen or random seed. Keep comparable seeing and guide-star conditions represented across splits, and report deliberately held-out conditions separately. Exclude the 5,000-frame long-PSF products from the 100-frame training population.
- Per training exposure, select the on-axis field using `field_ids == -1` and draw 15 distinct off-axis fields. Query both bands at each location, giving 32 queries. Sample across the entire field, including the corners, and redraw locations on later visits. Uniform sampling over off-axis grid points plus the dedicated on-axis pair deliberately gives the center 1/16 of the PSF objective. Use `field_xy_arcsec` and `bands_nm` to align every query with its target. Memory-map the PSF cubes and read the selected rows before transferring them to the GPU.
- Convert summed PSF stamps to mean full-image flux per step using the actual exposure frame count. Preserve the flux lost outside the 128 × 128 crop. Check the export convention before dividing. Supervise phase in J-band radians on illuminated pixels using verified piston-free labels. The simulation notes contain two piston conventions, so record the one used by the selected dataset. [Simulation fields and units](specula-simulation.md)

## What to optimize

Start with the sum of three terms, each initially weighted by one. Compute reductions in FP32. The reference implementation is `supervised_losses` in [`ultimate_project.training.psfr_losses`](../src/ultimate_project/training/psfr_losses.py) (reused directly by [`run_psfr_profile`](../src/ultimate_project/training/psfr_runners.py)), which automatically demeans target piston over `pupil > 0` per frame while preserving predicted piston penalties and rejects un-divided (`sum > 1 + 1e-4`) PSF stamps.

1. **Phase.** Average squared phase error over illuminated pixels and all frames. Divide by a fixed training-set mean-square phase in rad², estimated over the same support. This keeps the loss dimensionless and preserves the penalty on a predicted constant offset. Report the unscaled phase error in radians as well.
2. **PSF shape.** For each predicted and target stamp, divide the pixels by that stamp's own total flux to get distributions \(p\) and \(q\). Compute \(\tfrac12\sum_i(\sqrt{p_i+\epsilon}-\sqrt{q_i+\epsilon})^2\) with \(\epsilon=10^{-12}\), then average over queries with positive target flux. This includes a halo mismatch even when the core accounts for most of the squared intensity. The normalization is local to this loss.
3. **Crop flux.** Average the squared difference between the predicted and target stamp sums in the original full-image flux units. This supervises the decoder's separate flux prediction. A zero-flux target still contributes to this term.

Train both decoders with these direct targets from the first update. Check the three loss terms and occasionally measure their gradient norms at a shared spatial block. If one task overwhelms the other and the weaker task's validation metric stalls, change its coefficient in a recorded follow-up run.

**Optional on-axis experiment.** First propagate the ground-truth phase for held-out exposures via standalone `python -m ultimate_project psfr eval val.csv --check-gt-propagation --output-dir runs/gt_prop_audit` (no `--checkpoint` required). Match the full-resolution pupil, J/K wavelength, FFT sampling, crop, normalization and 100-frame intensity average to each saved on-axis stamp. An intensity calculation cannot establish piston. A discrepancy in sampling or flux convention will feed a systematic error into training.

Once that check passes and the supervised phase estimates are useful, branch two runs from the same pre-cooldown `<stem>.stable.pt` supervised checkpoint via `--branch-from`. Continue the supervised baseline (`--consistency-weight 0.0`) into one new `--checkpoint` path, and run `--consistency-weight 0.1` into a second `--checkpoint` path (`0.1 * model.on_axis_consistency(output, queries, detach_propagated=True)`). Detaching the propagated PSF lets the optical prediction supervise `FieldPSFDecoder` without corrupting `OnAxisPhaseDecoder` through unmodeled high-frequency fitting error. Pass `detach_propagated=False` in Python only when explicitly verifying end-to-end gradients through the Fraunhofer FFT.

### Running supervised `psfr train` and checkpoint branching

`ultimate-project psfr train` (or `python -m ultimate_project psfr train`) reads a CSV manifest of supervised 100-frame SPECULA exposures (`exposure_dir` column; `max_wind_mps` is not required, and `meta.json["sample_kind"] == "long_psf"` is rejected), verifies strictly disjoint `exposure_dir` paths and `meta.json["run_id"]` simulation IDs against `--val-manifest` (supporting `--val-windows-per-obs K` deterministic per-`run_id` validation subsampling and `--num-workers` `DataLoader` prefetching with worker-count-invariant `(seed, epoch, sample_index)` query draws), fits piston-removed illuminated `phase_rms` (`1250 nm` `rad`) and—on fresh runs without `--pretrained-encoder`—per-mode `[702]` DM `command_scale` (`nm` OPD) in `float64` over the training split (via `obs_stats_and_offsets.npz` when indexed), memory-maps `psf_j.npy`/`psf_k.npy` to draw `1` on-axis (`field_ids == -1`) + `15` distinct off-axis fields (`32` J/K queries) per training visit, and selects `<stem>.best.pt` strictly by the canonical unweighted reference validation sum $V_{\text{ref}} = L_{\text{phase}} + L_{\text{hellinger}} + L_{\text{flux}}$ over a deterministic radially stratified validation panel (`--val-queries 64` fields = `128` queries by default, or `--val-queries all` for all `1,025` fields = `2,050` queries decoded in `--query-chunk 256` chunks):

```sh
# 1. Baseline vs. zeroed-command control (--command-mode {real,zero}) and PSF command-key fusion (--no-psf-commands)
srun python -m ultimate_project psfr train train.csv --val-manifest val.csv \
  --command-mode real --epochs 10 --checkpoint runs/base_real.pt
srun python -m ultimate_project psfr train train.csv --val-manifest val.csv \
  --command-mode zero --epochs 10 --checkpoint runs/base_zero.pt
srun python -m ultimate_project psfr train train.csv --val-manifest val.csv \
  --no-psf-commands --epochs 10 --checkpoint runs/no_psf_cmds.pt

# 2. Asymmetric encoder/decoder capacity check (encoder dim=192, decoder_dim=144) and pretrained encoder transfer
srun python -m ultimate_project psfr train train.csv --val-manifest val.csv \
  --dim 192 --decoder-dim 144 --epochs 10 --checkpoint runs/enc192_dec144.pt
srun python -m ultimate_project psfr train train.csv --val-manifest val.csv \
  --pretrained-encoder interleaved.best.pt --encoder-lr-scale 0.25 --freeze-encoder-epochs 1 \
  --epochs 10 --checkpoint runs/transfer_interleaved.pt

# 3. Shape-loss / term-weight ablation (canonical unweighted V_ref still selects .best.pt; supports hellinger, mse, sg_chi2, poisson_kl)
srun python -m ultimate_project psfr train train.csv --val-manifest val.csv \
  --psf-shape-loss mse --phase-weight 1.0 --shape-weight 1.0 --flux-weight 1.0 \
  --epochs 10 --checkpoint runs/shape_mse.pt

# 4. Pre-cooldown .stable.pt branching (optical consistency or extended horizon, adjusting --frame-chunk freely) vs. strict preemption --resume
srun python -m ultimate_project psfr train train.csv --val-manifest val.csv \
  --branch-from runs/base_real.stable.pt --consistency-weight 0.1 --frame-chunk 20 \
  --epochs 10 --checkpoint runs/base_real_cons01.pt
srun python -m ultimate_project psfr train train.csv --val-manifest val.csv \
  --command-mode real --epochs 10 --checkpoint runs/base_real.pt --resume

# 5. Physics-informed Bayesian OTF + IEEE FP32 Separable Matrix DTFT ablation (--psf-head veran_otf; default: pixel_softmax)
srun python -m ultimate_project psfr train train.csv --val-manifest val.csv \
  --psf-head veran_otf --shape-loss sg_chi2 \
  --veran-phase-anchor-weight 0.05 --veran-fov-smooth-weight 0.01 \
  --pretrained-encoder interleaved.best.pt --encoder-lr-scale 0.3 \
  --epochs 10 --checkpoint runs/base_real_veran_otf.pt
```

### Surgical `pixel_softmax` crop-flux recalibration (`psfr calibrate-flux`)

For existing `pixel_softmax` checkpoints trained under legacy `1 / 100` double-divided targets, `L_phase` and unit-normalized `L_shape` are scale-invariant so `99.999%` of weights remain intact and only the scalar `psf_decoder.flux.{weight, bias}` readout requires recalibration to `1x` physical Parseval crop flux (`0 < F_hat <= 1.0`). `ultimate-project psfr calibrate-flux` samples strictly `1` window per unique `run_id` (up to `--max-exposures 256`), extracts `q_norm = psf_decoder.norm(q)` over `--num-fields 64` stratified catalog J/K fields plus `--chromatic-anchors 8` on-axis `1170..2310 nm` Fraunhofer anchor queries, solves `psf_decoder.flux` deterministically via `float64` Fisher-weighted logit ridge Cholesky warm-start plus `float32` `L-BFGS` (`strong_wolfe`, `--ridge 1e-3`), verifies bitwise `torch.equal` on every non-flux parameter, backs up pristine originals to `*.pre_fluxcal.pt` before atomic replacement (sharing `q_norm` across `--include-companions` strictly when non-flux weights match bitwise and re-extracting for `<stem>.stable.pt`), and pops the two `psf_decoder.flux` keys from `optimizers["adamw"]["state"]` so downstream `--branch-from <stem>.stable.pt` starts cleanly with step-`1` AdamW bias correction on `flux`:

```sh
# Recalibrate pixel_softmax flux head in place across .best.pt, .pt, and .stable.pt (atomic *.pre_fluxcal.pt backups)
ultimate-project psfr calibrate-flux train.csv \
  --checkpoint runs/base_real.best.pt --include-companions \
  --max-exposures 256 --num-fields 64 --chromatic-anchors 8 --ridge 1e-3
```

All supervised training, profiling, and sweep subcommands (`psfr {profile, lr-range, sobol-sweep, train}`) accept `--psf-head {pixel_softmax,veran_otf}` (default `pixel_softmax`) and `--shape-loss` / `--psf-shape-loss {hellinger,mse,sg_chi2,poisson_kl}` (default `hellinger`; unbiased Bregman stacking losses `sg_chi2` and `poisson_kl` recover $\mathbb{E}[I_w]$ cleanly across 6 decades while preserving canonical unweighted $V_{\text{ref}}$ validation checkpoint selection). Keeping baseline Stage-2 checkpoints and `dev.py` parity untouched, `--psf-head veran_otf` enables the 100% CNN-free short-exposure (`T = 100`) multi-token pupil-grid Bayesian OTF (`G_q x G_q` `1.25 D` spatial pupil tokens + `1` field-summary token across `psf_depth=3` fused SDPA blocks; `27`-mode QR-orthonormal Zernike + `1.25 D`-padded closed-loop Fourier `R_coh` with `otf_frame_chunk=4` checkpointed pupil-lag synthesis and pure-CPU `O(P)` De-Tilted Adaptive Chebyshev streaming; dual-`RMSNorm` summary readout into `3`-parameter Cholesky tip-tilt jitter + `26` variance-normalized compact log-Hann ring logits with an isotropic outer Nyquist ring `R_uncert`) + IEEE `FP32` forward/backward Separable Matrix DTFT decoder (`VeranFieldPSFDecoder`, with shift-centered primary-Brillouin Nyquist masking, Maunakea Ciddor DAR, and 1D IRCS `SpectralFilter` curves supporting `rel_trim_tol`, `reference_spectrum`, and `pixel_integration` auto-defaulting to `pixel_scale_mas is not None`). On `psfr train`, optional zero-extra-pass Stage-2 parity regularizers (`--veran-phase-anchor-weight` and `--veran-fov-smooth-weight`, default `0.0`) reuse the active `veran_otf` training forward pass to break centrosymmetric even-mode phase parity degeneracy (`+phi_even` vs. `-phi_even`) without extra `decode_field_latents` passes. Legacy supervised checkpoints omitting `"psf_head"` / `"zernike_max_order"` / `"otf_frame_chunk"` in `settings["config"]` restore cleanly (`"pixel_softmax"`, `zernike_max_order=6`, `otf_frame_chunk=4`), while `--resume` and `--branch-from` automatically inherit saved `psf_head` and Veran config fields when `--psf-head` is omitted on the CLI (still rejecting an explicit conflicting `--psf-head`).

Supply `--frame-chunk` selected by `psfr profile --cluster-profile` on your target GPU (see [Size the job on the cluster](#size-the-job-on-the-cluster)) to batch local encoder blocks, `OnAxisPhaseDecoder`, and `512 x 512` Fraunhofer propagation without altering global attention or checkpoint compatibility across `--pretrained-encoder` and `--branch-from`. `psfr train` mirrors `psfr pretrain`'s operational flags: pass `--sobol-summary <csv>` to load the top-1 non-diverged finite-`val_loss` `(lr, beta1, weight_decay)` directly from `psfr_sobol_summary.csv` unless explicitly overridden on the CLI (`CLI explicit > --sobol-summary > fallback (2e-4, 0.9, 0.05)`), `--val-every-steps N` (default `0`; e.g., `--val-every-steps 500` on a `10,000`-step horizon) to run periodic mid-epoch validation under CUDA/MPS `bfloat16` SDPA autocast with `float32` `V_ref` reductions without duplicating epoch- or horizon-closing validation (updating `<stem>.best.pt`, `<stem>.history.jsonl`, and TensorBoard `val/*`), and `--encoder-lr-scale 0.3` (`--freeze-encoder-epochs 0`) for Stage-2 transfer from a pretrained Stage-1 encoder so encoder `Muon` and `AdamW` parameter groups step at `0.3 * lr` while newly initialized phase and PSF decoders step at `1.0 * lr`. During `--freeze-encoder-epochs`, `model.encoder` parameters retain `requires_grad=True` so multi-GPU `torchrun` DDP reducer buckets stay valid across the unfreeze boundary, while encoder `.grad` tensors are cleared to `None` before gradient clipping and optimizer stepping so PyTorch `Muon` and `AdamW` skip encoder updates completely—leaving pretrained encoder weights and optimizer momentum states with zero drift and zero weight decay across any `--encoder-lr-scale`. `--resume` enforces identical model/loss `settings` and `schedule` (`--lr`, `--beta1`, `--muon-momentum`, `--schedule`, `effective_batch = world_size * grad_accum`, `updates_per_epoch`, and `--epochs`/`--max-steps`/`total_updates`) for strict in-place preemption recovery from both periodic mid-epoch (`--save-every-steps`, default `250`) and `SIGUSR1`/`SIGTERM` pre-timeout saves—supporting cross-GPU mid-epoch `--resume` whenever `effective_batch = world_size * grad_accum` and `updates_per_epoch` match (`4x4 <-> 8x2`, rescaling per-rank `window_cursor` via `(raw_cursor // saved_grad_accum) * grad_accum`), resuming at exact `(epoch, window_cursor, global_step)` while reusing checkpoint `phase_rms` without rescanning `residual_phase.npy` or `.tar` shards, automatically inheriting `pretrained_encoder`, `branched_from`, `val_windows_per_obs`, and the saved `frame_chunk` when omitted on the CLI, allowing `--frame-chunk` and `--val-every-steps` to change freely, and exiting `0` idempotently without mutating `.pt`, `.best.pt`, `.stable.pt`, `.history.jsonl`, `.probes/`, or `--tb-logdir` when `global_step == total_updates` is already complete. By contrast, `--branch-from` (mutually exclusive with `--resume` and `--pretrained-encoder`) restores model weights, `Muon` + `AdamW` states, `epoch`, `window_cursor`, `global_step`, and `phase_rms` into a distinct `--checkpoint` while allowing `--consistency-weight`, loss weights (`--phase-weight`, `--shape-weight`, `--flux-weight`), `--psf-shape-loss`, `--val-queries`, `--val-windows-per-obs`, `--val-every-steps`, `--frame-chunk`, and `--epochs` / `--max-steps` (recomputing WSD `cooldown_start`) to change.

## Optimizer and experiment budget

| Setting | Starting value |
|---|---|
| Optimizer | `Muon` (`match_rms_adamw`, `--muon-momentum 0.95`, `nesterov=True`) on hidden 2D linear weights inside all exposure-encoder blocks, `phase_decoder.blocks`, and `psf_decoder.blocks` `[R1, R2, R4]`. Two-group `AdamW` (`betas=(beta1, 0.95)` via `--beta1 0.9`) on remaining parameters: `weight_decay=0.05` on non-block `Linear`/`Conv2d` boundary & readout weights (`patch_embed`, `command_proj`, `FourierPosEmbed.proj`, `psf_decoder.image`, `phase_head`, `flux.weight`), and `weight_decay=0.0` on `RMSNorm` (including per-head `QK-RMSNorm`), `LayerScale(1e-4)`, `pos_gain=1.0`, biases, and 3D/4D register/slot/modality/query tokens `[R5–R11]`. Shared starting `--lr 2e-4` and `--weight-decay 0.05` (calibrated via `psfr lr-range` and `psfr sobol-sweep`). |
| Precision | FP32 parameters and optimizer state, BF16 autocast on supported CUDA and validated Apple MPS GPUs; FP32 loss reductions and complex64 optical propagation |
| Effective batch | 16 independent exposures per optimizer update (`--grad-accum ceil(16 / world_size)`), starting at one complete exposure per GPU per microstep `[R3]` |
| Schedule & clipping | Default `--schedule wsd`: linear warmup over the first 5% of updates, constant `lr` over the middle 75%, and `1 - sqrt(t)` cooldown over the final 20% to `0.1 * lr` (`2e-5`), auto-saving `<stem>.stable.pt` prior to cooldown `[R12–R14]`. (`--schedule cosine` is supported for ablations and emits a `UserWarning`.) Clip `Muon` and `AdamW` Euclidean gradient norms **independently** at `1.0` (`error_if_nonfinite=True`) after accumulation so boundary readout spikes never attenuate encoder momentum updates. |
| Pilot | Start with real versus zeroed applied commands at 144. Reuse those runs (or branch from `<stem>.stable.pt`) for later comparisons. Match seeds, data order, query draws, supervision, effective batch and updates. Budget up to 10 passes or 2,500 updates, whichever comes first. |
| Longer run | Budget up to 60 passes for the selected model. Validate at least once per pass (`meta.json["run_id"]` strictly disjoint across splits) and retain `<stem>.best.pt` on held-out metrics. Vary the pair count or `dim` one at a time. |

The paper reports divergence in its AdamW-only ViT trials and used Muon on the hidden layers with AdamW for the remaining parameters. Its optimizer search and runs of up to 60,000 updates were for independent frame/phase pairs. For the new joint loss, check the learning rate on a short cluster pilot before screening telemetry. Use the same selected rate for the paired telemetry runs. The probe uses the proposed parameter groups and requires a PyTorch build with `torch.optim.Muon` and `match_rms_adamw`. [Conference paper, §3](https://arxiv.org/abs/2611.29991)

One exposure contributes 100 phase maps and 32 PSF labels, but it is **one** atmospheric exposure for batch-size and split accounting. With one exposure per GPU, accumulate 16, 8, 4 or 2 microsteps on 1, 2, 4 or 8 GPUs respectively (`--grad-accum`). Divide each microstep loss by the **exact** window size `k_window` (handling partial final epoch tails without under-scaling), suppress DDP gradient synchronization via `no_sync()` on intermediate microsteps, clip `Muon` and `AdamW` parameter pools independently at `1.0`, step both optimizers, and advance the WSD schedule once. With WSD (`--schedule wsd`), a single stable-plateau trajectory can spawn a 2,500-update pilot cooldown while its pre-cooldown `<stem>.stable.pt` snapshot continues seamlessly to a longer horizon `[R12, R13]`.

## Size the job on the cluster

Let `A` be the number of illuminated pupil subapertures (`A = 788` on the `256 x 256` analytic `poppy` Subaru AO188+IRCS pupil). Each supervised frame has `A + 12 + num_registers` encoder tokens (`804` at `num_registers = 4`; `816` at `num_registers = 16`). A global block reads `100 × (A + 12 + num_registers)` tokens (`81,600` at `num_registers = 16`). The phase and PSF decoders read `A` and `100 × (A + 12)` keys per query respectively. In pretraining, count the visible spot embeddings, all projections of the visible commands, any visible auxiliary readings, and `num_registers` registers per frame. Measure pretraining and full-exposure fine-tuning separately. Profile the full 12-pair encoder and three-block phase decoder before choosing a partition. The paper used an 80 GB A100 for single-frame training. That measurement does not establish the memory required by a 100-frame exposure. [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

From the project checkout **on the cluster login node**, with the project Python environment active, submit the capacity probe below via `ultimate-project psfr profile` (or `python -m ultimate_project psfr profile`). It constructs the exact analytic Subaru AO188+IRCS pupil via `poppy` (`generate_subaru_pupil(8 * cfg.patch_grid, dtype=torch.float32)`, giving `788` illuminated subapertures at `256 x 256` and `16` at `--cpu-smoke` `32 x 32`), instantiates `PSFReconstructionTransformer` directly from `ultimate_project.models` outside the notebook editor, reports `num_registers` and `illuminated_subapertures` in JSON, and performs two warmup updates and eight measured updates with 100 frames and 32 queries on a single GPU. The inputs are synthetic and already resident on the device. The reported median therefore excludes data loading. The probe measures the default objective; add `--consistency` to include `model.on_axis_consistency(...)`, `--decoder-dim` to profile asymmetric encoder-to-decoder cross-attention widths (e.g. `--dim 256 --decoder-dim 192 --heads 8 --psf-depth 3 --num-registers 16`), and `--no-psf-commands` to profile PSF decoding without direct DM command keys. Use `--cluster-profile` for CUDA. The `--cpu-smoke` mode uses two 28 × 28 detector frames (`32 x 32` `poppy` Subaru pupil).

For an Apple GPU, use `--mps-bf16`. This keeps the native 224 × 224 detector and 256 × 256 phase grids and defaults to two frames to limit local memory use. Set `--profile-frames` explicitly for a longer exposure. A small local profile can be run with

```sh
python -m ultimate_project psfr profile --mps-bf16 --profile-frames 2 \
  --dim 16 --heads 2 --encoder-pairs 1 --phase-depth 1 --steps 1
```

The MPS profiler checks that an autocast matrix multiplication produces bfloat16 before allocating the model. It keeps model parameters in float32 and synchronizes Metal work at both ends of every timed update. The JSON fields `end_tensor_allocated_gib` and `end_driver_allocated_gib` are snapshots at the end of the run. CUDA reports peak memory over the run. [PyTorch MPS memory and synchronization](https://docs.pytorch.org/docs/2.14/mps.html)

```sh
sbatch --partition=any-1gpu --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=4 --time=00:30:00 --chdir="$PWD" \
  --output=specula-profile-%j.log \
  --wrap='srun python -m ultimate_project psfr profile --cluster-profile --dim 192 --decoder-dim 144 --heads 6 --encoder-pairs 12 --phase-depth 3 --psf-depth 1'
```

Record the allocated GPU, precision, measured step time, peak allocated and reserved memory. Confirm the result with real batches, gradient accumulation, validation and the actual DDP configuration. Allow roughly 15–20% memory headroom. If one exposure fails on 40 GB, inspect SDPA kernel selection, then test a smaller `frame_chunk` and activation checkpointing of the Dense ViT blocks. Chunking limits per-call workspace, but autograd retains saved activations across chunks until backward. Activation checkpointing would require a training-path implementation. Moving one exposure to an 80 GB GPU is another option. Adding DDP replicas increases throughput once an exposure fits on each device. [PyTorch DDP](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)

### Sweeping and optimizing `--frame-chunk` on cluster GPUs

`ExposureConfig.frame_chunk` (`--frame-chunk >= 1`, default `4`) controls how many frames of a `100`-frame exposure are batched together per local kernel call:

- **What `--frame-chunk` batches:** `apply_frame_block` across all `12` frame-local encoder blocks (`encoder.frame_blocks` in `psfr pretrain`, `psfr train`, `psfr profile`, and `psfr eval`), `OnAxisPhaseDecoder` across all `3` 2D-RoPE cross-attention blocks (`1,024` pupil-tile queries per frame in `psfr train`, `psfr profile`, and `psfr eval`), and `integrated_on_axis_psf` `512 x 512` `complex64`/`complex128` 2D FFT propagation (`--consistency` in `psfr profile`, `--consistency-weight > 0` in `psfr train`, and `--check-gt-propagation` in `psfr eval`).
- **What stays constant:** Cross-frame global self-attention (`100 * (A + 16) + N_ctx` tokens in `exchange_global`, or `400` register tokens in `exchange_registers` stages `2, 6, 10`) and `FieldPSFDecoder` cross-attention always process the full exposure at once, and during training PyTorch autograd retains the saved forward activations of every chunk across all blocks until `.backward()` completes.
- **Why sweeping exact divisors of `100` (`4, 10, 20, 25, 50, 100`) improves throughput:** At default `frame_chunk=4`, each of the `12` local encoder blocks (and `3` phase-decoder blocks) launches `100 / 4 = 25` small sequential chunks (`300` local-block chunks per exposure), under-utilizing A100/H100 SMs. Testing exact divisors `4, 10, 20, 25, 50, 100` avoids uneven tail launches and fuses local GEMMs, 2D-RoPE SDPA, and `512 x 512` cuFFTs into larger batches while increasing only **peak transient per-chunk workspace** rather than total saved activation count.
- **Why `psfr pretrain` is expected to admit a larger `--frame-chunk` than `psfr train`:** With default `--mask-fraction 0.75`, `psfr pretrain` passes only ~25% of illuminated SHWFS spots per frame through `apply_frame_block` and runs neither `OnAxisPhaseDecoder` (`1,024` queries × `3` blocks × `100` frames) nor `512 x 512` Fraunhofer propagation. Because local token sequences are shorter and decoder activations are absent, `psfr pretrain` is expected to admit larger chunk candidates (such as `--frame-chunk 50` or `100`) than full-exposure `psfr train` (where candidates such as `20`, `25`, or `50` are natural starting points on 40 GB vs. 80 GB GPUs, especially at `--dim 192 --decoder-dim 144` or with `--consistency-weight > 0`)—confirm the actual speed and VRAM optimum on the allocated GPU with sweep steps 1–3 below.
- **Cross-stage and `--resume` compatibility:** Both `psfr pretrain --resume` and `psfr train --resume` (as well as `psfr train --pretrained-encoder` and `psfr train --branch-from`) ignore `frame_chunk` in configuration-mismatch checks and inherit the checkpoint's saved `frame_chunk` whenever `--frame-chunk` is omitted on the CLI, while `psfr eval --frame-chunk` overrides the saved `frame_chunk` under `torch.inference_mode()`. You can therefore change `--frame-chunk` freely across pretraining, fine-tuning, consistency branching, preemption recovery, and evaluation without checkpoint conflicts.

Before launching multi-day runs on `any-1gpu`, `ga40`, `ga80`, or `dgx-full`, sweep divisors of `100` on a single allocated GPU for your exact target width and loss terms, then pick the fastest `--frame-chunk` (`median_seconds` in JSON output) that keeps **15–20% VRAM headroom** (`peak_reserved_gib <= 0.80 * device_gib` to `0.85 * device_gib`) for data-loader staging, DDP reducer buckets, and validation:

```sh
# 1. Sweep supervised psfr train capacity & consistency workspace across divisors of 100 (4, 10, 20, 25, 50, 100)
srun python -m ultimate_project psfr profile --cluster-profile --frame-chunk 4
srun python -m ultimate_project psfr profile --cluster-profile --frame-chunk 10
srun python -m ultimate_project psfr profile --cluster-profile --frame-chunk 20
srun python -m ultimate_project psfr profile --cluster-profile --frame-chunk 25
srun python -m ultimate_project psfr profile --cluster-profile --frame-chunk 50
srun python -m ultimate_project psfr profile --cluster-profile --frame-chunk 100

# 2. Re-check the leading candidates for wider encoder capacity (--dim 192 --decoder-dim 144) and optical --consistency
srun python -m ultimate_project psfr profile --cluster-profile --dim 192 --decoder-dim 144 --consistency --frame-chunk 20
srun python -m ultimate_project psfr profile --cluster-profile --dim 192 --decoder-dim 144 --consistency --frame-chunk 25
srun python -m ultimate_project psfr profile --cluster-profile --dim 192 --decoder-dim 144 --consistency --frame-chunk 50

# 3. Benchmark end-to-end MultiMAE psfr pretrain walltime at larger chunks (25, 50, 100; ~25% visible spots, no phase decoder)
srun python -m ultimate_project psfr pretrain train_pilot.csv --subaperture-pitch-m "$PITCH_M" \
  --frame-chunk 25 --epochs 1 --checkpoint runs/pilot_pre_fc25.pt
srun python -m ultimate_project psfr pretrain train_pilot.csv --subaperture-pitch-m "$PITCH_M" \
  --frame-chunk 50 --epochs 1 --checkpoint runs/pilot_pre_fc50.pt
srun python -m ultimate_project psfr pretrain train_pilot.csv --subaperture-pitch-m "$PITCH_M" \
  --frame-chunk 100 --epochs 1 --checkpoint runs/pilot_pre_fc100.pt
```

| Allocation from the supplied table | Use |
|---|---|
| `any-1gpu`, up to 2 days | Prefer this for the first probe and single-GPU runs that fit on 40 GB. Record the actual GPU since the partition spans nodes (`ga[1001-1004]`). Always pass `--time` explicitly (`DefaultTime=1-00:00:00`). |
| `ga40-1gpu` (`40 GB`) or `ga80-1gpu` (`80 GB`), up to 7 days | Single-GPU pilot, `psfr lr-range`, Slurm-array `psfr sobol-sweep` (`--trial-index $SLURM_ARRAY_TASK_ID`), or 80 GB capacity checks. Always pass `--time` explicitly (`DefaultTime=1-00:00:00`). |
| `ga40-2gpu` / `ga80-2gpu` (up to 4 days), `ga40-4gpu` / `ga80-4gpu` (up to 2 days), or `rb6k-2gpu` (`2 × 96 GB`, up to 2 days) | Multi-GPU `torchrun` DDP runs with `--num-workers 2` and `--grad-accum ceil(16 / world_size)`. |
| `dgx-full` (`8 × A100-SXM4-40GB`), up to 1 day (`MaxTime=1-00:00:00`) | High-throughput 8-GPU `torchrun` DDP production runs (`--grad-accum 2`, `--save-every-steps 250`, `#SBATCH --signal=B:USR1@300`) chained across daily boundaries via `--resume`. |

### Stage 0–3 NAOJ CfCA Apptainer & Slurm Workflow (`psfr index` -> `lr-range` -> `sobol-sweep` -> `pretrain` / `train`)

On the NAOJ CfCA GPGPU cluster, bind `/cfca-work` and the repository checkout into the Apptainer image (`PYTHONPATH=/src/src`, `OMP_NUM_THREADS=2`), pass explicit `#SBATCH --time=...` on bounded sweep/training jobs (where `#SBATCH --signal=B:USR1@300` measures against the job walltime), set `#SBATCH --signal=B:USR1@300` **only** on checkpointing `psfr pretrain` / `psfr train` batch scripts (since untrapped `B:USR1` kills `bash` immediately on non-training jobs), and leave sharded `.tar` observations in place without untarring. For multi-GPU `torchrun` training batch scripts, do **not** `exec apptainer ... torchrun` (because Slurm's `B:` flag sends `SIGUSR1` to the batch process and PyTorch `LocalElasticAgent` has no `SIGUSR1` handler) and do **not** use node-wide `pgrep -f` / `pkill -f` (because `OverSubscribe=FORCE:4` on `ga40`/`ga80`/`any-1gpu` shares the PID namespace across concurrent jobs from the same user); instead, keep the bash batch shell alive, launch `apptainer exec ... torchrun ... &` (`APPTAINER_PID=$!`), `trap` `USR1` and `TERM` in bash to walk strictly `${APPTAINER_PID}`'s descendant PID tree via recursive `pgrep -P` and send `SIGUSR1` exclusively to descendant Python worker ranks (skipping `apptainer` and `torchrun` parent PIDs) so `torchrun` stays up while all DDP ranks finish the active update, synchronize via `dist.all_reduce(..., MAX)`, atomically flush `<stem>.pt` within the `300 s` window, and exit `0`, and loop `wait "${APPTAINER_PID}"` until clean exit:

```sh
# Stage 0: Zero-untar 80/10/10 stratified indexing + precomputed float64 phase/DM sufficient statistics (parallel single-FD per shard)
apptainer exec --bind /cfca-work --bind "$PWD:/src" --env PYTHONPATH=/src/src --env OMP_NUM_THREADS=1 "$SIF" \
  python -m ultimate_project psfr index "/cfca-work/${CFCA_USER:-$USER}/specula-psfr/observations" \
  --output-dir "/cfca-work/${CFCA_USER:-$USER}/specula-psfr/manifests" --num-workers 8

# Stage 1: Exponential LR-range finder (--objective pretrain, dim=256, heads=8, num_registers=16, default --lr-beta 0.90)
# Estimates [lr_low, lr_high] from zero-phase log(lr) steepest descent to the 96%-drop valley knee
apptainer exec --nv --bind /cfca-work --bind "$PWD:/src" --env PYTHONPATH=/src/src "$SIF" \
  python -m ultimate_project psfr lr-range manifests/train.csv --val-manifest manifests/val.csv \
  --objective pretrain --encoder-attention interleaved \
  --dim 256 --heads 8 --num-registers 16 --subaperture-pitch-m "$PITCH_M" --frame-chunk 100 \
  --val-windows-per-obs 2 --lr-min 1e-6 --lr-max 3e-2 --lr-test-steps 200 \
  --outdir sweeps/pretrain_interleaved --tb-logdir runs/tb/lr_range_pretrain_interleaved

# Stage 1b (optional, zero-GPU CPU refresh): recompute float64 smooth_train_loss (--lr-beta 0.90) and
# psfr_lr_suggestion.json from an existing psfr_lr_range.csv without a training manifest or GPU allocation
apptainer exec --bind /cfca-work --bind "$PWD:/src" --env PYTHONPATH=/src/src "$SIF" \
  python -m ultimate_project psfr lr-range --recompute-only --outdir sweeps/pretrain_interleaved

# Stage 2: Slurm-array 3D scrambled Sobol sweep (--trial-index 0..15) + summary aggregation
apptainer exec --nv --bind /cfca-work --bind "$PWD:/src" --env PYTHONPATH=/src/src "$SIF" \
  python -m ultimate_project psfr sobol-sweep manifests/train.csv --val-manifest manifests/val.csv \
  --objective pretrain --encoder-attention interleaved \
  --dim 256 --heads 8 --num-registers 16 --subaperture-pitch-m "$PITCH_M" --frame-chunk 100 \
  --val-windows-per-obs 2 --qr-draws 16 --sweep-steps 200 --trial-index "$SLURM_ARRAY_TASK_ID" \
  --outdir sweeps/pretrain_interleaved --tb-logdir runs/tb/sobol_pretrain_interleaved

apptainer exec --bind /cfca-work --bind "$PWD:/src" --env PYTHONPATH=/src/src "$SIF" \
  python -m ultimate_project psfr sobol-sweep --aggregate-only --outdir sweeps/pretrain_interleaved

# Stage 3a: 8-GPU DDP MultiMAE pretraining (auto-loading top-1 Sobol hyperparams, mid-epoch val every 500 steps, idempotent --resume)
apptainer exec --nv --bind /cfca-work --bind "$PWD:/src" --env PYTHONPATH=/src/src "$SIF" \
  torchrun --standalone --nproc_per_node=8 -m ultimate_project psfr pretrain manifests/train.csv \
  --val-manifest manifests/val.csv --val-windows-per-obs 2 --num-workers 2 \
  --encoder-attention interleaved --dim 256 --heads 8 --num-registers 16 \
  --subaperture-pitch-m "$PITCH_M" --frame-chunk 100 --grad-accum 2 \
  --sobol-summary sweeps/pretrain_interleaved/psfr_sobol_summary.csv --muon-momentum 0.95 \
  --save-every-steps 250 --val-every-steps 500 --max-steps 5000 \
  --checkpoint runs/pretrain_interleaved.pt --tb-logdir runs/tb/pretrain_interleaved

# Stage 3b: Standalone 8-GPU float64 full-val MultiMAE + 100% DM-dropout evaluation ([702] per-mode nm OPD RMSE)
apptainer exec --nv --bind /cfca-work --bind "$PWD:/src" --env PYTHONPATH=/src/src "$SIF" \
  torchrun --standalone --nproc_per_node=8 -m ultimate_project psfr pretrain \
  --eval-only --checkpoint runs/pretrain_interleaved.best.pt --val-manifest manifests/val.csv \
  --frame-chunk 100 --eval-output-dir runs/eval_pretrain_interleaved_val \
  --tb-logdir runs/tb/pretrain_interleaved_eval

# Stage 3c (Stage-2 follow-up): Supervised wide-field PSF + J-band phase training initialized from pretrained encoder
# Uses --sobol-summary top-1 (lr, beta1, weight_decay), --encoder-lr-scale 0.3, --val-every-steps 500, and cross-GPU effective_batch=16 --resume
apptainer exec --nv --bind /cfca-work --bind "$PWD:/src" --env PYTHONPATH=/src/src "$SIF" \
  torchrun --standalone --nproc_per_node=8 -m ultimate_project psfr train manifests/train.csv \
  --val-manifest manifests/val.csv --val-windows-per-obs 2 --num-workers 2 \
  --encoder-attention interleaved --dim 256 --decoder-dim 192 --heads 8 --psf-depth 3 --num-registers 16 \
  --pretrained-encoder runs/pretrain_interleaved.best.pt --encoder-lr-scale 0.3 --command-mode real \
  --consistency-weight 0.0 --frame-chunk 100 --grad-accum 2 \
  --sobol-summary sweeps/supervised_interleaved/psfr_sobol_summary.csv --muon-momentum 0.95 \
  --save-every-steps 250 --val-every-steps 500 --max-steps 10000 \
  --checkpoint runs/supervised_interleaved.pt --tb-logdir runs/tb/supervised_interleaved
```

Use the site's current GRES spelling if it differs from `--gres=gpu:1`. The supplied limits include 16 GPUs across all jobs for one user and combined ga40/ga80 simultaneous allocation limits. Size a run from measured **end-to-end** exposures per second. For \(N\) training exposures and \(E\) passes, estimated training hours are \(NE/(3600\,\text{exposures per second})\), plus measured validation and checkpoint time. Because both `psfr pretrain` and `psfr train` persist atomic mid-epoch checkpoints every `--save-every-steps` updates (default `250`) and on Slurm `#SBATCH --signal=B:USR1@300` (`SIGUSR1`/`SIGTERM`, synchronized across DDP ranks via `dist.all_reduce(..., MAX)`) alongside epoch/horizon boundaries, `<stem>.stable.pt` right before WSD cooldown, and `<stem>.best.pt` on validation improvements (with optional `--max-steps N` overriding `total_updates`), multi-day runs chain cleanly across `1`-day `dgx-full` or `2`–`7`-day `ga40`/`ga80` walltime boundaries via `--resume` without losing partial epochs or rescanning `.tar` shards.

## Decide whether the model improved

Evaluate whole held-out exposures with `ultimate-project psfr eval` (or `python -m ultimate_project psfr eval`, implemented in [`ultimate_project.evaluation.psfr_eval`](../src/ultimate_project/evaluation/psfr_eval.py)). Use a fixed radially stratified query panel during frequent validation (`--val-queries 64`) and all `1,025` fields in both bands (`2,050` J/K queries) in `psfr eval` for checkpoint comparison. Under `torch.inference_mode()` (single-process or `torchrun` DDP sharded across exposures with `dist.all_gather_object` shard-error propagation), `psfr eval` prefetches each rank's exposures through `SpeculaEvalDataset` + `SpeculaDataLoader` (`--num-workers`, defaulting to `2` on CUDA with main-process `pin_memory=True` and `0` on CPU/MPS; zero worker `/dev/shm` allocations, opening each indexed `.tar` shard at most once per window via direct sequential `readinto`), encodes each exposure once, decodes the `[1, T, 256, 256]` phase sequence once (accepting an optional `--frame-chunk` override for local encoder blocks, phase decoding, and GT propagation), and decodes all `2,050` field queries in `--query-chunk 256` chunks under CUDA/MPS `bfloat16` SDPA autocast (immediately upcasting decoded phase and PSF stamps to `float32` before running all Hellinger, `dex`, quadrupole, and MTF reductions in chunked IEEE `torch.float64` on CUDA — or CPU `torch.float64` on CPU/MPS — strictly outside AMP autocast without redundant host round-trips when `--save-predictions` is omitted, while keeping `--check-gt-propagation` Fraunhofer propagation outside `bfloat16` autocast in full `float64`/`float32` precision and streaming flushed rank-0 `[psfr eval] window k/N (XX.X%) | elapsed ... | ETA ...` stdout progress updates for live Slurm logs). Cumulative encircled energy is intentionally omitted because it is Core-dominated and masks fitting-error halos; instead, `psfr eval` partitions the `128 x 128` focal stamp (`0.5 * lambda / D` per pixel: `16.27 mas/px` in J at `1,250 nm` and `28.64 mas/px` in K at `2,200 nm` for Subaru `D = 7.92223 m`, `--diameter-m`) at the $32 \times 32$ SHWFS Nyquist limit $r_{\lambda/D} = \text{patch\_grid}/2 = 16.0$ (`32.0 px` from stamp center; taken from checkpoint `ExposureConfig.patch_grid` or `--patch-grid 32` in standalone mode, never `meta.json["grid_size"]` which counts science-field PSF grid points):

- **Phase (`1,250 nm` `rad`):** per-frame piston-removed RMS phase error (`phase_rms_rad`) over illuminated pupil pixels (`pupil > 0`), plus mean signed (`signed_piston_rad`) and mean absolute (`abs_piston_rad`) pupil phase offset to expose piston drift.
- **PSF flux & astrometry:** step-mean crop-flux error (`flux_abs_error`, `flux_rmse` in physical un-renormalized full-image flux units) and centroid error (`centroid_error_mas`) using `meta.json["pixel_scale_mas"]` when present and falling back to $(D_{\text{pupil,px}} / N_{\text{FFT}})(\lambda / D)$.
- **3-regime wing & spatial-frequency suite:**
  1. **1D log-radial profile (`dex` error):** annular mean step-mean intensity $\bar{I}(r_k)$ in non-straddling `~1.0 lambda/D` rings scored via $|\log_{10}((\bar{I}_{\text{pred}}(r_k) + 10^{-12}) / (\bar{I}_{\text{true}}(r_k) + 10^{-12}))|$ across `core` ($r_{\lambda/D} \le 2.44$), `ao_control` ($2.44 < r_{\lambda/D} \le 16.0$, inside $32 \times 32$ SHWFS Nyquist), and `super_nyquist_wings` ($r_{\lambda/D} > 16.0$, fitting-error seeing halo beyond $32 \times 32$ SHWFS Nyquist).
  2. **2D zone-partitioned Hellinger & core/wing quadrupole ellipticity:** exact additive pixelwise squared Hellinger decomposition $H_{\text{core}}^2 + H_{\text{ao}}^2 + H_{\text{wings}}^2 = H^2$ over unit-sum stamp shapes $p, q$ (`hellinger_core`, `hellinger_ao_control`, `hellinger_super_nyquist_wings`, `hellinger`) to catch spider spikes, wind butterflies, and anisoplanatic elongation that cancel in azimuthal averages, paired with adaptive core-Gaussian-centered quadrupole moments $(e_1, e_2, R^2)$ under both a core Gaussian window ($\sigma = 2.44\,\lambda/D$) and a shared per-pair symmetric inscribed circular outer-wing window ($2.44 < r_{\lambda/D} < 32.0$ on centered `128 x 128` stamps, shrinking symmetrically to the minimum border-safe radius across predicted and target centroids to exclude the `-64` Nyquist border, `45°` square corners, and shift-induced $R_{\text{wing}}^2$ aperture mismatch).
  3. **Radial MTF relative error:** 2D optical modulation transfer $\text{MTF}(\mathbf{u}) = |\text{fftshift}(\text{fft2}(p))|$ azimuthally averaged across normalized optical passband frequencies $\tilde{u} = u / (D / \lambda) \in (0, 1]$ (`mtf_rel_error` stabilized by $10^{-6}$), alongside `mtf_beyond_cutoff_pred` / `mtf_beyond_cutoff_true` auditing physical diffraction cutoff ($\tilde{u} > 1$). Note that exact zero (`~1e-16`) above $\tilde{u} = 1$ holds only for uncropped Fraunhofer stamps (`stamp == fft_size`); on cropped SPECULA `512 -> 128` stamps, sharp boxcar truncation at the `128 x 128` boundary introduces roughly `~1e-4` of expected edge-leakage floor in `mtf_beyond_cutoff_true`, so compare `mtf_beyond_cutoff_pred` against `mtf_beyond_cutoff_true` rather than expecting `0.0` on cropped exports.
- **Stratification, DDP-sharded baseline cache, zero-shot polychromatic `J / H / Ks` evaluation, TensorBoard, & outputs:** `summary.json` and compact `metrics.npz` stratify results by band (`J`, `K`), field zone (`all`, `on_axis` where `field_ids == -1`, `off_axis` $r > 0$, `inner_field` $0 < r \le 7.5\text{"}$, `outer_field` $r > 7.5\text{"}$), campaign (`by_campaign`: e.g. `reference_profile`, `intermediate_profile`), and per-`run_id` mean/std dispersion across independent simulation realizations. Whenever `--checkpoint` is provided (for both `pixel_softmax` and `veran_otf` checkpoints), `psfr eval` automatically reuses the encoded exposure memory to benchmark zero-shot on-axis broadband filter throughput integration (`polychromatic_on_axis` in `summary.json`, `polychromatic_*` arrays in `metrics.npz`, and rank-0 TensorBoard `eval/polychromatic/{overall,j,h,ks,...}/*` scalars) across canonical `J` (`1170–1330 nm`), unseen `H` (`1490–1780 nm`), and `Ks` (`1990–2310 nm`) (`11` uniform slices each, plus any repeatable 1D `--filter-curve <path.csv|path.npz>` honoring optional `pixel_scale_mas`, `pixel_integration`, `reference_spectrum`, `zenith_angle_deg`, `parallactic_angle_deg`, and `rel_trim_tol`) against `O(P)` De-Tilted Chebyshev `T`-frame `float32` `integrated_polychromatic_on_axis_psf(..., use_chebyshev=True)` propagation of `residual_phase.npy`, rebuilding per-filter `StampGridGeometry` (`scale_lam_d = gamma_eff * pupil_px / fft_size`, `mtf_cutoff_u_norm = lam_eff / lam_min`) and reporting physical `strehl`, `fwhm_mas`, and `ee50_mas` alongside zone Hellinger, radial `dex`, and MTF metrics. Pass `--train-manifest train.csv` (and optional `--baseline-cache <path.npz>`) to compute the training-set step-mean `[1025, 2, 128, 128]` PSF baseline in `float64` sharded across DDP ranks (`train_records[rank::world_size]` with per-observation `.tar` pupil deduplication and `float64` `dist.all_reduce(..., SUM)`), atomically saving `<path.npz>` (`mean_psf_stamps`, `field_ids`, `field_xy`, `pupil`, `num_exposures`) on rank 0; subsequent runs sharing `--baseline-cache <path.npz>` (with or without `--train-manifest`) validate exact `pupil` and `(field_ids, field_xy)` parity and reuse the cached `float64` baseline directly without rescanning `train.csv` (the evaluation manifest rejects `meta.json["sample_kind"] == "long_psf"` if and only if `--checkpoint` is supplied—preventing 5,000-frame cubes from OOMing global self-attention while still accepting `long_psf` evaluation manifests in standalone `--check-gt-propagation` mode—whereas `--train-manifest` always rejects `long_psf` so 5,000-frame products never contaminate the 100-frame baseline). Pass optional `--tb-logdir <dir>` to log rank-0 wide-field `eval/*` scalars (`eval/phase/*`, `eval/psf/{overall,j,k}/*`, `eval/outer_field/{j,k}/*`, `eval/polychromatic/*`, plus `eval/baseline/*` and `eval/gt_propagation/*` when active) and a compact 1x2 headless `Agg` figure (`eval/widefield_wing_and_mtf` showing J/K radial wing `dex` error with `2.44` / `16.0 lam/D` markers and radial MTF out to `u/(D/lam) = 1.0`), remaining strictly `tensorboard`-free whenever `--tb-logdir` is omitted. Raw predicted PSF cubes and phase windows are omitted by default to prevent multi-gigabyte sweep bloat; pass `--save-predictions` to export `predictions/<idx>_<exposure>.npz`.

```sh
# 1. Standalone ground-truth Fraunhofer propagation audit before enabling --consistency-weight (supports 100-frame or long_psf cubes)
python -m ultimate_project psfr eval val.csv \
  --check-gt-propagation --frame-chunk 50 --output-dir eval_runs/gt_propagation_check

# 2. Full 2,050-query checkpoint evaluation with --num-workers prefetching, DDP-sharded --baseline-cache, GT audit, and rank-0 --tb-logdir
srun torchrun --standalone --nproc_per_node=2 -m ultimate_project psfr eval val.csv \
  --checkpoint runs/supervised_interleaved.best.pt --train-manifest train.csv \
  --baseline-cache runs/eval_mean_psf_baseline_train.npz \
  --check-gt-propagation --num-workers 2 --query-chunk 256 --frame-chunk 100 \
  --output-dir eval_runs/supervised_interleaved_val --tb-logdir runs/tb/supervised_interleaved_eval

# 3. Comparative model evaluation reusing --baseline-cache without rescanning train.csv (or reserved test-split evaluation with --save-predictions)
srun torchrun --standalone --nproc_per_node=2 -m ultimate_project psfr eval val.csv \
  --checkpoint runs/supervised_omega.best.pt --baseline-cache runs/eval_mean_psf_baseline_train.npz \
  --num-workers 2 --query-chunk 256 --frame-chunk 100 --output-dir eval_runs/supervised_omega_val --tb-logdir runs/tb/supervised_omega_eval
```

Favor a larger model only when its held-out validation gains over both the `dim=144` baseline and the `--train-manifest` mean-PSF baseline justify its measured GPU-hours while keeping `phase_rms_rad`, `outer_field` anisoplanatism, and `super_nyquist_wings` halo errors well behaved across simulation `run_id`s, then evaluate the selected checkpoint once on `test.csv`.

The [capacity probe](../src/ultimate_project/training/psfr_runners.py) (`ultimate-project psfr profile` / `python -m ultimate_project psfr profile`) exercises the exposure model (including `--decoder-dim` and `--no-psf-commands`), both optimizers (reporting separate `last_muon_grad_norm` and `last_adamw_grad_norm` diagnostics) and the reference supervised losses. The existing top-level `train`/`eval` subcommands of `ultimate-project` target single-frame open-loop models (`vit`, `unet`), while `ultimate-project psfr {index, pretrain, profile, lr-range, sobol-sweep, train, eval, probes, render-paper}` target closed-loop multi-frame SPECULA exposures.

## Training telemetry, portable probe bundles, and digital-paper figures

### Default-on `.history.jsonl` and WSD `.probes/` capture

Both `ultimate-project psfr pretrain` and `ultimate-project psfr train` emit rank-0 training telemetry automatically alongside `--checkpoint <dir>/<stem>.pt`:

- **Step history (`<stem>.history.jsonl`):** One post-step JSONL record per optimizer update `s = 0, 1, ...` with unique monotonically increasing `global_step`, `epoch`, scheduled `lr`, post-accumulation pre-clip `muon_grad_norm` and `adamw_grad_norm`, per-term `train_losses`, periodic `layerscale_rms` (every `50` updates plus step `0` and the final step), and epoch-closing `train_epoch_losses` + `val_metrics` folded onto the epoch-closing update. On `--resume` or `--branch-from <stem>.stable.pt`, parent records strictly satisfying `global_step < start_global_step` are retained/copied before appending new updates without mutating parent files.
- **WSD probe snapshots (`<stem>.probes/step_XXXXXX.npz`, `< 25 MB` total, `<= 1 MB`/snapshot):** Active whenever `--val-manifest` or `--probe-exposure <dir>` is supplied and `--no-probes` is not set (skipped cleanly when neither `--val-manifest` nor `--probe-exposure` is given). Captures up to `24` post-step snapshots (log-spaced in warmup, sparse on the constant plateau, and dense across the `1 - sqrt(t)` WSD cooldown) on `--probe-exposure` or `val_records[0]` under `torch.inference_mode()` on the unwrapped rank-0 model without DDP `all_reduce` barriers. `psfr train` records `float16` phase residuals plus `float32` 1D radial `dex` and radial MTF curves; `psfr pretrain` records full-frame `sinh`-inverted `electrons` SHWFS spot reconstructions alongside `nm` RMS wavefront OPD DM modal reconstructions.

### Opt-in rank-0 TensorBoard (`--tb-logdir`) and CfCA `g00` SSH port-forwarding

Pass `--tb-logdir <dir>` to `psfr pretrain`, `psfr train`, `psfr eval`, `psfr lr-range`, or `psfr sobol-sweep` to stream compact (`< ~10 MB`/run), SSH-friendly TensorBoard event files alongside `.history.jsonl`, `.probes/`, and `eval` summaries:

- **Lazy import & DDP rank-0 isolation:** When `--tb-logdir` is omitted, `tensorboard` is never imported. When `--tb-logdir` is passed, all DDP ranks validate `tensorboard` availability at startup (failing fast with `ImportError` if missing inside `.sif`; if an immutable `.sif` image omits `tensorboard`, install it once onto Lustre via `apptainer exec --bind /cfca-work --env PYTHONUSERBASE="/cfca-work/${CFCA_USER:-$USER}/.local" "$SIF" pip install --user tensorboard` and pass `--env PYTHONUSERBASE="/cfca-work/${CFCA_USER:-$USER}/.local"` without rebuilding `.sif`) while only rank 0 creates directories and opens event files. Parameter and gradient histograms are intentionally omitted (`LayerScale` RMS is logged as lightweight `model/layerscale_rms*` scalars).
- **Zero-extra-forward WSD probe figures & `SIGUSR1` continuity:** `psfr pretrain` and `psfr train` render headless `Agg` (`dpi=110`, `float32`) diagnostic figures (`probes/multimae_spots_and_dm` and `probes/phase_psf_mtf`) directly from the in-memory WSD probe dict with zero extra GPU forward passes (`--no-probes` streams scalars only). On `--resume` past step `0`, `SummaryWriter(..., purge_step=start_global_step)` discards uncommitted steps `>= start_global_step` after `SIGUSR1` preemption; on `--branch-from <stem>.stable.pt`, pass a new `--tb-logdir` so steps `>= start_global_step` fork cleanly without mutating parent event files.
- **Sweep curves & Slurm-array `HParams`:** `psfr lr-range` (default `--lr-beta 0.90`, bracketing `[lr_low, lr_high]` via `float64` zero-phase `log(lr)` Gaussian smoothing from steepest descent to the `96%`-drop valley knee) logs `lr_range/*` step curves and suggested `[lr_low, lr_high]` bounds (`lr_range/suggested_lr_low`, `lr_range/suggested_lr_high`, `lr_range/anchor_lr`); CPU `--recompute-only --outdir <dir>` refreshes `smooth_train_loss` and `psfr_lr_suggestion.json` in place without touching TensorBoard files unless `--tb-logdir` is explicitly passed. `psfr sobol-sweep` isolates each trial `k` into `<tb_logdir>/trial_{k:04d}/` (collision-free across concurrent Slurm `--array` tasks) and records finite-sanitized `HParams` (`lr`, `beta1`, `weight_decay`, `objective` -> `hparam/best_val_loss`, `hparam/final_train_loss`, `hparam/diverged`, `run_name="."`), while `--aggregate-only` leaves trial event files untouched.
- **CfCA `g00` login-node etiquette & localhost SSH tunnel (`ensurepip`-free bootstrap):** Because `g00.cfca.nao.ac.jp` lacks `squashfuse` (cannot execute Apptainer `.sif` images), omits Ubuntu's `python3-venv`/`ensurepip` package (causing bare `python3 -m venv` to fail), and is shared by all cluster users, bootstrap `tensorboard` strictly in user space under `/cfca-work/${CFCA_USER:-$USER}/.venvs/tb` with `PIP_CACHE_DIR` and `UV_CACHE_DIR` under `/cfca-work/${CFCA_USER:-$USER}/.cache` using standalone `uv` (or `python3 -m venv --without-pip` + `get-pip.py`), bind strictly to loopback `--host 127.0.0.1` on an unallocated high port (`16006`, checking availability via Python `socket` first), cap CPU/RAM and Lustre metadata load (`OMP_NUM_THREADS=1`, `--reload_interval 30`, `--samples_per_plugin "images=8,scalars=1000"`, `--load_fast=false`), and run in the foreground under `ssh -t` + `timeout 2h` (never persistent `nohup`/`tmux` daemons) so `Ctrl+C`, VPN disconnect (`SIGHUP`), or idle timeout cleanly reaps the server:

```sh
# One-time ensurepip-free setup on g00.cfca.nao.ac.jp (only needed if .venvs/tb does not exist yet):
TB_VENV="/cfca-work/${CFCA_USER:-$USER}/.venvs/tb"
TB_CACHE="/cfca-work/${CFCA_USER:-$USER}/.cache"
TB_BIN="/cfca-work/${CFCA_USER:-$USER}/.local/bin"
mkdir -p "${TB_CACHE}/pip" "${TB_CACHE}/uv" "${TB_BIN}"
export PIP_CACHE_DIR="${TB_CACHE}/pip" UV_CACHE_DIR="${TB_CACHE}/uv"

# Option A (recommended when python3-venv/ensurepip is absent): standalone uv in user space
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="${TB_BIN}" UV_NO_MODIFY_PATH=1 sh
"${TB_BIN}/uv" venv --python python3 "${TB_VENV}"
"${TB_BIN}/uv" pip install --python "${TB_VENV}/bin/python" tensorboard

# Option B (alternative without uv): --without-pip + get-pip.py
# python3 -m venv --without-pip "${TB_VENV}"
# curl -fsSL https://bootstrap.pypa.io/get-pip.py | "${TB_VENV}/bin/python"
# "${TB_VENV}/bin/pip" install --upgrade tensorboard

# From your local macOS/Linux terminal, forward localhost:6006 -> g00 127.0.0.1:16006 (auto-exits on Ctrl+C or after 2h):
ssh -t -o ExitOnForwardFailure=yes -o ServerAliveInterval=60 \
  -L 6006:127.0.0.1:16006 "${CFCA_USER:-$USER}@g00.cfca.nao.ac.jp" \
  'OMP_NUM_THREADS=1 exec timeout 2h "/cfca-work/${USER}/.venvs/tb/bin/tensorboard" \
    --logdir "/cfca-work/${USER}/specula-psfr/runs/tb" \
    --host 127.0.0.1 --port 16006 --reload_interval 30 \
    --samples_per_plugin "images=8,scalars=1000" --load_fast=false'
```

### Cluster-safe probe bundle export (`psfr probes`) and local 8-figure rendering (`psfr render-paper`)

On a headless GPU cluster (pure PyTorch + NumPy on `cpu`/`mps`/`cuda`, zero FFmpeg or Node.js required), export a `< 100 MB` `probe_bundle/` (`bundle_manifest.json` + 8 figure `.npz` files) using query-sliced exact `float32` cross-attention (`N_sel <= 32` PSF queries, `N_sel <= 8` pupil phase tiles, `[3, heads, 4*T, 4*T]` register attention at stages `2, 6, 10`, and sign-stabilized top-3 PCA -> RGB subaperture token trajectories—never materializing `[heads, N_all, N_all]` global attention):

```sh
# 1. Cluster export from a single supervised checkpoint (progressively adding optional ablations as runs finish)
srun python -m ultimate_project psfr probes \
  --checkpoint runs/base_real.best.pt --manifest val.csv \
  --max-stack-windows 50 --long-psf-dir data/specula_val_run01_long_psf \
  --omega-checkpoint runs/omega_real.best.pt \
  --veran-otf-checkpoint runs/base_real_veran_otf.best.pt \
  --zero-dm-checkpoint runs/base_zero.best.pt \
  --pretrainer-checkpoint runs/interleaved.best.pt \
  --mse-run runs/shape_mse.history.jsonl \
  --consistency-run runs/base_real_cons01.best.pt \
  --eval-metrics eval_runs/base_real_val \
  --output-dir probe_bundle

# 2. Deterministic preview bundle (--demo, sets is_preview=true and stamps "PREVIEW DATA")
ultimate-project psfr probes --demo --output-dir paper_output/demo_probes

# 3. Local CPU-only rendering of all 8 two-column (7.1 in, 300 DPI) .pdf/.png twins + 20 fps yuv420p H.264 .mp4 movies + Vue 3 web companion assets
pip install -e ".[dev,paper]"
ultimate-project psfr render-paper paper_output/demo_probes \
  --output-dir paper_output/figures \
  --companion-dir paper_companion/public/bundle
```

The standalone interactive web companion in `paper_companion/` (`cd paper_companion && npm install && npm run build`, or `npm run dev`) consumes `public/bundle/companion_manifest.json` to present all eight **PSF-Reconstruction Transformer** visualizations (`SPECULA` simulator telemetry, wide-field core/wing whisker weather, flowing pupil PCA & `Ω` register exchange, continuous `(x, y, λ)` FoV raycasting, `PRIME`-style crowded-field + `Δmag = 4.5` companion subtraction, wind-tube MultiMAE + `100%` DM dropout, WSD spatial-frequency waterfalls, and polychromatic `J / H / Ks` filter-throughput & `R_coh` / `R_uncert` Bayesian OTF regime separation) with a **Light Editorial <-> Dark Observatory** theme toggle.

## Reference ledger

- **`[R1]` Jordan, K., Jin, Y., Boza, V., Jiacheng, Y., Cecista, F., Newhouse, L., & Bernstein, J. (2024).** *Muon: An optimizer for hidden layers in neural networks* (`https://kellerjordan.github.io/posts/muon/`). — Nesterov momentum (`0.95`) and 5-step quintic Newton-Schulz orthogonalization `(3.4445, -4.7750, 2.0315)` restricted to hidden 2D weight matrices.
- **`[R2]` Bernstein, J., & Newhouse, L. (2024).** *Old Optimizer, New Norm: An Anthology* (`arXiv:2409.20325`) & *Modular Duality in Deep Learning* (`arXiv:2410.21265`). — Operator-norm duality separating hidden RMS-to-RMS linear layers (`Muon`) from input projections, 1D gains, and output heads (`AdamW`).
- **`[R3]` Shah, I., Polloreno, A. M., Stratos, K., Monk, P., Chaluvaraju, A., Hojel, A., Ma, A., Thomas, A., Tanwer, A., et al. (Essential AI, 2025).** *Practical Efficiency of Muon for Pretraining* (`arXiv:2505.02222`). — Critical-batch-size scaling of `Muon` under multi-sample accumulation/DDP, `0.1x` LR floor, and auxiliary `AdamW` $\beta_2 = 0.95$.
- **`[R4]` Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., Qin, Y., Xu, W., Lu, E., Yan, J., et al. (Moonshot AI & UCLA, 2025).** *Muon is Scalable for LLM Training* (`arXiv:2502.16982`). — Decoupled weight decay `p.mul_(1 - lr * wd)`, shape-aware RMS matching $0.2\sqrt{\max(A,B)}$ (`match_rms_adamw`), shared $(\eta, \lambda)$ transfer with `AdamW`, and unfused Q/K/V orthogonalization.
- **`[R5]` Kimi Team / Moonshot AI (2025).** *Kimi K2: Open Agentic Intelligence* (`arXiv:2507.20534`). — Analysis of `Muon`-driven attention-logit drift (`MuonClip`), motivating zero-decay conditioning on per-head `QK-RMSNorm`.
- **`[R6]` Loshchilov, I., & Hutter, F. (2019).** *Decoupled Weight Decay Regularization* (ICLR 2019, `arXiv:1711.05101`). — Decoupled weight decay formulation in `AdamW`.
- **`[R7]` Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023).** *Scaling Vision Transformers to 22 Billion Parameters* (ICML 2023, `arXiv:2302.05442`). — Per-head QK-Normalization in ViTs with zero weight decay on norm gains.
- **`[R8]` Touvron, H., Cord, M., Sablayrolles, A., Synnaeve, G., & Jégou, H. (2021).** *Going Deeper with Image Transformers* (ICCV 2021, `arXiv:2103.17239`); **Touvron et al. (2022)**, *DeiT III* (ECCV 2022, `arXiv:2204.07118`). — `LayerScale` (`1e-4` diagonal residual gating) and ViT `no_weight_decay` exclusions for `LayerScale`, norms, biases, and positional/token parameters.
- **`[R9]` Darcet, T., Oquab, M., Mairal, J., & Bojanowski, P. (2024).** *Vision Transformers Need Registers* (ICLR 2024, `arXiv:2309.16588`). — Learnable register scratchpad tokens excluded from weight decay.
- **`[R10]` Wightman, R. (2019–2025).** *PyTorch Image Models (`timm`) `optim_factory` & `VisionTransformer.no_weight_decay()`*. — Reference `decay` vs. `no_decay` partitioning for ViT weights, biases, norms, `LayerScale`, and `reg_token`.
- **`[R11]` Kosson, A., Messmer, B., & Jaggi, M. (2024).** *Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks* (ICML 2024, `arXiv:2305.17212`). — Weight-decay EMA timescale $\tau_{\text{WD}} = 1 / (\eta \lambda)$, stationary plateau equilibrium, and distortion when decaying post-norm gains.
- **`[R12]` Hägele, A., Bakouch, E., Kosson, A., Ben Allal, L., Von Werra, L., & Jaggi, M. (2024).** *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations* (NeurIPS 2024, `arXiv:2405.18392`); **Hu, S., et al. (2024)**, *MiniCPM* (`arXiv:2404.06395`). — Warmup–Stable–Decay (`wsd`), `(1 - sqrt(t))` cooldown superiority over linear cooldown, and pre-cooldown checkpoint branching.
- **`[R13]` Wen, K., Li, Z., Wang, J., Hall, D., Liang, P., & Ma, T. (2025).** *Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective* (ICLR 2025, `arXiv:2410.05192`). — River-valley loss-landscape proof of constant-plateau progress revealed by final cooldown.
- **`[R14]` Southworth, B. S., Jiang, S., McBride, D., Cyr, E. C., & Thomas, S. (2026).** *Muon in Vision Transformers: Optimizer-Recipe Interactions and Gradient Spectra* (`arXiv:2605.24770`). — Broadened QKV singular spectra under `Muon` in ViTs and necessity of schedule decay in un-augmented regimes to prevent deep `mlp.fc2` spectral concentration.
