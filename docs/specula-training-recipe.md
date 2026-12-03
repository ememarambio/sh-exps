# Training the PSF-reconstruction transformer

Use **12 frame/cross-frame pairs in the encoder and three phase-decoder cross-attention blocks**. Use six heads and one PSF cross-attention layer. Establish a dense baseline at `dim=144` and start with the information supplied by the telemetry. Introduce a second encoder dimension early enough to check whether conclusions about that information depend on capacity. Train both decoders and the shared encoder on their direct phase and PSF targets. Add the optional on-axis loss only after checking the propagation against SPECULA.

## Choosing the model size

Marambio-Jimenez et al. used a 144-dimensional ViT with six heads, four spatial register tokens, 12 spatial self-attention blocks and three phase-decoder cross-attention blocks. Their open-loop, single-frame experiment found the lowest overall residual phase variance among the tested reconstructors. On the 32 × 32 SHWFS, the modal analysis also favored the ViT over the U-Net. This establishes a successful configuration for the spatial reconstruction problem. The study did not isolate the contribution of depth at fixed `dim`. [Conference paper, §§3.2, 4 and Fig. 5](https://arxiv.org/abs/2611.29991)

For the exposure model, keep that spatial depth and phase-decoder depth together as the reference point. The paper used one query per output pupil pixel. This model uses one query per 8 × 8 pupil tile and predicts all 64 phase pixels from it. The 100-frame interleaved encoder, mirror-command tokens and field-dependent PSF decoder also belong to the new experiment. The exposure baseline alternates frame-local and full-exposure attention over 12 pairs.

Each exposure is encoded once. Both decoders reuse the telemetry, and the same memory serves every PSF field and wavelength. Increasing the encoder dimension tests whether each subaperture and command token can carry more information for both tasks while preserving the spatial processing depth that worked for SHWFS reconstruction. D4RT motivates this division of work. Its encoder-size ablation varied backbone configurations, so it provides no direct comparison of dimension against depth for this exposure model. [D4RT, §§2 and 4.4](https://arxiv.org/html/2512.08924v1)

| Experiment | Encoder dim | Phase / PSF decoder dim | What the comparison measures |
|---|---:|---:|---|
| Baseline | 144 | 144 / 144 | Transfer of the established spatial design to joint phase and PSF supervision |
| Encoder-dimension comparison | 192 | 144 / 144 | Value of a richer shared telemetry representation at fixed decoder capacity |
| Optional follow-up | 192 | 192 / 192 | Additional value of increasing decoder capacity with the encoder held at 192 |

The current notebook and profiler expose one shared `dim`. The middle row requires separate encoder and decoder dimensions. In that variant, each cross-attention layer projects encoder tokens to 144-dimensional keys and values and builds 144-dimensional queries. Use the same cross-attention design in the baseline, with 144-dimensional input memory. The pupil-patch projection and phase and PSF output layers keep their baseline sizes. A run with the current `--dim 192` flag corresponds to the last row. It also widens the linear map that generates all 16,384 PSF pixel logits.

Keep the exposures, query draws, effective batch and optimizer updates matched. At fixed token count, increasing the encoder dimension from 144 to 192 increases the stored encoder features by one third. Dense projections with both input and output equal to the encoder dimension require about 1.78 times as many multiply-adds. Measure full-exposure GPU-hours and peak memory on the cluster. Compare held-out phase RMS and J/K PSF errors across the field at both equal updates and equal GPU-hours. A six-pair encoder is a later cost comparison if throughput becomes the limiting factor.

## Main ablation of encoder attention

At `dim=144`, compare two PSF-reconstruction transformers with the same real telemetry, six heads, 24 encoder blocks, three phase-decoder blocks and one PSF cross-attention layer. Use the same data split, field draws, initialization and effective batch. The encoder schedule is selected by `ExposureConfig(encoder_attention=...)`.

| Encoder mode | What one patch can read directly | Training-recipe schedule |
|---|---|---|
| `interleaved` (default) | Each frame block reads its frame. Each global block reads all patches, commands and registers from all frames of the same exposure. | 12 repetitions of one frame block followed by one global block |
| `omega` | Every frame block reads its frame. Nine cross-frame blocks read the entire exposure. In the other three, only the registers exchange information between frames. | 12 frame/cross-frame pairs, with register-only exchange in cross-frame stages 2, 6 and 10 (counting from 1) |

Both modes accept the same initial state dictionary. In both encoders, `encoder_pairs` counts complete pairs, so the encoder has exactly `2 * encoder_pairs` blocks. The two science heads have independent depths. The baseline uses `phase_depth=3` and `psf_depth=1`. Frame blocks use the existing spatial positional encoding. Each cross-frame block applies rotary encoding of the frame index to the tokens it receives. Registers stay with their frames until the decoder boundary. In both alternating encoders, the command vectors passed to the PSF head can carry information from other frames. [VGGT frame/global aggregator](https://github.com/facebookresearch/vggt/blob/main/vggt/models/aggregator.py) · [D4RT query decoder](https://arxiv.org/abs/2512.08924)

Compare `omega` directly with `interleaved` from identical starting weights. Their frame blocks, four registers per frame, time encoding and both decoders match. For a 100-frame exposure, all 400 registers traverse each register-only block together. The patch and command vectors bypass it and can read the updated registers in the next frame block. The paper describes replacing approximately 25% of global blocks. At this depth three of the 12 cross-frame blocks use register-only attention. The adaptation uses the four existing telemetry registers in place of the vision model’s camera token and 16 scene tokens per frame. [VGGT-Ω, §3.1.2](https://arxiv.org/html/2605.15195) · [Official aggregator](https://github.com/facebookresearch/vggt-omega/blob/main/vggt_omega/models/aggregator.py)

The all-illuminated upper bound for a 100-frame science exposure is **104,000 global tokens** and 10.816 billion query–key pairs per head per global block. An explicit BF16 score array at six heads would occupy about 121 GiB before gradients. Fused attention avoids this allocation, but the arithmetic remains quadratic in sequence length. Both alternating CUDA probes request fused SDPA and report an unsupported backend if the device or dtype is incompatible. On an allocated GPU, first measure a shorter synthetic exposure, then the full 100 frames:

```sh
srun python -m ultimate_project psfr profile --cluster-profile --encoder-attention interleaved --profile-frames 10
srun python -m ultimate_project psfr profile --cluster-profile --encoder-attention interleaved --profile-frames 100
srun python -m ultimate_project psfr profile --cluster-profile --encoder-attention omega --profile-frames 10
srun python -m ultimate_project psfr profile --cluster-profile --encoder-attention omega --profile-frames 100
```

Use the same 100 frames for the science comparison. Report both error at equal updates and error at equal GPU-hours, plus peak memory and exposures per second. If full-global training exceeds the allocation, record that result for the main ablation. A short-window or sparse-global experiment addresses a different question.

## MultiMAE pretraining with wind-based spot masking

Create a CSV manifest with an `exposure_dir` column and an optional `max_wind_mps` column. Paths are relative to the manifest. Use one row per training exposure, all with a common registered `pupil.npy`. Keep held-out atmospheric realizations out of this file. Fill in the maximum atmospheric layer speed from each run's simulation configuration, or supply a common value with `--max-wind-mps`. Each exposure must contain detector electrons in `shwfs_frames.npy` and the applied modal coefficients in `dm_commands.npy`, in matching frame order. In closed loop, the newly emitted controller command may differ from the command that shaped that image. The driver also checks `time_ticks.npy` when present. Supply the physical projected subaperture pitch in metres.

```sh
srun python -m ultimate_project psfr pretrain train.csv --encoder-attention interleaved \
  --subaperture-pitch-m "$PITCH_M" --epochs 10 --checkpoint interleaved.pt
srun python -m ultimate_project psfr pretrain train.csv --encoder-attention omega \
  --subaperture-pitch-m "$PITCH_M" --epochs 10 --checkpoint omega.pt
```

Both runs use the same per-exposure, per-epoch seeds for every mask. The MultiMAE objective asks the shared encoder to explain hidden measurements from whichever telemetry remains visible. Each source has its own input projection and temporary reconstruction head. Fine-tuning retains the input projections and encoder. [MultiMAE paper](https://arxiv.org/abs/2204.01678)

- **Mask allocation.** By default, 25% of the available measurement tokens are budgeted as visible. The sampler draws symmetric Dirichlet shares with concentration 1 and converts them to feasible counts of whole readings. An illuminated spot costs one token and an applied command costs 12 at the baseline configuration. Each detector frame keeps an equal number of spots, with at least one visible and one hidden. Rounding and whole-source dropout can leave part of the budget unused. The four registers per frame are additional.
- **Detector spots.** Hide the same illuminated positions for approximately twice the fastest layer’s subaperture crossing time, rounded to frames and clipped to the exposure. Zero wind uses a full-exposure tube. A position can stay hidden across adjacent tubes. Sample up to 256 hidden spots for reconstruction and compute MSE over their 49 asinh-transformed pixel values.
- **Applied commands.** Sample visible frame indices and project only those raw command vectors. A command that is withheld has all 702 coefficients hidden together. A query at that frame predicts the coefficients from the visible encoder memory. Divide each target mode by its RMS over the training manifest. An identically zero mode uses a divisor of one. Compute one mean over the hidden commands and modes.
- **Objective.** Sum the source means with equal weight. Each non-image source additionally has a 0.15 probability of being hidden for the whole exposure in this one-exposure driver. The decoder can then learn to infer that source from the remaining telemetry. A measured source contributes a loss only when at least one reading is hidden. An instrument that did not record the exposure supplies neither input nor target. The driver reports the number of contributing exposures alongside each mean.
- **Attention ablation.** Pretrain each attention schedule separately with matched weights at initialization, data order, telemetry and masks. Compare held-out spot and command reconstruction separately on identical masks. Then fine-tune each pretrained encoder with the same phase and PSF supervision to measure transfer. A model can be good at predicting a slowly varying mirror command without improving field-dependent PSFs.

The driver defaults to one exposure per update, hybrid Muon + AdamW at `2e-4` (`Muon` with `momentum=0.95`, `weight_decay=0.05`, and `adjust_lr_fn="match_rms_adamw"` on hidden 2D linear weights inside `encoder.frame_blocks`, `encoder.exchange_blocks`, `trainer.cross`, and `trainer.source_heads[*].cross`; `AdamW` with `betas=(0.9, 0.95)` and `weight_decay=0.05` on embeddings, norms, LayerScale, registers, and readout heads), and 12 frame/cross-frame pairs at `dim=144` with six heads. Use `--mask-fraction` and `--source-dropout` to change the mask settings. Each completed epoch atomically saves the shared encoder, all reconstruction heads, target scales, both optimizer states (`optimizers={"muon", "adamw"}`), and configuration. Pass `--resume` with the same settings and a higher total epoch count to continue. For fine-tuning, construct the science model with the same encoder configuration and registered adapters, then run `model.encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["encoder"])`.

### Adding a telemetry source

The default recipe needs only detector frames and applied commands as telemetry. For an additional vector measurement, store `NAME.npz` in each exposure directory where it was measured. Include `values` shaped `[readings, features]` and `frame_positions` shaped `[readings]`, using the detector frame as the unit and the first frame as position zero. Fractional positions are supported. An exposure-level measurement has a single row at its assigned measurement time. The driver accepts repeated `--telemetry-source NAME` options, infers each source’s feature count and fits its per-feature RMS exclusively on the training manifest.

In Python, pass `telemetry_adapters={name: TelemetryAdapter(features, cfg.dim, target_scale=scale)}` to `PSFReconstructionTransformer`. The default adapter scales the input and applies a learned linear projection. Subclass it and override `forward(values)` to supply an instrument-specific embedding. Return one vector of length `cfg.dim` per reading. Pass the batched `telemetry={name: (values, frame_positions)}` to either the science model or the pretrainer. Both use the same adapter weights. Sparse readings enter full global attention at their native cadence. In the omega schedule they bypass the register-only exchange. The pretrainer generates the corresponding time-query reconstruction head from the feature count.

## Order of ablations

For a PSF decoder depth comparison, run `psf_depth=1` and `psf_depth=2` with the same encoder initialization, phase decoder depth, field queries, and training budget. The second block refines each query by attending to the same exposure again. Compare held-out PSF shape and crop-flux errors using the same fields and wavelengths. The profiler accepts `--psf-depth` to measure the cost of the extra pass.


**First runs.** Use the real-command interleaved run as the common baseline for both the encoder comparison above and the telemetry comparison below. At `dim=144`, train the current SHWFS + applied-command model and a paired control that receives the same frames and all-zero command coefficients in training and validation. Keep all command slots, learned identities and attention paths in both runs. The difference measures the value of the measured command values given the SHWFS history, while keeping the computational role of the slots available to both models. An inference-only removal answers a different question about sensitivity to a missing input.

| Order | Comparison | Decision |
|---|---|---|
| 1. Telemetry at 144 | Real versus zeroed applied commands. For another measured telemetry stream, introduce it separately with its physical timestamp and alignment. | Decide which measurements improve phase RMS, J/K PSF encircled energy, or both on independent simulations. |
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

**Optional on-axis experiment.** First propagate the ground-truth phase for held-out exposures. Match the full-resolution pupil, J/K wavelength, FFT sampling, crop, normalization and 100-frame intensity average to each saved on-axis stamp. An intensity calculation cannot establish piston. A discrepancy in sampling or flux convention will feed a systematic error into training.

Once that check passes and the supervised phase estimates are useful, branch two runs from the same supervised checkpoint. Continue the supervised baseline in one. In the other, compare the direct on-axis PSF with the propagated prediction using `0.1 * model.on_axis_consistency(output, queries)`, which computes the same squared Hellinger shape and crop-flux MSE with `detach_propagated=True` by default while phase supervision continues. This lets the optical prediction act as a target for the PSF decoder without corrupting the phase head through unmodeled high-frequency fitting error. Pass `detach_propagated=False` only when explicitly verifying end-to-end gradients through the Fraunhofer FFT.

## Optimizer and experiment budget

| Setting | Starting value |
|---|---|
| Optimizer | Muon with AdamW-matched RMS updates for the hidden 2D linear weights inside all exposure-encoder blocks, `phase_decoder.blocks`, and `psf_decoder.blocks`. Use AdamW for the remaining parameters (input/key/query embeddings, norms, LayerScale, registers, and phase/PSF output heads). Pilot starting values are a shared learning rate of `2e-4`, Muon momentum `0.95`, AdamW betas `(0.9, 0.95)` and weight decay `0.05`. |
| Precision | FP32 parameters and optimizer state, BF16 autocast on supported GPUs; FP32 loss reductions and complex64 optical propagation |
| Effective batch | 16 independent exposures per optimizer update, starting at one complete exposure per GPU per microstep |
| Schedule | Linear warmup over the first 5% of optimizer updates, then cosine decay to `2e-5`; clip the global gradient norm at 1 after accumulation |
| Pilot | Start with real versus zeroed applied commands at 144. Reuse those runs for the later telemetry-by-dimension comparison. Match seeds, data order, query draws, supervision, effective batch and updates. Budget up to 10 passes or 2,500 updates, whichever comes first. |
| Longer run | Budget up to 60 passes for the selected model. Validate at least once per pass and retain the best checkpoint on the science metrics. Vary the pair count or `dim` one at a time. |

The paper reports divergence in its AdamW-only ViT trials and used Muon on the hidden layers with AdamW for the remaining parameters. Its optimizer search and runs of up to 60,000 updates were for independent frame/phase pairs. For the new joint loss, check the learning rate on a short cluster pilot before screening telemetry. Use the same selected rate for the paired telemetry runs. The probe uses the proposed parameter groups and requires a PyTorch build with `torch.optim.Muon` and `match_rms_adamw`. [Conference paper, §3](https://arxiv.org/abs/2611.29991)

One exposure contributes 100 phase maps and 32 PSF labels, but it is **one** atmospheric exposure for batch-size and split accounting. With one exposure per GPU, accumulate 16, 8, 4 or 2 microsteps on 1, 2, 4 or 8 GPUs respectively. Divide the loss by the accumulation count, suppress DDP gradient synchronization on intermediate microsteps, then clip across the whole model, step both optimizers and advance their learning rates once. For a partial final group, normalize by its actual size or drop it consistently. Run the short pilot with its own warmup and decay. Start a fresh schedule for the longer size comparison. These budgets are starting choices because the number of independent simulations is unknown.

## Size the job on the cluster

Let A be the number of pupil tiles with at least one positive amplitude sample. Each supervised frame has A + 16 encoder tokens. A global block reads 100 × (A + 16) tokens. The phase and PSF decoders read A and 100 × (A + 12) keys per query respectively. In pretraining, count the visible spot embeddings, all projections of the visible commands, any visible auxiliary readings and four registers per frame. Measure pretraining and full-exposure fine-tuning separately. Profile the full 12-pair encoder and three-block phase decoder before choosing a partition. The paper used an 80 GB A100 for single-frame training. That measurement does not establish the memory required by a 100-frame exposure. [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

From the project checkout **on the cluster login node**, with the project Python environment active, submit the capacity probe below via `ultimate-project psfr profile` (or `python -m ultimate_project psfr profile`). It instantiates `PSFReconstructionTransformer` directly from `ultimate_project.models` outside the notebook editor and performs two warmup updates and eight measured updates with 100 frames and 32 queries on a single GPU. The inputs are synthetic and already resident on the device. The reported median therefore excludes data loading. The probe measures the default objective; add `--consistency` to include `model.on_axis_consistency(...)`. Use `--cluster-profile` for CUDA. The `--cpu-smoke` mode uses two 28 × 28 detector frames.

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
  --wrap='srun python -m ultimate_project psfr profile --cluster-profile --dim 144 --heads 6 --encoder-pairs 12 --phase-depth 3 --psf-depth 1'
```

Record the allocated GPU, precision, measured step time, peak allocated and reserved memory. Confirm the result with real batches, gradient accumulation, validation and the actual DDP configuration. Allow roughly 15–20% memory headroom. If one exposure fails on 40 GB, inspect SDPA kernel selection, then test a smaller `frame_chunk` and activation checkpointing of the Dense ViT blocks. Chunking limits per-call workspace, but autograd retains saved activations across chunks until backward. Activation checkpointing would require a training-path implementation. Moving one exposure to an 80 GB GPU is another option. Adding DDP replicas increases throughput once an exposure fits on each device. [PyTorch DDP](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)

| Allocation from the supplied table | Use |
|---|---|
| `any-1gpu`, up to 2 days | Prefer this for the first probe and single-GPU runs that fit on 40 GB. Record the actual GPU since the partition spans nodes. |
| `ga40-1gpu` or `ga80-1gpu`, up to 7 days | A longer single-GPU pilot, or the first 80 GB comparison when one exposure needs more memory. |
| `ga40-2gpu` / `ga80-2gpu`, up to 4 days; corresponding 4-GPU queues, up to 2 days | Measure two-GPU DDP throughput with the real loader before choosing four. Use one process per device and different exposures on each rank. |
| `dgx-full`, up to 8 GPUs for 1 day | Use for a checkpointable production run after measuring scaling. A daily boundary makes reliable resume especially important. |

Use the site's current GRES spelling if it differs from `--gres=gpu:1`. The supplied limits include 16 GPUs across all jobs for one user and combined ga40/ga80 simultaneous allocation limits. Size a run from measured **end-to-end** exposures per second. For \(N\) training exposures and \(E\) passes, estimated training hours are \(NE/(3600\,\text{exposures per second})\), plus measured validation and checkpoint time. Save an atomic, resumable checkpoint every 15–30 minutes and before walltime, including both heads, encoder, both optimizer states, schedule, update count, data position, random/query sampling state and split identifier.

## Decide whether the model improved

Evaluate whole held-out exposures. Use a fixed query panel during frequent validation and all 1,025 fields in both bands for checkpoint comparison. Encode each exposure once, decode the phase sequence once, and decode field queries in chunks under inference mode. Report per-band on-axis, off-axis and outer-field results separately. A field-weighted average can hide a poor center or poor corners.

- **Phase:** per-frame RMS phase error over the illuminated pupil, in radians at 1,250 nm; mean signed phase error to expose piston drift.
- **PSF:** stamp-flux error, errors in encircled energy at fixed angular radii inside the crop, and centroid error in milliarcseconds using each band's pixel scale. Also track core and halo residuals. Keep the physical crop normalization in the encircled-energy measurement.
- **Selection:** compare against a training-set mean PSF per field and band. Favor a larger model only when its validation gains justify its measured GPU-hours and its phase and outer-field errors remain acceptable. Report variation across independent simulation runs, then evaluate the selected model once on the reserved test split.

The [capacity probe](../src/ultimate_project/training/psfr_runners.py) (`ultimate-project psfr profile` / `python -m ultimate_project psfr profile`) exercises the exposure model, both optimizers and the reference supervised losses. Production supervised training additionally needs an exposure-level reader and training driver; the existing `train`/`eval` subcommands of `ultimate-project` target single-frame open-loop models, while `ultimate-project psfr {pretrain, profile}` target closed-loop multi-frame SPECULA exposures.
