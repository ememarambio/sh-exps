# closedloop-psf-reconstructors Spec Delta

## MODIFIED Requirements

### Requirement: Hybrid Muon and AdamW optimizer partitioning
Closed-loop optimizer setup SHALL route hidden 2D linear weights inside encoder, phase, PSF, and MultiMAE cross-attention blocks to `Muon` (`match_rms_adamw`), split remaining parameters into two `AdamW` groups—decayed non-block linear/conv weights versus zero-decay norms, `LayerScale`, positional gains, biases, and register/slot/type/query tokens—without overlap or omission, clip `Muon` and `AdamW` gradient norms independently, and persist both states.

#### Scenario: Disjoint and complete parameter partitioning across encoder and both decoders
- **GIVEN** a closed-loop exposure transformer (`[B, T, 224, 224]` SHWFS frames in `electrons` at `700 nm`, `[B, T, 702]` DM commands, `[B, Q, 3]` queries in `arcsec, arcsec, nm`) with optional auxiliary telemetry streams
- **WHEN** exposure optimizer parameter groups are constructed with learning rate `lr` (`2e-4` default) and weight decay `wd` (`0.05` default)
- **THEN** hidden 2D linear weights inside all encoder, phase-decoder, and PSF-decoder transformer blocks belong to `Muon` (`lr=lr, momentum=0.95, nesterov=True, weight_decay=wd, adjust_lr_fn="match_rms_adamw"`), non-block `2D` linear and `4D` `7 x 7` patch-convolution weights belong to `AdamW` group `0` (`lr=lr, betas=(0.9, 0.95), weight_decay=wd`), all `RMSNorm` gains, `LayerScale` gates, `0D` spatial positional gains (`1.0`), biases, and `3D`/`4D` broadcast register/slot/modality tokens belong to `AdamW` group `1` (`lr=lr, betas=(0.9, 0.95), weight_decay=0.0`), and the three sets partition all trainable parameters with zero overlap or omission

#### Scenario: Independent per-pool gradient norm clipping isolates readout spikes from encoder momentum
- **GIVEN** finite gradients on both `Muon` block matrices and `AdamW` readout parameters where `AdamW` readout gradients have Euclidean norm `50.0` and `Muon` block gradients have Euclidean norm `0.5`
- **WHEN** closed-loop gradient norm clipping executes with maximum norm `1.0` (`error_if_nonfinite=True`)
- **THEN** `AdamW` gradients are scaled to Euclidean norm `1.0` (`atol=1e-5`), `Muon` gradients remain un-attenuated at Euclidean norm `0.5` (`rtol=1e-6, atol=1e-6`), both pre-clip norms `(0.5, 50.0)` are returned, and any `NaN`/`Inf` gradient in either pool raises `RuntimeError` before stepping

#### Scenario: Disjoint and complete hybrid optimizer partitioning and resume state in MultiMAE pretraining
- **GIVEN** a MultiMAE pretrainer (including `702`-mode DM and optional auxiliary source heads) saved at an epoch boundary and resumed via `--resume`
- **WHEN** `--resume` loads a valid `2`-group `AdamW` + `Muon` checkpoint versus a legacy `1`-group `AdamW` checkpoint
- **THEN** valid checkpoints restore `Muon` and both `AdamW` (`decay` and `no_decay`) states cleanly with bitwise-continuous updates (`rtol=0, atol=0`), whereas checkpoints with missing hybrid keys or a `1`-group `AdamW` state raise `ValueError` before training starts

## ADDED Requirements

### Requirement: Warmup-stable-decay scheduling and pre-cooldown checkpoint branching
Closed-loop learning-rate scheduling SHALL default to warmup-stable-decay (`wsd`: `5%` linear warmup, `75%` constant peak plateau, and `20%` `1 - sqrt(t)` cooldown to `0.1 * lr`), emit a `UserWarning` when `cosine` decay is selected, apply identical scheduled rates across `Muon` and both `AdamW` groups, and atomically save a pre-cooldown `.stable.pt` checkpoint before entering `wsd` cooldown.

#### Scenario: Analytical WSD warmup, stable plateau, and 1-minus-sqrt cooldown trajectory
- **GIVEN** peak learning rate `lr = 2e-4`, `warmup_fraction = 0.05`, `cooldown_fraction = 0.20`, and `min_lr_ratio = 0.1` (`lr_min = 2e-5`) over `100` total optimizer updates
- **WHEN** the `wsd` schedule is evaluated across updates `0..99`
- **THEN** learning rates ramp linearly over the `5`-step warmup to `2e-4`, hold exactly `2e-4` (`atol=0`) across the `75`-step stable plateau while preserving `weight_decay = 0.0` on `AdamW` group `1`, follow `2e-5 + (2e-4 - 2e-5) * (1 - sqrt(tau))` (`atol=1e-10`) across the `20`-step cooldown ending at `2e-5`, and write an atomic `<checkpoint>.stable.pt` snapshot prior to the first cooldown step

#### Scenario: Explicit UserWarning on cosine schedule selection
- **WHEN** closed-loop schedule configuration or `psfr pretrain --schedule cosine` is invoked
- **THEN** a `UserWarning` is emitted explaining fixed-horizon coupling relative to `wsd`, and learning rates follow `5%` linear warmup followed by cosine annealing down to `min_lr_ratio * lr`

### Requirement: Multi-exposure accumulation, distributed pretraining, and realization-disjoint validation
Closed-loop MultiMAE pretraining SHALL accumulate exposures across `--grad-accum` microsteps (scaling partial tail windows by their exact microstep count) across `cpu`, validated `mps` `bfloat16`, and single- or multi-GPU `cuda` DDP, reject `--val-manifest` splits sharing any exposure path or `meta.json` `run_id` with training, and save `.best.pt` on deterministic held-out masked MSE improvement.

#### Scenario: Exact gradient scaling on non-divisible partial accumulation tail windows
- **GIVEN** `5` miniature SPECULA exposures (`2 ms` cadence, `0.24757 m` pitch, `electrons` and `1`-step delayed DM modes) trained with `--grad-accum 2` (`2` full windows of `2` exposures and `1` tail window of `1` exposure)
- **WHEN** accumulated gradients on the `1`-exposure tail window are compared against a standalone `1`-exposure `--grad-accum 1` backward pass from identical weights and RNG seed
- **THEN** parameter gradients across both `Muon` and `AdamW` pools match within `float32` tolerance (`rtol=1e-6, atol=1e-6`) without `1 / 2` under-scaling, and sparse/dropped optional telemetry sources complete backward synchronization without deadlock

#### Scenario: Fail-fast rejection of shared SPECULA run_id across train and validation manifests
- **GIVEN** two `0.2 s` (`100`-frame) exposure directories exported from the same `10 s` atmospheric simulation (`meta.json` `run_id == "sim_0042"` in both directories) placed in `train.csv` and `val.csv` respectively
- **WHEN** `psfr pretrain train.csv --val-manifest val.csv` initializes
- **THEN** split validation raises `ValueError` naming the overlapping `run_id` before allocating optimizer updates, whereas disjoint `run_id` manifests evaluate deterministic held-out per-source masked MSE each epoch and atomically write `<checkpoint>.best.pt` whenever mean validation MSE improves
