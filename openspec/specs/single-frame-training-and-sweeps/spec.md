# single-frame-training-and-sweeps Specification

## Purpose

Defines single-frame deep-learning training, pupil-masked MSE optimization, hybrid Muon and AdamW parameter updates, learning-rate scheduling, legacy-compatible checkpointing, and hyperparameter sweeps across CPU, MPS, and CUDA.

## Requirements

### Requirement: Pupil-masked MSE training and validation objective
During training, validation, and hyperparameter sweeps, the loss function MUST compute mean squared error in `float32` strictly over valid pupil pixels (`pupil > 0`) in `um^2` without piston removal, ignoring all pixels outside the pupil.

#### Scenario: Outside-pupil errors excluded and piston offset penalized
- **WHEN** pupil-masked training MSE is evaluated on predictions `[B, 1, 320, 320]` against targets `[B, 1, 320, 320]`
- **THEN** perturbations at pixels where `pupil <= 0` produce zero change in the loss, while adding a nonzero constant offset `c` across `pupil > 0` increases the loss accordingly

### Requirement: Model-specific optimizer assignment
Training and sweep workflows SHALL optimize `unet` parameters exclusively with `AdamW` and `vit` parameters with a hybrid optimizer pairing `Muon` (`adjust_lr_fn="match_rms_adamw"`) on 2D `Linear` weights with `AdamW` on all remaining trainable parameters.

#### Scenario: Parameter partitioning for Vision Transformer vs U-Net
- **WHEN** optimizers are constructed for `vit` and for `unet`
- **THEN** `vit` assigns every trainable 2D `nn.Linear` weight matrix once to `Muon` and all remaining trainable parameters once to `AdamW` with zero overlap or omission, while `unet` assigns all trainable parameters to a single `AdamW` optimizer

### Requirement: Warmup, cosine annealing, and 1e-12 cooldown learning-rate schedule
For gradient accumulation factor `G`, steps per epoch `S`, and epochs `E`, the trainer MUST compute `updates_per_epoch = ceil(S / G)` and `total_updates = updates_per_epoch * E` without dividing by `G` twice, applying linear warmup over `warmup_steps`, cosine decay to `eta_min = 1e-6`, and linear cooldown over `cooldown_steps` to `1e-12`.

#### Scenario: Total optimizer updates under gradient accumulation
- **WHEN** training is configured with `steps_per_epoch = 100`, `grad_accum = 4`, and `epochs = 10`
- **THEN** `updates_per_epoch` equals `25` and `total_updates` equals `250` (not `ceil(250 / 4) = 63`)

#### Scenario: Cooldown terminal learning rate
- **WHEN** the optimizer update counter reaches the final step of a non-zero `cooldown_steps` window
- **THEN** the scheduled learning rate reaches `1e-12` (approaching `1e-12` linearly from `1e-6`) rather than `0.0`

### Requirement: Legacy-tolerant checkpoint saving and resumption
Checkpoint persistence SHALL save and restore model weights, `Muon` and `AdamW` optimizer states, scheduler state, `GradScaler` state, `epoch`, and `global_step` without PetaFLOP-day counters, while remaining tolerant of extra legacy keys such as `cumulativeflops` or single-optimizer checkpoints when resuming.

#### Scenario: Loading legacy SPIE 2026 checkpoint containing FLOPs metadata
- **WHEN** a legacy `.pt` checkpoint containing `model`, `optimizer_muon`, `optimizer_adamw`, `epoch`, `globalstep`, and `cumulativeflops` is loaded for inference or training resume
- **THEN** the loader restores the requested model/training state cleanly and ignores `cumulativeflops` without error

### Requirement: Exponential LR-range finder and scrambled Sobol hyperparameter sweep
The hyperparameter search subsystem SHALL provide an exponential learning-rate range test with divergence early stopping and a 3D scrambled Sobol quasi-random sweep over `log(lr)`, `log(1 - beta1)`, and `log(weight_decay)` writing per-trial and summary CSV traces.

#### Scenario: Reproducible Sobol sweep trial generation and CSV logging
- **WHEN** `sobol-sweep` runs `N` draws with a fixed seed and explicit or LR-range-inferred learning-rate bounds
- **THEN** it evaluates `N` reproducible `(lr, beta1, weight_decay)` trials using pupil-masked MSE and writes both per-trial step traces and a summary CSV ranking validation loss

### Requirement: Multi-device training and sweep portability
Training, validation, and hyperparameter sweeps MUST execute cleanly on `cpu`, `mps`, and single- or multi-GPU `cuda` devices without unconditional CUDA memory queries or hardcoded `cuda` device strings.

#### Scenario: Miniature CPU smoke execution of training and sweeps
- **WHEN** `train`, `lr-range`, or `sobol-sweep` is invoked on a machine without CUDA GPUs (`device="cpu"` or `device="mps"`)
- **THEN** the workflow completes parameter updates, logging, and checkpoint/CSV output without raising CUDA runtime errors
