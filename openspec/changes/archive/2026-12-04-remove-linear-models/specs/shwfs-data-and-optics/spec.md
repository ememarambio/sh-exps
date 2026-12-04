# Spec Delta

## ADDED Requirements

### Requirement: Standardized two-tuple WebDataset sample loading
Single-frame WebDataset loaders SHALL decode `frame.npy` (`uint16`, `[8*N_subap, 8*N_subap]` for `N_subap` in `{8, 16, 20, 32}`) and `phase.npy` (`float32`, `[1, 320, 320]` in `rad` at `lambda_WFS = 0.658 um`) directly inside the loader pipeline into `float32` 2-tuples `(frame, phase)` shaped `[B, 1, 8*N_subap, 8*N_subap]` and `[B, 1, 320, 320]`, ignoring extra shard keys and omitting standalone `decoding` or 3-tuple triplet interfaces.

#### Scenario: Pair loading across 2-field and legacy 3-field shards and rejection of 3-tuple transforms
- **GIVEN** WebDataset `.tar` shards containing `(frame.npy, phase.npy)` with or without an extra `signal_frame.npy` entry
- **WHEN** a training, validation, or evaluation loader reads the shard or `TupleTransform` is called on a non-2-tuple sample
- **THEN** the loader yields standardized `float32` 2-tuples `(frame, phase)` shaped `[B, 1, 8*N_subap, 8*N_subap]` and `[B, 1, 320, 320]` in `um` (`atol=1e-6`), `TupleTransform` raises `ValueError` on non-2-tuple inputs, and `ultimate_project.data` exposes no `decoding`, `decode_pair`, `decode_triplet`, or `build_linear_*` symbols

### Requirement: Per-loader detector-frame standardization
Single-frame WebDataset loaders MUST parse training-split mean and standard deviation (`std > 0`, in detector ADU/electrons) dynamically at loader construction time from a specified `wds_stats.txt` file and normalize detector frames via `(frame - mean) / std` in `float32` (`zero mean, unit variance` within `atol=1e-6` on matching statistics) without module-import-time global constants.

#### Scenario: Distinct dataset statistics across subaperture configurations
- **GIVEN** two `wds_stats.txt` files `Mean: <m1>, Std: <s1>` and `Mean: <m2>, Std: <s2>` with `(m1, s1) != (m2, s2)`
- **WHEN** two single-frame WebDataset loaders are constructed in the same Python process
- **THEN** each loader normalizes its detector frames via `(frame - mean) / std` in `float32` (`atol=1e-6`) using strictly its own `(mean, std)` values without cross-contamination

## REMOVED Requirements

### Requirement: Dual-schema WebDataset sample decoding
**Reason**: Standalone `data/decoding.py` and 3-field (`frame.npy`, `signal_frame.npy`, `phase.npy`) triplet decoding existed solely for the retired `noisetest` benchmark; 2-field `(frame.npy, phase.npy)` decoding is inlined into `data/loaders.py`.
**Migration**: Use `build_train_loader`, `build_epoch_train_loader`, `build_val_loader`, or `build_test_loader` for 2-tuple `(frame, phase)` shards, or checkout `spie2026-refactor` (`3ae6c85`) for 3-field triplet decoding.

### Requirement: Dynamic detector-frame standardization
**Reason**: Unstandardized `build_linear_calib_loader` and `build_linear_test_loader` pipelines are removed along with MAP linear reconstructors, leaving strictly standardized per-loader normalization (`Per-loader detector-frame standardization`).
**Migration**: Pass explicit `DatasetStats` (`wds_stats.txt`) to single-frame neural loaders, or checkout `spie2026-refactor` (`3ae6c85`) for unstandardized MAP loaders.
