# shwfs-data-and-optics Specification

## Purpose

Defines WebDataset shard decoding, dynamic detector-frame standardization, optical path difference unit conversion, Subaru pupil modeling, and Karhunen-Loeve modal basis generation for single-frame Shack-Hartmann wavefront sensing.

## Requirements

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

### Requirement: Radian-to-micron OPD target conversion
Sample target transforms MUST convert stored ground-truth phase values from radians at the effective Shack-Hartmann wavelength (`lambda_WFS = 0.658 um`) to optical path difference (OPD) in micrometers via `OPD_um = phase_rad * (0.658 / (2 * pi))` in `float32` precision.

#### Scenario: Phase target conversion from radians to micrometers
- **WHEN** a shard sample contains a ground-truth phase pixel of `2 * pi` radians at `0.658 um`
- **THEN** the decoded target tensor value at that pixel equals `0.658` micrometers within `float32` tolerance

### Requirement: Unified Subaru telescope pupil model and I/O
The optics subsystem SHALL provide a single canonical `320 x 320` `float32` Subaru `AO188+IRCS` pupil amplitude map (diameter `D = 7.92223 m`, secondary diameter `2.59767 m`, spider width `0.224 m`, angle `51.75 deg`, offset `1.278 m`, pixel pitch `7.92223 / 320 m`) supporting both deterministic analytic generation and `.npy` disk loading/saving.

#### Scenario: Consistent pupil mask across deep-learning and MAP workflows
- **WHEN** the pupil is loaded from a `.npy` file or generated analytically for training, evaluation, or KL-mode synthesis
- **THEN** the resulting `float32` tensor has shape `[320, 320]`, nonnegative finite values, and identical valid-pixel support (`pupil > 0`) across all reconstructors

### Requirement: Piston-free Karhunen-Loeve modal basis synthesis and caching
The optics subsystem SHALL synthesize up to 2,500 piston-free Karhunen-Loeve (KL) modes on the `320 x 320` pupil for von Karman turbulence (`r0 = 0.118 m` at `500 nm`, `L0 = 20 m`) via piston-projected `64 x 64` eigendecomposition in `float64`, Nystrom extension, discrete QR orthonormalization, and prior variance scaling to `um^2` at `0.658 um` on `cpu`, `mps`, or `cuda`, with optional disk caching.

#### Scenario: Discrete orthonormality and zero piston on the pupil
- **WHEN** `M` KL modes are synthesized on a target device (`cpu`, `mps`, or `cuda`)
- **THEN** the flattened pupil-support mode matrix `Q` satisfies `Q^T @ Q == I_M` within `float32` numerical tolerance, each mode has zero mean over illuminated pupil pixels, and outside-pupil pixels are zero

#### Scenario: Round-trip KL basis disk cache
- **WHEN** a KL cache path is supplied and already exists on disk
- **THEN** the subsystem loads the cached `kl_modes` (`[M, 320, 320]`) and `eigenvalues_um2` (`[M]`) directly onto the requested device without recomputing the covariance eigendecomposition
