# shwfs-data-and-optics Specification

## Purpose

Defines WebDataset shard decoding, dynamic detector-frame standardization, optical path difference unit conversion, Subaru pupil modeling, and Karhunen-Loeve modal basis generation for single-frame Shack-Hartmann wavefront sensing.

## Requirements

### Requirement: Dual-schema WebDataset sample decoding
The data pipeline SHALL decode single-frame Shack-Hartmann WebDataset samples containing `uint16` detector frames of shape `[8*N_subap, 8*N_subap]` for `N_subap` in `{8, 16, 20, 32}` and `float32` ground-truth phase maps of shape `[1, 320, 320]`, returning `float32` tensors shaped `[1, 8*N_subap, 8*N_subap]` and `[1, 320, 320]` for both 2-field (`frame.npy`, `phase.npy`) and 3-field (`frame.npy`, `signal_frame.npy`, `phase.npy`) shards.

#### Scenario: Standard pair decoding on 2-field and 3-field shards
- **WHEN** a training, validation, or RMSE/KL-variance loader reads either a 2-field shard (`frame.npy`, `phase.npy`) or a 3-field shard (`frame.npy`, `signal_frame.npy`, `phase.npy`)
- **THEN** the decoder yields a 2-tuple `(frame, phase)` of `float32` tensors shaped `[B, 1, 8*N_subap, 8*N_subap]` and `[B, 1, 320, 320]` without unpacking errors

#### Scenario: Triplet decoding for noise-decomposition evaluation
- **WHEN** the noise-test loader reads a 3-field shard containing `frame.npy`, `signal_frame.npy`, and `phase.npy`
- **THEN** the decoder yields a 3-tuple `(frame, signal_frame, phase)` with matching spatial shapes and preprocessing applied to both `frame` and `signal_frame`

#### Scenario: Missing signal-only frame during noise-test decoding
- **WHEN** the noise-test triplet decoder is invoked on a 2-field shard that lacks `signal_frame.npy`
- **THEN** the loader raises a descriptive error identifying that `signal_frame.npy` is required for `noisetest` evaluation

### Requirement: Dynamic detector-frame standardization
Deep-learning data loaders MUST parse training-split mean and standard deviation values dynamically at loader construction time from a specified statistics file rather than binding module-import-time global constants, while linear reconstructor loaders MUST preserve unstandardized detector counts in ADU/electrons.

#### Scenario: Distinct dataset statistics across subaperture configurations
- **WHEN** two deep-learning loaders are constructed in the same Python process with different `wds_stats.txt` files (`Mean: <m1>, Std: <s1>` and `Mean: <m2>, Std: <s2>`)
- **THEN** each loader normalizes its detector frames (`(frame - mean) / std`) using its own parsed `(mean, std)` values without cross-contamination

#### Scenario: Unstandardized frames for MAP linear calibration and inference
- **WHEN** a calibration or evaluation loader is constructed for `map_twcog` or `map_crlb`
- **THEN** detector frames (`frame` and `signal_frame`) are converted to `float32` without mean/std standardization while ground-truth phases are converted to OPD in micrometers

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
