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
The optics subsystem SHALL provide a canonical `float32` Subaru `AO188+IRCS` pupil amplitude map (`D = 7.92223 m`, secondary `2.59767 m`, spider width `0.224 m`, angle `51.75 deg`, offset `1.278 m`, default `320 x 320` or `npix x npix`), clamping `< 1e-7` analytic subtraction roundoff to `0.0`, defining binary illuminated support as `pupil > 1e-6`, and supporting `.npy` I/O.

#### Scenario: Consistent pupil mask across deep-learning and MAP workflows
- **WHEN** the pupil is loaded from a `.npy` file or generated analytically for training, evaluation, or KL-mode synthesis
- **THEN** the resulting `float32` tensor has shape `[npix, npix]` (`[320, 320]` default), nonnegative finite values with zero sub-`1e-7` subtraction-roundoff dust pixels, and identical valid-pixel support (`pupil > 1e-6`) across all reconstructors

#### Scenario: Physical Subaru secondary obscuration, asymmetric spiders, and active area fraction
- **GIVEN** an analytically generated Subaru `AO188+IRCS` pupil amplitude map at `npix in {256, 320}` (`D = 7.92223 m`, `D_sec = 2.59767 m`, `4` spiders of width `0.224 m` at `51.75 deg` and `1.278 m` mount offset)
- **WHEN** interior primary, central secondary, exterior primary, and `51.75 deg` spider-centerline coordinates are sampled
- **THEN** pixels strictly inside the secondary (`r < 0.96 * D_sec / 2`), strictly outside the primary (`r > 1.02 * D / 2`), and along all four `+-0.639 m`-offset `51.75 deg` spider centerlines equal `0.0` (`atol=0`), the normalized clear-aperture intensity fraction `mean(A^2) / (pi / 4)` lies in `[0.80, 0.85]` (`mean(A > 1e-6)` in `[0.660, 0.680]`), and `0` pixels satisfy `0 < A < 1e-7`

### Requirement: Piston-free Karhunen-Loeve modal basis synthesis and caching
The optics subsystem SHALL synthesize up to `2,500` piston-free KL modes on `[H, W]` (`pupil > 1e-6`) for von Karman turbulence (`r0 = 0.118 m` at `0.500 um`, `L0 = 20 m`) via `+0.5`-pixel-centered `low_res_n x low_res_n` `float64` eigendecomposition, Nystrom extension, QR orthonormalization, and achromatic `um^2` variance scaling (`0.500 um` reference) with `(pupil_sha256, low_res_n)`-validated disk caching.

#### Scenario: Discrete orthonormality and zero piston on the pupil
- **WHEN** `M` KL modes are synthesized on a target device (`cpu`, `mps`, or `cuda`)
- **THEN** the flattened pupil-support mode matrix `Q` over `pupil > 1e-6` satisfies `Q^T @ Q == I_M` within `float32` numerical tolerance (`atol=1e-5`), each mode has zero mean over illuminated pupil pixels (`atol=1e-6`), and pixels with `pupil <= 1e-6` equal `0.0` (`atol=0`)

#### Scenario: Analytical von Karman variance, Kolmogorov structure limit, achromatic OPD eigenvalues, and symmetric Nystrom alignment
- **GIVEN** von Karman covariance `cov_matrix(r, r0, L0)` and `build_kl_modes` evaluated on a centered circular `[64, 64]` pupil (`low_res_n = 16`, `D = 7.92223 m`, `r0 = 0.118 m` at `500 nm`) across `wavelength_um in {0.500, 0.658, 1.250, 2.200}` and large outer scale `L0 = 1e6 m`
- **WHEN** zero-lag covariance `C(0)`, small-lag phase structure function `2 * (C(0) - C(r))`, `eigenvalues_um2`, and Tip+Tilt modal power `kl[0]^2 + kl[1]^2` are evaluated
- **THEN** `C(0)` matches `(Gamma(11/6)*Gamma(5/6)/(2*pi^(8/3))) * ((24/5)*Gamma(6/5))^(5/6) * (L0/r0)^(5/3)` within `rtol=1e-11` and scales as `r0^(-5/3)` (`rtol=1e-11`), `2 * (C(0) - C(r))` matches `6.883877 * (r / r0)^(5/3)` for `0.01 m <= r <= 0.5 m` at `L0 = 1e6 m` (`rtol=2e-2`), `eigenvalues_um2` is invariant across `wavelength_um` (`rtol=1e-6`, zero `(0.658/0.500)^2` inflation), circular Tip+Tilt power `kl[0]^2 + kl[1]^2` is symmetric under `180 deg` inversion and `90 deg` rotation within `rtol=1e-3`, and off-diagonal Rayleigh residuals satisfy `||Q^T C_high Q - diag(Q^T C_high Q)||_F / ||Q^T C_high Q||_F < 0.05`

#### Scenario: Round-trip KL basis disk cache
- **WHEN** a KL cache path is saved for `(pupil_A, low_res_n=16)` and reloaded with matching parameters versus mismatched `low_res_n=32`, `r0`, `L0`, or a different `pupil_B` geometry
- **THEN** matching reloads return cached `kl_modes` and `eigenvalues_um2` directly onto the requested device without recomputing `eigh`, whereas any mismatch in `pupil` fingerprint, `low_res_n`, `r0`, `L0`, `diameter_m`, or missing cache metadata raises `ValueError`
