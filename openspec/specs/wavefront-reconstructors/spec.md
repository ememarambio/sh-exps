# wavefront-reconstructors Specification

## Purpose

Defines the single-frame Shack-Hartmann wavefront reconstructor models (Vision Transformer, Deep Residual U-Net, and MAP linear reconstructors under TWCoG and CRLB noise covariances), outside-pupil masking, calibration caching, and checkpoint compatibility.

## Requirements

### Requirement: Vision Transformer wavefront reconstructor
The `vit` reconstructor SHALL encode `[B, 1, 8*N_subap, 8*N_subap]` SHWFS frames into `N_subap^2` `8x8` patch tokens with non-aliased 2D Fourier positional embeddings on `[-1, 1]^2` (`f = 0.5 * 2^k <= 0.25 * N_grid`, `sin`-only at `f == 0.25 * N_grid`) and 4 registers across 12 blocks (`dim=144`, 6 heads, RMSNorm, QK-norm, 2D RoPE, LayerScale, GELU MLP), decoding `[B, 1, 320, 320]` OPD maps in `um` via 3 cross-attention blocks masked to `0.0` where `pupil <= 0`.

#### Scenario: Forward pass and outside-pupil zero masking across subaperture grids
- **WHEN** the `vit` model runs a forward pass on an input batch of shape `[B, 1, 8*N_subap, 8*N_subap]` for any `N_subap` in `{8, 16, 20, 32}`
- **THEN** it returns a finite `float` tensor of shape `[B, 1, 320, 320]` in micrometers whose values at all pixels where `pupil <= 0` are identically `0.0`

#### Scenario: Default paper architecture depth and RoPE convention
- **WHEN** the `vit` model is constructed with default SPIE 2026 settings
- **THEN** it uses `embed_dim=144`, `encoder_depth=12`, `decoder_depth=3`, `num_heads=6`, `num_registers=4`, and 2D axial RoPE equivalent to inverse-frequency bases `10^4` for spatial tokens and `10^3` for virtual `2x2` register tokens

#### Scenario: Non-aliased full-aperture 2D Fourier basis across power-of-2 and non-power-of-2 grids
- **GIVEN** cell-center coordinates `x_j = -1 + (j + 0.5) * (2 / N_grid)` in `[-1, 1]` for any `N_grid` in `{8, 16, 20, 32, 256, 320}`
- **WHEN** 2D Fourier positional features are evaluated across the `N_grid x N_grid` grid
- **THEN** the fundamental band `f = 0.5` spans period `2.0` so no two distinct coordinates `(x, y)` share identical feature vectors (`min L2 distance > 1e-4`), every feature channel has strictly positive spatial variance (`var > 0.1`), and when `N_grid` is a power of 2 the exact Nyquist band `f = 0.25 * N_grid` emits the alternating checkerboard mode `sin(2*pi*f*x_j) = (-1)^j` within `atol=1e-6` without a zero-variance cosine channel

### Requirement: Deep Residual U-Net wavefront reconstructor
The `unet` reconstructor SHALL map `[B, 1, 8*N_subap, 8*N_subap]` SHWFS frames for `N_subap` in `{8, 16, 20, 32}` to `[B, 1, 320, 320]` OPD maps in `um` using a 4-stage symmetric residual GroupNorm+GELU encoder-decoder (default `base_ch=18`) and a subpixel PixelShuffle head (`r=5` for `8, 16, 32` with stride-2/stride-4 convs where needed; `r=2` for `20`), setting pixels outside `pupil > 0.1` to `0.0`.

#### Scenario: U-Net output shape and pupil masking across all four sampling cases
- **WHEN** the `unet` model (`base_ch=18`) processes `[B, 1, 8*N_subap, 8*N_subap]` inputs for `N_subap` in `{8, 16, 20, 32}` alongside the `320 x 320` pupil
- **THEN** it returns a `[B, 1, 320, 320]` OPD tensor in micrometers with all pixels outside `pupil > 0.1` equal to `0.0`

### Requirement: Strict checkpoint state-dict compatibility
Both `vit` and `unet` models MUST preserve exact parameter and persistent-buffer `state_dict` round-trip compatibility (`strict=True`) without serializing transient coordinate or frequency buffers, and `unet` MUST additionally load saved SPIE 2026 checkpoints with `strict=True`.

#### Scenario: Fresh state-dict strict round-trip without transient buffers
- **WHEN** `state_dict()` is exported from a `vit` or `unet` model and loaded into a freshly constructed instance of the same configuration with `strict=True`
- **THEN** all parameters and persistent buffers load with zero missing or unexpected keys, and transient rotary/Fourier coordinate buffers remain excluded from `state_dict()`

#### Scenario: Loading existing SPIE 2026 model checkpoints
- **WHEN** `load_state_dict(..., strict=True)` is called on a `unet` model using a `model` state dictionary saved by the SPIE 2026 training pipeline
- **THEN** all parameters and persistent buffers load with zero missing or unexpected keys

### Requirement: Thresholded weighted center-of-gravity slope estimation
The MAP slope estimator SHALL subtract per-subaperture border-pixel mean background, apply threshold `T_k = 3 * sigma_RON + 0.05 * max(I_sub)` with default `sigma_RON = 1.6 e-/pix`, weight intensities by a unit-flux multi-frame reference template `I_ref`, and output active-subaperture local centroid shifts `[B, N_valid, 2]` in pixels with default slope response `gamma_s = 1`.

#### Scenario: Active-subaperture slope extraction
- **WHEN** unstandardized detector frames of shape `[B, 8*N_subap, 8*N_subap]` or `[B, 1, 8*N_subap, 8*N_subap]` are passed to the calibrated TWCoG estimator
- **THEN** it returns finite `(dx, dy)` pixel displacements of shape `[B, N_valid, 2]` restricted to active subapertures without duplicate buffer registrations

### Requirement: Modal MAP linear reconstruction with TWCoG and CRLB covariances
The `map_twcog` and `map_crlb` reconstructors SHALL calibrate a `[2*N_valid, 1000]` interaction matrix `D` over up to 20,000 samples via chunked Weighted Least Squares and solve `(D^T C_eta^-1 D + C_a^-1) a = D^T C_eta^-1 s` per batch to output `[B, 1, 320, 320]` OPD maps in `um` on `cpu`, `mps`, or `cuda`, using analytical TWCoG covariance for `map_twcog` and Fisher CRLB covariance for `map_crlb`, with optional calibration caching.

#### Scenario: Batched MAP phase reconstruction on any supported device
- **WHEN** `map_twcog` or `map_crlb` evaluates a batch of detector frames on `cpu`, `mps`, or `cuda`
- **THEN** it returns modal coefficients `[B, 1000]` and reconstructed OPD maps `[B, 1, 320, 320]` in micrometers with outside-pupil pixels equal to `0.0`

#### Scenario: Cached MAP calibration reload
- **WHEN** a MAP calibration cache file containing the reference template and interaction matrix `D` is provided and exists on disk
- **THEN** `map_twcog` or `map_crlb` initializes directly from the cached tensors without iterating through the 20,000 calibration samples

### Requirement: Unified four-model selection and removal of legacy sparse prototype
The model registry SHALL expose exactly four single-frame reconstructor identifiers (`vit`, `unet`, `map_twcog`, `map_crlb`) and MUST NOT include the legacy sparse-query `SHViT` prototype or sparse-query fallback paths.

#### Scenario: Constructing each supported reconstructor by identifier
- **WHEN** a caller requests a model with identifier in `{vit, unet, map_twcog, map_crlb}`
- **THEN** the factory constructs the corresponding reconstructor with consistent `[B, 1, 320, 320]` OPD output semantics, and rejects unsupported model identifiers with a validation error
