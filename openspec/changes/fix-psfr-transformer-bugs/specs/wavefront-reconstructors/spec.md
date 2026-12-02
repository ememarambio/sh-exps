# Spec Delta

## MODIFIED Requirements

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

### Requirement: Strict checkpoint state-dict compatibility
Both `vit` and `unet` models MUST preserve exact parameter and persistent-buffer `state_dict` round-trip compatibility (`strict=True`) without serializing transient coordinate or frequency buffers, and `unet` MUST additionally load saved SPIE 2026 checkpoints with `strict=True`.

#### Scenario: Fresh state-dict strict round-trip without transient buffers
- **WHEN** `state_dict()` is exported from a `vit` or `unet` model and loaded into a freshly constructed instance of the same configuration with `strict=True`
- **THEN** all parameters and persistent buffers load with zero missing or unexpected keys, and transient rotary/Fourier coordinate buffers remain excluded from `state_dict()`

#### Scenario: Loading existing SPIE 2026 model checkpoints
- **WHEN** `load_state_dict(..., strict=True)` is called on a `unet` model using a `model` state dictionary saved by the SPIE 2026 training pipeline
- **THEN** all parameters and persistent buffers load with zero missing or unexpected keys
