# closedloop-psf-reconstructors Specification

## Purpose

Defines closed-loop multi-frame Shack-Hartmann wavefront sensor and deformable-mirror exposure encoding, on-axis J-band residual phase reconstruction, frame-order-invariant wide-field PSF query decoding, Fraunhofer optical consistency, and frozen-flow MultiMAE telemetry pretraining for Subaru/ULTIMATE post-processing.

## Requirements

### Requirement: Pupil-selective closed-loop telemetry tokenization
The exposure encoder SHALL tokenize `[B, T, 224, 224]` SHWFS frames in `electrons` (`32 x 32` subapertures of `7 x 7` pixels at `lambda_WFS = 700 nm`, `asinh`-compressed) strictly over the `A` illuminated subapertures whose `[256, 256]` pupil `8 x 8` tile has any amplitude `> 0`, paired with `[B, T, 702]` applied DM modal commands (`12` tokens/frame), `4` registers/frame, and optional `[B, N, F]` auxiliary streams at frame timestamps.

#### Scenario: Exact invariance to dark-subaperture detector perturbations
- **GIVEN** a `[256, 256]` static pupil with at least one completely dark `8 x 8` subaperture tile (`pupil == 0` throughout the tile)
- **WHEN** arbitrary electron offsets (`+500 electrons`) are added to the corresponding `7 x 7` SHWFS detector pixels across `[B, T, 224, 224]`
- **THEN** both encoded exposure representations and decoded phase and PSF outputs remain bitwise identical (`rtol=0, atol=0`)

#### Scenario: Asynchronous auxiliary telemetry ingestion at fractional frame positions
- **WHEN** an auxiliary telemetry stream of shape `[B, N, F]` with finite fractional frame positions `[B, N]` is supplied alongside `[B, T, 224, 224]` SHWFS frames and `[B, T, 702]` DM commands
- **THEN** each reading contributes one `dim`-dimensional context token scaled by its positive `float32` feature RMS and participates in cross-frame attention at its exact fractional timestamp

### Requirement: Uniformly conditioned alternating exposure encoding
The exposure encoder SHALL process tokens through `P` alternating `(frame-local, cross-frame)` attention pairs (`2*P` blocks, default `P=12`, `dim=144`, `6` heads) initialized uniformly (`layerscale_init=1e-4`, `trunc_normal(std=0.02)`, zero linear bias) with no mid-stack normalization, and SHALL apply symmetric `RMSNorm(dim)` exit normalization to `subapertures`, `commands`, and `context` under both `interleaved` and `omega` schedules.

#### Scenario: Alternating interleaved and register-only omega cross-frame schedules
- **WHEN** the encoder runs with `P=12` pairs in `interleaved` mode versus `omega` mode on `[B, T, 224, 224]` frames and `[B, T, 702]` commands
- **THEN** `interleaved` executes `12` full-exposure `[B, T*(A + 16) + N_ctx, dim]` cross-frame stages whereas `omega` executes register-only `[B, 4*T, dim]` cross-frame exchange at 1-based stages `(2, 6, 10)` while bypassing spot, command, and context tokens cleanly

#### Scenario: Symmetric initialization and exit normalization across all memory streams
- **WHEN** a freshly constructed exposure encoder encodes a finite batch with non-empty `subapertures`, `commands`, and `context`
- **THEN** all `2*P` blocks have `LayerScale` parameters initialized to `1e-4` (`atol=0`), no normalization is applied between pairs `P//2` and `P//2 + 1`, and `subapertures`, `commands`, and `context` each exit normalized by `RMSNorm(dim)` (`RMS` close to `1.0` for unit-scale weights within `atol=1e-5`)

### Requirement: On-axis residual phase reconstruction in J-band radians
The phase decoder SHALL project `[32, 32]` tiles of `8 x 8` `[256, 256]` pupil amplitudes on `[-1, 1]^2` into `1,024` queries and decode per-frame `[B, T, A, dim]` subaperture encodings via 2D-RoPE cross-attention (`default depth=3`) into `[B, T, 256, 256]` unwrapped on-axis residual phase maps in `rad` at `1250 nm`, preserving predicted piston on `pupil > 0` and masking `pupil <= 0` to `0.0`.

#### Scenario: Sub-subaperture obscuration geometry discrimination
- **GIVEN** two `[256, 256]` pupil calibrations whose top-left `8 x 8` tile has identical mean throughput (`1/64`) at distinct pixel positions `(0, 0)` versus `(0, 1)`
- **WHEN** pupil query embeddings are computed for both calibrations
- **THEN** the two top-left query vectors are distinct (`max abs diff > 0`)

#### Scenario: Illuminated piston passthrough and outside-pupil zero support
- **WHEN** the phase output head predicts a constant `1.5 rad` offset across the `[256, 256]` grid
- **THEN** decoded `phase_j_rad` equals `1.5 rad` (`atol=1e-6`) at every pixel with `pupil > 0` and `0.0` (`rtol=0, atol=0`) at every pixel with `pupil <= 0`

### Requirement: Frame-order-invariant wide-field PSF decoding
The PSF decoder SHALL map `[B, Q, 3]` `(x_arcsec, y_arcsec, wavelength_nm)` queries (`±10.5 arcsec` FoV, `1250 nm` / `2200 nm`) to `[B, Q, 128, 128]` step-mean stamps via `Pre-RMSNorm` + `QK-RMSNorm` + `LayerScale(1e-4)` (`mlp_ratio=4.0`) cross-attention and final `RMSNorm`, adding 2D pupil `[-1, 1]^2` Fourier and modality/slot embeddings to keys `K` only (`V` unshifted) before peak-zeroed `log1p` softmax (`>= float32`) times `sigmoid` crop flux.

#### Scenario: Exact frame-order permutation symmetry of integrated PSF predictions
- **GIVEN** an encoded exposure memory `(subapertures [B, T, A, dim], commands [B, T, 12, dim], patch_ids [B, T, A])` sharing one static pupil across `T` frames
- **WHEN** the same arbitrary permutation `pi` along the time axis `T` is applied simultaneously to `subapertures` and `commands` before calling the PSF decoder on `[B, Q, 3]` off-axis and on-axis queries
- **THEN** the predicted `[B, Q, 128, 128]` PSF stamps match the unpermuted predictions within `float32` reduction tolerance (`rtol=1e-5, atol=1e-6`) across any `T >= 1`

#### Scenario: Float32 gradient preservation at diffraction-limited peak contrast
- **GIVEN** flat pixel logits with extreme peak contrast `[[0.0, -20.0]]` in `float32` or `bfloat16`
- **WHEN** the spatial PSF softmax normalizer and its gradient with respect to the logits are evaluated
- **THEN** the gradient matches exact `float64` softmax derivatives `(p_0 * p_1, -p_0 * p_1)` within `rtol=1e-5` without underflowing to zero

### Requirement: Hybrid Muon and AdamW optimizer partitioning
Optimizer group construction SHALL assign hidden 2D `Linear` weight matrices inside all exposure-encoder blocks, phase-decoder blocks, and PSF-decoder cross-attention blocks to `Muon` (`match_rms_adamw`), and SHALL assign input/key/query embeddings, norms, LayerScale, registers, and phase/PSF output heads to `AdamW` without overlap or omission.

#### Scenario: Disjoint and complete parameter partitioning across encoder and both decoders
- **WHEN** optimizer parameter groups are constructed for the full exposure transformer
- **THEN** hidden 2D `Linear` weight matrices inside all encoder blocks, phase-decoder blocks, and PSF-decoder cross-attention blocks are assigned to `Muon`, while input/key/query embeddings, norms, LayerScale, registers, and phase/PSF output heads are assigned to `AdamW` with zero parameter overlap or omission

### Requirement: Fraunhofer on-axis propagation and physical conservation laws
The optical propagator SHALL map `[B, T, 256, 256]` J-band phase (`1250 nm` `rad`) and `[B]` `wavelength_nm` in `>= float32` to `[B, 128, 128]` step-mean intensities by scaling phase by `1250.0 / wavelength_nm`, evaluating a `512 x 512` 2D FFT of `pupil * exp(i * angle)` (`0.5 * lambda / D` Nyquist pixel scale), normalizing each frame's `512 x 512` intensity to unit sum before cropping `[192:320, 192:320]`, and averaging over `T`.

#### Scenario: Parseval unit-flux conservation and analytical pinhole diffraction limit
- **GIVEN** a single-pixel pinhole pupil on `[256, 256]` and arbitrary finite `[B, T, 256, 256]` phase maps at any positive wavelength `wavelength_nm`
- **WHEN** on-axis Fraunhofer propagation is evaluated with `fft_size=512` and `stamp=128`
- **THEN** every pixel of the `[B, 128, 128]` output equals `1 / 512^2` within `atol=1e-7` and total cropped stamp flux equals `128^2 / 512^2 = 1 / 16` within `atol=1e-7`

#### Scenario: Per-frame piston invariance and inverse-wavelength phase scaling
- **GIVEN** a `[B, T, 256, 256]` J-band phase sequence `phi_J` on an illuminated pupil
- **WHEN** arbitrary per-frame spatial constants `c_t` (`rad`) are added on `pupil > 0`, or when `(phi_J, wavelength_nm = 2200.0)` is compared against `(phi_J * (1250.0 / 2200.0), wavelength_nm = 1250.0)`
- **THEN** the propagated `[B, 128, 128]` intensities agree within `atol=1e-6`

### Requirement: Supervised phase/PSF loss guards and detached on-axis consistency
Supervised loss evaluation SHALL run in `float32`, automatically demean `target_phase` over `pupil > 0` per frame while keeping predicted piston in `phase_j_rad`, compute squared Hellinger shape distance (`eps=1e-12`) and crop-flux MSE while raising `ValueError` if any `target_stamp` has pixel `< 0` or stamp sum `> 1.0 + 1e-4`, and evaluate `(0, 0)` consistency (`atol=1e-6`) via Hellinger + crop-flux MSE with `propagated` detached by default.

#### Scenario: Target piston invariance alongside active predicted piston penalty
- **GIVEN** predicted `phase_j_rad` and ground-truth `target_phase` in `rad` at `1250 nm` over `pupil > 0`
- **WHEN** an arbitrary per-frame constant piston `delta_c` (`rad`) is added to `target_phase` on `pupil > 0`
- **THEN** the supervised phase MSE is unchanged within `atol=1e-6`, whereas adding `delta_c != 0` to predicted `phase_j_rad` against zero-mean `target_phase` strictly increases the phase loss by `(delta_c / phase_rms)^2` within `atol=1e-6`

#### Scenario: Fail-fast rejection of un-normalized n_frames-summed PSF targets
- **WHEN** `supervised_losses` receives a `target_stamp` whose `128 x 128` sum exceeds `1.0 + 1e-4` (such as an un-divided `100`-frame SPECULA PSF sum) or contains negative intensities
- **THEN** it raises a `ValueError` before computing shape or flux losses

#### Scenario: Detached default versus optical-backprop mode in on-axis consistency
- **GIVEN** a batch of queries containing on-axis coordinates within `|x|, |y| <= 1e-6 arcsec`
- **WHEN** `on_axis_consistency` is called with default `detach_propagated=True` versus `detach_propagated=False` and backpropagated alone
- **THEN** both modes return non-negative Hellinger shape plus crop-flux MSE, `detach_propagated=True` leaves `phase_decoder` parameter gradients None/zero while updating `psf_decoder`, and `detach_propagated=False` produces finite non-zero gradients in both `phase_decoder` and `psf_decoder`

### Requirement: Frozen-flow wind-tube MultiMAE pretraining and DM delay verification
Pretraining SHALL mask illuminated subapertures in frozen-flow tubes of `clamp(floor(2 * pitch_m / (cadence_s * v_max_mps) + 0.5), 1, T)` frames alongside Dirichlet-budgeted DM and auxiliary telemetry readings (`source_dropout` in `[0, 1]`) with zero hidden-value leakage into visible encodings, and the pretraining loader SHALL verify `time_ticks - dm_command_time_ticks == delay_steps * step_ticks` (`2,000,000 ns` = `2 ms` default) whenever `dm_command_time_ticks.npy` is present.

#### Scenario: Frozen-flow crossing-time tube scaling and zero hidden-target leakage
- **GIVEN** subaperture pitch `pitch_m > 0`, cadence `cadence_s > 0`, and maximum wind speed `v_max_mps >= 0`
- **WHEN** hidden spot pixels (`+100 electrons`) and hidden DM/auxiliary readings (`+100` units) are perturbed on the masked targets
- **THEN** tube length equals `T` for `v_max_mps == 0` and `clamp(floor(2 * pitch_m / (cadence_s * v_max_mps) + 0.5), 1, T)` for `v_max_mps > 0`, predictions on hidden targets remain bitwise identical (`rtol=0, atol=0`), and reconstruction losses strictly increase

#### Scenario: Rejection of zero-delay controller commands via command timestamps
- **GIVEN** an exposure directory containing `time_ticks.npy` at `2,000,000 ns` (`2 ms`) cadence and `dm_command_time_ticks.npy`
- **WHEN** `dm_command_time_ticks.npy` equals `time_ticks.npy` (`0`-step delay, matching `controller_commands.npy` instead of `1`-step delayed `dm_commands.npy`) or disagrees with the configured delay
- **THEN** exposure loading raises a `ValueError` before training starts
