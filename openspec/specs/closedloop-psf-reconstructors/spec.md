# closedloop-psf-reconstructors Specification

## Purpose

Defines closed-loop multi-frame Shack-Hartmann wavefront sensor and deformable-mirror exposure encoding, on-axis J-band residual phase reconstruction, frame-order-invariant wide-field PSF query decoding, Fraunhofer optical consistency, and frozen-flow MultiMAE telemetry pretraining for Subaru/ULTIMATE post-processing.

## Requirements

### Requirement: Pupil-selective closed-loop telemetry tokenization
The exposure encoder SHALL tokenize `[B, T, 224, 224]` SHWFS frames in `electrons` (`32 x 32` subapertures of `7 x 7` pixels at `lambda_WFS = 700 nm`, `asinh`-compressed, Fourier positional gain `1.0`) strictly over the `A` illuminated subapertures whose `[256, 256]` pupil `8 x 8` tile has amplitude `> 0`, paired with per-mode `command_scale`-normalized `[B, T, 702]` applied DM commands (`12` tokens/frame), per-frame registers, and uniformly initialized `[B, N, F]` auxiliary telemetry.

#### Scenario: Exact invariance to dark-subaperture detector perturbations
- **GIVEN** a `[256, 256]` static pupil with at least one completely dark `8 x 8` subaperture tile (`pupil == 0` throughout the tile)
- **WHEN** arbitrary electron offsets (`+500 electrons`) are added to the corresponding `7 x 7` SHWFS detector pixels across `[B, T, 224, 224]`
- **THEN** both encoded exposure representations and decoded phase and PSF outputs remain bitwise identical (`rtol=0, atol=0`)

#### Scenario: Per-mode DM command_scale input normalization invariance
- **GIVEN** an exposure encoder and a positive finite `[modes]` `float32` `command_scale` buffer (defaulting to `1.0` and fitted to training-set per-mode DM RMS during pretraining or fresh supervised training)
- **WHEN** `[B, T, modes]` applied DM commands are multiplied per mode by `command_scale` and evaluated with `encoder.spatial.command_scale == command_scale` versus unscaled commands with unit `command_scale == 1.0`
- **THEN** encoded `subapertures` and `commands` memory tokens and decoded `phase_j_rad` and `psf` outputs match within `float32` division tolerance (`rtol=1e-6, atol=1e-6`, and bitwise `rtol=0, atol=0` for power-of-two scales or zeroed `--command-mode zero` inputs)

#### Scenario: Asynchronous auxiliary telemetry ingestion at fractional frame positions
- **WHEN** an auxiliary telemetry stream of shape `[B, N, F]` with finite fractional frame positions `[B, N]` is supplied alongside `[B, T, 224, 224]` SHWFS frames and `[B, T, 702]` DM commands
- **THEN** each reading contributes one `dim`-dimensional context token scaled by its positive `float32` feature RMS and participates in cross-frame attention at its exact fractional timestamp

#### Scenario: Step-0 unit spatial positional gain and uniform auxiliary projection initialization
- **WHEN** a fresh exposure encoder and auxiliary telemetry adapter are instantiated
- **THEN** the subaperture Fourier positional gain equals `1.0` (`atol=0`) so tokens carry `O(1)` spatial identity into time-only cross-frame attention stages from step 0, and every auxiliary telemetry linear projection has zero-initialized bias (`atol=0`) with truncated-normal (`std=0.02`) weights

### Requirement: Uniformly conditioned alternating exposure encoding
The exposure encoder SHALL process tokens through `P` alternating `(frame-local, cross-frame)` attention pairs (`2*P` blocks, default `P=12`, `dim=144`, `6` heads) initialized uniformly (`layerscale_init=1e-4`, `trunc_normal(std=0.02)`, zero linear bias) with no mid-stack normalization, and SHALL apply symmetric `RMSNorm(dim)` exit normalization to `subapertures`, `commands`, and `context` under both `interleaved` and `omega` schedules.

#### Scenario: Alternating interleaved and register-only omega cross-frame schedules
- **WHEN** the encoder runs with `P=12` pairs in `interleaved` mode versus `omega` mode on `[B, T, 224, 224]` frames and `[B, T, 702]` commands
- **THEN** `interleaved` executes `12` full-exposure `[B, T*(A + 16) + N_ctx, dim]` cross-frame stages whereas `omega` executes register-only `[B, 4*T, dim]` cross-frame exchange at 1-based stages `(2, 6, 10)` while bypassing spot, command, and context tokens cleanly

#### Scenario: Symmetric initialization and exit normalization across all memory streams
- **WHEN** a freshly constructed exposure encoder encodes a finite batch with non-empty `subapertures`, `commands`, and `context`
- **THEN** all `2*P` blocks have `LayerScale` parameters initialized to `1e-4` (`atol=0`), no normalization is applied between pairs `P//2` and `P//2 + 1`, and `subapertures`, `commands`, and `context` each exit normalized by `RMSNorm(dim)` (`RMS` close to `1.0` for unit-scale weights within `atol=1e-5`)

### Requirement: On-axis residual phase reconstruction in J-band radians
The phase decoder SHALL project `[32, 32]` tiles of `8 x 8` `[256, 256]` pupil amplitudes on `[-1, 1]^2` into `1,024` queries (unit `1.0` Fourier gain, `std=0.02` / zero-bias linear init) and decode `[B, T, A, dim]` subaperture encodings via 2D-RoPE cross-attention (`depth=3`) into `[B, T, 256, 256]` unwrapped on-axis residual phase in `rad` at `1250 nm`, preserving predicted piston on `pupil > 0` and masking `pupil <= 0` to `0.0`.

#### Scenario: Sub-subaperture obscuration geometry discrimination
- **GIVEN** two `[256, 256]` pupil calibrations whose top-left `8 x 8` tile has identical mean throughput (`1/64`) at distinct pixel positions `(0, 0)` versus `(0, 1)`
- **WHEN** pupil query embeddings are computed for both calibrations
- **THEN** the two top-left query vectors are distinct (`max abs diff > 0`)

#### Scenario: Illuminated piston passthrough and outside-pupil zero support
- **WHEN** the phase output head predicts a constant `1.5 rad` offset across the `[256, 256]` grid
- **THEN** decoded `phase_j_rad` equals `1.5 rad` (`atol=1e-6`) at every pixel with `pupil > 0` and `0.0` (`rtol=0, atol=0`) at every pixel with `pupil <= 0`

#### Scenario: Uniform zero-bias initialization and O(1) pupil query spatial gain
- **WHEN** a fresh on-axis phase decoder is instantiated
- **THEN** all linear layer biases across the pupil-patch projection, cross-attention blocks, and `8 x 8` phase output head equal `0.0` (`atol=0`), linear weights follow truncated-normal (`std=0.02`) initialization, and the pupil query Fourier positional gain equals `1.0` (`atol=0`) so uniform interior pupil tiles are spatially distinct from step 0

### Requirement: Frame-order-invariant wide-field PSF decoding
The PSF decoder SHALL map `[B, Q, 3]` `(x_arcsec, y_arcsec, wavelength_nm)` queries (deduplicating `(x, y)` under `veran_otf`) or `[B, Q, 2]` + 1D `SpectralFilter` queries to `[B, Q, 128, 128]` step-mean stamps (and stream weighted multi-window FoV cubes) via `psf_depth` (`3` default) `Pre-RMSNorm` + `QK-RMSNorm` + `LayerScale(1e-4)` fused SDPA cross-attention blocks over spot, DM, and context keys, defaulting to `pixel_softmax` with OTF + Matrix DTFT under `veran_otf`.

#### Scenario: Exact frame-order permutation symmetry of integrated PSF predictions
- **GIVEN** an encoded exposure memory `(subapertures [B, T, A, dim], commands [B, T, 12, dim], patch_ids [B, T, A])` sharing one static pupil across `T` frames under either default `psf_head="pixel_softmax"` or `psf_head="veran_otf"` (monochromatic `[B, Q, 3]`, polychromatic 1D `SpectralFilter`, and `accumulate_long_exposure_psf_cube`)
- **WHEN** the same arbitrary permutation `pi` along the time axis `T` is applied simultaneously to `subapertures` and `commands` before calling the PSF decoder, and `accumulate_long_exposure_psf_cube` streams consecutive `0.2 s` windows with per-window `(weight, zenith_angle_deg, parallactic_angle_deg)`
- **THEN** the predicted `[B, Q, 128, 128]` PSF stamps match the unpermuted predictions within `float32` reduction tolerance (`rtol=1e-5, atol=1e-6`) across any `T >= 1`, and streamed FoV cube accumulation matches explicit `float64` weighted window averaging within `atol=1e-6` in `O(1)` window memory

#### Scenario: Paired-coordinate deduplication parity and speedup on monochromatic J/K queries
- **GIVEN** an encoded exposure memory under `psf_head="veran_otf"` and `[B, 2*Q_f, 3]` paired `(x, y, 1250.0)` and `(x, y, 2200.0)` queries sharing `Q_f` distinct sky coordinates
- **WHEN** `psf_decoder(memory, paired_queries)` is compared against evaluating each single query row `[B, 1, 3]` independently
- **THEN** cross-attention (`K/V` hoisted once per block) and coherent phase synthesis execute strictly for `Q_f` unique sky coordinates per frame while decoded `[B, 2*Q_f, 128, 128]` stamps match single-row evaluations within `rtol=1e-5, atol=1e-6`

#### Scenario: Float32 gradient preservation at diffraction-limited peak contrast
- **GIVEN** flat pixel logits with extreme peak contrast `[[0.0, -20.0]]` in `float32` or `bfloat16`
- **WHEN** the spatial PSF softmax normalizer (`psf_spatial_softmax`, used by `psf_head="pixel_softmax"`) and its gradient with respect to the logits are evaluated
- **THEN** the gradient matches exact `float64` softmax derivatives `(p_0 * p_1, -p_0 * p_1)` within `rtol=1e-5` without underflowing to zero

#### Scenario: Active applied DM command conditioning and key-slot gradient flow
- **GIVEN** an encoded exposure memory with non-empty applied DM command tokens `[B, T, command_tokens, dim]` and finite science queries under both `psf_head="veran_otf"` and `psf_head="pixel_softmax"`
- **WHEN** `memory.commands` is perturbed while holding `memory.subapertures` and `memory.context` fixed, and a scalar PSF loss is backpropagated
- **THEN** predicted `[B, Q, 128, 128]` PSF stamps strictly change (`max abs diff > 0`) and the learned DM command key-slot embeddings receive finite non-zero gradients (`abs().max() > 0`)

### Requirement: Hybrid Muon and AdamW optimizer partitioning
Closed-loop optimizer setup SHALL route hidden 2D linear weights inside encoder, phase, PSF, and MultiMAE cross-attention blocks to `Muon` (`match_rms_adamw`), split remaining parameters into `AdamW` decay (non-block linear/conv weights) and zero-decay (norms, `LayerScale`, positional gains, biases, register/slot/type/query tokens) groups without overlap or omission, support per-pool `encoder_lr_scale` scaling, clip `Muon` and `AdamW` gradient norms independently, and persist states.

#### Scenario: Disjoint and complete parameter partitioning across encoder and both decoders
- **GIVEN** a closed-loop exposure transformer (`[B, T, 224, 224]` SHWFS frames in `electrons` at `700 nm`, `[B, T, 702]` DM commands, `[B, Q, 3]` queries in `arcsec, arcsec, nm`) with optional auxiliary telemetry streams
- **WHEN** exposure optimizer parameter groups are constructed with learning rate `lr` (`2e-4` default), weight decay `wd` (`0.05` default), and default `encoder_lr_scale = 1.0`
- **THEN** hidden 2D linear weights inside all encoder, phase-decoder, and PSF-decoder transformer blocks belong to `Muon` (`lr=lr, momentum=0.95, nesterov=True, weight_decay=wd, adjust_lr_fn="match_rms_adamw"`), non-block `2D` linear and `4D` `7 x 7` patch-convolution weights belong to `AdamW` group `0` (`lr=lr, betas=(0.9, 0.95), weight_decay=wd`), all `RMSNorm` gains, `LayerScale` gates, `0D` spatial positional gains (`1.0`), biases, and `3D`/`4D` broadcast register/slot/modality tokens belong to `AdamW` group `1` (`lr=lr, betas=(0.9, 0.95), weight_decay=0.0`), and the three sets partition all trainable parameters with zero overlap or omission

#### Scenario: Independent per-pool gradient norm clipping isolates readout spikes from encoder momentum
- **GIVEN** finite gradients on both `Muon` block matrices and `AdamW` readout parameters where `AdamW` readout gradients have Euclidean norm `50.0` and `Muon` block gradients have Euclidean norm `0.5`
- **WHEN** closed-loop gradient norm clipping executes with maximum norm `1.0` (`error_if_nonfinite=True`)
- **THEN** `AdamW` gradients are scaled to Euclidean norm `1.0` (`atol=1e-5`), `Muon` gradients remain un-attenuated at Euclidean norm `0.5` (`rtol=1e-6, atol=1e-6`), both pre-clip norms `(0.5, 50.0)` are returned, and any `NaN`/`Inf` gradient in either pool raises `RuntimeError` before stepping

#### Scenario: Disjoint and complete hybrid optimizer partitioning and resume state in MultiMAE pretraining
- **GIVEN** a MultiMAE pretrainer (including `702`-mode DM and optional auxiliary source heads) saved at an epoch boundary and resumed via `--resume`
- **WHEN** `--resume` loads a valid `2`-group `AdamW` + `Muon` checkpoint versus a legacy `1`-group `AdamW` checkpoint
- **THEN** valid checkpoints restore `Muon` and both `AdamW` (`decay` and `no_decay`) states cleanly with bitwise-continuous updates (`rtol=0, atol=0`), whereas checkpoints with missing hybrid keys or a `1`-group `AdamW` state raise `ValueError` before training starts

#### Scenario: Encoder learning-rate scaling and DDP-safe encoder freezing during transfer
- **GIVEN** an exposure transformer constructed with `encoder_lr_scale = 0.25` and `freeze_encoder_epochs = 1`
- **WHEN** epoch `0` executes a full forward/backward/step cycle under non-zero weight decay `wd = 0.05` and epoch `1` resumes scheduled updates at base rate `lr = 2e-4`
- **THEN** during epoch `0` all encoder parameters and momentum states remain bitwise unchanged (`rtol=0, atol=0`, including zero weight-decay shrinkage) while phase and PSF decoder parameters update, and during epoch `1` encoder `Muon` and `AdamW` groups step at `0.25 * lr = 5e-5` while decoder groups step at `2e-4` (`atol=1e-12`)

### Requirement: Fraunhofer on-axis propagation and physical conservation laws
The optical propagator SHALL reject non-2D, non-finite, negative, or all-zero `pupil` arrays and map `[B, T, 256, 256]` J-band phase (`1250 nm` `rad`) and `[B]` `wavelength_nm` (`>= float32`) to `[B, 128, 128]` step-mean stamps by scaling phase by `1250.0 / wavelength_nm`, evaluating a `512 x 512` 2D FFT of `pupil * exp(+i * angle)` (`0.5 * lambda / D`), `fftshift`-centering, normalizing full-grid intensity to unit sum before cropping `[192:320, 192:320]`, and averaging over `T`.

#### Scenario: Parseval unit-flux conservation and analytical pinhole diffraction limit
- **GIVEN** a single-pixel pinhole pupil on `[256, 256]` and arbitrary finite `[B, T, 256, 256]` phase maps at any positive wavelength `wavelength_nm`
- **WHEN** on-axis Fraunhofer propagation is evaluated with `fft_size=512` and `stamp=128`
- **THEN** every pixel of the `[B, 128, 128]` output equals `1 / 512^2` within `atol=1e-7` and total cropped stamp flux equals `128^2 / 512^2 = 1 / 16` within `atol=1e-7`

#### Scenario: Per-frame piston invariance and inverse-wavelength phase scaling
- **GIVEN** a `[B, T, 256, 256]` J-band phase sequence `phi_J` on an illuminated pupil
- **WHEN** arbitrary per-frame spatial constants `c_t` (`rad`) are added on `pupil > 0`, or when `(phi_J, wavelength_nm = 2200.0)` is compared against `(phi_J * (1250.0 / 2200.0), wavelength_nm = 1250.0)`
- **THEN** the propagated `[B, 128, 128]` intensities agree within `atol=1e-6`

#### Scenario: Fail-fast rejection of invalid or all-zero pupil arrays in standalone propagation
- **WHEN** standalone on-axis Fraunhofer propagation is called with a non-2D, non-finite, negative, or all-zero (`not (pupil > 0).any()`) pupil tensor
- **THEN** it raises a `ValueError` before performing FFT normalization instead of returning `NaN`

#### Scenario: Flat-wavefront circular and annular aperture Fraunhofer diffraction peak and Airy dark ring
- **GIVEN** a flat zero-phase wavefront (`phi_J == 0 rad`) on a `[256, 256]` circular aperture (`D = 256 px`) or annular aperture propagated with `fft_size=512` and `stamp=128`
- **WHEN** on-axis Fraunhofer propagation is evaluated at `1250 nm`
- **THEN** the intensity maximum occurs at stamp center `(row=64, col=64)`, the peak amplitude equals `(sum(A))^2 / (512^2 * sum(A^2))` within `rtol=1e-6`, and for the filled circular aperture the intensity averaged over exact discrete lattice radii `r = sqrt(dx^2 + dy^2)` reaches its first Airy dark ring minimum near `r = 2.44 px` (at `r = sqrt(5) approx 2.236 px`, satisfying `|r_min - 2.44| <= 0.35 px` and `I < 0.01 * I_peak`)

#### Scenario: Signed analytical linear tip and tilt focal displacement and K-band wavelength scaling
- **GIVEN** a `[256, 256]` circular aperture with linear J-band phase ramps `phi_x(y, x) = +2*pi*k_0*x/256` (`k_0 = +4` cycles across `x`) and `phi_y(y, x) = +2*pi*k_0*y/256` (`k_0 = +4` cycles across `y`), propagated with `fft_size=512` and `stamp=128`
- **WHEN** on-axis Fraunhofer propagation is evaluated at `1250 nm` (J-band) and `2200 nm` (K-band)
- **THEN** at `1250 nm` both the discrete peak and window centroid shift from `(row=64, col=64)` by `(+8.0, 0.0) px` in `(dx, dy)` for `phi_x` and `(0.0, +8.0) px` in `(dx, dy)` for `phi_y` (`atol=0.05 px`), and at `2200 nm` the signed window centroid scales by `1250 / 2200` (`+4.545 px`, `atol=0.10 px`, with discrete peak at the nearest integer bin `+5 px`, index `69`) along the matching axis without sign inversion or axis transpose

#### Scenario: Coherent Fraunhofer Strehl ratio matches the analytical Maréchal limit
- **GIVEN** a zero-mean phase aberration on an illuminated `[256, 256]` circular aperture with spatial RMS `sigma_phi = 0.15 rad` at `1250 nm` propagated with `fft_size=512` and `stamp=128`
- **WHEN** the coherent Strehl ratio `I_aberrated(64, 64) / I_flat(64, 64)` is computed
- **THEN** it matches `exp(-sigma_phi^2)` (`approx 0.97775`) within `atol=2e-3`

### Requirement: Supervised phase/PSF loss guards and detached on-axis consistency
PSF stamp normalization SHALL preserve step-averaged `[..., S, S]` cubes (`0 <= sum <= 1.0 + 1e-4`) at `1x` and divide `n_frames`-summed cubes (`sum > 1.0 + 1e-4`) by `n_frames`. Supervised losses SHALL run in `float32`, demean `target_phase` on `pupil > 0` while penalizing piston, compute unit-flux shape (`hellinger`, `mse`, `sg_chi2`, `poisson_kl`) and crop-flux MSE (rejecting `< 0` or sum `> 1.0 + 1e-4`), support Stage-2 Veran parity, and detach `(0, 0)` consistency by default.

#### Scenario: Target piston invariance alongside active predicted piston penalty
- **GIVEN** predicted `phase_j_rad` and ground-truth `target_phase` in `rad` at `1250 nm` over `pupil > 0`
- **WHEN** an arbitrary per-frame constant piston `delta_c` (`rad`) is added to `target_phase` on `pupil > 0`
- **THEN** the supervised phase MSE is unchanged within `atol=1e-6`, whereas adding `delta_c != 0` to predicted `phase_j_rad` against zero-mean `target_phase` strictly increases the phase loss by `(delta_c / phase_rms)^2` within `atol=1e-6`

#### Scenario: Fail-fast rejection of un-normalized n_frames-summed PSF targets
- **GIVEN** step-averaged `[..., 128, 128]` PSF stamps (`0 <= sum <= 1.0 + 1e-4`, including Subaru J/K stamps at `sum ~ 0.94..0.98` and the single-pixel pinhole Parseval limit `128^2 / 512^2 = 1 / 16 = 0.0625`), `n_frames`-summed cubes (`n_frames * F_crop > 1.0 + 1e-4` across `n_frames in {2, 100, 5000}`), and invalid stamps (negative pixels, non-finite values, or post-division `sum > 1.0 + 1e-4`)
- **WHEN** `normalize_psf_stamps` normalizes each cube in `float32` or `float64` and `supervised_losses` evaluates target stamps
- **THEN** already step-averaged cubes remain un-divided (`rtol=0, atol=0` in matching `float32`/`float64` precision), `n_frames`-summed cubes are divided uniformly across the entire tensor by `n_frames` (`rtol=1e-6, atol=1e-6`), and `normalize_psf_stamps` and `supervised_losses` raise `ValueError` on negative, non-finite, invalid-`n_frames`, or `sum > 1.0 + 1e-4` stamps before computing shape or flux losses

#### Scenario: Detached default versus optical-backprop mode in on-axis consistency
- **GIVEN** a batch of queries containing on-axis coordinates within `|x|, |y| <= 1e-6 arcsec` (monochromatic or 1D `SpectralFilter`)
- **WHEN** `on_axis_consistency` is called with default `detach_propagated=True` versus `detach_propagated=False` and backpropagated alone
- **THEN** both modes return non-negative shape plus crop-flux MSE, `detach_propagated=True` runs target propagation under `torch.no_grad()` leaving `phase_decoder` gradients None/zero while updating `psf_decoder`, and `detach_propagated=False` produces finite non-zero gradients in both `phase_decoder` and `psf_decoder`

#### Scenario: Unit-flux pixel MSE shape option preserves zero-gradient isolation from crop-flux head
- **GIVEN** finite `[B, Q, 128, 128]` predicted PSFs generated by `psf_spatial_softmax(image_logits) * sigmoid(flux_logit)` and valid step-mean target stamps (`0 < sum <= 1.0`)
- **WHEN** `shape_loss="mse"` is evaluated and backpropagated through the shape term alone (excluding `flux` MSE)
- **THEN** the shape term equals `mean_valid(sum_{y,x} (p_{yx} - q_{yx})^2)` in `float32` (`rtol=1e-6, atol=1e-7`) over unit-normalized distributions `p, q`, `image_logits` receives finite non-zero gradients, and `flux_logit` gradient is isolated to `float32` roundoff (`|dL/d(flux_logit)| <= 1e-6 * max|dL/d(image_logits)|`, and `atol=0` for exact dyadic fractions)

#### Scenario: Unbiased Bregman intensity shape losses and zero-pass Stage-2 phase parity locking
- **GIVEN** noisy/speckled short-exposure (`0.2 s`) PSF realizations drawn around a conditional mean PSF `E[I_w]` alongside `shape_loss` in `{"sg_chi2", "poisson_kl"}` versus `"hellinger"`, and a Stage-2 `veran_otf` training step with `veran_phase_anchor_weight > 0` and `veran_fov_smooth_weight > 0`
- **WHEN** the Bayes-optimal single-template prediction minimizing expected loss across realizations is optimized and Stage-2 supervised training executes
- **THEN** `"sg_chi2"` and `"poisson_kl"` recover unbiased conditional mean `E[I_w]` (eliminating `"hellinger"`'s downward halo variance shrinkage) with finite non-zero gradients across 6 decades of dynamic range, and Stage-2 parity locking anchors slot-0 `(0, 0)` coherent phase to zero-piston `residual_phase` plus Parseval mode-space FoV smoothness without executing extra decoder forward passes

### Requirement: Frozen-flow wind-tube MultiMAE pretraining and DM delay verification
Pretraining SHALL mask subapertures in `clamp(floor(2 * pitch_m / (cadence_s * v_max_mps) + 0.5), 1, T)` tubes with Dirichlet-budgeted DM/auxiliary masking (`source_dropout` in `[0, 1]`) and zero leakage, inject `K`-only `[-1, 1]^2` Fourier (`pos_gain=1.0`) and modality/slot key embeddings (`V` unshifted) while preserving 1D time RoPE (`t_q` vs `t_k`) and unit query `pos_gain`, and verify `time_ticks - dm_command_time_ticks == delay_steps * step_ticks` (`2 ms` default).

#### Scenario: Frozen-flow crossing-time tube scaling and zero hidden-target leakage
- **GIVEN** subaperture pitch `pitch_m > 0`, cadence `cadence_s > 0`, and maximum wind speed `v_max_mps >= 0`
- **WHEN** hidden spot pixels (`+100 electrons`) and hidden DM/auxiliary readings (`+100` units) are perturbed on the masked targets
- **THEN** tube length equals `T` for `v_max_mps == 0` and `clamp(floor(2 * pitch_m / (cadence_s * v_max_mps) + 0.5), 1, T)` for `v_max_mps > 0`, predictions on hidden targets remain bitwise identical (`rtol=0, atol=0`), and reconstruction losses strictly increase

#### Scenario: Rejection of zero-delay controller commands via command timestamps
- **GIVEN** an exposure directory containing `time_ticks.npy` at `2,000,000 ns` (`2 ms`) cadence and `dm_command_time_ticks.npy`
- **WHEN** `dm_command_time_ticks.npy` equals `time_ticks.npy` (`0`-step delay, matching `controller_commands.npy` instead of `1`-step delayed `dm_commands.npy`) or disagrees with the configured delay
- **THEN** exposure loading raises a `ValueError` before training starts

#### Scenario: K-only spatial and modality key conditioning with unshifted values and preserved 1D time RoPE
- **GIVEN** a MultiMAE pretrainer with visible subaperture, DM command, and optional auxiliary context keys alongside hidden spot and telemetry queries
- **WHEN** cross-attention key spatial/modality embeddings (`spot_type`, `command_key_ids`, `context_type`, and 2D pupil `FourierPosEmbed` indexed by `mask.visible` with `pos_gain == 1.0`, plus `query_position.pos_gain == 1.0`) are perturbed under normal weights versus with `q_proj.weight == 0` (uniform attention weights over all visible keys), or when key/query frame timestamps are shifted identically by a constant offset
- **THEN** perturbing key spatial/modality embeddings changes pretrainer predictions under normal weights (`max abs diff > 0`) while leaving cross-attention outputs invariant (`atol=1e-6`) when `q_proj.weight == 0` (proving values `V` remain unshifted), and shifting all query and key frame timestamps by a common integer offset leaves predictions invariant within `float32` tolerance (`atol=1e-5`)

#### Scenario: End-to-end miniature CPU CLI smoke execution of pretraining, profiling, and notebook checks
- **GIVEN** synthetic miniature SPECULA exposure directories on disk with valid `shwfs_frames.npy` (`electrons`), `dm_commands.npy`, `pupil.npy`, `time_ticks.npy` (`2,000,000 ns` cadence), and `1`-step delayed `dm_command_time_ticks.npy`
- **WHEN** `ultimate-project psfr pretrain` executes a 1-epoch CPU run followed by a `--resume` 2-epoch run, `ultimate-project psfr profile --cpu-smoke --steps 1 --consistency` executes, and `pytest` runs the `dev.py` notebook and `1, 3, 12`-pair schedule verification tests
- **THEN** every CLI and test exits cleanly (`0`) with finite losses, valid saved/resumed hybrid `Muon + AdamW` checkpoint artifacts (`optimizers={"muon", "adamw"}`), valid JSON profiler telemetry, passing physical smoke assertions, and no standalone `scripts/` directory remaining in the repository

### Requirement: Native ultimate_project package integration and state_dict parity
The closed-loop exposure transformer (`[B, T, 224, 224]` `700 nm` `electrons`, `[B, T, 702]` DM commands, 1D filter or `[B, Q, 3]` `±10.5 arcsec` queries -> `[B, Q, 128, 128]` PSFs and `[B, T, 256, 256]` `1250 nm` `rad` phase, default `psf_depth=3`), MultiMAE pretrainer, propagators, losses, SPECULA readers, and `Muon + AdamW` partitioners SHALL import without `marimo`, matching `dev.py` bitwise (`rtol=0, atol=0`) under matched `pixel_softmax` config (`MODEL_CHOICES == ("vit", "unet")`).

#### Scenario: Acyclic zero-marimo package imports and single-frame registry preservation
- **GIVEN** a Python process with `marimo` unavailable (`sys.modules["marimo"] = None`)
- **WHEN** `ultimate_project.models`, `ultimate_project.optics`, `ultimate_project.training`, and `ultimate_project.data` are imported in any order (`models` before `training` and `training` before `models`)
- **THEN** all imports succeed without circular or `marimo` import errors, `ultimate_project.models` exposes `PSFReconstructionTransformer`, `VeranFieldPSFDecoder`, `FieldPSFDecoder`, `ExposureConfig`, `ExposureMemory`, `TelemetryAdapter`, and `TubeMaskPretrainer`, `ultimate_project.optics` exposes `SpectralFilter` and `integrated_polychromatic_on_axis_psf`, and single-frame `MODEL_CHOICES` equals `("vit", "unet")`

#### Scenario: Exact state_dict and bitwise numerical parity with thin dev.py notebook
- **GIVEN** a fixed RNG seed and synthetic `[B, T, 28, 28]` `electrons`, `[B, T, M]` applied DM commands, `[32, 32]` calibrated pupil amplitude, and `[B, Q, 3]` `1250/2200 nm` field queries
- **WHEN** `PSFReconstructionTransformer` (`psf_head="pixel_softmax"`, matched explicit `ExposureConfig` fields) and `TubeMaskPretrainer` are instantiated via `ultimate_project.models` versus via the local `dev.py` notebook (when present) and evaluated on identical inputs
- **THEN** `state_dict()` key sets and tensor shapes match exactly, encoded memories, `phase_j_rad`, `psf` stamps, `512 x 512` Fraunhofer propagation outputs (preserving Parseval unit-flux conservation and piston invariance), and supervised/pretraining losses match bitwise (`rtol=0, atol=0`), `ExposureConfig()` defaults to `(encoder_pairs=12, dim=144, heads=6, phase_depth=3, psf_depth=3)`, and `1, 3, 12`-pair `interleaved` and `omega` attention schedule traces pass under `pytest`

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

### Requirement: Closed-loop architecture and telemetry ablation controls
The exposure model SHALL support configurable `psf_head` (`"pixel_softmax"` default with legacy checkpoint fallback, `"veran_otf"` OTF ablation), `psf_depth` (`3` default), `otf_frame_chunk` (`4` default), asymmetric `decoder_dim`, per-frame `num_registers` (`4` default), optional omission of direct PSF DM command keys (`psf_use_commands=False`), zeroed-command telemetry (`--command-mode zero`), and `poppy` Subaru pupil profiling in `psfr profile` (`788` subapertures at `256 x 256`).

#### Scenario: Asymmetric encoder-to-decoder cross-attention width and default bitwise parity
- **GIVEN** a default `ExposureConfig()` (`psf_head == "pixel_softmax"`, `psf_depth == 3`, `otf_frame_chunk == 4`), an asymmetric configuration `dim=24, decoder_dim=16, heads=2` under both `pixel_softmax` and `veran_otf` on miniature `[B, T, 28, 28]` SHWFS frames (`electrons`), `[B, T, M]` DM commands, `[32, 32]` pupil, and `[B, Q, 3]` `1250/2200 nm` queries, plus saved supervised checkpoints (including legacy checkpoints omitting `"psf_head"` and `"veran_otf"` checkpoints with custom Veran config fields)
- **WHEN** forward and backward passes execute, `partition_exposure_parameters` inspects trainable weights, and checkpoints are loaded for `--resume`, `--branch-from`, `psfr eval`, or `psfr probes`
- **THEN** fresh models default to `FieldPSFDecoder` (`psf_head="pixel_softmax"`, `3` `PSFQueryBlock`s), `psf_head="veran_otf"` constructs `VeranFieldPSFDecoder` (`3` `PSFQueryBlock`s, `< 24,048,000` parameters at `dim=256, decoder_dim=192`), `decoder_dim=16` routes `[16, 24]` cross-attention `k_proj`/`v_proj` matrices inside `psf_decoder.blocks` to `Muon`, optical readout linear matrices to `AdamW` decay, and norms/biases/query tokens to `AdamW` no-decay with zero overlap or omission and finite gradients across all parameters, and checkpoints omitting `"psf_head"` restore cleanly as `"pixel_softmax"` while `"veran_otf"` checkpoints inherit all saved Veran config settings on `--resume`, `--branch-from`, `psfr eval`, and `psfr probes`

#### Scenario: Direct PSF command-key exclusion leaves zero unused parameters and preserves command-mode zero slots
- **GIVEN** an exposure model with `psf_use_commands=False` alongside a model run under `--command-mode zero` (`psf_use_commands=True`) across both `veran_otf` and `pixel_softmax`
- **WHEN** a supervised loss is backpropagated on `psf_use_commands=False`, and `encode` runs under `--command-mode zero`
- **THEN** `psf_use_commands=False` omits `command_key_ids` from `state_dict()` so every trainable parameter receives a non-None gradient, while `--command-mode zero` feeds zeroed DM coefficients yet retains `[B, T, 12, dim]` command tokens and learned slot identities in both encoder and PSF decoder

#### Scenario: Configurable VGGT-Omega register count and poppy Subaru pupil profiling
- **GIVEN** an exposure configuration with `num_registers=16` (`4 x 4` virtual `10^3`-base 2D-RoPE grid) versus a legacy checkpoint config omitting `"num_registers"`, and `psfr profile` invoked with `--cpu-smoke` (`patch_grid = 4`, `32 x 32`) or full `patch_grid = 32` (`256 x 256` on Subaru `D = 7.92223 m`, `D_sec = 2.59767 m`, `51.75 deg` asymmetric `0.224 m` spiders)
- **WHEN** `omega` register attention is evaluated at `num_registers=16`, legacy checkpoint settings pass through `encoder_training_settings`, and `psfr profile` executes
- **THEN** `num_registers=16` produces `[S_reg, heads, 16*T, 16*T]` `float32` register attention rows summing to `1.0` (`atol=1e-6`), legacy checkpoint configs default `"num_registers"` to `4` without mismatch errors, and `psfr profile` constructs the Subaru AO188+IRCS pupil via `poppy` (`generate_subaru_pupil`), reporting `psf_head`, `psf_depth`, `num_registers`, and `illuminated_subapertures` (`788` at `patch_grid = 32`, `16` at `--cpu-smoke` `patch_grid = 4`) in JSON

### Requirement: Supervised exposure training, pretrained transfer, and checkpoint branching
Supervised `psfr train` SHALL fit and checkpoint training-set piston-free `phase_rms` (`1250 nm` `rad`), reject `sample_kind=='long_psf'` and shared train/val `exposure_dir` or `run_id`, draw `1` on-axis + `15` off-axis J/K pairs (`32` queries) per training visit, support `--pretrained-encoder` and `--branch-from` under WSD/DDP/`grad-accum`, and select `.best.pt` by canonical unweighted reference validation (`L_phase + L_hellinger + L_flux`) on a stratified panel.

#### Scenario: End-to-end supervised training with pretrained encoder transfer and .stable.pt consistency branching
- **GIVEN** miniature SPECULA train/val exposure directories or `.tar` shards (`2 ms` cadence, `1`-step DM lag, `residual_phase.npy` in `1250 nm` `rad`, either already step-averaged `0 < sum <= 1.0 + 1e-4` or `n_frames`-summed `psf_j.npy`/`psf_k.npy`, and `probe.npz` auxiliary telemetry) and a `psfr pretrain` checkpoint
- **WHEN** `psfr train` runs with `--pretrained-encoder` (preserving pretrained `encoder.spatial.command_scale` and `TelemetryAdapter` `target_scale`) under `--schedule wsd` to produce `<stem>.stable.pt` and `<stem>.best.pt`, and a second run invokes `--branch-from <stem>.stable.pt` with `--consistency-weight 0.1` into a new `--checkpoint`
- **THEN** step-averaged and `n_frames`-summed exports produce identical `1x` physical target stamps (`atol=1e-6`) aligned with `on_axis_consistency` and `veran_otf` crop flux, both runs complete with finite losses, bitwise-preserved pretrained `command_scale` and `target_scale` buffers, valid resumed `Muon` + 2-group `AdamW` states, detached on-axis consistency updates in the branched run, and `<stem>.best.pt` selected strictly by unweighted `L_phase + L_hellinger + L_flux`

#### Scenario: Fail-fast rejection of long_psf exposures and shared run_id splits in supervised training
- **GIVEN** a manifest containing an exposure with `meta.json` `sample_kind == "long_psf"` (`5,000` frames) or a `--val-manifest` sharing `meta.json` `run_id` with `train.csv`
- **WHEN** `psfr train` initializes
- **THEN** startup raises `ValueError` naming the offending `sample_kind` or shared `run_id` before allocating optimizer updates, while manifests omitting `max_wind_mps` load cleanly

### Requirement: Wing and super-Nyquist spatial-frequency wide-field PSF evaluation
Closed-loop `psfr eval` SHALL decode under `bfloat16` autocast with `float32`/`float64` CUDA/CPU reductions (`mps` -> CPU `float64`) across all `1,025` J/K fields (`1250/2200 nm`) to report piston-free phase RMS/piston (`rad`), flux/centroid (`mas`), radial `dex` (`<=2.44`, `<=16`, `>16 lam/D`), 2D zone Hellinger/ellipticity, radial MTF, DDP `--baseline-cache` (auto-healing stale double-divided caches), GT propagation, `O(P)` Chebyshev J/H/Ks metrics, and rank-0 ETA logs.

#### Scenario: Analytical sensitivity to super-Nyquist wing perturbations, radial MTF cutoff, and 2D wing ellipticity
- **GIVEN** synthetic step-mean J (`1250 nm`) and K (`2200 nm`) stamps on a `128 x 128` (`0.5 * lambda / D`, `D = 7.92223 m`) grid where candidate A perturbs only outer seeing wings at `r > 16 lambda/D` (`> 32 px`) by `+25%` (`0.0969 dex`) or stretches outer wings along `+x` (`e1 > 0`), and candidate B matches ground truth
- **WHEN** wing and spatial-frequency evaluation metrics are computed
- **THEN** candidate A's `super_nyquist_wings` radial `dex` error matches `log10(1.25)` (`atol=1e-4`) while `core` (`<=2.44 lam/D`) and `ao_control` (`2.44..16 lam/D`) radial `dex` errors remain `0.0` (`atol=1e-7`), anisotropic `+x` wing stretching strictly increases wing `e1` (`> 0`) and 2D `super_nyquist_wings` Hellinger error even if azimuthally rescaled, and radial MTF vanishes beyond `u = D / lambda` (`atol=1e-6`)

#### Scenario: Standalone ground-truth Fraunhofer propagation audit and stratified summary/NPZ output
- **GIVEN** miniature SPECULA exposures (both already step-averaged `.tar`/directory exports whose on-axis `field_ids == -1` J/K stamps equal `integrated_on_axis_psf(residual_phase)` at `n_frames = 100` and legacy `n_frames`-summed exports equal to `n_frames * integrated_on_axis_psf(residual_phase)`) alongside off-axis stamps across `[-10.5", +10.5"]^2` and distinct `meta.json` `run_id`s
- **WHEN** `psfr eval` runs both standalone with `--check-gt-propagation` (without `--checkpoint`) and with a trained `--checkpoint` (plus optional `--train-manifest` and optional `--filter-curve` at explicit detector `pixel_scale_mas` such as `52.77 mas/px`)
- **THEN** standalone `--check-gt-propagation` exits `0` on both step-averaged and `n_frames`-summed exports with near-zero on-axis `hellinger`, `flux_abs_error`, and `radial_dex_*` discrepancy (`atol=1e-6`, zero `+2.00 dex` or `1 / n_frames` scale offset), model evaluation writes `summary.json` and `metrics.npz` stratified by band (`J`, `K`), zone (`on_axis`, `off_axis`, `inner_field <= 7.5"`, `outer_field > 7.5"`), `campaign`, and `run_id` plus `polychromatic_on_axis` zero-shot broadband filter metrics (`J`: `1170..1330 nm`, unseen `H`: `1490..1780 nm`, `Ks`: `1990..2310 nm`, and any `--filter-curve`) evaluated with per-filter `StampGridGeometry` (`scale_lam_d = gamma_eff * pupil_px / fft_size`, `mtf_cutoff_u_norm = lam_eff / lam_min`) and reporting `1x`-consistent `strehl`, `fwhm_mas`, and `ee50_mas`, and omits raw prediction cubes unless `--save-predictions` is passed

#### Scenario: DDP-sharded mean-PSF baseline caching and rank-0 wide-field TensorBoard reporting
- **GIVEN** miniature indexed SPECULA `train.csv` and `val.csv` manifests (`[B, T, 224, 224]` `700 nm` SHWFS `electrons`, `[B, T, M]` `1`-step delayed DM commands in `nm` OPD, `1250 nm` `rad` `residual_phase`, and `128 x 128` `0.5 * lambda / D` J/K stamps across `±10.5 arcsec` on `D = 7.92223 m`), a saved supervised checkpoint, and a stale double-divided (`1 / 100`-scaled) `--baseline-cache` `.npz` file
- **WHEN** `psfr eval` executes on 1 process versus 2-rank `gloo` DDP with `--train-manifest train.csv --baseline-cache <cache.npz> --tb-logdir <tb_dir>`, reuses `--baseline-cache <cache.npz>` without `--train-manifest`, and encounters the stale double-divided cache both with and without `--train-manifest` (as well as mismatched pupil or field-catalog caches)
- **THEN** chunked baseline accumulation locks one `1x` vs `1 / n_frames` scale factor across all field chunks of each exposure matching full-cube loading (`rtol=0, atol=1e-12`), 1-rank and 2-rank DDP baseline, J/K wide-field, and `polychromatic_on_axis` J/H/Ks metrics match within `rtol=1e-6, atol=1e-7`, rank 0 flushes `[psfr eval] window k/N (XX.X%) | elapsed ... | ETA ...` progress lines to `stdout` (zero lines from non-zero DDP ranks), valid caches reuse `baseline_psf` without rescanning `train.csv`, stale double-divided caches are automatically recomputed and atomically overwritten when `--train-manifest` is supplied while raising `ValueError` when `--train-manifest` is omitted (alongside `ValueError` on pupil or field-catalog mismatch), and rank 0 logs finite `eval/*` scalars and `eval/widefield_wing_and_mtf` to TensorBoard

#### Scenario: Device-native float64 stamp reduction parity across CPU, MPS fallback, and CUDA plus O(P) Chebyshev ground-truth polychromatic parity
- **GIVEN** `[M, 128, 128]` predicted (`float32`) and step-mean target (`float64`) PSF stamps on Subaru (`D = 7.92223 m`, `16.27262` and `28.63981 mas/px`) spanning diffraction-limited Airy cores, off-center linear tip/tilt shifts (`+3.5 px`), and anisotropic outer halos (`r > 16 lam/D`), alongside a `[1, T, 256, 256]` `1250 nm` `rad` residual phase sequence with `> 0.6 rad` turbulent speckles plus tip/tilt queried through `11`-slice `J/H/Ks` and `200+`-slice narrowband/broadband `--filter-curve` tables
- **WHEN** stamp evaluation metrics run outside AMP autocast on `cpu`, `mps` (falling back to CPU `float64`), and `cuda` (when available) versus an explicit NumPy `float64` reference, and `psfr eval`'s `O(P)` Chebyshev ground-truth on-axis polychromatic synthesis is compared against exact `M`-slice Fraunhofer propagation
- **THEN** all scalar and 1D radial/MTF stamp metrics (`flux_abs_error`, `centroid_error_mas`, `radial_dex_*`, `hellinger_*`, iterative core-Gaussian centroids, core/wing `(e1, e2, r2)`, `mtf_rel_error`, and `mtf_beyond_cutoff_*`) match the NumPy `float64` reference within `rtol=1e-12, atol=1e-12` while returning `float64` NumPy arrays / Python `float` scalars, and `O(P)` Chebyshev `gt_poly_np` stamps match exact `M`-slice propagation within `atol=1e-5` (Hellinger `< 1e-6`, Parseval crop flux `<= 1.0 + 1e-5`, piston-invariant within `atol=1e-6`)

### Requirement: Default-on monotonic training history and WSD probe snapshots
Closed-loop `psfr pretrain` and `psfr train` SHALL write one rank-0 JSONL line per update in `<stem>.history.jsonl` (`global_step`, `epoch`, `lr`, `Muon`/`AdamW` norms, losses, post-step `LayerScale` RMS, epoch validation) retaining strictly `global_step < start_global_step` on `--resume`/`--branch-from`, and SHALL write `< 25 MB` total (`<= 1 MB`/file) post-step `<stem>.probes/` snapshots iff `--val-manifest` or `--probe-exposure` is given and `--no-probes` is false.

#### Scenario: Monotonic history retention and parent non-mutation across resume and branch-from
- **GIVEN** a supervised `psfr train` run on `SPECULA` exposures (`[B, T, 224, 224]` `electrons` at `700 nm`, `[B, T, 702]` `1`-step delayed DM commands in `nm` RMS wavefront OPD, `residual_phase` in `rad` at `1250 nm`, and `128 x 128` J/K stamps) with `--val-manifest` under `--schedule wsd` producing `<stem>.pt`, `<stem>.stable.pt`, `<stem>.history.jsonl`, and `<stem>.probes/`
- **WHEN** an interrupted run resumes via `--resume` and a second run branches via `--branch-from <stem>.stable.pt` (`--consistency-weight 0.1`) into `<branch>.pt`
- **THEN** `<stem>.history.jsonl` and `<branch>.history.jsonl` retain strictly records with `global_step < start_global_step` before appending new post-step updates (`epoch` validation folded onto epoch-closing updates) so every JSONL line has a unique strictly increasing `global_step` (`0, 1, ...`), post-step `LayerScale` RMS and `step_{s:06d}.npz` reflect weights immediately after update `s`, `<stem>.history.jsonl` and `<stem>.probes/` remain unmodified by `--branch-from`, and total `<stem>.probes/` size is `< 25 MB` (`<= 1 MB` per snapshot)

#### Scenario: WSD-aware probe cadence and CLI probe overrides
- **GIVEN** `psfr train` and `psfr pretrain` invocations across miniature `SPECULA` manifests
- **WHEN** training runs without `--val-manifest`/`--probe-exposure`, with `--val-manifest`, with `--probe-exposure <dir>`, and with `--val-manifest --no-probes`
- **THEN** omitting both `--val-manifest` and `--probe-exposure` (or passing `--no-probes`) writes zero `.probes/` files while still writing `<stem>.history.jsonl`, whereas `--val-manifest` probes `val_records[0]` (and `--probe-exposure <dir>` probes `<dir>`) across log-spaced warmup, sparse plateau, and dense WSD `1 - sqrt(t)` cooldown steps (`psfr train` saving `lam/D` `dex`, `u/(D/lam)` MTF, `float16` pupil phase `rad` slices, and `float32` linear PSF intensity panels preserving seeing halos below `2.98e-8` down to `eps = 1e-12`; `psfr pretrain` saving `float16` `sinh`-inverted `electrons` spots, `702`-mode DM `nm` OPD slices, and masked MSEs)

### Requirement: Memory-bounded query-sliced probe bundle export
The `psfr probes` workflow SHALL export a `< 100 MB` `probe_bundle/` on `cpu`, `mps`, or `cuda` without FFmpeg or Node in `--demo` or checkpoint mode, stacking `run_id`-matched `0.2 s` windows (`--max-stack-windows`, `--long-psf-dir`) in `O(1)` memory per window, storing all linear PSF stamp arrays in `float32`, and extracting `float32` query-sliced cross-attention (`<= 32` PSF queries, `<= 8` phase tiles), `omega` maps, PCA RGB tokens, and OTF slices without `[heads, N_all, N_all]`.

#### Scenario: Exact float32 query-sliced attention parity without full-exposure matrix materialization
- **GIVEN** a **PSF-Reconstruction Transformer** (`encoder_pairs >= 1`, under either default `psf_head="pixel_softmax"` or multi-token `psf_head="veran_otf"`) on an exposure with `T` frames, `A` illuminated subapertures (`32 x 32` grid on `D = 7.92223 m`), `num_registers >= 1` per-frame registers, and `12` DM command tokens per frame (`702` modes in `nm` RMS wavefront OPD)
- **WHEN** query-sliced attention extraction runs for `N_sel <= 32` PSF queries (`±10.5 arcsec`, `1250..2200 nm`), `N_sel <= 8` `8 x 8` pupil-tile phase queries, and up to `min(3, encoder_pairs)` register stages (`(2, 6, 10)` at `encoder_pairs = 12`)
- **THEN** extracted `float32` query-row attention probabilities sum to `1.0` (`atol=1e-6`, averaged across the `G_q^2 + 1` tokens of each queried field under `veran_otf` without redundant duplicate `psf_decoder(memory, queries)` invocation), match row slices of dense reference cross-attention within `rtol=1e-5, atol=1e-6`, produce `[S_reg, heads, num_registers*T, num_registers*T]` register maps, export physical wave-optics / filter-throughput chromatic raycast arrays (`fig04_query_raycast.npz`) and broadband `J/H/Ks` + `R_coh`/`R_uncert` OTF regime arrays (`fig08_polychromatic.npz`), and never allocate `[heads, N_all, N_all]`

#### Scenario: Demo preview seeding, O(1) multi-window long-exposure stacking, and progressive ablation export
- **GIVEN** either `--demo` mode (`50 x 0.2 s = 10.0 s` windows seeded from read-only `presentation/data/specula_insets.npz` when present or synthetic fallback) or checkpoint mode with one primary `--checkpoint` (including `<stem>.best.pt` or `<stem>.stable.pt` companions sharing `<stem>.history.jsonl` and `<stem>.probes/`), `W >= 1` consecutive `run_id`-matched `0.2 s` windows (up to `--max-stack-windows`, default `50`, with step-averaged or `n_frames`-summed `psf_j.npy`/`psf_k.npy`), and optional `--long-psf-dir` (step-averaged or `5,000`-frame summed `sample_kind="long_psf"`), `--omega-checkpoint`, `--zero-dm-checkpoint`, `--veran-otf-checkpoint`, `--pretrainer-checkpoint`, `--mse-run`, `--consistency-run`, and `--eval-metrics`
- **WHEN** `ultimate-project psfr probes` executes on `cpu`
- **THEN** total `probe_bundle/` size is `< 100 MB` with zero unread `.npz` keys across `fig01` through `fig08`, every linear PSF intensity array (`stack_psf_true_on_axis_j` and `stack_psf_pred_on_axis_j` in `fig01_exposure.npz`, `walk_psf_pred`, `walk_psf_true`, and `grid_psf_crop64` in `fig04_query_raycast.npz`, and `psf_true_bb`, `psf_veran_bb`, `psf_softmax_bb`, `psf_true_mono_h`, `psf_veran_mono_h` in `fig08_polychromatic.npz`) is stored as `float32` preserving positive halo intensities `< 2.98e-8` without `float16` subnormal underflow, multi-window stacking accumulates frame-weighted `I_hat_{1:k} = sum(N_w * I_hat_w) / sum(N_w)` sequentially in `O(1)` memory per window (matching `--long-psf-dir` stamps within `L1 <= 1e-5` when all `W` windows of that `run_id` are stacked, without `1 / 5000` scale drops), `fig04_query_raycast.npz` `walk_radial_true` is continuous across `(0, 0, 1250 nm)` between catalog FoV queries and Fraunhofer chromatic queries (`atol=1e-5`, zero `+2.00 dex` jump), `<stem>.best.pt` and `<stem>.stable.pt` paths resolve `<stem>.history.jsonl` and `<stem>.probes/` into multi-step `fig07_waterfall.npz` trajectories rather than a `1`-step stub, `--demo` sets `bundle_manifest.json["is_preview"] == true`, and single-checkpoint or multi-checkpoint ablation runs populate arrays cleanly

### Requirement: Journal-native multi-figure static and video rendering
The `psfr render-paper` workflow SHALL render all 8 **PSF-Reconstruction Transformer** figures (`fig01` through `fig08`) on CPU from `probe_bundle/` at `7.1 in` (`180 mm`) width as 300 DPI `.pdf` and `.png` twins plus even-pixel 20 fps `yuv420p` H.264 `.mp4` movies (with `.webp`/`.gif` fallback), preserving `D = 7.92223 m` optical scales, explicit physical units, locked editorial colors, and a `PREVIEW DATA` badge when `is_preview=true`.

#### Scenario: Seven-figure physical accuracy, dimensions, even-pixel video geometry, and fallback
- **GIVEN** a `probe_bundle/` generated in `--demo` or checkpoint mode
- **WHEN** `ultimate-project psfr render-paper` runs with `imageio-ffmpeg` available and when `imageio-ffmpeg` is unavailable
- **THEN** all 8 figure stems (`fig01_exposure_cinema` through `fig07_wsd_frequency_waterfall` plus `fig08_polychromatic_filter_otf`) emit `7.1 in`-wide (`2130 px` at `300 DPI`) `.pdf` (`Type 42` fonts) and `.png` twins plus even-dimension (`W % 2 == 0, H % 2 == 0`) `20 fps` `.mp4` animations (or `.webp`/`.gif` fallback without `imageio-ffmpeg`), every figure calls the neural model **PSF-Reconstruction Transformer** (never calling the model `SPECULA`), labels DM commands in `nm` RMS wavefront OPD, SHWFS in `electrons` at `700 nm`, phase in `rad` at `1250 nm`, filter throughput `T(lambda)` vs `nm`, and angles/frequencies in `arcsec`, `mas`, `lam/D`, `dex`, and `u/(D/lam)`, displays `"PREVIEW DATA"` iff `is_preview == true` (and `"UNTRAINED READOUT"` in `fig06` when `not is_preview and not has_pretrained_readout`), locks stationary walk-wide radial `log10 I` and MTF y-axis limits across all animation frames of `fig04_query_raycast_chromatic` without per-frame vertical autoscale jumps, bounds `fig07_wsd_frequency_waterfall`'s relative MTF error panel strictly by the physical `u <= D / lambda` passband without out-of-band zero-division y-axis blowup, renders broadband `J/H/Ks` filter-throughput synthesis, radial chromatic speckle streaking, and `R_coh` vs `R_uncert` Bayesian OTF decomposition across the FoV in `fig08_polychromatic_filter_otf`, verifies `core <= 2.44 lam/D`, `ao_control <= 16 lam/D`, `super_nyquist_wings > 16 lam/D`, and `MTF == 0` for `u > D / lambda`, and recovers cumulative `0.2 -> 10.0 s` `Δmag = 4.5` companion `SNR(T)` improvement in `fig05_science_subtraction`

### Requirement: Interactive digital paper web companion delivery
The standalone Vite + Vue 3 web companion in `paper_companion/` SHALL consume compact JSON and PNG/WebP assets exported by `psfr render-paper` to present a scrollable interactive article on the **PSF-Reconstruction Transformer** (never naming the model `SPECULA`), providing a `Light Editorial <-> Dark Observatory` theme toggle, a `PREVIEW DATA` badge when `is_preview=true`, and interactive controls across all 8 closed-loop adaptive-optics visualizations.

#### Scenario: Production Vite build and interactive 7-figure companion asset contract
- **GIVEN** companion JSON and image assets exported by `psfr render-paper --companion-dir` into `paper_companion/public/bundle`
- **WHEN** `npm run build` executes inside `paper_companion/` (when present) and `render-paper --companion-dir` exports bundle JSONs
- **THEN** `fig01.json` through `fig08.json` are emitted with valid schema keys (including broadband `J/H/Ks` filter throughput curves, polychromatic stamps, and `R_coh` vs `R_uncert` OTF panels in `fig08.json`), and when `paper_companion/` is present `npm run build` compiles with exit code `0`, exposing interactive controls across all 8 figures, Light Editorial and Dark Observatory theme switching, and `"PREVIEW DATA"` surfacing when `is_preview == true`

### Requirement: Zero-untar sharded SPECULA observation indexing and byte-offset loading
The `psfr index` workflow SHALL scan completed SPECULA observation trees without untarring to emit canonical `80/10/10` stratified `train.csv`, `val.csv`, and `test.csv` manifests plus `obs_stats_and_offsets.npz` with `.tar` byte offsets, `max_wind_mps`, and per-observation phase/DM sums of squares, and closed-loop loaders SHALL slice `.tar` windows and `long_exposures` via `memmap` alongside loose directories while rejecting `sample_kind=='long_psf'` in `psfr pretrain`.

#### Scenario: Stratified 80/10/10 indexing and exact bitwise parity between sharded tar and unpacked directories
- **GIVEN** synthetic `reference_profile` (`(profile, zenith, wind_scale)` cells) and `intermediate_profile` observation trees containing `DATASET_COMPLETE`, `observation.json` (`wind_speed_m_s`), `dataset/dataset.json` (`run_id`, uncompressed `data-*.tar` shards with `<f8` `shwfs_frames.npy` in `electrons`, `<f8` `1`-step delayed `dm_commands.npy`, `<f8` `[256, 256]` `pupil.npy`, `<f4` `residual_phase.npy` in `1250 nm` `rad`, and `<f4` `[1025, 128, 128]` `psf_j.npy`/`psf_k.npy`), and `dataset/long_exposures/data-000000.tar` (`sample_kind == "long_psf"`, `5,000` frames)
- **WHEN** `ultimate-project psfr index` generates `train.csv`, `val.csv`, `test.csv`, and `obs_stats_and_offsets.npz`, and `psfr pretrain`, `psfr train`, `psfr eval`, and `psfr probes --long-psf-dir` load from the indexed `.tar` manifests versus unpacked per-window directories
- **THEN** `train.csv`, `val.csv`, and `test.csv` have strictly disjoint `run_id`s stratified `80/10/10` across both campaigns with `max_wind_mps == max(wind_speed_m_s)` (`atol=1e-7`), precomputed `phase_rms` (`1250 nm` `rad`) and `702`-mode DM RMS scales match full-scan `float64` reductions within `rtol=1e-6, atol=1e-7` without rescanning `.tar` payloads at training startup, loaded `[1, T, 224, 224]` frames, `[1, T, 702]` commands, `[1, T, 256, 256]` phases, `32`-query PSF slices, and `long_psf` stacked references match unpacked directory loads bitwise (`rtol=0, atol=0`) with zero extracted `.tar` copies on disk, and `psfr pretrain` raises `ValueError` if given a `sample_kind == "long_psf"` record

### Requirement: Multi-worker exposure prefetching, validation subsampling, and campaign stratification
Closed-loop training and `psfr eval` SHALL prefetch zero-untar exposures (using single-FD sequential byte-offset reads for full-window `.tar` slices) via a `/dev/shm`-free `DataLoader` with `--num-workers` (default `2` on CUDA with `pin_memory=True`, `0` on CPU/MPS), keep MultiMAE masks and `32`-query draws deterministic per `(seed, epoch, sample_index)`, propagate DDP shard errors cleanly, support `--val-windows-per-obs`, and stratify `psfr eval` by `campaign`.

#### Scenario: Worker-count bitwise determinism, per-run_id validation subsampling, and campaign summary stratification
- **GIVEN** an indexed multi-observation `.tar` training manifest and a held-out validation manifest containing multiple `0.2 s` windows per `run_id` across `reference_profile` and `intermediate_profile` campaigns
- **WHEN** `psfr train` and `psfr pretrain` execute from identical seeds with `--num-workers 0` versus `--num-workers 2` and `--val-windows-per-obs 2`, and `psfr eval` evaluates the held-out manifest with `--num-workers 0` versus `--num-workers 2` (under both `pixel_softmax` and `veran_otf` checkpoints as well as standalone `--check-gt-propagation`)
- **THEN** `--num-workers 0` and `--num-workers 2` draw identical per-visit `(1 on-axis + 15 off-axis)` `32`-query field indices and MultiMAE wind-tube masks in training (`rtol=1e-6, atol=1e-6`) and produce identical `psfr eval` `summary.json` and `metrics.npz` outputs across worker counts (`rtol=0, atol=1e-12`) without allocating `/dev/shm` shared-memory segments in worker processes, `--val-windows-per-obs 2` deterministically evaluates `2` evenly spaced windows from every validation `run_id` (recording the setting in checkpoints), and `psfr eval` writes `by_campaign` metrics for `reference_profile` and `intermediate_profile` in `summary.json`

#### Scenario: Single-FD sequential zero-untar evaluation window reads and DDP worker error propagation
- **GIVEN** an `obs_stats_and_offsets.npz`-indexed `.tar` evaluation manifest (`shwfs_frames.npy` in `700 nm` `electrons`, `1`-step delayed `dm_commands.npy` in `nm` OPD, `1250 nm` `rad` `residual_phase.npy`, `[1025, 128, 128]` `psf_j.npy`/`psf_k.npy`, `time_ticks.npy`, `dm_command_time_ticks.npy`, and `meta.json`) alongside unpacked per-window directories and a corrupted shard entry on a non-zero DDP rank
- **WHEN** `psfr eval` loads each indexed `.tar` window and when `2`-rank `gloo` DDP encounters a validation `ValueError` on rank `1`
- **THEN** full-window `.tar` loading opens the shard file descriptor at most once per window (parsing `meta.json` and `time_ticks.npy` once per window) while matching unpacked directory arrays bitwise (`rtol=0, atol=0`), and rank `1`'s shard error is gathered and raised cleanly as `ValueError` across all DDP ranks without hanging collective barriers

### Requirement: Mid-epoch checkpointing, preemption signal recovery, and max-steps WSD horizons
Closed-loop `psfr pretrain` and `psfr train` SHALL support `--save-every-steps`, `SIGUSR1`/`SIGTERM` checkpointing, `--max-steps` WSD horizons, periodic `--val-every-steps` (`bfloat16` autocast with `float32` reductions), `--sobol-summary` top-1 `(lr, beta1, weight_decay)` loading, idempotent exit-`0` `--resume` at `global_step == total_updates`, and cross-GPU `world_size * grad_accum`-invariant mid-epoch `--resume`.

#### Scenario: Exact mid-epoch resume parity, signal-triggered checkpoint save, and max-steps WSD trajectory
- **GIVEN** a supervised or MultiMAE closed-loop run with `--max-steps 6`, `--grad-accum 2`, and `--save-every-steps 2` on miniature SPECULA exposures
- **WHEN** Run A executes all `6` updates uninterrupted (saving `.stable.pt` prior to cooldown step `4`), while Run B stops after step `2` (or receives `SIGUSR1` during step `3`, completing that update, writing `<stem>.pt` with `window_cursor` and `global_step`, and exiting `0`) and finishes via `--resume`
- **THEN** Run B skips completed microstep windows in the active epoch without rescanning `residual_phase.npy` on disk, writes strictly monotonic `0..5` `global_step` records in `<stem>.history.jsonl`, matches Run A's final model weights, `Muon`/`AdamW` states, and scheduled WSD learning rates (`5%` warmup, `75%` plateau, `20%` `1 - sqrt(t)` cooldown over `total_updates = 6`) within `rtol=0, atol=0` on CPU, and saves `<stem>.stable.pt` at identical step `4`

#### Scenario: Pretraining mid-epoch validation, Sobol top-1 resolution, and idempotent completed-horizon resume
- **GIVEN** miniature indexed SPECULA `train.csv` and `val.csv` manifests (`700 nm` `electrons`, `1`-step delayed DM commands in `nm` OPD, `2 ms` cadence), a `psfr_sobol_summary.csv` containing ranked healthy and diverged trials, and an all-diverged `psfr_sobol_summary.csv`
- **WHEN** `psfr pretrain` runs with `--sobol-summary <csv> --val-every-steps 2 --max-steps 4` (with and without explicit `--lr` override), then is re-invoked with `--resume --max-steps 4` after completing all `4` updates, and is also invoked with the all-diverged Sobol CSV
- **THEN** `--sobol-summary` resolves the top-1 non-diverged finite `val_loss` row's `(lr, beta1, weight_decay)` while honoring any explicit `--lr`/`--beta1`/`--weight-decay` CLI override (and raises `ValueError` on the all-diverged CSV), `--val-every-steps 2` validates at mid-epoch update `2` and horizon-end update `4` without duplicating epoch-closing validation (updating `<stem>.best.pt`, `<stem>.history.jsonl`, and TensorBoard `val/*`), and `--resume --max-steps 4` on the completed checkpoint exits `0` without mutating `<stem>.pt`, `<stem>.best.pt`, `<stem>.stable.pt`, `<stem>.history.jsonl`, `<stem>.probes/`, or `--tb-logdir`

#### Scenario: Supervised mid-epoch validation, Sobol hand-off, idempotent horizon resume, and cross-GPU world_size resume parity
- **GIVEN** miniature indexed SPECULA `train.csv` and `val.csv` manifests (`700 nm` `electrons`, `1`-step delayed DM commands in `nm` OPD, `1250 nm` `rad` `residual_phase`, and `128 x 128` J/K PSFs) and a ranked `psfr_sobol_summary.csv`
- **WHEN** `psfr train` runs `--sobol-summary <csv> --encoder-lr-scale 0.3 --val-every-steps 2 --max-steps 4`, is re-invoked with `--resume --max-steps 4` at completion, and when a mid-epoch checkpoint saved at step `1` on `1` process (`--grad-accum 4`, `effective_batch = 4`) is resumed to step `2` across `2`-rank `gloo` DDP (`--grad-accum 2`, `effective_batch = 4`) versus an uninterrupted `1`-process (`--grad-accum 4`) reference run
- **THEN** `psfr train --sobol-summary` resolves top-1 `(lr, beta1, weight_decay)` with explicit CLI override precedence while scaling encoder groups by `0.3`, `--val-every-steps 2` updates `<stem>.best.pt`, `<stem>.history.jsonl`, and TensorBoard `val/*` at step `2` and step `4` without duplicate validation, `--resume` at `global_step == total_updates` exits `0` without mutating any artifact, and the `1`-rank (`GA=4`) -> `2`-rank (`GA=2`) resumed checkpoint consumes identical exposures and field queries to match the uninterrupted reference weights within `float32` reduction tolerance (`rtol=1e-5, atol=1e-6`) while rejecting mismatched `effective_batch` with `ValueError`

### Requirement: Closed-loop exponential LR finder and Slurm-array Sobol hyperparameter sweep
Closed-loop optimizers SHALL accept `--beta1` (`0.9`) and `--muon-momentum` (`0.95`). `psfr lr-range` (`--lr-beta 0.90`) SHALL sweep `--objective {supervised,pretrain}` (or refresh CSVs via `--recompute-only`), logging losses and `Muon`/`AdamW` norms and bracketing `[lr_low, lr_high]` from zero-phase `log(lr)` steepest descent to valley knee. `psfr sobol-sweep` SHALL run 3D scrambled Sobol `(lr, beta1, weight_decay)` trials with `--trial-index`, DDP, and divergence stopping.

#### Scenario: Closed-loop LR-range suggestion and reproducible single-trial vs all-trial Sobol sweep execution
- **GIVEN** miniature indexed SPECULA `train.csv` and `val.csv` manifests (`[B, T, 224, 224]` `electrons` at `700 nm`, `1`-step delayed DM commands, `1250 nm` `rad` phase, and `128 x 128` J/K PSFs)
- **WHEN** `ultimate-project psfr lr-range` runs for both `--objective supervised` and `--objective pretrain`, and `ultimate-project psfr sobol-sweep` runs `--qr-draws 4` across all trials versus single-trial `--trial-index 2`
- **THEN** `psfr lr-range` writes step CSV logs containing `step`, `lr`, smoothed/raw total and per-term losses, `muon_grad_norm`, and `adamw_grad_norm` plus a JSON/CSV suggested `[lr_low, lr_high]` window, `psfr sobol-sweep --trial-index 2` evaluates the exact same deterministic `(lr, beta1, weight_decay)` draw and trace CSV (`trial_0002.csv` + per-trial summary) as trial `2` of the full sweep without overwriting sibling array trials, and `psfr train`/`psfr pretrain` propagate `--beta1` into `AdamW` `betas=(beta1, 0.95)` and `--muon-momentum` into `Muon`

#### Scenario: Plateau-invariant steepest-descent-to-knee window estimation and manifest-free CSV recomputation
- **GIVEN** a `200`-step closed-loop MultiMAE LR-range CSV (`1e-6` to `3e-2`, `[B, T, 224, 224]` `700 nm` SHWFS `electrons` and `[B, T, 702]` `1`-step delayed DM commands in `nm` RMS wavefront OPD at `2 ms` cadence on Subaru `D = 7.92223 m`) whose raw loss follows an analytical sigmoid transition from `4.64` (`asinh(electrons)` spot background `3.54` plus unit-variance normalized DM `1.10`) with steepest descent centered at `lr_0 = 6e-4` down to a flat high-LR shelf `2.30` across `[2e-3, 3e-2]` originally recorded under `--lr-beta 0.98`
- **WHEN** `ultimate-project psfr lr-range --recompute-only --outdir <dir>` executes on CPU without a training manifest (using default `--lr-beta 0.90`), and when the loss trajectory is positively affine-rescaled (`a * L(lr) + b` with `a > 0`) or its flat high-LR shelf is extended from `3e-2` to `1e-1`
- **THEN** `--recompute-only` exits `0` without GPU or manifest allocation, rewrites `smooth_train_loss` with `beta = 0.90` (`atol=1e-7`) while preserving all per-term (`spots_loss`, `dm_loss`) and `muon_grad_norm`/`adamw_grad_norm` columns, emits `lr_low <= 6e-4 <= lr_high <= 1e-2` strictly below the `3e-2` boundary with `anchor_lr == sqrt(lr_low * lr_high)` (`rtol=1e-6`), and keeps `[lr_low, lr_high]` invariant under positive affine loss rescaling (`rtol=1e-6`) and high-LR flat-shelf extension (`rtol=5e-2`)

### Requirement: Opt-in rank-0 closed-loop TensorBoard telemetry and Sobol HParams
Closed-loop `psfr pretrain`, `train`, `eval`, `lr-range`, and `sobol-sweep` SHALL accept optional `--tb-logdir`, lazily initializing a rank-0 TensorBoard writer (raising `ImportError` only when `--tb-logdir` is set and `tensorboard` is missing, setting `purge_step=start_global_step` on `--resume`, and omitting parameter/gradient histograms) to stream scalars, WSD probe and `eval` wide-field figures, and per-trial Sobol `HParams`.

#### Scenario: Rank-0 TensorBoard scalars, WSD probe figures, and resume/branch continuity
- **GIVEN** miniature SPECULA exposures (`[B, T, 224, 224]` `electrons` at `700 nm`, `1`-step delayed `[B, T, 702]` DM commands in `nm` OPD, `1250 nm` `rad` `residual_phase`, and `128 x 128` `0.5 * lambda / D` J/K PSFs at `1250/2200 nm` across `±10.5 arcsec` on `D = 7.92223 m`)
- **WHEN** `psfr pretrain` and `psfr train` execute with `--tb-logdir` across initial training, mid-epoch `--resume`, and `--branch-from <stem>.stable.pt`
- **THEN** rank 0 writes valid TensorBoard event files containing finite step losses, `lr`, `Muon`/`AdamW` gradient norms, periodic `LayerScale` RMS, periodic and epoch validation scalars, and WSD probe figures (`rad` piston-removed J-band pupil phase/residual, `log10` J/K PSFs, `lam/D` `dex` + `u/(D/lam)` MTF for `psfr train`; `sinh`-inverted `electrons` spots + `100%` DM-dropout `nm` OPD for `psfr pretrain`) with zero `params/*` or `grads/*` histogram tags, `--resume` sets `purge_step=start_global_step` so post-resume scalar steps match `<stem>.history.jsonl`, `--branch-from` logs strictly steps `>= start_global_step` without mutating the parent `--tb-logdir`, and non-zero DDP ranks create zero event files

#### Scenario: LR-range and Slurm-array Sobol HParams TensorBoard logging and fail-fast ImportError
- **GIVEN** miniature indexed SPECULA `train.csv` and `val.csv` manifests and a saved supervised checkpoint
- **WHEN** `psfr lr-range`, `psfr sobol-sweep` (`--trial-index`, multi-trial, and `--aggregate-only`), and `psfr eval` execute with `--tb-logdir` when `tensorboard` is installed versus when `sys.modules["tensorboard"] = None`
- **THEN** `psfr lr-range` logs `lr_range/*` step curves and suggested `[lr_low, lr_high]` scalars, `psfr sobol-sweep` writes each trial `k` into disjoint `<tb_logdir>/trial_{k:04d}/` with `sweep/*` scalars and `HParams` (`lr`, `beta1`, `weight_decay`, `objective` mapped to `hparam/best_val_loss`, `hparam/final_train_loss`, `hparam/diverged`) while `--aggregate-only` leaves existing trial event files untouched, `psfr eval` logs `eval/*` wide-field scalars and `eval/widefield_wing_and_mtf` on rank 0, and passing `--tb-logdir` on any of those subcommands with `tensorboard` blocked raises `ImportError` before allocating GPU updates

### Requirement: Standalone MultiMAE pretraining evaluation and per-mode DM OPD diagnostics
Closed-loop `psfr pretrain --eval-only` SHALL evaluate a saved `TubeMaskPretrainer` checkpoint over `--val-manifest` under single-process or DDP `torch.inference_mode()` with `float64` reductions across both MultiMAE and `100%` DM-dropout regimes, emitting `summary.json`, `metrics.npz` (with `[702]` per-mode `nm` RMS wavefront OPD RMSE, physical `electrons` spot RMSE, and `by_campaign` breakdowns), and an optional rank-0 TensorBoard modal-RMSE figure.

#### Scenario: Per-mode nm OPD RMSE analytical perturbation sensitivity, regime separation, and DDP parity
- **GIVEN** a saved `TubeMaskPretrainer` checkpoint and a multi-campaign held-out `val.csv` manifest (`reference_profile` and `intermediate_profile`) containing `[B, T, 224, 224]` `700 nm` SHWFS frames (`electrons`) and `[B, T, M]` (`M = 702` on Subaru, miniature `M` in unit tests) `1`-step delayed DM commands in `nm` RMS wavefront OPD (`D = 7.92223 m`, `2 ms` cadence)
- **WHEN** `psfr pretrain --eval-only --checkpoint <ckpt> --val-manifest val.csv --eval-output-dir <out>` executes on 1 process versus 2-rank `gloo` DDP (with optional `--tb-logdir`), and when a known constant offset `+delta_nm` is added purely to predicted DM mode `m_0`
- **THEN** `summary.json` and `metrics.npz` record finite `multimae` and `full_dm_dropout` (`0` visible DM frames, visible wind-tube spots only) metrics including `[M]` `dm_mode_rmse_nm`, `[M]` `dm_mode_norm_rmse` (`dm_mode_rmse_nm / command_scale_nm`), `[M]` `command_scale_nm`, scalar `dm_opd_rmse_nm`, `dm_total_wavefront_rmse_nm == sqrt(sum_m dm_mode_rmse_nm[m]^2)` (`rtol=1e-6, atol=1e-7`), `dm_norm_mse`, `spots_asinh_mse`, physical `sinh`-inverted `spots_electrons_rmse`, and `by_campaign` breakdowns (`reference_profile`, `intermediate_profile`, including per-campaign `[M]` `dm_mode_rmse_nm`), perturbing mode `m_0` shifts `dm_mode_rmse_nm[m_0]` while leaving all modes `m != m_0` invariant within `atol=1e-7`, 1-rank and 2-rank DDP outputs agree within `rtol=1e-6, atol=1e-7`, and rank 0 logs `eval/dm_mode_rmse_nm` to TensorBoard when `--tb-logdir` is passed

### Requirement: Polychromatic filter throughput integration and separable Matrix DTFT optics
The optical subsystem SHALL integrate 1D `[N]` `(wavelength_nm, throughput)` filter curves (`< 1e-3 * T_max` tail trim, optional `max_wavelengths`, `reference_spectrum`, Ciddor DAR, and `pixel_integration` defaulting to `pixel_scale_mas is not None`) onto `[128, 128]` stamps via forward/backward IEEE `float32` Matrix DTFT (Jacobian `gamma_m^2 / N_fft^2`, Brillouin mask `|gamma_m * (m - shift) / N_fft| <= 0.5`) and `O(P)` streamed Chebyshev OTFs.

#### Scenario: Exact single-wavelength parity with 512x512 Fraunhofer propagation and signed tip-tilt scaling
- **GIVEN** a `[B, T, 256, 256]` J-band residual phase sequence (`1250 nm` `rad`) on an illuminated `[256, 256]` aperture (`D = 7.92223 m`) with zero posterior uncertainty (`D_sigma2 == 0`) and linear tip/tilt phase ramps
- **WHEN** `1`-point filter throughput queries at `1250 nm` and `2200 nm` with default `pixel_scale_mas=None` (`gamma == 1.0`, auto-resolved `pixel_integration == False`) are evaluated via pupil-lag autocorrelation and IEEE `float32` separable Matrix DTFT
- **THEN** the resulting `[B, 128, 128]` intensities match `integrated_on_axis_psf` (`fft_size=512, stamp=128`) within `atol=1e-6`, preserving peak location `(row=64, col=64)` for flat phase, signed `(+8.0, 0.0) px` (`1250 nm`) and `(+4.545, 0.0) px` (`2200 nm`) centroids, and Parseval crop flux conservation

#### Scenario: Exact 1D spectral linearity, OD-5 blocking-tail trimming, Ciddor DAR, and Brillouin-guarded pixel-box integration
- **GIVEN** a 1D `[N]` multi-wavelength filter throughput curve `(wavelengths_nm, throughput)` (rejecting `throughput.ndim != 1`) including `10^-5` out-of-band blocking tails and an interior absorption notch, evaluated at explicit IRCS `20.57` and `52.77 mas/px` and coarse `100.0 mas/px` plate scales with optional Maunakea `(zenith_angle_deg, parallactic_angle_deg)` DAR
- **WHEN** polychromatic integration runs verbatim (`max_wavelengths=None`) and resampled (`max_wavelengths=15`) across `pixel_integration` defaults and overrides, and forward/backward passes execute with `torch.set_float32_matmul_precision("high")` active
- **THEN** leading/trailing `< 1e-3 * T_max` blocking tails are trimmed while preserving interior notches, `pixel_integration` defaults to `True` whenever `pixel_scale_mas is not None` (`False` when `None`), polychromatic output matches the trapezoidal-weighted sum of monochromatic slices within `atol=1e-5`, shift-centered primary-Brillouin masking `|gamma_m * (m - shift_px) / N_fft| <= 0.5` plus `sinc` pixel integration prevents grating-lobe ghost stars and keeps flat-wavefront stamp flux `<= 1.0 + 1e-5` even at `52.77` and `100.0 mas/px` with `+25 px` star shifts, non-zero `zenith_angle_deg` shifts each slice chromatically along `parallactic_angle_deg` matching pupil-plane DAR propagation within `atol=1e-6`, and forward/backward optical GEMMs execute in 24-bit IEEE `float32` without PyTorch TF32 API-mix `RuntimeError` (`wing atol < 1e-7`)

#### Scenario: Pure-CPU streamed O(P) de-tilted Chebyshev broadband OTF parity on high-tilt off-axis wavefronts
- **GIVEN** a `[B, T, 256, 256]` multi-frame wavefront sequence combining turbulent speckles (`RMS >= 0.8 rad` at `1250 nm`) with a large off-center tip/tilt ramp (`+24.0 px` focal shift at `1250 nm`, `> 75 rad` peak-to-valley across `D`) queried across `1%` narrowband (`Br-gamma`), `11`-slice broadband `H` (`1490..1780 nm`), and `300+`-slice Tokunaga/SVO filter tables
- **WHEN** pure-CPU batch-invariant `P = min(M, max(3, ceil(2.5 + 25.0 * delta_s)))` Chebyshev node evaluation (`P = 3` on `1%` narrowbands, `P = 5..6` on broadbands) with `O(P)` slice-by-slice streaming and folded DTFT `(tilt + DAR)` shifts is compared against exact `M`-wavelength `512 x 512` FFT propagation and single-item vs co-batched evaluation
- **THEN** broadband and narrowband `[B, 128, 128]` PSF stamps match exact slice-by-slice propagation within `atol=1e-5` (Hellinger `< 1e-6`), single-item and co-batched predictions are batch-invariant (`atol=1e-7`), and peak coherent OTF storage scales as `O(P)` rather than `O(M)` using `< M * T` 2D FFTs

### Requirement: Short-exposure multi-token hybrid coherent and Cholesky-Hann uncertainty OTF decoding
The CNN-free `veran_otf` decoder SHALL query unique `(x, y)` coordinates via `G_q x G_q` pupil tokens plus `1` summary token across checkpointed fused SDPA blocks (depth `3`, `LayerScale` `1e-4`, hoisted `K/V`, `fp32` query stream) to predict symmetric zero-piston QR-Zernike (`n <= 6`) plus `1.25D` Fourier phases (`R_coh`) and a log-variance-conditioned `3`-param Cholesky tip-tilt plus isotropic-outer-ring compact log-Hann PSD (`R_uncert`), fusing `R_total = R_coh * R_uncert`.

#### Scenario: Gibbs-free QR-orthonormal Zernike polynomial representation and 90-degree-symmetric padded Fourier synthesis
- **GIVEN** a calibrated Subaru `[256, 256]` pupil (`D = 7.92223 m`, `D_sec = 2.59767 m`, `4` asymmetric `51.75 deg` spiders) and a `veran_otf` PSF decoder (`zernike_max_order = 6`, `coherent_fourier_max_cycles = 32`)
- **WHEN** the `27` precomputed piston-free QR-orthonormal Zernike basis maps over `pupil > 0` and the `1.25 D` (`320 x 320`) coarse-patch Fourier filter (`(kx_g < 0.5 * coarse_w) & (ky_g.abs() < 0.5 * coarse_h)`) are evaluated on `[B, T, Q_f, G_q^2, dec_dim]` spatial tokens and 90-degree-rotated Nyquist inputs
- **THEN** the `27` Zernike modes have zero spatial mean over `pupil > 0` (`atol=1e-6`), unit Gram matrix `(Q^T Q) / N_illum == I_27` (`atol=1e-5`), pupil-overlap-weighted spatial pooling, and `< 1e-6` projection error on linear tip/tilt, defocus, and coma without rim Gibbs ringing, while the padded Fourier branch preserves exact 90-degree `(x <-> y)` rotational symmetry and crops cleanly to zero-piston `[256, 256]` illuminated phase

#### Scenario: Step-0 anti-shielding, log-variance seeing sensitivity, T=1 stability, and bounded OOD field invariants
- **GIVEN** a freshly initialized `3`-layer `veran_otf` PSF decoder (`LayerScale(1e-4)`, explicit `float32` query residual stream, `uncert_mean_norm`, `uncert_std_norm` plus `T > 1`-gated `0.5 * log(u_var + 1e-5)`, bounded `(cos 2a, sin 2a)` invariants, `-3.0` `softplus` bias on `3` Cholesky tip-tilt logits and `6` unit-variance compact log-Hann rings with isotropic-only outer ring `r = 5` -> `29` logits) evaluated under `bfloat16` autocast across `T = 1` and `T > 1`, scaled sub-exposure temporal jitter (`1x` vs `4x`), and out-of-domain coordinates `|x| > field_radius_arcsec`
- **WHEN** forward and backward passes execute and individual Cholesky tip-tilt versus compact log-Hann templates are inspected
- **THEN** no `torch.rms_norm` dtype-mismatch warning is emitted under `bfloat16` autocast, scaling temporal jitter variance changes `uncert_head` features monotonically (`max abs diff > 0`), `T = 1` zeroes the temporal-dispersion channels cleanly without `316x` floor amplification, out-of-domain coordinates `|norm_xy| > 1.0` emit a `UserWarning` and clamp radially without quadratic `D_sigma2` blowup, step-0 `R_uncert` exceeds `0.90` at mid-pupil lags, and all 3 `PSFQueryBlock`s and optical heads receive finite non-zero gradients while two-level checkpointing + `K/V` hoisting bound saved autograd tensors across `T`

#### Scenario: Bochner PSF non-negativity, exact diffraction bandlimit cutoff, and zero-CNN parameter partitioning
- **GIVEN** arbitrary finite `[B, T, A, dim]` encoded telemetry (`T = 100` frames, `otf_frame_chunk = 4`) and 1D broadband, narrowband, or monochromatic filter queries across `900..2500 nm` (plus `FieldPSFDecoder.query_filter_psf` at coarse `pixel_scale_mas` with `pixel_integration=True`)
- **WHEN** `VeranFieldPSFDecoder` (and `FieldPSFDecoder`) synthesizes `[B, Q, 128, 128]` PSF stamps
- **THEN** every output pixel is finite and non-negative (`>= 0.0`), stamp total flux lies strictly in `(0.0, 1.0 + 1e-5]` at native scale or with `pixel_integration=True` on both `veran_otf` and area-downsampled `pixel_softmax`, radial MTF of every monochromatic slice vanishes beyond `u = D / lambda_m` (`atol=1e-6`), and no `nn.Conv2d` or `nn.ConvTranspose2d` modules exist inside `psf_decoder`

### Requirement: Surgical pixel_softmax crop-flux readout calibration
Closed-loop `psfr calibrate-flux` SHALL recalibrate strictly `psf_decoder.flux.{weight, bias}` (`psf_head=="pixel_softmax"`, rejecting `veran_otf`) on `1x` step-mean stamps (`<= 1 window/run_id x 64` stratified fields + optional `8` on-axis `1170..2310 nm` Fraunhofer chromatic anchors) via Fisher-Cholesky + ridge `L-BFGS`, keeping all non-flux weights bitwise identical (`torch.equal`), saving `<ckpt>.pre_fluxcal.pt` or `--output`, and popping `flux` `AdamW` states.

#### Scenario: Bitwise non-flux preservation, Parseval crop-flux recovery, companion safety, and shock-free branch-from
- **GIVEN** `pixel_softmax` checkpoints (`<stem>.pt`, `<stem>.best.pt` sharing step-`N` non-flux weights, and `<stem>.stable.pt` at pre-cooldown step `N_s < N`, saved under either `2`-group `encoder_lr_scale == 1.0` or `4`-group `encoder_lr_scale != 1.0` `AdamW`) trained on `1 / 100` double-divided targets alongside `1x` step-averaged SPECULA exposures (`[B, T, 224, 224]` `700 nm` `electrons`, `[B, T, M]` `1`-step delayed DM commands in `nm` OPD, `1250 nm` `rad` `residual_phase.npy`, and `128 x 128` J/K stamps) and a `veran_otf` checkpoint
- **WHEN** `ultimate-project psfr calibrate-flux` executes in-place (with `--include-companions` and default `8` on-axis `1170..2310 nm` Fraunhofer chromatic anchor queries) or with `--output`, is invoked on the `veran_otf` checkpoint, and `psfr train --branch-from <stem>.stable.pt --consistency-weight 0.1` runs afterward
- **THEN** `veran_otf` raises `ValueError` without modifying files, every non-flux `state_dict()` parameter across `<stem>.pt`, `<stem>.best.pt`, and `<stem>.stable.pt` remains bitwise identical (`rtol=0, atol=0`), `<ckpt>.pre_fluxcal.pt` backups are written atomically before in-place replacement (preserving `settings` and `schedule` while recording `flux_head_calibration`), `--include-companions` reuses cached `q_norm` strictly when non-flux tensors match bitwise (`<stem>.pt` vs `<stem>.best.pt`) and re-extracts `q_norm` for `<stem>.stable.pt`, calibrated predicted stamps satisfy `0.0 < sum <= 1.0` across `1170..2310 nm` while cutting `1x` crop-flux MAE by `> 10x` and leaving piston-free phase RMS and unit-flux Hellinger unchanged (`atol=1e-7`), and popping the 2 `psf_decoder.flux` entries from `optimizers["adamw"]["state"]` (without requiring `torch.optim.Muon`) enables `--branch-from <stem>.stable.pt` to step cleanly with step-`1` AdamW bias correction on `flux` and preserved step-`N_s` moments on all other parameters
