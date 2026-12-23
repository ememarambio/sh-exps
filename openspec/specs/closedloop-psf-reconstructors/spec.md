# closedloop-psf-reconstructors Specification

## Purpose

Defines closed-loop multi-frame Shack-Hartmann wavefront sensor and deformable-mirror exposure encoding, on-axis J-band residual phase reconstruction, frame-order-invariant wide-field PSF query decoding, Fraunhofer optical consistency, and frozen-flow MultiMAE telemetry pretraining for Subaru/ULTIMATE post-processing.

## Requirements

### Requirement: Pupil-selective closed-loop telemetry tokenization
The exposure encoder SHALL tokenize `[B, T, 224, 224]` SHWFS frames in `electrons` (`32 x 32` subapertures of `7 x 7` px at `700 nm`, `asinh`-compressed, Fourier `pos_gain = 1.0`, spatial rotary coordinates scaled by `0.5 * patch_grid`) over the `A` subapertures with `[256, 256]` tile amplitude `> 1e-6`, paired with `command_scale`-normalized `[B, T, 702]` DM commands, per-frame registers, and `[B, N, F]` telemetry (`0 <= t <= T - 1`).

#### Scenario: Exact invariance to dark-subaperture detector perturbations
- **GIVEN** a `[256, 256]` static pupil with at least one completely dark `8 x 8` subaperture tile (`pupil <= 1e-6` throughout the tile)
- **WHEN** arbitrary electron offsets (`+500 electrons`) are added to the corresponding `7 x 7` SHWFS detector pixels across `[B, T, 224, 224]`
- **THEN** both encoded exposure representations and decoded phase and PSF outputs remain bitwise identical (`rtol=0, atol=0`)

#### Scenario: Per-mode DM command_scale input normalization invariance
- **GIVEN** an exposure encoder and a positive finite `[modes]` `float32` `command_scale` buffer (defaulting to `1.0` and fitted to training-set per-mode DM RMS during pretraining or fresh supervised training)
- **WHEN** `[B, T, modes]` applied DM commands are multiplied per mode by `command_scale` and evaluated with `encoder.spatial.command_scale == command_scale` versus unscaled commands with unit `command_scale == 1.0`
- **THEN** encoded `subapertures` and `commands` memory tokens and decoded `phase_j_rad` and `psf` outputs match within `float32` division tolerance (`rtol=1e-6, atol=1e-6`, and bitwise `rtol=0, atol=0` for power-of-two scales or zeroed `--command-mode zero` inputs)

#### Scenario: Asynchronous auxiliary telemetry ingestion at fractional frame positions
- **WHEN** an auxiliary telemetry stream of shape `[B, N, F]` with finite fractional frame positions `[B, N]` in `[0, T - 1]` versus out-of-window timestamps (`< 0` or `> T - 1`) is supplied alongside `[B, T, 224, 224]` SHWFS frames and `[B, T, 702]` DM commands
- **THEN** valid `[0, T - 1]` readings contribute one `dim`-dimensional context token scaled by its positive `float32` feature RMS at its exact fractional timestamp, whereas any timestamp outside `[0, T - 1]` raises `ValueError`

#### Scenario: Step-0 unit spatial positional gain and uniform auxiliary projection initialization
- **WHEN** a fresh exposure encoder and auxiliary telemetry adapter are instantiated
- **THEN** the subaperture Fourier positional gain equals `1.0` (`atol=0`) so tokens carry `O(1)` spatial identity into time-only cross-frame attention stages from step 0, and every auxiliary telemetry linear projection has zero-initialized bias (`atol=0`) with truncated-normal (`std=0.02`) weights

### Requirement: Uniformly conditioned alternating exposure encoding
The exposure encoder SHALL process tokens through `P` alternating `(frame-local, cross-frame)` attention pairs (`2*P` blocks, default `P=12`, `dim=144`, `6` heads, `0.5 * patch_grid` 2D spatial RoPE in frame-local blocks, `1.0`-per-frame 1D temporal RoPE in cross-frame blocks) with `layerscale_init=1e-4`, no mid-stack norm, and dtype-clean `RMSNorm(dim)` exit normalization across `subapertures`, `commands`, and `context`.

#### Scenario: Alternating interleaved and register-only omega cross-frame schedules
- **WHEN** the encoder runs with `P=12` pairs in `interleaved` mode versus `omega` mode on `[B, T, 224, 224]` frames and `[B, T, 702]` commands
- **THEN** `interleaved` executes `12` full-exposure `[B, T*(A + 16) + N_ctx, dim]` cross-frame stages whereas `omega` executes register-only `[B, 4*T, dim]` cross-frame exchange at 1-based stages `(2, 6, 10)` while bypassing spot, command, and context tokens cleanly

#### Scenario: Symmetric initialization and exit normalization across all memory streams
- **WHEN** a freshly constructed exposure encoder encodes a finite batch with non-empty `subapertures`, `commands`, and `context` under both `float32` and `bfloat16` autocast
- **THEN** all `2*P` blocks have `LayerScale` parameters initialized to `1e-4` (`atol=0`), no normalization is applied between pairs `P//2` and `P//2 + 1`, `subapertures`, `commands`, and `context` exit normalized by `RMSNorm(dim)` without emitting PyTorch dtype-mismatch `UserWarning`s

#### Scenario: Bitwise batch independence, frame-local temporal isolation, and multi-scale 2D spatial RoPE discrimination
- **GIVEN** an exposure batch with `B >= 2` and `T >= 3` under both `interleaved` and `omega` schedules (`patch_grid = 32`, spatial RoPE scaled to `[-16, +16]^2`)
- **WHEN** sample `b = 1` is arbitrarily perturbed, `apply_frame_block` is evaluated directly with frame `t = 1` perturbed, frame `t = 0` is perturbed across the full encoder, and 2D spatial RoPE inner products `<R(q, r1), R(k, r2)>` are evaluated across shifted subaperture pairs
- **THEN** sample `b = 0`'s `ExposureMemory`, `phase_j_rad`, and `psf` remain bitwise unchanged (`rtol=0, atol=0`), `apply_frame_block` leaves frame `t = 0` bitwise unchanged while full encoding propagates non-zero temporal influence from `t = 0` to `t = T - 1`, `<R(q, r1), R(k, r2)>` depends strictly on `r1 - r2` (`atol=1e-6`) with independent x/y channel rotation, and adjacent `32`-grid subapertures (`|r1 - r2| == 1.0` rotary unit) rotate the fastest rotary pair by `1.0 rad` (`atol=1e-6`)

### Requirement: On-axis residual phase reconstruction in J-band radians
The phase decoder SHALL project `[32, 32]` tiles of `[256, 256]` pupil amplitudes on `[-1, 1]^2` into `1,024` queries (unit `1.0` Fourier gain, `0.5 * patch_grid`-scaled 2D RoPE co-registered with subaperture keys) and decode `[B, T, A, dim]` encodings (`depth=3`) into `[B, T, H_p, W_p]` unwrapped J-band phase (`1250 nm` `rad`), preserving piston on `pupil > 1e-6`, zeroing `pupil <= 1e-6`, and honoring optional `phase_pupil_amplitude`.

#### Scenario: Sub-subaperture obscuration geometry discrimination
- **GIVEN** two `[256, 256]` pupil calibrations whose top-left `8 x 8` tile has identical mean throughput (`1/64`) at distinct pixel positions `(0, 0)` versus `(0, 1)`
- **WHEN** pupil query embeddings are computed for both calibrations
- **THEN** the two top-left query vectors are distinct (`max abs diff > 0`)

#### Scenario: Illuminated piston passthrough and outside-pupil zero support
- **WHEN** the phase output head predicts a constant `1.5 rad` offset across `[256, 256]` (including `< 1e-7` roundoff dust pixels) or when `PSFReconstructionTransformer` is configured with a `[320, 320]` `phase_pupil_amplitude` alongside a `[256, 256]` WFS/PSF `pupil`
- **THEN** decoded `phase_j_rad` equals `1.5 rad` (`atol=1e-6`) at every pixel with `phase_pupil > 1e-6` and `0.0` (`rtol=0, atol=0`) where `phase_pupil <= 1e-6`, while `VeranFieldPSFDecoder` / `query_filter_psf` uses the `[256, 256]` PSF `query_pupil` diameter for focal plate-scale geometry without `320 / 256` magnification drift

#### Scenario: Uniform zero-bias initialization and O(1) pupil query spatial gain
- **WHEN** a fresh on-axis phase decoder is instantiated
- **THEN** all linear layer biases across the pupil-patch projection, cross-attention blocks, and `8 x 8` phase output head equal `0.0` (`atol=0`), linear weights follow truncated-normal (`std=0.02`) initialization, and the pupil query Fourier positional gain equals `1.0` (`atol=0`) so uniform interior pupil tiles are spatially distinct from step 0

### Requirement: Frame-order-invariant wide-field PSF decoding
`FieldPSFDecoder` (`psf_head="pixel_softmax"`, default) SHALL decode strictly 3D `[B, Q, 3]` `(x_arcsec, y_arcsec, wavelength_nm)` monochromatic queries to `[B, Q, 128, 128]` native `0.5 * lambda / D` stamps without `SpectralFilter` methods. OTF heads (`psf_head` in `{"veran_otf", "unified_otf"}`) SHALL decode deduplicated `[B, Q, 3]` queries, `[B, Q, 2]` + 1D `SpectralFilter` queries, and streamed `accumulate_long_exposure_psf_cube` FoV cubes.

#### Scenario: Exact frame-order permutation symmetry of integrated PSF predictions
- **GIVEN** an encoded exposure memory `(subapertures [B, T, A, dim], commands [B, T, 12, dim], patch_ids [B, T, A])` across `T` frames under `psf_head="pixel_softmax"` (`[B, Q, 3]` queries) and `psf_head` in `{"veran_otf", "unified_otf"}` (`[B, Q, 3]`, 1D `SpectralFilter`, and `accumulate_long_exposure_psf_cube`)
- **WHEN** the same permutation `pi` along `T` is applied to `subapertures` and `commands`, `accumulate_long_exposure_psf_cube` streams windows under `veran_otf` and `unified_otf`, and `query_filter_psf` or `accumulate_long_exposure_psf_cube` is called on a `pixel_softmax` model
- **THEN** `[B, Q, 128, 128]` predictions match unpermuted outputs within `rtol=1e-5, atol=1e-6`, `veran_otf` and `unified_otf` streamed FoV accumulation matches explicit `float64` weighted averaging with per-window Ciddor DAR shifts within `atol=1e-6` in `O(1)` memory, `FieldPSFDecoder` exposes neither `query_filter_psf` nor `accumulate_long_exposure_psf_cube`, and calling `model.query_filter_psf` or `model.accumulate_long_exposure_psf_cube` under `psf_head="pixel_softmax"` raises `ValueError`

#### Scenario: Paired-coordinate deduplication parity and speedup on monochromatic J/K queries
- **GIVEN** an encoded exposure memory under `psf_head` in `{"veran_otf", "unified_otf"}` and `[B, 2*Q_f, 3]` paired `(x, y, 1250.0)` and `(x, y, 2200.0)` queries sharing `Q_f` distinct sky coordinates
- **WHEN** `psf_decoder(memory, paired_queries)` is compared against evaluating each single query row `[B, 1, 3]` independently
- **THEN** cross-attention (`K/V` hoisted once per block) and coherent phase synthesis execute strictly for `Q_f` unique sky coordinates per frame while decoded `[B, 2*Q_f, 128, 128]` stamps match single-row evaluations within `rtol=1e-5, atol=1e-6`

#### Scenario: Float32 gradient preservation at diffraction-limited peak contrast
- **GIVEN** flat pixel logits with extreme peak contrast `[[0.0, -20.0]]` in `float32` or `bfloat16`
- **WHEN** the spatial PSF softmax normalizer (`psf_spatial_softmax`, used by `psf_head="pixel_softmax"`) and its gradient with respect to the logits are evaluated
- **THEN** the gradient matches exact `float64` softmax derivatives `(p_0 * p_1, -p_0 * p_1)` within `rtol=1e-5` without underflowing to zero

#### Scenario: Active applied DM command conditioning and key-slot gradient flow
- **GIVEN** an encoded exposure memory with non-empty applied DM command tokens `[B, T, command_tokens, dim]` and finite science queries under `psf_head` in `{"pixel_softmax", "veran_otf", "unified_otf"}`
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
The optical propagator SHALL reject invalid `pupil` arrays, sub-Nyquist `fft_size < 2 * max(pupil.shape) - 1`, or `stamp > fft_size`, and map `[B, T, H, W]` J-band phase (`1250 nm` `rad`) and `[B]` `wavelength_nm` to `[B, S, S]` step-mean stamps via `fft_size x fft_size` 2D FFT of `pupil * exp(+i * angle)` (preserving gray amplitude `pupil`), `fftshift` centering at `(S // 2, S // 2)`, full-grid unit-sum normalization before cropping, and incoherent averaging over `T`.

#### Scenario: Parseval unit-flux conservation and analytical pinhole diffraction limit
- **GIVEN** a single-pixel pinhole pupil on `[256, 256]` and arbitrary finite `[B, T, 256, 256]` phase maps at any positive wavelength `wavelength_nm`
- **WHEN** on-axis Fraunhofer propagation is evaluated with `fft_size=512` and `stamp=128`
- **THEN** every pixel of the `[B, 128, 128]` output equals `1 / 512^2` within `atol=1e-7` and total cropped stamp flux equals `128^2 / 512^2 = 1 / 16` within `atol=1e-7`

#### Scenario: Per-frame piston invariance and inverse-wavelength phase scaling
- **GIVEN** a `[B, T, 256, 256]` J-band phase sequence `phi_J` on an illuminated pupil
- **WHEN** arbitrary per-frame spatial constants `c_t` (`rad`) are added on `pupil > 1e-6`, or when `(phi_J, wavelength_nm = 2200.0)` is compared against `(phi_J * (1250.0 / 2200.0), wavelength_nm = 1250.0)`
- **THEN** the propagated `[B, 128, 128]` intensities agree within `atol=1e-6`

#### Scenario: Fail-fast rejection of invalid or all-zero pupil arrays in standalone propagation
- **WHEN** standalone on-axis Fraunhofer propagation is called with a non-2D, non-finite, negative, or all-zero pupil tensor, `fft_size < 2 * max(pupil.shape) - 1`, or `stamp > fft_size`
- **THEN** it raises `ValueError` before performing FFT normalization

#### Scenario: Flat-wavefront circular and annular aperture Fraunhofer diffraction peak and Airy dark ring
- **GIVEN** a flat zero-phase wavefront (`phi_J == 0 rad`) on a `[256, 256]` filled circular aperture, annular aperture, and continuous gray-apodized aperture (`0 < A < 1` so `A^2 != A`) propagated with `fft_size=512` and `stamp=128`
- **WHEN** on-axis Fraunhofer propagation is evaluated at `1250 nm`
- **THEN** the intensity maximum occurs at `(row=64, col=64)`, the peak intensity on all three pupils (including the gray-apodized pupil) equals `(sum(A))^2 / (512^2 * sum(A^2))` within `rtol=1e-6`, and the filled circular aperture reaches its first Airy dark ring minimum near `r = 2.44 px` (`|r_min - 2.44| <= 0.35 px`, `I < 0.01 * I_peak`)

#### Scenario: Signed analytical linear tip and tilt focal displacement and K-band wavelength scaling
- **GIVEN** `[256, 256]` linear J-band phase ramps `phi_x` (`+4` cycles -> `+8.0 px` at `1250 nm`, `+4.545 px` at `2200 nm`) and a `T = 2` opposing-tilt sequence `[+phi_x / 2, -phi_x / 2]` whose time-averaged phase `<phi>_t == 0` identically
- **WHEN** on-axis Fraunhofer propagation is evaluated at `1250 nm` and `2200 nm`
- **THEN** single-ramp centroids shift by `(+8.0, 0.0) px` (`1250 nm`, `atol=0.05 px`) and `(+4.545, 0.0) px` (`2200 nm`, `atol=0.10 px`), while the `T = 2` opposing-tilt sequence produces a bimodal PSF with two symmetric half-height peaks at `(64, 68)` and `(64, 60)` (`each ~= 0.5 * I_dl`, `rtol=2e-2`) and central on-axis intensity `I(64, 64) < 0.02 * I_dl`

#### Scenario: Coherent Fraunhofer Strehl ratio matches the analytical Maréchal limit
- **GIVEN** a zero-mean phase aberration on an illuminated `[256, 256]` circular aperture with spatial RMS `sigma_phi = 0.15 rad` at `1250 nm` propagated with `fft_size=512` and `stamp=128`
- **WHEN** the coherent Strehl ratio `I_aberrated(64, 64) / I_flat(64, 64)` is computed
- **THEN** it matches `exp(-sigma_phi^2)` (`approx 0.97775`) within `atol=2e-3`

### Requirement: Supervised phase/PSF loss guards and detached on-axis consistency
`normalize_psf_stamps` SHALL decide `1x` vs `1 / n_frames` per exposure cube. Supervised losses SHALL run in `float32`, demean `target_phase` on `pupil > 1e-6`, compute `_UnitSumNormalize`-conditioned unit-flux shape (`hellinger`, `mse`, `sg_chi2`, `poisson_kl`, rejecting `< -1e-4` predictions) and crop-flux MSE, compute TF32-free Veran parity losses, and validate query shapes while forwarding `shape_loss` in `on_axis_consistency`.

#### Scenario: Target piston invariance alongside active predicted piston penalty
- **GIVEN** predicted `phase_j_rad` and ground-truth `target_phase` in `rad` at `1250 nm` over `pupil > 1e-6`
- **WHEN** an arbitrary per-frame constant piston `delta_c` (`rad`) is added to `target_phase` on `pupil > 1e-6`
- **THEN** the supervised phase MSE is unchanged within `atol=1e-6`, whereas adding `delta_c != 0` to predicted `phase_j_rad` against zero-mean `target_phase` strictly increases the phase loss by `(delta_c / phase_rms)^2` within `atol=1e-6`

#### Scenario: Fail-fast rejection of un-normalized n_frames-summed PSF targets
- **GIVEN** step-averaged `[..., 128, 128]` PSF cubes (`0 <= sum <= 1.0 + 1e-4`), `n_frames`-summed cubes (`sum > 1.0 + 1e-4`), a 4D `[B, Q, S, S]` batch mixing a `1x` cube and an `n_frames`-summed cube, and invalid negative (`< -1e-4`), non-finite, or post-division `sum > 1.0 + 1e-4` stamps
- **WHEN** `normalize_psf_stamps` and `psf_hellinger_flux_losses` execute
- **THEN** each cube in `[B, Q, S, S]` is normalized independently without dividing the `1x` cube by `n_frames`, and invalid target or predicted stamps raise `ValueError` instead of emitting `NaN`

#### Scenario: Detached default versus optical-backprop mode in on-axis consistency
- **GIVEN** a batch of queries containing on-axis coordinates (`|x|, |y| <= 1e-6 arcsec`), `shape_loss` in `{"hellinger", "mse", "sg_chi2", "poisson_kl"}`, and a mismatched `[B, 2*Q, 3]` query tensor passed alongside `[B, Q, 128, 128]` `outputs["psf"]`
- **WHEN** `on_axis_consistency` runs under `detach_propagated=True` vs `False` with each `shape_loss`, and on the mismatched query tensor
- **THEN** `on_axis_consistency` evaluates the configured `shape_loss` plus crop-flux MSE (leaving `phase_decoder` gradients None/zero when detached and finite non-zero when attached) and raises `ValueError` when `outputs["psf"].shape[:2] != queries.shape[:2]`

#### Scenario: Unit-flux pixel MSE shape option preserves zero-gradient isolation from crop-flux head
- **GIVEN** analytical 2-pixel distributions `p = [0.81, 0.19]` and `q = [0.25, 0.75]` (`0.5 * ((0.9 - 0.5)^2 + (sqrt(0.19) - sqrt(0.75))^2)`), zero-flux predictions `zeros_like(target)`, and high-contrast `[0.0, -40.0]` `psf_spatial_softmax(image_logits) * sigmoid(flux_logit)` predictions evaluated across all four `PSF_SHAPE_LOSS_CHOICES` (`"hellinger"`, `"mse"`, `"sg_chi2"`, `"poisson_kl"`)
- **WHEN** the shape loss alone is evaluated and backpropagated
- **THEN** `"hellinger"` matches its closed-form `0.5 * sum((sqrt(p) - sqrt(q))^2)` prefactor (`atol=1e-6`), zero-flux predictions yield exact `0.0` gradients (`atol=0`) across all 4 losses without `1 / eps^(3/2)` explosion, and `|dL/d(flux_logit)| <= 1e-6 * max|dL/d(image_logits)|` across all 4 losses

#### Scenario: Unbiased Bregman intensity shape losses and zero-pass Stage-2 phase parity locking
- **GIVEN** speckled short-exposure (`0.2 s`) PSF realizations around `E[I_w]` under `{"sg_chi2", "poisson_kl"}` vs `"hellinger"`, and `veran_parity_regularizers` evaluated on bitwise-identical modes across two field stars with `torch.set_float32_matmul_precision("high")` enabled
- **WHEN** expected loss is minimized and `veran_parity_regularizers` runs forward and backward
- **THEN** `"sg_chi2"` and `"poisson_kl"` recover unbiased `E[I_w]`, Stage-2 parity anchors `(0, 0)` phase with zero extra decoder passes, and identical star modes yield exact `0.0` `fov_smooth_loss` and `0.0` gradients (`atol=0`) without `bmm` float32/TF32 cancellation noise

### Requirement: Frozen-flow wind-tube MultiMAE pretraining and DM delay verification
Pretraining SHALL mask subapertures in `L = clamp(floor(2 * pitch_m / (cadence_s * v_max_mps) + 0.5), 1, T)` tubes with randomized phase offset `t_offset in [0, L - 1]` and `+-2`-frame flip-boundary target exclusion (`L > 4`), Dirichlet-budgeted DM/auxiliary masking, `K`-only spatial/modality embeddings (`V` unshifted) with 1D time RoPE, and strict `time_ticks - dm_command_time_ticks == delay_steps * step_ticks` validation requiring `time_ticks.npy`.

#### Scenario: Frozen-flow crossing-time tube scaling and zero hidden-target leakage
- **GIVEN** subaperture pitch `pitch_m > 0`, cadence `cadence_s > 0`, and maximum wind speed `v_max_mps >= 0` (including `L = 17 > 4` at `15 m/s` over `T = 100` frames)
- **WHEN** `sample_wind_tubes` is drawn across multiple seeds and hidden spot/DM/auxiliary targets are perturbed (`+100`)
- **THEN** tube length equals `T` for `v_max_mps == 0` and `L` for `v_max_mps > 0`, segment flip frames vary across `[0, L - 1]` rather than locking to `0, L, 2L`, zero sampled spot targets have the same subaperture visible within `+-2` frames whenever `L > 4` and sufficient interior masked slots exist, and hidden-target perturbations leave predictions bitwise unchanged (`rtol=0, atol=0`)

#### Scenario: Rejection of zero-delay controller commands via command timestamps
- **GIVEN** an exposure directory containing `dm_command_time_ticks.npy` alongside either `0`-delay `time_ticks.npy` (`dm_command_time_ticks == time_ticks`) or missing `time_ticks.npy`
- **WHEN** exposure timestamp validation executes
- **THEN** exposure loading raises `ValueError` in both cases before training or evaluation starts

#### Scenario: K-only spatial and modality key conditioning with unshifted values and preserved 1D time RoPE
- **GIVEN** a MultiMAE pretrainer with visible subaperture, DM command, and optional auxiliary context keys alongside hidden spot and telemetry queries
- **WHEN** cross-attention key spatial/modality embeddings (`spot_type`, `command_key_ids`, `context_type`, and 2D pupil `FourierPosEmbed` indexed by `mask.visible` with `pos_gain == 1.0`, plus `query_position.pos_gain == 1.0`) are perturbed under normal weights versus with `q_proj.weight == 0` (uniform attention weights over all visible keys), or when key/query frame timestamps are shifted identically by a constant offset
- **THEN** perturbing key spatial/modality embeddings changes pretrainer predictions under normal weights (`max abs diff > 0`) while leaving cross-attention outputs invariant (`atol=1e-6`) when `q_proj.weight == 0` (proving values `V` remain unshifted), and shifting all query and key frame timestamps by a common integer offset leaves predictions invariant within `float32` tolerance (`atol=1e-5`)

#### Scenario: End-to-end miniature CPU CLI smoke execution of pretraining, profiling, and notebook checks
- **GIVEN** synthetic miniature SPECULA exposure directories on disk with valid `shwfs_frames.npy` (`electrons`), `dm_commands.npy`, `pupil.npy`, `time_ticks.npy` (`2,000,000 ns` cadence), and `1`-step delayed `dm_command_time_ticks.npy`
- **WHEN** `ultimate-project psfr pretrain` executes a 1-epoch CPU run followed by a `--resume` 2-epoch run, `ultimate-project psfr profile --cpu-smoke --steps 1 --consistency` executes, and `pytest` runs the `1, 3, 12`-pair schedule verification tests
- **THEN** every CLI and test exits cleanly (`0`) with finite losses, valid saved/resumed hybrid `Muon + AdamW` checkpoint artifacts (`optimizers={"muon", "adamw"}`), valid JSON profiler telemetry, and passing physical smoke assertions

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
The exposure model SHALL support configurable `psf_head` (`"pixel_softmax"` default with legacy fallback, `"veran_otf"` dual-head OTF, `"unified_otf"` single-head OTF), `psf_depth` (`3` default), `otf_frame_chunk` (`4` default), asymmetric `decoder_dim`, per-frame `num_registers` (`4` default), optional omission of direct PSF DM command keys (`psf_use_commands=False`), `--command-mode zero`, and `poppy` Subaru pupil profiling (`788` subapertures at `256 x 256`).

#### Scenario: Asymmetric encoder-to-decoder cross-attention width and default bitwise parity
- **GIVEN** a default `ExposureConfig()` (`psf_head == "pixel_softmax"`, `psf_depth == 3`, `otf_frame_chunk == 4`), an asymmetric configuration `dim=24, decoder_dim=16, heads=2` under `pixel_softmax`, `veran_otf`, and `unified_otf` on miniature `[B, T, 28, 28]` SHWFS frames (`electrons`), `[B, T, M]` DM commands, `[32, 32]` pupil, and `[B, Q, 3]` `1250/2200 nm` queries, plus saved supervised checkpoints (including legacy checkpoints omitting `"psf_head"` and `"veran_otf"`/`"unified_otf"` checkpoints with custom optical config fields)
- **WHEN** forward and backward passes execute, `partition_exposure_parameters` inspects trainable weights, and checkpoints are loaded for `--resume`, `--branch-from`, `psfr eval`, or `psfr probes`
- **THEN** fresh models default to `FieldPSFDecoder` (`psf_head="pixel_softmax"`, `3` `PSFQueryBlock`s), `psf_head="veran_otf"` defaults to `(coherent_fourier_max_cycles=32, uncert_polar_rings=6)` (`< 24,048,000` parameters at `dim=256, decoder_dim=192`), `psf_head="unified_otf"` defaults to `(coherent_fourier_max_cycles=64, uncert_polar_rings=9)` with `phase_decoder is None` and `< 23,200,000` parameters at `dim=256, decoder_dim=192`, `decoder_dim=16` routes `[16, 24]` cross-attention `k_proj`/`v_proj` matrices inside `psf_decoder.blocks` to `Muon`, optical readout linear matrices to `AdamW` decay, and norms/biases/query tokens to `AdamW` no-decay with zero overlap or omission and finite gradients across all parameters (even when `phase_decoder is None`), and checkpoints omitting `"psf_head"` restore cleanly as `"pixel_softmax"` while `"veran_otf"` and `"unified_otf"` checkpoints inherit all saved optical config settings on `--resume`, `--branch-from`, `psfr eval`, and `psfr probes`

#### Scenario: Direct PSF command-key exclusion leaves zero unused parameters and preserves command-mode zero slots
- **GIVEN** an exposure model with `psf_use_commands=False` alongside a model run under `--command-mode zero` (`psf_use_commands=True`) across `pixel_softmax`, `veran_otf`, and `unified_otf`
- **WHEN** a supervised loss is backpropagated on `psf_use_commands=False`, and `encode` runs under `--command-mode zero`
- **THEN** `psf_use_commands=False` omits `command_key_ids` from `state_dict()` so every trainable parameter receives a non-None gradient, while `--command-mode zero` feeds zeroed DM coefficients yet retains `[B, T, 12, dim]` command tokens and learned slot identities in both encoder and PSF decoder

#### Scenario: Configurable VGGT-Omega register count and poppy Subaru pupil profiling
- **GIVEN** an exposure configuration with `num_registers=16` (`4 x 4` virtual `10^3`-base 2D-RoPE grid) versus a legacy checkpoint config omitting `"num_registers"`, and `psfr profile` invoked across `--psf-head` in `{"pixel_softmax", "veran_otf", "unified_otf"}` with `--cpu-smoke` (`patch_grid = 4`, `32 x 32`) or full `patch_grid = 32` (`256 x 256` on Subaru `D = 7.92223 m`, `D_sec = 2.59767 m`, `51.75 deg` asymmetric `0.224 m` spiders)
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
`psfr eval` SHALL decode under `bfloat16` autocast with `float64` reductions across all `1,025` SPECULA monochromatic J/K fields (`1250/2200 nm`), reporting phase RMS, flux, centroid, 47-bin 3-regime `dex`, 2D Hellinger, ellipticity, radial MTF, unclamped sub-pixel Fourier-peak `Strehl`, continuous sub-pixel `FWHM`, and unit-total-starlight `EE50` (`NaN` if `sum < 0.5`), validating `--train-manifest` disjointness, and running `polychromatic_on_axis` for `veran_otf` and `unified_otf`.

#### Scenario: Sub-pixel-invariant Airy, Gaussian, and low-Strehl Kolmogorov-halo Strehl, FWHM, and total-starlight EE50
- **GIVEN** analytical diffraction-limited Airy and Nyquist 2D Gaussian stamps shifted by `(0.0, 0.0)`, `(0.25, 0.0)`, `(0.5, 0.0)`, `(0.5, 0.5)`, and `(0.37, 0.81) px` at Nyquist J-band (`16.27 mas/px`, `scale_lam_d_per_px <= 0.5`), pixel-integrated undersampled IRCS (`52.77 mas/px`, `scale_lam_d_per_px > 0.5`) polychromatic J stamps paired with `PolychromaticDLReference`, a `512 x 512` unit-flux core + `1.0"` Moffat (`beta = 11/6`) halo cropped to `128 x 128` (`F_crop ~ 0.70`), an open-loop stamp with `F_crop = 0.35 < 0.50`, and a super-diffraction `pixel_softmax` spike
- **WHEN** `evaluate_psf_stamp_batch` evaluates `strehl_*`, `fwhm_*_mas`, and `ee50_*_mas` (using `PolychromaticDLReference` pixel-phase-matched references when `scale_lam_d_per_px > 0.5`)
- **THEN** at Nyquist sampling (`<= 0.5 lam/D/px`), sub-pixel-shifted flat-wavefront Airy stamps report `Strehl == 1.00 +- 0.015` and Airy `FWHM` (`1.029 lam/D`), Airy `EE50` (`0.535 lam/D`), and Nyquist Gaussian `FWHM`/`EE50` match closed-form values within `<= 4%` across `(0..0.5) px` shifts; at undersampled IRCS (`52.77 mas/px`), `PolychromaticDLReference` yields `Strehl == 1.00 +- 0.015`, `fwhm_over_dl == 1.00 +- 0.015`, and `ee50_over_dl == 1.00 +- 0.015` across all shifts with continuous non-collapsed `EE50` (zero `0.04 mas` collapse) and emits `undersampled: true` in `polychromatic_on_axis` `by_filter` (while raw unreferenced IRCS `(0.5, 0.5)` aliasing is recorded as strict `xfail`); omitting both `pupil` and `dl_peaks` emits a `UserWarning`; wide-field `psfr eval` guards `|s / s_native - 1| <= 1e-3` and rescales `dl_peaks` by `(s / s_native)^2`; the `F_crop ~ 0.70` seeing-halo stamp recovers true `512 x 512` `EE50` (`raw cumsum == 0.50`, within `<= 3%`); `F_crop < 0.50` returns `NaN` for `ee50`; and super-diffraction `pixel_softmax` spikes report unclamped `strehl_pred > 1.0`

#### Scenario: Analytical sensitivity to super-Nyquist wing perturbations, radial MTF cutoff, and 2D wing ellipticity
- **GIVEN** synthetic step-mean J (`1250 nm`) and K (`2200 nm`) stamps on a `128 x 128` (`0.5 * lambda / D`, `D = 7.92223 m`) grid where candidate A perturbs only outer seeing wings at `r > 16 lambda/D` (`> 32 px`) by `+25%` (`0.0969 dex`) or stretches outer wings along `+x` (`e1 > 0`), and candidate B matches ground truth
- **WHEN** wing and spatial-frequency evaluation metrics are computed
- **THEN** `build_stamp_grid_geometry(stamp=128)` preserves the exact `47`-bin radial profile layout, candidate A's `super_nyquist_wings` radial `dex` error matches `log10(1.25)` (`atol=1e-4`) while `core` (`<=2.44 lam/D`) and `ao_control` (`2.44..16 lam/D`) radial `dex` errors remain `0.0` (`atol=1e-7`), anisotropic `+x` wing stretching strictly increases wing `e1` (`> 0`) and 2D `super_nyquist_wings` Hellinger error even if azimuthally rescaled, and radial MTF vanishes beyond `u = D / lambda` (`atol=1e-6`)

#### Scenario: Standalone ground-truth Fraunhofer propagation audit and stratified summary/NPZ output
- **GIVEN** miniature SPECULA exposures across `[-10.5", +10.5"]^2` and distinct `meta.json` `run_id`s alongside an overlapping-`run_id` `--train-manifest`
- **WHEN** `psfr eval` runs with `--check-gt-propagation`, with a `pixel_softmax` `--checkpoint`, with a `veran_otf` `--checkpoint`, with a `unified_otf` `--checkpoint` (plus `--filter-curve` at `52.77 mas/px`), and with an overlapping `--train-manifest`
- **THEN** overlapping `--train-manifest` and evaluation `run_id`s raise `ValueError` before evaluation, wide-field `summary.json` and `metrics.npz` report stratified monochromatic J/K `strehl`, `fwhm_mas`, and `ee50_mas` across zones/campaigns for all three heads, `pixel_softmax` omits synthetic `polychromatic_on_axis`, and both `veran_otf` and `unified_otf` record synthetic on-axis `polychromatic_on_axis` `IRCS_J`/`IRCS_H`/`IRCS_Kp` (`20.57 mas/px`, `zenith_angle_deg = 0.0`) plus custom `--filter-curve` diagnostics

#### Scenario: DDP-sharded mean-PSF baseline caching and rank-0 wide-field TensorBoard reporting
- **GIVEN** miniature indexed SPECULA `train.csv` and `val.csv` manifests (`[B, T, 224, 224]` `700 nm` SHWFS `electrons`, `[B, T, M]` `1`-step delayed DM commands in `nm` OPD, `1250 nm` `rad` `residual_phase`, and `128 x 128` `0.5 * lambda / D` J/K stamps across `±10.5 arcsec` on `D = 7.92223 m`), a saved supervised checkpoint, and a stale double-divided (`1 / 100`-scaled) `--baseline-cache` `.npz` file
- **WHEN** `psfr eval` executes on 1 process versus 2-rank `gloo` DDP with `--train-manifest train.csv --baseline-cache <cache.npz> --tb-logdir <tb_dir>`, reuses `--baseline-cache <cache.npz>` without `--train-manifest`, and encounters the stale double-divided cache both with and without `--train-manifest` (as well as mismatched pupil or field-catalog caches)
- **THEN** chunked baseline accumulation locks one `1x` vs `1 / n_frames` scale factor across all field chunks of each exposure matching full-cube loading (`rtol=0, atol=1e-12`), 1-rank and 2-rank DDP baseline, J/K wide-field, and (`veran_otf`/`unified_otf`) `polychromatic_on_axis` metrics match within `rtol=1e-6, atol=1e-7`, rank 0 flushes progress lines, stale caches auto-heal when `--train-manifest` is given and raise `ValueError` otherwise, and rank 0 logs `eval/*` (and `eval_10s/*` when `dataset/long_exposures/` is present) to TensorBoard

#### Scenario: Device-native float64 stamp reduction parity across CPU, MPS fallback, and CUDA plus O(P) Chebyshev ground-truth polychromatic parity
- **GIVEN** `[M, 128, 128]` predicted (`float32`) and step-mean target (`float64`) PSF stamps on Subaru (`D = 7.92223 m`, `16.27262` and `28.63981 mas/px`) spanning diffraction-limited Airy cores, off-center linear tip/tilt shifts (`+3.5 px`), and anisotropic outer halos (`r > 16 lam/D`), alongside a `[1, T, 256, 256]` `1250 nm` `rad` residual phase sequence queried through bundled Subaru `IRCS_J`/`IRCS_H`/`IRCS_Kp` (`20.57 mas/px`), `11`-slice `canonical_{j,h,ks}_filter`, and `200+`-slice `--filter-curve` tables
- **WHEN** stamp evaluation metrics run outside AMP autocast on `cpu`, `mps` (falling back to CPU `float64`), and `cuda` (when available) versus an explicit NumPy `float64` reference, and `O(P)` Chebyshev on-axis polychromatic synthesis is compared against exact `M`-slice Fraunhofer/Matrix-DTFT propagation
- **THEN** all scalar and 1D radial/MTF stamp metrics (including `strehl_*`, `fwhm_*_mas`, and `ee50_*_mas`) match across devices within `rtol=1e-11, atol=1e-11`, and `O(P)` Chebyshev stamps match exact `M`-slice propagation within `atol=1e-5` (Hellinger `< 1e-6`)

### Requirement: Default-on monotonic training history and WSD probe snapshots
Closed-loop `psfr pretrain` and `psfr train` SHALL write one rank-0 JSONL line per update in `<stem>.history.jsonl` (`global_step`, `epoch`, `lr`, grad norms, losses, post-step `LayerScale` RMS, validation) keeping `global_step < start_global_step` on `--resume`/`--branch-from`, and write `< 25 MB` (`<= 1 MB`/file) `<stem>.probes/` snapshots (with `veran_phase_rms_rad` on OTF heads) iff `--val-manifest` or `--probe-exposure` is set and `--no-probes` is false.

#### Scenario: Monotonic history retention and parent non-mutation across resume and branch-from
- **GIVEN** a supervised `psfr train` run on `SPECULA` exposures (`[B, T, 224, 224]` `electrons` at `700 nm`, `[B, T, 702]` `1`-step delayed DM commands in `nm` RMS wavefront OPD, `residual_phase` in `rad` at `1250 nm`, and `128 x 128` J/K stamps) with `--val-manifest` under `--schedule wsd` producing `<stem>.pt`, `<stem>.stable.pt`, `<stem>.history.jsonl`, and `<stem>.probes/`
- **WHEN** an interrupted run resumes via `--resume` and a second run branches via `--branch-from <stem>.stable.pt` (`--consistency-weight 0.1`) into `<branch>.pt`
- **THEN** `<stem>.history.jsonl` and `<branch>.history.jsonl` retain strictly records with `global_step < start_global_step` before appending new post-step updates (`epoch` validation folded onto epoch-closing updates) so every JSONL line has a unique strictly increasing `global_step` (`0, 1, ...`), post-step `LayerScale` RMS and `step_{s:06d}.npz` reflect weights immediately after update `s` (omitting the `"phase_decoder"` bucket cleanly when `phase_decoder is None`), `<stem>.history.jsonl` and `<stem>.probes/` remain unmodified by `--branch-from`, and total `<stem>.probes/` size is `< 25 MB` (`<= 1 MB` per snapshot)

#### Scenario: WSD-aware probe cadence and CLI probe overrides
- **GIVEN** `psfr train` (under `pixel_softmax`, `veran_otf`, and `unified_otf`) and `psfr pretrain` invocations across miniature `SPECULA` manifests
- **WHEN** training runs without `--val-manifest`/`--probe-exposure`, with `--val-manifest`, with `--probe-exposure <dir>`, and with `--val-manifest --no-probes`
- **THEN** omitting both `--val-manifest` and `--probe-exposure` (or passing `--no-probes`) writes zero `.probes/` files while still writing `<stem>.history.jsonl`, whereas `--val-manifest` probes `val_records[0]` (and `--probe-exposure <dir>` probes `<dir>`) across log-spaced warmup, sparse plateau, and dense WSD `1 - sqrt(t)` cooldown steps (`psfr train` saving `47`-bin `lam/D` `dex`, `u/(D/lam)` MTF, `float16` pupil phase `rad` slices, `float32` linear PSF intensity panels preserving seeing halos down to `eps = 1e-12`, and—when `psf_head` is in `{"veran_otf", "unified_otf"}`—zero-extra-pass piston-free on-axis `(0, 0)` coherent phase RMS `veran_phase_rms_rad` in `1250 nm` `rad` over `pupil > 1e-6`, equaling `phase_rms_rad` within `atol=1e-6` on `unified_otf`; `psfr pretrain` saving `float16` `sinh`-inverted `electrons` spots, `702`-mode DM `nm` OPD slices, and masked MSEs)

### Requirement: Memory-bounded query-sliced probe bundle export
`psfr probes` SHALL export a `< 100 MB` `probe_bundle/` on `cpu`, `mps`, or `cuda` without FFmpeg/Node in `--demo` or checkpoint mode, stacking `run_id`-matched `0.2 s` windows in `O(1)` memory, accepting `veran_otf` or `unified_otf` in `--veran-otf-checkpoint` (rejecting `pixel_softmax` or mismatched `long_psf`), storing linear PSFs in `float32`, and extracting query-sliced phase/PSF attention, `omega` maps, PCA RGB tokens, and OTF slices without `[heads, N_all, N_all]`.

#### Scenario: Exact float32 query-sliced attention parity without full-exposure matrix materialization
- **GIVEN** a **PSF-Reconstruction Transformer** (`encoder_pairs >= 1`, `pixel_softmax`, `veran_otf`, or `unified_otf`) on an exposure with `T` frames, `A` illuminated subapertures (`32 x 32` grid on `D = 7.92223 m`), `num_registers >= 1`, and `12` DM command tokens (`702` modes in `nm` OPD), alongside encoded token matrices `X`, sign-flipped `-X`, and row-permuted `P @ X`
- **WHEN** query-sliced attention extraction (`N_sel <= 32` PSF queries, `N_sel <= 8` phase tiles or `(0, 0)` spatial pupil query patches when `phase_decoder is None`, up to `min(3, encoder_pairs)` register stages) and `project_tokens_pca_rgb` execute
- **THEN** extracted `float32` query-row attention probabilities sum to `1.0` (`atol=1e-6`), match dense reference slices (`rtol=1e-5, atol=1e-6`) without allocating `[heads, N_all, N_all]` or duplicating OTF decoder forwards, `project_tokens_pca_rgb(-X)` matches `project_tokens_pca_rgb(X)` (`atol=1e-5`), and `project_tokens_pca_rgb(P @ X)` equals `P @ project_tokens_pca_rgb(X)` (`atol=1e-5`)

#### Scenario: Demo preview seeding, O(1) multi-window long-exposure stacking, and progressive ablation export
- **GIVEN** `--demo` mode or checkpoint mode (`--checkpoint` using `pixel_softmax`, `veran_otf`, or `unified_otf`, `W >= 1` `run_id`-matched windows, optional `--long-psf-dir`, `--veran-otf-checkpoint` pointing to a `veran_otf` or `unified_otf` checkpoint, and ablation flags), alongside invalid inputs (`--veran-otf-checkpoint` pointing to a `pixel_softmax` checkpoint, or `--long-psf-dir` with wrong `sample_kind`, mismatched `run_id`, mismatched field grid, or invalid `n_frames`)
- **WHEN** `ultimate-project psfr probes` executes on valid inputs (with a dict-access proxy tracking keys read by `digital_paper.py`) versus each invalid checkpoint/reference input
- **THEN** invalid `--veran-otf-checkpoint` and mismatched `--long-psf-dir` inputs raise `ValueError`, valid runs (including `--checkpoint` with `psf_head="unified_otf"` where `phase_decoder is None`) emit a `< 100 MB` `probe_bundle/` whose exported `.npz` keys across `fig01`..`fig08` match the set of keys read by `render_paper_suite` and `export_web_companion_bundle` bidirectionally in both `--demo` and checkpoint modes, store all linear PSF stamps in `float32`, accumulate `O(1)` window stacks matching `--long-psf-dir` (`L1 <= 1e-5`), maintain `fig04` `(0, 0, 1250 nm)` continuity (`atol=1e-5`), and resolve companion `.history.jsonl`/`.probes/` waterfalls

### Requirement: Journal-native multi-figure static and video rendering
`psfr render-paper` SHALL render all 8 **PSF-Reconstruction Transformer** figures (`fig01` through `fig08`) on CPU from `probe_bundle/` at `7.1 in` (`180 mm`) width as 300 DPI `.pdf` (`Type 42`) and `.png` twins plus even-pixel 20 fps `yuv420p` H.264 `.mp4` movies with tested default `max_video_frames=None` pacing (and `.webp` -> `.gif` animated fallback), explicit `D = 7.92223 m` units, locked colors, and `"PREVIEW DATA"` iff `is_preview=true`.

#### Scenario: Seven-figure physical accuracy, dimensions, even-pixel video geometry, and fallback
- **GIVEN** a `probe_bundle/` generated in `--demo` or checkpoint mode
- **WHEN** `ultimate-project psfr render-paper` runs both with capped `--max-video-frames` and default uncapped `max_video_frames=None` pacing, with `imageio-ffmpeg` available, with `imageio-ffmpeg` blocked (`.webp` fallback), and with both `imageio-ffmpeg` blocked and WebP animation saving forced to fail (`.gif` fallback)
- **THEN** all 8 figures (`fig01_exposure_cinema`..`fig08_polychromatic_filter_otf`) emit `2130 px`-wide (`300 DPI`, `7.1 in`) `.pdf` (`Type 42`) and `.png` twins plus even-dimension `20 fps` `.mp4` movies (or `.webp` when `imageio-ffmpeg` is absent, falling back cleanly to non-empty multi-frame `.gif` when WebP save fails), default `max_video_frames=None` executes `_fig01_pace`, `_fig05_pace`, and end-frame hold pacing without index errors, every figure labels the model **PSF-Reconstruction Transformer** with explicit units (`nm` OPD, `electrons` at `700 nm`, `rad` at `1250 nm`, `arcsec`, `mas`, `lam/D`, `dex`, `u/(D/lam)`), locks `fig04` y-limits and `fig07` passband MTF bounds, and displays `"PREVIEW DATA"` iff `is_preview == true`

### Requirement: Interactive digital paper web companion delivery
The standalone Vite + Vue 3 web companion in `paper_companion/` SHALL consume compact `allow_nan=False`-validated JSON and PNG/WebP assets exported by `psfr render-paper` (in both `--demo` and checkpoint modes) to present a scrollable interactive article on the **PSF-Reconstruction Transformer**, providing `Light Editorial <-> Dark Observatory` theming, `"PREVIEW DATA"` surfacing when `is_preview=true`, and interactive controls across all 8 figures.

#### Scenario: Production Vite build and interactive 7-figure companion asset contract
- **GIVEN** companion JSON and image assets exported by `psfr render-paper --companion-dir` from both a `--demo` `probe_bundle/` and a single-checkpoint `probe_bundle/` (whose `.npz` files carry intentional `NaN` sentinels for omitted optional ablations), plus a synthetic payload containing an un-sanitized `NaN` float
- **WHEN** `export_web_companion_bundle` serializes `companion_manifest.json` and `fig01.json`..`fig08.json` with `allow_nan=False` and `npm run build` executes inside `paper_companion/` (when present)
- **THEN** both `--demo` and checkpoint exports serialize strictly valid RFC 8259 JSON (`0` `NaN`/`Infinity` tokens under `json.loads(..., parse_constant=reject)`), any un-sanitized `NaN`/`Infinity` float fails fast with `ValueError` at export time, and when `paper_companion/` is present `npm run build` exits `0`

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
Closed-loop optimizers SHALL accept `--beta1` (`0.9`) and `--muon-momentum` (`0.95`). `psfr lr-range` (`--lr-beta 0.90`) SHALL sweep `--objective {supervised,pretrain}` (stepping supervised runs on unweighted `V_ref = L_phase + L_hellinger + L_flux`, or via `--recompute-only`), bracketing `[lr_low, lr_high]` in `log(lr)`. `psfr sobol-sweep` SHALL run 3D Sobol trials (with optional Veran parity weights), DDP, and divergence stopping.

#### Scenario: Closed-loop LR-range suggestion and reproducible single-trial vs all-trial Sobol sweep execution
- **GIVEN** miniature indexed SPECULA `train.csv` and `val.csv` manifests (`[B, T, 224, 224]` `electrons` at `700 nm`, `1`-step delayed DM commands, `1250 nm` `rad` phase, and `128 x 128` J/K PSFs)
- **WHEN** `ultimate-project psfr lr-range` runs for both `--objective supervised` (including `--psf-head veran_otf` passed with `--shape-loss sg_chi2` versus `--shape-loss hellinger`) and `--objective pretrain`, and `ultimate-project psfr sobol-sweep` runs `--qr-draws 4` across all trials versus single-trial `--trial-index 2` (including `--psf-head veran_otf --shape-loss sg_chi2 --veran-phase-anchor-weight 0.05 --veran-fov-smooth-weight 0.01`)
- **THEN** supervised `psfr lr-range` steps and logs canonical unweighted `V_ref = L_phase + L_hellinger + L_flux` identically regardless of `--shape-loss` / weight flags (`rtol=0, atol=0` on identical seeds) and writes step CSV logs containing `step`, `lr`, smoothed/raw total and per-term losses, `muon_grad_norm`, and `adamw_grad_norm` plus a JSON/CSV suggested `[lr_low, lr_high]` window, `psfr sobol-sweep` steps `veran_otf` trials with the configured `--shape-loss` and zero-extra-pass Veran parity regularizers (recording `veran_phase_anchor_loss` and `veran_fov_smooth_loss` columns when active while ranking trials by unweighted held-out `V_ref`), `psfr sobol-sweep --trial-index 2` evaluates the exact same deterministic `(lr, beta1, weight_decay)` draw and trace CSV (`trial_0002.csv` + per-trial summary) as trial `2` of the full sweep without overwriting sibling array trials, and `psfr train`/`psfr pretrain` propagate `--beta1` into `AdamW` `betas=(beta1, 0.95)` and `--muon-momentum` into `Muon`

#### Scenario: Plateau-invariant steepest-descent-to-knee window estimation and manifest-free CSV recomputation
- **GIVEN** a `200`-step closed-loop MultiMAE LR-range CSV (`1e-6` to `3e-2`, `[B, T, 224, 224]` `700 nm` SHWFS `electrons` and `[B, T, 702]` `1`-step delayed DM commands in `nm` RMS wavefront OPD at `2 ms` cadence on Subaru `D = 7.92223 m`) whose raw loss follows an analytical sigmoid transition from `4.64` (`asinh(electrons)` spot background `3.54` plus unit-variance normalized DM `1.10`) with steepest descent centered at `lr_0 = 6e-4` down to a flat high-LR shelf `2.30` across `[2e-3, 3e-2]` originally recorded under `--lr-beta 0.98`
- **WHEN** `ultimate-project psfr lr-range --recompute-only --outdir <dir>` executes on CPU without a training manifest (using default `--lr-beta 0.90`), and when the loss trajectory is positively affine-rescaled (`a * L(lr) + b` with `a > 0`) or its flat high-LR shelf is extended from `3e-2` to `1e-1`
- **THEN** `--recompute-only` exits `0` without GPU or manifest allocation, rewrites `smooth_train_loss` with `beta = 0.90` (`atol=1e-7`) while preserving all per-term (`spots_loss`, `dm_loss`) and `muon_grad_norm`/`adamw_grad_norm` columns, emits `lr_low <= 6e-4 <= lr_high <= 1e-2` strictly below the `3e-2` boundary with `anchor_lr == sqrt(lr_low * lr_high)` (`rtol=1e-6`), and keeps `[lr_low, lr_high]` invariant under positive affine loss rescaling (`rtol=1e-6`) and high-LR flat-shelf extension (`rtol=5e-2`)

### Requirement: Opt-in rank-0 closed-loop TensorBoard telemetry and Sobol HParams
Closed-loop `psfr pretrain`, `train`, `eval`, `lr-range`, and `sobol-sweep` SHALL accept optional `--tb-logdir`, lazily initializing a rank-0 TensorBoard writer (raising `ImportError` only when `--tb-logdir` is set and `tensorboard` is missing, setting `purge_step=start_global_step` on `--resume`, and omitting histograms) to stream scalars (including `train/loss_veran_*` and `probe/veran_phase_rms_rad`), 2x3 WSD probe and `eval` figures, and per-trial Sobol `HParams`.

#### Scenario: Rank-0 TensorBoard scalars, WSD probe figures, and resume/branch continuity
- **GIVEN** miniature SPECULA exposures (`[B, T, 224, 224]` `electrons` at `700 nm`, `1`-step delayed `[B, T, 702]` DM commands in `nm` OPD, `1250 nm` `rad` `residual_phase`, and `128 x 128` `0.5 * lambda / D` J/K PSFs at `1250/2200 nm` across `±10.5 arcsec` on `D = 7.92223 m`)
- **WHEN** `psfr pretrain` and `psfr train` (under both `pixel_softmax` and `veran_otf` with `--veran-phase-anchor-weight 0.05 --veran-fov-smooth-weight 0.01`) execute with `--tb-logdir` across initial training, mid-epoch `--resume`, and `--branch-from <stem>.stable.pt`
- **THEN** rank 0 writes valid TensorBoard event files containing finite step losses (including `train/loss_veran_phase_anchor` and `train/loss_veran_fov_smooth` when active), `lr`, `Muon`/`AdamW` gradient norms, periodic `LayerScale` RMS, periodic and epoch validation scalars, probe scalars (including `probe/veran_phase_rms_rad` on `veran_otf`), and 2x3 WSD probe figures (`rad` piston-removed J-band pupil phase/residual with `R_coh RMS` annotated in the suptitle when `veran_phase_rms_rad` is present, `log10` J/K PSFs, `lam/D` `dex` + `u/(D/lam)` MTF for `psfr train`; `sinh`-inverted `electrons` spots + `100%` DM-dropout `nm` OPD for `psfr pretrain`) with zero `params/*` or `grads/*` histogram tags, `--resume` sets `purge_step=start_global_step` so post-resume scalar steps match `<stem>.history.jsonl`, `--branch-from` logs strictly steps `>= start_global_step` without mutating the parent `--tb-logdir`, and non-zero DDP ranks create zero event files

#### Scenario: LR-range and Slurm-array Sobol HParams TensorBoard logging and fail-fast ImportError
- **GIVEN** miniature indexed SPECULA `train.csv` and `val.csv` manifests and a saved supervised checkpoint
- **WHEN** `psfr lr-range`, `psfr sobol-sweep` (`--trial-index`, multi-trial, and `--aggregate-only`), and `psfr eval` execute with `--tb-logdir` when `tensorboard` is installed versus when `sys.modules["tensorboard"] = None`
- **THEN** `psfr lr-range` logs `lr_range/*` step curves and suggested `[lr_low, lr_high]` scalars, `psfr sobol-sweep` writes each trial `k` into disjoint `<tb_logdir>/trial_{k:04d}/` with `sweep/*` scalars (including `sweep/loss_veran_phase_anchor` and `sweep/loss_veran_fov_smooth` when active) and `HParams` (`lr`, `beta1`, `weight_decay`, `objective` mapped to `hparam/best_val_loss`, `hparam/final_train_loss`, `hparam/diverged`) while `--aggregate-only` leaves existing trial event files untouched, `psfr eval` logs `eval/*` wide-field scalars and `eval/widefield_wing_and_mtf` (plus `eval_10s/*`, `eval/widefield_wing_and_mtf_10s`, `eval/probe_10s_phase_psf_mtf`, and OTF-head `eval/polychromatic_ircs_10s` when `dataset/long_exposures/` is present) on rank 0, and passing `--tb-logdir` on any of those subcommands with `tensorboard` blocked raises `ImportError` before allocating GPU updates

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
- **GIVEN** `[B, T, 256, 256]` multi-frame wavefront sequences combining turbulent speckles (`RMS >= 0.8 rad` at `1250 nm`), large static off-center tip/tilt (`+24.0 px` focal shift at `1250 nm`), and zero-mean frame-to-frame temporal windshake (`[+10.0 px, -10.0 px, +10.0 px, -10.0 px]`) queried across `1%` narrowband (`Br-gamma`), `11`-slice broadband `H` (`1490..1780 nm`), and `300+`-slice SVO filter tables
- **WHEN** pure-CPU batch-invariant `P = min(M, max(3, ceil(2.5 + 25.0 * delta_s)))` Chebyshev evaluation with `O(P)` slice streaming and folded DTFT `(tilt + DAR)` shifts is compared against exact `M`-wavelength `512 x 512` FFT propagation and single-item vs co-batched evaluation
- **THEN** broadband and narrowband `[B, 128, 128]` PSF stamps match exact slice-by-slice propagation within `atol=1e-5` (Hellinger `< 1e-6`), single-item and co-batched predictions are batch-invariant (`atol=1e-7`), and peak coherent OTF storage scales as `O(P)` rather than `O(M)`

### Requirement: Short-exposure multi-token hybrid coherent and Cholesky-Hann uncertainty OTF decoding
The CNN-free `veran_otf` decoder SHALL query unique `(x, y)` coordinates via `G_q x G_q` pupil tokens plus `1` summary token across checkpointed fused SDPA blocks (depth `3`, `LayerScale` `1e-4`, hoisted `K/V`, `fp32` query stream) to predict symmetric zero-piston QR-Zernike (`n <= 6` over `pupil > 1e-6`) plus `1.25D` Fourier phases (`R_coh`) and a log-variance-conditioned `3`-param Cholesky tip-tilt plus compact log-Hann PSD (`R_uncert`), fusing `R_total = R_coh * R_uncert`.

#### Scenario: Gibbs-free QR-orthonormal Zernike polynomial representation and 90-degree-symmetric padded Fourier synthesis
- **GIVEN** a calibrated Subaru `[256, 256]` pupil (`D = 7.92223 m`, `D_sec = 2.59767 m`, `4` asymmetric `51.75 deg` spiders) and a `veran_otf` PSF decoder (`zernike_max_order = 6`, `coherent_fourier_max_cycles = 32`)
- **WHEN** the `27` precomputed piston-free QR-orthonormal Zernike basis maps over `pupil > 1e-6` and the `1.25 D` (`320 x 320`) coarse-patch Fourier filter are evaluated on `[B, T, Q_f, G_q^2, dec_dim]` spatial tokens and 90-degree-rotated Nyquist inputs
- **THEN** the `27` Zernike modes have zero spatial mean over `pupil > 1e-6` (`atol=1e-6`), unit Gram matrix `(Q^T Q) / N_illum == I_27` (`atol=1e-5`), `< 1e-6` projection error on linear tip/tilt, defocus, and coma without rim Gibbs ringing, and exact 90-degree `(x <-> y)` rotational Fourier symmetry cropped to zero-piston `[256, 256]` illuminated phase

#### Scenario: Step-0 anti-shielding, log-variance seeing sensitivity, T=1 stability, and bounded OOD field invariants
- **GIVEN** a freshly initialized `3`-layer `veran_otf` PSF decoder (`LayerScale(1e-4)`, explicit `float32` query residual stream, `uncert_mean_norm`, `uncert_std_norm` plus `T > 1`-gated `0.5 * log(u_var + 1e-5)`, bounded `(cos 2a, sin 2a)` invariants, `-3.0` `softplus` bias on `3` Cholesky tip-tilt logits and `6` unit-variance compact log-Hann rings with isotropic-only outer ring `r = 5` -> `29` logits) evaluated under `bfloat16` autocast across `T = 1` and `T > 1`, scaled sub-exposure temporal jitter (`1x` vs `4x`), and out-of-domain coordinates `|x| > field_radius_arcsec`
- **WHEN** forward and backward passes execute and individual Cholesky tip-tilt versus compact log-Hann templates are inspected
- **THEN** no `torch.rms_norm` dtype-mismatch warning is emitted under `bfloat16` autocast, scaling temporal jitter variance changes `uncert_head` features monotonically (`max abs diff > 0`), `T = 1` zeroes the temporal-dispersion channels cleanly without `316x` floor amplification, out-of-domain coordinates `|norm_xy| > 1.0` emit a `UserWarning` and clamp radially without quadratic `D_sigma2` blowup, step-0 `R_uncert` exceeds `0.90` at mid-pupil lags, and all 3 `PSFQueryBlock`s and optical heads receive finite non-zero gradients while two-level checkpointing + `K/V` hoisting bound saved autograd tensors across `T`

#### Scenario: Bochner PSF non-negativity, exact diffraction bandlimit cutoff, and zero-CNN parameter partitioning
- **GIVEN** arbitrary finite `[B, T, A, dim]` encoded telemetry (`T = 100` frames, `otf_frame_chunk = 4`), extreme uncertainty logits, and 1D broadband, narrowband, or monochromatic filter queries across `900..2500 nm` (including IRCS `20.57` and `52.77 mas/px`)
- **WHEN** `VeranFieldPSFDecoder` synthesizes `R_coh`, `D_sigma2`, `R_uncert`, `R_total`, unclamped Matrix DTFT intensities (prior to `.clamp_min(0.0)`), and final `[B, Q, 128, 128]` PSF stamps
- **THEN** pre-clamp `D_sigma2 >= -1e-6`, `R_coh(0, 0) == R_uncert(0, 0) == R_total(0, 0) == 1.0 + 0j` (`atol=1e-6`), `|R_total(ell)| <= R_total(0, 0).real + 1e-6` everywhere, `R_total(-ell) == conj(R_total(ell))` (`atol=1e-6`) with exact `0.0` outside the `2D / lambda` pupil-autocorrelation support, **unclamped** DTFT intensities satisfy `raw.min() >= -1e-6` without relying on `.clamp_min(0.0)` to hide unphysical non-Bochner OTFs, stamp total flux lies in `(0.0, 1.0 + 1e-5]`, radial MTF vanishes beyond `u = D / lambda_m` (`atol=1e-6`), and zero `nn.Conv2d`/`nn.ConvTranspose2d` modules exist inside `psf_decoder`

### Requirement: Surgical pixel_softmax crop-flux readout calibration
Closed-loop `psfr calibrate-flux` SHALL recalibrate strictly `psf_decoder.flux.{weight, bias}` (`psf_head=="pixel_softmax"`, rejecting `veran_otf` and `unified_otf`) on `1x` step-mean stamps (`<= 1 window/run_id x 64` stratified fields + optional `8` on-axis `1170..2310 nm` Fraunhofer anchors) via Fisher-Cholesky + ridge `L-BFGS`, keeping non-flux weights bitwise identical (`torch.equal`), saving `<ckpt>.pre_fluxcal.pt` or `--output`, and popping `flux` `AdamW` states.

#### Scenario: Bitwise non-flux preservation, Parseval crop-flux recovery, companion safety, and shock-free branch-from
- **GIVEN** `pixel_softmax` checkpoints (`<stem>.pt`, `<stem>.best.pt` sharing step-`N` non-flux weights, and `<stem>.stable.pt` at pre-cooldown step `N_s < N`, saved under either `2`-group `encoder_lr_scale == 1.0` or `4`-group `encoder_lr_scale != 1.0` `AdamW`) trained on `1 / 100` double-divided targets alongside `1x` step-averaged SPECULA exposures (`[B, T, 224, 224]` `700 nm` `electrons`, `[B, T, M]` `1`-step delayed DM commands in `nm` OPD, `1250 nm` `rad` `residual_phase.npy`, and `128 x 128` J/K stamps) plus `veran_otf` and `unified_otf` checkpoints
- **WHEN** `ultimate-project psfr calibrate-flux` executes in-place (with `--include-companions` and default `8` on-axis `1170..2310 nm` Fraunhofer chromatic anchor queries) or with `--output`, is invoked on the `veran_otf` and `unified_otf` checkpoints, and `psfr train --branch-from <stem>.stable.pt --consistency-weight 0.1` runs afterward
- **THEN** both `veran_otf` and `unified_otf` raise `ValueError` without modifying files, every non-flux `state_dict()` parameter across `<stem>.pt`, `<stem>.best.pt`, and `<stem>.stable.pt` remains bitwise identical (`rtol=0, atol=0`), `<ckpt>.pre_fluxcal.pt` backups are written atomically before in-place replacement (preserving `settings` and `schedule` while recording `flux_head_calibration`), `--include-companions` reuses cached `q_norm` strictly when non-flux tensors match bitwise (`<stem>.pt` vs `<stem>.best.pt`) and re-extracts `q_norm` for `<stem>.stable.pt`, calibrated predicted stamps satisfy `0.0 < sum <= 1.0` across `1170..2310 nm` while cutting `1x` crop-flux MAE by `> 10x` and leaving piston-free phase RMS and unit-flux Hellinger unchanged (`atol=1e-7`), and popping the 2 `psf_decoder.flux` entries from `optimizers["adamw"]["state"]` (without requiring `torch.optim.Muon`) enables `--branch-from <stem>.stable.pt` to step cleanly with step-`1` AdamW bias correction on `flux` and preserved step-`N_s` moments on all other parameters

### Requirement: Unified zero-extra-pass on-axis phase and dyadic-octave polychromatic OTF decoding
When `psf_head=="unified_otf"`, the model SHALL omit the standalone phase decoder, decode zero-piston `1250 nm` `rad` pupil phase and wide-field PSFs from one 2D-RoPE query decoder (`4`-moment pupil conditioning, un-collapsed QR-Zernike + `4`-connected petal basis orthogonal to `k_max=64` `1.25D` Fourier modes, and `9` dyadic-octave `1/k^2` all-anisotropic log-Hann rings + `3`-param Cholesky tip-tilt), reusing `(0, 0)` coherent phase with zero extra pass.

#### Scenario: Zero-extra-pass 1250 nm on-axis phase identity, zero piston drift, and mismatched phase-pupil rejection
- **GIVEN** an exposure transformer configured with `psf_head="unified_otf"` on a `[256, 256]` calibrated Subaru pupil (`ref_nm = 1250.0`), `[B, T, 224, 224]` SHWFS frames in `electrons` at `700 nm`, `[B, T, 702]` DM commands, `[B, Q, 3]` queries either including `(0.0, 0.0, 1250.0)`/`(0.0, 0.0, 2200.0)` or containing strictly off-axis coordinates (`|x| > 1.0 arcsec`), and an invalid instantiation passing a `[320, 320]` `phase_pupil_amplitude` alongside a `[256, 256]` `pupil_amplitude`
- **WHEN** `model(frames, dm_commands, queries)`, `model.decode_phase(memory)`, and the mismatched-pupil constructor execute
- **THEN** `model.phase_decoder` is `None`, mismatched `phase_pupil_amplitude.shape != pupil_amplitude.shape` raises `ValueError` at initialization, `outputs["phase_j_rad"]` has shape `[B, T, 256, 256]` in `1250.0 nm` `rad` with zero spatial mean over `pupil > 1e-6` (`atol=1e-6`) and exact `0.0` outside `pupil > 1e-6` (`rtol=0, atol=0`), `outputs["phase_j_rad"]` matches `model.decode_phase(memory)` within `rtol=1e-5, atol=1e-6` whether `(0.0, 0.0)` is queried at `1250.0 nm`, `2200.0 nm`, or absent from `queries`, and queries containing `(0.0, 0.0)` execute cross-attention for `(0.0, 0.0)` strictly once across both `outputs["psf"]` and `outputs["phase_j_rad"]`

#### Scenario: Smooth 4-moment pupil patch conditioning and hoisted unshifted 2D pupil Axial RoPE co-registration
- **GIVEN** a `unified_otf` decoder on `[256, 256]` pupils (`patch_grid = 32`, `8 x 8` spatial query patches + `1` summary token per sky coordinate), two pupil calibrations sharing identical patch mean `mean(A)` on one `32 x 32` patch while differing in sub-patch spider centroid `(mean(A*dx), mean(A*dy))` or second moment `mean(A^2)`, and `Q_f >= 4` distinct field coordinates across `T` frames
- **WHEN** field query tokens and cross-attention keys/values are projected and evaluated
- **THEN** the `4`-moment pupil patch projection distinguishes the two sub-patch obscuration geometries (`max abs diff > 0`) while varying continuously (`Lipschitz` smooth, zero jump discontinuity) under continuous gray-edge apodization shifts, `8 x 8` spatial query patches rotate by unshifted 2D pupil Axial RoPE coordinates on `[-16, +16]^2` (`1.0` rotary unit per `32`-grid subaperture) co-registered with illuminated SHWFS subaperture keys while the summary query token, DM command keys, and telemetry context keys receive identity `(0.0, 0.0)` rotary coordinates, and rotated key/value tensors `(K_rot, V)` are projected once per block per exposure independent of `Q_f`

#### Scenario: Spatially un-collapsed QR Zernike plus spider-petal basis and orthogonal k_max=64 Fourier synthesis
- **GIVEN** a calibrated `[256, 256]` Subaru pupil (`4` `51.75 deg` spiders partitioning `pupil > 1e-6` into `4` `4`-connected petals) versus a single-component unobstructed circular `[64, 64]` pupil, and a `unified_otf` decoder (`zernike_max_order = 6`, default `coherent_fourier_max_cycles = 64`, `20 x 20` patches -> `160 x 160` coarse grid inside `320 x 320`)
- **WHEN** the low-order modal basis `Q_low` (`27` Zernikes + `3` petals = `30` modes on Subaru; `27` modes on the unobstructed disk), spatially un-collapsed modal readout Jacobian, and `1.25 D` padded Fourier branch `phase_fourier` are evaluated
- **THEN** `Q_low` has zero spatial mean over `pupil > 1e-6` (`atol=1e-6`), unit Gram matrix `(Q_low^T Q_low) / N_illum == I` (`atol=1e-5`), `< 1e-6` projection residual on pure petal-piston Low-Wind-Effect steps as well as tip/tilt/defocus/coma, full row rank (`rank == N_low`) of the modal readout Jacobian with respect to spatial tokens `[G_q^2, dec_dim]` (including all antisymmetric modes `m != 0`), and exact pupil-inner-product orthogonality `<phase_fourier, Q_low_k>_pupil == 0` (`atol=1e-5`) and zero mean (`atol=1e-6`) for every Fourier input

#### Scenario: Dyadic-octave 1/k^2 all-anisotropic log-Hann PSD partition of unity and 32 lambda/D wing continuity
- **GIVEN** default `unified_otf` `9`-ring dyadic-octave `1/k^2` log-Hann radial templates (`f_r = 0.5 * 2^r` for `r = 0..8` spanning `{0.5, 1, 2, 4, 8, 16, 32, 64, 128} cycles/D` on `N_fft = 512`) and `4` even angular harmonics `{cos 2phi, sin 2phi, cos 4phi, sin 4phi}` across all `9` rings (`3 + 9 * 5 = 48` uncertainty logits), plus a closed-loop `[T, 256, 256]` residual phase sequence (`1250 nm` `rad`) with smooth Kolmogorov wing power across `16..45 cycles/D`
- **WHEN** template variance medians, log-frequency partition of unity, Bochner OTF bounds, and best-fit `unified_otf` (`k_max = 64`, `9` octave rings) versus `veran_otf` v1 (`k_max = 32`, `6` `k^(-11/3)` rings) `128 x 128` (`0.5 * lambda / D`) J/K radial `dex` profiles are evaluated across `22..42 lambda/D`
- **THEN** unnormalized radial log-Hann windows sum to `1.0` (`atol=1e-6`) across `0.5 <= f <= 128.0 cycles/D`, each normalized ring template has `2.0 * template.mean() == 1.0` (`atol=1e-6`), `DC == 0.0`, and variance median within `20%` of `0.5 * 2^r cycles/D` for `r = 0..7`, outer ring `r = 8` responds to `{cos 4phi, sin 4phi}` logits (`max abs diff > 0`) while preserving `D_sigma2 >= 0` and unclamped Matrix DTFT PSF `min >= -1e-6`, and `unified_otf` reduces peak `32..36 lambda/D` radial `dex` wing error by `> 3x` (`<= 0.020 dex` in both `J` and `K`) relative to `k_max = 32` + `6`-ring `veran_otf` v1

### Requirement: Bundled offline Subaru IRCS J, H, and Kp broadband filter curves
The optical subsystem SHALL bundle offline measured Subaru IRCS `J` (`~1.25 um`), `H` (`~1.63 um`), and `Kp` (`~2.12 um`) transmission curves (defaulting to `pixel_scale_mas=20.57`, `pixel_integration=True`, `zenith_angle_deg=0.0` on `D = 7.92223 m` while keeping `canonical_{j,h,ks}_filter` intact), and `psfr eval` SHALL use `("IRCS_J", "IRCS_H", "IRCS_Kp")` as its default `polychromatic_on_axis` filter suite for OTF heads.

#### Scenario: Offline Subaru IRCS J, H, and Kp effective wavelengths, passband trimming, and 20.57 mas/px pixel-integrated O(P) Chebyshev parity
- **GIVEN** a network-isolated runtime environment (`socket`/network unused), a `[1, T, 256, 256]` `1250 nm` `rad` residual phase sequence (`T >= 4` combining turbulent speckles and off-center tip/tilt) on a calibrated `[256, 256]` Subaru AO188+IRCS pupil (`D = 7.92223 m`), and the bundled `ircs_j_filter()`, `ircs_h_filter()`, and `ircs_kp_filter()` builders
- **WHEN** `ircs_j_filter()`, `ircs_h_filter()`, and `ircs_kp_filter()` are constructed with default arguments (`pixel_scale_mas = 20.57`, `pixel_integration = True`, `zenith_angle_deg = 0.0`) and propagated via `O(P)` `integrated_polychromatic_on_axis_psf(..., use_chebyshev=True)` versus exact slice-by-slice `M`-wavelength Matrix DTFT propagation (`use_chebyshev=False`)
- **THEN** all three curves construct offline without external file downloads, trim `< 1e-3 * T_max` blocking tails while preserving measured laboratory passband structure with effective wavelengths inside `1235..1255 nm` (`IRCS_J`), `1610..1645 nm` (`IRCS_H`), and `2085..2135 nm` (`IRCS_Kp`) and quadrature weights summing to `1.0` (`atol=1e-6`), `canonical_{j,h,ks}_filter` remain unchanged, and `O(P)` Chebyshev `[1, 128, 128]` stamps at `20.57 mas/px` match exact `M`-slice propagation within `atol=1e-5` (Hellinger `< 1e-6`) with Parseval total stamp flux in `(0.0, 1.0 + 1e-5]`

#### Scenario: Sub-pixel-invariant Strehl, FWHM, and EE50 across IRCS 20.57 mas/px J, H, and Kp
- **GIVEN** flat-wavefront (`phi == 0 rad`) on-axis polychromatic stamps synthesized through `ircs_j_filter()`, `ircs_h_filter()`, and `ircs_kp_filter()` at `20.57 mas/px` (`pixel_integration=True`, `zenith_angle_deg=0.0`) on `[256, 256]` Subaru (`D = 7.92223 m`) across sub-pixel tip/tilt shifts `(0.0, 0.0)`, `(0.25, 0.0)`, `(0.5, 0.0)`, and `(0.5, 0.5) px` paired with `PolychromaticDLReference`
- **WHEN** `evaluate_psf_stamp_batch` evaluates `strehl_pred`, `fwhm_over_dl`, and `ee50_over_dl` for each IRCS filter (`IRCS_J` at `~0.635 lam/D/px > 0.5` with `undersampled: true`; `IRCS_H` at `~0.485 lam/D/px <= 0.5` and `IRCS_Kp` at `~0.373 lam/D/px <= 0.5` with `undersampled: false`)
- **THEN** all three IRCS `20.57 mas/px` filters report `strehl_pred == 1.00 +- 0.015`, `fwhm_over_dl == 1.00 +- 0.015`, and `ee50_over_dl == 1.00 +- 0.015` across all sub-pixel shifts without `EE50` collapse

### Requirement: Single-pass 10 s run_id-stacked wide-field and IRCS polychromatic evaluation
`psfr eval` SHALL group manifests by `run_id` across DDP ranks and—when `dataset/long_exposures/` exists (or `--require-long-exposures` is set)—stack `0.2 s` window predictions in `O(1)` `float64` memory against `long_psf` J/K ground truth and `5,000`-frame on-axis `IRCS_J`/`IRCS_H`/`IRCS_Kp` ground truth, writing `summary["long_exposure_10s"]`, `metrics_10s.npz`, `probe_10s.npz`, and rank-0 `10 s` TensorBoard figures.

#### Scenario: Single-pass run_id DDP sharding, zero-untar long_exposures stacking, and 1-rank vs 2-rank DDP parity
- **GIVEN** indexed SPECULA `train.csv` and `val.csv` `.tar` manifests containing `N_obs >= 2` distinct `run_id`s across `reference_profile` and `intermediate_profile` campaigns (`W >= 2` contiguous `0.2 s` windows per `run_id` plus matching `dataset/long_exposures/data-000000.tar` `sample_kind == "long_psf"` with `n_frames == sum_w n_frames_w`), a saved supervised checkpoint (`pixel_softmax`, `veran_otf`, or `unified_otf`), and `--train-manifest train.csv`
- **WHEN** `psfr eval` executes in a single pass on 1 process versus 2-rank `gloo` DDP
- **THEN** each model window is encoded and decoded strictly once across both `0.2 s` and `10 s` outputs, top-level `0.2 s` `summary.json` and `metrics.npz` match window-level ordering (`exp_idx = 0..N_win-1`) for `psfr probes --eval-metrics` compatibility, `summary["long_exposure_10s"]` and `metrics_10s.npz` record `N_obs` stacked `10 s` wide-field J/K (`1250/2200 nm`) model and baseline metrics against `dataset/long_exposures/` (`ground_truth_source == "long_exposures"`, full-observation piston-free `phase_rms_rad`, and `window_vs_long_psf_max_l1 <= 1e-5` when `long_exposures/` equals the exact window average) plus `N_obs` stacked `10 s` on-axis `IRCS_J`/`IRCS_H`/`IRCS_Kp` (`20.57 mas/px`, `zenith_angle_deg = 0.0`) polychromatic metrics on `veran_otf` and `unified_otf`, `probe_10s.npz` captures the `10 s` `16`-star stratified probe for `eval_records[0]`'s `run_id`, and 1-rank and 2-rank DDP `0.2 s` and `10 s` summaries and `.npz` arrays agree within `rtol=1e-6, atol=1e-7`

#### Scenario: Fail-fast rejection of partial run_id window stacks or inconsistent long_exposures availability
- **GIVEN** (a) an evaluation manifest whose `run_id` windows sum to `200` frames against a `5,000`-frame `dataset/long_exposures/` reference (`sum_w n_frames_w != n_frames_long`), (b) a 2-observation manifest where `obs_000` has `dataset/long_exposures/` and `obs_001` is missing `dataset/long_exposures/`, (c) a synthetic unit-test manifest where zero observations have `dataset/long_exposures/` run with default flags versus with `--require-long-exposures`, and (d) a `dataset/long_exposures/` entry with mismatched `run_id` or `field_ids`
- **WHEN** `psfr eval` validates `long_exposures/` references
- **THEN** cases (a), (b), (d), and case (c) with `--require-long-exposures` raise `ValueError` (propagated cleanly across all DDP ranks without hanging), whereas case (c) without `--require-long-exposures` completes `0.2 s` evaluation cleanly and omits `long_exposure_10s`, `metrics_10s.npz`, and `probe_10s.npz` without emitting `UserWarning`s

#### Scenario: Rank-0 10 s TensorBoard wide-field, 2x3 probe, and IRCS polychromatic figures
- **GIVEN** indexed SPECULA `val.csv` observations with `dataset/long_exposures/` evaluated via `psfr eval --tb-logdir <tb_dir>` under `pixel_softmax` and under `unified_otf` (or `veran_otf`)
- **WHEN** rank-0 TensorBoard event files are inspected
- **THEN** rank 0 logs `eval_10s/*` scalars alongside `0.2 s` `eval/*` scalars and writes `eval/widefield_wing_and_mtf_10s` and `eval/probe_10s_phase_psf_mtf` for all three heads plus `eval/polychromatic_ircs_10s` (`IRCS_J`, `IRCS_H`, `IRCS_Kp` at `20.57 mas/px`) for `veran_otf` and `unified_otf` (omitting `eval/polychromatic_ircs_10s` on `pixel_softmax`), while non-zero DDP ranks create zero event files
