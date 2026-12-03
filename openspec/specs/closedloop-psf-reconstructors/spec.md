# closedloop-psf-reconstructors Specification

## Purpose

Defines closed-loop multi-frame Shack-Hartmann wavefront sensor and deformable-mirror exposure encoding, on-axis J-band residual phase reconstruction, frame-order-invariant wide-field PSF query decoding, Fraunhofer optical consistency, and frozen-flow MultiMAE telemetry pretraining for Subaru/ULTIMATE post-processing.

## Requirements

### Requirement: Pupil-selective closed-loop telemetry tokenization
The exposure encoder SHALL tokenize `[B, T, 224, 224]` SHWFS frames in `electrons` (`32 x 32` subapertures of `7 x 7` pixels at `lambda_WFS = 700 nm`, `asinh`-compressed, with subaperture Fourier positional gain initialized to `1.0`) strictly over the `A` illuminated subapertures whose `[256, 256]` pupil `8 x 8` tile has any amplitude `> 0`, paired with `[B, T, 702]` applied DM commands (`12` tokens/frame), `4` registers/frame, and uniformly initialized `[B, N, F]` auxiliary telemetry streams.

#### Scenario: Exact invariance to dark-subaperture detector perturbations
- **GIVEN** a `[256, 256]` static pupil with at least one completely dark `8 x 8` subaperture tile (`pupil == 0` throughout the tile)
- **WHEN** arbitrary electron offsets (`+500 electrons`) are added to the corresponding `7 x 7` SHWFS detector pixels across `[B, T, 224, 224]`
- **THEN** both encoded exposure representations and decoded phase and PSF outputs remain bitwise identical (`rtol=0, atol=0`)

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
The PSF decoder SHALL map `[B, Q, 3]` `(x_arcsec, y_arcsec, wavelength_nm)` queries (`±10.5 arcsec`, `1250/2200 nm`) to `[B, Q, 128, 128]` step-mean stamps via `Pre-RMSNorm` + `QK-RMSNorm` + `LayerScale(1e-4)` (`mlp_ratio=4.0`) cross-attention over subaperture, DM command, and context keys plus final `RMSNorm`, adding `[-1, 1]^2` Fourier and modality/slot embeddings to `K` only (`V` unshifted) before `log1p` softmax (`>= float32`) times `sigmoid` crop flux.

#### Scenario: Exact frame-order permutation symmetry of integrated PSF predictions
- **GIVEN** an encoded exposure memory `(subapertures [B, T, A, dim], commands [B, T, 12, dim], patch_ids [B, T, A])` sharing one static pupil across `T` frames
- **WHEN** the same arbitrary permutation `pi` along the time axis `T` is applied simultaneously to `subapertures` and `commands` before calling the PSF decoder on `[B, Q, 3]` off-axis and on-axis queries
- **THEN** the predicted `[B, Q, 128, 128]` PSF stamps match the unpermuted predictions within `float32` reduction tolerance (`rtol=1e-5, atol=1e-6`) across any `T >= 1`

#### Scenario: Float32 gradient preservation at diffraction-limited peak contrast
- **GIVEN** flat pixel logits with extreme peak contrast `[[0.0, -20.0]]` in `float32` or `bfloat16`
- **WHEN** the spatial PSF softmax normalizer and its gradient with respect to the logits are evaluated
- **THEN** the gradient matches exact `float64` softmax derivatives `(p_0 * p_1, -p_0 * p_1)` within `rtol=1e-5` without underflowing to zero

#### Scenario: Active applied DM command conditioning and key-slot gradient flow
- **GIVEN** an encoded exposure memory with non-empty applied DM command tokens `[B, T, command_tokens, dim]` and finite `[B, Q, 3]` queries
- **WHEN** `memory.commands` is perturbed while holding `memory.subapertures` and `memory.context` fixed, and a scalar PSF loss is backpropagated
- **THEN** predicted `[B, Q, 128, 128]` PSF stamps strictly change (`max abs diff > 0`) and the learned DM command key-slot embeddings receive finite non-zero gradients (`abs().max() > 0`)

### Requirement: Hybrid Muon and AdamW optimizer partitioning
Optimizer group construction SHALL assign hidden 2D `Linear` weight matrices inside all exposure-encoder blocks, phase-decoder blocks, PSF-decoder cross-attention blocks, and MultiMAE pretraining cross-attention blocks (spot and telemetry source heads) to `Muon` (`match_rms_adamw`), and SHALL assign input/key/query embeddings, norms, LayerScale, registers, and phase/PSF/pretraining readout heads to `AdamW` without overlap or omission, persisting both optimizer states on resume.

#### Scenario: Disjoint and complete parameter partitioning across encoder and both decoders
- **WHEN** optimizer parameter groups are constructed for the full exposure transformer
- **THEN** hidden 2D `Linear` weight matrices inside all encoder blocks, phase-decoder blocks, and PSF-decoder cross-attention blocks are assigned to `Muon`, while input/key/query embeddings, norms, LayerScale, registers, and phase/PSF output heads are assigned to `AdamW` with zero parameter overlap or omission

#### Scenario: Disjoint and complete hybrid optimizer partitioning and resume state in MultiMAE pretraining
- **WHEN** pretraining optimizer parameter groups are constructed for a MultiMAE pretrainer (including DM and optional auxiliary source heads) and saved across a `--resume` checkpoint boundary
- **THEN** hidden 2D `Linear` weight matrices inside encoder frame/exchange blocks, the spot cross-attention block, and every telemetry source head cross-attention block are assigned to `Muon` (`lr=2e-4, momentum=0.95, weight_decay=0.05, adjust_lr_fn="match_rms_adamw"`), all remaining trainable parameters are assigned to `AdamW` (`lr=2e-4, betas=(0.9, 0.95), weight_decay=0.05`) with zero overlap or omission, and checkpoint save/resume restores both optimizer states cleanly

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
The closed-loop exposure transformer (`[B, T, 224, 224]` `electrons` at `700 nm`, `[B, T, 702]` DM commands, `[B, Q, 3]` `±10.5 arcsec` `1250/2200 nm` queries -> `[B, Q, 128, 128]` PSFs and `[B, T, 256, 256]` `1250 nm` `rad` phase), MultiMAE pretrainer, propagator, losses, SPECULA readers, and block-scoped `Muon + AdamW` partitioners SHALL import directly from `ultimate_project` without `marimo`, matching `dev.py` bitwise (`rtol=0, atol=0`) and keeping single-frame `MODEL_CHOICES` intact.

#### Scenario: Acyclic zero-marimo package imports and single-frame registry preservation
- **GIVEN** a Python process with `marimo` unavailable (`sys.modules["marimo"] = None`)
- **WHEN** `ultimate_project.models`, `ultimate_project.optics`, `ultimate_project.training`, and `ultimate_project.data` are imported in any order (`models` before `training` and `training` before `models`)
- **THEN** all imports succeed without circular or `marimo` import errors, `ultimate_project.models` exposes `PSFReconstructionTransformer`, `ExposureConfig`, `ExposureMemory`, `TelemetryAdapter`, and `TubeMaskPretrainer`, and single-frame `MODEL_CHOICES` remains `("vit", "unet", "map_twcog", "map_crlb")`

#### Scenario: Exact state_dict and bitwise numerical parity with thin dev.py notebook
- **GIVEN** a fixed RNG seed and synthetic `[B, T, 28, 28]` `electrons`, `[B, T, M]` applied DM commands, `[32, 32]` calibrated pupil amplitude, and `[B, Q, 3]` `1250/2200 nm` field queries
- **WHEN** `PSFReconstructionTransformer` and `TubeMaskPretrainer` are instantiated via `ultimate_project.models` versus via the thin root `dev.py` notebook and evaluated on identical inputs
- **THEN** `state_dict()` key sets and tensor shapes match exactly, encoded memories, `phase_j_rad`, `psf` stamps, `512 x 512` Fraunhofer propagation outputs (preserving Parseval unit-flux conservation and piston invariance), and supervised/pretraining losses match bitwise (`rtol=0, atol=0`), and all four `dev.py` smoke checks plus `1, 3, 12`-pair `interleaved` and `omega` attention schedule traces pass under `pytest`
