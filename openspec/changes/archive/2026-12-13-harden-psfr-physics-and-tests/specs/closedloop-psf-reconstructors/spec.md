# closedloop-psf-reconstructors Specification Delta

## MODIFIED Requirements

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
`FieldPSFDecoder` (`psf_head="pixel_softmax"`, default) SHALL decode strictly 3D `[B, Q, 3]` `(x_arcsec, y_arcsec, wavelength_nm)` monochromatic queries to `[B, Q, 128, 128]` native `0.5 * lambda / D` stamps without `SpectralFilter` methods. `VeranFieldPSFDecoder` (`psf_head="veran_otf"`) SHALL decode deduplicated `[B, Q, 3]` queries, `[B, Q, 2]` + 1D `SpectralFilter` queries, and streamed `accumulate_long_exposure_psf_cube` FoV cubes.

#### Scenario: Exact frame-order permutation symmetry of integrated PSF predictions
- **GIVEN** an encoded exposure memory `(subapertures [B, T, A, dim], commands [B, T, 12, dim], patch_ids [B, T, A])` across `T` frames under `psf_head="pixel_softmax"` (`[B, Q, 3]` queries) and `psf_head="veran_otf"` (`[B, Q, 3]`, 1D `SpectralFilter`, and `accumulate_long_exposure_psf_cube`)
- **WHEN** the same permutation `pi` along `T` is applied to `subapertures` and `commands`, `accumulate_long_exposure_psf_cube` streams windows under `veran_otf`, and `query_filter_psf` or `accumulate_long_exposure_psf_cube` is called on a `pixel_softmax` model
- **THEN** `[B, Q, 128, 128]` predictions match unpermuted outputs within `rtol=1e-5, atol=1e-6`, `veran_otf` streamed FoV accumulation matches explicit `float64` weighted averaging with per-window Ciddor DAR shifts within `atol=1e-6` in `O(1)` memory, `FieldPSFDecoder` exposes neither `query_filter_psf` nor `accumulate_long_exposure_psf_cube`, and calling `model.query_filter_psf` or `model.accumulate_long_exposure_psf_cube` under `psf_head="pixel_softmax"` raises `ValueError`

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

### Requirement: Wing and super-Nyquist spatial-frequency wide-field PSF evaluation
`psfr eval` SHALL decode under `bfloat16` autocast with `float64` reductions across all `1,025` SPECULA monochromatic J/K fields (`1250/2200 nm`), reporting phase RMS, flux, centroid, 3-regime `dex`, 2D Hellinger, ellipticity, radial MTF, unclamped sub-pixel Fourier-peak `Strehl`, continuous sub-pixel `FWHM`, and unit-total-starlight `EE50` (`NaN` if `sum < 0.5`), validating `--train-manifest` disjointness, and running synthetic `polychromatic_on_axis` strictly for `veran_otf`.

#### Scenario: Sub-pixel-invariant Airy, Gaussian, and low-Strehl Kolmogorov-halo Strehl, FWHM, and total-starlight EE50
- **GIVEN** analytical diffraction-limited Airy and Nyquist 2D Gaussian stamps shifted by `(0.0, 0.0)`, `(0.25, 0.0)`, `(0.5, 0.0)`, `(0.5, 0.5)`, and `(0.37, 0.81) px` at Nyquist J-band (`16.27 mas/px`, `scale_lam_d_per_px <= 0.5`), pixel-integrated undersampled IRCS (`52.77 mas/px`, `scale_lam_d_per_px > 0.5`) polychromatic J stamps paired with `PolychromaticDLReference`, a `512 x 512` unit-flux core + `1.0"` Moffat (`beta = 11/6`) halo cropped to `128 x 128` (`F_crop ~ 0.70`), an open-loop stamp with `F_crop = 0.35 < 0.50`, and a super-diffraction `pixel_softmax` spike
- **WHEN** `evaluate_psf_stamp_batch` evaluates `strehl_*`, `fwhm_*_mas`, and `ee50_*_mas` (using `PolychromaticDLReference` pixel-phase-matched references when `scale_lam_d_per_px > 0.5`)
- **THEN** at Nyquist sampling (`<= 0.5 lam/D/px`), sub-pixel-shifted flat-wavefront Airy stamps report `Strehl == 1.00 +- 0.015` and Airy `FWHM` (`1.029 lam/D`), Airy `EE50` (`0.535 lam/D`), and Nyquist Gaussian `FWHM`/`EE50` match closed-form values within `<= 4%` across `(0..0.5) px` shifts; at undersampled IRCS (`52.77 mas/px`), `PolychromaticDLReference` yields `Strehl == 1.00 +- 0.015`, `fwhm_over_dl == 1.00 +- 0.015`, and `ee50_over_dl == 1.00 +- 0.015` across all shifts with continuous non-collapsed `EE50` (zero `0.04 mas` collapse) and emits `undersampled: true` in `polychromatic_on_axis` `by_filter` (while raw unreferenced IRCS `(0.5, 0.5)` aliasing is recorded as strict `xfail`); omitting both `pupil` and `dl_peaks` emits a `UserWarning`; wide-field `psfr eval` guards `|s / s_native - 1| <= 1e-3` and rescales `dl_peaks` by `(s / s_native)^2`; the `F_crop ~ 0.70` seeing-halo stamp recovers true `512 x 512` `EE50` (`raw cumsum == 0.50`, within `<= 3%`); `F_crop < 0.50` returns `NaN` for `ee50`; and super-diffraction `pixel_softmax` spikes report unclamped `strehl_pred > 1.0`

#### Scenario: Analytical sensitivity to super-Nyquist wing perturbations, radial MTF cutoff, and 2D wing ellipticity
- **GIVEN** synthetic step-mean J (`1250 nm`) and K (`2200 nm`) stamps on a `128 x 128` (`0.5 * lambda / D`, `D = 7.92223 m`) grid where candidate A perturbs only outer seeing wings at `r > 16 lambda/D` (`> 32 px`) by `+25%` (`0.0969 dex`) or stretches outer wings along `+x` (`e1 > 0`), and candidate B matches ground truth
- **WHEN** wing and spatial-frequency evaluation metrics are computed
- **THEN** candidate A's `super_nyquist_wings` radial `dex` error matches `log10(1.25)` (`atol=1e-4`) while `core` (`<=2.44 lam/D`) and `ao_control` (`2.44..16 lam/D`) radial `dex` errors remain `0.0` (`atol=1e-7`), anisotropic `+x` wing stretching strictly increases wing `e1` (`> 0`) and 2D `super_nyquist_wings` Hellinger error even if azimuthally rescaled, and radial MTF vanishes beyond `u = D / lambda` (`atol=1e-6`)

#### Scenario: Standalone ground-truth Fraunhofer propagation audit and stratified summary/NPZ output
- **GIVEN** miniature SPECULA exposures across `[-10.5", +10.5"]^2` and distinct `meta.json` `run_id`s alongside an overlapping-`run_id` `--train-manifest`
- **WHEN** `psfr eval` runs with `--check-gt-propagation`, with a `pixel_softmax` `--checkpoint`, with a `veran_otf` `--checkpoint` (plus `--filter-curve` at `52.77 mas/px`), and with an overlapping `--train-manifest`
- **THEN** overlapping `--train-manifest` and evaluation `run_id`s raise `ValueError` before evaluation, wide-field `summary.json` and `metrics.npz` report stratified monochromatic J/K `strehl`, `fwhm_mas`, and `ee50_mas` across zones/campaigns for both `pixel_softmax` and `veran_otf`, `pixel_softmax` omits synthetic `polychromatic_on_axis`, and `veran_otf` records synthetic on-axis `polychromatic_on_axis` `J/H/Ks` diagnostics

#### Scenario: DDP-sharded mean-PSF baseline caching and rank-0 wide-field TensorBoard reporting
- **GIVEN** miniature indexed SPECULA `train.csv` and `val.csv` manifests (`[B, T, 224, 224]` `700 nm` SHWFS `electrons`, `[B, T, M]` `1`-step delayed DM commands in `nm` OPD, `1250 nm` `rad` `residual_phase`, and `128 x 128` `0.5 * lambda / D` J/K stamps across `±10.5 arcsec` on `D = 7.92223 m`), a saved supervised checkpoint, and a stale double-divided (`1 / 100`-scaled) `--baseline-cache` `.npz` file
- **WHEN** `psfr eval` executes on 1 process versus 2-rank `gloo` DDP with `--train-manifest train.csv --baseline-cache <cache.npz> --tb-logdir <tb_dir>`, reuses `--baseline-cache <cache.npz>` without `--train-manifest`, and encounters the stale double-divided cache both with and without `--train-manifest` (as well as mismatched pupil or field-catalog caches)
- **THEN** chunked baseline accumulation locks one `1x` vs `1 / n_frames` scale factor across all field chunks of each exposure matching full-cube loading (`rtol=0, atol=1e-12`), 1-rank and 2-rank DDP baseline, J/K wide-field, and (`veran_otf`) `polychromatic_on_axis` metrics match within `rtol=1e-6, atol=1e-7`, rank 0 flushes progress lines, stale caches auto-heal when `--train-manifest` is given and raise `ValueError` otherwise, and rank 0 logs `eval/*` to TensorBoard

#### Scenario: Device-native float64 stamp reduction parity across CPU, MPS fallback, and CUDA plus O(P) Chebyshev ground-truth polychromatic parity
- **GIVEN** `[M, 128, 128]` predicted (`float32`) and step-mean target (`float64`) PSF stamps on Subaru (`D = 7.92223 m`, `16.27262` and `28.63981 mas/px`) spanning diffraction-limited Airy cores, off-center linear tip/tilt shifts (`+3.5 px`), and anisotropic outer halos (`r > 16 lam/D`), alongside a `[1, T, 256, 256]` `1250 nm` `rad` residual phase sequence queried through `11`-slice `J/H/Ks` and `200+`-slice `--filter-curve` tables
- **WHEN** stamp evaluation metrics run outside AMP autocast on `cpu`, `mps` (falling back to CPU `float64`), and `cuda` (when available) versus an explicit NumPy `float64` reference, and `O(P)` Chebyshev on-axis polychromatic synthesis is compared against exact `M`-slice Fraunhofer propagation
- **THEN** all scalar and 1D radial/MTF stamp metrics (including `strehl_*`, `fwhm_*_mas`, and `ee50_*_mas`) match across devices within `rtol=1e-11, atol=1e-11`, and `O(P)` Chebyshev stamps match exact `M`-slice propagation within `atol=1e-5` (Hellinger `< 1e-6`)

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
