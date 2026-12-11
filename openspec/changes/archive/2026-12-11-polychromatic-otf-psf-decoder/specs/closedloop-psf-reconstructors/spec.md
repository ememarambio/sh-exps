# closedloop-psf-reconstructors Specification Delta

## ADDED Requirements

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

## MODIFIED Requirements

### Requirement: Supervised phase/PSF loss guards and detached on-axis consistency
Supervised loss evaluation SHALL run in `float32`, demean `target_phase` over `pupil > 0` while penalizing piston, compute unit-flux PSF shape loss (`hellinger` default, `mse`, or Bregman `sg_chi2` / `poisson_kl`) and crop-flux MSE (rejecting `target_stamp` with pixel `< 0` or sum `> 1.0 + 1e-4`), support optional zero-extra-pass Stage-2 Veran phase anchoring and Parseval FoV smoothness, and evaluate `(0, 0)` consistency under `torch.no_grad()` when detached.

#### Scenario: Target piston invariance alongside active predicted piston penalty
- **GIVEN** predicted `phase_j_rad` and ground-truth `target_phase` in `rad` at `1250 nm` over `pupil > 0`
- **WHEN** an arbitrary per-frame constant piston `delta_c` (`rad`) is added to `target_phase` on `pupil > 0`
- **THEN** the supervised phase MSE is unchanged within `atol=1e-6`, whereas adding `delta_c != 0` to predicted `phase_j_rad` against zero-mean `target_phase` strictly increases the phase loss by `(delta_c / phase_rms)^2` within `atol=1e-6`

#### Scenario: Fail-fast rejection of un-normalized n_frames-summed PSF targets
- **WHEN** `supervised_losses` receives a `target_stamp` whose `128 x 128` sum exceeds `1.0 + 1e-4` (such as an un-divided `100`-frame SPECULA PSF sum) or contains negative intensities
- **THEN** it raises a `ValueError` before computing shape or flux losses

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

### Requirement: Wing and super-Nyquist spatial-frequency wide-field PSF evaluation
Closed-loop `psfr eval` SHALL decode under `bfloat16` autocast with `float32`/`float64` reductions across all `1,025` J/K fields (`1250/2200 nm`) to report piston-free phase RMS/piston (`rad`), flux/centroid (`mas`) errors, 1D radial `dex` across core (`<=2.44 lam/D`), AO-control (`<=16 lam/D`), and super-Nyquist (`>16 lam/D`) wings, 2D zone Hellinger + ellipticity, radial MTF error, DDP `--baseline-cache`, GT propagation, and per-filter-geometry broadband J/H/Ks metrics.

#### Scenario: Analytical sensitivity to super-Nyquist wing perturbations, radial MTF cutoff, and 2D wing ellipticity
- **GIVEN** synthetic step-mean J (`1250 nm`) and K (`2200 nm`) stamps on a `128 x 128` (`0.5 * lambda / D`, `D = 7.92223 m`) grid where candidate A perturbs only outer seeing wings at `r > 16 lambda/D` (`> 32 px`) by `+25%` (`0.0969 dex`) or stretches outer wings along `+x` (`e1 > 0`), and candidate B matches ground truth
- **WHEN** wing and spatial-frequency evaluation metrics are computed
- **THEN** candidate A's `super_nyquist_wings` radial `dex` error matches `log10(1.25)` (`atol=1e-4`) while `core` (`<=2.44 lam/D`) and `ao_control` (`2.44..16 lam/D`) radial `dex` errors remain `0.0` (`atol=1e-7`), anisotropic `+x` wing stretching strictly increases wing `e1` (`> 0`) and 2D `super_nyquist_wings` Hellinger error even if azimuthally rescaled, and radial MTF vanishes beyond `u = D / lambda` (`atol=1e-6`)

#### Scenario: Standalone ground-truth Fraunhofer propagation audit and stratified summary/NPZ output
- **GIVEN** miniature SPECULA exposures whose on-axis (`field_ids == -1`) J and K stamps equal `n_frames * integrated_on_axis_psf(residual_phase)` alongside off-axis stamps across `[-10.5", +10.5"]^2` and distinct `meta.json` `run_id`s
- **WHEN** `psfr eval` runs both standalone with `--check-gt-propagation` (without `--checkpoint`) and with a trained `--checkpoint` (plus optional `--train-manifest` and optional `--filter-curve` at explicit detector `pixel_scale_mas` such as `52.77 mas/px`)
- **THEN** standalone `--check-gt-propagation` exits `0` with near-zero on-axis propagation discrepancy (`atol=1e-6`), model evaluation writes `summary.json` and `metrics.npz` stratified by band (`J`, `K`), zone (`on_axis`, `off_axis`, `inner_field <= 7.5"`, `outer_field > 7.5"`), `campaign`, and `run_id` plus `polychromatic_on_axis` zero-shot broadband filter metrics (`J`: `1170..1330 nm`, unseen `H`: `1490..1780 nm`, `Ks`: `1990..2310 nm`, and any `--filter-curve`) evaluated with per-filter `StampGridGeometry` (`scale_lam_d = gamma_eff * pupil_px / fft_size`, `mtf_cutoff_u_norm = lam_eff / lam_min`) and reporting `strehl`, `fwhm_mas`, and `ee50_mas`, and omits raw prediction cubes unless `--save-predictions` is passed

#### Scenario: DDP-sharded mean-PSF baseline caching and rank-0 wide-field TensorBoard reporting
- **GIVEN** miniature indexed SPECULA `train.csv` and `val.csv` manifests (`[B, T, 224, 224]` `700 nm` SHWFS `electrons`, `[B, T, M]` `1`-step delayed DM commands in `nm` OPD, `1250 nm` `rad` `residual_phase`, and `128 x 128` `0.5 * lambda / D` J/K stamps across `±10.5 arcsec` on `D = 7.92223 m`) and a saved supervised checkpoint
- **WHEN** `psfr eval` executes on 1 process versus 2-rank `gloo` DDP with `--train-manifest train.csv --baseline-cache <cache.npz> --tb-logdir <tb_dir>`, and a second `psfr eval` run reuses `--baseline-cache <cache.npz>` without `--train-manifest` (and is also tested against a mismatched pupil or field grid)
- **THEN** 1-rank and 2-rank DDP baseline, J/K wide-field, and `polychromatic_on_axis` J/H/Ks metrics match within `rtol=1e-6, atol=1e-7`, the cached second run matches the first run's `baseline_psf` metrics without rescanning `train.csv` while raising `ValueError` on pupil or field-catalog mismatch, and rank 0 logs finite `eval/*` wide-field J/K and polychromatic J/H/Ks scalars plus `eval/widefield_wing_and_mtf` to TensorBoard with zero event files created by non-zero DDP ranks

### Requirement: Memory-bounded query-sliced probe bundle export
The `psfr probes` workflow SHALL export a `< 100 MB` `probe_bundle/` on `cpu`, `mps`, or `cuda` without FFmpeg or Node in `--demo` or checkpoint mode, stacking `run_id`-matched `0.2 s` windows (`--max-stack-windows`, `--long-psf-dir`) in `O(1)` memory per window while extracting `float32` query-sliced cross-attention (`<= 32` PSF queries, `<= 8` phase tiles), `omega` register maps, top-3 PCA RGB tokens, and polychromatic OTF slices without `[heads, N_all, N_all]` allocation.

#### Scenario: Exact float32 query-sliced attention parity without full-exposure matrix materialization
- **GIVEN** a **PSF-Reconstruction Transformer** (`encoder_pairs >= 1`, under either default `psf_head="pixel_softmax"` or multi-token `psf_head="veran_otf"`) on an exposure with `T` frames, `A` illuminated subapertures (`32 x 32` grid on `D = 7.92223 m`), `num_registers >= 1` per-frame registers, and `12` DM command tokens per frame (`702` modes in `nm` RMS wavefront OPD)
- **WHEN** query-sliced attention extraction runs for `N_sel <= 32` PSF queries (`±10.5 arcsec`, `1250..2200 nm`), `N_sel <= 8` `8 x 8` pupil-tile phase queries, and up to `min(3, encoder_pairs)` register stages (`(2, 6, 10)` at `encoder_pairs = 12`)
- **THEN** extracted `float32` query-row attention probabilities sum to `1.0` (`atol=1e-6`, averaged across the `G_q^2 + 1` tokens of each queried field under `veran_otf` without redundant duplicate `psf_decoder(memory, queries)` invocation), match row slices of dense reference cross-attention within `rtol=1e-5, atol=1e-6`, produce `[S_reg, heads, num_registers*T, num_registers*T]` register maps, export physical wave-optics / filter-throughput chromatic raycast arrays (`fig04_query_raycast.npz`) and broadband `J/H/Ks` + `R_coh`/`R_uncert` OTF regime arrays (`fig08_polychromatic.npz`), and never allocate `[heads, N_all, N_all]`

#### Scenario: Demo preview seeding, O(1) multi-window long-exposure stacking, and progressive ablation export
- **GIVEN** either `--demo` mode (`50 x 0.2 s = 10.0 s` windows seeded from read-only `presentation/data/specula_insets.npz` when present or synthetic fallback) or checkpoint mode with one primary `--checkpoint`, `W >= 1` consecutive `run_id`-matched `0.2 s` windows (up to `--max-stack-windows`, default `50`), and optional `--long-psf-dir`, `--omega-checkpoint`, `--zero-dm-checkpoint`, `--veran-otf-checkpoint`, `--pretrainer-checkpoint`, `--mse-run`, `--consistency-run`, and `--eval-metrics`
- **WHEN** `ultimate-project psfr probes` executes on `cpu`
- **THEN** total `probe_bundle/` size is `< 100 MB` with zero unread `.npz` keys across `fig01` through `fig08`, multi-window stacking accumulates frame-weighted `I_hat_{1:k} = sum(N_w * I_hat_w) / sum(N_w)` sequentially in `O(1)` memory per window (matching `--long-psf-dir` `sample_kind="long_psf"` stamps when all `W` windows of that `run_id` are stacked), `--demo` sets `bundle_manifest.json["is_preview"] == true`, single-checkpoint mode succeeds without optional checkpoints while recording `has_pretrained_readout == false`, and supplying optional ablation paths populates comparative arrays cleanly

### Requirement: Journal-native multi-figure static and video rendering
The `psfr render-paper` workflow SHALL render all 8 **PSF-Reconstruction Transformer** figures (`fig01` through `fig08`) on CPU from `probe_bundle/` at `7.1 in` (`180 mm`) width as 300 DPI `.pdf` and `.png` twins plus even-pixel 20 fps `yuv420p` H.264 `.mp4` movies (with `.webp`/`.gif` fallback), preserving `D = 7.92223 m` optical scales, explicit physical units, locked editorial colors, and a `PREVIEW DATA` badge when `is_preview=true`.

#### Scenario: Seven-figure physical accuracy, dimensions, even-pixel video geometry, and fallback
- **GIVEN** a `probe_bundle/` generated in `--demo` or checkpoint mode
- **WHEN** `ultimate-project psfr render-paper` runs with `imageio-ffmpeg` available and when `imageio-ffmpeg` is unavailable
- **THEN** all 8 figure stems (`fig01_exposure_cinema` through `fig07_wsd_frequency_waterfall` plus `fig08_polychromatic_filter_otf`) emit `7.1 in`-wide (`2130 px` at `300 DPI`) `.pdf` (`Type 42` fonts) and `.png` twins plus even-dimension (`W % 2 == 0, H % 2 == 0`) `20 fps` `.mp4` animations (or `.webp`/`.gif` fallback without `imageio-ffmpeg`), every figure calls the neural model **PSF-Reconstruction Transformer** (never calling the model `SPECULA`), labels DM commands in `nm` RMS wavefront OPD, SHWFS in `electrons` at `700 nm`, phase in `rad` at `1250 nm`, filter throughput `T(lambda)` vs `nm`, and angles/frequencies in `arcsec`, `mas`, `lam/D`, `dex`, and `u/(D/lam)`, displays `"PREVIEW DATA"` iff `is_preview == true` (and `"UNTRAINED READOUT"` in `fig06` when `not is_preview and not has_pretrained_readout`), renders broadband `J/H/Ks` filter-throughput synthesis, radial chromatic speckle streaking, and `R_coh` vs `R_uncert` Bayesian OTF decomposition across the FoV in `fig08_polychromatic_filter_otf`, verifies `core <= 2.44 lam/D`, `ao_control <= 16 lam/D`, `super_nyquist_wings > 16 lam/D`, and `MTF == 0` for `u > D / lambda`, and recovers cumulative `0.2 -> 10.0 s` `Δmag = 4.5` companion `SNR(T)` improvement in `fig05_science_subtraction`

### Requirement: Interactive digital paper web companion delivery
The standalone Vite + Vue 3 web companion in `paper_companion/` SHALL consume compact JSON and PNG/WebP assets exported by `psfr render-paper` to present a scrollable interactive article on the **PSF-Reconstruction Transformer** (never naming the model `SPECULA`), providing a `Light Editorial <-> Dark Observatory` theme toggle, a `PREVIEW DATA` badge when `is_preview=true`, and interactive controls across all 8 closed-loop adaptive-optics visualizations.

#### Scenario: Production Vite build and interactive 7-figure companion asset contract
- **GIVEN** companion JSON and image assets exported by `psfr render-paper --companion-dir` into `paper_companion/public/bundle`
- **WHEN** `npm run build` executes inside `paper_companion/` (when present) and `render-paper --companion-dir` exports bundle JSONs
- **THEN** `fig01.json` through `fig08.json` are emitted with valid schema keys (including broadband `J/H/Ks` filter throughput curves, polychromatic stamps, and `R_coh` vs `R_uncert` OTF panels in `fig08.json`), and when `paper_companion/` is present `npm run build` compiles with exit code `0`, exposing interactive controls across all 8 figures, Light Editorial and Dark Observatory theme switching, and `"PREVIEW DATA"` surfacing when `is_preview == true`
