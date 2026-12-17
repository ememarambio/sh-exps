# Design

## Context

See `proposal.md` for motivation and capability scope. Live NAOJ CfCA 10,000-step WSD runs (`dim=256, decoder_dim=192, heads=8, num_registers=16`, `T=100` frames at `500 Hz`) on Subaru AO188 + IRCS (`D = 7.92223 m`, `D_sec = 2.59767 m`, `4` asymmetric `51.75 deg` `0.224 m` spiders, `32 x 32` SHWFS with `788` illuminated subapertures at `700 nm`, `702` DM modes) establish two key empirical constraints:

1. **Dual-decoder redundancy and phase-supervision gap**: `OnAxisPhaseDecoder` (`1,024` queries x `T` frames, `~1.05M` parameters, supervised by `1.0 * L_phase` at `1250 nm`) reaches `0.189 rad` phase RMS, whereas `VeranFieldPSFDecoder`'s coherent branch `R_coh` (`65` tokens/field, `~0.81M` parameters, `0.05` `veran_phase_anchor` + `0.01` `veran_fov_smooth`) trails at `0.240 rad` while `veran_fov_smooth` climbs monotonically (`0.005 -> 0.037`) fighting real high-altitude anisoplanatism.
2. **The `32.0-36.5 lambda/D` radial wing bump and Ring-4 cooldown seesaw**: `VeranFieldPSFDecoder` cuts off coherent phase modes hard at `coherent_fourier_max_cycles = 32` (`80 x 80` coarse grid on `1.25 D` = `320 x 320`), while `build_compact_hann_psd_templates(n_fft=512, num_rings=6)` spaces `6` `|kappa|^(-11/3)` rings out to `128.0 cycles/D` (`2.8x` beyond the `45.25 lambda/D` stamp corner), placing `51.0%` of Ring 4's variance below `32.0 cycles/D` (`median = 31.63 cycles/D`) and `0.0%` of Ring 5's variance below `42.24 cycles/D`. During WSD cooldown (`lr: 8.3e-3 -> 8.3e-4`), the full-circle `16-31.5 lambda/D` annulus (`~9,500 px`) suppresses Ring 4 to protect passband MTF, locking in a `~0.056 dex` intensity notch at `32.0-36.5 lambda/D` in both `J` (`1250 nm`) and `K` (`2200 nm`).

All changes must preserve `strict=True` transfer from existing Stage-1 `InterleavedExposureEncoder` checkpoints (`interleaved` and `omega`), keep `pixel_softmax` and `veran_otf` v1 selectable and bitwise backward-compatible, fit comfortably within CfCA A100-40GB (`39.49 GiB`) at `B = 1`, and leave the `47`-bin radial evaluation grid unchanged for 1:1 overlay with completed CfCA runs.

## Goals / Non-Goals

**Goals:**
- Unify on-axis `1250.0 nm` (`ref_nm`) phase reconstruction (`phase_decoder = None`) and wide-field polychromatic OTF synthesis into a single selectable `UnifiedVeranFieldPSFDecoder` (`psf_head="unified_otf"`), cutting `~0.95M` net parameters while reusing `(0.0, 0.0)` coherent phase with zero extra decoder pass during `forward()`.
- Eliminate both the `0.189 -> 0.227 rad` coherent high-frequency truncation floor and the `32.0-36.5 lambda/D` radial wing notch across native `0.5 lambda/D` stamps (`45.25 lambda/D` corners) and IRCS `20.57` / `52.77 mas/px` stamps.
- Keep `pixel_softmax`, `veran_otf` v1, and `unified_otf` all selectable across CLI, evaluation, probes, and individual Slurm scripts, with a dedicated standalone `slurm/submit_unified_otf.sh` launcher.

**Non-Goals:**
- Modifying or retraining `InterleavedExposureEncoder` or `TubeMaskPretrainer`.
- Implementing multi-WFS sensor fusion, per-head off-axis tomographic parallax / LGS cone 2D Axial RoPE (`+alpha_h * theta_xy`), or non-stationary upper-layer crescent variance-apodized (`s^2 + s^4`) OTFs in SCAO (explicitly recorded in `docs/ltao-glao-roadmap/` for the LTAO/GLAO upgrade).
- Modifying `slurm/submit_campaign.sh` or altering the `47`-bin radial layout of `build_stamp_grid_geometry`.

## Decisions

### 1. Head-Aware `ExposureConfig` Defaults and `phase_decoder = None` Zero-Extra-Pass Routing

**Decision:**
- Extend `ExposureConfig.psf_head` validation to `("pixel_softmax", "veran_otf", "unified_otf")`. Allow `coherent_fourier_max_cycles: int | None = None` and `uncert_polar_rings: int | None = None` on `ExposureConfig` (resolved in `__post_init__` via `object.__setattr__` to `(64, 9)` when `psf_head == "unified_otf"` and `(32, 6)` otherwise, while honoring any explicit positive integer override and serializing concrete integers in `dataclasses.asdict(cfg)`).
- In `PSFReconstructionTransformer.__init__`, when `cfg.psf_head == "unified_otf"`:
  - Reject `phase_pupil_amplitude` when `phase_pupil_amplitude.shape != pupil_amplitude.shape` (or non-matching support) with `ValueError`, because `unified_otf` uses a single calibrated aperture for both `1250 nm` phase supervision and OTF propagation.
  - Set `self.phase_decoder = None` and instantiate `self.psf_decoder = UnifiedVeranFieldPSFDecoder(cfg, query_pupil, has_context=bool(telemetry_adapters), subap_patch_coords=self.encoder.spatial.patch_coords)`.
- Route `model.decode_phase(memory)` on `unified_otf` through `self.psf_decoder.decode_on_axis_phase(memory)` (`field_xy = zeros(B, 1, 2)`), which runs cross-attention and `predict_coherent_phase` for `Q_f = 1` in `1250.0 nm` (`cfg.ref_nm`) radians while skipping `R_uncert` and Matrix DTFT completely.
- In `model.forward(frames, dm_commands, queries, ...)`, pass `return_on_axis_phase=True` to `UnifiedVeranFieldPSFDecoder.forward(memory, queries)`:
  - When any query in batch row `b` satisfies `|x| <= 1e-6` and `|y| <= 1e-6` (guaranteed for every training visit's `1` on-axis + `15` off-axis draw), coordinate deduplication decodes `(0.0, 0.0)` once in `1250.0 nm` radians and returns that exact `[T, H_p, W_p]` slice for `outputs["phase_j_rad"][b]`—even if `(0.0, 0.0)` was queried only at `2200.0 nm`—while scaling by `1250.0 / lambda_m` downstream inside `coherent_pupil_lag_otf`.
  - Only for batch rows `b` whose `queries` contain no `(0.0, 0.0)` coordinate does `UnifiedVeranFieldPSFDecoder` run a fallback `Q_f = 1` `(0.0, 0.0)` coherent-only decode using the already-hoisted `cached_block_kv`.

**Alternatives considered:**
- *Keeping `OnAxisPhaseDecoder` alongside `UnifiedVeranFieldPSFDecoder`*: Wastes `~1.05M` parameters and `1,024 x T` query tokens per step while leaving `R_coh` weakly supervised (`0.05` anchor) instead of receiving direct `1.0 * L_phase` gradients.
- *Hardcoding `coherent_fourier_max_cycles = 64` globally on `ExposureConfig`*: Would silently change fresh `veran_otf` v1 instantiations and break `veran_otf` v1 reproducibility tests.

---

### 2. Smooth `4`-Moment Pupil Patch Conditioning and Hoisted Unshifted 2D Pupil Axial RoPE

**Decision:**
- Maintain the `8 x 8` spatial query grid plus `1` summary token (`65` tokens per unique sky coordinate) over the `1.25 D` (`320 x 320` on `256 x 256` Subaru) padded pupil box while aligning spatial RoPE coordinates directly to physical `[H_p, W_p]` subaperture units:
  - Note how `UnifiedVeranFieldPSFDecoder` maps spatial tokens to both pupil geometry and the `1.25 D` padded Fourier box:
    - Each `(iy, ix)` token in the `G_q x G_q` (`8 x 8`) spatial grid corresponds to its patch on the `1.25 D` (`[h_pad, w_pad] = [320, 320]`) padded box (`patch_h = patch_w = 20` -> `160 x 160` coarse grid), whose physical center in `32`-subaperture rotary units (`1.0` unit = `D / patch_grid`, matching `CommandFrameEncoder.patch_coords` on `[-16, +16]^2`) is:
      $$r_{y}(i_y) = \left(\frac{(i_y + 0.5)\,\frac{h_{\text{pad}}}{G_q} - \text{pad}_y}{H_p} - 0.5\right) \cdot \text{patch\_grid}, \qquad r_{x}(i_x) = \left(\frac{(i_x + 0.5)\,\frac{w_{\text{pad}}}{G_q} - \text{pad}_x}{W_p} - 0.5\right) \cdot \text{patch\_grid}$$
      On `256 x 256` with `pad = 32` (`1.25 D = 320`) and `G_q = 8`, the `8` patch centers span `[-17.5, +17.5]` in `5.0`-subaperture (`0.15625 D`) steps, co-registering every padded patch center directly with the physical pupil coordinates of the illuminated SHWFS subaperture keys (`[-15.5, +15.5]^2`)!
  - Compute `4` smooth continuous aperture moments over each `(iy, ix)` patch of the padded calibrated amplitude `A_pad` (`[h_pad, w_pad]`, where local normalized coordinates `dx, dy in [-1, +1]` span each patch):
    $$\mathbf{m}_{i_y, i_x} = \bigl[\,\overline{A},\;\overline{A^2},\;\overline{A\,\delta x},\;\overline{A\,\delta y}\,\bigr] \in \mathbb{R}^4$$
    projected via zero-bias-initialized `nn.Linear(4, dec_dim)` (`960` parameters at `dec_dim = 192`) and added to `spatial_q` alongside `FourierPosEmbed((G_q, G_q), dec_dim)` (`pos_gain = 1.0`). Unlike raw `[64]` pixel flattening (`OnAxisPhaseDecoder`), the `4` moments are Lipschitz-smooth under real `1-5 px` telescope pupil registration drift while still distinguishing sub-patch spider/edge orientation (`mean(A*dx), mean(A*dy)`) and gray-apodization contrast (`mean(A^2)` vs `mean(A)^2`).
- Build `UnifiedPSFCrossAttention` / `UnifiedPSFQueryBlock` using `RotaryEmbedding(head_dim)` (`base = 100.0`, identical to `ViT5Attention` and `AsymmetricPhaseCrossAttention`):
  - **Key rotary coordinates**: `[patch_coords[patch_ids], zeros(N_cmd, 2), zeros(N_ctx, 2)]` (`1.0` rotary unit per subaperture for SHWFS spots; identity `(0.0, 0.0)` rotation for global DM command tokens and scalar context tokens).
  - **Query rotary coordinates**: `[spatial_patch_coords [G_q^2, 2], zero_summary [1, 2]]` tiled across `Q_f` field queries (`unshifted`, `alpha_h = 0`, matching `OnAxisPhaseDecoder` co-registration).
  - **Hoisted `(K_rot, V)`**: Because key coordinates and `K` projections do not depend on `field_xy`, `block.project_kv(mem_tokens, key_pos, key_rope_coords)` applies `RMSNorm`, projects `(K, V)`, applies `k_norm`, and rotates `K -> K_rot` **once per exposure** (`[B*T, heads, K_len, head_dim]`), reusing `(K_rot, V)` across all `field_chunk` passes via fused `F.scaled_dot_product_attention`.

**Alternatives considered:**
- *`32 x 32 = 1,024` query tokens per field (`OnAxisPhaseDecoder` grid tiled over `Q_f = 16` fields)*: Increases decoder cross-attention tokens `15.8x` (`16,400` vs `1,040` tokens per frame, `1.64M` token instances at `T = 100`), exceeding our fast small-model budget when `G_q = 8` with `20 x 20` patches achieves `0.198 rad` vs `0.194 rad` and `0.0227` vs `0.0227` Hellinger at `1x` cross-attention cost.
- *Learnable per-head off-axis parallax RoPE shifts (`+alpha_h * theta_xy`) in SCAO*: Deferred by user decision to `docs/ltao-glao-roadmap/` for LTAO/GLAO multi-WFS tomography so SCAO stays minimal and clean.

---

### 3. Spatially Un-Collapsed `30`-Mode QR Zernike + Spider-Petal Readout and Orthogonal `k_max = 64` Padded Fourier Synthesis

**Decision:**
- **Combined QR-orthonormal low-order + spider-petal basis (`_build_qr_zernike_and_petal_basis`)**:
  - Construct the Noll Zernike polynomials `n = 1..n_max` (`27` modes at `n_max = 6`) on `pupil > 1e-6`, then identify `4`-connected illuminated components of `(pupil > 1e-6)` on CPU (`scipy.ndimage.label` or pure-PyTorch/NumPy BFS so zero new dependencies are needed).
  - When `C >= 2` disconnected petals exist (`C = 4` on Subaru due to the `4` `0.224 m` spider vanes; `C = 1` on unobstructed circular test pupils), append the first `C - 1` (`3` on Subaru) binary petal indicator columns `[I_{petal_1}, ..., I_{petal_{C-1}}]` after `[1, Z_2, ..., Z_J]` in `float64` and run one reduced QR factorization over the `N_illum` illuminated pixels (keeping columns whose diagonal `|R_{kk}| > 1e-7 * sqrt(N_illum)` to guard degenerate tiny slivers), dropping column `0` (constant piston) and scaling by `sqrt(N_illum)` so:
    $$\frac{1}{N_{\text{illum}}} \sum_{\mathbf{x} \in \mathcal{P}} Q_a(\mathbf{x}) = 0, \qquad \frac{1}{N_{\text{illum}}} \sum_{\mathbf{x} \in \mathcal{P}} Q_a(\mathbf{x})\,Q_b(\mathbf{x}) = \delta_{ab} \quad (a, b = 1 \dots N_{\text{low}})$$
    with `N_low = 30` on Subaru (`27` on single-component pupils). This represents Low-Wind-Effect / DM island differential petal pistons without Fourier Gibbs ringing across the `2.8 px` spider gaps.
- **Spatially un-collapsed modal readout**:
  - Replace `VeranFieldPSFDecoder`'s isotropic spatial average `(spatial_t * pool_w).sum(dim=-2)` (which sums symmetric and antisymmetric patch tokens with identical scalar weights and collapses `rank(d z_coeffs / d spatial_t)` if Fourier modes are orthogonalized!) with:
    $$\text{modal\_bottleneck}: \mathbb{R}^{G_q^2 \times d_{\text{dec}}} \xrightarrow{\text{Linear}(d_{\text{dec}},\, 8,\,\text{bias=False})} \mathbb{R}^{G_q^2 \times 8} \xrightarrow{\text{flatten}} \mathbb{R}^{8 G_q^2} \xrightarrow{\text{Linear}(8 G_q^2,\, N_{\text{low}})} \mathbb{R}^{N_{\text{low}}}$$
    (`192*8 + 512*30 + 30 = 16,926` parameters vs `5,211` — `+11.7k` params, routed cleanly to `AdamW` decay / zero-decay bias, preserving full row rank `30 / 30` across all azimuthal orders `m != 0` and spider petals).
- **Raised coherent cutoff `k_max = 64` (`20 x 20` patches -> `160 x 160` coarse grid inside `320 x 320`) + exact orthogonal projection**:
  - With default `coherent_fourier_max_cycles = 64` on `unified_otf`, `k_box = ceil(64 * 320 / 256) = 80` and `p_h = p_w = ceil(160 / 8) = 20` (`coarse = 160 x 160`, `10,038` active complex modes inside `kr_phys <= 64.0 cycles/D`, `patch_head = Linear(dec_dim, 400)` adding `+43.5k` params and `0` extra `320 x 320` `irfft2` memory).
  - `64.0 cycles/D` places the coherent Nyquist limit strictly beyond both the native `128 x 128` (`0.5 lambda/D`) stamp corners (`45.25 lambda/D`) and IRCS `20.57 mas/px` `J`-band corners (`57.19 lambda/D`), while reducing on-axis coherent truncation error from `0.225 rad` (`k_max = 32`) to `0.198 rad` (vs `0.194 rad` un-truncated `256 x 256`).
  - Before combining `phase_zern` and `phase_fourier`, project `phase_fourier` orthogonal to `[1, Q_1..Q_{N_low}]` over `pupil > 1e-6` in IEEE `float32`:
    $$\phi_{\text{fourier},\perp} = \left(\phi_{\text{fourier}} - \bar{\phi}_{\text{fourier}} - \sum_{a=1}^{N_{\text{low}}} \frac{\langle \phi_{\text{fourier}}, Q_a \rangle_{\mathcal{P}}}{N_{\text{illum}}} Q_a\right) \cdot \mathbb{I}_{\mathcal{P}}$$
    so `phase_out = phase_zern + phase_fourier_perp` has exact zero spatial mean on `pupil > 1e-6` (`signed_piston_rad == 0.0` identically) and orthogonal gradient subspaces between low-order/petal modes and high-frequency Fourier speckles (`||phi_out||^2_P = ||z_coeffs||_2^2 + ||phi_fourier_perp||^2_P`).

---

### 4. `9` Dyadic Octave `1/k^2` All-Anisotropic Log-Hann Uncertainty PSD Rings

**Decision:**
- Add `build_dyadic_octave_hann_psd_templates(n_fft, num_rings=9, *, device=None, dtype=torch.float32)` and `all_anisotropic_hann_psd_from_logits(ring_logits, radial_templates, angular_harmonics, *, softplus_bias=-3.0)` (or clean opt-in keyword parameters `radial_power=-11.0/3.0`, `isotropic_outer_ring=True` preserved as defaults on existing helpers plus dedicated `unified_otf` `radial_power=-2.0`, `isotropic_outer_ring=False` path so `veran_otf` v1 remains 100% untouched):
  - Weight each compact log-Hann window (`centers = linspace(0, ln(N_fft / 2), R)`, `Delta = ln(N_fft / 2) / (R - 1) = ln 2` at `N_fft = 512, R = 9`) by scale-invariant `|kappa|^(-2)` (`2*pi*kappa d(kappa) * kappa^(-2) = 2*pi d(ln kappa)` constant variance per octave!) instead of open-loop `|kappa|^(-11/3)`, DFT-reflection symmetrized with `DC == 0` and normalized so `2.0 * template[r].mean() == 1.0`.
  - At `N_fft = 512` (`D = 256 px`, `1 cycle/D = 2 bins`) and `R = 9`, ring centers land on exact dyadic octaves $f_r = 0.5 \cdot 2^r \in \{0.5, 1, 2, 4, 8, 16, 32, 64, 128\}\text{ cycles}/D$ with centered variance medians `{0.50, 1.12, 2.06, 4.03, 8.02, 16.01, 32.00, 64.01, 106.52} cycles/D` and exact log-frequency partition of unity $\sum_{r=0}^8 w_r(\ln\kappa) \equiv 1$, eliminating the `[32.0, 42.2] cycles/D` gap and Ring-4 cooldown seesaw while smoothly covering wide IRCS `52.77 mas/px` (`103.8 lambda/D`) stamps.
  - Enable all `4` even angular harmonics $\{\cos 2\phi, \sin 2\phi, \cos 4\phi, \sin 4\phi\}$ on **every** ring `r = 0..R-1` (`5 * R` ring logits + `3` Cholesky tip-tilt logits = `48` total logits at `R = 9`, adding only `+9.3k` parameters to `uncert_head`), preserving nonnegative `softplus(sum_m a_{r,m} H_m) / ln(2)` Bochner PSD positivity and `±45 deg` corner/spider anisotropy past `32 lambda/D`.

**Alternatives considered:**
- *2-component non-stationary crescent variance-apodized OTF in SCAO*: Requires per-wavelength coherent FFTs and an auxiliary crescent halo term to restore `R_total(0, 0) == 1`, whereas in SCAO (`±10.5"`, `J/H/Ks`) non-stationary contrast enters only at $O(s_m^4 \text{Var}_x[\Delta\sigma^2]) < 0.002$ Hellinger; deferred to `docs/ltao-glao-roadmap/`.

---

### 5. Floating-Point Precision, Memory Budget, and Downstream Pipeline Integration

**Decision:**
- **Precision & numerical conditioning**:
  - Cross-attention runs under `bfloat16` AMP autocast via fused `F.scaled_dot_product_attention`, while the query residual stream `q` is held in `float32` so `LayerScale(1e-4)` frame-to-frame updates never underflow `bfloat16` mantissa spacing (`~7.8e-3`).
  - All optical synthesis (`predict_coherent_phase` QR-modal projection, `320 x 320` `rfft2`/`irfft2`, orthogonal Gram subtraction, `predict_uncertainty_structure_function`, `coherent_pupil_lag_otf`, `de_tilted_chebyshev_coherent_otf`, and `separable_matrix_dtft`) runs inside `_optical_autocast_disabled` and `_ieee_fp32_matmul` (`24`-bit IEEE `float32`, `0` TF32 drift, `eps = 1e-5` variance floor inside `T > 1` `uncert_std_norm`, `max_exponent = 40.0` in `uncertainty_pupil_lag_otf`).
- **Parameter & CfCA A100-40GB (`39.49 GiB`) VRAM budget (`dim=256, decoder_dim=192, heads=8, T=100, Q=32`)**:
  - Deleting `OnAxisPhaseDecoder` (`-1,048k` params) while adding `4`-moment pupil conditioning (`+1.0k`), un-collapsed `30`-mode readout (`+11.7k`), `k_max = 64` `20 x 20` patch readout (`+43.5k`), and `48`-logit `uncert_head` (`+9.3k`) reduces total model size by **`~0.98M` parameters** (`~23.06M` vs `24.05M`), and skips the `1,024 x 100` `OnAxisPhaseDecoder` activation graph completely during training (`peak VRAM < 30.5 GiB` at `B = 1`).
- **Training, evaluation, probes, and standalone Slurm launcher**:
  - `partition_exposure_parameters` guards `([] if base.phase_decoder is None else list(base.phase_decoder.blocks))`.
  - `compute_layerscale_rms` naturally omits the `"phase_decoder"` bucket when `phase_decoder is None`; `_capture_supervised_probe` records `veran_phase_rms_rad == phase_rms_rad` directly from `outputs["phase_j_rad"]` with zero extra forward pass on `unified_otf`.
  - `psfr_probes.py` (`extract_phase_query_sliced_attention` / `fig01`) dispatches to `(0.0, 0.0)` query-sliced spatial pupil patch attention on `model.psf_decoder` when `model.phase_decoder is None` (mapping `<= 8` representative spatial query patches and decoding `(0, 0)` pupil tiles without full `[heads, N_all, N_all]` materialization), and `--veran-otf-checkpoint` accepts any checkpoint whose `psf_head` is in `{"veran_otf", "unified_otf"}`.
  - `slurm/01_profile.slurm`, `02_lr_range.slurm`, `03_sobol_sweep.slurm`, `05_train.slurm` (`SHAPE_LOSS=sg_chi2` default, `VERAN_PHASE_ANCHOR_WEIGHT=0.0`, `VERAN_FOV_SMOOTH_WEIGHT=0.0` for `unified_otf`), and `06_eval.slurm` accept `PSF_HEAD=unified_otf`; `slurm/submit_campaign.sh` stays untouched; new executable `slurm/submit_unified_otf.sh` chains `02_lr_range -> 03_sobol_sweep -> 05_train -> 06_eval` for `interleaved + unified_otf` and `omega + unified_otf` reusing `${RUNS_ROOT}/pretrain_{interleaved,omega}.best.pt`.

## Risks / Trade-offs

- **[Risk] Orthogonal projection of `phase_fourier` against `Q_low` (`30` modes) could couple spatial batch dims or lose precision under `bfloat16`** -> **Mitigation**: Execute the inner product `(phase_fourier.reshape(-1, H_p * W_p) @ Q_low_with_piston_flat.T) / N_illum` strictly inside `_optical_autocast_disabled` via `_ieee_fp32_matmul`, precomputing `[1, Q_1..Q_{N_low}]` (`[N_low + 1, H_p * W_p]`) once as a non-persistent `float32` buffer so piston removal and `30`-mode orthogonalization collapse into two small `[B*Q_c*T, 31]` GEMMs.
- **[Risk] Unconnected dust pixels (`1-2 px`) on synthetic or custom pupils could inflate `ndimage`/BFS connected-component counts `C`** -> **Mitigation**: Filter connected components of `pupil > 1e-6` to components containing at least `max(16, int(0.01 * N_illum))` pixels (and cap petal basis modes cleanly with QR column-norm rank threshold `> 1e-7 * sqrt(N_illum)`), guaranteeing `3` clean spider-petal modes on Subaru (`4` quadrants of `~10,800 px` each) and `0` spurious modes on noisy edge-dust test masks.
- **[Risk] Existing scripts or tests checking `isinstance(psf_decoder, VeranFieldPSFDecoder)` might miss `UnifiedVeranFieldPSFDecoder`** -> **Mitigation**: Either share a common OTF decoder base/protocol tuple `_OTF_PSF_HEADS = ("veran_otf", "unified_otf")` / `(VeranFieldPSFDecoder, UnifiedVeranFieldPSFDecoder)` across `PSFReconstructionTransformer`, `psfr_eval.py`, `psfr_runners.py`, `psfr_telemetry.py`, `psfr_flux_calibration.py`, and `psfr_probes.py`, and cover all three heads in parametrized tests.

## Migration Plan

1. Add `1/k^2` dyadic-octave all-anisotropic log-Hann PSD template generation and evaluation in `polychromatic.py` without changing existing `build_compact_hann_psd_templates` / `compact_hann_psd_from_logits` defaults used by `veran_otf` v1.
2. Implement head-aware `ExposureConfig` defaults, `UnifiedVeranFieldPSFDecoder`, and `PSFReconstructionTransformer` `phase_decoder = None` zero-extra-pass routing in `models/psfr.py` (exporting `UnifiedVeranFieldPSFDecoder` in `models/__init__.py`).
3. Update `optimizers.py`, `psfr_runners.py`, `psfr_telemetry.py`, `psfr_flux_calibration.py`, `psfr_eval.py`, `psfr_probes.py`, and `cli.py` for 3-way `{"pixel_softmax", "veran_otf", "unified_otf"}` support.
4. Update `slurm/01_profile`..`06_eval.slurm`, add standalone `slurm/submit_unified_otf.sh` (leaving `slurm/submit_campaign.sh` untouched), and update `docs/ltao-glao-roadmap/` with the deferred parallax RoPE and non-stationary crescent OTF todo items.
5. Rollback is zero-risk: `--psf-head pixel_softmax` (default) and `--psf-head veran_otf` remain intact with unchanged state dicts and checkpoint schemas.
