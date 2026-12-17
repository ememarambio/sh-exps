# 03 — Non-Stationary Uncertainty OTF (`R_uncert`) & Wide-Field GLAO (`100 mas/px`) Wave Optics

## 1. Breaking the Stationary Maréchal `s^2` Limit (`>= 60"` FoV & `< 1.1 um` `Y/z` Bands)

### SCAO `unified_otf` Status vs Wide-Field LTAO/GLAO Regime
In SCAO `unified_otf` ([polychromatic.py](../../src/ultimate_project/optics/polychromatic.py) and [psfr.py](../../src/ultimate_project/models/psfr.py)), we resolved the **stationary radial & azimuthal PSD bottleneck** while keeping stationary Maréchal `exp(-0.5 * s^2 * D_sigma2)` scaling across `±10.5"` `J–H–Ks`:
- **Landed in SCAO `unified_otf`**: Raised coherent Fourier phase cutoff from `k_max = 32` to `k_max = 64 cycles/D` (`20 x 20` patches -> `160 x 160` coarse grid inside `320 x 320`, orthogonalized against `[1, Q_1..Q_{30}]`) and replaced the `6` `|kappa|^(-11/3)` uncertainty rings (`isotropic_outer_ring=True`, `29` logits) with **`9` scale-invariant `1/k^2` dyadic-octave all-anisotropic log-Hann rings** (`{0.5, 1, 2, 4, 8, 16, 32, 64, 128} cycles/D` on `N_fft = 512`, all `4` even angular harmonics `{cos 2phi, sin 2phi, cos 4phi, sin 4phi}` active on every ring `r = 0..8`, `3 + 9 * 5 = 48` total logits), eliminating the `32..36.5 lambda/D` radial wing notch across native `0.5 lambda/D` and IRCS `20.57` / `52.77 mas/px` stamps.

Pulling stationary $R_{\text{uncert}}(\boldsymbol{\ell}; \lambda) = \exp\!\big(-\frac{1}{2} s^2 D_{\sigma^2}(\boldsymbol{\ell})\big)$ ($s = \lambda_{\text{ref}} / \lambda$) outside the pupil autocorrelation integral, however, still assumes the posterior phase variance $\sigma^2(\mathbf{r})$ is spatially uniform across the `[256, 256]` aperture.

Off-axis, however, the pupil splits into an **observed tomographic overlap zone** (low residual variance $\sigma_{\text{ov}}^2$) and an **unobserved high-altitude crescent** (high residual variance $\sigma_{\text{ov}}^2 + \Delta\sigma_{\text{cresc}}^2$, covering `~17%` of M1 at SCAO `10.5"`, `~38%` at `27"`, and **`> 63%`** at `60"+` LTAO/GLAO!). By cumulant expansion over pupil position $\mathbf{r}$ (`physicist` `#22`, `astronomer` `#26`):
$$\ln \Big\langle \exp\!\big(-\tfrac{1}{2} s^2 \Delta\sigma^2(\mathbf{r})\big) \Big\rangle_{\mathbf{r}} = -\tfrac{1}{2} s^2 \langle \Delta\sigma^2 \rangle_{\mathbf{r}} + \tfrac{1}{8} s^4 \operatorname{Var}_{\mathbf{r}}\!\big(\Delta\sigma^2(\mathbf{r})\big) - \mathcal{O}(s^6)$$
- Within SCAO `±10.5"` across `1.15–2.35 um`, `(J = 1250 nm, K = 2200 nm)` straddle `H` (`1635 nm`) so the $+s^4$ curvature cancels to `+2.05%` Strehl / `-1.36 mmag`.
- **At `r = 60"` (LTAO/GLAO) or blueward in `Y` (`1.02 um`, $s^2 = 1.50$)**: a single stationary $D_{\sigma^2}$ enters `±17%` `J`-vs-`K` Strehl tension and under-predicts `Y`-band Strehl by **`-18%` to `-54%`**.

### Two Bochner-Positive Non-Stationary Cures (`R_uncert_mix` & Variance-Apodized Core + Crescent Halo)
Instead of an unstable raw $+s^4$ polynomial in a single OTF exponent (which would diverge negatively and violate Bochner positivity at short wavelengths), two strictly Bochner-positive formulations capture the $+s^4$ cumulant curvature while guaranteeing $R_{\text{total}}(\mathbf{0}; \lambda) \equiv 1$ and nonnegative PSFs at every $\lambda \in (0, \infty)$:
1. **Two-Zone Convex Stationary Mixture (`R_uncert_mix`, Zero Extra Coherent FFTs)**:
   Model $R_{\text{uncert}}$ as a convex combination of two Bochner-positive stationary dyadic-octave OTFs representing the tomographically constrained pupil fraction $w_{\text{ov}}(\boldsymbol{\theta}_q) \in (0, 1)$ and the unconstrained upper-layer crescent fraction $1 - w_{\text{ov}}(\boldsymbol{\theta}_q)$:
   $$R_{\text{uncert}}(\boldsymbol{\ell}; \lambda) = w_{\text{ov}}\,\exp\!\big(-\tfrac{1}{2} s^2 D_{\text{ov}}(\boldsymbol{\ell})\big) + (1 - w_{\text{ov}})\,\exp\!\big(-\tfrac{1}{2} s^2 (D_{\text{ov}}(\boldsymbol{\ell}) + D_{\text{cresc}}(\boldsymbol{\ell}))\big)$$
   Reproduces the exact $+s^4 w_{\text{ov}}(1 - w_{\text{ov}})\Delta D^2 / 8$ cumulant curvature across `z, Y, J, H, Ks` with $R_{\text{uncert}}(\mathbf{0}; \lambda) \equiv 1$.
2. **Spatially Variance-Apodized Coherent Core + Auxiliary Crescent Halo OTF (`R_total(0, 0) == 1`)**:
   When strong spatial correlation exists between the coherent phase $\bar{\phi}_t(\mathbf{r}; \boldsymbol{\theta}_q)$ and the local crescent variance map $\Delta\sigma_{\text{cresc}}^2(\mathbf{r}; \boldsymbol{\theta}_q) \ge 0$ (e.g., an asymmetric `8-LGS` cutout or shadowed outer rim), apodize the coherent pupil field by $W_m(\mathbf{r}) = A(\mathbf{r})\exp\!\big(-\tfrac{1}{2} s_m^2 \Delta\sigma_{\text{cresc}}^2(\mathbf{r})\big)$ in the coherent autocorrelation $R_{\text{coh,apod}}(\boldsymbol{\ell}; \lambda_m)$ and add the complementary positive-definite crescent halo OTF $(1 - \|W_m\|_2^2)\,R_{\text{halo}}(\boldsymbol{\ell}; \lambda_m)$ (with $R_{\text{halo}}(\mathbf{0}; \lambda_m) = 1$) before multiplying by the stationary overlap envelope $\exp\!\big(-\tfrac{1}{2} s_m^2 D_{\text{ov}}(\boldsymbol{\ell})\big)$, restoring exact unit total flux $R_{\text{total}}(\mathbf{0}; \lambda_m) \equiv 1$ and nonnegativity across all wavelengths.

---

## 2. Coarse-Pixel GLAO Wave Optics (`ULTIMATE-WFI 100 mas/px` & `MOIRCS 117 mas/px`)

On `H_p = 256` (`d = D / 256 = 3.09 cm`), integer-lag DTFT has angular period $\lambda / d = 256\,\lambda / D$:
- At `1250 nm` (`J`), `256 lambda / D = 8.33"`, so the primary Brillouin zone covers `±4.16"` (`±41.6 px` at ULTIMATE-WFI `100 mas/px`, `±35.6 px` at MOIRCS `117 mas/px`).
- Our SCAO primary-Brillouin mask `|gamma_m * (m - shift_px) / N_ref| <= 0.5` completely prevents ghost-star wrap-around (`flux <= 1.0`), **but masks out pixels beyond `±4.16"` (`r = 42..64 px`)** inside a `128 x 128` (`12.8" x 12.8"`) WFI cutout, where `~0.7%–2%` of GLAO's broad `0.2"–0.4"` Moffat seeing wings reside.

### Two GLAO Resolution Options
1. **`H_p = 512, N_fft = 1024` GLAO Optical Grid (`d = 1.55 cm`, Primary Cell `±8.33"` in `J`, `±14.66"` in `Ks`)**:
   - Covers the entire `128 x 128` (`±6.4"`) ULTIMATE-WFI `100 mas/px` stamp without Brillouin masking across all `J, H, Ks` bands!
   - Keep `VeranFieldPSFDecoder`'s neural token count **unchanged** (`G_q = 8`, `27` Zernikes + `320 -> 640` `irfft2` zero-padding!), so only the final `coherent_pupil_lag_otf` (`512 -> 1024` pruned FFT, checkpointed with `otf_frame_chunk = 2`) scales up.
2. **Multi-Scale Core (`H_p = 256`, `64 x 64`) + Direct Analytical/FFT Halo (`H_p = 512` `R_uncert`-Only Outer Annulus)**:
   - Because coherent speckles in GLAO average out rapidly beyond `r > 3"` while the outer `3"–6.4"` Moffat wing is governed almost purely by `R_uncert` (high-order fitting/uncorrected free-atmosphere Kolmogorov halo), evaluate `R_coh` at `H_p = 256` inside `±4.16"` and evaluate smooth `R_pupil * R_uncert` analytically on `N_fft = 1024` for the outer `4.16"–6.4"` annulus at `< 15%` of full `1024` per-frame FFT cost!

---

## 3. Wide-Field (`14' x 14'`) Mosaic Instrumental Effects

Across ULTIMATE-WFI's `14' x 14'` (`4 x` HAWAII-2RG) focal plane:
1. **Anamorphic Plate-Scale & Optical Distortion Jacobian**: Use local WCS Jacobian $J_{\text{WCS}}(\boldsymbol{\theta}_q) \in \mathbb{R}^{2 \times 2}$ inside `separable_matrix_dtft` (or skewed 2D DTFT basis) where corner pixel scales/shears vary by `1%–3%` across `14'`.
2. **Static / Field-Dependent Telescope & Camera NCPA Map**: Add a low-order static field-dependent Zernike offset $\Delta\mathbf{z}_{\text{NCPA}}(\boldsymbol{\theta}_q, \text{chip\_id})$ (`~27` coefficients per detector chip or low-degree 2D Chebyshev polynomial over `(x, y)`), separating static camera aberrations from dynamic AO telemetry.
3. **Field-Dependent Narrowband Interference Filter Shift (`T(lambda; r_fov)`)**: On wide `14'` collimated/convergent beams, narrowband central wavelength shifts radially by $\Delta\lambda(r_{\text{fov}}) \approx -\lambda_0 \theta_{\text{beam}}^2(r_{\text{fov}}) / (2 n_{\text{eff}}^2)$; support radially binned 1D `SpectralFilter` curves per FoV annulus when reconstructing narrowband `H-alpha` / `[OIII]` mosaic cubes.

---

## 4. LTAO / GLAO Implementation Todo Checklist

- [ ] Implement `R_uncert_mix` (`w_ov * exp(-0.5 s^2 D_ov) + (1 - w_ov) * exp(-0.5 s^2 (D_ov + D_cresc))`) over the `9` dyadic-octave `1/k^2` log-Hann templates and benchmark against full spatial variance-apodized `R_coh,apod + (1 - ||W_m||_2^2) R_halo` (`R_total(0, 0) == 1`) on `>= 60"` LTAO/GLAO SPECULA exposures spanning `Y, J, H, Ks` ([04-parity-breaking-datasets-and-onsky-calibration.md](04-parity-breaking-datasets-and-onsky-calibration.md)).
- [ ] Add `H_p = 512, N_fft = 1024` (`10` dyadic-octave `1/k^2` rings `{0.5..256} cycles/D`) or hybrid `H_p = 256` core + `N_fft = 1024` `R_uncert` outer-halo projection for unmasked `12.8" x 12.8"` (`128 x 128 @ 100 mas/px`) ULTIMATE-WFI GLAO stamps.
- [ ] Support local WCS distortion Jacobians $J_{\text{WCS}}(\boldsymbol{\theta}_q)$, per-chip static Zernike NCPA offsets $\Delta\mathbf{z}_{\text{NCPA}}(\boldsymbol{\theta}_q, \text{chip\_id})$, and radially shifted narrowband `SpectralFilter` curves across ULTIMATE-WFI's `14' x 14'` `4 x` HAWAII-2RG mosaic.
