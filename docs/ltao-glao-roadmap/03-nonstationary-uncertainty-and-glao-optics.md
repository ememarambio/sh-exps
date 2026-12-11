# 03 — Non-Stationary Uncertainty OTF (`R_uncert`) & Wide-Field GLAO (`100 mas/px`) Wave Optics

## 1. Breaking the Stationary Maréchal `s^2` Limit (`>= 60"` FoV & `< 1.1 um` `Y/z` Bands)

### Why Single Stationary `exp(-0.5 * s^2 * D_sigma2)` Breaks Outside SCAO `J–H–Ks`
Pulling $R_{\text{uncert}}(\boldsymbol{\ell}; \lambda) = \exp\!\big(-\frac{1}{2} s^2 D_{\sigma^2}(\boldsymbol{\ell})\big)$ ($s = \lambda_{\text{ref}} / \lambda$) outside the pupil autocorrelation integral assumes the posterior phase variance $\sigma^2(\mathbf{r})$ is spatially uniform across the `[256, 256]` aperture.

Off-axis, however, the pupil splits into an **observed tomographic overlap zone** (low residual variance $\sigma_{\text{ov}}^2$) and an **unobserved high-altitude crescent** (high residual variance $\sigma_{\text{ov}}^2 + \Delta\sigma_{\text{cresc}}^2$, covering `~17%` of M1 at SCAO `10.5"`, `~38%` at `27"`, and **`> 63%`** at `60"+` LTAO/GLAO!). By cumulant expansion over pupil position $\mathbf{r}$ (`physicist` `#22`, `astronomer` `#26`):
$$\ln \Big\langle \exp\!\big(-\tfrac{1}{2} s^2 \Delta\sigma^2(\mathbf{r})\big) \Big\rangle_{\mathbf{r}} = -\tfrac{1}{2} s^2 \langle \Delta\sigma^2 \rangle_{\mathbf{r}} + \tfrac{1}{8} s^4 \operatorname{Var}_{\mathbf{r}}\!\big(\Delta\sigma^2(\mathbf{r})\big) - \mathcal{O}(s^6)$$
- Within SCAO `±10.5"` across `1.15–2.35 um`, `(J = 1250 nm, K = 2200 nm)` straddle `H` (`1635 nm`) so the $+s^4$ curvature cancels to `+2.05%` Strehl / `-1.36 mmag`.
- **At `r = 60"` (LTAO/GLAO) or blueward in `Y` (`1.02 um`, $s^2 = 1.50$)**: a single stationary $D_{\sigma^2}$ enters `±17%` `J`-vs-`K` Strehl tension and under-predicts `Y`-band Strehl by **`-18%` to `-54%`**.

### Two-Zone Bochner-Positive Mixture Cure (`R_uncert_mix`)
Instead of an unstable $+s^4$ polynomial in the exponent (which could violate Bochner positivity at short wavelengths!), model $R_{\text{uncert}}$ as a **convex combination of two Bochner-positive stationary OTFs** representing the tomographically constrained pupil fraction $w_{\text{ov}}(\boldsymbol{\theta}_q) \in (0, 1)$ and the unconstrained upper-layer fraction $1 - w_{\text{ov}}(\boldsymbol{\theta}_q)$:
$$R_{\text{uncert}}(\boldsymbol{\ell}; \lambda) = w_{\text{ov}}\,\exp\!\big(-\tfrac{1}{2} s^2 D_{\text{ov}}(\boldsymbol{\ell})\big) + (1 - w_{\text{ov}})\,\exp\!\big(-\tfrac{1}{2} s^2 (D_{\text{ov}}(\boldsymbol{\ell}) + D_{\text{cresc}}(\boldsymbol{\ell}))\big)$$
- **Strictly Bochner-positive at every wavelength $\lambda \in (0, \infty)$** (convex sum of two valid characteristic functions, $R_{\text{uncert}}(\mathbf{0}; \lambda) \equiv 1$!).
- Automatically reproduces the exact $+s^4 w_{\text{ov}}(1 - w_{\text{ov}})\Delta D^2 / 8$ cumulant curvature across `z, Y, J, H, Ks` with only `+1` mixture-weight logit and `+7` isotropic crescent ring/tip-tilt logits (`< 2,000` parameters!).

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
