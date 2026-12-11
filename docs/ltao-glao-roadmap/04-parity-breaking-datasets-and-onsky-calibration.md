# 04 — Wide-Field Parity-Breaking Simulation Datasets & On-Sky Polychromatic Fine-Tuning

## 1. First-Principles `RP^k` Parity Breaking for Next-Gen SPECULA LTAO/GLAO Datasets

On Subaru's centrosymmetric pupil (`P(-r) == P(r)` to `1.4e-14`), flipping all even pupil phase modes $\phi_{\text{even},t}(\mathbf{r}) \mapsto -\phi_{\text{even},t}(\mathbf{r})$ leaves in-focus polychromatic PSFs **identically invariant at every wavelength $\lambda > 0$**.

While our SCAO update locks parity at zero extra cost using on-axis `(0, 0)` `residual_phase.npy` + `16`-field Parseval smoothness across `±10.5"`, across a `1'–14'` LTAO/GLAO field on-axis phase can decouple completely from outer-ring anisoplanatic modes (such as quadratic field astigmatism $\propto r^2(\cos 2\alpha Z_2^2 + \sin 2\alpha Z_2^{-2})$ that vanishes at `(0, 0)`, `#27`). When generating new **LTAO and GLAO SPECULA training datasets**, break this symmetry globally from first principles using either (or both) of:

1. **Sparse Off-Axis Raytraced Meta-Pupil Phase Supervision (Cheapest in SPECULA)**:
   - Export piston-removed line-of-sight integrated residual phase `off_axis_phase_j.npy` at `4–8` anchor coordinates per exposure (or subsampled `64 x 64` / `27` Zernike projections `[T, Q_anchor, 27]` costing `< 110 KB` per exposure!).
   - Supervising just the `27` Zernike coefficients $\hat{\mathbf{z}}_t(\boldsymbol{\theta}_q)$ during Stage-2 simulation training locks one global parity sheet across the entire `14' x 14'` field with virtually zero disk I/O overhead.
2. **Synthetic Defocus Phase-Diversity Auxiliary Stamp (`+delta_focus Z_2^0`, Purely Image-Based)**:
   - Alternatively, propagate one auxiliary defocused monochromatic stamp per sampled coordinate with known $\delta_{\text{focus}} \approx 1.0\text{ rad}$ $Z_2^0$: because $(\pm\phi_{\text{even}} + \delta_{\text{focus}} Z_2^0)^2$ contains the linear cross-term $\pm 2\delta_{\text{focus}} Z_2^0 \phi_{\text{even}}$, focal intensity symmetry is broken to first order for **every even Zernike and Fourier mode at every `(x, y)` and frame `t`** (`physicist` `#27`).
3. **Optional 3rd Monochromatic Anchor (`Y = 1020 nm` or `H = 1635 nm`) for 2-Component `R_uncert`**:
   - Dual-band `(J = 1250 nm, K = 2200 nm)` determines 1 stationary variance parameter ($s^2$ lever arm `3.10:1`). Adding `Y = 1020 nm` ($s^2 = 1.50$, total `Y:K` lever arm `4.65:1`) gives 3 spectral points to uniquely disentangle the 2-component (`overlap` $s^2$ vs `crescent` $s^4$) non-stationary uncertainty OTF (`03-nonstationary-uncertainty-and-glao-optics.md`).

---

## 2. On-Sky Polychromatic Star-Cutout Fine-Tuning (`--branch-from`)

Once an LTAO/GLAO (or SCAO) checkpoint is pretrained on SPECULA `(J, K)` simulations (already initialized inside a single global parity basin), on-sky `--branch-from` adaptation uses **real polychromatic star cutouts** $Y_{b,q} \in \mathbb{R}^{S \times S}$ (in photoelectrons `e-`) paired with synchronized AO telemetry (`500 Hz` WFS + DM + header `(zenith_angle, parallactic_angle)` + `1D SpectralFilter`):

1. **Affine Flux & Sky-Background Nuisance Marginalization + Read-Noise Poisson Likelihood**:
   - Real crowded-field / survey star cutouts contain unknown true stellar photoelectron count $F_{b,q} > 0$, local residual sky background $B_{b,q}$, detector read noise $\sigma_{\text{ron}}^2$ (e.g., `~5–15 e-` per read), bad-pixel / neighbor-star masks $M_{b,q} \in \{0, 1\}^{S \times S}$, and sub-pixel star centroid offset $\boldsymbol{\delta}_{b,q} \in [-0.5, +0.5]^2\text{ px}$ (folded gratis into `build_dtft_matrices(..., shift_px=...)`!).
   - Model predicted pixel counts as $\hat{\mu}_{b,q}(y, x) = F_{b,q}\,\hat{I}_{b,q}(y, x; \boldsymbol{\delta}_{b,q}) + B_{b,q}$ (solving $(F_{b,q}, B_{b,q}, \boldsymbol{\delta}_{b,q})$ in closed-form / 2-step Gauss-Newton under `torch.no_grad()` or differentiable VP-WLS over unmasked pixels $M_{b,q}$), and minimize the **masked Poisson + Gaussian-read-noise Bregman deviance**:
     $$\mathcal{L}_{\text{onsky}} = \sum_{(y,x)\in M_{b,q}} \left[ (Y + \sigma_{\text{ron}}^2)\ln\frac{Y + \sigma_{\text{ron}}^2}{\hat{\mu} + \sigma_{\text{ron}}^2} - (Y - \hat{\mu}) \right]$$
   - Because this deviance is a true **Bregman divergence** in expected counts $\hat{\mu}$, it remains strictly **unbiased** ($\mathbb{E}[Y] = \hat{\mu}^*$) even on faint, shot-noise- and read-noise-dominated field stars (`SNR ~ 10–30`), never biasing `D_sigma2` toward artificially high Strehl!
2. **Multi-Window (`10 s–120 s`) Backprop via Trajectory Summary Caching**:
   - On sky, science cutouts have `10 s–120 s` exposure times (`W = 50..600` consecutive `0.2 s` telemetry windows). Run the frozen/low-LR encoder across windows in streaming chunks, and backpropagate the single long-exposure star-cutout Bregman loss into `VeranFieldPSFDecoder` (and NCPA offsets) using window-checkpointed gradient accumulation (`O(1)` VRAM independent of $W$!).

---

## 3. Fast Mosaic-Scale (`14' x 14'`) PSF Cube Delivery for Survey Pipelines

- Across a `14' x 14'` ULTIMATE-WFI GLAO field, the PSF varies **smoothly** on `~15"–30"` angular scales. Rather than decoding `10,000` individual star coordinates per `60 s` exposure, evaluate `accumulate_long_exposure_psf_cube` on a `17 x 17` (`289`-node, `~52"` pitch) or `25 x 25` Chebyshev/Cartesian FoV grid (`< 5 s` per `10 s` window stack on 1 CfCA 8-GPU node with hoisted `(K, V)` and `O(P)` Chebyshev streaming) and export standard `PSFEx` / `StarFinder` / `Lenstronomy` spatially varying FITS basis cubes (`PCA` / polynomial FoV coefficients) for direct consumption by galaxy morphology (`GALFIT`, `pysersic`) and crowded-field photometry pipelines.
