# LTAO & ULTIMATE-Subaru GLAO PSF-Reconstruction Roadmap

This folder catalogs the architectural, wave-optics, simulation-dataset, and on-sky calibration ideas intentionally **deferred out of the SCAO + Subaru IRCS OTF changes (`polychromatic-otf-psf-decoder` and `unified-phase-otf-psf-decoder`)**, so that the current SCAO `UnifiedVeranFieldPSFDecoder` (`--psf-head unified_otf`) stays compact (`~23.06M` parameters with `phase_decoder = None`, `< 30.5 / 39.49 GiB` on CfCA A100-40GB at `B = 1`) while providing a clean, self-contained foundation for **LTAO (`4 SHWFS + LO Tip-Tilt`)** and **ULTIMATE-Subaru WFI GLAO (`8 SHWFS + LO Tip-Tilt`)**.

---

## 1. Multi-Regime Progression Matrix

| Dimension | Current Phase: **SCAO (AO188 / AO3k + IRCS)** | Next Phase: **LTAO (`4 LGS + LO NGS`)** | Target Wide-Field Phase: **ULTIMATE-Subaru WFI GLAO (`8 LGS + LO NGS`)** |
|---|---|---|---|
| **High-Order WFSs** | `1` on-axis SHWFS (`32 x 32`, `788` subaps) | `4` LGS SHWFSs (`~30"–60"` asterism, `90 km` sodium cone) | `8` LGS SHWFSs (`~7'` radius ring, `90 km` sodium cone) |
| **Low-Order Truth / TT** | Implicit in single NGS WFS | `1–3` off-axis NGS Low-Order Tip-Tilt / Focus sensors (asynchronous cadence) | `3–4` off-axis NGS Tip-Tilt / Focus / Truth sensors across `14'` field |
| **Science Camera & FoV** | IRCS `20.57 mas/px` (`21" x 21"`) & `52.77 mas/px` (`54" x 54"`) | Narrow/Medium-field NIR imager / IFU (`~1'–2'` FoV, `10–20 mas/px`) | ULTIMATE-WFI (`4 x` HAWAII-2RG mosaic, `14' x 14'` FoV, `100 mas/px`) & MOIRCS (`117 mas/px`) |
| **Correction Regime** | Diffraction-limited core + anisoplanatic off-axis elongation (`Strehl_K ~ 40%–85%`) | Tomographic cylinder (`Strehl_K ~ 30%–70%` across `~1'`, cone + generalized fitting error) | Ground-layer seeing reducer (`FWHM ~ 0.15"–0.30"`, partial-AO Moffat wings, `gamma = 3.5..6.2`) |
| **Tokens per Frame (`T=100`)** | `~816` (`8.16e4` / exposure) | `~3,200` (`3.2e5` / exposure) | `~6,400` (`6.4e5` / exposure) |
| **Uncertainty Scaling** | Stationary Maréchal `exp(-0.5 s^2 D_sigma2)` accurate for `1.15–2.35 um` (`J–H–Ks`) | Mild-to-strong non-stationary upper-layer crescent (`s^2 + s^4` cumulant) | Strong spatial non-stationarity (`> 60%` upper-layer non-overlap) + `Y`-band (`1.02 um`) support |
| **Pupil / FFT Grid** | `H_p = 256, N_fft = 512` (`8.33"` `J` Nyquist period + Brillouin guard) | `H_p = 256, N_fft = 512` (sufficient at `10–20 mas/px`) | `H_p = 512, N_fft = 1024` (`16.66"` `J` period) for unmasked `12.8"` (`128 x 128 @ 100 mas/px`) wings |

---

## 2. What Landed in SCAO (`VeranFieldPSFDecoder` & `UnifiedVeranFieldPSFDecoder`)

The SCAO OTF decoders ([psfr.py](../../src/ultimate_project/models/psfr.py) and [polychromatic.py](../../src/ultimate_project/optics/polychromatic.py)) were designed so **zero decoder assumptions have to be thrown away** when moving to LTAO and GLAO:
- **Zero-extra-pass unified phase + OTF decoding (`--psf-head unified_otf`, `phase_decoder = None`)**: Drops the redundant standalone `OnAxisPhaseDecoder` (`~0.98M` net parameter reduction to `~23.06M`) and reuses `(0.0, 0.0)` coherent pupil phase directly in `1250.0 nm` radians during `forward()`, while keeping self-contained per-coordinate `(x, y)` decoding with no global meta-pupil raster.
- **Smooth `4`-moment pupil patch conditioning & hoisted unshifted 2D pupil Axial RoPE**: Conditions `8 x 8` `1.25 D` (`320 x 320`) spatial query tokens on continuous `[mean(A), mean(A^2), mean(A*dx), mean(A*dy)]` aperture moments and co-registers query patches with illuminated SHWFS subaperture keys via unshifted 2D pupil Axial RoPE (`(0.0, 0.0)` rotary coordinates on summary, DM command, and telemetry context tokens; `(K_rot, V)` projected once per block per exposure).
- **Spatially un-collapsed `30`-mode QR Zernike + `3` spider-petal LWE basis & orthogonal `k_max = 64` Fourier phase**: Appends `3` `4`-connected Subaru spider-quadrant petal modes to the `27` Noll Zernikes (`N_low = 30` orthonormal zero-piston modes read out via `Linear(dec_dim, 8, bias=False) -> flatten -> Linear(64*8, N_low)`), and projects `1.25 D` padded `k_max = 64` (`160 x 160` coarse grid) Fourier speckles orthogonal to `[1, Q_1..Q_{N_low}]` in IEEE `float32`.
- **`9` dyadic-octave `1/k^2` all-anisotropic log-Hann uncertainty rings (`48` logits)**: Covers `{0.5, 1, 2, 4, 8, 16, 32, 64, 128} cycles/D` on `N_fft = 512` with exact log-frequency partition of unity and `{cos 2phi, sin 2phi, cos 4phi, sin 4phi}` harmonics on every ring `r = 0..8` (+ `3` Cholesky tip-tilt logits), eliminating the `32..36.5 lambda/D` radial wing notch while keeping `veran_otf` v1 (`k_max = 32`, `6` `k^(-11/3)` rings, `29` logits) selectable.
- **1D Filter-Only `SpectralFilter` + `O(P)` Chebyshev Streaming + Ciddor DAR + Two-Level Activation Checkpointing + Bregman (`sg_chi2` / `poisson_kl`) Stacking Losses**: Directly reusable for IRCS, MOIRCS, and ULTIMATE-WFI broadband and narrowband surveys inside CfCA A100-40GB memory limits.

---

## 3. Deferred LTAO / GLAO Todo Checklist

- [ ] **Multi-WFS + asynchronous LO NGS sensor fusion encoder** ([01-multi-wfs-sensor-fusion-encoder.md](01-multi-wfs-sensor-fusion-encoder.md)): Extend `ExposureMemory` for `4` (LTAO) / `8` (GLAO) LGS SHWFSs (`wfs_sky_xy_arcsec`, `wfs_inv_altitude_m`), LGS perspective spot-elongation channels, asynchronous LO NGS tip-tilt/focus context tokens, and intra-WFS + register-bottlenecked `omega` temporal attention.
- [ ] **Per-head learnable off-axis tomographic parallax & sodium LGS cone 2D Axial RoPE (`+alpha_h * theta_xy`)** ([02-tomographic-parallax-rope-and-query-attention.md](02-tomographic-parallax-rope-and-query-attention.md)): Upgrade `UnifiedPSFCrossAttention`'s unshifted 2D pupil Axial RoPE (`alpha_h = 0`) to per-head learnable slant conjugation altitudes (`q_coords + alpha_h * theta_xy` on science queries and `(1 - eta_w * H_h) * r_a + alpha_h * theta_w` cone-compressed coordinates on LGS WFS keys), plus optional `65 x 65` per-field query self-attention for partial multi-WFS footprint stitching.
- [ ] **Non-stationary upper-layer crescent variance-apodized (`s^2 + s^4` cumulant) polychromatic OTFs** ([03-nonstationary-uncertainty-and-glao-optics.md](03-nonstationary-uncertainty-and-glao-optics.md)): Replace single stationary `exp(-0.5 * s^2 * D_sigma2)` when moving past `>= 60"` FoV or blueward into `Y/z` (`< 1.1 um`) with a Bochner-positive non-stationary overlap-vs-crescent (`s^2 + s^4` cumulant) core + auxiliary crescent halo formulation preserving `R_total(0, 0) == 1`, alongside `H_p = 512, N_fft = 1024` (`100 mas/px`) ULTIMATE-WFI GLAO Brillouin grids.
- [ ] **Wide-field `RP^k` parity-breaking SPECULA datasets & on-sky star-cutout `--branch-from` adaptation** ([04-parity-breaking-datasets-and-onsky-calibration.md](04-parity-breaking-datasets-and-onsky-calibration.md)): Add sparse off-axis Zernike/meta-pupil phase anchors (or `+delta_focus Z_2^0` diversity stamps) + optional `Y`-band (`1020 nm`) spectral anchor in LTAO/GLAO simulations, and masked Poisson + read-noise Bregman star-cutout fine-tuning.

---

## 4. Roadmap Documents in This Folder

1. **[01-multi-wfs-sensor-fusion-encoder.md](01-multi-wfs-sensor-fusion-encoder.md)** — Multi-WFS (`4` LTAO / `8` GLAO) LGS SHWFS + asynchronous Low-Order NGS Tip-Tilt sensor fusion, LGS spot-elongation geometry, `ExposureMemory` schema extensions, and register-bottlenecked `omega` cross-frame schedules for CfCA 40GB GPUs.
2. **[02-tomographic-parallax-rope-and-query-attention.md](02-tomographic-parallax-rope-and-query-attention.md)** — Per-head conjugation-altitude 2D Axial RoPE encoding tomographic beam shear & sodium cone compression, shared physical-meter query/key grids, lightweight `8 x 8` query self-attention, and Subaru spider-petal low-wind-effect basis modes.
3. **[03-nonstationary-uncertainty-and-glao-optics.md](03-nonstationary-uncertainty-and-glao-optics.md)** — Two-component (`s^2 + s^4` / overlap-vs-crescent) non-stationary `R_uncert` for wide-field (`>= 60"`) and blueward (`Y/z < 1.1 um`) bands, `H_p = 512` (`N_fft = 1024`) GLAO `100 mas/px` Moffat-wing synthesis, and `14' x 14'` mosaic distortion / narrowband AOI passband shifts.
4. **[04-parity-breaking-datasets-and-onsky-calibration.md](04-parity-breaking-datasets-and-onsky-calibration.md)** — Breaking centrosymmetric `RP^k` even-phase sign ambiguity across wide fields via synthetic defocus diversity or sparse off-axis meta-pupil phases in SPECULA, on-sky noisy star-cutout fine-tuning (`--branch-from`), and fast mosaic FoV PSF-cube interpolation.
