# LTAO & ULTIMATE-Subaru GLAO PSF-Reconstruction Roadmap

This folder catalogs the architectural, wave-optics, simulation-dataset, and on-sky calibration ideas intentionally **deferred out of the SCAO + Subaru IRCS change (`openspec/changes/polychromatic-otf-psf-decoder`)**, so that the current SCAO model stays small (`~24.05M` parameters, `~31.95 / 39.49 GiB` on CfCA A100-40GB at `B = 1`) while providing a clean, self-contained foundation for **LTAO (`4 SHWFS + LO Tip-Tilt`)** and **ULTIMATE-Subaru WFI GLAO (`8 SHWFS + LO Tip-Tilt`)**.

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

## 2. What Carries Over Untouched from SCAO `VeranFieldPSFDecoder`

The SCAO `VeranFieldPSFDecoder` was intentionally designed so **zero decoder assumptions have to be thrown away** when moving to LTAO and GLAO:
- **Self-contained per-coordinate `(x, y)` decoding**: Never reads `OnAxisPhaseDecoder`'s `phase_j_rad` (there is no privileged "on-axis" guide star in an `8-LGS` GLAO ring) and avoids any global meta-pupil raster (which would explode past `16,000 x 16,000` pixels over a `14' x 14'` `10 km` layer).
- **1D Filter-Only `SpectralFilter` + `O(P)` Chebyshev Streaming + Ciddor DAR**: Directly reusable for IRCS, MOIRCS, and ULTIMATE-WFI broadband and narrowband (`H-alpha` / `[OIII]` / `Br-gamma` / `H2` / `[FeII]`) surveys.
- **Two-Level Activation Checkpointing, Hoisted `(K, V)` & Bregman (`sg_chi2` / `poisson_kl`) Stacking Losses**: Essential prerequisites for keeping multi-WFS `T = 100` runs inside CfCA A100-40GB memory limits and producing unbiased `10 s–1 hr` stacked survey PSF cubes.

---

## 3. Roadmap Documents in This Folder

1. **[01-multi-wfs-sensor-fusion-encoder.md](01-multi-wfs-sensor-fusion-encoder.md)** — Multi-WFS (`4` LTAO / `8` GLAO) LGS SHWFS + asynchronous Low-Order NGS Tip-Tilt sensor fusion, LGS spot-elongation geometry, `ExposureMemory` schema extensions, and register-bottlenecked `omega` cross-frame schedules for CfCA 40GB GPUs.
2. **[02-tomographic-parallax-rope-and-query-attention.md](02-tomographic-parallax-rope-and-query-attention.md)** — Per-head conjugation-altitude 2D Axial RoPE encoding tomographic beam shear & sodium cone compression, shared physical-meter query/key grids, lightweight `8 x 8` query self-attention, and Subaru spider-petal low-wind-effect basis modes.
3. **[03-nonstationary-uncertainty-and-glao-optics.md](03-nonstationary-uncertainty-and-glao-optics.md)** — Two-component (`s^2 + s^4` / overlap-vs-crescent) non-stationary `R_uncert` for wide-field (`>= 60"`) and blueward (`Y/z < 1.1 um`) bands, `H_p = 512` (`N_fft = 1024`) GLAO `100 mas/px` Moffat-wing synthesis, and `14' x 14'` mosaic distortion / narrowband AOI passband shifts.
4. **[04-parity-breaking-datasets-and-onsky-calibration.md](04-parity-breaking-datasets-and-onsky-calibration.md)** — Breaking centrosymmetric `RP^k` even-phase sign ambiguity across wide fields via synthetic defocus diversity or sparse off-axis meta-pupil phases in SPECULA, on-sky noisy star-cutout fine-tuning (`--branch-from`), and fast mosaic FoV PSF-cube interpolation.
