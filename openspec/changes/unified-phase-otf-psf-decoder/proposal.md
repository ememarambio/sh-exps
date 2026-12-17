# Proposal

## Why

In the current `veran_otf` configuration, `PSFReconstructionTransformer` trains two disconnected decoders against the same encoder memory—a `1,024`-token `OnAxisPhaseDecoder` (`~1.05M` parameters, achieving `0.189 rad` phase RMS under `1.0 * L_phase`) and a `65`-token `VeranFieldPSFDecoder` (`R_coh` at `0.240 rad` RMS under a weak `0.05` anchor plus an over-smoothing `5.25"` `veran_fov_smooth` penalty)—while `VeranFieldPSFDecoder`'s `32 cycles/D` coherent Fourier cutoff and `[32.0, 42.2] cycles/D` `k^(-11/3)` log-Hann ring gap create a `~0.056 dex` radial wing notch at `32.0-36.5 lambda/D` (and a Ring-4 seesaw between high-LR updates and WSD cooldown). Introducing a selectable single-decoder `unified_otf` head (`--psf-head unified_otf`) unifies `1250 nm` on-axis phase reconstruction with wide-field polychromatic OTF synthesis, eliminates the `32 lambda/D` cutoff bump and `~0.95M` redundant parameters without retraining Stage-1 encoders, and establishes an on-axis-agnostic decoder foundation ready for LTAO and ULTIMATE-Subaru GLAO while keeping `pixel_softmax` and `veran_otf` v1 fully trainable.

## What Changes

- **Add `unified_otf` (`UnifiedVeranFieldPSFDecoder`) as a third selectable `psf_head` alongside `pixel_softmax` and `veran_otf`:**
  - Extend `ExposureConfig.psf_head` to `{"pixel_softmax", "veran_otf", "unified_otf"}` (keeping `"pixel_softmax"` as the default and preserving `"veran_otf"` v1 intact with its `32`-cycle coherent basis and `6` legacy `k^(-11/3)` rings for full backward compatibility and retraining).
  - Resolve head-aware optical defaults when not explicitly overridden: `coherent_fourier_max_cycles = 64` and `uncert_polar_rings = 9` for `unified_otf` (versus `32` and `6` for `veran_otf`), while rejecting mismatched-shape `phase_pupil_amplitude` on `unified_otf` since phase supervision and OTF synthesis share one unified calibrated pupil.
  - Omit `OnAxisPhaseDecoder` (`self.phase_decoder = None`) when `psf_head == "unified_otf"`, routing `model.decode_phase(memory)` through `unified_otf`'s coherent phase branch at `(0.0, 0.0)` in `1250.0 nm` (`ref_nm`) radians and reusing the already-decoded `(0.0, 0.0)` coherent phase during `model.forward(...)` with zero extra decoder pass whenever `(0.0, 0.0)` appears in `queries`.
- **Upgrade coherent wavefront and uncertainty PSD optics in `unified_otf` to eliminate the `32 lambda/D` wing notch:**
  - Condition the `8 x 8` spatial pupil query tokens with smooth `4`-moment patch aperture statistics (`[mean(A), mean(A^2), mean(A*dx), mean(A*dy)] -> Linear(4, dec_dim)`) and co-register them against `32 x 32` SHWFS subaperture keys using unshifted 2D pupil Axial RoPE (`[-16, +16]^2` subaperture units; `(0, 0)` identity RoPE on the summary query token, DM command keys, and auxiliary telemetry context keys) while keeping `(K_rot, V)` hoisted once per exposure.
  - Replace isotropic spatial pooling before low-order modal readout with a spatially un-collapsed `Linear(dec_dim, 8, bias=False) -> flatten -> Linear(64*8, N_low)` readout over a QR-orthonormal basis combining `27` Subaru Zernikes (`n <= 6`) and `3` 4-connected spider-petal Low-Wind-Effect modes (`0` petal modes on single-component test pupils), and project the `1.25 D` (`320 x 320`) `k_max = 64` (`20 x 20` patches -> `160 x 160` coarse grid) padded Fourier speckle branch strictly orthogonal to `[1, Q_1..Q_{N_low}]` over `pupil > 1e-6`.
  - Add `build_dyadic_octave_hann_psd_templates` / all-anisotropic `1/k^2` log-Hann uncertainty PSD synthesis (`9` octave rings at `{0.5, 1, 2, 4, 8, 16, 32, 64, 128} cycles/D` on `N_fft = 512`, each with `4` even angular harmonics `{cos 2phi, sin 2phi, cos 4phi, sin 4phi}` plus `3` Cholesky tip-tilt logits = `48` logits) while keeping stationary `R_total = R_coh * R_uncert` (`R_total(0, 0) == 1`), `O(P)` De-Tilted Chebyshev streaming, Maunakea Ciddor DAR, and IEEE `float32` primary-Brillouin Matrix DTFT unchanged.
- **Integrate `unified_otf` across optimizers, training, evaluation, probes, Slurm scripts, and the LTAO/GLAO roadmap without breaking existing CfCA artifacts:**
  - Support `self.phase_decoder is None` cleanly in `partition_exposure_parameters`, `compute_layerscale_rms`, `psfr train`, `psfr lr-range`, `psfr sobol-sweep`, `psfr eval` (preserving the exact `47`-bin radial grid in `build_stamp_grid_geometry` for 1:1 overlay with completed CfCA runs and running `polychromatic_on_axis` for both `veran_otf` and `unified_otf`), WSD probes, `psfr calibrate-flux` (rejecting both `veran_otf` and `unified_otf`), and `psfr probes` (supporting query-sliced `(0, 0)` pupil attention for `fig01` when `phase_decoder is None` and accepting either `veran_otf` or `unified_otf` in `--veran-otf-checkpoint`).
  - Update `slurm/01_profile.slurm`, `02_lr_range.slurm`, `03_sobol_sweep.slurm`, `05_train.slurm` (`SHAPE_LOSS=sg_chi2` default and `0.0` anchor/`fov_smooth` weights on `unified_otf`), and `06_eval.slurm` to accept `PSF_HEAD=unified_otf`, leave `slurm/submit_campaign.sh` untouched, and add a standalone `slurm/submit_unified_otf.sh` launcher reusing existing Stage-1 `pretrain_*.best.pt` checkpoints.
  - Record deferred LTAO/GLAO upgrades—per-head off-axis tomographic parallax 2D Axial RoPE (`+alpha_h * theta_xy` and sodium LGS cone compression) and non-stationary upper-layer crescent variance-apodized core + halo OTF (`s^2 + s^4` cumulant)—in `docs/ltao-glao-roadmap/`.

## Capabilities

### New Capabilities
<!-- None: all changes extend existing closed-loop reconstructor and CLI capabilities. -->

### Modified Capabilities
- `closedloop-psf-reconstructors`: Add selectable `psf_head="unified_otf"` (`UnifiedVeranFieldPSFDecoder`) with `phase_decoder=None` zero-extra-pass `1250 nm` on-axis phase decoding, `4`-moment pupil patch conditioning, hoisted unshifted 2D pupil Axial RoPE cross-attention, orthogonal `30`-mode QR Zernike + spider-petal and `k_max = 64` padded Fourier coherent phase readout, and `9`-octave `1/k^2` all-anisotropic log-Hann uncertainty PSD synthesis across training, optimizer partitioning, WSD probes, `psfr eval`, `psfr calibrate-flux`, and `psfr probes`.
- `wavefront-evaluation-and-cli`: Extend `--psf-head` CLI validation across `psfr {profile, lr-range, sobol-sweep, train}` to `{"pixel_softmax", "veran_otf", "unified_otf"}`.

## Impact

- **Affected Python modules**:
  - `src/ultimate_project/optics/polychromatic.py` (`1/k^2` dyadic-octave all-anisotropic log-Hann PSD template builder and logit evaluator alongside preserved `veran_otf` v1 templates)
  - `src/ultimate_project/models/psfr.py` (`ExposureConfig` head-aware optical defaults, `4`-moment pupil conditioning, hoisted 2D-RoPE cross-attention, `UnifiedVeranFieldPSFDecoder`, and `PSFReconstructionTransformer` `phase_decoder=None` + zero-extra-pass `(0, 0)` `1250 nm` phase routing)
  - `src/ultimate_project/models/__init__.py` (export `UnifiedVeranFieldPSFDecoder`)
  - `src/ultimate_project/training/optimizers.py`, `src/ultimate_project/training/psfr_runners.py`, `src/ultimate_project/training/psfr_telemetry.py`, `src/ultimate_project/training/psfr_flux_calibration.py`
  - `src/ultimate_project/evaluation/psfr_eval.py`, `src/ultimate_project/visualization/psfr_probes.py`, `src/ultimate_project/cli.py`
- **Cluster & documentation assets**:
  - `slurm/01_profile.slurm`, `slurm/02_lr_range.slurm`, `slurm/03_sobol_sweep.slurm`, `slurm/05_train.slurm`, `slurm/06_eval.slurm`, and new standalone `slurm/submit_unified_otf.sh` (`slurm/submit_campaign.sh` untouched)
  - `docs/ltao-glao-roadmap/` (`README.md`, `02-tomographic-parallax-rope-and-query-attention.md`, `03-nonstationary-uncertainty-and-glao-optics.md` explicit LTAO/GLAO todo checklist updates)
- **Compatibility & dependencies**: Zero new Python dependencies; zero changes to `InterleavedExposureEncoder` (`strict=True` Stage-1 checkpoint transfer preserved); existing `pixel_softmax` and `veran_otf` v1 checkpoints, CLI defaults, and `47`-bin radial evaluation arrays remain 100% backward-compatible.
