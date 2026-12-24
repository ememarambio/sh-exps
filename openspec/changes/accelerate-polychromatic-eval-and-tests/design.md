# Design

## Context

See `proposal.md` for motivation and `specs/` for behavioral contracts. Three physical and systems constraints in the current repository shape the design:

1. **Disparity between `O(P)` Chebyshev OTF nodes and `O(M)` single-slice Matrix-DTFT loops**:
   - The bundled measured NAOJ/SVO `Subaru/IRCS.{J,H,Kp}` tables contain `M = 1,065`, `748`, and `896` laboratory samples (`0.2–0.5 nm` spacing, `2,709` total). While `de_tilted_chebyshev_coherent_otf` already evaluates pupil-lag FFTs at only `P = 7..8` (`16` in `PolychromaticMeanOTFAccumulator`) Chebyshev nodes, `VeranFieldPSFDecoder.query_filter_psf`, `UnifiedVeranFieldPSFDecoder.query_filter_psf`, and `integrated_polychromatic_on_axis_psf` execute an unbatched `for m in range(M):` Python loop calling `build_dtft_matrices` and `separable_matrix_dtft` one slice at a time (`[128, 511] x [511, 511] x [511, 128]`).
   - On Apple Silicon (`device.type == "mps"`), Metal lacks `float64`, so `build_dtft_matrices` drops to `cpu` `float64` on every iteration `m` and copies two `[128, 511]` `float32` trig matrices from host RAM to MPS (`5,418` host-to-GPU transfers per filter query), followed by `metric_device = torch.device("cpu")` readback in `psfr_eval.py`.
2. **Redundant per-stamp `1,065`-slice `PolychromaticDLReference` renders on undersampled `IRCS_J`**:
   - At `20.57 mas/px` on Subaru (`D = 7.92223 m`), `IRCS_J` (`~0.635 lam_eff/D/px > 0.5`) has `undersampled == True`. `PolychromaticDLReference.reference_for_stamp(stamp)` inverts a 1D `41`-point `11 x 11` centroid curve to estimate `(dy, dx)`, then calls `self.render(dy, dx)` (`1,065` `511 x 511 -> 128 x 128` Matrix DTFTs) plus `evaluate_psf_stamp_batch` on **every** `0.2 s` and `10.0 s` predicted, ground-truth, and baseline stamp (`6,121` full renders on CfCA's `3,000`-window `val.csv`), even though the diffraction-limited OTF `self._r_dl` is static and `(dl_peak, dl_fwhm_mas, dl_ee50_mas)` is periodic modulo `1 px` across the interior of `[128, 128]`.
3. **Dual-device test duplication alongside CPU-only constraints**:
   - `_available_devices()` in `tests/test_polychromatic_otf.py`, `tests/test_closedloop_psf.py`, and `tests/test_digital_paper.py` returns `["cpu", "mps"]` (or `["cpu", "cuda"]`), doubling parametrized test work on developer machines, whereas `13` `2-rank gloo` `@pytest.mark.ddp` tests, `--cpu-smoke` / login-node CLIs (`psfr index`, `psfr compare-eval`), `rtol=0` bitwise resume tests, and `float64` analytical proofs genuinely require `cpu` (and macOS sandboxes / CI runners block Metal/CUDA).

## Goals / Non-Goals

**Goals:**
- Reduce `2,709`-slice `Subaru/IRCS.{J,H,Kp}` polychromatic PSF synthesis and `PolychromaticDLReference` overhead by `~20x–50x` across `cpu`, `mps`, and `cuda` while preserving 100% of measured laboratory filter ripple moments, `throughput.requires_grad` autograd support, 24-bit IEEE `float32` optical GEMMs, and `atol <= 1e-5` (`Hellinger < 1e-6`) parity against exact `M`-slice propagation.
- Replace per-stamp `PolychromaticDLReference` Matrix-DTFT rendering on interior undersampled stamps with an `O(1)` precomputed 2D sub-pixel bilinear lookup table over `[-0.5, +0.5]^2 px`.
- Default `pytest` device selection to the single best available device (`cuda` > `mps` > `cpu`) with an opt-in `--all-devices` (`ULTIMATE_TEST_ALL_DEVICES=1`) cross-device matrix flag, keeping all `@pytest.mark.ddp` and `10.0 s` / `IRCS` tests active in default `pytest` (`~2–3 min` total walltime).

**Non-Goals:**
- Modifying `ExposureConfig`, transformer/decoder parameter tensors, saved `.pt` `state_dict()` schemas, `eval_mean_psf_baseline_train.npz` keys/shapes, or `SpectralFilter` public attributes (`num_wavelengths`, `wavelengths_nm`, `throughput`, `weights`).
- Dropping `cpu` device support from `ultimate_project` or deselecting `@pytest.mark.ddp` / `10.0 s` tests from default `pytest`.

## Decisions

### 1. Projected `O(Q)` Chebyshev PSF-Node Quadrature (`w_cheb = w_M @ B_M_to_Q`) + Chunk-Batched Matrix DTFT
- **Choice**:
  1. Introduce a shared vectorized chunk-batched Matrix-DTFT helper in `src/ultimate_project/optics/polychromatic.py` that processes `C` wavelength slices (`slice_chunk = 32`) simultaneously across arbitrary batch/query shapes `[..., C, L_y, L_x] -> [..., C, S_y, S_x]`:
     - Builds `[..., C, S, L]` `cos`/`sin` (+ Brillouin mask + optional `sinc` pixel box) in `float64` on `trig_dev = cpu` when `device.type == "mps"` (else `device`), casts once per chunk via split `.to(dtype=real_dtype).to(device=device)` (`2` host-to-MPS transfers per `32`-slice chunk instead of `5,418` single-slice transfers), and executes forward/backward GEMMs under `_optical_autocast_disabled` and `_ieee_fp32_matmul` (`24`-bit IEEE `float32` when `real_dtype == torch.float32`, `float64` when `real_dtype == torch.float64`).
  2. When `use_chebyshev=True` (in `integrated_polychromatic_on_axis_psf`, `VeranFieldPSFDecoder.query_filter_psf`, `UnifiedVeranFieldPSFDecoder.query_filter_psf`, `PolychromaticMeanOTFAccumulator.synthesize_mean_psfs`, and `PolychromaticDLReference`), exploit the analytic ($C^\infty$) smoothness of monochromatic focal intensity $\text{PSF}(\mathbf{m}; \lambda)$ with respect to $s = \lambda_{\text{ref}} / \lambda$ while keeping the measured filter curve $w_m$ unsmoothed:
     - Determine the maximum focal excursion in units of $\lambda_{\min}/D$:
       $$r_{\max,\lambda/D} = \frac{\gamma_{\max}\, D_{\text{px}}}{N_{\text{ref}}} \left(\frac{\max(S_y, S_x)}{2} + \delta_{\max,\text{px}}\right)$$
       where $\delta_{\max,\text{px}}$ bounds `|shift_y_px|` and `|shift_x_px|` (`tilt + DAR` across the batch/filter), and $\Delta s = (\lambda_{\max} - \lambda_{\min}) / \bar{\lambda}$.
     - Select the adaptive Chebyshev PSF-node count:
       $$Q = \min\!\Big(M,\; \max\!\big(32,\; \lceil 16 + 3.2\, r_{\max,\lambda/D}\, \Delta s \rceil\big)\Big).$$
       When $M \le Q$ (e.g., `11`-slice `canonical_{j,h,ks}_filter` or `21`-slice resampled filters), evaluate all $M$ exact wavelengths directly ($Q = M$, zero quadrature projection). When $M > Q$ (e.g., `1,065` / `748` / `896`-slice `Subaru/IRCS.{J,H,Kp}` where $Q \approx 36\text{--}50$), construct $Q$ second-kind Chebyshev nodes $\lambda_q \in [\lambda_{\min}, \lambda_{\max}]$ and the exact `[M, Q]` `float64` barycentric Lagrange interpolation matrix $B_{m,q}$ (`sum_q B_{m,q} == 1`), and project the `M` filter weights linearly:
       $$\tilde{w}_q = \sum_{m=1}^{M} w_m\, B_{m,q}, \qquad I_F(\mathbf{m}) = \operatorname{clamp}_{\ge 0}\!\left(\sum_{q=1}^{Q} \tilde{w}_q\, \text{PSF}(\mathbf{m}; \lambda_q)\right).$$
     - Preserve autograd when `sf.weights.requires_grad` is `True` by computing `w_cheb = torch.matmul(sf.weights, b_mat.to(device=sf.weights.device, dtype=sf.weights.dtype))`.
  3. Keep `integrated_polychromatic_on_axis_psf(..., use_chebyshev=False)` strictly on all `M` exact wavelengths (zero Chebyshev OTF or PSF approximation), accelerated solely by `slice_chunk = 32` batching so exact `M`-slice oracle tests run `~10x` faster without relaxing the oracle.
- **Rationale & Alternatives Considered**:
  - Because `w_m` carries all high-frequency Fabry-Pérot interference coating ripples while $\text{PSF}(\mathbf{m}; \lambda)$ varies across at most $r_{\max,\lambda/D} \Delta s \approx 7\text{--}11$ Airy cycles over an IRCS passband, $\sum_{m=1}^M w_m B_{m,q}$ integrates every `0.2 nm` SVO sample *analytically* against the Chebyshev basis, achieving `< 10^{-6}` max-pixel error (`Hellinger ~ 10^{-7}`) in `~115` total DTFT slices across `IRCS_{J,H,Kp}` instead of `2,709` (`~24x` fewer FLOPs on top of chunk-batching).
  - *Alternative — Resample `ircs_{j,h,kp}_filter` via `max_wavelengths=32`*: Rejected because bin-averaging `SpectralFilter` mutates `filt.num_wavelengths`, `filt.wavelengths_nm`, and `filt.throughput` (breaking measured-ripple and `len >= 500` filter-curve invariants) and has `O(1/Q^2)` midpoint error instead of spectral Chebyshev convergence.
  - *Alternative — Chunk-batch all `2,709` DTFT slices without Chebyshev PSF-node projection*: Rejected in design review because `2,709` `511 x 511` GEMMs per query still cost `~25x` more compute on both CPU tests and CfCA `3,000`-window evaluations for `< 10^{-6}` difference.

### 2. Precomputed `O(1)` 2D Sub-Pixel `PolychromaticDLReference` Lookup Table
- **Choice**:
  - When `self.undersampled` is `True` (`geom.scale_lam_d_per_px > 0.5 + 1e-6`, e.g. `IRCS_J` at `20.57` or `52.77 mas/px`), precompute in `PolychromaticDLReference.__init__` a `G x G` (`G = 17`, step `0.0625 px` across `s_y, s_x in [-0.5, +0.5]`) `float64` table of `(dl_peak, dl_fwhm_mas, dl_ee50_mas)`:
    - Exploit spatial separability of `self._r_dl` (`[1, L_y, L_x]`): for each `Q`-node wavelength chunk, compute 1D shifted DTFT factors `[C_chunk, G * S, L]` once along `y` and once along `x` (`17 * 128 = 2,176` rows—only `17x` a single `Q`-node stamp rather than `289x`), form the `289` `[S, S]` diffraction-limited stamps `[289, S, S]`, and evaluate all `289` `(dl_peak, dl_fwhm_mas, dl_ee50_mas)` triples in **one batched `evaluate_psf_stamp_batch` call** (`< 0.1 s` on CPU, `< 10 ms` on GPU).
  - In `reference_for_stamp(stamp)`:
    1. Estimate `(dy, dx) = self.estimate_shift_px(stamp)`, decompose `iy_rel = round(dy)`, `ix_rel = round(dx)`, and clamp `frac_y = clip(dy - iy_rel, -0.5, 0.5)`, `frac_x = clip(dx - ix_rel, -0.5, 0.5)`.
    2. Whenever `max(abs(iy_rel), abs(ix_rel)) <= self.stamp // 4` (`<= 32 px` on `128 x 128`, leaving `>= 32 px >= 20 lam/D` to every stamp border so integer pixel shifts are translation-invariant for peak, FWHM, and EE50), return bilinearly interpolated `(dl_peak, dl_fwhm_mas, dl_ee50_mas)` from the `[17, 17, 3]` LUT in `O(1)` (`~5 us`, zero Matrix-DTFT calls).
    3. If `max(abs(iy_rel), abs(ix_rel)) > self.stamp // 4` (extreme near-edge star where border truncation alters cropped `EE50`), fall back to `self.render(dy, dx)` + `evaluate_psf_stamp_batch`.
- **Alternatives considered**:
  - *1D separable product approximation `dl_peak(sy, sx) ~= dl_peak(sy, 0) * dl_peak(0, sx) / dl0_peak`*: Rejected because circular/annular Subaru spider pupils and radial `FWHM`/`EE50` contours are not Cartesian-separable at `(0.5, 0.5) px`, whereas a true 2D `17 x 17` table captures `(0.5, 0.5) px` corner aliasing directly (`rtol < 5e-4` vs. exact `render(dy, dx)`).

### 3. Centralized Single-Best-Device `pytest` Policy with `--all-devices` Opt-In
- **Choice**:
  - Register `pytest_addoption` (`--all-devices`, `action="store_true"`) in `tests/conftest.py` alongside `ULTIMATE_TEST_ALL_DEVICES` (`"1"` / `"true"` / `"yes"`), exposing:
    - `best_test_device() -> torch.device`: returns `cuda` if `torch.cuda.is_available()`, else `mps` if `torch.backends.mps.is_available()`, else `cpu`.
    - `configured_test_devices(*, as_str: bool = False)`: returns `[best_test_device()]` by default, or `[cpu, best_test_device()]` (deduplicated if `best == cpu`, plus `cuda` if both exist) when `--all-devices` / `ULTIMATE_TEST_ALL_DEVICES=1` is active.
  - Wire `_available_devices()` in `tests/test_polychromatic_otf.py`, `tests/test_closedloop_psf.py`, and `tests/test_digital_paper.py` to `configured_test_devices`, and use `str(best_test_device())` in non-DDP, non-bitwise `10.0 s` / `IRCS` pipeline tests in `tests/test_closedloop_psf.py` (exercising real `bfloat16` autocast on `mps`/`cuda` and falling back seamlessly to `cpu` in sandboxes/CI).
  - Keep explicit `device="cpu"` strictly on: (a) all `@pytest.mark.ddp` `2-rank gloo` tests (`gloo` does not reduce `mps` tensors), (b) `--cpu-smoke` and offline CPU CLI tests (`psfr index`, `psfr compare-eval`, `psfr lr-range --recompute-only`), (c) `rtol=0, atol=0` bitwise checkpoint-resume / notebook-parity tests, and (d) `float64`-only precision comparisons (`test_ieee_fp32_vs_fp64_outer_wing_precision_and_tf32_context`, explicit CPU-to-MPS cast guards).

## Risks / Trade-offs

- **[Risk] Negative Chebyshev Lagrange weights $\tilde{w}_q < 0$ causing `~ -1e-9` outer-wing roundoff** -> **Mitigation**: Evaluate `w_cheb = w_M @ B_M_to_Q` in `float64`, accumulate weighted slice chunks in `float64` (in `PolychromaticMeanOTFAccumulator`) or `float32`, and apply `.clamp_min(0.0)` after the weighted sum so output stamps remain strictly nonnegative while verifying unclamped Bochner `raw.min() >= -1e-6` per slice.
- **[Risk] Large off-center star shift (`+25 px`) + coarse pixel scale (`100 mas/px`) increasing chromatic Airy oscillation across the band** -> **Mitigation**: Bound $\delta_{\max,\text{px}} = \max(|shift_y|, |shift_x|)$ dynamically per call in $r_{\max,\lambda/D}$ so $Q = \min(M, \max(32, \lceil 16 + 3.2\, r_{\max,\lambda/D}\, \Delta s \rceil))$ automatically increases (up to $M$) on extreme off-center tests.
- **[Risk] `mps` `bfloat16` autocast slightly widening tolerances relative to `cpu` `float32` in migrated pipeline tests** -> **Mitigation**: Only migrate pipeline tests that assert physical/schema/parity tolerances already compatible with `psfr eval`'s documented `bfloat16` autocast + `float64` metric-reduction path (`atol=1e-5` / `rtol=1e-5`), leaving `rtol=0, atol=0` bitwise tests pinned to `cpu`, and verify under both default best-device and `--all-devices`.

## Migration Plan

1. Implement the chunk-batched Matrix-DTFT helper and projected `O(Q)` Chebyshev PSF-node quadrature in `src/ultimate_project/optics/polychromatic.py` and wire `VeranFieldPSFDecoder.query_filter_psf`, `UnifiedVeranFieldPSFDecoder.query_filter_psf`, `integrated_polychromatic_on_axis_psf`, and `PolychromaticMeanOTFAccumulator.synthesize_mean_psfs`.
2. Add the precomputed `17 x 17` 2D sub-pixel bilinear `(dl_peak, dl_fwhm_mas, dl_ee50_mas)` LUT (with near-border fallback) to `PolychromaticDLReference` in `src/ultimate_project/evaluation/psfr_eval.py`.
3. Add `--all-devices` / `ULTIMATE_TEST_ALL_DEVICES` and `best_test_device()` / `configured_test_devices()` in `tests/conftest.py`, connect `_available_devices()` and `10.0 s` / `IRCS` pipeline tests, and verify full-suite runtime and parity.
