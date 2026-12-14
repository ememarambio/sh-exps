# Design

## Context

See [proposal.md](proposal.md) for motivation and [spec.md](specs/closedloop-psf-reconstructors/spec.md) for behavioral contracts.

On Subaru AO188+IRCS (`D = 7.92223 m`, `D_sec = 2.59767 m`, `32 x 32` SHWFS subapertures at `700 nm`, `702` DM modes at `2 ms` cadence with `1`-step delay, `[256, 256]` `1250 nm` residual phase, and `[128, 128]` `0.5 * lambda / D` J/K PSF stamps), `PSFReconstructionTransformer` configured with `psf_head="veran_otf"` combines two distinct optical and optimization regimes:

1. **Step-0 anti-shielded Airy OTF versus Bregman intensity denominators**: `VeranFieldPSFDecoder` initializes `uncert_head` with `softplus_bias = -3.0` (`softplus(-3.0) ≈ 0.0486 rad^2`) so step-0 `R_uncert > 0.90` at mid-pupil lags, preventing $R_{\text{uncert}} \approx 0$ from exponentially shielding coherent phase ($R_{\text{coh}}$) gradients. Consequently, step-0 `veran_otf` stamps are near-diffraction-limited Airy patterns whose dark rings and outer wings (`> 10 lambda / D`) lie near $10^{-7}\text{--}10^{-9}$, whereas closed-loop SPECULA target stamps contain a $10^{-4}\text{--}10^{-3}$ atmospheric seeing halo. Under stop-gradient Pearson $\chi^2$ (`shape_loss="sg_chi2"`, $\frac{1}{4}\sum (\hat{p} - p)^2 / (\hat{p}.\text{detach}() + 10^{-9})$), those small step-0 denominators inflate initial `loss_shape` to `2.23–3.07` (vs. `0.123` under bounded squared Hellinger and `0.96` for normalized `loss_phase`).
2. **Two-timescale parameter response during a `200`-step exponential LR ramp (`1e-6 -> 3e-2`)**: `uncert_head` is a single `nn.Linear(2 * dec_dim + 6, 29)` readout outside `LayerScale(1e-4)` that fills the isotropic seeing halo as soon as $\eta \approx 5\times 10^{-5}\text{--}3.9\times 10^{-4}$ (collapsing `sg_chi2` by `-2.15`, `> 92%` of the total `train_loss` drop), whereas both `OnAxisPhaseDecoder` and `VeranFieldPSFDecoder.blocks` sit behind `3` cross-attention blocks with `LayerScale(1e-4)` and `24` encoder blocks (`encoder_lr_scale = 0.3`), whose `Muon` + `AdamW` descent window lies at $\eta \approx 4.5\times 10^{-3}\text{--}1.0\times 10^{-2}$.
3. **Dual pupil-phase representations and centrosymmetric even-mode parity**: Because Subaru's pupil satisfies $P(-\mathbf{r}) = P(\mathbf{r})$, even coherent phase modes ($\phi_{\text{even}} \mapsto -\phi_{\text{even}}$) yield identical PSFs across all wavelengths. `psfr train` breaks this $\mathrm{RP}^{14}$ sign symmetry via zero-extra-pass `veran_parity_regularizers` (`--veran-phase-anchor-weight 0.05`, `--veran-fov-smooth-weight 0.01`), which were previously omitted in `psfr sobol-sweep` and unlogged in TensorBoard / held-out WSD probes.

## Goals / Non-Goals

**Goals:**
- Ensure supervised `psfr lr-range` brackets the transformer/`Muon` active descent window (`~4.5e-3..9.1e-3` on Subaru Stage-2 transfer) identically across `pixel_softmax` and `veran_otf` regardless of `--shape-loss` (`hellinger`, `mse`, `sg_chi2`, `poisson_kl`) or custom training weights.
- Align `psfr sobol-sweep` supervised `veran_otf` trial stepping 1:1 with `psfr train` by supporting `--veran-phase-anchor-weight` and `--veran-fov-smooth-weight` at zero extra decoder passes while preserving canonical unweighted held-out `V_ref` trial ranking.
- Expose both `OnAxisPhaseDecoder` (`phase_j_rad`) and `VeranFieldPSFDecoder` on-axis `(0, 0)` coherent phase ($R_{\text{coh}}$) convergence in `float32`/`float64` via TensorBoard (`train/loss_veran_*`, `sweep/loss_*`, `probe/veran_phase_rms_rad`) and the 2x3 WSD probe figure suptitle (`R_coh RMS`), with zero changes to `.pt` checkpoint state or `--resume` compatibility.

**Non-Goals:**
- Altering `PSFReconstructionTransformer` / `VeranFieldPSFDecoder` weights, `state_dict()`, `settings`, `schedule`, or step-0 `softplus_bias = -3.0` anti-shielding initialization.
- Changing `_suggest_psfr_lr_window`'s zero-phase `float64` Nadaraya-Watson log-LR math or `psfr lr-range --recompute-only` CSV recomputation for MultiMAE pretraining.
- Changing the 2x3 panel geometry of `render_supervised_probe_figure` or adding 2D coherent-phase arrays to `step_*.npz` snapshots.

## Decisions

### Decision 1: Canonical Unweighted `V_ref` Stepping & Scoring in Supervised `psfr lr-range`
- **Choice**: When `objective == "supervised"` inside `run_psfr_lr_range` (`psfr_sweep.py`, e.g., via a `canonical_vref_only: bool = True` flag passed to `_prepare_closedloop_context`), validate CLI loss-weight arguments as before (preserving fail-fast rejection of negative/all-zero CLI inputs), then override the active sweep context strictly to canonical unweighted `V_ref`:
  $$V_{\text{ref}} = L_{\text{phase}} + L_{\text{hellinger}} + L_{\text{flux}}$$
  (`psf_shape_loss = "hellinger"`, `phase_weight = 1.0`, `shape_weight = 1.0`, `flux_weight = 1.0`, `consistency_weight = 0.0`, `veran_phase_anchor_weight = 0.0`, `veran_fov_smooth_weight = 0.0`, `term_keys = ["phase", "shape", "flux"]`), computed in IEEE `float32` outside `bfloat16` SDPA autocast via `_UnitSumNormalize` (`float64` backward projection on `cpu`/`cuda`, `float32` on `mps`). Update `slurm/02_lr_range.slurm` to pass `--shape-loss hellinger` explicitly for supervised runs while keeping `run_psfr_lr_range` itself invariant to any `--shape-loss` passed on the CLI.
- **Physical & numerical rationale**: Squared Hellinger distance $\frac{1}{2}\sum (\sqrt{\hat{p} + \varepsilon} - \sqrt{p + \varepsilon})^2 \in [0, 1]$ is globally bounded even on diffraction-limited Airy dark rings (`~0.123` at step 0 on `veran_otf` vs. `2.23–3.07` for `sg_chi2`), while `VeranFieldPSFDecoder`'s Parseval OTF normalization starts with `L_flux ≈ 5e-4`. Thus `L_phase` (`~1.0 -> 0.68`) dominates `V_ref`'s descent slope, placing `[lr_low, lr_high]` directly on the `[4.48e-3, 9.11e-3]` transformer/`Muon` descent window and aligning `psfr lr-range` with the exact `V_ref` objective already used by `psfr sobol-sweep` validation and `psfr train` `.best.pt` selection.
- **Alternatives considered**:
  - *Per-term bottleneck windowing in `_suggest_psfr_lr_window` while stepping on `sg_chi2`*: Adds multi-column heuristic thresholds (`rel_drop` cutoffs to filter noisy `10^-4` `flux_loss` fluctuations) for no downstream gain once `sobol-sweep` already tests `sg_chi2` stability across 16 `200`-step WSD trials inside `[lr_low, lr_high]`.
  - *Raising `VeranFieldPSFDecoder` step-0 `softplus_bias` from `-3.0` to `+0.5`*: Violates the step-0 anti-shielding requirement (`R_uncert > 0.90` at mid-pupil lags), exponentially damping high-spatial-frequency coherent speckle gradients $\partial \text{PSF} / \partial \phi_{\text{coh}} \propto R_{\text{uncert}}(\boldsymbol{\ell})$.

### Decision 2: Zero-Extra-Pass Veran Parity Regularizers in `psfr sobol-sweep`
- **Choice**:
  - Add `--veran-phase-anchor-weight` (`default=0.0`) and `--veran-fov-smooth-weight` (`default=0.0`) to `_add_psfr_sweep_common_args` in `src/ultimate_project/cli.py` with post-parse finite `>= 0.0` validation in `_validate_psfr_parsed_args` (`parser.error` exit code `2` on `< 0` or `NaN`/`Inf`).
  - In `_prepare_closedloop_context(..., canonical_vref_only=False)` (used by `run_psfr_sobol_sweep`) and `_run_accumulated_step`, activate `veran_parity_active = (cfg.psf_head == "veran_otf" and phase_weight > 0.0 and (veran_phase_anchor_weight > 0.0 or veran_fov_smooth_weight > 0.0))`: pass `return_veran_parity_aux=True` to `forward_model(...)`, evaluate `veran_parity_regularizers` in `float32` with AMP autocast disabled (TF32-free pairwise Parseval mode differences), add weighted `loss_anchor` / `loss_fov_smooth` to `micro_loss`, and append `"veran_phase_anchor"` / `"veran_fov_smooth"` (for active positive weights) to `ctx["term_keys"]` so per-step `traces/trial_XXXX.csv` and `sweep/loss_*` TensorBoard tags record every active term.
  - Wire `VERAN_PHASE_ANCHOR_WEIGHT` (`0.05` when `PSF_HEAD == "veran_otf"`, else `0.0`) and `VERAN_FOV_SMOOTH_WEIGHT` (`0.01` when `PSF_HEAD == "veran_otf"`, else `0.0`) into `slurm/03_sobol_sweep.slurm` and `slurm/05_train.slurm`'s inline Sobol worker.
- **Rationale**: Gives `200`-step `veran_otf` Sobol trials the exact same loss landscape, gradient norms, and `(0, 0)` even-mode sign locking as `10,000`-step `05_train.slurm` at zero extra decoder passes (`~31 MiB` buffer reuse), while `_evaluate_sweep_validation` remains canonical unweighted `V_ref` so trials across ablations remain directly comparable.
- **Alternatives considered**:
  - *Including parity weights in `V_ref` validation ranking*: Would make `hparam/best_val_loss` depend on regularizer weights rather than physical phase + PSF accuracy.

### Decision 3: Rank-0 TensorBoard & Zero-Pass WSD Probe Observability for `VeranFieldPSFDecoder` Coherent Phase
- **Choice**:
  - **`_log_supervised_step_tb` (`psfr_runners.py`)**: Extend the logged training-loss loop to emit `train/loss_veran_phase_anchor` and `train/loss_veran_fov_smooth` whenever present and finite in `update_rec["train_losses"]` (matching `<stem>.history.jsonl`, without logging zero noise on `pixel_softmax` runs). Likewise log `sweep/loss_{k_term}` for all `ctx["term_keys"]` in `run_psfr_sobol_sweep`.
  - **`_capture_supervised_probe` (`psfr_telemetry.py`)**: When `isinstance(base_model.psf_decoder, VeranFieldPSFDecoder)`, call `base_model.psf_decoder(memory, q_chunk, return_parity_aux=True)` on chunks until the first non-empty `parity_aux["on_axis_phase"]` (`[1, T, H_p, W_p]`, `1250 nm` `rad` at `|x|, |y| <= 1e-6 arcsec`) is captured (0 extra forward passes; `select_stratified_field_indices` places `(0, 0)` at slot `0`). Evaluate piston-removed pupil-masked RMS error in `float64` via `evaluate_phase_window(oa_phase[0].float().cpu().numpy(), phase_true_np, pupil)["phase_rms_rad"]` over `pupil > 1e-6`, store `"veran_phase_rms_rad": np.float32(...)` (`4` bytes) in the probe dict / `step_*.npz`, and register `("probe/veran_phase_rms_rad", "veran_phase_rms_rad")` in `_SUPERVISED_PROBE_SCALAR_KEYS`.
  - **`render_supervised_probe_figure` (`psfr_telemetry.py`)**: Keep the 2x3 axes layout and `PSFR Pred Phase` (`OnAxisPhaseDecoder`) map unchanged; when `probe` contains finite `"veran_phase_rms_rad"`, append `f" | R_coh RMS={veran_rms:.3f} rad"` to `fig.suptitle`.
- **Rationale**: Separately tracks `OnAxisPhaseDecoder` (`probe/phase_rms_rad`) and `VeranFieldPSFDecoder`'s internal speckle-generating coherent phase (`probe/veran_phase_rms_rad`, `train/loss_veran_phase_anchor`) in physical `1250 nm` `rad` at `+4 bytes` per snapshot (well within `< 1 MB`/snapshot and `< 25 MB` total), with zero schema impact on `pixel_softmax` runs or `psfr probes` waterfall readers.
- **Alternatives considered**:
  - *Adding a 4th top-row subplot for `Veran R_coh Phase`*: Breaks 2x3 visual parity between `pixel_softmax` and `veran_otf` probe cards and adds `~65 KB`/snapshot of `float16` arrays.

## Risks / Trade-offs

- **[Risk] Queued CfCA jobs resuming existing `pixel_softmax` checkpoints (`supervised_{interleaved,omega}_real.pt`) after `git pull`** -> **Mitigation**: Zero modifications to `ExposureConfig`, `PSFReconstructionTransformer`, `settings`, `schedule`, or `pixel_softmax` probe keys; `run_psfr_train --resume` and downstream `06_eval.slurm` (`_load_run_waterfall_from_prefix`) remain 100% compatible.
- **[Risk] Custom synthetic probe exposures in unit tests omitting an exact `(0, 0)` on-axis field coordinate** -> **Mitigation**: Guard `oa_phase is not None and oa_phase.numel() > 0`; if no query satisfies `|x|, |y| <= 1e-6 arcsec`, omit `veran_phase_rms_rad` cleanly rather than emitting `NaN` or raising inside probe capture.
- **[Risk] Passing `--shape-loss sg_chi2` to `psfr lr-range` from existing wrapper scripts** -> **Mitigation**: Keep `--shape-loss` / `--psf-shape-loss` accepted on the `lr-range` CLI parser (validated for valid choices) while `run_psfr_lr_range` deterministically overrides supervised stepping to canonical `"hellinger"` (`V_ref`).

## Migration Plan

1. Merge the updated `cli.py`, `psfr_sweep.py`, `psfr_runners.py`, `psfr_telemetry.py`, and tests onto `feat/psfr-transformer` and `git pull` on `g00.cfca.nao.ac.jp` (plus `rsync` `slurm/`).
2. Pending `05_train.slurm` jobs mount `${REPO_ROOT}:/src` live at job startup, automatically picking up `train/loss_veran_*`, `probe/veran_phase_rms_rad`, and `R_coh RMS` probe titles for fresh `veran_otf` runs while resuming `pixel_softmax` checkpoints seamlessly.
3. All future `02_lr_range.slurm` and `03_sobol_sweep.slurm` / inline Sobol sweeps for `veran_otf` bracket `[lr_low, lr_high]` via canonical `V_ref` and step Sobol trials with matched Veran parity weights.
