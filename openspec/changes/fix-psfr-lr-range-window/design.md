# Design

## Context

See [proposal.md](proposal.md) for motivation and [spec.md](specs/closedloop-psf-reconstructors/spec.md) for behavioral contracts.

In closed-loop Subaru/ULTIMATE telemetry pretraining (`[B, T, 224, 224]` `700 nm` SHWFS `electrons` on `788` illuminated subapertures of `D = 7.92223 m`, paired with `1`-step delayed `[B, T, 702]` DM commands in `nm` RMS wavefront OPD at `2 ms` cadence), two physical and architectural properties shape the `psfr lr-range` trajectory:

1. **Two-component initial loss baseline and transition**: `asinh`-compressed `7 x 7` SHWFS spot targets carry a non-zero static pupil-dependent spatial mean (`MSE ~ 3.55` at step 0) that resolves rapidly across `2e-4 .. 1e-3` via the unit-gain `FourierPosEmbed` query skip path, whereas zero-mean unit-variance normalized DM targets (`MSE ~ 1.10 -> 1.00`) remain gated behind `LayerScale(1e-4)` across a short `200`-step exponential ramp.
2. **Clipped high-LR plateau instead of vertical blow-up**: Newton-Schulz orthogonalized `Muon` (`adjust_lr_fn="match_rms_adamw"`), per-head `QK-RMSNorm`, `LayerScale(1e-4)`, and independent per-pool `clip_grad=1.0` prevent catastrophic divergence up to `lr_max = 3e-2`, producing a noisy horizontal shelf (`~2.27 .. 2.45`) across `[2e-3, 3e-2]`.

Downstream `slurm/03_sobol_sweep.slurm` invokes `psfr sobol-sweep` without manual `--qr-lr-min`/`--qr-lr-max` flags, reading `lr_low` and `lr_high` directly from `<outdir>/psfr_lr_suggestion.json` via `_resolve_psfr_sobol_lr_bounds`.

## Goals / Non-Goals

**Goals:**
- Estimate `[lr_low, lr_high]` and `anchor_lr` in `float64` directly from raw `train_loss` in `log(lr)` space with zero causal phase lag, invariance to positive affine loss rescaling (`pretrain` vs. `supervised` loss magnitudes), and immunity to wide high-LR clipped plateaus.
- Align default causal trace smoothing (`--lr-beta 0.90`) with the `200`-step closed-loop sweep horizon so `smooth_train_loss` in CSV/TensorBoard logs and `diverge_factor` early stopping reflect local loss dynamics.
- Support manifest-free, zero-GPU `--recompute-only` regeneration of `smooth_train_loss` and `psfr_lr_suggestion.json` from existing `psfr_lr_range.csv` files while preserving all objective-specific CSV columns and metadata.

**Non-Goals:**
- Modifying `slurm/03_sobol_sweep.slurm`, `psfr sobol-sweep` sampling math (`sobol_sample_adamw`), or `.pt` checkpoint formats.
- Altering legacy SPIE 2026 single-frame `ultimate_project.training.schedules.suggest_lr_window` (`800`-step open-loop ViT/U-Net sweeps).

## Decisions

### Decision 1: Zero-phase `float64` log-LR Gaussian smoothing and steepest-descent-to-knee windowing in `_suggest_psfr_lr_window`
- **Choice**:
  1. Extract ordered valid steps $i \in \{0, \dots, M-1\}$ with positive finite $\eta_i = \text{lr}_i$ and finite raw $y_i = \text{train\_loss}_i$ (falling back to `smooth_train_loss` only if `train_loss` is missing/non-finite), working strictly in `float64` (`numpy` / `math`) to avoid `bfloat16`/`float32` catastrophic cancellation on flat plateaus.
  2. Smooth $y_i$ over $x_i = \ln \eta_i$ with a normalized symmetric (zero-phase) Nadaraya-Watson Gaussian kernel of bandwidth $\sigma_x = \max(0.12 \ln 10,\; 1.25\,\Delta x_{\text{med}})$:
     $$\tilde{y}_i = \frac{\sum_{j=0}^{M-1} \exp\!\left(-\frac{(x_i - x_j)^2}{2\sigma_x^2}\right) y_j}{\sum_{j=0}^{M-1} \exp\!\left(-\frac{(x_i - x_j)^2}{2\sigma_x^2}\right)}$$
     Because weights sum to `1.0` and are symmetric in $x_i - x_j$, $\tilde{y}$ has zero causal lag and satisfies exact affine equivariance $\widetilde{a y + b} = a \tilde{y} + b$.
  3. For short traces ($M < 10$, e.g., miniature unit-test smoke runs) or non-decreasing curves ($\tilde{y}_{\text{init}} - \tilde{y}_{\min} \le 10^{-12} \max(1.0, |\tilde{y}_{\text{init}}|)$), cap the upper bound at $\eta_{\text{ceil}}$ (the minimum of $\eta_{i_{\min}}$ and any finite `val_loss` argmin $\eta_{\text{val\_min}}$) and return `[lr_low, lr_high] = [eta_ceil / 4.0, eta_ceil]` (`[lr_min / 4.0, lr_min]` when $M = 0$ on step-0 divergence).
  4. For $M \ge 10$ with positive smoothed drop $\Delta \tilde{y} = \tilde{y}_{\text{init}} - \tilde{y}_{\min}$ (where $\tilde{y}_{\text{init}}$ is the mean of the initial `max(1, M // 10)` points and $i_{\min} = \arg\min_i \tilde{y}_i$):
     - Evaluate centered chord downward slopes $s_i = -(\tilde{y}_{\min(i_{\min}, i+h)} - \tilde{y}_{\max(0, i-h)}) / (x_{\min(i_{\min}, i+h)} - x_{\max(0, i-h)})$ with half-span $h = \max(1, \text{round}(\sigma_x / \Delta x_{\text{med}}))$ across $0 \le i \le i_{\min}$ to locate steepest descent $i_{\text{steep}} = \arg\max_{0 \le i \le i_{\min}} s_i$ ($\eta_{\text{steep}} = \eta_{i_{\text{steep}}}$).
     - Locate the valley knee $i_{\text{knee}}$ as the **earliest** index $i \in [i_{\text{steep}}, i_{\min}]$ satisfying $\tilde{y}_i \le \tilde{y}_{\min} + 0.04\,\Delta \tilde{y}$ (`96%` of total smoothed drop, $\eta_{\text{knee}} = \eta_{i_{\text{knee}}}$).
     - Set `lr_low = max(eta_0, eta_steep / sqrt(2.0))`, hard ceiling $\eta_{\text{ceil}} = \min(\eta_{\min}, \eta_{\text{val\_min}})$ (when finite `val_loss` exists, else $\eta_{\min}$), and `lr_high = min(eta_ceil, max(eta_knee, min(eta_min, lr_low * 4.0)))` (falling back to `lr_high = eta_ceil, lr_low = max(eta_0 / 4.0, eta_ceil / 4.0)` if an early `val_loss` minimum sits below `lr_low`).
     - Set `anchor_lr = sqrt(lr_low * lr_high)` and 4 log-spaced `test_lrs` spanning `[lr_low, lr_high]`.
- **Alternatives considered**:
  - *Causal EMA `argmin` divided by a constant (`eta_min / 10`)*: Still brittle on wide flat shelves (`[2e-3, 3e-2]`), where a single low-noise batch at `2e-2` vs. `3e-3` shifts `argmin` by ~7x. Anchoring `lr_low` to `lr_steep` and `lr_high` to the earliest `96%`-drop knee locks both endpoints to the active descent transition regardless of shelf width.
  - *Enabling dense held-out validation (`--val-every 10`) by default*: Adds ~40–60% GPU runtime on `120` 100-frame validation windows while still yielding a cumulative trajectory whose raw `argmin * 2` overshoots flat shelves. Keeping `--val-every 0` by default (while capping `lr_high <= eta_val_min` whenever `--val-every > 0` is used) preserves the ~25 min `02_lr_range.slurm` runtime.

### Decision 2: Default `--lr-beta 0.90` for closed-loop `psfr lr-range`
- **Choice**: Change `--lr-beta` default on `psfr lr-range` (and `run_psfr_lr_range` fallback) from `0.98` to `0.90`, computing the bias-corrected causal EMA in `float64` (`avg = beta * avg + (1 - beta) * raw; smooth = avg / (1 - beta**(step + 1))`).
- **Rationale**: At `lr_test_steps = 200` over `4.48` decades, `beta = 0.90` yields $\tau = 10$ steps (`5%` of the sweep, `0.22` decades), matching the `50 / 800 = 6.25%` (`0.28`-decade) smoothing ratio of `beta = 0.98` in single-frame `800`-step sweeps.

### Decision 3: Manifest-free CPU `--recompute-only` mode on `psfr lr-range`
- **Choice**: Make positional `manifest` optional (`nargs="?"`, required unless `--recompute-only` is set) and add `--recompute-only` to `psfr lr-range`. In `--recompute-only` mode:
  - Skip dataset/model/distributed GPU initialization entirely; read `<outdir>/<lr_log_csv>` on CPU preserving exact CSV header order and all per-term/gradient-norm columns.
  - Infer/preserve `objective` and `diverged`: if `--objective` was not explicitly passed on the CLI, preserve `objective` from an existing `<outdir>/<lr_suggestion_json>` when present or infer `"pretrain"` when `"spots_loss"` / `"dm_loss"` columns exist (else `"supervised"`), and preserve `diverged` from existing JSON (defaulting to `False` when rows exist, `True` when empty).
  - Recompute `smooth_train_loss` in `float64` with `--lr-beta`, evaluate `_suggest_psfr_lr_window`, and atomically rewrite `<outdir>/<lr_log_csv>` and `<outdir>/<lr_suggestion_json>` (writing summary scalars to `--tb-logdir` only if `--tb-logdir` is explicitly supplied).
- **Alternatives considered**:
  - *Separate standalone Python helper script*: Violates the single-CLI `ultimate-project psfr` package design and diverges from `psfr sobol-sweep --aggregate-only`.

## Risks / Trade-offs

- **[Risk] `--objective` default (`supervised`) overwriting `"objective": "pretrain"` during `--recompute-only` when omitted on CLI** → Mitigation: Track whether `--objective` was explicitly supplied (or default parser `objective` to `None` / sentinel resolved to `"supervised"` for fresh runs) so `--recompute-only` preserves existing `psfr_lr_suggestion.json["objective"]` or infers `"pretrain"` from `spots_loss`/`dm_loss` CSV headers.
- **[Risk] Extremely noisy mini-batches creating a local dip before the main descent** → Mitigation: Bandwidth $\sigma_x \ge 0.12 \ln 10$ (~5.4 steps at `N = 200`) plus symmetric chord derivative span $2h$ (~11 steps, ~0.24 decades) filters single-step spikes before slope and knee detection.
- **[Risk] Legacy CSVs or mid-step diverged CSVs with `0` completed rows** → Mitigation: Preserve the `not valid` immediate-divergence fallback `[lr_min / 4, lr_min]` (`diverged: True, diverged_immediately: True`) when the CSV has zero finite rows, and raise a clear `ValueError` if `<outdir>/<lr_log_csv>` does not exist under `--recompute-only`.

## Migration Plan

1. Deploy the updated `psfr_sweep.py` and `cli.py` to `g00` (`git pull`).
2. For the already-completed `02_lr_range.slurm` output on `g00`, refresh `psfr_lr_range.csv` and `psfr_lr_suggestion.json` in `< 1 s` on the login node without a GPU allocation:
   ```bash
   apptainer exec --bind /cfca-work --bind "$PWD:/src" --env PYTHONPATH=/src/src "$SIF" \
     python -m ultimate_project psfr lr-range --recompute-only \
     --outdir "/cfca-work/${CFCA_USER:-$USER}/specula-psfr/runs/sweeps/pretrain_interleaved"
   ```
3. Submit `sbatch slurm/03_sobol_sweep.slurm` unchanged; all future `02_lr_range.slurm` jobs emit the calibrated window directly.
