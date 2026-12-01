# OpenSpec Prompt: Audit and Restructure SPIE 2026 SHWFS Wavefront Reconstruction Codebase

> **How to use this prompt:** Pass the prompt block below into `openspec propose` (or `/opsx:propose`) with suggested change name `restructure-spie2026-codebase`.

---

## Prompt

Propose an OpenSpec change named `restructure-spie2026-codebase` to audit, clean up, fix post-training regressions in, and restructure the `ultimate_project` codebase so that it cleanly, reproducibly, and portably implements the SPIE 2026 proceeding study:

> *"Performance of attention-based deep-learning models in Shack-Hartmann wavefront sensor measurements"* (Marambio-Jimenez et al., SPIE 2026)

### 1. Strict Scope Boundaries (Do Not Touch)

- **In scope:** Tracked repository files (`ultimate_project/`, `pupil.npy`), `.gitignore`, new `pyproject.toml`, `src/ultimate_project/`, `tests/`, and `README.md` documentation for the SPIE 2026 workflow.
- **Strictly out of scope (leave completely untouched on disk):**
  - Untracked closed-loop SPECULA / PSF-reconstruction files (`dev.py`, `__marimo__/`, `scripts/`, `docs/`, `output/`). Do **not** delete, move, or edit `dev.py` or `scripts/*` in this change; `dev.py` will be updated in a separate subsequent OpenSpec change to import from `src/ultimate_project/`.
  - Local untracked datasets, weights, and scratch notebooks (`32x32_shwfs/`, `test.ipynb`).
  - External `OOPAO` WebDataset shard generation code (keep dataset generation external; document the exact input shard and stats file contract instead).

---

### 2. Reference Study Specifications (SPIE 2026 Ground Truth)

Ground all specifications, defaults, physical units, and evaluation semantics in the proceeding paper and verified shard schema:

- **Optical & Atmospheric System (Table 1, §§2–3.3):**
  - **Pupil:** Subaru Telescope (`AO188+IRCS` geometry via `poppy`: diameter $D = 7.92223\text{ m}$, secondary diameter $2.59767\text{ m}$, spider width $0.224\text{ m}$, spider angle $51.75^\circ$, spider offset $1.278\text{ m}$), sampled as amplitude/mask on a $320 \times 320$ phase grid ($\Delta x = 7.92223 / 320\text{ m/pix}$).
  - **SHWFS configurations:** $N_{\text{subap}} \in \{8, 16, 20, 32\}$ subapertures across the pupil, $8 \times 8\text{ pix}$ per subaperture (input detector frame shapes $[B, 1, 64, 64]$, $[B, 1, 128, 128]$, $[B, 1, 160, 160]$, $[B, 1, 256, 256]$), pixel scale $0.548''/\text{pix}$, effective wavelength $\lambda_{\text{WFS}} = 658\text{ nm} = 0.658\ \mu\text{m}$.
  - **Turbulence prior (for KL modes & MAP):** von Kármán turbulence with Fried parameter $r_0(500\text{ nm}) = 0.118\text{ m}$ and outer scale $L_0 = 20\text{ m}$.
- **WebDataset Shard & Standardization Contract (§2 + verified shard layout):**
  - Shards exist in two OOPAO export variants that must **both** be supported cleanly:
    1. **2-field shards:** `(frame.npy, phase.npy)` (used in standard training/validation/RMSE testing).
    2. **3-field shards:** `(frame.npy, signal_frame.npy, phase.npy)` (used in `noisetest` / `klvariance`, and may also be passed to standard training/testing).
  - `frame.npy` (and `signal_frame.npy` when present): `uint16` raw detector counts of shape `[8*nSubaps, 8*nSubaps]`, cast to `float32` `[1, H, W]`. Deep-learning loaders standardize frames using training-split `(mean, std)` loaded dynamically from `wds_stats.txt` (`Mean: <float>, Std: <float>`); MAP linear loaders consume unstandardized detector counts.
  - `phase.npy`: `float32` array of shape `[1, 320, 320]` stored in **radians at $\lambda_{\text{WFS}} = 0.658\ \mu\text{m}$** (zero outside the pupil) and converted on load to **OPD in microns** via $\text{OPD}_{\mu\text{m}} = \phi_{\text{rad}} \cdot \frac{\lambda_{\text{WFS}}}{2\pi}$.
- **Benchmarked Reconstructors (§3):**
  1. **Vision Transformer (`vit` — `denseViT5`):**
     - Encoder (`ViT5encoder`): $8 \times 8$ non-overlapping subaperture patch projection (`Conv2d(1, D, kernel_size=8, stride=8)`), dyadic Nyquist-bounded 2D cell-center Fourier positional embeddings on $[-1, 1]^2$ with learnable linear projection + gain (`FourierPosEmbed`), $4$ learnable register tokens, $N_{\text{enc}} = 12$ `ViT5Block`s with $D = 144$, $6$ heads, RMSNorm, QK-norm (RMSNorm per head), 2D axial RoPE (mathematically $\theta_{n,d} = p_n \cdot \text{base}^{-2d/\text{half}}$ with effective base $10^4$ for spatial tokens and $10^3$ for registers on a $2 \times 2$ virtual grid; document that `RotaryEmbedding(base=1e-4)` with positive exponent $+2d/\text{half}$ implements this exact formula), LayerScale (`1e-4`), and GELU MLP (`mlp_ratio=4.0`).
     - Decoder (`ViT5decoder`): Per-pixel pupil throughput projection + $320 \times 320$ 2D Fourier positional embeddings (`PupilQueryEmbed`), $N_{\text{dec}} = 3$ cross-attention `ViT5Block`s querying encoder patch tokens (registers discarded), final RMSNorm + `Linear(D, 1)` reshaped to $[B, 1, 320, 320]$ OPD in microns, with pixels outside the pupil (`pupil <= 0`) masked to `0.0`.
  2. **Deep Residual U-Net (`unet` — `DensePhaseUNet`):**
     - Symmetric residual contracting/expanding path with `base_ch = 18`, GroupNorm, GELU, `MaxPool2d(2)`, bilinear upsampling + $1 \times 1$ conv skip fusion, subpixel `PixelShuffle` phase head ($r = 5$ for $8\times 8$, $r = 5$ + stride-2 conv for $16\times 16$, $r = 2$ for $20\times 20$, $r = 5$ + stride-4 conv for $32\times 32$) producing $[B, 1, 320, 320]$ OPD in microns masked to `0.0` outside `pupil > 0.1`.
  3. **MAP Linear Reconstructors (`map_twcog` and `map_crlb` — `SHWFSModalMAPLiveReconstructor` + `SHWFSWeightedCentroid`):**
     - Centroiding (`SHWFSWeightedCentroid`): Border-pixel background subtraction, noise + peak thresholding $T_k = 3\sigma_{\text{RON}} + 0.05 \max(I_{\text{sub}})$ ($\sigma_{\text{RON}} = 1.6\text{ e}^-/\text{pix}$), static unit-flux 20,000-frame average reference template $w_k = I_{\text{ref},k}$, slope response $\gamma_s = 1$.
     - Calibration & MAP solve: $M = 1,000$ piston-free KL modes (taken from the 2,500 Nyström-extended, QR-orthonormalized modes on the $320 \times 320$ pupil with prior variances $\mathbf{C}_a$ converted from $\text{rad}^2$ to $\mu\text{m}^2$), interaction matrix $\mathbf{D}$ calibrated over $K = 20,000$ training samples via chunked Weighted Least Squares, and batched MAP solve $(\mathbf{D}^T \mathbf{C}_\eta^{-1} \mathbf{D} + \mathbf{C}_a^{-1})\mathbf{a} = \mathbf{D}^T \mathbf{C}_\eta^{-1}\mathbf{s}$ using dynamic per-frame diagonal centroid noise variances under either analytical TWCoG (`map_twcog`, Eq. 8) or Cramér–Rao Lower Bound (`map_crlb`, Eq. 10).

---

### 3. Unused / Dead Paths to Delete

Audit and permanently remove all dead, prototype, and out-of-study code from `ultimate_project`:

1. **Delete `models/shvit.py` completely** (`SHViT`, `D4RTLikeEncoder`, `D4RTLikeDecoder`, `PhaseQueryBuilder`, `LocalSensorContext`, `PreEncoderSubapContext`, `AbsolutePosEmbed`, and its ~700 lines of commented-out scratch code), along with every `SHViT` / `return_sparse=True` fallback branch in training, validation, LR search, CLI, and visualization.
2. **Delete `flops.py` completely** (`UNetProfilerFlopConfig`, `DensePhaseUNetProfilerFlopCounter`, `DensePhaseUNetTensorBoardLogger`, `DenseViT5FlopConfig`, `DenseViT5FlopCounter`, `DenseViT5TensorBoardLogger`, `flops_to_pfd`, `pfd_to_flops`) and remove PetaFLOP-day logging from training. Keep `load_checkpoint` tolerant of legacy keys (such as `cumulativeflops`) when loading older `.pt` files.
3. **Delete unused helpers, duplicates, and broken branches:**
   - `evaluate_dense_rmse_subset` and its commented-out call block in `train.py`.
   - `build_param_matched_unet` in `models/unet.py`.
   - `PhaseMicronsToRad` in `transforms.py`.
   - `distance_matrix` and duplicate `reconstruct_phase` (identical to `reconstruct_phase_opd`) in `models/linear.py`.
   - Duplicate `register_buffer("I_ref", ...)` registration in `SHWFSWeightedCentroid.__init__`.
   - Duplicate `PETAFLOP_DAYS` constant in `distributed.py` and duplicate `set_lr` / `set_optimizer_lr` functions in `optimizers.py`.
   - Broken `--constant-lr` resume branch in `train.py` (which referenced undefined `optimizer` and mismatched keyword arguments).
4. **Fix `.gitignore`:** Remove the broken `**/.*` rule (which causes Git to ignore `.gitignore` itself and `.gitkeep` files) and replace it with explicit rules ignoring `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `build/`, `dist/`, `*.egg-info/`, `.DS_Store`, `.vscode/`, `*.ipynb`, `32x32_shwfs/`, `checkpoints/`, and `test_results/`.

---

### 4. Regressions & Paper-vs-Code Discrepancies to Fix

1. **Dynamic `wds_stats.txt` Standardization (Fix Import-Time Binding Bug):**
   - Previously, `loaders.py` imported `INPUT_MEAN, INPUT_STD` by value at module import time (`30.3933, 57.2404`), so calling `define_stats(args)` inside `main()` never updated `Normalize` for $8\times 8$, $16\times 16$, or $20\times 20$ datasets. Replace global mutable constants with an explicit stats loader object/dataclass passed when constructing data transforms.
2. **Shard Tuple Arity & Optional `signal_frame.npy` Handling:**
   - Previously, `build_loader`, `build_train_loader`, and `build_val_loader` mapped `decode_sample` (which required `signal_frame.npy` and returned 3-tuples), breaking 2-tuple `(frame, phase)` unpacking in `train`, `test`, `evaluate_small`, and `lr_search`, and raising `KeyError: 'signal_frame.npy'` on 2-field shards.
   - Make standard `(frame, phase)` decoders ignore `signal_frame.npy` if present so both 2-field and 3-field shards work everywhere, and make triplet `(frame, signal_frame, phase)` decoders (used by `noisetest` and `klvariance` when needed, or `klvariance` using `(frame, phase)` directly since `klvariance` never uses `signal_frame`!) raise a clear error only when `noisetest` is run on shards lacking `signal_frame.npy`.
3. **Training Loss vs. Evaluation Metrics & Checkpoint Compatibility:**
   - **Training & validation loss (Paper §3):** Compute MSE strictly over valid pupil pixels (`pupil > 0`) without piston removal, rather than unmasked `F.mse_loss` over all $320 \times 320$ pixels.
   - **`denseViT5` outside-pupil masking & defaults:** Set default `decoder_depth = 3` (matching Paper §3.2) and zero predicted phase pixels outside the pupil (`pupil <= 0`) in `denseViT5.forward`, matching `DensePhaseUNet`.
   - **Checkpoint compatibility (Hard Requirement):** Preserve exact `nn.Module` attribute hierarchies and `state_dict` parameter/buffer key names for `denseViT5` (`ViT5encoder`, `ViT5decoder`, `PupilQueryEmbed`, etc.) and `DensePhaseUNet` so existing trained paper checkpoints (e.g., `32x32_shwfs/vit/epoch-0011.pt` and `32x32_shwfs/unet/epoch-0011.pt`) load with `strict=True`.
   - **Vectorized evaluation metrics:** Remove `assert pred.shape[0] == 1` in `calculate_mse` and vectorize piston-removed pupil variance $\sigma^2 = \langle (\Delta \phi)^2 \rangle_{\text{pupil}} - \langle \Delta \phi \rangle_{\text{pupil}}^2$ and Maréchal Strehl ratio $\text{SR} = \exp(-\sigma^2 (2\pi / \lambda_{\text{WFS}})^2)$ across arbitrary batch sizes $B \ge 1$ in FP32.
4. **MAP Modes & `noisetest` ($\sigma^2_{\text{reco}}, \sigma^2_{\text{meas}}$) Fixes (Paper §4, Fig. 4):**
   - Expose `vit`, `unet`, `map_twcog`, and `map_crlb` as clean first-class model choices (eliminating the ad-hoc `((R, CRLB), pupil, kl_modes)` 3-tuple return from `model_ctor` that broke `--linear` in `test` and `noisetest`).
   - In `noisetest`, compute $\sigma^2_{\text{meas}}$ over **valid pupil pixels** using the same piston-removed pupil variance helper `calculate_mse(pred, signal_pred, pupil)` rather than unmasked `320x320` mean-square.
   - For `map_twcog` and `map_crlb` in `noisetest`, evaluate the selected noisy MAP reconstructor on `frame` and pair it with a `signal=True` CRLB-calibrated noise-free MAP reconstructor on `signal_frame` for `signal_pred`.
5. **Dynamic Evaluation Lengths & Optional Calibration Caching:**
   - Remove all hardcoded sample/step counts (`500 * 700`, `500 * 200`, `500 * 180`, and saving only when `(step + 1) % 500 == 0`, which silently dropped trailing batches). Accumulate and save complete per-sample evaluation arrays cleanly for any shard count and batch size.
   - Unify $320 \times 320$ Subaru pupil loading/generation (`pupil.npy` vs `poppy`) in one module so all models and KL-mode builders share the exact same pupil definition.
   - Add optional disk caching (save/load `.pt` or `.npz`) for the 2,500 Nyström-extended KL modes + eigenvalues and for calibrated MAP WFS templates + interaction matrices $\mathbf{D}$ so repeated `eval` runs do not have to recompute eigendecompositions and 20,000-sample WLS solves from scratch.
6. **Learning-Rate Schedule & Device Portability (`cuda` / `mps` / `cpu`):**
   - Fix `total_updates` calculation in training: previously `updates_per_epoch = ceil(steps_per_epoch / grad_accum)` and `total_updates = ceil(updates_per_epoch * epochs / grad_accum)` divided by `grad_accum` **twice**. It must be `updates_per_epoch * epochs`.
   - Set linear cooldown end learning rate to `1e-12` (matching Paper §3: 2,500 warmup steps $\to$ cosine annealing to $10^{-6}$ $\to$ 5,000 linear cooldown steps to $10^{-12}$).
   - Remove all hardcoded `"cuda"` device strings and unconditional `torch.cuda.mem_get_info()` / `torch.cuda.max_memory_allocated()` / `torch.cuda.empty_cache()` calls so training, LR sweeps, KL-mode Nyström synthesis, MAP calibration, evaluation, and attention visualization run cleanly on `cuda`, `mps`, and `cpu`.

---

### 5. Target Package Layout & CLI Design

Adopt a standard `src/` layout keeping the import package name `ultimate_project`, backed by `pyproject.toml` and `tests/`:

```text
pyproject.toml
README.md
.gitignore
src/
  ultimate_project/
    __init__.py
    __main__.py
    cli.py                  # Structured subcommands: train, eval, lr-range, sobol-sweep
    optics/
      __init__.py
      pupil.py              # Subaru AO188+IRCS poppy generator + .npy loader/saver
      kl_modes.py           # von Karman covariance, piston-free Nystrom + QR KL basis, disk cache
    data/
      __init__.py
      stats.py              # Explicit wds_stats.txt parser & Normalization builder
      transforms.py         # PhaseRadToMicrons & sample/triplet transforms
      decoding.py           # 2-field and 3-field WebDataset sample decoders
      loaders.py            # Train, val, test, and unnormalized MAP WebLoaders
    models/
      __init__.py           # Model registry/factory for vit, unet, map_twcog, map_crlb
      densevit.py           # ViT5encoder, ViT5decoder, denseViT5, ViT5Block, FourierPosEmbed, AttentionExtractor
      unet.py               # DensePhaseUNet
      linear.py             # SHWFSWeightedCentroid, SHWFSModalMAPLiveReconstructor (+ calibration cache)
    training/
      __init__.py
      trainer.py            # Single-GPU / DDP training loop with pupil-masked MSE
      optimizers.py         # Hybrid Muon (match_rms_adamw) + AdamW for ViT; AdamW for U-Net
      schedules.py          # Warmup + cosine + 1e-12 linear cooldown + LR range helpers
      lr_search.py          # Exponential LR range test & scrambled Sobol quasi-random sweep
      checkpoints.py        # Checkpoint save/load/auto-resume (backward-compatible with existing .pt files)
      distributed.py        # DDP + cuda/mps/cpu device setup & seeding
      precision.py          # Device-aware autocast & GradScaler helpers
    evaluation/
      __init__.py
      metrics.py            # Pupil-masked MSE, vectorized piston-removed MSE, Marechal Strehl
      runners.py            # Dynamic-length rmse, noisetest, and 2500-mode klvariance evaluators
    visualization/
      __init__.py
      training_plots.py     # Validation prediction/residual figures & TensorBoard histograms
      attention.py          # plot_q2s_attention & compute_attention_rollout (Paper §5)
tests/
  ...                       # Fast CPU pytest unit & smoke suite
```

- Preserve key class names (`ViT5encoder`, `ViT5Block`, `FourierPosEmbed`, `denseViT5`, `AttentionExtractor`, `DensePhaseUNet`, `SHWFSWeightedCentroid`, `SHWFSModalMAPLiveReconstructor`) in `ultimate_project.models.*` so downstream consumers (including future updates to `dev.py`) have stable, documented imports.
- Replace the 50+ flat CLI flags with clean `argparse` subcommands:
  - `ultimate-project train --model {vit,unet} ...`
  - `ultimate-project eval --eval-mode {rmse,noisetest,klvariance} --model {vit,unet,map_twcog,map_crlb} ...`
  - `ultimate-project lr-range --model {vit,unet} ...`
  - `ultimate-project sobol-sweep --model {vit,unet} ...`
  (Also runnable via `python -m ultimate_project <subcommand> ...`.)

---

### 6. Required `pytest` Verification Suite

Include tasks to build and run a fast CPU-compatible `pytest` suite in `tests/` verifying:

1. **Model shapes, outside-pupil masking, and `state_dict` compatibility:**
   - Instantiate `denseViT5` and `DensePhaseUNet` for $N_{\text{subap}} \in \{8, 16, 20, 32\}$ (using miniature depths where appropriate and full paper config `D=144, depth=12, decoder_depth=3, base_ch=18` for key verification), assert output shape $[B, 1, 320, 320]$ and exact zeros outside the pupil, and assert exact `state_dict` key compatibility (also loading `32x32_shwfs/{vit,unet}/epoch-0011.pt` if present on disk, skipped gracefully if absent).
2. **Hand-computable loss & metric checks:**
   - Verify pupil-masked training MSE ignores outside-pupil errors and penalizes piston offsets, whereas `calculate_mse` (piston-removed pupil variance) is invariant to arbitrary per-sample piston offsets across `batch_size > 1` and matches hand-computed values and Maréchal Strehl ratios.
3. **Shard decoding & dynamic stats loading:**
   - Create temporary synthetic 2-field and 3-field `.tar` WebDataset shards + `wds_stats.txt` files with distinct `(mean, std)` pairs; verify dynamic normalization (no import-time global caching), radian-to-micron conversion ($\lambda = 0.658\ \mu\text{m}$), and clean error reporting if `noisetest` is invoked on 2-field shards.
4. **Optics, MAP reconstructor, schedule math, and CLI smoke tests:**
   - Verify KL basis discrete orthonormality ($Q^T Q = I$) and zero pupil mean on a miniature grid, plus round-trip disk caching.
   - Verify `SHWFSWeightedCentroid` and `SHWFSModalMAPLiveReconstructor` (`map_twcog` and `map_crlb`) forward shapes and calibration caching on miniature synthetic data.
   - Verify LR schedule boundaries (warmup $\to$ cosine to $10^{-6}$ $\to$ cooldown to $10^{-12}$) and confirm `grad_accum > 1` computes `total_updates = ceil(steps_per_epoch / grad_accum) * epochs` without double-dividing.
   - Exercise end-to-end miniature CPU smoke runs for CLI subcommands (`train`, `eval` across `rmse`/`noisetest`/`klvariance`, `lr-range`, `sobol-sweep`) and `AttentionExtractor` + rollout/Q2S utilities, confirming untracked files (`dev.py`, `scripts/`, `docs/`) remain untouched.
