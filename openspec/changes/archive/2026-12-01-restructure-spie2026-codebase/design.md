# Design

## Context

See `proposal.md` for motivation and scope boundaries. Today, all tracked Python modules live flat under root `ultimate_project/` (despite `# src/ultimate_project/...` file headers) without a `pyproject.toml` or `tests/` directory, and `.gitignore` contains `**/.*`, causing Git to ignore `.gitignore` itself. Almost all orchestration—KL-mode Nyström synthesis, model instantiation, distributed setup, training, validation, LR sweeps dispatch, and `test`/`noisetest`/`klvariance` evaluation—resides in a single 1,065-line `ultimate_project/train.py` coupled to a 50-flag flat `cli.py` and global mutable `constants.INPUT_MEAN`/`INPUT_STD`.

Two preservation constraints govern the restructure:
1. **Saved checkpoint compatibility**: Existing trained SPIE 2026 `.pt` checkpoints (e.g., `32x32_shwfs/{vit,unet}/epoch-0011.pt`) store `model` state dicts containing specific submodule paths and persistent buffers (notably `decoder.query_embed.{pupil_map,query_coords,valid_base}` and `memory_coords_base` on `denseViT5`).
2. **Workspace isolation**: Untracked files in the working tree (`dev.py`, `__marimo__/`, `scripts/`, `docs/`, `output/`, `32x32_shwfs/`, `test.ipynb`) belong to local data or a separate upcoming SPECULA `PSFReconstructionTransformer` change and must not be modified or deleted.

## Goals / Non-Goals

**Goals:**
- Establish an installable `src/ultimate_project` package with domain-aligned subpackages, scoped CLI subcommands, and zero module-import side effects.
- Guarantee zero-diff `state_dict` compatibility (`strict=True`) with existing SPIE 2026 `vit` and `unet` checkpoints while enforcing outside-pupil zero masking and pupil-only training MSE.
- Make every optical, calibration, training, sweep, and evaluation path run identically across `cpu`, `mps`, and `cuda` for arbitrary dataset lengths and batch sizes.
- Eliminate repeated 2,500-mode eigendecompositions and 20,000-sample WLS calibrations during evaluation via optional deterministic disk caching.

**Non-Goals:**
- Modifying or refactoring untracked `dev.py` or `scripts/*` (deferred to a separate OpenSpec change).
- Implementing `OOPAO` atmospheric/SHWFS simulation or shard generation inside this repository.
- Changing neural-network layer widths, attention math, or buffer layouts in ways that alter parameter counts or saved `state_dict` keys.

## Decisions

### 1. Subpackage Layout & Stable Model Exports (`src/ultimate_project/`)
- **Decision**: Move `ultimate_project/` to `src/ultimate_project/` with `pyproject.toml` (`setuptools` `src` discovery, console script `ultimate-project = "ultimate_project.cli:main"`, and `python -m ultimate_project`) and partition the codebase into six subpackages:
  - `optics/` (`pupil.py`, `kl_modes.py`)
  - `data/` (`stats.py`, `transforms.py`, `decoding.py`, `loaders.py`)
  - `models/` (`densevit.py`, `unet.py`, `linear.py`, `__init__.py` registry)
  - `training/` (`trainer.py`, `optimizers.py`, `schedules.py`, `lr_search.py`, `checkpoints.py`, `distributed.py`, `precision.py`)
  - `evaluation/` (`metrics.py`, `runners.py`)
  - `visualization/` (`training_plots.py`, `attention.py`)
  Re-export `ViT5encoder`, `ViT5decoder`, `denseViT5`, `ViT5Block`, `FourierPosEmbed`, `AttentionExtractor`, `DensePhaseUNet`, `SHWFSWeightedCentroid`, and `SHWFSModalMAPLiveReconstructor` from `ultimate_project.models`.
- **Rationale**: Separates optical physics/priors, WebDataset I/O, neural/linear architectures, optimization, and post-training benchmarks into independently testable units while keeping `ultimate_project.models.densevit` intact for downstream consumers.
- **Alternatives considered**: Keeping flat modules under `ultimate_project/` at repo root (rejected: perpetuates CWD-dependent imports and fails standard editable packaging hygiene).

### 2. Zero-Diff `state_dict` Preservation for `denseViT5` Outside-Pupil Masking
- **Decision**: Keep all module attribute names and persistent buffer registrations in `densevit.py` and `unet.py` unchanged (`ViT5decoder.query_embed.pupil_map` is already registered with `persistent=True` as `[1, 1, H, W]`). In `ViT5decoder.forward`, apply `torch.where(self.query_embed.pupil_map > 0.0, phase, torch.zeros_like(phase))` to zero outside-pupil pixels, and change `denseViT5.__init__`'s default `decoder_depth` from `4` to `3`. Document inline in `RotaryEmbedding` that `inv_freq = (1e-4) ** (2d / half)` is algebraically identical to `(10^4) ** (-2d / half)` from Paper Eq. (4).
- **Rationale**: Reusing the existing `query_embed.pupil_map` buffer enforces physical zero support outside the pupil with zero added buffers or renamed keys, ensuring `load_state_dict(..., strict=True)` succeeds on every existing SPIE 2026 `.pt` checkpoint.
- **Alternatives considered**: Registering a new `pupil_mask` buffer on `denseViT5` (rejected: adds a persistent buffer key that breaks `strict=True` loading of saved checkpoints).

### 3. Explicit `DatasetStats` Injection & Dual-Schema WebDataset Decoding
- **Decision**: Replace `constants.py` mutable globals with an immutable `DatasetStats(mean: float, std: float, wavelength_um: float = 0.658)` parsed on demand from `wds_stats.txt` (`Mean: <float>, Std: <float>`) and passed explicitly into loader builders. Implement two sample decoders in `data/decoding.py`:
  - `decode_pair(sample, transform)`: extracts `frame.npy` (`uint16` $\to$ `float32` `[1, H, W]`) and `phase.npy` (`float32` `[1, 320, 320]`), ignoring `signal_frame.npy` if present. Used by `train`, `val`, `rmse`, `klvariance`, `lr-range`, and `sobol-sweep`.
  - `decode_triplet(sample, transform)`: extracts `(frame, signal_frame, phase)` and raises a clear `KeyError`/`ValueError` if `signal_frame.npy` is absent. Used exclusively by `noisetest`.
- **Rationale**: Fixes both post-paper regressions at their root—eliminating import-time binding of `32x32` mean/std across other subaperture grids and allowing both 2-field and 3-field OOPAO shards to work seamlessly across modes (`klvariance` never consumed `signal_frame`).
- **Alternatives considered**: Returning dicts from all loaders (rejected: 2-tuple `(frame, phase)` and 3-tuple `(frame, signal_frame, phase)` match standard PyTorch conventions with minimal boilerplate once separated cleanly by evaluation mode).

### 4. Unified 4-Model Interface, `noisetest` Pairing, & Calibration Caching
- **Decision**: Standardize all four model choices (`vit`, `unet`, `map_twcog`, `map_crlb`) so forward/predict calls in evaluation return `[B, 1, 320, 320]` OPD maps in micrometers (with `SHWFSModalMAPLiveReconstructor` reshaping `[B, H, W]` $\to$ `[B, 1, H, W]` or exposing `(coeffs, phase_opd)` with `[B, 1, 320, 320]` phase).
  - For `noisetest`, `evaluation/runners.py` computes $\sigma^2 = \text{piston\_removed\_mse}(\hat{\phi}_{\text{full}}, \phi_{\text{gt}}, P)$, $\sigma^2_{\text{reco}} = \text{piston\_removed\_mse}(\hat{\phi}_{\text{sig}}, \phi_{\text{gt}}, P)$, and $\sigma^2_{\text{meas}} = \text{piston\_removed\_mse}(\hat{\phi}_{\text{full}}, \hat{\phi}_{\text{sig}}, P)$—all masked to `P = (pupil > 0)` in `float32`. When `--model` is `map_twcog` or `map_crlb`, noisy predictions use the requested MAP reconstructor (`signal=False`) while noise-free reference predictions use a `signal=True, CRLB=True` MAP reconstructor calibrated on `signal_frame`.
  - Provide optional `--kl-cache` and `--map-cache` `.pt` file paths storing `{kl_modes, eigenvalues_um2, metadata}` and `{I_ref, subap_mask, D, variances, metadata}`, validating metadata dimensions on load before skipping recomputation.
- **Rationale**: Restores the exact SPIE 2026 Figure 4 MAP noise-decomposition protocol while fixing the unmasked `320x320` $\sigma^2_{\text{meas}}$ bug and broken tuple unpacking in `train.py`.
- **Alternatives considered**: Recomputing 2,500 KL modes and 20,000-sample WLS matrices unconditionally on every evaluation run (rejected: wastes minutes of GPU/CPU compute per CLI invocation).

### 5. Cross-Accelerator Portability (`cuda`, `mps`, `cpu`) & Numerical Precision
- **Decision**:
  - Centralize device resolution (`auto` $\to$ `cuda` if available, else `mps`, else `cpu`, or explicit `--device`) and guard CUDA-only telemetry (`torch.cuda.mem_get_info`, `max_memory_allocated`) behind `device.type == "cuda"`.
  - Perform the low-resolution (`64 x 64`) von Kármán covariance construction (`scipy.special.kv`) and piston-projected symmetric eigendecomposition (`torch.linalg.eigh`) in `float64` on CPU, then move eigenvectors/cross-covariances to the target `device` in `float32` for Nyström extension and QR orthonormalization (`cpu` fallback if an op is unsupported on `mps`).
  - Compute both pupil-masked training MSE and vectorized per-sample piston-removed evaluation MSE in `float32` outside `bfloat16`/`float16` autocast reductions.
  - Unify Subaru `AO188+IRCS` pupil resolution in `optics/pupil.py`: load from `--pupil-path` when supplied (e.g., `pupil.npy`), or generate deterministically via `poppy` on the `320 x 320` grid ($D = 7.92223\text{ m}$).
- **Rationale**: Apple `mps` lacks `float64` tensor support; keeping the tiny `64 x 64` eigensolve in CPU `float64` preserves numerical stability against piston nullspace conditioning while allowing `mps` and `cpu` execution everywhere else.
- **Alternatives considered**: Running `64 x 64` covariance eigendecomposition in `float32` on accelerator devices (rejected: risks loss of precision in higher-order KL eigenvalues).

### 6. Subcommand CLI & Dynamic-Length Evaluation Collection
- **Decision**: Replace flat `cli.py` flags with `argparse` subparsers (`train`, `eval`, `lr-range`, `sobol-sweep`) sharing composable argument groups (dataset/stats, model/pupil, device/precision, optimization). In `evaluation/runners.py`, collect per-sample metrics into dynamic lists/tensors across the full loader (using `partial=True` on non-resampled evaluation `WebDataset.batched(...)` so the final partial batch is never dropped!) and save consolidated `.npy` outputs (`mse.npy`, `rmse.npy`, `sr.npy` for `rmse`; `full/`, `signal/`, `meas/` arrays for `noisetest`; `kl_<model>.npy` and optional `kl_gt.npy` for `klvariance`).
- **Rationale**: Previously, `batched(batch_size, partial=False)` plus saving only at `(step + 1) % 500 == 0` silently discarded both partial batches and non-500-step tails, and hardcoded `total_samples = 500 * 200` crashed on smaller validation/test shards.
- **Alternatives considered**: Chunked `mse_{i}.npy` files every 500 steps (rejected: brittle when batch size changes and unnecessary since 350,000 scalar `float32` values occupy only 1.4 MB in a single `.npy` file).

## Risks / Trade-offs

- **[PyTorch builds without `torch.optim.Muon`]** $\rightarrow$ Keep `Muon` check explicit when `--model vit` is trained/swept, raising a clear `RuntimeError` pointing to PyTorch 2.7+ builds, while allowing `vit` inference/evaluation, `unet` training, and non-Muon unit tests to run on any PyTorch build (and testing optimizer parameter splitting independently of `torch.optim.Muon` instantiation when absent).
- **[Legacy checkpoint extra/renamed keys (`cumulativeflops`, `globalstep` vs `global_step`)]** $\rightarrow$ `training/checkpoints.py` reads both `global_step` and legacy `globalstep` keys, ignores removed `cumulativeflops`, and supports legacy single-optimizer `optimizer` dictionaries.
- **[Untracked `dev.py` path reference]** $\rightarrow$ `dev.py` currently references `ultimate_project/models/densevit.py`; per explicit user scope, `dev.py` is left untouched now and documented in `proposal.md` for update in the follow-up SPECULA OpenSpec change.

## Migration Plan

1. Fix `.gitignore` so `.gitignore` itself, `pyproject.toml`, `README.md`, `src/ultimate_project/**`, and `tests/**` are tracked cleanly while `32x32_shwfs/`, `*.ipynb`, and build/cache artifacts remain ignored; verify untracked `dev.py`, `scripts/`, `docs/`, `output/`, and `__marimo__/` remain untouched.
2. Create `pyproject.toml` and `src/ultimate_project/` subpackages (`optics`, `data`, `models`, `training`, `evaluation`, `visualization`, `cli.py`), migrating and cleaning retained modules while omitting `shvit.py`, `flops.py`, and dead helpers.
3. Remove old root `ultimate_project/` directory and relocate or retain `pupil.npy` with `optics/pupil.py` supporting both `--pupil-path` and default analytic Subaru `AO188+IRCS` generation.
4. Implement and run the CPU `pytest` suite (`tests/`) covering shapes, outside-pupil masking, `state_dict` strict compatibility (including `32x32_shwfs/{vit,unet}/epoch-0011.pt` when present), hand-computable losses/metrics, shard schemas, KL/MAP caching, schedule math, and CLI smoke runs.
