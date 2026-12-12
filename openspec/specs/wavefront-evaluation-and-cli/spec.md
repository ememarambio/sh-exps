# wavefront-evaluation-and-cli Specification

## Purpose

Defines vectorized piston-removed wavefront evaluation metrics, dynamic-length RMSE and modal residual variance benchmarks, attention map diagnostics, src-layout packaging, and subcommand CLI execution.

## Requirements

### Requirement: Vectorized piston-removed pupil evaluation metrics
For any batch size `B >= 1`, evaluation metrics MUST compute per-sample piston-removed pupil residual variance `sigma^2 = mean(opl^2) - mean(opl)^2` over valid pupil pixels (`pupil > 0`) in `um^2`, RMSE in `um`, and Marechal Strehl ratio `exp(-sigma^2 * (2*pi / 0.658)^2)` in `float32`.

#### Scenario: Batch-size invariance and piston invariance
- **WHEN** piston-removed MSE is evaluated on a batch of `B > 1` samples where each sample has an arbitrary constant offset added across valid pupil pixels
- **THEN** the returned per-sample variances have shape `[B]`, match single-sample (`B = 1`) evaluation identically, and remain unchanged by the per-sample piston offsets

### Requirement: Dynamic-length RMSE evaluation without sample truncation
The `rmse` evaluation mode SHALL evaluate `vit` or `unet` across all standardized `[B, 1, 8*N_subap, 8*N_subap]` samples yielded by the test loader for any dataset length `N` and batch size `B >= 1`, saving complete per-sample piston-removed MSE (`um^2`), RMSE (`um`), and Marechal Strehl arrays at `lambda_WFS = 0.658 um` without dropping trailing batches.

#### Scenario: Non-multiple-of-500 test set evaluation
- **GIVEN** a WebDataset test shard containing `17` samples (`[8*N_subap, 8*N_subap]` detector frames and `[1, 320, 320]` phases in `rad` at `0.658 um`) evaluated with `batch_size = 4` (`partial=True`)
- **WHEN** `eval --eval-mode rmse` runs for `vit` or `unet`
- **THEN** all `17` per-sample piston-removed MSE (`um^2`), RMSE (`um`), and Marechal Strehl (`exp(-sigma^2 * (2*pi / 0.658)^2)`) values are recorded in `float32` within `atol=1e-5` and saved to disk with zero dropped samples

### Requirement: Karhunen-Loeve modal residual variance decomposition
The `klvariance` evaluation mode SHALL subtract the per-sample spatial mean over valid pupil pixels from each residual map (and ground-truth map when requested) and project it onto 2,500 orthonormal KL modes via batched least squares on `cpu`, `mps`, or `cuda` across arbitrary test-set lengths.

#### Scenario: Exact modal coefficient recovery on synthetic residual
- **WHEN** a test residual equals a known linear combination of piston-free orthonormal KL modes on a dataset of `N` samples (where `N` is not a multiple of 500)
- **THEN** `klvariance` recovers `[M, N]` modal coefficients matching the known amplitudes on `cpu`, `mps`, or `cuda` and saves the full `N`-column result

### Requirement: Attention extraction and rollout visualization utilities
The package SHALL retain context-managed ViT attention weight capture, query-to-subaperture cross-attention plotting, and encoder-to-decoder attention rollout computation excluding register tokens.

#### Scenario: End-to-end attention rollout shape and normalization
- **WHEN** a forward pass of `vit` executes inside `AttentionExtractor` and `compute_attention_rollout` is called
- **THEN** all 12 encoder self-attention maps and 3 decoder cross-attention maps are captured and rollout returns a `[320*320, N_subap^2]` row-normalized mapping tensor

### Requirement: Standard src-layout packaging and subcommand CLI
The repository SHALL install `ultimate_project` from `src/ultimate_project` via `pyproject.toml` (with `dev`, `notebook`, and `paper` extras), expose top-level subcommands `train`, `eval` (requiring `--stats-path` and `--weights-path` for `vit`/`unet` in `{rmse, klvariance}`), `lr-range`, `sobol-sweep`, and nested `psfr {index, pretrain, profile, lr-range, sobol-sweep, train, calibrate-flux, eval, probes, render-paper}` with lazy single-frame imports, and omit standalone `scripts/`.

#### Scenario: Subcommand CLI dispatch and untracked file preservation
- **GIVEN** the `ultimate_project` package installed from `pyproject.toml`
- **WHEN** CLI subcommands (`train`, `eval`, `lr-range`, `sobol-sweep`, `psfr index`, `psfr pretrain`, `psfr profile` with optional `--decoder-dim`/`--no-psf-commands`/`--num-registers`/`--psf-head`, `psfr lr-range`, `psfr sobol-sweep`, `psfr train`, `psfr calibrate-flux`, `psfr eval`, `psfr probes`, and `psfr render-paper`) are invoked via `ultimate-project` or `python -m ultimate_project`
- **THEN** each subcommand parses strictly its own scoped arguments (`psfr {pretrain, train, profile, lr-range, sobol-sweep}` accepting `--num-registers`; `psfr {train, profile, lr-range, sobol-sweep}` accepting `--psf-head {pixel_softmax,veran_otf}` defaulting to `pixel_softmax` and `--shape-loss {hellinger,mse,sg_chi2,poisson_kl}` defaulting to `hellinger`; `psfr train` additionally accepting optional `--veran-phase-anchor-weight` and `--veran-fov-smooth-weight` defaulting to `0.0`; `psfr pretrain` and `psfr train` accepting `--val-every-steps`, `--sobol-summary`, `--probe-exposure`, `--no-probes`, `--tb-logdir`, `--num-workers`, `--val-windows-per-obs`, `--save-every-steps`, `--max-steps`, `--beta1`, and `--muon-momentum`; `psfr pretrain` additionally accepting `--eval-only` and `--eval-output-dir` while rejecting mutually exclusive `--eval-only` + `--resume` and requiring existing `--checkpoint` and `--val-manifest` under `--eval-only`; `psfr lr-range` and `psfr sobol-sweep` accepting `--objective {supervised,pretrain}`, `--tb-logdir`, and `--trial-index` on `sobol-sweep`; `psfr calibrate-flux` requiring `manifest` and `--checkpoint` while accepting optional `--output`, `--include-companions`, `--max-exposures`, `--num-fields`, `--chromatic-anchors`, `--ridge`, `--num-workers`, `--frame-chunk`, `--device`, and `--seed`; `psfr eval` accepting `--baseline-cache`, `--tb-logdir`, `--num-workers` (defaulting to `None` -> `2` on CUDA and `0` on CPU/MPS while rejecting negative values), and optional `--filter-curve`, allowing standalone `--check-gt-propagation` without `--checkpoint`, and requiring `--checkpoint` otherwise; `psfr train` rejecting mutually exclusive `--resume` + `--branch-from`; `psfr probes` enforcing mutually exclusive `--demo` vs `--checkpoint` while accepting optional `--max-stack-windows`, `--long-psf-dir`, and `--veran-otf-checkpoint`), single-frame `eval` requires both `--stats-path` and `--weights-path` while rejecting `noisetest`, `map_twcog`/`map_crlb`, and MAP calibration flags (`--calib-shards`, `--map-cache`, `--signal-map-cache`, `--sigma-ron`), executes on `cpu`, `mps`, or `cuda`, and leaves untracked or gitignored paths (`dev.py`, `slurm/`, `output/`, `__marimo__/`, `.agents/`, `presentation/`, `paper_companion/`) unmodified

#### Scenario: Optional notebook dependency isolation and legacy scripts removal
- **GIVEN** a cluster or test runtime environment where `marimo`, `imageio-ffmpeg`, `webdataset`, `poppy`, and `tensorboard` are unavailable (`sys.modules` blocked)
- **WHEN** `ultimate_project` top-level imports and dataset-backed closed-loop CLI subcommands (`psfr index`, `psfr pretrain`, `psfr lr-range`, `psfr sobol-sweep`, `psfr train`, `psfr calibrate-flux`, `psfr eval`, `psfr probes`, and `psfr render-paper` fallback mode) execute without `--tb-logdir`, and when `psfr profile` executes with `poppy` blocked versus available
- **THEN** `ultimate_project` and all dataset-backed `psfr` subcommands import and run without requiring `marimo`, `imageio-ffmpeg`, `webdataset`, `poppy`, or `tensorboard`, `psfr profile` directly calls `generate_subaru_pupil` (`poppy`, raising `ImportError`/`ModuleNotFoundError` when `poppy` is blocked and succeeding without `marimo`, `imageio-ffmpeg`, `webdataset`, or `tensorboard` when `poppy` is available), `pyproject.toml` declares `notebook = ["marimo"]` and `paper = ["pillow", "imageio-ffmpeg"]` separately from `dev = ["pytest"]`, and no standalone `scripts/` directory exists in the repository
