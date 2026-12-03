# wavefront-evaluation-and-cli Specification

## Purpose

Defines vectorized piston-removed wavefront evaluation metrics, dynamic-length RMSE, noise-decomposition, and modal residual variance benchmarks, attention map diagnostics, src-layout packaging, and subcommand CLI execution.

## Requirements

### Requirement: Vectorized piston-removed pupil evaluation metrics
For any batch size `B >= 1`, evaluation metrics MUST compute per-sample piston-removed pupil residual variance `sigma^2 = mean(opl^2) - mean(opl)^2` over valid pupil pixels (`pupil > 0`) in `um^2`, RMSE in `um`, and Marechal Strehl ratio `exp(-sigma^2 * (2*pi / 0.658)^2)` in `float32`.

#### Scenario: Batch-size invariance and piston invariance
- **WHEN** piston-removed MSE is evaluated on a batch of `B > 1` samples where each sample has an arbitrary constant offset added across valid pupil pixels
- **THEN** the returned per-sample variances have shape `[B]`, match single-sample (`B = 1`) evaluation identically, and remain unchanged by the per-sample piston offsets

### Requirement: Dynamic-length RMSE evaluation without sample truncation
The `rmse` evaluation mode SHALL evaluate `vit`, `unet`, `map_twcog`, or `map_crlb` across all samples yielded by the test loader for any dataset length and batch size, saving complete per-sample MSE, RMSE, and Strehl arrays without dropping trailing batches.

#### Scenario: Non-multiple-of-500 test set evaluation
- **WHEN** `eval --eval-mode rmse` runs on a shard containing `17` samples with `batch_size = 4` (or `partial=True` final batch)
- **THEN** all `17` per-sample MSE, RMSE, and Strehl values are recorded and saved to disk with zero dropped samples

### Requirement: Noise-decomposition evaluation across valid pupil pixels
The `noisetest` evaluation mode SHALL compute per-sample total variance `sigma^2` on noisy frames, reconstruction variance `sigma^2_reco` on `signal_frame`, and measurement variance `sigma^2_meas` as piston-removed variance over valid pupil pixels of `pred(frame) - pred(signal_frame)`, pairing `map_twcog` or `map_crlb` with a `signal=True` CRLB noise-free reference reconstructor on `signal_frame`.

#### Scenario: Valid-pupil masking of measurement variance
- **WHEN** `eval --eval-mode noisetest` runs for any supported model (`vit`, `unet`, `map_twcog`, `map_crlb`)
- **THEN** `sigma^2_meas` is normalized over valid illuminated pupil pixels (`pupil > 0`) rather than all `320 x 320` grid pixels, and full, signal, and measurement statistics are saved for every evaluated sample

#### Scenario: MAP noisy-to-clean reference pairing in noisetest
- **WHEN** `eval --eval-mode noisetest` runs with `--model map_twcog` or `--model map_crlb`
- **THEN** noisy `frame` predictions use the selected MAP reconstructor while `signal_frame` predictions use a `signal=True` CRLB-calibrated MAP reference reconstructor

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
The repository SHALL install `ultimate_project` from `src/ultimate_project` via `pyproject.toml` (with `dev = ["pytest"]` and optional `notebook = ["marimo"]` extras), expose top-level subcommands `train`, `eval`, `lr-range`, `sobol-sweep`, and nested `psfr {pretrain, profile}` via both `ultimate-project` and `python -m ultimate_project`, and remove standalone `scripts/`.

#### Scenario: Subcommand CLI dispatch and untracked file preservation
- **GIVEN** the `ultimate_project` package installed from `pyproject.toml`
- **WHEN** CLI subcommands (`train`, `eval`, `lr-range`, `sobol-sweep`, `psfr pretrain`, and `psfr profile`) are invoked via `ultimate-project` or `python -m ultimate_project`
- **THEN** each subcommand parses strictly its own scoped arguments, rejects cross-subcommand or legacy flags, executes on the requested device (`cpu`, `mps`, or `cuda`), and leaves untracked local workspace paths (`output/`, `__marimo__/`) unmodified

#### Scenario: Optional notebook dependency isolation and legacy scripts removal
- **GIVEN** a runtime environment without `marimo` installed
- **WHEN** `ultimate_project`, its CLI subcommands, and `pytest` execute
- **THEN** all package imports and tests run without requiring `marimo`, `pyproject.toml` declares `notebook = ["marimo"]` separately from `dev = ["pytest"]`, and no standalone `scripts/` directory exists in the repository
