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
The repository SHALL install `ultimate_project` from `src/ultimate_project` via `pyproject.toml` (`dev`, `notebook`, `paper` extras, `--strict-markers`, `ultimate_project` `UserWarning` error filter), expose top-level `train`, `eval`, `lr-range`, `sobol-sweep`, and nested `psfr {index, pretrain, profile, lr-range, sobol-sweep, train, calibrate-flux, eval, compare-eval, probes, render-paper}` with valid type hints and fail-fast exit-`2` validation, and omit `scripts/` and `test_scaffold.py`.

#### Scenario: Subcommand CLI dispatch and untracked file preservation
- **GIVEN** the `ultimate_project` package installed from `pyproject.toml` (or invoked via `PYTHONPATH=src python -m ultimate_project`)
- **WHEN** CLI subcommands (`train`, `eval`, `lr-range`, `sobol-sweep`, `psfr index`, `psfr pretrain`, `psfr profile`, `psfr lr-range`, `psfr sobol-sweep`, `psfr train`, `psfr calibrate-flux`, `psfr eval`, `psfr compare-eval`, `psfr probes`, and `psfr render-paper`) are parsed across valid flag combinations and invalid `psfr` inputs (including `psfr pretrain --cadence-s 0` or `nan`, `--max-wind-mps -3`, `--eval-only --num-workers -1` or `--max-targets 0` or `--telemetry-source dm`, `psfr train --pretrained-encoder <p> --resume`, `psfr calibrate-flux --checkpoint <c> --output <c>`, invalid `--psf-head bogus`, `psfr compare-eval` with fewer than `2` evaluation directories, mismatched `--labels` count, invalid `--x-axis`, or `--dpi < 36`, and out-of-range `psfr index`/`train`/`probes`/`render-paper`/`lr-range`/`sobol-sweep` numeric bounds), and `typing.get_type_hints` inspects public CLI callables
- **THEN** `typing.get_type_hints` resolves all CLI annotations without `NameError`, valid invocations parse strictly their scoped arguments (`--psf-head {pixel_softmax,veran_otf,unified_otf}`, `--shape-loss {hellinger,mse,sg_chi2,poisson_kl}`, `--num-registers`, `--veran-phase-anchor-weight`, `--veran-fov-smooth-weight`, `--tb-logdir`, `--eval-only`, `--baseline-cache`, `--filter-curve`, `--x-axis {ho_openloop,residual_phase}`, `--show-mean-psf`, `--ref`), every invalid `psfr` flag combination fails at parse time with `SystemExit(2)` and a descriptive `stderr` diagnostic before allocating data or model state, and untracked/gitignored paths (`dev.py`, `output/`, `__marimo__/`, `.agents/`, `presentation/`, `paper_companion/`) plus `slurm/submit_campaign.sh` remain unmodified

#### Scenario: Optional notebook dependency isolation and legacy scripts removal
- **GIVEN** a cluster, sandbox, or clean-checkout test environment where `marimo`, `imageio-ffmpeg`, `webdataset`, `poppy`, and `tensorboard` are blocked (`sys.modules`), `$HOME` is read-only, loopback TCP sockets may be restricted, and gitignored local directories (`slurm/`, `paper_companion/`) may be absent
- **WHEN** `ultimate_project` top-level imports, dataset-backed `psfr` CLI subcommands (including offline `psfr compare-eval`), and the local `pytest` suite execute (under default device selection versus `--all-devices` or `ULTIMATE_TEST_ALL_DEVICES=1`)
- **THEN** dataset-backed `psfr` subcommands run without `marimo`, `imageio-ffmpeg`, `webdataset`, `poppy`, or `tensorboard` (`psfr profile` requiring `poppy` only), `pyproject.toml` declares `notebook = ["marimo"]` and `paper = ["pillow", "imageio-ffmpeg"]` separately from `dev = ["pytest", "pytest-timeout"]` alongside `addopts = "-m 'not slow' --strict-markers"`, `ddp`/`slow` markers, and `filterwarnings = ["error::UserWarning:ultimate_project.*"]`, `tests/conftest.py` isolates `MPLCONFIGDIR`/`XDG_*` to temporary directories, resolves default test execution to the single best available device (`cuda` > `mps` > `cpu`) while expanding to `["cpu", best_device]` when `--all-devices` or `ULTIMATE_TEST_ALL_DEVICES=1` is supplied (keeping explicit `cpu` for `gloo` DDP, pure-CPU CLI, `rtol=0` bitwise resume, and `float64`-only precision tests), skips `gloo` DDP tests cleanly when loopback sockets are blocked (and skips optional `slurm/` or `paper_companion/` contract checks when absent), and neither `scripts/` nor `tests/test_scaffold.py` exists
