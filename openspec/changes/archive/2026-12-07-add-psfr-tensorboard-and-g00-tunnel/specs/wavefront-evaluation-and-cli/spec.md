# wavefront-evaluation-and-cli Spec Delta

## MODIFIED Requirements

### Requirement: Standard src-layout packaging and subcommand CLI
The repository SHALL install `ultimate_project` from `src/ultimate_project` via `pyproject.toml` (with `dev`, `notebook`, and `paper` extras), expose top-level subcommands `train`, `eval` (requiring `--stats-path` and `--weights-path` for `vit`/`unet` in `{rmse, klvariance}`), `lr-range`, `sobol-sweep`, and nested `psfr {index, pretrain, profile, lr-range, sobol-sweep, train, eval, probes, render-paper}` with lazy single-frame imports, and omit standalone `scripts/`.

#### Scenario: Subcommand CLI dispatch and untracked file preservation
- **GIVEN** the `ultimate_project` package installed from `pyproject.toml`
- **WHEN** CLI subcommands (`train`, `eval`, `lr-range`, `sobol-sweep`, `psfr index`, `psfr pretrain`, `psfr profile` with optional `--decoder-dim`/`--no-psf-commands`, `psfr lr-range`, `psfr sobol-sweep`, `psfr train`, `psfr eval`, `psfr probes`, and `psfr render-paper`) are invoked via `ultimate-project` or `python -m ultimate_project`
- **THEN** each subcommand parses strictly its own scoped arguments (`psfr pretrain` and `psfr train` accepting `--probe-exposure`, `--no-probes`, `--tb-logdir`, `--num-workers`, `--val-windows-per-obs`, `--save-every-steps`, `--max-steps`, `--beta1`, and `--muon-momentum`; `psfr lr-range` and `psfr sobol-sweep` accepting `--objective {supervised,pretrain}`, `--tb-logdir`, and `--trial-index` on `sobol-sweep`; `psfr eval` allowing standalone `--check-gt-propagation` without `--checkpoint` and requiring `--checkpoint` otherwise; `psfr train` rejecting mutually exclusive `--resume` + `--branch-from`; `psfr probes` enforcing mutually exclusive `--demo` vs `--checkpoint` while accepting optional `--max-stack-windows` and `--long-psf-dir`), single-frame `eval` requires both `--stats-path` and `--weights-path` while rejecting `noisetest`, `map_twcog`/`map_crlb`, and MAP calibration flags (`--calib-shards`, `--map-cache`, `--signal-map-cache`, `--sigma-ron`), executes on `cpu`, `mps`, or `cuda`, and leaves untracked or gitignored paths (`slurm/`, `output/`, `__marimo__/`, `.agents/`, `presentation/`) unmodified

#### Scenario: Optional notebook dependency isolation and legacy scripts removal
- **GIVEN** a cluster or test runtime environment where `marimo`, `imageio-ffmpeg`, `webdataset`, `poppy`, and `tensorboard` are unavailable (`sys.modules` blocked)
- **WHEN** `ultimate_project` and its closed-loop CLI subcommands (`psfr index`, `psfr pretrain`, `psfr profile`, `psfr lr-range`, `psfr sobol-sweep`, `psfr train`, `psfr eval`, `psfr probes`, and `psfr render-paper` fallback mode) execute without `--tb-logdir`
- **THEN** all `psfr` subcommands import and run without requiring `marimo`, `imageio-ffmpeg`, `webdataset`, `poppy`, or `tensorboard`, `pyproject.toml` declares `notebook = ["marimo"]` and `paper = ["pillow", "imageio-ffmpeg"]` separately from `dev = ["pytest"]`, and no standalone `scripts/` directory exists in the repository
