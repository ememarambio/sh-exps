# wavefront-evaluation-and-cli Spec Delta

## MODIFIED Requirements

### Requirement: Standard src-layout packaging and subcommand CLI
The repository SHALL install `ultimate_project` from `src/ultimate_project` via `pyproject.toml` (with `dev = ["pytest"]`, `notebook = ["marimo"]`, and `paper = ["pillow", "imageio-ffmpeg"]` extras), expose top-level subcommands `train`, `eval` (requiring `--stats-path` and `--weights-path` for `vit`/`unet` in `{rmse, klvariance}`), `lr-range`, `sobol-sweep`, and nested `psfr {pretrain, profile, train, eval, probes, render-paper}`, and omit standalone `scripts/`.

#### Scenario: Subcommand CLI dispatch and untracked file preservation
- **GIVEN** the `ultimate_project` package installed from `pyproject.toml`
- **WHEN** CLI subcommands (`train`, `eval`, `lr-range`, `sobol-sweep`, `psfr pretrain`, `psfr profile` with optional `--decoder-dim`/`--no-psf-commands`, `psfr train`, `psfr eval`, `psfr probes`, and `psfr render-paper`) are invoked via `ultimate-project` or `python -m ultimate_project`
- **THEN** each subcommand parses strictly its own scoped arguments (`psfr pretrain` and `psfr train` accepting `--probe-exposure` and `--no-probes`; `psfr eval` allowing standalone `--check-gt-propagation` without `--checkpoint` and requiring `--checkpoint` otherwise; `psfr train` rejecting mutually exclusive `--resume` + `--branch-from`; `psfr probes` enforcing mutually exclusive `--demo` vs `--checkpoint` while accepting optional `--max-stack-windows` and `--long-psf-dir`), single-frame `eval` requires both `--stats-path` and `--weights-path` while rejecting `noisetest`, `map_twcog`/`map_crlb`, and MAP calibration flags (`--calib-shards`, `--map-cache`, `--signal-map-cache`, `--sigma-ron`), executes on `cpu`, `mps`, or `cuda`, and leaves untracked or read-only paths (`output/`, `__marimo__/`, `.agents/`, `presentation/`) unmodified

#### Scenario: Optional notebook dependency isolation and legacy scripts removal
- **GIVEN** a cluster or test runtime environment without `marimo` or `imageio-ffmpeg` installed
- **WHEN** `ultimate_project`, its cluster CLI subcommands (`psfr pretrain`, `psfr train`, `psfr eval`, `psfr probes`), `psfr render-paper` fallback mode, and `pytest` execute
- **THEN** all package imports, cluster probe exports, and tests run without requiring `marimo` or `imageio-ffmpeg`, `pyproject.toml` declares `notebook = ["marimo"]` and `paper = ["pillow", "imageio-ffmpeg"]` separately from `dev = ["pytest"]`, and no standalone `scripts/` directory exists in the repository
