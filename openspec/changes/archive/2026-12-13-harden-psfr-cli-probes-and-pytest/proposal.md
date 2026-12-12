# Proposal

## Why

The infrastructure and visualization audit of the `PSFReconstructionTransformer` (`psfr`) test suite uncovered an undefined `Any` annotation in `cli.py`, missing `psfr pretrain` / `psfr train` / `psfr calibrate-flux` argument guards alongside ~80 unexecuted CLI validation lines, untested production video-pacing closures (`max_video_frames=None`) and permissive `allow_nan=True` web-companion JSON serialization in `digital_paper.py`, mutation-blind PCA sign-stabilization and bundle-key checks in `psfr_probes.py`, six raw-port `gloo` DDP tests that hang indefinitely whenever loopback sockets are restricted, unguarded assertions on gitignored local directories (`slurm/`, `paper_companion/`), and zero shared `tests/conftest.py` isolation or warning-escalation guards.

## What Changes

- **`psfr` CLI Type Safety & Fail-Fast Argument Validation (`src/ultimate_project/cli.py`)**:
  - Import `Any` in `cli.py` so `typing.get_type_hints` succeeds across all CLI action classes.
  - Tighten `psfr` post-parse validation: require finite `--cadence-s > 0` and `--max-wind-mps >= 0` in `psfr pretrain` (matching sibling `psfr` subcommands), enforce `--num-workers >= 0`, `--max-targets >= 1`, and valid `--telemetry-source` under `psfr pretrain --eval-only`, reject mutually exclusive `psfr train --pretrained-encoder` + `--resume`, and reject `psfr calibrate-flux --output` resolving to the same path as `--checkpoint`.
  - Deduplicate canonical `SUBARU_DIAMETER_M` and `SUBARU_SECONDARY_M` constants across `optics/__init__.py`, `optics/pupil.py`, and `visualization/psfr_probes.py`.
  - Add table-driven `pytest` cases exercising every `psfr` `parse_args` rejection branch (`psfr index`, `pretrain`, `train`, `probes`, `render-paper`, `lr-range`, `sobol-sweep`, `calibrate-flux`), asserting both `SystemExit.code == 2` and the specific `stderr` message, and pass explicit `PYTHONPATH=src` across all CLI subprocess tests.
- **Probes, Digital Paper Pacing & Web Companion Contract Hardening (`visualization/`)**:
  - Enforce `allow_nan=False` in `digital_paper.py` companion JSON writers (`fig01.json` through `fig08.json` and `companion_manifest.json`) so accidental `NaN`/`Infinity` tokens fail fast instead of writing non-standard JSON, verified in both `--demo` and checkpoint modes.
  - Add mutation-killing unit tests for `project_tokens_pca_rgb` sign invariance (`project_tokens_pca_rgb(-tokens) == project_tokens_pca_rgb(tokens)`) and row-permutation equivariance, production video frame pacing (`max_video_frames=None` exercising `_fig01_pace`, `_fig05_pace`, and `_pace_hold_with_end`) and animated-GIF fallback when WebP export fails, negative `psfr_probes` error paths (wrong-head `--veran-otf-checkpoint` and mismatched `--long-psf-dir` metadata), and a bidirectional dict-access spy verifying that every `.npz` key read by `digital_paper.py` equals the keys exported by `psfr_probes.py`.
- **Local `pytest` Hygiene, DDP Loopback Guards & Clean-Checkout Portability (`tests/conftest.py`, `pyproject.toml`)**:
  - Create `tests/conftest.py` providing shared pupil/exposure helpers, deterministic per-test RNG seeding, an `autouse` sandbox-safe environment fixture redirecting `MPLCONFIGDIR`, `XDG_CONFIG_HOME`, and `XDG_CACHE_HOME` (with `astropy/` pre-created) into `tmp_path_factory`, and a shared `_require_loopback_tcp_port()` helper applied to all `gloo` DDP tests (eliminating the 6 raw-port hangs in `tests/test_closedloop_psf.py`).
  - Guard assertions on gitignored local directories (`slurm/`, `paper_companion/`) with clean `pytest.skip` checks when absent on a clean checkout, and delete obsolete `tests/test_scaffold.py`.
  - Update `pyproject.toml` (`[project.optional-dependencies].dev` and `[tool.pytest.ini_options]`) to add `pytest-timeout`, `--strict-markers`, a `ddp` marker, and `filterwarnings = ["error::UserWarning:ultimate_project.*"]` (while keeping intentional out-of-domain / cosine-schedule `UserWarning` tests explicitly caught via `pytest.warns`). Local `pytest` hygiene only — no GitHub Actions `ci.yml` workflow is added.

## Capabilities

### New Capabilities
<!-- None; changes refine existing CLI, probe, digital-paper, and packaging requirements. -->

### Modified Capabilities
- `wavefront-evaluation-and-cli`: Require clean `typing.get_type_hints` resolution, complete `psfr` post-parse CLI validation (`pretrain`, `train`, `calibrate-flux`, `probes`, `render-paper`, `lr-range`, `sobol-sweep`) with exit-code-`2` diagnostics, `dev = ["pytest", "pytest-timeout"]` packaging, `--strict-markers` / `ultimate_project` warning-escalation `pytest` options, and loopback-safe / clean-checkout-portable local test execution without `test_scaffold.py`.
- `closedloop-psf-reconstructors`: Enforce sign- and permutation-equivariant token PCA probes, fail-fast `psfr probes` wrong-head / `long_psf` mismatch validation, bidirectional probe-to-renderer `.npz` key parity, tested default `max_video_frames=None` pacing + `.gif` fallback, and strict `allow_nan=False` companion JSON serialization.

## Impact

- **Affected Source Modules**:
  - `src/ultimate_project/cli.py`
  - `src/ultimate_project/optics/__init__.py`
  - `src/ultimate_project/visualization/{psfr_probes.py, digital_paper.py}`
  - `pyproject.toml`
- **Affected Test Suites**:
  - `tests/conftest.py` (new)
  - `tests/test_cli.py`, `tests/test_digital_paper.py`, `tests/test_closedloop_psf.py`
  - `tests/test_scaffold.py` (removed)
- **External / CI Systems**: None (strictly local `pytest` and packaging configuration; existing `.github/workflows/build-cluster-container.yml` is untouched and no `ci.yml` is added).
