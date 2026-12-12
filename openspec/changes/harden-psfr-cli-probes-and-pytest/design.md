# Design

## Context

`ultimate_project.cli` (`psfr` subcommands), `ultimate_project.visualization.{psfr_probes, digital_paper}`, and the repository's `pytest` suite (`tests/test_cli.py`, `tests/test_digital_paper.py`, `tests/test_closedloop_psf.py`) form the user-facing CLI, diagnostic probe bundle, journal/companion rendering, and verification layers for the closed-loop Subaru/ULTIMATE `PSFReconstructionTransformer`. See `proposal.md` for audit findings and motivation.

## Goals / Non-Goals

**Goals:**
- Guarantee clean runtime type-hint evaluation (`typing.get_type_hints`), complete `psfr` argument validation at `parse_args` time (`SystemExit(2)`), and single-source-of-truth Subaru telescope constants (`D = 7.92223 m`, `D_sec = 2.59767 m`).
- Eliminate silent data-contract drift between `psfr_probes.py` `.npz` exports, `digital_paper.py` static/video renderers (including default `max_video_frames=None` pacing and `.gif` fallback), and `allow_nan=False` web-companion JSON bundles.
- Make local `pytest` execution 100% deterministic, sandbox-safe (read-only `$HOME` and restricted loopback sockets), warning-clean (`ultimate_project` `UserWarning`s treated as errors unless explicitly asserted), and portable across clean checkouts where gitignored dev directories (`slurm/`, `paper_companion/`, `presentation/`) are absent.

**Non-Goals:**
- Adding a GitHub Actions `ci.yml` workflow (explicitly excluded in favor of local `pytest` hygiene).
- Splitting existing multi-hundred-line integration tests in `test_closedloop_psf.py` or `test_cli.py`.
- Adding post-parse CLI validators or tests for the legacy single-frame `vit`/`unet` top-level commands.

## Decisions

### 1. Complete `psfr` Post-Parse Validation & Table-Driven Exit-Code/Message Verification
- **Choice**:
  - Import `Any` in `src/ultimate_project/cli.py`.
  - Extend `parse_args` validation for `psfr pretrain` (both training and `--eval-only` modes) to reject non-positive/non-finite `--cadence-s`, negative `--max-wind-mps`, negative `--num-workers`, non-positive `--max-targets`, and reserved `--telemetry-source` (`dm`, `spots`); reject `psfr train --pretrained-encoder` combined with `--resume`; and reject `psfr calibrate-flux --output` resolving (`Path.resolve()`) to the same file as `--checkpoint`.
  - Import `SUBARU_DIAMETER_M` and `SUBARU_SECONDARY_M` directly from `ultimate_project.optics.pupil` inside `optics/__init__.py` and `visualization/psfr_probes.py`.
  - Test every `psfr` parser rejection branch via `pytest.mark.parametrize("argv, expected_substr", ...)` asserting `exc_info.value.code == 2` and `expected_substr in capsys.readouterr().err`.

### 2. Fail-Fast `allow_nan=False` Companion JSONs, Sign-Invariant PCA & Bidirectional Key Spy
- **Choice**:
  - Pass `allow_nan=False` to every `json.dumps(...)` call in `digital_paper.py`'s companion export pipeline (keeping `_nan_to_none` explicitly applied where optional ablation curves are absent) so unmasked `NaN`/`Infinity` floats raise `ValueError` immediately rather than writing invalid JSON.
  - Stabilize `project_tokens_pca_rgb` (`psfr_probes.py`) principal-axis signs deterministically against a coordinate-invariant moments criterion (e.g., positive skewness / max-magnitude element sign broken cleanly without depending on input sign or row order) so `project_tokens_pca_rgb(-X) == project_tokens_pca_rgb(X)` and permuting token rows permutes RGB rows identically (`float64` SVD before `float32` RGB projection).
  - Verify `.npz` schema synchronization bidirectionally in `test_digital_paper.py` by wrapping loaded `NpzFile` mappings in a key-recording proxy during `render_paper_suite` + `export_web_companion_bundle` across both `--demo` and checkpoint bundles, asserting `exported_keys == read_keys` (modulo documented metadata keys).

### 3. `tests/conftest.py` Sandbox/Clean-Checkout Isolation & `pyproject.toml` Guards
- **Choice**:
  - Add `tests/conftest.py` with:
    1. An `autouse` session/function fixture redirecting `MPLCONFIGDIR`, `XDG_CONFIG_HOME`, and `XDG_CACHE_HOME` (with `astropy/` pre-created) into `tmp_path_factory` whenever unset or pointing into non-writable `$HOME`, and fixing the fragile ambient-`MPLCONFIGDIR` subprocess assertion in `test_closedloop_psf.py`.
    2. Deterministic `torch` / `numpy` / `random` per-test RNG seeding.
    3. Shared `_require_loopback_tcp_port()` helper applied across all `gloo` DDP tests (including the 6 previously unguarded tests in `tests/test_closedloop_psf.py`) plus `@pytest.mark.ddp`, so restricted-loopback environments skip cleanly in `< 0.1 s` instead of hanging indefinitely.
    4. Shared miniature pupil and SPECULA exposure builders available to new tests.
  - Guard optional-directory assertions (`slurm/*.slurm`, `paper_companion/`) with `pytest.skip` when those gitignored paths are absent on a clean checkout, add `PYTHONPATH=src` consistently to all `sys.executable -m ultimate_project` subprocess calls in `tests/test_cli.py`, and remove obsolete `tests/test_scaffold.py`.
  - Update `pyproject.toml`: set `dev = ["pytest", "pytest-timeout"]`, register `ddp` alongside `slow` in `markers`, add `--strict-markers` and `--timeout=600` (when `pytest-timeout` is active — or `timeout = 600` in `[tool.pytest.ini_options]`), and add `filterwarnings = ["error::UserWarning:ultimate_project.*"]`.

## Risks / Trade-offs

- **[Risk] `timeout = 600` in `[tool.pytest.ini_options]` raises an unknown-config warning if `pytest-timeout` is not yet installed in an older `.venv`** -> **Mitigation**: Declare `dev = ["pytest", "pytest-timeout"]` in `pyproject.toml` and verify `.venv` behavior; if `pytest-timeout` is unavailable offline in a pre-built environment, configure timeout via plugin-tolerant hook in `tests/conftest.py` (`pytest_configure`) or install from local wheel cache so `--strict-config` / warnings stay clean.
- **[Risk] Escalating `UserWarning:ultimate_project.*` to errors breaks tests that trigger intentional warnings (e.g., cosine schedule or out-of-domain `|norm_xy| > 1.0` queries)** -> **Mitigation**: Audit all tests triggering intentional `UserWarning`s and wrap them in explicit `pytest.warns(UserWarning, match=...)` blocks, which both satisfies `filterwarnings = ["error::UserWarning:ultimate_project.*"]` and upgrades those tests to verify the warning contract.
