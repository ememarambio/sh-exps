# Tasks

## 1. Local `pytest` Infrastructure, DDP Port Guards & Clean-Checkout Portability

- [x] 1.1 Create `tests/conftest.py` with `autouse` temporary `MPLCONFIGDIR` / `XDG_CONFIG_HOME` / `XDG_CACHE_HOME` (`astropy/` pre-created) sandbox isolation, deterministic per-test RNG seeding, shared `_require_loopback_tcp_port()` helper, and shared pupil/exposure builders, apply `_require_loopback_tcp_port()` + `@pytest.mark.ddp` across all 6 previously unguarded `gloo` DDP tests in `tests/test_closedloop_psf.py` (plus fix the fragile ambient-`MPLCONFIGDIR` subprocess assertion), and verify `pytest` completes with zero hangs when loopback connect or `$HOME` writes are blocked
- [x] 1.2 Update `pyproject.toml` (`dev = ["pytest", "pytest-timeout"]`, `ddp` marker, `--strict-markers`, `filterwarnings = ["error::UserWarning:ultimate_project.*"]`), wrap intentional `ultimate_project` `UserWarning` tests in `pytest.warns`, guard gitignored `slurm/` and `paper_companion/` assertions with clean `pytest.skip` when absent, add explicit `PYTHONPATH=src` to all subprocess CLI tests in `tests/test_cli.py`, delete obsolete `tests/test_scaffold.py`, and verify `tests/test_cli.py` passes with zero unhandled warnings

## 2. `psfr` CLI Type Safety, Single-Source Constants & Fail-Fast Validation

- [x] 2.1 Import `Any` in `src/ultimate_project/cli.py`, deduplicate `SUBARU_DIAMETER_M` and `SUBARU_SECONDARY_M` imports from `src/ultimate_project/optics/pupil.py` into `src/ultimate_project/optics/__init__.py` and `src/ultimate_project/visualization/psfr_probes.py`, and verify `typing.get_type_hints` succeeds across all CLI actions and entrypoints in `tests/test_cli.py`
- [x] 2.2 Add missing post-parse guards in `src/ultimate_project/cli.py` (`psfr pretrain` finite `--cadence-s > 0`, `--max-wind-mps >= 0`, and `--eval-only` `--num-workers >= 0` / `--max-targets >= 1` / `--telemetry-source` checks; `psfr train --pretrained-encoder` vs `--resume` conflict check; `psfr calibrate-flux --output != --checkpoint` path check), and verify in `tests/test_cli.py` with a parametrized table covering every `psfr` rejection branch and asserting both `SystemExit.code == 2` and `stderr` message substrings

## 3. Probes, Production Video Pacing & Strict `allow_nan=False` Companion Contracts

- [ ] 3.1 Make `project_tokens_pca_rgb` (`src/ultimate_project/visualization/psfr_probes.py`) sign- and row-permutation-equivariant (`project_tokens_pca_rgb(-X) == project_tokens_pca_rgb(X)`), and verify in `tests/test_digital_paper.py` alongside negative `ValueError` tests for wrong-head `--veran-otf-checkpoint` and mismatched `--long-psf-dir` (`sample_kind`, `run_id`, field grid, `n_frames`)
- [ ] 3.2 Enforce `allow_nan=False` across all companion JSON writers in `src/ultimate_project/visualization/digital_paper.py`, and verify in `tests/test_digital_paper.py` across both `--demo` and single-checkpoint `probe_bundle/` exports (`parse_constant` rejection + synthetic un-sanitized `NaN` `ValueError`), default `max_video_frames=None` pacing (`_fig01_pace`, `_fig05_pace`, `_pace_hold_with_end`), `.webp`-failure -> `.gif` animation fallback, and a bidirectional `.npz` key-access spy between `psfr_probes.py` and `digital_paper.py`

## 4. Suite-Wide Local Verification

- [ ] 4.1 Run full local `pytest` (`-m "not slow"`) and `openspec validate harden-psfr-cli-probes-and-pytest --strict`, confirming zero failures, zero hangs, and zero unasserted `ultimate_project` warnings
