# Proposal

## Why

With closed-loop MultiMAE telemetry pretraining (`psfr pretrain`), supervised multi-frame training (`psfr train`), and spatial-frequency evaluation (`psfr eval`) in place, running Subaru/ULTIMATE `SPECULA` campaigns on remote GPU clusters still lacks default-on step-level training telemetry, a cluster-safe (< 100 MB, zero-FFmpeg/Node) mechanism to extract memory-safe attention/representation probes, and a publication-grade visualization pipeline. Adding default-on training history + WSD probe snapshots, a pure-PyTorch/NumPy probe bundle exporter (`psfr probes`), a 300 DPI PDF/PNG + 20 fps H.264 `.mp4` journal renderer (`psfr render-paper`), and a standalone Vite + Vue 3 interactive digital paper (`paper_companion/`) makes both internal physics diagnostics and AAS/A&A/Distill-level dissemination reproducible from a compact portable bundle.

## What Changes

- **Default-On Rank-0 Training History & WSD Probe Snapshots (`ultimate_project.training.psfr_runners`, `ultimate_project.cli`)**:
  - Automatically write `<stem>.history.jsonl` on `rank == 0` during `ultimate-project psfr train` and `ultimate-project psfr pretrain` with one JSON line per optimizer update (`global_step = 0, 1, ...`, `epoch`, `lr`, `muon_grad_norm`, `adamw_grad_norm`, per-term train losses, post-step `LayerScale` RMS every 50 updates, plus `train_epoch_losses` and `val_metrics` folded onto each epoch-closing update so `global_step` is strictly unique).
  - Preserve strict `global_step < start_global_step` monotonicity across `--resume` (in-place atomic truncation before appending) and `--branch-from` (copying parent `<branch_stem>.history.jsonl` records strictly preceding `start_global_step` into the new run's history file without mutating the parent run).
  - Automatically capture compact (`< 25 MB` total directory, `<= 1 MB` per snapshot, `float16`/`float32` slices) post-step `<stem>.probes/step_XXXXXX.npz` snapshots iff `--val-manifest` or `--probe-exposure <dir>` is supplied and `--no-probes` is false (log-spaced across linear warmup, sparse across the stable plateau, and dense across WSD `1 - sqrt(t)` cooldown, never probing training exposures when both flags are omitted).
- **Cluster-Safe Probe Bundle Exporter (`ultimate-project psfr probes`, `src/ultimate_project/visualization/psfr_probes.py`)**:
  - Export a portable `< 100 MB` `probe_bundle/` (`bundle_manifest.json` + figure `.npz` archives) using pure PyTorch and NumPy across `cpu`, `mps`, or `cuda` with zero FFmpeg, Node, or browser dependencies on cluster nodes.
  - Support two execution modes:
    1. `--demo`: deterministic preview bundle (`is_preview: true`, surfacing a crisp `"PREVIEW DATA"` badge in all rendered figures and the web companion) seeded from read-only `presentation/data/specula_insets.npz` when present or a deterministic synthetic closed-loop fixture otherwise.
    2. Checkpoint mode (`--checkpoint <path>` + `--exposure-dir <dir>` or `--manifest <csv>`): requires only one primary supervised checkpoint to populate the bundle while progressively unlocking multi-ablation comparisons when optional `--omega-checkpoint`, `--zero-dm-checkpoint`, `--pretrainer-checkpoint`, `--mse-run`, `--consistency-run`, and `--eval-metrics` paths are provided.
  - Enforce query-sliced exact `float32` cross-attention extraction (`FieldPSFDecoder` Q->K for `N_sel <= 32` queries, `OnAxisPhaseDecoder` Q->S for `N_sel <= 8` pupil tiles) via `softmax((q_sel @ k.transpose(-2, -1)) / sqrt(head_dim))` strictly over `q_sel` rows so `[heads, N_all, N_all]` (`104k x 104k`) global attention is never materialized, alongside `[3, heads, 4*T, 4*T]` (`400 x 400` at `T = 100`) `omega` register attention at 1-based stages `(2, 6, 10)` and top-3 PCA -> RGB trajectories of `[P_sel, T, A, dim]` subaperture tokens.
- **Journal-Native 7-Figure Static + Video Renderer (`ultimate-project psfr render-paper`, `src/ultimate_project/visualization/digital_paper.py`, `pyproject.toml`)**:
  - Add optional `paper = ["pillow", "imageio-ffmpeg"]` dependencies in `pyproject.toml`.
  - Render all 7 **PSF-Reconstruction Transformer** figures on CPU solely from `probe_bundle/` at two-column astronomy width (`7.1 in` / `180 mm`), producing for each figure a 300 DPI vector `.pdf` (`pdf.fonttype = 42`), a 300 DPI `.png` static twin, and an even-pixel (`W % 2 == 0, H % 2 == 0`) 20 fps H.264 (`yuv420p`) `.mp4` animation via `imageio-ffmpeg` (with automatic Pillow animated `.webp`/`.gif` fallback if `imageio-ffmpeg` is absent) in the locked light editorial palette:
    1. `fig01_exposure_cinema`: `0.2 s` (`2 ms` cadence) SHWFS electrons (`700 nm`), controller vs `1`-step delayed applied DM commands (`nm` RMS wavefront OPD), target/predicted `1250 nm` J-band phase & `Δφ`, running Fraunhofer $\bar{I}_{1:t}$ vs `FieldPSFDecoder`, and 3-zone (`core`, `ao_control`, `super_nyquist_wings`) radial profiles.
    2. `fig02_whisker_weather`: Wide-field (`21" x 21"`) Core (`r <= 2.44 lam/D`) radial vs Super-Nyquist Wing (`r > 16 lam/D`) wind-butterfly quadrupole `(e1, e2)` whisker maps across `run_id`s (`Truth | Mean-PSF | PSF-Reconstruction Transformer | δe`).
    3. `fig03_flowing_pupil_pca_omega`: DINOv2-style top-3 PCA -> RGB pupil subaperture tokens at encoder `Pair 1, 6, 12` paired with `400 x 400` `Ω` register attention at stages `(2, 6, 10)` and per-stage token/`LayerScale` norms.
    4. `fig04_query_raycast_chromatic`: Continuous `(x, y, λ)` FoV walk (`±10.5"`) & chromatic `1250 -> 2200 nm` sweep with pupil key cross-attention, Spot-vs-DM attention gauge, split `log10` PSF stamp, radial `λ/D` profile, and radial MTF `u / (D/λ)`.
    5. `fig05_science_subtraction`: `PRIME`-style crowded off-axis mini star-field with an embedded `Δmag = 4.5` close companion inside the speckled AO wing and 4-way subtraction (`On-Axis | Mean Off-Axis | Zero-DM | Full PSF-Reconstruction Transformer`) reporting companion photometry, astrometry (`mas`), and detection `SNR`.
    6. `fig06_multimae_wind_tubes`: `TubeMaskPretrainer` `75%` frozen-flow wind-tube spot masking paired with `100%` whole-exposure DM dropout full-frame `sinh`-inverted `electrons` (`700 nm`) spot recovery and `702`-mode DM command (`nm` RMS wavefront OPD) reconstruction.
    7. `fig07_wsd_frequency_waterfall`: Step × `λ/D` radial `dex` and `u / (D/λ)` MTF kymograph comparing unit-flux `Pixel MSE` vs `Squared Hellinger` across warmup, plateau, WSD `1 - sqrt(t)` cooldown, and `.stable.pt` detached Fraunhofer consistency (`0.1x`) branching alongside `Muon`/`AdamW` gradient norms.
- **Standalone Interactive Web Companion (`paper_companion/`)**:
  - Build a standalone Vite + Vue 3 Distill/NeRF-style scrollable interactive article consuming compact JSON + PNG/WebP assets exported by `psfr render-paper --companion-dir`, featuring a **Light Editorial <-> Dark Observatory** theme toggle and interactive controls for all 7 visualizations.
  - Keep generated preview binaries, node_modules, and build outputs gitignored (`.gitignore`) while leaving `output/`, `__marimo__/`, `.agents/`, and `presentation/` untouched and avoiding any top-level `scripts/` directory.

## Capabilities

### New Capabilities
<!-- None; extends existing closed-loop PSFR and evaluation/CLI capabilities. -->

### Modified Capabilities
- `closedloop-psf-reconstructors`: Add rank-0 monotonic `<stem>.history.jsonl` logging (across fresh, `--resume`, and `--branch-from` runs), WSD-aware `<stem>.probes/step_XXXXXX.npz` capture (`--probe-exposure`, `--no-probes`), query-sliced memory-bounded probe extraction (`psfr probes` in `--demo` and single/multi-checkpoint modes), and the 7-figure physics/journal rendering + web-companion asset export pipeline (`psfr render-paper`).
- `wavefront-evaluation-and-cli`: Extend `pyproject.toml` with optional `paper = ["pillow", "imageio-ffmpeg"]` dependencies and expand nested `psfr` CLI dispatch from `psfr {pretrain, profile, train, eval}` to `psfr {pretrain, profile, train, eval, probes, render-paper}` (plus `--probe-exposure` and `--no-probes` on `psfr pretrain` and `psfr train`) while preserving single-frame subcommands and untouched workspace paths.

## Impact

- **Code**: `src/ultimate_project/training/psfr_runners.py`, `src/ultimate_project/cli.py`, `src/ultimate_project/visualization/__init__.py`, new `src/ultimate_project/visualization/psfr_probes.py`, new `src/ultimate_project/visualization/digital_paper.py`, `pyproject.toml`, `.gitignore`, and new standalone `paper_companion/` (Vite + Vue 3).
- **Untouched Scope**: Single-frame SPIE 2026 modules (`densevit.py`, `unet.py`, `trainer.py`, `lr_search.py`, `evaluation/runners.py`), `PSFReconstructionTransformer` / `TubeMaskPretrainer` `state_dict()` parity with `dev.py`, and read-only workspace directories (`output/`, `__marimo__/`, `.agents/`, `presentation/`) remain strictly unmodified (`no breaking changes`).
- **Tests & Docs**: New `tests/test_digital_paper.py`, extended `tests/test_closedloop_psf.py` and `tests/test_cli.py`, and updated `docs/specula-training-recipe.md`.
- **Dependencies**: Core cluster package (`pip install -e .`) adds zero new dependencies; optional `paper = ["pillow", "imageio-ffmpeg"]` in `pyproject.toml` powers local `.mp4`/`.webp` rendering, and `paper_companion/package.json` scopes `vue` and `vite` locally to `paper_companion/`.
