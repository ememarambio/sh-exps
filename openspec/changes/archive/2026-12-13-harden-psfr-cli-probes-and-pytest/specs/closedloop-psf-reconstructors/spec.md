# closedloop-psf-reconstructors Specification Delta

## MODIFIED Requirements

### Requirement: Memory-bounded query-sliced probe bundle export
`psfr probes` SHALL export a `< 100 MB` `probe_bundle/` on `cpu`, `mps`, or `cuda` without FFmpeg/Node in `--demo` or checkpoint mode, stacking `run_id`-matched `0.2 s` windows (`--max-stack-windows`, `--long-psf-dir`) in `O(1)` memory, rejecting wrong-head `--veran-otf-checkpoint` or mismatched `long_psf` references, storing linear PSFs in `float32`, and extracting query-sliced attention, `omega` maps, sign-invariant PCA RGB tokens, and OTF slices without `[heads, N_all, N_all]`.

#### Scenario: Exact float32 query-sliced attention parity without full-exposure matrix materialization
- **GIVEN** a **PSF-Reconstruction Transformer** (`encoder_pairs >= 1`, `pixel_softmax` or `veran_otf`) on an exposure with `T` frames, `A` illuminated subapertures (`32 x 32` grid on `D = 7.92223 m`), `num_registers >= 1`, and `12` DM command tokens (`702` modes in `nm` OPD), alongside encoded token matrices `X`, sign-flipped `-X`, and row-permuted `P @ X`
- **WHEN** query-sliced attention extraction (`N_sel <= 32` PSF queries, `N_sel <= 8` phase tiles, up to `min(3, encoder_pairs)` register stages) and `project_tokens_pca_rgb` execute
- **THEN** extracted `float32` query-row attention probabilities sum to `1.0` (`atol=1e-6`), match dense reference slices (`rtol=1e-5, atol=1e-6`) without allocating `[heads, N_all, N_all]` or duplicating `veran_otf` decoder forwards, `project_tokens_pca_rgb(-X)` matches `project_tokens_pca_rgb(X)` (`atol=1e-5`), and `project_tokens_pca_rgb(P @ X)` equals `P @ project_tokens_pca_rgb(X)` (`atol=1e-5`)

#### Scenario: Demo preview seeding, O(1) multi-window long-exposure stacking, and progressive ablation export
- **GIVEN** `--demo` mode or checkpoint mode (`--checkpoint`, `<stem>.best.pt` / `<stem>.stable.pt`, `W >= 1` `run_id`-matched windows, optional `--long-psf-dir`, `--veran-otf-checkpoint`, and ablation flags), alongside invalid inputs (`--veran-otf-checkpoint` pointing to a `pixel_softmax` checkpoint, or `--long-psf-dir` with wrong `sample_kind`, mismatched `run_id`, mismatched field grid, or invalid `n_frames`)
- **WHEN** `ultimate-project psfr probes` executes on valid inputs (with a dict-access proxy tracking keys read by `digital_paper.py`) versus each invalid checkpoint/reference input
- **THEN** invalid `--veran-otf-checkpoint` and mismatched `--long-psf-dir` inputs raise `ValueError`, valid runs emit a `< 100 MB` `probe_bundle/` whose exported `.npz` keys across `fig01`..`fig08` match the set of keys read by `render_paper_suite` and `export_web_companion_bundle` bidirectionally in both `--demo` and checkpoint modes, store all linear PSF stamps in `float32`, accumulate `O(1)` window stacks matching `--long-psf-dir` (`L1 <= 1e-5`), maintain `fig04` `(0, 0, 1250 nm)` continuity (`atol=1e-5`), and resolve companion `.history.jsonl`/`.probes/` waterfalls

### Requirement: Journal-native multi-figure static and video rendering
`psfr render-paper` SHALL render all 8 **PSF-Reconstruction Transformer** figures (`fig01` through `fig08`) on CPU from `probe_bundle/` at `7.1 in` (`180 mm`) width as 300 DPI `.pdf` (`Type 42`) and `.png` twins plus even-pixel 20 fps `yuv420p` H.264 `.mp4` movies with tested default `max_video_frames=None` pacing (and `.webp` -> `.gif` animated fallback), explicit `D = 7.92223 m` units, locked colors, and `"PREVIEW DATA"` iff `is_preview=true`.

#### Scenario: Seven-figure physical accuracy, dimensions, even-pixel video geometry, and fallback
- **GIVEN** a `probe_bundle/` generated in `--demo` or checkpoint mode
- **WHEN** `ultimate-project psfr render-paper` runs both with capped `--max-video-frames` and default uncapped `max_video_frames=None` pacing, with `imageio-ffmpeg` available, with `imageio-ffmpeg` blocked (`.webp` fallback), and with both `imageio-ffmpeg` blocked and WebP animation saving forced to fail (`.gif` fallback)
- **THEN** all 8 figures (`fig01_exposure_cinema`..`fig08_polychromatic_filter_otf`) emit `2130 px`-wide (`300 DPI`, `7.1 in`) `.pdf` (`Type 42`) and `.png` twins plus even-dimension `20 fps` `.mp4` movies (or `.webp` when `imageio-ffmpeg` is absent, falling back cleanly to non-empty multi-frame `.gif` when WebP save fails), default `max_video_frames=None` executes `_fig01_pace`, `_fig05_pace`, and end-frame hold pacing without index errors, every figure labels the model **PSF-Reconstruction Transformer** with explicit units (`nm` OPD, `electrons` at `700 nm`, `rad` at `1250 nm`, `arcsec`, `mas`, `lam/D`, `dex`, `u/(D/lam)`), locks `fig04` y-limits and `fig07` passband MTF bounds, and displays `"PREVIEW DATA"` iff `is_preview == true`

### Requirement: Interactive digital paper web companion delivery
The standalone Vite + Vue 3 web companion in `paper_companion/` SHALL consume compact `allow_nan=False`-validated JSON and PNG/WebP assets exported by `psfr render-paper` (in both `--demo` and checkpoint modes) to present a scrollable interactive article on the **PSF-Reconstruction Transformer**, providing `Light Editorial <-> Dark Observatory` theming, `"PREVIEW DATA"` surfacing when `is_preview=true`, and interactive controls across all 8 figures.

#### Scenario: Production Vite build and interactive 7-figure companion asset contract
- **GIVEN** companion JSON and image assets exported by `psfr render-paper --companion-dir` from both a `--demo` `probe_bundle/` and a single-checkpoint `probe_bundle/` (whose `.npz` files carry intentional `NaN` sentinels for omitted optional ablations), plus a synthetic payload containing an un-sanitized `NaN` float
- **WHEN** `export_web_companion_bundle` serializes `companion_manifest.json` and `fig01.json`..`fig08.json` with `allow_nan=False` and `npm run build` executes inside `paper_companion/` (when present)
- **THEN** both `--demo` and checkpoint exports serialize strictly valid RFC 8259 JSON (`0` `NaN`/`Infinity` tokens under `json.loads(..., parse_constant=reject)`), any un-sanitized `NaN`/`Infinity` float fails fast with `ValueError` at export time, and when `paper_companion/` is present `npm run build` exits `0`
