# closedloop-psf-reconstructors Spec Delta

## ADDED Requirements

### Requirement: Default-on monotonic training history and WSD probe snapshots
Closed-loop `psfr pretrain` and `psfr train` SHALL write one rank-0 JSONL line per update in `<stem>.history.jsonl` (`global_step`, `epoch`, `lr`, `Muon`/`AdamW` norms, losses, post-step `LayerScale` RMS, epoch validation) retaining strictly `global_step < start_global_step` on `--resume`/`--branch-from`, and SHALL write `< 25 MB` total (`<= 1 MB`/file) post-step `<stem>.probes/` snapshots iff `--val-manifest` or `--probe-exposure` is given and `--no-probes` is false.

#### Scenario: Monotonic history retention and parent non-mutation across resume and branch-from
- **GIVEN** a supervised `psfr train` run on `SPECULA` exposures (`[B, T, 224, 224]` `electrons` at `700 nm`, `[B, T, 702]` `1`-step delayed DM commands in `nm` RMS wavefront OPD, `residual_phase` in `rad` at `1250 nm`, and `128 x 128` J/K stamps) with `--val-manifest` under `--schedule wsd` producing `<stem>.pt`, `<stem>.stable.pt`, `<stem>.history.jsonl`, and `<stem>.probes/`
- **WHEN** an interrupted run resumes via `--resume` and a second run branches via `--branch-from <stem>.stable.pt` (`--consistency-weight 0.1`) into `<branch>.pt`
- **THEN** `<stem>.history.jsonl` and `<branch>.history.jsonl` retain strictly records with `global_step < start_global_step` before appending new post-step updates (`epoch` validation folded onto epoch-closing updates) so every JSONL line has a unique strictly increasing `global_step` (`0, 1, ...`), post-step `LayerScale` RMS and `step_{s:06d}.npz` reflect weights immediately after update `s`, `<stem>.history.jsonl` and `<stem>.probes/` remain unmodified by `--branch-from`, and total `<stem>.probes/` size is `< 25 MB` (`<= 1 MB` per snapshot)

#### Scenario: WSD-aware probe cadence and CLI probe overrides
- **GIVEN** `psfr train` and `psfr pretrain` invocations across miniature `SPECULA` manifests
- **WHEN** training runs without `--val-manifest`/`--probe-exposure`, with `--val-manifest`, with `--probe-exposure <dir>`, and with `--val-manifest --no-probes`
- **THEN** omitting both `--val-manifest` and `--probe-exposure` (or passing `--no-probes`) writes zero `.probes/` files while still writing `<stem>.history.jsonl`, whereas `--val-manifest` probes `val_records[0]` (and `--probe-exposure <dir>` probes `<dir>`) across log-spaced warmup, sparse plateau, and dense WSD `1 - sqrt(t)` cooldown steps (`psfr train` saving `lam/D` `dex`, `u/(D/lam)` MTF, and `float16` phase/PSF slices; `psfr pretrain` saving `float16` `sinh`-inverted `electrons` spots, `702`-mode DM `nm` OPD slices, and masked MSEs)

### Requirement: Memory-bounded query-sliced probe bundle export
The `psfr probes` workflow SHALL export a `< 100 MB` `probe_bundle/` on `cpu`, `mps`, or `cuda` without FFmpeg or Node in `--demo` or checkpoint mode, stacking `run_id`-matched `0.2 s` windows (`--max-stack-windows`, `--long-psf-dir`) in `O(1)` memory per window while extracting `float32` query-sliced cross-attention (`<= 32` PSF queries, `<= 8` phase tiles), `omega` register maps, and top-3 PCA RGB tokens without `[heads, N_all, N_all]` allocation.

#### Scenario: Exact float32 query-sliced attention parity without full-exposure matrix materialization
- **GIVEN** a **PSF-Reconstruction Transformer** (`encoder_pairs >= 1`) on an exposure with `T` frames, `A` illuminated subapertures (`32 x 32` grid on `D = 7.92223 m`), and `12` DM command tokens per frame (`702` modes in `nm` RMS wavefront OPD)
- **WHEN** query-sliced attention extraction runs for `N_sel <= 32` `(x_arcsec, y_arcsec, wavelength_nm)` PSF queries (`±10.5 arcsec`, `1250..2200 nm`), `N_sel <= 8` `8 x 8` pupil-tile phase queries, and up to `min(3, encoder_pairs)` register stages (`(2, 6, 10)` at `encoder_pairs = 12`)
- **THEN** extracted `float32` query-row probabilities `softmax((q_sel @ k.transpose(-2, -1)) / sqrt(head_dim))` sum to `1.0` (`atol=1e-6`), match row slices of dense reference attention on miniature `T` within `rtol=1e-5, atol=1e-6`, produce `[S_reg, heads, 4*T, 4*T]` (`400 x 400` at `T = 100`) register maps, and never allocate `[heads, N_all, N_all]`

#### Scenario: Demo preview seeding, O(1) multi-window long-exposure stacking, and progressive ablation export
- **GIVEN** either `--demo` mode (`50 x 0.2 s = 10.0 s` windows seeded from read-only `presentation/data/specula_insets.npz` when present or synthetic fallback) or checkpoint mode with one primary `--checkpoint`, `W >= 1` consecutive `run_id`-matched `0.2 s` windows (up to `--max-stack-windows`, default `50`), and optional `--long-psf-dir`, `--omega-checkpoint`, `--zero-dm-checkpoint`, `--pretrainer-checkpoint`, `--mse-run`, `--consistency-run`, and `--eval-metrics`
- **WHEN** `ultimate-project psfr probes` executes on `cpu`
- **THEN** total `probe_bundle/` size is `< 100 MB` with zero unread `.npz` keys, multi-window stacking accumulates frame-weighted `I_hat_{1:k} = sum(N_w * I_hat_w) / sum(N_w)` sequentially in `O(1)` memory per window (matching `--long-psf-dir` `sample_kind="long_psf"` stamps when all `W` windows of that `run_id` are stacked), `--demo` sets `bundle_manifest.json["is_preview"] == true` with `0.2 -> 10.0 s` stacked telemetry/PSFs, single-checkpoint mode succeeds without optional checkpoints while recording `has_pretrained_readout == false`, and supplying optional ablation paths populates comparative arrays cleanly

### Requirement: Journal-native multi-figure static and video rendering
The `psfr render-paper` workflow SHALL render all 7 **PSF-Reconstruction Transformer** figures on CPU from `probe_bundle/` at `7.1 in` (`180 mm`) width as 300 DPI `.pdf` and `.png` twins plus even-pixel 20 fps `yuv420p` H.264 `.mp4` movies (with `.webp`/`.gif` fallback), preserving `D = 7.92223 m` optical scales, explicit physical units, locked editorial colors, and a `PREVIEW DATA` badge when `is_preview=true`.

#### Scenario: Seven-figure physical accuracy, dimensions, even-pixel video geometry, and fallback
- **GIVEN** a `probe_bundle/` generated in `--demo` or checkpoint mode
- **WHEN** `ultimate-project psfr render-paper` runs with `imageio-ffmpeg` available and when `imageio-ffmpeg` is unavailable
- **THEN** all 7 figure stems (`fig01_exposure_cinema` through `fig07_wsd_frequency_waterfall`) emit `7.1 in`-wide (`2130 px` at `300 DPI`) `.pdf` (`Type 42` fonts) and `.png` twins plus even-dimension (`W % 2 == 0, H % 2 == 0`) `20 fps` `.mp4` animations (or `.webp`/`.gif` fallback without `imageio-ffmpeg`), every figure calls the neural model **PSF-Reconstruction Transformer** (never calling the model `SPECULA`), labels DM commands in `nm` RMS wavefront OPD, SHWFS in `electrons` at `700 nm`, phase in `rad` at `1250 nm`, and angles/frequencies in `arcsec`, `mas`, `lam/D`, `dex`, and `u/(D/lam)`, displays `"PREVIEW DATA"` iff `is_preview == true` (and `"UNTRAINED READOUT"` in `fig06` when `not is_preview and not has_pretrained_readout`), renders two-timescale `0.2 s` micro-window + `0.2 -> 10.0 s` (`W`-window) macro-stacking convergence in `fig01_exposure_cinema`, verifies `core <= 2.44 lam/D`, `ao_control <= 16 lam/D`, `super_nyquist_wings > 16 lam/D`, and `MTF == 0` for `u > D / lambda`, and recovers cumulative `0.2 -> 10.0 s` `Δmag = 4.5` (`flux ratio = 10^(-1.8)`) companion `SNR(T)` improvement in `fig05_science_subtraction`

### Requirement: Interactive digital paper web companion delivery
The standalone Vite + Vue 3 web companion in `paper_companion/` SHALL consume compact JSON and PNG/WebP assets exported by `psfr render-paper` to present a scrollable interactive article on the **PSF-Reconstruction Transformer** (never naming the model `SPECULA`), providing a `Light Editorial <-> Dark Observatory` theme toggle, a `PREVIEW DATA` badge when `is_preview=true`, and interactive controls across all 7 closed-loop adaptive-optics visualizations.

#### Scenario: Production Vite build and interactive 7-figure companion asset contract
- **GIVEN** companion JSON and image assets exported by `psfr render-paper --companion-dir` into `paper_companion/public/bundle`
- **WHEN** `npm run build` executes inside `paper_companion/`
- **THEN** the production bundle compiles with exit code `0`, exposes interactive controls for all 7 figures (`0.2 s` micro-window + `0.2 -> 10.0 s` macro-stack scrubbers and `Phase Decoder Q->S` 2D-RoPE explorer in Fig. 1, Core/Wing + `run_id` whisker explorer, PCA pair & `Ω` stage explorer, continuous `(x, y, λ)` FoV raycast across `±10.5 arcsec` and `1250..2200 nm`, `0.2 -> 10.0 s` integration scrubber + curtain/blink crowded-field `Δmag = 4.5` companion comparator in Fig. 5, MultiMAE `75%` spot + `100%` DM dropout toggle, and scrubbable WSD waterfall), switches cleanly between Light Editorial and Dark Observatory themes, and surfaces `"PREVIEW DATA"` when `is_preview == true`
