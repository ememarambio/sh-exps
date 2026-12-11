# Design

## Context

See `proposal.md` for motivation and scope. On Subaru/ULTIMATE (`D = 7.92223 m`, `32 x 32` SHWFS subapertures at `700 nm`, `256 x 256` calibrated pupil, `128 x 128` focal stamps at `0.5 * lambda / D` = `16.27 mas/px` in J at `1250 nm` and `28.64 mas/px` in K at `2200 nm`), `psfr index` already indexes `train.csv`, `val.csv`, and `test.csv` into `obs_stats_and_offsets.npz` with exact byte offsets (`TarArraySlice`) inside uncompressed POSIX `.tar` shards. However, `run_psfr_eval` (`src/ultimate_project/evaluation/psfr_eval.py`) still executes:
1. A synchronous `num_workers = 0` per-exposure Python loop calling five independent reader helpers (`_load_eval_stamps_and_phase`, `exposure_bands_nm`, `resolve_exposure_pixel_scales_mas`, `exposure_frames`, `exposure_readings`) that open, `np.memmap`, fault in, and close the `.tar` shard `14` times per window (`42,000` Lustre MDS RPCs across `3,000` windows, parsing `meta.json` 3x and reading `time_ticks.npy` 2x per window).
2. Host-only CPU NumPy `float64` reductions inside `evaluate_psf_stamp_batch` across `2,050` model J/K stamps plus `2,050` `--baseline-cache` stamps per window (`~8.2 s/window` locally, dominated by up to 64 iterations of 2D Gaussian-weighted centroid refinement and `8,210` `128 x 128` `complex128` 2D FFTs).
3. Un-interpolated `M`-slice `integrated_polychromatic_on_axis_psf(..., use_chebyshev=False)` ground-truth `gt_poly_np` propagation and silent stdout until final `summary.json` serialization.

Existing invariants that MUST hold unchanged:
- `VeranFieldPSFDecoder` (`--psf-head veran_otf`) and `FieldPSFDecoder` (`--psf-head pixel_softmax`) forward contracts (`otf_frame_chunk`, hoisted `K/V`, `query_chunk` splitting inside `_sdpa_backend_context` + `bfloat16` autocast) remain untouched.
- `evaluate_psf_stamp_batch` continues to run strictly outside AMP autocast, accept `torch.Tensor | np.ndarray` (`float32` or `float64`), and return a `dict[str, Any]` of `np.float64` arrays (or Python `float` scalars for single-stamp `2D` inputs).

## Goals / Non-Goals

**Goals:**
- Overlap Lustre zero-untar `.tar` window I/O with GPU inference via `SpeculaEvalDataset` + `SpeculaDataLoader` (`--num-workers`, zero `/dev/shm` worker allocations, main-process CUDA `pin_memory`) while cutting per-window `.tar` `open()` calls from `14` to `1` via single-FD sequential `readinto`.
- Execute all `evaluate_psf_stamp_batch` reductions in IEEE-754 `torch.float64` on `cuda` (with automatic CPU `torch.float64` execution on `cpu` and `mps`) matching NumPy `float64` within `rtol=1e-12, atol=1e-12`.
- Use `O(P)` De-Tilted Chebyshev coherent OTF streaming (`use_chebyshev=True`) for `gt_poly_np` in `run_psfr_eval` and emit periodic flushed rank-0 progress/ETA stdout lines.

**Non-Goals:**
- Modifying `PSFReconstructionTransformer`, `VeranFieldPSFDecoder`, `FieldPSFDecoder`, or saved `.pt` checkpoint / `obs_stats_and_offsets.npz` / `summary.json` / `metrics.npz` schemas.
- Precomputing `4 TB` of `mean_psf_stamps` pixel bodies during `psfr index` (`--baseline-cache` already caches the DDP-reduced `float64` baseline in a single `.npz`).
- Running stamp evaluation reductions in `float32` or `bfloat16` (rejected due to 6-decade Subaru PSF halo dynamic range).

## Decisions

### 1. Single-FD Sequential `.tar` Bulk Reads + `SpeculaEvalDataset` over `/dev/shm`-Free `SpeculaDataLoader`

**Decision:**
- In `_read_tar_npy` (`src/ultimate_project/data/specula.py`), accept an optional already-open `fh: BinaryIO | None = None` handle and add a direct sequential binary read fast-path whenever `indices is None` and `item_dtype` is native/little-endian C-contiguous: allocate `buf = np.empty(slice_info.shape, dtype=item_dtype)`, `fh.seek(slice_info.offset)`, and call `fh.readinto(memoryview(buf).cast("B"))` (verifying `n_read == slice_info.size`), casting to `target_dtype` with `copy=False` when `target_dtype != item_dtype`. Retain `np.memmap` when `indices is not None` (sub-indexed `16`-field `psfr train` slices).
- Add a top-level spawn-picklable `SpeculaEvalDataset(torch.utils.data.Dataset[dict[str, Any]])` in `src/ultimate_project/data/specula.py` parameterized by `records` (plus per-rank `indices = range(rank, len(eval_records), world_size)`), `pupil_np`, `include_model_inputs: bool`, `telemetry_names`, `modes`, `cadence_s`, `command_delay_steps`, `command_mode`, `pupil_diameter_px`, `fft_size`, `diameter_m`, and `flux_atol`.
- For each window `ref = coerce_exposure_ref(exp_dir)`:
  - When `ref.kind == "tar"`, open `ref.tar_path.open("rb")` **once** in a `with` block and pass that `fh` to read `meta.json` once, `time_ticks.npy` once (shared between SHWFS frame cadence verification and `dm_command_time_ticks.npy` `delay_steps` lag verification), `pupil.npy` (using `idx_data["raw"]["pupil"]` when backed by `obs_stats_and_offsets.npz`, or reading from `fh` otherwise), `field_ids.npy`, `field_xy_arcsec.npy`, `residual_phase.npy` (`float32`), `psf_j.npy` & `psf_k.npy` (normalized by `n_frames` in `float64` into `true_stamps [N_fields, 2, S, S]`), `(bands_nm, j_mas, k_mas)`, and—when `include_model_inputs=True`—`shwfs_frames.npy` (`[1, T, H, W]` `float32`), `dm_commands.npy` (`[1, T, modes]` `float32`, zeroed when `command_mode == "zero"`), and auxiliary `.npz` telemetry blobs.
  - Wrap `SpeculaEvalDataset` in `build_specula_dataloader(..., num_workers=args.num_workers, device=device)`. Because `SpeculaDataLoader` already wraps datasets in `_WorkerNumpyBridgeDataset` (`num_workers > 0`, serializing NumPy arrays over standard pipe IPC with zero worker `shm_open` calls and pinning converted CPU tensors in the main process when `device.type == "cuda"`), background workers prefetch `2 * num_workers` windows (`~1.1 GB`/rank at default `num_workers = 2` on CUDA) without exhausting `/dev/shm` inside Apptainer on CfCA nodes.

**Alternatives considered:**
- *Wrapping the existing 5 helper calls inside `DataLoader` without single-FD consolidation*: Overlaps I/O with GPU compute, but still hammers the shared Lustre MDS with `14 * 3,000 = 42,000` `open()`/`close()` RPCs and `4 KB` `mmap` page faults across worker processes.
- *Thread-based `ThreadPoolExecutor` inside `run_psfr_eval`*: Contends on the Python GIL during `float64` `normalize_psf_stamps` and `json.loads` while diverging from `psfr train` / `psfr pretrain`'s tested `SpeculaDataLoader` + `resolve_specula_num_workers` architecture.

### 2. Device-Native IEEE `torch.float64` `evaluate_psf_stamp_batch` with MPS->CPU `float64` Fallback

**Decision:**
- Add optional keyword `device: torch.device | str | None = None` to `evaluate_psf_stamp_batch` (and `compute_stamp_wing_and_mtf_metrics`). Resolve `compute_device` as:
  1. `torch.device(device)` if `device is not None`,
  2. else `pred_stamps.device` if `torch.is_tensor(pred_stamps)` and `pred_stamps.device.type == "cuda"`,
  3. else `target_stamps.device` if `torch.is_tensor(target_stamps)` and `target_stamps.device.type == "cuda"`,
  4. else `torch.device("cpu")`,
  mapping `req_dev.type == "mps"` to `torch.device("cpu")` because MPS lacks IEEE `float64`.
- Execute the entire chunk loop under `with torch.no_grad(), torch.amp.autocast(compute_device.type, enabled=False):` in `torch.float64`:
  - **Physical & numerical conditioning**: Subaru AO PSFs span 6 decades from the `<= 2.44 lam/D` diffraction core (`~10^-1` peak pixel fraction) through the `2.44..16.0 lam/D` DM control zone out to `> 16.0 lam/D` super-Nyquist fitting-error halos (`~10^-7..10^-8`). Retaining full 53-bit `torch.float64` throughout flux sums, unit-flux normalization (`eps = 1e-12`), `10 * eps = 1e-11` annular significance masking (`RADIAL_SIGNIFICANCE_FACTOR`), Hellinger densities `0.5 * (sqrt(p + eps) - sqrt(q + eps))^2`, iterative Gaussian-core centroid refinement (`sigma = 2.44 lam/D`, `max_iters = 64`, `tol_px = 1e-13`), inscribed outer-wing quadrupole ellipticity `(e1, e2, r2)` (`(1 - 1e-12)` border margin), and 2D `complex128` `torch.fft.fft2` + `fftshift` MTF projection (`mtf_eps = 1e-6`) guarantees exact parity with NumPy `float64` down to `~1e-15..1e-13` IEEE rounding.
  - **Cached device geometry**: Maintain a thread-safe bounded cache mapping `(id(geom), compute_device)` (guarded by `weakref.ref(geom)`) to pre-uploaded `torch.float64` / `torch.bool` tensors (`xs_px`, `ys_px`, `radial_proj`, `mtf_proj`, `mask_core`, `mask_ao`, `mask_wings`, `mtf_passband_mask`, `beyond_cutoff_mask`, `zone_col_masks`) so `1,500` windows per rank reuse device-resident `[16384, B_rad]` and `[16384, B_mtf]` matrices without host-to-device reallocation.
  - **Eliminating host round-trips in `run_psfr_eval`**: Keep `psf_pred_t` (`[2 * N_fields, S, S]`, `torch.float32` on `device`), per-window `true_stamps_t` (`[2 * N_fields, S, S]`, `torch.float64` on `metric_device`, uploaded once per window with `non_blocking=True` and shared across `model_psf`, `baseline_psf`, and `gt_prop`), and static `baseline_stamps_t` (`[2 * N_fields, S, S]`, `torch.float64` uploaded once before the window loop) on `metric_device`. Only copy `psf_pred_t` and `phase_pred_t` to host `.npz` buffers when `save_predictions=True` (still passing `phase_pred_t` to `evaluate_phase_window`).

**Alternatives considered:**
- *Running `evaluate_psf_stamp_batch` in GPU `float32`*: Loses precision below `~10^-7` in outer halo `radial_dex_super_nyquist_wings` and stalls `tol_px = 1e-13` adaptive centroid convergence; unnecessary on A100 GPUs which provide dedicated 1:2 hardware FP64 (`< 30 ms` per `2,050` stamps vs `4.1 s` on CPU).
- *Changing `evaluate_psf_stamp_batch` to return GPU `torch.Tensor`s*: Breaks existing callers and unit tests (`compute_stamp_wing_and_mtf_metrics`, `_pack_exposure_psf_metrics`, and spy assertions in `tests/test_closedloop_psf.py` checking `np.float64` return dtypes). Transferring only the reduced `[2050]` scalars and `[2050, B]` 1D curves (`< 1.5 MB`/window vs `268 MB`/window of 2D stamps) back to NumPy costs `< 0.1 ms`.

### 3. `O(P)` Streamed Chebyshev Ground-Truth Polychromatic Propagation (`gt_poly_np`)

**Decision:**
- Call `integrated_polychromatic_on_axis_psf(phase_gt_poly_t, pupil_poly_t, filt, cfg, use_chebyshev=True)` at the on-axis polychromatic benchmark block in `run_psfr_eval`.
- Physical & numerical rationale: `integrated_polychromatic_on_axis_psf` already factorizes exposure-mean pupil tip-tilt $\bar{\mathbf{g}}\cdot\mathbf{r}$ out of `phase_gt_poly_t` (`fit_exposure_mean_tilt`), evaluates the smooth residual coherent OTF $\widetilde{R}_{\text{coh}}[\boldsymbol{\ell}; s_m]$ at pure-CPU batch-invariant $P = \min(M, \max(3, \lceil 2.5 + 25.0\,\Delta s\rceil))$ Chebyshev nodes in inverse wavelength $s_m = \lambda_{\text{ref}} / \lambda_m$ ($P = 5..6$ across broadband IRCS `J/H/Ks`, exact $M$-slice evaluation whenever $M \le 3$), and folds both chromatic tilt shifts and Maunakea Ciddor DAR shifts into the 24-bit IEEE `float32` Separable Matrix DTFT. Measured discrepancy against `use_chebyshev=False` on `11`-slice `J/H/Ks` is `<= 3e-8` (`float32` machine epsilon), while `300+`-slice lab Tokunaga/SVO `--filter-curve` tables speed up by `30-50x` in `O(P)` memory.

**Alternatives considered:**
- *Keeping `use_chebyshev=False` by default in `psfr eval`*: Performs `M * T` `512 x 512` 2D FFTs per filter (`30,000` FFTs/window for a single `300`-wavelength `--filter-curve` CSV) for zero measurable accuracy gain beyond `float32` roundoff.

### 4. Periodic Rank-0 Progress/ETA Logging & DDP Collective Error Safety

**Decision:**
- Track `t_eval_start = time.perf_counter()` before iterating the per-rank evaluation `DataLoader` (`total_local = len(eval_dataset)`). After completing local window `done_local` (`1`-based), on `main_process` (`rank == 0`) emit a flushed stdout line whenever `done_local == 1`, `done_local % log_every == 0`, or `done_local == total_local`, with `log_every = max(1, min(25, total_local // 20))`:
  `[psfr eval] window {done_local}/{total_local} ({100.0 * done_local / total_local:.1f}%) | elapsed {elapsed_s} | ETA {eta_s}` (appending `| global ~{min(done_local * world_size, total_global)}/{total_global}` when `world_size > 1`), formatting durations concisely as `XhYmZs` / `YmZs` / `Z.Zs`.
- Wrap the per-rank evaluation loop in `try ... except Exception as exc:` and synchronize `local_err: str | None` via `dist.all_gather_object` across `world_size` before `dist.all_gather_object(gathered_lists, local_results)`, raising `ValueError(first_err)` on all ranks if any rank failed.

**Alternatives considered:**
- *Logging to `stderr` instead of `stdout`*: `TODO.md` explicitly requests flushing `[psfr eval] window k/N ...` to `stdout`, and all repository `psfr eval` callers/tests read `output_dir / "summary.json"` rather than parsing `stdout` as raw JSON.
- *Logging every single window (`log_every = 1`)*: Emits `1,500` lines on `3,000`-window 2-GPU jobs; capping `log_every` at `25` yields ~`60` evenly spaced updates (~every `3-5 s` on A100) while still logging window `1` immediately so Slurm logs confirm healthy startup within seconds.

## Risks / Trade-offs

- **[Risk] Worker host RAM growth when prefetching `float64` `[1025, 2, 128, 128]` `true_stamps` (`268.4 MB`/window)** → Mitigation: `SpeculaDataLoader` uses `batch_size = 1` and `prefetch_factor = 2`, bounding in-flight host buffers at `num_workers = 2` to `~4 * 315 MB ≈ 1.26 GB` per rank (`~2.5 GB` on 2-GPU CfCA nodes with `>= 256 GB` system RAM) with zero `/dev/shm` tmpfs usage; users on memory-constrained workstations can pass `--num-workers 0`.
- **[Risk] CUDA VRAM spike if all `2,050` stamps were evaluated in a single unchunked `torch.float64` FFT/centroid batch alongside the loaded `PSFReconstructionTransformer`** → Mitigation: Keep `evaluate_psf_stamp_batch`'s existing `chunk_size = 256` loop (`[256, 128, 128]` `complex128` = `67 MB` transient workspace, `< 200 MB` peak FP64 buffer on top of inference VRAM) while keeping the `[2050, 128, 128]` input stamps (`268 MB` `float64` + `134 MB` `float32`) well under A100-40GB's ~`35+ GiB` free inference headroom.
- **[Risk] Subtle `float64` reduction divergence between CPU and CUDA** → Mitigation: Disable AMP autocast (`enabled=False`), preserve identical `eps = 1e-12`, `mtf_eps = 1e-6`, `tol_px = 1e-13`, and `(1 - 1e-12)` inscribed radius formulas in `torch.float64`, and enforce `rtol=1e-12, atol=1e-12` parity against a pure NumPy `float64` reference across `cpu`, `mps`, and `cuda` in `pytest`.
