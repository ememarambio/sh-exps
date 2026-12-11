# Proposal

## Why

Evaluating a trained closed-loop wide-field PSF reconstructor (including the new 100% CNN-free `--psf-head veran_otf` Bayesian OTF + Separable Matrix DTFT decoder) across held-out `3,000`-window SPECULA splits (`60` observations x `50` `0.2 s` windows, `1,025` J/K fields + broadband `J/H/Ks` polychromatic filters per window) via `ultimate-project psfr eval` is currently bottlenecked by three sequential stalls and zero live Slurm progress visibility: (1) CPU NumPy `float64` reductions inside `evaluate_psf_stamp_batch` (`~8.2 s/window` across `4,100` `[128, 128]` model + baseline stamps, burning `3.5-5+ hours` per `1,500`-window DDP rank while GPUs sit idle), (2) single-threaded `num_workers=0` `.tar` reads opening and closing the same Lustre shard `14` times per window (`42,000` MDS `open()`/`close()` RPCs and `4 KB` `mmap` page-fault copies for `~201 MB`/window of full-array slices), and (3) exact `M`-wavelength FFT loops (`use_chebyshev=False`) for `gt_poly_np` alongside completely silent stdout until `summary.json` finishes hours later. Eliminating CPU stamp-reduction stalls via device-native `torch.float64`, overlapping single-FD sequential zero-untar `.tar` reads via `SpeculaDataLoader` (`--num-workers`), enabling `O(P)` Chebyshev `gt_poly_np` synthesis, and streaming periodic rank-0 ETA logs makes full `3,000`-window `veran_otf` and `pixel_softmax` cluster evaluations fast, observable, and numerically identical.

## What Changes

- **Single-FD Zero-Untar `.tar` Bulk Slicing & Multi-Worker `SpeculaEvalDataset` Prefetching (`src/ultimate_project/data/specula.py`, `src/ultimate_project/data/__init__.py`, `src/ultimate_project/evaluation/psfr_eval.py`, `src/ultimate_project/cli.py`)**:
  - Add `--num-workers` (`type=int, default=None`, resolved via `resolve_specula_num_workers` to `2` on `cuda` with main-process `pin_memory=True` and `0` on `cpu`/`mps`, rejecting negative integers) to `psfr eval` (`cli.py` and `run_psfr_eval`), matching `psfr pretrain`, `psfr train`, `psfr lr-range`, and `psfr sobol-sweep`.
  - Use direct sequential binary reads (`fh.seek(offset)` + `fh.readinto`) instead of transient `np.memmap` page-faulting whenever `_read_tar_npy` reads an unindexed full array (`indices is None`, preserving `np.memmap` for sub-indexed `psfr train` field slices and unaligned byte-offset safety), and introduce a spawn-picklable `SpeculaEvalDataset` (`data/specula.py`) that opens an indexed `.tar` shard **once per window** to read and validate `meta.json`, `time_ticks.npy`, `dm_command_time_ticks.npy`, `field_ids.npy`, `field_xy_arcsec.npy`, `residual_phase.npy`, `psf_j.npy`, `psf_k.npy`, and (when evaluating a model checkpoint) `shwfs_frames.npy`, `dm_commands.npy`, and optional auxiliary `telemetry` blobs without redundant `meta.json` (`3x -> 1x`) or `time_ticks.npy` (`2x -> 1x`) reads.
  - Drive `run_psfr_eval`'s per-rank shard `eval_records[rank::world_size]` through `build_specula_dataloader` (`SpeculaDataLoader` + `_WorkerNumpyBridgeDataset`, zero `/dev/shm` `shm_open` allocations) with DDP `all_gather_object` error propagation before result collection so single-shard validation failures never deadlock multi-GPU collectives.
- **Device-Native `torch.float64` `evaluate_psf_stamp_batch` & Chebyshev `gt_poly_np` Parity (`src/ultimate_project/evaluation/psfr_eval.py`)**:
  - Port `evaluate_psf_stamp_batch` (and its helpers `_adaptive_gaussian_centroids_batch`, `_inscribed_wing_r2_max`, `_quadrupole_moments_batch`) from CPU-only NumPy loops to chunked `torch.float64` execution on `cuda` when `device` (or input stamp tensors) resides on CUDA, falling back automatically to CPU `torch.float64` on `cpu` and `mps` (since Apple MPS lacks hardware `float64`), with AMP autocast explicitly disabled and cached per-`(StampGridGeometry, device)` `torch.float64` projection tensors (`radial_proj`, `mtf_proj`, zone masks, pixel coordinates).
  - Preserve the exact public signature (adding only optional keyword `device: torch.device | str | None = None`), input acceptance (`torch.Tensor | np.ndarray`), NumPy `float64` / scalar `float` return schema, and IEEE-754 `float64` numerical parity (`atol <= 1e-12`), while keeping decoded `psf_pred` (`float32`), `true_stamps` (`float64`), and `baseline_stamps` (`float64`, uploaded once per rank) on the reduction device during `run_psfr_eval` to avoid redundant `134-268 MB`/window host round-trips when `--save-predictions` is false.
  - Enable `use_chebyshev=True` on `integrated_polychromatic_on_axis_psf` for ground-truth zero-shot broadband/narrowband `gt_poly_np` synthesis in `run_psfr_eval`, matching `VeranFieldPSFDecoder.query_filter_psf`'s `O(P)` De-Tilted Chebyshev coherent OTF streaming within `float32` optical tolerance (`atol <= 1e-5`, Hellinger `< 1e-6`).
- **Periodic Rank-0 Progress & ETA Logging (`src/ultimate_project/evaluation/psfr_eval.py`, `docs/specula-training-recipe.md`, `TODO.md`)**:
  - Emit periodic rank-0 progress lines (`[psfr eval] window k/N (XX.X%) | elapsed ... | ETA ...`, `flush=True` to `stdout`) on window `1`, every `log_every` windows, and the final local window `N` inside `run_psfr_eval` (without printing on non-zero DDP ranks), update `docs/specula-training-recipe.md` to document `--num-workers` and live progress logging on `psfr eval`, and check off the completed item in `TODO.md` when applied.
  - No breaking changes to checkpoint formats (`.pt`), `summary.json`, `metrics.npz`, `predictions/*.npz`, or existing CLI defaults.

## Capabilities

### New Capabilities

<!-- None: extends existing closed-loop PSF evaluation, data loading, and CLI capabilities -->

### Modified Capabilities

- `closedloop-psf-reconstructors`: Extend `psfr eval` and SPECULA `.tar` loading requirements to cover `--num-workers` `SpeculaDataLoader` prefetching via single-FD sequential byte-offset window reads (`SpeculaEvalDataset`), device-native CUDA/CPU `torch.float64` `evaluate_psf_stamp_batch` reductions with exact `float64` parity (`mps` falling back to CPU `float64`), `use_chebyshev=True` `O(P)` ground-truth polychromatic `gt_poly_np` synthesis, DDP worker error propagation, and periodic rank-0 progress/ETA stdout logging.
- `wavefront-evaluation-and-cli`: Register optional `--num-workers` on `psfr eval` (default `2` on CUDA, `0` on CPU/MPS; rejecting negative values) while preserving lazy optional dependency isolation and untracked/gitignored path non-mutation.

## Impact

- **Code**: `src/ultimate_project/data/specula.py`, `src/ultimate_project/data/__init__.py`, `src/ultimate_project/evaluation/psfr_eval.py`, `src/ultimate_project/cli.py`.
- **Tests**: `tests/test_closedloop_psf.py`, `tests/test_polychromatic_otf.py`, `tests/test_cli.py`.
- **Docs**: `docs/specula-training-recipe.md`, `TODO.md`.
- **Checkpoints & Outputs**: Zero changes to saved `.pt` checkpoint dicts, `obs_stats_and_offsets.npz`, `summary.json`, or `metrics.npz` schemas; existing `pixel_softmax` and `veran_otf` checkpoints evaluate unchanged at `>10x` higher end-to-end throughput on CfCA A100 nodes.
