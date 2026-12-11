# TODO

## `psfr eval` Throughput & I/O

- [x] **Add background tar/exposure prefetching (`--num-workers`) to `psfr eval`** (`src/ultimate_project/evaluation/psfr_eval.py`, `src/ultimate_project/cli.py`):
  - Replace the single-threaded per-exposure read loop in `run_psfr_eval` with background worker prefetching (matching `psfr train` / `psfr pretrain`) so sequential Lustre tar decompression (`residual_phase.npy`, `shwfs_frames.npy`, `psf_j.npy`, `psf_k.npy`, `dm` telemetry) overlaps GPU inference and propagation instead of stalling each rank on disk I/O across 3,000-window splits.
  - Add periodic rank-0 progress and ETA logging (`[psfr eval] window k/N (XX.X%) | elapsed ... | ETA ...`, flushed to stdout) inside `run_psfr_eval` so Slurm logs show live evaluation progress.
  - Also consider moving `float64` stamp radial/MTF/centroid reductions in `evaluate_psf_stamp_batch` onto GPU `float64` (and/or Chebyshev polychromatic OTF interpolation for `gt_poly_np`) while preserving exact `float64` numerical parity.
