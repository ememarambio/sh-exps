# Proposal

## Why

Wide-field evaluation in `psfr eval` currently reduces `evaluate_psf_stamp_batch` metrics per individual `0.2 s` (`100`-frame) exposure window—prior to speckle averaging across the `50` contiguous windows of each `10.0 s` (`5,000`-frame) observation `run_id`—and evaluates on-axis broadband OTF fidelity (`veran_otf` and `unified_otf`) against idealized `11`-point top-hat `J/H/Ks` boxes at native `0.5 lambda/D` instead of the real measured Subaru IRCS broadband transmission curves (`J`, `H`, `K'`) at the `20.57 mas/px` IRCS high-resolution camera plate scale used by the `±10.5"` FoV query template. Adding single-pass `run_id`-stacked `10.0 s` wide-field evaluation against `dataset/long_exposures/`, bundled offline Subaru IRCS `J`/`H`/`Kp` (`20.57 mas/px`, `zenith_angle_deg = 0.0`) polychromatic ground-truth evaluation, and `10.0 s` TensorBoard diagnostic figures allows all existing and upcoming NAOJ CfCA `.best.pt` checkpoints to be audited directly at their astronomical `10.0 s` science integration horizon with zero retraining or extra forward passes.

## What Changes

- **Bundled offline Subaru IRCS `J`, `H`, and `Kp` (`K'`) broadband filter curves (`src/ultimate_project/optics/`)**:
  - Embed the official measured laboratory transmission tables for **`Subaru/IRCS.J`** (`~1.25 um`), **`Subaru/IRCS.H`** (`~1.63 um`), and **`Subaru/IRCS.Kp`** (`K'`, `~2.12 um`) in a pure-Python static optical table module (zero external files or runtime network access on offline CfCA Apptainer nodes).
  - Expose `IRCS_20MAS_PIXEL_SCALE_MAS = 20.57`, `IRCS_52MAS_PIXEL_SCALE_MAS = 52.77`, `ircs_j_filter`, `ircs_h_filter`, and `ircs_kp_filter` (defaulting to `pixel_scale_mas=20.57`, `pixel_integration=True`, and `zenith_angle_deg=0.0`), while retaining `canonical_{j,h,ks}_filter` intact for backward compatibility.
- **BREAKING (`polychromatic_on_axis` default filter keys) — Real IRCS `20.57 mas/px` trio on-axis in `psfr eval`**:
  - Switch `psfr eval`'s default `polychromatic_on_axis` filter suite (`veran_otf` and `unified_otf`) from idealized native-scale top-hat `("J", "H", "Ks")` to measured `[("IRCS_J", ...), ("IRCS_H", ...), ("IRCS_Kp", ...), *custom_filters]` at `20.57 mas/px` (`zenith_angle_deg = 0.0`), using `PolychromaticDLReference` pixel-phase-matched references across both `0.2 s` per-window and `10.0 s` `run_id`-stacked evaluations.
- **Single-pass `run_id`-sharded `0.2 s` + `10.0 s` evaluation (`src/ultimate_project/evaluation/psfr_eval.py`, `src/ultimate_project/data/specula.py`)**:
  - Group evaluation manifest records by `run_id` and shard whole `run_id`s across DDP ranks (`O(1)` `~33.5 MB` `float64` accumulator per active `run_id`, sequential `.tar` reads per GPU, zero cross-GPU full-cube `all_reduce`, and sorting `0.2 s` window entries back by `exp_idx` for exact 1-rank vs DDP `0.2 s` parity).
  - Resolve each `run_id`'s `dataset/long_exposures/` (`sample_kind == "long_psf"`, `n_frames = 5,000`) directly from `obs_stats_and_offsets.npz` (`sample_is_long_psf == True` zero-untar byte offsets) or `<dataset_dir>/long_exposures`:
    - Automatically compute `10.0 s` stacked wide-field metrics (`pred_10s` and `mean_psf_baseline` vs `dataset/long_exposures/` monochromatic `1250/2200 nm` stamps, `5,000`-frame piston-free `phase_rms_rad`, and `5,000`-frame stacked on-axis `IRCS_J`/`IRCS_H`/`IRCS_Kp` polychromatic metrics on OTF heads) whenever `dataset/long_exposures/` exists on disk (100% of real SPECULA/CfCA runs, requiring zero Slurm script changes for `EVAL_ONLY=1`).
    - Fail fast (`ValueError`) if only a proper subset of evaluated `run_id`s have `long_exposures/`, if `run_id`/`field_ids`/`field_xy` disagree, or if stacked window frames `sum(n_frames_w)` disagree with `long_exposures` `n_frames`, while skipping `long_exposure_10s` cleanly only when zero `run_id`s in a synthetic unit-test fixture provide `long_exposures/` (with optional `--require-long-exposures` CLI enforcement).
  - Preserve existing top-level `0.2 s` `summary.json` and `metrics.npz` schemas for `psfr probes --eval-metrics` compatibility, while adding `summary["long_exposure_10s"]`, `metrics_10s.npz`, and `probe_10s.npz` in `--output-dir`.
- **Rank-0 `10.0 s` TensorBoard scalars and figures (`src/ultimate_project/training/psfr_telemetry.py`)**:
  - Stream `eval_10s/*` scalars alongside existing `0.2 s` `eval/*` scalars and render three `10.0 s` TensorBoard figures:
    1. `eval/widefield_wing_and_mtf_10s` (`1x2` wide-field `47`-bin radial `dex` + radial MTF across `N` `10.0 s` observations x `1,025` stars vs `dataset/long_exposures/`, all 3 heads).
    2. `eval/probe_10s_phase_psf_mtf` (`2x3` panel on `eval_records[0]`'s `run_id`: representative `t_mid` 2D pupil phase maps + full `5,000`-frame piston-free `Phase RMS` / `R_coh RMS` + `10.0 s` `16`-star `log10 J/K PSFs`, `47`-bin `1D Radial PSF Wing Error`, and on-axis J `Radial MTF`).
    3. `eval/polychromatic_ircs_10s` (`1x2` `10.0 s` on-axis `IRCS_J`, `IRCS_H`, and `IRCS_Kp` @ `20.57 mas/px` radial `dex` + radial MTF across `N` observations, OTF heads).

## Capabilities

### New Capabilities
- None.

### Modified Capabilities
- `closedloop-psf-reconstructors`: Add bundled offline Subaru IRCS `J`/`H`/`Kp` (`20.57 mas/px`, `zenith_angle_deg = 0.0`) broadband transmission curves and single-pass `run_id`-sharded `10.0 s` stacked wide-field (`dataset/long_exposures/`) + on-axis IRCS polychromatic evaluation and rank-0 `10.0 s` TensorBoard diagnostic figures (`eval/widefield_wing_and_mtf_10s`, `eval/probe_10s_phase_psf_mtf`, `eval/polychromatic_ircs_10s`).

## Impact

- **Optics (`src/ultimate_project/optics/`)**: New static filter-curve table module `ircs_filters.py` + exports in `polychromatic.py` and `optics/__init__.py` (`IRCS_20MAS_PIXEL_SCALE_MAS`, `IRCS_52MAS_PIXEL_SCALE_MAS`, `ircs_j_filter`, `ircs_h_filter`, `ircs_kp_filter`); zero changes to `SpectralFilter`, `canonical_{j,h,ks}_filter`, or saved model checkpoints.
- **Data & Evaluation (`src/ultimate_project/data/specula.py`, `src/ultimate_project/evaluation/psfr_eval.py`, `src/ultimate_project/cli.py`)**: Zero-untar `run_id -> long_exposures` lookup helper from `obs_stats_and_offsets.npz` / `<dataset_dir>/long_exposures`, `run_id`-grouped DDP sharding, single-pass `O(1)` `10.0 s` stacking, default `IRCS_J`/`IRCS_H`/`IRCS_Kp` (`20.57 mas/px`, `z = 0.0 deg`) `polychromatic_on_axis`, optional `--require-long-exposures` flag on `psfr eval`, and `metrics_10s.npz` + `probe_10s.npz` export.
- **Telemetry & Visualization (`src/ultimate_project/training/psfr_telemetry.py`)**: Title-customizable `render_psfr_eval_figure` / `render_supervised_probe_figure`, new `render_polychromatic_ircs_eval_figure`, and `eval_10s/*` + `10.0 s` figure logging in `log_psfr_eval_to_tensorboard`.
- **Cluster & Checkpoint Compatibility**: Zero retraining, zero model `state_dict()` changes, and zero required edits to `slurm/05_train.slurm` or `slurm/06_eval.slurm` (`EVAL_ONLY=1` automatically emits both `0.2 s` and `10.0 s` outputs and TensorBoard plots on finished `.best.pt` checkpoints).
