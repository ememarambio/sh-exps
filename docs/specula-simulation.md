-	The simulation runs for 11 seconds, and the last 10 seconds are saved with truth-WFS SCAO closed loop with 702 modes, taken from Ono-san’s simulated KL-modes with DM influence functions. It creates for every 100 frames of simulation, a field-dependent PSF cube, with its corresponding telemetry:
-	dm_commands.npy (100, nmodes): The modal DM coefficients shaping the exposure, after any clipping and before applying the DM’s sign (-1: so, the same direction as the incoming wavefront). 
-	controller_commands.npy (100, nmodes): The new commands determined by the controller at each step. These differ from the commands already shaping that step’s exposure because of loop delay.
-	shwfs_frames.npy (100, 224, 224): The noisy SHWFS detector images (32 × 32 subapertures of 7 × 7 pixels each). Values are in electrons. Both the natural guide star and the Shack–Hartmann sensor are configured at λ_WFS = 700 nm with a detector scale of 0.57"/pixel. With primary diameter D = 7.92223 m and subaperture pitch d = D / 32 = 0.24757 m, λ_WFS / d = 0.58321", giving spot sampling ratio κ = 0.57 / 0.58321 = 0.97735 (~1.02 detector pixels per λ_WFS / d).
-	residual_phase.npy (100, 256, 256): The instantaneous on-axis residual phase after DM correction, in radians at the J wavelength (1250nm). Phase is unwrapped and set to zero outside the pupil; depending on exporter version, piston may be removed or retained (see `phase_convention` in `meta.json`). `supervised_losses` in `ultimate_project.training.psfr_losses` automatically subtracts per-frame spatial mean piston over `pupil > 0` from `target_phase` while still penalizing predicted piston in `outputs["phase_j_rad"]`.
-	pupil.npy (256, 256): The static pupil amplitude map across the D = 7.92223 m aperture (8 × 8 samples per 0.24757 m subaperture), including pupil obscurations and spiders.
-	psf_j.npy (1025, 128, 128): J-band PSF stamps (1250nm) across 1025 fields (1 on axis + 32x32 grid over 21” FoV). Production SPECULA `.tar` archives store already step-averaged stamps (`0 <= sum <= 1.0`, `[128, 128]` cropped from unit-flux `[512, 512]` FFT grids) for both `100`-frame (`0.2 s`) windows and `5,000`-frame (`10.0 s`) `long_exposures`, while `normalize_psf_stamps` and baseline streaming transparently divide legacy `n_frames`-summed cubes (`sum > 1.0 + 1e-4`) uniformly by `n_frames`.
-	psf_k.npy (1025, 128, 128): K-band PSF stamps (2200nm) across 1025 fields (1 on axis + 32x32 grid over 21” FoV). Production SPECULA `.tar` archives store already step-averaged stamps (`0 <= sum <= 1.0`, `[128, 128]` cropped from unit-flux `[512, 512]` FFT grids) for both `100`-frame (`0.2 s`) windows and `5,000`-frame (`10.0 s`) `long_exposures`, while `normalize_psf_stamps` and baseline streaming transparently divide legacy `n_frames`-summed cubes (`sum > 1.0 + 1e-4`) uniformly by `n_frames`.
-	field_ids.npy (1025): Field identifiers [-1, 0, …, 1023], where ID -1 identifies on-axis.
-	field_xy_arcsec.npy (1025, 2): The matching field coordinates [x, y] in arcseconds. First is [0, 0], followed by the grid spanning -10.5” to +10.5” on each axis.
-	time_ticks.npy (100): Simulation timestamps for the detector frames, residual phases, and newly emitted controller commands. Integer nanoseconds; multiply by 1e-9 for seconds.
-	dm_command_time_ticks.npy (100): Generation timestamps of the DM commands actually applied during those exposures. These are one simulation step earlier than time_ticks.npy.
-	meta.json:
Fields	Contents
schema_version, run_id	Format version, currently 1, and the unique simulation run ID.
sample_kind, window_index	"training" or "long_psf", plus the zero-based window number within that stream.
n_frames, exposure_seconds	Number of simulation steps averaged and exposure duration: normally 100 / 0.2 s for training, 5,000 / 10 s for long PSFs.
start_tick, end_tick	This sample’s exposure interval, start inclusive, end exclusive.
step_ticks, tick_seconds	Simulation timestep in ticks and seconds per tick. Currently 2000000 and 1e-9, respectively.
first_simulation_step	Global simulation-step index of the sample’s first frame, including the settling period.
phase_wavelength_nm, phase_unit	Phase reference wavelength, currently 1,250 nm, and units: "rad".
phase_direction_arcsec, phase_convention	On-axis direction [0, 0]; phase is unwrapped and zero outside the pupil (records whether piston is removed or retained in that export; `supervised_losses` auto-demeans targets over `pupil > 0`).
dm_commands, controller_commands	Text descriptions distinguishing applied DM commands from newly emitted controller commands.
applied_command_delay_steps, dm_sign	Previous-DM-state offset, currently 1 step, and DM sign, currently −1.
bands_nm, pixel_scale_mas	J/K wavelengths and each band’s PSF angular pixel scale.
grid_size, field_width_arcsec	Currently 32 and 21″ total square width.
psf_axes, on_axis_index, grid_order	Array axes ["field", "y", "x"]; on-axis index 0; remaining fields are row-major, with x varying fastest.
full_psf_size, stamp_size	Currently 512 and 128 pixels per side.
crop_x0, crop_y0	Stamp’s starting pixel in the full PSF, currently 192, 192.
psf_normalization	Full-image unit-flux normalization (`[512, 512]` FFT grid) before cropping to `[128, 128]`; stamps are not renormalized (`0 <= sum <= 1.0`). Production SPECULA `.tar` archives store already step-averaged stamps for both `100`-frame (`0.2 s`) windows and `5,000`-frame (`10.0 s`) `long_exposures`, while `normalize_psf_stamps` and baseline streaming transparently divide legacy `n_frames`-summed cubes (`sum > 1.0 + 1e-4`) uniformly by `n_frames`.
global_precision, random_seeds	Precision setting—`1` for float32, 0 for float64—and the seeds recorded by the simulation engine.
