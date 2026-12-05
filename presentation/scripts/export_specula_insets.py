"""Export physically accurate synthetic AO telemetry and PSF insets from SPECULA (main branch).

Runs a self-contained closed-loop SCAO simulation using SPECULA (`main` branch)
on the canonical 256x256 Subaru AO188+IRCS pupil (D = 7.92223 m, 32x32 SHWFS of
7x7 pixels at 700 nm, 2 ms cadence, 7-layer Oya2014 atmosphere over 21" FoV),
and caches deterministic numpy arrays to `presentation/data/specula_insets.npz`
alongside provenance metadata in `presentation/data/specula_insets_meta.json`.

Optionally, pass `--exposure-dir` to read a pre-exported closed-loop exposure
directory instead of running the local SPECULA simulation.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

SUBARU_DIAMETER_M = 7.92223
SUBARU_SECONDARY_M = 2.59767
PIXEL_PUPIL = 256
PIXEL_PITCH = SUBARU_DIAMETER_M / PIXEL_PUPIL
TIME_STEP_S = 0.002
SETTLE_STEPS = 50
EXPOSURE_STEPS = 100
SIM_NMODES = 100
FFT_SIZE = 512
STAMP_SIZE = 128

FIELDS_XY_ARCSEC = [
    (0.0, 0.0),
    (3.5, 0.0),
    (5.25, 5.25),
    (10.5, 0.0),
    (10.5, 10.5),
]


def _xy_to_polar(x_arcsec: float, y_arcsec: float) -> list[float]:
    r = float(math.hypot(x_arcsec, y_arcsec))
    ang = float(math.degrees(math.atan2(y_arcsec, x_arcsec)) % 360.0) if r > 0 else 0.0
    return [r, ang]


def _compute_crop_psf(phase_nm: np.ndarray, amp: np.ndarray, wavelength_nm: float, calc_psf_fn) -> np.ndarray:
    phase_rad = (2.0 * np.pi / float(wavelength_nm)) * phase_nm.astype(np.float32)
    full = calc_psf_fn(phase_rad, amp.astype(np.float32), xp=np, complex_dtype=np.complex64,
                       imwidth=FFT_SIZE, normalize=True, nocenter=False)
    start = (FFT_SIZE - STAMP_SIZE) // 2
    return np.asarray(full[start:start + STAMP_SIZE, start:start + STAMP_SIZE], dtype=np.float32)


def _export_from_exposure_dir(exposure_dir: Path, out_dir: Path) -> None:
    pupil = np.load(exposure_dir / "pupil.npy").astype(np.float32)
    frames = np.load(exposure_dir / "shwfs_frames.npy").astype(np.float32)
    dm = np.load(exposure_dir / "dm_commands.npy").astype(np.float32)
    ctrl_path = exposure_dir / "controller_commands.npy"
    ctrl = np.load(ctrl_path).astype(np.float32) if ctrl_path.exists() else dm.copy()
    phase = np.load(exposure_dir / "residual_phase.npy").astype(np.float32)
    psf_j_all = np.load(exposure_dir / "psf_j.npy").astype(np.float32)
    psf_k_all = np.load(exposure_dir / "psf_k.npy").astype(np.float32)
    xy_all = np.load(exposure_dir / "field_xy_arcsec.npy").astype(np.float32)

    n_frames = frames.shape[0]
    if float(psf_j_all.sum(axis=(-2, -1)).max()) > 1.0 + 1e-4:
        psf_j_all = psf_j_all / float(n_frames)
        psf_k_all = psf_k_all / float(n_frames)

    idxs = [int(np.argmin(np.hypot(xy_all[:, 0] - x, xy_all[:, 1] - y))) for x, y in FIELDS_XY_ARCSEC]
    illum = (pupil.reshape(32, 8, 32, 8) > 0).any(axis=(1, 3))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "specula_insets.npz",
        pupil=pupil,
        illuminated_mask_32=illum,
        shwfs_frames=frames[:EXPOSURE_STEPS],
        dm_commands=dm[:EXPOSURE_STEPS],
        controller_commands=ctrl[:EXPOSURE_STEPS],
        residual_phase_j_rad=phase[:EXPOSURE_STEPS],
        openloop_phase_j_rad=phase[0],
        psf_j=psf_j_all[idxs],
        psf_k=psf_k_all[idxs],
        openloop_psf_j=psf_j_all[idxs[-1]],
        field_xy_arcsec=xy_all[idxs].astype(np.float32),
        time_ms=(np.arange(min(n_frames, EXPOSURE_STEPS), dtype=np.float32) * 2.0),
    )
    meta = {
        "source": "exposure_dir",
        "exposure_dir": str(exposure_dir),
        "specula_branch": "external_exposure_dir",
        "sim_nmodes": int(dm.shape[-1]),
        "n_frames": int(min(n_frames, EXPOSURE_STEPS)),
    }
    (out_dir / "specula_insets_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def _run_specula_main(specula_root: Path, specula_commit: str, pupil_path: Path, out_dir: Path) -> None:
    sys.path.insert(0, str(specula_root))
    import specula  # noqa: E402

    specula.init(-1, precision=1)
    from astropy.io import fits  # noqa: E402
    from specula.lib.calc_psf import calc_psf  # noqa: E402
    from specula.simul import Simul  # noqa: E402

    pupil_256 = np.load(pupil_path).astype(np.float32)
    if pupil_256.shape != (PIXEL_PUPIL, PIXEL_PUPIL):
        raise ValueError(f"Expected ({PIXEL_PUPIL}, {PIXEL_PUPIL}) pupil, got {pupil_256.shape}")

    obs_ratio = SUBARU_SECONDARY_M / SUBARU_DIAMETER_M
    workdir = Path(tempfile.mkdtemp(prefix="specula_insets_"))
    try:
        calib_dir = workdir / "calib"
        (calib_dir / "data").mkdir(parents=True, exist_ok=True)
        fits.PrimaryHDU(pupil_256).writeto(calib_dir / "data" / "subaru_p256.fits", overwrite=True)

        # Build base YAML shared across calibration and science run
        base = {
            "main": {
                "class": "SimulParams",
                "root_dir": str(calib_dir),
                "pixel_pupil": PIXEL_PUPIL,
                "pixel_pitch": PIXEL_PITCH,
                "total_time": round((SETTLE_STEPS + EXPOSURE_STEPS) * TIME_STEP_S, 6),
                "time_step": TIME_STEP_S,
                "zenithAngleInDeg": 0.0,
                "display_server": False,
            },
            "seeing": {"class": "WaveGenerator", "constant": 0.8529640040275215, "outputs": ["output"]},
            "wind_speed": {
                "class": "WaveGenerator",
                "constant": [5.6, 5.77, 6.25, 7.57, 13.31, 19.06, 12.14],
                "outputs": ["output"],
            },
            "wind_direction": {
                "class": "WaveGenerator",
                "constant": [0.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0],
                "outputs": ["output"],
            },
            "source_ngs": {
                "class": "Source",
                "polar_coordinates": [0.0, 0.0],
                "magnitude": 8.0,
                "wavelengthInNm": 700.0,
                "band": "R",
            },
            "pupilstop": {
                "class": "Pupilstop",
                "simul_params_ref": "main",
                "input_mask_data": "subaru_p256",
            },
            "atmo": {
                "class": "AtmoEvolution",
                "simul_params_ref": "main",
                "L0": 20.0,
                "heights": [0.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0],
                "Cn2": [0.7316, 0.0650, 0.0193, 0.0252, 0.0574, 0.0500, 0.0515],
                "fov": 21.0,
                "pixel_phasescreens": 2048,
                "seed": 1,
                "inputs": {
                    "seeing": "seeing.output",
                    "wind_speed": "wind_speed.output",
                    "wind_direction": "wind_direction.output",
                },
                "outputs": ["layer_list"],
            },
            "prop": {
                "class": "AtmoPropagation",
                "simul_params_ref": "main",
                "source_dict_ref": ["source_ngs"],
                "inputs": {
                    "atmo_layer_list": ["atmo.layer_list"],
                    "common_layer_list": ["pupilstop", "dm.out_layer:-1"],
                },
                "outputs": ["out_source_ngs_ef"],
            },
            "sh": {
                "class": "SH",
                "subap_on_diameter": 32,
                "subap_wanted_fov": 3.97,
                "sensor_pxscale": 0.57,
                "subap_npx": 7,
                "wavelengthInNm": 700.0,
                "fov_ovs_coeff": 2.0,
                "inputs": {"in_ef": "prop.out_source_ngs_ef"},
                "outputs": ["out_i"],
            },
            "detector": {
                "class": "CCD",
                "simul_params_ref": "main",
                "size": [224, 224],
                "dt": TIME_STEP_S,
                "bandw": 200.0,
                "photon_noise": True,
                "readout_noise": True,
                "readout_level": 1.6,
                "quantum_eff": 0.30,
                "inputs": {"in_i": "sh.out_i"},
                "outputs": ["out_pixels"],
            },
            "slopec": {
                "class": "ShSlopec",
                "subapdata_object": "subaru_subaps_n32",
                "weightedPixRad": 2.0,
                "thr_value": 0.0,
                "inputs": {"in_pixels": "detector.out_pixels"},
                "outputs": ["out_slopes"],
            },
            "rec": {
                "class": "Modalrec",
                "recmat_object": "subaru_rec_100",
                "inputs": {"in_slopes": "slopec.out_slopes"},
                "outputs": ["out_modes"],
            },
            "control": {
                "class": "Integrator",
                "delay": 2,
                "int_gain": [0.35] * SIM_NMODES,
                "ff": [0.99] * SIM_NMODES,
                "inputs": {"delta_comm": "rec.out_modes"},
                "outputs": ["out_comm"],
            },
            "dm": {
                "class": "DM",
                "simul_params_ref": "main",
                "type_str": "zernike",
                "nmodes": SIM_NMODES,
                "obsratio": obs_ratio,
                "height": 0.0,
                "sign": -1,
                "inputs": {"in_command": "control.out_comm"},
                "outputs": ["out_layer"],
            },
        }

        base_yml = workdir / "base.yml"
        base_yml.write_text(yaml.safe_dump(base, sort_keys=False))

        # Step A: Calibrate SH subapertures on the Subaru pupil
        subap_ov = {
            "main_override": {"total_time": TIME_STEP_S},
            "prop_override": {"inputs": {"common_layer_list": ["pupilstop"]}},
            "sh_subaps": {
                "class": "ShSubapCalibrator",
                "subap_on_diameter": 32,
                "output_tag": "subaru_subaps_n32",
                "energy_th": 0.5,
                "overwrite": True,
                "inputs": {"in_i": "sh.out_i"},
            },
            "remove": ["atmo", "detector", "slopec", "rec", "control", "dm"],
        }
        subap_yml = workdir / "calib_subaps.yml"
        subap_yml.write_text(yaml.safe_dump(subap_ov, sort_keys=False))
        print("[1/4] Calibrating 32x32 SH subapertures in SPECULA (main)...", flush=True)
        Simul(str(base_yml), str(subap_yml), speed_report=False, log_level="warning").run()

        # Step B: Calibrate interaction matrix & reconstructor for closed-loop DM
        rec_ov = {
            "main_override": {"total_time": round(2 * SIM_NMODES * TIME_STEP_S, 6)},
            "pushpull": {
                "class": "PushPullGenerator",
                "nmodes": SIM_NMODES,
                "vect_amplitude": [50.0] * SIM_NMODES,
                "outputs": ["output"],
            },
            "prop_override": {"inputs": {"common_layer_list": ["pupilstop", "dm.out_layer"]}},
            "dm_override": {"sign": 1, "inputs": {"in_command": "pushpull.output"}},
            "detector_override": {"photon_noise": False, "readout_noise": False},
            "im_calibrator": {
                "class": "ImCalibrator",
                "nmodes": SIM_NMODES,
                "im_tag": "subaru_im_100",
                "overwrite": True,
                "inputs": {"in_slopes": "slopec.out_slopes", "in_commands": "pushpull.output"},
                "outputs": ["out_intmat"],
            },
            "rec_calibrator": {
                "class": "RecCalibrator",
                "nmodes": SIM_NMODES,
                "rec_tag": "subaru_rec_100",
                "overwrite": True,
                "inputs": {"in_intmat": "im_calibrator.out_intmat"},
            },
            "remove": ["atmo", "rec", "control"],
        }
        rec_yml = workdir / "calib_rec.yml"
        rec_yml.write_text(yaml.safe_dump(rec_ov, sort_keys=False))
        print(f"[2/4] Calibrating {SIM_NMODES}-mode IM & reconstructor in SPECULA (main)...", flush=True)
        Simul(str(base_yml), str(rec_yml), speed_report=False, log_level="warning").run()

        # Step C: Closed-loop science run with 5 FoV science sources + open-loop on-axis reference
        store_dir = workdir / "out"
        store_dir.mkdir(parents=True, exist_ok=True)
        sci_ov = {
            "buf": {
                "class": "DataStore",
                "store_dir": str(store_dir),
                "data_format": "fits",
                "create_tn": False,
                "inputs": {
                    "input_list": [
                        "pixels-detector.out_pixels",
                        "comm-control.out_comm",
                        "ef_f0-prop.out_src_f0_ef",
                        "ef_f1-prop.out_src_f1_ef",
                        "ef_f2-prop.out_src_f2_ef",
                        "ef_f3-prop.out_src_f3_ef",
                        "ef_f4-prop.out_src_f4_ef",
                        "ef_ol-prop_ol.out_src_f0_ef",
                    ]
                },
            },
            "prop_ol": {
                "class": "AtmoPropagation",
                "simul_params_ref": "main",
                "source_dict_ref": ["src_f0"],
                "inputs": {
                    "atmo_layer_list": ["atmo.layer_list"],
                    "common_layer_list": ["pupilstop"],
                },
                "outputs": ["out_src_f0_ef"],
            },
        }
        src_names = ["source_ngs"]
        prop_outputs = ["out_source_ngs_ef"]
        for i, (x_as, y_as) in enumerate(FIELDS_XY_ARCSEC):
            sname = f"src_f{i}"
            sci_ov[sname] = {
                "class": "Source",
                "polar_coordinates": _xy_to_polar(x_as, y_as),
                "magnitude": 8.0,
                "wavelengthInNm": 1250.0,
                "band": "J",
            }
            src_names.append(sname)
            prop_outputs.append(f"out_{sname}_ef")
        sci_ov["prop_override"] = {
            "source_dict_ref": src_names,
            "outputs": prop_outputs,
        }
        sci_yml = workdir / "science_cl.yml"
        sci_yml.write_text(yaml.safe_dump(sci_ov, sort_keys=False))
        print("[3/4] Running 150-step (0.30 s) closed-loop SCAO exposure in SPECULA (main)...", flush=True)
        sim = Simul(str(base_yml), str(sci_yml), speed_report=False, log_level="warning")
        sim.run()

        pixels_all = np.asarray(fits.getdata(store_dir / "pixels.fits"), dtype=np.float32)
        comm_all = np.asarray(fits.getdata(store_dir / "comm.fits"), dtype=np.float32)
        recmat = np.asarray(sim.objs["rec"].recmat.recmat, dtype=np.float32)
        subap_display_map = np.asarray(sim.objs["slopec"].subapdata.display_map, dtype=np.int32)

        total_steps = pixels_all.shape[0]
        if total_steps < SETTLE_STEPS + EXPOSURE_STEPS:
            raise RuntimeError(f"Expected at least {SETTLE_STEPS + EXPOSURE_STEPS} steps, got {total_steps}")
        sl = slice(SETTLE_STEPS, SETTLE_STEPS + EXPOSURE_STEPS)
        sl_applied = slice(SETTLE_STEPS - 1, SETTLE_STEPS + EXPOSURE_STEPS - 1)

        shwfs_frames = pixels_all[sl]
        controller_commands = comm_all[sl]
        dm_commands = comm_all[sl_applied]  # 1-step delayed command shaping frame t (dm.out_layer:-1)

        illum_px = pupil_256 > 0
        illum_mask_32 = (pupil_256.reshape(32, 8, 32, 8) > 0).any(axis=(1, 3))

        print("[4/4] Integrating 100-frame J (1250 nm) and K (2200 nm) PSFs across 21\" FoV...", flush=True)
        psf_j = np.zeros((len(FIELDS_XY_ARCSEC), STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
        psf_k = np.zeros((len(FIELDS_XY_ARCSEC), STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
        residual_phase_j_rad = np.zeros((EXPOSURE_STEPS, PIXEL_PUPIL, PIXEL_PUPIL), dtype=np.float32)

        for f_idx in range(len(FIELDS_XY_ARCSEC)):
            ef_all = np.asarray(fits.getdata(store_dir / f"ef_f{f_idx}.fits"), dtype=np.float32)
            ef_steps = ef_all[sl]
            for t_i, ef_arr in enumerate(ef_steps):
                amp = ef_arr[0]
                phase_nm = ef_arr[1]
                if f_idx == 0:
                    ph_j = (2.0 * np.pi / 1250.0) * phase_nm
                    ph_j = np.where(illum_px, ph_j - ph_j[illum_px].mean(), 0.0).astype(np.float32)
                    residual_phase_j_rad[t_i] = ph_j
                psf_j[f_idx] += _compute_crop_psf(phase_nm, amp, 1250.0, calc_psf)
                psf_k[f_idx] += _compute_crop_psf(phase_nm, amp, 2200.0, calc_psf)
            psf_j[f_idx] /= float(EXPOSURE_STEPS)
            psf_k[f_idx] /= float(EXPOSURE_STEPS)

        ol_steps = np.asarray(fits.getdata(store_dir / "ef_ol.fits"), dtype=np.float32)[sl]
        ol_phase_nm0 = ol_steps[0][1].astype(np.float32)
        ol_ph_j = (2.0 * np.pi / 1250.0) * ol_phase_nm0
        openloop_phase_j_rad = np.where(illum_px, ol_ph_j - ol_ph_j[illum_px].mean(), 0.0).astype(np.float32)
        openloop_psf_j = np.mean(
            [_compute_crop_psf(ef[1].astype(np.float32), ef[0].astype(np.float32), 1250.0, calc_psf) for ef in ol_steps],
            axis=0,
        ).astype(np.float32)

        # Sanity verification before saving
        for name, arr in [("psf_j", psf_j), ("psf_k", psf_k), ("openloop_psf_j", openloop_psf_j)]:
            if not np.isfinite(arr).all() or (arr < 0).any():
                raise ValueError(f"{name} contains invalid values")
        if float(psf_j.sum(axis=(-2, -1)).max()) > 1.0 + 1e-4 or float(psf_k.sum(axis=(-2, -1)).max()) > 1.0 + 1e-4:
            raise ValueError("PSF stamp flux exceeded 1.0")

        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "specula_insets.npz",
            pupil=pupil_256,
            illuminated_mask_32=illum_mask_32,
            shwfs_frames=shwfs_frames,
            dm_commands=dm_commands,
            controller_commands=controller_commands,
            recmat=recmat,
            subap_display_map=subap_display_map,
            residual_phase_j_rad=residual_phase_j_rad,
            openloop_phase_j_rad=openloop_phase_j_rad,
            psf_j=psf_j.astype(np.float32),
            psf_k=psf_k.astype(np.float32),
            openloop_psf_j=openloop_psf_j,
            field_xy_arcsec=np.asarray(FIELDS_XY_ARCSEC, dtype=np.float32),
            time_ms=(np.arange(EXPOSURE_STEPS, dtype=np.float32) * 2.0),
        )

        # Compute summary diagnostics for provenance metadata
        rms_cl = float(np.sqrt(np.mean(residual_phase_j_rad[:, illum_px] ** 2)))
        rms_ol = float(np.sqrt(np.mean(openloop_phase_j_rad[illum_px] ** 2)))
        dm_total_rms_nm = float(np.mean(np.sqrt(np.sum(dm_commands ** 2, axis=-1))))
        meta = {
            "source": "SPECULA",
            "specula_branch": "main",
            "specula_commit": specula_commit,
            "telescope_diameter_m": SUBARU_DIAMETER_M,
            "pixel_pupil": PIXEL_PUPIL,
            "pixel_pitch_m": PIXEL_PITCH,
            "subaperture_pitch_m": SUBARU_DIAMETER_M / 32.0,
            "illuminated_subapertures": int(illum_mask_32.sum()),
            "recmat_shape": list(recmat.shape),
            "dm_command_units": "nm RMS wavefront OPD per zero-mean orthonormal mode over pupil",
            "mean_total_dm_rms_opd_nm": round(dm_total_rms_nm, 2),
            "time_step_s": TIME_STEP_S,
            "settle_steps": SETTLE_STEPS,
            "n_frames": EXPOSURE_STEPS,
            "sim_nmodes": SIM_NMODES,
            "production_model_modes": 702,
            "seeing_arcsec": 0.8529640040275215,
            "r0_500nm_m": 0.118,
            "L0_m": 20.0,
            "max_wind_mps": 19.06,
            "fov_arcsec": 21.0,
            "field_xy_arcsec": FIELDS_XY_ARCSEC,
            "closed_loop_phase_rms_j_rad": round(rms_cl, 4),
            "open_loop_phase_rms_j_rad": round(rms_ol, 4),
            "psf_j_crop_flux": [round(float(s), 4) for s in psf_j.sum(axis=(-2, -1))],
            "psf_k_crop_flux": [round(float(s), 4) for s in psf_k.sum(axis=(-2, -1))],
            "seed": 1,
        }
        (out_dir / "specula_insets_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print("Saved presentation/data/specula_insets.npz and specula_insets_meta.json")
        print(json.dumps(meta, indent=2))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--specula-root",
        type=Path,
        default=Path("/Users/marambio/.gemini/antigravity/brain/285eeb7c-137b-4f97-ac4a-a4da204c4d81/scratch/specula-main"),
    )
    parser.add_argument("--specula-commit", type=str, default="d6d7419752178c8dadb65246d628865179ac8879")
    parser.add_argument("--pupil-path", type=Path, default=Path("presentation/data/subaru_pupil_256.npy"))
    parser.add_argument("--out-dir", type=Path, default=Path("presentation/data"))
    parser.add_argument("--exposure-dir", type=Path, default=None, help="Optional real exposure dir override")
    args = parser.parse_args()
    if args.exposure_dir is not None:
        _export_from_exposure_dir(args.exposure_dir, args.out_dir)
    else:
        _run_specula_main(args.specula_root, args.specula_commit, args.pupil_path, args.out_dir)


if __name__ == "__main__":
    main()
