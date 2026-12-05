"""Export lightweight real SPECULA PNG thumbnails and JSON curves for interactive Slidev Vue widgets."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "public" / "interactive"


def _save_colormapped(arr: np.ndarray, cmap_name: str, vmin: float, vmax: float, out_path: Path, mask: np.ndarray | None = None) -> None:
    cmap = matplotlib.colormaps[cmap_name]
    normed = np.clip((arr - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    rgba = (cmap(normed) * 255.0).astype(np.uint8)
    if mask is not None:
        rgba[~mask] = np.array([255, 255, 255, 255], dtype=np.uint8)
    # Flip vertically so row 0 is at bottom (matching origin='lower' in scientific plots)
    rgba = np.flipud(rgba)
    Image.fromarray(rgba, mode="RGBA").save(out_path, optimize=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with np.load(DATA_DIR / "specula_insets.npz") as d:
        pupil = d["pupil"]
        frames = d["shwfs_frames"]
        dm = d["dm_commands"]
        ctrl = d["controller_commands"]
        phase = d["residual_phase_j_rad"]
        psf_j = d["psf_j"]
        psf_k = d["psf_k"]
        field_xy = d["field_xy_arcsec"]
        time_ms = d["time_ms"]

    illum = pupil > 0
    illum_mask_32 = (pupil.reshape(32, 8, 32, 8) > 0).any(axis=(1, 3))
    # Sample 50 evenly spaced frames (0, 2, 4, ..., 98 -> 0..196 ms) covering the full 100-step exposure
    sample_indices = list(range(0, 100, 2))
    sh_disp_all = np.arcsinh(np.clip(frames[sample_indices], 0, None))
    sh_vmax = float(np.percentile(sh_disp_all, 99.6))
    ph_vlim = float(np.percentile(np.abs(phase[sample_indices][:, illum]), 99.0))
    dm_rms_all = np.sqrt(np.sum(dm ** 2, axis=-1))

    frame_entries = []
    for k, f_idx in enumerate(sample_indices):
        sh_name = f"shwfs_{f_idx:03d}.png"
        ph_name = f"phase_{f_idx:03d}.png"
        _save_colormapped(sh_disp_all[k], "gray", 0.0, sh_vmax, OUT_DIR / sh_name)
        _save_colormapped(phase[f_idx], "viridis", -ph_vlim, ph_vlim, OUT_DIR / ph_name, mask=illum)
        rms = float(np.sqrt(np.mean(phase[f_idx, illum] ** 2)))
        frame_entries.append(
            {
                "frame": int(f_idx),
                "time_ms": float(time_ms[f_idx]),
                "shwfs_url": f"./interactive/{sh_name}",
                "phase_url": f"./interactive/{ph_name}",
                "phase_rms_rad": round(rms, 3),
                "dm_rms_nm": round(float(dm_rms_all[f_idx]), 1),
            }
        )

    # Export all 5 FoV fields in J and K + radial profiles
    s = psf_j.shape[-1]
    yy, xx = np.mgrid[0:s, 0:s]
    rr = np.hypot(xx - s / 2.0, yy - s / 2.0)
    rbins = np.arange(0, 56)

    field_labels = [
        "On-axis (0\", 0\")",
        "Inner field (3.5\", 0\")",
        "Mid-field (5.25\", 5.25\")",
        "Edge (10.5\", 0\")",
        "Outer corner (10.5\", 10.5\")",
    ]
    zone_names = ["On-axis", "Mid-field", "Mid-field", "Outer-field", "Outer corner"]

    fov_entries = []
    for i, ((fx, fy), label, zone) in enumerate(zip(field_xy.tolist(), field_labels, zone_names)):
        entry = {
            "index": i,
            "x_arcsec": round(float(fx), 2),
            "y_arcsec": round(float(fy), 2),
            "r_arcsec": round(float(np.hypot(fx, fy)), 2),
            "label": label,
            "zone": zone,
            "bands": {},
        }
        for band_key, arr in [("J", psf_j[i]), ("K", psf_k[i])]:
            peak = float(arr.max())
            log_img = np.log10(np.clip(arr / max(peak, 1e-12), 1e-4, 1.0))
            fname = f"psf_{band_key.lower()}_{i}.png"
            _save_colormapped(log_img, "inferno", -4.0, 0.0, OUT_DIR / fname)
            prof = [float(np.log10(max(arr[(rr >= r) & (rr < r + 1)].mean(), 1e-8))) for r in rbins]
            ee_core = float(arr[rr <= 6.0].sum())
            ee_crop = float(arr.sum())
            entry["bands"][band_key] = {
                "url": f"./interactive/{fname}",
                "crop_flux": round(ee_crop, 4),
                "core_flux_r6": round(ee_core, 4),
                "peak_fraction": round(peak, 4),
                "radial_log10": [round(v, 4) for v in prof],
            }
        fov_entries.append(entry)

    manifest = {
        "cadence_ms": 2.0,
        "subaperture_pitch_m": round(7.92223 / 32.0, 5),
        "illuminated_subapertures": int(illum_mask_32.sum()),
        "illuminated_mask_32": [[int(v) for v in row] for row in illum_mask_32.tolist()],
        "frames": frame_entries,
        "timeline": {
            "time_ms": [round(float(t), 1) for t in time_ms],
            "controller_mode0": [round(float(v), 2) for v in ctrl[:, 0]],
            "applied_dm_mode0": [round(float(v), 2) for v in dm[:, 0]],
            "applied_dm_rms_nm": [round(float(v), 1) for v in dm_rms_all],
        },
        "fov_fields": fov_entries,
        "radial_bins_px": rbins.tolist(),
    }
    manifest_json = json.dumps(manifest, indent=2) + "\n"
    (OUT_DIR / "manifest.json").write_text(manifest_json)
    (DATA_DIR / "interactive_manifest.json").write_text(manifest_json)
    print(f"Exported {len(frame_entries)} frame pairs and {len(fov_entries)*2} PSF stamps to {OUT_DIR}")


if __name__ == "__main__":
    main()
