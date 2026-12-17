"""Journal-native 8-figure PDF/PNG + 20 fps H.264 MP4 renderer and web-companion exporter.

Consumes a portable ``probe_bundle/`` produced by ``ultimate-project psfr probes`` on CPU
without requiring GPUs or raw ``SPECULA`` exposure cubes locally.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Callable, Iterator, Mapping

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_psfr_paper")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.colors as mcolors  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ultimate_project.visualization.psfr_probes import (
    MODEL_DISPLAY_NAME,
    SIMULATOR_DISPLAY_NAME,
)

JOURNAL_WIDTH_IN: float = 7.10
DEFAULT_DPI: int = 300
DEFAULT_FPS: int = 20

# Locked Light Editorial Palette aligned with presentation/scripts/palette.py
PALETTE: dict[str, str] = {
    "bg": "#FFFFFF",
    "panel": "#EFF1F2",
    "panel_border": "#C1C9CE",
    "divider": "#B5C4CB",
    "ink": "#19272E",
    "navy": "#193D51",
    "muted": "#697276",
    "spot": "#48B0DA",
    "spot_soft": "#CDEAF5",
    "dm": "#CF7970",
    "dm_soft": "#F0CFC9",
    "dm_dark": "#8F4841",
    "reg": "#777D82",
    "reg_soft": "#DEE2E5",
    "global": "#A8D5CC",
    "global_dark": "#2F5D55",
    "omega": "#9E8AC7",
    "omega_soft": "#EAE4F5",
    "omega_dark": "#5B4685",
    "query": "#F4D84F",
    "query_soft": "#FDF5CD",
    "query_dark": "#8A6D1B",
    "masked": "#EDF1F3",
    "masked_shwfs": "#E28B82",
    "outside_pupil": "#DCE2E6",
}

PAPER_FIGURE_STEMS: tuple[str, ...] = (
    "fig01_exposure_cinema",
    "fig02_whisker_weather",
    "fig03_flowing_pupil_pca_omega",
    "fig04_query_raycast_chromatic",
    "fig05_science_subtraction",
    "fig06_multimae_wind_tubes",
    "fig07_wsd_frequency_waterfall",
    "fig08_polychromatic_filter_otf",
)


def _paper_rc_context() -> matplotlib.rc_context:
    return matplotlib.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica Neue", "Arial"],
            "mathtext.fontset": "dejavusans",
            "font.size": 8.6,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": PALETTE["ink"],
            "axes.linewidth": 0.75,
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "savefig.facecolor": PALETTE["bg"],
            "savefig.edgecolor": PALETTE["bg"],
        }
    )


def _new_journal_fig(height_in: float, dpi: int) -> plt.Figure:
    return plt.figure(figsize=(JOURNAL_WIDTH_IN, height_in), dpi=dpi, facecolor=PALETTE["bg"])


def _draw_figure_header(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    *,
    is_preview: bool,
    warning_badge_text: str | None = None,
) -> None:
    fig.text(
        0.020,
        0.974,
        title,
        fontsize=9.2,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="center",
    )
    fig.text(
        0.020,
        0.948,
        subtitle,
        fontsize=8.5,
        color=PALETTE["navy"],
        ha="left",
        va="center",
    )
    if is_preview:
        badge_ax = fig.add_axes([0.822, 0.945, 0.158, 0.040])
        badge_ax.set_xlim(0.0, 1.0)
        badge_ax.set_ylim(0.0, 1.0)
        badge_ax.axis("off")
        pill = mpatches.FancyBboxPatch(
            (0.02, 0.08),
            0.96,
            0.84,
            boxstyle="round,pad=0.0,rounding_size=0.22",
            facecolor=PALETTE["query_soft"],
            edgecolor=PALETTE["query_dark"],
            linewidth=1.0,
        )
        badge_ax.add_patch(pill)
        badge_ax.text(
            0.50,
            0.50,
            "PREVIEW DATA",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["query_dark"],
            ha="center",
            va="center",
        )
    elif warning_badge_text:
        warn_ax = fig.add_axes([0.678, 0.936, 0.302, 0.056])
        warn_ax.set_xlim(0.0, 1.0)
        warn_ax.set_ylim(0.0, 1.0)
        warn_ax.axis("off")
        warn_pill = mpatches.FancyBboxPatch(
            (0.01, 0.05),
            0.98,
            0.90,
            boxstyle="round,pad=0.0,rounding_size=0.18",
            facecolor="#FEF3C7",
            edgecolor="#B45309",
            linewidth=1.1,
        )
        warn_ax.add_patch(warn_pill)
        warn_ax.text(
            0.50,
            0.50,
            warning_badge_text.replace(" — ", "\n"),
            fontsize=8.5,
            fontweight="bold",
            color="#92400E",
            ha="center",
            va="center",
            linespacing=1.12,
        )

    line_ax = fig.add_axes([0.020, 0.931, 0.960, 0.004])
    line_ax.plot([0.0, 1.0], [0.5, 0.5], color=PALETTE["navy"], lw=1.15)
    line_ax.set_xlim(0.0, 1.0)
    line_ax.set_ylim(0.0, 1.0)
    line_ax.axis("off")


def _psf_log10(psf: np.ndarray, floor_dex: float = -4.0) -> np.ndarray:
    arr = np.asarray(psf, dtype=np.float64)
    peak = max(float(np.nanmax(arr)), 1e-12)
    rel = np.clip(arr / peak, 10.0 ** floor_dex, 1.0)
    return np.log10(rel)


def _ensure_even_rgb(frame: np.ndarray) -> np.ndarray:
    """Guarantee ``H % 2 == 0`` and ``W % 2 == 0`` uint8 RGB frame for ``yuv420p`` H.264 compatibility."""
    rgb = np.asarray(frame, dtype=np.uint8)
    if rgb.ndim == 3 and rgb.shape[2] == 4:
        rgb = rgb[:, :, :3]
    h, w, _ = rgb.shape
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _fig_to_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return _ensure_even_rgb(rgba[:, :, :3])


def _save_static_twins(fig: plt.Figure, output_dir: Path, stem: str, dpi: int) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{stem}.pdf"
    png_path = output_dir / f"{stem}.png"
    tmp_pdf = output_dir / f"{stem}.{os.getpid()}.tmp.pdf"
    tmp_png = output_dir / f"{stem}.{os.getpid()}.tmp.png"
    fig.savefig(tmp_pdf, format="pdf", dpi=dpi, bbox_inches=None, facecolor=PALETTE["bg"])
    fig.savefig(tmp_png, format="png", dpi=dpi, bbox_inches=None, facecolor=PALETTE["bg"])
    os.replace(tmp_pdf, pdf_path)
    os.replace(tmp_png, png_path)
    return pdf_path, png_path


def _resolve_ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        if imageio_ffmpeg is None:
            return None
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return str(exe)
    except Exception:
        return None
    return None


def _encode_animation(
    frames_rgb: list[np.ndarray],
    output_dir: Path,
    stem: str,
    *,
    fps: int = DEFAULT_FPS,
) -> dict[str, Any]:
    """Encode 20 fps yuv420p H.264 ``.mp4`` via ``imageio-ffmpeg``, or animated ``.webp``/``.gif`` fallback."""
    if not frames_rgb:
        raise ValueError(f"No animation frames generated for {stem}")
    even_frames = [_ensure_even_rgb(f) for f in frames_rgb]
    h_px, w_px, _ = even_frames[0].shape
    assert h_px % 2 == 0 and w_px % 2 == 0

    ffmpeg_exe = _resolve_ffmpeg_exe()
    if ffmpeg_exe is not None:
        mp4_path = output_dir / f"{stem}.mp4"
        tmp_mp4 = output_dir / f"{stem}.{os.getpid()}.tmp.mp4"
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w_px}x{h_px}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            str(tmp_mp4),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        raw_video = b"".join(frm.tobytes() for frm in even_frames)
        _out, err = proc.communicate(input=raw_video)
        if proc.returncode != 0:
            tmp_mp4.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg encoding failed for {stem}: {err.decode('utf-8', errors='replace')}")
        os.replace(tmp_mp4, mp4_path)
        return {
            "path": str(mp4_path),
            "format": "mp4",
            "codec": "h264_yuv420p",
            "fps": fps,
            "width_px": w_px,
            "height_px": h_px,
            "num_frames": len(even_frames),
        }

    from PIL import Image

    pil_frames = [Image.fromarray(f, mode="RGB") for f in even_frames]
    duration_ms = max(1, int(round(1000.0 / float(fps))))
    webp_path = output_dir / f"{stem}.webp"
    tmp_webp = output_dir / f"{stem}.{os.getpid()}.tmp.webp"
    try:
        pil_frames[0].save(
            tmp_webp,
            format="WEBP",
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
            quality=88,
        )
        os.replace(tmp_webp, webp_path)
        return {
            "path": str(webp_path),
            "format": "webp",
            "codec": "pillow_animated_webp",
            "fps": fps,
            "width_px": w_px,
            "height_px": h_px,
            "num_frames": len(even_frames),
        }
    except Exception:
        tmp_webp.unlink(missing_ok=True)
        gif_path = output_dir / f"{stem}.gif"
        tmp_gif = output_dir / f"{stem}.{os.getpid()}.tmp.gif"
        pil_frames[0].save(
            tmp_gif,
            format="GIF",
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
        )
        os.replace(tmp_gif, gif_path)
        return {
            "path": str(gif_path),
            "format": "gif",
            "codec": "pillow_animated_gif",
            "fps": fps,
            "width_px": w_px,
            "height_px": h_px,
            "num_frames": len(even_frames),
        }


def _render_fig01_frame(
    data: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    frame_slot: int,
    stack_slot: int | None = None,
    *,
    dpi: int,
) -> plt.Figure:
    fig = _new_journal_fig(5.40, dpi)
    is_preview = bool(manifest.get("is_preview", False))
    t_ms_arr = data["time_ms"]
    t_ms = float(t_ms_arr[frame_slot])
    t_end_ms = float(data["full_time_ms"][-1])

    int_s_arr = data["stack_integration_s"].astype(np.float32)
    win_cnt_arr = data["stack_window_counts"].astype(np.int64)
    s_slot = (len(int_s_arr) - 1) if stack_slot is None else int(stack_slot)
    t_int_s = float(int_s_arr[s_slot])
    t_int_max_s = float(int_s_arr[-1])
    k_win = int(win_cnt_arr[s_slot])
    tot_win = int(data["stack_num_windows"])
    tot_frames = int(data["stack_total_frames"])

    _draw_figure_header(
        fig,
        f"{MODEL_DISPLAY_NAME} — 0.2 s Window → {t_int_max_s:.1f} s Stacked Exposure",
        f"{SIMULATOR_DISPLAY_NAME} t = {t_ms:5.1f}/{t_end_ms:.0f} ms  |  Stack T = {t_int_s:4.1f} s ({k_win}/{tot_win} win, {tot_frames:,} frames)",
        is_preview=is_preview,
    )

    gs_top = GridSpec(
        1,
        5,
        figure=fig,
        width_ratios=[1.0, 1.0, 1.0, 0.28, 1.32],
        left=0.032,
        right=0.978,
        top=0.882,
        bottom=0.585,
        wspace=0.20,
    )
    gs_bot = GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[0.92, 1.12, 1.16],
        left=0.082,
        right=0.978,
        top=0.440,
        bottom=0.148,
        wspace=0.39,
    )

    pupil = data["pupil"].astype(np.float32)
    illum = pupil > 0
    sh_frame = data["shwfs_frames_electrons"][frame_slot].astype(np.float32)
    ph_true = data["phase_true_j_rad"][frame_slot].astype(np.float32).copy()
    ph_pred = data["phase_pred_j_rad"][frame_slot].astype(np.float32).copy()
    ph_diff = (ph_pred - ph_true).copy()
    ph_true[~illum] = np.nan
    ph_pred[~illum] = np.nan
    ph_diff[~illum] = np.nan

    ph_lim = max(
        0.5,
        float(np.nanpercentile(np.abs(data["phase_true_j_rad"][:, illum].astype(np.float32)), 98.5)),
    )
    diff_lim = max(
        0.2,
        float(
            np.nanpercentile(
                np.abs((data["phase_pred_j_rad"] - data["phase_true_j_rad"])[:, illum].astype(np.float32)),
                98.5,
            )
        ),
    )

    # Row 1, Col 0: SHWFS electrons (700 nm)
    ax_sh = fig.add_subplot(gs_top[0, 0])
    sh_disp = np.arcsinh(np.maximum(sh_frame, 0.0) / 10.0)
    sh_max = max(float(np.percentile(sh_disp, 99.5)), 1.0)
    im_sh = ax_sh.imshow(sh_disp, cmap="Blues_r", vmin=0.0, vmax=sh_max, origin="lower", interpolation="nearest")
    ax_sh.set_title("SHWFS (700 nm)", pad=5)
    ax_sh.set_xticks([])
    ax_sh.set_yticks([])
    cb_sh = fig.colorbar(im_sh, ax=ax_sh, orientation="horizontal", pad=0.05, fraction=0.055, shrink=0.76)
    cb_sh.set_ticks([0.0, sh_max])
    cb_sh.set_ticklabels(["0", f"{int(round(math.sinh(sh_max) * 10.0))} e⁻"])

    # Row 1, Col 1: Split pupil — Left: SPECULA φ_J | Right: Transformer φ_J (1250 nm rad)
    cmap_ph = matplotlib.colormaps["viridis"].with_extremes(bad=PALETTE["outside_pupil"])
    ax_ph = fig.add_subplot(gs_top[0, 1])
    p_half = ph_true.shape[1] // 2
    ph_split = np.concatenate((ph_true[:, :p_half], ph_pred[:, p_half:]), axis=1)
    im_ph = ax_ph.imshow(ph_split, cmap=cmap_ph, vmin=-ph_lim, vmax=ph_lim, origin="lower", extent=[-1.0, 1.0, -1.0, 1.0])
    ax_ph.axvline(0.0, color=PALETTE["bg"], lw=1.05, ls="--")
    ax_ph.set_title(r"Truth | PSFR $\phi_J$", pad=5)
    ax_ph.set_xticks([])
    ax_ph.set_yticks([])
    cb_ph = fig.colorbar(im_ph, ax=ax_ph, orientation="horizontal", pad=0.05, fraction=0.055, shrink=0.74)
    cb_ph.set_ticks([-ph_lim, 0.0, ph_lim])
    cb_ph.set_ticklabels([f"{-ph_lim:.1f}", "0", f"+{ph_lim:.1f} rad"])

    # Row 1, Col 2: Residual Δφ_J
    cmap_res = matplotlib.colormaps["RdBu_r"].with_extremes(bad=PALETTE["outside_pupil"])
    ax_pd = fig.add_subplot(gs_top[0, 2])
    im_pd = ax_pd.imshow(ph_diff, cmap=cmap_res, vmin=-diff_lim, vmax=diff_lim, origin="lower")
    rms_idx = min(int(data["frame_indices"][frame_slot]), len(data["phase_rms_trace_rad"]) - 1)
    rms_now = float(data["phase_rms_trace_rad"][rms_idx])
    ax_pd.set_title(rf"$\Delta\phi_J$ ({rms_now:.2f} rad)", pad=5)
    ax_pd.set_xticks([])
    ax_pd.set_yticks([])
    cb_pd = fig.colorbar(im_pd, ax=ax_pd, orientation="horizontal", pad=0.05, fraction=0.055, shrink=0.74)
    cb_pd.set_ticks([-diff_lim, 0.0, diff_lim])
    cb_pd.set_ticklabels([f"{-diff_lim:.2f}", "0", f"+{diff_lim:.2f} rad"])

    # Row 1, Col 4 (after spacer col 3): Controller vs Applied DM 1-step (2 ms) lag in nm RMS wavefront OPD
    ax_dm = fig.add_subplot(gs_top[0, 4])
    full_t = data["full_time_ms"].astype(np.float32)
    m0_app = data["dm_applied_opd_nm"][:, 0]
    m0_ctrl = data["dm_controller_opd_nm"][:, 0]
    win_hi = min(float(full_t[-1]), max(48.0, t_ms + 12.0))
    win_lo = max(0.0, win_hi - 48.0)
    sel_t = (full_t >= win_lo) & (full_t <= win_hi)
    ax_dm.plot(full_t[sel_t], m0_ctrl[sel_t], color=PALETTE["spot"], lw=1.3, ls="--", label=r"Ctrl $c_t$")
    ax_dm.plot(full_t[sel_t], m0_app[sel_t], color=PALETTE["dm"], lw=1.5, label=r"DM $u_{t-1}$")
    ax_dm.axvline(t_ms, color=PALETTE["navy"], lw=1.0, ls=":")
    dm_vals = np.concatenate((m0_app[sel_t], m0_ctrl[sel_t])) if np.any(sel_t) else np.array([-10.0, 10.0])
    dm_lo, dm_hi = float(np.min(dm_vals)), float(np.max(dm_vals))
    dm_span = max(10.0, dm_hi - dm_lo)
    ax_dm.set_ylim(dm_lo - 0.10 * dm_span, dm_hi + 0.36 * dm_span)
    ax_dm.set_title("1-Step (2 ms) DM Lag", pad=5)
    ax_dm.set_xlabel("Micro Time (ms)")
    ax_dm.set_ylabel("OPD (nm RMS)")
    ax_dm.grid(True, color=PALETTE["panel"], lw=0.6)
    ax_dm.legend(loc="upper right", ncol=2, columnspacing=0.7, handlelength=1.4, frameon=True, facecolor=PALETTE["bg"], edgecolor=PALETTE["panel_border"])

    # Row 2, Col 0: Split stacked PSF — Left: SPECULA Stack | Right: PSFR Stack at T_k
    ax_psf = fig.add_subplot(gs_bot[0, 0])
    true_stack_psf = _psf_log10(data["stack_psf_true_on_axis_j"][s_slot].astype(np.float32), floor_dex=-4.0)
    pred_stack_psf = _psf_log10(data["stack_psf_pred_on_axis_j"][s_slot].astype(np.float32), floor_dex=-4.0)
    s_side = true_stack_psf.shape[0]
    half = s_side // 2
    split_img = np.concatenate((true_stack_psf[:, :half], pred_stack_psf[:, half:]), axis=1)
    r_max_ld = 0.5 * half
    im_psf = ax_psf.imshow(
        split_img,
        cmap="inferno",
        vmin=-4.0,
        vmax=0.0,
        origin="lower",
        extent=[-r_max_ld, r_max_ld, -r_max_ld, r_max_ld],
    )
    ax_psf.axvline(0.0, color=PALETTE["bg"], lw=1.1, ls="--")
    for rad_c, ls_c in ((2.44, ":"), (16.0, "--")):
        if rad_c < r_max_ld:
            circ = mpatches.Circle((0.0, 0.0), rad_c, fill=False, edgecolor="#FFFFFF", lw=0.75, ls=ls_c, alpha=0.8)
            ax_psf.add_patch(circ)
    ax_psf.text(-0.92 * r_max_ld, 0.78 * r_max_ld, "Truth", color="#FFFFFF", fontsize=8.5, fontweight="bold")
    ax_psf.text(0.14 * r_max_ld, 0.78 * r_max_ld, "PSFR", color=PALETTE["query"], fontsize=8.5, fontweight="bold")
    ax_psf.set_title(f"Stacked PSF (T={t_int_s:.1f} s)", pad=5)
    ax_psf.set_xlabel("Δx (λ/D)")
    ax_psf.set_ylabel("Δy (λ/D)")
    cax_psf = fig.add_axes([0.084, 0.052, 0.195, 0.015])
    cb_psf = fig.colorbar(im_psf, cax=cax_psf, orientation="horizontal")
    cb_psf.set_ticks([-4.0, -2.0, 0.0])
    cb_psf.set_ticklabels(["-4", "-2", "0 log₁₀ I"])

    # Row 2, Col 1: 3-Zone Radial Profile (0.2 s 1-Window vs Stacked T_k SPECULA & PSFR)
    ax_rad = fig.add_subplot(gs_bot[0, 1])
    r_ld = data["radial_centers_lam_d"]
    eps = 1e-11
    ax_rad.axvspan(0.0, 2.44, color=PALETTE["query_soft"], alpha=0.55)
    ax_rad.axvspan(2.44, 16.0, color=PALETTE["spot_soft"], alpha=0.35)
    ax_rad.axvspan(16.0, float(r_ld.max()), color=PALETTE["omega_soft"], alpha=0.35)
    ax_rad.plot(
        r_ld,
        np.log10(np.maximum(data["radial_window0_j"], eps)),
        color=PALETTE["dm"],
        lw=1.15,
        ls="--",
        label="0.2 s (1 win)",
    )
    ax_rad.plot(
        r_ld,
        np.log10(np.maximum(data["stack_radial_true_j"][s_slot], eps)),
        color=PALETTE["ink"],
        lw=1.55,
        label=f"Truth {t_int_s:.1f} s",
    )
    ax_rad.plot(
        r_ld,
        np.log10(np.maximum(data["stack_radial_pred_j"][s_slot], eps)),
        color=PALETTE["spot"],
        lw=1.40,
        label=f"PSFR {t_int_s:.1f} s",
    )
    ax_rad.axvline(2.44, color=PALETTE["muted"], lw=0.75, ls=":")
    ax_rad.axvline(16.0, color=PALETTE["navy"], lw=0.8, ls="--")
    ax_rad.set_xlim(0.0, min(32.0, float(r_ld.max())))
    ax_rad.set_title("3-Zone Radial Profile", pad=5)
    ax_rad.set_xlabel("Focal Radius r (λ/D)")
    ax_rad.set_ylabel("log₁₀ Mean Intensity")
    ax_rad.legend(loc="upper right", frameon=True, facecolor=PALETTE["bg"], edgecolor=PALETTE["panel_border"])

    # Row 2, Col 2: Bias-Floor Convergence across 1..W windows (T = 0.2 -> 10.0 s)
    ax_conv = fig.add_subplot(gs_bot[0, 2])
    h_mean = np.maximum(data["stack_hellinger_mean_psf"].astype(np.float32), 1e-4)
    h_on = np.maximum(data["stack_hellinger_on_axis"].astype(np.float32), 1e-4)
    h_zdm = np.maximum(data["stack_hellinger_zero_dm"].astype(np.float32), 1e-4)
    h_tr = np.maximum(data["stack_hellinger_transformer"].astype(np.float32), 1e-4)

    if len(int_s_arr) > 1:
        for arr_bg, col_bg in ((h_mean, PALETTE["muted"]), (h_on, PALETTE["reg"]), (h_zdm, PALETTE["dm"]), (h_tr, PALETTE["spot"])):
            ax_conv.plot(int_s_arr, arr_bg, color=col_bg, lw=0.75, alpha=0.25)
        sub_t_s = int_s_arr[: s_slot + 1]
        ax_conv.plot(sub_t_s, h_mean[: s_slot + 1], color=PALETTE["muted"], lw=1.35, ls="--", label="Mean-PSF")
        ax_conv.plot(sub_t_s, h_on[: s_slot + 1], color=PALETTE["reg"], lw=1.35, ls="-.", label="On-Axis")
        ax_conv.plot(sub_t_s, h_zdm[: s_slot + 1], color=PALETTE["dm"], lw=1.45, label="0-DM")
        ax_conv.plot(sub_t_s, h_tr[: s_slot + 1], color=PALETTE["spot"], lw=1.75, marker="o", ms=2.6, label="PSFR")
        ax_conv.axvline(t_int_s, color=PALETTE["navy"], lw=0.95, ls=":")
        ax_conv.set_yscale("log")
        y_lo = min(float(np.min(h_tr)) * 0.65, 3e-3)
        y_hi = max(float(np.max(h_mean)), float(np.max(h_on)), float(np.max(h_zdm)), 0.15) * 9.5
        ax_conv.set_ylim(y_lo, y_hi)
        t_span = max(0.2, float(int_s_arr[-1] - int_s_arr[0]))
        ax_conv.set_xlim(float(int_s_arr[0]) - 0.03 * t_span, float(int_s_arr[-1]) + 0.04 * t_span)
        ax_conv.set_title("Bias-Floor Convergence", pad=5)
        ax_conv.set_xlabel("Stacked Integration T (s)")
        ax_conv.set_ylabel(r"Off-Axis Hellinger $d_H$")
        ax_conv.grid(True, which="both", color=PALETTE["panel"], lw=0.5)
        ax_conv.legend(
            loc="upper right",
            ncol=2,
            columnspacing=0.65,
            handlelength=1.35,
            frameon=True,
            facecolor=PALETTE["bg"],
            edgecolor=PALETTE["panel_border"],
        )
    else:
        vals_1 = [float(h_on[0]), float(h_mean[0]), float(h_zdm[0]), float(h_tr[0])]
        ax_conv.bar(
            np.arange(4),
            vals_1,
            color=[PALETTE["reg"], PALETTE["muted"], PALETTE["dm"], PALETTE["spot"]],
            edgecolor=PALETTE["ink"],
            lw=0.75,
        )
        ax_conv.set_xticks(np.arange(4))
        ax_conv.set_xticklabels(["On", "Mean", "0-DM", "PSFR"])
        ax_conv.set_title(f"Off-Axis Error (T={t_int_s:.2f} s)", pad=5)
        ax_conv.set_ylabel(r"Hellinger $d_H$")
    return fig


def spin2_whisker_endpoints(
    x: np.ndarray,
    y: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    *,
    scale_arcsec_per_e: float = 11.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute spin-2 quadrupole stick endpoints ``theta = 0.5 * atan2(e2, e1)`` in ``+y``-up coordinates."""
    mag = np.hypot(e1, e2)
    theta = 0.5 * np.arctan2(e2, e1)
    half_len = 0.5 * scale_arcsec_per_e * mag
    dx = half_len * np.cos(theta)
    dy = half_len * np.sin(theta)
    return x - dx, x + dx, y - dy, y + dy, mag, theta


def _render_fig02_frame(
    data: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    run_idx: int,
    band_idx: int,
    *,
    dpi: int,
) -> plt.Figure:
    fig = _new_journal_fig(5.40, dpi)
    is_preview = bool(manifest.get("is_preview", False))
    run_id = str(data["run_ids"][run_idx])
    band_nm = float(data["bands_nm"][band_idx])
    band_label = "J (1250 nm)" if abs(band_nm - 1250.0) < 100.0 else f"K ({band_nm:.0f} nm)"

    _draw_figure_header(
        fig,
        f"{MODEL_DISPLAY_NAME} — Wide-Field Whisker Weather",
        f"Run: {run_id}  |  Band: {band_label}  |  21″ × 21″ FoV  |  Scale: |e| = 0.20 ⇔ 2.4″",
        is_preview=is_preview,
    )

    gs = GridSpec(2, 4, figure=fig, left=0.108, right=0.980, top=0.852, bottom=0.092, hspace=0.36, wspace=0.14)
    xy = data["field_xy_arcsec"].astype(np.float32)
    # Subsample smoothly if dense so sticks remain crisp and non-overlapping
    if len(xy) > 100:
        keep = np.arange(0, len(xy), max(1, len(xy) // 81))
    else:
        keep = np.arange(len(xy))
    xk = xy[keep, 0]
    yk = xy[keep, 1]

    col_titles = (
        f"{SIMULATOR_DISPLAY_NAME} Truth",
        "Mean-PSF Baseline",
        "Transformer",
        "Residual δe",
    )
    row_configs = (
        ("core", "Core (r ≤ 2.44 λ/D)"),
        ("wing", "Wings (r > 16 λ/D)"),
    )
    scale_s = 12.0

    for row_i, (reg_key, row_label) in enumerate(row_configs):
        e1_t = data[f"{reg_key}_true_e1"][run_idx, band_idx, keep]
        e2_t = data[f"{reg_key}_true_e2"][run_idx, band_idx, keep]
        e1_m = data[f"{reg_key}_mean_psf_e1"][run_idx, band_idx, keep]
        e2_m = data[f"{reg_key}_mean_psf_e2"][run_idx, band_idx, keep]
        e1_p = data[f"{reg_key}_transformer_e1"][run_idx, band_idx, keep]
        e2_p = data[f"{reg_key}_transformer_e2"][run_idx, band_idx, keep]
        e1_d = e1_p - e1_t
        e2_d = e2_p - e2_t

        panels = [
            (e1_t, e2_t, PALETTE["navy"], PALETTE["bg"]),
            (e1_m, e2_m, PALETTE["dm_dark"], "#FBF6F5"),
            (e1_p, e2_p, PALETTE["spot"], "#F4FAFD"),
            (e1_d, e2_d, PALETTE["omega_dark"], PALETTE["panel"]),
        ]
        for col_i, (e1_v, e2_v, stick_col, bg_col) in enumerate(panels):
            ax = fig.add_subplot(gs[row_i, col_i])
            ax.set_facecolor(bg_col)
            x0, x1, y0, y1, mag, _th = spin2_whisker_endpoints(
                xk,
                yk,
                e1_v,
                e2_v,
                scale_arcsec_per_e=scale_s,
            )
            segs_x = np.stack((x0, x1), axis=-1)
            segs_y = np.stack((y0, y1), axis=-1)
            for sx, sy in zip(segs_x, segs_y):
                ax.plot(sx, sy, color=stick_col, lw=1.25, solid_capstyle="round")
            ax.scatter([0.0], [0.0], marker="+", s=26, color=PALETTE["ink"], lw=0.9, zorder=5)

            mean_mag = float(np.mean(mag))
            stat_txt = f"⟨|δe|⟩ = {mean_mag:.3f}" if col_i == 3 else f"⟨|e|⟩ = {mean_mag:.2f}"
            if row_i == 0 and col_i == 3:
                # Reference |e| = 0.20 scale bar shifted well clear of right spine & residual dots
                ref_len = 0.20 * scale_s
                ax.plot([7.8 - ref_len, 7.8], [10.3, 10.3], color=PALETTE["ink"], lw=2.0)
                ax.text(
                    7.8 - 0.5 * ref_len,
                    9.3,
                    "|e|=0.20",
                    fontsize=8.5,
                    ha="center",
                    va="top",
                    color=PALETTE["ink"],
                    bbox={"boxstyle": "round,pad=0.10", "facecolor": PALETTE["bg"], "edgecolor": "none", "alpha": 0.90},
                )

            ax.set_xlim(-12.2, 12.2)
            ax.set_ylim(-12.2, 12.2)
            ax.set_aspect("equal")
            if row_i == 0:
                ax.set_title(f"{col_titles[col_i]}\n{stat_txt}", pad=4, fontsize=8.6)
            else:
                ax.set_title(stat_txt, pad=4, fontsize=8.6)
            if col_i == 0:
                ax.set_ylabel(f"{row_label}\ny (arcsec)")
            else:
                ax.set_yticklabels([])
            if row_i == 1:
                ax.set_xlabel("x (arcsec)")
            else:
                ax.set_xticklabels([])
            ax.set_xticks([-10, 0, 10])
            ax.set_yticks([-10, 0, 10])
            ax.grid(True, color=PALETTE["divider"], lw=0.45, alpha=0.55)
    return fig


def _render_fig03_frame(
    data: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    frame_slot: int,
    *,
    dpi: int,
) -> plt.Figure:
    fig = _new_journal_fig(5.00, dpi)
    is_preview = bool(manifest.get("is_preview", False))
    t_ms = float(data["time_ms"][frame_slot])
    t_max_ms = float(data["time_ms"][-1])

    _draw_figure_header(
        fig,
        f"{MODEL_DISPLAY_NAME} — Pupil PCA & Ω Exchange",
        f"Subaru D = 7.92 m  |  t = {t_ms:5.1f} ms  |  400 Ω Registers",
        is_preview=is_preview,
    )

    gs_top = GridSpec(
        1,
        5,
        figure=fig,
        width_ratios=[1.0, 1.0, 1.0, 0.20, 1.18],
        left=0.082,
        right=0.978,
        top=0.875,
        bottom=0.555,
        wspace=0.16,
    )
    gs_bot = GridSpec(1, 3, figure=fig, left=0.085, right=0.975, top=0.430, bottom=0.148, wspace=0.26)

    pca_grid = data["pca_rgb_grid"].astype(np.float32)  # [P_sel, T_vis, G, G, 3]
    pair_labels = data["pair_labels_one_based"]
    pca_vars = data["pca_explained_variance_ratio"]
    n_p = pca_grid.shape[0]

    for slot_i in range(3):
        p_idx = min(slot_i, n_p - 1)
        ax = fig.add_subplot(gs_top[0, slot_i])
        rgb = pca_grid[p_idx, frame_slot].copy()
        outside = rgb[..., 0] < 0.0
        bg_rgb = np.array(mcolors.to_rgb(PALETTE["panel"]), dtype=np.float32)
        rgb[outside] = bg_rgb
        ax.imshow(np.clip(rgb, 0.0, 1.0), origin="lower", interpolation="nearest", extent=[-1.0, 1.0, -1.0, 1.0])
        var_pct = 100.0 * float(np.sum(pca_vars[p_idx]))
        ax.set_title(f"Pair {int(pair_labels[p_idx])} ({var_pct:.0f}% var)", pad=5)
        ax.set_xticks([-1.0, 0.0, 1.0])
        ax.set_yticks([-1.0, 0.0, 1.0])
        if slot_i == 0:
            ax.set_ylabel("Pupil y / R")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Pupil x / R")

    # Top-5 (after spacer col 3): Token & LayerScale RMS evolution across encoder pairs
    ax_nrm = fig.add_subplot(gs_top[0, 4])
    tok_rms = data["pair_token_rms"]
    ls_rms = data["pair_layerscale_rms"]
    x_pairs = np.arange(1, len(tok_rms) + 1)
    ax_nrm.plot(x_pairs, tok_rms[:, 0], color=PALETTE["spot"], marker="o", ms=3.0, lw=1.3, label="Spots")
    ax_nrm.plot(x_pairs, tok_rms[:, 1], color=PALETTE["dm"], marker="s", ms=3.0, lw=1.3, label="DM")
    ax_nrm.plot(x_pairs, tok_rms[:, 2], color=PALETTE["reg"], marker="^", ms=3.0, lw=1.3, label="Reg")
    ax_nrm.plot(x_pairs, ls_rms * 10.0, color=PALETTE["omega"], ls="--", lw=1.2, label="10×LS")
    rms_top = max(float(np.max(tok_rms)), float(np.max(ls_rms * 10.0)), 0.8) * 1.42
    ax_nrm.set_ylim(0.0, rms_top)
    ax_nrm.set_title("Token RMS by Pair", pad=5)
    ax_nrm.set_xlabel("Encoder Pair")
    ax_nrm.set_ylabel("Feature RMS")
    ax_nrm.grid(True, color=PALETTE["panel"], lw=0.6)
    ax_nrm.legend(
        loc="upper left",
        ncol=2,
        columnspacing=0.7,
        handlelength=1.4,
        frameon=True,
        facecolor=PALETTE["bg"],
        edgecolor=PALETTE["panel_border"],
    )

    # Bottom: 3 Omega register-only attention matrices [R_sel, 4*T, 4*T] at stages (2, 6, 10)
    reg_mats = data["omega_register_attn"].astype(np.float32)
    reg_labels = data["omega_stage_labels_one_based"]
    n_r = reg_mats.shape[0]
    t_axis_max = 200.0 if t_max_ms >= 180.0 else float(t_max_ms)
    t_ticks = [0.0, 0.5 * t_axis_max, t_axis_max]
    im_last = None
    for r_slot in range(3):
        r_idx = min(r_slot, n_r - 1)
        ax_r = fig.add_subplot(gs_bot[0, r_slot])
        mat = np.log10(np.clip(reg_mats[r_idx], 1e-4, 1.0))
        im_last = ax_r.imshow(
            mat,
            cmap="Purples",
            vmin=-3.6,
            vmax=-0.6,
            origin="lower",
            extent=[0.0, t_axis_max, 0.0, t_axis_max],
        )
        ax_r.axvline(t_ms, color=PALETTE["dm"], lw=0.95, ls="--")
        ax_r.axhline(t_ms, color=PALETTE["dm"], lw=0.95, ls="--")
        ax_r.set_xticks(t_ticks)
        ax_r.set_yticks(t_ticks)
        ax_r.set_xticklabels([f"{v:.0f}" for v in t_ticks])
        ax_r.set_title(f"Ω Stage {int(reg_labels[r_idx])} ({reg_mats.shape[-1]}×{reg_mats.shape[-1]})", pad=5)
        ax_r.set_xlabel("Key Time (ms)")
        if r_slot == 0:
            ax_r.set_ylabel("Query Time (ms)")
            ax_r.set_yticklabels([f"{v:.0f}" for v in t_ticks])
        else:
            ax_r.set_yticklabels([])

    if im_last is not None:
        cax = fig.add_axes([0.35, 0.044, 0.32, 0.018])
        cb = fig.colorbar(im_last, cax=cax, orientation="horizontal")
        cb.set_ticks([-3.5, -2.0, -0.6])
        cb.set_ticklabels(["-3.5", "-2.0", "-0.6 log₁₀ P(Ω)"])
    return fig


def _render_fig04_frame(
    data: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    step_idx: int,
    *,
    dpi: int,
) -> plt.Figure:
    fig = _new_journal_fig(5.50, dpi)
    is_preview = bool(manifest.get("is_preview", False))
    queries = data["walk_queries"]
    qx, qy, qwl = (float(v) for v in queries[step_idx])
    fov_count = int(data["walk_fov_count"])
    phase_tag = "FoV Walk" if step_idx < fov_count else "Chromatic Sweep"

    _draw_figure_header(
        fig,
        f"{MODEL_DISPLAY_NAME} — Continuous (x, y, λ) Raycast",
        f"{phase_tag}: ({qx:+.1f}″, {qy:+.1f}″, λ = {qwl:.0f} nm)",
        is_preview=is_preview,
    )

    gs_top = GridSpec(1, 3, figure=fig, left=0.090, right=0.975, top=0.885, bottom=0.605, wspace=0.34)
    gs_bot = GridSpec(1, 3, figure=fig, left=0.090, right=0.975, top=0.405, bottom=0.090, wspace=0.34)

    # Top-1: 21" x 21" FoV trajectory map (+y up)
    ax_fov = fig.add_subplot(gs_top[0, 0])
    ax_fov.set_facecolor(PALETTE["panel"])
    ax_fov.plot(queries[:fov_count, 0], queries[:fov_count, 1], color=PALETTE["navy"], lw=1.2, ls="--")
    ax_fov.scatter(queries[:fov_count, 0], queries[:fov_count, 1], s=18, color=PALETTE["spot"], zorder=3)
    ax_fov.scatter([qx], [qy], s=75, facecolor=PALETTE["query"], edgecolor=PALETTE["ink"], lw=1.2, zorder=5)
    for r_z in (7.5, 10.5):
        c_z = mpatches.Circle((0.0, 0.0), r_z, fill=False, edgecolor=PALETTE["divider"], ls=":", lw=0.8)
        ax_fov.add_patch(c_z)
    ax_fov.set_xlim(-11.5, 11.5)
    ax_fov.set_ylim(-11.5, 11.5)
    ax_fov.set_aspect("equal")
    ax_fov.set_title("Science Query FoV (±10.5″)", pad=5)
    ax_fov.set_xlabel("Field x (arcsec)")
    ax_fov.set_ylabel("Field y (arcsec)")

    # Top-2: Query-sliced 32x32 pupil key attention
    ax_att = fig.add_subplot(gs_top[0, 1])
    att_map = data["walk_pupil_attn"][step_idx].astype(np.float32)
    att_disp = att_map / max(float(np.max(att_map)), 1e-12)
    im_att = ax_att.imshow(att_disp, cmap="YlGnBu", vmin=0.0, vmax=1.0, origin="lower", extent=[-1.0, 1.0, -1.0, 1.0])
    ax_att.set_title("Pupil Key Attention (Q→K)", pad=5)
    ax_att.set_xlabel("Pupil x / R")
    ax_att.set_ylabel("Pupil y / R")
    cax_att = fig.add_axes([0.415, 0.512, 0.215, 0.014])
    cb_att = fig.colorbar(im_att, cax=cax_att, orientation="horizontal")
    cb_att.set_ticks([0.0, 0.5, 1.0])
    cb_att.set_ticklabels(["0", "0.5", "1.0 peak-norm."])

    # Top-3: Spot-vs-DM Key Attention Gauge + walk evolution
    ax_g = fig.add_subplot(gs_top[0, 2])
    spot_f = 100.0 * data["walk_spot_fraction"]
    dm_f = 100.0 * data["walk_dm_fraction"]
    idx_x = np.arange(len(queries))
    ax_g.fill_between(idx_x, 0.0, spot_f, color=PALETTE["spot_soft"], edgecolor=PALETTE["spot"], lw=1.2, label="Spots")
    ax_g.fill_between(idx_x, spot_f, spot_f + dm_f, color=PALETTE["dm_soft"], edgecolor=PALETTE["dm"], lw=1.2, label="DM")
    ax_g.axvline(step_idx, color=PALETTE["ink"], lw=1.1, ls="--")
    ax_g.set_xlim(-0.6, max(0.6, len(queries) - 0.4))
    ax_g.set_ylim(0.0, 100.0)
    ax_g.set_title(f"Gauge: {spot_f[step_idx]:.0f}% Spot / {dm_f[step_idx]:.0f}% DM", pad=5)
    ax_g.set_xlabel("Query Step (FoV → λ)")
    ax_g.set_ylabel("Attention Share (%)")
    ax_g.legend(loc="lower right", frameon=True, facecolor=PALETTE["bg"], edgecolor=PALETTE["panel_border"])

    # Bottom-1: Angular-scaled PSF stamp (mas scale grows as lambda / 1250 nm!)
    ax_psf = fig.add_subplot(gs_bot[0, 0])
    geom_meta = manifest["optical_geometry"]
    mas_per_px = float(geom_meta["pixel_scale_j_mas"]) * (qwl / float(geom_meta["phase_ref_wavelength_nm"]))
    psf_p = _psf_log10(data["walk_psf_pred"][step_idx], floor_dex=-4.0)
    psf_t = _psf_log10(data["walk_psf_true"][step_idx], floor_dex=-4.0)
    s_side = psf_p.shape[0]
    half = s_side // 2
    split_st = np.concatenate((psf_t[:, :half], psf_p[:, half:]), axis=1)
    ext_mas = half * mas_per_px * 0.001  # arcsec
    ax_psf.imshow(split_st, cmap="inferno", vmin=-4.0, vmax=0.0, origin="lower", extent=[-ext_mas, ext_mas, -ext_mas, ext_mas])
    ax_psf.axvline(0.0, color="#FFFFFF", lw=1.0, ls="--")
    ax_psf.text(-0.92 * ext_mas, 0.78 * ext_mas, "Truth", color="#FFFFFF", fontsize=8.5, fontweight="bold")
    ax_psf.text(0.10 * ext_mas, 0.78 * ext_mas, "Pred", color=PALETTE["query"], fontsize=8.5, fontweight="bold")
    ax_psf.set_title(f"PSF Stamp ({mas_per_px:.1f} mas/px)", pad=5)
    ax_psf.set_xlabel("Δx (arcsec)")
    ax_psf.set_ylabel("Δy (arcsec)")

    # Bottom-2: Radial profile in lambda/D (stationary walk-wide y-limits across all steps)
    ax_rad = fig.add_subplot(gs_bot[0, 1])
    r_ld = data["radial_centers_lam_d"]
    eps = 1e-11
    all_rad_true = np.log10(np.maximum(data["walk_radial_true"], eps))
    all_rad_pred = np.log10(np.maximum(data["walk_radial_pred"], eps))
    ax_rad.plot(r_ld, all_rad_true[step_idx], color=PALETTE["ink"], lw=1.5, label="Truth")
    ax_rad.plot(r_ld, all_rad_pred[step_idx], color=PALETTE["spot"], lw=1.35, ls="--", label="Pred")
    ax_rad.axvline(2.44, color=PALETTE["muted"], lw=0.75, ls=":")
    ax_rad.axvline(16.0, color=PALETTE["navy"], lw=0.75, ls="--")
    ax_rad.set_xlim(0.0, min(32.0, float(r_ld.max())))
    all_rad_vals = np.concatenate((all_rad_true.ravel(), all_rad_pred.ravel()))
    finite_rad = all_rad_vals[np.isfinite(all_rad_vals)]
    if finite_rad.size > 0:
        rad_lo = float(np.min(finite_rad))
        rad_hi = float(np.max(finite_rad))
        rad_span = max(0.5, rad_hi - rad_lo)
        ax_rad.set_ylim(rad_lo - 0.06 * rad_span, rad_hi + 0.08 * rad_span)
    else:
        ax_rad.set_ylim(-11.0, 0.0)
    ax_rad.set_title("Radial Profile (λ/D)", pad=5)
    ax_rad.set_xlabel("Radius r (λ/D)")
    ax_rad.set_ylabel("log₁₀ Intensity")
    ax_rad.legend(loc="upper right", frameon=True, facecolor=PALETTE["bg"], edgecolor=PALETTE["panel_border"])

    # Bottom-3: Radial MTF vs u / (D / lambda) showing exact cutoff at 1.0 (stationary walk-wide y-limits)
    ax_mtf = fig.add_subplot(gs_bot[0, 2])
    u_n = data["mtf_centers_u_norm"]
    ax_mtf.plot(u_n, data["walk_mtf_true"][step_idx], color=PALETTE["ink"], lw=1.5, label="Truth")
    ax_mtf.plot(u_n, data["walk_mtf_pred"][step_idx], color=PALETTE["dm"], lw=1.35, ls="--", label="Pred")
    ax_mtf.axvline(1.0, color=PALETTE["navy"], lw=0.95, ls=":", label="u = D/λ")
    ax_mtf.set_xlim(0.0, min(1.35, float(u_n.max())))
    all_mtf_vals = np.concatenate(
        (
            np.asarray(data["walk_mtf_true"], dtype=np.float64).ravel(),
            np.asarray(data["walk_mtf_pred"], dtype=np.float64).ravel(),
        )
    )
    finite_mtf = all_mtf_vals[np.isfinite(all_mtf_vals)]
    mtf_top = max(0.45, float(np.max(finite_mtf)) * 1.08) if finite_mtf.size > 0 else 1.08
    ax_mtf.set_ylim(-0.02, mtf_top)
    ax_mtf.set_title("Optical MTF & Cutoff", pad=5)
    ax_mtf.set_xlabel("Spatial Freq u / (D/λ)")
    ax_mtf.set_ylabel("Radial MTF")
    ax_mtf.legend(loc="upper right", frameon=True, facecolor=PALETTE["bg"], edgecolor=PALETTE["panel_border"])
    return fig


def _render_fig05_frame(
    data: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    wipe_progress: float,
    stack_slot: int | None = None,
    *,
    dpi: int,
) -> plt.Figure:
    """Render PRIME 0.2->10.0 s crowded off-axis field + Δmag=4.5 companion 4-way subtraction."""
    fig = _new_journal_fig(5.20, dpi)
    is_preview = bool(manifest.get("is_preview", False))
    f_xy = data["field_xy_arcsec"]
    dmag = float(data["companion_dmag"])
    sep_ld = float(data["companion_sep_lam_d"])

    int_s_arr = data["stack_integration_s"].astype(np.float32)
    win_cnt_arr = data["stack_window_counts"].astype(np.int64)
    s_slot = (len(int_s_arr) - 1) if stack_slot is None else int(stack_slot)
    t_int_s = float(int_s_arr[s_slot])
    t_max_s = float(int_s_arr[-1])
    k_win = int(win_cnt_arr[s_slot])
    tot_win = int(data["stack_num_windows"])
    tot_frames = int(data["stack_total_frames"])

    _draw_figure_header(
        fig,
        f"{MODEL_DISPLAY_NAME} — {t_max_s:.1f} s Crowded-Field Subtraction",
        f"Off-Axis ({float(f_xy[0]):+.1f}″, {float(f_xy[1]):+.1f}″)  |  T = {t_int_s:4.1f} s ({k_win}/{tot_win} win, {tot_frames:,} frames)  |  Δmag = {dmag:.1f} @ {sep_ld:.1f} λ/D",
        is_preview=is_preview,
    )

    gs_top = GridSpec(
        1,
        5,
        figure=fig,
        width_ratios=[0.92, 0.24, 1.00, 0.22, 0.94],
        left=0.080,
        right=0.978,
        top=0.875,
        bottom=0.555,
        wspace=0.14,
    )
    gs_bot = GridSpec(1, 4, figure=fig, left=0.096, right=0.978, top=0.430, bottom=0.148, wspace=0.18)

    obs = data["stack_observed_electrons"][s_slot].astype(np.float32)
    sig = np.maximum(data["stack_sigma_electrons"][s_slot].astype(np.float32), 1.0)
    res_all = data["stack_residual_electrons"][s_slot].astype(np.float32)  # [4, H, W]
    methods = [str(m) for m in data["method_names"]]
    comp_yx = data["companion_yx_px"].astype(np.float32)
    star_yx = data["star_yx_px"].astype(np.float32)
    px_mas = float(data["pixel_scale_mas"])
    side_px = obs.shape[0]
    fov_s = side_px * px_mas * 0.001

    # Top-1: Observed crowded field at T_k with animated curtain wipe to PSFR residual
    ax_obs = fig.add_subplot(gs_top[0, 0])
    obs_log = np.log10(np.clip(obs, 1.0, None))
    obs_norm = (obs_log - 1.0) / max(float(np.percentile(obs_log, 99.7)) - 1.0, 1.0)
    obs_rgb = matplotlib.colormaps["inferno"](np.clip(obs_norm, 0.0, 1.0))[..., :3]
    tr_snr_map = np.clip((res_all[-1] / sig + 5.0) / 10.0, 0.0, 1.0)
    tr_rgb = matplotlib.colormaps["RdBu_r"](tr_snr_map)[..., :3]

    wipe_col = int(round(np.clip(wipe_progress, 0.0, 1.0) * side_px))
    comp_rgb = obs_rgb.copy()
    if wipe_col > 0:
        comp_rgb[:, :wipe_col, :] = tr_rgb[:, :wipe_col, :]
    ax_obs.imshow(comp_rgb, origin="lower", extent=[0.0, fov_s, 0.0, fov_s])
    if 0 < wipe_col < side_px:
        wipe_x_s = wipe_col * px_mas * 0.001
        ax_obs.axvline(wipe_x_s, color=PALETTE["query"], lw=1.4)
    if wipe_progress >= 0.22:
        ax_obs.text(
            0.04 * fov_s,
            0.90 * fov_s,
            "±5σ Res.",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["ink"],
            bbox={"boxstyle": "round,pad=0.10", "facecolor": PALETTE["bg"], "edgecolor": "none", "alpha": 0.88},
        )
    if 0.0 < wipe_progress <= 0.78:
        ax_obs.text(
            0.96 * fov_s,
            0.90 * fov_s,
            "Obs.",
            fontsize=8.5,
            fontweight="bold",
            ha="right",
            color="#FFFFFF",
            bbox={"boxstyle": "round,pad=0.10", "facecolor": PALETTE["ink"], "edgecolor": "none", "alpha": 0.75},
        )

    comp_x_s = float(comp_yx[1]) * px_mas * 0.001
    comp_y_s = float(comp_yx[0]) * px_mas * 0.001
    ax_obs.add_patch(mpatches.Circle((comp_x_s, comp_y_s), 0.14, fill=False, edgecolor=PALETTE["query"], lw=1.3))
    ax_obs.set_title(f"Crowded Field ({t_int_s:.1f} s)", pad=5)
    ax_obs.set_xlabel("Δα (arcsec)")
    ax_obs.set_ylabel("Δδ (arcsec)")

    # Top-2 (col 2 after spacer col 1): Companion Detection SNR vs Integration T (or bars when W == 1)
    short_names = ["On-Axis", "Mean-Off", "0-DM", "PSFR"]
    snr_curves = data["stack_companion_snr"].astype(np.float32)  # [M, 4]
    snrs = snr_curves[s_slot]
    bar_cols = [PALETTE["reg"], PALETTE["muted"], PALETTE["dm"], PALETTE["spot"]]
    ax_snr = fig.add_subplot(gs_top[0, 2])
    if len(int_s_arr) > 1:
        for mi_c in range(4):
            ax_snr.plot(int_s_arr, snr_curves[:, mi_c], color=bar_cols[mi_c], lw=0.75, alpha=0.25)
        t_sub_s = int_s_arr[: s_slot + 1]
        ax_snr.plot(t_sub_s, snr_curves[: s_slot + 1, 0], color=PALETTE["reg"], lw=1.3, ls="-.", label="On-Axis")
        ax_snr.plot(t_sub_s, snr_curves[: s_slot + 1, 1], color=PALETTE["muted"], lw=1.3, ls="--", label="Mean-Off")
        ax_snr.plot(t_sub_s, snr_curves[: s_slot + 1, 2], color=PALETTE["dm"], lw=1.4, label="0-DM")
        ax_snr.plot(
            t_sub_s,
            snr_curves[: s_slot + 1, 3],
            color=PALETTE["spot"],
            lw=1.8,
            marker="o",
            ms=2.5,
            label="PSFR",
        )
        ax_snr.axhline(5.0, color=PALETTE["navy"], lw=0.85, ls=":")
        ax_snr.axvline(t_int_s, color=PALETTE["ink"], lw=0.9, ls=":")
        snr_top = max(float(np.max(snr_curves)), 10.0) * 1.56
        ax_snr.set_ylim(0.0, snr_top)
        t_span = max(0.2, float(int_s_arr[-1] - int_s_arr[0]))
        ax_snr.set_xlim(float(int_s_arr[0]) - 0.03 * t_span, float(int_s_arr[-1]) + 0.04 * t_span)
        ax_snr.set_title(f"Companion SNR ({snrs[3]:.1f}σ)", pad=5)
        ax_snr.set_xlabel("Stacked Integration T (s)")
        ax_snr.set_ylabel("Matched-Filter SNR (σ)")
        ax_snr.grid(True, color=PALETTE["panel"], lw=0.5)
        ax_snr.legend(
            loc="upper left",
            ncol=2,
            columnspacing=0.65,
            handlelength=1.3,
            frameon=True,
            facecolor=PALETTE["bg"],
            edgecolor=PALETTE["panel_border"],
        )
    else:
        y_pos = np.arange(4)
        ax_snr.barh(y_pos, snrs, color=bar_cols, edgecolor=PALETTE["ink"], lw=0.75, height=0.60)
        ax_snr.axvline(5.0, color=PALETTE["navy"], lw=0.95, ls=":")
        ax_snr.set_yticks(y_pos)
        ax_snr.set_yticklabels(short_names)
        ax_snr.set_ylim(-0.55, 3.85)
        ax_snr.set_xlim(0.0, max(float(np.max(snrs)) * 1.38, 8.5))
        ax_snr.set_title("Companion Detection SNR", pad=5)
        ax_snr.set_xlabel("Matched-Filter SNR (σ)")

    # Top-3 (col 4 after spacer col 3): Photometry |Δmag| bias & Astrometry error (mas) at T_k
    ax_err = fig.add_subplot(gs_top[0, 4])
    dmag_b = np.abs(data["stack_photometry_dmag_bias"][s_slot].astype(np.float32))
    astro_e = data["stack_astrometry_error_mas"][s_slot].astype(np.float32)
    x_idx = np.arange(4)
    ax_err.bar(x_idx - 0.17, dmag_b * 100.0, width=0.34, color=PALETTE["dm_soft"], edgecolor=PALETTE["dm_dark"], label="100×|Δmag|")
    ax_err.bar(x_idx + 0.17, astro_e, width=0.34, color=PALETTE["spot_soft"], edgecolor=PALETTE["navy"], label="Astrom (mas)")
    err_top = max(float(np.max(np.abs(data["stack_photometry_dmag_bias"]) * 100.0)), float(np.max(data["stack_astrometry_error_mas"])), 2.0) * 1.42
    ax_err.set_ylim(0.0, err_top)
    ax_err.set_xticks(x_idx)
    ax_err.set_xticklabels(["On", "Mean", "0-DM", "PSFR"])
    ax_err.set_title(f"Errors @ T={t_int_s:.1f} s", pad=5)
    ax_err.set_ylabel("Error (0.01 mag / mas)")
    ax_err.legend(loc="upper right", frameon=True, facecolor=PALETTE["bg"], edgecolor=PALETTE["panel_border"])

    # Bottom row: 4-way zoomed subtraction residuals around host + Δmag=4.5 companion in [-5σ, +5σ]
    host_y, host_x = float(star_yx[0, 0]), float(star_yx[0, 1])
    win_r = 28
    y0 = max(0, int(round(host_y)) - win_r)
    y1 = min(side_px, y0 + 2 * win_r)
    x0 = max(0, int(round(host_x)) - win_r)
    x1 = min(side_px, x0 + 2 * win_r)
    ext_mas = [
        (x0 - host_x) * px_mas,
        (x1 - host_x) * px_mas,
        (y0 - host_y) * px_mas,
        (y1 - host_y) * px_mas,
    ]
    comp_dx_mas = (float(comp_yx[1]) - host_x) * px_mas
    comp_dy_mas = (float(comp_yx[0]) - host_y) * px_mas

    im_res = None
    for m_i in range(4):
        ax_m = fig.add_subplot(gs_bot[0, m_i])
        pull = (res_all[m_i, y0:y1, x0:x1] / sig[y0:y1, x0:x1]).astype(np.float32)
        im_res = ax_m.imshow(pull, cmap="RdBu_r", vmin=-5.0, vmax=5.0, origin="lower", extent=ext_mas)
        ax_m.scatter([0.0], [0.0], marker="+", s=34, color=PALETTE["ink"], lw=1.0)
        ax_m.add_patch(
            mpatches.Circle((comp_dx_mas, comp_dy_mas), 3.2 * px_mas, fill=False, edgecolor=PALETTE["query_dark"], lw=1.35)
        )
        title_s = short_names[m_i] if m_i != 2 else methods[2].replace("Zero-DM ", "0-DM ")
        ax_m.set_title(f"{title_s} ({snrs[m_i]:.1f}σ)", pad=5)
        ax_m.set_xlabel("Δx (mas)")
        if m_i == 0:
            ax_m.set_ylabel("Δy (mas)")
        else:
            ax_m.set_yticklabels([])

    if im_res is not None:
        cax = fig.add_axes([0.35, 0.044, 0.32, 0.018])
        cb = fig.colorbar(im_res, cax=cax, orientation="horizontal")
        cb.set_ticks([-5.0, 0.0, 5.0])
        cb.set_ticklabels(["-5σ", "0", "+5σ residual"])
    return fig


def _render_fig06_frame(
    data: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    frame_slot: int,
    *,
    dpi: int,
) -> plt.Figure:
    fig = _new_journal_fig(5.00, dpi)
    is_preview = bool(manifest.get("is_preview", False))
    t_ms = float(data["time_ms"][frame_slot])
    f_idx = int(data["frame_indices"][frame_slot])
    tube_k = int(data["tube_frames"])
    v_max = float(data["wind_mps"])

    has_pretrained_readout = bool(data.get("has_pretrained_readout", True))
    show_untrained_warn = not is_preview and not has_pretrained_readout
    _draw_figure_header(
        fig,
        f"{MODEL_DISPLAY_NAME} — {'MultiMAE & DM Dropout' if show_untrained_warn else 'Wind-Tube MultiMAE & DM Dropout'}",
        f"75% Spot Tubes (K = {tube_k} frames @ {v_max:.1f} m/s)  |  t = {t_ms:5.1f} ms",
        is_preview=is_preview,
        warning_badge_text=(
            "UNTRAINED READOUT — pass --pretrainer-checkpoint" if show_untrained_warn else None
        ),
    )

    gs_top = GridSpec(1, 4, figure=fig, left=0.085, right=0.896, top=0.875, bottom=0.550, wspace=0.25)
    gs_bot = GridSpec(1, 2, figure=fig, left=0.095, right=0.975, top=0.420, bottom=0.100, wspace=0.28)

    # Top-1: Spatiotemporal wind-tube mask kymograph across illuminated subapertures
    ax_kym = fig.add_subplot(gs_top[0, 0])
    illum_m = data["illuminated_mask"].astype(bool)
    vis_t = data["spot_visible_mask_time"][:, illum_m]  # [T_full, A]
    full_t = data["full_time_ms"]
    sub_stride = max(1, vis_t.shape[1] // 64)
    kym_slice = vis_t[:, ::sub_stride].T  # [A_sub, T_full]
    cmap_mask = mcolors.ListedColormap([PALETTE["masked_shwfs"], PALETTE["spot"]])
    ax_kym.imshow(
        kym_slice,
        cmap=cmap_mask,
        vmin=0,
        vmax=1,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        extent=[float(full_t[0]), float(full_t[-1]), 0, kym_slice.shape[0]],
    )
    ax_kym.axvline(t_ms, color=PALETTE["ink"], lw=1.1, ls="--")
    ax_kym.set_title(f"Wind Tubes (K={tube_k})", pad=5)
    ax_kym.set_xlabel("Time (ms)")
    ax_kym.set_ylabel("Subap Index")

    sh_true = data["shwfs_true_electrons"][frame_slot].astype(np.float32)
    sh_mask = data["shwfs_masked_electrons"][frame_slot].astype(np.float32)
    sh_drop = data["shwfs_recon_dmdrop_electrons"][frame_slot].astype(np.float32)
    vmax_e = max(float(np.nanpercentile(np.arcsinh(np.maximum(sh_true, 0.0) / 10.0), 99.5)), 1.0)

    cmap_sh = matplotlib.colormaps["Blues_r"].with_extremes(bad=PALETTE["masked_shwfs"])

    for col_i, (arr_e, title_e) in enumerate(
        (
            (sh_true, "True SHWFS"),
            (sh_mask, "75% Tube Mask"),
            (sh_drop, "DM-Drop Recon"),
        ),
        start=1,
    ):
        ax_s = fig.add_subplot(gs_top[0, col_i])
        disp_s = np.where(np.isnan(arr_e), np.nan, np.arcsinh(np.maximum(arr_e, 0.0) / 10.0))
        im_s = ax_s.imshow(disp_s, cmap=cmap_sh, vmin=0.0, vmax=vmax_e, origin="lower", interpolation="nearest")
        ax_s.set_title(title_e, pad=5)
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        if col_i == 2:
            ax_s.set_xlabel("Coral = Masked", fontsize=8.5, color=PALETTE["dm_dark"], labelpad=3)
        if col_i == 3:
            cax_s = fig.add_axes([0.910, 0.562, 0.012, 0.285])
            cb_s = fig.colorbar(im_s, cax=cax_s, orientation="vertical")
            cb_s.set_ticks([0.0, vmax_e])
            cb_s.set_ticklabels(["0", f"{int(round(math.sinh(vmax_e) * 10.0))} e⁻"])

    # Bottom-1: Dirichlet MultiMAE DM reconstruction (nm RMS OPD)
    dm_gt = data["dm_true_opd_nm"]
    dm_dir = data["dm_recon_dirichlet_opd_nm"]
    dm_drp = data["dm_recon_dmdrop_opd_nm"]
    dm_vis = data["dm_visible_mask_dirichlet"].astype(bool)
    t_pad = max(2.0, 0.03 * float(full_t[-1] - full_t[0]))

    ax_b1 = fig.add_subplot(gs_bot[0, 0])
    for ti in range(len(full_t)):
        if dm_vis[ti]:
            dt_half = float(data["cadence_s"]) * 500.0
            ax_b1.axvspan(float(full_t[ti]) - dt_half, float(full_t[ti]) + dt_half, color=PALETTE["spot_soft"], alpha=0.55)
    ax_b1.plot(full_t, dm_gt[:, 0], color=PALETTE["ink"], lw=1.4, label="True DM (nm OPD)")
    ax_b1.plot(full_t, dm_dir[:, 0], color=PALETTE["dm"], lw=1.3, ls="--", label="Dirichlet Recon")
    ax_b1.axvline(float(full_t[min(f_idx, len(full_t) - 1)]), color=PALETTE["navy"], lw=0.95, ls=":")
    b1_vals = np.concatenate((dm_gt[:, 0], dm_dir[:, 0]))
    b1_lo, b1_hi = float(np.min(b1_vals)), float(np.max(b1_vals))
    b1_span = max(10.0, b1_hi - b1_lo)
    ax_b1.set_xlim(float(full_t[0]) - t_pad, float(full_t[-1]) + t_pad)
    ax_b1.set_ylim(b1_lo - 0.08 * b1_span, b1_hi + 0.36 * b1_span)
    ax_b1.set_title(f"Dirichlet Budget (MSE {float(data['dm_mse_dirichlet']):.3f})", pad=5)
    ax_b1.set_xlabel("Exposure Time (ms)")
    ax_b1.set_ylabel("Mode 1 OPD (nm RMS)")
    ax_b1.legend(loc="upper right", frameon=True, facecolor=PALETTE["bg"], edgecolor=PALETTE["panel_border"])

    # Bottom-2: 100% Whole-Exposure DM Dropout reconstruction (nm RMS OPD)
    ax_b2 = fig.add_subplot(gs_bot[0, 1])
    ax_b2.plot(full_t, dm_gt[:, 0], color=PALETTE["ink"], lw=1.4, label="True Mode 1")
    ax_b2.plot(full_t, dm_drp[:, 0], color=PALETTE["omega_dark"], lw=1.35, ls="--", label="100% DM-Drop")
    b2_parts = [dm_gt[:, 0], dm_drp[:, 0]]
    if dm_gt.shape[1] > 2:
        ax_b2.plot(full_t, dm_gt[:, 2], color=PALETTE["muted"], lw=1.0, alpha=0.75, label="True Mode 3")
        ax_b2.plot(full_t, dm_drp[:, 2], color=PALETTE["spot"], lw=1.05, ls=":", label="Drop Mode 3")
        b2_parts.extend([dm_gt[:, 2], dm_drp[:, 2]])
    b2_all = np.concatenate(b2_parts)
    b2_lo, b2_hi = float(np.min(b2_all)), float(np.max(b2_all))
    b2_span = max(10.0, b2_hi - b2_lo)
    ax_b2.set_xlim(float(full_t[0]) - t_pad, float(full_t[-1]) + t_pad)
    ax_b2.set_ylim(b2_lo - 0.08 * b2_span, b2_hi + 0.38 * b2_span)
    ax_b2.axvline(float(full_t[min(f_idx, len(full_t) - 1)]), color=PALETTE["navy"], lw=0.95, ls=":")
    ax_b2.set_title(f"100% DM Dropout (MSE {float(data['dm_mse_dmdrop']):.3f})", pad=5)
    ax_b2.set_xlabel("Exposure Time (ms)")
    ax_b2.set_ylabel("Modal OPD (nm RMS)")
    ax_b2.legend(loc="upper right", ncol=2, frameon=True, facecolor=PALETTE["bg"], edgecolor=PALETTE["panel_border"])
    return fig


def _render_fig07_frame(
    data: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    cursor_idx: int,
    *,
    dpi: int,
) -> plt.Figure:
    fig = _new_journal_fig(5.60, dpi)
    is_preview = bool(manifest.get("is_preview", False))
    steps = data["steps"]
    cur_step = int(steps[cursor_idx])
    tot_upd = int(data["total_updates"])
    w_end = int(data["warmup_end_step"])
    c_start = int(data["cooldown_start_step"])

    _draw_figure_header(
        fig,
        f"{MODEL_DISPLAY_NAME} — WSD Frequency Waterfall",
        f"Step {cur_step} / {tot_upd}  |  .stable.pt @ {c_start}  |  1 − √τ Cooldown",
        is_preview=is_preview,
    )

    gs_top = GridSpec(1, 1, figure=fig, left=0.088, right=0.912, top=0.885, bottom=0.735)
    gs_mid = GridSpec(1, 2, figure=fig, left=0.088, right=0.912, top=0.650, bottom=0.415, wspace=0.18)
    gs_bot = GridSpec(1, 2, figure=fig, left=0.088, right=0.968, top=0.285, bottom=0.085, wspace=0.28)

    # Top: Twin-axis WSD LR (×10⁻⁴) on left axis + Muon / AdamW grad norms ‖g‖ on right axis
    ax_lr = fig.add_subplot(gs_top[0, 0])
    ax_grad = ax_lr.twinx()
    s_sub = steps[: cursor_idx + 1]
    lr_scaled = data["lr"] * 1e4
    muon_g = data["muon_grad_norm"]
    adamw_g = data["adamw_grad_norm"]
    ax_lr.plot(steps, lr_scaled, color=PALETTE["panel_border"], lw=1.0)
    (l_lr,) = ax_lr.plot(s_sub, lr_scaled[: cursor_idx + 1], color=PALETTE["navy"], lw=1.65, label="LR (×10⁻⁴)")
    (l_mu,) = ax_grad.plot(s_sub, muon_g[: cursor_idx + 1], color=PALETTE["spot"], lw=1.3, label="Muon ‖g‖")
    (l_ad,) = ax_grad.plot(s_sub, adamw_g[: cursor_idx + 1], color=PALETTE["dm"], lw=1.3, ls="--", label="AdamW ‖g‖")
    legend_handles = [l_lr, l_mu, l_ad]
    if w_end > 0:
        ax_lr.axvline(w_end, color=PALETTE["muted"], lw=0.85, ls=":")
    if 0 < c_start < tot_upd:
        l_st = ax_lr.axvline(c_start, color=PALETTE["omega_dark"], lw=1.05, ls="--", label=".stable.pt")
        legend_handles.append(l_st)
    ax_lr.axvline(cur_step, color=PALETTE["ink"], lw=1.05, ls=":")
    s_pad = max(1.0, 0.01 * float(max(int(steps[-1]) - int(steps[0]), 1)))
    ax_lr.set_xlim(float(steps[0]) - s_pad, float(max(int(steps[-1]), 1)) + s_pad)
    ax_lr.set_ylim(0.0, max(float(np.nanmax(lr_scaled)), 0.5) * 1.44)
    g_max = max(float(np.nanmax(muon_g)), float(np.nanmax(adamw_g)), 0.5)
    ax_grad.set_ylim(0.0, g_max * 1.44)
    ax_lr.set_ylabel("LR (×10⁻⁴)", color=PALETTE["navy"])
    ax_grad.set_ylabel("Grad ‖g‖", color=PALETTE["dm_dark"])
    ax_lr.legend(
        handles=legend_handles,
        loc="upper right",
        ncol=len(legend_handles),
        columnspacing=0.9,
        frameon=True,
        facecolor=PALETTE["bg"],
        edgecolor=PALETTE["panel_border"],
    )
    ax_lr.grid(True, color=PALETTE["panel"], lw=0.5)

    # Middle: Step x Focal Radius (lam/D) dex kymographs (MSE vs Squared Hellinger + Consistency)
    r_bins = data["radial_centers_lam_d"]
    dex_h = data["dex_waterfall_hellinger"].copy()
    dex_m = data["dex_waterfall_mse"].copy()
    dex_c = data["dex_waterfall_consistency"].copy()
    has_mse = bool(data["has_mse_comparison"]) and np.isfinite(dex_m).any()
    has_cons = bool(data["has_consistency_branch"]) and np.isfinite(dex_c).any()

    # Replace post-cooldown Hellinger rows with consistency branch in right waterfall when present to highlight tightening
    dex_right = dex_h.copy()
    if has_cons:
        valid_c = np.isfinite(dex_c)
        dex_right = np.where(valid_c, dex_c, dex_right)
    dex_left = dex_m if has_mse else dex_h.copy()

    # Mask steps > cursor_idx during progressive animation
    mask_future = np.arange(len(steps)) > cursor_idx
    disp_left = dex_left.copy()
    disp_right = dex_right.copy()
    disp_left[mask_future] = np.nan
    disp_right[mask_future] = np.nan

    cmap_wf = matplotlib.colormaps["magma_r"].with_extremes(bad=PALETTE["panel"])
    vmax_dex = max(
        0.25,
        float(np.nanpercentile(dex_h, 97.0)),
        float(np.nanpercentile(dex_m, 97.0)) if has_mse else 0.0,
    )
    ext_wf = [
        float(steps[0]),
        max(float(steps[-1]), float(steps[0]) + 1.0),
        float(r_bins[0]),
        float(min(32.0, r_bins[-1])),
    ]
    r_sel = r_bins <= 32.0

    ax_w1 = fig.add_subplot(gs_mid[0, 0])
    ax_w1.imshow(
        disp_left[:, r_sel].T,
        cmap=cmap_wf,
        vmin=0.0,
        vmax=vmax_dex,
        aspect="auto",
        origin="lower",
        extent=ext_wf,
    )
    ax_w1.axhline(2.44, color="#FFFFFF", lw=0.85, ls=":")
    ax_w1.axhline(16.0, color="#67D4F8", lw=1.05, ls="--")
    if 0 < c_start < tot_upd:
        ax_w1.axvline(c_start, color=PALETTE["omega_dark"], lw=0.95, ls="--")
    ax_w1.set_title("Pixel MSE Radial Error (dex)" if has_mse else "Baseline Radial Error (dex)", pad=4)
    ax_w1.set_xlabel("Update Step")
    ax_w1.set_ylabel("Radius r (λ/D)")

    ax_w2 = fig.add_subplot(gs_mid[0, 1])
    im_wf = ax_w2.imshow(
        disp_right[:, r_sel].T,
        cmap=cmap_wf,
        vmin=0.0,
        vmax=vmax_dex,
        aspect="auto",
        origin="lower",
        extent=ext_wf,
    )
    ax_w2.axhline(2.44, color="#FFFFFF", lw=0.85, ls=":")
    ax_w2.axhline(16.0, color="#67D4F8", lw=1.05, ls="--")
    if 0 < c_start < tot_upd:
        ax_w2.axvline(c_start, color=PALETTE["omega_dark"], lw=0.9, ls="--")
    ax_w2.set_title("Sq. Hellinger + .stable.pt Branch", pad=4)
    ax_w2.set_xlabel("Update Step")
    ax_w2.set_yticklabels([])

    cax_wf = fig.add_axes([0.922, 0.420, 0.014, 0.230])
    cb_wf = fig.colorbar(im_wf, cax=cax_wf)
    cb_wf.set_label("dex", fontsize=8.5)

    # Bottom-1: Radial dex slice at cur_step
    ax_s1 = fig.add_subplot(gs_bot[0, 0])
    if has_mse and np.isfinite(dex_m[cursor_idx]).any():
        ax_s1.plot(r_bins, dex_m[cursor_idx], color=PALETTE["dm"], lw=1.35, ls="--", label="Pixel MSE")
    ax_s1.plot(r_bins, dex_h[cursor_idx], color=PALETTE["spot"], lw=1.5, label="Sq. Hellinger")
    if has_cons and np.isfinite(dex_c[cursor_idx]).any():
        ax_s1.plot(r_bins, dex_c[cursor_idx], color=PALETTE["omega_dark"], lw=1.45, label="+ 0.1× Fraun.")
    ax_s1.axvline(2.44, color=PALETTE["muted"], lw=0.75, ls=":")
    ax_s1.axvline(16.0, color=PALETTE["navy"], lw=0.8, ls="--")
    slice_dex_top = max(
        vmax_dex,
        float(np.nanmax(dex_h)),
        float(np.nanmax(dex_m)) if has_mse else 0.0,
    )
    ax_s1.set_xlim(0.0, min(32.0, float(r_bins[-1])))
    ax_s1.set_ylim(0.0, slice_dex_top * 1.12)
    ax_s1.set_title(f"Radial Error @ Step {cur_step}", pad=4)
    ax_s1.set_xlabel("Focal Radius r (λ/D)")
    ax_s1.set_ylabel("Radial Error (dex)")
    ax_s1.legend(loc="upper left", frameon=True, facecolor=PALETTE["bg"], edgecolor=PALETTE["panel_border"])

    # Bottom-2: MTF relative error slice at cur_step (masked & bounded strictly over physical u <= D/lambda passband)
    ax_s2 = fig.add_subplot(gs_bot[0, 1])
    u_n = np.asarray(data["mtf_centers_u_norm"], dtype=np.float64)
    passband = u_n <= 1.0 + 1e-6
    mtf_h = np.asarray(data["mtf_waterfall_hellinger"], dtype=np.float64)
    mtf_m = np.asarray(data["mtf_waterfall_mse"], dtype=np.float64)
    mtf_c = np.asarray(data["mtf_waterfall_consistency"], dtype=np.float64)

    def _mask_passband(row: np.ndarray) -> np.ndarray:
        return np.where(passband, row, np.nan)

    pb_vals: list[np.ndarray] = []
    h_pb = mtf_h[:, passband]
    if np.isfinite(h_pb).any():
        pb_vals.append(h_pb[np.isfinite(h_pb)])
    if has_mse:
        m_pb = mtf_m[:, passband]
        if np.isfinite(m_pb).any():
            pb_vals.append(m_pb[np.isfinite(m_pb)])
        m_row = _mask_passband(mtf_m[cursor_idx])
        if np.isfinite(m_row).any():
            ax_s2.plot(u_n, m_row, color=PALETTE["dm"], lw=1.35, ls="--", label="Pixel MSE")
    ax_s2.plot(u_n, _mask_passband(mtf_h[cursor_idx]), color=PALETTE["spot"], lw=1.5, label="Sq. Hellinger")
    if has_cons:
        c_pb = mtf_c[:, passband]
        if np.isfinite(c_pb).any():
            pb_vals.append(c_pb[np.isfinite(c_pb)])
        c_row = _mask_passband(mtf_c[cursor_idx])
        if np.isfinite(c_row).any():
            ax_s2.plot(u_n, c_row, color=PALETTE["omega_dark"], lw=1.45, label="+ 0.1× Fraun.")
    ax_s2.axvline(1.0, color=PALETTE["navy"], lw=0.9, ls=":", label="u = D/λ")
    ax_s2.set_xlim(0.0, min(1.3, float(u_n[-1])))
    mtf_pb_max = max((float(np.max(v)) for v in pb_vals), default=0.5)
    ax_s2.set_ylim(0.0, max(0.05, mtf_pb_max * 1.12))
    ax_s2.set_title("MTF Error vs u / (D/λ)", pad=4)
    ax_s2.set_xlabel("Normalized Freq u / (D/λ)")
    ax_s2.set_ylabel("Rel. MTF Error")
    ax_s2.legend(loc="upper left", frameon=True, facecolor=PALETTE["bg"], edgecolor=PALETTE["panel_border"])
    return fig


def _render_fig08_frame(
    data: Mapping[str, np.ndarray],
    manifest: Mapping[str, Any],
    filt_idx: int,
    fov_idx: int,
    *,
    dpi: int,
    show_mono_h: bool = False,
) -> plt.Figure:
    """Render polychromatic J / H (zero-shot) / Ks filter-throughput & Veran Bayesian OTF figure."""
    fig = _new_journal_fig(5.60, dpi)
    is_preview = bool(manifest.get("is_preview", False))

    f_names = [str(x) for x in data["filter_names"]]
    fi = int(np.clip(filt_idx, 0, max(0, len(f_names) - 1)))
    f_name = f_names[fi]
    lam_eff = float(data["filter_effective_nm"][fi])
    px_mas = float(data["filter_pixel_scale_mas"][fi])
    fov_labels = [str(x) for x in data["fov_labels"]]
    fvi = int(np.clip(fov_idx, 0, max(0, len(fov_labels) - 1)))
    fov_label = fov_labels[fvi]
    fov_xy = data["fov_xy_arcsec"][fvi]
    primary_head = str(data["primary_psf_head"])
    if primary_head == "unified_otf":
        head_display = "Unified OTF"
    elif primary_head == "veran_otf":
        head_display = "Veran OTF"
    else:
        head_display = "Softmax"
    has_veran = bool(data["has_veran_otf"])
    has_cmp = bool(data["has_head_comparison"])
    grid_side = int(data["otf_grid_side"])

    band_tag = f"{f_name} (zero-shot)" if f_name == "H" else f"{f_name}-band"
    mode_tag = "Mono 1635 nm" if (show_mono_h and f_name == "H") else rf"$\lambda_{{\mathrm{{eff}}}}={lam_eff:.0f}$ nm"
    _draw_figure_header(
        fig,
        f"{MODEL_DISPLAY_NAME} — Polychromatic Filter & Bayesian OTF",
        f"{band_tag} | {mode_tag} ({px_mas:.1f} mas/px) | {fov_label} | {head_display}",
        is_preview=is_preview,
    )

    gs_top = GridSpec(1, 3, figure=fig, left=0.085, right=0.905, top=0.875, bottom=0.575, wspace=0.45)
    gs_bot = GridSpec(1, 3, figure=fig, left=0.085, right=0.905, top=0.405, bottom=0.095, wspace=0.45)

    # Top-0: Filter throughput T(lambda) + head-to-head Hellinger / Wing-dex / MTF-err summary
    ax_flt = fig.add_subplot(gs_top[0, 0])
    wls_all = data["filter_wavelengths_nm"].astype(np.float32)
    thr_all = data["filter_throughput"].astype(np.float32)
    f_colors = [PALETTE["spot"], PALETTE["omega"], PALETTE["dm"]]
    for idx_f, name_f in enumerate(f_names):
        col = f_colors[idx_f % len(f_colors)]
        lw = 1.75 if idx_f == fi else 0.95
        alp = 0.28 if idx_f == fi else 0.08
        ax_flt.fill_between(wls_all[idx_f], 0.0, thr_all[idx_f], color=col, alpha=alp)
        ax_flt.plot(wls_all[idx_f], thr_all[idx_f], color=col, lw=lw, label=name_f)
    ax_flt.axvline(lam_eff, ymin=0.0, ymax=0.77, color=PALETTE["ink"], lw=1.0, ls="--")
    ax_flt.set_ylim(0.0, 1.32)
    ax_flt.set_title("Filter Throughput T(λ)", pad=5)
    ax_flt.set_xlabel("Wavelength λ (nm)")
    ax_flt.set_ylabel("Throughput T(λ)")
    ax_flt.legend(loc="upper left", ncol=3, frameon=False, fontsize=7.4, handlelength=1.2, columnspacing=0.7)

    # Compact metric badge inside filter panel
    hv = float(data["hellinger_veran"][fi])
    hs = float(data["hellinger_softmax"][fi])
    wv = float(data["wing_dex_veran"][fi])
    ws = float(data["wing_dex_softmax"][fi])
    mv = float(data["mtf_err_veran"][fi])
    ms = float(data["mtf_err_softmax"][fi])
    metric_lines = []
    if has_veran and math.isfinite(hv):
        metric_lines.append(f"V: H={hv:.3f} W={wv:.2f} M={mv:.3f}")
    if math.isfinite(hs):
        metric_lines.append(f"S: H={hs:.3f} W={ws:.2f} M={ms:.3f}")
    if metric_lines:
        ax_flt.text(
            0.04,
            0.05,
            "\n".join(metric_lines),
            transform=ax_flt.transAxes,
            fontsize=6.1,
            va="bottom",
            ha="left",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": PALETTE["bg"], "edgecolor": PALETTE["panel_border"], "alpha": 0.94},
        )

    # Top-1: Split-stamp comparison (Truth left vs Veran/Softmax right) with +y up (origin="lower")
    ax_psf = fig.add_subplot(gs_top[0, 1])
    if show_mono_h and f_name == "H":
        raw_t = data["psf_true_mono_h"].astype(np.float32)
        raw_p = data["psf_veran_mono_h"].astype(np.float32) if has_veran else data["psf_softmax_bb"][fi].astype(np.float32)
        right_lbl = "Veran Mono" if has_veran else "Softmax"
    else:
        raw_t = data["psf_true_bb"][fi].astype(np.float32)
        if has_veran and np.isfinite(data["psf_veran_bb"][fi]).all():
            raw_p = data["psf_veran_bb"][fi].astype(np.float32)
            right_lbl = "Veran OTF"
        else:
            raw_p = data["psf_softmax_bb"][fi].astype(np.float32)
            right_lbl = "Softmax"
    psf_t_log = _psf_log10(raw_t, floor_dex=-4.0)
    psf_p_log = _psf_log10(np.nan_to_num(raw_p, nan=0.0), floor_dex=-4.0)
    s_side = psf_t_log.shape[0]
    half = s_side // 2
    split_st = np.concatenate((psf_t_log[:, :half], psf_p_log[:, half:]), axis=1)
    ext_arc = half * px_mas * 0.001
    ax_psf.imshow(
        split_st,
        cmap="inferno",
        vmin=-4.0,
        vmax=0.0,
        origin="lower",
        extent=[-ext_arc, ext_arc, -ext_arc, ext_arc],
    )
    ax_psf.axvline(0.0, color="#FFFFFF", lw=0.95, ls="--")
    ax_psf.text(-0.92 * ext_arc, 0.77 * ext_arc, "Truth", color="#FFFFFF", fontsize=7.6, fontweight="bold")
    ax_psf.text(0.08 * ext_arc, 0.77 * ext_arc, right_lbl, color=PALETTE["query"], fontsize=7.6, fontweight="bold")
    ax_psf.set_title(f"{f_name} Split PSF ({px_mas:.1f} mas/px)", pad=5)
    ax_psf.set_xlabel("Δx (arcsec)")
    ax_psf.set_ylabel("Δy (arcsec)")

    # Top-2: Radial MTF vs u / (D/lambda_eff) + radial dex comparison inset box
    ax_mtf = fig.add_subplot(gs_top[0, 2])
    u_n = data["mtf_centers_u_norm"].astype(np.float32)
    r_ld = data["radial_centers_lam_d"].astype(np.float32)
    mtf_t_c = data["mtf_true"][fi].astype(np.float32)
    mtf_v_c = data["mtf_veran"][fi].astype(np.float32)
    mtf_s_c = data["mtf_softmax"][fi].astype(np.float32)
    dex_v_c = data["radial_dex_veran"][fi].astype(np.float32)
    dex_s_c = data["radial_dex_softmax"][fi].astype(np.float32)

    ax_mtf.plot(u_n, mtf_t_c, color=PALETTE["ink"], lw=1.6, label="Truth")
    if has_veran and np.isfinite(mtf_v_c).any():
        ax_mtf.plot(u_n, mtf_v_c, color=PALETTE["spot"], lw=1.4, ls="--", label="Veran OTF")
    if np.isfinite(mtf_s_c).any():
        ax_mtf.plot(u_n, mtf_s_c, color=PALETTE["dm"], lw=1.25, ls=":", label="Softmax")
    ax_mtf.axvline(1.0, color=PALETTE["navy"], lw=0.9, ls="--")
    ax_mtf.set_xlim(0.0, min(1.35, float(u_n.max())))
    ax_mtf.set_ylim(-0.02, max(0.45, float(np.nanmax(mtf_t_c)) * 1.12))
    ax_mtf.set_title("Polychromatic MTF & Cutoff", pad=5)
    ax_mtf.set_xlabel("Spatial Freq u / (D/λ)")
    ax_mtf.set_ylabel("Radial MTF")
    ax_mtf.legend(loc="upper right", frameon=True, facecolor=PALETTE["bg"], edgecolor=PALETTE["panel_border"], fontsize=7.0)

    dex_parts = []
    if has_veran and np.isfinite(dex_v_c).any():
        dex_parts.append(f"V={float(np.nanmean(dex_v_c)):.2f}")
    if has_cmp and np.isfinite(dex_s_c).any():
        dex_parts.append(f"S={float(np.nanmean(dex_s_c)):.2f}")
    if dex_parts and len(r_ld) > 0:
        ax_mtf.text(
            0.96,
            0.52,
            f"Mean dex ({float(r_ld[-1]):.0f} λ/D)\n" + ", ".join(dex_parts),
            transform=ax_mtf.transAxes,
            fontsize=6.5,
            ha="right",
            va="top",
            color=PALETTE["ink"],
            bbox={"boxstyle": "round,pad=0.20", "facecolor": PALETTE["bg"], "edgecolor": PALETTE["panel_border"], "alpha": 0.92},
        )

    # Bottom-0: |R_coh(ell)| 2D map
    ax_rc = fig.add_subplot(gs_bot[0, 0])
    rc_map = data["otf_rcoh_mag"][fvi].astype(np.float32)
    ru_map = data["otf_runcert"][fvi].astype(np.float32)
    rt_map = data["otf_rtotal_mag"][fvi].astype(np.float32)
    if has_veran and np.isfinite(rc_map).any():
        ax_rc.imshow(rc_map, cmap="viridis", vmin=0.0, vmax=1.0, origin="lower", extent=[-1.0, 1.0, -1.0, 1.0])
        ax_rc.set_title(rf"$|R_{{\mathrm{{coh}}}}(\ell)|$ ({grid_side}×{grid_side})", pad=5)
    else:
        ax_rc.set_facecolor(PALETTE["panel"])
        ax_rc.text(
            0.5,
            0.5,
            "Pass --veran-otf-checkpoint\nfor coherent OTF map",
            ha="center",
            va="center",
            fontsize=7.4,
            color=PALETTE["muted"],
            transform=ax_rc.transAxes,
        )
        ax_rc.set_title(r"$|R_{\mathrm{coh}}(\ell)|$ (N/A)", pad=5)
    ax_rc.set_xlabel(r"Lag $\ell_x / D$")
    ax_rc.set_ylabel(r"Lag $\ell_y / D$")

    # Bottom-1: R_uncert(ell) 2D envelope map
    ax_ru = fig.add_subplot(gs_bot[0, 1])
    if has_veran and np.isfinite(ru_map).any():
        ax_ru.imshow(ru_map, cmap="magma", vmin=0.0, vmax=1.0, origin="lower", extent=[-1.0, 1.0, -1.0, 1.0])
        ax_ru.set_title(
            rf"$R_{{\mathrm{{uncert}}}}(\ell)$ ({float(fov_xy[0]):+.1f}″, {float(fov_xy[1]):+.1f}″)",
            pad=6,
        )
        ax_ru.text(
            0.04,
            0.06,
            rf"$\min R_{{\mathrm{{unc}}}}={float(np.nanmin(ru_map)):.2f}$, $|R_{{\mathrm{{tot}}}}|_0={float(rt_map[grid_side // 2, grid_side // 2]):.2f}$",
            transform=ax_ru.transAxes,
            fontsize=6.4,
            color="#FFFFFF",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#19272E", "alpha": 0.72, "edgecolor": "none"},
        )
    else:
        ax_ru.set_facecolor(PALETTE["panel"])
        ax_ru.text(
            0.5,
            0.5,
            "Pass --veran-otf-checkpoint\nfor uncertainty envelope",
            ha="center",
            va="center",
            fontsize=7.4,
            color=PALETTE["muted"],
            transform=ax_ru.transAxes,
        )
        ax_ru.set_title(r"$R_{\mathrm{uncert}}(\ell)$ (N/A)", pad=5)
    ax_ru.set_xlabel(r"Lag $\ell_x / D$")
    ax_ru.set_ylabel(r"Lag $\ell_y / D$")

    # Bottom-2: Radial lag curves |R_coh|, R_uncert, |R_total|, and D_sigma2(ell)
    ax_lag = fig.add_subplot(gs_bot[0, 2])
    lag_r = data["lag_radii_norm"].astype(np.float32)
    l_rc = data["lag_rcoh_radial"][fvi].astype(np.float32)
    l_ru = data["lag_runcert_radial"][fvi].astype(np.float32)
    l_d2 = data["lag_d_sigma2_radial"][fvi].astype(np.float32)
    if has_veran and np.isfinite(l_rc).any():
        h1, = ax_lag.plot(lag_r, l_rc, color=PALETTE["spot"], lw=1.45, label=r"$|R_{\mathrm{coh}}|$")
        h2, = ax_lag.plot(lag_r, l_ru, color=PALETTE["dm"], lw=1.45, label=r"$R_{\mathrm{uncert}}$")
        h3, = ax_lag.plot(lag_r, l_rc * l_ru, color=PALETTE["ink"], lw=1.35, ls="--", label=r"$|R_{\mathrm{total}}|$")
        ax_lag.set_ylim(-0.02, 1.05)
        ax_lag.set_xlim(0.0, 1.0)
        ax_lag.set_ylabel("OTF Magnitude")
        ax_d2 = ax_lag.twinx()
        h4, = ax_d2.plot(lag_r, l_d2, color=PALETTE["omega_dark"], lw=1.25, ls=":", label=r"$D_{\sigma^2}$")
        ax_d2.set_ylabel(r"$D_{\sigma^2}$ ($\mathrm{rad}^2$ @ J)", color=PALETTE["omega_dark"], fontsize=7.6, labelpad=4)
        ax_d2.tick_params(axis="y", colors=PALETTE["omega_dark"], labelsize=7.4)
        ax_d2.spines["top"].set_visible(False)
        ax_lag.set_zorder(ax_d2.get_zorder() + 1)
        ax_lag.patch.set_visible(False)
        ax_lag.legend(
            handles=[h1, h2, h3, h4],
            loc="center left",
            bbox_to_anchor=(0.06, 0.56),
            frameon=True,
            facecolor=PALETTE["bg"],
            edgecolor=PALETTE["panel_border"],
            framealpha=0.95,
            fontsize=6.4,
            handlelength=1.4,
            borderpad=0.25,
            labelspacing=0.22,
        )
    else:
        ax_lag.set_facecolor(PALETTE["panel"])
        ax_lag.text(
            0.5,
            0.5,
            "OTF regime curves require\nVeran OTF checkpoint",
            ha="center",
            va="center",
            fontsize=7.4,
            color=PALETTE["muted"],
            transform=ax_lag.transAxes,
        )
    ax_lag.set_title("Bayesian OTF Regime Split", pad=5)
    ax_lag.set_xlabel(r"Pupil Lag $|\ell| / D$")
    return fig


def _save_uint8_webp_or_png(rgb_uint8: np.ndarray, out_stem: Path) -> str:
    from PIL import Image

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(_ensure_even_rgb(rgb_uint8), mode="RGB")
    webp_p = out_stem.with_suffix(".webp")
    try:
        img.save(webp_p, format="WEBP", quality=88)
        return webp_p.name
    except Exception:
        png_p = out_stem.with_suffix(".png")
        img.save(png_p, format="PNG")
        return png_p.name


def _colormapped_rgb(
    arr: np.ndarray,
    cmap_name: str,
    vmin: float,
    vmax: float,
    *,
    bad_hex: str = PALETTE["outside_pupil"],
) -> np.ndarray:
    cmap = matplotlib.colormaps[cmap_name].with_extremes(bad=bad_hex)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    # Origin="lower" -> flip vertically so standard browser <img> top-left matches +y up!
    flipped = np.flipud(np.asarray(arr, dtype=np.float32))
    rgba = cmap(norm(flipped))
    return np.round(rgba[..., :3] * 255.0).astype(np.uint8)


def _link_or_copy_file(src: Path, dst: Path) -> None:
    """Stage ``src`` at ``dst`` via hardlink (``os.link``) with ``shutil.copy2`` fallback."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and os.path.samefile(src, dst):
        return
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _companion_json_dumps(
    payload: Any,
    *,
    indent: int | None = None,
    sort_keys: bool = False,
) -> str:
    """Serialize companion/render JSON strictly under RFC 8259 (rejecting NaN/Infinity)."""
    return json.dumps(payload, indent=indent, sort_keys=sort_keys, allow_nan=False)


def _load_bundle_arrays(path: Path) -> dict[str, np.ndarray]:
    """Load an exported ``probe_bundle/`` ``.npz`` file into an in-memory dict and close it."""
    with np.load(path) as raw:
        return {k: raw[k] for k in raw.files}


@contextmanager
def _open_bundle_npz(path: Path) -> Iterator[Mapping[str, np.ndarray]]:
    """Context manager yielding the loaded array mapping for ``path``."""
    yield _load_bundle_arrays(path)


def export_web_companion_bundle(
    bundle_dir: Path,
    render_dir: Path,
    companion_dir: Path,
    render_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Export compact JSON + crisp WebP/PNG interactive slices for ``paper_companion/``."""
    del render_dir
    companion_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = companion_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    media_dir = companion_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    bundle_manifest = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))

    # Stage static PNG/PDF twins & rendered animations (.mp4/.webp) into media/ via hardlinks (copy fallback)
    figure_media: dict[str, dict[str, str]] = {}
    for stem, info in render_manifest["figures"].items():
        png_src = Path(info["png"])
        pdf_src = Path(info["pdf"])
        vid_src = Path(info["video"]["path"])
        _link_or_copy_file(png_src, media_dir / png_src.name)
        _link_or_copy_file(pdf_src, media_dir / pdf_src.name)
        _link_or_copy_file(vid_src, media_dir / vid_src.name)
        figure_media[stem] = {
            "png": f"media/{png_src.name}",
            "pdf": f"media/{pdf_src.name}",
            "video": f"media/{vid_src.name}",
            "video_format": str(info["video"]["format"]),
        }

    # 1. Fig 1 interactive exposure scrubber assets
    with _open_bundle_npz(bundle_dir / "fig01_exposure.npz") as f01:
        pupil = f01["pupil"].astype(np.float32)
        illum = pupil > 0
        ph_lim = max(0.5, float(np.percentile(np.abs(f01["phase_true_j_rad"][:, illum].astype(np.float32)), 98.5)))
        df_lim = max(
            0.2,
            float(
                np.percentile(
                    np.abs((f01["phase_pred_j_rad"] - f01["phase_true_j_rad"])[:, illum].astype(np.float32)),
                    98.5,
                )
            ),
        )
        sh_max = max(float(np.percentile(np.arcsinh(np.maximum(f01["shwfs_frames_electrons"].astype(np.float32), 0.0) / 10.0), 99.5)), 1.0)
        f01_frames = []
        for idx in range(len(f01["time_ms"])):
            sh_i = np.arcsinh(np.maximum(f01["shwfs_frames_electrons"][idx].astype(np.float32), 0.0) / 10.0)
            pt_i = f01["phase_true_j_rad"][idx].astype(np.float32).copy()
            pp_i = f01["phase_pred_j_rad"][idx].astype(np.float32).copy()
            pd_i = pp_i - pt_i
            pt_i[~illum] = np.nan
            pp_i[~illum] = np.nan
            pd_i[~illum] = np.nan

            f01_frames.append(
                {
                    "time_ms": round(float(f01["time_ms"][idx]), 2),
                    "frame_index": int(f01["frame_indices"][idx]),
                    "shwfs_img": f"assets/{_save_uint8_webp_or_png(_colormapped_rgb(sh_i, 'Blues_r', 0.0, sh_max), assets_dir / f'f01_sh_{idx:02d}')}",
                    "phase_true_img": f"assets/{_save_uint8_webp_or_png(_colormapped_rgb(pt_i, 'viridis', -ph_lim, ph_lim), assets_dir / f'f01_pt_{idx:02d}')}",
                    "phase_pred_img": f"assets/{_save_uint8_webp_or_png(_colormapped_rgb(pp_i, 'viridis', -ph_lim, ph_lim), assets_dir / f'f01_pp_{idx:02d}')}",
                    "phase_diff_img": f"assets/{_save_uint8_webp_or_png(_colormapped_rgb(pd_i, 'RdBu_r', -df_lim, df_lim), assets_dir / f'f01_pd_{idx:02d}')}",
                }
            )

        f01_stack_milestones = []
        for si in range(len(f01["stack_integration_s"])):
            st_true = _psf_log10(f01["stack_psf_true_on_axis_j"][si].astype(np.float32), floor_dex=-4.0)
            st_pred = _psf_log10(f01["stack_psf_pred_on_axis_j"][si].astype(np.float32), floor_dex=-4.0)
            f01_stack_milestones.append(
                {
                    "window_count": int(f01["stack_window_counts"][si]),
                    "integration_s": round(float(f01["stack_integration_s"][si]), 3),
                    "psf_true_img": f"assets/{_save_uint8_webp_or_png(_colormapped_rgb(st_true, 'inferno', -4.0, 0.0), assets_dir / f'f01_st_true_{si:02d}')}",
                    "psf_pred_img": f"assets/{_save_uint8_webp_or_png(_colormapped_rgb(st_pred, 'inferno', -4.0, 0.0), assets_dir / f'f01_st_pred_{si:02d}')}",
                    "radial_true_log10": np.round(np.log10(np.maximum(f01["stack_radial_true_j"][si], 1e-11)), 4).tolist(),
                    "radial_pred_log10": np.round(np.log10(np.maximum(f01["stack_radial_pred_j"][si], 1e-11)), 4).tolist(),
                    "hellinger_on_axis": round(float(f01["stack_hellinger_on_axis"][si]), 5),
                    "hellinger_mean_psf": round(float(f01["stack_hellinger_mean_psf"][si]), 5),
                    "hellinger_zero_dm": round(float(f01["stack_hellinger_zero_dm"][si]), 5),
                    "hellinger_transformer": round(float(f01["stack_hellinger_transformer"][si]), 5),
                }
            )

        p_grid = int(f01["phase_patch_grid"])
        p_ids = f01["phase_patch_ids"].astype(np.int64)
        q_tiles = f01["phase_query_tile_indices"].astype(np.int64)
        q_attn = f01["phase_query_sliced_attn"].astype(np.float32)
        key_rows = p_ids // p_grid
        key_cols = p_ids % p_grid
        q2s_tiles: list[dict[str, Any]] = []
        for qi, tid in enumerate(q_tiles.tolist()):
            q_row = int(tid // p_grid)
            q_col = int(tid % p_grid)
            w_row = q_attn[qi]
            grid_2d = np.full((p_grid, p_grid), -1.0, dtype=np.float32)
            grid_2d[key_rows, key_cols] = w_row
            local_mask = (np.abs(key_rows - q_row) <= 2) & (np.abs(key_cols - q_col) <= 2)
            q2s_tiles.append(
                {
                    "tile_index": int(tid),
                    "row": q_row,
                    "col": q_col,
                    "x_norm": round(((q_col + 0.5) / float(p_grid)) * 2.0 - 1.0, 3),
                    "y_norm": round(((q_row + 0.5) / float(p_grid)) * 2.0 - 1.0, 3),
                    "row_sum": round(float(np.sum(w_row, dtype=np.float64)), 6),
                    "peak_weight": round(float(np.max(w_row)), 5),
                    "local_5x5_share": round(float(np.sum(w_row[local_mask], dtype=np.float64)), 4),
                    "attn_grid": np.round(grid_2d, 5).tolist(),
                }
            )

        fig01_json = {
            "frames": f01_frames,
            "stack_num_windows": int(f01["stack_num_windows"]),
            "stack_total_frames": int(f01["stack_total_frames"]),
            "stack_milestones": f01_stack_milestones,
            "phase_lim_rad": round(ph_lim, 3),
            "diff_lim_rad": round(df_lim, 3),
            "full_time_ms": np.round(f01["full_time_ms"], 2).tolist(),
            "dm_mode0_applied_opd_nm": np.round(f01["dm_applied_opd_nm"][:, 0], 3).tolist(),
            "dm_mode0_controller_opd_nm": np.round(f01["dm_controller_opd_nm"][:, 0], 3).tolist(),
            "phase_rms_trace_rad": np.round(f01["phase_rms_trace_rad"], 4).tolist(),
            "radial_centers_lam_d": np.round(f01["radial_centers_lam_d"], 3).tolist(),
            "radial_window0_log10": np.round(np.log10(np.maximum(f01["radial_window0_j"], 1e-11)), 4).tolist(),
            "phase_q2s": {
                "patch_grid": p_grid,
                "tiles": q2s_tiles,
            },
        }
    (companion_dir / "fig01.json").write_text(_companion_json_dumps(fig01_json), encoding="utf-8")

    # 2. Fig 2 interactive whisker explorer JSON (+y-up field_xy_arcsec & exact e1, e2)
    with _open_bundle_npz(bundle_dir / "fig02_whiskers.npz") as f02:
        fig02_json: dict[str, Any] = {
            "run_ids": [str(r) for r in f02["run_ids"]],
            "bands_nm": [float(b) for b in f02["bands_nm"]],
            "field_xy_arcsec": np.round(f02["field_xy_arcsec"], 3).tolist(),
            "regimes": {},
        }
        for reg in ("core", "wing"):
            fig02_json["regimes"][reg] = {
                "true_e1": np.round(f02[f"{reg}_true_e1"], 4).tolist(),
                "true_e2": np.round(f02[f"{reg}_true_e2"], 4).tolist(),
                "mean_psf_e1": np.round(f02[f"{reg}_mean_psf_e1"], 4).tolist(),
                "mean_psf_e2": np.round(f02[f"{reg}_mean_psf_e2"], 4).tolist(),
                "transformer_e1": np.round(f02[f"{reg}_transformer_e1"], 4).tolist(),
                "transformer_e2": np.round(f02[f"{reg}_transformer_e2"], 4).tolist(),
                "mean_psf_hellinger": np.round(f02[f"{reg}_mean_psf_hellinger"], 4).tolist(),
                "transformer_hellinger": np.round(f02[f"{reg}_transformer_hellinger"], 4).tolist(),
            }
    (companion_dir / "fig02.json").write_text(_companion_json_dumps(fig02_json), encoding="utf-8")

    # 3. Fig 3 interactive PCA depth + Omega register explorer
    with _open_bundle_npz(bundle_dir / "fig03_tokens_omega.npz") as f03:
        pca_g = f03["pca_rgb_grid"].astype(np.float32)
        bg_c = np.array(mcolors.to_rgb(PALETTE["panel"]), dtype=np.float32)
        pca_imgs: list[list[str]] = []
        for p_i in range(pca_g.shape[0]):
            row_imgs = []
            for t_i in range(pca_g.shape[1]):
                cell = pca_g[p_i, t_i].copy()
                cell[cell[..., 0] < 0.0] = bg_c
                # Upsample 32x32 nearest by 8x -> 256x256 crisp subaperture tiles (+y up via flipud)
                up = np.repeat(np.repeat(np.flipud(np.clip(cell, 0.0, 1.0)), 8, axis=0), 8, axis=1)
                u8 = np.round(up * 255.0).astype(np.uint8)
                row_imgs.append(f"assets/{_save_uint8_webp_or_png(u8, assets_dir / f'f03_pca_p{p_i}_t{t_i:02d}')}")
            pca_imgs.append(row_imgs)

        omega_imgs = []
        reg_m = f03["omega_register_attn"].astype(np.float32)
        for r_i in range(reg_m.shape[0]):
            log_m = np.log10(np.clip(reg_m[r_i], 1e-4, 1.0))
            omega_imgs.append(
                f"assets/{_save_uint8_webp_or_png(_colormapped_rgb(log_m, 'Purples', -3.6, -0.6), assets_dir / f'f03_omega_{r_i}')}"
            )
        fig03_json = {
            "pair_labels": [int(x) for x in f03["pair_labels_one_based"]],
            "time_ms": np.round(f03["time_ms"], 2).tolist(),
            "pca_variance_ratio": np.round(f03["pca_explained_variance_ratio"], 4).tolist(),
            "pca_images": pca_imgs,
            "omega_stage_labels": [int(x) for x in f03["omega_stage_labels_one_based"]],
            "omega_images": omega_imgs,
            "omega_matrix_size": int(reg_m.shape[-1]),
            "omega_provenance": str(f03["omega_provenance"]),
            "pair_token_rms": np.round(f03["pair_token_rms"], 4).tolist(),
            "pair_layerscale_rms": np.round(f03["pair_layerscale_rms"], 5).tolist(),
        }
    (companion_dir / "fig03.json").write_text(_companion_json_dumps(fig03_json), encoding="utf-8")

    # 4. Fig 4 continuous 2D (x, y, lambda) FoV raycast grid
    with _open_bundle_npz(bundle_dir / "fig04_query_raycast.npz") as f04:
        fig04_json = {
            "grid_xy_arcsec": np.round(f04["grid_xy_arcsec"], 3).tolist(),
            "grid_wavelengths_nm": np.round(f04["grid_wavelengths_nm"], 1).tolist(),
            "grid_psf_log10": np.round(
                np.stack(
                    [
                        [
                            [_psf_log10(f04["grid_psf_crop64"][iy, ix, iw].astype(np.float32)) for iw in range(3)]
                            for ix in range(5)
                        ]
                        for iy in range(5)
                    ],
                    axis=0,
                ),
                3,
            ).tolist(),
            "grid_pupil_attn": np.round(f04["grid_pupil_attn"].astype(np.float32), 5).tolist(),
            "grid_spot_fraction": np.round(f04["grid_spot_fraction"], 4).tolist(),
            "grid_dm_fraction": np.round(f04["grid_dm_fraction"], 4).tolist(),
            "radial_centers_lam_d": np.round(f04["radial_centers_lam_d"], 3).tolist(),
            "grid_radial_log10": np.round(np.log10(np.maximum(f04["grid_radial_pred"], 1e-11)), 4).tolist(),
            "mtf_centers_u_norm": np.round(f04["mtf_centers_u_norm"], 4).tolist(),
            "grid_mtf_pred": np.round(f04["grid_mtf_pred"], 4).tolist(),
        }
    (companion_dir / "fig04.json").write_text(_companion_json_dumps(fig04_json), encoding="utf-8")

    # 5. Fig 5 cumulative 0.2 s -> 10.0 s crowded-field + companion curtain-wipe / blink assets
    with _open_bundle_npz(bundle_dir / "fig05_subtraction.npz") as f05:
        n_m5 = len(f05["stack_integration_s"])
        vis_m5 = (
            np.arange(n_m5, dtype=np.int64)
            if n_m5 <= 10
            else np.unique(np.linspace(0, n_m5 - 1, num=10, dtype=np.int64))
        )
        m_names = [str(x) for x in f05["method_names"]]
        f05_milestones = []
        for slot_i in vis_m5.tolist():
            obs_e = f05["stack_observed_electrons"][slot_i].astype(np.float32)
            sig_e = np.maximum(f05["stack_sigma_electrons"][slot_i].astype(np.float32), 1.0)
            obs_l = np.log10(np.clip(obs_e, 1.0, None))
            obs_hi = max(float(np.percentile(obs_l, 99.7)), 2.0)
            obs_img = f"assets/{_save_uint8_webp_or_png(np.repeat(np.repeat(_colormapped_rgb(obs_l, 'inferno', 1.0, obs_hi), 3, axis=0), 3, axis=1), assets_dir / f'f05_obs_{slot_i:02d}')}"
            m_entries = []
            for m_i in range(4):
                pull_m = f05["stack_residual_electrons"][slot_i, m_i].astype(np.float32) / sig_e
                up_pull = np.repeat(np.repeat(_colormapped_rgb(pull_m, "RdBu_r", -5.0, 5.0), 3, axis=0), 3, axis=1)
                r_img = f"assets/{_save_uint8_webp_or_png(up_pull, assets_dir / f'f05_res_{slot_i:02d}_{m_i}')}"
                m_entries.append(
                    {
                        "name": m_names[m_i],
                        "residual_img": r_img,
                        "snr": round(float(f05["stack_companion_snr"][slot_i, m_i]), 2),
                        "dmag_bias": round(float(f05["stack_photometry_dmag_bias"][slot_i, m_i]), 3),
                        "flux_rel_error_pct": round(float(f05["stack_photometry_flux_rel_error_pct"][slot_i, m_i]), 2),
                        "astrometry_error_mas": round(float(f05["stack_astrometry_error_mas"][slot_i, m_i]), 2),
                    }
                )
            f05_milestones.append(
                {
                    "curve_index": int(slot_i),
                    "window_count": int(f05["stack_window_counts"][slot_i]),
                    "integration_s": round(float(f05["stack_integration_s"][slot_i]), 3),
                    "observed_img": obs_img,
                    "methods": m_entries,
                }
            )

        fig05_json = {
            "scene_size_px": int(f05["scene_size_px"]),
            "pixel_scale_mas": round(float(f05["pixel_scale_mas"]), 3),
            "field_xy_arcsec": [round(float(v), 2) for v in f05["field_xy_arcsec"]],
            "companion_yx_px": [round(float(v), 2) for v in f05["companion_yx_px"]],
            "star_yx_px": np.round(f05["star_yx_px"], 2).tolist(),
            "companion_dmag": round(float(f05["companion_dmag"]), 2),
            "companion_sep_lam_d": round(float(f05["companion_sep_lam_d"]), 2),
            "method_names": m_names,
            "stack_num_windows": int(f05["stack_num_windows"]),
            "stack_total_frames": int(f05["stack_total_frames"]),
            "stack_milestones": f05_milestones,
            "curves": {
                "window_counts": [int(x) for x in f05["stack_window_counts"]],
                "integration_s": np.round(f05["stack_integration_s"], 3).tolist(),
                "snr_by_method": np.round(f05["stack_companion_snr"].T, 2).tolist(),
                "dmag_bias_by_method": np.round(f05["stack_photometry_dmag_bias"].T, 3).tolist(),
                "astrometry_mas_by_method": np.round(f05["stack_astrometry_error_mas"].T, 2).tolist(),
            },
        }
    (companion_dir / "fig05.json").write_text(_companion_json_dumps(fig05_json), encoding="utf-8")

    # 6. Fig 6 MultiMAE modality-dropout toggle assets
    with _open_bundle_npz(bundle_dir / "fig06_multimae.npz") as f06:
        sh_t0 = f06["shwfs_true_electrons"].astype(np.float32)
        vmax_m = max(float(np.nanpercentile(np.arcsinh(np.maximum(sh_t0, 0.0) / 10.0), 99.5)), 1.0)
        illum_m6 = f06["illuminated_mask"].astype(bool)
        vis_t6 = f06["spot_visible_mask_time"][:, illum_m6]
        sub_s6 = max(1, vis_t6.shape[1] // 64)
        kym_arr = vis_t6[:, ::sub_s6].T  # [A_sub, T_full]
        c_spot = np.round(np.array(mcolors.to_rgb(PALETTE["spot"])) * 255.0).astype(np.uint8)
        c_mask = np.round(np.array(mcolors.to_rgb(PALETTE["masked_shwfs"])) * 255.0).astype(np.uint8)
        kym_flip = np.flipud(kym_arr)
        kym_rgb = np.where(kym_flip[..., None] > 0, c_spot[None, None, :], c_mask[None, None, :])
        kym_up = np.repeat(np.repeat(kym_rgb, 4, axis=0), 3, axis=1)
        kymo_img = f"assets/{_save_uint8_webp_or_png(kym_up, assets_dir / 'f06_kymo')}"

        f06_frames = []
        for idx in range(len(f06["time_ms"])):
            t_arr = np.arcsinh(np.maximum(f06["shwfs_true_electrons"][idx].astype(np.float32), 0.0) / 10.0)
            m_raw = f06["shwfs_masked_electrons"][idx].astype(np.float32)
            m_arr = np.where(np.isnan(m_raw), np.nan, np.arcsinh(np.maximum(m_raw, 0.0) / 10.0))
            d_arr = np.arcsinh(np.maximum(f06["shwfs_recon_dirichlet_electrons"][idx].astype(np.float32), 0.0) / 10.0)
            x_arr = np.arcsinh(np.maximum(f06["shwfs_recon_dmdrop_electrons"][idx].astype(np.float32), 0.0) / 10.0)
            f06_frames.append(
                {
                    "time_ms": round(float(f06["time_ms"][idx]), 2),
                    "true_img": f"assets/{_save_uint8_webp_or_png(_colormapped_rgb(t_arr, 'Blues_r', 0.0, vmax_m), assets_dir / f'f06_gt_{idx:02d}')}",
                    "masked_img": f"assets/{_save_uint8_webp_or_png(_colormapped_rgb(m_arr, 'Blues_r', 0.0, vmax_m, bad_hex=PALETTE['masked_shwfs']), assets_dir / f'f06_mk_{idx:02d}')}",
                    "recon_dirichlet_img": f"assets/{_save_uint8_webp_or_png(_colormapped_rgb(d_arr, 'Blues_r', 0.0, vmax_m), assets_dir / f'f06_dr_{idx:02d}')}",
                    "recon_dmdrop_img": f"assets/{_save_uint8_webp_or_png(_colormapped_rgb(x_arr, 'Blues_r', 0.0, vmax_m), assets_dir / f'f06_dp_{idx:02d}')}",
                }
            )
        fig06_json = {
            "has_pretrained_readout": bool(f06["has_pretrained_readout"]),
            "tube_frames": int(f06["tube_frames"]),
            "wind_mps": round(float(f06["wind_mps"]), 2),
            "pitch_m": round(float(f06["pitch_m"]), 4),
            "kymograph_img": kymo_img,
            "frames": f06_frames,
            "full_time_ms": np.round(f06["full_time_ms"], 2).tolist(),
            "dm_true_mode0_opd_nm": np.round(f06["dm_true_opd_nm"][:, 0], 3).tolist(),
            "dm_dirichlet_mode0_opd_nm": np.round(f06["dm_recon_dirichlet_opd_nm"][:, 0], 3).tolist(),
            "dm_dmdrop_mode0_opd_nm": np.round(f06["dm_recon_dmdrop_opd_nm"][:, 0], 3).tolist(),
            "dm_visible_mask_dirichlet": f06["dm_visible_mask_dirichlet"].astype(int).tolist(),
            "metrics": {
                "spots_mse_dirichlet": round(float(f06["spots_mse_dirichlet"]), 4),
                "spots_mse_dmdrop": round(float(f06["spots_mse_dmdrop"]), 4),
                "dm_mse_dirichlet": round(float(f06["dm_mse_dirichlet"]), 4),
                "dm_mse_dmdrop": round(float(f06["dm_mse_dmdrop"]), 4),
            },
        }
    (companion_dir / "fig06.json").write_text(_companion_json_dumps(fig06_json), encoding="utf-8")

    # 7. Fig 7 scrubbable WSD waterfall JSON (replace NaN with null for valid browser JSON!)
    def _nan_to_none(arr: np.ndarray, decimals: int = 4) -> Any:
        rounded = np.round(np.asarray(arr, dtype=np.float64), decimals)
        if rounded.ndim == 0:
            val = float(rounded.item())
            return None if not math.isfinite(val) else val
        if rounded.ndim == 1:
            return [None if not math.isfinite(float(v)) else float(v) for v in rounded]
        return [_nan_to_none(sub, decimals) for sub in rounded]

    with _open_bundle_npz(bundle_dir / "fig07_waterfall.npz") as f07:
        fig07_json = {
            "steps": [int(s) for s in f07["steps"]],
            "warmup_end_step": int(f07["warmup_end_step"]),
            "cooldown_start_step": int(f07["cooldown_start_step"]),
            "total_updates": int(f07["total_updates"]),
            "lr": _nan_to_none(f07["lr"], 7),
            "muon_grad_norm": _nan_to_none(f07["muon_grad_norm"], 4),
            "adamw_grad_norm": _nan_to_none(f07["adamw_grad_norm"], 4),
            "layerscale_rms": _nan_to_none(f07["layerscale_rms"], 6),
            "radial_centers_lam_d": _nan_to_none(f07["radial_centers_lam_d"], 3),
            "mtf_centers_u_norm": _nan_to_none(f07["mtf_centers_u_norm"], 4),
            "dex_waterfall_hellinger": _nan_to_none(f07["dex_waterfall_hellinger"], 4),
            "dex_waterfall_mse": _nan_to_none(f07["dex_waterfall_mse"], 4),
            "dex_waterfall_consistency": _nan_to_none(f07["dex_waterfall_consistency"], 4),
            "mtf_waterfall_hellinger": _nan_to_none(f07["mtf_waterfall_hellinger"], 4),
            "mtf_waterfall_mse": _nan_to_none(f07["mtf_waterfall_mse"], 4),
            "mtf_waterfall_consistency": _nan_to_none(f07["mtf_waterfall_consistency"], 4),
            "has_mse_comparison": bool(f07["has_mse_comparison"]),
            "has_consistency_branch": bool(f07["has_consistency_branch"]),
        }
    (companion_dir / "fig07.json").write_text(_companion_json_dumps(fig07_json), encoding="utf-8")

    # 8. Fig 8 interactive polychromatic filter-throughput & Veran Bayesian OTF JSON
    def _stamp_log10_or_none(stamp_arr: np.ndarray) -> Any:
        arr_f = np.asarray(stamp_arr, dtype=np.float32)
        if not np.isfinite(arr_f).any():
            return None
        return _nan_to_none(_psf_log10(np.nan_to_num(arr_f, nan=0.0), floor_dex=-4.0), 3)

    with _open_bundle_npz(bundle_dir / "fig08_polychromatic.npz") as f08:
        n_f8 = len(f08["filter_names"])
        fig08_json = {
            "filter_names": [str(x) for x in f08["filter_names"]],
            "filter_wavelengths_nm": _nan_to_none(f08["filter_wavelengths_nm"], 1),
            "filter_throughput": _nan_to_none(f08["filter_throughput"], 4),
            "filter_effective_nm": _nan_to_none(f08["filter_effective_nm"], 2),
            "filter_pixel_scale_mas": _nan_to_none(f08["filter_pixel_scale_mas"], 3),
            "psf_true_bb_log10": [_stamp_log10_or_none(f08["psf_true_bb"][i]) for i in range(n_f8)],
            "psf_veran_bb_log10": [_stamp_log10_or_none(f08["psf_veran_bb"][i]) for i in range(n_f8)],
            "psf_softmax_bb_log10": [_stamp_log10_or_none(f08["psf_softmax_bb"][i]) for i in range(n_f8)],
            "psf_true_mono_h_log10": _stamp_log10_or_none(f08["psf_true_mono_h"]),
            "psf_veran_mono_h_log10": _stamp_log10_or_none(f08["psf_veran_mono_h"]),
            "radial_centers_lam_d": _nan_to_none(f08["radial_centers_lam_d"], 3),
            "mtf_centers_u_norm": _nan_to_none(f08["mtf_centers_u_norm"], 4),
            "radial_dex_veran": _nan_to_none(f08["radial_dex_veran"], 4),
            "radial_dex_softmax": _nan_to_none(f08["radial_dex_softmax"], 4),
            "mtf_true": _nan_to_none(f08["mtf_true"], 4),
            "mtf_veran": _nan_to_none(f08["mtf_veran"], 4),
            "mtf_softmax": _nan_to_none(f08["mtf_softmax"], 4),
            "hellinger_veran": _nan_to_none(f08["hellinger_veran"], 5),
            "hellinger_softmax": _nan_to_none(f08["hellinger_softmax"], 5),
            "wing_dex_veran": _nan_to_none(f08["wing_dex_veran"], 4),
            "wing_dex_softmax": _nan_to_none(f08["wing_dex_softmax"], 4),
            "mtf_err_veran": _nan_to_none(f08["mtf_err_veran"], 4),
            "mtf_err_softmax": _nan_to_none(f08["mtf_err_softmax"], 4),
            "fov_labels": [str(x) for x in f08["fov_labels"]],
            "fov_xy_arcsec": _nan_to_none(f08["fov_xy_arcsec"], 2),
            "otf_grid_side": int(f08["otf_grid_side"]),
            "otf_rcoh_mag": _nan_to_none(f08["otf_rcoh_mag"], 3),
            "otf_runcert": _nan_to_none(f08["otf_runcert"], 3),
            "otf_rtotal_mag": _nan_to_none(f08["otf_rtotal_mag"], 3),
            "lag_radii_norm": _nan_to_none(f08["lag_radii_norm"], 4),
            "lag_rcoh_radial": _nan_to_none(f08["lag_rcoh_radial"], 4),
            "lag_runcert_radial": _nan_to_none(f08["lag_runcert_radial"], 4),
            "lag_d_sigma2_radial": _nan_to_none(f08["lag_d_sigma2_radial"], 4),
            "primary_psf_head": str(f08["primary_psf_head"]),
            "has_veran_otf": bool(f08["has_veran_otf"]),
            "has_head_comparison": bool(f08["has_head_comparison"]),
        }
    (companion_dir / "fig08.json").write_text(_companion_json_dumps(fig08_json), encoding="utf-8")

    comp_manifest = {
        "schema_version": 1,
        "model_name": MODEL_DISPLAY_NAME,
        "simulator_name": SIMULATOR_DISPLAY_NAME,
        "data_mode": bundle_manifest["data_mode"],
        "is_preview": bool(bundle_manifest["is_preview"]),
        "preview_badge_text": str(bundle_manifest.get("preview_badge_text", "")),
        "optical_geometry": bundle_manifest["optical_geometry"],
        "available_ablations": bundle_manifest["available_ablations"],
        "stacking_summary": bundle_manifest.get("stacking_summary"),
        "figure_media": figure_media,
        "sections": {
            "fig01": "fig01.json",
            "fig02": "fig02.json",
            "fig03": "fig03.json",
            "fig04": "fig04.json",
            "fig05": "fig05.json",
            "fig06": "fig06.json",
            "fig07": "fig07.json",
            "fig08": "fig08.json",
        },
    }
    tmp_cm = companion_dir / f"companion_manifest.{os.getpid()}.tmp.json"
    tmp_cm.write_text(_companion_json_dumps(comp_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_cm, companion_dir / "companion_manifest.json")
    return comp_manifest


def render_paper_suite(
    bundle_dir: Path | str,
    output_dir: Path | str,
    *,
    companion_dir: Path | str | None = None,
    dpi: int = DEFAULT_DPI,
    fps: int = DEFAULT_FPS,
    video_dpi: int = 200,
    max_video_frames: int | None = None,
) -> dict[str, Any]:
    """Render all 8 static 300 DPI ``.pdf``/``.png`` twins + 20 fps ``.mp4`` animations from ``bundle_dir``."""
    b_dir = Path(bundle_dir)
    out_dir = Path(output_dir)
    manifest_path = b_dir / "bundle_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing bundle_manifest.json in {b_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    figures_report: dict[str, Any] = {}

    def _run_figure(
        stem: str,
        npz_name: str,
        static_builder: Callable[[Mapping[str, np.ndarray]], plt.Figure],
        video_builders: Callable[[Mapping[str, np.ndarray]], list[Callable[[], plt.Figure]]],
        *,
        pace_fn: Callable[[int], list[int]] | None = None,
    ) -> None:
        arrays = _load_bundle_arrays(b_dir / npz_name)

        with _paper_rc_context():
            fig_static = static_builder(arrays)
            try:
                pdf_p, png_p = _save_static_twins(fig_static, out_dir, stem, dpi)
            finally:
                plt.close(fig_static)

            makers = video_builders(arrays)
            if max_video_frames is not None and max_video_frames >= 1 and len(makers) > max_video_frames:
                sel = np.linspace(0, len(makers) - 1, num=max_video_frames, dtype=np.int64)
                makers = [makers[int(i)] for i in sel]

            rgb_frames: list[np.ndarray] = []
            for mk in makers:
                f_vid = mk()
                try:
                    rgb_frames.append(_fig_to_rgb(f_vid))
                finally:
                    plt.close(f_vid)

        if max_video_frames is None and pace_fn is not None and rgb_frames:
            counts = pace_fn(len(rgb_frames))
            paced: list[np.ndarray] = []
            for frm, rep in zip(rgb_frames, counts):
                paced.extend([frm] * max(1, int(rep)))
            rgb_frames = paced

        vid_meta = _encode_animation(rgb_frames, out_dir, stem, fps=fps)
        figures_report[stem] = {
            "pdf": str(pdf_p),
            "png": str(png_p),
            "dpi": dpi,
            "width_in": JOURNAL_WIDTH_IN,
            "video": vid_meta,
        }

    def _pace_hold_with_end(hold: int, end_extra: int) -> Callable[[int], list[int]]:
        def _fn(n: int) -> list[int]:
            reps = [hold] * n
            if reps:
                reps[0] += 4
                reps[-1] += end_extra
            return reps

        return _fn

    # 1. fig01_exposure_cinema: Act 1 (~2.4 s) 0.2 s micro-window + Act 2 (~3.0 s) 1..W macro stacking (~5.4 s @ 20 fps)
    def _fig01_video_makers(d: Mapping[str, np.ndarray]) -> list[Callable[[], plt.Figure]]:
        n_t = len(d["time_ms"])
        n_s = len(d["stack_integration_s"])
        micro_idx = np.unique(np.linspace(0, n_t - 1, num=min(12, n_t), dtype=np.int64)).tolist()
        makers_1 = [
            (lambda fi=idx: _render_fig01_frame(d, manifest, fi, 0, dpi=video_dpi))
            for idx in micro_idx
        ]
        makers_2 = [
            (lambda si=idx: _render_fig01_frame(d, manifest, n_t - 1, si, dpi=video_dpi))
            for idx in range(n_s)
        ]
        return makers_1 + makers_2

    def _fig01_pace(n: int) -> list[int]:
        reps = [4] * n
        if reps:
            reps[0] = 6
            reps[-1] = 16
        return reps

    _run_figure(
        "fig01_exposure_cinema",
        "fig01_exposure.npz",
        lambda d: _render_fig01_frame(d, manifest, len(d["time_ms"]) - 1, len(d["stack_integration_s"]) - 1, dpi=dpi),
        _fig01_video_makers,
        pace_fn=_fig01_pace,
    )

    # 2. fig02_whisker_weather (render each unique (run_id, band) once -> hold ~0.9 s each = ~5.4 s total)
    def _fig02_video_makers(d: Mapping[str, np.ndarray]) -> list[Callable[[], plt.Figure]]:
        n_runs = len(d["run_ids"])
        seq = [(r_i, b_i) for b_i in range(2) for r_i in range(n_runs)]
        return [(lambda ri=r_i, bi=b_i: _render_fig02_frame(d, manifest, ri, bi, dpi=video_dpi)) for r_i, b_i in seq]

    _run_figure(
        "fig02_whisker_weather",
        "fig02_whiskers.npz",
        lambda d: _render_fig02_frame(d, manifest, 0, 0, dpi=dpi),
        _fig02_video_makers,
        pace_fn=lambda n: [max(16, int(round(108 / max(1, n))))] * n,
    )

    # 3. fig03_flowing_pupil_pca_omega (20 unique states -> ~4.8 s at 20 fps)
    _run_figure(
        "fig03_flowing_pupil_pca_omega",
        "fig03_tokens_omega.npz",
        lambda d: _render_fig03_frame(d, manifest, len(d["time_ms"]) // 2, dpi=dpi),
        lambda d: [
            (lambda i=idx: _render_fig03_frame(d, manifest, i, dpi=video_dpi))
            for idx in range(len(d["time_ms"]))
        ],
        pace_fn=_pace_hold_with_end(4, 12),
    )

    # 4. fig04_query_raycast_chromatic (24 unique steps -> ~5.2 s at 20 fps)
    _run_figure(
        "fig04_query_raycast_chromatic",
        "fig04_query_raycast.npz",
        lambda d: _render_fig04_frame(d, manifest, min(int(d["walk_fov_count"]), len(d["walk_queries"]) - 1), dpi=dpi),
        lambda d: [
            (lambda i=idx: _render_fig04_frame(d, manifest, i, dpi=video_dpi))
            for idx in range(len(d["walk_queries"]))
        ],
        pace_fn=_pace_hold_with_end(4, 8),
    )

    # 5. fig05_science_subtraction: Act 1 (~2.9 s) 0.2->10.0 s integration buildup + Act 2 (~2.5 s) 10 s curtain wipe
    wipe_vals = np.concatenate((np.linspace(0.0, 1.0, 8), np.linspace(1.0, 0.0, 6)[1:])).tolist()

    def _fig05_video_makers(d: Mapping[str, np.ndarray]) -> list[Callable[[], plt.Figure]]:
        n_s = len(d["stack_integration_s"])
        buildup = [
            (lambda si=idx: _render_fig05_frame(d, manifest, 0.0, si, dpi=video_dpi))
            for idx in range(n_s)
        ]
        wipes = [
            (lambda w=wv, s_last=n_s - 1: _render_fig05_frame(d, manifest, float(w), s_last, dpi=video_dpi))
            for wv in wipe_vals
        ]
        return buildup + wipes

    def _fig05_pace(n: int) -> list[int]:
        reps = [3] * n
        n_wipes = len(wipe_vals)
        if n > n_wipes:
            reps[0] = 8
            reps[n - n_wipes - 1] = 10
            reps[n - n_wipes + 7] = 16
            reps[-1] = 8
        return reps

    _run_figure(
        "fig05_science_subtraction",
        "fig05_subtraction.npz",
        lambda d: _render_fig05_frame(d, manifest, 0.0, len(d["stack_integration_s"]) - 1, dpi=dpi),
        _fig05_video_makers,
        pace_fn=_fig05_pace,
    )

    # 6. fig06_multimae_wind_tubes (20 unique states -> ~5.0 s at 20 fps)
    _run_figure(
        "fig06_multimae_wind_tubes",
        "fig06_multimae.npz",
        lambda d: _render_fig06_frame(d, manifest, len(d["time_ms"]) // 2, dpi=dpi),
        lambda d: [
            (lambda i=idx: _render_fig06_frame(d, manifest, i, dpi=video_dpi))
            for idx in range(len(d["time_ms"]))
        ],
        pace_fn=_pace_hold_with_end(4, 16),
    )

    # 7. fig07_wsd_frequency_waterfall (24 unique steps -> ~5.2 s at 20 fps)
    def _fig07_video_makers(d: Mapping[str, np.ndarray]) -> list[Callable[[], plt.Figure]]:
        n_s = len(d["steps"])
        idxs = np.unique(np.linspace(0, n_s - 1, num=min(24, n_s), dtype=np.int64)).tolist()
        return [(lambda idx=i: _render_fig07_frame(d, manifest, idx, dpi=video_dpi)) for i in idxs]

    _run_figure(
        "fig07_wsd_frequency_waterfall",
        "fig07_waterfall.npz",
        lambda d: _render_fig07_frame(d, manifest, len(d["steps"]) - 1, dpi=dpi),
        _fig07_video_makers,
        pace_fn=_pace_hold_with_end(4, 12),
    )

    # 8. fig08_polychromatic_filter_otf (sweeps J / mono-H / broadband-H / Ks & On-Axis -> Mid-Field -> Corner)
    def _fig08_video_makers(d: Mapping[str, np.ndarray]) -> list[Callable[[], plt.Figure]]:
        n_f = len(d["filter_names"])
        n_fov = len(d["fov_labels"])
        h_idx = min(1, n_f - 1)
        ks_idx = min(2, n_f - 1)
        mid_fov = min(1, n_fov - 1)
        cor_fov = min(2, n_fov - 1)
        seq = [
            (0, 0, False),
            (h_idx, 0, True),
            (h_idx, 0, False),
            (h_idx, mid_fov, False),
            (h_idx, cor_fov, False),
            (ks_idx, cor_fov, False),
        ]
        return [
            (lambda fi=f_i, fvi=v_i, mh=m_h: _render_fig08_frame(d, manifest, fi, fvi, dpi=video_dpi, show_mono_h=mh))
            for f_i, v_i, m_h in seq
        ]

    _run_figure(
        "fig08_polychromatic_filter_otf",
        "fig08_polychromatic.npz",
        lambda d: _render_fig08_frame(
            d,
            manifest,
            min(1, len(d["filter_names"]) - 1),
            min(2, len(d["fov_labels"]) - 1),
            dpi=dpi,
            show_mono_h=False,
        ),
        _fig08_video_makers,
        pace_fn=lambda n: [max(16, int(round(108 / max(1, n))))] * n,
    )

    report: dict[str, Any] = {
        "bundle_dir": str(b_dir.resolve()),
        "output_dir": str(out_dir.resolve()),
        "model_name": MODEL_DISPLAY_NAME,
        "simulator_name": SIMULATOR_DISPLAY_NAME,
        "is_preview": bool(manifest.get("is_preview", False)),
        "figures": figures_report,
    }
    if companion_dir is not None:
        comp_out = Path(companion_dir)
        export_web_companion_bundle(b_dir, out_dir, comp_out, report)
        report["companion_dir"] = str(comp_out.resolve())

    tmp_rep = out_dir / f"render_manifest.{os.getpid()}.tmp.json"
    tmp_rep.write_text(_companion_json_dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_rep, out_dir / "render_manifest.json")
    return report


def run_psfr_render_paper(args: Any) -> dict[str, Any]:
    """CLI runner for ``ultimate-project psfr render-paper``."""
    report = render_paper_suite(
        args.bundle_dir,
        getattr(args, "output_dir", "paper_output/figures"),
        companion_dir=getattr(args, "companion_dir", None),
        dpi=int(getattr(args, "dpi", DEFAULT_DPI)),
        fps=int(getattr(args, "fps", DEFAULT_FPS)),
        video_dpi=int(getattr(args, "video_dpi", 200)),
        max_video_frames=getattr(args, "max_video_frames", None),
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return report


__all__ = [
    "DEFAULT_DPI",
    "DEFAULT_FPS",
    "JOURNAL_WIDTH_IN",
    "PALETTE",
    "PAPER_FIGURE_STEMS",
    "export_web_companion_bundle",
    "render_paper_suite",
    "run_psfr_render_paper",
    "spin2_whisker_endpoints",
]
