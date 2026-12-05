"""Generate Figures 01–05 (Act 1 AO Problem & Act 2 First-Principles DL Foundations)."""

from __future__ import annotations

import numpy as np
import matplotlib.patches as patches

from palette import (
    COLORS,
    add_image_inset,
    draw_arrow,
    draw_box,
    draw_header,
    draw_square,
    draw_token_strip,
    new_canvas,
    psf_log_display,
    save_fig,
)


def _draw_shwfs_stack(fig, ax, frame: np.ndarray, x: float, y: float, size: float) -> None:
    """Draw a crisp 3-frame stacked SHWFS detector thumbnail."""
    disp = np.arcsinh(np.clip(frame, 0, None))
    vmax = float(np.percentile(disp, 99.6))
    for k in (2, 1, 0):
        off = k * 0.0085
        add_image_inset(
            fig,
            [x + off, y + off, size * 0.48, size],
            disp,
            cmap="gray",
            vmin=0.0,
            vmax=vmax,
            border_color=COLORS["ink"],
            lw=1.0 if k == 0 else 0.7,
            zorder=5 + (2 - k),
        )


def fig01_exposure_io(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 6.8))
    draw_header(ax, "Closed-loop exposure I/O", "0.2 s window · 2 ms cadence")

    # Left panel: Inputs
    draw_box(ax, 0.025, 0.08, 0.285, 0.78, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.016, zorder=1)
    ax.text(0.167, 0.832, "Closed-loop telemetry (0.2 s)", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=COLORS["navy"], zorder=3)

    _draw_shwfs_stack(fig, ax, insets["shwfs_frames"][0], x=0.070, y=0.515, size=0.255)
    ax.text(0.167, 0.482, "100 SHWFS frames  (224 × 224 px)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=COLORS["ink"], zorder=4)
    ax.text(0.167, 0.448, "32 × 32 subapertures · 7 × 7 px · 2 ms cadence", ha="center", va="center",
            fontsize=9.2, color=COLORS["muted"], zorder=4)

    # Applied DM modal command trace inset
    dm = insets["dm_commands"]
    t_ms = insets["time_ms"]
    dm_ax = fig.add_axes([0.055, 0.185, 0.225, 0.205], zorder=6)
    dm_ax.set_facecolor(COLORS["dm_tint"])
    for m_idx, alpha, lw in [(0, 0.95, 1.8), (1, 0.78, 1.4), (2, 0.60, 1.2), (4, 0.45, 1.0)]:
        dm_ax.plot(t_ms, dm[:, m_idx], color=COLORS["dm"], alpha=alpha, lw=lw)
    dm_ax.set_xlim(0, float(t_ms[-1]))
    dm_ax.set_xlabel("Exposure time (ms)", fontsize=8.5, labelpad=2)
    dm_ax.set_ylabel(r"Modal $c_m$ (nm RMS)", fontsize=8.2, labelpad=2)
    dm_ax.tick_params(labelsize=7.5)
    for sp in ("top", "right"):
        dm_ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        dm_ax.spines[sp].set_color(COLORS["dm_dark"])

    ax.text(0.167, 0.122, "100 applied DM commands  (702 modes)", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color=COLORS["dm_dark"], zorder=4)
    ax.text(0.167, 0.094, "Orthonormal modes in nm RMS wavefront OPD", ha="center", va="center",
            fontsize=8.1, color=COLORS["muted"], zorder=4)

    # Center panel: Model + Shared Memory
    draw_box(
        ax, 0.355, 0.21, 0.275, 0.56,
        facecolor=COLORS["spot_soft"], edgecolor=COLORS["navy"], radius=0.018, lw=1.6, zorder=2
    )
    ax.text(0.492, 0.72, "PSF-Reconstruction\nTransformer", ha="center", va="center",
            fontsize=14.5, fontweight="bold", color=COLORS["ink"], zorder=4)
    draw_box(
        ax, 0.382, 0.47, 0.220, 0.155,
        text="Shared Exposure Encoder",
        subtext="Encode 100 frames once",
        facecolor=COLORS["bg"], edgecolor=COLORS["navy"], radius=0.012, fontsize=11.0, subsize=9.3, zorder=4
    )
    draw_box(
        ax, 0.382, 0.26, 0.220, 0.145,
        text="Shared Exposure Memory",
        subtext="Illuminated spots + DM tokens",
        facecolor=COLORS["navy"], edgecolor=COLORS["navy"], text_color="#FFFFFF", sub_color=COLORS["spot_soft"],
        radius=0.012, fontsize=11.0, subsize=9.2, zorder=4
    )
    draw_arrow(ax, (0.492, 0.468), (0.492, 0.408), color=COLORS["navy"], lw=1.8, zorder=5)

    ax.text(0.492, 0.14, "Reused across every phase frame\nand every (x, y, λ) science query",
            ha="center", va="center", fontsize=10.0, color=COLORS["muted"], style="italic", zorder=4)

    # Right panel: Outputs
    draw_box(ax, 0.675, 0.08, 0.300, 0.78, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.016, zorder=1)
    ax.text(0.825, 0.832, "Decoded science products", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=COLORS["navy"], zorder=3)

    # Phase map inset
    phase0 = insets["residual_phase_j_rad"][50]
    pupil = insets["pupil"]
    ph_masked = np.ma.masked_where(pupil <= 0, phase0)
    cmap_ph = matplotlib.colormaps["viridis"].copy()
    cmap_ph.set_bad("#FFFFFF")
    vlim = float(np.percentile(np.abs(phase0[pupil > 0]), 99.0))
    iax_ph, im_ph = add_image_inset(fig, [0.700, 0.505, 0.132, 0.275], ph_masked,
                                    cmap=cmap_ph, vmin=-vlim, vmax=vlim, border_color=COLORS["ink"], lw=1.0)
    cax_ph = fig.add_axes([0.840, 0.515, 0.011, 0.255], zorder=7)
    cb_ph = fig.colorbar(im_ph, cax=cax_ph)
    cb_ph.set_label("rad (1250 nm)", fontsize=8.2)
    cb_ph.ax.tick_params(labelsize=7.5)
    ax.text(0.825, 0.465, "100 on-axis residual phase maps (256 × 256)", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=COLORS["ink"], zorder=4)

    # J and K PSF insets
    psf_j = psf_log_display(insets["psf_j"][0], floor_decades=4.0)
    psf_k = psf_log_display(insets["psf_k"][2], floor_decades=4.0)
    add_image_inset(fig, [0.695, 0.185, 0.112, 0.232], psf_j, cmap="inferno", vmin=-4.0, vmax=0.0, border_color=COLORS["ink"])
    add_image_inset(fig, [0.835, 0.185, 0.112, 0.232], psf_k, cmap="inferno", vmin=-4.0, vmax=0.0, border_color=COLORS["ink"])
    ax.text(0.751, 0.428, "J (1250 nm) on-axis", ha="center", va="center", fontsize=8.6, color=COLORS["navy"], fontweight="bold")
    ax.text(0.891, 0.428, "K (2200 nm) off-axis", ha="center", va="center", fontsize=8.6, color=COLORS["navy"], fontweight="bold")
    ax.text(0.825, 0.130, "1,025 J & K PSF stamps (128 × 128, 21\" FoV)", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=COLORS["ink"], zorder=4)
    ax.text(0.825, 0.098, "log10 relative intensity (4 decades) · SPECULA synthetic insets", ha="center", va="center",
            fontsize=8.3, color=COLORS["muted"], zorder=4)

    # Connecting arrows
    draw_arrow(ax, (0.312, 0.62), (0.353, 0.56), color=COLORS["spot"], lw=2.2)
    draw_arrow(ax, (0.312, 0.30), (0.353, 0.42), color=COLORS["dm"], lw=2.2)
    draw_arrow(ax, (0.632, 0.58), (0.673, 0.64), color=COLORS["navy"], lw=2.2)
    draw_arrow(ax, (0.632, 0.40), (0.673, 0.32), color=COLORS["navy"], lw=2.2)

    save_fig(fig, "fig01_exposure_io")


def fig02_closedloop_delay_fov(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 6.8))
    draw_header(ax, "Closed-loop AO physical constraints", "Three model drivers")

    pupil = insets["pupil"]
    ol = insets["openloop_phase_j_rad"]
    cl = insets["residual_phase_j_rad"][0]
    dm_phase = np.where(pupil > 0, ol - cl, 0.0)
    cmap_ph = matplotlib.colormaps["RdBu_r"].copy()
    cmap_ph.set_bad("#FFFFFF")
    vlim_ol = float(np.percentile(np.abs(ol[pupil > 0]), 98.5))

    # Panel 1: Closed-loop residual
    draw_box(ax, 0.025, 0.075, 0.305, 0.785, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.015, zorder=1)
    ax.text(0.177, 0.828, "1. SHWFS sees only the residual", ha="center", va="center",
            fontsize=12.0, fontweight="bold", color=COLORS["navy"], zorder=3)
    for idx, (arr, lbl, x0) in enumerate([
        (ol, "Atmosphere", 0.042),
        (dm_phase, "DM shape", 0.138),
        (cl, "Residual", 0.234),
    ]):
        m = np.ma.masked_where(pupil <= 0, arr)
        add_image_inset(fig, [x0, 0.515, 0.080, 0.172], m, cmap=cmap_ph, vmin=-vlim_ol, vmax=vlim_ol, border_color=COLORS["ink"], lw=0.9)
        ax.text(x0 + 0.040, 0.708, lbl, ha="center", va="center", fontsize=9.2, fontweight="bold", color=COLORS["ink"])
    ax.text(0.130, 0.60, "−", ha="center", va="center", fontsize=18, fontweight="bold", color=COLORS["navy"])
    ax.text(0.226, 0.60, "=", ha="center", va="center", fontsize=18, fontweight="bold", color=COLORS["navy"])

    rms_ol = float(np.sqrt(np.mean(ol[pupil > 0] ** 2)))
    rms_dm = float(np.sqrt(np.mean(dm_phase[pupil > 0] ** 2)))
    rms_cl = float(np.sqrt(np.mean(cl[pupil > 0] ** 2)))
    ax.text(0.082, 0.482, f"RMS {rms_ol:.2f} rad", ha="center", va="center", fontsize=8.5, color=COLORS["muted"])
    ax.text(0.178, 0.482, f"RMS {rms_dm:.2f} rad", ha="center", va="center", fontsize=8.5, color=COLORS["dm_dark"])
    ax.text(0.274, 0.482, f"RMS {rms_cl:.2f} rad", ha="center", va="center", fontsize=8.5, color=COLORS["navy"], fontweight="bold")
    draw_box(
        ax, 0.045, 0.120, 0.265, 0.320,
        facecolor=COLORS["bg"], edgecolor=COLORS["panel_border"], radius=0.012, zorder=3
    )
    ax.text(
        0.177, 0.280,
        "SHWFS sees only the on-axis residual.\n"
        "Why include applied DM modes?\n"
        "• Compact low-order phase summary\n"
        "  (recovers pre-window integrator state)\n"
        "• Pseudo-open-loop layer amplitude\n"
        "  & lag context (tested in Ablation 1)",
        ha="center", va="center", fontsize=9.0, color=COLORS["ink"], linespacing=1.38, zorder=4
    )

    # Panel 2: 1-step (2 ms) loop delay
    draw_box(ax, 0.348, 0.075, 0.312, 0.785, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.015, zorder=1)
    ax.text(0.504, 0.828, "2. 1-step (2 ms) DM loop delay", ha="center", va="center",
            fontsize=12.0, fontweight="bold", color=COLORS["navy"], zorder=3)

    # Timeline boxes
    draw_box(ax, 0.370, 0.655, 0.115, 0.105, text="Frame t − 1", subtext="t − 2 ms",
             facecolor=COLORS["spot_soft"], edgecolor=COLORS["spot"], fontsize=9.8, subsize=8.6, zorder=4)
    draw_box(ax, 0.525, 0.655, 0.115, 0.105, text="Frame t", subtext="current SHWFS",
             facecolor=COLORS["spot"], edgecolor=COLORS["navy"], text_color="#FFFFFF", sub_color=COLORS["spot_soft"],
             fontsize=9.8, subsize=8.6, zorder=4)
    draw_box(ax, 0.370, 0.485, 0.115, 0.105, text="controller[t−1]", subtext="computed",
             facecolor=COLORS["dm_tint"], edgecolor=COLORS["dm"], text_color=COLORS["dm_dark"], fontsize=9.2, subsize=8.4, zorder=4)
    draw_box(ax, 0.525, 0.485, 0.115, 0.105, text="dm_cmd[t]", subtext="applied to DM",
             facecolor=COLORS["dm"], edgecolor=COLORS["dm_dark"], text_color="#FFFFFF", sub_color=COLORS["dm_tint"],
             fontsize=9.5, subsize=8.4, zorder=4)

    draw_arrow(ax, (0.427, 0.652), (0.427, 0.593), color=COLORS["ink"], lw=1.4)
    draw_arrow(ax, (0.487, 0.538), (0.523, 0.538), color=COLORS["dm_dark"], lw=1.8)
    draw_arrow(ax, (0.582, 0.593), (0.582, 0.652), color=COLORS["dm_dark"], lw=1.6, ls="--")
    ax.text(0.505, 0.562, "+2 ms", ha="center", va="center", fontsize=8.4, fontweight="bold", color=COLORS["dm_dark"])

    # Real trace inset showing 1-frame shift
    t_ax = fig.add_axes([0.386, 0.145, 0.246, 0.265], zorder=6)
    t_ax.set_facecolor(COLORS["bg"])
    t_ms = insets["time_ms"][:35]
    t_ax.step(t_ms, insets["controller_commands"][:35, 0], where="mid",
              color=COLORS["navy"], lw=1.4, ls="--", label="controller[t]")
    t_ax.step(t_ms, insets["dm_commands"][:35, 0], where="mid",
              color=COLORS["dm"], lw=1.8, label="applied dm_cmd[t]")
    t_ax.set_xlabel("Time (ms)", fontsize=8.5, labelpad=2)
    t_ax.set_ylabel("Tip c₀ (nm RMS OPD)", fontsize=8.1, labelpad=2)
    t_ax.tick_params(labelsize=7.5)
    t_ax.legend(fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor=COLORS["panel_border"], loc="upper right")
    for sp in ("top", "right"):
        t_ax.spines[sp].set_visible(False)

    # Panel 3: Multi-frame speckle averaging + off-axis anisoplanatism
    draw_box(ax, 0.678, 0.075, 0.297, 0.785, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.015, zorder=1)
    ax.text(0.826, 0.828, "3. 100-frame integration & 21\" FoV", ha="center", va="center",
            fontsize=11.8, fontweight="bold", color=COLORS["navy"], zorder=3)

    psf0 = psf_log_display(insets["psf_j"][0], 4.0)
    psf4 = psf_log_display(insets["psf_j"][4], 4.0)
    add_image_inset(fig, [0.700, 0.485, 0.116, 0.245], psf0, cmap="inferno", vmin=-4.0, vmax=0.0)
    add_image_inset(fig, [0.836, 0.485, 0.116, 0.245], psf4, cmap="inferno", vmin=-4.0, vmax=0.0)
    ax.text(0.758, 0.752, "On-axis (0\", 0\")", ha="center", va="center", fontsize=9.3, fontweight="bold", color=COLORS["ink"])
    ax.text(0.894, 0.752, "Corner (10.5\", 10.5\")", ha="center", va="center", fontsize=9.3, fontweight="bold", color=COLORS["ink"])
    ax.text(0.826, 0.455, "J-band (1250 nm) · log10 intensity (4 decades)", ha="center", va="center",
            fontsize=8.4, color=COLORS["muted"])

    draw_box(ax, 0.695, 0.120, 0.264, 0.305, facecolor=COLORS["bg"], edgecolor=COLORS["panel_border"], radius=0.012, zorder=3)
    ax.text(
        0.827, 0.272,
        "Every long-exposure PSF (on- & off-axis)\n"
        "integrates all 100 frames to average\n"
        "2 ms speckles and tip/tilt jitter.\n\n"
        "Off-axis rays also sample sheared\n"
        "high-altitude layers across the 21\" FoV.",
        ha="center", va="center", fontsize=9.1, color=COLORS["ink"], linespacing=1.38, zorder=4
    )

    save_fig(fig, "fig02_closedloop_delay_fov")


def fig03_attention_as_reconstructor(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 6.8))
    draw_header(ax, "Static reconstructor vs. dynamic attention", "First-principles intuition")

    # Left: Actual SPECULA closed-loop reconstructor matrix R
    draw_box(ax, 0.025, 0.08, 0.445, 0.78, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.016, zorder=1)
    ax.text(0.247, 0.826, "Classical linear / MAP reconstructor", ha="center", va="center",
            fontsize=13.5, fontweight="bold", color=COLORS["navy"], zorder=3)
    ax.text(0.247, 0.772, r"$\hat{c} = R\, s$   (fixed weights $R_{mk}$ across every frame)",
            ha="center", va="center", fontsize=11.0, color=COLORS["ink"], zorder=3)

    # Real calibrated SPECULA reconstructor matrix [100 modes, 1364 slopes]
    recmat = insets["recmat"].astype(np.float32)
    n_modes_r, n_slopes_r = recmat.shape
    vlim_r = float(np.percentile(np.abs(recmat), 98.5))
    rax = fig.add_axes([0.056, 0.372, 0.182, 0.328], zorder=6)
    rax.imshow(recmat, cmap="RdBu_r", vmin=-vlim_r, vmax=vlim_r, aspect="auto", origin="upper", interpolation="nearest")
    rax.axvline(n_slopes_r / 2.0 - 0.5, color=COLORS["navy"], lw=1.0, ls="--")
    rax.set_xticks([n_slopes_r * 0.25, n_slopes_r * 0.75])
    rax.set_xticklabels([r"$s_x$ (682)", r"$s_y$ (682)"], fontsize=8.0)
    rax.set_yticks([0, n_modes_r - 1])
    rax.set_yticklabels(["0", str(n_modes_r - 1)], fontsize=7.8)
    rax.set_ylabel("Modes", fontsize=8.3, labelpad=1)
    for sp in rax.spines.values():
        sp.set_edgecolor(COLORS["navy"])
        sp.set_linewidth(1.1)
    ax.text(0.147, 0.722, f"SPECULA matrix R ({n_modes_r} × {n_slopes_r})", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=COLORS["navy"])
    ax.text(0.147, 0.325, "Calibrated closed-loop SHWFS reconstructor", ha="center", va="center", fontsize=8.4, color=COLORS["muted"])

    draw_box(ax, 0.255, 0.365, 0.195, 0.340, facecolor=COLORS["bg"], edgecolor=COLORS["panel_border"], radius=0.012, zorder=3)
    ax.text(
        0.352, 0.535,
        "Strengths:\n• Fast & analytically clear\n• Optimal under linear,\n  Gaussian, stationary prior\n\nLimitations:\n• Weights cannot adapt to\n  spot clipping, wind shear,\n  or multi-frame couplings",
        ha="center", va="center", fontsize=9.5, color=COLORS["ink"], linespacing=1.42, zorder=4
    )
    draw_box(ax, 0.055, 0.12, 0.390, 0.155, text="Same linear mixing rule for every exposure",
             subtext="CNNs add nonlinearity, but local kernels miss long-range pupil & spider coupling",
             facecolor=COLORS["bg"], edgecolor=COLORS["panel_border"], fontsize=10.2, subsize=8.9, zorder=3)

    # Transition arrow
    draw_arrow(ax, (0.476, 0.52), (0.522, 0.52), color=COLORS["navy"], lw=2.4, mutation_scale=17)

    # Right: Self- & Cross-Attention
    draw_box(ax, 0.528, 0.08, 0.447, 0.78, facecolor=COLORS["spot_soft"], edgecolor=COLORS["navy"], radius=0.016, lw=1.4, zorder=1)
    ax.text(0.752, 0.826, "Transformer attention (dynamic reconstructor)", ha="center", va="center",
            fontsize=13.5, fontweight="bold", color=COLORS["navy"], zorder=3)
    ax.text(0.752, 0.772, r"$y_i = \sum_j \alpha_{ij}(Q_i, K_j)\, V_j, \quad \alpha_{ij} = \mathrm{softmax}\!\left(\frac{Q_i \cdot K_j}{\sqrt{d_h}}\right)$",
            ha="center", va="center", fontsize=10.8, color=COLORS["ink"], zorder=3)

    # Dynamic attention map over real Subaru illuminated subapertures
    illum = insets["illuminated_mask_32"].astype(float)
    cy, cx = np.mgrid[0:32, 0:32]
    # Query at (10, 21) — illustrate nonlocal coupling across pupil + upwind direction
    qy, qx = 10, 21
    d_local = np.exp(-((cy - qy) ** 2 + (cx - qx) ** 2) / 16.0)
    d_wind = 0.75 * np.exp(-((cy - 18) ** 2 + (cx - 12) ** 2) / 22.0)
    d_spider = 0.45 * np.exp(-((cy - 10) ** 2 + (cx - 10) ** 2) / 14.0)
    att_map = np.ma.masked_where(illum == 0, d_local + d_wind + d_spider)
    cmap_att = matplotlib.colormaps["YlGnBu"].copy()
    cmap_att.set_bad("#FFFFFF")
    iax_a, _ = add_image_inset(fig, [0.562, 0.365, 0.165, 0.340], att_map, cmap=cmap_att, vmin=0.0, vmax=1.1,
                               border_color=COLORS["navy"], lw=1.1)
    iax_a.add_patch(patches.Rectangle((qx - 0.5, qy - 0.5), 1.0, 1.0, fill=False, edgecolor=COLORS["dm_dark"], lw=2.2))
    ax.text(0.644, 0.722, r"Dynamic weights $\alpha_{ij}$", ha="center", va="center", fontsize=10.0, fontweight="bold", color=COLORS["navy"])
    ax.text(0.644, 0.335, "Red box: query subaperture i", ha="center", va="center", fontsize=8.8, color=COLORS["dm_dark"], fontweight="bold")

    draw_box(ax, 0.750, 0.365, 0.200, 0.340, facecolor=COLORS["bg"], edgecolor=COLORS["navy"], radius=0.012, zorder=3)
    ax.text(
        0.850, 0.535,
        "Three physical roles:\n• Query Q: what location,\n  mode, or (x, y, λ) asks\n• Key K: what each sensor\n  or DM token advertises\n• Value V: the telemetry\n  features mixed by " + r"$\alpha_{ij}$" + "\n\nGlobal reach in 1 layer!",
        ha="center", va="center", fontsize=9.4, color=COLORS["ink"], linespacing=1.40, zorder=4
    )
    draw_box(ax, 0.555, 0.12, 0.395, 0.155,
             text=r"Weights $\alpha_{ij}$ recomputed from live telemetry every exposure",
             subtext="Reaches across spiders, distant subapertures, DM modes, and all 100 frames",
             facecolor=COLORS["bg"], edgecolor=COLORS["navy"], fontsize=10.2, subsize=8.9, zorder=3)

    save_fig(fig, "fig03_attention_as_reconstructor")


def fig04_tokenization_pupil_mask(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 6.8))
    draw_header(ax, "Pupil-selective telemetry tokenization", "A + 16 tokens per frame")

    pupil = insets["pupil"]
    illum32 = insets["illuminated_mask_32"]
    n_active = int(illum32.sum())
    n_dark = 1024 - n_active

    # Left: 256x256 pupil + 32x32 tile overlay
    draw_box(ax, 0.025, 0.08, 0.345, 0.78, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.016, zorder=1)
    ax.text(0.197, 0.828, "1. Registered 256 × 256 pupil (32 × 32 tiles)", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=COLORS["navy"], zorder=3)

    iax, _ = add_image_inset(fig, [0.068, 0.255, 0.258, 0.525], pupil, cmap="gray", vmin=0.0, vmax=1.0, border_color=COLORS["ink"])
    # Overlay tile grid & highlight active vs dark
    for gy in range(32):
        for gx in range(32):
            if illum32[gy, gx]:
                iax.add_patch(patches.Rectangle((gx * 8, gy * 8), 8, 8, facecolor=COLORS["spot"], alpha=0.22,
                                                edgecolor=COLORS["spot"], lw=0.35))
            else:
                iax.add_patch(patches.Rectangle((gx * 8, gy * 8), 8, 8, facecolor=COLORS["reg"], alpha=0.35,
                                                edgecolor=COLORS["panel_border"], lw=0.25))
    # Highlight one illuminated subaperture
    hy, hx = 22, 19
    iax.add_patch(patches.Rectangle((hx * 8, hy * 8), 8, 8, facecolor="none", edgecolor=COLORS["query"], lw=2.2))

    ax.text(0.197, 0.195, f"A = {n_active} illuminated subapertures gathered", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color=COLORS["navy"], zorder=4)
    ax.text(0.197, 0.142, f"{n_dark} dark tiles (pupil = 0) never enter projections\n→ zero FLOPs on dark pixels (bitwise invariant)",
            ha="center", va="center", fontsize=8.8, color=COLORS["muted"], zorder=4)

    # Middle: Spot extraction + embedding
    draw_box(ax, 0.405, 0.08, 0.255, 0.78, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.016, zorder=1)
    ax.text(0.532, 0.828, "2. Per-spot embedding", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=COLORS["navy"], zorder=3)

    frame0 = insets["shwfs_frames"][0]
    spot_patch = frame0[hy * 7:(hy + 1) * 7, hx * 7:(hx + 1) * 7]
    add_image_inset(fig, [0.478, 0.545, 0.108, 0.225], np.arcsinh(np.clip(spot_patch, 0, None)),
                    cmap="gray", border_color=COLORS["query_dark"], lw=1.8)
    ax.text(0.532, 0.515, "7 × 7 SHWFS spot (49 px)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=COLORS["ink"])

    draw_box(ax, 0.422, 0.340, 0.222, 0.122, text="asinh(electrons) → Linear",
             subtext="Linear near 0 e⁻ read noise;\nln(2x) on bright spot cores", facecolor=COLORS["spot_soft"], edgecolor=COLORS["spot"],
             fontsize=9.8, subsize=8.2, zorder=4)
    draw_box(ax, 0.428, 0.155, 0.210, 0.125, text="+ 2D Fourier Pos Φ(x, y)",
             subtext="Preserves true detector (x, y)\neven when dark tiles are dropped",
             facecolor=COLORS["bg"], edgecolor=COLORS["navy"], fontsize=10.0, subsize=8.4, zorder=4)
    draw_arrow(ax, (0.532, 0.495), (0.532, 0.463), color=COLORS["ink"], lw=1.5)
    draw_arrow(ax, (0.532, 0.342), (0.532, 0.284), color=COLORS["ink"], lw=1.5)

    draw_arrow(ax, (0.372, 0.61), (0.403, 0.64), color=COLORS["query_dark"], lw=2.0)

    # Right: Full single-frame token sequence
    draw_box(ax, 0.695, 0.08, 0.280, 0.78, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.016, zorder=1)
    ax.text(0.835, 0.828, "3. One frame's token sequence", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=COLORS["navy"], zorder=3)

    draw_box(ax, 0.718, 0.635, 0.234, 0.135, text=f"{n_active} Illuminated Spots",
             subtext="Carry pupil (x, y) coordinates", facecolor=COLORS["spot"], edgecolor=COLORS["navy"],
             text_color="#FFFFFF", sub_color=COLORS["spot_soft"], fontsize=10.6, subsize=8.8, zorder=4)
    draw_box(ax, 0.718, 0.455, 0.234, 0.135, text="12 Applied DM Tokens",
             subtext="Learned projection of 702 modes\n(global mirror state, no detector x,y)",
             facecolor=COLORS["dm"], edgecolor=COLORS["dm_dark"],
             text_color="#FFFFFF", sub_color=COLORS["dm_tint"], fontsize=10.6, subsize=8.4, zorder=4)
    draw_box(ax, 0.718, 0.275, 0.234, 0.135, text="4 Learned Registers",
             subtext="Global per-frame scratchpads\n(discarded before decoding)",
             facecolor=COLORS["reg"], edgecolor=COLORS["reg_dark"],
             text_color="#FFFFFF", sub_color=COLORS["reg_soft"], fontsize=10.6, subsize=8.4, zorder=4)

    # Compact visual strip at bottom
    draw_token_strip(ax, 0.728, 0.145, n_spots=5, n_dm=3, n_reg=2, tw=0.017, th=0.036, gap=0.0045)
    ax.text(0.835, 0.112, f"A + 12 + 4 = {n_active + 16} tokens / frame", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color=COLORS["navy"], zorder=4)

    draw_arrow(ax, (0.662, 0.45), (0.693, 0.69), color=COLORS["spot"], lw=2.0)

    save_fig(fig, "fig04_tokenization_pupil_mask")


def fig05_rope_2d_1d(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 6.8))
    draw_header(ax, "Spatial & temporal rotary embeddings (B4 & B7)", "Unified Query i & Key j Notation")

    # Left: 2D Spatial RoPE
    draw_box(ax, 0.025, 0.08, 0.460, 0.78, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.016, zorder=1)
    ax.text(0.255, 0.826, "B4 · Frame blocks: 2D Spatial RoPE across the pupil", ha="center", va="center",
            fontsize=12.2, fontweight="bold", color=COLORS["navy"], zorder=3)

    # Mini pupil coordinate plane with explicit Query i and Key j labels
    pupil = insets["pupil"]
    iax, _ = add_image_inset(fig, [0.048, 0.382, 0.182, 0.372], pupil, cmap="gray", vmin=0.0, vmax=1.0, border_color=COLORS["navy"])
    iax.scatter([82, 180], [166, 104], s=105, c=[COLORS["spot"], COLORS["query"]], edgecolors=COLORS["ink"], lw=1.5, zorder=8)
    iax.text(82, 192, "Query i\n(xᵢ, yᵢ)", color=COLORS["spot_soft"], fontsize=8.3, fontweight="bold", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.18", fc=COLORS["navy"], ec="none"))
    iax.text(182, 74, "Key j\n(xⱼ, yⱼ)", color=COLORS["ink"], fontsize=8.3, fontweight="bold", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.18", fc=COLORS["query"], ec=COLORS["ink"], lw=0.7))
    iax.annotate("", xy=(176, 107), xytext=(86, 163),
                 arrowprops=dict(arrowstyle="-|>", color=COLORS["dm"], lw=2.1))
    iax.text(134, 148, "(Δx, Δy)", color="#FFFFFF", fontsize=9.0, fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.18", fc=COLORS["dm"], ec="none"))
    ax.text(0.139, 0.344, "Δx = xⱼ − xᵢ,  Δy = yⱼ − yᵢ  on [−1, 1]²", ha="center", va="center", fontsize=8.8, fontweight="bold", color=COLORS["ink"])

    # Rotation circle for one 2-channel slice of q_i and k_j
    ax.text(0.362, 0.774, "One 2-channel pair of qᵢ, kⱼ", ha="center", va="center", fontsize=9.6, fontweight="bold", color=COLORS["navy"])
    r_ax = fig.add_axes([0.264, 0.378, 0.196, 0.372], zorder=6)
    r_ax.set_aspect("equal")
    r_ax.set_xlim(-1.45, 1.45)
    r_ax.set_ylim(-1.42, 1.42)
    r_ax.axis("off")
    th = np.linspace(0, 2 * np.pi, 200)
    r_ax.plot(np.cos(th), np.sin(th), color=COLORS["panel_border"], lw=1.4)
    r_ax.axhline(0, color=COLORS["divider"], lw=0.9)
    r_ax.axvline(0, color=COLORS["divider"], lw=0.9)
    r_ax.text(1.38, -0.16, "ch 1", fontsize=8.0, color=COLORS["muted"], ha="right")
    r_ax.text(0.08, 1.32, "ch 2", fontsize=8.0, color=COLORS["muted"], ha="left")
    a1, a2 = np.deg2rad(26), np.deg2rad(108)
    r_ax.annotate("", xy=(np.cos(a1), np.sin(a1)), xytext=(0, 0),
                  arrowprops=dict(arrowstyle="-|>", color=COLORS["spot"], lw=2.5))
    r_ax.annotate("", xy=(np.cos(a2), np.sin(a2)), xytext=(0, 0),
                  arrowprops=dict(arrowstyle="-|>", color=COLORS["query_dark"], lw=2.5))
    arc = np.linspace(a1, a2, 50)
    r_ax.plot(0.50 * np.cos(arc), 0.50 * np.sin(arc), color=COLORS["dm"], lw=2.1)
    r_ax.text(0.56 * np.cos((a1 + a2) / 2), 0.72 * np.sin((a1 + a2) / 2), r"$\omega_m \Delta x$",
              ha="center", va="center", fontsize=9.6, fontweight="bold", color=COLORS["dm_dark"])
    r_ax.text(1.06 * np.cos(a1), 1.06 * np.sin(a1), r"$R(\omega_m x_i)q_i$", fontsize=9.1, fontweight="bold", color=COLORS["navy"], ha="left")
    r_ax.text(0.95 * np.cos(a2) - 0.08, 1.12 * np.sin(a2), r"$R(\omega_m x_j)k_j$", fontsize=9.1, fontweight="bold", color=COLORS["query_dark"], ha="center")
    ax.text(0.362, 0.344, "6 pairs rotated by x  +  6 pairs by y  (V unrotated)", ha="center", va="center", fontsize=8.4, color=COLORS["muted"])

    draw_box(ax, 0.048, 0.112, 0.414, 0.192,
             text=r"$(R(\omega_m x_i)q_i)^\top (R(\omega_m x_j)k_j) = q_i^\top R(\omega_m(x_j - x_i)) k_j$",
             subtext="Absolute positions xᵢ, xⱼ cancel!  DM tokens pass (0, 0) → R(0) = I₂\n(mirror modes are global across the pupil, not tied to a pixel)",
             facecolor=COLORS["bg"], edgecolor=COLORS["navy"], fontsize=9.8, subsize=8.3, zorder=4)

    # Right: 1D Temporal RoPE (exact same Query i & Key j convention!)
    draw_box(ax, 0.515, 0.08, 0.460, 0.78, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.016, zorder=1)
    ax.text(0.745, 0.826, "B7 · Cross-frame blocks: 1D Temporal RoPE across frames", ha="center", va="center",
            fontsize=12.2, fontweight="bold", color=COLORS["navy"], zorder=3)

    # Timeline schematic
    y_tl = 0.60
    ax.plot([0.555, 0.935], [y_tl, y_tl], color=COLORS["navy"], lw=2.0, zorder=3)
    xs = np.linspace(0.575, 0.915, 7)
    labels = [r"$t=0$", "1", "2", "…", r"Key $t_j$", "…", r"Query $t_i$"]
    for idx_pt, (xv, lb) in enumerate(zip(xs, labels)):
        fc = COLORS["global"] if idx_pt not in (4, 6) else (COLORS["query"] if idx_pt == 4 else COLORS["spot"])
        ax.scatter([xv], [y_tl], s=150, facecolor=fc, edgecolor=COLORS["ink"], lw=1.2, zorder=5)
        ax.text(xv, y_tl - 0.062, lb, ha="center", va="center", fontsize=9.4,
                fontweight="bold" if idx_pt in (4, 6) else "normal", color=COLORS["ink"], zorder=5)
    # Fractional auxiliary reading marker positioned cleanly between frames 1 and 2
    x_aux = 0.5 * (xs[1] + xs[2])
    ax.scatter([x_aux], [y_tl + 0.075], s=130, marker="D", facecolor=COLORS["omega"], edgecolor=COLORS["ink"], lw=1.1, zorder=6)
    ax.plot([x_aux, x_aux], [y_tl, y_tl + 0.065], color=COLORS["omega_dark"], lw=1.3, ls=":")
    ax.text(x_aux, y_tl + 0.130, "Aux sensor\n(fractional t)", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=COLORS["omega_dark"])

    # Relative lag brace/arrow
    draw_arrow(ax, (xs[6], y_tl + 0.03), (xs[4], y_tl + 0.03), color=COLORS["dm_dark"], lw=1.9, rad=0.28, style="-|>")
    ax.text(0.5 * (xs[4] + xs[6]), y_tl + 0.132, r"Signed lag $\Delta t = t_j - t_i$" + "\n(2 ms per frame)",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color=COLORS["dm_dark"])

    # Physical motivation card
    draw_box(ax, 0.540, 0.340, 0.410, 0.165,
             text="Shift-invariant temporal physics",
             subtext="Looking 3 frames upwind (Δt = −6 ms) uses the exact same rotation\nangle difference at tᵢ = 10 ms and at tᵢ = 180 ms.",
             facecolor=COLORS["global_soft"], edgecolor=COLORS["global_dark"], fontsize=10.4, subsize=8.7, zorder=4)

    draw_box(ax, 0.540, 0.112, 0.410, 0.192,
             text=r"$(R(\omega_m t_i)q_i)^\top (R(\omega_m t_j)k_j) = q_i^\top R(\omega_m(t_j - t_i)) k_j$",
             subtext="Applied to every token in global & Ω register stages,\nplus asynchronous auxiliary readings at fractional timestamps",
             facecolor=COLORS["bg"], edgecolor=COLORS["navy"], fontsize=9.8, subsize=8.5, zorder=4)

    save_fig(fig, "fig05_rope_2d_1d")


import matplotlib  # noqa: E402


def generate_part1(insets: dict[str, np.ndarray], meta: dict, only: set[str] | None = None) -> list[str]:
    builders = {
        "fig01_exposure_io": fig01_exposure_io,
        "fig02_closedloop_delay_fov": fig02_closedloop_delay_fov,
        "fig03_attention_as_reconstructor": fig03_attention_as_reconstructor,
        "fig04_tokenization_pupil_mask": fig04_tokenization_pupil_mask,
        "fig05_rope_2d_1d": fig05_rope_2d_1d,
    }
    done = []
    for name, fn in builders.items():
        if only and name not in only:
            continue
        fn(insets, meta)
        done.append(name)
    return done
