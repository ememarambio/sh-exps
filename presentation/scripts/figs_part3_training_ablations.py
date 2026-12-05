"""Generate Figures 10–15 (Act 4 Training Techniques & Act 5 Planned Ablations / Evaluation)."""

from __future__ import annotations

import matplotlib.patches as patches
import numpy as np

from palette import (
    COLORS,
    add_image_inset,
    draw_arrow,
    draw_box,
    draw_header,
    draw_square,
    new_canvas,
    psf_log_display,
    save_fig,
)


def fig10_multimae_wind_tubes(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 7.0))
    draw_header(ax, "Multimodal masked pretraining", "PSF-Reconstruction Transformer")

    # Vertical divider between left masking view and right encoder/decoders
    ax.plot([0.468, 0.468], [0.06, 0.855], color=COLORS["divider"], lw=1.2, zorder=2)

    # ---- Left: Space-Time Wind-Tube Masking Grid ----
    ax.text(0.028, 0.840, "One exposure, two measurement streams", fontsize=13.5, fontweight="bold", color=COLORS["ink"], ha="left")
    ax.text(0.028, 0.772, r"$K \approx 2d / (v_{\max}\Delta t)$", fontsize=13.5, color=COLORS["ink"], ha="left")
    ax.text(0.215, 0.772, "Frozen-flow detector tube length", fontsize=9.8, color=COLORS["muted"], ha="left")

    # Extract 4 real illuminated 7x7 spots across 9 consecutive frames
    frames = insets["shwfs_frames"]
    spot_coords = [(22, 19), (19, 23), (12, 11), (10, 21)]
    grid_x0, grid_y0 = 0.072, 0.305
    cw, ch, gap = 0.036, 0.076, 0.0045

    # Bracket for K frames (first 3 frames)
    bx0, bx1, by = grid_x0, grid_x0 + 3 * cw + 2 * gap, grid_y0 + 4 * (ch + gap) + 0.028
    ax.plot([bx0, bx0, bx1, bx1], [by - 0.012, by, by, by - 0.012], color=COLORS["navy"], lw=1.5)
    ax.text(0.5 * (bx0 + bx1), by + 0.022, "K frames (1 wind tube)", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color=COLORS["navy"])

    # Visible pattern: (row_index, tube_index) -> visible or hidden
    # 4 rows x 9 frames (3 tubes of K=3 frames)
    visible_tubes = {(0, 1), (2, 0), (3, 2)}
    queried_cell = (0, 1)  # row 0, frame 1 (inside hidden tube 0)

    ax.text(0.032, grid_y0 + 2 * (ch + gap), "Subaperture", ha="center", va="center",
            rotation=90, fontsize=10.5, color=COLORS["ink"])

    for r in range(4):
        ry = grid_y0 + (3 - r) * (ch + gap)
        ax.text(grid_x0 - 0.014, ry + ch / 2, str(r + 1), ha="right", va="center", fontsize=9.5, color=COLORS["ink"])
        sy, sx = spot_coords[r]
        for t in range(9):
            rx = grid_x0 + t * (cw + gap)
            tube = t // 3
            if (r, tube) in visible_tubes:
                patch_img = np.arcsinh(np.clip(frames[t * 3, sy * 7:(sy + 1) * 7, sx * 7:(sx + 1) * 7], 0, None))
                add_image_inset(fig, [rx, ry, cw, ch], patch_img, cmap="gray", border_color=COLORS["ink"], lw=0.8, zorder=5)
            elif (r, t) == queried_cell:
                draw_square(ax, rx, ry, cw, ch, facecolor=COLORS["masked_query"],
                            edgecolor=COLORS["masked_query_edge"], lw=1.8, zorder=5)
            else:
                draw_square(ax, rx, ry, cw, ch, facecolor=COLORS["masked"],
                            edgecolor=COLORS["divider"], lw=0.85, zorder=4)

    # Tube boundary dashed verticals
    for b_t in (3, 6):
        vx = grid_x0 + b_t * (cw + gap) - gap / 2
        ax.plot([vx, vx], [grid_y0 - 0.015, grid_y0 + 4 * (ch + gap) + 0.010],
                color=COLORS["navy"], ls=":", lw=1.1, zorder=6)

    # DM command row below spots
    dm_y = grid_y0 - ch - 0.022
    ax.text(grid_x0 - 0.014, dm_y + ch / 2, "DM", ha="right", va="center",
            fontsize=10.5, fontweight="bold", color=COLORS["dm_dark"])
    dm_vis = {0, 2, 5, 8}
    dm_vals = insets["dm_commands"][:9, :8]
    for t in range(9):
        rx = grid_x0 + t * (cw + gap)
        if t in dm_vis:
            draw_square(ax, rx, dm_y, cw, ch, facecolor=COLORS["dm"], edgecolor=COLORS["dm_dark"], lw=1.0, zorder=4)
            # Tiny waveform glyph inside visible DM square
            wx = np.linspace(rx + 0.004, rx + cw - 0.004, 6)
            wy_raw = dm_vals[t, :6]
            wy_norm = (wy_raw - wy_raw.min()) / (np.ptp(wy_raw) + 1e-6)
            wy = dm_y + 0.015 + wy_norm * (ch - 0.030)
            ax.plot(wx, wy, color="#FFFFFF", lw=1.2, zorder=5)
        else:
            draw_square(ax, rx, dm_y, cw, ch, facecolor=COLORS["masked"], edgecolor=COLORS["divider"], lw=0.85, zorder=4)

    # Detector frame axis arrow
    draw_arrow(ax, (grid_x0, dm_y - 0.028), (grid_x0 + 9 * cw + 8 * gap, dm_y - 0.028),
               color=COLORS["navy"], lw=1.6, mutation_scale=13)
    ax.text(grid_x0 + 4.5 * (cw + gap), dm_y - 0.056, "Detector frame (2 ms steps)",
            ha="center", va="center", fontsize=9.8, color=COLORS["ink"])

    # Legend at bottom left
    draw_square(ax, 0.062, 0.095, 0.018, 0.035, facecolor=COLORS["masked"], edgecolor=COLORS["divider"], lw=0.9)
    ax.text(0.088, 0.112, "Hidden measurement", ha="left", va="center", fontsize=9.2, color=COLORS["ink"])
    draw_square(ax, 0.255, 0.095, 0.018, 0.035, facecolor=COLORS["masked_query"], edgecolor=COLORS["masked_query_edge"], lw=1.6)
    ax.text(0.281, 0.112, "Queried hidden spot", ha="left", va="center", fontsize=9.2, color=COLORS["ink"])
    ax.text(0.245, 0.052, "Dirichlet visible budget (25%) + 15% whole-source dropout for non-image streams",
            ha="center", va="center", fontsize=8.8, color=COLORS["muted"])

    # ---- Right: Shared Encoder + Temporary Reconstruction Heads ----
    ax.text(0.495, 0.840, "Reconstruct the hidden measurements", fontsize=13.5, fontweight="bold", color=COLORS["ink"], ha="left")

    # Visible token inputs
    for x0, col, lbl in [(0.528, COLORS["spot"], "Visible spots"), (0.698, COLORS["dm"], "Visible DM"), (0.865, COLORS["reg"], "Registers")]:
        for k in range(3):
            draw_square(ax, x0 + k * 0.020, 0.742, 0.015, 0.032, facecolor=col, edgecolor=COLORS["ink"], lw=0.85)
        ax.text(x0 + 0.027, 0.715, lbl, ha="center", va="center", fontsize=9.6, fontweight="bold", color=COLORS["ink"])
        draw_arrow(ax, (x0 + 0.027, 0.695), (x0 + 0.027, 0.642), color=COLORS["ink"], lw=1.4, mutation_scale=11)

    # Shared encoder box
    draw_box(ax, 0.500, 0.562, 0.450, 0.076, text="Shared encoder  ·  Interleaved or Ω",
             facecolor=COLORS["spot_mid"], edgecolor=COLORS["navy"], text_color=COLORS["ink"],
             radius=0.014, fontsize=11.8, lw=1.4, zorder=4)

    # Branch to two temporary decoders
    ax.plot([0.725, 0.725], [0.560, 0.525], color=COLORS["ink"], lw=1.4)
    ax.plot([0.605, 0.845], [0.525, 0.525], color=COLORS["ink"], lw=1.4)
    draw_arrow(ax, (0.605, 0.525), (0.605, 0.486), color=COLORS["ink"], lw=1.4, mutation_scale=11)
    draw_arrow(ax, (0.845, 0.525), (0.845, 0.486), color=COLORS["ink"], lw=1.4, mutation_scale=11)

    draw_box(ax, 0.502, 0.405, 0.206, 0.078, text="Spot decoder", subtext="Query: (frame, subap)",
             facecolor=COLORS["spot_soft"], edgecolor=COLORS["navy"], text_color=COLORS["ink"], sub_color=COLORS["navy"],
             radius=0.012, fontsize=10.8, subsize=8.6, lw=1.2, zorder=4)
    draw_box(ax, 0.738, 0.405, 0.212, 0.078, text="Command decoder", subtext="Query: frame of application",
             facecolor=COLORS["dm_soft"], edgecolor=COLORS["dm_dark"], text_color=COLORS["ink"], sub_color=COLORS["dm_dark"],
             radius=0.012, fontsize=10.8, subsize=8.6, lw=1.2, zorder=4)

    draw_arrow(ax, (0.605, 0.402), (0.605, 0.342), color=COLORS["ink"], lw=1.4, mutation_scale=11)
    draw_arrow(ax, (0.845, 0.402), (0.845, 0.342), color=COLORS["ink"], lw=1.4, mutation_scale=11)

    # Target spot inset
    sy, sx = spot_coords[0]
    tgt_spot = np.arcsinh(np.clip(frames[3, sy * 7:(sy + 1) * 7, sx * 7:(sx + 1) * 7], 0, None))
    add_image_inset(fig, [0.562, 0.175, 0.086, 0.162], tgt_spot, cmap="gray", border_color=COLORS["ink"], lw=1.1)
    ax.text(0.605, 0.140, "7 × 7 detector pixels\n(asinh electrons)", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color=COLORS["ink"])

    # Target modal bar chart inset (real SPECULA modes)
    m_ax = fig.add_axes([0.754, 0.180, 0.182, 0.155], zorder=6)
    m_ax.set_facecolor(COLORS["dm_tint"])
    m_vals = insets["dm_commands"][3, :18]
    m_ax.axhline(0, color=COLORS["dm_dark"], lw=0.7)
    m_ax.bar(np.arange(len(m_vals)), m_vals, width=0.55, color=COLORS["dm_dark"])
    m_ax.set_xticks([])
    m_ax.set_yticks([])
    for sp in m_ax.spines.values():
        sp.set_edgecolor(COLORS["dm"])
        sp.set_linewidth(1.0)
    ax.text(0.845, 0.140, "Modal DM coefficients\n(RMS-normalized; 702 full)", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color=COLORS["ink"])

    ax.text(0.725, 0.068, "Loss = masked spot MSE + masked command MSE  (equal source weight)",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=COLORS["navy"])

    save_fig(fig, "fig10_multimae_wind_tubes")


def fig11_hellinger_vs_mse_loss(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 6.8))
    draw_header(ax, "Squared Hellinger vs. intensity MSE", "PSF shape & flux losses")

    # Use real SPECULA J-band on-axis PSF and build an honest halo-perturbed counterpart
    # (blend 8% mid-field PSF into on-axis PSF -> realistic Strehl/halo error)
    q_raw = insets["psf_j"][0].astype(np.float64)
    p_raw = 0.84 * insets["psf_j"][0].astype(np.float64) + 0.16 * insets["psf_j"][3].astype(np.float64)
    # Normalize each stamp to unit flux inside crop (exact definition of shape p, q)
    q = q_raw / q_raw.sum()
    p = p_raw / p_raw.sum()

    # Radial profile (azimuthal mean)
    s = q.shape[0]
    yy, xx = np.mgrid[0:s, 0:s]
    rr = np.hypot(xx - s / 2.0, yy - s / 2.0)
    rbins = np.arange(0, 60)
    prof_q = np.array([q[(rr >= r) & (rr < r + 1)].mean() for r in rbins])
    prof_p = np.array([p[(rr >= r) & (rr < r + 1)].mean() for r in rbins])

    # Per-pixel loss contribution maps
    eps = 1e-12
    mse_map = (p - q) ** 2
    hel_map = 0.5 * (np.sqrt(p + eps) - np.sqrt(q + eps)) ** 2
    mse_norm = mse_map / mse_map.sum()
    hel_norm = hel_map / hel_map.sum()

    core_mask = rr <= 6.0
    mse_core_pct = 100.0 * mse_norm[core_mask].sum()
    mse_halo_pct = 100.0 - mse_core_pct
    hel_core_pct = 100.0 * hel_norm[core_mask].sum()
    hel_halo_pct = 100.0 - hel_core_pct

    # Panel 1: Radial profile
    p1 = fig.add_axes([0.065, 0.24, 0.275, 0.56], zorder=5)
    p1.set_facecolor(COLORS["bg"])
    p1.semilogy(rbins, np.clip(prof_q, 1e-7, None), color=COLORS["navy"], lw=2.2, label="True SPECULA J PSF")
    p1.semilogy(rbins, np.clip(prof_p, 1e-7, None), color=COLORS["dm"], lw=1.9, ls="--", label="Halo-perturbed pred.")
    p1.axvspan(0, 6, color=COLORS["query_soft"], alpha=0.65, label="Core (r ≤ 6 px)")
    p1.axvspan(6, 58, color=COLORS["spot_soft"], alpha=0.35, label="Speckled halo")
    p1.set_xlim(0, 55)
    p1.set_ylim(1e-6, 1e-1)
    p1.set_xlabel("Radius from PSF center (pixels)", fontsize=9.8)
    p1.set_ylabel("Azimuthal mean flux (log scale)", fontsize=9.8)
    p1.set_title("1. Core vs. halo dynamic range", fontsize=11.5, fontweight="bold", color=COLORS["navy"], pad=8)
    p1.tick_params(labelsize=8.8)
    p1.legend(fontsize=8.2, frameon=True, facecolor="#FFFFFF", edgecolor=COLORS["panel_border"], loc="upper right")
    for sp in ("top", "right"):
        p1.spines[sp].set_visible(False)

    # Panel 2: MSE spatial loss map
    p2 = fig.add_axes([0.390, 0.27, 0.245, 0.52], zorder=5)
    im2 = p2.imshow(np.log10(np.clip(mse_norm / mse_norm.max(), 1e-4, 1.0)), cmap="inferno", vmin=-4.0, vmax=0.0, origin="lower")
    circ2 = patches.Circle((64, 64), 6.0, fill=False, edgecolor=COLORS["query"], lw=1.5, ls="--")
    p2.add_patch(circ2)
    p2.set_xticks([])
    p2.set_yticks([])
    p2.set_title(r"2. Pixel MSE loss share: $(p - q)^2 / \mathcal{L}$", fontsize=10.8, fontweight="bold", color=COLORS["dm_dark"], pad=8)
    ax.text(0.512, 0.215, f"Core (r ≤ 6 px): {mse_core_pct:.1f}% of scalar loss", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=COLORS["dm_dark"])
    ax.text(0.512, 0.175, f"Halo (r > 6 px): {mse_halo_pct:.1f}% of loss  → halo underweighted", ha="center", va="center",
            fontsize=9.1, color=COLORS["muted"])

    # Panel 3: Hellinger spatial loss map
    p3 = fig.add_axes([0.680, 0.27, 0.245, 0.52], zorder=5)
    im3 = p3.imshow(np.log10(np.clip(hel_norm / hel_norm.max(), 1e-4, 1.0)), cmap="inferno", vmin=-4.0, vmax=0.0, origin="lower")
    circ3 = patches.Circle((64, 64), 6.0, fill=False, edgecolor=COLORS["query"], lw=1.5, ls="--")
    p3.add_patch(circ3)
    p3.set_xticks([])
    p3.set_yticks([])
    p3.set_title(r"3. Pixel Hellinger share: $\frac{1}{2}(\sqrt{p}-\sqrt{q})^2 / \mathcal{L}$", fontsize=10.5, fontweight="bold", color=COLORS["global_dark"], pad=8)
    ax.text(0.802, 0.215, f"Core (r ≤ 6 px): {hel_core_pct:.1f}% of scalar loss", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=COLORS["navy"])
    ax.text(0.802, 0.175, f"Halo (r > 6 px): {hel_halo_pct:.1f}% of loss  → core & halo balanced", ha="center", va="center",
            fontsize=9.1, color=COLORS["global_dark"], fontweight="bold")

    # Shared colorbar on far right
    cax = fig.add_axes([0.935, 0.30, 0.012, 0.46], zorder=6)
    cb = fig.colorbar(im3, cax=cax)
    cb.set_label("log10(pixel loss term / peak pixel term)", fontsize=8.4)
    cb.ax.tick_params(labelsize=8.0)

    # Bottom summary banner covering all 3 loss terms
    draw_box(
        ax, 0.030, 0.045, 0.940, 0.095,
        text="Supervised objective = (1) Dimensionless Phase MSE  +  (2) Squared Hellinger PSF Shape  +  (3) Crop-Flux MSE",
        subtext="Target phase auto-demeans piston while predicted piston stays penalized · Crop-flux MSE preserves energy scattered outside the 128 × 128 crop",
        facecolor=COLORS["panel"], edgecolor=COLORS["navy"], fontsize=10.6, subsize=8.9, radius=0.012, zorder=4
    )

    save_fig(fig, "fig11_hellinger_vs_mse_loss")


def fig12_fraunhofer_consistency(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 6.8))
    draw_header(ax, "Detached Fraunhofer optical consistency", "On-axis physics check")

    # Top branch: Phase decoder -> Fraunhofer optics -> Stop-gradient
    ax.text(0.032, 0.825, "Physical optical forward path (on-axis only)", fontsize=12.5, fontweight="bold", color=COLORS["navy"])

    pupil = insets["pupil"]
    ph = insets["residual_phase_j_rad"][50]
    ph_m = np.ma.masked_where(pupil <= 0, ph)
    cmap_ph = matplotlib.colormaps["viridis"].copy()
    cmap_ph.set_bad("#FFFFFF")
    vlim = float(np.percentile(np.abs(ph[pupil > 0]), 99.0))
    add_image_inset(fig, [0.032, 0.560, 0.102, 0.215], ph_m, cmap=cmap_ph, vmin=-vlim, vmax=vlim, border_color=COLORS["ink"])
    ax.text(0.083, 0.528, "Predicted 100 phase maps\n" + r"$\phi_J(t)$ at 1250 nm", ha="center", va="center", fontsize=9.2, fontweight="bold")

    draw_arrow(ax, (0.138, 0.668), (0.172, 0.668), color=COLORS["navy"], lw=1.8)
    draw_box(ax, 0.175, 0.590, 0.165, 0.155, text="Wavelength scaling\n& complex pupil",
             subtext=r"$E_t = A \exp\!\left(i\,\phi_J(t)\frac{1250}{\lambda}\right)$",
             facecolor=COLORS["spot_soft"], edgecolor=COLORS["navy"], fontsize=10.2, subsize=9.5, zorder=4)

    draw_arrow(ax, (0.343, 0.668), (0.376, 0.668), color=COLORS["navy"], lw=1.8)
    draw_box(ax, 0.379, 0.590, 0.175, 0.155, text="Fraunhofer 2D FFT\n& 100-frame average",
             subtext="512 × 512 FFT → full-grid unit flux\n→ central 128 × 128 crop",
             facecolor=COLORS["spot_soft"], edgecolor=COLORS["navy"], fontsize=10.2, subsize=8.6, zorder=4)

    draw_arrow(ax, (0.557, 0.668), (0.592, 0.668), color=COLORS["navy"], lw=1.8)
    psf_prop = psf_log_display(insets["psf_j"][0], 4.0)
    add_image_inset(fig, [0.596, 0.560, 0.102, 0.215], psf_prop, cmap="inferno", vmin=-4.0, vmax=0.0, border_color=COLORS["ink"])
    ax.text(0.647, 0.528, "Propagated on-axis PSF", ha="center", va="center", fontsize=9.2, fontweight="bold")

    # Stop-gradient gate
    draw_arrow(ax, (0.702, 0.668), (0.735, 0.668), color=COLORS["dm_dark"], lw=2.0)
    draw_box(ax, 0.738, 0.590, 0.232, 0.155, text="STOP-GRADIENT",
             subtext="detach_propagated = True (default)\nBlocks gradients back into phase head",
             facecolor=COLORS["dm"], edgecolor=COLORS["dm_dark"], text_color="#FFFFFF", sub_color=COLORS["dm_tint"],
             fontsize=11.5, subsize=8.7, lw=1.6, zorder=5)

    # Bottom branch: Direct PSF Decoder on-axis prediction -> Consistency Loss
    ax.text(0.032, 0.415, "Direct neural prediction path (same exposure & wavelength)", fontsize=12.5, fontweight="bold", color=COLORS["navy"])
    draw_box(ax, 0.032, 0.225, 0.245, 0.135, text="PSF Decoder  at  (0\", 0\", λ)",
             subtext="Predicts on-axis J or K stamp directly from memory",
             facecolor=COLORS["query_soft"], edgecolor=COLORS["query_dark"], text_color=COLORS["ink"], sub_color=COLORS["query_dark"],
             fontsize=10.5, subsize=8.8, zorder=4)

    draw_arrow(ax, (0.280, 0.292), (0.592, 0.292), color=COLORS["navy"], lw=1.8)
    add_image_inset(fig, [0.596, 0.185, 0.102, 0.215], psf_prop, cmap="inferno", vmin=-4.0, vmax=0.0, border_color=COLORS["query_dark"], lw=1.3)
    ax.text(0.647, 0.152, "Direct on-axis PSF", ha="center", va="center", fontsize=9.2, fontweight="bold")

    draw_arrow(ax, (0.702, 0.292), (0.735, 0.292), color=COLORS["navy"], lw=1.8)
    draw_arrow(ax, (0.854, 0.586), (0.854, 0.372), color=COLORS["dm_dark"], lw=2.0)
    draw_box(ax, 0.738, 0.225, 0.232, 0.145, text="0.1 × Consistency Loss",
             subtext="Squared Hellinger + Crop-Flux MSE\nUpdates PSF decoder only",
             facecolor=COLORS["global_soft"], edgecolor=COLORS["global_dark"], text_color=COLORS["ink"], sub_color=COLORS["global_dark"],
             fontsize=10.8, subsize=8.8, lw=1.4, zorder=4)

    # Bottom rationale & WSD branching bar
    draw_box(
        ax, 0.032, 0.042, 0.938, 0.082,
        text="Rollout: (1) psfr eval --check-gt-propagation  →  (2) branch from WSD .stable.pt (--consistency-weight 0.1)",
        subtext="Detaching blocks unmodeled PSF fitting-error ripples from phase · .best.pt is still selected strictly by unweighted V_ref = L_phase + L_Hel + L_flux",
        facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], fontsize=9.6, subsize=8.5, radius=0.010, zorder=3
    )

    save_fig(fig, "fig12_fraunhofer_consistency")


def fig13_muon_adamw_partition(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 6.8))
    draw_header(ax, "Three-way Muon + 2-group AdamW split", "Module-typed partition & independent clipping")

    # Top 3 Legend pills (Muon, AdamW Decay, AdamW Zero-Decay)
    draw_box(ax, 0.030, 0.785, 0.300, 0.078,
             text="Muon (65.5% · wd = 0.05)",
             subtext="Hidden 2D Linear weights in blocks (match_rms_adamw)",
             facecolor=COLORS["spot"], edgecolor=COLORS["navy"], text_color="#FFFFFF", sub_color=COLORS["spot_soft"],
             fontsize=10.3, subsize=8.2, radius=0.012, zorder=4)
    draw_box(ax, 0.350, 0.785, 0.300, 0.078,
             text="AdamW · Decay (wd = 0.05)",
             subtext="Boundary & readout Linear / Conv2d weight matrices",
             facecolor=COLORS["dm"], edgecolor=COLORS["dm_dark"], text_color="#FFFFFF", sub_color=COLORS["dm_tint"],
             fontsize=10.3, subsize=8.2, radius=0.012, zorder=4)
    draw_box(ax, 0.670, 0.785, 0.300, 0.078,
             text="AdamW · Zero-Decay (wd = 0.0)",
             subtext="RMSNorm, LayerScale, pos_gain, biases, 3D/4D tokens",
             facecolor=COLORS["global_dark"], edgecolor=COLORS["navy"], text_color="#FFFFFF", sub_color=COLORS["global_soft"],
             fontsize=10.3, subsize=8.2, radius=0.012, zorder=4)

    # Architecture parameter ownership map (4 columns)
    cols = [
        (
            0.030, 0.215, "1. Input Projections",
            [
                ("SHWFS 7×7 patch_embed.proj", "decay"),
                ("DM command_proj (702→12×d)", "decay"),
                ("FourierPosEmbed.proj (18→d)", "decay"),
                ("pos_gain=1, biases, regs & IDs", "no_decay"),
                ("TelemetryAdapter.projection", "decay"),
            ],
        ),
        (
            0.268, 0.228, "2. Exposure Encoder (24 blocks)",
            [
                ("12 Frame blocks: QKV, proj, MLP", "muon"),
                ("12 Cross-frame blocks: QKV, MLP", "muon"),
                ("Pre/QK-RMSNorm & LayerScale", "no_decay"),
                ("Exit RMSNorm (spots, DM, aux)", "no_decay"),
            ],
        ),
        (
            0.520, 0.215, "3. Phase Decoder (3 blocks)",
            [
                ("PupilPatchQueries & Fourier proj", "decay"),
                ("3 Cross-Attn & MLP 2D weights", "muon"),
                ("Norms, LayerScale & pos_gain=1", "no_decay"),
                ("Phase output head (Linear→64)", "decay"),
            ],
        ),
        (
            0.758, 0.212, "4. PSF Decoder (1 block)",
            [
                ("(x, y, λ) MLP & Fourier proj", "decay"),
                ("PSF Cross-Attn & MLP 2D weights", "muon"),
                ("K-only IDs, Norms, LS, flux bias", "no_decay"),
                ("128² image & flux.weight heads", "decay"),
            ],
        ),
    ]

    style_map = {
        "muon": (COLORS["spot_soft"], COLORS["navy"], COLORS["navy"], "Muon · wd = 0.05"),
        "decay": (COLORS["dm_soft"], COLORS["dm_dark"], COLORS["dm_dark"], "AdamW · wd = 0.05"),
        "no_decay": (COLORS["global_soft"], COLORS["global_dark"], COLORS["global_dark"], "AdamW · wd = 0.0"),
    }

    for cx, cw, heading, items in cols:
        draw_box(ax, cx, 0.225, cw, 0.520, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.015, zorder=1)
        ax.text(cx + cw / 2, 0.712, heading, ha="center", va="center", fontsize=10.4, fontweight="bold", color=COLORS["navy"], zorder=3)
        n = len(items)
        top_y = 0.655
        step = 0.088 if n == 5 else 0.105
        bh = 0.070 if n == 5 else 0.082
        for i, (label, opt) in enumerate(items):
            by = top_y - i * step - bh
            fc, ec, tc, tag = style_map[opt]
            draw_box(ax, cx + 0.012, by, cw - 0.024, bh, text=label, subtext=tag,
                     facecolor=fc, edgecolor=ec, text_color=COLORS["ink"], sub_color=tc,
                     fontsize=8.9, subsize=8.1, radius=0.010, lw=1.2, zorder=4)

    # Flow arrows between columns (route Encoder -> PSF Decoder cleanly beneath column 3)
    draw_arrow(ax, (0.247, 0.48), (0.266, 0.48), color=COLORS["ink"], lw=1.6, mutation_scale=12)
    draw_arrow(ax, (0.498, 0.48), (0.518, 0.48), color=COLORS["ink"], lw=1.6, mutation_scale=12)
    ax.plot([0.382, 0.382, 0.864], [0.225, 0.200, 0.200], color=COLORS["navy"], lw=1.4, ls="--", zorder=3)
    draw_arrow(ax, (0.864, 0.200), (0.864, 0.225), color=COLORS["navy"], lw=1.4, ls="--", mutation_scale=11, zorder=4)
    ax.text(0.625, 0.207, "Shared exposure memory → PSF decoder", ha="center", va="bottom",
            fontsize=8.3, color=COLORS["navy"], style="italic")

    # Bottom conceptual intuition card
    draw_box(
        ax, 0.030, 0.055, 0.940, 0.130,
        text="Why module-typed 3-way split + independent per-pool gradient clipping?",
        subtext="Module ownership keeps 3D/4D broadcast register & slot tokens out of weight decay, preserving QK-RMSNorm temperature & flux bias.\n"
                "Clipping Muon & AdamW norms independently at 1.0 prevents early PSF readout halo spikes from attenuating encoder Nesterov momentum.",
        facecolor=COLORS["bg"], edgecolor=COLORS["navy"], fontsize=10.4, subsize=8.9, radius=0.012, zorder=4
    )

    save_fig(fig, "fig13_muon_adamw_partition")


def fig14_ablation_matrix_funnel(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 6.8))
    draw_header(ax, "Planned encoder & telemetry ablations", "Experimental roadmap")

    # ---- Left Column: Main Attention Ablation + 2x2 Telemetry x Capacity Matrix ----
    # Top Left: Interleaved vs Omega
    draw_box(ax, 0.025, 0.565, 0.465, 0.290, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.015, zorder=1)
    ax.text(0.257, 0.822, "Main encoder ablation: Interleaved vs. Ω", ha="center", va="center",
            fontsize=12.2, fontweight="bold", color=COLORS["navy"])
    draw_box(ax, 0.045, 0.675, 0.195, 0.105, text="Interleaved (baseline)", subtext="12 global cross-frame stages",
             facecolor=COLORS["global_soft"], edgecolor=COLORS["global_dark"], fontsize=10.0, subsize=8.6, zorder=4)
    ax.text(0.257, 0.728, "vs.", ha="center", va="center", fontsize=11.0, fontweight="bold", color=COLORS["muted"])
    draw_box(ax, 0.275, 0.675, 0.195, 0.105, text="Ω encoder", subtext="Register-only at stages 2, 6, 10",
             facecolor=COLORS["omega_soft"], edgecolor=COLORS["omega_dark"], fontsize=10.0, subsize=8.6, zorder=4)
    ax.text(0.257, 0.615, "Matched initial weights, splits, seeds, & masks (pretrain + fine-tune)\nCompare error at BOTH equal optimizer updates AND equal compute",
            ha="center", va="center", fontsize=9.1, color=COLORS["ink"], linespacing=1.38)

    # Bottom Left: 2x2 Telemetry x Capacity Factorial
    draw_box(ax, 0.025, 0.075, 0.465, 0.460, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.015, zorder=1)
    ax.text(0.257, 0.500, "Core 2 × 2 check: DM telemetry × encoder capacity", ha="center", va="center",
            fontsize=12.0, fontweight="bold", color=COLORS["navy"])

    # Column & row headers for 2x2
    ax.text(0.232, 0.448, "Encoder dim = 144\n(Decoders = 144)", ha="center", va="center", fontsize=9.2, fontweight="bold", color=COLORS["navy"])
    ax.text(0.398, 0.448, "Encoder dim = 192\n(Decoders = 144)", ha="center", va="center", fontsize=9.2, fontweight="bold", color=COLORS["navy"])
    ax.text(0.088, 0.348, "Real DM\ncommands", ha="center", va="center", fontsize=9.5, fontweight="bold", color=COLORS["dm_dark"])
    ax.text(0.088, 0.215, "Zeroed DM\n(slots kept!)", ha="center", va="center", fontsize=9.5, fontweight="bold", color=COLORS["reg_dark"])

    cells = [
        (0.155, 0.295, "Common baseline", "SHWFS + real DM", COLORS["spot_soft"], COLORS["navy"]),
        (0.322, 0.295, "Richer memory", "More capacity at\nfixed decoders", COLORS["spot_soft"], COLORS["navy"]),
        (0.155, 0.162, "Matched control", "Isolates DM value\nwithout dropping slots", COLORS["bg"], COLORS["reg_dark"]),
        (0.322, 0.162, "Capacity interaction", "Does DM value\ndepend on dim?", COLORS["bg"], COLORS["reg_dark"]),
    ]
    for cx, cy, t1, t2, fc, ec in cells:
        draw_box(ax, cx, cy, 0.152, 0.108, text=t1, subtext=t2, facecolor=fc, edgecolor=ec,
                 fontsize=9.4, subsize=8.1, radius=0.010, lw=1.2, zorder=4)

    ax.text(0.257, 0.112, "Keeping zeroed DM slots intact separates telemetry value from extra compute.",
            ha="center", va="center", fontsize=8.8, color=COLORS["muted"], style="italic")

    # ---- Right Column: 5-Step Sequential Ablation Ladder ----
    draw_box(ax, 0.515, 0.075, 0.460, 0.780, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.015, zorder=1)
    ax.text(0.745, 0.822, "Five-step sequential decision ladder", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=COLORS["navy"])

    steps = [
        ("1. Telemetry value (dim 144)", "Real vs. zeroed applied DM commands; add new streams separately", COLORS["dm_soft"], COLORS["dm_dark"]),
        ("2. Decoder fusion path", "PSF decoder with vs. without direct access to 12 DM keys / frame", COLORS["spot_soft"], COLORS["navy"]),
        ("3. Early capacity check", "Repeat top pair at encoder dim = 192 (decoders held at 144)", COLORS["global_soft"], COLORS["global_dark"]),
        ("4. Objective & decoder depth", "Hellinger vs. pixel MSE · GELU vs. SiLU · psf_depth 1 vs. 2", COLORS["query_soft"], COLORS["query_dark"]),
        ("5. Sparse experts (Top-1 MoE)", "Replace encoder FFN with Switch-style MoE at matched active compute", COLORS["omega_soft"], COLORS["omega_dark"]),
    ]

    sy = 0.705
    for idx, (st_title, st_sub, fc, ec) in enumerate(steps):
        draw_box(ax, 0.542, sy, 0.406, 0.095, text=st_title, subtext=st_sub,
                 facecolor=fc, edgecolor=ec, text_color=COLORS["ink"], sub_color=ec,
                 fontsize=10.2, subsize=8.6, radius=0.012, lw=1.3, zorder=4)
        if idx < len(steps) - 1:
            draw_arrow(ax, (0.745, sy - 0.002), (0.745, sy - 0.036), color=COLORS["navy"], lw=1.5, mutation_scale=11)
        sy -= 0.135

    ax.text(0.745, 0.105, "Promote a change only when gains beat multi-seed & realization variation.",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=COLORS["navy"])

    save_fig(fig, "fig14_ablation_matrix_funnel")


def fig15_fov_evaluation_regions(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 6.8))
    draw_header(ax, "Wide-field evaluation across 21\" FoV", "Regional metrics hygiene")

    # ---- Left: 21" x 21" FoV Grid Map ----
    g_ax = fig.add_axes([0.060, 0.195, 0.340, 0.625], zorder=5)
    g_ax.set_aspect("equal")
    g_ax.set_xlim(-11.4, 11.4)
    g_ax.set_ylim(-11.4, 11.4)
    g_ax.set_facecolor(COLORS["bg"])

    # Concentric reporting zones matching psfr_eval.py (on_axis, inner_field <= 7.5", outer_field > 7.5")
    g_ax.add_patch(patches.Rectangle((-10.5, -10.5), 21.0, 21.0, facecolor=COLORS["dm_tint"], edgecolor=COLORS["dm"], lw=1.2, zorder=1))
    g_ax.add_patch(patches.Circle((0, 0), 7.5, facecolor=COLORS["spot_soft"], edgecolor=COLORS["spot"], lw=1.2, alpha=0.65, zorder=2))
    g_ax.add_patch(patches.Circle((0, 0), 1.6, facecolor=COLORS["query_soft"], edgecolor=COLORS["query_dark"], lw=1.3, zorder=3))

    # 32x32 off-axis evaluation grid dots
    coords = np.linspace(-10.5, 10.5, 32)
    gx, gy = np.meshgrid(coords, coords)
    g_ax.scatter(gx.ravel(), gy.ravel(), s=4.5, color=COLORS["navy"], alpha=0.22, zorder=4)

    # Highlight the 3 showcased SPECULA fields
    shown_fields = [
        (0.0, 0.0, "On-axis\n(0\", 0\")", COLORS["query_dark"], (1.4, -3.6)),
        (5.25, 5.25, "Inner field\n(5.25\", 5.25\")", COLORS["navy"], (-12.8, -2.2)),
        (10.5, 10.5, "Outer field\n(10.5\", 10.5\")", COLORS["dm_dark"], (-15.0, -1.8)),
    ]
    for fx, fy, lbl, col, (dx, dy) in shown_fields:
        g_ax.scatter([fx], [fy], s=110, facecolor=col, edgecolor="#FFFFFF", lw=1.4, zorder=7)
        g_ax.annotate(lbl, xy=(fx, fy), xytext=(fx + dx, fy + dy),
                      fontsize=8.6, fontweight="bold", color=col,
                      arrowprops=dict(arrowstyle="->", color=col, lw=1.2),
                      bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", ec=col, alpha=0.92), zorder=8)

    g_ax.set_xlabel("Field X (arcsec)", fontsize=9.8)
    g_ax.set_ylabel("Field Y (arcsec)", fontsize=9.8)
    g_ax.set_title("1,025 fields = 2,050 J/K queries (chunk = 256)", fontsize=10.8, fontweight="bold", color=COLORS["navy"], pad=8)
    g_ax.tick_params(labelsize=8.8)

    # Zone legend under left plot
    ax.text(0.230, 0.095, "outer_field (r > 7.5\") · inner_field (0 < r ≤ 7.5\") · on_axis",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=COLORS["navy"])
    ax.text(0.230, 0.055, "Disjoint by meta.json run_id · 5,000-frame long_psf rejected in model eval",
            ha="center", va="center", fontsize=8.5, color=COLORS["muted"])

    # ---- Right: 2 x 3 Real SPECULA J & K PSF Grid ----
    ax.text(0.715, 0.840, "SPECULA 100-frame integrated PSFs across the 21\" FoV",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color=COLORS["navy"])

    field_indices = [0, 2, 4]
    col_titles = ["On-axis  (0\", 0\")", "Inner field  (5.25\", 5.25\")", "Outer field  (10.5\", 10.5\")"]
    row_labels = ["J band\n(1250 nm)", "K band\n(2200 nm)"]
    psf_rows = [insets["psf_j"], insets["psf_k"]]

    xs = [0.515, 0.672, 0.829]
    ys = [0.510, 0.215]
    pw, ph = 0.125, 0.258

    for c_idx, (f_i, ctitle) in enumerate(zip(field_indices, col_titles)):
        ax.text(xs[c_idx] + pw / 2, 0.790, ctitle, ha="center", va="center", fontsize=9.8, fontweight="bold", color=COLORS["ink"])
        for r_idx in range(2):
            stamp = psf_rows[r_idx][f_i]
            disp = psf_log_display(stamp, 4.0)
            flux = float(stamp.sum())
            add_image_inset(fig, [xs[c_idx], ys[r_idx], pw, ph], disp, cmap="inferno", vmin=-4.0, vmax=0.0,
                            border_color=COLORS["ink"], lw=1.0)
            ax.text(xs[c_idx] + pw / 2, ys[r_idx] - 0.022, f"crop flux = {flux:.3f}",
                    ha="center", va="center", fontsize=8.4, color=COLORS["muted"])

    for r_idx, rlbl in enumerate(row_labels):
        ax.text(0.472, ys[r_idx] + ph / 2, rlbl, ha="center", va="center", fontsize=10.2, fontweight="bold", color=COLORS["navy"])

    # Bottom right metrics bar (no encircled energy — 3-regime wing & super-Nyquist suite)
    draw_box(
        ax, 0.455, 0.042, 0.515, 0.120,
        text="3-regime wing & super-Nyquist PSF suite (encircled energy omitted)",
        subtext="Zones: core (≤ 2.44 λ/D) · AO control (≤ 16 λ/D) · super-Nyquist wings (> 16 λ/D)\n"
                "Phase RMS & piston · 1D radial dex · 2D zone Hellinger · inscribed wing (e₁, e₂, R²) · radial MTF",
        facecolor=COLORS["panel"], edgecolor=COLORS["navy"], fontsize=9.6, subsize=8.3, radius=0.012, zorder=4
    )

    save_fig(fig, "fig15_fov_evaluation_regions")


import matplotlib  # noqa: E402


def generate_part3(insets: dict[str, np.ndarray], meta: dict, only: set[str] | None = None) -> list[str]:
    builders = {
        "fig10_multimae_wind_tubes": fig10_multimae_wind_tubes,
        "fig11_hellinger_vs_mse_loss": fig11_hellinger_vs_mse_loss,
        "fig12_fraunhofer_consistency": fig12_fraunhofer_consistency,
        "fig13_muon_adamw_partition": fig13_muon_adamw_partition,
        "fig14_ablation_matrix_funnel": fig14_ablation_matrix_funnel,
        "fig15_fov_evaluation_regions": fig15_fov_evaluation_regions,
    }
    done = []
    for name, fn in builders.items():
        if only and name not in only:
            continue
        fn(insets, meta)
        done.append(name)
    return done
