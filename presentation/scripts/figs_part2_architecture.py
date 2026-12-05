"""Generate Figures 06–09 (Act 3: PSF-Reconstruction Transformer Architecture)."""

from __future__ import annotations

import matplotlib
import matplotlib.patches as patches
import numpy as np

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


def _draw_three_column_arch(insets: dict[str, np.ndarray], *, mode: str) -> None:
    """Shared pixel-aligned 3-column canvas for Interleaved (fig06) and Omega (fig08)."""
    assert mode in ("interleaved", "omega")
    fig, ax = new_canvas((14.4, 6.8))
    tag = "Interleaved encoder" if mode == "interleaved" else "Ω encoder"
    draw_header(ax, "PSF-Reconstruction Transformer", tag)

    # Column headings
    ax.text(0.030, 0.842, "Telemetry", fontsize=14.0, fontweight="bold", color=COLORS["ink"], ha="left", va="center")
    ax.text(0.285, 0.842, "Encoder attention", fontsize=14.0, fontweight="bold", color=COLORS["ink"], ha="left", va="center")
    ax.text(0.675, 0.842, "Science queries", fontsize=14.0, fontweight="bold", color=COLORS["ink"], ha="left", va="center")

    # ---- Left Column: Telemetry ----
    frame0 = insets["shwfs_frames"][0]
    disp = np.arcsinh(np.clip(frame0, 0, None))
    vmax = float(np.percentile(disp, 99.6))
    for k in (2, 1, 0):
        off = k * 0.0065
        add_image_inset(fig, [0.032 + off, 0.560 + off, 0.105, 0.215], disp, cmap="gray", vmin=0, vmax=vmax,
                        border_color=COLORS["ink"], lw=1.0 if k == 0 else 0.7, zorder=5 + (2 - k))
    ax.text(0.090, 0.525, "100 SHWFS frames", ha="center", va="center", fontsize=10.0, color=COLORS["ink"])

    # 7x7 spot zoom
    spot = frame0[22 * 7:23 * 7, 19 * 7:20 * 7]
    add_image_inset(fig, [0.172, 0.605, 0.064, 0.132], np.arcsinh(np.clip(spot, 0, None)),
                    cmap="gray", border_color=COLORS["ink"], lw=1.1, zorder=6)
    ax.text(0.204, 0.578, "7 × 7 spot", ha="center", va="center", fontsize=9.8, color=COLORS["ink"])
    draw_arrow(ax, (0.145, 0.672), (0.170, 0.672), color=COLORS["ink"], lw=1.3, mutation_scale=11)

    draw_box(ax, 0.030, 0.395, 0.212, 0.088, text="Illuminated spot embedding",
             facecolor=COLORS["spot"], edgecolor=COLORS["navy"], text_color=COLORS["ink"],
             radius=0.012, fontsize=10.5, lw=1.2, zorder=4)
    draw_arrow(ax, (0.204, 0.562), (0.204, 0.486), color=COLORS["ink"], lw=1.3, mutation_scale=11)
    ax.text(0.136, 0.352, "+ Fourier position Φ(x, y)", ha="center", va="center", fontsize=9.8, color=COLORS["ink"])
    draw_arrow(ax, (0.136, 0.332), (0.136, 0.292), color=COLORS["ink"], lw=1.3, mutation_scale=11)

    # Token strip + legend
    draw_token_strip(ax, 0.042, 0.250, n_spots=5, n_dm=3, n_reg=2, tw=0.0145, th=0.031, gap=0.004)
    # Legend swatches
    for x0, col, lbl in [(0.035, COLORS["spot"], "Spots"), (0.102, COLORS["dm"], "DM"), (0.160, COLORS["reg"], "Registers")]:
        draw_square(ax, x0, 0.195, 0.011, 0.023, facecolor=col, edgecolor=COLORS["ink"], lw=0.8)
        ax.text(x0 + 0.016, 0.206, lbl, ha="left", va="center", fontsize=9.3, color=COLORS["ink"])

    n_active = int(insets["illuminated_mask_32"].sum())
    ax.text(0.136, 0.132, f"{n_active} illuminated spots + 12 DM + 4 registers / frame",
            ha="center", va="center", fontsize=8.8, color=COLORS["muted"])

    # Connector telemetry -> encoder
    ax.plot([0.236, 0.256, 0.256], [0.265, 0.265, 0.560], color=COLORS["ink"], lw=1.4, zorder=4)
    draw_arrow(ax, (0.254, 0.560), (0.275, 0.560), color=COLORS["ink"], lw=1.4, mutation_scale=12)

    # ---- Center Column: Encoder Attention Panel ----
    draw_box(ax, 0.276, 0.115, 0.354, 0.680, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.020, lw=1.2, zorder=1)

    def _mini_grid(x0: float, y0: float, kind: str) -> None:
        tw, th, gx, gy = 0.014, 0.028, 0.004, 0.016
        cols = [COLORS["spot"], COLORS["spot"], COLORS["dm"], COLORS["reg"]]
        for r_idx, row_lbl in enumerate(["t−1", "t", "t+1"]):
            ry = y0 + (2 - r_idx) * (th + gy)
            if kind == "frame":
                ax.text(x0 - 0.007, ry + th / 2, row_lbl, ha="right", va="center", fontsize=8.8, color=COLORS["ink"])
            elif kind == "global":
                ax.text(x0 - 0.007, ry + th / 2, row_lbl, ha="right", va="center", fontsize=8.8, color=COLORS["ink"])
            for c_idx in range(4):
                rx = x0 + c_idx * (tw + gx)
                is_q = (r_idx == 1 and c_idx == 0)
                if kind == "frame":
                    filled = (r_idx == 1)
                elif kind == "global":
                    filled = True
                else:  # registers only
                    filled = (c_idx == 3)
                fc = (COLORS["omega"] if kind == "registers" else cols[c_idx]) if filled else COLORS["bg"]
                ec = COLORS["ink"] if filled else COLORS["panel_border"]
                draw_square(ax, rx, ry, tw, th, facecolor=fc, edgecolor=ec, lw=0.85,
                            double_border=(is_q and kind != "registers"))
                if kind == "registers" and r_idx == 1 and c_idx == 3:
                    draw_square(ax, rx, ry, tw, th, facecolor=COLORS["omega"], edgecolor=COLORS["ink"], lw=0.9, double_border=True)

    if mode == "interleaved":
        ax.text(0.352, 0.752, "Frame", ha="center", va="center", fontsize=12.0, fontweight="bold", color=COLORS["ink"])
        ax.text(0.478, 0.752, "Global", ha="center", va="center", fontsize=12.0, fontweight="bold", color=COLORS["ink"])
        _mini_grid(0.320, 0.580, "frame")
        draw_arrow(ax, (0.396, 0.638), (0.422, 0.638), color=COLORS["ink"], lw=1.4, mutation_scale=11)
        _mini_grid(0.446, 0.580, "global")
        ax.text(0.352, 0.548, "Same frame (2D RoPE)", ha="center", va="center", fontsize=8.6, color=COLORS["muted"])
        ax.text(0.478, 0.548, "All frames (1D time RoPE)", ha="center", va="center", fontsize=8.6, color=COLORS["muted"])
        ax.text(0.576, 0.660, "× 12", ha="center", va="center", fontsize=22.0, fontweight="bold", color=COLORS["navy"])
        ax.text(0.576, 0.602, "pairs", ha="center", va="center", fontsize=11.5, color=COLORS["navy"])
    else:
        ax.text(0.342, 0.752, "Frame", ha="center", va="center", fontsize=11.5, fontweight="bold", color=COLORS["ink"])
        ax.text(0.452, 0.752, "Global", ha="center", va="center", fontsize=11.5, fontweight="bold", color=COLORS["ink"])
        ax.text(0.562, 0.752, "Registers (Ω)", ha="center", va="center", fontsize=11.5, fontweight="bold", color=COLORS["omega_dark"])
        _mini_grid(0.312, 0.580, "frame")
        draw_arrow(ax, (0.386, 0.638), (0.406, 0.638), color=COLORS["ink"], lw=1.3, mutation_scale=10)
        _mini_grid(0.422, 0.580, "global")
        ax.text(0.506, 0.638, "or", ha="center", va="center", fontsize=10.5, color=COLORS["muted"], fontweight="bold")
        _mini_grid(0.526, 0.580, "registers")
        ax.text(0.342, 0.548, "Same frame", ha="center", va="center", fontsize=8.4, color=COLORS["muted"])
        ax.text(0.452, 0.548, "9 global stages", ha="center", va="center", fontsize=8.4, color=COLORS["muted"])
        ax.text(0.562, 0.548, "Stages 2, 6, 10", ha="center", va="center", fontsize=8.4, color=COLORS["omega_dark"], fontweight="bold")

    ax.text(0.453, 0.505, "Outlined square is the query. Filled squares are its keys.",
            ha="center", va="center", fontsize=8.7, color=COLORS["muted"])

    # Cross-frame stage bar (1..12)
    ax.text(0.295, 0.448, "Cross-frame stage (12 pairs total)", ha="left", va="center",
            fontsize=10.5, fontweight="bold", color=COLORS["ink"])
    omega_stages = {2, 6, 10} if mode == "omega" else set()
    sw, sh, sgap = 0.0235, 0.056, 0.0033
    sx0 = 0.295
    for st in range(1, 13):
        sx = sx0 + (st - 1) * (sw + sgap)
        is_om = st in omega_stages
        fc = COLORS["omega"] if is_om else COLORS["global"]
        tc = "#FFFFFF" if is_om else COLORS["ink"]
        draw_box(ax, sx, 0.362, sw, sh, text=str(st), facecolor=fc, edgecolor=COLORS["navy"],
                 text_color=tc, radius=0.006, fontsize=9.8, lw=1.0, zorder=4)

    if mode == "interleaved":
        ax.text(0.295, 0.285, "All 12 pairs", ha="left", va="center", fontsize=11.5, fontweight="bold", color=COLORS["navy"])
        ax.text(0.295, 0.228, "Every pair alternates frame-local attention with full-exposure\nglobal attention across all spots, DM tokens, and registers.",
                ha="left", va="center", fontsize=9.5, color=COLORS["ink"], linespacing=1.42)
    else:
        ax.text(0.295, 0.285, "Stages 2, 6, 10 — Register-only cross-frame exchange",
                ha="left", va="center", fontsize=11.0, fontweight="bold", color=COLORS["omega_dark"])
        ax.text(0.295, 0.220, "Only the 4 registers per frame exchange information across frames.\nSpot & DM tokens bypass these 3 blocks and read updated registers\nin the immediately following frame-local block.",
                ha="left", va="center", fontsize=9.3, color=COLORS["ink"], linespacing=1.38)

    # ---- Right Column: Science Queries ----
    # Split connector encoder -> decoders
    ax.plot([0.630, 0.652, 0.652], [0.460, 0.460, 0.640], color=COLORS["ink"], lw=1.4)
    ax.plot([0.652, 0.652], [0.460, 0.290], color=COLORS["ink"], lw=1.4)
    draw_arrow(ax, (0.650, 0.640), (0.674, 0.640), color=COLORS["ink"], lw=1.4, mutation_scale=12)
    draw_arrow(ax, (0.650, 0.290), (0.674, 0.290), color=COLORS["ink"], lw=1.4, mutation_scale=12)

    # Phase Decoder
    ax.text(0.754, 0.784, "8 × 8 pupil-tile queries (32 × 32)", ha="center", va="center", fontsize=9.8, color=COLORS["ink"])
    for q_i in range(5):
        draw_square(ax, 0.706 + q_i * 0.020, 0.730, 0.015, 0.030, facecolor=COLORS["query"], edgecolor=COLORS["ink"], lw=0.85)
    draw_arrow(ax, (0.754, 0.726), (0.754, 0.686), color=COLORS["ink"], lw=1.35, mutation_scale=11)
    draw_box(ax, 0.676, 0.595, 0.156, 0.088, text="Phase decoder", subtext="depth = 3",
             facecolor=COLORS["spot"], edgecolor=COLORS["navy"], text_color=COLORS["ink"], sub_color=COLORS["navy"],
             radius=0.012, fontsize=11.0, subsize=8.8, lw=1.2, zorder=4)
    ax.text(0.754, 0.558, "Illuminated spot keys / frame", ha="center", va="center", fontsize=9.1, color=COLORS["muted"])
    draw_arrow(ax, (0.834, 0.640), (0.864, 0.640), color=COLORS["ink"], lw=1.4, mutation_scale=12)

    # Real phase inset
    pupil = insets["pupil"]
    ph = insets["residual_phase_j_rad"][50]
    ph_m = np.ma.masked_where(pupil <= 0, ph)
    cmap_ph = matplotlib.colormaps["viridis"].copy()
    cmap_ph.set_bad("#FFFFFF")
    vlim = float(np.percentile(np.abs(ph[pupil > 0]), 99.0))
    add_image_inset(fig, [0.868, 0.542, 0.102, 0.212], ph_m, cmap=cmap_ph, vmin=-vlim, vmax=vlim, border_color=COLORS["ink"], lw=1.0)
    ax.text(0.919, 0.512, "100 phase maps", ha="center", va="center", fontsize=10.2, fontweight="bold", color=COLORS["ink"])
    ax.text(0.919, 0.482, "256 × 256 · J-band rad", ha="center", va="center", fontsize=8.8, color=COLORS["muted"])

    # PSF Decoder
    ax.text(0.754, 0.432, "Field query  (x, y, λ)", ha="center", va="center", fontsize=9.8, color=COLORS["ink"])
    draw_square(ax, 0.746, 0.380, 0.016, 0.030, facecolor=COLORS["query"], edgecolor=COLORS["ink"], lw=0.85)
    draw_arrow(ax, (0.754, 0.376), (0.754, 0.336), color=COLORS["ink"], lw=1.35, mutation_scale=11)
    draw_box(ax, 0.676, 0.246, 0.156, 0.088, text="PSF decoder", subtext="depth = 1",
             facecolor=COLORS["spot"], edgecolor=COLORS["navy"], text_color=COLORS["ink"], sub_color=COLORS["navy"],
             radius=0.012, fontsize=11.0, subsize=8.8, lw=1.2, zorder=4)
    ax.text(0.754, 0.208, "Spot + DM keys, all frames", ha="center", va="center", fontsize=9.1, color=COLORS["muted"])
    draw_arrow(ax, (0.834, 0.290), (0.864, 0.290), color=COLORS["ink"], lw=1.4, mutation_scale=12)

    # Real PSF inset
    psf_disp = psf_log_display(insets["psf_j"][0], 4.0)
    add_image_inset(fig, [0.868, 0.192, 0.102, 0.212], psf_disp, cmap="inferno", vmin=-4.0, vmax=0.0, border_color=COLORS["ink"], lw=1.0)
    ax.text(0.919, 0.162, "Integrated PSF", ha="center", va="center", fontsize=10.2, fontweight="bold", color=COLORS["ink"])
    ax.text(0.919, 0.132, "128 × 128 · J or K band", ha="center", va="center", fontsize=8.8, color=COLORS["muted"])

    ax.text(0.975, 0.042, "Physical insets generated via SPECULA (main branch) closed-loop simulation",
            ha="right", va="center", fontsize=8.4, color=COLORS["muted"])

    stem = "fig06_arch_interleaved" if mode == "interleaved" else "fig08_arch_omega"
    save_fig(fig, stem)


def fig06_arch_interleaved(insets: dict[str, np.ndarray], meta: dict) -> None:
    _draw_three_column_arch(insets, mode="interleaved")


def fig08_arch_omega(insets: dict[str, np.ndarray], meta: dict) -> None:
    _draw_three_column_arch(insets, mode="omega")


def fig07_alternating_attention_pattern(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 6.8))
    draw_header(ax, "Alternating frame & global attention", "One encoder pair")

    # Left: Step A — Frame-local block
    draw_box(ax, 0.025, 0.09, 0.435, 0.76, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.016, zorder=1)
    ax.text(0.242, 0.815, "Half-step 1: Frame-local self-attention", ha="center", va="center",
            fontsize=13.0, fontweight="bold", color=COLORS["navy"])
    ax.text(0.242, 0.765, "Each frame processes its own instantaneous wavefront + applied DM state",
            ha="center", va="center", fontsize=9.6, color=COLORS["muted"])

    def _draw_spacetime_matrix(x0: float, y0: float, highlight: str) -> None:
        rows = ["t − 2", "t − 1", "t", "t + 1", "t + 2"]
        cols_c = [COLORS["spot"]] * 5 + [COLORS["dm"]] * 2 + [COLORS["reg"]]
        tw, th, gx, gy = 0.032, 0.044, 0.006, 0.015
        # Column group labels
        ax.text(x0 + 2.5 * (tw + gx) - gx / 2, y0 + 5 * (th + gy) + 0.020, "Illuminated spots",
                ha="center", va="center", fontsize=9.2, fontweight="bold", color=COLORS["navy"])
        ax.text(x0 + 6.0 * (tw + gx) - gx / 2, y0 + 5 * (th + gy) + 0.020, "DM",
                ha="center", va="center", fontsize=9.2, fontweight="bold", color=COLORS["dm_dark"])
        ax.text(x0 + 7.5 * (tw + gx) - gx / 2, y0 + 5 * (th + gy) + 0.020, "Reg",
                ha="center", va="center", fontsize=9.2, fontweight="bold", color=COLORS["reg_dark"])

        for r, rlbl in enumerate(rows):
            ry = y0 + (4 - r) * (th + gy)
            ax.text(x0 - 0.012, ry + th / 2, rlbl, ha="right", va="center", fontsize=9.6,
                    fontweight="bold" if r == 2 else "normal", color=COLORS["ink"])
            for c, col in enumerate(cols_c):
                rx = x0 + c * (tw + gx)
                is_q = (r == 2 and c == 1)
                active = (r == 2) if highlight == "frame" else True
                fc = col if active else COLORS["bg"]
                ec = COLORS["ink"] if active else COLORS["panel_border"]
                draw_square(ax, rx, ry, tw, th, facecolor=fc, edgecolor=ec, lw=0.95, double_border=is_q)

        # Optional asynchronous context tokens on Global side
        if highlight == "global":
            cx_aux = x0 + 8 * (tw + gx) + 0.016
            ax.text(cx_aux + 0.016, y0 + 5 * (th + gy) + 0.020, "Aux", ha="center", va="center",
                    fontsize=9.2, fontweight="bold", color=COLORS["omega_dark"])
            for ry_frac in (0.18, 0.56, 0.82):
                ry_a = y0 + ry_frac * (4 * (th + gy))
                draw_square(ax, cx_aux, ry_a, tw, th * 0.85, facecolor=COLORS["omega"], edgecolor=COLORS["ink"], lw=0.95)
            ax.text(cx_aux + 0.016, y0 - 0.026, "fractional t", ha="center", va="center",
                    fontsize=8.2, color=COLORS["omega_dark"])

    _draw_spacetime_matrix(0.095, 0.365, "frame")
    draw_box(ax, 0.055, 0.130, 0.375, 0.175,
             text="Spatial coupling with 2D pupil RoPE",
             subtext="• Integrates slopes across the 32 × 32 pupil & spiders\n• Fuses the 12 applied DM tokens with instantaneous spots\n• Writes frame summaries into the 4 per-frame registers",
             facecolor=COLORS["bg"], edgecolor=COLORS["spot"], fontsize=10.3, subsize=8.9, zorder=4)

    # Center arrow
    draw_arrow(ax, (0.464, 0.50), (0.514, 0.50), color=COLORS["navy"], lw=2.4, mutation_scale=17)
    ax.text(0.489, 0.555, "then", ha="center", va="center", fontsize=10.0, fontweight="bold", color=COLORS["navy"])

    # Right: Step B — Global cross-frame block
    draw_box(ax, 0.518, 0.09, 0.457, 0.76, facecolor=COLORS["global_soft"], edgecolor=COLORS["global_dark"], radius=0.016, lw=1.3, zorder=1)
    ax.text(0.746, 0.815, "Half-step 2: Cross-frame global self-attention", ha="center", va="center",
            fontsize=13.0, fontweight="bold", color=COLORS["navy"])
    ax.text(0.746, 0.765, "Every token reads across all 100 frames (plus optional auxiliary readings)",
            ha="center", va="center", fontsize=9.6, color=COLORS["global_dark"])

    _draw_spacetime_matrix(0.585, 0.365, "global")
    draw_box(ax, 0.548, 0.130, 0.398, 0.175,
             text="Spatiotemporal mixing with 1D time RoPE",
             subtext="• Tracks wind-advected turbulence across different subapertures\n• Links DM loop delay and temporal boiling over the 0.2 s window\n• Repeated across 12 alternating pairs (24 encoder blocks total)",
             facecolor=COLORS["bg"], edgecolor=COLORS["global_dark"], fontsize=10.3, subsize=8.9, zorder=4)

    save_fig(fig, "fig07_alternating_attention_pattern")


def fig09_dual_decoders_symmetries(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 6.8))
    draw_header(ax, "Dual science decoders & symmetries", "Phase vs. PSF heads")

    # Left: Phase Decoder (Frame-locked)
    draw_box(ax, 0.025, 0.075, 0.458, 0.785, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.016, zorder=1)
    ax.text(0.254, 0.826, "On-Axis Phase Decoder  (depth = 3)", ha="center", va="center",
            fontsize=13.0, fontweight="bold", color=COLORS["navy"])
    draw_box(ax, 0.130, 0.760, 0.248, 0.044, text="Symmetry: Frame-Locked (t → t)",
             facecolor=COLORS["spot_soft"], edgecolor=COLORS["spot"], fontsize=9.6, radius=0.010, zorder=3)

    # 8x8 pupil tile sensitivity inset: pick a 4x4-tile region with bright aperture + crisp spider vane
    pupil = insets["pupil"]
    best_score, spider_tile = -1.0, pupil[5 * 8:9 * 8, 7 * 8:11 * 8]
    for r0 in range(3, 25):
        for c0 in range(3, 25):
            crop = pupil[r0 * 8:(r0 + 4) * 8, c0 * 8:(c0 + 4) * 8]
            mean_val = float(crop.mean())
            if 0.62 <= mean_val <= 0.86 and (crop == 0).any():
                # Prefer strong diagonal spider edge inside interior tiles
                edges = float(np.abs(np.diff(crop, axis=0)).sum() + np.abs(np.diff(crop, axis=1)).sum())
                if edges > best_score:
                    best_score = edges
                    spider_tile = crop
    iax_p, _ = add_image_inset(fig, [0.052, 0.515, 0.110, 0.215], spider_tile, cmap="gray", vmin=0, vmax=1, border_color=COLORS["query_dark"], lw=1.4)
    for k in range(1, 4):
        iax_p.axhline(k * 8 - 0.5, color=COLORS["query"], lw=1.0)
        iax_p.axvline(k * 8 - 0.5, color=COLORS["query"], lw=1.0)
    ax.text(0.107, 0.482, "8 × 8 pupil-amplitude\ntile queries (32 × 32)", ha="center", va="center", fontsize=8.8, color=COLORS["ink"])

    draw_box(ax, 0.195, 0.540, 0.135, 0.165, text="2D-RoPE\nCross-Attn",
             subtext="3 blocks · frame t\nspots only", facecolor=COLORS["spot"], edgecolor=COLORS["navy"],
             text_color=COLORS["ink"], sub_color=COLORS["navy"], radius=0.012, fontsize=10.0, subsize=8.4, zorder=4)
    draw_arrow(ax, (0.165, 0.622), (0.193, 0.622), color=COLORS["ink"], lw=1.5)

    ph = insets["residual_phase_j_rad"][50]
    ph_m = np.ma.masked_where(pupil <= 0, ph)
    cmap_ph = matplotlib.colormaps["viridis"].copy()
    cmap_ph.set_bad("#FFFFFF")
    vlim = float(np.percentile(np.abs(ph[pupil > 0]), 99.0))
    add_image_inset(fig, [0.358, 0.515, 0.106, 0.215], ph_m, cmap=cmap_ph, vmin=-vlim, vmax=vlim, border_color=COLORS["ink"])
    draw_arrow(ax, (0.332, 0.622), (0.356, 0.622), color=COLORS["ink"], lw=1.5)
    ax.text(0.411, 0.482, "256 × 256 phase\n(rad at 1250 nm)", ha="center", va="center", fontsize=8.8, color=COLORS["ink"])

    draw_box(ax, 0.052, 0.115, 0.405, 0.315, facecolor=COLORS["bg"], edgecolor=COLORS["panel_border"], radius=0.012, zorder=3)
    ax.text(
        0.254, 0.272,
        "Key physical design choices:\n"
        "• Projects all 64 native pupil samples per 8 × 8 tile\n"
        "  → distinguishes exact spider / obscuration placement\n"
        "• Each query decodes its 8 × 8 phase patch for frame t\n"
        "• Illuminated piston passes through to the loss\n"
        "  (zero-mean targets anchor piston; pupil = 0 masked to 0)",
        ha="center", va="center", fontsize=9.4, color=COLORS["ink"], linespacing=1.48, zorder=4
    )

    # Right: PSF Decoder (Frame-order permutation invariant)
    draw_box(ax, 0.517, 0.075, 0.458, 0.785, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.016, zorder=1)
    ax.text(0.746, 0.826, "Wide-Field PSF Decoder  (depth = 1)", ha="center", va="center",
            fontsize=13.0, fontweight="bold", color=COLORS["navy"])
    draw_box(ax, 0.592, 0.760, 0.308, 0.044, text="Symmetry: Exact Frame-Order Invariant",
             facecolor=COLORS["query_soft"], edgecolor=COLORS["query_dark"], text_color=COLORS["query_dark"],
             fontsize=9.6, radius=0.010, zorder=3)

    # Query -> Cross-Attn -> Shape x Flux
    draw_box(ax, 0.538, 0.620, 0.112, 0.102, text="Query\n(x, y, λ)",
             facecolor=COLORS["query"], edgecolor=COLORS["query_dark"], text_color=COLORS["ink"],
             radius=0.012, fontsize=9.8, zorder=4)
    draw_box(ax, 0.538, 0.495, 0.112, 0.095, text="K-only pos &\nmodality IDs", subtext="V unshifted",
             facecolor=COLORS["dm_tint"], edgecolor=COLORS["dm"], text_color=COLORS["dm_dark"],
             radius=0.010, fontsize=8.8, subsize=8.2, zorder=4)

    draw_box(ax, 0.678, 0.538, 0.142, 0.168, text="Time-Free\nCross-Attn",
             subtext="1 block · all T frames\n(spots + DM + aux)", facecolor=COLORS["spot"], edgecolor=COLORS["navy"],
             text_color=COLORS["ink"], sub_color=COLORS["navy"], radius=0.012, fontsize=9.8, subsize=8.2, zorder=4)
    draw_arrow(ax, (0.652, 0.665), (0.676, 0.642), color=COLORS["ink"], lw=1.5)
    draw_arrow(ax, (0.652, 0.545), (0.676, 0.592), color=COLORS["dm_dark"], lw=1.4, ls="--")

    psf_k = psf_log_display(insets["psf_k"][2], 4.0)
    add_image_inset(fig, [0.848, 0.515, 0.106, 0.215], psf_k, cmap="inferno", vmin=-4.0, vmax=0.0, border_color=COLORS["ink"])
    draw_arrow(ax, (0.822, 0.622), (0.846, 0.622), color=COLORS["ink"], lw=1.5)
    ax.text(0.901, 0.482, "128 × 128 PSF\n= shape × crop flux", ha="center", va="center", fontsize=8.8, color=COLORS["ink"])

    draw_box(ax, 0.544, 0.115, 0.405, 0.315, facecolor=COLORS["bg"], edgecolor=COLORS["panel_border"], radius=0.012, zorder=3)
    ax.text(
        0.746, 0.272,
        "Key physical design choices:\n"
        "• Time-integrated focal intensity cannot depend on the\n"
        "  order of frames → omitting frame IDs makes shuffling\n"
        "  frames (π(1…T)) mathematically invariant!\n"
        "• Routing lives in keys K (pupil pos + spot/DM/aux ID);\n"
        "  values V remain pure encoded telemetry features\n"
        "• Factored output: spatial softmax (shape) × sigmoid (flux)",
        ha="center", va="center", fontsize=9.3, color=COLORS["ink"], linespacing=1.42, zorder=4
    )

    save_fig(fig, "fig09_dual_decoders_symmetries")


def fig16_detailed_block_diagram(insets: dict[str, np.ndarray], meta: dict) -> None:
    fig, ax = new_canvas((14.4, 6.8))
    draw_header(
        ax,
        "PSF-Reconstruction Transformer — Detailed Block Diagram",
        "All Sub-Blocks, RMSNorms & Tensor Shapes",
    )

    # 3 Stage containers
    # Stage 1: Tokenizer [0.020 .. 0.272]
    draw_box(ax, 0.020, 0.065, 0.252, 0.800, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.014, zorder=1)
    ax.text(0.146, 0.838, "1 · Telemetry Tokenizer", ha="center", va="center", fontsize=11.8, fontweight="bold", color=COLORS["navy"])

    # Stage 2: Encoder [0.292 .. 0.638]
    draw_box(ax, 0.292, 0.065, 0.346, 0.800, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.014, zorder=1)
    ax.text(0.465, 0.838, "2 · Alternating Exposure Encoder (×12 Pairs)", ha="center", va="center", fontsize=11.8, fontweight="bold", color=COLORS["navy"])

    # Stage 3: Dual Decoders [0.658 .. 0.980]
    draw_box(ax, 0.658, 0.065, 0.322, 0.800, facecolor=COLORS["panel"], edgecolor=COLORS["panel_border"], radius=0.014, zorder=1)
    ax.text(0.819, 0.838, "3 · Dual Science Query Decoders", ha="center", va="center", fontsize=11.8, fontweight="bold", color=COLORS["navy"])

    # ---------------- STAGE 1: TOKENIZER ----------------
    shwfs_disp = np.arcsinh(np.maximum(insets["shwfs_frames"][0], 0.0))
    add_image_inset(fig, [0.032, 0.708, 0.052, 0.104], shwfs_disp, cmap="gray", border_color=COLORS["ink"], lw=0.9)
    ax.text(0.058, 0.690, "[100,224²]", ha="center", va="center", fontsize=7.8, color=COLORS["muted"])

    # B1: Gather & asinh + Linear
    draw_box(
        ax, 0.096, 0.705, 0.164, 0.108,
        text="B1 · Gather 788 + asinh",
        subtext="Linear(49 → 144) · dark=0 FLOPs",
        facecolor=COLORS["spot_soft"], edgecolor=COLORS["spot"], text_color=COLORS["navy"],
        fontsize=8.7, subsize=7.5, radius=0.010, zorder=4,
    )
    draw_arrow(ax, (0.085, 0.760), (0.095, 0.760), color=COLORS["ink"], lw=1.2, mutation_scale=10)

    # B2: + 2D Fourier Pos
    draw_box(
        ax, 0.096, 0.560, 0.164, 0.098,
        text="B2 · + 2D Fourier Φ(x, y)",
        subtext="f ∈ {0.5..8} · 18→144 (g₀ = 1)",
        facecolor=COLORS["spot"], edgecolor=COLORS["navy"], text_color=COLORS["ink"], sub_color=COLORS["navy"],
        fontsize=8.7, subsize=7.5, radius=0.010, zorder=4,
    )
    draw_arrow(ax, (0.178, 0.704), (0.178, 0.660), color=COLORS["ink"], lw=1.3, mutation_scale=10)

    # B3a: DM modes + slot IDs (leave right margin channel x=0.236..0.260 free for spot bus)
    draw_box(
        ax, 0.032, 0.420, 0.198, 0.098,
        text="Applied DM [100, 702]",
        subtext="Linear → 12×144 + IDs · RoPE (0,0)",
        facecolor=COLORS["dm_soft"], edgecolor=COLORS["dm"], text_color=COLORS["dm_dark"],
        fontsize=8.6, subsize=7.4, radius=0.010, zorder=4,
    )

    # B3b: 4 Registers + Optional Aux
    draw_box(
        ax, 0.032, 0.292, 0.198, 0.092,
        text="4 Registers (+ Opt. Aux)",
        subtext="Scratchpads [100,4,144] · frac. t",
        facecolor=COLORS["reg_soft"], edgecolor=COLORS["reg"], text_color=COLORS["ink"],
        fontsize=8.6, subsize=7.4, radius=0.010, zorder=4,
    )

    # B3 Pack X (custom text positions above token strip)
    draw_box(
        ax, 0.032, 0.095, 0.228, 0.145,
        facecolor=COLORS["bg"], edgecolor=COLORS["navy"],
        lw=1.6, radius=0.010, zorder=4,
    )
    ax.text(0.146, 0.210, "B3 · Pack Token Tensor X", ha="center", va="center", fontsize=9.2, fontweight="bold", color=COLORS["navy"], zorder=5)
    ax.text(0.146, 0.172, "[100, 804, 144]  (788 spot ⊕ 12 DM ⊕ 4 reg)", ha="center", va="center", fontsize=7.5, color=COLORS["muted"], zorder=5)
    draw_token_strip(ax, 0.056, 0.112, n_spots=5, n_dm=3, n_reg=2, tw=0.014, th=0.032, gap=0.004, zorder=5)

    # Clean non-overlapping bus routing into Pack Token Tensor X
    ax.plot([0.246, 0.246], [0.560, 0.246], color=COLORS["spot"], lw=1.5, zorder=3)
    draw_arrow(ax, (0.246, 0.252), (0.246, 0.241), color=COLORS["spot"], lw=1.5, mutation_scale=10)
    ax.plot([0.230, 0.238, 0.238], [0.469, 0.469, 0.246], color=COLORS["dm_dark"], lw=1.3, zorder=3)
    draw_arrow(ax, (0.238, 0.252), (0.238, 0.241), color=COLORS["dm_dark"], lw=1.3, mutation_scale=9)
    draw_arrow(ax, (0.131, 0.291), (0.131, 0.242), color=COLORS["reg_dark"], lw=1.3, mutation_scale=10)

    # ---------------- STAGE 2: ENCODER ----------------
    # Pair loop sub-box
    draw_box(ax, 0.304, 0.215, 0.322, 0.598, facecolor=COLORS["bg"], edgecolor=COLORS["navy"], lw=1.3, ls="--", radius=0.012, zorder=2)
    ax.text(0.465, 0.792, "Repeated p = 1 … 12  (24 ViT5Blocks, no mid-stack norm)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=COLORS["navy"])

    # Half-step a: Frame-Local Block
    draw_box(ax, 0.314, 0.525, 0.302, 0.246, facecolor=COLORS["spot_soft"], edgecolor=COLORS["spot"], radius=0.010, zorder=3)
    ax.text(0.465, 0.748, "Half-Step a · Frame-Local Block (N = 804 / frame)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=COLORS["navy"])

    draw_box(
        ax, 0.324, 0.632, 0.282, 0.094,
        text="B4 · Pre-RMSNorm → Q,K,V → QK-RMSNorm(24)",
        subtext="2D Pupil RoPE → 6-Head SDPA → LayerScale(1e-4) + res",
        facecolor=COLORS["bg"], edgecolor=COLORS["spot"], text_color=COLORS["ink"],
        fontsize=8.0, subsize=7.3, radius=0.008, zorder=4,
    )
    draw_box(
        ax, 0.324, 0.538, 0.282, 0.078,
        text="B5 · Pre-RMSNorm → 4× GELU MLP (144→576→144)",
        subtext="LayerScale(1e-4) + residual",
        facecolor=COLORS["bg"], edgecolor=COLORS["panel_border"], text_color=COLORS["ink"],
        fontsize=8.0, subsize=7.3, radius=0.008, zorder=4,
    )
    draw_arrow(ax, (0.465, 0.631), (0.465, 0.618), color=COLORS["ink"], lw=1.1, mutation_scale=9)

    # Half-step b: Cross-Frame Global / Omega Block
    draw_box(ax, 0.314, 0.232, 0.302, 0.268, facecolor=COLORS["global_soft"], edgecolor=COLORS["global_dark"], radius=0.010, zorder=3)
    ax.text(0.465, 0.478, "Half-Step b · Cross-Frame Block (Global or Ω)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=COLORS["global_dark"])

    draw_box(
        ax, 0.324, 0.398, 0.282, 0.062,
        text="B6 · Global (80,400) | Ω (2,6,10): 400 regs",
        subtext="In Ω stages, spots + DM + aux bypass cleanly",
        facecolor=COLORS["omega_soft"], edgecolor=COLORS["omega_dark"], text_color=COLORS["omega_dark"],
        fontsize=7.9, subsize=7.1, radius=0.008, zorder=4,
    )
    draw_box(
        ax, 0.324, 0.245, 0.282, 0.138,
        text="B7 · Pre-RMSNorm → QK-Norm → 1D Time RoPE",
        subtext="6-Head SDPA → LayerScale (+ res) → Pre-RMSNorm → 4× MLP",
        facecolor=COLORS["bg"], edgecolor=COLORS["global_dark"], text_color=COLORS["ink"],
        fontsize=8.0, subsize=7.2, radius=0.008, zorder=4,
    )
    draw_arrow(ax, (0.465, 0.524), (0.465, 0.502), color=COLORS["ink"], lw=1.4, mutation_scale=11)
    draw_arrow(ax, (0.465, 0.397), (0.465, 0.385), color=COLORS["ink"], lw=1.1, mutation_scale=9)

    # B8: Exit RMSNorm -> Shared Memory M
    draw_box(
        ax, 0.304, 0.095, 0.322, 0.096,
        text="B8 · Drop Regs + Symmetric Exit RMSNorm(144)",
        subtext="Shared Memory M: spots [100,788,144] · DM [100,12,144] · aux",
        facecolor=COLORS["bg"], edgecolor=COLORS["navy"], text_color=COLORS["navy"],
        lw=1.6, fontsize=8.5, subsize=7.4, radius=0.010, zorder=4,
    )
    draw_arrow(ax, (0.261, 0.162), (0.313, 0.650), color=COLORS["navy"], lw=1.6, mutation_scale=12, rad=-0.12)
    draw_arrow(ax, (0.465, 0.214), (0.465, 0.193), color=COLORS["navy"], lw=1.5, mutation_scale=11)

    # ---------------- STAGE 3: DUAL DECODERS ----------------
    # Top Branch: Phase Decoder [0.478 .. 0.812]
    draw_box(ax, 0.670, 0.478, 0.298, 0.334, facecolor=COLORS["spot_soft"], edgecolor=COLORS["spot"], radius=0.012, zorder=2)
    ax.text(0.819, 0.790, "3a · On-Axis Phase Decoder (×3, Frame-Locked)", ha="center", va="center", fontsize=8.9, fontweight="bold", color=COLORS["navy"])

    draw_box(
        ax, 0.680, 0.692, 0.196, 0.078,
        text="B9 · 1,024 Pupil-Tile Queries (8×8)",
        subtext="Linear(64→144) + Φ(x, y) (g₀=1)",
        facecolor=COLORS["query_soft"], edgecolor=COLORS["query_dark"], text_color=COLORS["ink"],
        fontsize=7.8, subsize=7.1, radius=0.008, zorder=4,
    )
    draw_box(
        ax, 0.680, 0.580, 0.196, 0.096,
        text="B10 · ×3 2D-RoPE Cross + MLP",
        subtext="Pre-RMSNorm(Q, $M_t$) · QK-RMSNorm(24)",
        facecolor=COLORS["bg"], edgecolor=COLORS["spot"], text_color=COLORS["ink"],
        fontsize=7.9, subsize=7.1, radius=0.008, zorder=4,
    )
    draw_box(
        ax, 0.680, 0.492, 0.196, 0.072,
        text="B10 · Final RMSNorm → Linear(64)",
        subtext="Unfold 256×256 · mask pupil=0",
        facecolor=COLORS["bg"], edgecolor=COLORS["navy"], text_color=COLORS["navy"],
        fontsize=7.8, subsize=7.1, radius=0.008, zorder=4,
    )
    draw_arrow(ax, (0.778, 0.691), (0.778, 0.678), color=COLORS["ink"], lw=1.1, mutation_scale=9)
    draw_arrow(ax, (0.778, 0.579), (0.778, 0.566), color=COLORS["ink"], lw=1.1, mutation_scale=9)

    pupil = insets["pupil"]
    ph = insets["residual_phase_j_rad"][50]
    ph_m = np.ma.masked_where(pupil <= 0, ph)
    cmap_ph = matplotlib.colormaps["viridis"].copy()
    cmap_ph.set_bad("#FFFFFF")
    vlim = float(np.percentile(np.abs(ph[pupil > 0]), 99.0))
    add_image_inset(fig, [0.892, 0.558, 0.068, 0.140], ph_m, cmap=cmap_ph, vmin=-vlim, vmax=vlim, border_color=COLORS["ink"], lw=0.9)
    ax.text(0.926, 0.520, "φ̂ [100,256²]\nJ-band rad", ha="center", va="center", fontsize=7.5, fontweight="bold", color=COLORS["navy"])
    draw_arrow(ax, (0.877, 0.532), (0.891, 0.618), color=COLORS["navy"], lw=1.2, mutation_scale=9, rad=-0.12)

    # Bottom Branch: PSF Decoder [0.090 .. 0.452]
    draw_box(ax, 0.670, 0.090, 0.298, 0.362, facecolor=COLORS["query_soft"], edgecolor=COLORS["query_dark"], radius=0.012, zorder=2)
    ax.text(0.819, 0.430, "3b · Wide-Field PSF Decoder (×1, Order-Invariant)", ha="center", va="center", fontsize=8.9, fontweight="bold", color=COLORS["query_dark"])

    draw_box(
        ax, 0.680, 0.332, 0.196, 0.076,
        text="B11 · Field Query MLP (x, y, ln λ)",
        subtext="Linear(3→144) → GELU → Linear(144)",
        facecolor=COLORS["query"], edgecolor=COLORS["query_dark"], text_color=COLORS["ink"],
        fontsize=7.8, subsize=7.1, radius=0.008, zorder=4,
    )
    draw_box(
        ax, 0.680, 0.205, 0.196, 0.112,
        text="B12 · Time-Free K-Shifted Cross",
        subtext="V=RMSNorm(M) · K=V+Φ+IDs · QK-Norm · MLP",
        facecolor=COLORS["bg"], edgecolor=COLORS["query_dark"], text_color=COLORS["ink"],
        fontsize=7.8, subsize=7.0, radius=0.008, zorder=4,
    )
    draw_box(
        ax, 0.680, 0.104, 0.196, 0.086,
        text="B13 · Final RMSNorm → Shape × Flux",
        subtext="log1p Softmax(128²) × Sigmoid(1)",
        facecolor=COLORS["bg"], edgecolor=COLORS["navy"], text_color=COLORS["navy"],
        fontsize=7.7, subsize=7.1, radius=0.008, zorder=4,
    )
    draw_arrow(ax, (0.778, 0.331), (0.778, 0.319), color=COLORS["ink"], lw=1.1, mutation_scale=9)
    draw_arrow(ax, (0.778, 0.204), (0.778, 0.192), color=COLORS["ink"], lw=1.1, mutation_scale=9)

    psf_disp = psf_log_display(insets["psf_j"][2], 4.0)
    add_image_inset(fig, [0.892, 0.175, 0.068, 0.140], psf_disp, cmap="inferno", vmin=-4.0, vmax=0.0, border_color=COLORS["ink"], lw=0.9)
    ax.text(0.926, 0.135, "Î [Q, 128²]\nJ / K PSF", ha="center", va="center", fontsize=7.5, fontweight="bold", color=COLORS["ink"])
    draw_arrow(ax, (0.877, 0.150), (0.891, 0.235), color=COLORS["navy"], lw=1.2, mutation_scale=9, rad=-0.12)

    # Fork arrows from Shared Memory M (0.626, 0.143) into both decoders
    draw_arrow(ax, (0.627, 0.155), (0.679, 0.625), color=COLORS["spot"], lw=1.6, mutation_scale=11, rad=-0.16)
    draw_arrow(ax, (0.627, 0.135), (0.679, 0.258), color=COLORS["dm_dark"], lw=1.6, mutation_scale=11, rad=0.10)

    save_fig(fig, "fig16_detailed_block_diagram")


def generate_part2(insets: dict[str, np.ndarray], meta: dict, only: set[str] | None = None) -> list[str]:
    builders = {
        "fig06_arch_interleaved": fig06_arch_interleaved,
        "fig07_alternating_attention_pattern": fig07_alternating_attention_pattern,
        "fig08_arch_omega": fig08_arch_omega,
        "fig09_dual_decoders_symmetries": fig09_dual_decoders_symmetries,
        "fig16_detailed_block_diagram": fig16_detailed_block_diagram,
    }
    done = []
    for name, fn in builders.items():
        if only and name not in only:
            continue
        fn(insets, meta)
        done.append(name)
    return done
