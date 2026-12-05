"""Shared visual design system and Matplotlib primitives for PSF-Reconstruction Transformer figures."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"

COLORS = {
    "bg": "#FFFFFF",
    "panel": "#EFF1F2",
    "panel_border": "#C1C9CE",
    "divider": "#B5C4CB",
    "ink": "#19272E",
    "navy": "#193D51",
    "muted": "#697276",
    "spot": "#48B0DA",
    "spot_soft": "#CDEAF5",
    "spot_mid": "#B7DBEE",
    "dm": "#CF7970",
    "dm_soft": "#F0CFC9",
    "dm_tint": "#FCF7F5",
    "dm_dark": "#8F4841",
    "reg": "#777D82",
    "reg_soft": "#DEE2E5",
    "reg_dark": "#4A5156",
    "global": "#A8D5CC",
    "global_soft": "#E3F2EF",
    "global_dark": "#2F5D55",
    "omega": "#9E8AC7",
    "omega_soft": "#EAE4F5",
    "omega_dark": "#5B4685",
    "query": "#F4D84F",
    "query_soft": "#FDF5CD",
    "query_dark": "#8A6D1B",
    "masked": "#EDF1F3",
    "masked_query": "#F9E7D7",
    "masked_query_edge": "#B86B35",
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica Neue", "Arial"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": COLORS["bg"],
            "axes.facecolor": COLORS["bg"],
            "axes.edgecolor": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "savefig.facecolor": COLORS["bg"],
            "savefig.edgecolor": COLORS["bg"],
        }
    )


def load_insets() -> tuple[dict[str, np.ndarray], dict]:
    npz_path = DATA_DIR / "specula_insets.npz"
    meta_path = DATA_DIR / "specula_insets_meta.json"
    with np.load(npz_path) as data:
        arrays = {k: data[k] for k in data.files}
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return arrays, meta


def new_canvas(figsize: tuple[float, float] = (14.4, 6.8)):
    configure_matplotlib()
    fig = plt.figure(figsize=figsize, facecolor=COLORS["bg"])
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    return fig, ax


def draw_header(ax, title: str, right_tag: str = "", y_title: float = 0.942, y_rule: float = 0.892) -> None:
    title_fs = 19.5 if len(title) <= 44 else 16.0
    ax.text(
        0.025,
        y_title,
        title,
        fontsize=title_fs,
        fontweight="bold",
        color=COLORS["ink"],
        va="center",
        ha="left",
        zorder=10,
    )
    if right_tag:
        ax.text(
            0.975,
            y_title,
            right_tag,
            fontsize=13.5,
            fontweight="bold",
            color=COLORS["navy"],
            va="center",
            ha="right",
            zorder=10,
        )
    ax.plot([0.025, 0.975], [y_rule, y_rule], color=COLORS["navy"], lw=1.6, zorder=10)


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    subtext: str = "",
    *,
    facecolor: str = COLORS["panel"],
    edgecolor: str = COLORS["panel_border"],
    text_color: str = COLORS["ink"],
    sub_color: str | None = None,
    radius: float = 0.014,
    lw: float = 1.25,
    ls: str = "-",
    fontsize: float = 11.5,
    subsize: float = 9.5,
    fontweight: str = "bold",
    zorder: int = 3,
):
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if text and subtext:
        y_t = y + h * (0.68 if "\n" in text else 0.63)
        y_s = y + h * (0.23 if "\n" in text else 0.29)
        ax.text(
            cx,
            y_t,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=fontweight,
            color=text_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y_s,
            subtext,
            ha="center",
            va="center",
            fontsize=subsize,
            color=sub_color or COLORS["muted"],
            zorder=zorder + 1,
        )
    elif text:
        ax.text(
            cx,
            y + h / 2.0,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=fontweight,
            color=text_color,
            zorder=zorder + 1,
        )
    return patch


def draw_arrow(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = COLORS["ink"],
    lw: float = 1.5,
    ls: str = "-",
    rad: float = 0.0,
    style: str = "-|>",
    mutation_scale: float = 13.0,
    zorder: int = 5,
):
    arr = patches.FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=mutation_scale,
        shrinkA=2,
        shrinkB=2,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_square(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str,
    edgecolor: str = COLORS["ink"],
    lw: float = 0.9,
    zorder: int = 4,
    double_border: bool = False,
):
    rect = patches.Rectangle((x, y), w, h, facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=zorder)
    ax.add_patch(rect)
    if double_border:
        pad_x = w * 0.14
        pad_y = h * 0.14
        outer = patches.Rectangle(
            (x - pad_x, y - pad_y),
            w + 2 * pad_x,
            h + 2 * pad_y,
            facecolor="none",
            edgecolor=COLORS["ink"],
            linewidth=1.6,
            zorder=zorder + 1,
        )
        ax.add_patch(outer)
    return rect


def draw_token_strip(
    ax,
    x: float,
    y: float,
    n_spots: int = 6,
    n_dm: int = 3,
    n_reg: int = 2,
    *,
    tw: float = 0.0155,
    th: float = 0.032,
    gap: float = 0.004,
    zorder: int = 4,
) -> float:
    cur = x
    for _ in range(n_spots):
        draw_square(ax, cur, y, tw, th, facecolor=COLORS["spot"], edgecolor=COLORS["ink"], lw=0.85, zorder=zorder)
        cur += tw + gap
    for _ in range(n_dm):
        draw_square(ax, cur, y, tw, th, facecolor=COLORS["dm"], edgecolor=COLORS["ink"], lw=0.85, zorder=zorder)
        cur += tw + gap
    for _ in range(n_reg):
        draw_square(ax, cur, y, tw, th, facecolor=COLORS["reg"], edgecolor=COLORS["ink"], lw=0.85, zorder=zorder)
        cur += tw + gap
    return cur - gap


def psf_log_display(psf: np.ndarray, floor_decades: float = 4.0) -> np.ndarray:
    peak = max(float(np.max(psf)), 1e-12)
    rel = np.clip(psf / peak, 10.0 ** (-floor_decades), 1.0)
    return np.log10(rel)


def add_image_inset(
    fig,
    rect: list[float],
    img: np.ndarray,
    *,
    cmap: str = "gray",
    vmin: float | None = None,
    vmax: float | None = None,
    border_color: str = COLORS["ink"],
    lw: float = 1.0,
    interpolation: str = "nearest",
    zorder: int = 6,
):
    iax = fig.add_axes(rect, zorder=zorder)
    im = iax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower", interpolation=interpolation)
    iax.set_xticks([])
    iax.set_yticks([])
    for spine in iax.spines.values():
        spine.set_edgecolor(border_color)
        spine.set_linewidth(lw)
    return iax, im


def save_fig(fig, stem: str) -> tuple[Path, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, facecolor=COLORS["bg"])
    fig.savefig(pdf_path, facecolor=COLORS["bg"])
    plt.close(fig)
    return png_path, pdf_path
