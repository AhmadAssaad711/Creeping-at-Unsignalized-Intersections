"""Shared academic style for the publication figures: one graph per file, serif (Times) text matching the paper body,
no titles or footnotes inside the image (they go in the LaTeX caption), vector PDF plus a 300 dpi PNG.

Sizes: COL = single column (3.5 in), WIDE = double column (7.16 in)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "academic"
COL, WIDE = 3.5, 7.16
H = 2.7

# Categorical order (validated palette, fixed order; colour follows the entity in every figure)
BLUE, ORANGE, GREEN, VIOLET, PINK, AMBER = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4", "#eda100"
INK, MUTED, GRID = "#000000", "#4a4a48", "#e3e3e0"
MODE_COL = {"creep": BLUE, "rush": ORANGE, "freeze": GREEN}
BAND = "#e8f0fb"      # creep band 0.8-4.8 m/s
ZONE = "#f2f2ef"      # creep zone

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "legend.fontsize": 8.5, "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3, "legend.frameon": False,
    "legend.handlelength": 1.8, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def fig(w=COL, h=H):
    f, ax = plt.subplots(figsize=(w, h))
    ax.grid(color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    return f, ax


def top_legend(ax, handles=None, ncol=2, **kw):
    """Legend above the axes, outside the data area."""
    kw = dict(dict(loc="lower left", bbox_to_anchor=(0, 1.02, 1, 0.1), mode="expand", ncol=ncol, borderaxespad=0,
                   columnspacing=0.8, handletextpad=0.5), **kw)
    return ax.legend(handles=handles, **kw) if handles is not None else ax.legend(**kw)


def save(f, name):
    OUT.mkdir(parents=True, exist_ok=True)
    f.savefig(OUT / f"{name}.pdf")
    f.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(f)
    print("saved", name)
