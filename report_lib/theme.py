"""OECD / WP-STAT house style for matplotlib figures.

Fixed semantic palette so every figure reads the same way across the note:
CRS is always deep blue, IATI always teal, amber carries emphasis.
"""
from __future__ import annotations
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from . import FIG_DIR

# --- Semantic palette (fixed) ----------------------------------------------
CRS    = "#005B8F"   # deep blue  -> always CRS
IATI   = "#00A0B0"   # teal       -> always IATI
ACCENT = "#E8833A"   # amber      -> emphasis / alert (e.g. the US zero-link)
GOOD   = "#3C8C6E"   # green      -> positive / "linked"
INK    = "#222222"
GREY   = "#5A5A5A"
MUTE   = "#9E9E9E"
FAINT  = "#D9D9D9"
# Categorical ramp for >2 series (OECD-toned).
CATEGORICAL = ["#005B8F", "#00A0B0", "#E8833A", "#3C8C6E", "#8E6CAD", "#C44E52", "#9E9E9E"]


def _pick_font() -> str:
    avail = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Arial", "Helvetica Neue", "Helvetica", "Liberation Sans", "DejaVu Sans"):
        if cand in avail:
            return cand
    return "DejaVu Sans"


def apply_theme() -> None:
    f = _pick_font()
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "figure.facecolor": "white",
        "axes.facecolor": "white", "font.family": f, "font.size": 10,
        "axes.edgecolor": GREY, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": FAINT, "grid.linewidth": 0.8,
        "xtick.color": GREY, "ytick.color": GREY, "text.color": INK,
        "axes.labelcolor": INK, "axes.titlesize": 13, "axes.titleweight": "bold",
        "legend.frameon": False, "figure.constrained_layout.use": True,
    })


def titled(ax, number: int | str, title: str, subtitle: str | None = None):
    """OECD figure header: 'Figure N. Title' (bold) + grey subtitle.

    Single-panel: subtitle is the left-aligned axes title. Multi-panel (small
    multiples): subtitle is placed above the whole figure so it never overwrites
    a panel's own title.
    """
    fig = ax.figure
    multi = len(fig.axes) > 1
    if multi:
        fig.suptitle(f"Figure {number}. {title}", x=0.01, y=1.12, ha="left",
                     fontsize=13, fontweight="bold", color=INK)
        if subtitle:
            fig.text(0.01, 1.03, subtitle, ha="left", va="top", fontsize=10.5, color=GREY)
    else:
        ax.set_title("")
        fig.suptitle(f"Figure {number}. {title}", x=0.01, ha="left",
                     fontsize=13, fontweight="bold", color=INK)
        if subtitle:
            ax.set_title(subtitle, loc="left", fontsize=10.5, fontweight="normal",
                         color=GREY, pad=10)
    return ax


def footer(ax, source: str = "OECD Creditor Reporting System; IATI Registry.",
           note: str | None = None):
    txt = f"Source: {source}"
    if note:
        txt += f"\nNote: {note}"
    ax.figure.text(0.01, -0.02, txt, ha="left", va="top", fontsize=8,
                   color=GREY, style="italic")


def legend_crs_iati(ax, crs_label="CRS", iati_label="IATI", **kw):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=CRS, label=crs_label),
                       Patch(color=IATI, label=iati_label)],
              loc=kw.pop("loc", "best"), **kw)


def save_fig(fig, name: str) -> None:
    """Write <name>.svg and <name>.png (300 dpi) to outputs/figures."""
    for ext in ("svg", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
