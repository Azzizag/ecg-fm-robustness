"""Shared figure style for the paper.

Colour rules:
  * one fixed colour per MODEL, never per rank; it does not change between figures
  * the from-scratch baseline is the reference and is drawn in neutral grey
  * every model also gets its own marker (secondary encoding for colour-blind
    readers and greyscale print), and a legend is always present
  * magnitudes use one blue ramp; signed differences use blue <-> red with a
    neutral grey midpoint
Sizes follow a two-column conference layout (CinC / IEEE): 3.4 in single
column, 7.0 in full width. Fonts are embedded as TrueType (pdf.fonttype 42).
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

COL1, COL2 = 3.4, 7.0

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # categorical slots 1-4, fixed order
REF = INK2                                                     # baseline / reference series

MODEL_STYLE = {
    "ecgfounder": {"label": "ECGFounder", "color": SLOTS[0], "marker": "o"},
    "jepa":       {"label": "ECG-JEPA",   "color": SLOTS[1], "marker": "s"},
    "hubert":     {"label": "HuBERT-ECG", "color": SLOTS[2], "marker": "^"},
    "ecgfm":      {"label": "ECG-FM",     "color": SLOTS[3], "marker": "D"},
    "baseline":   {"label": "ResNet1D (from scratch)", "color": REF, "marker": "x"},
    "toy":        {"label": "Toy features (smoke test only)", "color": SLOTS[3], "marker": "D"},
}
MODEL_ORDER = ["ecgfounder", "jepa", "hubert", "ecgfm", "toy", "baseline"]

FAMILY_LABEL = {"bw": "Baseline wander", "ma": "Muscle artifact", "em": "Electrode motion",
                "white": "White noise", "powerline": "Powerline 50 Hz", "lowres": "Low bandwidth",
                "gain": "Gain error"}
SNR_LEVELS = [24, 18, 12, 6, 0]

BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#184f95", "#86b6ef", "#f0efec", "#f19b9a", "#e34948"])


def style(model: str) -> dict:
    return MODEL_STYLE.get(model, {"label": model, "color": SLOTS[3], "marker": "D"})


def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "lines.linewidth": 1.3, "lines.markersize": 4.5,
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def watermark(fig, text):
    if text:
        fig.text(0.5, 0.5, text, ha="center", va="center", fontsize=22, color="#d0cfc8",
                 alpha=0.55, rotation=20, zorder=100, weight="bold")


def save(fig, out_dir, name, wm=None):
    from pathlib import Path
    watermark(fig, wm)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    return out_dir / f"{name}.pdf"


def edge(st, color="white"):
    """White outline for filled markers; unfilled markers (x, +) take no edge colour."""
    return None if st.get("marker") in ("x", "+", "1", "2", "3", "4", "|", "_") else color
