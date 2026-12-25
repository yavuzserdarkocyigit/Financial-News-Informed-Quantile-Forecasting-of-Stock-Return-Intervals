"""Shared figure style: serif type, blue for the news-aware model, orange for the no-news model."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, BLUE_L, ORANGE, GREY = "#2f74d0", "#c9dcf4", "#ec6a3a", "#9a9a9a"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False, "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
    "figure.dpi": 220})


def minus(s):
    return s.replace("-", "\u2212")


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))
    plt.close(fig)
    print(f"-> {os.path.join(out_dir, name)}.pdf")
