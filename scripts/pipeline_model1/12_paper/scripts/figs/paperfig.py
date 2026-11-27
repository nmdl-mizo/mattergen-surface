#!/usr/bin/env python3
"""paperfig.py - common style and save utilities for publication-quality figures (depends only on matplotlib).

Usage:
    from paperfig import setup_style, save_fig, OKABE_ITO, COL_1, COL_2
    setup_style()
    fig, ax = plt.subplots(figsize=(COL_1, COL_1 * 0.75))
    ...
    save_fig(fig, "epa_hist", "figures")   # -> figures/epa_hist.pdf + .png
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt

# ---- column widths [inch] (1 inch = 25.4 mm) ----
COL_1 = 86.0 / 25.4    # single column 86 mm
COL_2 = 178.0 / 25.4   # double column 178 mm

# ---- Okabe-Ito colour-blind-safe palette ----
# 8 colours that remain distinguishable under colour-vision diversity (safe if used in order)
OKABE_ITO = [
    "#000000",  # black
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
]


def setup_style():
    """Set rcParams in one go to publication-quality standards.

    - fonts: equivalent to 7-9 pt body text (axis labels 9 pt, ticks 7 pt)
    - thin lines and ticks, tight margins
    - replace the palette with Okabe-Ito (the default tab10 is not colour-vision safe)
    """
    mpl.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "font.family": "sans-serif",
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "lines.linewidth": 1.0,
        "lines.markersize": 3.0,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,   # embed TrueType (avoids Type 3 = required by many submission systems)
        "ps.fonttype": 42,
        "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
    })


def save_fig(fig, name, outdir="."):
    """Save a figure as both vector (PDF) and a raster (PNG) for checking.

    The vector is for submission and the PNG for visual checks and pasting (reason: PDF depends on the viewer).
    Returns: (pdf_path, png_path)
    """
    os.makedirs(outdir, exist_ok=True)
    pdf = os.path.join(outdir, f"{name}.pdf")
    png = os.path.join(outdir, f"{name}.png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=600)
    return pdf, png
