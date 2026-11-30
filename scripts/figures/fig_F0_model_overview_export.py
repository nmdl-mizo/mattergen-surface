#!/usr/bin/env python3
"""Fig. 1 (double column, 178 mm): model overview, exported from PowerPoint as PDF and pasted into a figure.

Input : $FIG_EXTRA_INPUTS/pptx/F1_model_overview_export_v2.pdf (1 page, 504.6 x 339.12 pt; override with argv[1]).
        This PowerPoint export is not published; without it the script stops (see Run).
Output: $FIG_OUT_DIR/F0_model_overview.png (default ./fig_out; the published PNG is figures/png/F0_model_overview.png) (paperfig.save_fig, 600 dpi, 178 mm x 119.62 mm, no margin, no axes)
The PDF is rasterised with `pdftoppm -r 600 -png -singlefile` and shown unscaled-in-aspect in a full-figure axes.
Raises if the PDF aspect ratio deviates from 178/119.62 by more than 0.5 %.

Run: FIG_EXTRA_INPUTS=<directory that contains pptx/F1_model_overview_export_v2.pdf> python scripts/figures/fig_F0_model_overview_export.py [input.pdf]
(output directory: environment variable FIG_OUT_DIR, default ./fig_out). Without the PDF the script prints
"This input is not published. The figure is in figures/png/." and exits with a non-zero status.
"""
import hashlib
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # paperfig.py copy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from paperfig import save_fig, setup_style

EXTRA_PDF = "pptx/F1_model_overview_export_v2.pdf"  # 2026-11-28: Box 4: Novelty -> Matching (external audit U01)
OUTDIR = os.environ.get("FIG_OUT_DIR", "fig_out")
FIG_W_MM, FIG_H_MM = 178.0, 119.62
ASPECT_TOL = 0.005   # relative deviation allowed (0.5 %)


def extra_input(rel):
    """Input that is not published (the original PowerPoint / VESTA files; decision of the authors). It is looked up below the directory given by the
    environment variable FIG_EXTRA_INPUTS (unset by default), with the same relative path as in the authors' figures/ directory."""
    base = os.environ.get("FIG_EXTRA_INPUTS")
    p = os.path.join(base, rel) if base else None
    if p is None or not os.path.isfile(p):
        print("This input is not published. The figure is in figures/png/.", file=sys.stderr)
        print("(expected: FIG_EXTRA_INPUTS/%s)" % rel, file=sys.stderr)
        sys.exit(1)
    return p


def pdf_page_size_pt(pdf):
    out = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True, check=True).stdout
    pages = int(re.search(r"^Pages:\s+(\d+)", out, re.M).group(1))
    m = re.search(r"^Page size:\s+([\d.]+) x ([\d.]+) pts", out, re.M)
    if pages != 1:
        raise ValueError(f"expected a 1-page PDF, got {pages} pages: {pdf}")
    return float(m.group(1)), float(m.group(2))


def main():
    pdf = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else extra_input(EXTRA_PDF)
    sha = hashlib.sha256(open(pdf, "rb").read()).hexdigest()
    print(f"input pdf: {pdf}\nsha256: {sha}")

    w_pt, h_pt = pdf_page_size_pt(pdf)
    target = FIG_W_MM / FIG_H_MM
    rel = abs(w_pt / h_pt - target) / target
    print(f"pdf page {w_pt} x {h_pt} pt ({w_pt / h_pt:.5f}); target {FIG_W_MM} x {FIG_H_MM} mm ({target:.5f}); relative aspect diff {rel * 100:.4f} %")
    if rel > ASPECT_TOL:
        raise ValueError(f"PDF aspect ratio {w_pt / h_pt:.5f} differs from target {target:.5f} by {rel * 100:.3f}% (> {ASPECT_TOL * 100}%)")

    with tempfile.TemporaryDirectory() as td:
        stem = os.path.join(td, "page")
        subprocess.run(["pdftoppm", "-r", "600", "-png", "-singlefile", pdf, stem], check=True)
        img = np.asarray(Image.open(stem + ".png").convert("RGB"))
    print(f"rasterised: {img.shape[1]} x {img.shape[0]} px")
    rel_png = abs(img.shape[1] / img.shape[0] - target) / target
    if rel_png > ASPECT_TOL:
        raise ValueError(f"rasterised aspect deviates from target by {rel_png * 100:.3f}%")

    setup_style()
    fig = plt.figure(figsize=(FIG_W_MM / 25.4, FIG_H_MM / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, interpolation="lanczos", aspect="auto")
    ax.axis("off")
    _, png = save_fig(fig, "F0_model_overview", OUTDIR)
    print("saved:", png)


if __name__ == "__main__":
    main()
