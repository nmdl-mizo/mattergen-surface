#!/usr/bin/env python3
"""Fig. 2 (double column, 178 mm): facet selection, exported from PowerPoint and pasted into a figure.

Input : $FIG_EXTRA_INPUTS/pptx/F2_facet_selection_export.jpg (not published; PowerPoint's direct image export, 4400 x 2475 px, 2026-11-26 13:42; override with argv[1]).
        A 1-page PDF (960 x 540 pt) is also accepted and rasterised as below, but the PDF export of 2026-11-26 carried a
        1-px gray edge on the left of the embedded plot image (PowerPoint artefact), visible as a full-height line at ~23 %
        of the width; the direct image export does not have it (checked: no column darker than 250 in > 80 % of rows).
Output: $FIG_OUT_DIR/F1_facet_selection.png (default ./fig_out; the published PNG is figures/png/F1_facet_selection.png) (paperfig.save_fig, 600 dpi, 178 mm x 100.125 mm, no margin, no axes; file-name prefix F1 is the legacy number, see figures.yaml header)
A PDF input is rasterised with `pdftoppm -r 600 -png -singlefile` and shown unscaled-in-aspect in a full-figure axes.
Raises if the input aspect ratio deviates from 178/100.125 by more than 0.5 %.

Run: FIG_EXTRA_INPUTS=<directory that contains pptx/F2_facet_selection_export.jpg> python scripts/figures/fig_F1_facet_selection_export.py [input.jpg|png|pdf]
(output directory: environment variable FIG_OUT_DIR, default ./fig_out). Without the image the script prints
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

EXTRA_INPUT = "pptx/F2_facet_selection_export.jpg"
OUTDIR = os.environ.get("FIG_OUT_DIR", "fig_out")
FIG_W_MM, FIG_H_MM = 178.0, 100.125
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
    src = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else extra_input(EXTRA_INPUT)
    sha = hashlib.sha256(open(src, "rb").read()).hexdigest()
    print(f"input: {src}\nsha256: {sha}")
    target = FIG_W_MM / FIG_H_MM

    if src.lower().endswith(".pdf"):
        w_pt, h_pt = pdf_page_size_pt(src)
        rel = abs(w_pt / h_pt - target) / target
        print(f"pdf page {w_pt} x {h_pt} pt ({w_pt / h_pt:.5f}); target {FIG_W_MM} x {FIG_H_MM} mm ({target:.5f}); relative aspect diff {rel * 100:.4f} %")
        if rel > ASPECT_TOL:
            raise ValueError(f"PDF aspect ratio {w_pt / h_pt:.5f} differs from target {target:.5f} by {rel * 100:.3f}% (> {ASPECT_TOL * 100}%)")
        with tempfile.TemporaryDirectory() as td:
            stem = os.path.join(td, "page")
            subprocess.run(["pdftoppm", "-r", "600", "-png", "-singlefile", src, stem], check=True)
            img = np.asarray(Image.open(stem + ".png").convert("RGB"))
    else:
        img = np.asarray(Image.open(src).convert("RGB"))
        if img.shape[1] < FIG_W_MM / 25.4 * 300:
            raise ValueError(f"input image is {img.shape[1]} px wide (< 300 dpi at {FIG_W_MM} mm)")
    print(f"input pixels: {img.shape[1]} x {img.shape[0]} px")
    rel_png = abs(img.shape[1] / img.shape[0] - target) / target
    if rel_png > ASPECT_TOL:
        raise ValueError(f"rasterised aspect deviates from target by {rel_png * 100:.3f}%")

    setup_style()
    fig = plt.figure(figsize=(FIG_W_MM / 25.4, FIG_H_MM / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, interpolation="lanczos", aspect="auto")
    ax.axis("off")
    _, png = save_fig(fig, "F1_facet_selection", OUTDIR)
    print("saved:", png)


if __name__ == "__main__":
    main()
