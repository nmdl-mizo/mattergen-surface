#!/usr/bin/env python3
"""Fig. F1 (single column, 86 mm): facet-specific cell-family selection by the surface-fragment EPA (fragment EPA) condition for Pt surfaces.

(a) Fragment EPA distribution of the 349 training structures by facet (dataset.csv).
(b) Facet composition of the generated structures at 15 target fragment EPA values
    (-5.7 ... -4.3 eV/atom in 0.1 steps; 128 requests each; post-relaxation facet from post_relax_epa.csv, requests lost
    in slab completion = recon_summary.csv rows without a post-relax row).

Run: python scripts/figures/fig_F1_facet_selection.py  (output dir: env FIG_OUT_DIR, default ./fig_out)
All inputs are read-only. No numeric values are drawn as text; counts are written to
$FIG_OUT_DIR/F1_counts.json for the figures.yaml/numbers.yaml trail.
"""
import csv
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # paperfig.py copy (identical to ~/.claude/skills/paper-figures/assets/paperfig.py v1.1.0)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from paperfig import COL_1, OKABE_ITO, save_fig, setup_style

REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
DATA = f"{REPO}/data"
DATASET = f"{DATA}/model1/training/dataset.csv"
RECON = f"{DATA}/model1/reconstruction/recon_summary.csv"
POST = f"{DATA}/model1/evaluation/post_relax_epa.csv"
OUTDIR = os.environ.get("FIG_OUT_DIR", "fig_out")
SCRATCH = OUTDIR

FACETS = ["111", "100", "110"]
COLORS = {"111": OKABE_ITO[5], "100": OKABE_ITO[1], "110": OKABE_ITO[3]}
# 15 targets (eV/atom). Values copied from docs/conference/acsin16/figs_v3/numbers/F1B.json
# counts_by_target (:5-126; "excluded" = lost). The CSV recount below is asserted against them.
EXPECTED = {
    "-5.7": {"111": 127, "100": 0, "110": 0, "lost": 1},
    "-5.6": {"111": 128, "100": 0, "110": 0, "lost": 0},
    "-5.5": {"111": 127, "100": 0, "110": 0, "lost": 1},
    "-5.4": {"111": 128, "100": 0, "110": 0, "lost": 0},
    "-5.3": {"111": 128, "100": 0, "110": 0, "lost": 0},
    "-5.2": {"111": 111, "100": 17, "110": 0, "lost": 0},
    "-5.1": {"111": 0, "100": 128, "110": 0, "lost": 0},
    "-5.0": {"111": 0, "100": 121, "110": 6, "lost": 1},
    "-4.9": {"111": 0, "100": 14, "110": 112, "lost": 2},
    "-4.8": {"111": 0, "100": 0, "110": 128, "lost": 0},
    "-4.7": {"111": 0, "100": 0, "110": 126, "lost": 2},
    "-4.6": {"111": 0, "100": 0, "110": 123, "lost": 5},
    "-4.5": {"111": 0, "100": 0, "110": 126, "lost": 2},
    "-4.4": {"111": 0, "100": 0, "110": 128, "lost": 0},
    "-4.3": {"111": 0, "100": 0, "110": 125, "lost": 3},
}
XTICKS = [-5.6, -5.4, -5.2, -5.0, -4.8, -4.6, -4.4]  # same ticks as panel (a) default
EXPECTED_TRAIN_N = {"111": 81, "100": 90, "110": 178}
MINUS = "−"


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ds, recon, post = read(DATASET), read(RECON), read(POST)
    epa = {f: np.array([float(r["epa_eV"]) for r in ds if r["facet"].strip() == f]) for f in FACETS}
    n_train = {f: len(v) for f, v in epa.items()}
    assert n_train == EXPECTED_TRAIN_N and sum(n_train.values()) == len(ds) == 349, n_train

    counts = {}
    for t, exp in EXPECTED.items():
        cond = f"epa_{t}"
        req = sum(1 for r in recon if r["cond"] == cond)
        rows = [r for r in post if r["cond"] == cond]
        c = Counter(r["facet"].strip() for r in rows)
        unknown = set(c) - set(FACETS)
        assert not unknown, (cond, unknown)
        got = {f: c.get(f, 0) for f in FACETS}
        got["lost"] = req - len(rows)
        assert req == 128 and sum(got.values()) == 128, (cond, req, got)
        assert got == exp, f"{cond}: measured {got} != expected {exp}"
        counts[t] = dict(requested=req, **got)

    setup_style()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL_1, COL_1 * 1.15),
                                 gridspec_kw=dict(height_ratios=[1.0, 1.15]))
    # (a) training EPA distribution, overlaid step-filled histograms
    bins = np.arange(-5.75, -4.25 + 1e-9, 0.025)
    for f in FACETS:
        a1.hist(epa[f], bins=bins, histtype="stepfilled", color=COLORS[f], alpha=0.40, lw=0)
        a1.hist(epa[f], bins=bins, histtype="step", color=COLORS[f], lw=0.9)
    a1.set_xlim(-5.75, -4.25)
    a1.set_xticks(XTICKS)
    a1.set_xlabel("Fragment EPA [eV/atom]")
    a1.set_ylabel("Count (training)")
    handles = [Patch(facecolor=COLORS[f], alpha=0.6, label=f"Pt({f})") for f in FACETS]
    a1.legend(handles=handles, loc="upper right", handlelength=1.3, borderaxespad=0.2, labelspacing=0.25)
    a1.text(-0.30, 1.04, "(a)", transform=a1.transAxes, fontsize=9, fontweight="bold", va="top")

    # (b) facet composition per target (stacked)
    xs = np.array([float(t) for t in EXPECTED])
    bottom = np.zeros(len(EXPECTED))
    for key in FACETS + ["lost"]:
        vals = np.array([counts[t][key] for t in EXPECTED], dtype=float)
        if key == "lost":
            a2.bar(xs, vals, bottom=bottom, width=0.075, facecolor="0.85", edgecolor="0.35", hatch="////", lw=0.4)
        else:
            a2.bar(xs, vals, bottom=bottom, width=0.075, color=COLORS[key], edgecolor="white", lw=0.4)
        bottom += vals
    a2.set_xticks(XTICKS)
    a2.set_xticklabels([f"{x:.1f}".replace("-", MINUS) for x in XTICKS])
    a2.set_xlabel("Target fragment EPA [eV/atom]")
    a2.set_ylabel("Count (generated)")
    a2.set_ylim(0, 128)
    a2.set_yticks([0, 32, 64, 96, 128])
    a2.set_xlim(-5.75, -4.25)
    h2 = [Patch(facecolor=COLORS[f], label=f"Pt({f})") for f in FACETS]
    h2.append(Patch(facecolor="0.85", edgecolor="0.35", hatch="////", lw=0.4, label="Lost in slab completion"))
    a2.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.5, 1.30), ncol=2, handlelength=1.3,
              columnspacing=1.0, labelspacing=0.25, borderaxespad=0.0)
    a2.text(-0.30, 1.30, "(b)", transform=a2.transAxes, fontsize=9, fontweight="bold", va="top")

    save_fig(fig, "F1_facet_selection", OUTDIR)
    with open(os.path.join(SCRATCH, "F1_counts.json"), "w", encoding="utf-8") as f:
        json.dump(dict(train_n=n_train, generated_by_target=counts,
                       inputs=[DATASET, RECON, POST], hist_bin_width=0.025), f, indent=1)
    print("OK", counts, n_train)


if __name__ == "__main__":
    main()
