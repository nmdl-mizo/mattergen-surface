#!/usr/bin/env python3
"""Fig. S1 (double column, 178 mm): fragment EPA distribution of the fragment-cell model.

Upper row (a)-(c): as-generated structures (pre-relaxation).
Lower row (d)-(f): structures after slab completion and MLIP relaxation (post-relaxation).
(a), (d) Training data (349 structures) stacked histogram by facet.
(b), (e) Unconditional generation, w = 0 with the surface label kept (arm A, run gen-epasurf-s42-w0kept-20261119;
         1,024 pre-relaxation; 1,011 post-relaxation) colored by facet.
(c), (f) Conditional generation across 15 target fragment EPA values (-5.7 to -4.3 eV/atom)
         colored by facet, with y = x reference line and gray bands outside the training range.

Inputs: conditional generation from the original run gen-epasurf-s42-20260808 (rows with cond != "uncond"),
unconditional generation from arm A gen-epasurf-s42-w0kept-20261119 (spec147; the old w = 2.0 unconditional rows are not read).

Inputs (in this repository, data/model1/): training/dataset.csv; evaluation/epa_raw_*.csv; reconstruction/recon_summary*.csv; evaluation/post_relax_epa*.csv
(the files of the arm A run carry the run name gen-epasurf-s42-w0kept-20261119 in their names).
Run: python scripts/figures/fig_S1_model1_epa_tracking.py (output directory is the environment variable FIG_OUT_DIR, default ./fig_out).
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from paperfig import COL_2, OKABE_ITO, save_fig, setup_style

D1 = os.path.join(REPO, "data/model1")
DATASET = f"{D1}/training/dataset.csv"
# conditional generation: original run (only rows with cond != "uncond" are used)
RUN_C = "gen-epasurf-s42-20260808"
# unconditional generation: arm A (w = 0, surface label kept; 1,024 requests). spec147.
RUN_U = "gen-epasurf-s42-w0kept-20261119"
RAW = {"c": f"{D1}/evaluation/epa_raw_{RUN_C}.csv", "u": f"{D1}/evaluation/epa_raw_{RUN_U}.csv"}
RECON = {"c": f"{D1}/reconstruction/recon_summary.csv", "u": f"{D1}/reconstruction/recon_summary_{RUN_U}.csv"}   # "c" is the original run (file name without the run name)
POST = {"c": f"{D1}/evaluation/post_relax_epa.csv", "u": f"{D1}/evaluation/post_relax_epa_{RUN_U}.csv"}
OUTDIR = os.environ.get("FIG_OUT_DIR", "fig_out")

FACETS = ["111", "100", "110"]
ALL_CATS = ["111", "100", "110", "unassigned"]
COLORS = {
    "111": OKABE_ITO[5],
    "100": OKABE_ITO[1],
    "110": OKABE_ITO[3],
    "unassigned": "#6B7280",
}
TARGETS = [round(-5.7 + 0.1 * i, 1) for i in range(15)]
Y_LO, Y_HI = -5.82, -4.22


def _init_buckets():
    uncond = {c: [] for c in ALL_CATS}
    cond = {t: {c: [] for c in ALL_CATS} for t in TARGETS}
    return uncond, cond


def _read(paths, part):
    """part == "c": original run, rows with cond != "uncond" only. part == "u": arm A, every row must be cond == "uncond"."""
    with open(paths[part], newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if part == "c":
        return [r for r in rows if r["cond"] != "uncond"]
    bad = [r["cond"] for r in rows if r["cond"] != "uncond"]
    assert not bad, f"arm A file has non-uncond rows: {set(bad)}"
    return rows


def _add_record(uncond, cond, facet_key, cond_name, val):
    if not (Y_LO <= val <= Y_HI):
        raise ValueError(f"EPA {val} out of plot range [{Y_LO}, {Y_HI}] for {cond_name}")
    if cond_name == "uncond":
        uncond[facet_key].append(val)
    elif cond_name.startswith("epa_"):
        t = round(float(cond_name[4:]), 1)
        if t not in cond:
            raise ValueError(f"Unexpected target condition {cond_name!r}")
        cond[t][facet_key].append(val)
    else:
        raise ValueError(f"Unexpected condition {cond_name!r}")


# Load training data
tr_by_f = {f: [] for f in FACETS}
with open(DATASET, newline="", encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        val = float(r["epa_eV"])
        assert Y_LO <= val <= Y_HI, val
        tr_by_f[r["facet"]].append(val)
all_tr = [v for f in FACETS for v in tr_by_f[f]]
assert len(all_tr) == 349, len(all_tr)
e_min, e_max = min(all_tr), max(all_tr)

# Load facet assignments from Stage 9 recon_summary for pre-relaxation structures
facet_map = {}
for part in ("c", "u"):
    for r in _read(RECON, part):
        facet_map[(r["id"], r["cond"])] = r["facet"] if r["facet"] in FACETS else "unassigned"
# 1,920 conditional requests + 1,024 arm A unconditional requests (keys are distinct: cond "epa_*" vs "uncond")
assert len(facet_map) == 1920 + 1024, len(facet_map)

# Load pre-relaxation EPA
pre_uncond, pre_cond = _init_buckets()
for part in ("c", "u"):
    for r in _read(RAW, part):
        key = (r["id"], r["cond"])
        if key not in facet_map:
            raise KeyError(f"Missing facet mapping for {key}")
        _add_record(pre_uncond, pre_cond, facet_map[key], r["cond"], float(r["EPA"]))

n_pre_u = sum(len(pre_uncond[c]) for c in ALL_CATS)
n_pre_c = sum(len(pre_cond[t][c]) for t in TARGETS for c in ALL_CATS)
# 1,024 = arm A requests (compare_w0_vs_w2.json:149 n_requested; epa_raw.csv has one row per request)
assert n_pre_u == 1024, n_pre_u
assert n_pre_c == 1920, n_pre_c

# Load post-relaxation EPA
post_uncond, post_cond = _init_buckets()
for part in ("c", "u"):
    for r in _read(POST, part):
        f = r["facet"] if r["facet"] in FACETS else "unassigned"
        _add_record(post_uncond, post_cond, f, r["cond"], float(r["EPA_post"]))

n_post_u = sum(len(post_uncond[c]) for c in ALL_CATS)
n_post_c = sum(len(post_cond[t][c]) for t in TARGETS for c in ALL_CATS)
# 1,011 = arm A rows of post_relax_epa.csv (measured 2026-11-25; equals n_in_delta_gamma_table at
# pt-surface-model-for-paper/runs/20261119_w0-uncond-ref/results/compare_w0_vs_w2.json:156)
assert n_post_u == 1011, n_post_u
assert n_post_c == 1903, n_post_c

setup_style()
fig, axes = plt.subplots(
    2,
    3,
    figsize=(COL_2, COL_2 * 0.78),
    sharey=True,
    sharex="col",
    gridspec_kw={"width_ratios": [1.02, 0.62, 2.40]},
)

bins = np.arange(-5.80, -4.40, 0.04)
rows_spec = [
    (
        "Pre-relaxation",
        "Pre-relaxation fragment EPA [eV/atom]",
        pre_uncond,
        pre_cond,
        n_pre_u,
        n_pre_c,
        ("(a)", "(b)", "(c)"),
    ),
    (
        "Post-relaxation",
        "Post-relaxation fragment EPA [eV/atom]",
        post_uncond,
        post_cond,
        n_post_u,
        n_post_c,
        ("(d)", "(e)", "(f)"),
    ),
]

for r_idx, (stage_label, ylabel, u_data, c_data, n_u, n_c, labels) in enumerate(rows_spec):
    ax_a, ax_b, ax_c = axes[r_idx]
    rng = np.random.default_rng(42)

    for ax in (ax_a, ax_b, ax_c):
        ax.axhspan(Y_LO, e_min, color="#E5E7EB", zorder=0)
        ax.axhspan(e_max, Y_HI, color="#E5E7EB", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # (a)/(d) Training stacked histogram (reference)
    ax_a.hist(
        [tr_by_f[f] for f in FACETS],
        bins=bins,
        orientation="horizontal",
        stacked=True,
        color=[COLORS[f] for f in FACETS],
        edgecolor="white",
        linewidth=0.35,
        zorder=2,
    )
    ax_a.set_ylim(Y_LO, Y_HI)
    ax_a.set_ylabel(ylabel)
    ax_a.text(0.06, 0.96, labels[0], transform=ax_a.transAxes, va="top", ha="left", fontsize=8.5, fontweight="bold")
    if r_idx == 0:
        ax_a.set_title(f"Training data (n = {len(all_tr)})", loc="left", fontsize=8.0)
    if r_idx == 1:
        ax_a.set_xlabel("Count per 0.04 eV/atom bin")

    # (b)/(e) Unconditional generation
    u_all = []
    for cat in ALL_CATS:
        vals = np.array(u_data[cat], dtype=float)
        if len(vals) == 0:
            continue
        u_all.extend(vals.tolist())
        jit = rng.uniform(-0.16, 0.16, size=len(vals))
        zord = 4 if cat == "unassigned" else 3
        ax_b.scatter(jit, vals, s=5, color=COLORS[cat], alpha=0.55, edgecolors="none", zorder=zord)
    ax_b.scatter([0], [np.mean(u_all)], marker="D", s=26, facecolor="white", edgecolor="black", linewidth=0.9, zorder=5)
    ax_b.set_xlim(-0.5, 0.5)
    ax_b.set_xticks([0])
    ax_b.set_title(f"Unconditional\n(n = {n_u:,})", loc="left", fontsize=7.6)
    ax_b.text(0.08, 0.96, labels[1], transform=ax_b.transAxes, va="top", ha="left", fontsize=8.5, fontweight="bold")
    if r_idx == 1:
        ax_b.set_xticklabels(["Uncond."])

    # (c)/(f) Conditional generation
    ax_c.plot([-5.75, -4.25], [-5.75, -4.25], linestyle=":", color="#374151", linewidth=1.0, zorder=2)
    for t in TARGETS:
        t_all = []
        for cat in ALL_CATS:
            vals = np.array(c_data[t][cat], dtype=float)
            if len(vals) == 0:
                continue
            t_all.extend(vals.tolist())
            jit = rng.uniform(-0.025, 0.025, size=len(vals))
            if cat == "unassigned":
                ax_c.scatter(
                    t + jit,
                    vals,
                    s=14,
                    color=COLORS[cat],
                    alpha=0.95,
                    edgecolors="black",
                    linewidths=0.4,
                    zorder=4,
                )
            else:
                ax_c.scatter(t + jit, vals, s=4, color=COLORS[cat], alpha=0.50, edgecolors="none", zorder=3)
        if t_all:
            ax_c.scatter([t], [np.mean(t_all)], marker="D", s=20, facecolor="white", edgecolor="black", linewidth=0.8, zorder=5)

    ax_c.set_xlim(-5.80, -4.20)
    ax_c.set_xticks([-5.7, -5.5, -5.3, -5.1, -4.9, -4.7, -4.5, -4.3])
    ax_c.set_title(f"Conditional (fragment-cell model — {stage_label}, n = {n_c:,})", loc="left", fontsize=8.0)
    ax_c.text(0.03, 0.96, labels[2], transform=ax_c.transAxes, va="top", ha="left", fontsize=8.5, fontweight="bold")
    if r_idx == 1:
        ax_c.set_xlabel("Target fragment EPA [eV/atom]")

    if r_idx == 0:
        handles = [
            Patch(facecolor=COLORS["111"], label="(111)"),
            Patch(facecolor=COLORS["100"], label="(100)"),
            Patch(facecolor=COLORS["110"], label="(110)"),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=COLORS["unassigned"],
                markeredgecolor="black",
                markeredgewidth=0.4,
                markersize=4.0,
                label="Unassigned",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                markerfacecolor="white",
                markeredgecolor="black",
                markersize=4.5,
                label="Mean",
            ),
            Line2D([0], [0], linestyle=":", color="#374151", linewidth=1.0, label="y = x"),
        ]
        ax_c.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8, ncol=2)

save_fig(fig, "S1_model1_epa_tracking", outdir=OUTDIR, dpi=300)
print("wrote", os.path.join(OUTDIR, "S1_model1_epa_tracking.png"))
