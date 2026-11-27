"""Fig.4 (plan A): scatter plots of the gamma distribution of the training data, unconditional generation, and conditional generation (top row: gamma_pre before relaxation, bottom row: gamma_post after relaxation).
Primary data:
  - training data: data/model2/training/{train,val,test}.csv + constants.json
  - generated data: data/model2/eval_seed42/results/eval_samples.csv
  - target values: data/model2/eval_seed42/results/targets.json
Run: python scripts/figures/fig_F3_gamma_pre_post.py (output directory is the environment variable FIG_OUT_DIR, default ./fig_out).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from paperfig import COL_2, OKABE_ITO, save_fig, setup_style

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "model2"

const = json.load(open(DATA / "training/constants.json"))
offset = float(const["gamma_top_asym_minus_clean_sym"])
dfs = [
    pd.read_csv(DATA / f"training/{sp}.csv")
    for sp in ("train", "val", "test")
]
train_all = pd.concat(dfs, ignore_index=True)
assert len(train_all) == 1014, len(train_all)
gamma_train = train_all["surface_energy_J_m2"].to_numpy(float) + offset
g_min, g_max = float(gamma_train.min()), float(gamma_train.max())

tj = json.load(open(DATA / "eval_seed42/results/targets.json"))
targets = {k: float(tj[f"t_{k}"]) for k in (1, 2, 3, 4)}
df = pd.read_csv(DATA / "eval_seed42/results/eval_samples.csv")

setup_style()
fig, axes = plt.subplots(
    2, 3,
    figsize=(COL_2, COL_2 * 0.76),
    sharey=True,
    sharex="col",
    gridspec_kw={"width_ratios": [1.05, 0.55, 2.25]},
)

y_lo, y_hi = 1.60, 3.68
bins = np.arange(1.75, 3.55, 0.05)

rows_spec = [
    ("pre", "broken_pre", "gamma_pre", r"$\gamma_{\mathrm{pre}}$ [J/m²]", "Pre-relaxation", ("(a)", "(b)", "(c)")),
    ("post", "broken_post", "gamma_post", r"$\gamma_{\mathrm{post}}$ [J/m²]", "Post-relaxation", ("(d)", "(e)", "(f)")),
]

for r_idx, (tag, brk_col, g_col, ylabel, row_title, labels) in enumerate(rows_spec):
    ax_a, ax_b, ax_c = axes[r_idx]
    ok = ~df[brk_col].astype(bool)
    g_u = df.loc[(df["arm"] == "U") & ok, g_col].to_numpy(float)
    g_cond = {k: df.loc[(df["arm"] == f"L{k}") & ok, g_col].to_numpy(float) for k in (1, 2, 3, 4)}
    rng = np.random.default_rng(42)

    for ax in (ax_a, ax_b, ax_c):
        ax.axhspan(y_lo, g_min, color="#E5E7EB", zorder=0)
        ax.axhspan(g_max, y_hi, color="#E5E7EB", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # (a)/(d) Training data histogram
    ax_a.hist(gamma_train, bins=bins, orientation="horizontal",
              color="#9CA3AF", edgecolor="#4B5563", linewidth=0.5, zorder=2)
    ax_a.set_xlim(0, 165)
    ax_a.set_ylim(y_lo, y_hi)
    ax_a.set_ylabel(ylabel)
    for k in (1, 2, 3, 4):
        ax_a.plot([148, 162], [targets[k], targets[k]], color="#374151", lw=0.9, zorder=3)
    ax_a.text(0.06, 0.96, labels[0], transform=ax_a.transAxes, va="top", ha="left",
              fontsize=8.5, fontweight="bold")
    if r_idx == 0:
        ax_a.set_title(f"Training data (N = {len(gamma_train):,})", loc="left", fontsize=8.0)
    if r_idx == 1:
        ax_a.set_xlabel("Count per 0.05 J/m² bin")

    # (b)/(e) Unconditional
    jit_u = rng.uniform(-0.14, 0.14, size=len(g_u))
    ax_b.scatter(jit_u, g_u, s=7, color=OKABE_ITO[6], alpha=0.65, edgecolors="none", zorder=3)
    ax_b.scatter([0], [np.mean(g_u)], marker="D", s=30, facecolor="black",
                 edgecolor=OKABE_ITO[6], linewidth=0.9, zorder=5)
    ax_b.set_xlim(-0.5, 0.5)
    ax_b.set_xticks([0])
    ax_b.text(0.08, 0.96, labels[1], transform=ax_b.transAxes, va="top", ha="left",
              fontsize=8.5, fontweight="bold")
    if r_idx == 0:
        ax_b.set_title(f"Unconditional\n(w = 0, n = {len(g_u)})", loc="left", fontsize=8.0)
    if r_idx == 1:
        ax_b.set_xticklabels(["No target"])

    # (c)/(f) Conditional
    x_lo, x_hi = 1.90, 3.00
    ax_c.plot([y_lo, y_hi], [y_lo, y_hi], ls=":", color="#374151", lw=0.9, zorder=1)
    for k in (1, 2, 3, 4):
        tk = targets[k]
        yk = g_cond[k]
        jit = rng.uniform(-0.028, 0.028, size=len(yk))
        ax_c.scatter(tk + jit, yk, s=7, color=OKABE_ITO[5], alpha=0.55, edgecolors="none", zorder=3)
        ax_c.plot([tk - 0.055, tk + 0.055], [tk, tk], color="#374151", lw=0.8, zorder=4)
        ax_c.scatter([tk], [np.mean(yk)], marker="D", s=30, facecolor="black",
                     edgecolor=OKABE_ITO[5], linewidth=0.9, zorder=5)
    ax_c.set_xlim(x_lo, x_hi)
    ax_c.set_xticks([targets[k] for k in (1, 2, 3, 4)])
    ax_c.text(0.03, 0.96, labels[2], transform=ax_c.transAxes, va="top", ha="left",
              fontsize=8.5, fontweight="bold")
    ax_c.set_title(f"Conditional (w = 2.0, n = 128 per target — {row_title})", loc="left", fontsize=8.0)
    if r_idx == 1:
        ax_c.set_xticklabels([f"L{k}\n{targets[k]:.2f}" for k in (1, 2, 3, 4)])
        ax_c.set_xlabel(r"Target $\gamma$ [J/m²]")

    if r_idx == 0:
        handles = [
            Line2D([], [], marker="o", ls="", color=OKABE_ITO[5], ms=3.5, alpha=0.8, label="Conditional (w = 2.0)"),
            Line2D([], [], marker="D", ls="", color="black", mfc="black", mec="#4B5563", ms=4.2, label="Mean"),
            Line2D([], [], ls=":", color="#374151", lw=0.9, label="y = x (target)"),
        ]
        ax_c.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.89),
                    handletextpad=0.3, labelspacing=0.22, borderaxespad=0.2)

print(save_fig(fig, "F3_gamma_pre_post", os.environ.get("FIG_OUT_DIR", "fig_out")))
