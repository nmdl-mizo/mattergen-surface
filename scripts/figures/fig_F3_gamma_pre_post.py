"""Fig. 4 (plan A): Scatter plots of the gamma distribution of the training data (top row only), unconditional generation and conditional generation (top row: before relaxation γ_pre, bottom row: after relaxation γ_post).
Primary data (in this repository):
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
from matplotlib.patches import Patch
from paperfig import COL_2, OKABE_ITO, save_fig, setup_style

REPO = Path(__file__).resolve().parents[2]
M2 = REPO / "data/model2"

const = json.load(open(M2 / "training/constants.json"))
offset = float(const["gamma_top_asym_minus_clean_sym"])
dfs = [
    pd.read_csv(M2 / f"training/{sp}.csv")
    for sp in ("train", "val", "test")
]
train_all = pd.concat(dfs, ignore_index=True)
assert len(train_all) == 1014, len(train_all)
gamma_train = train_all["surface_energy_J_m2"].to_numpy(float) + offset
g_min, g_max = float(gamma_train.min()), float(gamma_train.max())

tj = json.load(open(M2 / "eval_seed42/results/targets.json"))
targets = {k: float(tj[f"t_{k}"]) for k in (1, 2, 3, 4)}
df = pd.read_csv(M2 / "eval_seed42/results/eval_samples.csv")

setup_style()
fig = plt.figure(figsize=(COL_2, COL_2 * 0.47))
sf_a, sf_pre, sf_post = fig.subfigures(1, 3, width_ratios=[1.0, 2.4, 2.4], wspace=0.0)
ax_a = sf_a.subplots()
ax_pre = sf_pre.subplots(1, 2, gridspec_kw={"width_ratios": [0.5, 1.9]})
ax_post = sf_post.subplots(1, 2, gridspec_kw={"width_ratios": [0.5, 1.9]})
# The groups before relaxation (b)(c) and after relaxation (d)(e) are shown by headings ((a) has an empty heading to align the heights)
sf_a.suptitle("Training data", fontsize=8.0, fontweight="bold")
sf_pre.suptitle("Pre-relaxation", fontsize=8.0, fontweight="bold")
sf_post.suptitle("Post-relaxation", fontsize=8.0, fontweight="bold")
axes = [ax_a, ax_pre[0], ax_pre[1], ax_post[0], ax_post[1]]

y_lo, y_hi = 1.60, 3.68
bins = np.arange(1.75, 3.55, 0.05)

for ax in axes:
    ax.axhspan(y_lo, g_min, color="#E5E7EB", zorder=0)
    ax.axhspan(g_max, y_hi, color="#E5E7EB", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(1.60, 3.68)
for ax in axes[1:]:
    ax.tick_params(labelleft=False)

# (a) Training data histogram (a common reference compared with both the pre- and post-relaxation results)
ax_a = axes[0]
ax_a.hist(gamma_train, bins=bins, orientation="horizontal",
          color="#9CA3AF", edgecolor="#4B5563", linewidth=0.5, zorder=2)
ax_a.set_xlim(0, 165)
ax_a.set_ylim(y_lo, y_hi)
ax_a.set_ylabel(r"$\gamma$ [J/m²]")
for k in (1, 2, 3, 4):
    ax_a.plot([148, 162], [targets[k], targets[k]], color="#374151", lw=0.9, zorder=3)
ax_a.text(0.06, 0.97, "(a)", transform=ax_a.transAxes, va="top", ha="left",
          fontsize=8.5, fontweight="bold")
ax_a.set_title(f"\n(n = {len(gamma_train):,})", loc="left", fontsize=7.5)
ax_a.set_xlabel("Count per\n0.05 J/m² bin")

rows_spec = [
    ("broken_pre", "gamma_pre", "pre-relaxation", ("(b)", "(c)")),
    ("broken_post", "gamma_post", "post-relaxation", ("(d)", "(e)")),
]
rng = np.random.default_rng(42)
for r_idx, (brk_col, g_col, stage, labels) in enumerate(rows_spec):
    ax_b, ax_c = axes[1 + 2 * r_idx], axes[2 + 2 * r_idx]
    ok = ~df[brk_col].astype(bool)
    g_u = df.loc[(df["arm"] == "U") & ok, g_col].to_numpy(float)
    g_cond = {k: df.loc[(df["arm"] == f"L{k}") & ok, g_col].to_numpy(float) for k in (1, 2, 3, 4)}

    # (b)/(d) Unconditional
    jit_u = rng.uniform(-0.14, 0.14, size=len(g_u))
    ax_b.scatter(jit_u, g_u, s=6, color=OKABE_ITO[6], alpha=0.65, edgecolors="none", zorder=3)
    ax_b.scatter([0], [np.mean(g_u)], marker="D", s=26, facecolor="black",
                 edgecolor=OKABE_ITO[6], linewidth=0.9, zorder=5)
    ax_b.set_xlim(-0.5, 0.5)
    ax_b.set_xticks([0])
    ax_b.set_xticklabels(["No\ntarget"])
    ax_b.text(0.08, 0.97, labels[0], transform=ax_b.transAxes, va="top", ha="left",
              fontsize=8.5, fontweight="bold")
    ax_b.set_title(f"Uncond.\n(n = {len(g_u)})", loc="left", fontsize=7.5)

    # (c)/(e) Conditional
    x_lo, x_hi = 1.90, 3.00
    ax_c.plot([y_lo, y_hi], [y_lo, y_hi], ls=":", color="#374151", lw=0.9, zorder=1)
    for k in (1, 2, 3, 4):
        tk = targets[k]
        yk = g_cond[k]
        jit = rng.uniform(-0.028, 0.028, size=len(yk))
        ax_c.scatter(tk + jit, yk, s=6, color=OKABE_ITO[5], alpha=0.55, edgecolors="none", zorder=3)
        ax_c.plot([tk - 0.055, tk + 0.055], [tk, tk], color="#374151", lw=0.8, zorder=4)
        ax_c.scatter([tk], [np.mean(yk)], marker="D", s=26, facecolor="black",
                     edgecolor=OKABE_ITO[5], linewidth=0.9, zorder=5)
    ax_c.set_xlim(x_lo, x_hi)
    ax_c.set_xticks([targets[k] for k in (1, 2, 3, 4)])
    ax_c.set_xticklabels([f"L{k}\n{targets[k]:.2f}" for k in (1, 2, 3, 4)])
    ax_c.set_xlabel(r"Target $\gamma$ [J/m²]")
    ax_c.text(0.04, 0.97, labels[1], transform=ax_c.transAxes, va="top", ha="left",
              fontsize=8.5, fontweight="bold")
    ax_c.set_title("Conditional\n(w = 2.0, n = 128 per target)", loc="left", fontsize=7.5)

handles = [
    Line2D([], [], marker="o", ls="", color=OKABE_ITO[6], ms=3.2, alpha=0.8, label="Unconditional"),
    Line2D([], [], marker="o", ls="", color=OKABE_ITO[5], ms=3.2, alpha=0.8, label="Conditional (w = 2.0)"),
    Line2D([], [], marker="D", ls="", color="black", mfc="black", mec="#4B5563", ms=3.8, label="Mean"),
    Line2D([], [], ls=":", color="#374151", lw=0.9, label="y = x (target)"),
    Patch(facecolor="#E5E7EB", edgecolor="none", label="Outside training range"),
]
fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=7.0,
           handletextpad=0.3, columnspacing=1.4, frameon=False)

print(save_fig(fig, "F3_gamma_pre_post", os.environ.get("FIG_OUT_DIR", "fig_out")))
