"""F4: extraction into configurations outside the training split (series renamed to All in window / Outside model-fitting split / Outside enumeration; the 3 series are nested: All ⊇ outside split ⊇ outside enumeration). Difference of in-window rate, conditional minus unconditional (Newcombe 95% CI), L3 and L4.
Primary data: data/model2/confirmation/v105_gate.json
  series "all in window"           = G-105-H.delta_all[k]   (Delta^all_k)
  series "outside training only"   = G-105-NT.delta[k]      (Delta_k, NT and hit)
  series "outside enumeration only" = s2_novel_only.delta[k] (sensitivity s2; its stand-alone verdict is FLAG; for description only, not used for judgment)
Numbers are read from the json (no numeric text is written in the figure). Run: python scripts/figures/fig_F4_nontrain_extraction.py (output directory is the environment variable FIG_OUT_DIR, default ./fig_out).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # copy of paperfig.py (v1.1.0)
import matplotlib.pyplot as plt
import numpy as np
from paperfig import COL_1, OKABE_ITO, save_fig, setup_style

REPO = Path(__file__).resolve().parents[2]
J = json.load(open(REPO / "data/model2/confirmation/v105_gate.json"))
series = [
    ("All in window", J["G-105-H"]["delta_all"], OKABE_ITO[5], "o"),
    ("Outside model-fitting split", J["G-105-NT"]["delta"], OKABE_ITO[6], "s"),
    ("Outside enumeration", J["s2_novel_only"]["delta"], OKABE_ITO[3], "^"),
]
for name, d, _, _ in series:
    print(name, {k: (round(d[k]["d"], 3), round(d[k]["lo"], 3), round(d[k]["hi"], 3)) for k in ("3", "4")})

setup_style()
fig, ax = plt.subplots(figsize=(COL_1, COL_1 * 0.8))
ax.axhline(0, color="0.4", lw=0.6, ls="--", zorder=0)
off = [-0.2, 0.0, 0.2]
for (name, d, col, mk), o in zip(series, off):
    xs = np.array([0, 1]) + o
    ds = np.array([d[k]["d"] for k in ("3", "4")])
    lo = ds - np.array([d[k]["lo"] for k in ("3", "4")])
    hi = np.array([d[k]["hi"] for k in ("3", "4")]) - ds
    ax.errorbar(xs, ds, yerr=[lo, hi], fmt=mk, ms=4, color=col, elinewidth=0.9, capsize=2.0, capthick=0.8, label=name)
t3, t4 = J["targets"]["t_3"], J["targets"]["t_4"]
ax.set_xticks([0, 1])
ax.set_xticklabels([f"L3\n{t3:.2f}", f"L4\n{t4:.2f}"])
ax.set_xlim(-0.6, 1.6)
ax.set_ylim(-0.03, 0.29)
ax.set_xlabel("Target level (target γ [J/m²])")
ax.set_ylabel("In-window rate difference\n(conditional − unconditional)")
ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.3)
print(save_fig(fig, "F4_nontrain_extraction", os.environ.get("FIG_OUT_DIR", "fig_out")))
