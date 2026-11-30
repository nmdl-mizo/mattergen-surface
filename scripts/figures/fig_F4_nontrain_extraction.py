"""F4 (Fig. 5 of the manuscript): Stacked bars of the breakdown of the structures inside the window (spec160. The StructureMatcher classification was reflected in spec164. Older versions were moved to figures/png/_pre-164/ and _pre-160/).
Primary data (in this repository, data/model2/confirmation/): sm_final/fig5_counts.json (made by scripts/sm_final_stats.py from eval_samples_final_10seed.csv)
  and the Δ_k (NT_F) of sm_final/stats.json, and the Δ^all_k of v105_gate.json. The target values are t_3 and t_4 of targets.json.
  In window (hit) = broken_post is false and |gamma_post - t_k| <= 0.10 (scripts/v105_gate.py:9. The denominator is the number of rows of the group, 1,280; excluded ones are counted as misses).
2 windows along x (L3 window = t_3, L4 window = t_4). 2 bars in each window: conditional (arm L_k) and unconditional (arm U judged in the window of the same t_k).
Breakdown of the bar (only structures inside the window):
  A Match training = matches train, or matches only train by StructureMatcher (sm_train)
  B Not used in training (repeated) = among the NT_F structures, those whose connected component under the 'same' relation has a size of 2 or more
  C Not used in training (unique)   = the same, with a size of 1 (the 'same' relation: if both can be assigned, key_post agrees; if either is sm_*, StructureMatcher agrees among the same N. Per bar)
  D Multiple splits = multi_split or sm_multi (removed from the legend and the stack if there are 0 in the window)
Checks (assert): The totals of the bars are 284, 92, 230 and 19, and the differences agree with Δ^all_k of v105_gate.json and Δ_k(NT_F) of stats.json to 1e-9.
No numeric text is written in the figure.
Run: python scripts/figures/fig_F4_nontrain_extraction.py (output directory is the environment variable FIG_OUT_DIR, default ./fig_out).
"""
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # paperfig.py (copy of the skill assets, v1.1.0)
import matplotlib.pyplot as plt
import numpy as np
from paperfig import COL_1, OKABE_ITO, save_fig, setup_style

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "data/model2/confirmation"
N_GROUP = 1280
TOL = 1e-9
EXPECT = {"L3@t3": 284, "U@t3": 92, "L4@t4": 230, "U@t4": 19}

T = json.load(open(RES / "targets.json"))
J = json.load(open(RES / "v105_gate.json"))
ST = json.load(open(RES / "sm_final/stats.json"))
F5 = json.load(open(RES / "sm_final/fig5_counts.json"))["bars"]

WIN = {3: "L3", 4: "L4"}
bars = {}   # (k, "cond"/"uncond") -> dict(A, B, C, D, total)
for k in (3, 4):
    for g, arm in (("cond", WIN[k]), ("uncond", "U")):
        v = F5[f"{arm}@t{k}"]
        b = dict(A=v["A_match_training"], B=v["B_repeated"], C=v["C_unique"], D=v["D_multi"], total=v["window_total"], n_distinct=v["n_distinct_NT_structures"])
        assert b["A"] + b["B"] + b["C"] + b["D"] == b["total"] == EXPECT[f"{arm}@t{k}"], (arm, k, b)   # acceptance condition 5
        bars[(k, g)] = b

print("window group     A   B(rep)  C(uniq)  D(multi)  total  distinct_NT_structures")
for k in (3, 4):
    for g, gname in (("cond", "Conditional"), ("uncond", "Unconditional")):
        b = bars[(k, g)]
        print(f"L{k}     {gname:<13} {b['A']:>4} {b['B']:>6} {b['C']:>7} {b['D']:>6} {b['total']:>7} {b['n_distinct']:>10}   (/ {N_GROUP})")

for k in (3, 4):
    c, u = bars[(k, "cond")], bars[(k, "uncond")]
    d_nt = (c["B"] + c["C"]) / N_GROUP - (u["B"] + u["C"]) / N_GROUP
    ref_nt = ST["delta_NT_F"][str(k)]["d"]
    assert abs(d_nt - ref_nt) <= TOL, ("NT_F", k, d_nt, ref_nt)
    d_all = c["total"] / N_GROUP - u["total"] / N_GROUP
    ref_all = J["G-105-H"]["delta_all"][str(k)]["d"]
    assert abs(d_all - ref_all) <= TOL, ("all", k, d_all, ref_all)
    print(f"assert OK k={k}: NT_F diff {d_nt:.12f} vs stats.json {ref_nt:.12f}; all diff {d_all:.12f} vs json {ref_all:.12f}")

# Drawing
SEG = [
    ("A", "Match training", dict(color=OKABE_ITO[5])),
    ("B", "Not used in training (repeated)", dict(color=OKABE_ITO[6], hatch="////", edgecolor="white", linewidth=0)),
    ("C", "Not used in training (unique)", dict(color=OKABE_ITO[6])),
    ("D", "Multiple splits", dict(color="0.75")),
]
if all(bars[o]["D"] == 0 for o in bars):   # if there is no multi (0) in the window, remove it from the legend and the stack (spec164 §5)
    SEG = [x for x in SEG if x[0] != "D"]
xs = np.array([0.0, 1.0, 2.6, 3.6])
order = [(3, "cond"), (3, "uncond"), (4, "cond"), (4, "uncond")]
setup_style()
fig, ax = plt.subplots(figsize=(COL_1, COL_1 * 0.8))
bottom = np.zeros(4)
handles = []
for key, label, kw in SEG:
    vals = np.array([bars[o][key] for o in order]) / N_GROUP * 100
    h = ax.bar(xs, vals, 0.8, bottom=bottom, label=label, **kw)
    handles.append(h)
    bottom += vals
ax.set_xticks(xs)
ax.set_xticklabels(["Cond.", "Uncond."] * 2)
ax.set_xlim(-0.6, 4.2)
ax.set_ylim(0, 40)
ax.set_ylabel("In-window fraction [%]")
t3, t4 = T["t_3"], T["t_4"]
for xc, lab in ((0.5, f"L3 ({t3:.2f} J/m²)"), (3.1, f"L4 ({t4:.2f} J/m²)")):
    ax.annotate(lab, xy=(xc, 0), xycoords=("data", "axes fraction"), xytext=(0, -17), textcoords="offset points",
                ha="center", va="top", annotation_clip=False)
ax.legend(handles=handles[::-1], loc="upper right", handletextpad=0.4, borderaxespad=0.3)
print(save_fig(fig, "F4_nontrain_extraction", os.environ.get("FIG_OUT_DIR", "fig_out")))
