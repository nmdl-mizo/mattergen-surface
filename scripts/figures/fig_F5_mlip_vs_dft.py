"""F5: Relation between the MLIP Δγ and Δγ_DFT (50 DFT relaxations, colored by level L1-L4 and U). spec130 M18: Both axes were changed to Δγ relative to the clean surface (a pure translation by the constant 1.8949 J/m² [N40]. The arrangement of points is unchanged, and so is the identity line).
Primary data (in this repository): data/model2/dft/robustness50/dft_table.csv (role==sample, converged==True, 50 rows); data/model2/robustness/g99_gate.json
  x = gamma_mace_post − 1.8949 (MLIP Δγ), y = delta_gamma_dft (= gamma_dft_abs − 1.8949. g99_gate.py:45,632).
Spearman rho is asserted to agree with D1 (g99_gate.json D1.rho=0.8996, n=50) (it is not written in the figure).
Run: python scripts/figures/fig_F5_mlip_vs_dft.py (output directory is the environment variable FIG_OUT_DIR, default ./fig_out).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # paperfig.py (copy of the skill assets, v1.1.0)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from paperfig import COL_1, OKABE_ITO, save_fig, setup_style
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
M2 = REPO / "data/model2"
df = pd.read_csv(M2 / "dft/robustness50/dft_table.csv")
s = df[(df["role"] == "sample") & df["converged"].astype(bool)]
assert len(s) == 50, len(s)
D1 = json.load(open(M2 / "robustness/g99_gate.json"))["D1"]
rho = spearmanr(s["gamma_mace_post"], s["gamma_dft_abs"]).correlation
assert abs(rho - D1["rho"]) < 1e-9, (rho, D1["rho"])
print("n=50, spearman recomputed", round(rho, 4), "== D1.rho", round(D1["rho"], 4))
G0 = 1.8949   # γ of the MLIP clean surface (numbers.yaml N40)
assert np.allclose(s["gamma_dft_abs"] - G0, s["delta_gamma_dft"], atol=1e-9)   # check that it is only a translation
s = s.assign(dg_mlip=s["gamma_mace_post"] - G0)
print("x range", s["dg_mlip"].min(), s["dg_mlip"].max(), "y range", s["delta_gamma_dft"].min(), s["delta_gamma_dft"].max())

setup_style()
fig, ax = plt.subplots(figsize=(COL_1, COL_1 * 0.95))
cols = {"L1": OKABE_ITO[5], "L2": OKABE_ITO[2], "L3": OKABE_ITO[1], "L4": OKABE_ITO[6], "U": OKABE_ITO[0]}
mk = {"L1": "o", "L2": "s", "L3": "^", "L4": "D", "U": "x"}
lo = min(s["dg_mlip"].min(), s["delta_gamma_dft"].min()) - 0.1
hi = max(s["dg_mlip"].max(), s["delta_gamma_dft"].max()) + 0.1
ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.6, ls="--", zorder=0)
for a in ("L1", "L2", "L3", "L4", "U"):
    d = s[s["arm"] == a]
    assert len(d) == 10, (a, len(d))
    ax.scatter(d["dg_mlip"], d["delta_gamma_dft"], s=14, marker=mk[a], color=cols[a], linewidths=0.8, **({} if a == "U" else {"edgecolors": "white"}),
               label=a if a != "U" else "Unconditional")
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("Δγ$_{\\mathrm{MLIP}}$ [J/m²]")
ax.set_ylabel("Δγ$_{\\mathrm{DFT}}$ [J/m²]")
ax.legend(loc="upper left", handletextpad=0.2, labelspacing=0.25, borderaxespad=0.3)
print(save_fig(fig, "F5_mlip_vs_dft", os.environ.get("FIG_OUT_DIR", "fig_out")))
