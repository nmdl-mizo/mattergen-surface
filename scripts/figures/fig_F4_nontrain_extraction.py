"""F4: 学習分割の外の配置への取り出し（設計図130 M18: 系列名を All in window / Outside model-fitting split / Outside enumeration に改め、3 系列は入れ子: All ⊇ outside split ⊇ outside enumeration）。条件あり - 無条件 の窓内率差（Newcombe 95% CI）、L3・L4。
一次データ: data/model2/confirmation/v105_gate.json
  系列 窓内全体        = G-105-H.delta_all[k]   (Delta^all_k)
  系列 学習外配置のみ  = G-105-NT.delta[k]      (Delta_k, NT and hit)
  系列 未列挙配置のみ  = s2_novel_only.delta[k] (感度 s2; 単独 verdict は FLAG。判定に使わない記述用)
数値は json から読む（図内に数値テキストは書かない）。実行: python scripts/figures/fig_F4_nontrain_extraction.py（出力先は環境変数 FIG_OUT_DIR、既定 ./fig_out）。
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # paperfig.py（スキル assets v1.1.0 のコピー）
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
