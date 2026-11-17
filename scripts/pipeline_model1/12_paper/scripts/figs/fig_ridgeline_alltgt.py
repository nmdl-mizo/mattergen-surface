#!/usr/bin/env python3
"""ridgeline_alltgt: 全15条件付きターゲットのEPA分布 ridgeline（SI候補、緩和後）。

物理コピー元（読み取り専用の指示済み参照元。改修）:
  make_F2new_ridgeline_prerelax.py

設計図29 §3.1データ源: POST（EPA_post を cond 別に分布化）。旧スクリプトは緩和前(prerelax)
データを用いたが、設計図29 §3.2の指示（現行POST=緩和後を使う）に従いEPA_postへ差し替えた。
facetはPOST自身に含まれる列をそのまま使う（結合不要）。

レイアウトは旧スクリプトのridge-plot方式（各ターゲット段でfacet別積み上げ、段ごとに
ピーク高さ=1へ正規化、学習349構造の全体分布(灰色、ピーク正規化)を背景に、ターゲット値を
赤破線で表示）を踏襲する。

Design reference: docs/design/29_paper_figures_graphs.md §3.1
"""
from __future__ import annotations

from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import FACETS, FACET_COLOR, COLOR_SCHEME_NAME, COL_2, all_conditional_targets, target_to_cond

CONTENT_NAME = "ridgeline_alltgt"
BINWIDTH = 0.01
XLIM = (-5.9, -4.1)


def compute(dfs: dict[str, Any]) -> dict[str, Any]:
    post = dfs["POST"]
    train = dfs["TRAIN"]
    targets = all_conditional_targets(post)

    bins = np.arange(XLIM[0], XLIM[1] + BINWIDTH, BINWIDTH)

    per_target = {}
    for t in targets:
        cond = target_to_cond(t)
        sub = post[post["cond"] == cond]
        n_by_facet = {fc: int((sub["facet"] == fc).sum()) for fc in FACETS}
        n_total = sum(n_by_facet.values())
        median_all = float(sub["EPA_post"].median()) if n_total else None
        per_target[cond] = {
            "target_ev": t, "n": n_total, "n_by_facet": n_by_facet, "median_epa_post": median_all,
        }

    train_epa = train["epa_eV"].to_numpy(dtype=float)

    numbers: dict[str, Any] = {
        "content_name": CONTENT_NAME,
        "color_scheme": COLOR_SCHEME_NAME,
        "sources": {
            "POST": "10_evaluate/output/<gen_id>/post_relax_epa.csv (cond!=uncond, 全15ターゲット)",
            "TRAIN": "04_dataset/output/dataset.csv (背景分布)",
        },
        "xlim": list(XLIM),
        "binwidth": BINWIDTH,
        "targets_ev": targets,
        "n_train": int(len(train)),
        "per_target": per_target,
        "note": "各段はピーク高さ1へ正規化した表示(density推定ではない)。旧スクリプトの表示方式を踏襲。",
    }
    checks = {
        "facet_sum_equals_target_n": {
            "ok": all(sum(v["n_by_facet"].values()) == v["n"] for v in per_target.values()),
        }
    }
    plot_data = {"targets": targets, "post": post, "train_epa": train_epa}
    return {"numbers": numbers, "checks": checks, "plot_data": plot_data}


def draw(plot_data: dict[str, Any]) -> plt.Figure:
    targets = plot_data["targets"]
    post = plot_data["post"]
    train_epa = plot_data["train_epa"]

    bins = np.arange(XLIM[0], XLIM[1] + BINWIDTH, BINWIDTH)
    train_hist, _ = np.histogram(train_epa, bins=bins, density=True)
    train_hist_norm = train_hist / train_hist.max() if train_hist.max() > 0 else train_hist

    targets_sorted = sorted(targets, reverse=True)  # 浅い側(-4.3)が上段
    n_row = len(targets_sorted)

    fig, axes = plt.subplots(n_row, 1, figsize=(COL_2, 0.42 * n_row + 0.5), sharex=True)

    for i, t in enumerate(targets_sorted):
        ax = axes[i]
        ax.bar(bins[:-1], train_hist_norm, width=BINWIDTH, align="edge", color="0.55",
               alpha=0.35, lw=0, zorder=1, label="training" if i == 0 else None)

        cond = target_to_cond(t)
        sub = post[post["cond"] == cond]
        counts_per_facet = [
            np.histogram(np.clip(sub.loc[sub["facet"] == fc, "EPA_post"].to_numpy(dtype=float), bins[0], bins[-1]), bins=bins)[0]
            for fc in FACETS
        ]
        stacked_total = np.sum(counts_per_facet, axis=0)
        scale = stacked_total.max() if stacked_total.max() > 0 else 1.0
        bottom = np.zeros(len(bins) - 1)
        for fc, counts in zip(FACETS, counts_per_facet):
            heights = counts / scale
            ax.bar(bins[:-1], heights, width=BINWIDTH, align="edge", bottom=bottom,
                   color=FACET_COLOR[fc], alpha=0.85, lw=0.2, edgecolor="white", zorder=3,
                   label=fc if i == 0 else None)
            bottom += heights

        ax.axvline(t, color="crimson", ls="--", lw=1.0, zorder=4)
        ax.set_ylim(0, 1.15)
        ax.set_yticks([])
        ax.set_ylabel(f"{t:.1f}", rotation=0, ha="right", va="center", fontsize=7)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.text(0.985, 0.82, f"n={int(len(sub))}", transform=ax.transAxes, ha="right", va="top",
                 fontsize=6, color="0.3")

    axes[-1].set_xlabel("EPA [eV/atom]")
    axes[-1].set_xlim(*XLIM)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), fontsize=7,
               frameon=False, bbox_to_anchor=(0.995, 1.03))
    fig.tight_layout()
    return fig


def run(dfs: dict[str, Any]) -> dict[str, Any]:
    result = compute(dfs)
    result["figures"] = {CONTENT_NAME: draw(result["plot_data"])}
    result["numbers"] = {CONTENT_NAME: result["numbers"]}
    return result
