#!/usr/bin/env python3
"""novelty_rates: F3a(無条件生成novelty緩和前後) + F3b(条件付きターゲット別novel&unique率)。

物理コピー元（読み取り専用の指示済み参照元。改修）:
  make_figs_B.py（F3a・F3b部）

F3a: NOV_PRE/NOV_POST の cond=uncond で novel 率（緩和前後）。
F3b: NOV_POST の条件付き cond 別 novel&unique 率。
2パネル1ファイルとして実装（設計図29 §3.1「2パネルまたは2ファイル【実装者判断可】」の
うち2パネルを選択。理由: 内容名が単一(novelty_rates)であり、出力ファイル命名規約
(`<内容名>_<gen_id>.png` 等)が単一content名→単一ファイル三点セットを想定するため）。

F3（設計図29 §3.4）: 分子(novel/novel&unique件数) ≤ 分母(母集団n)、かつ分母がnumbers.json
記載の母集団定義行数と一致することを、独立な別CSV(UNCOND_PRE/POSTのcond別行数)との
突合で検証する（単一ファイル内の恒等式だけでは行削除型破壊を検出できないため。LESSONS C12）。

Design reference: docs/design/29_paper_figures_graphs.md §3.1, §3.4 F3
"""
from __future__ import annotations

from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import OKABE_ITO, COLOR_SCHEME_NAME, COL_2, all_conditional_targets, target_to_cond

CONTENT_NAME = "novelty_rates"


def _rates(df) -> dict[str, Any]:
    n = int(len(df))
    novel = int(df["novel"].sum())
    novel_unique = int((df["novel"] & df["unique"]).sum())
    return {
        "n": n,
        "novel_count": novel,
        "novel_pct": (100.0 * novel / n if n else None),
        "novel_unique_count": novel_unique,
        "novel_unique_pct": (100.0 * novel_unique / n if n else None),
    }


def check_f3(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """entries: [{"label":..., "n":..., "novel_count":..., "novel_unique_count":..., "cross_ref_n":...}]"""
    mismatches = {}
    for e in entries:
        bad = (
            e["novel_count"] > e["n"]
            or e["novel_unique_count"] > e["n"]
            or e["n"] != e["cross_ref_n"]
        )
        if bad:
            mismatches[e["label"]] = e
    return {"ok": not mismatches, "n_entries_checked": len(entries), "mismatches": mismatches}


def compute(dfs: dict[str, Any]) -> dict[str, Any]:
    nov_pre = dfs["NOV_PRE"]
    nov_post = dfs["NOV_POST"]
    uncond_pre = dfs["UNCOND_PRE"]
    post = dfs["POST"]

    pre_u = nov_pre[nov_pre["cond"] == "uncond"]
    post_u = nov_post[nov_post["cond"] == "uncond"]
    f3a_pre = _rates(pre_u)
    f3a_post = _rates(post_u)

    cross_ref_pre_u = int((uncond_pre["cond"] == "uncond").sum())
    cross_ref_post_u = int((post["cond"] == "uncond").sum())

    targets = all_conditional_targets(post)
    f3b: dict[str, Any] = {}
    f3_entries = [
        {"label": "F3a_pre_uncond", **f3a_pre, "cross_ref_n": cross_ref_pre_u},
        {"label": "F3a_post_uncond", **f3a_post, "cross_ref_n": cross_ref_post_u},
    ]
    for t in targets:
        cond = target_to_cond(t)
        sub = nov_post[nov_post["cond"] == cond]
        r = _rates(sub)
        f3b[cond] = {"target_ev": t, **r}
        cross_ref_n = int((post["cond"] == cond).sum())
        f3_entries.append({"label": f"F3b_{cond}", **r, "cross_ref_n": cross_ref_n})

    f3 = check_f3(f3_entries)

    numbers: dict[str, Any] = {
        "content_name": CONTENT_NAME,
        "color_scheme": COLOR_SCHEME_NAME,
        "sources": {
            "NOV_PRE": "10_evaluate/stats/novelty_unique_prerelax_<gen_id>.csv (cond=uncond)",
            "NOV_POST": "10_evaluate/stats/novelty_unique_postrelax_<gen_id>.csv (cond=uncond, 条件付き15ターゲット)",
            "UNCOND_PRE / POST": "cross-reference denominators (母集団行数の独立突合)",
        },
        "f3a_uncond_pre_vs_post": {"prerelax": f3a_pre, "postrelax": f3a_post,
                                    "cross_ref_n": {"pre": cross_ref_pre_u, "post": cross_ref_post_u}},
        "f3b_by_target_postrelax": f3b,
        "targets_ev": targets,
    }
    checks = {"F3_novelty_rate_bounds": f3}
    plot_data = {"f3a_pre": f3a_pre, "f3a_post": f3a_post, "targets": targets, "f3b": f3b}
    return {"numbers": numbers, "checks": checks, "plot_data": plot_data}


def draw(plot_data: dict[str, Any]) -> plt.Figure:
    f3a_pre = plot_data["f3a_pre"]
    f3a_post = plot_data["f3a_post"]
    targets = plot_data["targets"]
    f3b = plot_data["f3b"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(COL_2, COL_2 * 0.42))

    labels = ["novel", "novel & unique"]
    x = np.arange(2)
    width = 0.35
    pre_vals = [f3a_pre["novel_pct"], f3a_pre["novel_unique_pct"]]
    post_vals = [f3a_post["novel_pct"], f3a_post["novel_unique_pct"]]
    ax_a.bar(x - width / 2, pre_vals, width, label=f"pre-relax (n={f3a_pre['n']})", color=OKABE_ITO[5])
    ax_a.bar(x + width / 2, post_vals, width, label=f"post-relax (n={f3a_post['n']})", color=OKABE_ITO[6])
    for xi, v in zip(x - width / 2, pre_vals):
        ax_a.text(xi, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=6)
    for xi, v in zip(x + width / 2, post_vals):
        ax_a.text(xi, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=6)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels)
    ax_a.set_ylabel("percentage [%]")
    ax_a.set_title("(a) unconditional: pre/post-relax", fontsize=8)
    ax_a.legend(fontsize=6)

    tvals = sorted(targets)
    novel_pct = [f3b[target_to_cond(t)]["novel_pct"] for t in tvals]
    novel_unique_pct = [f3b[target_to_cond(t)]["novel_unique_pct"] for t in tvals]
    xb = np.arange(len(tvals))
    ax_b.plot(xb, novel_pct, "-o", color=OKABE_ITO[5], label="novel %")
    ax_b.plot(xb, novel_unique_pct, "-s", color=OKABE_ITO[6], label="novel & unique %")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([f"{t:.1f}" for t in tvals], rotation=45, fontsize=6)
    ax_b.set_xlabel("target EPA [eV/atom]")
    ax_b.set_ylabel("percentage [%]")
    ax_b.set_title("(b) post-relax, by target", fontsize=8)
    ax_b.legend(fontsize=6, loc="upper left")

    fig.tight_layout()
    return fig


def run(dfs: dict[str, Any]) -> dict[str, Any]:
    result = compute(dfs)
    result["figures"] = {CONTENT_NAME: draw(result["plot_data"])}
    result["numbers"] = {CONTENT_NAME: result["numbers"]}
    return result
