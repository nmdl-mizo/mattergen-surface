#!/usr/bin/env python3
"""rmsd_dist (+ rmsd_dist_cdf): 緩和変位RMSDの novel/非novel 2群比較（本文＋CDF版SI候補）。

物理コピー元（読み取り専用の指示済み参照元。改修）:
  make_figs_B.py（F3c部）
  make_fig_F3c2.py（CDF版）

設計図29 §3.1のとおり、旧F3cの「緩和前novel→緩和後の帰結で二分」という複雑な遷移ロジックは
採用せず、RMSD_RAW の rmsd_movable_A を NOV_POST の novel フラグ(緩和後判定)で(id,cond)結合
した単純な2群比較に簡素化する（設計図29 §3.1「RMSD_RAWのrmsd_movable_AをNOV_POSTのnovelフラグ
でid結合し2群比較」に忠実。idはcond内でのみ一意なため(id,cond)複合キーで結合する）。

出力を「本文(rmsd_dist)」「SI候補CDF(rmsd_dist_cdf)」の2ファイルに分ける
（設計図29 §3.1「RMSD分布（本文）＋CDF（SI候補）」、§4「CDFを含む場合は増える」の記載どおり）。

F4（設計図29 §3.4）: 群のnの和 == id結合に成功した行数。結合失敗行数を記録し、0でなければ
理由分類を添える。

Design reference: docs/design/29_paper_figures_graphs.md §3.1, §3.4 F4
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import OKABE_ITO, COLOR_SCHEME_NAME, COL_1

CONTENT_NAME_MAIN = "rmsd_dist"
CONTENT_NAME_CDF = "rmsd_dist_cdf"


def classify_merge_failures(rmsd_df: pd.DataFrame, nov_post_df: pd.DataFrame, unmatched: pd.DataFrame) -> dict[str, Any]:
    """結合失敗行(RMSD_RAWにあってNOV_POSTに(id,cond)一致が無い行)の理由分類。"""
    if len(unmatched) == 0:
        return {"n": 0, "by_reason": {}}
    nov_ids_only = set(nov_post_df["id"]) - set(zip(nov_post_df["id"], nov_post_df["cond"]))
    by_reason: dict[str, int] = {"cond_mismatch_same_id": 0, "id_entirely_absent": 0, "other": 0}
    nov_id_set = set(nov_post_df["id"])
    nov_pair_set = set(zip(nov_post_df["id"], nov_post_df["cond"]))
    for _, row in unmatched.iterrows():
        pair = (row["id"], row["cond"])
        if pair in nov_pair_set:
            by_reason["other"] += 1
        elif row["id"] in nov_id_set:
            by_reason["cond_mismatch_same_id"] += 1
        else:
            by_reason["id_entirely_absent"] += 1
    return {"n": int(len(unmatched)), "by_reason": by_reason}


def merge_rmsd_novelty(rmsd_df: pd.DataFrame, nov_post_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    nov_sub = nov_post_df[["id", "cond", "novel"]].drop_duplicates()
    merged = rmsd_df.merge(nov_sub, on=["id", "cond"], how="left", validate="m:1", indicator=True)
    unmatched_mask = merged["_merge"] == "left_only"
    n_merged_success = int((~unmatched_mask).sum())
    unmatched = rmsd_df.loc[unmatched_mask.to_numpy()] if unmatched_mask.any() else rmsd_df.iloc[0:0]
    reason = classify_merge_failures(rmsd_df, nov_post_df, unmatched)
    merged_success = merged.loc[~unmatched_mask].copy()
    merge_info = {
        "n_rmsd_raw": int(len(rmsd_df)),
        "n_merged_success": n_merged_success,
        "n_merge_failed": int(unmatched_mask.sum()),
        "merge_failure_reason": reason,
    }
    return merged_success, merge_info


def check_f4(merge_info: dict[str, Any], n_group_novel: int, n_group_nonnovel: int) -> dict[str, Any]:
    """F4: 群のnの和 == 結合成功行数、かつ結合失敗行数の会計が全体行数と整合すること。

    「群のnの和==結合成功行数」「結合成功+結合失敗==全体行数」の2式は、群の集計・
    結合失敗の切り分けが同一DataFrameから計算的に導出されるため、それ自体は常に
    恒等的に真になる(タウトロジー。LESSONS C12)。RMSD_RAWとNOV_POSTは設計図29 §2の
    登録データにより本来常に(id,cond)で完全1:1対応する(実測: 結合失敗0件)ため、
    本図の母集団に対しては「結合失敗行数が0であること」も検査条件に含める
    （NOV_POST側の行削除等、対応が崩れる破壊的入力を検出できるようにするため）。
    """
    sum_groups = n_group_novel + n_group_nonnovel
    conservation_ok = (sum_groups == merge_info["n_merged_success"]) and (
        merge_info["n_merged_success"] + merge_info["n_merge_failed"] == merge_info["n_rmsd_raw"]
    )
    no_merge_failures_ok = merge_info["n_merge_failed"] == 0
    ok = conservation_ok and no_merge_failures_ok
    return {
        "ok": bool(ok),
        "conservation_ok": bool(conservation_ok),
        "no_merge_failures_ok": bool(no_merge_failures_ok),
        "sum_groups": sum_groups,
        "n_merged_success": merge_info["n_merged_success"],
        "n_merge_failed": merge_info["n_merge_failed"],
    }


def _summary(values: np.ndarray) -> dict[str, Any]:
    if len(values) == 0:
        return {"n": 0, "median": None, "mean": None, "sd": None}
    return {
        "n": int(len(values)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "sd": float(np.std(values)),
    }


def compute(dfs: dict[str, Any]) -> dict[str, Any]:
    rmsd = dfs["RMSD_RAW"]
    nov_post = dfs["NOV_POST"]

    merged, merge_info = merge_rmsd_novelty(rmsd, nov_post)
    g_novel = merged.loc[merged["novel"] == True, "rmsd_movable_A"].to_numpy(dtype=float)  # noqa: E712
    g_nonnovel = merged.loc[merged["novel"] == False, "rmsd_movable_A"].to_numpy(dtype=float)  # noqa: E712

    f4 = check_f4(merge_info, len(g_novel), len(g_nonnovel))

    qs = [0.10, 0.25, 0.50, 0.75, 0.90]
    quantiles = {
        "novel": {f"p{int(q * 100):02d}": float(np.quantile(g_novel, q)) for q in qs} if len(g_novel) else {},
        "non_novel": {f"p{int(q * 100):02d}": float(np.quantile(g_nonnovel, q)) for q in qs} if len(g_nonnovel) else {},
    }

    base_numbers: dict[str, Any] = {
        "color_scheme": COLOR_SCHEME_NAME,
        "sources": {
            "RMSD_RAW": "10_evaluate/output/<gen_id>/relax_generated_summary.csv",
            "NOV_POST": "10_evaluate/stats/novelty_unique_postrelax_<gen_id>.csv (novelフラグ, (id,cond)結合)",
        },
        "merge": merge_info,
        "group_novel": _summary(g_novel),
        "group_non_novel": _summary(g_nonnovel),
    }

    numbers_main = dict(base_numbers, content_name=CONTENT_NAME_MAIN)
    numbers_cdf = dict(base_numbers, content_name=CONTENT_NAME_CDF, quantiles=quantiles)

    checks = {"F4_rmsd_merge_conservation": f4}
    plot_data = {"g_novel": g_novel, "g_nonnovel": g_nonnovel}
    return {
        "numbers": {CONTENT_NAME_MAIN: numbers_main, CONTENT_NAME_CDF: numbers_cdf},
        "checks": checks,
        "plot_data": plot_data,
    }


def draw_main(plot_data: dict[str, Any]) -> plt.Figure:
    g1 = plot_data["g_novel"]
    g2 = plot_data["g_nonnovel"]

    fig, ax = plt.subplots(figsize=(COL_1 * 1.3, COL_1))
    xmax = max(g1.max() if len(g1) else 0, g2.max() if len(g2) else 0) * 1.02
    xmax = xmax if xmax > 0 else 1.0
    bins = np.linspace(0, xmax, 40)
    ax.hist(g2, bins=bins, alpha=0.6, color=OKABE_ITO[6], label=f"non-novel (n={len(g2)})", density=True)
    ax.hist(g1, bins=bins, alpha=0.6, color=OKABE_ITO[5], label=f"novel (n={len(g1)})", density=True)
    if len(g1):
        ax.axvline(float(np.median(g1)), color=OKABE_ITO[5], ls="--", lw=1.2,
                   label=f"median(novel)={np.median(g1):.3f} A")
    if len(g2):
        ax.axvline(float(np.median(g2)), color=OKABE_ITO[6], ls="--", lw=1.2,
                   label=f"median(non-novel)={np.median(g2):.3f} A")
    ax.set_xlabel("relaxation displacement RMSD [A] (movable atoms)")
    ax.set_ylabel("density")
    ax.legend(fontsize=6)
    fig.tight_layout()
    return fig


def draw_cdf(plot_data: dict[str, Any]) -> plt.Figure:
    g1 = plot_data["g_novel"]
    g2 = plot_data["g_nonnovel"]

    def ecdf(x):
        xs = np.sort(x)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        return xs, ys

    fig, ax = plt.subplots(figsize=(COL_1 * 1.3, COL_1))
    if len(g1):
        x1, y1 = ecdf(g1)
        ax.plot(x1, y1, color=OKABE_ITO[5], lw=1.4, label=f"novel (n={len(g1)})")
        ax.axvline(float(np.median(g1)), color=OKABE_ITO[5], ls="--", lw=0.9)
    if len(g2):
        x2, y2 = ecdf(g2)
        ax.plot(x2, y2, color=OKABE_ITO[6], lw=1.4, label=f"non-novel (n={len(g2)})")
        ax.axvline(float(np.median(g2)), color=OKABE_ITO[6], ls="--", lw=0.9)
    ax.set_xlabel("relaxation displacement RMSD [A] (movable atoms)")
    ax.set_ylabel("cumulative fraction")
    ax.legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    return fig


def run(dfs: dict[str, Any]) -> dict[str, Any]:
    result = compute(dfs)
    result["figures"] = {
        CONTENT_NAME_MAIN: draw_main(result["plot_data"]),
        CONTENT_NAME_CDF: draw_cdf(result["plot_data"]),
    }
    return result
