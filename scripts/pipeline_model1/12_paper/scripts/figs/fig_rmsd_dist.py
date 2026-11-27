#!/usr/bin/env python3
"""rmsd_dist (+ rmsd_dist_cdf): two-group comparison (novel / non-novel) of the relaxation-displacement RMSD (main text + CDF version as an SI candidate).

Physical copy source (a read-only designated reference source; adapted):
  make_figs_B.py (F3c part)
  make_fig_F3c2.py (CDF version)

As in the design, the complicated transition logic of the old F3c ("split by the outcome after relaxation of the novel structures before relaxation") is not
adopted; it is simplified to a plain two-group comparison in which rmsd_movable_A of RMSD_RAW is joined by (id,cond) with the novel flag
(decision after relaxation) of NOV_POST (faithful to "join rmsd_movable_A of RMSD_RAW with the novel flag of NOV_POST by id and compare the two groups".
The id is unique only within a cond, so the composite key (id,cond) is used for the join).

The output is split into two files: "main text (rmsd_dist)" and "SI candidate CDF (rmsd_dist_cdf)"
(as described in the design: "RMSD distribution (main text) + CDF (SI candidate)"; it increases if the CDF is included).

F4: the sum of the n of the groups == the number of rows joined successfully. The number of failed joins is recorded, and if it is not 0
a classification of the reasons is attached.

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
    """Classification of the reasons of the rows with a failed join (rows present in RMSD_RAW but without an (id,cond) match in NOV_POST)."""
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
    """F4: the sum of the n of the groups == the number of rows joined successfully, and the accounting of failed joins is consistent with the total number of rows.

    The two equations "sum of n of the groups == number of rows joined successfully" and "joined + failed == total number of rows" are
    computationally derived from the same DataFrame (the aggregation of the groups and the separation of failed joins), so they are
    always trivially true by themselves (a tautology). RMSD_RAW and NOV_POST correspond completely 1:1 by (id,cond)
    in the registered data, so (measured: 0 failed joins)
    for the population of this figure, "the number of failed joins is 0" is also included as a check condition
    (so that a destructive input in which the correspondence breaks, such as deleting rows on the NOV_POST side, can be detected).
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
            "NOV_POST": "10_evaluate/stats/novelty_unique_postrelax_<gen_id>.csv (novel flag, joined by (id,cond))",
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
