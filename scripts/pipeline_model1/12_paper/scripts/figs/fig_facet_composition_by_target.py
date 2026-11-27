#!/usr/bin/env python3
"""facet_composition_by_target: facet composition per conditioned target (15 targets, after relaxation).

Physical copy source (a read-only designated reference source; adapted):
  make_figs_A_epa_facet.py (F2b part)

Data: POST aggregated by groupby over cond x facet (only the 15 conditioned targets; uncond excluded).
The facet is made to raise an exception immediately for anything other than {111,100,110} in the POST loader (common.load_post),
so the population of this figure always has its facet classified (no exclusion).

F2 conservation law: for each target, the sum of the per-facet counts == the number of POST rows of that target,
and it must also agree with the number of rows of the same target in NOV_POST, an independent reference (so that destruction by deleting rows of the cond column can be detected,
a cross-check with another CSV is built in, not only an identity within a single file).

Design reference: docs/design/29_paper_figures_graphs.md §3.1, §3.4 F2
"""
from __future__ import annotations

from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import FACETS, FACET_COLOR, COLOR_SCHEME_NAME, COL_2, all_conditional_targets, target_to_cond

CONTENT_NAME = "facet_composition_by_target"


def compute_target_breakdown(post_df, targets: list[float]) -> dict[str, dict[str, int]]:
    """Aggregate {cond: {facet: n}} from POST."""
    out = {}
    for t in targets:
        cond = target_to_cond(t)
        sub = post_df[post_df["cond"] == cond]
        out[cond] = {fc: int((sub["facet"] == fc).sum()) for fc in FACETS}
    return out


def check_f2(
    counts_by_target: dict[str, dict[str, int]],
    post_n_by_target: dict[str, int],
    nov_post_n_by_target: dict[str, int],
) -> dict[str, Any]:
    mismatches = {}
    for cond, counts in counts_by_target.items():
        sum_counts = sum(counts.values())
        post_n = post_n_by_target.get(cond)
        nov_n = nov_post_n_by_target.get(cond)
        if sum_counts != post_n or post_n != nov_n:
            mismatches[cond] = {"sum_counts": sum_counts, "post_n": post_n, "nov_post_n": nov_n}
    return {"ok": not mismatches, "mismatches": mismatches, "n_targets_checked": len(counts_by_target)}


def compute(dfs: dict[str, Any]) -> dict[str, Any]:
    post = dfs["POST"]
    nov_post = dfs["NOV_POST"]
    targets = all_conditional_targets(post)

    counts_by_target = compute_target_breakdown(post, targets)
    post_n_by_target = {target_to_cond(t): int((post["cond"] == target_to_cond(t)).sum()) for t in targets}
    nov_post_n_by_target = {target_to_cond(t): int((nov_post["cond"] == target_to_cond(t)).sum()) for t in targets}

    f2 = check_f2(counts_by_target, post_n_by_target, nov_post_n_by_target)

    fractions_by_target = {
        cond: {fc: (100.0 * counts[fc] / post_n_by_target[cond] if post_n_by_target[cond] else 0.0) for fc in FACETS}
        for cond, counts in counts_by_target.items()
    }

    numbers: dict[str, Any] = {
        "content_name": CONTENT_NAME,
        "color_scheme": COLOR_SCHEME_NAME,
        "sources": {"POST": "10_evaluate/output/<gen_id>/post_relax_epa.csv (cond!=uncond)"},
        "targets_ev": targets,
        "counts_by_target": counts_by_target,
        "n_by_target": post_n_by_target,
        "fractions_pct_by_target": fractions_by_target,
    }
    checks = {"F2_facet_conservation": f2}
    plot_data = {"targets": targets, "counts_by_target": counts_by_target, "n_by_target": post_n_by_target}
    return {"numbers": numbers, "checks": checks, "plot_data": plot_data}


def draw(plot_data: dict[str, Any]) -> plt.Figure:
    targets = plot_data["targets"]
    counts_by_target = plot_data["counts_by_target"]
    n_by_target = plot_data["n_by_target"]

    fig, ax = plt.subplots(figsize=(COL_2, COL_2 * 0.65))
    x = np.arange(len(targets))
    bottoms = np.zeros(len(targets))
    for fc in FACETS:
        fracs = np.array([
            100.0 * counts_by_target[target_to_cond(t)][fc] / n_by_target[target_to_cond(t)]
            if n_by_target[target_to_cond(t)] else 0.0
            for t in targets
        ])
        ax.bar(x, fracs, bottom=bottoms, color=FACET_COLOR[fc], label=fc, width=0.7)
        bottoms += fracs

    for xi, t in zip(x, targets):
        n = n_by_target[target_to_cond(t)]
        ax.annotate(f"n={n}", (xi, 101), ha="center", fontsize=6, rotation=90, va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:.1f}" for t in targets], rotation=45)
    ax.set_ylim(0, 122)
    ax.set_ylabel("facet fraction [%]")
    ax.set_xlabel("target EPA [eV/atom]")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=len(FACETS), fontsize=7, frameon=False)
    fig.tight_layout()
    return fig


def run(dfs: dict[str, Any]) -> dict[str, Any]:
    result = compute(dfs)
    result["figures"] = {CONTENT_NAME: draw(result["plot_data"])}
    result["numbers"] = {CONTENT_NAME: result["numbers"]}
    return result
