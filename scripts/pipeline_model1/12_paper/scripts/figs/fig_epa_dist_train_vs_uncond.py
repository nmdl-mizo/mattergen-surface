#!/usr/bin/env python3
"""epa_dist_train_vs_uncond: overlay of the per-facet EPA distributions of the 349 training structures vs unconditional generation (before relaxation).

Physical copy source (a read-only designated reference source; adapted):
  make_F1new_uncond_prerelax.py

Policy (follows the background of the old script): the 349 training structures are structures after MACE relaxation, and MatterGen
has learned the distribution after relaxation. What should be compared with the model output itself is the generated
structures before relaxation (prerelax), so on the generation side the EPA (before relaxation) of UNCOND_PRE (08_epa_raw/epa_raw.csv, cond=uncond)
is used. The facet is not contained in UNCOND_PRE itself, so the facet of POST is
joined by (id,cond) and attached (only the registered data are used).

Population definition (follows that of the old script; stated in the numbers file as instructed):
  1) all rows with cond==uncond (1,024)
  2) exclude n_nonPt>0 (not pure Pt)
  3) join the rest with the facet of POST by (id,cond). Rows that cannot be joined (= relax/reconstruct not completed) are excluded

Design reference: docs/design/29_paper_figures_graphs.md §3.1
"""
from __future__ import annotations

from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from common import (
    FACETS, FACET_COLOR, COLOR_SCHEME_NAME, COL_2,
    by_facet_dict, join_facet_from_post, stacked_density,
    set_xticks_major_minor,
)

BINWIDTH = 0.01
XLIM = (-5.5, -4.5)
CONTENT_NAME = "epa_dist_train_vs_uncond"


def compute(dfs: dict[str, Any]) -> dict[str, Any]:
    train = dfs["TRAIN"]
    uncond_pre = dfs["UNCOND_PRE"]
    post = dfs["POST"]

    train_by_facet = by_facet_dict(train, "epa_eV")
    n_train = int(len(train))

    uncond_all = uncond_pre[uncond_pre["cond"] == "uncond"].copy()
    n_uncond_total = int(len(uncond_all))
    n_excl_nonpt = int((uncond_all["n_nonPt"] > 0).sum())
    pure = uncond_all[uncond_all["n_nonPt"] == 0].copy()
    n_pure = int(len(pure))

    joined, n_missing_facet = join_facet_from_post(pure, post)
    joined_valid = joined.dropna(subset=["facet"]).copy()
    n_used = int(len(joined_valid))

    # conservation law (a sanity check specific to the figure): n_pure == n_used + n_missing_facet
    conservation_ok = (n_pure == n_used + n_missing_facet) and (n_uncond_total == n_pure + n_excl_nonpt)

    gen_by_facet = by_facet_dict(joined_valid, "EPA")
    sum_gen_facets = sum(len(v) for v in gen_by_facet.values())
    facet_sum_ok = sum_gen_facets == n_used

    numbers: dict[str, Any] = {
        "content_name": CONTENT_NAME,
        "color_scheme": COLOR_SCHEME_NAME,
        "sources": {
            "TRAIN": "04_dataset/output/dataset.csv",
            "UNCOND_PRE": "08_epa_raw/output/<gen_id>/epa_raw.csv (cond=uncond)",
            "POST": "10_evaluate/output/<gen_id>/post_relax_epa.csv (facet join source)",
        },
        "xlim": list(XLIM),
        "binwidth": BINWIDTH,
        "train": {
            "n": n_train,
            "by_facet_n": {fc: int(len(train_by_facet[fc])) for fc in FACETS},
            "by_facet_mean": {fc: (float(np.mean(train_by_facet[fc])) if len(train_by_facet[fc]) else None) for fc in FACETS},
            "by_facet_std": {fc: (float(np.std(train_by_facet[fc])) if len(train_by_facet[fc]) else None) for fc in FACETS},
        },
        "uncond_prerelax": {
            "n_total_cond_uncond": n_uncond_total,
            "n_excl_nonpt_gt0": n_excl_nonpt,
            "n_pure_pt": n_pure,
            "n_missing_facet_join": n_missing_facet,
            "n_used": n_used,
            "by_facet_n": {fc: int(len(gen_by_facet[fc])) for fc in FACETS},
            "by_facet_mean": {fc: (float(np.mean(gen_by_facet[fc])) if len(gen_by_facet[fc]) else None) for fc in FACETS},
            "by_facet_std": {fc: (float(np.std(gen_by_facet[fc])) if len(gen_by_facet[fc]) else None) for fc in FACETS},
        },
        "population_note": (
            "population definition (follows the old script): all rows with cond=uncond -> exclude n_nonPt>0 (not pure Pt) -> "
            "exclude the rows for which the (id,cond) facet join with POST failed (relax/reconstruct not completed)."
        ),
    }

    checks = {
        "population_conservation": {
            "ok": bool(conservation_ok),
            "n_uncond_total": n_uncond_total,
            "n_excl_nonpt": n_excl_nonpt,
            "n_pure": n_pure,
            "n_missing_facet": n_missing_facet,
            "n_used": n_used,
        },
        "facet_sum_equals_n_used": {"ok": bool(facet_sum_ok), "sum_facets": sum_gen_facets, "n_used": n_used},
    }

    plot_data = {"train_by_facet": train_by_facet, "gen_by_facet": gen_by_facet,
                 "n_train": n_train, "n_used": n_used}
    return {"numbers": numbers, "checks": checks, "plot_data": plot_data}


def draw(plot_data: dict[str, Any]) -> plt.Figure:
    train_by_facet = plot_data["train_by_facet"]
    gen_by_facet = plot_data["gen_by_facet"]
    n_train = plot_data["n_train"]
    n_used = plot_data["n_used"]

    bins = np.arange(XLIM[0], XLIM[1] + BINWIDTH, BINWIDTH)

    fig, axes = plt.subplots(
        2, 1, figsize=(COL_2, 2.6), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.0]},
    )

    ax_train, ax_gen = axes

    train_density = stacked_density(train_by_facet, bins, BINWIDTH)
    bottom = np.zeros(len(bins) - 1)
    for fc, dens in zip(FACETS, train_density):
        ax_train.bar(bins[:-1], dens, width=BINWIDTH, align="edge", bottom=bottom,
                      color=FACET_COLOR[fc], alpha=0.55, lw=0.15, edgecolor="white", zorder=3)
        bottom += dens
    train_stack_max = np.sum(train_density, axis=0).max() if len(train_density) else 0

    gen_density = stacked_density(gen_by_facet, bins, BINWIDTH)
    bottom = np.zeros(len(bins) - 1)
    for fc, dens in zip(FACETS, gen_density):
        ax_gen.bar(bins[:-1], dens, width=BINWIDTH, align="edge", bottom=bottom,
                   color=FACET_COLOR[fc], alpha=0.85, lw=0.15, edgecolor="white", zorder=3)
        bottom += dens
    gen_stack_max = np.sum(gen_density, axis=0).max() if len(gen_density) else 0

    ax_train.set_ylim(0, train_stack_max * 1.15 if train_stack_max > 0 else 1)
    ax_gen.set_ylim(0, gen_stack_max * 1.15 if gen_stack_max > 0 else 1)
    ax_train.set_xlim(*XLIM)

    for ax in (ax_train, ax_gen):
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    ax_train.text(0.99, 0.85, f"n={n_train}", transform=ax_train.transAxes, ha="right", va="top",
                  fontsize=6.5, color="0.2")
    ax_train.tick_params(labelbottom=False)
    set_xticks_major_minor(ax_train)
    ax_gen.text(0.99, 0.85, f"n={n_used}", transform=ax_gen.transAxes, ha="right", va="top",
                fontsize=6.5, color="0.2")
    set_xticks_major_minor(ax_gen)

    for ax, lab in zip((ax_train, ax_gen), ("training", "unconditional\n(pre-relax)")):
        ax.text(-0.058, 0.5, lab, transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=7.0)
    fig.text(0.006, 0.5, "density", rotation=90, va="center", ha="left", fontsize=7.5)

    ax_gen.set_xlabel("EPA [eV/atom]")

    handles = [Patch(facecolor=FACET_COLOR[fc], alpha=0.85, label=fc) for fc in FACETS]
    fig.legend(handles, FACETS, loc="upper right", ncol=len(FACETS), fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.99, 1.10), title="facet", title_fontsize=7.5)

    fig.tight_layout(rect=(0.062, 0, 1, 0.90))
    return fig


def run(dfs: dict[str, Any]) -> dict[str, Any]:
    result = compute(dfs)
    result["figures"] = {CONTENT_NAME: draw(result["plot_data"])}
    result["numbers"] = {CONTENT_NAME: result["numbers"]}
    return result
