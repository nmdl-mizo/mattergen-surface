#!/usr/bin/env python3
"""ridgeline_transition: EPA distribution ridgeline of the 4 targets of the transition region (corresponds to the main-text Fig. 2(b)).

Physical copy source (a read-only designated reference source; adapted):
  make_F2main_3tgt_prerelax.py
  _f2main_common.py

Description of the manuscript draft (transition_targets=[-4.9,-5.0,-5.1,-5.2]):
  "The upper panel stacks the distributions of the generated structures before relaxation, colour-coded by facet, on top of the overall EPA distribution of the 349 training structures (grey) ... the lower panel
  overlays, for the same targets, the distribution before relaxation (single colour) and the distribution after relaxation. In the lower panel, for visibility, the colour coding is applied
  only to the distribution after relaxation."
  -> Following the statement that the training background is a single "grey" colour, the single grey is adopted instead of the per-facet muted colours of the old script
  (the same representation as ridgeline_alltgt) (implementer's decision).

Data:
  before relaxation = UNCOND_PRE (epa_raw.csv) extracted at cond in the 4 transition-region targets. n_nonPt>0 is excluded (follows the old script).
  The facet is not in UNCOND_PRE itself, so it is joined with POST by (id,cond).
  after relaxation = POST extracted at the same 4 targets (the facet is directly in the columns; no join needed).

Design reference: docs/design/29_paper_figures_graphs.md §3.1, §3.2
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
    by_facet_dict, join_facet_from_post, stacked_density, target_to_cond,
)

CONTENT_NAME = "ridgeline_transition"
BINWIDTH = 0.01
XLIM = (-5.5, -4.5)


def _prerelax_population(uncond_pre_df, post_df, conds: list[str]) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    raw = uncond_pre_df[uncond_pre_df["cond"].isin(conds)].copy()
    n_total = int(len(raw))
    n_excl_nonpt = int((raw["n_nonPt"] > 0).sum())
    pure = raw[raw["n_nonPt"] == 0].copy()
    n_pure = int(len(pure))
    joined, n_missing_facet = join_facet_from_post(pure, post_df)
    joined_valid = joined.dropna(subset=["facet"]).copy()
    n_used = int(len(joined_valid))

    by_target: dict[str, dict[str, np.ndarray]] = {}
    per_target_meta: dict[str, Any] = {}
    for cond in conds:
        sub = joined_valid[joined_valid["cond"] == cond]
        by_target[cond] = by_facet_dict(sub, "EPA")
        per_target_meta[cond] = {"n": int(len(sub)), "n_by_facet": {fc: int(len(by_target[cond][fc])) for fc in FACETS}}

    meta = {
        "n_total_selected": n_total,
        "n_excl_nonpt_gt0": n_excl_nonpt,
        "n_pure_pt": n_pure,
        "n_missing_facet_join": n_missing_facet,
        "n_used": n_used,
        "conservation_ok": bool(n_total == n_pure + n_excl_nonpt and n_pure == n_used + n_missing_facet),
        "per_target": per_target_meta,
    }
    return meta, by_target


def _postrelax_population(post_df, conds: list[str]) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    by_target: dict[str, dict[str, np.ndarray]] = {}
    per_target_meta: dict[str, Any] = {}
    for cond in conds:
        sub = post_df[post_df["cond"] == cond]
        by_target[cond] = by_facet_dict(sub, "EPA_post")
        per_target_meta[cond] = {"n": int(len(sub)), "n_by_facet": {fc: int(len(by_target[cond][fc])) for fc in FACETS}}
    meta = {"per_target": per_target_meta}
    return meta, by_target


def compute(dfs: dict[str, Any], transition_targets: list[float]) -> dict[str, Any]:
    uncond_pre = dfs["UNCOND_PRE"]
    post = dfs["POST"]
    train = dfs["TRAIN"]

    conds = [target_to_cond(t) for t in transition_targets]

    pre_meta, pre_by_target = _prerelax_population(uncond_pre, post, conds)
    post_meta, post_by_target = _postrelax_population(post, conds)

    train_epa = train["epa_eV"].to_numpy(dtype=float)

    numbers: dict[str, Any] = {
        "content_name": CONTENT_NAME,
        "color_scheme": COLOR_SCHEME_NAME,
        "sources": {
            "UNCOND_PRE": "08_epa_raw/output/<gen_id>/epa_raw.csv (cond in transition_targets, before relaxation)",
            "POST": "10_evaluate/output/<gen_id>/post_relax_epa.csv (cond in transition_targets, after relaxation)",
            "TRAIN": "04_dataset/output/dataset.csv (background distribution)",
        },
        "xlim": list(XLIM),
        "binwidth": BINWIDTH,
        "transition_targets_ev": transition_targets,
        "n_train": int(len(train)),
        "prerelax": pre_meta,
        "postrelax": post_meta,
        "background_note": "The training distribution is shown in a single grey colour as in the manuscript description (the per-facet muted colours are not used).",
    }
    checks = {
        "population_conservation": {"ok": pre_meta["conservation_ok"]},
    }
    plot_data = {
        "conds": conds, "transition_targets": transition_targets,
        "pre_by_target": pre_by_target, "post_by_target": post_by_target,
        "train_epa": train_epa,
    }
    return {"numbers": numbers, "checks": checks, "plot_data": plot_data}


def draw(plot_data: dict[str, Any]) -> plt.Figure:
    conds = plot_data["conds"]
    transition_targets = plot_data["transition_targets"]
    pre_by_target = plot_data["pre_by_target"]
    post_by_target = plot_data["post_by_target"]
    train_epa = plot_data["train_epa"]

    bins = np.arange(XLIM[0], XLIM[1] + BINWIDTH, BINWIDTH)
    train_hist, _ = np.histogram(train_epa, bins=bins, density=True)

    n_tgt = len(transition_targets)
    n_rows = 2 * n_tgt + 1  # upper n_tgt rows + 1 separator row (hidden) + lower n_tgt rows
    height_ratios = [1.0] * n_tgt + [0.15] + [1.0] * n_tgt
    fig, axes = plt.subplots(
        n_rows, 1, figsize=(COL_2 + 0.35, 0.62 * (2 * n_tgt) + 1.4), sharex=False,
        gridspec_kw={"height_ratios": height_ratios},
    )

    spacer_ax = axes[n_tgt]
    spacer_ax.axis("off")

    upper_axes = axes[:n_tgt]
    lower_axes = axes[n_tgt + 1:]

    def _draw_train_bg(ax):
        ax.bar(bins[:-1], train_hist, width=BINWIDTH, align="edge", color="0.55",
               alpha=0.30, lw=0, zorder=1)

    # --- upper panel: before relaxation, stacked per facet (density) ---
    for i, cond in enumerate(conds):
        ax = upper_axes[i]
        _draw_train_bg(ax)
        dens = stacked_density(pre_by_target[cond], bins, BINWIDTH)
        bottom = np.zeros(len(bins) - 1)
        for fc, d in zip(FACETS, dens):
            ax.bar(bins[:-1], d, width=BINWIDTH, align="edge", bottom=bottom,
                   color=FACET_COLOR[fc], alpha=0.85, lw=0.15, edgecolor="white", zorder=3)
            bottom += d
        target = transition_targets[i]
        ax.axvline(target, color="crimson", ls="--", lw=1.1, zorder=4)
        stack_max = np.sum(dens, axis=0).max() if len(dens) else 0
        train_max = train_hist.max()
        ax.set_ylim(0, max(stack_max, train_max) * 1.2 if max(stack_max, train_max) > 0 else 1)
        ax.set_yticks([])
        n_used = sum(len(v) for v in pre_by_target[cond].values())
        ax.set_ylabel(f"target\n{target:.1f}", rotation=0, ha="right", va="center", fontsize=7)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.text(0.985, 0.85, f"n(pre)={n_used}", transform=ax.transAxes, ha="right", va="top",
                 fontsize=6, color="0.3")
        ax.set_xlim(*XLIM)
        ax.tick_params(labelbottom=(i == n_tgt - 1))

    upper_axes[0].text(0.0, 1.35, "prerelax (facet-stacked, training background in grey)",
                        transform=upper_axes[0].transAxes, fontsize=7.5, ha="left")

    # --- lower panel: before relaxation (single colour) + after relaxation (stacked per facet) ---
    for i, cond in enumerate(conds):
        ax = lower_axes[i]
        _draw_train_bg(ax)

        pre_all = np.concatenate([pre_by_target[cond][fc] for fc in FACETS]) if any(len(pre_by_target[cond][fc]) for fc in FACETS) else np.array([])
        if len(pre_all):
            pre_hist, _ = np.histogram(np.clip(pre_all, bins[0], bins[-1]), bins=bins, density=True)
        else:
            pre_hist = np.zeros(len(bins) - 1)
        ax.bar(bins[:-1], pre_hist, width=BINWIDTH, align="edge", color="0.4", alpha=0.35,
               lw=0, zorder=2, label="pre-relax" if i == 0 else None)

        dens_post = stacked_density(post_by_target[cond], bins, BINWIDTH)
        bottom = np.zeros(len(bins) - 1)
        for fc, d in zip(FACETS, dens_post):
            ax.bar(bins[:-1], d, width=BINWIDTH, align="edge", bottom=bottom,
                   color=FACET_COLOR[fc], alpha=0.85, lw=0.15, edgecolor="white", zorder=3,
                   label=(fc if i == 0 else None))
            bottom += d

        target = transition_targets[i]
        ax.axvline(target, color="crimson", ls="--", lw=1.1, zorder=4)
        post_stack_max = np.sum(dens_post, axis=0).max() if len(dens_post) else 0
        row_max = max(post_stack_max, pre_hist.max() if len(pre_hist) else 0, train_hist.max())
        ax.set_ylim(0, row_max * 1.2 if row_max > 0 else 1)
        ax.set_yticks([])
        n_post = sum(len(v) for v in post_by_target[cond].values())
        ax.set_ylabel(f"target\n{target:.1f}", rotation=0, ha="right", va="center", fontsize=7)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.text(0.985, 0.85, f"n(post)={n_post}", transform=ax.transAxes, ha="right", va="top",
                 fontsize=6, color="0.3")
        ax.set_xlim(*XLIM)
        ax.tick_params(labelbottom=(i == n_tgt - 1))

    lower_axes[0].text(0.0, 1.35, "pre-relax (grey, single colour) vs post-relax (facet-stacked)",
                        transform=lower_axes[0].transAxes, fontsize=7.5, ha="left")
    lower_axes[-1].set_xlabel("EPA [eV/atom]")

    handles = [Patch(facecolor=FACET_COLOR[fc], alpha=0.85, label=fc) for fc in FACETS]
    fig.legend(handles, FACETS, loc="upper right", ncol=len(FACETS), fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.99, 1.02), title="facet (post-relax)", title_fontsize=7)

    fig.tight_layout(rect=(0.06, 0, 1, 0.95))
    return fig


def run(dfs: dict[str, Any], transition_targets: list[float]) -> dict[str, Any]:
    result = compute(dfs, transition_targets)
    result["figures"] = {CONTENT_NAME: draw(result["plot_data"])}
    result["numbers"] = {CONTENT_NAME: result["numbers"]}
    return result
