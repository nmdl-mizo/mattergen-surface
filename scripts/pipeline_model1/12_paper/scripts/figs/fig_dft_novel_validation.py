#!/usr/bin/env python3
"""dft_novel_validation: DFT validation results of the unique&novel structures (Track D, 18 structures).

Reference: new (small-scale). No reference to or reuse of old scripts.

Data: only structures_D (18 rows) of `12_paper/output/dft_validation_<gen_id>.json`.

[Final format: parity] (same layout as dft_parity.py:
scatter of EPA_mace_post (x axis) vs EPA_dft (y axis), identity line + band of +-band_ev, facet colours).
The targets are only the 18 points of Track D (a single track, so no distinction of marker shapes is needed).
The DFT-after novelty 18/18 maintained (novel_postdft is True in all rows) is stated explicitly in the legend title.
The bar chart of the first version (single-axis comparison of delta_eV) was replaced.

The colours are the same new colours (facet colours) as the other 6 contents.

novelty_18of18_check is a check specific to this module (separate from F6. F6 cross-checks, on the s5_figures.py side,
the number of points per track, the number of rows of structures_D and the byte-equality of the annotation,
whereas this check directly verifies the claim of the figure itself, namely that "novel_postdft is True in all rows of structures_D").
The numerical content of numbers.json (by_facet_n, delta_eV_summary_meV,
novel_postdft_18_of_18 etc.) has not been changed from the first version
(only the drawing part was modified).

Design reference: docs/design/29_paper_figures_graphs.md §3.2b
"""
from __future__ import annotations

from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import FACETS, FACET_COLOR, COLOR_SCHEME_NAME, COL_1

CONTENT_NAME = "dft_novel_validation"


def check_novelty_18of18(structures_d: list[dict[str, Any]], expected_n: int) -> dict[str, Any]:
    n_total = len(structures_d)
    n_novel_true = sum(1 for r in structures_d if bool(r["novel_postdft"]))
    ok = (n_total == expected_n) and (n_novel_true == expected_n)
    return {
        "ok": bool(ok),
        "n_total": n_total,
        "n_novel_postdft_true": n_novel_true,
        "expected_n": expected_n,
    }


def compute(dft_dfs: dict[str, Any], cfg_dft: dict[str, Any]) -> dict[str, Any]:
    validation = dft_dfs["VALIDATION_JSON"]
    structures_d = validation["structures_D"]
    expected_n = int(cfg_dft["novelty_expected_n"])
    band_ev = float(cfg_dft["parity_band_ev"])

    check = check_novelty_18of18(structures_d, expected_n)

    deltas_mev = np.array([r["delta_eV"] * 1000.0 for r in structures_d], dtype=float)
    facets = np.array([r["facet"] for r in structures_d], dtype=object)
    x_mace = np.array([r["EPA_mace_post"] for r in structures_d], dtype=float)
    y_dft = np.array([r["EPA_dft"] for r in structures_d], dtype=float)

    by_facet_n = {fc: int((facets == fc).sum()) for fc in FACETS}
    summary = {
        "n": int(len(deltas_mev)),
        "mean_meV": float(np.mean(deltas_mev)) if len(deltas_mev) else None,
        "median_meV": float(np.median(deltas_mev)) if len(deltas_mev) else None,
        "sd_meV": float(np.std(deltas_mev)) if len(deltas_mev) else None,
        "max_abs_meV": float(np.max(np.abs(deltas_mev))) if len(deltas_mev) else None,
    }

    numbers: dict[str, Any] = {
        "content_name": CONTENT_NAME,
        "color_scheme": COLOR_SCHEME_NAME,
        "sources": {
            "dft_validation_json": "12_paper/output/dft_validation_<gen_id>.json (structures_D, 18 rows)",
        },
        "n_structures_D": int(len(structures_d)),
        "by_facet_n": by_facet_n,
        "delta_eV_summary_meV": summary,
        "novel_postdft_18_of_18": check,
    }
    checks = {"novelty_18of18_check": check}
    plot_data = {
        "x_mace": x_mace,
        "y_dft": y_dft,
        "facets": facets,
        "band_ev": band_ev,
        "n_total": check["n_total"],
        "n_novel_true": check["n_novel_postdft_true"],
    }
    return {"numbers": numbers, "checks": checks, "plot_data": plot_data}


def draw(plot_data: dict[str, Any]) -> plt.Figure:
    x_mace = plot_data["x_mace"]
    y_dft = plot_data["y_dft"]
    facets = plot_data["facets"]
    band_ev = plot_data["band_ev"]
    n_total = plot_data["n_total"]
    n_novel_true = plot_data["n_novel_true"]

    lo = float(min(x_mace.min(), y_dft.min())) - 0.02
    hi = float(max(x_mace.max(), y_dft.max())) + 0.02

    fig, ax = plt.subplots(figsize=(COL_1 * 1.35, COL_1 * 1.25))
    line = np.linspace(lo, hi, 2)
    ax.fill_between(
        line, line - band_ev, line + band_ev, color="0.85", zorder=1,
        label=f"±{band_ev:.2f} eV/atom",
    )
    ax.plot(line, line, color="k", lw=0.8, ls="--", zorder=2)

    for fc in FACETS:
        mask = facets == fc
        if not mask.any():
            continue
        ax.scatter(
            x_mace[mask], y_dft[mask], marker="o", s=20,
            facecolor=FACET_COLOR[fc], edgecolor="k", linewidth=0.3,
            alpha=0.9, zorder=3, label=fc,
        )

    ax.legend(
        loc="upper left", fontsize=6, frameon=False,
        title=f"novel_postdft: {n_novel_true}/{n_total}", title_fontsize=6,
    )

    ax.set_xlabel("EPA (MACE, post-relax) [eV/atom]")
    ax.set_ylabel("EPA (DFT single-point) [eV/atom]")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig


def run(dft_dfs: dict[str, Any], cfg_dft: dict[str, Any]) -> dict[str, Any]:
    result = compute(dft_dfs, cfg_dft)
    result["figures"] = {CONTENT_NAME: draw(result["plot_data"])}
    result["numbers"] = {CONTENT_NAME: result["numbers"]}
    return result
