#!/usr/bin/env python3
"""dft_parity: parity figure of MACE post-relaxation EPA vs DFT EPA (Track D/healed/V, 3 series in one panel).

Reference (style reference only. A read-only designated reference source. Data and numbers are not referenced at all):
  make_figs_B.py (F4c part), make_F5_parity.py

Data: the rows with status=="converged" of `11_dft/output/<gen_id>/dft_epa_{D,healed,V}.csv`,
EPA_mace_post (x axis) vs EPA_dft (y axis). The identity line and the band of +-band_ev are drawn.
The MAE (meV) / 95% CI / n of the annotation are transcribed as they are from tracks.<track>.transcription of
`12_paper/output/dft_validation_<gen_id>.json` (no recomputation or re-rounding).

The colours are the same new colours (facet colours) as the other 6 contents. Tracks are distinguished by marker shapes
(implementer's decision: D=o / healed=s / V=^).

The F6 consistency check (the number of points per track == n_converged of the stats JSON, the MAE/CI/n of the annotation byte-equal to the JSON,
the number of rows of structures_D == novelty_expected_n) is run together on the s5_figures.py side after all
modules have been computed (because it also depends on the output of fig_dft_novel_validation).

Design reference: docs/design/29_paper_figures_graphs.md §3.2b
"""
from __future__ import annotations

from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import FACETS, FACET_COLOR, COLOR_SCHEME_NAME, COL_1

CONTENT_NAME = "dft_parity"
TRACK_MARKER = {"D": "o", "healed": "s", "V": "^"}


def compute(dft_dfs: dict[str, Any], cfg_dft: dict[str, Any]) -> dict[str, Any]:
    tracks = list(cfg_dft["tracks"])
    validation = dft_dfs["VALIDATION_JSON"]
    band_ev = float(cfg_dft["parity_band_ev"])

    per_track: dict[str, Any] = {}
    plot_points: dict[str, Any] = {}
    for t in tracks:
        df = dft_dfs[t]
        adopted = df[df["status"] == "converged"].copy()
        transcription = validation["tracks"][t]["transcription"]
        annotation = {
            "n_converged": int(transcription["n_converged"]),
            "mae_eV": transcription["mae_eV"],
            "mae_eV_ci95": list(transcription["mae_eV_ci95"]),
            "mae_meV": transcription["mae_meV"],
        }
        per_track[t] = {
            "marker": TRACK_MARKER[t],
            "n_points": int(len(adopted)),
            "annotation": annotation,
        }
        plot_points[t] = {
            "x_mace": adopted["EPA_mace_post"].to_numpy(dtype=float),
            "y_dft": adopted["EPA_dft"].to_numpy(dtype=float),
            "facet": adopted["facet"].to_numpy(dtype=object),
        }

    numbers: dict[str, Any] = {
        "content_name": CONTENT_NAME,
        "color_scheme": COLOR_SCHEME_NAME,
        "sources": {
            "dft_epa_<track>": "11_dft/output/<gen_id>/dft_epa_{D,healed,V}.csv (status==converged)",
            "dft_validation_json": (
                "12_paper/output/dft_validation_<gen_id>.json "
                "(tracks.<track>.transcription is only transcribed. No recomputation or re-rounding)"
            ),
        },
        "band_ev": band_ev,
        "tracks": tracks,
        "per_track": per_track,
    }
    # F6 is cross-module on the s5_figures.py side (including the number of rows of structures_D), so
    # the checks of a single module are left empty (see F6).
    checks: dict[str, Any] = {}
    plot_data = {"points": plot_points, "band_ev": band_ev, "tracks": tracks}
    return {"numbers": numbers, "checks": checks, "plot_data": plot_data}


def draw(plot_data: dict[str, Any]) -> plt.Figure:
    points = plot_data["points"]
    band_ev = plot_data["band_ev"]
    tracks = plot_data["tracks"]

    all_x = np.concatenate([points[t]["x_mace"] for t in tracks])
    all_y = np.concatenate([points[t]["y_dft"] for t in tracks])
    lo = float(min(all_x.min(), all_y.min())) - 0.02
    hi = float(max(all_x.max(), all_y.max())) + 0.02

    fig, ax = plt.subplots(figsize=(COL_1 * 1.35, COL_1 * 1.25))
    line = np.linspace(lo, hi, 2)
    ax.fill_between(
        line, line - band_ev, line + band_ev, color="0.85", zorder=1,
        label=f"±{band_ev:.2f} eV/atom",
    )
    ax.plot(line, line, color="k", lw=0.8, ls="--", zorder=2)

    facet_labeled: set[str] = set()
    for t in tracks:
        p = points[t]
        for fc in FACETS:
            mask = p["facet"] == fc
            if not mask.any():
                continue
            label = fc if fc not in facet_labeled else None
            ax.scatter(
                p["x_mace"][mask], p["y_dft"][mask], marker=TRACK_MARKER[t],
                s=16, facecolor=FACET_COLOR[fc], edgecolor="k", linewidth=0.3,
                alpha=0.9, zorder=3, label=label,
            )
            facet_labeled.add(fc)

    facet_legend = ax.legend(loc="upper left", fontsize=6, frameon=False)
    ax.add_artist(facet_legend)
    track_handles = [
        Line2D(
            [0], [0], marker=TRACK_MARKER[t], color="none", markerfacecolor="0.6",
            markeredgecolor="k", markersize=5, label=f"track {t}",
        )
        for t in tracks
    ]
    ax.legend(handles=track_handles, loc="lower right", fontsize=6, frameon=False)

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
