#!/usr/bin/env python3
"""dft_parity: MACE事後緩和EPA vs DFT EPAのparity図（トラックD/healed/V、3系列1パネル）。

参照元（スタイル参照のみ。読み取り専用の指示済み参照元。データ・数値は一切参照しない）:
  make_figs_B.py（F4c部）・make_F5_parity.py

データ: `11_dft/output/<gen_id>/dft_epa_{D,healed,V}.csv` の status=="converged" 行の
EPA_mace_post(x軸) vs EPA_dft(y軸)。恒等線・±band_ev の帯を描画する。
注記のMAE(meV)/95%CI/nは `12_paper/output/dft_validation_<gen_id>.json` の
tracks.<track>.transcription をそのまま転記する（再計算・再丸め禁止。設計図29 §3.2b）。

配色は既存6内容と同じ新配色（facet色）。トラックの区別はマーカー形状で行う
（実装者判断: D=o / healed=s / V=^。設計図29 §3.2b「マーカー形状等で行う【実装者判断可】」）。

F6整合検査（各トラック点数==stats JSON n_converged、注記のMAE/CI/nがJSONとバイト同値、
structures_D行数==novelty_expected_n）は s5_figures.py 側で全モジュール計算後にまとめて
実行する（fig_dft_novel_validationの出力にも依存するため。設計図29 §3.2b）。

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
                "(tracks.<track>.transcription を転記のみ。再計算・再丸め禁止)"
            ),
        },
        "band_ev": band_ev,
        "tracks": tracks,
        "per_track": per_track,
    }
    # F6はs5_figures.py側で全モジュール横断(structures_D行数を含む)のため、
    # モジュール単体のchecksは空にする(design 29 §3.2bのF6を参照)。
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
