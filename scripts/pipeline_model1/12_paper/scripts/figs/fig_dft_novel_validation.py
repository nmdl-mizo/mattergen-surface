#!/usr/bin/env python3
"""dft_novel_validation: unique&novel構造（トラックD, 18件）のDFT検証結果。

参照元: 新規（設計図29 §3.2b「新規（小規模）」。旧スクリプトの参照・流用なし）。

データ: `12_paper/output/dft_validation_<gen_id>.json` の structures_D（18行）のみ。

【2026-08-17 r3・ユーザー裁定】parity形式で確定（dft_parity.py と同一レイアウト:
EPA_mace_post(x軸) vs EPA_dft(y軸) の散布・恒等線＋±band_ev の帯・facet色）。
対象はトラックD 18点のみ（単一トラックのためマーカー形状の区別は不要）。
DFT後 novelty 18/18 維持（novel_postdft が全行 True）は凡例タイトルに明示する。
初版の棒グラフ（delta_eVの単一軸比較）は置換した。

配色は既存6内容と同じ新配色（facet色）。

novelty_18of18_checkは本モジュール固有の検査（F6とは別。F6は
per-track点数・structures_D行数・注記のバイト同値をs5_figures.py側で横断検査する
のに対し、本検査は「structures_D全行のnovel_postdftがTrueである」という
図の主張そのものを直接検証する）。numbers.json の数値内容（by_facet_n・
delta_eV_summary_meV・novel_postdft_18_of_18 等）は初版から変更していない
（改修は描画部のみ。設計図29 §3.2b r3）。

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
            "dft_validation_json": "12_paper/output/dft_validation_<gen_id>.json (structures_D, 18行)",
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
