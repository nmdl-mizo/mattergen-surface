#!/usr/bin/env python3
"""Stage 12 (12_paper) substage s6: Fig.4(b) 代表構造指標とトラック別内訳の正本化。

`manuscript/draft_v4.md` の L174・L186・L188 が必要とする数値
（トラックD代表3構造の指標・トラックD/healedの facet・target 内訳）を
`12_paper` の出力として正本化する。転記と算術（差・絶対値・順位・分位点）のみを
行い、EPA・RMSD の再計算はしない（設計図32 §7）。

同時に、本文（draft_v4.md）に既に書かれている内訳の数値を実測で検算する
（整合検査 I7a〜I7d。不一致は FAIL として報告するのみで、yaml・スクリプト・
本文のいずれも書き換えない。設計図32 §7 / 9-3）。

整合検査 I1〜I10（設計図32 §3.3・§9-1）を全実行し、1つでも FAIL なら出力を
一切書かず exit code 1 にする（STEP 11）。

Design reference: docs/design/32_paper_s6_fig4b_and_breakdowns.md §3, §4, §5, §9
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

KEY = ["id", "cond", "facet"]


# ---------------------------------------------------------------------------
# 入力パス構成（設計図32 §2の表のとおり。gen_id を埋め込んで構成）
#
# gen_id に絶対パス文字列を渡すと pathlib の `/` 演算子の仕様により
# `project_root / "11_dft" / "output" / gen_id` は gen_id 側で完全に置き換わる
# （C12 probe で tmp/s6_probe/ 配下の破壊コピーを指すために利用する。
# 正常系では gen_id は常に相対的な識別子文字列であり本番挙動に影響しない）。
# ---------------------------------------------------------------------------


def data_paths(gen_id: str, project_root: Path = PROJECT_ROOT) -> dict[str, Path]:
    return {
        "TA": project_root / "11_dft" / "output" / gen_id / "track_assignment.csv",
        "DFT": project_root / "11_dft" / "output" / gen_id / "dft_epa_D.csv",
        "RLX": project_root / "10_evaluate" / "output" / gen_id / "relax_generated_summary.csv",
    }


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"ERROR: 入力が存在しない: {path}")
    return pd.read_csv(path, dtype={"facet": str})


# ---------------------------------------------------------------------------
# 型変換ヘルパ（numpy -> python native, NaN -> None。JSON化のため）
# ---------------------------------------------------------------------------


def _native(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return None if pd.isna(v) else float(v)
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, str):
        return v
    if pd.isna(v):
        return None
    return v


def _native_rank(v: Any) -> Any:
    """rank列(float。NaNなしなら整数値)をJSON化する。NaNはNoneに落とす。"""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return int(round(float(v)))


# ---------------------------------------------------------------------------
# tie 検出（I8。同順位が発生した場合はFAILにせずtie_countとして記録する）
# ---------------------------------------------------------------------------


def _tie_info(rank_series: pd.Series) -> dict[str, Any]:
    if rank_series.isna().any():
        return {"n_tie_groups": None, "n_tied_rows": None, "note": "rank列にNaNを含む(上流欠損)"}
    vc = rank_series.value_counts()
    tie_groups = vc[vc > 1]
    return {
        "n_tie_groups": int(len(tie_groups)),
        "n_tied_rows": int(tie_groups.sum()) if len(tie_groups) else 0,
        "tie_rank_values": sorted(int(x) for x in tie_groups.index.tolist()),
    }


def _rank_in_range(rank_series: pd.Series, n: int) -> bool:
    if rank_series.isna().any():
        return False
    return bool(rank_series.between(1, n).all())


# ---------------------------------------------------------------------------
# on-target 誤差の算出関数（STEP 5 の指標算出とSTEP 10 の退化ケース検算が
# 同一の関数を呼ぶ。C12 probe P9 で本関数の中身のみを改変し I10 が原理どおり
# FAIL することを実証する対象。設計図32 §3.2 STEP10「同じ算出関数で再計算」）
# ---------------------------------------------------------------------------


def compute_ontarget_abs_err(epa_dft: pd.Series, epa_target: pd.Series) -> pd.Series:
    return (epa_dft - epa_target).abs()


# ---------------------------------------------------------------------------
# summary md
# ---------------------------------------------------------------------------


def _write_summary_md(
    path: Path,
    gen_id: str,
    cfg: dict[str, Any],
    representatives: list[dict[str, Any]],
    quantiles: dict[str, Any],
    d_facet: dict[str, int],
    d_target: dict[str, int],
    healed_facet: dict[str, int],
    healed_all_at_target: dict[str, Any],
    checks: dict[str, Any],
) -> None:
    dec = int(cfg["report_decimals_ev"])
    lines: list[str] = []
    lines.append(f"# Fig.4(b) 代表構造・トラック別内訳 summary（{gen_id}）")
    lines.append("")
    lines.append(
        "設計図32（12_paper substage s6）。転記と算術（差・絶対値・順位・分位点）のみ。"
        "EPA・RMSDの再計算は行わない。"
    )
    lines.append("")
    lines.append("## 代表3構造（トラックD, n=18）")
    lines.append("")
    lines.append(
        "| role | id | epa_target | facet | EPA_dft | EPA_mace_post | delta_eV | "
        "ontarget_abs_err_eV | rmsd_movable_A | rank_rmsd | rank_ontarget | status |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in representatives:
        if "error" in r:
            lines.append(f"| {r['role']} | {r['id']} | (I4 FAIL: {r['error']}) | | | | | | | | | |")
            continue
        lines.append(
            f"| {r['role']} | {r['id']} | {r['epa_target']:.1f} | {r['facet']} | "
            f"{r['EPA_dft']:.{dec}f} | {r['EPA_mace_post']:.{dec}f} | {r['delta_eV']:.{dec}f} | "
            f"{r['ontarget_abs_err_eV']:.{dec}f} | {r['rmsd_movable_A']:.{dec}f} | "
            f"{r['rank_rmsd']} | {r['rank_ontarget']} | {r['status']} |"
        )
    lines.append("")
    lines.append("## 18件の分位点（min/q25/median/q75/max）")
    lines.append("")
    lines.append("| 指標 | min | q25 | median | q75 | max |")
    lines.append("|---|---|---|---|---|---|")
    for label, key in (("rmsd_movable_A", "rmsd_movable_A"), ("ontarget_abs_err_eV", "ontarget_abs_err_eV")):
        vals = quantiles[key]
        cells = " | ".join(
            "N/A" if v is None else f"{v:.{dec}f}" for v in vals
        )
        lines.append(f"| {label} | {cells} |")
    lines.append("")
    lines.append("## トラック別内訳")
    lines.append("")
    lines.append("### D (n=18) facet別")
    lines.append("")
    lines.append("| facet | n |")
    lines.append("|---|---|")
    for f, n in sorted(d_facet.items()):
        lines.append(f"| {f} | {n} |")
    lines.append("")
    lines.append("### D (n=18) target別")
    lines.append("")
    lines.append("| target | n |")
    lines.append("|---|---|")
    for t, n in sorted(d_target.items(), key=lambda kv: float(kv[0])):
        lines.append(f"| {t} | {n} |")
    lines.append("")
    lines.append("### healed (n=19) facet別")
    lines.append("")
    lines.append("| facet | n |")
    lines.append("|---|---|")
    for f, n in sorted(healed_facet.items()):
        lines.append(f"| {f} | {n} |")
    lines.append("")
    lines.append(
        f"### target={healed_all_at_target['target']} の全件healed: "
        f"n={healed_all_at_target['n']}, all_healed={healed_all_at_target['all_healed']}"
    )
    lines.append("")
    lines.append("## 整合検査 I1〜I10")
    lines.append("")
    lines.append("| check | ok |")
    lines.append("|---|---|")
    for k in checks:
        lines.append(f"| {k} | {checks[k]['ok']} |")
    lines.append("")
    lines.append(
        "## 詳細数値は同ディレクトリの "
        f"fig4b_representatives_{gen_id}.json / track_breakdowns_{gen_id}.json を参照。"
    )
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# エントリポイント
# ---------------------------------------------------------------------------


def run(config: dict[str, Any]) -> None:
    # STEP 1
    cfg = config["paper"]["s6_fig4b_and_breakdowns"]
    canonical_gen_id = config["paper"]["canonical_gen_id"]
    if cfg["gen_id"] != canonical_gen_id:
        sys.exit(
            f"ERROR: paper.s6_fig4b_and_breakdowns.gen_id({cfg['gen_id']}) != "
            f"paper.canonical_gen_id({canonical_gen_id})"
        )
    gen_id = cfg["gen_id"]

    # STEP 2
    paths = data_paths(gen_id)
    TA = _load_csv(paths["TA"])
    DFT = _load_csv(paths["DFT"])
    RLX = _load_csv(paths["RLX"])

    checks: dict[str, Any] = {}

    # STEP 3
    D = TA[TA["track"] == "D"].copy()
    HE = TA[TA["track"] == "healed"].copy()
    i1_ok = (len(D) == cfg["expected_n"]["D"]) and (len(HE) == cfg["expected_n"]["healed"])
    checks["I1"] = {
        "ok": bool(i1_ok),
        "observed": {"D": int(len(D)), "healed": int(len(HE))},
        "expected": {"D": int(cfg["expected_n"]["D"]), "healed": int(cfg["expected_n"]["healed"])},
    }

    # STEP 4 (join)
    n_dup = int(D.duplicated(subset=KEY).sum())
    checks["I6a"] = {"ok": bool(n_dup == 0), "n_duplicated_in_D": n_dup}

    Dj = D.merge(RLX[KEY + ["rmsd_movable_A"]], on=KEY, how="left", validate="one_to_one")
    n_missing_rmsd = int(Dj["rmsd_movable_A"].isna().sum())
    checks["I6b"] = {"ok": bool(n_missing_rmsd == 0), "n_missing_rmsd": n_missing_rmsd}

    Dj = Dj.merge(
        DFT[KEY + ["EPA_dft", "EPA_mace_post", "delta_eV", "status", "max_force_eVA", "n_ionic"]],
        on=KEY,
        how="left",
        validate="one_to_one",
    )
    n_missing_epa = int(Dj["EPA_dft"].isna().sum())
    checks["I5a"] = {"ok": bool(n_missing_epa == 0), "n_missing_EPA_dft": n_missing_epa}
    n_not_converged = int((Dj["status"] != "converged").sum())
    checks["I5b"] = {"ok": bool(n_not_converged == 0), "n_not_converged": n_not_converged}

    # STEP 5 (指標算出。転記と算術のみ)
    Dj["ontarget_abs_err_eV"] = compute_ontarget_abs_err(Dj["EPA_dft"], Dj["epa_target"])
    rank_method = cfg["rank_method"]
    Dj["rank_rmsd"] = Dj["rmsd_movable_A"].rank(method=rank_method, ascending=True)
    Dj["rank_ontarget"] = Dj["ontarget_abs_err_eV"].rank(method=rank_method, ascending=True)

    n_d = len(Dj)
    q = [0.0, 0.25, 0.5, 0.75, 1.0]
    qm = cfg["quantile_method"]
    quantiles_rmsd = np.quantile(Dj["rmsd_movable_A"].to_numpy(dtype=float), q, method=qm)
    quantiles_ontarget = np.quantile(Dj["ontarget_abs_err_eV"].to_numpy(dtype=float), q, method=qm)

    i8_ok = _rank_in_range(Dj["rank_rmsd"], n_d) and _rank_in_range(Dj["rank_ontarget"], n_d)
    checks["I8"] = {
        "ok": bool(i8_ok),
        "n": int(n_d),
        "tie_rmsd": _tie_info(Dj["rank_rmsd"]),
        "tie_ontarget": _tie_info(Dj["rank_ontarget"]),
    }

    # STEP 6 (代表3構造)
    representatives_out: list[dict[str, Any]] = []
    i4_per_rep: dict[str, Any] = {}
    for rep in cfg["representatives"]:
        mask = (
            (Dj["id"] == rep["id"])
            & (np.isclose(Dj["epa_target"], rep["epa_target"], atol=1e-9))
            & (Dj["facet"] == str(rep["facet"]))
        )
        matched = Dj[mask]
        n_matched = int(len(matched))
        i4_per_rep[f"{rep['id']}|{rep['epa_target']}|{rep['facet']}"] = {
            "ok": n_matched == 1,
            "n_matched": n_matched,
            "role": rep["role"],
        }
        if n_matched == 1:
            r = matched.iloc[0]
            representatives_out.append(
                {
                    "id": str(r["id"]),
                    "role": rep["role"],
                    "epa_target": _native(r["epa_target"]),
                    "facet": str(r["facet"]),
                    "EPA_dft": _native(r["EPA_dft"]),
                    "EPA_mace_post": _native(r["EPA_mace_post"]),
                    "delta_eV": _native(r["delta_eV"]),
                    "ontarget_abs_err_eV": _native(r["ontarget_abs_err_eV"]),
                    "rmsd_movable_A": _native(r["rmsd_movable_A"]),
                    "rank_rmsd": _native_rank(r["rank_rmsd"]),
                    "rank_ontarget": _native_rank(r["rank_ontarget"]),
                    "status": _native(r["status"]),
                    "max_force_eVA": _native(r["max_force_eVA"]),
                    "n_ionic": _native(r["n_ionic"]),
                }
            )
        else:
            representatives_out.append(
                {
                    "id": rep["id"],
                    "role": rep["role"],
                    "error": f"matched {n_matched} row(s) (expected 1)",
                }
            )
    i4_ok = all(v["ok"] for v in i4_per_rep.values())
    checks["I4"] = {"ok": bool(i4_ok), "per_representative": i4_per_rep}

    # STEP 7 (内訳算出)
    d_facet = {str(k): int(v) for k, v in D["facet"].value_counts().to_dict().items()}
    d_target = {f"{k:.1f}": int(v) for k, v in D["epa_target"].value_counts().to_dict().items()}
    healed_facet = {str(k): int(v) for k, v in HE["facet"].value_counts().to_dict().items()}
    at_t = TA[np.isclose(TA["epa_target"], cfg["manuscript_check"]["healed_all_at_target"], atol=1e-9)]
    healed_all_at_target_ok = bool(
        len(at_t) == cfg["manuscript_check"]["healed_all_at_target_n"]
        and (at_t["track"] == "healed").all()
    )
    healed_all_at_target = {
        "target": cfg["manuscript_check"]["healed_all_at_target"],
        "n": int(len(at_t)),
        "all_healed": bool((at_t["track"] == "healed").all()) if len(at_t) else False,
    }

    # STEP 8 (保存則)
    i2_ok = (sum(d_facet.values()) == len(D)) and (sum(healed_facet.values()) == len(HE))
    checks["I2"] = {
        "ok": bool(i2_ok),
        "sum_d_facet": sum(d_facet.values()),
        "len_D": int(len(D)),
        "sum_healed_facet": sum(healed_facet.values()),
        "len_HE": int(len(HE)),
    }
    i3_ok = sum(d_target.values()) == len(D)
    checks["I3"] = {"ok": bool(i3_ok), "sum_d_target": sum(d_target.values()), "len_D": int(len(D))}

    # STEP 9 (本文突合)
    mc = cfg["manuscript_check"]
    checks["I7a"] = {"ok": bool(d_facet == mc["d_facet"]), "observed": d_facet, "expected": mc["d_facet"]}
    checks["I7b"] = {"ok": bool(d_target == mc["d_target"]), "observed": d_target, "expected": mc["d_target"]}
    checks["I7c"] = {
        "ok": bool(healed_facet == mc["healed_facet"]),
        "observed": healed_facet,
        "expected": mc["healed_facet"],
    }
    checks["I7d"] = {
        "ok": bool(healed_all_at_target_ok),
        "observed": healed_all_at_target,
        "expected": {
            "healed_all_at_target": mc["healed_all_at_target"],
            "healed_all_at_target_n": mc["healed_all_at_target_n"],
        },
    }

    # STEP 10 (退化ケース検算。合成入力Dz(EPA_dft=epa_target厳密代入)で、
    # STEP5と同じ算出関数 compute_ontarget_abs_err を呼び ontarget_abs_err_eV が全件厳密0.0)
    Dz = Dj.copy()
    Dz["EPA_dft"] = Dz["epa_target"]
    degenerate_err = compute_ontarget_abs_err(Dz["EPA_dft"], Dz["epa_target"])
    i10_ok = bool((degenerate_err == 0.0).all())
    checks["I10"] = {
        "ok": i10_ok,
        "n_checked": int(len(degenerate_err)),
        "max_abs_err": float(degenerate_err.max()) if len(degenerate_err) else None,
    }

    print("=== 入力実測確認 ===")
    print(f"  D(track=D): n={len(D)}  healed(track=healed): n={len(HE)}")
    print("=== 整合検査 I1〜I10 ===")
    for k, v in checks.items():
        print(f"  {k}: ok={v['ok']}")

    # STEP 11 (全PASSのときのみ出力を書く)
    all_ok = all(v["ok"] for v in checks.values())
    if not all_ok:
        fails = [k for k, v in checks.items() if not v["ok"]]
        print(f"=== FAIL: {fails} ===", file=sys.stderr)
        for k in fails:
            print(f"  {k}: {json.dumps(checks[k], ensure_ascii=False, default=str)}", file=sys.stderr)
        sys.exit(f"ERROR: checks not all PASS: {fails}")

    quantiles = {
        "q": q,
        "rmsd_movable_A": [_native(v) for v in quantiles_rmsd],
        "ontarget_abs_err_eV": [_native(v) for v in quantiles_ontarget],
    }

    meta = {
        "gen_id": gen_id,
        "design_ref": "docs/design/32_paper_s6_fig4b_and_breakdowns.md",
        "scope_note": "転記と算術のみ。EPA・RMSDの再計算は行わない",
    }
    sources = [
        {"path": f"11_dft/output/{gen_id}/track_assignment.csv", "use": "トラック分割・facet/target内訳"},
        {
            "path": f"11_dft/output/{gen_id}/dft_epa_D.csv",
            "use": "EPA_dft・EPA_mace_post・delta_eV・status・max_force_eVA・n_ionic",
        },
        {"path": f"10_evaluate/output/{gen_id}/relax_generated_summary.csv", "use": "rmsd_movable_A"},
    ]

    output_dir = PROJECT_ROOT / "12_paper" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    fig4b_result = {
        "meta": meta,
        "sources": sources,
        "checks": checks,
        "representatives": representatives_out,
        "n_d": int(n_d),
        "quantiles": quantiles,
    }
    fig4b_path = output_dir / f"fig4b_representatives_{gen_id}.json"
    with open(fig4b_path, "w", encoding="utf-8") as f:
        json.dump(fig4b_result, f, indent=2, ensure_ascii=False)
    print(f"Wrote {fig4b_path}")

    breakdowns_result = {
        "meta": meta,
        "sources": sources,
        "checks": checks,
        "d_facet": d_facet,
        "d_target": d_target,
        "healed_facet": healed_facet,
        "healed_all_at_target": healed_all_at_target,
        "manuscript_check": mc,
    }
    breakdowns_path = output_dir / f"track_breakdowns_{gen_id}.json"
    with open(breakdowns_path, "w", encoding="utf-8") as f:
        json.dump(breakdowns_result, f, indent=2, ensure_ascii=False)
    print(f"Wrote {breakdowns_path}")

    summary_path = output_dir / "s6_summary.md"
    _write_summary_md(
        summary_path,
        gen_id,
        cfg,
        representatives_out,
        quantiles,
        d_facet,
        d_target,
        healed_facet,
        healed_all_at_target,
        checks,
    )
    print(f"Wrote {summary_path}")
