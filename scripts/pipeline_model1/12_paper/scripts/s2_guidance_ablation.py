#!/usr/bin/env python3
"""Stage 12 (12_paper) 第2バッチ: guidance 2.0 vs 4.0 アブレーション比較。

正本アーム(guidance 2.0, gen-epasurf-s42-20260808)と第2アーム(guidance 4.0,
gen-epasurf-s42-g40-20260810)を、同一9ターゲット・同一定義で4指標比較する
（設計図16 §6）。判定ゲートは設けない（記述統計・旧SI S2差し替え目的）。

4指標:
  1. n加重平均MAE（緩和後・純Pt）: per-target MAE の n 加重平均
  2. ±0.05 eV/atom 追従率: per-target と平均
  3. 有効歩留まり: 生成数に対する「Stage9 recon成功 かつ Stage10a緩和収束」比率
  4. facet分類不能率: Stage9 recon で facet 付与に失敗した構造の per-target比率

パラメータはすべて config['paper']['guidance_ablation'] から注入する（CLI
デフォルト値禁止、プロジェクト実装規約）。実行は
`runner.py --stage 12_paper --stage-args "--substage s2"` 経由のみ。

Design reference: docs/design/16_guidance40_ablation_rerun.md §6
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 入力読み込み（アーム単位）
# ---------------------------------------------------------------------------


def _require_columns(df: pd.DataFrame, expected: list[str], path: Path) -> None:
    missing = [c for c in expected if c not in df.columns]
    if missing:
        sys.exit(
            f"ERROR (silent-fallback禁止): {path} に想定列が欠落: {missing}. "
            f"実測列: {list(df.columns)}"
        )


def _target_cond_labels(targets_ev: list[float]) -> dict[float, str]:
    """9ターゲットの数値をStage7以降のcond文字列表現('epa_-5.4'等)へ写像する。"""
    return {float(v): f"epa_{float(v):.1f}" for v in targets_ev}


def load_arm_inputs(gen_id: str) -> dict[str, Any]:
    """設計図16 §6 の入力3ファイルを読み込み、列・(id,cond)一意性を実測確認する。

    不一致は実装で吸収せず sys.exit で停止する（LESSONS C1 silent fallback禁止）。
    """
    epa_raw_path = PROJECT_ROOT / "08_epa_raw" / "output" / gen_id / "epa_raw.csv"
    recon_path = PROJECT_ROOT / "09_reconstruct" / "output" / gen_id / "recon_summary.csv"
    post_relax_path = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "post_relax_epa.csv"

    for p in (epa_raw_path, recon_path, post_relax_path):
        if not p.exists():
            sys.exit(f"ERROR: expected input not found: {p}")

    epa_raw = pd.read_csv(epa_raw_path)
    recon = pd.read_csv(recon_path)
    pe = pd.read_csv(post_relax_path)

    _require_columns(epa_raw, ["id", "cond", "EPA", "n_nonPt"], epa_raw_path)
    _require_columns(recon, ["id", "cond", "facet", "status", "skip_reason"], recon_path)
    _require_columns(pe, ["id", "cond", "facet", "N_top", "EPA_post"], post_relax_path)

    # --- サニティ: (id,cond) 一意性（設計図16 §6） ---
    for df, path in ((epa_raw, epa_raw_path), (recon, recon_path), (pe, post_relax_path)):
        n_dup = int(df.duplicated(subset=["id", "cond"]).sum())
        if n_dup != 0:
            sys.exit(f"ERROR ((id,cond)一意性 FAIL): {path} で重複 {n_dup} 件")

    return {
        "epa_raw_path": epa_raw_path,
        "recon_path": recon_path,
        "post_relax_path": post_relax_path,
        "epa_raw": epa_raw,
        "recon": recon,
        "pe": pe,
    }


def _load_failures(epa_raw_path: Path) -> list[dict[str, Any]]:
    """epa_raw_failures.json を読み込む（設計図16 §6b, r4）。

    ファイルが存在しない場合は failures 0件と等価に扱う（開示済み除外が無い正常系。
    行数不足があるのに本ファイルが無ければ、呼び出し元の保存則検査が FAIL する）。
    ファイルが存在するのに 'failures' キーを欠く場合はフォーマット異常として停止する
    （LESSONS C1 silent fallback禁止）。
    """
    failures_path = epa_raw_path.parent / "epa_raw_failures.json"
    if not failures_path.exists():
        return []
    with open(failures_path, encoding="utf-8") as f:
        fdata = json.load(f)
    if "failures" not in fdata:
        sys.exit(f"ERROR: {failures_path} に 'failures' キーが存在しない: {fdata}")
    return fdata["failures"]


# ---------------------------------------------------------------------------
# アーム単位の4指標算出（両アーム共通ロジック。呼び出しを同一関数に揃えることで
# 「両アームの指標定義同一性」を構造的に保証する。設計図16 §6）
# ---------------------------------------------------------------------------


def compute_arm_metrics(
    gen_id: str, targets_ev: list[float], tol_ev: float, expected_n_generated: int
) -> dict[str, Any]:
    data = load_arm_inputs(gen_id)
    epa_raw, recon, pe = data["epa_raw"], data["recon"], data["pe"]

    labels = _target_cond_labels(targets_ev)  # {-5.4: 'epa_-5.4', ...}
    cond_to_target = {cond: val for val, cond in labels.items()}
    target_conds = list(labels.values())

    present_conds = set(epa_raw["cond"].unique().tolist())
    missing_conds = [c for c in target_conds if c not in present_conds]
    if missing_conds:
        sys.exit(
            f"ERROR: gen_id={gen_id} の epa_raw.csv に9ターゲット条件が欠落: {missing_conds}. "
            f"実測cond: {sorted(present_conds)}"
        )

    epa_raw_t = epa_raw[epa_raw["cond"].isin(target_conds)].copy()
    recon_t = recon[recon["cond"].isin(target_conds)].copy()
    pe_t = pe[pe["cond"].isin(target_conds)].copy()

    # --- サニティ: 生成数の保存則（設計図16 §6b, r4） ---
    # 対象9ターゲットそれぞれで rows(epa_raw.csv) + failures(epa_raw_failures.json) == 128。
    # 開示済み除外（broken構造等、epa_raw_failures.json に id/cond/reason で記録済みのもの）
    # のみ許容する。開示なき行欠落（silent loss）は従来どおり検出される（LESSONS C12）。
    n_generated_total = int(len(epa_raw_t))
    per_target_n_generated = {c: int((epa_raw_t["cond"] == c).sum()) for c in target_conds}

    n_targets = len(target_conds)
    if expected_n_generated % n_targets != 0:
        sys.exit(
            f"ERROR: expected_n_generated({expected_n_generated}) がターゲット数({n_targets})で"
            "割り切れず per-target 期待値を決定できない"
        )
    expected_per_target = expected_n_generated // n_targets

    failures = _load_failures(data["epa_raw_path"])
    per_target_n_failures: dict[str, int] = {c: 0 for c in target_conds}
    excluded_broken_detail: list[dict[str, str]] = []
    for i, entry in enumerate(failures):
        missing_keys = [k for k in ("id", "cond", "reason") if not entry.get(k)]
        if missing_keys:
            sys.exit(
                f"ERROR (failures特定不可 FAIL): gen_id={gen_id} の epa_raw_failures.json "
                f"failures[{i}] に必須キー欠落: {missing_keys}. entry={entry}"
            )
        c = entry["cond"]
        if c in per_target_n_failures:
            per_target_n_failures[c] += 1
            excluded_broken_detail.append(
                {"id": entry["id"], "cond": c, "reason": entry["reason"]}
            )

    conservation_mismatches = [
        {
            "cond": c,
            "n_rows": per_target_n_generated[c],
            "n_failures": per_target_n_failures[c],
            "sum": per_target_n_generated[c] + per_target_n_failures[c],
            "expected": expected_per_target,
        }
        for c in target_conds
        if per_target_n_generated[c] + per_target_n_failures[c] != expected_per_target
    ]
    if conservation_mismatches:
        sys.exit(
            f"ERROR (生成数保存則 FAIL): gen_id={gen_id} で rows+failures != "
            f"{expected_per_target}(期待値) の対象: {conservation_mismatches}"
        )

    n_excluded_broken = sum(per_target_n_failures.values())

    # --- 緩和後・純Pt母集団（指標1・2共通） ---
    # 緩和(Stage10a)は原子種を変えない(cell_filter: none, 原子位置のみ最適化)ため、
    # n_nonPt(非Pt原子数)は prerelax(epa_raw.csv) と postrelax で同一値。
    # post_relax_epa.csv 自体には n_nonPt 列がないため epa_raw.csv から join する。
    merged = pe_t.merge(
        epa_raw_t[["id", "cond", "n_nonPt"]], on=["id", "cond"], how="left", validate="one_to_one"
    )
    if merged["n_nonPt"].isna().any():
        sys.exit(
            f"ERROR: gen_id={gen_id} post_relax_epa.csv <-> epa_raw.csv の (id,cond) join で欠損"
        )
    population_pure_pt = merged[merged["n_nonPt"] == 0].copy()

    population_definition = (
        "緩和後(post_relax_epa.csv) かつ 純Pt(n_nonPt==0, epa_raw.csvのprerelax値をjoin。"
        "緩和は原子種を変えないためprerelax=postrelaxとして流用) かつ 9ターゲット対象"
    )

    # --- 指標1: n加重平均MAE（緩和後・純Pt） ---
    per_target_mae: dict[str, float] = {}
    per_target_n_mae: dict[str, int] = {}
    for c in target_conds:
        sub = population_pure_pt[population_pure_pt["cond"] == c]
        n = int(len(sub))
        if n == 0:
            sys.exit(
                f"ERROR: gen_id={gen_id} cond={c} の緩和後純Pt母集団が空でMAEを算出できない"
            )
        per_target_mae[c] = float((sub["EPA_post"] - cond_to_target[c]).abs().mean())
        per_target_n_mae[c] = n
    n_sum_mae = sum(per_target_n_mae.values())
    mae_n_weighted = sum(per_target_mae[c] * per_target_n_mae[c] for c in target_conds) / n_sum_mae
    mae_simple_mean = sum(per_target_mae.values()) / len(target_conds)

    # --- 指標2: ±tol_ev 追従率（指標1と同一母集団） ---
    per_target_ontarget_rate: dict[str, float] = {}
    for c in target_conds:
        sub = population_pure_pt[population_pure_pt["cond"] == c]
        n = per_target_n_mae[c]
        n_hit = int(((sub["EPA_post"] - cond_to_target[c]).abs() <= tol_ev).sum())
        per_target_ontarget_rate[c] = n_hit / n
    ontarget_n_weighted = sum(
        per_target_ontarget_rate[c] * per_target_n_mae[c] for c in target_conds
    ) / n_sum_mae
    ontarget_simple_mean = sum(per_target_ontarget_rate.values()) / len(target_conds)

    # --- 指標3: 有効歩留まり ---
    # 分母: §6-3事前登録どおり生成1,152固定(per-target 128固定。旧稿の1137/1152と分母を揃える。
    # 設計図16 r5でS2-F4起草ミスを是正)。分子: Stage9 recon成功(status=='ok')
    # かつ Stage10a緩和収束(post_relax_epa.csvに存在)の (id,cond) 交差集合。
    generated_ids = set(zip(epa_raw_t["id"], epa_raw_t["cond"]))
    recon_ok = recon_t[recon_t["status"] == "ok"]
    recon_ok_ids = set(zip(recon_ok["id"], recon_ok["cond"]))
    relaxed_ids = set(zip(pe_t["id"], pe_t["cond"]))
    numerator_ids = recon_ok_ids & relaxed_ids
    if not numerator_ids.issubset(generated_ids):
        sys.exit(
            f"ERROR: gen_id={gen_id} 有効歩留まり分子が生成集合の外側を含む（データ不整合）"
        )

    per_target_yield: dict[str, dict[str, Any]] = {}
    for c in target_conds:
        denom = expected_per_target
        numer = sum(1 for (_id, cc) in numerator_ids if cc == c)
        per_target_yield[c] = {
            "n_generated": denom,
            "n_recon_ok_and_relaxed": numer,
            "rate": numer / denom,
        }
    yield_numerator_total = len(numerator_ids)
    yield_denominator_total = expected_n_generated
    yield_overall = yield_numerator_total / yield_denominator_total

    # --- 指標4: facet分類不能率 ---
    # 分子: Stage9 recon で skip_reason=='facet_unclassified'（facet列がNaNになる唯一の要因、
    # 実測で確認済み。alignment_failed は facet 自体は判定済みで整合失敗のため対象外）
    per_target_facet_unclass: dict[str, dict[str, Any]] = {}
    for c in target_conds:
        sub = recon_t[recon_t["cond"] == c]
        denom = int(len(sub))
        numer = int((sub["skip_reason"] == "facet_unclassified").sum())
        per_target_facet_unclass[c] = {
            "n_recon_input": denom,
            "n_facet_unclassified": numer,
            "rate": numer / denom,
        }
    facet_denominator_total = int(len(recon_t))
    facet_numerator_total = int((recon_t["skip_reason"] == "facet_unclassified").sum())
    facet_unclass_overall = facet_numerator_total / facet_denominator_total

    return {
        "gen_id": gen_id,
        "population_definition": population_definition,
        "n_generated_total": n_generated_total,
        "per_target_n_generated": per_target_n_generated,
        "n_excluded_broken": n_excluded_broken,
        "per_target_n_failures": per_target_n_failures,
        "excluded_broken_detail": excluded_broken_detail,
        "metric1_mae_postrelax_pure_pt_eV": {
            "per_target": per_target_mae,
            "per_target_n": per_target_n_mae,
            "n_weighted_mean": mae_n_weighted,
            "simple_mean": mae_simple_mean,
        },
        "metric2_ontarget_followup_rate": {
            "tol_eV": tol_ev,
            "per_target": per_target_ontarget_rate,
            "n_weighted_mean": ontarget_n_weighted,
            "simple_mean": ontarget_simple_mean,
        },
        "metric3_effective_yield": {
            "definition": (
                "分母=9ターゲットの生成数=1,152固定(per-target 128固定。§6-3事前登録どおり、"
                "旧稿の1137/1152と分母を揃える。設計図16 r5でS2-F4起草ミスを是正)。"
                "分子=Stage9 recon成功(status=='ok') かつ Stage10a緩和収束(post_relax_epa.csv存在)"
                "の(id,cond)構造数"
            ),
            "per_target": per_target_yield,
            "numerator_total": yield_numerator_total,
            "denominator_total": yield_denominator_total,
            "overall_rate": yield_overall,
        },
        "metric4_facet_unclassified_rate": {
            "definition": (
                "分母=9ターゲットのStage9 recon入力数(recon_summary.csv行数)。"
                "分子=skip_reason=='facet_unclassified'(facet付与失敗)の件数"
            ),
            "per_target": per_target_facet_unclass,
            "numerator_total": facet_numerator_total,
            "denominator_total": facet_denominator_total,
            "overall_rate": facet_unclass_overall,
        },
    }


# ---------------------------------------------------------------------------
# 比較（ファイルI/O非依存。検算・自己比較で直接呼べるよう分離）
# ---------------------------------------------------------------------------


def compute_comparison(config: dict[str, Any]) -> dict[str, Any]:
    ga_cfg = config.get("paper", {}).get("guidance_ablation")
    if ga_cfg is None:
        sys.exit("ERROR: config['paper']['guidance_ablation'] が未設定")

    for key in (
        "arm_20_gen_id",
        "arm_40_gen_id",
        "targets_ev",
        "ontarget_tol_ev",
        "expected_n_generated_per_arm",
    ):
        if key not in ga_cfg:
            sys.exit(f"ERROR: config['paper']['guidance_ablation'] に '{key}' が未設定")

    arm20_gen_id = ga_cfg["arm_20_gen_id"]
    arm40_gen_id = ga_cfg["arm_40_gen_id"]
    targets_ev = ga_cfg["targets_ev"]
    tol_ev = float(ga_cfg["ontarget_tol_ev"])
    expected_n = int(ga_cfg["expected_n_generated_per_arm"])

    if len(targets_ev) != 9:
        sys.exit(
            f"ERROR: targets_ev の要素数が設計図16 §6想定(9)と不一致: 実測{len(targets_ev)} ({targets_ev})"
        )

    # 両アームへ同一関数・同一パラメータ(targets_ev, tol_ev, expected_n)を適用する
    # ことで「両アームの指標定義同一性」を構造的に保証する（設計図16 §6サニティ）。
    metrics_20 = compute_arm_metrics(arm20_gen_id, targets_ev, tol_ev, expected_n)
    metrics_40 = compute_arm_metrics(arm40_gen_id, targets_ev, tol_ev, expected_n)

    if metrics_20["population_definition"] != metrics_40["population_definition"]:
        sys.exit(
            "ERROR (指標定義同一性 FAIL): 両アームの population_definition 文字列が不一致: "
            f"arm20={metrics_20['population_definition']!r} arm40={metrics_40['population_definition']!r}"
        )

    return {
        "meta": {
            "design_ref": "docs/design/16_guidance40_ablation_rerun.md §6",
            "arm_20": {"label": "guidance2.0(正本アーム)", "gen_id": arm20_gen_id},
            "arm_40": {"label": "guidance4.0(第2アーム)", "gen_id": arm40_gen_id},
            "targets_ev": targets_ev,
            "ontarget_tol_ev": tol_ev,
            "expected_n_generated_per_arm": expected_n,
            "note_metric2_averaging": (
                "設計図16 §6-2は「per-targetと平均」とのみ記載し集約方式(n加重/単純)を"
                "明記していない。実装者判断でn加重平均を主値・単純平均を参考値として両方出力した"
                "（指標1のn加重平均との整合を優先。最終報告参照）"
            ),
        },
        "sanity_checks": {
            "generation_count_conservation": {
                "status": "PASS",
                "rule": (
                    "対象9ターゲットそれぞれで epa_raw.csv行数 + epa_raw_failures.json当該"
                    "ターゲットfailure件数 = 128（設計図16 §6b, r4）。開示済み除外のみ許容、"
                    "開示なき行欠落(silent loss)はFAIL。"
                ),
                "expected_n_generated_per_arm": expected_n,
                "expected_n_generated_per_target": expected_n // len(targets_ev),
                "arm_20": {
                    "n_rows_total": metrics_20["n_generated_total"],
                    "n_excluded_broken": metrics_20["n_excluded_broken"],
                },
                "arm_40": {
                    "n_rows_total": metrics_40["n_generated_total"],
                    "n_excluded_broken": metrics_40["n_excluded_broken"],
                },
            },
            "id_cond_uniqueness": "PASS (各アーム3CSVで重複0件を実測確認、load_arm_inputs参照)",
            "metric_definition_identity": "PASS (population_definition文字列が両アームで完全一致)",
        },
        "n_excluded_broken": {
            "arm_20": metrics_20["n_excluded_broken"],
            "arm_40": metrics_40["n_excluded_broken"],
        },
        "metrics": {
            "arm_20": metrics_20,
            "arm_40": metrics_40,
        },
    }


# ---------------------------------------------------------------------------
# 出力
# ---------------------------------------------------------------------------


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _write_summary_md(path: Path, result: dict[str, Any]) -> None:
    meta = result["meta"]
    m20 = result["metrics"]["arm_20"]
    m40 = result["metrics"]["arm_40"]
    targets_ev = meta["targets_ev"]
    labels = _target_cond_labels(targets_ev)
    target_conds = list(labels.values())

    lines = []
    lines.append("# Stage 12 第2バッチ guidance 2.0 vs 4.0 アブレーション比較サマリ")
    lines.append("")
    lines.append(f"- guidance 2.0アーム(正本): {meta['arm_20']['gen_id']}")
    lines.append(f"- guidance 4.0アーム(第2): {meta['arm_40']['gen_id']}")
    lines.append("- 設計図: docs/design/16_guidance40_ablation_rerun.md §6")
    lines.append("- 判定ゲートなし（記述統計・SI差し替え目的）。詳細数値は同ディレクトリの")
    lines.append(
        f"  guidance_ablation_{meta['arm_20']['gen_id']}_vs_{meta['arm_40']['gen_id']}.json を参照。"
    )
    lines.append("")
    lines.append("## 旧SI 対応表（4指標サマリ）")
    lines.append("")
    lines.append("| 指標 | guidance 2.0 | guidance 4.0 |")
    lines.append("|---|---|---|")
    lines.append(
        "| n加重平均MAE(緩和後・純Pt) [eV/atom] | "
        f"{m20['metric1_mae_postrelax_pure_pt_eV']['n_weighted_mean']:.4f} | "
        f"{m40['metric1_mae_postrelax_pure_pt_eV']['n_weighted_mean']:.4f} |"
    )
    lines.append(
        f"| ±{meta['ontarget_tol_ev']:.2f} eV/atom追従率(n加重平均) | "
        f"{_fmt_pct(m20['metric2_ontarget_followup_rate']['n_weighted_mean'])} | "
        f"{_fmt_pct(m40['metric2_ontarget_followup_rate']['n_weighted_mean'])} |"
    )
    lines.append(
        "| 有効歩留まり | "
        f"{m20['metric3_effective_yield']['numerator_total']}/{m20['metric3_effective_yield']['denominator_total']}"
        f" ({_fmt_pct(m20['metric3_effective_yield']['overall_rate'])}) | "
        f"{m40['metric3_effective_yield']['numerator_total']}/{m40['metric3_effective_yield']['denominator_total']}"
        f" ({_fmt_pct(m40['metric3_effective_yield']['overall_rate'])}) |"
    )
    lines.append(
        "| facet分類不能率 | "
        f"{_fmt_pct(m20['metric4_facet_unclassified_rate']['overall_rate'])} | "
        f"{_fmt_pct(m40['metric4_facet_unclassified_rate']['overall_rate'])} |"
    )
    lines.append("")
    lines.append("## 生成数保存則（開示済み除外、設計図16 §6b）")
    lines.append("")
    expected_per_target = meta["expected_n_generated_per_arm"] // len(targets_ev)
    lines.append(
        f"- 期待値: 各ターゲット{expected_per_target}構造"
        f"（9ターゲット合計{meta['expected_n_generated_per_arm']}）。"
        "rows(epa_raw.csv) + failures(epa_raw_failures.json) = 期待値 の保存則で検査。"
    )
    lines.append(
        f"- guidance 2.0: epa_raw.csv行数={m20['n_generated_total']} + "
        f"開示済み除外(broken等)={m20['n_excluded_broken']}"
    )
    lines.append(
        f"- guidance 4.0: epa_raw.csv行数={m40['n_generated_total']} + "
        f"開示済み除外(broken等)={m40['n_excluded_broken']}"
    )
    if m20["excluded_broken_detail"] or m40["excluded_broken_detail"]:
        lines.append("")
        lines.append("| アーム | id | cond | reason |")
        lines.append("|---|---|---|---|")
        for label, m in (("guidance 2.0", m20), ("guidance 4.0", m40)):
            for e in m["excluded_broken_detail"]:
                lines.append(f"| {label} | {e['id']} | {e['cond']} | {e['reason']} |")
    lines.append("")
    lines.append("## per-target 内訳")
    lines.append("")
    lines.append(
        "| target(eV/atom) | MAE 2.0 | MAE 4.0 | 追従率 2.0 | 追従率 4.0 | "
        "歩留まり 2.0 | 歩留まり 4.0 | facet不能率 2.0 | facet不能率 4.0 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for c in target_conds:
        y20 = m20["metric3_effective_yield"]["per_target"][c]
        y40 = m40["metric3_effective_yield"]["per_target"][c]
        f20 = m20["metric4_facet_unclassified_rate"]["per_target"][c]
        f40 = m40["metric4_facet_unclassified_rate"]["per_target"][c]
        lines.append(
            f"| {c} | "
            f"{m20['metric1_mae_postrelax_pure_pt_eV']['per_target'][c]:.4f} | "
            f"{m40['metric1_mae_postrelax_pure_pt_eV']['per_target'][c]:.4f} | "
            f"{_fmt_pct(m20['metric2_ontarget_followup_rate']['per_target'][c])} | "
            f"{_fmt_pct(m40['metric2_ontarget_followup_rate']['per_target'][c])} | "
            f"{y20['n_recon_ok_and_relaxed']}/{y20['n_generated']} ({_fmt_pct(y20['rate'])}) | "
            f"{y40['n_recon_ok_and_relaxed']}/{y40['n_generated']} ({_fmt_pct(y40['rate'])}) | "
            f"{f20['n_facet_unclassified']}/{f20['n_recon_input']} ({_fmt_pct(f20['rate'])}) | "
            f"{f40['n_facet_unclassified']}/{f40['n_recon_input']} ({_fmt_pct(f40['rate'])}) |"
        )
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run(config: dict[str, Any]) -> None:
    result = compute_comparison(config)

    arm20_gen_id = result["meta"]["arm_20"]["gen_id"]
    arm40_gen_id = result["meta"]["arm_40"]["gen_id"]

    print("=== sanity checks ===")
    for k, v in result["sanity_checks"].items():
        print(f"  {k}: {v}")

    m20 = result["metrics"]["arm_20"]
    m40 = result["metrics"]["arm_40"]
    print(
        "=== metric1 (n加重平均MAE, eV/atom) === "
        f"2.0={m20['metric1_mae_postrelax_pure_pt_eV']['n_weighted_mean']:.4f} "
        f"4.0={m40['metric1_mae_postrelax_pure_pt_eV']['n_weighted_mean']:.4f}"
    )
    print(
        "=== metric3 (有効歩留まり) === "
        f"2.0={m20['metric3_effective_yield']['numerator_total']}/{m20['metric3_effective_yield']['denominator_total']} "
        f"4.0={m40['metric3_effective_yield']['numerator_total']}/{m40['metric3_effective_yield']['denominator_total']}"
    )

    output_dir = PROJECT_ROOT / "12_paper" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / f"guidance_ablation_{arm20_gen_id}_vs_{arm40_gen_id}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Wrote {json_path}")

    md_path = output_dir / f"guidance_ablation_{arm20_gen_id}_vs_{arm40_gen_id}_summary.md"
    _write_summary_md(md_path, result)
    print(f"Wrote {md_path}")
