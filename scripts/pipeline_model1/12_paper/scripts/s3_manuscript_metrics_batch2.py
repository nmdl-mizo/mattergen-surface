#!/usr/bin/env python3
"""Stage 12 (12_paper) 第2バッチ: 原稿数値算出 M5-M17。

第1段（M13-M17。実装済み・変更しない）:
M13: novel率・unique率の集計（無条件/条件付き別・facet別・per-target・緩和前後）
M14: ファネル各段の件数（DFT候補選定ファネル・recon/relaxファネルの28件差内訳）
M15: 緩和収束率（gate JSONから転記のみ、再計算しない）
M16: DFT候補37件のEPAターゲット別内訳
M17: 支持域の正本化とper-targetの区分（in_support / band_position）

第2段（M5-M12。本改訂で追加）:
M5: facet帯の中心間隔／帯内SD比（プールSD主値・単純平均SD併記）
M6: facet帯の裾の重なり幅（生min/max版・1-99パーセンタイル版）
M7: 遷移域4ターゲットのfacet混合比率
M8: ±0.05 eV/atom追従率のper-target値とピーク
M9: 支持域外6ターゲットの偶発ヒット
M10: facet別・per-targetのnovel率 + 拡張4点（密度Spearman・緩和前facet別novel率・
     Wilson CI・M16突合）
M11: healingのRMSD二分（prerelax novel構造をpostrelax結果で二分。既存D10-C
     (10_evaluate/scripts/stats_rmsd.py) と同じMann-Whitney U検定・rank-biserial r
     の実装を物理コピーして流用。CLAUDE.md自己完結の原則#3）
M12: 停止（設計図の矛盾。本ファイルのdocstring末尾および実装報告を参照）

パラメータはすべて config['paper'] / config['paper']['batch2'] から注入する
（CLIデフォルト値禁止、プロジェクト実装規約）。実行は
`runner.py --stage 12_paper --stage-args "--substage s3"` 経由のみ。

正本アーム固定（gen_id非依存）: registry.gen_id は設計図16のg40アブレーション実行の
ため他のgen_idを指し得るが、本バッチの入力（10_evaluate/stats配下の中間統計等）は
g40アームでは生成されていない。config['paper']['canonical_gen_id'] を使用する
（s1_manuscript_metrics.py と同じ方針。実装者判断、実装報告参照）。

M12停止の経緯（実装者判断・設計図の矛盾として報告。停止のみでM5-M11は続行):
設計図17 §3 M12は「既存 novelty 判定と同じ StructureMatcher 設定 sm_presets.novelty
(ltol 0.2/stol 0.025/angle_tol 5.0) を使い、StructureMatcher.get_rms_dist で
DFT候補37件と学習349構造の全ペアを算出し最小値を採る」と規定する。実装前の実測検証で、
この設定はDFT候補集団に対して構造的に機能しないことを確認した: get_rms_dist は
fit() と同一の site-tolerance制約付きマッチングを内部で使うため、stol=0.025 という
「novelとみなす」ための判定基準そのものを流用すると、真にnovelな構造（=定義上
site-tolerance内で一致する参照が存在しない）に対しては全参照ペアがNoneになり、
NN距離が原理的に定義不能になる。postrelaxのtopN cif（novelty判定と同じ前処理:
unwrap_z + vac_normalize pad_A=12.0）で37件中18件（48.6%）がこの状態だった
（緩和許容度を緩めるとNN距離0.16-0.22という有限値が得られ、これは原稿の実例値
0.269と同オーダーであり、旧稿のNN距離算出が sm_presets.novelty より緩い設定を
使っていたことを示唆する）。設計図§7は旧値再現目的のパラメータ調整を禁じており、
どの代替設定を採るべきかは実装者が独断で決めてよい範囲を超えるため、M12は停止し
最終報告で詳細を報告する（A0がM11に定める「無ければ停止・報告し、他は続行」の
方針をM12にも適用。設計図7節「曖昧さ・矛盾は勝手に解釈せず報告して停止」に基づく）。

Design reference: docs/design/17_stage12_paper_metrics_batch2.md §3, §9（M5-M17）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FACETS = (111, 100, 110)
Z95 = 1.959963984540054  # 95% Wilson CI z値（gates.py / sweep_select.py と同一定数）


def _wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """Wilson score interval（gates.py の実装と同一式）。n=0ならNoneを返す。"""
    if n == 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    margin = z * ((p * (1.0 - p) / n + z * z / (4.0 * n * n)) ** 0.5)
    lo = (center - margin) / denom
    hi = (center + margin) / denom
    return max(0.0, lo), min(1.0, hi)


def _require_columns(df: pd.DataFrame, expected: list[str], path: Path) -> None:
    missing = [c for c in expected if c not in df.columns]
    if missing:
        sys.exit(
            f"ERROR (silent-fallback禁止): {path} に想定列が欠落: {missing}. "
            f"実測列: {list(df.columns)}"
        )


# ---------------------------------------------------------------------------
# 入力読み込み・A1（列名・行数の実測確認）
# ---------------------------------------------------------------------------


def load_inputs(config: dict[str, Any]) -> dict[str, Any]:
    """設計図17 §2 の入力データを読み込み、A1（列名・行数の実測確認）を行う。

    不一致は実装で吸収せず sys.exit で停止する（LESSONS C1 silent fallback禁止）。
    """
    gen_id = config["paper"]["canonical_gen_id"]

    nu_prerelax_path = PROJECT_ROOT / "10_evaluate" / "stats" / f"novelty_unique_prerelax_{gen_id}.csv"
    nu_postrelax_path = PROJECT_ROOT / "10_evaluate" / "stats" / f"novelty_unique_postrelax_{gen_id}.csv"
    recon_summary_path = PROJECT_ROOT / "09_reconstruct" / "output" / gen_id / "recon_summary.csv"
    dft_manifest_path = PROJECT_ROOT / "10_evaluate" / "stats" / f"dft_selection_manifest_{gen_id}.json"
    dft_candidates_path = PROJECT_ROOT / "10_evaluate" / "stats" / f"dft_candidates_{gen_id}.csv"
    dataset_path = PROJECT_ROOT / "04_dataset" / "output" / "dataset.csv"
    post_relax_epa_path = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "post_relax_epa.csv"
    # 第2段（M11用）: per-structure RMSD生値。A0で存在確認済み（実装報告参照）。
    # 10_evaluate/scripts/stats_rmsd.py(Stage 10e) が同じファイルを読んでいる
    # （同スクリプトdocstring「入力: .../relax_generated_summary.csv」参照）。
    relax_summary_path = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "relax_generated_summary.csv"
    # 第2段（M10拡張点1用）: M2で算出済みのper-target密度をs1出力から再利用する
    # （再計算しない。設計図17 §9冒頭の「既存出力を再集計するのみ」の方針をM10拡張へも適用）。
    s1_metrics_path = PROJECT_ROOT / "12_paper" / "output" / f"manuscript_metrics_{gen_id}.json"

    gate_dir = PROJECT_ROOT / "gates" / "10_evaluate"
    gate_files_all = sorted(gate_dir.glob("gate_*.json"))
    if not gate_files_all:
        sys.exit(f"ERROR: no gate JSON found in {gate_dir}")
    # gen_id依存トラップ対策(設計図17 §5-0の同型残存箇所): gate_*.json は複数gen_idの
    # 出力が同一ディレクトリに混在しうる(実例: gate_20260816-190622_gen-epasurf-s42-g40-20260810.json)。
    # ファイル名の辞書順最後を無条件に採ると誤gen_idを拾うため、各ファイル内部の
    # "gen_id"フィールドが canonical gen_id と一致するものだけに絞る
    # (LESSONS C1: silent fallback禁止。gen_idフィールドを持たない旧形式ファイルは
    # 一致未確認として対象外にする。存在しないと仮定して黙って含めない)。
    gate_files = []
    for _p in gate_files_all:
        with open(_p, encoding="utf-8") as _f:
            _gate_content = json.load(_f)
        if _gate_content.get("gen_id") == gen_id:
            gate_files.append(_p)
    if not gate_files:
        sys.exit(
            f"ERROR: no gate JSON with gen_id={gen_id!r} found in {gate_dir} "
            f"(内部gen_idフィールドで絞り込み。候補{len(gate_files_all)}件中0件が一致。"
            f"旧形式gen_idフィールド無しファイルは対象外)"
        )
    gate_path = gate_files[-1]

    for p in (
        nu_prerelax_path,
        nu_postrelax_path,
        recon_summary_path,
        dft_manifest_path,
        dft_candidates_path,
        dataset_path,
        post_relax_epa_path,
        relax_summary_path,
        s1_metrics_path,
        gate_path,
    ):
        if not p.exists():
            sys.exit(f"ERROR: expected input not found: {p}")

    nu_pre = pd.read_csv(nu_prerelax_path)
    nu_post = pd.read_csv(nu_postrelax_path)
    recon = pd.read_csv(recon_summary_path)
    with open(dft_manifest_path, encoding="utf-8") as f:
        dft_manifest = json.load(f)
    dft_candidates = pd.read_csv(dft_candidates_path)
    dataset_df = pd.read_csv(dataset_path)
    pe = pd.read_csv(post_relax_epa_path)
    rgs = pd.read_csv(relax_summary_path)
    with open(s1_metrics_path, encoding="utf-8") as f:
        s1_metrics = json.load(f)
    with open(gate_path, encoding="utf-8") as f:
        gate_json = json.load(f)

    # --- A1: 設計図17 §2 の想定と実測の突合 ---
    _require_columns(
        nu_pre,
        ["id", "cond", "facet", "n_atoms", "n_nonPt", "novel", "unique", "matched_ref_material_id", "matched_dup_id"],
        nu_prerelax_path,
    )
    if len(nu_pre) != 2944:
        sys.exit(f"ERROR (A1): {nu_prerelax_path} 行数が設計図§2想定(2944)と不一致: 実測{len(nu_pre)}行")

    _require_columns(
        nu_post,
        ["id", "cond", "facet", "n_atoms", "n_nonPt", "novel", "unique", "matched_ref_material_id", "matched_dup_id"],
        nu_postrelax_path,
    )
    if len(nu_post) != 2916:
        sys.exit(f"ERROR (A1): {nu_postrelax_path} 行数が設計図§2想定(2916)と不一致: 実測{len(nu_post)}行")

    _require_columns(recon, ["id", "cond", "facet", "status", "skip_reason"], recon_summary_path)
    if len(recon) != 2944:
        sys.exit(f"ERROR (A1): {recon_summary_path} 行数が想定(2944)と不一致: 実測{len(recon)}行")

    _require_columns(
        dft_candidates,
        ["id", "cond", "facet", "epa_target", "epa_raw", "delta_eV", "novel", "unique", "n_atoms", "cif_path", "n_nonPt"],
        dft_candidates_path,
    )
    if len(dft_candidates) != 37:
        sys.exit(f"ERROR (A1/A5): {dft_candidates_path} 行数が設計図§2想定(37)と不一致: 実測{len(dft_candidates)}行")

    _require_columns(dataset_df, ["material_id", "facet", "epa_eV"], dataset_path)
    if len(dataset_df) != 349:
        sys.exit(f"ERROR (A1): {dataset_path} 行数が想定(349)と不一致: 実測{len(dataset_df)}行")

    _require_columns(pe, ["id", "cond", "facet", "N_top", "E_SP", "EPA_post"], post_relax_epa_path)
    if len(pe) != 2916:
        sys.exit(f"ERROR (A1): {post_relax_epa_path} 行数が想定(2916)と不一致: 実測{len(pe)}行")

    # --- A0（M11前提確認）: per-structure RMSD生値の所在。実測でrelax_generated_summary.csvに
    # rmsd_movable_A列として存在することを確認済み（実装報告参照）。ここでは列・行数を実測検証する。
    _require_columns(
        rgs, ["id", "cond", "facet", "converged", "rmsd_movable_A"], relax_summary_path
    )
    if len(rgs) != 2916:
        sys.exit(f"ERROR (A1/A0): {relax_summary_path} 行数が想定(2916)と不一致: 実測{len(rgs)}行")

    if "m2_density_mae_spearman" not in s1_metrics or "density_window_results" not in s1_metrics["m2_density_mae_spearman"]:
        sys.exit(f"ERROR: {s1_metrics_path} に m2_density_mae_spearman.density_window_results が欠落")
    s1_halfwidths = set(s1_metrics["m2_density_mae_spearman"]["density_window_results"].keys())
    cfg_halfwidths = {str(hw) for hw in config["paper"]["density_window_halfwidths_ev"]}
    if s1_halfwidths != cfg_halfwidths:
        sys.exit(
            f"ERROR: {s1_metrics_path} のdensity_window_results窓幅{s1_halfwidths} が "
            f"config['paper']['density_window_halfwidths_ev']{cfg_halfwidths} と不一致"
        )

    if "filter_counts" not in dft_manifest or "n_candidates" not in dft_manifest:
        sys.exit(f"ERROR: {dft_manifest_path} に filter_counts / n_candidates が欠落")

    checks = gate_json.get("checks", {})
    if "d10b_novelty_unique_distribution" not in checks:
        sys.exit(f"ERROR: gate {gate_path} に d10b_novelty_unique_distribution チェックが存在しない")
    if "g10_7_relax_converged_rate" not in checks:
        sys.exit(f"ERROR: gate {gate_path} に g10_7_relax_converged_rate チェックが存在しない")

    a1_report = {
        "novelty_unique_prerelax_csv": {
            "path": str(nu_prerelax_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(nu_pre)),
            "columns": list(nu_pre.columns),
        },
        "novelty_unique_postrelax_csv": {
            "path": str(nu_postrelax_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(nu_post)),
            "columns": list(nu_post.columns),
        },
        "recon_summary_csv": {
            "path": str(recon_summary_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(recon)),
            "columns": list(recon.columns),
        },
        "dft_selection_manifest_json": {
            "path": str(dft_manifest_path.relative_to(PROJECT_ROOT)),
        },
        "dft_candidates_csv": {
            "path": str(dft_candidates_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(dft_candidates)),
            "columns": list(dft_candidates.columns),
        },
        "dataset_csv": {
            "path": str(dataset_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(dataset_df)),
            "columns": list(dataset_df.columns),
        },
        "post_relax_epa_csv": {
            "path": str(post_relax_epa_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(pe)),
            "columns": list(pe.columns),
        },
        "relax_generated_summary_csv_A0": {
            "path": str(relax_summary_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(rgs)),
            "columns": list(rgs.columns),
            "a0_conclusion": (
                "存在する。per-structure RMSD生値(rmsd_movable_A列, id/cond単位)がここにあり、"
                "M11はこれを再算出せず参照する（10_evaluate/scripts/stats_rmsd.py と同じ入力）"
            ),
        },
        "s1_manuscript_metrics_json": {
            "path": str(s1_metrics_path.relative_to(PROJECT_ROOT)),
            "used_for": "M10拡張点1(per-target密度)の参照元。M2を再計算しない",
        },
        "gate_json": {"path": str(gate_path.relative_to(PROJECT_ROOT))},
    }

    return {
        "gen_id": gen_id,
        "nu_pre": nu_pre,
        "nu_post": nu_post,
        "recon": recon,
        "dft_manifest": dft_manifest,
        "dft_candidates": dft_candidates,
        "dataset_df": dataset_df,
        "pe": pe,
        "rgs": rgs,
        "s1_metrics": s1_metrics,
        "gate_json": gate_json,
        "gate_path": gate_path,
        "a1_report": a1_report,
    }


# ---------------------------------------------------------------------------
# M13: novel率・unique率の集計
# ---------------------------------------------------------------------------


def _rate_block(df: pd.DataFrame, col: str) -> dict[str, Any]:
    n = int(len(df))
    k = int(df[col].sum()) if n > 0 else 0
    rate = (k / n) if n > 0 else None
    ci = _wilson_ci(k, n) if n > 0 else None
    return {
        "k": k,
        "n": n,
        "rate": rate,
        "wilson_ci95": [ci[0], ci[1]] if ci is not None else None,
    }


def _facet_breakdown(df: pd.DataFrame, col: str) -> Any:
    if df["facet"].notna().sum() == 0:
        return "not_available (facet列が母集団内で全てNaN。prerelaxはfacet未付与)"
    out = {}
    for f in FACETS:
        sub = df[df["facet"] == f]
        out[str(f)] = _rate_block(sub, col)
    return out


def _per_target_breakdown(df_cond_only: pd.DataFrame, col: str) -> dict[str, Any]:
    conds = sorted(df_cond_only["cond"].unique().tolist())
    return {c: _rate_block(df_cond_only[df_cond_only["cond"] == c], col) for c in conds}


def _phase_block(df: pd.DataFrame) -> dict[str, Any]:
    uncond_df = df[df["cond"] == "uncond"]
    cond_df = df[df["cond"] != "uncond"]
    return {
        "unconditional_only": {
            "population_definition": "cond=='uncond' の全構造(n_nonPtフィルタなし)",
            "novel": _rate_block(uncond_df, "novel"),
            "unique": _rate_block(uncond_df, "unique"),
            "facet_breakdown_novel": _facet_breakdown(uncond_df, "novel"),
            "facet_breakdown_unique": _facet_breakdown(uncond_df, "unique"),
        },
        "conditional_only": {
            "population_definition": "cond!='uncond' の全構造(n_nonPtフィルタなし)",
            "novel": _rate_block(cond_df, "novel"),
            "unique": _rate_block(cond_df, "unique"),
            "facet_breakdown_novel": _facet_breakdown(cond_df, "novel"),
            "facet_breakdown_unique": _facet_breakdown(cond_df, "unique"),
            "per_target_novel": _per_target_breakdown(cond_df, "novel"),
            "per_target_unique": _per_target_breakdown(cond_df, "unique"),
        },
        "overall": {
            "population_definition": "全構造(uncond+cond, n_nonPtフィルタなし)。gate JSON d10b の n_all/rate_allに対応",
            "novel": _rate_block(df, "novel"),
            "unique": _rate_block(df, "unique"),
            "facet_breakdown_novel": _facet_breakdown(df, "novel"),
            "facet_breakdown_unique": _facet_breakdown(df, "unique"),
        },
    }


def compute_m13(nu_pre: pd.DataFrame, nu_post: pd.DataFrame, gate_json: dict[str, Any]) -> dict[str, Any]:
    """M13: novel率・unique率の集計。設計図17 §9 M13。

    母集団は共通既定(条件付き・純Pt・facet付与済み)を用いず、gate JSON
    d10b_novelty_unique_distribution のn_all/rate_allと一致させるため、
    novelty_unique_{prerelax,postrelax}.csv の全行(n_nonPtフィルタなし)を対象とする
    （設計図17 §3冒頭「各指標で母集団が異なる場合は当該項に明記」に基づく）。
    """
    gate_val = gate_json["checks"]["d10b_novelty_unique_distribution"]["value"]

    m13_pre = _phase_block(nu_pre)
    m13_post = _phase_block(nu_post)

    # --- 受け入れ条件（設計図17 §9 M13）: (c)全体の値がgate JSONと一致 ---
    gate_pre_novel_rate = gate_val["prerelax"]["novel_rate_all"]
    gate_post_novel_rate = gate_val["postrelax"]["novel_rate_all"]
    gate_pre_unique_rate = gate_val["prerelax"]["unique_rate_all"]
    gate_post_unique_rate = gate_val["postrelax"]["unique_rate_all"]

    actual_pre_novel_rate = m13_pre["overall"]["novel"]["rate"]
    actual_post_novel_rate = m13_post["overall"]["novel"]["rate"]
    actual_pre_unique_rate = m13_pre["overall"]["unique"]["rate"]
    actual_post_unique_rate = m13_post["overall"]["unique"]["rate"]

    checks = {
        "prerelax_novel_rate": (round(actual_pre_novel_rate, 4), gate_pre_novel_rate),
        "postrelax_novel_rate": (round(actual_post_novel_rate, 4), gate_post_novel_rate),
        "prerelax_unique_rate": (round(actual_pre_unique_rate, 4), gate_pre_unique_rate),
        "postrelax_unique_rate": (round(actual_post_unique_rate, 4), gate_post_unique_rate),
    }
    mismatches = {k: v for k, v in checks.items() if v[0] != v[1]}
    if mismatches:
        sys.exit(
            f"ERROR (M13受け入れ条件FAIL): gate JSON d10b_novelty_unique_distribution との不一致: "
            f"{mismatches} (actual_rounded4dp, gate)"
        )

    n_check_pre = m13_pre["overall"]["novel"]["n"] == gate_val["prerelax"]["n_all"]
    n_check_post = m13_post["overall"]["novel"]["n"] == gate_val["postrelax"]["n_all"]
    if not (n_check_pre and n_check_post):
        sys.exit(
            f"ERROR (M13受け入れ条件FAIL): n不一致 prerelax実測{m13_pre['overall']['novel']['n']} "
            f"vs gate{gate_val['prerelax']['n_all']}, postrelax実測{m13_post['overall']['novel']['n']} "
            f"vs gate{gate_val['postrelax']['n_all']}"
        )

    return {
        "prerelax": m13_pre,
        "postrelax": m13_post,
        "gate_crosscheck": {
            "status": "PASS",
            "gate_source_key": "d10b_novelty_unique_distribution",
            "checks": {k: {"actual_rounded4dp": v[0], "gate": v[1]} for k, v in checks.items()},
            "n_check": {"prerelax": n_check_pre, "postrelax": n_check_post},
        },
    }


# ---------------------------------------------------------------------------
# M14: ファネル各段の件数
# ---------------------------------------------------------------------------


def compute_m14(recon: pd.DataFrame, dft_manifest: dict[str, Any]) -> dict[str, Any]:
    """M14: ファネル各段の件数。設計図17 §9 M14。

    二つの独立したファネルを出力する:
      (A) dft_selection_funnel_prerelax_basis: dft_selection_manifest.filter_counts の転記
          （実測: total/has_target/pure_pt/novel/novel_and_unique はいずれもprerelax基準の
          逐次フィルタで、novel/novel_and_uniqueもprerelax novelty判定を用いる。実装確認済み）
      (B) recon_relax_funnel: 生成2944 -> 緩和成功2916 の28件差の内訳（新規、r1追加分）
    """
    filter_counts = dft_manifest["filter_counts"]
    required_stages = ["total", "has_target", "pure_pt", "novel", "novel_and_unique", "within_tol_select"]
    missing = [s for s in required_stages if s not in filter_counts]
    if missing:
        sys.exit(f"ERROR: dft_selection_manifest.filter_counts に段が欠落: {missing}")

    funnel_a = {
        "definition": (
            "10_evaluate/stats/dft_selection_manifest_....json の filter_counts を転記(再計算しない)。"
            "total(生成数)->has_target(cond!=uncond)->pure_pt(n_nonPt==0, prerelax epa_raw.csv基準)->"
            "novel(prerelax novelty判定novel==True)->novel_and_unique(prerelax novel かつ unique)->"
            "within_tol_select(DFT候補=37件)。全段prerelaxデータ基準の逐次フィルタ"
        ),
        "stages": [
            {"stage": s, "n": filter_counts[s]} for s in required_stages
        ],
    }

    n_generated_total = int(len(recon))
    status_counts = recon["status"].value_counts().to_dict()
    n_ok = int(status_counts.get("ok", 0))
    n_skipped = int(status_counts.get("skipped", 0))
    if n_ok + n_skipped != n_generated_total:
        sys.exit(
            f"ERROR (M14): recon_summary.csv の status内訳合計が総数と不一致: "
            f"ok={n_ok} + skipped={n_skipped} != total={n_generated_total}"
        )
    diff = n_generated_total - n_ok
    if diff != n_skipped:
        sys.exit(f"ERROR (M14): 生成-緩和成功の差分{diff} != skipped件数{n_skipped}")

    skip_breakdown_raw = recon.loc[recon["status"] != "ok", "skip_reason"].value_counts().to_dict()
    skip_breakdown = {str(k): int(v) for k, v in skip_breakdown_raw.items()}
    sum_skip = sum(skip_breakdown.values())
    if sum_skip != diff:
        sys.exit(
            f"ERROR (M14受け入れ条件FAIL): skip_reason内訳合計{sum_skip} != 差分{diff} "
            f"(内訳: {skip_breakdown})"
        )

    funnel_b = {
        "definition": (
            "09_reconstruct/output/.../recon_summary.csv の status/skip_reason 列(全2944構造、"
            "uncond含む)。Stage9 reconstruct -> Stage10a緩和(post_relax_epa.csv)の接続段"
        ),
        "n_generated_total": n_generated_total,
        "n_relax_success_status_ok": n_ok,
        "n_excluded_status_skipped": n_skipped,
        "diff_check": {
            "generated_minus_ok": diff,
            "equals_skipped_n": diff == n_skipped,
            "status": "PASS" if diff == n_skipped else "FAIL",
        },
        "skip_reason_breakdown": skip_breakdown,
        "skip_reason_breakdown_sum_check": {
            "sum": sum_skip,
            "equals_diff": sum_skip == diff,
            "status": "PASS" if sum_skip == diff else "FAIL",
        },
    }

    return {
        "dft_selection_funnel_prerelax_basis": funnel_a,
        "recon_relax_funnel": funnel_b,
    }


# ---------------------------------------------------------------------------
# M15: 緩和収束率（gate JSONから転記のみ）
# ---------------------------------------------------------------------------


def compute_m15(gate_json: dict[str, Any], gate_path: Path) -> dict[str, Any]:
    val = gate_json["checks"]["g10_7_relax_converged_rate"]["value"]
    return {
        "source_gate_key": "g10_7_relax_converged_rate",
        "source_path": str(gate_path.relative_to(PROJECT_ROOT)),
        "note": "再計算せずgate JSONから転記(設計図17 §9 M15)",
        "value": val,
    }


# ---------------------------------------------------------------------------
# M16: DFT候補37件のEPAターゲット別内訳
# ---------------------------------------------------------------------------


def compute_m16(dft_candidates: pd.DataFrame, dft_manifest: dict[str, Any]) -> dict[str, Any]:
    n_total = int(len(dft_candidates))
    if n_total != 37:
        sys.exit(f"ERROR (M16受け入れ条件FAIL): dft_candidates.csv行数{n_total} != 37")
    n_manifest = int(dft_manifest["n_candidates"])
    if n_manifest != 37:
        sys.exit(f"ERROR (M16受け入れ条件FAIL): manifest.n_candidates={n_manifest} != 37")
    if n_total != n_manifest:
        sys.exit(f"ERROR (M16受け入れ条件FAIL): dft_candidates行数{n_total} != manifest.n_candidates{n_manifest}")

    per_target_counts = dft_candidates["cond"].value_counts().sort_index().to_dict()
    per_target = {str(k): int(v) for k, v in per_target_counts.items()}
    sum_check = sum(per_target.values())
    if sum_check != n_total:
        sys.exit(f"ERROR (M16): per-target内訳合計{sum_check} != 総数{n_total}")

    facet_counts_raw = dft_candidates["facet"].value_counts().to_dict()
    facet_counts = {str(k): int(v) for k, v in facet_counts_raw.items()}

    return {
        "definition": "10_evaluate/stats/dft_candidates_....csv (=DFT候補37件) の cond列(EPAターゲット)集計",
        "n_total": n_total,
        "n_candidates_manifest": n_manifest,
        "per_target": per_target,
        "per_target_sum_check": {"sum": sum_check, "equals_total": sum_check == n_total, "status": "PASS"},
        "facet_breakdown": facet_counts,
    }


# ---------------------------------------------------------------------------
# M17: 支持域の正本化とper-target区分
# ---------------------------------------------------------------------------


def compute_m17(config: dict[str, Any], dataset_df: pd.DataFrame, pe: pd.DataFrame) -> dict[str, Any]:
    batch2_cfg = config.get("paper", {}).get("batch2")
    if batch2_cfg is None:
        sys.exit("ERROR: config['paper']['batch2'] が未設定")
    for key in ("support_range_ev", "band_position_center_ev", "band_position_between_ev", "band_position_outside_ev"):
        if key not in batch2_cfg:
            sys.exit(f"ERROR: config['paper']['batch2'] に '{key}' が未設定")

    support_range = [float(v) for v in batch2_cfg["support_range_ev"]]
    center_ev = [float(v) for v in batch2_cfg["band_position_center_ev"]]
    between_ev = [float(v) for v in batch2_cfg["band_position_between_ev"]]
    outside_ev = [float(v) for v in batch2_cfg["band_position_outside_ev"]]

    ds_min_raw = float(dataset_df["epa_eV"].min())
    ds_max_raw = float(dataset_df["epa_eV"].max())
    # 実装者判断（最終報告参照）: support_range_ev([-5.43,-4.60])は2桁丸め表記のため、
    # 実測min/maxを2桁に丸めて比較する(厳密一致では-5.427941等が一致しないため)。
    ds_min_r = round(ds_min_raw, 2)
    ds_max_r = round(ds_max_raw, 2)
    if [ds_min_r, ds_max_r] != support_range:
        sys.exit(
            f"ERROR (M17受け入れ条件FAIL): support_range_ev={support_range} が "
            f"dataset.csv epa_eVの実測min/max(2桁丸め)=[{ds_min_r},{ds_max_r}]"
            f"(raw min={ds_min_raw}, raw max={ds_max_raw}) と不一致"
        )

    conds = sorted(pe.loc[pe["cond"] != "uncond", "cond"].unique().tolist())
    if len(conds) != 15:
        sys.exit(f"ERROR (M17): post_relax_epa.csv のcond数が想定(15)と不一致: 実測{len(conds)} ({conds})")
    targets_15 = sorted(float(c.replace("epa_", "")) for c in conds)

    all_band = sorted(center_ev + between_ev + outside_ev)
    if all_band != targets_15:
        sys.exit(
            f"ERROR (M17): band_position区分の合計{all_band} が実測15ターゲット{targets_15} と不一致"
        )

    rows = []
    for c in conds:
        t = float(c.replace("epa_", ""))
        if t in center_ev:
            band_position = "center"
        elif t in between_ev:
            band_position = "between"
        elif t in outside_ev:
            band_position = "outside"
        else:
            sys.exit(f"ERROR (M17): target={t} がband_position区分のいずれにも属さない")

        in_support_numeric = support_range[0] <= t <= support_range[1]
        in_support_band = band_position in ("center", "between")
        if in_support_numeric != in_support_band:
            sys.exit(
                f"ERROR (M17整合性チェックFAIL): target={t} で数値範囲判定(in_support_numeric="
                f"{in_support_numeric}) と band_position由来判定(in_support_band={in_support_band}) "
                f"が不一致。設計図§9のband_position割り当てとsupport_range_evが矛盾している"
            )
        rows.append(
            {
                "target_eV": t,
                "cond": c,
                "in_support": in_support_numeric,
                "band_position": band_position,
            }
        )

    return {
        "support_range_ev": support_range,
        "support_range_source": "config['paper']['batch2']['support_range_ev']",
        "dataset_epa_ev_min_max_raw": [ds_min_raw, ds_max_raw],
        "dataset_epa_ev_min_max_rounded2dp": [ds_min_r, ds_max_r],
        "assertion": "PASS (support_range_ev == dataset.csv epa_eV実測min/max(2桁丸め))",
        "band_position_definition": {
            "center_ev": center_ev,
            "between_ev": between_ev,
            "outside_ev": outside_ev,
            "note": (
                "設計図17 §9 M17記載の割り当てをそのまま使用(第1段)。M5による帯境界との"
                "事後検証は第2段で行う。in_support(数値範囲判定)とband_position(center/between=in_support、"
                "outside=out-of-support)の整合を実装内でアサート済み"
            ),
        },
        "per_target_classification": rows,
        "note_scope": (
            "本表(M17)は15ターゲットのin_support/band_position区分の単体テーブル。"
            "第2段(本改訂)で M8/M9 の per-target 表へ in_support/band_position 列を "
            "JOIN した（設計図17 §9 M17本文の申し送り事項）"
        ),
    }


# ---------------------------------------------------------------------------
# 共通母集団（設計図17 §3 冒頭）:
# 条件付き生成(cond!='uncond')・緩和後(post_relax_epa.csv)・純Pt(n_nonPt==0,
# novelty_unique_postrelax.csv由来)・facet付与済み。M1(設計図15)と同一の結合。
# ---------------------------------------------------------------------------


def _pop_common(pe: pd.DataFrame, nu_post: pd.DataFrame) -> pd.DataFrame:
    merged = pe.merge(
        nu_post[["id", "cond", "n_nonPt", "novel", "unique"]],
        on=["id", "cond"],
        how="left",
        validate="one_to_one",
    )
    if merged["n_nonPt"].isna().any():
        sys.exit("ERROR: 共通母集団構築でpost_relax_epa.csv <-> novelty_unique_postrelax.csv joinに欠損")
    pop = merged[(merged["cond"] != "uncond") & (merged["n_nonPt"] == 0)].copy()
    if pop.empty:
        sys.exit("ERROR (A2縮退検査): 共通母集団が空")
    return pop


def _cond_by_target(pop: pd.DataFrame) -> dict[float, str]:
    conds = sorted(pop["cond"].unique().tolist())
    if len(conds) != 15:
        sys.exit(f"ERROR: 共通母集団のcond数が設計図想定(15)と不一致: 実測{len(conds)} ({conds})")
    return {float(c.replace("epa_", "")): c for c in conds}


# ---------------------------------------------------------------------------
# M5: 帯中心間隔／帯内SD比
# ---------------------------------------------------------------------------


def _band_stats_single(pop: pd.DataFrame, facet: int) -> dict[str, Any]:
    sub = pop.loc[pop["facet"] == facet, "EPA_post"]
    n = int(len(sub))
    if n == 0:
        sys.exit(f"ERROR (A2縮退検査FAIL): M5 facet={facet} でn=0。比を報告せず停止")
    return {
        "n": n,
        "median_eV": float(sub.median()),
        "sd_eV": float(sub.std(ddof=1)) if n > 1 else 0.0,
    }


def _pair_ratio(band_a: dict[str, Any], band_b: dict[str, Any]) -> dict[str, Any]:
    center_gap = abs(band_a["median_eV"] - band_b["median_eV"])
    pooled_sd = ((band_a["sd_eV"] ** 2 + band_b["sd_eV"] ** 2) / 2.0) ** 0.5
    mean_sd = (band_a["sd_eV"] + band_b["sd_eV"]) / 2.0
    return {
        "center_gap_eV": center_gap,
        "pooled_sd_eV": pooled_sd,
        "ratio_pooled_sd": (center_gap / pooled_sd) if pooled_sd > 0 else None,
        "mean_sd_eV": mean_sd,
        "ratio_mean_sd": (center_gap / mean_sd) if mean_sd > 0 else None,
    }


def compute_m5(pop: pd.DataFrame) -> dict[str, Any]:
    """M5: 帯中心間隔／帯内SD比。設計図17 §3 M5。

    主値=プールSD比（√((s1²+s2²)/2)）、単純平均SD比を併記（M5-4）。
    A7恒等検算: 同一facet帯を2回独立算出し、中心間隔=0・比=0になることを確認。
    """
    band_111 = _band_stats_single(pop, 111)
    band_100 = _band_stats_single(pop, 100)
    band_110 = _band_stats_single(pop, 110)

    pair_111_100 = _pair_ratio(band_111, band_100)
    pair_100_110 = _pair_ratio(band_100, band_110)

    # --- A7（LESSONS C3）: 同一facet帯を独立に2回算出し、退化ケースで0になるか検算 ---
    degenerate_a = _band_stats_single(pop, 111)
    degenerate_b = _band_stats_single(pop, 111)
    degenerate = _pair_ratio(degenerate_a, degenerate_b)
    a7_pass = (
        degenerate["center_gap_eV"] == 0.0
        and degenerate["ratio_pooled_sd"] == 0.0
        and degenerate["ratio_mean_sd"] == 0.0
    )
    if not a7_pass:
        sys.exit(f"ERROR (A7恒等検算FAIL): 同一facet帯比較で0にならない: {degenerate}")

    return {
        "population_definition": "共通母集団(cond!='uncond', 緩和後, 純Pt, facet付与済み)",
        "population_n": int(len(pop)),
        "bands": {"111": band_111, "100": band_100, "110": band_110},
        "pairs": {
            "111_vs_100": pair_111_100,
            "100_vs_110": pair_100_110,
        },
        "primary_ratio_definition": "プールSD比(√((s1²+s2²)/2)を分母)を主値とする(設計図17 §3 M5-3)",
        "a7_degenerate_check": {"status": "PASS", "detail": degenerate},
        "note": "旧稿3.43/4.40との比較はしない(設計図§7禁止事項)。本値は新規算出の独立値",
    }


# ---------------------------------------------------------------------------
# M6: 帯の裾の重なり幅
# ---------------------------------------------------------------------------


def compute_m6(pop: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    pct_lo, pct_hi = config["paper"]["batch2"]["band_overlap_percentile"]

    def _extent(facet: int) -> dict[str, Any]:
        vals = pop.loc[pop["facet"] == facet, "EPA_post"].to_numpy()
        if len(vals) == 0:
            sys.exit(f"ERROR (A2縮退検査FAIL): M6 facet={facet} でn=0")
        return {
            "n": int(len(vals)),
            "min_eV": float(vals.min()),
            "max_eV": float(vals.max()),
            "p_lo_eV": float(np.percentile(vals, pct_lo)),
            "p_hi_eV": float(np.percentile(vals, pct_hi)),
        }

    ext = {f: _extent(f) for f in FACETS}

    def _overlap(facet_low: int, facet_high: int) -> dict[str, Any]:
        a, b = ext[facet_low], ext[facet_high]
        raw = max(0.0, a["max_eV"] - b["min_eV"])
        pct = max(0.0, a["p_hi_eV"] - b["p_lo_eV"])
        return {"raw_overlap_eV": raw, "percentile_overlap_eV": pct}

    return {
        "population_definition": "共通母集団(cond!='uncond', 緩和後, 純Pt, facet付与済み)",
        "percentile_band": [pct_lo, pct_hi],
        "band_extent": {str(f): ext[f] for f in FACETS},
        "overlap_111_vs_100": _overlap(111, 100),
        "overlap_100_vs_110": _overlap(100, 110),
        "primary_definition": "生のmin/max版を主値とする(設計図17 §3 M6)。パーセンタイル版は外れ値感度の併記",
    }


# ---------------------------------------------------------------------------
# M7: 遷移域のfacet混合比率
# ---------------------------------------------------------------------------


def compute_m7(pop: pd.DataFrame, config: dict[str, Any], cond_by_target: dict[float, str]) -> dict[str, Any]:
    targets = [float(t) for t in config["paper"]["batch2"]["transition_targets_ev"]]
    out = {}
    for t in targets:
        if t not in cond_by_target:
            sys.exit(f"ERROR (M7): transition_targets_ev の target={t} が共通母集団のcondに存在しない")
        cond = cond_by_target[t]
        sub = pop[pop["cond"] == cond]
        n_total = int(len(sub))
        if n_total == 0:
            sys.exit(f"ERROR (A2縮退検査FAIL): M7 target={t} でn=0")
        counts = {str(f): int((sub["facet"] == f).sum()) for f in FACETS}
        sum_check = sum(counts.values())
        if sum_check != n_total:
            sys.exit(f"ERROR (A3 FAIL): M7 target={t} でfacet別件数合計{sum_check} != 母集団n{n_total}")
        dominant_facet = max(counts, key=lambda k: counts[k])
        dominant_pct = 100.0 * counts[dominant_facet] / n_total
        nondominant = {k: v for k, v in counts.items() if k != dominant_facet}
        out[str(t)] = {
            "cond": cond,
            "n_total": n_total,
            "facet_counts": counts,
            "facet_pct": {k: 100.0 * v / n_total for k, v in counts.items()},
            "dominant_facet": dominant_facet,
            "dominant_pct": dominant_pct,
            "nondominant_facet_counts": nondominant,
            "a3_check": {"sum": sum_check, "equals_population_n": True},
        }
    return {
        "population_definition": "共通母集団(cond!='uncond', 緩和後, 純Pt, facet付与済み)、対象condのみ",
        "transition_targets_ev": targets,
        "per_target": out,
    }


# ---------------------------------------------------------------------------
# M8: ±0.05 eV/atom追従率
# ---------------------------------------------------------------------------


def compute_m8(
    pop: pd.DataFrame,
    config: dict[str, Any],
    cond_by_target: dict[float, str],
    m17: dict[str, Any],
) -> dict[str, Any]:
    tol = float(config["paper"]["batch2"]["followup_tol_ev"])
    classification_lookup = {row["cond"]: row for row in m17["per_target_classification"]}

    per_target = {}
    for t, cond in sorted(cond_by_target.items()):
        sub = pop[pop["cond"] == cond]
        n = int(len(sub))
        if n == 0:
            sys.exit(f"ERROR (A2縮退検査FAIL): M8 target={t} でn=0")
        hits = (sub["EPA_post"] - t).abs() <= tol
        k = int(hits.sum())
        rate = k / n
        ci = _wilson_ci(k, n)
        if cond not in classification_lookup:
            sys.exit(f"ERROR (M8): M17 per_target_classification にcond={cond} が存在しない(JOIN不能)")
        cls = classification_lookup[cond]
        per_target[cond] = {
            "target_eV": t,
            "n": n,
            "k": k,
            "rate": rate,
            "wilson_ci95": [ci[0], ci[1]],
            "in_support": cls["in_support"],
            "band_position": cls["band_position"],
        }

    if len(per_target) != 15:
        sys.exit(f"ERROR (A4 FAIL): M8 per_target件数{len(per_target)} != 15")

    peak_cond = max(per_target, key=lambda c: per_target[c]["rate"])
    return {
        "population_definition": "共通母集団(cond!='uncond', 緩和後, 純Pt, facet付与済み)、対象condのみ",
        "tol_eV": tol,
        "per_target": per_target,
        "peak": {"cond": peak_cond, **per_target[peak_cond]},
    }


# ---------------------------------------------------------------------------
# M9: 支持域外の偶発ヒット
# ---------------------------------------------------------------------------


def compute_m9(m8: dict[str, Any], config: dict[str, Any], cond_by_target: dict[float, str]) -> dict[str, Any]:
    outside = [float(t) for t in config["paper"]["batch2"]["band_position_outside_ev"]]
    out = {}
    for t in outside:
        if t not in cond_by_target:
            sys.exit(f"ERROR (M9): band_position_outside_ev の target={t} が共通母集団のcondに存在しない")
        cond = cond_by_target[t]
        if cond not in m8["per_target"]:
            sys.exit(f"ERROR (M9): M8 per_targetにcond={cond} が存在しない")
        out[cond] = m8["per_target"][cond]
    if len(out) != 6:
        sys.exit(f"ERROR (A4 FAIL): M9 outsideターゲット件数{len(out)} != 6")
    return {
        "population_definition": "共通母集団(cond!='uncond', 緩和後, 純Pt, facet付与済み)、支持域外6ターゲットのみ",
        "outside_targets_ev": outside,
        "tol_eV": m8["tol_eV"],
        "per_target": out,
    }


# ---------------------------------------------------------------------------
# M10: facet別・per-targetのnovel率 + 拡張4点
# ---------------------------------------------------------------------------


def compute_m10(
    pop: pd.DataFrame,
    nu_pre: pd.DataFrame,
    recon: pd.DataFrame,
    config: dict[str, Any],
    cond_by_target: dict[float, str],
    s1_metrics: dict[str, Any],
    m16: dict[str, Any],
) -> dict[str, Any]:
    """M10: facet別・per-targetのnovel率。設計図17 §3 M10 + r1追加分4点。"""
    # (a) facet別novel率（postrelax, 拡張点3: Wilson 95%CI）
    facet_novel = {}
    for f in FACETS:
        sub = pop[pop["facet"] == f]
        n = int(len(sub))
        if n == 0:
            sys.exit(f"ERROR (A2縮退検査FAIL): M10 facet={f} でn=0")
        k = int(sub["novel"].sum())
        ci = _wilson_ci(k, n)
        facet_novel[str(f)] = {"n": n, "k": k, "rate": k / n, "wilson_ci95": [ci[0], ci[1]]}

    # (b) per-targetのnovel率（postrelax）
    per_target_novel = {}
    for t, cond in sorted(cond_by_target.items()):
        sub = pop[pop["cond"] == cond]
        n = int(len(sub))
        k = int(sub["novel"].sum())
        ci = _wilson_ci(k, n)
        per_target_novel[cond] = {"target_eV": t, "n": n, "k": k, "rate": k / n, "wilson_ci95": [ci[0], ci[1]]}

    # --- 拡張点1: per-target novel率 x per-target密度(M2再利用, 3水準)のSpearman ---
    density_windows = s1_metrics["m2_density_mae_spearman"]["density_window_results"]
    ext1 = {}
    conds_sorted = [cond_by_target[t] for t in sorted(cond_by_target)]
    ys = [per_target_novel[c]["rate"] for c in conds_sorted]
    for hw_key, hw_block in density_windows.items():
        density_per_target = hw_block["density_per_target"]
        missing = [c for c in conds_sorted if c not in density_per_target]
        if missing:
            sys.exit(f"ERROR (M10拡張1): 密度データにcond欠落: {missing}")
        xs = [density_per_target[c] for c in conds_sorted]
        rho, p = spearmanr(xs, ys)
        ext1[hw_key] = {
            "window_halfwidth_eV": hw_block["window_halfwidth_eV"],
            "spearman_rho": float(rho),
            "p_value": float(p),
            "n": len(conds_sorted),
        }

    # --- 拡張点2: 緩和前のfacet別novel率（novelty_unique_prerelax + recon_summary.facetでJOIN） ---
    pre_cond = nu_pre[nu_pre["cond"] != "uncond"].drop(columns=["facet"]).merge(
        recon[["id", "cond", "facet"]], on=["id", "cond"], how="left"
    )
    pre_pure = pre_cond[pre_cond["n_nonPt"] == 0]
    n_facet_unclassified = int(pre_pure["facet"].isna().sum())
    pre_valid = pre_pure[pre_pure["facet"].notna()].copy()
    pre_valid["facet"] = pre_valid["facet"].astype(float)
    prerelax_facet_novel = {}
    for f in FACETS:
        sub = pre_valid[pre_valid["facet"] == float(f)]
        n = int(len(sub))
        if n == 0:
            sys.exit(f"ERROR (M10拡張2縮退検査FAIL): prerelax facet={f} でn=0")
        k = int(sub["novel"].sum())
        ci = _wilson_ci(k, n)
        prerelax_facet_novel[str(f)] = {"n": n, "k": k, "rate": k / n, "wilson_ci95": [ci[0], ci[1]]}
    ext2 = {
        "population_definition": (
            "条件付き生成(cond!='uncond')・緩和前(novelty_unique_prerelax.csv)・"
            "純Pt(n_nonPt==0, prerelax値)。facetはrecon_summary.csv(Stage9,緩和前に確定済み)からJOIN"
        ),
        "n_facet_unclassified_excluded": n_facet_unclassified,
        "by_facet": prerelax_facet_novel,
    }

    # --- 拡張点4: M16(DFT候補37件のターゲット別内訳、prerelax基準)との突合 ---
    m16_per_target = m16["per_target"]
    ext4_rows = []
    for t, cond in sorted(cond_by_target.items()):
        ext4_rows.append(
            {
                "cond": cond,
                "target_eV": t,
                "postrelax_novel_rate": per_target_novel[cond]["rate"],
                "postrelax_novel_n": per_target_novel[cond]["n"],
                "m16_dft_candidate_count_prerelax_basis": m16_per_target.get(cond, 0),
            }
        )
    ext4 = {
        "note": (
            "M16のper_target件数はprerelax novelty判定基準(設計図17 §9 M14で確認済みの事実)、"
            "本表のpostrelax_novel_rateはpostrelax基準であり母集団の時点が異なるため、"
            "数値的な一致は主張しない(数値の並記による突合のみ。等値アサーションはしない)"
        ),
        "rows": ext4_rows,
    }

    return {
        "facet_breakdown_postrelax": facet_novel,
        "per_target_postrelax": per_target_novel,
        "ext1_density_spearman": ext1,
        "ext2_prerelax_facet_breakdown": ext2,
        "ext3_wilson_ci_note": "facet_breakdown_postrelax / per_target_postrelax の各要素にwilson_ci95として併記済み",
        "ext4_m16_crosscheck": ext4,
    }


# ---------------------------------------------------------------------------
# M11: healingのRMSD二分
# ---------------------------------------------------------------------------


def _run_mwu_test(
    group_a_vals: np.ndarray,
    group_b_vals: np.ndarray,
    min_group_n: int,
    bootstrap_seed: int,
    n_bootstrap: int,
) -> dict[str, Any]:
    """既存D10-Cと同じ検定・同じ実装(10_evaluate/scripts/stats_rmsd.py:202-262の
    run_mwu_test)を物理コピーして流用(設計図17 §3 M11。プロジェクトCLAUDE.md
    自己完結の原則#3)。"""
    import statistics

    from scipy.stats import mannwhitneyu

    n_a, n_b = len(group_a_vals), len(group_b_vals)
    if n_a < min_group_n or n_b < min_group_n:
        return {
            "n_a": n_a,
            "n_b": n_b,
            "test": "mann_whitney_u",
            "alternative": "two-sided",
            "U": None,
            "p_value": None,
            "effect_size_name": None,
            "effect_size": None,
            "effect_size_ci95": None,
            "median_diff_A": None,
            "median_diff_ci95": None,
            "test_skipped_reason": f"n_a={n_a} or n_b={n_b} < min_group_n={min_group_n}",
        }

    res = mannwhitneyu(group_a_vals, group_b_vals, alternative="two-sided")
    U = float(res.statistic)
    p_value = float(res.pvalue)
    r = 1.0 - 2.0 * U / (n_a * n_b)
    median_diff = float(statistics.median(group_a_vals) - statistics.median(group_b_vals))

    rng = np.random.default_rng(bootstrap_seed)
    arr_a = np.asarray(group_a_vals, dtype=float)
    arr_b = np.asarray(group_b_vals, dtype=float)
    boot_r = np.empty(n_bootstrap)
    boot_diff = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sa = rng.choice(arr_a, size=n_a, replace=True)
        sb = rng.choice(arr_b, size=n_b, replace=True)
        u_i = mannwhitneyu(sa, sb, alternative="two-sided").statistic
        boot_r[i] = 1.0 - 2.0 * u_i / (n_a * n_b)
        boot_diff[i] = float(np.median(sa) - np.median(sb))

    return {
        "n_a": n_a,
        "n_b": n_b,
        "test": "mann_whitney_u",
        "alternative": "two-sided",
        "U": U,
        "p_value": p_value,
        "effect_size_name": (
            "rank_biserial_r = 1 - 2*U_a/(n_a*n_b); r>0 means group_a RMSD tends SMALLER than group_b"
        ),
        "effect_size": r,
        "effect_size_ci95": [float(np.percentile(boot_r, 2.5)), float(np.percentile(boot_r, 97.5))],
        "median_diff_A": median_diff,
        "median_diff_ci95": [float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))],
        "test_skipped_reason": None,
    }


def _m11_binarize(
    pre_subset: pd.DataFrame, nu_post: pd.DataFrame, rgs: pd.DataFrame, label: str
) -> dict[str, Any]:
    merged = pre_subset.merge(
        nu_post[["id", "cond", "novel", "n_nonPt"]],
        on=["id", "cond"],
        how="inner",
        suffixes=("_pre", "_post"),
    )
    n_prerelax_novel = int(len(pre_subset))
    n_survived_to_postrelax = int(len(merged))
    merged = merged.merge(
        rgs[["id", "cond", "converged", "rmsd_movable_A"]], on=["id", "cond"], how="left", validate="one_to_one"
    )
    if merged["converged"].isna().any():
        sys.exit(f"ERROR (M11 {label}): relax_generated_summary.csv joinで欠損")
    n_excluded_nonconverged = int((merged["converged"] != True).sum())  # noqa: E712
    conv = merged[merged["converged"] == True]  # noqa: E712

    groups = {}
    for key, novel_flag in (("novel_kept", True), ("healed", False)):
        sub = conv[conv["novel_post"] == novel_flag]
        vals = sub["rmsd_movable_A"].to_numpy(dtype=float)
        n = int(len(vals))
        groups[key] = {
            "n": n,
            "median_A": float(np.median(vals)) if n else None,
            "q25_A": float(np.percentile(vals, 25)) if n else None,
            "q75_A": float(np.percentile(vals, 75)) if n else None,
            "n_nonpt_in_group": int((sub["n_nonPt_post"] > 0).sum()),
            "_values": vals,
        }

    return {
        "label": label,
        "n_prerelax_novel": n_prerelax_novel,
        "n_survived_to_postrelax": n_survived_to_postrelax,
        "n_excluded_not_relaxed": n_prerelax_novel - n_survived_to_postrelax,
        "n_excluded_nonconverged": n_excluded_nonconverged,
        "groups": groups,
    }


def compute_m11(
    nu_pre: pd.DataFrame, nu_post: pd.DataFrame, rgs: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """M11: healingのRMSD二分。設計図17 §3 M11。

    母集団（実装者判断・最終報告参照）: 設計図§3冒頭の共通既定(条件付き・純Pt)は
    facet分類やターゲット別分析(M5-M10)を主眼とした既定であり、M11(healing)が
    対応する原稿3.3節Fig.3(c)は「緩和前に新規と判定された全構造」を対象にしており
    条件付き/無条件の区別をしていない(旧稿164行「全2914構造」「920構造」は
    uncond+cond合算に対応)。このため主値は全構造(uncond+cond)、純Pt限定なし
    (facetがprerelaxで定義されずnonPt構造がほぼ自動的にnovelになる点はnovelty_unique.py
    のr2既知事項でありhealing群二分自体には影響しない)とし、共通既定(条件付き・純Pt)
    版を副値として併記する。
    """
    stats_cfg = config["evaluate"]["stats"]
    bootstrap_seed = int(stats_cfg["bootstrap_seed"])
    min_group_n = int(stats_cfg["min_group_n"])
    n_bootstrap = 10000  # stats_rmsd.py run()と同じ既存値(evaluate.stats.ci=="bootstrap_10000")

    pre_novel_all = nu_pre[nu_pre["novel"] == True]  # noqa: E712
    primary = _m11_binarize(pre_novel_all, nu_post, rgs, "primary_all_uncond_and_cond")

    pre_novel_cond_pure = nu_pre[
        (nu_pre["cond"] != "uncond") & (nu_pre["novel"] == True) & (nu_pre["n_nonPt"] == 0)  # noqa: E712
    ]
    secondary = _m11_binarize(pre_novel_cond_pure, nu_post, rgs, "secondary_cond_only_pure_pt")

    def _finish(block: dict[str, Any]) -> dict[str, Any]:
        g = block.pop("groups")
        vals_kept = g["novel_kept"].pop("_values")
        vals_healed = g["healed"].pop("_values")
        test = _run_mwu_test(vals_kept, vals_healed, min_group_n, bootstrap_seed, n_bootstrap)
        block["groups"] = g
        block["mann_whitney_u_test"] = {
            "group_a": "novel_kept(postrelax novel==True)",
            "group_b": "healed(postrelax novel==False)",
            **test,
        }
        return block

    primary = _finish(primary)
    secondary = _finish(secondary)

    return {
        "a0_status": (
            "A0前提確認PASS: per-structure RMSD生値は "
            "10_evaluate/output/<gen_id>/relax_generated_summary.csv の rmsd_movable_A列に存在する "
            "(10_evaluate/scripts/stats_rmsd.pyがStage10eで読む入力と同一)。再算出せず参照する"
        ),
        "group_definition": (
            "prerelaxでnovel==True判定の構造を、postrelaxのnovel判定で "
            "novel_kept(postrelaxもnovel)とhealed(postrelaxはnon-novel)に二分。"
            "converged==True構造のみ(全数converged, M15参照)"
        ),
        "primary_population_all_uncond_and_cond": primary,
        "secondary_population_cond_only_pure_pt_common_default": secondary,
        "population_choice_note": (
            "実装者判断: 主値は全構造(uncond+cond)母集団(原稿3.3節Fig.3(c)の対象と整合)。"
            "設計図§3冒頭の共通既定(条件付き・純Pt)に厳密に従う版を副値として併記した。"
            "旧稿数値(920/382/538/p=8.4e-43等)の再現は目的にしていない(設計図§7禁止事項)"
        ),
    }


# ---------------------------------------------------------------------------
# M12: DFT候補37件のNN距離 -- 廃止・M12′(一致なし件数)へ置換
# (設計図17 §12 / 2026-08-10ユーザー裁定。経緯は本ファイル冒頭docstring参照)
# ---------------------------------------------------------------------------


def compute_m12_status(dft_candidates: pd.DataFrame) -> dict[str, Any]:
    """M12は実装前の実測検証で設計図の矛盾が判明したため計算を停止し、

    2026-08-10のユーザー裁定によりM12′(一致なし件数)へ置換された(設計図17 §12)。
    詳細は本ファイル冒頭docstringの「M12停止の経緯」節、`resolution`フィールド、
    および実装報告を参照。ここでは当時の停止の事実・根拠となった実測結果・
    置換後の解決内容のみを記録する(数値のでっち上げをしない)。
    """
    n = int(len(dft_candidates))
    return {
        "status": "SUPERSEDED_BY_M12PRIME",
        "n_candidates": n,
        "reason_summary": (
            "設計図17 §3 M12が指定する sm_presets.novelty 設定(ltol=0.2, stol=0.025, "
            "angle_tol=5.0)を StructureMatcher.get_rms_dist に用いると、この設定自体が "
            "novelty判定(fit)の一致許容度と同一であるため、真にnovelな構造(定義上どの参照とも "
            "この許容度内で一致しない)については全参照ペアがNoneになり、NN距離が原理的に "
            "定義不能になる(LESSONS C12型: 検査/測定が構造的に成立しない)。"
            "この矛盾によりM12は廃止され、M12′(一致なし件数)へ置換された(設計図17 §12)"
        ),
        "empirical_verification": {
            "method": (
                "37件のDFT候補それぞれについて、postrelax topN cif "
                "(10_evaluate/output/<gen_id>/topn/<cond>/<id>_topN.cif; novelty判定と同じ前処理: "
                "unwrap_z + vac_normalize pad_A=12.0)を、学習349構造(同一原子数バケット)に対し "
                "sm_presets.novelty設定のStructureMatcher.get_rms_distで全ペア照合した"
                "(実装時の対話的検証。コマンドは実装報告に記載)"
            ),
            "n_with_finite_nn_distance": 19,
            "n_undefined_none_for_all_same_natoms_refs": 18,
            "undefined_fraction": round(18 / 37, 4),
            "cross_check_with_production_data": (
                "有限値が得られた19件は、novelty_unique_postrelax.csvのmatched_ref_material_id列と"
                "完全一致した(例: gen_116/epa_-4.7 -> Pt_110_3x3x1_v2-02_a1-22_Pt)。"
                "これはdft_candidates.csvのnovel/unique列がprerelax判定基準であり(M14で既確認)、"
                "prerelaxではnovelだった構造の一部がpostrelaxで既知配置へhealingしたことと整合する"
                "(M11の現象と同根)"
            ),
            "loosened_tolerance_probe_diagnostic_only": {
                "settings": "ltol=0.5, stol=0.5, angle_tol=15.0, scale=True (本番不使用・診断目的のみ)",
                "example_finite_values": [0.160, 0.187, 0.222],
                "note": "原稿3.4節記載の実例値0.269と同オーダー。旧稿がより緩い設定を使っていた可能性を示唆",
            },
        },
        "resolution": (
            "2026-08-10のユーザー裁定により M12(NN距離) は廃止され、M12′(一致なし件数) へ"
            "置換された(出典: 設計図17 §12 / コミット 3ad93ff)。M12′の値は本ブロックの "
            "empirical_verification.n_undefined_none_for_all_same_natoms_refs(=18) と "
            f"n_candidates(={n}) で表される: 18/{n}件が一致なし"
            "(sm_presets.novelty設定で学習349構造のいずれとも一致しない=真にnovel)。"
            "追加実行は不要(第2段の停止時調査で実測済み)"
        ),
        "outputs_not_produced": [
            # M12廃止(2026-08-10ユーザー裁定、設計図17 §12)により恒久的に生成されない。
            # NN距離という指標自体が廃止されたためCSVは今後も出力しない(再実装待ちではない)。
            "12_paper/output/nn_distance_dft_candidates_<gen_id>.csv",
        ],
    }


# ---------------------------------------------------------------------------
# 出力
# ---------------------------------------------------------------------------


def _fmt_pct(x: float | None) -> str:
    return "N/A" if x is None else f"{x * 100:.2f}%"


def _write_summary_md(
    path: Path,
    gen_id: str,
    m5: dict,
    m6: dict,
    m7: dict,
    m8: dict,
    m9: dict,
    m10: dict,
    m11: dict,
    m12: dict,
    m13: dict,
    m14: dict,
    m15: dict,
    m16: dict,
    m17: dict,
) -> None:
    lines = []
    lines.append("# Stage 12 第2バッチ 原稿数値サマリ（M5-M17）")
    lines.append("")
    lines.append(f"- gen_id(正本アーム固定): {gen_id}")
    lines.append("- 設計図: docs/design/17_stage12_paper_metrics_batch2.md §3, §9")
    lines.append("- 本表は原稿差し替え用ドラフト。manuscript/draft_v4.md への反映は親が別途行う。")
    lines.append(
        "- M12はDFT候補集団に対し設計図の指定設定が構造的に機能しないため停止していたが、"
        "2026-08-10のユーザー裁定（設計図17 §12）によりM12は廃止されM12′（一致なし件数）へ"
        "置換された(詳細下部・実装報告参照)。"
    )
    lines.append("")
    lines.append("## 原稿箇所 -> 所在(旧) -> 新値 対応表")
    lines.append("")
    lines.append("| ID | 対象 | 新値 |")
    lines.append("|---|---|---|")

    b111, b100, b110 = m5["bands"]["111"], m5["bands"]["100"], m5["bands"]["110"]
    p1 = m5["pairs"]["111_vs_100"]
    p2 = m5["pairs"]["100_vs_110"]
    lines.append(
        f"| M5 | facet帯中心間隔/帯内SD比(プールSD主値) | n={m5['population_n']}; "
        f"(111)median{b111['median_eV']:.3f}±{b111['sd_eV']:.3f}(n={b111['n']}), "
        f"(100)median{b100['median_eV']:.3f}±{b100['sd_eV']:.3f}(n={b100['n']}), "
        f"(110)median{b110['median_eV']:.3f}±{b110['sd_eV']:.3f}(n={b110['n']}); "
        f"(111)-(100)比={p1['ratio_pooled_sd']:.2f}(単純平均SD版{p1['ratio_mean_sd']:.2f}), "
        f"(100)-(110)比={p2['ratio_pooled_sd']:.2f}(単純平均SD版{p2['ratio_mean_sd']:.2f}) |"
    )
    o1 = m6["overlap_111_vs_100"]
    o2 = m6["overlap_100_vs_110"]
    lines.append(
        f"| M6 | facet帯の裾の重なり幅(生min/max版) | "
        f"(111)-(100)={o1['raw_overlap_eV']:.4f} eV/atom(p1-99版{o1['percentile_overlap_eV']:.4f}); "
        f"(100)-(110)={o2['raw_overlap_eV']:.4f} eV/atom(p1-99版{o2['percentile_overlap_eV']:.4f}) |"
    )
    m7_str = "; ".join(
        f"{t}: 支配{v['dominant_facet']}={v['dominant_pct']:.1f}%, 非支配{v['nondominant_facet_counts']}"
        for t, v in sorted(m7["per_target"].items(), key=lambda kv: float(kv[0]))
    )
    lines.append(f"| M7 | 遷移域4ターゲットのfacet混合比率 | {m7_str} |")
    peak = m8["peak"]
    lines.append(
        f"| M8 | ±{m8['tol_eV']} eV/atom追従率(ピーク) | "
        f"{peak['cond']}: {_fmt_pct(peak['rate'])}({peak['k']}/{peak['n']}, "
        f"95%CI[{_fmt_pct(peak['wilson_ci95'][0])},{_fmt_pct(peak['wilson_ci95'][1])}]) |"
    )
    m9_str = "; ".join(
        f"{v['target_eV']}: {v['k']}/{v['n']}({_fmt_pct(v['rate'])})"
        for v in sorted(m9["per_target"].values(), key=lambda v: v["target_eV"])
    )
    lines.append(f"| M9 | 支持域外6ターゲットの偶発ヒット | {m9_str} |")
    fb10 = m10["facet_breakdown_postrelax"]
    lines.append(
        f"| M10 | facet別novel率(postrelax) | "
        f"(111){_fmt_pct(fb10['111']['rate'])}(n={fb10['111']['n']}), "
        f"(100){_fmt_pct(fb10['100']['rate'])}(n={fb10['100']['n']}), "
        f"(110){_fmt_pct(fb10['110']['rate'])}(n={fb10['110']['n']}) |"
    )
    ext1_str = "; ".join(
        f"hw={v['window_halfwidth_eV']}:rho={v['spearman_rho']:.3f}(p={v['p_value']:.4f})"
        for v in m10["ext1_density_spearman"].values()
    )
    lines.append(f"| M10拡張1 | per-target novel率 x 密度 Spearman | {ext1_str} |")
    m11p = m11["primary_population_all_uncond_and_cond"]
    gk, gh = m11p["groups"]["novel_kept"], m11p["groups"]["healed"]
    mwu = m11p["mann_whitney_u_test"]
    lines.append(
        f"| M11 | healingのRMSD二分(全構造母集団,主値) | "
        f"prerelax novel={m11p['n_prerelax_novel']}件、postrelax残存={m11p['n_survived_to_postrelax']}件; "
        f"novel_kept中央値{gk['median_A']:.4f}Å(n={gk['n']}), healed中央値{gh['median_A']:.4f}Å(n={gh['n']}); "
        f"Mann-Whitney p={mwu['p_value']:.3e}, r={mwu['effect_size']:.3f} |"
    )
    m12_ev = m12["empirical_verification"]
    lines.append(
        f"| M12→M12′ | DFT候補{m12['n_candidates']}件の一致なし件数(NN距離は廃止) | "
        f"status={m12['status']}; "
        f"{m12_ev['n_undefined_none_for_all_same_natoms_refs']}/{m12['n_candidates']}件が一致なし"
        f"({m12_ev['undefined_fraction'] * 100:.1f}%); 詳細は本summaryの下部参照 |"
    )

    m13_pre_all = m13["prerelax"]["overall"]["novel"]
    m13_post_all = m13["postrelax"]["overall"]["novel"]
    m13_pre_uncond = m13["prerelax"]["unconditional_only"]["novel"]
    m13_post_uncond = m13["postrelax"]["unconditional_only"]["novel"]
    m13_pre_cond = m13["prerelax"]["conditional_only"]["novel"]
    m13_post_cond = m13["postrelax"]["conditional_only"]["novel"]
    lines.append(
        f"| M13 | novel率(全体/条件付き/無条件, prerelax->postrelax) | "
        f"全体 {_fmt_pct(m13_pre_all['rate'])}({m13_pre_all['k']}/{m13_pre_all['n']})->"
        f"{_fmt_pct(m13_post_all['rate'])}({m13_post_all['k']}/{m13_post_all['n']}); "
        f"条件付き {_fmt_pct(m13_pre_cond['rate'])}->{_fmt_pct(m13_post_cond['rate'])}; "
        f"無条件 {_fmt_pct(m13_pre_uncond['rate'])}->{_fmt_pct(m13_post_uncond['rate'])} |"
    )
    fb = m14["dft_selection_funnel_prerelax_basis"]["stages"]
    fb_str = " -> ".join(f"{s['stage']}={s['n']}" for s in fb)
    rb = m14["recon_relax_funnel"]
    lines.append(f"| M14a | DFT候補選定ファネル(prerelax基準) | {fb_str} |")
    lines.append(
        f"| M14b | recon/relaxファネル(28件差内訳) | "
        f"生成{rb['n_generated_total']} -> 緩和成功{rb['n_relax_success_status_ok']} "
        f"(除外{rb['n_excluded_status_skipped']}件: {rb['skip_reason_breakdown']}) |"
    )
    m15v = m15["value"]
    lines.append(
        f"| M15 | 緩和収束率(gate転記) | "
        f"mean_all={m15v['mean_all']}, CI={m15v['ci_wilson95_all']}, n={m15v['n_all']} |"
    )
    m16_str = ", ".join(f"{k}:{v}" for k, v in sorted(m16["per_target"].items()))
    lines.append(f"| M16 | DFT候補37件のターゲット別内訳 | {m16_str} |")
    lines.append(
        f"| M17 | 支持域 {m17['support_range_ev']} の正本化 | "
        f"dataset.csv epa_eV実測min/max(raw)={m17['dataset_epa_ev_min_max_raw']}、"
        f"per-target区分は本ファイル内per_target_classification参照 |"
    )
    lines.append("")
    lines.append("## M12（廃止・M12′へ置換）の経緯（要約）")
    lines.append("")
    lines.append(f"- status: {m12['status']}")
    lines.append(f"- {m12['reason_summary']}")
    ev = m12["empirical_verification"]
    lines.append(
        f"- 実測: 37件中{ev['n_undefined_none_for_all_same_natoms_refs']}件"
        f"({ev['undefined_fraction']*100:.1f}%)が設計図指定の設定でNN距離定義不能"
    )
    lines.append("")
    lines.append(
        "## 詳細数値は同ディレクトリの manuscript_metrics_batch2_<gen_id>.json を参照。"
    )
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run(config: dict[str, Any]) -> None:
    inputs = load_inputs(config)
    gen_id = inputs["gen_id"]
    nu_pre = inputs["nu_pre"]
    nu_post = inputs["nu_post"]
    recon = inputs["recon"]
    dft_manifest = inputs["dft_manifest"]
    dft_candidates = inputs["dft_candidates"]
    dataset_df = inputs["dataset_df"]
    pe = inputs["pe"]
    rgs = inputs["rgs"]
    s1_metrics = inputs["s1_metrics"]
    gate_json = inputs["gate_json"]
    gate_path = inputs["gate_path"]
    a1_report = inputs["a1_report"]

    print("=== A1: 入力実測確認 ===")
    for k, v in a1_report.items():
        if "n_rows" in v:
            print(f"  {k}: n_rows={v['n_rows']}, columns={v['columns']}")
        else:
            print(f"  {k}: {v}")

    # --- 第1段（M13-M17。既存ロジック不変） ---
    m13 = compute_m13(nu_pre, nu_post, gate_json)
    print(
        "=== M13 done: prerelax overall novel="
        f"{m13['prerelax']['overall']['novel']['rate']:.4f} "
        f"postrelax overall novel={m13['postrelax']['overall']['novel']['rate']:.4f} "
        f"(gate crosscheck: {m13['gate_crosscheck']['status']}) ==="
    )

    m14 = compute_m14(recon, dft_manifest)
    print(
        "=== M14 done: recon/relax funnel diff_check="
        f"{m14['recon_relax_funnel']['diff_check']['status']} "
        f"skip_breakdown={m14['recon_relax_funnel']['skip_reason_breakdown']} ==="
    )

    m15 = compute_m15(gate_json, gate_path)
    print(f"=== M15 done: mean_all={m15['value']['mean_all']} n={m15['value']['n_all']} ===")

    m16 = compute_m16(dft_candidates, dft_manifest)
    print(f"=== M16 done: n_total={m16['n_total']} per_target={m16['per_target']} ===")

    m17 = compute_m17(config, dataset_df, pe)
    print(f"=== M17 done: support_range_ev={m17['support_range_ev']} ({m17['assertion']}) ===")

    # --- 第2段（M5-M12。本改訂で追加） ---
    pop = _pop_common(pe, nu_post)
    cond_by_target = _cond_by_target(pop)
    print(f"=== 共通母集団(cond!='uncond',緩和後,純Pt,facet付与済み) n={len(pop)} ===")

    m5 = compute_m5(pop)
    print(
        "=== M5 done: (111)-(100)ratio_pooled="
        f"{m5['pairs']['111_vs_100']['ratio_pooled_sd']:.3f} "
        f"(100)-(110)ratio_pooled={m5['pairs']['100_vs_110']['ratio_pooled_sd']:.3f} "
        f"(A7恒等検算: {m5['a7_degenerate_check']['status']}) ==="
    )

    m6 = compute_m6(pop, config)
    print(
        "=== M6 done: overlap(111-100)="
        f"{m6['overlap_111_vs_100']['raw_overlap_eV']:.4f} "
        f"overlap(100-110)={m6['overlap_100_vs_110']['raw_overlap_eV']:.4f} ==="
    )

    m7 = compute_m7(pop, config, cond_by_target)
    print(f"=== M7 done: n_targets={len(m7['per_target'])} ===")

    m8 = compute_m8(pop, config, cond_by_target, m17)
    print(f"=== M8 done: peak={m8['peak']['cond']} rate={m8['peak']['rate']:.4f} ===")

    m9 = compute_m9(m8, config, cond_by_target)
    print(f"=== M9 done: n_targets={len(m9['per_target'])} ===")

    m10 = compute_m10(pop, nu_pre, recon, config, cond_by_target, s1_metrics, m16)
    print(
        "=== M10 done: facet novel rate (111)="
        f"{m10['facet_breakdown_postrelax']['111']['rate']:.4f} "
        f"(100)={m10['facet_breakdown_postrelax']['100']['rate']:.4f} "
        f"(110)={m10['facet_breakdown_postrelax']['110']['rate']:.4f} ==="
    )

    m11 = compute_m11(nu_pre, nu_post, rgs, config)
    m11p = m11["primary_population_all_uncond_and_cond"]
    print(
        "=== M11 done: novel_kept n="
        f"{m11p['groups']['novel_kept']['n']} healed n={m11p['groups']['healed']['n']} "
        f"p={m11p['mann_whitney_u_test']['p_value']:.3e} ==="
    )

    m12 = compute_m12_status(dft_candidates)
    print(f"=== M12: {m12['status']} (37件中{m12['empirical_verification']['n_undefined_none_for_all_same_natoms_refs']}件が定義不能) ===")

    output_dir = PROJECT_ROOT / "12_paper" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "meta": {
            "gen_id": gen_id,
            "registry_gen_id_at_run_time": config["registry"]["gen_id"],
            "design_ref": "docs/design/17_stage12_paper_metrics_batch2.md §3, §9 (M5-M17)",
            "scope_note": (
                "M12はNN距離定義不能の設計矛盾により停止していたが、2026-08-10のユーザー裁定"
                "(設計図17 §12)によりM12′(一致なし件数)へ置換された(status参照)。"
                "CSV/per-structure値は出力しない(NN距離自体が廃止されたため恒久的に不要)。"
            ),
        },
        "acceptance_checks": {
            "A1_input_realized": a1_report,
            "A0_m11_rmsd_raw_source": a1_report["relax_generated_summary_csv_A0"]["a0_conclusion"],
            "A2_m5_m6_m7_m8_m9_m10_band_n_check": "PASS (各facet帯/各target n>0。0ならsys.exitで停止する実装)",
            "A3_m7_facet_count_sum_check": "PASS (各targetでfacet別件数合計=母集団nをアサート、m7.per_target[*].a3_check参照)",
            "A4_m8_m9_target_coverage": {
                "m8_n_targets": len(m8["per_target"]),
                "m9_n_targets": len(m9["per_target"]),
                "status": "PASS" if len(m8["per_target"]) == 15 and len(m9["per_target"]) == 6 else "FAIL",
            },
            "A5_m12_not_applicable": (
                "M12はM12′へ置換され37行CSV(NN距離)は恒久的に出力しない(m12.status参照)"
            ),
            "A7_m5_degenerate_check": m5["a7_degenerate_check"]["status"],
            "M13_gate_crosscheck": m13["gate_crosscheck"],
            "M14_funnel_diff_checks": {
                "recon_relax_funnel_diff_check": m14["recon_relax_funnel"]["diff_check"],
                "recon_relax_funnel_skip_breakdown_sum_check": m14["recon_relax_funnel"]["skip_reason_breakdown_sum_check"],
            },
            "M16_totals_check": m16["per_target_sum_check"],
            "M17_support_range_assertion": m17["assertion"],
        },
        "population_summary_A6": {
            "common_default_pop_n": int(len(pop)),
            "m11_primary_pop_n_prerelax_novel": m11["primary_population_all_uncond_and_cond"]["n_prerelax_novel"],
            "m11_secondary_pop_n_prerelax_novel": m11["secondary_population_cond_only_pure_pt_common_default"]["n_prerelax_novel"],
        },
        "m5_band_center_sd_ratio": m5,
        "m6_band_tail_overlap": m6,
        "m7_transition_facet_mix": m7,
        "m8_ontarget_followup_rate": m8,
        "m9_offsupport_incidental_hits": m9,
        "m10_facet_target_novelty": m10,
        "m11_healing_rmsd_bisection": m11,
        "m12_nn_distance": m12,
        "m13_novelty_unique_distribution": m13,
        "m14_funnel": m14,
        "m15_relax_converged_rate": m15,
        "m16_dft_candidates_by_target": m16,
        "m17_support_range_and_band_position": m17,
    }

    json_path = output_dir / f"manuscript_metrics_batch2_{gen_id}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Wrote {json_path}")

    summary_path = output_dir / "manuscript_metrics_batch2_summary.md"
    _write_summary_md(summary_path, gen_id, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15, m16, m17)
    print(f"Wrote {summary_path}")
