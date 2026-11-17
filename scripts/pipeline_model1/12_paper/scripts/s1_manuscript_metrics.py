#!/usr/bin/env python3
"""Stage 12 (12_paper) 第1バッチ: 原稿数値算出 M1-M4。

M1: facet三分類 balanced accuracy（bootstrap CI・閾値感度）
M2: 学習データ密度 × per-target MAE の Spearman rho（窓半幅3水準）
M3: 3.1節の生成側集計（facet別緩和後EPA平均 / facet構成比）
M4: 非Pt混入構造の条件付き/無条件内訳（prerelax/postrelax）

パラメータはすべて config['paper'] から注入する（CLIデフォルト値禁止、プロジェクト
実装規約）。実行は runner.py --stage 12_paper 経由のみ。

Design reference: docs/design/15_stage12_paper_metrics.md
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


# ---------------------------------------------------------------------------
# 入力読み込み・A1（列名・行数の実測確認）
# ---------------------------------------------------------------------------


def _require_columns(df: pd.DataFrame, expected: list[str], path: Path) -> None:
    missing = [c for c in expected if c not in df.columns]
    if missing:
        sys.exit(
            f"ERROR (A1 silent-fallback禁止): {path} に想定列が欠落: {missing}. "
            f"実測列: {list(df.columns)}"
        )


def load_inputs(config: dict[str, Any]) -> dict[str, Any]:
    """設計図15 §2 の入力データを読み込み、A1（列名・行数の実測確認）を行う。

    不一致は実装で吸収せず sys.exit で停止する（LESSONS C1 silent fallback禁止）。
    """
    # 設計図17 タスク委任時の要請（実装者判断・最終報告参照）: registry.gen_id は
    # 設計図16 のg40アブレーション実行のため gen-epasurf-s42-g40-20260810 を指すが、
    # g40アームでは 10_evaluate/stats 配下（novelty/dft候補等）が未生成であり、かつ
    # post_relax_epa.csv の行数も想定(2916)と一致しないため、registry.gen_id依存では
    # 本スクリプトは実行不能になる。12_paperの全指標はgen_id非依存の正本アーム固定
    # （paper.canonical_gen_id、値はpaper.guidance_ablation.arm_20_gen_idと同一）と
    # する。registry.gen_idそのものは変更しない。
    gen_id = config["paper"]["canonical_gen_id"]

    post_relax_epa_path = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "post_relax_epa.csv"
    recon_summary_path = PROJECT_ROOT / "09_reconstruct" / "output" / gen_id / "recon_summary.csv"
    dataset_path = PROJECT_ROOT / "04_dataset" / "output" / "dataset.csv"
    epa_raw_path = PROJECT_ROOT / "08_epa_raw" / "output" / gen_id / "epa_raw.csv"
    nu_prerelax_path = PROJECT_ROOT / "10_evaluate" / "stats" / f"novelty_unique_prerelax_{gen_id}.csv"
    nu_postrelax_path = PROJECT_ROOT / "10_evaluate" / "stats" / f"novelty_unique_postrelax_{gen_id}.csv"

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
        post_relax_epa_path,
        recon_summary_path,
        dataset_path,
        epa_raw_path,
        nu_prerelax_path,
        nu_postrelax_path,
        gate_path,
    ):
        if not p.exists():
            sys.exit(f"ERROR: expected input not found: {p}")

    pe = pd.read_csv(post_relax_epa_path)
    recon = pd.read_csv(recon_summary_path)
    dataset_df = pd.read_csv(dataset_path)
    epa_raw = pd.read_csv(epa_raw_path)
    nu_pre = pd.read_csv(nu_prerelax_path)
    nu_post = pd.read_csv(nu_postrelax_path)
    with open(gate_path, encoding="utf-8") as f:
        gate_json = json.load(f)

    # --- A1: 設計図§2の想定と実測の突合 ---
    # post_relax_epa.csv: 2,916行・EPA_post 列を含む（設計図§2で明記された唯一の数値想定）
    _require_columns(pe, ["id", "cond", "facet", "N_top", "E_SP", "EPA_post"], post_relax_epa_path)
    if len(pe) != 2916:
        sys.exit(
            f"ERROR (A1): {post_relax_epa_path} 行数が設計図§2想定(2916)と不一致: 実測{len(pe)}行"
        )

    _require_columns(recon, ["id", "cond", "facet", "status", "skip_reason"], recon_summary_path)
    _require_columns(
        dataset_df,
        ["material_id", "facet", "epa_eV", "split"],  # split: 設計図17 §10 (train限定版M2用に追加)
        dataset_path,
    )
    if len(dataset_df) != 349:
        sys.exit(
            f"ERROR (A1): {dataset_path} 行数が registry.dataset_id={config['registry']['dataset_id']} "
            f"想定(349)と不一致: 実測{len(dataset_df)}行"
        )
    _require_columns(epa_raw, ["id", "cond", "EPA", "n_nonPt"], epa_raw_path)
    _require_columns(
        nu_pre, ["id", "cond", "facet", "n_nonPt", "novel", "unique"], nu_prerelax_path
    )
    _require_columns(
        nu_post, ["id", "cond", "facet", "n_nonPt", "novel", "unique"], nu_postrelax_path
    )

    checks = gate_json.get("checks", {})
    if "g10_10_nonpt_downstream_consistency" not in checks:
        sys.exit(
            f"ERROR: gate {gate_path} に g10_10_nonpt_downstream_consistency チェックが存在しない"
        )

    a1_report = {
        "post_relax_epa_csv": {
            "path": str(post_relax_epa_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(pe)),
            "columns": list(pe.columns),
        },
        "recon_summary_csv": {
            "path": str(recon_summary_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(recon)),
            "columns": list(recon.columns),
        },
        "dataset_csv": {
            "path": str(dataset_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(dataset_df)),
            "columns": list(dataset_df.columns),
        },
        "epa_raw_csv": {
            "path": str(epa_raw_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(epa_raw)),
            "columns": list(epa_raw.columns),
        },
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
        "gate_json": {
            "path": str(gate_path.relative_to(PROJECT_ROOT)),
        },
    }

    return {
        "pe": pe,
        "recon": recon,
        "dataset_df": dataset_df,
        "epa_raw": epa_raw,
        "nu_pre": nu_pre,
        "nu_post": nu_post,
        "gate_json": gate_json,
        "a1_report": a1_report,
    }


# ---------------------------------------------------------------------------
# M1: facet三分類 balanced accuracy
# ---------------------------------------------------------------------------


def _classify(epa_values: np.ndarray, t1: float, t2: float) -> np.ndarray:
    """達成EPAを2閾値で三分類する。t1<=EPA<t2 は (100)。"""
    out = np.full(len(epa_values), 100, dtype=int)
    out[epa_values < t1] = 111
    out[epa_values >= t2] = 110
    return out


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, list[float]] | None:
    """3クラスrecallの単純平均。いずれかのクラスがn=0ならNoneを返す（縮退検査用）。"""
    recalls = []
    for f in FACETS:
        mask = y_true == f
        if mask.sum() == 0:
            return None
        recalls.append(float((y_pred[mask] == f).sum()) / float(mask.sum()))
    return float(np.mean(recalls)), recalls


def compute_m1(config: dict[str, Any], pe: pd.DataFrame, nu_post: pd.DataFrame) -> dict[str, Any]:
    """M1: 条件付き・緩和後・純Pt・facetラベル付与済み構造の facet 三分類 BA。

    設計図15 §3 M1。母集団: cond!='uncond' かつ n_nonPt==0（post-relax判定）。
    """
    merged = pe.merge(
        nu_post[["id", "cond", "n_nonPt"]], on=["id", "cond"], how="left", validate="one_to_one"
    )
    if merged["n_nonPt"].isna().any():
        sys.exit("ERROR: M1 の post_relax_epa.csv <-> novelty_unique_postrelax.csv join で欠損が発生 (id,cond不一致)")

    population = merged[(merged["cond"] != "uncond") & (merged["n_nonPt"] == 0)].copy()
    n_population = int(len(population))

    medians = population.groupby("facet")["EPA_post"].median()
    for f in FACETS:
        if f not in medians.index:
            sys.exit(f"ERROR (A2): M1母集団にfacet={f}が存在せず帯中央値を算出できない（縮退）")
    if not (medians[111] < medians[100] < medians[110]):
        sys.exit(
            "ERROR: M1 facet帯中央値がEPA昇順で(111)<(100)<(110)の想定(設計図15 §3 M1-2)と不一致: "
            f"{medians.to_dict()}"
        )
    th1 = float((medians[111] + medians[100]) / 2.0)
    th2 = float((medians[100] + medians[110]) / 2.0)

    y_true = population["facet"].to_numpy()
    epa_vals = population["EPA_post"].to_numpy()
    y_pred = _classify(epa_vals, th1, th2)

    class_n = {str(f): int((y_true == f).sum()) for f in FACETS}
    if any(n == 0 for n in class_n.values()):
        sys.exit(
            f"ERROR (A2 縮退検査 FAIL): M1混同行列で n=0 のクラスが存在: {class_n}。"
            " BAは報告しない。"
        )

    confusion = {}
    for f_true in FACETS:
        row = {}
        mask_true = y_true == f_true
        for f_pred in FACETS:
            row[str(f_pred)] = int(((y_true == f_true) & (y_pred == f_pred)).sum())
        confusion[str(f_true)] = row

    ba_result = _balanced_accuracy(y_true, y_pred)
    assert ba_result is not None  # 直前のA2チェックで保証済み
    ba, recalls = ba_result
    per_facet_recall = {str(f): r for f, r in zip(FACETS, recalls)}

    # --- bootstrap CI（構造単位リサンプル、seed=paper.ba_bootstrap_seed）---
    n_boot = int(config["paper"]["ba_bootstrap_n"])
    seed = int(config["paper"]["ba_bootstrap_seed"])
    rng = np.random.default_rng(seed)
    n = len(y_true)
    idx_all = np.arange(n)
    boot_bas: list[float] = []
    n_degenerate_boot = 0
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=n, replace=True)
        r = _balanced_accuracy(y_true[idx], y_pred[idx])
        if r is None:
            n_degenerate_boot += 1
            continue
        boot_bas.append(r[0])
    if not boot_bas:
        sys.exit("ERROR: M1 bootstrap が全リサンプルで縮退（クラスn=0）し、CIを算出できない")
    ci_lo, ci_hi = np.percentile(boot_bas, [2.5, 97.5])

    # --- 閾値感度: 2閾値へ同一シフト量を同時適用し 0.005 刻みでmin/max ---
    # 実装者判断（最終報告に明記）: 設計図15 §3 M1-6「2閾値を同時に±0.03の範囲で
    # 0.005刻みにシフトした格子上でBAを再計算」を、"同時に"の字義どおり
    # 「両閾値へ同一シフト量を1次元格子上で適用」と解釈した（2閾値独立の2次元格子
    # ではない）。原稿142行の既存記述「分類閾値を±0.03の範囲で動かしても」も
    # 単一の感度幅として書かれており、この解釈と整合する。
    shift_ev = float(config["paper"]["ba_threshold_sensitivity_ev"])
    step_ev = float(config["paper"]["ba_threshold_sensitivity_step_ev"])
    shifts = np.round(np.arange(-shift_ev, shift_ev + step_ev / 2.0, step_ev), 6)
    sens_detail = []
    sens_bas = []
    for s in shifts:
        yp_s = _classify(epa_vals, th1 + float(s), th2 + float(s))
        r = _balanced_accuracy(y_true, yp_s)
        if r is None:
            continue  # 縮退シフト点はスキップ（min/maxから除外、detailにも含めない）
        sens_bas.append(r[0])
        sens_detail.append({"shift_eV": float(s), "ba": r[0]})
    if not sens_bas:
        sys.exit("ERROR: M1 閾値感度スイープが全シフト点で縮退し、min/maxを算出できない")

    return {
        "population_definition": (
            "条件付き生成(cond!='uncond') かつ 緩和後(post_relax_epa.csv) かつ "
            "純Pt(n_nonPt==0, novelty_unique_postrelax.csv由来) かつ facetラベル付与済み"
        ),
        "population_n": n_population,
        "facet_band_medians_eV": {str(k): float(v) for k, v in medians.items()},
        "thresholds_eV": {"th1_111_100": th1, "th2_100_110": th2},
        "balanced_accuracy": ba,
        "per_facet_recall": per_facet_recall,
        "class_n": class_n,
        "confusion_matrix_true_rows_pred_cols": confusion,
        "ci_95_bootstrap": {
            "lo": float(ci_lo),
            "hi": float(ci_hi),
            "n_boot_requested": n_boot,
            "n_boot_used": len(boot_bas),
            "n_boot_degenerate_skipped": n_degenerate_boot,
            "seed": seed,
        },
        "threshold_sensitivity": {
            "shift_range_eV": shift_ev,
            "step_eV": step_ev,
            "shift_mode": "同一シフト量を両閾値へ同時適用(1次元格子)。実装者判断、最終報告参照",
            "min": float(np.min(sens_bas)),
            "max": float(np.max(sens_bas)),
            "n_shift_points_used": len(sens_bas),
            "n_shift_points_total": len(shifts),
            "detail": sens_detail,
        },
    }


# ---------------------------------------------------------------------------
# M2: 密度 x MAE Spearman
# ---------------------------------------------------------------------------


def compute_m2(
    config: dict[str, Any],
    pe: pd.DataFrame,
    epa_raw: pd.DataFrame,
    nu_post: pd.DataFrame,
    dataset_df: pd.DataFrame,
) -> dict[str, Any]:
    """M2: per-target MAE(緩和後・純Pt) x 学習データ密度 の Spearman rho（窓半幅3水準）。

    緩和前MAE(純Pt)版は診断として併記（設計図15 §3 M2）。
    """
    conds = sorted(pe.loc[pe["cond"] != "uncond", "cond"].unique().tolist())
    if len(conds) != 15:
        sys.exit(f"ERROR: M2 ターゲット数が設計図想定(n=15)と不一致: 実測{len(conds)} ({conds})")
    targets = {c: float(c.replace("epa_", "")) for c in conds}

    merged_post = pe.merge(
        nu_post[["id", "cond", "n_nonPt"]], on=["id", "cond"], how="left", validate="one_to_one"
    )
    if merged_post["n_nonPt"].isna().any():
        sys.exit("ERROR: M2 postrelax join で欠損が発生 (id,cond不一致)")

    mae_post: dict[str, float] = {}
    n_post: dict[str, int] = {}
    for c in conds:
        sub = merged_post[(merged_post["cond"] == c) & (merged_post["n_nonPt"] == 0)]
        if len(sub) == 0:
            sys.exit(f"ERROR: M2 postrelax 純Pt母集団が cond={c} で空")
        mae_post[c] = float((sub["EPA_post"] - targets[c]).abs().mean())
        n_post[c] = int(len(sub))

    mae_pre: dict[str, float] = {}
    n_pre: dict[str, int] = {}
    for c in conds:
        sub = epa_raw[(epa_raw["cond"] == c) & (epa_raw["n_nonPt"] == 0)]
        if len(sub) == 0:
            sys.exit(f"ERROR: M2 prerelax 純Pt母集団が cond={c} で空")
        mae_pre[c] = float((sub["EPA"] - targets[c]).abs().mean())
        n_pre[c] = int(len(sub))

    halfwidths = config["paper"]["density_window_halfwidths_ev"]
    train_epa = dataset_df["epa_eV"].to_numpy()

    density_results = {}
    for hw in halfwidths:
        densities = {c: int(np.sum((train_epa >= targets[c] - hw) & (train_epa <= targets[c] + hw))) for c in conds}
        xs = [densities[c] for c in conds]
        ys_post = [mae_post[c] for c in conds]
        ys_pre = [mae_pre[c] for c in conds]
        rho_post, p_post = spearmanr(xs, ys_post)
        rho_pre, p_pre = spearmanr(xs, ys_pre)
        density_results[str(hw)] = {
            "window_halfwidth_eV": hw,
            "density_per_target": densities,
            "spearman_postrelax": {"rho": float(rho_post), "p": float(p_post)},
            "spearman_prerelax_diagnostic": {"rho": float(rho_pre), "p": float(p_pre)},
        }

    # --- 設計図17 §10（r1追加）: train split(277構造)限定版の密度とSpearman ---
    # 既存の density_results（dataset.csv 349構造全件版、原稿の「学習データ密度」表現に
    # 対応する既存キー）は一切変更しない。以下は新規キーとして追加するのみ。
    # MAE(mae_post/mae_pre)は母集団の変更対象外（per-target達成EPAの実測値であり、
    # 密度の算出母集団=学習ラベル分布とは独立）のため、既存の mae_post/mae_pre をそのまま流用する。
    train_mask = dataset_df["split"] == "train"
    n_train_split = int(train_mask.sum())
    if n_train_split != 277:
        sys.exit(
            f"ERROR (設計図17 §10): dataset.csv の split=='train' 件数が想定(277)と不一致: "
            f"実測{n_train_split}件"
        )
    train_split_epa = dataset_df.loc[train_mask, "epa_eV"].to_numpy()

    density_results_train_split: dict[str, Any] = {}
    for hw in halfwidths:
        densities_tr = {
            c: int(np.sum((train_split_epa >= targets[c] - hw) & (train_split_epa <= targets[c] + hw)))
            for c in conds
        }
        xs_tr = [densities_tr[c] for c in conds]
        ys_post = [mae_post[c] for c in conds]
        ys_pre = [mae_pre[c] for c in conds]
        rho_post_tr, p_post_tr = spearmanr(xs_tr, ys_post)
        rho_pre_tr, p_pre_tr = spearmanr(xs_tr, ys_pre)
        density_results_train_split[str(hw)] = {
            "window_halfwidth_eV": hw,
            "density_per_target": densities_tr,
            "spearman_postrelax": {"rho": float(rho_post_tr), "p": float(p_post_tr)},
            "spearman_prerelax_diagnostic": {"rho": float(rho_pre_tr), "p": float(p_pre_tr)},
        }

    return {
        "n_targets": len(conds),
        "targets_eV": targets,
        "mae_postrelax_pure_pt_eV": mae_post,
        "mae_postrelax_pure_pt_n": n_post,
        "mae_prerelax_pure_pt_diagnostic_eV": mae_pre,
        "mae_prerelax_pure_pt_diagnostic_n": n_pre,
        "density_window_results": density_results,
        "density_definition_note_r1": (
            "設計図17 §10（原稿表現是正）: 上記density_window_resultsは dataset.csv "
            "349構造全件（train/val/test区別なし）の窓内カウント。原稿の「学習データ密度」"
            "という表現は厳密には不正確（正しくは「データセット全体のEPAラベル密度」）。"
            "ρの値自体は不変。train split限定版はdensity_window_results_train_split_n277を参照。"
        ),
        "density_window_results_train_split_n277": {
            "population_definition": "dataset.csv の split=='train' (277構造) 限定のepa_eVラベル密度",
            "n_train": n_train_split,
            "windows": density_results_train_split,
        },
    }


# ---------------------------------------------------------------------------
# M3: 3.1節の生成側集計
# ---------------------------------------------------------------------------


def _facet_epa_stats(df: pd.DataFrame, epa_col: str) -> dict[str, Any]:
    out = {}
    for f in FACETS:
        sub = df[df["facet"] == f]
        n = int(len(sub))
        out[str(f)] = {
            "mean_eV": float(sub[epa_col].mean()) if n > 0 else None,
            "sd_eV": float(sub[epa_col].std(ddof=1)) if n > 1 else (0.0 if n == 1 else None),
            "n": n,
        }
    return out


def _facet_composition(df: pd.DataFrame, facet_col: str = "facet") -> tuple[dict[str, Any], int]:
    n_total = int(len(df))
    out = {}
    for f in FACETS:
        n_f = int((df[facet_col] == f).sum())
        out[str(f)] = {"n": n_f, "pct": (100.0 * n_f / n_total) if n_total else None}
    return out, n_total


def compute_m3(
    pe: pd.DataFrame, nu_post: pd.DataFrame, recon: pd.DataFrame, dataset_df: pd.DataFrame
) -> tuple[dict[str, Any], dict[str, Any]]:
    """M3a(facet別緩和後EPA平均) / M3b(facet構成比)。設計図15 §3 M3。"""
    uncond_pe = pe[pe["cond"] == "uncond"].copy()
    merged_uncond = uncond_pe.merge(
        nu_post[["id", "cond", "unique"]], on=["id", "cond"], how="left", validate="one_to_one"
    )
    if merged_uncond["unique"].isna().any():
        sys.exit("ERROR: M3a postrelax join で unique フラグが欠損 (id,cond不一致)")

    m3a_primary_pop = merged_uncond[merged_uncond["unique"]].copy()
    m3a_secondary_pop = merged_uncond  # dedupなし全集合（緩和完了uncond全体）

    m3a = {
        "primary_unique_uncond_postrelax": {
            "definition": (
                "無条件生成・緩和後・unique集合(Stage10b post-relax unique判定)。"
                "n_nonPtフィルタなし(設計図15§3 M3aに明記なし・原稿掲載値)"
            ),
            "n": int(len(m3a_primary_pop)),
            "by_facet": _facet_epa_stats(m3a_primary_pop, "EPA_post"),
        },
        "secondary_all_relaxed_uncond": {
            "definition": "無条件生成・緩和完了全集合(dedupなし)。n_nonPtフィルタなし(診断)",
            "n": int(len(m3a_secondary_pop)),
            "by_facet": _facet_epa_stats(m3a_secondary_pop, "EPA_post"),
        },
    }

    train_comp, train_n = _facet_composition(dataset_df)

    recon_uncond_ok = recon[(recon["cond"] == "uncond") & (recon["status"] == "ok")]
    gen_primary_comp, gen_primary_n = _facet_composition(recon_uncond_ok)

    gen_secondary_comp, gen_secondary_n = _facet_composition(m3a_primary_pop)

    m3b = {
        "train_dataset": {
            "definition": "学習データセット(ds-20260808-N349)349構造のfacet構成比",
            "n": train_n,
            "by_facet": train_comp,
        },
        "primary_gen_uncond_recon_ok_prededup": {
            "definition": (
                "無条件生成のうちStage9 recon成功(status==ok)でfacet付与された全構造の構成比"
                "(dedup前、原稿掲載値)"
            ),
            "n": gen_primary_n,
            "by_facet": gen_primary_comp,
        },
        "secondary_gen_uncond_unique_postrelax": {
            "definition": "無条件生成・緩和後unique集合版の構成比(M3a主集計と同一母集団、診断)",
            "n": gen_secondary_n,
            "by_facet": gen_secondary_comp,
        },
    }

    return m3a, m3b


def compute_m3c(dataset_df: pd.DataFrame, m3a: dict[str, Any]) -> dict[str, Any]:
    """M3c(r2追加): 学習側facet別EPA統計と生成側(M3a主集計)との差・比。設計図15 §3 M3c。

    M1/M2/M4・M3a/M3bの既存ロジックには一切触れない（設計図15 r2 受け入れ条件: 再実行時の
    既出力値の決定論維持）。生成側統計はM3a主集計(unique集合)の by_facet を再計算せず参照する。
    """
    train_stats = _facet_epa_stats(dataset_df, "epa_eV")
    gen_stats = m3a["primary_unique_uncond_postrelax"]["by_facet"]

    derived: dict[str, Any] = {}
    for f in FACETS:
        f_key = str(f)
        train_mean = train_stats[f_key]["mean_eV"]
        train_sd = train_stats[f_key]["sd_eV"]
        gen_mean = gen_stats[f_key]["mean_eV"]
        if train_mean is None or gen_mean is None:
            sys.exit(f"ERROR: M3c facet={f} で mean が未算出(母集団が空)。差分を計算できない")
        if train_sd is None or train_sd == 0:
            sys.exit(f"ERROR: M3c facet={f} で学習側SDが未定義またはゼロ。比を計算できない")
        abs_diff = float(abs(gen_mean - train_mean))
        ratio = float(abs_diff / train_sd)
        derived[f_key] = {
            "gen_mean_eV": gen_mean,
            "train_mean_eV": train_mean,
            "abs_diff_mean_eV": abs_diff,
            "train_sd_eV": train_sd,
            "diff_over_train_sd_ratio": ratio,
        }

    diffs = [derived[str(f)]["abs_diff_mean_eV"] for f in FACETS]
    ratios = [derived[str(f)]["diff_over_train_sd_ratio"] for f in FACETS]

    return {
        "train_facet_epa_stats": {
            "definition": "学習データセット(ds-20260808-N349)349構造のfacet別EPAラベル(epa_eV)統計",
            "by_facet": train_stats,
        },
        "gen_facet_epa_stats_ref": {
            "definition": (
                "M3a主集計(無条件生成・緩和後・unique集合)のfacet別統計を参照(既存m3a値の流用、再計算なし)"
            ),
            "by_facet": gen_stats,
        },
        "derived_facet_diff_vs_train_sd": {
            "definition": "facet別 |生成mean - 学習mean| と、その学習側SDに対する比(設計図15§3 M3c-3)",
            "by_facet": derived,
            "abs_diff_mean_eV_range": [float(min(diffs)), float(max(diffs))],
            "diff_over_train_sd_ratio_range": [float(min(ratios)), float(max(ratios))],
        },
    }


# ---------------------------------------------------------------------------
# M4: 非Pt内訳
# ---------------------------------------------------------------------------


def _nonpt_counts(df: pd.DataFrame) -> tuple[int, int, int]:
    pos = df[df["n_nonPt"] > 0]
    n_cond = int((pos["cond"] != "uncond").sum())
    n_uncond = int((pos["cond"] == "uncond").sum())
    return n_cond, n_uncond, n_cond + n_uncond


def compute_m4(
    epa_raw: pd.DataFrame, nu_post: pd.DataFrame, gate_json: dict[str, Any]
) -> dict[str, Any]:
    """M4: 非Pt(n_nonPt>0)構造の条件付き/無条件内訳。設計図15 §3 M4, A3。"""
    checks = gate_json["checks"]["g10_10_nonpt_downstream_consistency"]["value"]
    expected_pre = checks["a_prerelax"]["n_nonpt_gt0_in_csv"]
    expected_post = checks["a_postrelax"]["n_nonpt_gt0_in_csv"]

    pre_cond, pre_uncond, pre_total = _nonpt_counts(epa_raw)
    post_cond, post_uncond, post_total = _nonpt_counts(nu_post)

    if pre_total != expected_pre:
        sys.exit(
            f"ERROR (A3 FAIL): M4 prerelax合計 {pre_total} != gate期待値 "
            f"a_prerelax.n_nonpt_gt0_in_csv={expected_pre}。数値を報告せず停止。"
        )
    if post_total != expected_post:
        sys.exit(
            f"ERROR (A3 FAIL): M4 postrelax合計 {post_total} != gate期待値 "
            f"a_postrelax.n_nonpt_gt0_in_csv={expected_post}。数値を報告せず停止。"
        )

    return {
        "prerelax": {
            "definition": "08_epa_raw/epa_raw.csv の n_nonPt>0 構造(全2944構造中)",
            "conditional": pre_cond,
            "unconditional": pre_uncond,
            "total": pre_total,
            "gate_expected_total": expected_pre,
            "a3_check": "PASS",
        },
        "postrelax": {
            "definition": "10_evaluate/stats/novelty_unique_postrelax_<gen_id>.csv の n_nonPt>0 構造",
            "conditional": post_cond,
            "unconditional": post_uncond,
            "total": post_total,
            "gate_expected_total": expected_post,
            "a3_check": "PASS",
        },
    }


# ---------------------------------------------------------------------------
# A4: M3a/M3bのn整合チェック
# ---------------------------------------------------------------------------


def check_a4(m3a: dict[str, Any], m3b: dict[str, Any]) -> dict[str, Any]:
    n_primary = m3a["primary_unique_uncond_postrelax"]["n"]
    n_secondary = m3a["secondary_all_relaxed_uncond"]["n"]
    n_m3b_primary = m3b["primary_gen_uncond_recon_ok_prededup"]["n"]
    n_m3b_secondary = m3b["secondary_gen_uncond_unique_postrelax"]["n"]

    checks = {
        "m3a_primary_le_secondary": n_primary <= n_secondary,
        "m3b_primary_le_1013": n_m3b_primary <= 1013,
        "m3b_secondary_eq_m3a_primary": n_m3b_secondary == n_primary,
    }
    if not all(checks.values()):
        sys.exit(f"ERROR (A4 FAIL): M3a/M3b の n 整合チェックで不一致: {checks}")
    return {"status": "PASS", "checks": checks, "values": {
        "m3a_primary_n": n_primary,
        "m3a_secondary_n": n_secondary,
        "m3b_primary_n": n_m3b_primary,
        "m3b_secondary_n": n_m3b_secondary,
    }}


# ---------------------------------------------------------------------------
# 出力
# ---------------------------------------------------------------------------


def _write_summary_md(path: Path, gen_id: str, m1, m2, m3a, m3b, m3c, m4) -> None:
    lines = []
    lines.append("# Stage 12 第1バッチ 原稿数値サマリ（M1-M4）")
    lines.append("")
    lines.append(f"- gen_id: {gen_id}")
    lines.append("- 設計図: docs/design/15_stage12_paper_metrics.md")
    lines.append("- 本表は原稿差し替え用ドラフト。manuscript/draft_v4.md への反映は親が別途行う。")
    lines.append("")
    lines.append("## 原稿行番号 -> 旧値 -> 新値 対応表")
    lines.append("")
    lines.append("| 原稿箇所 | 旧値 | 新値 |")
    lines.append("|---|---|---|")
    lines.append(
        f"| Abstract 29行 / 3.2節140行・222行: facet三分類 balanced accuracy | 96.8% | "
        f"{m1['balanced_accuracy']*100:.1f}% (95%CI [{m1['ci_95_bootstrap']['lo']*100:.1f}, "
        f"{m1['ci_95_bootstrap']['hi']*100:.1f}]%, n={m1['population_n']}) |"
    )
    lines.append(
        f"| 3.2節140行: 分類閾値±0.03での感度 | 94.3〜98.1% | "
        f"{m1['threshold_sensitivity']['min']*100:.1f}〜{m1['threshold_sensitivity']['max']*100:.1f}% |"
    )
    lines.append(
        "| 3.2節146行: Spearman rho(密度xMAE, n=15) | rho=-0.67〜-0.74 (p<0.01) | " +
        "; ".join(
            f"hw={hw}: rho={m2['density_window_results'][hw]['spearman_postrelax']['rho']:.3f} "
            f"(p={m2['density_window_results'][hw]['spearman_postrelax']['p']:.4f})"
            for hw in m2['density_window_results']
        ) + " |"
    )
    m3a_p = m3a["primary_unique_uncond_postrelax"]["by_facet"]
    lines.append(
        f"| 3.1節128行: facet別緩和後EPA平均(unique集合, n={m3a['primary_unique_uncond_postrelax']['n']}) | "
        f"(111)-5.291/(100)-5.102/(110)-4.811 | "
        f"(111){m3a_p['111']['mean_eV']:.3f}/(100){m3a_p['100']['mean_eV']:.3f}/(110){m3a_p['110']['mean_eV']:.3f}"
        f" eV/atom |"
    )
    m3c_train = m3c["train_facet_epa_stats"]["by_facet"]
    m3c_derived = m3c["derived_facet_diff_vs_train_sd"]["by_facet"]
    diff_lo, diff_hi = m3c["derived_facet_diff_vs_train_sd"]["abs_diff_mean_eV_range"]
    ratio_lo, ratio_hi = m3c["derived_facet_diff_vs_train_sd"]["diff_over_train_sd_ratio_range"]
    lines.append(
        f"| 3.1節128行後半(r2/M3c): 学習側facet別EPA平均/SD・生成側との差・学習SD比 | "
        f"学習(111)-5.287/(100)-5.072/(110)-4.785 eV/atom; 差0.004〜0.029 eV/atom "
        f"(学習側帯内SD 0.059/0.073/0.088 eV/atomの0.07〜0.40倍) | "
        f"学習(111){m3c_train['111']['mean_eV']:.3f}±{m3c_train['111']['sd_eV']:.3f}/"
        f"(100){m3c_train['100']['mean_eV']:.3f}±{m3c_train['100']['sd_eV']:.3f}/"
        f"(110){m3c_train['110']['mean_eV']:.3f}±{m3c_train['110']['sd_eV']:.3f} eV/atom; "
        f"差(111){m3c_derived['111']['abs_diff_mean_eV']:.3f}/"
        f"(100){m3c_derived['100']['abs_diff_mean_eV']:.3f}/"
        f"(110){m3c_derived['110']['abs_diff_mean_eV']:.3f} eV/atom "
        f"(範囲{diff_lo:.3f}〜{diff_hi:.3f}); "
        f"学習SD比(111){m3c_derived['111']['diff_over_train_sd_ratio']:.2f}/"
        f"(100){m3c_derived['100']['diff_over_train_sd_ratio']:.2f}/"
        f"(110){m3c_derived['110']['diff_over_train_sd_ratio']:.2f} "
        f"(範囲{ratio_lo:.2f}〜{ratio_hi:.2f}) |"
    )
    train_c = m3b["train_dataset"]["by_facet"]
    gen_c = m3b["primary_gen_uncond_recon_ok_prededup"]["by_facet"]
    lines.append(
        f"| 3.1節130行: facet構成比(学習側/生成側, n_gen={m3b['primary_gen_uncond_recon_ok_prededup']['n']}) | "
        f"学習(111)23.6%/(100)25.8%/(110)50.6% ; 生成(111)15.0%/(100)14.9%/(110)70.1% | "
        f"学習(111){train_c['111']['pct']:.1f}%/(100){train_c['100']['pct']:.1f}%/(110){train_c['110']['pct']:.1f}% ; "
        f"生成(111){gen_c['111']['pct']:.1f}%/(100){gen_c['100']['pct']:.1f}%/(110){gen_c['110']['pct']:.1f}% |"
    )
    pre = m4["prerelax"]
    lines.append(
        f"| 3.5節214行: 非Pt混入内訳(prerelax) | 26件(条件付き15/無条件11) | "
        f"{pre['total']}件(条件付き{pre['conditional']}/無条件{pre['unconditional']}) |"
    )
    lines.append("")
    lines.append("## 詳細数値は同ディレクトリの manuscript_metrics_<gen_id>.json を参照。")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run(config: dict[str, Any]) -> None:
    # 正本アーム固定（gen_id非依存。load_inputs()のコメント参照。設計図17タスク委任時の要請）
    gen_id = config["paper"]["canonical_gen_id"]

    inputs = load_inputs(config)
    pe = inputs["pe"]
    recon = inputs["recon"]
    dataset_df = inputs["dataset_df"]
    epa_raw = inputs["epa_raw"]
    nu_post = inputs["nu_post"]
    gate_json = inputs["gate_json"]
    a1_report = inputs["a1_report"]

    print("=== A1: 入力実測確認 ===")
    for k, v in a1_report.items():
        if "n_rows" in v:
            print(f"  {k}: n_rows={v['n_rows']}, columns={v['columns']}")
        else:
            print(f"  {k}: {v}")

    m1 = compute_m1(config, pe, nu_post)
    print(f"=== M1 done: BA={m1['balanced_accuracy']:.4f} n={m1['population_n']} ===")

    m2 = compute_m2(config, pe, epa_raw, nu_post, dataset_df)
    print("=== M2 done ===")

    m3a, m3b = compute_m3(pe, nu_post, recon, dataset_df)
    print("=== M3 done ===")

    m3c = compute_m3c(dataset_df, m3a)
    print("=== M3c done (r2追加) ===")

    m4 = compute_m4(epa_raw, nu_post, gate_json)
    print(f"=== M4 done: prerelax total={m4['prerelax']['total']} postrelax total={m4['postrelax']['total']} ===")

    a4_check = check_a4(m3a, m3b)
    print(f"=== A4 check: {a4_check['status']} {a4_check['checks']} ===")

    output_dir = PROJECT_ROOT / "12_paper" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "meta": {
            "gen_id": gen_id,
            "registry_gen_id_at_run_time": config["registry"]["gen_id"],  # 参考情報。gen_idと不一致でも正常（設計図17参照）
            "dataset_id": config["registry"]["dataset_id"],
            "design_ref": "docs/design/15_stage12_paper_metrics.md, docs/design/17_stage12_paper_metrics_batch2.md §10/§11",
        },
        "acceptance_checks": {
            "A1_input_realized": a1_report,
            "A2_m1_confusion_class_nonzero": "PASS (see m1.class_n)",
            "A3_m4_total_match_gate": "PASS (see m4.*.a3_check)",
            "A4_n_consistency": a4_check,
            "A5_population_definitions": "各指標配下の definition/population_definition フィールドに埋め込み済み",
        },
        "m1_facet_balanced_accuracy": m1,
        "m2_density_mae_spearman": m2,
        "m3a_facet_epa_mean": m3a,
        "m3b_facet_composition": m3b,
        "m3c": m3c,
        "m4_nonpt_breakdown": m4,
    }

    json_path = output_dir / f"manuscript_metrics_{gen_id}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Wrote {json_path}")

    summary_path = output_dir / "manuscript_metrics_summary.md"
    _write_summary_md(summary_path, gen_id, m1, m2, m3a, m3b, m3c, m4)
    print(f"Wrote {summary_path}")
