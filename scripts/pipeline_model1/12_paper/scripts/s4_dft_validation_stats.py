#!/usr/bin/env python3
"""Stage 12 (12_paper) 第3バッチ: DFT検証統計の収載（substage s4）。

Stage 11 で確定済みの MACE vs DFT 検証統計（トラック D / healed / V）を
`12_paper` の出力として収載する。数値の再定義・独自の丸め・外れ値除外は行わない
（Stage 11 確定値の転記＋facet別分解のみが職掌。設計図27 §7）。

パラメータはすべて config['paper']['dft_validation'] から注入する（CLIデフォルト値
禁止、プロジェクト実装規約）。実行は `runner.py --stage 12_paper` 経由のみ
（`--stage-args "--substage s4"`）。

整合検査 I1〜I6（設計図27 §3.3）を全実行し、1つでもFAILなら出力を書かず exit≠0
にする（G-27-1）。あわせて LESSONS C12（必ず落ちる入力で落ちるか）/ C13（必ず通る
べき入力で通るか、および facet 分解の退化検算）を tmp/ 配下の一時破壊コピーで実測し
`dft_validation_c12c13_probe.json` として記録する（G-27-2/G-27-3）。

I4 の符号規約（設計図27 §3.3 注記）: CSV 実測により delta_eV = EPA_dft - EPA_mace_post
であることを確定した（`EPA_mace_post - EPA_dft` ではない。設計図27へ追記済み・
実装者判断は不要な事実確定であり§7の追記許可の範囲内）。

I3 の「MAE」の読み（実装判断・最終報告参照）: facet 分解の保存則
Σ_f(n_f・MAE_f) == n_track・MAE の右辺 MAE は、同一データから再計算した全体MAEでは
なく stats JSON の `mae_eV`（既に検証済みの外部参照値）を用いる。facet 別 MAE と
全体 MAE を同一の（汚染されうる）データから再計算すると、両者は代数的恒等式で
常に一致してしまい「delta_eV 1行への摂動」で検査が原理的に落ちない
（LESSONS C12）。stats JSON の mae_eV を右辺に固定することで、facet 分解が
公式値を正しく再構成しているかを検証する、摂動に対して破れうる検査になる。

Design reference: docs/design/27_paper_dft_validation_stats.md §3, §5, §6, §9
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_CSV_COLUMNS = [
    "id",
    "cond",
    "facet",
    "status",
    "n_ionic",
    "n_continuation",
    "max_force_eVA",
    "N_top",
    "E_SP_dft_toten",
    "E_SP_dft",
    "entropy_term_eV_per_atom",
    "EPA_dft",
    "EPA_mace_post",
    "delta_eV",
    "epa_raw_stage8",
    "relax_dir",
    "sp_dir",
]

# collect.py の result["status"] = "converged" if (...) else "nonconverged"
# （11_dft/scripts/collect.py）由来の想定値集合。これ以外の値は即例外（C1）。
ALLOWED_STATUS_VALUES = {"converged", "nonconverged"}

NOVELTY_EXPECTED_COLUMNS = [
    "id",
    "cond",
    "facet",
    "N_top_mace",
    "N_top_dft",
    "novel_postrelax_mace",
    "novel_postdft",
    "matched_ref_material_id_mace",
    "matched_ref_material_id_dft",
    "status",
]


class InputIntegrityError(Exception):
    """C1: silent fallback禁止のための即例外（header不一致・facet不許容値・status想定外値）。"""


# ---------------------------------------------------------------------------
# 入力ローダ（header/型の実測確認込み）
# ---------------------------------------------------------------------------


def load_track_csv(path: Path) -> pd.DataFrame:
    """dft_epa_{track}.csv を読み、header・status値集合を検査する（設計図27 §3.2-2b）。"""
    if not path.exists():
        raise InputIntegrityError(f"入力が存在しない: {path}")
    df = pd.read_csv(path)
    if list(df.columns) != EXPECTED_CSV_COLUMNS:
        raise InputIntegrityError(
            f"{path}: header不一致(設計図27 §2の17列を想定)。実測={list(df.columns)}"
        )
    observed_status = set(df["status"].astype(str).unique().tolist())
    unexpected = observed_status - ALLOWED_STATUS_VALUES
    if unexpected:
        raise InputIntegrityError(
            f"{path}: status列に想定外の値: {sorted(unexpected)} "
            f"(許容={sorted(ALLOWED_STATUS_VALUES)})"
        )
    return df


def load_novelty_csv(path: Path) -> pd.DataFrame:
    """post_dft_novelty.csv を読み、header・bool列の値集合を検査する。"""
    if not path.exists():
        raise InputIntegrityError(f"入力が存在しない: {path}")
    df = pd.read_csv(path)
    if list(df.columns) != NOVELTY_EXPECTED_COLUMNS:
        raise InputIntegrityError(
            f"{path}: header不一致(設計図22出力仕様10列を想定)。実測={list(df.columns)}"
        )
    for col in ("novel_postrelax_mace", "novel_postdft"):
        as_str = df[col].astype(str)
        unique_vals = set(as_str.unique().tolist())
        unexpected = unique_vals - {"True", "False"}
        if unexpected:
            raise InputIntegrityError(
                f"{path}: {col} に True/False 以外の値: {sorted(unexpected)}"
            )
        df[col] = as_str.map({"True": True, "False": False})
    return df


# ---------------------------------------------------------------------------
# bootstrap CI（11_dft/scripts/collect.py:436 `_bootstrap_ci_1d` の物理コピー。
# プロジェクトCLAUDE.md 自己完結の原則#3。設計図27 §3.2-2c で明示された手法一致要求）
# ---------------------------------------------------------------------------


def _bootstrap_ci_1d(
    values: list[float], seed: int, n_boot: int, statistic: Callable[[np.ndarray], float]
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return (float("nan"), float("nan"))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats[b] = statistic(arr[idx])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def compute_facet_breakdown(
    df_adopted: pd.DataFrame, allowed_facets: list[str], n_boot: int, seed: int
) -> dict[str, Any]:
    """facet別内訳: n_f・MAE_f(mean|delta_eV|)・bootstrap 95%CI（設計図27 §3.2-2c）。

    facet値が allowed_facets に無ければ即例外（C1）。
    """
    facet_str = df_adopted["facet"].astype(int).astype(str)
    observed = set(facet_str.unique().tolist())
    not_allowed = observed - set(allowed_facets)
    if not_allowed:
        raise InputIntegrityError(
            f"facet値がallowed_facetsに無い: {sorted(not_allowed)} (allowed={allowed_facets})"
        )
    out: dict[str, Any] = {}
    for f in allowed_facets:
        sub = df_adopted[facet_str == f]
        n_f = int(len(sub))
        if n_f == 0:
            out[f] = {"n": 0, "mae_eV": None, "mae_eV_ci95": None}
            continue
        raw_deltas = sub["delta_eV"].to_numpy(dtype=float)
        mae_f = float(np.mean(np.abs(raw_deltas)))
        ci = _bootstrap_ci_1d(
            raw_deltas.tolist(), seed, n_boot, lambda a: float(np.mean(np.abs(a)))
        )
        out[f] = {"n": n_f, "mae_eV": mae_f, "mae_eV_ci95": list(ci)}
    return out


# ---------------------------------------------------------------------------
# 整合検査 I1〜I6（設計図27 §3.3）
# ---------------------------------------------------------------------------


def check_i1(n_csv_adopted: int, n_json: int, n_yaml: int) -> dict[str, Any]:
    ok = n_csv_adopted == n_json == n_yaml
    return {"ok": bool(ok), "n_csv_adopted": n_csv_adopted, "n_json": n_json, "n_yaml": n_yaml}


def check_i2(df_adopted: pd.DataFrame, mae_json: float, rtol: float) -> dict[str, Any]:
    deltas = df_adopted["delta_eV"].to_numpy(dtype=float)
    mae_recomputed = float(np.mean(np.abs(deltas)))
    rel_err = abs(mae_recomputed - mae_json) / abs(mae_json) if mae_json != 0 else abs(
        mae_recomputed - mae_json
    )
    ok = rel_err <= rtol
    return {
        "ok": bool(ok),
        "mae_recomputed_eV": mae_recomputed,
        "mae_json_eV": mae_json,
        "rel_err": rel_err,
        "rtol": rtol,
    }


def check_i3(
    facet_breakdown: dict[str, Any], n_track: int, mae_json: float, rtol: float
) -> dict[str, Any]:
    sum_n = sum(v["n"] for v in facet_breakdown.values())
    sum_n_mae = sum(v["n"] * v["mae_eV"] for v in facet_breakdown.values() if v["n"] > 0)
    rhs = n_track * mae_json
    rel_err = abs(sum_n_mae - rhs) / abs(rhs) if rhs != 0 else abs(sum_n_mae - rhs)
    ok = (sum_n == n_track) and (rel_err <= rtol)
    return {
        "ok": bool(ok),
        "sum_n": sum_n,
        "n_track": n_track,
        "sum_n_times_mae_f": sum_n_mae,
        "n_track_times_mae_json": rhs,
        "rel_err": rel_err,
        "rtol": rtol,
    }


def check_i4(df_adopted: pd.DataFrame, rtol: float) -> dict[str, Any]:
    dft = df_adopted["EPA_dft"].to_numpy(dtype=float)
    mace = df_adopted["EPA_mace_post"].to_numpy(dtype=float)
    delta = df_adopted["delta_eV"].to_numpy(dtype=float)
    expected = dft - mace  # 符号規約: delta_eV == EPA_dft - EPA_mace_post（CSV実測で確定）
    denom = np.maximum(np.abs(expected), 1e-12)
    rel_err = np.abs(delta - expected) / denom
    mismatch_mask = rel_err > rtol
    ok = not bool(mismatch_mask.any())
    return {
        "ok": ok,
        "n_checked": int(len(df_adopted)),
        "n_mismatch": int(mismatch_mask.sum()),
        "mismatched_ids": df_adopted.loc[mismatch_mask, "id"].tolist(),
        "max_rel_err": float(rel_err.max()) if len(rel_err) else 0.0,
        "rtol": rtol,
        "sign_convention": "delta_eV == EPA_dft - EPA_mace_post",
    }


def check_i5(novelty_df: pd.DataFrame, novelty_expected_n: int, d_ids: set[str]) -> dict[str, Any]:
    n_rows = int(len(novelty_df))
    novelty_ids = set(novelty_df["id"].tolist())
    n_match = n_rows == novelty_expected_n
    id_set_match = novelty_ids == d_ids
    ok = n_match and id_set_match
    return {
        "ok": bool(ok),
        "n_rows": n_rows,
        "novelty_expected_n": novelty_expected_n,
        "n_match": bool(n_match),
        "id_set_match": bool(id_set_match),
        "novelty_only_ids": sorted(novelty_ids - d_ids),
        "d_only_ids": sorted(d_ids - novelty_ids),
    }


def check_i6(transcription: dict[str, Any], original_stats: dict[str, Any]) -> dict[str, Any]:
    mismatches = {}
    for k, v in original_stats.items():
        tv = transcription.get(k, "__MISSING__")
        if tv != v:
            mismatches[k] = {"transcription": tv, "original": v}
    ok = not mismatches
    return {"ok": bool(ok), "n_keys_checked": len(original_stats), "mismatches": mismatches}


# ---------------------------------------------------------------------------
# トラック単位の処理
# ---------------------------------------------------------------------------


def process_track(
    track: str, stats_path: Path, csv_path: Path, cfg: dict[str, Any]
) -> dict[str, Any]:
    if not stats_path.exists():
        raise InputIntegrityError(f"入力が存在しない: {stats_path}")
    stats_json = json.loads(stats_path.read_text(encoding="utf-8"))

    df = load_track_csv(csv_path)
    df_adopted = df[df["status"] == "converged"].copy()
    n_csv_adopted = int(len(df_adopted))
    n_json = int(stats_json["n_converged"])
    n_yaml = int(cfg["expected_n"][track])
    i1 = check_i1(n_csv_adopted, n_json, n_yaml)

    mae_json = stats_json.get("mae_eV")
    if mae_json is None:
        raise InputIntegrityError(
            f"{stats_path}: mae_eV が null(n_converged<2 は本設計図の対象外・実測想定外)"
        )
    i2 = check_i2(df_adopted, mae_json, cfg["recompute_rtol"])

    facet_bd = compute_facet_breakdown(
        df_adopted, cfg["allowed_facets"], int(stats_json["n_bootstrap"]), int(stats_json["bootstrap_seed"])
    )
    i3 = check_i3(facet_bd, n_csv_adopted, mae_json, cfg["recompute_rtol"])

    i4 = check_i4(df_adopted, cfg["recompute_rtol"])

    transcription = dict(stats_json)
    transcription["mae_meV"] = mae_json * 1000.0
    i6 = check_i6(transcription, stats_json)

    return {
        "stats_json": stats_json,
        "df_adopted": df_adopted,
        "transcription": transcription,
        "facet_breakdown": facet_bd,
        "checks": {"I1": i1, "I2": i2, "I3": i3, "I4": i4, "I6": i6},
    }


# ---------------------------------------------------------------------------
# structures_D / novelty 集計ブロック（設計図27 §3.2 step3/4）
# ---------------------------------------------------------------------------


def build_structures_d(d_adopted: pd.DataFrame, novelty_df: pd.DataFrame) -> list[dict[str, Any]]:
    merged = d_adopted.merge(
        novelty_df[["id", "cond", "facet", "novel_postrelax_mace", "novel_postdft"]],
        on="id",
        how="inner",
        suffixes=("", "_novelty"),
        validate="one_to_one",
    )
    mismatch = merged[
        (merged["cond"] != merged["cond_novelty"])
        | (merged["facet"].astype(int).astype(str) != merged["facet_novelty"].astype(int).astype(str))
    ]
    if len(mismatch) > 0:
        raise InputIntegrityError(
            "structures_D構築時にcond/facetがdft_epa_D.csvとpost_dft_novelty.csvで不一致: "
            f"ids={mismatch['id'].tolist()}"
        )
    rows = []
    for _, r in merged.iterrows():
        rows.append(
            {
                "id": r["id"],
                "cond": r["cond"],
                "facet": str(int(r["facet"])),
                "EPA_dft": float(r["EPA_dft"]),
                "EPA_mace_post": float(r["EPA_mace_post"]),
                "delta_eV": float(r["delta_eV"]),
                "novel_postrelax_mace": bool(r["novel_postrelax_mace"]),
                "novel_postdft": bool(r["novel_postdft"]),
            }
        )
    return rows


def build_novelty_aggregate(novelty_df: pd.DataFrame) -> dict[str, Any]:
    n_total = int(len(novelty_df))
    novel_postdft_true = int(novelty_df["novel_postdft"].sum())
    novel_postrelax_mace_true = int(novelty_df["novel_postrelax_mace"].sum())
    mace_novel_to_dft_nonnovel = int(
        ((novelty_df["novel_postrelax_mace"]) & (~novelty_df["novel_postdft"])).sum()
    )
    mace_nonnovel_to_dft_novel = int(
        ((~novelty_df["novel_postrelax_mace"]) & (novelty_df["novel_postdft"])).sum()
    )
    return {
        "n_total": n_total,
        "novel_postdft_true_count": novel_postdft_true,
        "novel_postrelax_mace_true_count": novel_postrelax_mace_true,
        "transition_mace_novel_to_dft_nonnovel": mace_novel_to_dft_nonnovel,
        "transition_mace_nonnovel_to_dft_novel": mace_nonnovel_to_dft_novel,
        "note": "合格閾値なし(設計図22 A-N9事前登録どおり記述統計として報告のみ)",
    }


# ---------------------------------------------------------------------------
# C12/C13 破壊・退化コピーによる計器較正（tmp/限定。設計図27 §5 G-27-2/G-27-3）
# ---------------------------------------------------------------------------


def _corrupt_delete_row(src: Path, dst: Path, row_index: int = 0) -> None:
    df = pd.read_csv(src)
    df = df.drop(df.index[row_index]).reset_index(drop=True)
    df.to_csv(dst, index=False)


def _corrupt_delta_plus(src: Path, dst: Path, amount: float = 0.01, row_index: int = 0) -> None:
    df = pd.read_csv(src)
    df.loc[df.index[row_index], "delta_eV"] = df.loc[df.index[row_index], "delta_eV"] + amount
    df.to_csv(dst, index=False)


def _corrupt_facet_value(src: Path, dst: Path, row_index: int = 0) -> None:
    df = pd.read_csv(src)
    df.loc[df.index[row_index], "facet"] = 112
    df.to_csv(dst, index=False)


def _corrupt_json_value(src: Path, dst: Path, key: str = "mae_eV", epsilon: float = 1e-6) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    data[key] = data[key] + epsilon
    dst.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _facet_all_111_copy(src: Path, dst: Path) -> None:
    df = pd.read_csv(src)
    df["facet"] = 111
    df.to_csv(dst, index=False)


def run_c12_c13_probes(
    cfg: dict[str, Any],
    track_paths: dict[str, dict[str, Path]],
    real_track_results: dict[str, Any],
    real_novelty_df: pd.DataFrame,
    real_checks_flat: dict[str, Any],
) -> dict[str, Any]:
    tmp_dir = PROJECT_ROOT / "tmp" / "s4_dft_validation_probe"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    d_csv_path = track_paths["D"]["csv"]
    d_stats_path = track_paths["D"]["stats"]
    stats_d = real_track_results["D"]["stats_json"]
    n_boot_d = int(stats_d["n_bootstrap"])
    seed_d = int(stats_d["bootstrap_seed"])

    c12: list[dict[str, Any]] = []

    # --- 1) 行1件削除 -> I1, I5 ---
    p1 = tmp_dir / "dft_epa_D_row_deleted.csv"
    _corrupt_delete_row(d_csv_path, p1)
    df1 = load_track_csv(p1)
    df1_adopted = df1[df1["status"] == "converged"].copy()
    i1_probe = check_i1(len(df1_adopted), stats_d["n_converged"], cfg["expected_n"]["D"])
    c12.append(
        {
            "check_id": "I1",
            "corruption": "dft_epa_D.csv から1行削除",
            "expected": "FAIL",
            "observed": "PASS" if i1_probe["ok"] else "FAIL",
            "detail": i1_probe,
        }
    )
    d_ids_probe = set(df1_adopted["id"].tolist())
    i5_probe = check_i5(real_novelty_df, cfg["novelty_expected_n"], d_ids_probe)
    c12.append(
        {
            "check_id": "I5",
            "corruption": "dft_epa_D.csv から1行削除(id集合の突合先をこの破壊コピーに差替え)",
            "expected": "FAIL",
            "observed": "PASS" if i5_probe["ok"] else "FAIL",
            "detail": i5_probe,
        }
    )

    # --- 2) delta_eV 1行に+0.01 -> I2, I3, I4 ---
    p2 = tmp_dir / "dft_epa_D_delta_plus.csv"
    _corrupt_delta_plus(d_csv_path, p2)
    df2 = load_track_csv(p2)
    df2_adopted = df2[df2["status"] == "converged"].copy()
    i2_probe = check_i2(df2_adopted, stats_d["mae_eV"], cfg["recompute_rtol"])
    c12.append(
        {
            "check_id": "I2",
            "corruption": "dft_epa_D.csv のdelta_eV 1行に+0.01加算",
            "expected": "FAIL",
            "observed": "PASS" if i2_probe["ok"] else "FAIL",
            "detail": i2_probe,
        }
    )
    facet_bd2 = compute_facet_breakdown(df2_adopted, cfg["allowed_facets"], n_boot_d, seed_d)
    i3_probe = check_i3(facet_bd2, len(df2_adopted), stats_d["mae_eV"], cfg["recompute_rtol"])
    c12.append(
        {
            "check_id": "I3",
            "corruption": "dft_epa_D.csv のdelta_eV 1行に+0.01加算",
            "expected": "FAIL",
            "observed": "PASS" if i3_probe["ok"] else "FAIL",
            "detail": i3_probe,
        }
    )
    i4_probe = check_i4(df2_adopted, cfg["recompute_rtol"])
    c12.append(
        {
            "check_id": "I4",
            "corruption": "dft_epa_D.csv のdelta_eV 1行に+0.01加算",
            "expected": "FAIL",
            "observed": "PASS" if i4_probe["ok"] else "FAIL",
            "detail": i4_probe,
        }
    )

    # --- 3) facet 1行を"112"に書換 -> allowed_facets 検査（I1-I6外だが設計図27 §5で明示要求）---
    p3 = tmp_dir / "dft_epa_D_facet112.csv"
    _corrupt_facet_value(d_csv_path, p3)
    df3 = load_track_csv(p3)
    df3_adopted = df3[df3["status"] == "converged"].copy()
    try:
        compute_facet_breakdown(df3_adopted, cfg["allowed_facets"], n_boot_d, seed_d)
        af_observed = "PASS"
        af_detail: dict[str, Any] = {"raised": False}
    except InputIntegrityError as e:
        af_observed = "FAIL"
        af_detail = {"raised": True, "error": str(e)}
    c12.append(
        {
            "check_id": "allowed_facets",
            "corruption": 'dft_epa_D.csv のfacet列1行を"112"に書換',
            "expected": "FAIL",
            "observed": af_observed,
            "detail": af_detail,
        }
    )

    # --- 4) stats JSON の値を微小変更したコピーと突合 -> I6 ---
    p4 = tmp_dir / "mace_vs_dft_stats_D_corrupted.json"
    _corrupt_json_value(d_stats_path, p4)
    corrupted_stats = json.loads(p4.read_text(encoding="utf-8"))
    i6_probe = check_i6(real_track_results["D"]["transcription"], corrupted_stats)
    c12.append(
        {
            "check_id": "I6",
            "corruption": "mace_vs_dft_stats_D.json のmae_eVを微小変更したコピーと転記値を突合",
            "expected": "FAIL",
            "observed": "PASS" if i6_probe["ok"] else "FAIL",
            "detail": i6_probe,
        }
    )

    # --- C13: 実入力(無改変)で I1〜I6 全PASS ---
    c13_real_pass = {
        "expected": "PASS",
        "observed": "PASS" if all(v["ok"] for v in real_checks_flat.values()) else "FAIL",
        "checks_ok": {k: v["ok"] for k, v in real_checks_flat.items()},
    }

    # --- C13: 退化検算(facet全行"111"化) -> MAE_111 == 全体MAE(rtol内) かつ I3成立 ---
    p5 = tmp_dir / "dft_epa_D_facet_all_111.csv"
    _facet_all_111_copy(d_csv_path, p5)
    df5 = load_track_csv(p5)
    df5_adopted = df5[df5["status"] == "converged"].copy()
    facet_bd5 = compute_facet_breakdown(df5_adopted, cfg["allowed_facets"], n_boot_d, seed_d)
    mae_overall_5 = float(np.mean(np.abs(df5_adopted["delta_eV"].to_numpy(dtype=float))))
    mae_111 = facet_bd5["111"]["mae_eV"]
    i3_degenerate = check_i3(facet_bd5, len(df5_adopted), stats_d["mae_eV"], cfg["recompute_rtol"])
    rel_err_111 = (
        abs(mae_111 - mae_overall_5) / abs(mae_overall_5) if mae_overall_5 != 0 else abs(mae_111 - mae_overall_5)
    )
    degenerate_ok = (
        facet_bd5["100"]["n"] == 0
        and facet_bd5["110"]["n"] == 0
        and rel_err_111 <= cfg["recompute_rtol"]
        and i3_degenerate["ok"]
    )
    c13_degenerate = {
        "expected": "PASS",
        "observed": "PASS" if degenerate_ok else "FAIL",
        "mae_111_eV": mae_111,
        "mae_overall_recomputed_eV": mae_overall_5,
        "rel_err_111_vs_overall": rel_err_111,
        "facet_breakdown": facet_bd5,
        "i3_check": i3_degenerate,
    }

    return {
        "c12": c12,
        "c13": {
            "real_input_all_pass": c13_real_pass,
            "degenerate_facet_all_111": c13_degenerate,
        },
    }


# ---------------------------------------------------------------------------
# summary md
# ---------------------------------------------------------------------------


def _fmt_mev(value_ev: float, decimals: int) -> str:
    return f"{value_ev * 1000.0:.{decimals}f}"


def _write_summary_md(
    path: Path,
    gen_id: str,
    cfg: dict[str, Any],
    track_results: dict[str, Any],
    novelty_agg: dict[str, Any],
    checks_flat: dict[str, Any],
) -> None:
    dec = int(cfg["report_decimals_mev"])
    lines = []
    lines.append(f"# DFT検証統計 summary（{gen_id}）")
    lines.append("")
    lines.append("設計図27（12_paper substage s4）。Stage 11 確定値の転記＋facet別分解。数値の再定義なし。")
    lines.append("")
    lines.append("## トラック別（n / MAE meV/atom(95%CI) / Pearson r / Spearman rho）")
    lines.append("")
    lines.append("| track | n | MAE meV/atom (95%CI) | Pearson r | Spearman rho |")
    lines.append("|---|---|---|---|---|")
    for t in cfg["tracks"]:
        s = track_results[t]["stats_json"]
        mae_str = f"{_fmt_mev(s['mae_eV'], dec)} ({_fmt_mev(s['mae_eV_ci95'][0], dec)}, {_fmt_mev(s['mae_eV_ci95'][1], dec)})"
        lines.append(
            f"| {t} | {s['n_converged']} | {mae_str} | {s['pearson_r']:.4f} | {s['spearman_rho']:.4f} |"
        )
    lines.append("")
    lines.append("## facet別内訳（n・MAE meV/atom(95%CI)を必ず併記）")
    lines.append("")
    lines.append("| track | facet | n | MAE meV/atom (95%CI) |")
    lines.append("|---|---|---|---|")
    for t in cfg["tracks"]:
        fb = track_results[t]["facet_breakdown"]
        for f in cfg["allowed_facets"]:
            v = fb[f]
            if v["n"] == 0:
                lines.append(f"| {t} | {f} | 0 | N/A |")
                continue
            mae_str = f"{_fmt_mev(v['mae_eV'], dec)} ({_fmt_mev(v['mae_eV_ci95'][0], dec)}, {_fmt_mev(v['mae_eV_ci95'][1], dec)})"
            lines.append(f"| {t} | {f} | {v['n']} | {mae_str} |")
    lines.append("")
    lines.append("## novelty再判定（設計図22, トラックD）")
    lines.append("")
    lines.append(
        f"- n_total={novelty_agg['n_total']}, "
        f"novel_postdft(True)={novelty_agg['novel_postdft_true_count']}, "
        f"novel_postrelax_mace(True)={novelty_agg['novel_postrelax_mace_true_count']}"
    )
    lines.append(
        f"- 遷移: mace novel→dft non-novel = {novelty_agg['transition_mace_novel_to_dft_nonnovel']}件, "
        f"mace non-novel→dft novel = {novelty_agg['transition_mace_nonnovel_to_dft_novel']}件"
    )
    lines.append(f"- {novelty_agg['note']}")
    lines.append("")
    lines.append("## 整合検査 I1〜I6")
    lines.append("")
    lines.append("| check | ok |")
    lines.append("|---|---|")
    for k in ("I1", "I2", "I3", "I4", "I5", "I6"):
        lines.append(f"| {k} | {checks_flat[k]['ok']} |")
    lines.append("")
    lines.append("## 詳細数値は同ディレクトリの dft_validation_<gen_id>.json を参照。")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# エントリポイント
# ---------------------------------------------------------------------------


def run(config: dict[str, Any]) -> None:
    cfg = config["paper"]["dft_validation"]
    gen_id = cfg["gen_id"]
    canonical_gen_id = config["paper"]["canonical_gen_id"]
    if gen_id != canonical_gen_id:
        sys.exit(
            f"ERROR: paper.dft_validation.gen_id({gen_id}) != "
            f"paper.canonical_gen_id({canonical_gen_id})"
        )

    base = PROJECT_ROOT / "11_dft" / "output" / gen_id
    track_paths = {
        t: {
            "stats": base / f"mace_vs_dft_stats_{t}.json",
            "csv": base / f"dft_epa_{t}.csv",
        }
        for t in cfg["tracks"]
    }
    novelty_path = base / "post_dft_novelty.csv"

    try:
        track_results = {
            t: process_track(t, p["stats"], p["csv"], cfg) for t, p in track_paths.items()
        }
        novelty_df = load_novelty_csv(novelty_path)
    except InputIntegrityError as e:
        sys.exit(f"ERROR (silent-fallback禁止・C1): {e}")

    print("=== 入力実測確認 ===")
    for t in cfg["tracks"]:
        print(
            f"  track={t}: n_csv_adopted={len(track_results[t]['df_adopted'])} "
            f"n_json={track_results[t]['stats_json']['n_converged']} "
            f"expected_n(yaml)={cfg['expected_n'][t]}"
        )
    print(f"  post_dft_novelty.csv: n_rows={len(novelty_df)}")

    d_ids = set(track_results["D"]["df_adopted"]["id"].tolist())
    i5 = check_i5(novelty_df, cfg["novelty_expected_n"], d_ids)

    checks_flat: dict[str, Any] = {}
    for cid in ("I1", "I2", "I3", "I4", "I6"):
        per_track = {t: track_results[t]["checks"][cid] for t in cfg["tracks"]}
        ok = all(v["ok"] for v in per_track.values())
        checks_flat[cid] = {"ok": bool(ok), "per_track": per_track}
    checks_flat["I5"] = i5

    print("=== 整合検査 I1〜I6 ===")
    for k in ("I1", "I2", "I3", "I4", "I5", "I6"):
        print(f"  {k}: ok={checks_flat[k]['ok']}")

    all_ok = all(v["ok"] for v in checks_flat.values())
    if not all_ok:
        sys.exit(
            "ERROR (G-27-1 FAIL): I1-I6 checks not all PASS: "
            f"{json.dumps({k: v['ok'] for k, v in checks_flat.items()})}"
        )

    try:
        structures_d = build_structures_d(track_results["D"]["df_adopted"], novelty_df)
    except InputIntegrityError as e:
        sys.exit(f"ERROR (silent-fallback禁止・C1): {e}")
    novelty_agg = build_novelty_aggregate(novelty_df)

    output_dir = PROJECT_ROOT / "12_paper" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "meta": {
            "gen_id": gen_id,
            "design_ref": "docs/design/27_paper_dft_validation_stats.md §3 (s4)",
            "scope_note": (
                "Stage11確定値(mace_vs_dft_stats_{D,healed,V}.json)の転記とfacet別分解のみ。"
                "統計量の再定義・独自の丸め・外れ値除外は行わない(設計図27 §7)"
            ),
        },
        "tracks": {
            t: {
                "transcription": track_results[t]["transcription"],
                "facet_breakdown": track_results[t]["facet_breakdown"],
                "n_adopted": int(len(track_results[t]["df_adopted"])),
            }
            for t in cfg["tracks"]
        },
        "structures_D": structures_d,
        "novelty": novelty_agg,
        "checks": checks_flat,
    }

    json_path = output_dir / f"dft_validation_{gen_id}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Wrote {json_path}")

    summary_path = output_dir / f"dft_validation_{gen_id}_summary.md"
    _write_summary_md(summary_path, gen_id, cfg, track_results, novelty_agg, checks_flat)
    print(f"Wrote {summary_path}")

    # --- C12/C13 probe（G-27-2/G-27-3。tmp/配下の一時破壊コピーで計器較正） ---
    probe = run_c12_c13_probes(cfg, track_paths, track_results, novelty_df, checks_flat)
    probe["meta"] = {
        "gen_id": gen_id,
        "design_ref": "docs/design/27_paper_dft_validation_stats.md §5 (C12/C13)",
    }
    probe_path = output_dir / "dft_validation_c12c13_probe.json"  # 設計図27 §4/§6 でgen_id無しの固定名
    with open(probe_path, "w", encoding="utf-8") as f:
        json.dump(probe, f, indent=2, ensure_ascii=False)
    print(f"Wrote {probe_path}")

    n_c12_fail_as_expected = sum(1 for r in probe["c12"] if r["observed"] == "FAIL")
    print(
        f"=== C12/C13 probe: {n_c12_fail_as_expected}/{len(probe['c12'])} 破壊入力がFAIL(期待通り), "
        f"C13 real_input_all_pass={probe['c13']['real_input_all_pass']['observed']}, "
        f"C13 degenerate={probe['c13']['degenerate_facet_all_111']['observed']} ==="
    )
