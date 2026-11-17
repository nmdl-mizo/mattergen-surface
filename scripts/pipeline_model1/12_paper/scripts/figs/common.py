#!/usr/bin/env python3
"""12_paper substage s5 共通ユーティリティ（入力ローダ・facet配色・ridgeline描画ヘルパ）。

旧ワークスペース `_f2main_common.py`
(`_f2main_common.py`,
読み取り専用の指示済み参照元) の facet配色・stacked-histogramロジックを、現行データ源
（設計図29 §2の6 CSV、いずれも `id,cond,...` 形式で per-structure 1行）に合わせて
物理コピー・改修したもの。旧環境パス・旧CSVスキーマは残していない。

列名の不一致は即例外にする（silent fallback禁止・LESSONS C1）。

Design reference: docs/design/29_paper_figures_graphs.md §2, §3
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paperfig import OKABE_ITO, COL_1, COL_2, save_fig, setup_style  # noqa: F401 (re-export)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# ---------------------------------------------------------------------------
# facet配色（SPEC.md 2026-08-05改訂・新配色。設計図29 §3.1「新配色に全図統一」）
# 出典: _f2main_common.py:44-61
# ---------------------------------------------------------------------------

COLOR_SCHEME_NAME = "okabe_ito_new_2026-08-05"

FACETS = ["111", "100", "110"]

FACET_COLOR = {
    "111": OKABE_ITO[5],  # 青 #0072B2
    "100": OKABE_ITO[3],  # 緑 #009E73
    "110": OKABE_ITO[1],  # 橙 #E69F00
}
# 学習(training)分布用の淡色パレット(白35%ブレンド。生成構造ヒストグラムと視覚的に区別)。
FACET_COLOR_TRAIN = {
    "111": "#A6CEE4",
    "100": "#A6DDCE",
    "110": "#F6DDA6",
}
TRAIN_ALPHA = 0.55
GEN_ALPHA = 0.85


class InputIntegrityError(Exception):
    """C1: silent fallback禁止のための即例外（header不一致・facet不許容値・行数不一致）。"""


# ---------------------------------------------------------------------------
# 入力ローダ（設計図29 §2 の6 CSV。header・facet値集合を実測確認込みで検査）
# ---------------------------------------------------------------------------

TRAIN_COLUMNS = [
    "material_id", "facet", "source", "n_vac", "n_ad", "n_atoms",
    "epa_eV", "surface", "split", "cut_cif",
]
UNCOND_PRE_COLUMNS = ["id", "cond", "N_gen", "E_SP", "EPA", "n_nonPt"]
POST_COLUMNS = ["id", "cond", "facet", "N_top", "E_SP", "EPA_post"]
NOVELTY_COLUMNS = [
    "id", "cond", "facet", "n_atoms", "n_nonPt", "novel", "unique",
    "matched_ref_material_id", "matched_dup_id",
]
RMSD_RAW_COLUMNS = [
    "id", "cond", "facet", "src_cif", "relaxed_cif", "energy_eV",
    "fmax_final", "steps", "converged", "cell_drift_A", "opt", "sec",
    "rmsd_movable_A", "status",
]

EXPECTED_N = {
    "TRAIN": 349,
    "UNCOND_PRE_uncond": 1024,
    "POST": 2916,
    "NOV_PRE": 2944,
    "NOV_POST": 2916,
}


def _check_columns(df: pd.DataFrame, expected: list[str], path: Path) -> None:
    if list(df.columns) != expected:
        raise InputIntegrityError(
            f"{path}: header不一致。期待={expected} 実測={list(df.columns)}"
        )


def _check_facet_values(df: pd.DataFrame, path: Path, allow_null: bool = False) -> pd.Series:
    """facet列をstr化して許容値集合({111,100,110}, allow_null時はNaNも許容)を検査する。"""
    facet = df["facet"]
    is_null = facet.isna()
    if is_null.any() and not allow_null:
        raise InputIntegrityError(f"{path}: facet列にNaNが存在(許容外)")
    non_null = facet[~is_null].astype(int).astype(str)
    bad = set(non_null.unique()) - set(FACETS)
    if bad:
        raise InputIntegrityError(f"{path}: facet列に許容外の値: {sorted(bad)} (許容={FACETS})")
    # object dtype で確保してから代入する(int64のまま代入すると将来のpandasでエラーになる
    # FutureWarning「Setting an item of incompatible dtype」を避けるため)。
    out = facet.astype(object).copy()
    out[~is_null] = non_null
    return out


def data_paths(gen_id: str, project_root: Path = PROJECT_ROOT) -> dict[str, Path]:
    return {
        "TRAIN": project_root / "04_dataset" / "output" / "dataset.csv",
        "UNCOND_PRE": project_root / "08_epa_raw" / "output" / gen_id / "epa_raw.csv",
        "POST": project_root / "10_evaluate" / "output" / gen_id / "post_relax_epa.csv",
        "NOV_PRE": project_root / "10_evaluate" / "stats" / f"novelty_unique_prerelax_{gen_id}.csv",
        "NOV_POST": project_root / "10_evaluate" / "stats" / f"novelty_unique_postrelax_{gen_id}.csv",
        "RMSD_RAW": project_root / "10_evaluate" / "output" / gen_id / "relax_generated_summary.csv",
    }


def load_train(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise InputIntegrityError(f"入力が存在しない: {path}")
    df = pd.read_csv(path)
    _check_columns(df, TRAIN_COLUMNS, path)
    df = df.copy()
    df["facet"] = _check_facet_values(df, path, allow_null=False)
    return df


def load_uncond_pre(path: Path) -> pd.DataFrame:
    """epa_raw.csv（08_epa_raw出力）。全cond値(uncond + 15条件付き)を含む生データ。"""
    if not path.exists():
        raise InputIntegrityError(f"入力が存在しない: {path}")
    df = pd.read_csv(path)
    _check_columns(df, UNCOND_PRE_COLUMNS, path)
    return df


def load_post(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise InputIntegrityError(f"入力が存在しない: {path}")
    df = pd.read_csv(path)
    _check_columns(df, POST_COLUMNS, path)
    df = df.copy()
    df["facet"] = _check_facet_values(df, path, allow_null=False)
    return df


def load_novelty(path: Path, allow_null_facet: bool) -> pd.DataFrame:
    if not path.exists():
        raise InputIntegrityError(f"入力が存在しない: {path}")
    df = pd.read_csv(path)
    _check_columns(df, NOVELTY_COLUMNS, path)
    df = df.copy()
    df["facet"] = _check_facet_values(df, path, allow_null=allow_null_facet)
    for col in ("novel", "unique"):
        as_str = df[col].astype(str)
        unexpected = set(as_str.unique()) - {"True", "False"}
        if unexpected:
            raise InputIntegrityError(f"{path}: {col} に True/False 以外の値: {sorted(unexpected)}")
        df[col] = as_str.map({"True": True, "False": False})
    return df


def load_rmsd_raw(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise InputIntegrityError(f"入力が存在しない: {path}")
    df = pd.read_csv(path)
    _check_columns(df, RMSD_RAW_COLUMNS, path)
    df = df.copy()
    df["facet"] = _check_facet_values(df, path, allow_null=False)
    return df


def load_all(gen_id: str, project_root: Path = PROJECT_ROOT) -> dict[str, pd.DataFrame]:
    paths = data_paths(gen_id, project_root)
    return {
        "TRAIN": load_train(paths["TRAIN"]),
        "UNCOND_PRE": load_uncond_pre(paths["UNCOND_PRE"]),
        "POST": load_post(paths["POST"]),
        # NOV_PRE: facet列は実測上すべてNaN(reconstruct/relax未実行段階のnovelty判定のため。
        # 設計図29 §2に登録されたファイルをそのまま読む。novel/unique列の判定には影響しない)。
        "NOV_PRE": load_novelty(paths["NOV_PRE"], allow_null_facet=True),
        "NOV_POST": load_novelty(paths["NOV_POST"], allow_null_facet=False),
        "RMSD_RAW": load_rmsd_raw(paths["RMSD_RAW"]),
    }


def check_f1_row_counts(dfs: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """F1: 実測済み既知値との一致（設計図29 §3.4）。"""
    n_train = int(len(dfs["TRAIN"]))
    n_uncond_pre = int((dfs["UNCOND_PRE"]["cond"] == "uncond").sum())
    n_post = int(len(dfs["POST"]))
    n_nov_pre = int(len(dfs["NOV_PRE"]))
    n_nov_post = int(len(dfs["NOV_POST"]))
    observed = {
        "TRAIN": n_train,
        "UNCOND_PRE_uncond": n_uncond_pre,
        "POST": n_post,
        "NOV_PRE": n_nov_pre,
        "NOV_POST": n_nov_post,
    }
    mismatches = {k: {"observed": v, "expected": EXPECTED_N[k]} for k, v in observed.items() if v != EXPECTED_N[k]}
    ok = not mismatches
    return {"ok": bool(ok), "observed": observed, "expected": EXPECTED_N, "mismatches": mismatches}


def all_conditional_targets(post_df: pd.DataFrame) -> list[float]:
    """POSTのcond列(uncond除く)から条件付きターゲット一覧をデータ駆動で復元する(15点想定)。"""
    cond_values = sorted(c for c in post_df["cond"].unique() if c != "uncond")
    targets = sorted(float(c.replace("epa_", "")) for c in cond_values)
    if len(targets) != 15:
        raise InputIntegrityError(
            f"POSTのcond列から復元した条件付きターゲット数が15でない: {len(targets)} 件 {targets}"
        )
    return targets


def target_to_cond(target: float) -> str:
    return f"epa_{target:.1f}"


def join_facet_from_post(df_pre: pd.DataFrame, post_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """prerelaxのDataFrame(id,cond列を持つ)にPOSTのfacetを(id,cond)キーで結合する。

    idは cond内でのみ一意（生成バッチのローカル連番）なため、(id,cond) の複合キーで
    結合する（id単独結合は異なるcond間でのファンアウトを招くため使わない）。
    validate="m:1": prerelax側は多、POST側は(id,cond)で一意という前提を機械的に保証する。
    戻り値: (facet列が追加されたDataFrame, facet結合に失敗した行数)
    """
    post_facet = post_df[["id", "cond", "facet"]].drop_duplicates()
    merged = df_pre.merge(post_facet, on=["id", "cond"], how="left", validate="m:1")
    n_missing = int(merged["facet"].isna().sum())
    return merged, n_missing


# ---------------------------------------------------------------------------
# facet別積み上げヒストグラム描画ヘルパ
# 出典: _f2main_common.py:113-151（物理コピー・改修）
# ---------------------------------------------------------------------------


def stacked_counts(by_facet: dict[str, np.ndarray], bins: np.ndarray) -> list[np.ndarray]:
    out = []
    for fc in FACETS:
        v = by_facet.get(fc, np.array([]))
        if len(v):
            out.append(np.histogram(np.clip(v, bins[0], bins[-1]), bins=bins)[0])
        else:
            out.append(np.zeros(len(bins) - 1, dtype=int))
    return out


def stacked_density(by_facet: dict[str, np.ndarray], bins: np.ndarray, binwidth: float) -> list[np.ndarray]:
    counts = stacked_counts(by_facet, bins)
    n_total = sum(int(c.sum()) for c in counts)
    if n_total == 0:
        return [np.zeros(len(bins) - 1) for _ in counts]
    return [c / (n_total * binwidth) for c in counts]


def draw_stack(ax, bins, by_facet, binwidth, muted=False, density=True, label=False):
    values = stacked_density(by_facet, bins, binwidth) if density else stacked_counts(by_facet, bins)
    colors = FACET_COLOR_TRAIN if muted else FACET_COLOR
    alpha = TRAIN_ALPHA if muted else GEN_ALPHA
    bottom = np.zeros(len(bins) - 1)
    for fc, vals in zip(FACETS, values):
        ax.bar(
            bins[:-1], vals, width=binwidth, align="edge", bottom=bottom,
            color=colors[fc], alpha=alpha, lw=0.15, edgecolor="white",
            zorder=3, label=(fc if label else None),
        )
        bottom += vals
    return values


def set_xticks_major_minor(ax, major=0.5, minor=0.1):
    import matplotlib.ticker as mticker

    ax.xaxis.set_major_locator(mticker.MultipleLocator(major))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(minor))


def by_facet_dict(df: pd.DataFrame, value_col: str) -> dict[str, np.ndarray]:
    return {fc: df.loc[df["facet"] == fc, value_col].to_numpy(dtype=float) for fc in FACETS}


# ---------------------------------------------------------------------------
# DFT検証用ローダ（設計図29 §3.2b r2追補。dft_parity / dft_novel_validation）
# 11_dft/scripts/collect.py 由来の17列（12_paper/scripts/s4_dft_validation_stats.py
# EXPECTED_CSV_COLUMNS と同一定義。F5/F6と同趣旨の独立再検査のため物理的に別定義を保つ）
# ---------------------------------------------------------------------------

DFT_EPA_COLUMNS = [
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
DFT_ALLOWED_STATUS = {"converged", "nonconverged"}


def dft_data_paths(gen_id: str, tracks: list[str], project_root: Path = PROJECT_ROOT) -> dict[str, Path]:
    base = project_root / "11_dft" / "output" / gen_id
    paths = {f"DFT_EPA_{t}": base / f"dft_epa_{t}.csv" for t in tracks}
    paths["DFT_VALIDATION_JSON"] = project_root / "12_paper" / "output" / f"dft_validation_{gen_id}.json"
    return paths


def load_dft_epa(path: Path) -> pd.DataFrame:
    """dft_epa_{track}.csv（設計図29 §3.2b。11_dft/scripts/collect.py 由来の17列）。"""
    if not path.exists():
        raise InputIntegrityError(f"入力が存在しない: {path}")
    df = pd.read_csv(path)
    _check_columns(df, DFT_EPA_COLUMNS, path)
    observed_status = set(df["status"].astype(str).unique().tolist())
    unexpected = observed_status - DFT_ALLOWED_STATUS
    if unexpected:
        raise InputIntegrityError(
            f"{path}: status列に想定外の値: {sorted(unexpected)} (許容={sorted(DFT_ALLOWED_STATUS)})"
        )
    df = df.copy()
    df["facet"] = _check_facet_values(df, path, allow_null=False)
    return df


def load_dft_validation_json(path: Path) -> dict[str, Any]:
    """12_paper/output/dft_validation_<gen_id>.json（s4出力。transcription値の転記元）。"""
    if not path.exists():
        raise InputIntegrityError(f"入力が存在しない: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "tracks" not in data or "structures_D" not in data:
        raise InputIntegrityError(f"{path}: 期待キー'tracks'/'structures_D'が無い")
    return data


def load_all_dft(gen_id: str, tracks: list[str], project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    paths = dft_data_paths(gen_id, tracks, project_root)
    out: dict[str, Any] = {t: load_dft_epa(paths[f"DFT_EPA_{t}"]) for t in tracks}
    out["VALIDATION_JSON"] = load_dft_validation_json(paths["DFT_VALIDATION_JSON"])
    return out
