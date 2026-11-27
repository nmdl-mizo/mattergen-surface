#!/usr/bin/env python3
"""12_paper substage s5 common utilities (input loaders, facet colours, ridgeline drawing helpers).

The facet colours and stacked-histogram logic of the old workspace `_f2main_common.py`
(`_f2main_common.py`,
a read-only designated reference source) were physically copied and adapted to the current data sources
(the 6 CSVs of the design, all in `id,cond,...` format with one row per structure).
Old-environment paths and the old CSV schema are not kept.

A column-name mismatch raises an exception immediately (no silent fallback).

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
# facet colours (new colour scheme: "unify all figures to the new colours")
# source: _f2main_common.py:44-61
# ---------------------------------------------------------------------------

COLOR_SCHEME_NAME = "okabe_ito_new_2026-08-05"

FACETS = ["111", "100", "110"]

FACET_COLOR = {
    "111": OKABE_ITO[5],  # blue #0072B2
    "100": OKABE_ITO[3],  # green #009E73
    "110": OKABE_ITO[1],  # orange #E69F00
}
# Light palette for the training distribution (35% blended with white; visually distinguishable from the histograms of generated structures).
FACET_COLOR_TRAIN = {
    "111": "#A6CEE4",
    "100": "#A6DDCE",
    "110": "#F6DDA6",
}
TRAIN_ALPHA = 0.55
GEN_ALPHA = 0.85


class InputIntegrityError(Exception):
    """Immediate exception for no silent fallback (header mismatch, disallowed facet values, row-count mismatch)."""


# ---------------------------------------------------------------------------
# input loaders (6 CSVs of the design. header and facet-value set are checked, including measured confirmation)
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
            f"{path}: header mismatch. expected={expected} actual={list(df.columns)}"
        )


def _check_facet_values(df: pd.DataFrame, path: Path, allow_null: bool = False) -> pd.Series:
    """Convert the facet column to str and check it against the set of allowed values ({111,100,110}; NaN is also allowed when allow_null)."""
    facet = df["facet"]
    is_null = facet.isna()
    if is_null.any() and not allow_null:
        raise InputIntegrityError(f"{path}: NaN exists in the facet column (not allowed)")
    non_null = facet[~is_null].astype(int).astype(str)
    bad = set(non_null.unique()) - set(FACETS)
    if bad:
        raise InputIntegrityError(f"{path}: the facet column has disallowed values: {sorted(bad)} (allowed={FACETS})")
    # Allocate with object dtype and then assign (assigning to int64 as it is would cause an error in future pandas;
    # this avoids the FutureWarning "Setting an item of incompatible dtype").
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
        raise InputIntegrityError(f"input does not exist: {path}")
    df = pd.read_csv(path)
    _check_columns(df, TRAIN_COLUMNS, path)
    df = df.copy()
    df["facet"] = _check_facet_values(df, path, allow_null=False)
    return df


def load_uncond_pre(path: Path) -> pd.DataFrame:
    """epa_raw.csv (output of 08_epa_raw). Raw data including all cond values (uncond + 15 conditioned)."""
    if not path.exists():
        raise InputIntegrityError(f"input does not exist: {path}")
    df = pd.read_csv(path)
    _check_columns(df, UNCOND_PRE_COLUMNS, path)
    return df


def load_post(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise InputIntegrityError(f"input does not exist: {path}")
    df = pd.read_csv(path)
    _check_columns(df, POST_COLUMNS, path)
    df = df.copy()
    df["facet"] = _check_facet_values(df, path, allow_null=False)
    return df


def load_novelty(path: Path, allow_null_facet: bool) -> pd.DataFrame:
    if not path.exists():
        raise InputIntegrityError(f"input does not exist: {path}")
    df = pd.read_csv(path)
    _check_columns(df, NOVELTY_COLUMNS, path)
    df = df.copy()
    df["facet"] = _check_facet_values(df, path, allow_null=allow_null_facet)
    for col in ("novel", "unique"):
        as_str = df[col].astype(str)
        unexpected = set(as_str.unique()) - {"True", "False"}
        if unexpected:
            raise InputIntegrityError(f"{path}: {col} has values other than True/False: {sorted(unexpected)}")
        df[col] = as_str.map({"True": True, "False": False})
    return df


def load_rmsd_raw(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise InputIntegrityError(f"input does not exist: {path}")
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
        # NOV_PRE: the facet column is all NaN in the measurement (because it is the novelty decision at a stage before reconstruct/relax was run.
        # The registered file is read as it is. It does not affect the decision of the novel/unique columns).
        "NOV_PRE": load_novelty(paths["NOV_PRE"], allow_null_facet=True),
        "NOV_POST": load_novelty(paths["NOV_POST"], allow_null_facet=False),
        "RMSD_RAW": load_rmsd_raw(paths["RMSD_RAW"]),
    }


def check_f1_row_counts(dfs: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """F1: agreement with the measured known values."""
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
    """Recover the list of conditioned targets from the cond column of POST (excluding uncond), driven by data (15 expected)."""
    cond_values = sorted(c for c in post_df["cond"].unique() if c != "uncond")
    targets = sorted(float(c.replace("epa_", "")) for c in cond_values)
    if len(targets) != 15:
        raise InputIntegrityError(
            f"the number of conditioned targets recovered from the cond column of POST is not 15: {len(targets)} items {targets}"
        )
    return targets


def target_to_cond(target: float) -> str:
    return f"epa_{target:.1f}"


def join_facet_from_post(df_pre: pd.DataFrame, post_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Join the facet of POST to the DataFrame of prerelax (with id and cond columns) by the (id,cond) key.

    The id is unique only within a cond (a local serial number of the generation batch), so the join is done
    with the composite key (id,cond) (a join on the id alone is not used because it would cause fan-out between different conds).
    validate="m:1": mechanically guarantees the premise that prerelax is many and POST is unique per (id,cond).
    Returns: (the DataFrame with the facet column added, the number of rows whose facet join failed)
    """
    post_facet = post_df[["id", "cond", "facet"]].drop_duplicates()
    merged = df_pre.merge(post_facet, on=["id", "cond"], how="left", validate="m:1")
    n_missing = int(merged["facet"].isna().sum())
    return merged, n_missing


# ---------------------------------------------------------------------------
# stacked histogram drawing helper per facet
# source: _f2main_common.py:113-151 (physical copy, adapted)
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
# Loader for DFT validation (dft_parity / dft_novel_validation)
# 17 columns originating from 11_dft/scripts/collect.py (12_paper/scripts/s4_dft_validation_stats.py
# EXPECTED_CSV_COLUMNS has the same definition. A separate definition is deliberately kept, for an independent re-check)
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
    """dft_epa_{track}.csv (17 columns originating from 11_dft/scripts/collect.py)."""
    if not path.exists():
        raise InputIntegrityError(f"input does not exist: {path}")
    df = pd.read_csv(path)
    _check_columns(df, DFT_EPA_COLUMNS, path)
    observed_status = set(df["status"].astype(str).unique().tolist())
    unexpected = observed_status - DFT_ALLOWED_STATUS
    if unexpected:
        raise InputIntegrityError(
            f"{path}: unexpected values in the status column: {sorted(unexpected)} (allowed={sorted(DFT_ALLOWED_STATUS)})"
        )
    df = df.copy()
    df["facet"] = _check_facet_values(df, path, allow_null=False)
    return df


def load_dft_validation_json(path: Path) -> dict[str, Any]:
    """12_paper/output/dft_validation_<gen_id>.json (output of s4. The source of the transcribed values)."""
    if not path.exists():
        raise InputIntegrityError(f"input does not exist: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "tracks" not in data or "structures_D" not in data:
        raise InputIntegrityError(f"{path}: the expected keys 'tracks'/'structures_D' are missing")
    return data


def load_all_dft(gen_id: str, tracks: list[str], project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    paths = dft_data_paths(gen_id, tracks, project_root)
    out: dict[str, Any] = {t: load_dft_epa(paths[f"DFT_EPA_{t}"]) for t in tracks}
    out["VALIDATION_JSON"] = load_dft_validation_json(paths["DFT_VALIDATION_JSON"])
    return out
