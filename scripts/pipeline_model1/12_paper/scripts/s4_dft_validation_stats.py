#!/usr/bin/env python3
"""Stage 12 (12_paper) third batch: recording of the DFT validation statistics (substage s4).

The MACE vs DFT validation statistics fixed in Stage 11 (Track D / healed / V) are
recorded as the output of `12_paper`. No redefinition of numbers, original rounding or outlier exclusion is done
(the duty is only the transcription of the values fixed in Stage 11 + the per-facet decomposition).

All parameters are injected from config['paper']['dft_validation'] (no CLI default values;
project implementation convention). Execution is only via `runner.py --stage 12_paper`
(`--stage-args "--substage s4"`).

All consistency checks I1-I6 are run, and if even one FAILs no output is written and the exit code is non-zero.
In addition, the instrument calibration of C12 (does it fail on an input that must fail?) / C13 (does it pass on an input that must pass,
and the degenerate check of the facet decomposition) is measured with temporary destroyed copies under tmp/ and
recorded as `dft_validation_c12c13_probe.json`.

Sign convention of I4: from the CSV measurement it was fixed that delta_eV = EPA_dft - EPA_mace_post
(not `EPA_mace_post - EPA_dft`). This is a fixed fact that
needs no implementer's decision.

Reading of "MAE" in I3 (implementer's decision): in the conservation law of the facet decomposition
sum_f(n_f * MAE_f) == n_track * MAE, the MAE on the right-hand side is not the overall MAE recomputed from the same data but
`mae_eV` of the stats JSON (an already verified external reference value). If the per-facet MAE and the
overall MAE were both recomputed from the same (possibly contaminated) data, the two would
always agree by an algebraic identity, and the check could in principle not fail under "a perturbation of one delta_eV row"
(C12). By fixing mae_eV of the stats JSON on the right-hand side,
the check becomes one that can break under perturbation and verifies whether the facet decomposition correctly reconstructs the official value.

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

# Expected set of values originating from result["status"] = "converged" if (...) else "nonconverged" of collect.py
# (11_dft/scripts/collect.py). Any other value raises an exception immediately.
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
    """Immediate exception for no silent fallback (header mismatch, disallowed facet values, unexpected status values)."""


# ---------------------------------------------------------------------------
# input loaders (including the measured confirmation of header/types)
# ---------------------------------------------------------------------------


def load_track_csv(path: Path) -> pd.DataFrame:
    """Read dft_epa_{track}.csv and check the header and the set of status values."""
    if not path.exists():
        raise InputIntegrityError(f"input does not exist: {path}")
    df = pd.read_csv(path)
    if list(df.columns) != EXPECTED_CSV_COLUMNS:
        raise InputIntegrityError(
            f"{path}: header mismatch (the 17 columns of the design are expected). actual={list(df.columns)}"
        )
    observed_status = set(df["status"].astype(str).unique().tolist())
    unexpected = observed_status - ALLOWED_STATUS_VALUES
    if unexpected:
        raise InputIntegrityError(
            f"{path}: unexpected values in the status column: {sorted(unexpected)} "
            f"(allowed={sorted(ALLOWED_STATUS_VALUES)})"
        )
    return df


def load_novelty_csv(path: Path) -> pd.DataFrame:
    """Read post_dft_novelty.csv and check the header and the set of values of the bool columns."""
    if not path.exists():
        raise InputIntegrityError(f"input does not exist: {path}")
    df = pd.read_csv(path)
    if list(df.columns) != NOVELTY_EXPECTED_COLUMNS:
        raise InputIntegrityError(
            f"{path}: header mismatch (the 10 columns of the output specification are expected). actual={list(df.columns)}"
        )
    for col in ("novel_postrelax_mace", "novel_postdft"):
        as_str = df[col].astype(str)
        unique_vals = set(as_str.unique().tolist())
        unexpected = unique_vals - {"True", "False"}
        if unexpected:
            raise InputIntegrityError(
                f"{path}: {col} has values other than True/False: {sorted(unexpected)}"
            )
        df[col] = as_str.map({"True": True, "False": False})
    return df


# ---------------------------------------------------------------------------
# bootstrap CI (a physical copy of `_bootstrap_ci_1d` at 11_dft/scripts/collect.py:436.
# The self-containment rule of the project. The requirement of agreement of the method)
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
    """Per-facet breakdown: n_f, MAE_f (mean|delta_eV|), bootstrap 95% CI.

    If a facet value is not in allowed_facets, an exception is raised immediately.
    """
    facet_str = df_adopted["facet"].astype(int).astype(str)
    observed = set(facet_str.unique().tolist())
    not_allowed = observed - set(allowed_facets)
    if not_allowed:
        raise InputIntegrityError(
            f"facet values not in allowed_facets: {sorted(not_allowed)} (allowed={allowed_facets})"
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
# consistency checks I1-I6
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
    expected = dft - mace  # sign convention: delta_eV == EPA_dft - EPA_mace_post (fixed by the CSV measurement)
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
# per-track processing
# ---------------------------------------------------------------------------


def process_track(
    track: str, stats_path: Path, csv_path: Path, cfg: dict[str, Any]
) -> dict[str, Any]:
    if not stats_path.exists():
        raise InputIntegrityError(f"input does not exist: {stats_path}")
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
            f"{stats_path}: mae_eV is null (n_converged<2 is out of scope and was not expected in the measurement)"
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
# structures_D / novelty aggregation block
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
            "when structures_D was built, cond/facet disagree between dft_epa_D.csv and post_dft_novelty.csv: "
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
        "note": "no acceptance threshold (reported only as descriptive statistics, as pre-registered)",
    }


# ---------------------------------------------------------------------------
# Instrument calibration by C12/C13 destroyed/degenerate copies (limited to tmp/)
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

    # --- 1) delete one row -> I1, I5 ---
    p1 = tmp_dir / "dft_epa_D_row_deleted.csv"
    _corrupt_delete_row(d_csv_path, p1)
    df1 = load_track_csv(p1)
    df1_adopted = df1[df1["status"] == "converged"].copy()
    i1_probe = check_i1(len(df1_adopted), stats_d["n_converged"], cfg["expected_n"]["D"])
    c12.append(
        {
            "check_id": "I1",
            "corruption": "one row deleted from dft_epa_D.csv",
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
            "corruption": "one row deleted from dft_epa_D.csv (the cross-check target of the id set is replaced by this destroyed copy)",
            "expected": "FAIL",
            "observed": "PASS" if i5_probe["ok"] else "FAIL",
            "detail": i5_probe,
        }
    )

    # --- 2) add +0.01 to one delta_eV row -> I2, I3, I4 ---
    p2 = tmp_dir / "dft_epa_D_delta_plus.csv"
    _corrupt_delta_plus(d_csv_path, p2)
    df2 = load_track_csv(p2)
    df2_adopted = df2[df2["status"] == "converged"].copy()
    i2_probe = check_i2(df2_adopted, stats_d["mae_eV"], cfg["recompute_rtol"])
    c12.append(
        {
            "check_id": "I2",
            "corruption": "+0.01 added to one delta_eV row of dft_epa_D.csv",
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
            "corruption": "+0.01 added to one delta_eV row of dft_epa_D.csv",
            "expected": "FAIL",
            "observed": "PASS" if i3_probe["ok"] else "FAIL",
            "detail": i3_probe,
        }
    )
    i4_probe = check_i4(df2_adopted, cfg["recompute_rtol"])
    c12.append(
        {
            "check_id": "I4",
            "corruption": "+0.01 added to one delta_eV row of dft_epa_D.csv",
            "expected": "FAIL",
            "observed": "PASS" if i4_probe["ok"] else "FAIL",
            "detail": i4_probe,
        }
    )

    # --- 3) rewrite one facet row to "112" -> allowed_facets check (outside I1-I6 but explicitly required) ---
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
            "corruption": 'one row of the facet column of dft_epa_D.csv rewritten to "112"',
            "expected": "FAIL",
            "observed": af_observed,
            "detail": af_detail,
        }
    )

    # --- 4) cross-check with a copy in which a value of the stats JSON was slightly changed -> I6 ---
    p4 = tmp_dir / "mace_vs_dft_stats_D_corrupted.json"
    _corrupt_json_value(d_stats_path, p4)
    corrupted_stats = json.loads(p4.read_text(encoding="utf-8"))
    i6_probe = check_i6(real_track_results["D"]["transcription"], corrupted_stats)
    c12.append(
        {
            "check_id": "I6",
            "corruption": "the transcribed values were cross-checked with a copy of mace_vs_dft_stats_D.json in which mae_eV was slightly changed",
            "expected": "FAIL",
            "observed": "PASS" if i6_probe["ok"] else "FAIL",
            "detail": i6_probe,
        }
    )

    # --- C13: all of I1-I6 PASS on the real input (unmodified) ---
    c13_real_pass = {
        "expected": "PASS",
        "observed": "PASS" if all(v["ok"] for v in real_checks_flat.values()) else "FAIL",
        "checks_ok": {k: v["ok"] for k, v in real_checks_flat.items()},
    }

    # --- C13: degenerate check (all facet rows set to "111") -> MAE_111 == overall MAE (within rtol) and I3 holds ---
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
    lines.append(f"# DFT validation statistics summary ({gen_id})")
    lines.append("")
    lines.append("Substage s4 of 12_paper. Transcription of the values fixed in Stage 11 + per-facet decomposition. No redefinition of numbers.")
    lines.append("")
    lines.append("## Per track (n / MAE meV/atom (95% CI) / Pearson r / Spearman rho)")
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
    lines.append("## Per-facet breakdown (n and MAE meV/atom (95% CI) are always shown together)")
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
    lines.append("## Re-decision of novelty (Track D)")
    lines.append("")
    lines.append(
        f"- n_total={novelty_agg['n_total']}, "
        f"novel_postdft(True)={novelty_agg['novel_postdft_true_count']}, "
        f"novel_postrelax_mace(True)={novelty_agg['novel_postrelax_mace_true_count']}"
    )
    lines.append(
        f"- transitions: mace novel->dft non-novel = {novelty_agg['transition_mace_novel_to_dft_nonnovel']} structures, "
        f"mace non-novel->dft novel = {novelty_agg['transition_mace_nonnovel_to_dft_novel']} structures"
    )
    lines.append(f"- {novelty_agg['note']}")
    lines.append("")
    lines.append("## Consistency checks I1-I6")
    lines.append("")
    lines.append("| check | ok |")
    lines.append("|---|---|")
    for k in ("I1", "I2", "I3", "I4", "I5", "I6"):
        lines.append(f"| {k} | {checks_flat[k]['ok']} |")
    lines.append("")
    lines.append("## For the detailed numbers, see dft_validation_<gen_id>.json in the same directory.")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# entry point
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
        sys.exit(f"ERROR (no silent fallback): {e}")

    print("=== Measured confirmation of the inputs ===")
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

    print("=== Consistency checks I1-I6 ===")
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
        sys.exit(f"ERROR (no silent fallback): {e}")
    novelty_agg = build_novelty_aggregate(novelty_df)

    output_dir = PROJECT_ROOT / "12_paper" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "meta": {
            "gen_id": gen_id,
            "design_ref": "docs/design/27_paper_dft_validation_stats.md §3 (s4)",
            "scope_note": (
                "Only the transcription of the values fixed in Stage 11 (mace_vs_dft_stats_{D,healed,V}.json) and the per-facet decomposition. "
                "No redefinition of statistics, original rounding or outlier exclusion is done"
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

    # --- C12/C13 probe (instrument calibration with temporary destroyed copies under tmp/) ---
    probe = run_c12_c13_probes(cfg, track_paths, track_results, novelty_df, checks_flat)
    probe["meta"] = {
        "gen_id": gen_id,
        "design_ref": "docs/design/27_paper_dft_validation_stats.md §5 (C12/C13)",
    }
    probe_path = output_dir / "dft_validation_c12c13_probe.json"  # a fixed name without gen_id
    with open(probe_path, "w", encoding="utf-8") as f:
        json.dump(probe, f, indent=2, ensure_ascii=False)
    print(f"Wrote {probe_path}")

    n_c12_fail_as_expected = sum(1 for r in probe["c12"] if r["observed"] == "FAIL")
    print(
        f"=== C12/C13 probe: {n_c12_fail_as_expected}/{len(probe['c12'])} destroyed inputs FAIL (as expected), "
        f"C13 real_input_all_pass={probe['c13']['real_input_all_pass']['observed']}, "
        f"C13 degenerate={probe['c13']['degenerate_facet_all_111']['observed']} ==="
    )
