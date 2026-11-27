#!/usr/bin/env python3
"""Stage 12 (12_paper) first batch: computation of manuscript numbers M1-M4.

M1: facet three-class balanced accuracy (bootstrap CI, threshold sensitivity)
M2: Spearman rho between the training-data density and per-target MAE (3 levels of window half-width)
M3: generation-side aggregation of Sec. 3.1 (mean post-relaxation EPA per facet / facet composition)
M4: breakdown of structures with non-Pt contamination into conditioned/unconditioned (prerelax/postrelax)

All parameters are injected from config['paper'] (no CLI default values; project
implementation convention). Execution is only via runner.py --stage 12_paper.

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
# input loading, A1 (measured confirmation of column names and row counts)
# ---------------------------------------------------------------------------


def _require_columns(df: pd.DataFrame, expected: list[str], path: Path) -> None:
    missing = [c for c in expected if c not in df.columns]
    if missing:
        sys.exit(
            f"ERROR (A1 no silent fallback): {path} lacks the expected columns: {missing}. "
            f"actual columns: {list(df.columns)}"
        )


def load_inputs(config: dict[str, Any]) -> dict[str, Any]:
    """Load the input data of the design and perform A1 (measured confirmation of column names and row counts).

    A mismatch is not absorbed by the implementation but stops with sys.exit (no silent fallback).
    """
    # Request at the time of the delegation (implementer's decision): registry.gen_id
    # points to the g40 ablation run, but
    # for the g40 arm the files under 10_evaluate/stats (novelty/dft candidates etc.) have not been generated, and
    # the number of rows of post_relax_epa.csv also does not match the expected (2916), so this script cannot run if it depends on registry.gen_id.
    # All indicators of 12_paper are fixed to the canonical arm independent of gen_id
    # (paper.canonical_gen_id, whose value is the same as paper.guidance_ablation.arm_20_gen_id).
    # registry.gen_id itself is not changed.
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
    # Measure against the gen_id-dependence trap: gate_*.json files of several gen_ids can be mixed in the same directory
    # (e.g. one gate file belonging to the g40 arm).
    # If the last one in the lexicographic order of the file names were taken unconditionally, a wrong gen_id would be picked up, so only the files
    # whose internal "gen_id" field equals the canonical gen_id are kept
    # (no silent fallback. Old-format files without a gen_id field
    # are excluded as unconfirmed matches. They are not silently included on the assumption that they exist).
    gate_files = []
    for _p in gate_files_all:
        with open(_p, encoding="utf-8") as _f:
            _gate_content = json.load(_f)
        if _gate_content.get("gen_id") == gen_id:
            gate_files.append(_p)
    if not gate_files:
        sys.exit(
            f"ERROR: no gate JSON with gen_id={gen_id!r} found in {gate_dir} "
            f"(filtered by the internal gen_id field. 0 of {len(gate_files_all)} candidates match. "
            f"files in the old format without the gen_id field are excluded)"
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

    # --- A1: cross-check of the expectation of the design and the measurement ---
    # post_relax_epa.csv: 2,916 rows, including the EPA_post column (the only numerical expectation stated in the design)
    _require_columns(pe, ["id", "cond", "facet", "N_top", "E_SP", "EPA_post"], post_relax_epa_path)
    if len(pe) != 2916:
        sys.exit(
            f"ERROR (A1): {post_relax_epa_path} row count does not match the expected (2916): measured {len(pe)} rows"
        )

    _require_columns(recon, ["id", "cond", "facet", "status", "skip_reason"], recon_summary_path)
    _require_columns(
        dataset_df,
        ["material_id", "facet", "epa_eV", "split"],  # split: added for the M2 restricted to train
        dataset_path,
    )
    if len(dataset_df) != 349:
        sys.exit(
            f"ERROR (A1): {dataset_path} row count does not match registry.dataset_id={config['registry']['dataset_id']} "
            f"expected (349): measured {len(dataset_df)} rows"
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
            f"ERROR: gate {gate_path} has no g10_10_nonpt_downstream_consistency check"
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
# M1: facet three-class balanced accuracy
# ---------------------------------------------------------------------------


def _classify(epa_values: np.ndarray, t1: float, t2: float) -> np.ndarray:
    """Classify the achieved EPA into three classes by 2 thresholds. t1<=EPA<t2 is (100)."""
    out = np.full(len(epa_values), 100, dtype=int)
    out[epa_values < t1] = 111
    out[epa_values >= t2] = 110
    return out


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, list[float]] | None:
    """Simple mean of the recall of the 3 classes. Returns None if any class has n=0 (for the degeneracy check)."""
    recalls = []
    for f in FACETS:
        mask = y_true == f
        if mask.sum() == 0:
            return None
        recalls.append(float((y_pred[mask] == f).sum()) / float(mask.sum()))
    return float(np.mean(recalls)), recalls


def compute_m1(config: dict[str, Any], pe: pd.DataFrame, nu_post: pd.DataFrame) -> dict[str, Any]:
    """M1: facet three-class BA of conditioned, post-relaxation, pure-Pt structures with a facet label.

    Population: cond!='uncond' and n_nonPt==0 (post-relax decision).
    """
    merged = pe.merge(
        nu_post[["id", "cond", "n_nonPt"]], on=["id", "cond"], how="left", validate="one_to_one"
    )
    if merged["n_nonPt"].isna().any():
        sys.exit("ERROR: M1: missing values occurred in the join of post_relax_epa.csv <-> novelty_unique_postrelax.csv (id,cond mismatch)")

    population = merged[(merged["cond"] != "uncond") & (merged["n_nonPt"] == 0)].copy()
    n_population = int(len(population))

    medians = population.groupby("facet")["EPA_post"].median()
    for f in FACETS:
        if f not in medians.index:
            sys.exit(f"ERROR (A2): facet={f} does not exist in the M1 population, so the band median cannot be computed (degenerate)")
    if not (medians[111] < medians[100] < medians[110]):
        sys.exit(
            "ERROR: M1 facet band medians do not match the expected order (111)<(100)<(110) in ascending EPA: "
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
            f"ERROR (A2 degeneracy check FAIL): a class with n=0 exists in the M1 confusion matrix: {class_n}. "
            " BA is not reported."
        )

    confusion = {}
    for f_true in FACETS:
        row = {}
        mask_true = y_true == f_true
        for f_pred in FACETS:
            row[str(f_pred)] = int(((y_true == f_true) & (y_pred == f_pred)).sum())
        confusion[str(f_true)] = row

    ba_result = _balanced_accuracy(y_true, y_pred)
    assert ba_result is not None  # guaranteed by the preceding A2 check
    ba, recalls = ba_result
    per_facet_recall = {str(f): r for f, r in zip(FACETS, recalls)}

    # --- bootstrap CI (resampling per structure, seed=paper.ba_bootstrap_seed) ---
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
        sys.exit("ERROR: M1 bootstrap degenerated in all resamples (class n=0), so the CI cannot be computed")
    ci_lo, ci_hi = np.percentile(boot_bas, [2.5, 97.5])

    # --- threshold sensitivity: apply the same shift to both of the 2 thresholds at once, and take min/max in steps of 0.005 ---
    # Implementer's decision: the requirement "recompute BA on a grid in which the 2 thresholds are
    # shifted simultaneously within +-0.03 in steps of 0.005" was interpreted, in the literal sense of "simultaneously", as
    # "apply the same shift to both thresholds on a one-dimensional grid" (it is not a
    # two-dimensional grid of independent thresholds). The existing statement of the manuscript, "even if the classification threshold is moved within +-0.03",
    # is also written as a single sensitivity width, consistent with this interpretation.
    shift_ev = float(config["paper"]["ba_threshold_sensitivity_ev"])
    step_ev = float(config["paper"]["ba_threshold_sensitivity_step_ev"])
    shifts = np.round(np.arange(-shift_ev, shift_ev + step_ev / 2.0, step_ev), 6)
    sens_detail = []
    sens_bas = []
    for s in shifts:
        yp_s = _classify(epa_vals, th1 + float(s), th2 + float(s))
        r = _balanced_accuracy(y_true, yp_s)
        if r is None:
            continue  # skip degenerate shift points (excluded from min/max, and not included in the detail either)
        sens_bas.append(r[0])
        sens_detail.append({"shift_eV": float(s), "ba": r[0]})
    if not sens_bas:
        sys.exit("ERROR: M1 threshold-sensitivity sweep degenerated at all shift points, so min/max cannot be computed")

    return {
        "population_definition": (
            "conditioned generation (cond!='uncond') and post-relaxation (post_relax_epa.csv) and "
            "pure Pt (n_nonPt==0, derived from novelty_unique_postrelax.csv) and with a facet label"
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
            "shift_mode": "the same shift applied simultaneously to both thresholds (one-dimensional grid). Implementer's decision",
            "min": float(np.min(sens_bas)),
            "max": float(np.max(sens_bas)),
            "n_shift_points_used": len(sens_bas),
            "n_shift_points_total": len(shifts),
            "detail": sens_detail,
        },
    }


# ---------------------------------------------------------------------------
# M2: density x MAE Spearman
# ---------------------------------------------------------------------------


def compute_m2(
    config: dict[str, Any],
    pe: pd.DataFrame,
    epa_raw: pd.DataFrame,
    nu_post: pd.DataFrame,
    dataset_df: pd.DataFrame,
) -> dict[str, Any]:
    """M2: Spearman rho between per-target MAE (post-relaxation, pure Pt) x training-data density (3 levels of window half-width).

    The version with the pre-relaxation MAE (pure Pt) is also shown as a diagnostic.
    """
    conds = sorted(pe.loc[pe["cond"] != "uncond", "cond"].unique().tolist())
    if len(conds) != 15:
        sys.exit(f"ERROR: M2: the number of targets does not match the expected (n=15): measured {len(conds)} ({conds})")
    targets = {c: float(c.replace("epa_", "")) for c in conds}

    merged_post = pe.merge(
        nu_post[["id", "cond", "n_nonPt"]], on=["id", "cond"], how="left", validate="one_to_one"
    )
    if merged_post["n_nonPt"].isna().any():
        sys.exit("ERROR: M2: missing values occurred in the postrelax join (id,cond mismatch)")

    mae_post: dict[str, float] = {}
    n_post: dict[str, int] = {}
    for c in conds:
        sub = merged_post[(merged_post["cond"] == c) & (merged_post["n_nonPt"] == 0)]
        if len(sub) == 0:
            sys.exit(f"ERROR: M2 postrelax: for cond={c} the pure-Pt population is empty")
        mae_post[c] = float((sub["EPA_post"] - targets[c]).abs().mean())
        n_post[c] = int(len(sub))

    mae_pre: dict[str, float] = {}
    n_pre: dict[str, int] = {}
    for c in conds:
        sub = epa_raw[(epa_raw["cond"] == c) & (epa_raw["n_nonPt"] == 0)]
        if len(sub) == 0:
            sys.exit(f"ERROR: M2 prerelax: for cond={c} the pure-Pt population is empty")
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

    # --- added later: density and Spearman restricted to the train split (277 structures) ---
    # The existing density_results (the version with all 349 structures of dataset.csv, the existing key corresponding
    # to the manuscript expression "training-data density") is not changed at all. The following are only added as new keys.
    # MAE (mae_post/mae_pre) is outside the change of the population (it is the measured value of the achieved EPA per target and
    # independent of the population on which the density is computed = the learned-label distribution), so the existing mae_post/mae_pre are reused as they are.
    train_mask = dataset_df["split"] == "train"
    n_train_split = int(train_mask.sum())
    if n_train_split != 277:
        sys.exit(
            f"ERROR (train-split check): the number of split=='train' in dataset.csv does not match the expected (277): "
            f"measured {n_train_split} rows"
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
            "Correction of the manuscript expression: the density_window_results above are counts within the window over all of dataset.csv "
            "349 structures (no distinction of train/val/test). The manuscript expression "
            "\"training-data density\" is strictly inaccurate (correctly, \"EPA-label density of the whole dataset\"). "
            "The value of rho itself is unchanged. For the version restricted to the train split see density_window_results_train_split_n277."
        ),
        "density_window_results_train_split_n277": {
            "population_definition": "EPA-label (epa_eV) density restricted to split=='train' of dataset.csv (277 structures)",
            "n_train": n_train_split,
            "windows": density_results_train_split,
        },
    }


# ---------------------------------------------------------------------------
# M3: generation-side aggregation of Sec. 3.1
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
    """M3a (mean post-relaxation EPA per facet) / M3b (facet composition)."""
    uncond_pe = pe[pe["cond"] == "uncond"].copy()
    merged_uncond = uncond_pe.merge(
        nu_post[["id", "cond", "unique"]], on=["id", "cond"], how="left", validate="one_to_one"
    )
    if merged_uncond["unique"].isna().any():
        sys.exit("ERROR: M3a: the unique flag is missing in the postrelax join (id,cond mismatch)")

    m3a_primary_pop = merged_uncond[merged_uncond["unique"]].copy()
    m3a_secondary_pop = merged_uncond  # the whole set without dedup (all unconditioned structures whose relaxation finished)

    m3a = {
        "primary_unique_uncond_postrelax": {
            "definition": (
                "Unconditioned generation, post-relaxation, unique set (Stage 10b post-relax unique decision). "
                "No n_nonPt filter (not stated for M3a in the design; the value reported in the manuscript)"
            ),
            "n": int(len(m3a_primary_pop)),
            "by_facet": _facet_epa_stats(m3a_primary_pop, "EPA_post"),
        },
        "secondary_all_relaxed_uncond": {
            "definition": "Unconditioned generation, the whole set whose relaxation finished (no dedup). No n_nonPt filter (diagnostic)",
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
            "definition": "facet composition of the 349 structures of the training dataset (ds-20260808-N349)",
            "n": train_n,
            "by_facet": train_comp,
        },
        "primary_gen_uncond_recon_ok_prededup": {
            "definition": (
                "composition of all unconditioned-generation structures for which the Stage 9 recon succeeded (status==ok) and a facet was assigned"
                "(before dedup; the value reported in the manuscript)"
            ),
            "n": gen_primary_n,
            "by_facet": gen_primary_comp,
        },
        "secondary_gen_uncond_unique_postrelax": {
            "definition": "composition of the unconditioned, post-relaxation unique-set version (the same population as the M3a primary aggregation; diagnostic)",
            "n": gen_secondary_n,
            "by_facet": gen_secondary_comp,
        },
    }

    return m3a, m3b


def compute_m3c(dataset_df: pd.DataFrame, m3a: dict[str, Any]) -> dict[str, Any]:
    """M3c: difference and ratio between the per-facet EPA statistics of the training side and the generation side (M3a primary aggregation).

    The existing logic of M1/M2/M4 and M3a/M3b is not touched at all (acceptance condition: determinism of
    the values already output on re-execution is maintained). The generation-side statistics refer to by_facet of the M3a primary aggregation (unique set) without recomputing it.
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
            sys.exit(f"ERROR: M3c: mean is not computed for facet={f} (the population is empty). The difference cannot be computed")
        if train_sd is None or train_sd == 0:
            sys.exit(f"ERROR: M3c: the training-side SD is undefined or zero for facet={f}. The ratio cannot be computed")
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
            "definition": "per-facet EPA-label (epa_eV) statistics of the 349 structures of the training dataset (ds-20260808-N349)",
            "by_facet": train_stats,
        },
        "gen_facet_epa_stats_ref": {
            "definition": (
                "refers to the per-facet statistics of the M3a primary aggregation (unconditioned, post-relaxation, unique set) (reuse of the existing m3a values, no recomputation)"
            ),
            "by_facet": gen_stats,
        },
        "derived_facet_diff_vs_train_sd": {
            "definition": "per-facet |generated mean - training mean| and its ratio to the training-side SD",
            "by_facet": derived,
            "abs_diff_mean_eV_range": [float(min(diffs)), float(max(diffs))],
            "diff_over_train_sd_ratio_range": [float(min(ratios)), float(max(ratios))],
        },
    }


# ---------------------------------------------------------------------------
# M4: non-Pt breakdown
# ---------------------------------------------------------------------------


def _nonpt_counts(df: pd.DataFrame) -> tuple[int, int, int]:
    pos = df[df["n_nonPt"] > 0]
    n_cond = int((pos["cond"] != "uncond").sum())
    n_uncond = int((pos["cond"] == "uncond").sum())
    return n_cond, n_uncond, n_cond + n_uncond


def compute_m4(
    epa_raw: pd.DataFrame, nu_post: pd.DataFrame, gate_json: dict[str, Any]
) -> dict[str, Any]:
    """M4: breakdown of structures with non-Pt (n_nonPt>0) into conditioned/unconditioned."""
    checks = gate_json["checks"]["g10_10_nonpt_downstream_consistency"]["value"]
    expected_pre = checks["a_prerelax"]["n_nonpt_gt0_in_csv"]
    expected_post = checks["a_postrelax"]["n_nonpt_gt0_in_csv"]

    pre_cond, pre_uncond, pre_total = _nonpt_counts(epa_raw)
    post_cond, post_uncond, post_total = _nonpt_counts(nu_post)

    if pre_total != expected_pre:
        sys.exit(
            f"ERROR (A3 FAIL): M4 prerelax total {pre_total} != gate expected value "
            f"a_prerelax.n_nonpt_gt0_in_csv={expected_pre}. Stopped without reporting numbers."
        )
    if post_total != expected_post:
        sys.exit(
            f"ERROR (A3 FAIL): M4 postrelax total {post_total} != gate expected value "
            f"a_postrelax.n_nonpt_gt0_in_csv={expected_post}. Stopped without reporting numbers."
        )

    return {
        "prerelax": {
            "definition": "structures with n_nonPt>0 in 08_epa_raw/epa_raw.csv (out of all 2944 structures)",
            "conditional": pre_cond,
            "unconditional": pre_uncond,
            "total": pre_total,
            "gate_expected_total": expected_pre,
            "a3_check": "PASS",
        },
        "postrelax": {
            "definition": "structures with n_nonPt>0 in 10_evaluate/stats/novelty_unique_postrelax_<gen_id>.csv",
            "conditional": post_cond,
            "unconditional": post_uncond,
            "total": post_total,
            "gate_expected_total": expected_post,
            "a3_check": "PASS",
        },
    }


# ---------------------------------------------------------------------------
# A4: consistency check of n of M3a/M3b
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
        sys.exit(f"ERROR (A4 FAIL): mismatch in the n consistency check of M3a/M3b: {checks}")
    return {"status": "PASS", "checks": checks, "values": {
        "m3a_primary_n": n_primary,
        "m3a_secondary_n": n_secondary,
        "m3b_primary_n": n_m3b_primary,
        "m3b_secondary_n": n_m3b_secondary,
    }}


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------


def _write_summary_md(path: Path, gen_id: str, m1, m2, m3a, m3b, m3c, m4) -> None:
    lines = []
    lines.append("# Stage 12 first batch: summary of manuscript numbers (M1-M4)")
    lines.append("")
    lines.append(f"- gen_id: {gen_id}")
    lines.append("- Design: Stage 12 manuscript-metrics design")
    lines.append("- This table is a draft for replacing values in the manuscript. Reflecting it into the manuscript draft is done separately.")
    lines.append("")
    lines.append("## Correspondence table: manuscript line number -> old value -> new value")
    lines.append("")
    lines.append("| Manuscript location | Old value | New value |")
    lines.append("|---|---|---|")
    lines.append(
        f"| Abstract line 29 / Sec. 3.2 lines 140 and 222: facet three-class balanced accuracy | 96.8% | "
        f"{m1['balanced_accuracy']*100:.1f}% (95%CI [{m1['ci_95_bootstrap']['lo']*100:.1f}, "
        f"{m1['ci_95_bootstrap']['hi']*100:.1f}]%, n={m1['population_n']}) |"
    )
    lines.append(
        f"| Sec. 3.2 line 140: sensitivity to the classification threshold +-0.03 | 94.3-98.1% | "
        f"{m1['threshold_sensitivity']['min']*100:.1f}-{m1['threshold_sensitivity']['max']*100:.1f}% |"
    )
    lines.append(
        "| Sec. 3.2 line 146: Spearman rho(density x MAE, n=15) | rho=-0.67 to -0.74 (p<0.01) | " +
        "; ".join(
            f"hw={hw}: rho={m2['density_window_results'][hw]['spearman_postrelax']['rho']:.3f} "
            f"(p={m2['density_window_results'][hw]['spearman_postrelax']['p']:.4f})"
            for hw in m2['density_window_results']
        ) + " |"
    )
    m3a_p = m3a["primary_unique_uncond_postrelax"]["by_facet"]
    lines.append(
        f"| Sec. 3.1 line 128: mean post-relaxation EPA per facet (unique set, n={m3a['primary_unique_uncond_postrelax']['n']}) | "
        f"(111)-5.291/(100)-5.102/(110)-4.811 | "
        f"(111){m3a_p['111']['mean_eV']:.3f}/(100){m3a_p['100']['mean_eV']:.3f}/(110){m3a_p['110']['mean_eV']:.3f}"
        f" eV/atom |"
    )
    m3c_train = m3c["train_facet_epa_stats"]["by_facet"]
    m3c_derived = m3c["derived_facet_diff_vs_train_sd"]["by_facet"]
    diff_lo, diff_hi = m3c["derived_facet_diff_vs_train_sd"]["abs_diff_mean_eV_range"]
    ratio_lo, ratio_hi = m3c["derived_facet_diff_vs_train_sd"]["diff_over_train_sd_ratio_range"]
    lines.append(
        f"| Sec. 3.1 line 128, second half (M3c): training-side per-facet mean/SD of EPA, difference from the generated side, ratio to the training SD | "
        f"training (111)-5.287/(100)-5.072/(110)-4.785 eV/atom; difference 0.004-0.029 eV/atom "
        f"(0.07-0.40 times the within-band SD of the training side 0.059/0.073/0.088 eV/atom) | "
        f"training (111){m3c_train['111']['mean_eV']:.3f}±{m3c_train['111']['sd_eV']:.3f}/"
        f"(100){m3c_train['100']['mean_eV']:.3f}±{m3c_train['100']['sd_eV']:.3f}/"
        f"(110){m3c_train['110']['mean_eV']:.3f}±{m3c_train['110']['sd_eV']:.3f} eV/atom; "
        f"difference (111){m3c_derived['111']['abs_diff_mean_eV']:.3f}/"
        f"(100){m3c_derived['100']['abs_diff_mean_eV']:.3f}/"
        f"(110){m3c_derived['110']['abs_diff_mean_eV']:.3f} eV/atom "
        f"(range {diff_lo:.3f}-{diff_hi:.3f}); "
        f"training SD ratio (111){m3c_derived['111']['diff_over_train_sd_ratio']:.2f}/"
        f"(100){m3c_derived['100']['diff_over_train_sd_ratio']:.2f}/"
        f"(110){m3c_derived['110']['diff_over_train_sd_ratio']:.2f} "
        f"(range {ratio_lo:.2f}-{ratio_hi:.2f}) |"
    )
    train_c = m3b["train_dataset"]["by_facet"]
    gen_c = m3b["primary_gen_uncond_recon_ok_prededup"]["by_facet"]
    lines.append(
        f"| Sec. 3.1 line 130: facet composition (training side/generated side, n_gen={m3b['primary_gen_uncond_recon_ok_prededup']['n']}) | "
        f"training (111)23.6%/(100)25.8%/(110)50.6% ; generated (111)15.0%/(100)14.9%/(110)70.1% | "
        f"training (111){train_c['111']['pct']:.1f}%/(100){train_c['100']['pct']:.1f}%/(110){train_c['110']['pct']:.1f}% ; "
        f"generated (111){gen_c['111']['pct']:.1f}%/(100){gen_c['100']['pct']:.1f}%/(110){gen_c['110']['pct']:.1f}% |"
    )
    pre = m4["prerelax"]
    lines.append(
        f"| Sec. 3.5 line 214: breakdown of non-Pt contamination (prerelax) | 26 structures (conditioned 15/unconditioned 11) | "
        f"{pre['total']} structures (conditioned {pre['conditional']}/unconditioned {pre['unconditional']}) |"
    )
    lines.append("")
    lines.append("## For the detailed numbers, see manuscript_metrics_<gen_id>.json in the same directory.")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run(config: dict[str, Any]) -> None:
    # fixed to the canonical arm (independent of gen_id; see the comment of load_inputs())
    gen_id = config["paper"]["canonical_gen_id"]

    inputs = load_inputs(config)
    pe = inputs["pe"]
    recon = inputs["recon"]
    dataset_df = inputs["dataset_df"]
    epa_raw = inputs["epa_raw"]
    nu_post = inputs["nu_post"]
    gate_json = inputs["gate_json"]
    a1_report = inputs["a1_report"]

    print("=== A1: measured confirmation of the inputs ===")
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
    print("=== M3c done ===")

    m4 = compute_m4(epa_raw, nu_post, gate_json)
    print(f"=== M4 done: prerelax total={m4['prerelax']['total']} postrelax total={m4['postrelax']['total']} ===")

    a4_check = check_a4(m3a, m3b)
    print(f"=== A4 check: {a4_check['status']} {a4_check['checks']} ===")

    output_dir = PROJECT_ROOT / "12_paper" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "meta": {
            "gen_id": gen_id,
            "registry_gen_id_at_run_time": config["registry"]["gen_id"],  # reference information. Normal even if it differs from gen_id
            "dataset_id": config["registry"]["dataset_id"],
            "design_ref": "docs/design/15_stage12_paper_metrics.md, docs/design/17_stage12_paper_metrics_batch2.md §10/§11",
        },
        "acceptance_checks": {
            "A1_input_realized": a1_report,
            "A2_m1_confusion_class_nonzero": "PASS (see m1.class_n)",
            "A3_m4_total_match_gate": "PASS (see m4.*.a3_check)",
            "A4_n_consistency": a4_check,
            "A5_population_definitions": "embedded in the definition/population_definition field under each indicator",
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
