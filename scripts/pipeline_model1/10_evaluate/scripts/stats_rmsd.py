#!/usr/bin/env python3
"""Stage 10e: RMSD and statistics (the two tests C1 and C2 are pre-registered).

Definition of RMSD: use as it is the `rmsd_movable_A` computed by 10a (find_mic RMSD of the movable atoms,
before relaxation = Stage 9 reconstructed slab vs after relaxation = 10a output) (not recomputed).

Groups compared (both are reported regardless of the result):
  C1 = uncond vs EPA-conditioned (pool of the 15 conditions). Only converged=True.
  C2 = novel (prerelax decision) vs non-novel. Only converged=True. Includes uncond
       (novelty is also defined for uncond), but the version excluding uncond
       (subset=excl_uncond) is also always reported.

Input: 10_evaluate/output/<gen_id>/relax_generated_summary.csv
      (id, cond, converged, rmsd_movable_A)
      + 10_evaluate/stats/novelty_unique_prerelax_<gen_id>.csv (novel, for C2)
      + 08_epa_raw/output/<gen_id>/epa_raw.csv (n_nonPt, for the note of the descriptive statistics)
Output: 10_evaluate/stats/rmsd_stats_<gen_id>.csv
      columns: comparison_id, group, subset, n, n_excluded_nonconverged,
          n_nonpt_in_group, mean_A, median_A, q25_A, q75_A, min_A, max_A
      10_evaluate/stats/rmsd_test_<gen_id>.json

No interpretation of p values and effect sizes is written (only numbers are output).

Revision: in the full Stage 8 run, 23 of 2,944 structures
turned out to contain non-Pt atoms. **The group definitions of C1 and C2 are not changed** (done with all structures;
so that the pre-registration fixed earlier is not moved). However, the number of non-Pt structures of each group is
noted in the descriptive statistics as the column `n_nonpt_in_group`.

Implementer's decisions:
- The `comparisons` array has 3 elements: id="C1_uncond_vs_cond"(subset=all),
  id="C2_novel_vs_nonnovel"(subset=all), and the same id (subset=excl_uncond).
  The acceptance check requires "both C1_uncond_vs_cond and C2_novel_vs_nonnovel exist"
  and does not prohibit duplicate ids, so in this form the requirement that "C2 is always reported with
  both subsets" is satisfied. The Holm correction (k=2) targets only the two primary comparisons
  C1(subset=all) and C2(subset=all);
  C2(subset=excl_uncond) is a sensitivity analysis not included in the pre-registered family of k=2 tests,
  and p_value_holm=p_value (uncorrected) is recorded and stated in the note.
- Sign of the effect size: `effect_size_name` states that the U returned by scipy.stats.mannwhitneyu(group_a,
  group_b) is the statistic corresponding to group_a, and that
  when r = 1 - 2*U/(n_a*n_b) is positive, the values of group_a tend to be smaller than
  those of group_b (lower rank) (the sign was checked by a measured
  verification).
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATS_DIR = PROJECT_ROOT / "10_evaluate" / "stats"

EFFECT_SIZE_NAME = (
    "rank_biserial_r = 1 - 2*U_a/(n_a*n_b), where U_a is the Mann-Whitney U "
    "statistic returned by scipy.stats.mannwhitneyu(group_a_values, "
    "group_b_values, alternative='two-sided') (U corresponding to group_a). "
    "r > 0 means group_a's RMSD values tend to be SMALLER (lower rank) than "
    "group_b's; r < 0 means group_a tends to be LARGER. Verified empirically "
    "(see delegation report)."
)


def _is_true(v: str | None) -> bool:
    return (v or "").strip().lower() == "true"


def load_relax_summary(gen_id: str) -> list[dict[str, str]]:
    path = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "relax_generated_summary.csv"
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Run --substage 10a-merge first.")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_novelty_prerelax_flags(gen_id: str) -> dict[tuple[str, str], bool]:
    path = STATS_DIR / f"novelty_unique_prerelax_{gen_id}.csv"
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Run --substage 10b first.")
    lookup: dict[tuple[str, str], bool] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lookup[(r["id"], r["cond"])] = r["novel"].strip().lower() == "true"
    return lookup


def load_nonpt_lookup(gen_id: str) -> dict[tuple[str, str], int]:
    """(id, cond) -> n_nonPt of 08_epa_raw/output/<gen_id>/epa_raw.csv.

    The group definitions of C1 and C2 are not changed. The number of non-Pt structures is used only to give the
    descriptive statistics of rmsd_stats_<gen_id>.csv a note column.
    """
    epa_raw_csv = PROJECT_ROOT / "08_epa_raw" / "output" / gen_id / "epa_raw.csv"
    if not epa_raw_csv.exists():
        sys.exit(f"ERROR: {epa_raw_csv} not found. Run Stage 8 first.")
    lookup: dict[tuple[str, str], int] = {}
    with open(epa_raw_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lookup[(r["id"], r["cond"])] = int(r["n_nonPt"])
    return lookup


def _n_nonpt_in_group(members: list[dict[str, str]], nonpt_lookup: dict[tuple[str, str], int]) -> int:
    """Number of members with n_nonPt > 0 in the group (converged and corresponding to values)."""
    n = 0
    for r in members:
        key = (r["id"], r["cond"])
        if key not in nonpt_lookup:
            sys.exit(f"ERROR: id={r['id']!r} cond={r['cond']!r} missing epa_raw.csv n_nonPt entry (10e).")
        if nonpt_lookup[key] > 0:
            n += 1
    return n


def descriptive(
    values: list[float], n_excluded_nonconverged: int, n_nonpt_in_group: int
) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "n_excluded_nonconverged": n_excluded_nonconverged,
            "n_nonpt_in_group": n_nonpt_in_group,
            "mean_A": None,
            "median_A": None,
            "q25_A": None,
            "q75_A": None,
            "min_A": None,
            "max_A": None,
        }
    arr = np.asarray(values, dtype=float)
    return {
        "n": n,
        "n_excluded_nonconverged": n_excluded_nonconverged,
        "n_nonpt_in_group": n_nonpt_in_group,
        "mean_A": float(arr.mean()),
        "median_A": float(np.median(arr)),
        "q25_A": float(np.percentile(arr, 25)),
        "q75_A": float(np.percentile(arr, 75)),
        "min_A": float(arr.min()),
        "max_A": float(arr.max()),
    }


def build_c1_groups(
    rows: list[dict[str, str]], nonpt_lookup: dict[tuple[str, str], int]
) -> dict[str, dict[str, Any]]:
    uncond_all = [r for r in rows if r["cond"] == "uncond"]
    cond_all = [r for r in rows if r["cond"] != "uncond"]
    uncond_conv = [r for r in uncond_all if _is_true(r["converged"])]
    cond_conv = [r for r in cond_all if _is_true(r["converged"])]
    return {
        "uncond": {
            "values": [float(r["rmsd_movable_A"]) for r in uncond_conv],
            "n_excluded": len(uncond_all) - len(uncond_conv),
            "n_nonpt_in_group": _n_nonpt_in_group(uncond_conv, nonpt_lookup),
        },
        "cond_pooled": {
            "values": [float(r["rmsd_movable_A"]) for r in cond_conv],
            "n_excluded": len(cond_all) - len(cond_conv),
            "n_nonpt_in_group": _n_nonpt_in_group(cond_conv, nonpt_lookup),
        },
    }


def build_c2_groups(
    rows: list[dict[str, str]],
    novelty_lookup: dict[tuple[str, str], bool],
    nonpt_lookup: dict[tuple[str, str], int],
    subset: str,
) -> dict[str, dict[str, Any]]:
    subset_rows = rows if subset == "all" else [r for r in rows if r["cond"] != "uncond"]

    novel_all: list[dict[str, str]] = []
    nonnovel_all: list[dict[str, str]] = []
    for r in subset_rows:
        key = (r["id"], r["cond"])
        if key not in novelty_lookup:
            sys.exit(f"ERROR: id={r['id']!r} cond={r['cond']!r} missing novelty_unique_prerelax entry (10e C2).")
        (novel_all if novelty_lookup[key] else nonnovel_all).append(r)

    novel_conv = [r for r in novel_all if _is_true(r["converged"])]
    nonnovel_conv = [r for r in nonnovel_all if _is_true(r["converged"])]
    return {
        "novel": {
            "values": [float(r["rmsd_movable_A"]) for r in novel_conv],
            "n_excluded": len(novel_all) - len(novel_conv),
            "n_nonpt_in_group": _n_nonpt_in_group(novel_conv, nonpt_lookup),
        },
        "non_novel": {
            "values": [float(r["rmsd_movable_A"]) for r in nonnovel_conv],
            "n_excluded": len(nonnovel_all) - len(nonnovel_conv),
            "n_nonpt_in_group": _n_nonpt_in_group(nonnovel_conv, nonpt_lookup),
        },
    }


def run_mwu_test(
    group_a_vals: list[float],
    group_b_vals: list[float],
    min_group_n: int,
    bootstrap_seed: int,
    n_bootstrap: int,
) -> dict[str, Any]:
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
            "effect_size_name": EFFECT_SIZE_NAME,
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

    r_ci = [float(np.percentile(boot_r, 2.5)), float(np.percentile(boot_r, 97.5))]
    diff_ci = [float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))]

    return {
        "n_a": n_a,
        "n_b": n_b,
        "test": "mann_whitney_u",
        "alternative": "two-sided",
        "U": U,
        "p_value": p_value,
        "effect_size_name": EFFECT_SIZE_NAME,
        "effect_size": r,
        "effect_size_ci95": r_ci,
        "median_diff_A": median_diff,
        "median_diff_ci95": diff_ci,
        "test_skipped_reason": None,
    }


def _holm_pair(p_values: list[float | None]) -> list[float | None]:
    """k=2 Holm correction (if either is None, that element stays None)."""
    if any(p is None for p in p_values):
        return p_values
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted: list[float | None] = [None] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, p_values[idx] * (m - rank))
        adj = max(adj, prev)
        adjusted[idx] = adj
        prev = adj
    return adjusted


def run(config: dict[str, Any]) -> None:
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    stats_cfg = config.get("evaluate", {}).get("stats")
    if stats_cfg is None:
        sys.exit("ERROR: config missing 'evaluate.stats' section")
    for k in ("bootstrap_seed", "min_group_n", "n_comparisons"):
        if k not in stats_cfg:
            sys.exit(f"ERROR: config.evaluate.stats missing key: {k}")
    bootstrap_seed = stats_cfg["bootstrap_seed"]
    min_group_n = stats_cfg["min_group_n"]
    n_comparisons = stats_cfg["n_comparisons"]
    n_bootstrap = 10000  # evaluate.stats.ci == "bootstrap_10000" (existing value of the design)

    STATS_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_relax_summary(gen_id)
    novelty_lookup = load_novelty_prerelax_flags(gen_id)
    nonpt_lookup = load_nonpt_lookup(gen_id)

    csv_rows: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []

    # --- C1 --- (the group definition is not changed)
    c1_groups = build_c1_groups(rows, nonpt_lookup)
    for group_name in ("uncond", "cond_pooled"):
        g = c1_groups[group_name]
        desc = descriptive(g["values"], g["n_excluded"], g["n_nonpt_in_group"])
        csv_rows.append({"comparison_id": "C1_uncond_vs_cond", "group": group_name, "subset": "all", **desc})

    c1_test = run_mwu_test(
        c1_groups["uncond"]["values"], c1_groups["cond_pooled"]["values"], min_group_n, bootstrap_seed, n_bootstrap
    )
    comparisons.append(
        {
            "id": "C1_uncond_vs_cond",
            "groups_definition": {"group_a": "uncond", "group_b": "cond_pooled"},
            "subset": "all",
            **c1_test,
        }
    )

    # --- C2 (subset=all, subset=excl_uncond) --- (the group definition is not changed)
    c2_subset_tests: dict[str, dict[str, Any]] = {}
    for subset in ("all", "excl_uncond"):
        c2_groups = build_c2_groups(rows, novelty_lookup, nonpt_lookup, subset)
        for group_name in ("novel", "non_novel"):
            g = c2_groups[group_name]
            desc = descriptive(g["values"], g["n_excluded"], g["n_nonpt_in_group"])
            csv_rows.append({"comparison_id": "C2_novel_vs_nonnovel", "group": group_name, "subset": subset, **desc})

        c2_test = run_mwu_test(
            c2_groups["novel"]["values"], c2_groups["non_novel"]["values"], min_group_n, bootstrap_seed, n_bootstrap
        )
        c2_subset_tests[subset] = c2_test

    # Holm correction (k=2): only the primary comparisons C1(subset=all) and C2(subset=all) are targeted
    # (pre-registered k=2; excl_uncond is not included in the correction as a sensitivity analysis.
    # Implementer's decision; see the top of the docstring).
    p_c1 = c1_test["p_value"]
    p_c2_all = c2_subset_tests["all"]["p_value"]
    p_c1_holm, p_c2_all_holm = _holm_pair([p_c1, p_c2_all])
    c1_test["p_value_holm"] = p_c1_holm
    comparisons[0]["p_value_holm"] = p_c1_holm

    for subset in ("all", "excl_uncond"):
        test = c2_subset_tests[subset]
        note = None
        if subset == "excl_uncond":
            test["p_value_holm"] = test["p_value"]
            note = (
                "sensitivity subset outside the pre-registered k=2 Holm family "
                "(C1 + C2 subset=all only); p_value_holm==p_value (uncorrected)."
            )
        else:
            test["p_value_holm"] = p_c2_all_holm
        entry = {
            "id": "C2_novel_vs_nonnovel",
            "groups_definition": {"group_a": "novel", "group_b": "non_novel"},
            "subset": subset,
            **test,
        }
        if note is not None:
            entry["note"] = note
        comparisons.append(entry)

    stats_csv_path = STATS_DIR / f"rmsd_stats_{gen_id}.csv"
    fieldnames = [
        "comparison_id", "group", "subset", "n", "n_excluded_nonconverged",
        "n_nonpt_in_group", "mean_A", "median_A", "q25_A", "q75_A", "min_A", "max_A",
    ]
    with open(stats_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in csv_rows:
            w.writerow({k: r[k] for k in fieldnames})
    print(f"[10e] rmsd_stats -> {stats_csv_path} ({len(csv_rows)} rows)")

    test_json = {
        "n_comparisons": n_comparisons,
        "bootstrap_seed": bootstrap_seed,
        "n_bootstrap": n_bootstrap,
        "note_not_independent": (
            "C1 and C2 both draw from the same underlying converged-structure "
            "population (C1's cond_pooled group and C2's groups overlap); they "
            "are not statistically independent tests."
        ),
        "comparisons": comparisons,
    }
    test_json_path = STATS_DIR / f"rmsd_test_{gen_id}.json"
    with open(test_json_path, "w", encoding="utf-8") as f:
        json.dump(test_json, f, indent=2, ensure_ascii=False)
    print(f"[10e] rmsd_test -> {test_json_path}")
