#!/usr/bin/env python3
"""Self-verification of the acceptance conditions (A1-A8) of the Stage 4 Step 3 surface-label fix.

(Acceptance conditions of the surface-label fix of the dataset stage.)

For the existing 349 files 04_dataset/output/cut/*.cif (+ the correspondence table of
facet/material_id/n_atoms of 04_dataset/output/dataset.csv), compute the new labels **read-only**
and judge A1-A8 mechanically. To avoid implementing the logic twice, the label computation itself
imports and uses geometric_surface_label of build_dataset.py.

Nothing is written under 04_dataset/output/. The output is only stdout and
tmp/surface_label_verify/verify_<UTC>.json.

CLI: python3 -u 04_dataset/scripts/verify_surface_label.py --config config/pipeline.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import geometric_surface_label  # noqa: E402  (imported to avoid implementing the logic twice)

# A3: expected distribution of facet x N x n_True (transcribed from the table of the design document)
EXPECTED_A3: dict[tuple[str, int], dict[int, int]] = {
    ("100", 16): {7: 2},
    ("100", 17): {8: 15},
    ("100", 18): {9: 45},
    ("100", 19): {10: 18},
    ("100", 20): {11: 10},
    ("110", 16): {7: 3},
    ("110", 17): {8: 23},
    ("110", 18): {9: 99, 10: 1},
    ("110", 19): {10: 33},
    ("110", 20): {11: 19},
    ("111", 16): {7: 2},
    ("111", 17): {8: 10},
    ("111", 18): {9: 40},
    ("111", 19): {10: 21},
    ("111", 20): {11: 8},
}

# A2: expected histogram of n_bottom and the only exceptional structure
EXPECTED_A2_HIST = {8: 1, 9: 348}
EXPECTED_A2_EXCEPTION_ID = "Pt_110_3x3x1_v2-03_a2-183_Pt"

# A5: sweep values for threshold robustness
A5_THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]


def load_dataset_rows(dataset_csv: Path) -> list[dict[str, str]]:
    if not dataset_csv.exists():
        sys.exit(f"ERROR: {dataset_csv} not found.")
    with open(dataset_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def compute_labels(rows: list[dict[str, str]], z_gap_A: float) -> list[dict[str, Any]]:
    """Compute geometric_surface_label for all structures and attach the information needed for the cross-check."""
    results = []
    for row in rows:
        cut_cif = row["cut_cif"]
        surf = geometric_surface_label(cut_cif, z_gap_A)
        n = len(surf)
        n_true = int(sum(surf))
        n_bottom = n - n_true
        results.append(
            {
                "material_id": row["material_id"],
                "facet": row["facet"],
                "n_atoms_csv": int(row["n_atoms"]),
                "n": n,
                "n_true": n_true,
                "n_bottom": n_bottom,
                "surface": surf,
                "cut_cif": cut_cif,
            }
        )
    return results


def check_a1(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Check that n_True == N - n_bottom holds for all structures. N is the number of atoms of the structure actually read
    (it should also agree with the n_atoms column of dataset.csv)."""
    fails = []
    for r in results:
        if r["n_true"] != r["n"] - r["n_bottom"]:
            fails.append({"material_id": r["material_id"], "n": r["n"], "n_true": r["n_true"], "n_bottom": r["n_bottom"]})
        if r["n"] != r["n_atoms_csv"]:
            fails.append({"material_id": r["material_id"], "reason": "n_atoms mismatch vs dataset.csv",
                          "n_from_cif": r["n"], "n_atoms_csv": r["n_atoms_csv"]})
    return {"pass": len(fails) == 0, "n_checked": len(results), "n_fail": len(fails), "fails": fails}


def check_a2(results: list[dict[str, Any]]) -> dict[str, Any]:
    hist = Counter(r["n_bottom"] for r in results)
    hist_dict = dict(sorted(hist.items()))
    exception_ids = sorted(r["material_id"] for r in results if r["n_bottom"] != 9)
    hist_match = hist_dict == EXPECTED_A2_HIST
    exception_match = exception_ids == [EXPECTED_A2_EXCEPTION_ID]
    return {
        "pass": hist_match and exception_match,
        "n_bottom_histogram": hist_dict,
        "expected_histogram": EXPECTED_A2_HIST,
        "exception_ids": exception_ids,
        "expected_exception_id": EXPECTED_A2_EXCEPTION_ID,
    }


def build_a3_distribution(results: list[dict[str, Any]]) -> dict[str, dict[int, int]]:
    dist: dict[tuple[str, int], Counter] = {}
    for r in results:
        key = (r["facet"], r["n"])
        dist.setdefault(key, Counter())[r["n_true"]] += 1
    # convert the keys to strings for JSON
    out = {}
    for (facet, n), counter in sorted(dist.items()):
        out[f"{facet}_N{n}"] = dict(sorted(counter.items()))
    return out


def check_a3(results: list[dict[str, Any]]) -> dict[str, Any]:
    actual: dict[tuple[str, int], Counter] = {}
    for r in results:
        key = (r["facet"], r["n"])
        actual.setdefault(key, Counter())[r["n_true"]] += 1
    actual_dict = {k: dict(sorted(v.items())) for k, v in actual.items()}
    match = actual_dict == EXPECTED_A3
    mismatches = {}
    all_keys = set(actual_dict) | set(EXPECTED_A3)
    for k in all_keys:
        a = actual_dict.get(k)
        e = EXPECTED_A3.get(k)
        if a != e:
            mismatches[f"{k[0]}_N{k[1]}"] = {"actual": a, "expected": e}
    return {
        "pass": match,
        "distribution": build_a3_distribution(results),
        "mismatches": mismatches,
    }


def check_a4(results: list[dict[str, Any]]) -> dict[str, Any]:
    all_true = [r["material_id"] for r in results if r["n_true"] == r["n"]]
    almost_none_true = [r["material_id"] for r in results if r["n_true"] in (0, 1)]
    return {
        "pass": len(all_true) == 0 and len(almost_none_true) == 0,
        "n_all_true": len(all_true),
        "n_true_0_or_1": len(almost_none_true),
        "all_true_ids": all_true,
        "true_0_or_1_ids": almost_none_true,
    }


def check_a5(rows: list[dict[str, str]]) -> dict[str, Any]:
    per_threshold = {}
    all_match = True
    for thr in A5_THRESHOLDS:
        res = compute_labels(rows, thr)
        a2 = check_a2(res)
        a3 = check_a3(res)
        ok = a2["pass"] and a3["pass"]
        all_match = all_match and ok
        per_threshold[str(thr)] = {
            "a2_pass": a2["pass"],
            "a3_pass": a3["pass"],
            "n_bottom_histogram": a2["n_bottom_histogram"],
            "exception_ids": a2["exception_ids"],
        }
    return {"pass": all_match, "per_threshold": per_threshold}


def check_a8(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Same decision as the flip decision of 05_cache/scripts/run.py:159-166
    ("is surface==True the 9 atoms on the largest-z side?" = "does the False side (=lab0) coincide with the 9 atoms on the smallest-z side (=low9)?")
    evaluated for the new labels. The code of 05_cache is not changed; only the same decision formula is reproduced here
    (the CIF read order is of the same implementation lineage as Structure.from_file, so they agree).
    """
    from pymatgen.io.cif import CifParser

    n_pass = 0
    n_fail = 0
    by_n: dict[int, dict[str, int]] = {}
    fail_ids = []
    for r in results:
        cif_str = Path(r["cut_cif"]).read_text(encoding="utf-8")
        s = CifParser.from_str(cif_str).parse_structures(primitive=False, on_error="ignore")[0]
        z = np.array([site.coords[2] for site in s])
        low9 = set(np.argsort(z)[:9].tolist())
        lab0 = set(i for i, v in enumerate(r["surface"]) if not v)
        n = r["n"]
        by_n.setdefault(n, {"pass": 0, "fail": 0})
        if lab0 == low9:
            n_pass += 1
            by_n[n]["pass"] += 1
        else:
            n_fail += 1
            by_n[n]["fail"] += 1
            fail_ids.append(r["material_id"])
    return {
        "note": "Diagnostic only. A8 is not counted as failed even if some do not pass. 05_cache has not been changed.",
        "n_pass": n_pass,
        "n_fail": n_fail,
        "by_n_atoms": dict(sorted(by_n.items())),
        "fail_ids": fail_ids,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Self-verification of the acceptance conditions of the Stage 4 Step 3 surface label")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    args = ap.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        sys.exit(f"ERROR: config not found: {config_path}")
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    dataset_cfg = config["dataset"]
    z_gap_A = dataset_cfg["surface_z_gap_A"]  # stop with KeyError (no silent fallback)

    dataset_csv = PROJECT_ROOT / "04_dataset" / "output" / "dataset.csv"
    rows = load_dataset_rows(dataset_csv)
    print(f"Loaded {len(rows)} rows from {dataset_csv}")
    print(f"z_gap_A (from config.dataset.surface_z_gap_A) = {z_gap_A}")

    results = compute_labels(rows, z_gap_A)

    a1 = check_a1(results)
    a2 = check_a2(results)
    a3 = check_a3(results)
    a4 = check_a4(results)
    a5 = check_a5(rows)
    a8 = check_a8(results)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "z_gap_A": z_gap_A,
        "n_structures": len(results),
        "A1_n_true_eq_n_minus_n_bottom": a1,
        "A2_n_bottom_histogram": a2,
        "A3_facet_N_ntrue_distribution": a3,
        "A4_degenerate_check": a4,
        "A5_threshold_robustness": a5,
        "A8_downstream_flip_smoke": a8,
    }

    print("\n=== Judgement table ===")
    print(f"A1 (n_true == n - n_bottom, and n == n_atoms of dataset.csv): {'PASS' if a1['pass'] else 'FAIL'}"
          f"  (n_fail={a1['n_fail']}/{a1['n_checked']})")
    print(f"A2 (n_bottom histogram == {{8:1, 9:348}}): {'PASS' if a2['pass'] else 'FAIL'}"
          f"  histogram={a2['n_bottom_histogram']}  exception_ids={a2['exception_ids']}")
    print(f"A3 (facet x N x n_true distribution): {'PASS' if a3['pass'] else 'FAIL'}"
          f"  n_mismatch_keys={len(a3['mismatches'])}")
    print(f"A4 (degenerate check, all-True=0 / True-0-or-1=0): {'PASS' if a4['pass'] else 'FAIL'}"
          f"  n_all_true={a4['n_all_true']}  n_true_0_or_1={a4['n_true_0_or_1']}")
    print(f"A5 (threshold robustness over {A5_THRESHOLDS}): {'PASS' if a5['pass'] else 'FAIL'}")
    print(f"A8 (downstream flip smoke, diagnostic only): pass={a8['n_pass']} fail={a8['n_fail']}"
          f"  by_n_atoms={a8['by_n_atoms']}")

    out_dir = PROJECT_ROOT / "tmp" / "surface_label_verify"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"verify_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n-> {out_path}")


if __name__ == "__main__":
    main()
