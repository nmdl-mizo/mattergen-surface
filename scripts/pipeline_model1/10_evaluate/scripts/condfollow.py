#!/usr/bin/env python3
"""Stage 10c: condition-following (condfollow) MAE. Both the primary evaluation point (raw) and the secondary evaluation point (postrelax)
are produced by a single script.

The primary indicator is the threshold-free MAE. The on-target rate is handled only by the sweep of 10d
(this script uses no threshold at all).

Input:
  raw:       08_epa_raw/output/<gen_id>/epa_raw.csv (achieved=EPA)
             + 07_generate/output/<gen_id>/generated_index.csv (target)
             + 09_reconstruct/output/<gen_id>/recon_summary.csv (facet carried over)
  postrelax: 10_evaluate/output/<gen_id>/post_relax_epa.csv (achieved=EPA_post, with a facet column)
             + 07_generate/output/<gen_id>/generated_index.csv (target)
  training EPA range: epa_eV min/max of 04_dataset/output/dataset.csv

Output: 10_evaluate/stats/condfollow_{raw,postrelax}_<gen_id>.csv
      columns: scope, scope_value, region, composition, n, mae_eV, bias_eV, median_abs_dev_eV, evalpoint
      (scope is overall|cond|facet|facet_cond|excluded_uncond,
      composition is pure_pt|has_nonpt|all)

Revision: in the full Stage 8 run, 23 of 2,944 structures
(31 atoms) turned out to contain non-Pt atoms (`n_nonpt_recorded` of the Stage 8 gate record).
The existing granularity of scope x region is kept, and it is multiplied by
composition (the 3 values pure_pt/has_nonpt/all), and all combinations are output.
The headline number in the manuscript is composition=pure_pt.

Implementer's decisions:
- The region-wise aggregation was made by adding rows with region=interp/extrap
  only to scope=overall. With the composition
  added, the number of scope=cond rows is 15x3 (pure_pt/has_nonpt/all)
  (a result of following the instruction "keep the granularity of scope x region and
  multiply it by composition").

- "Record the number of excluded (uncond) in the CSV" is realized by adding one row to the same CSV as a dedicated diagnostic row
  (scope="excluded_uncond", scope_value="uncond")
  (all 4 scope kinds of the schema still exist; only the row is added).
  This diagnostic row is also output as 3 rows, one per composition.
- Rows whose facet is "" on the Stage 9 side (facet_unclassified etc.) are excluded from the aggregation of the facet/facet_cond
  scopes (but included in the overall/cond scopes). This is not a
  silent fallback (filling unknown values arbitrarily); it respects the
  "facet unknown" explicitly recorded by Stage 9 and removes those rows from the relevant scopes. It does not affect
  n of overall/cond, which are not excluded.
- composition="all" is the set of pure_pt and has_nonpt combined (equivalent to the
  unstratified aggregation).
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATS_DIR = PROJECT_ROOT / "10_evaluate" / "stats"


def _bool_str(v: str | None) -> bool:
    return (v or "").strip().lower() in ("true", "1")


def compute_epa_range() -> tuple[float, float]:
    dataset_csv = PROJECT_ROOT / "04_dataset" / "output" / "dataset.csv"
    if not dataset_csv.exists():
        sys.exit(f"ERROR: {dataset_csv} not found.")
    with open(dataset_csv, newline="", encoding="utf-8") as f:
        vals = [float(r["epa_eV"]) for r in csv.DictReader(f)]
    if not vals:
        sys.exit(f"ERROR: {dataset_csv} has 0 rows.")
    return min(vals), max(vals)


def _region_of(target: float, lo: float, hi: float) -> str:
    return "interp" if lo <= target <= hi else "extrap"


def load_target_lookup(gen_id: str) -> dict[tuple[str, str], float | None]:
    """(id, cond) -> epa_target from generated_index.csv (None for uncond)."""
    index_csv = PROJECT_ROOT / "07_generate" / "output" / gen_id / "generated_index.csv"
    if not index_csv.exists():
        sys.exit(f"ERROR: {index_csv} not found. Run Stage 7 first.")
    lookup: dict[tuple[str, str], float | None] = {}
    with open(index_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not _bool_str(r.get("parse_ok")):
                continue
            cif_name = r.get("cif_name") or ""
            if not cif_name:
                continue
            struct_id = Path(cif_name).stem
            cond = r["condition"]
            raw_target = r.get("epa_target")
            target = float(raw_target) if raw_target not in (None, "") else None
            lookup[(struct_id, cond)] = target
    return lookup


def load_facet_lookup_from_recon(gen_id: str) -> dict[tuple[str, str], str]:
    recon_csv = PROJECT_ROOT / "09_reconstruct" / "output" / gen_id / "recon_summary.csv"
    if not recon_csv.exists():
        sys.exit(f"ERROR: {recon_csv} not found. Run Stage 9 first.")
    lookup: dict[tuple[str, str], str] = {}
    with open(recon_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lookup[(r["id"], r["cond"])] = r["facet"]
    return lookup


def load_nonpt_lookup(gen_id: str) -> dict[tuple[str, str], int]:
    """(id, cond) -> n_nonPt of 08_epa_raw/output/<gen_id>/epa_raw.csv."""
    epa_raw_csv = PROJECT_ROOT / "08_epa_raw" / "output" / gen_id / "epa_raw.csv"
    if not epa_raw_csv.exists():
        sys.exit(f"ERROR: {epa_raw_csv} not found. Run Stage 8 first.")
    lookup: dict[tuple[str, str], int] = {}
    with open(epa_raw_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lookup[(r["id"], r["cond"])] = int(r["n_nonPt"])
    return lookup


def _composition_counter() -> dict[str, int]:
    return {"all": 0, "pure_pt": 0, "has_nonpt": 0}


def _bump_composition(counter: dict[str, int], n_nonpt: int) -> None:
    counter["all"] += 1
    counter["pure_pt" if n_nonpt == 0 else "has_nonpt"] += 1


def build_points_raw(gen_id: str, lo: float, hi: float) -> tuple[list[dict[str, Any]], dict[str, int]]:
    epa_raw_csv = PROJECT_ROOT / "08_epa_raw" / "output" / gen_id / "epa_raw.csv"
    if not epa_raw_csv.exists():
        sys.exit(f"ERROR: {epa_raw_csv} not found. Run Stage 8 first.")

    target_lookup = load_target_lookup(gen_id)
    facet_lookup = load_facet_lookup_from_recon(gen_id)

    points: list[dict[str, Any]] = []
    n_excluded_uncond = _composition_counter()
    with open(epa_raw_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["id"], r["cond"])
            if key not in target_lookup:
                sys.exit(
                    f"ERROR: id={r['id']!r} cond={r['cond']!r} (epa_raw.csv) not found in "
                    "generated_index.csv (target lookup)."
                )
            target = target_lookup[key]
            n_nonpt = int(r["n_nonPt"])
            if target is None:
                _bump_composition(n_excluded_uncond, n_nonpt)
                continue
            if key not in facet_lookup:
                sys.exit(
                    f"ERROR: id={r['id']!r} cond={r['cond']!r} (epa_raw.csv) not found in "
                    "recon_summary.csv (facet lookup)."
                )
            facet = facet_lookup[key]
            achieved = float(r["EPA"])
            points.append(
                {
                    "cond": r["cond"],
                    "facet": facet,
                    "delta": achieved - target,
                    "region": _region_of(target, lo, hi),
                    "n_nonpt": n_nonpt,
                }
            )
    return points, n_excluded_uncond


def build_points_postrelax(gen_id: str, lo: float, hi: float) -> tuple[list[dict[str, Any]], dict[str, int]]:
    post_relax_csv = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "post_relax_epa.csv"
    if not post_relax_csv.exists():
        sys.exit(f"ERROR: {post_relax_csv} not found. Run --substage 10a-merge (sp_epa) first.")

    target_lookup = load_target_lookup(gen_id)
    nonpt_lookup = load_nonpt_lookup(gen_id)

    points: list[dict[str, Any]] = []
    n_excluded_uncond = _composition_counter()
    with open(post_relax_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["id"], r["cond"])
            if key not in target_lookup:
                sys.exit(
                    f"ERROR: id={r['id']!r} cond={r['cond']!r} (post_relax_epa.csv) not found in "
                    "generated_index.csv (target lookup)."
                )
            target = target_lookup[key]
            if key not in nonpt_lookup:
                sys.exit(
                    f"ERROR: id={r['id']!r} cond={r['cond']!r} (post_relax_epa.csv) not found in "
                    "epa_raw.csv (n_nonPt lookup)."
                )
            n_nonpt = nonpt_lookup[key]
            if target is None:
                _bump_composition(n_excluded_uncond, n_nonpt)
                continue
            achieved = float(r["EPA_post"])
            points.append(
                {
                    "cond": r["cond"],
                    "facet": r["facet"],
                    "delta": achieved - target,
                    "region": _region_of(target, lo, hi),
                    "n_nonpt": n_nonpt,
                }
            )
    return points, n_excluded_uncond


def _stats(deltas: list[float]) -> tuple[int, float, float, float]:
    n = len(deltas)
    mae = sum(abs(d) for d in deltas) / n
    bias = sum(deltas) / n
    abs_sorted = sorted(abs(d) for d in deltas)
    mid = n // 2
    med = abs_sorted[mid] if n % 2 == 1 else (abs_sorted[mid - 1] + abs_sorted[mid]) / 2.0
    return n, mae, bias, med


_COMPOSITIONS = ("pure_pt", "has_nonpt", "all")


def _filter_by_composition(points: list[dict[str, Any]], composition: str) -> list[dict[str, Any]]:
    if composition == "all":
        return points
    if composition == "pure_pt":
        return [p for p in points if p["n_nonpt"] == 0]
    if composition == "has_nonpt":
        return [p for p in points if p["n_nonpt"] > 0]
    raise ValueError(f"unknown composition: {composition!r}")


def build_rows(
    points: list[dict[str, Any]], evalpoint: str, n_excluded_uncond: dict[str, int]
) -> list[dict[str, Any]]:
    """Keep the existing granularity of scope x region and
    multiply it by composition (pure_pt/has_nonpt/all), outputting all combinations.
    """
    rows: list[dict[str, Any]] = []

    def _row(scope: str, scope_value: str, region: str, composition: str, deltas: list[float]) -> None:
        n, mae, bias, med = _stats(deltas)
        rows.append(
            {
                "scope": scope,
                "scope_value": scope_value,
                "region": region,
                "composition": composition,
                "n": n,
                "mae_eV": mae,
                "bias_eV": bias,
                "median_abs_dev_eV": med,
                "evalpoint": evalpoint,
            }
        )

    for composition in _COMPOSITIONS:
        comp_points = _filter_by_composition(points, composition)

        all_deltas = [p["delta"] for p in comp_points]
        if all_deltas:
            _row("overall", "overall", "all", composition, all_deltas)
        for reg in ("interp", "extrap"):
            sub = [p["delta"] for p in comp_points if p["region"] == reg]
            if sub:
                _row("overall", "overall", reg, composition, sub)

        by_cond: dict[str, list[float]] = defaultdict(list)
        for p in comp_points:
            by_cond[p["cond"]].append(p["delta"])
        for cond in sorted(by_cond):
            _row("cond", cond, "all", composition, by_cond[cond])

        by_facet: dict[str, list[float]] = defaultdict(list)
        for p in comp_points:
            if p["facet"]:
                by_facet[p["facet"]].append(p["delta"])
        for facet in sorted(by_facet):
            _row("facet", facet, "all", composition, by_facet[facet])

        by_fc: dict[tuple[str, str], list[float]] = defaultdict(list)
        for p in comp_points:
            if p["facet"]:
                by_fc[(p["facet"], p["cond"])].append(p["delta"])
        for facet, cond in sorted(by_fc):
            _row("facet_cond", f"{facet}_{cond}", "all", composition, by_fc[(facet, cond)])

        rows.append(
            {
                "scope": "excluded_uncond",
                "scope_value": "uncond",
                "region": "",
                "composition": composition,
                "n": n_excluded_uncond[composition],
                "mae_eV": "",
                "bias_eV": "",
                "median_abs_dev_eV": "",
                "evalpoint": evalpoint,
            }
        )
    return rows


def write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    fieldnames = [
        "scope", "scope_value", "region", "composition", "n", "mae_eV", "bias_eV",
        "median_abs_dev_eV", "evalpoint",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run(config: dict[str, Any]) -> None:
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    STATS_DIR.mkdir(parents=True, exist_ok=True)
    lo, hi = compute_epa_range()

    raw_points, n_excl_raw = build_points_raw(gen_id, lo, hi)
    if not raw_points:
        sys.exit("ERROR: 0 raw condfollow points (all rows excluded as uncond?).")
    raw_rows = build_rows(raw_points, "raw", n_excl_raw)
    write_csv(raw_rows, STATS_DIR / f"condfollow_raw_{gen_id}.csv")
    print(f"[10c] raw: n_points={len(raw_points)} n_excluded_uncond={n_excl_raw}")

    post_points, n_excl_post = build_points_postrelax(gen_id, lo, hi)
    if not post_points:
        sys.exit("ERROR: 0 postrelax condfollow points (all rows excluded as uncond?).")
    post_rows = build_rows(post_points, "postrelax", n_excl_post)
    write_csv(post_rows, STATS_DIR / f"condfollow_postrelax_{gen_id}.csv")
    print(f"[10c] postrelax: n_points={len(post_points)} n_excluded_uncond={n_excl_post}")
