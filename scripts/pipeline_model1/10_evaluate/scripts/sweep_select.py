#!/usr/bin/env python3
"""Stage 10d: threshold sweep and DFT candidate selection (sweep_select.py).

Reference: the Stage 10 section of the pipeline redesign document.
This module is its implementation; the rules are not redefined or reworded.

Input: reuses the point construction logic of condfollow.py (raw/postrelax
      id/cond/facet/achieved/target/delta. uncond is already excluded)
      + 10_evaluate/stats/novelty_unique_prerelax_<gen_id>.csv (novel/unique)
      + 04_dataset/output/sigma_train.json (sigma_train_eV)

Output: 10_evaluate/stats/ontarget_sweep_<gen_id>.csv
      columns: evalpoint, scope, scope_value, tol_eV, n, n_ontarget, rate, ci_low, ci_high
      (the sweep is unchanged; it is done with all structures. The filter applies only to the selection)
      10_evaluate/stats/dft_candidates_<gen_id>.csv
      columns: id, cond, facet, epa_target, epa_raw, delta_eV, novel, unique, n_atoms,
      cif_path, n_nonPt (n_nonPt is an added column. The DFT candidates are after the pure_pt filter, so
      it should be 0 in all rows, but it is kept as a column for the direct check)
      10_evaluate/stats/dft_selection_manifest_<gen_id>.json
      (the pure_pt key is added to filter_counts)

Revision: because 23 of 2,944 structures (31 atoms) in the full Stage 8 run
turned out to contain non-Pt atoms, DFT candidates = pure_pt AND novel AND unique
AND (|Delta|<=tol_select) (pure_pt was added as a required condition). This clause was pre-registered
at a time when Stage 10 had never been run (it is not a rule added after seeing the results).

Implementer's decisions:
- The n_nonPt column was added (at the end) to dft_candidates.csv. The measurement procedure of the
  gate states that "all rows of dft_candidates_<GEN>.csv have n_nonPt==0" is checked with awk,
  which presupposes that dft_candidates.csv itself has an n_nonPt column
  (the listing of the output columns does not have this column, so this is the
  minimal addition to implement the gate literally; for self-verification, the value should always be 0 because of the pure_pt filter).
- The scope of ontarget_sweep has the same 4 kinds as condfollow.py (overall/cond/facet/
  facet_cond). The design states "4 kinds of scope", and
  the "by cond x by facet" description was interpreted as being satisfied by this 4-kind composition.
- The cif_path of dft_candidates.csv is the CIF after Stage 9 reconstruction
  (09_reconstruct/output/<gen_id>/<cond>/<id>_recon7L.cif). The selection criteria
  (novel/unique/delta) are computed on raw (structures right after Stage 7, Stage 8 raw EPA), but
  the structures used by the Stage 11 DFT verification should be "physically valid 7-layer slabs", and
  the structures after Stage 9 reconstruction are those (the design does not state the origin of cif_path).
- The plateau-centre search when the knife-edge fires evaluates the candidate-count curve over the whole of sweep_grid_eV
  (60 points), not only near tol_select, and adopts the centre of the longest contiguous interval
  over which the candidate count is constant (compared by tol width)
  (the design does not specify the details of the "plateau centre" algorithm, so this is the
  implementer's decision. Whether it moved and the measured values are always recorded in the manifest).
- The robustness decision is not computed in this module.
  The measurement-procedure column of the design states that the 3 points are taken from
  ontarget_sweep_<GEN>.csv and spearmanr is computed, i.e. a direct computation on the gates.py side, so it is
  not included in dft_selection_manifest.json
  (only the keys listed in the design).
"""
from __future__ import annotations

import csv
import datetime
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import condfollow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATS_DIR = PROJECT_ROOT / "10_evaluate" / "stats"


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1 + z * z / n
    center = phat + z * z / (2 * n)
    margin = z * ((phat * (1 - phat) / n + z * z / (4 * n * n)) ** 0.5)
    return ((center - margin) / denom, (center + margin) / denom)


def load_sigma_train_eV() -> float:
    path = PROJECT_ROOT / "04_dataset" / "output" / "sigma_train.json"
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Run Stage 4 first.")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "sigma_train_eV" not in data:
        sys.exit(f"ERROR: {path} missing 'sigma_train_eV' key.")
    return float(data["sigma_train_eV"])


def sweep_grid(config: dict[str, Any]) -> list[float]:
    g = config["evaluate"]["ontarget"]["sweep_grid_eV"]
    lo, hi, step = g["min"], g["max"], g["step"]
    n_points = round((hi - lo) / step) + 1
    return [round(lo + i * step, 6) for i in range(n_points)]


def _scope_groups(points: list[dict[str, Any]]) -> dict[tuple[str, str], list[float]]:
    """points -> {(scope, scope_value): [delta, ...]} (overall/cond/facet/facet_cond)."""
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for p in points:
        groups[("overall", "overall")].append(p["delta"])
        groups[("cond", p["cond"])].append(p["delta"])
        if p["facet"]:
            groups[("facet", p["facet"])].append(p["delta"])
            groups[("facet_cond", f"{p['facet']}_{p['cond']}")].append(p["delta"])
    return groups


def build_sweep_rows(points: list[dict[str, Any]], evalpoint: str, tols: list[float]) -> list[dict[str, Any]]:
    groups = _scope_groups(points)
    rows: list[dict[str, Any]] = []
    for (scope, scope_value), deltas in sorted(groups.items()):
        n = len(deltas)
        for tol in tols:
            k = sum(1 for d in deltas if abs(d) <= tol)
            rate = k / n if n else None
            ci_low, ci_high = _wilson_ci(k, n)
            rows.append(
                {
                    "evalpoint": evalpoint,
                    "scope": scope,
                    "scope_value": scope_value,
                    "tol_eV": tol,
                    "n": n,
                    "n_ontarget": k,
                    "rate": rate,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
    return rows


def write_sweep_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    fieldnames = ["evalpoint", "scope", "scope_value", "tol_eV", "n", "n_ontarget", "rate", "ci_low", "ci_high"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_novelty_prerelax(gen_id: str) -> dict[tuple[str, str], dict[str, Any]]:
    path = STATS_DIR / f"novelty_unique_prerelax_{gen_id}.csv"
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Run --substage 10b first.")
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lookup[(r["id"], r["cond"])] = {
                "novel": r["novel"].strip().lower() == "true",
                "unique": r["unique"].strip().lower() == "true",
                "n_atoms": int(r["n_atoms"]),
            }
    return lookup


def build_dft_candidates(
    gen_id: str, tol_select: float
) -> tuple[list[dict[str, Any]], dict[str, int], list[tuple[str, str, float]]]:
    """Build the DFT candidates (pure_pt AND novel AND unique AND |Delta|<=tol_select, evaluation point raw).

    Revision: because 23 of 2,944 structures
    (31 atoms) in the full Stage 8 run turned out to contain non-Pt atoms, `pure_pt` (n_nonPt==0) was added
    as a required condition. This clause was pre-registered at a time when Stage 10 had never been run.

    Returns:
        (candidates, filter_counts, pure_pt_novel_unique_deltas)
        pure_pt_novel_unique_deltas: (id, cond, delta) of all pure_pt & novel & unique rows
        (used for the knife-edge/plateau recomputation at tols other than tol_select).
    """
    epa_raw_csv = PROJECT_ROOT / "08_epa_raw" / "output" / gen_id / "epa_raw.csv"
    if not epa_raw_csv.exists():
        sys.exit(f"ERROR: {epa_raw_csv} not found. Run Stage 8 first.")

    target_lookup = condfollow.load_target_lookup(gen_id)
    facet_lookup = condfollow.load_facet_lookup_from_recon(gen_id)
    novelty_lookup = load_novelty_prerelax(gen_id)
    recon_dir = PROJECT_ROOT / "09_reconstruct" / "output" / gen_id

    total = has_target = n_pure_pt = n_novel = n_novel_unique = n_within_tol = 0
    candidates: list[dict[str, Any]] = []
    pure_pt_novel_unique_deltas: list[tuple[str, str, float]] = []

    with open(epa_raw_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            total += 1
            key = (r["id"], r["cond"])
            if key not in target_lookup:
                sys.exit(f"ERROR: id={r['id']!r} cond={r['cond']!r} missing target lookup (epa_raw.csv).")
            target = target_lookup[key]
            if target is None:
                continue
            has_target += 1
            n_nonpt = int(r["n_nonPt"])
            if n_nonpt != 0:
                continue
            n_pure_pt += 1
            if key not in novelty_lookup:
                sys.exit(
                    f"ERROR: id={r['id']!r} cond={r['cond']!r} missing novelty_unique_prerelax entry."
                )
            nv = novelty_lookup[key]
            if not nv["novel"]:
                continue
            n_novel += 1
            if not nv["unique"]:
                continue
            n_novel_unique += 1

            achieved = float(r["EPA"])
            delta = achieved - target
            pure_pt_novel_unique_deltas.append((r["id"], r["cond"], delta))

            if abs(delta) > tol_select:
                continue
            n_within_tol += 1
            if key not in facet_lookup:
                sys.exit(f"ERROR: id={r['id']!r} cond={r['cond']!r} missing facet lookup.")
            facet = facet_lookup[key]
            recon_cif = recon_dir / r["cond"] / f"{r['id']}_recon7L.cif"
            candidates.append(
                {
                    "id": r["id"],
                    "cond": r["cond"],
                    "facet": facet,
                    "epa_target": target,
                    "epa_raw": achieved,
                    "delta_eV": delta,
                    "novel": True,
                    "unique": True,
                    "n_atoms": nv["n_atoms"],
                    "cif_path": str(recon_cif),
                    "n_nonPt": n_nonpt,  # ==0 always (pure_pt filter); for the direct check of the gate
                }
            )

    filter_counts = {
        "total": total,
        "has_target": has_target,
        "pure_pt": n_pure_pt,
        "novel": n_novel,
        "novel_and_unique": n_novel_unique,
        "within_tol_select": n_within_tol,
    }
    return candidates, filter_counts, pure_pt_novel_unique_deltas


def write_candidates_csv(candidates: list[dict[str, Any]], out_path: Path) -> None:
    fieldnames = [
        "id", "cond", "facet", "epa_target", "epa_raw", "delta_eV", "novel", "unique",
        "n_atoms", "cif_path", "n_nonPt",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in candidates:
            w.writerow(r)


def knife_edge_and_plateau(
    config: dict[str, Any],
    tol_select: float,
    baseline_n: int,
    pure_pt_novel_unique_deltas: list[tuple[str, str, float]],
    tols_full_grid: list[float],
) -> dict[str, Any]:
    o_cfg = config["evaluate"]["ontarget"]
    tol_delta = o_cfg["knife_edge_tol_delta"]
    count_delta = o_cfg["knife_edge_count_delta"]

    deltas = [d for _id, _cond, d in pure_pt_novel_unique_deltas]

    def _count_at(tol: float) -> int:
        return sum(1 for d in deltas if abs(d) <= tol)

    tol_lo = tol_select * (1 - tol_delta)
    tol_hi = tol_select * (1 + tol_delta)
    n_lo = _count_at(tol_lo)
    n_hi = _count_at(tol_hi)

    if baseline_n == 0:
        rel_change = None
        triggered = False
    else:
        rel_change = max(abs(n_lo - baseline_n), abs(n_hi - baseline_n)) / baseline_n
        triggered = rel_change > count_delta

    plateau_center_eV = None
    if triggered:
        # Evaluate the candidate-count curve n_candidates(tol) over the whole of sweep_grid_eV
        # and adopt the centre of the longest contiguous interval over which the value is constant (compared by tol width).
        counts = [(tol, _count_at(tol)) for tol in tols_full_grid]
        best_start = best_end = 0
        i = 0
        while i < len(counts):
            j = i
            while j + 1 < len(counts) and counts[j + 1][1] == counts[i][1]:
                j += 1
            if (counts[j][0] - counts[i][0]) > (counts[best_end][0] - counts[best_start][0]):
                best_start, best_end = i, j
            i = j + 1
        plateau_center_eV = (counts[best_start][0] + counts[best_end][0]) / 2.0

    return {
        "triggered": triggered,
        "measurements": {
            "tol_select_eV": tol_select,
            "n_at_tol_select": baseline_n,
            "tol_lo_eV": tol_lo,
            "n_at_tol_lo": n_lo,
            "tol_hi_eV": tol_hi,
            "n_at_tol_hi": n_hi,
            "rel_change": rel_change,
            "count_delta_threshold": count_delta,
            "tol_delta_fraction": tol_delta,
        },
        "plateau_center_eV": plateau_center_eV,
    }


def run(config: dict[str, Any]) -> None:
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    STATS_DIR.mkdir(parents=True, exist_ok=True)
    sigma_train_eV = load_sigma_train_eV()
    lo_epa, hi_epa = condfollow.compute_epa_range()

    tols = sweep_grid(config)

    raw_points, _n_excl_raw = condfollow.build_points_raw(gen_id, lo_epa, hi_epa)
    post_points, _n_excl_post = condfollow.build_points_postrelax(gen_id, lo_epa, hi_epa)

    sweep_rows = build_sweep_rows(raw_points, "raw", tols) + build_sweep_rows(post_points, "postrelax", tols)
    write_sweep_csv(sweep_rows, STATS_DIR / f"ontarget_sweep_{gen_id}.csv")
    print(f"[10d] sweep rows: {len(sweep_rows)} (tol points={len(tols)})")

    # The robustness decision is computed directly by gates.py from ontarget_sweep_<gen_id>.csv
    # (as in the measurement procedure of the design). It is not computed on the
    # sweep_select.py side (the schema of dft_selection_manifest follows the
    # listing in the design strictly, and no extra keys are added).

    o_cfg = config["evaluate"]["ontarget"]
    tol_select_sigma = o_cfg["tol_select_sigma"]
    tol_select = tol_select_sigma * sigma_train_eV

    candidates, filter_counts, pure_pt_novel_unique_deltas = build_dft_candidates(gen_id, tol_select)
    write_candidates_csv(candidates, STATS_DIR / f"dft_candidates_{gen_id}.csv")
    print(f"[10d] dft candidates: {len(candidates)} filter_counts={filter_counts}")

    knife = knife_edge_and_plateau(config, tol_select, len(candidates), pure_pt_novel_unique_deltas, tols)

    manifest = {
        "sigma_train_eV": sigma_train_eV,
        "tol_select_sigma": tol_select_sigma,
        "tol_select_eV_registered": tol_select,
        "tol_select_eV_effective": knife["plateau_center_eV"] if knife["triggered"] else tol_select,
        "knife_edge_triggered": knife["triggered"],
        "knife_edge_measurements": knife["measurements"],
        "plateau_center_eV": knife["plateau_center_eV"],
        "filter_counts": filter_counts,
        "n_candidates": len(candidates),
        "gen_id": gen_id,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    manifest_path = STATS_DIR / f"dft_selection_manifest_{gen_id}.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[10d] manifest -> {manifest_path}")
