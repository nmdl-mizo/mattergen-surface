#!/usr/bin/env python3
"""Calibration benchmark of StructureMatcher.fit for Stage 4 Step 1 (post-relax dedup).

Purpose: before the full run of step1_postrelax_dedup (lines 195-252) of 04_dataset/scripts/build_dataset.py,
measure (a) the unit cost of one SM.fit call and (b) the actual number of calls in the real clustering,
and fix the estimate of the elapsed time. This script is a newly added benchmark-only tool
that does not modify any existing file such as build_dataset.py,
run.py, runner.py or pipeline.yaml.

Importing dependencies: vac_normalize / build_provenance_index / PAD are reused from build_dataset.py
via importlib. Heavy dependencies such as mace are not imported at the top of the build_dataset.py module
(deferred import inside functions), so it was confirmed beforehand that it can be loaded via importlib
without problems. Only if importlib fails, a fallback implementation that copies the 3 functions + constants
verbatim is used (with "copied verbatim from build_dataset.py:<line>" written in the comment).

Mode A: in the 9 strata facet x N in {100,110,111}x{62,63,64}, pick 3 pairs each of two kinds within a stratum,
  likely_match (|dE|<1e-3 eV) / certain_nonmatch (|dE|>0.05 eV)
  (drawn independently per stratum with random.Random(42)), and measure the elapsed time of each SM.fit call.
Mode B: in the 3 strata (100,62) -> (111,62) -> (110,65), reproduce the greedy leader clustering loop of build_dataset.py:224-233
  verbatim and measure the actual number of SM.fit calls.

Output goes only under tmp/bench_step1/. Nothing is written to 04_dataset/output/, 03_relax/, config/ or
gates/.

Usage:
  python3 -u 04_dataset/scripts/bench_step1_sm.py --config config/pipeline.yaml --time-budget 900
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import random
import socket
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ase
import numpy as np
import yaml
from ase.io import read as ase_read

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUILD_DATASET_PATH = Path(__file__).resolve().parent / "build_dataset.py"

MODE_A_FACETS = ["100", "110", "111"]
MODE_A_NATOMS = [62, 63, 64]
MODE_A_SEED = 42
MODE_A_LIKELY_DE_MAX = 1e-3
MODE_A_NONMATCH_DE_MIN = 0.05
MODE_A_N_PER_TYPE = 3

MODE_B_LAYERS = [("100", 62), ("111", 62), ("110", 65)]

CONVERSION_TIMING_SEED = 42
CONVERSION_TIMING_K = 3


# --------------------------------------------------------------------------
# Import functions from build_dataset.py (importlib first, verbatim copy on failure)
# --------------------------------------------------------------------------


def _load_build_dataset_module():
    spec = importlib.util.spec_from_file_location("build_dataset_bench", BUILD_DATASET_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create module spec for {BUILD_DATASET_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


try:
    _bd = _load_build_dataset_module()
    vac_normalize = _bd.vac_normalize
    build_provenance_index = _bd.build_provenance_index
    PAD = _bd.PAD
    IMPORT_MODE = "importlib(build_dataset.py)"
except Exception as _exc:  # pragma: no cover - fallback path, not expected to trigger
    IMPORT_MODE = f"verbatim-copy (importlib failed: {type(_exc).__name__}: {_exc})"

    import csv

    PAD = 12.0  # copied verbatim from build_dataset.py:59

    def vac_normalize(atoms):
        """copied verbatim from build_dataset.py:182-192"""
        a = atoms.copy()
        z = a.positions[:, 2]
        thick = z.max() - z.min()
        cnew = thick + PAD
        cell = a.cell.array.copy()
        cell[2] = [0.0, 0.0, cnew]
        a.set_cell(cell, scale_atoms=False)
        a.positions[:, 2] -= z.min() - PAD / 2.0
        return a

    def _load_relax_summary():
        """copied verbatim from build_dataset.py:105-117"""
        summary_path = PROJECT_ROOT / "03_relax" / "output" / "relax_summary.csv"
        if not summary_path.exists():
            sys.exit(f"ERROR: {summary_path} not found. Run Stage 3 first.")
        rows: dict[str, dict[str, str]] = {}
        with open(summary_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("converged") == "True" and row.get("relaxed_cif"):
                    rows[row["relaxed_cif"]] = row
        return rows

    def _load_enumerate_ledger():
        """copied verbatim from build_dataset.py:120-129"""
        ledger_path = PROJECT_ROOT / "01_enumerate" / "output" / "enumerate_ledger.csv"
        if not ledger_path.exists():
            sys.exit(f"ERROR: {ledger_path} not found. Run Stage 1 first.")
        rows: dict[str, dict[str, str]] = {}
        with open(ledger_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows[Path(row["filename"]).stem] = row
        return rows

    def _infer_source(src_path):
        """copied verbatim from build_dataset.py:132-141"""
        for part in Path(src_path).parts:
            if part.endswith("_sym"):
                return "sym"
            if part.endswith("_asym"):
                return "asym"
        return "unknown"

    def build_provenance_index():
        """copied verbatim from build_dataset.py:144-174"""
        relax_rows = _load_relax_summary()
        ledger = _load_enumerate_ledger()
        entries: list[dict[str, Any]] = []
        n_ledger_miss = 0
        for relaxed_cif, row in relax_rows.items():
            src = row["src"]
            stem = Path(src).stem
            source = _infer_source(src)
            ledger_row = ledger.get(stem)
            if ledger_row is None:
                n_ledger_miss += 1
                continue
            entries.append(
                {
                    "material_id": stem,
                    "facet": ledger_row["facet"],
                    "source": source,
                    "n_vac": ledger_row["n_vac"],
                    "n_ad": ledger_row["n_ad"],
                    "relaxed_cif": relaxed_cif,
                    "energy_eV": float(row["energy_eV"]),
                }
            )
        if n_ledger_miss:
            print(f"  WARNING: {n_ledger_miss} relaxed structures had no enumerate_ledger match (skipped)")
        return entries


# --------------------------------------------------------------------------
# config / SM construction (same arguments as build_dataset.py:204-207)
# --------------------------------------------------------------------------


def load_config(config_path: str) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        sys.exit(f"ERROR: config not found: {path}")
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        sys.exit(f"ERROR: {path} did not parse to a mapping.")
    return config


def build_sm(sm_cfg: dict[str, Any]):
    from pymatgen.analysis.structure_matcher import StructureMatcher

    return StructureMatcher(
        ltol=sm_cfg["ltol"], stol=sm_cfg["stol"], angle_tol=sm_cfg["angle_tol"],
        primitive_cell=False, scale=sm_cfg["scale"], attempt_supercell=False,
    )


def entry_to_structure(entry: dict[str, Any]):
    from pymatgen.io.ase import AseAtomsAdaptor

    at = vac_normalize(ase_read(entry["relaxed_cif"]))
    return AseAtomsAdaptor.get_structure(at)


# --------------------------------------------------------------------------
# stratification (same logic as build_dataset.py:209-214)
# --------------------------------------------------------------------------


def stratify(entries: list[dict[str, Any]]) -> dict[tuple[str, int], list[dict[str, Any]]]:
    strata: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        natom = len(ase_read(e["relaxed_cif"]))
        e["_natom"] = natom
        strata[(e["facet"], natom)].append(e)
    # sort the order within a stratum by material_id so that the subsequent pair enumeration and sampling
    # do not depend on the CSV read order (= dictionary order, which can be non-deterministic) and are reproducible (implementer's decision).
    for key in strata:
        strata[key] = sorted(strata[key], key=lambda e: e["material_id"])
    return strata


# --------------------------------------------------------------------------
# time budget
# --------------------------------------------------------------------------


def budget_exceeded(start_time: float, time_budget: float) -> bool:
    return (time.perf_counter() - start_time) > time_budget


# --------------------------------------------------------------------------
# Mode A: unit-cost measurement by stratified sampling
# --------------------------------------------------------------------------


def mode_a(
    strata: dict[tuple[str, int], list[dict[str, Any]]],
    sm,
    start_time: float,
    time_budget: float,
) -> dict[str, Any]:
    struct_cache: dict[str, Any] = {}

    def get_struct(entry: dict[str, Any]):
        mid = entry["material_id"]
        if mid not in struct_cache:
            struct_cache[mid] = entry_to_structure(entry)
        return struct_cache[mid]

    records: list[dict[str, Any]] = []
    layer_summary: list[dict[str, Any]] = []
    partial = False

    for facet in MODE_A_FACETS:
        if partial:
            break
        for natom in MODE_A_NATOMS:
            layer_key = (facet, natom)
            members = strata.get(layer_key, [])
            n_members = len(members)
            rng = random.Random(MODE_A_SEED)

            likely_candidates: list[tuple[int, int, float]] = []
            nonmatch_candidates: list[tuple[int, int, float]] = []
            for i, j in itertools.combinations(range(n_members), 2):
                dE = abs(members[i]["energy_eV"] - members[j]["energy_eV"])
                if dE < MODE_A_LIKELY_DE_MAX:
                    likely_candidates.append((i, j, dE))
                elif dE > MODE_A_NONMATCH_DE_MIN:
                    nonmatch_candidates.append((i, j, dE))

            selected = {
                "likely_match": rng.sample(
                    likely_candidates, k=min(MODE_A_N_PER_TYPE, len(likely_candidates))
                ),
                "certain_nonmatch": rng.sample(
                    nonmatch_candidates, k=min(MODE_A_N_PER_TYPE, len(nonmatch_candidates))
                ),
            }

            layer_summary.append(
                {
                    "facet": facet,
                    "natom": natom,
                    "n_members": n_members,
                    "n_likely_candidates": len(likely_candidates),
                    "n_nonmatch_candidates": len(nonmatch_candidates),
                    "n_likely_selected": len(selected["likely_match"]),
                    "n_nonmatch_selected": len(selected["certain_nonmatch"]),
                }
            )

            for pair_type, pairs in selected.items():
                if partial:
                    break
                for (i, j, dE) in pairs:
                    if budget_exceeded(start_time, time_budget):
                        partial = True
                        break
                    a_struct = get_struct(members[i])
                    b_struct = get_struct(members[j])
                    t0 = time.perf_counter()
                    fit_result = sm.fit(a_struct, b_struct)
                    elapsed = time.perf_counter() - t0
                    records.append(
                        {
                            "facet": facet,
                            "natom": natom,
                            "pair_type": pair_type,
                            "material_id_a": members[i]["material_id"],
                            "material_id_b": members[j]["material_id"],
                            "dE_eV": dE,
                            "elapsed_s": elapsed,
                            "fit_result": bool(fit_result),
                        }
                    )

    return {
        "records": records,
        "layer_summary": layer_summary,
        "partial": partial,
        "n_calls": len(records),
    }


def measure_conversion_timing(
    entries: list[dict[str, Any]], seed: int = CONVERSION_TIMING_SEED, k: int = CONVERSION_TIMING_K
) -> list[dict[str, Any]]:
    """Measure the time per structure of reading (ase_read) + vac_normalize + AseAtomsAdaptor conversion.
    It is not included in the SM.fit unit-cost measurement (pre-converted structures are used), so k structures are measured separately.
    The k target entries are drawn from the whole set with random.Random(seed) (independent of strata; implementer's decision).
    """
    sorted_entries = sorted(entries, key=lambda e: e["material_id"])
    rng = random.Random(seed)
    picks = rng.sample(sorted_entries, k=min(k, len(sorted_entries)))
    records = []
    for e in picks:
        t0 = time.perf_counter()
        _ = entry_to_structure(e)
        elapsed = time.perf_counter() - t0
        records.append({"material_id": e["material_id"], "elapsed_s": elapsed})
    return records


# --------------------------------------------------------------------------
# Mode B: measurement of the actual number of calls in the real clustering (greedy leader)
# Verbatim reproduction of the loop of build_dataset.py:224-233 (behaviour unchanged).
# --------------------------------------------------------------------------


def mode_b(
    strata: dict[tuple[str, int], list[dict[str, Any]]],
    sm,
    start_time: float,
    time_budget: float,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    budget_hit_globally = False

    for facet, natom in MODE_B_LAYERS:
        members = strata.get((facet, natom), [])
        n = len(members)

        if budget_hit_globally:
            results.append(
                {
                    "facet": facet,
                    "natom": natom,
                    "n": n,
                    "k": None,
                    "n_calls": 0,
                    "elapsed_s": 0.0,
                    "calls_per_structure": None,
                    "partial": True,
                    "skipped_time_budget": True,
                }
            )
            continue

        structs = [entry_to_structure(m) for m in members]

        # --- verbatim reproduction: build_dataset.py:224-233 ---
        clusters: list[dict[str, Any]] = []
        n_calls = 0
        partial = False
        t_layer_start = time.perf_counter()
        for i, s in enumerate(structs):
            placed = False
            for cl in clusters:
                if budget_exceeded(start_time, time_budget):
                    partial = True
                    break
                n_calls += 1
                if sm.fit(structs[cl["rep_i"]], s):
                    cl["members"].append(i)
                    placed = True
                    break
            if partial:
                break
            if not placed:
                clusters.append({"rep_i": i, "members": [i]})
        elapsed = time.perf_counter() - t_layer_start
        # --- end of the verbatim reproduction ---

        k = len(clusters)
        results.append(
            {
                "facet": facet,
                "natom": natom,
                "n": n,
                "k": k,
                "n_calls": n_calls,
                "elapsed_s": elapsed,
                "calls_per_structure": (n_calls / n) if n else None,
                "partial": partial,
                "skipped_time_budget": False,
            }
        )
        if partial:
            budget_hit_globally = True

    return results


# --------------------------------------------------------------------------
# summary display helpers
# --------------------------------------------------------------------------


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None}
    return {
        "n": len(values),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "min": min(values),
        "max": max(values),
    }


def print_mode_a_summary(mode_a_result: dict[str, Any]) -> None:
    records = mode_a_result["records"]
    print("\n=== Mode A: SM.fit unit cost (by pair_type) ===")
    for pair_type in ["likely_match", "certain_nonmatch"]:
        vals = [r["elapsed_s"] for r in records if r["pair_type"] == pair_type]
        s = _stats(vals)
        print(
            f"  {pair_type:16s} n={s['n']:2d} median={s['median']!s:>10} "
            f"mean={s['mean']!s:>10} min={s['min']!s:>10} max={s['max']!s:>10}"
        )
    print("\n  By facet (including pair_type):")
    for facet in MODE_A_FACETS:
        vals = [r["elapsed_s"] for r in records if r["facet"] == facet]
        s = _stats(vals)
        print(f"    facet={facet} n={s['n']:2d} median={s['median']!s:>10} mean={s['mean']!s:>10}")
    if mode_a_result["partial"]:
        print("  [PARTIAL] stopped in the middle of mode A because the time budget was exceeded")


def print_mode_b_summary(mode_b_results: list[dict[str, Any]]) -> None:
    print("\n=== Mode B: real clustering (greedy leader) ===")
    for r in mode_b_results:
        unit = (r["elapsed_s"] / r["n_calls"]) if r["n_calls"] else None
        nk2 = (r["n"] * r["k"] / 2.0) if (r["k"] is not None and r["n"]) else None
        ratio = (r["n_calls"] / nk2) if nk2 else None
        print(
            f"  facet={r['facet']} natom={r['natom']} n={r['n']} k={r['k']} "
            f"n_calls={r['n_calls']} elapsed_s={r['elapsed_s']:.3f} "
            f"unit_s={unit!s} n_calls/(n*k/2)={ratio!s} "
            f"partial={r['partial']} skipped={r['skipped_time_budget']}"
        )


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Bench: Stage4 Step1 post-relax dedup SM.fit calibration")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument("--time-budget", type=float, default=900.0, help="seconds, overall wall-clock budget")
    args = ap.parse_args()

    start_time = time.perf_counter()
    started_at_utc = datetime.now(timezone.utc).isoformat()

    config = load_config(args.config)
    sm_cfg = config["sm_presets"]["dedup_postrelax"]
    sm = build_sm(sm_cfg)

    print(f"IMPORT_MODE: {IMPORT_MODE}")
    print(f"SM config (sm_presets.dedup_postrelax): {sm_cfg}")
    print(f"time_budget: {args.time_budget} s")

    entries = build_provenance_index()
    if not entries:
        sys.exit("ERROR: no provenance entries built (check Stage 1/2/3 outputs)")
    print(f"Loaded {len(entries)} converged structures with provenance")

    strata = stratify(entries)
    layer_sizes = {f"{facet}_{natom}": len(members) for (facet, natom), members in sorted(strata.items())}
    print(f"layer sizes (facet_natom -> count): {layer_sizes}")

    conversion_timing = measure_conversion_timing(entries)

    mode_a_result = mode_a(strata, sm, start_time, args.time_budget)
    print_mode_a_summary(mode_a_result)

    mode_b_result = mode_b(strata, sm, start_time, args.time_budget)
    print_mode_b_summary(mode_b_result)

    finished_at_utc = datetime.now(timezone.utc).isoformat()
    total_wallclock_s = time.perf_counter() - start_time

    import pymatgen  # noqa: F401  (only to obtain the version)
    from importlib.metadata import version as pkg_version

    output = {
        "meta": {
            "hostname": socket.gethostname(),
            "pymatgen_version": pkg_version("pymatgen"),
            "ase_version": ase.__version__,
            "numpy_version": np.__version__,
            "sm_config": sm_cfg,
            "time_budget_s": args.time_budget,
            "config_path": str(Path(args.config).resolve()) if Path(args.config).is_absolute() else str(PROJECT_ROOT / args.config),
            "import_mode": IMPORT_MODE,
            "started_at_utc": started_at_utc,
            "finished_at_utc": finished_at_utc,
            "total_wallclock_s": total_wallclock_s,
            "n_provenance_entries": len(entries),
            "layer_sizes_facet_natom": layer_sizes,
        },
        "mode_a": mode_a_result,
        "mode_a_conversion_timing_s": conversion_timing,
        "mode_b": mode_b_result,
    }

    out_dir = PROJECT_ROOT / "tmp" / "bench_step1"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"bench_step1_sm_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\n-> {out_path}")
    print(f"total wallclock: {total_wallclock_s:.1f} s")


if __name__ == "__main__":
    main()
