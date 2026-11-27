#!/usr/bin/env python3
"""Stage 2 dedup: StructureMatcher (SM) unit-cost benchmark and measurement of the main GO/NO-GO indicator for the full run.

Background: from the bucket-size distribution after the new fingerprint
(per-atom distance profile, dedup.py fp_one) was introduced, the number of SM calls of
the full run (exact SM on all facets) ranges between
  best-case (1 bucket = 1 SM cluster) = 40,799 calls (21-85 min with 32 workers, within 4 h)
  worst-case (all pairs within a bucket) = 702,170 calls (6.1-24.4 h with 32 workers, exceeding 4 h)
so whether it fits in 4 h depends on the actual number of clusters within a bucket.
The existing measurement (probe_peratom_fingerprint.py in 02_dedup/scripts)
covers only one case, "a 274-member bucket -> 6 sub-buckets",
and there is no guarantee yet that a sub-bucket is a single cluster.
This script provides two kinds of measurement to fill this gap: a measurement (mode B), and a measurement (mode A)
that calibrates the health of the execution node by comparison with past measured values.
Mode A (--mode node-calib): node health calibration.
  For the old rough (dist_hash alone, before the replacement) group 207 of facet 111 (274 members,
  taken from 02_dedup/output/111_groups.csv; it is split under the new fingerprint, but it is
  measured as the old bucket to compare directly with past measured values), run greedy leader
  clustering (same logic as dedup.py _sm_cluster_one_bucket; dedup.py is
  unchanged, so it is duplicated here with SM.fit call counting and progress logging added),
  cut off at the first 20 members, and output the elapsed seconds, the number of SM calls and the number of clusters at that point.
  Reference values (pre-registered; do not change): 76.0 s / 67 calls measured on the login host,
  220.0 s / 67 calls when the node was contaminated. If the number of calls deviates from 67,
  suspect an implementation difference.

Mode B (--mode bucket-full): main GO/NO-GO indicator of the full run.
  With the new fingerprint (dedup.py fp_one is imported and used; no copy-paste reimplementation),
  build the largest bucket of facet 100 (72 members) and that of facet 111 (54 members) one at a time,
  run greedy leader clustering to completion on each, and measure the bucket size m, the
  number of SM calls, the number of clusters k, the elapsed seconds and the mean seconds per call.
  Once the ratio (calls/m) is fixed, the estimate of the total number of SM calls of the full run is determined.

Common specification:
  - Single-process execution (no Pool; the aim is unit-cost measurement, so it is not parallelized).
  - The SM settings are read from sm_presets.dedup_prerelax of config/pipeline.yaml
    (no hard-coding, no silent fallback; a missing key raises KeyError immediately).
  - The result is written both as JSON (02_dedup/output/bench_sm_peratom.json) and to stdout
    (human-readable). The JSON includes the SM preset values, the host name, the pymatgen
    version and the execution time.
  - Progress is flushed to stdout step by step so that it can be read from the SLURM log.

Execution environment: a compute node (submitted with sbatch).
  conda activate: source ${PROJECT_ROOT}/miniconda3/etc/profile.d/conda.sh
                  && conda activate mace-mh
  At the time this script was written, SM was not actually run
  (only syntax, import and --help checks on the login host. The meaning of an SM measurement
  depends on the node, so nodes are kept separate to prevent contamination again).

Usage:
  python 02_dedup/scripts/bench_sm_peratom.py --config config/pipeline.yaml --mode node-calib
  python 02_dedup/scripts/bench_sm_peratom.py --config config/pipeline.yaml --mode bucket-full
"""
import sys
import csv
import json
import time
import socket
import argparse
import importlib.metadata
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

from ase.io import read as ase_read

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dedup import PROJECT_ROOT, load_config, list_cifs, load_ledger, join_ledger, fp_one

OUT_JSON = PROJECT_ROOT / "02_dedup" / "output" / "bench_sm_peratom.json"


def build_sm(config):
    """Build a StructureMatcher from sm_presets.dedup_prerelax of config/pipeline.yaml
    (same settings and logic as probe_peratom_fingerprint.py check_oversplit and dedup.py
    run_calibration). A missing key raises KeyError
    immediately (no silent fallback)."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm_cfg = config["sm_presets"]["dedup_prerelax"]
    SM = StructureMatcher(
        ltol=sm_cfg["ltol"], stol=sm_cfg["stol"], angle_tol=sm_cfg["angle_tol"],
        primitive_cell=False, scale=sm_cfg["scale"], attempt_supercell=False,
    )
    return SM, sm_cfg


def greedy_leader_clustering(members, SM, limit=None, log_every=20, label=""):
    """Greedy leader clustering (same logic as dedup.py _sm_cluster_one_bucket).

    dedup.py is unchanged here, so it is duplicated and the counting of the SM.fit calls and
    the progress log (stdout flushed step by step) are added. If limit is specified,
    it is cut off at the first limit members (for mode A).

    Returns: dict(n_processed, n_sm_calls, n_clusters, elapsed_sec, sec_per_call)
    """
    from pymatgen.io.ase import AseAtomsAdaptor
    clusters = []  # list[pmg_structure] (only leader structures are kept; rows are not needed)
    n_calls = 0
    t0 = time.time()
    total = len(members) if limit is None else min(limit, len(members))
    n_processed = 0
    for idx, p in enumerate(members):
        if limit is not None and idx >= limit:
            break
        s = AseAtomsAdaptor.get_structure(ase_read(p))
        placed = False
        for rs in clusters:
            n_calls += 1
            if SM.fit(rs, s):
                placed = True
                break
        if not placed:
            clusters.append(s)
        n_processed = idx + 1
        if n_processed % log_every == 0 or n_processed == total:
            elapsed = time.time() - t0
            print(f"  [{label}] processed {n_processed}/{total}  "
                  f"n_clusters_so_far={len(clusters)}  n_sm_calls_so_far={n_calls}  "
                  f"elapsed={elapsed:.1f}s", flush=True)
    elapsed = time.time() - t0
    return {
        "n_processed": n_processed,
        "n_sm_calls": n_calls,
        "n_clusters": len(clusters),
        "elapsed_sec": elapsed,
        "sec_per_call": (elapsed / n_calls) if n_calls else None,
    }


def load_old_rough_bucket_members(facet, group_id):
    """Get the members (member column) of group_id from {facet}_groups.csv of the old rough
    (dist_hash alone, before the replacement). The order of the CSV is kept as it is (= the bucket-building order at the time)
    because greedy leader clustering depends on the order."""
    path = PROJECT_ROOT / "02_dedup" / "output" / f"{facet}_groups.csv"
    if not path.exists():
        sys.exit(f"ERROR: old rough groups csv not found: {path}")
    members = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["group_id"]) == group_id:
                members.append(row["member"])
    if not members:
        sys.exit(f"ERROR: group_id={group_id} not found in {path}")
    return members


def find_max_bucket_new_fingerprint(facet, ledger, log_every=2000):
    """Rebuild the buckets of the facet with the new fingerprint (dedup.py fp_one) in a single process
    (no Pool), and return the members of the largest bucket."""
    cifs = list_cifs(facet)
    joined = join_ledger(cifs, ledger, facet)
    buckets = defaultdict(list)
    errs = 0
    for idx, args in enumerate(joined):
        p, key, n = fp_one(args)
        if isinstance(key, str) and key.startswith("ERR:"):
            errs += 1
            continue
        buckets[key].append(p)
        if (idx + 1) % log_every == 0 or (idx + 1) == len(joined):
            print(f"  [{facet}] fp_one (single process) progress: {idx + 1}/{len(joined)}",
                  flush=True)
    if errs:
        print(f"  [{facet}] fp_one err={errs}", flush=True)
    max_key = max(buckets, key=lambda k: len(buckets[k]))
    return buckets[max_key]


def env_meta():
    try:
        pmg_version = importlib.metadata.version("pymatgen")
    except importlib.metadata.PackageNotFoundError:
        pmg_version = None
    return {
        "hostname": socket.gethostname(),
        "pymatgen_version": pmg_version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def run_node_calib(config):
    SM, sm_cfg = build_sm(config)
    members = load_old_rough_bucket_members("111", 207)
    print(f"[node-calib] 111 facet group 207: {len(members)} members "
          f"(old rough, 02_dedup/output/111_groups.csv)", flush=True)
    result = greedy_leader_clustering(
        members, SM, limit=20, log_every=20, label="node-calib/111-g207"
    )
    result["target"] = {
        "facet": "111", "source": "old_rough_groups_csv", "group_id": 207,
        "bucket_total_size": len(members), "limit": 20,
    }
    result["reference"] = {
        "note": ("pre-registered reference values. "
                 "If the number of calls deviates from 67, "
                 "suspect an implementation difference."),
        "author_workstation_sec": 76.0, "author_workstation_calls": 67,
        "nfsix0_in_contaminated_sec": 220.0, "nfsix0_in_contaminated_calls": 67,
    }
    return {"mode": "node-calib", "sm_preset": sm_cfg, "result": result}


def run_bucket_full(config, ledger):
    SM, sm_cfg = build_sm(config)
    out = {"mode": "bucket-full", "sm_preset": sm_cfg, "buckets": []}
    for facet in ("100", "111"):
        print(f"[bucket-full] {facet} facet: building the largest bucket with the new fingerprint (single process)...",
              flush=True)
        members = find_max_bucket_new_fingerprint(facet, ledger)
        print(f"[bucket-full] {facet} facet: selected the largest bucket size={len(members)}, "
              f"starting to run greedy leader clustering to completion", flush=True)
        result = greedy_leader_clustering(
            members, SM, limit=None, log_every=10, label=f"bucket-full/{facet}"
        )
        result["target"] = {
            "facet": facet, "source": "new_fingerprint", "bucket_size": len(members),
        }
        out["buckets"].append(result)
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Stage 2 dedup SM unit-cost benchmark (node-calib / bucket-full)",
    )
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument("--mode", required=True, choices=["node-calib", "bucket-full"],
                     help="node-calib: calibrate the node with the first 20 members of the old 274-member bucket / "
                          "bucket-full: run the largest bucket of the new fingerprint (100=72 members, 111=54 members) to completion")
    args = ap.parse_args()

    config = load_config(args.config)

    if args.mode == "node-calib":
        payload = run_node_calib(config)
    else:
        dedup_cfg = config.get("dedup", {})
        ledger_path = dedup_cfg.get(
            "join_ledger_path", "01_enumerate/output/enumerate_ledger.csv"
        )
        ledger = load_ledger(ledger_path)
        payload = run_bucket_full(config, ledger)

    payload["env"] = env_meta()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n[{args.mode}] JSON saved: {OUT_JSON}")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
