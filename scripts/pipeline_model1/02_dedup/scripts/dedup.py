"""Remove symmetry-equivalent duplicates before relaxation (type (a) geometric duplicates only; multi-key fingerprint + exact StructureMatcher).

Rationale: the distance-set hash of the rough mode alone could not separate
homometric collisions within vac2_ad2 (13 false merges out of 50 samples).
Fix: bucket by the multi-key fingerprint (n_atoms, n_vac, n_ad, site_types, dist_hash),
then always run an exact pymatgen StructureMatcher decision inside each
bucket (rough-only operation is abolished).

The final strict dedup (type (b) = duplicates converging to the same minimum after relaxation) is done separately in the post-relax stage.

Ported from: ${PROJECT_ROOT}/MatterGen_Pt_v2/01_make_structures/scripts/dedup_pre_relax.py
Ported to: the fragment-cell model pipeline, stage 02_dedup
Changes made when porting:
- SM settings (used with --exact) are injected from yaml via config["sm_presets"]["dedup_prerelax"]
- Input directories changed to both 01_enumerate/output/{facet}_sym and {facet}_asym (sym+asym mixed)
- Input CIF order fixed deterministically (sorted(glob(...)) by name; inherited from the old implementation, merged per facet)
- Output directory changed to 02_dedup/output/
- The explicit num_atoms column record of the asym version (01b_make_structures_asym/scripts/dedup_pre_relax_asym.py)
  is also added to this merged sym/asym script

Changes made for the multi-key fix:
- Fingerprint made multi-key: (n_atoms, n_vac, n_ad, site_types, dist_hash)
  - n_vac/n_ad are joined from 01_enumerate/output/enumerate_ledger.csv
  - site_types are recovered from the adatom comments in the CIF by site_type_recovery.py
- --exact removed (always exact = SM check; rough-only operation is blocked)
- --fingerprint-only added (for debugging and measurement; prints bucket results only, without SM)
- --calibration added (SM check of known equivalent/non-equivalent pairs, sm_presets.calibration_pairs in yaml)
- SM checks are dispatched to a Pool per bucket (bucket-level parallelism)

Usage: python dedup.py --config <pipeline.yaml> <111|100|110|all> [--nproc N]
        [--fingerprint-only] [--calibration]
Output: 02_dedup/output/<facet>_groups.csv (facet,group_id,representative,member,num_atoms)
"""
import sys
import glob
import csv
import hashlib
import time
import argparse
from collections import defaultdict, Counter
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import yaml
from ase.io import read as ase_read

sys.path.insert(0, str(Path(__file__).resolve().parent))
from site_type_recovery import recover_site_types

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path):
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


def list_cifs(facet):
    """Collect CIFs from both 01_enumerate/output/{facet}_sym and {facet}_asym (sym+asym mixed).
    The sort order is fixed deterministically (removes order dependence of representative selection).
    """
    base_sym = PROJECT_ROOT / "01_enumerate" / "output" / f"{facet}_sym"
    base_asym = PROJECT_ROOT / "01_enumerate" / "output" / f"{facet}_asym"
    cifs = []
    for base in (base_sym, base_asym):
        cifs.extend(glob.glob(f"{base}/**/cif/*.cif", recursive=True))
    return sorted(cifs)


def load_ledger(ledger_path):
    """Turn 01_enumerate/output/enumerate_ledger.csv into a filename -> row dict.

    The filename column (basename) is unique over all 40799 rows (it includes the facet prefix).
    """
    path = Path(ledger_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        sys.exit(f"ERROR: ledger not found: {path}")
    ledger = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ledger[row["filename"]] = row
    return ledger


def join_ledger(cifs, ledger, facet):
    """Join the ledger on the CIF path basename. Zero tolerated failures (no silent drops).

    Returns:
        list[(path, ledger_row)]
    """
    joined = []
    missing = []
    for p in cifs:
        name = Path(p).name
        row = ledger.get(name)
        if row is None:
            missing.append(p)
            continue
        joined.append((p, row))
    if missing:
        sys.exit(
            f"ERROR: ledger join failed for {len(missing)} CIFs in facet={facet} "
            f"(e.g. {missing[:5]})"
        )
    if len(joined) != len(cifs):
        sys.exit(
            f"ERROR: join count mismatch for facet={facet}: "
            f"list_cifs={len(cifs)} joined={len(joined)}"
        )
    return joined


def fp_one(args):
    """Multi-key fingerprint: (n_atoms, n_vac, n_ad, site_types, dist_hash)."""
    path, row = args
    try:
        a = ase_read(path)
        d = a.get_all_distances(mic=True)
        n = d.shape[0]
        # per-atom distance profile: sort each atom's distances to the other atoms into one row,
        # then sort the rows lexicographically to canonicalize (independent of atom label order).
        # This replaces the old scheme that flattened all pair distances into one vector
        # (dist_hash lacked separating power).
        m = np.sort(np.round(d + np.eye(n) * 1e9, 2), axis=1)[:, :-1]
        m = m[np.lexsort(m.T[::-1])]
        dist_hash = hashlib.md5(np.ascontiguousarray(m).tobytes()).hexdigest()
        site_types = recover_site_types(path)
        n_atoms = len(a)
        key = (n_atoms, int(row["n_vac"]), int(row["n_ad"]), site_types, dist_hash)
        return path, key, n_atoms
    except Exception as e:
        return path, f"ERR:{e}", -1


def _sm_cluster_one_bucket(args):
    """Greedy leader clustering of one bucket (sequential, SM.fit).

    The unit of bucket-level parallelism. Single-structure buckets are handled by the caller without SM
    (see the design document). Only buckets with members>=2 are passed here.

    Args:
        args: (bucket_key, members, sm_cfg)

    Returns:
        (bucket_key, [(local_gid, rep, member), ...], n_clusters)
        local_gid is 0-origin; the caller adds the offset.
    """
    bucket_key, members, sm_cfg = args
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.analysis.structure_matcher import StructureMatcher

    SM = StructureMatcher(
        ltol=sm_cfg["ltol"], stol=sm_cfg["stol"], angle_tol=sm_cfg["angle_tol"],
        primitive_cell=False, scale=sm_cfg["scale"], attempt_supercell=False,
    )
    clusters = []  # (pmg_structure, local_gid, rep_path)
    rows = []
    local_gid = 0
    for p in members:
        s = AseAtomsAdaptor.get_structure(ase_read(p))
        placed = False
        for rs, rgid, rpath in clusters:
            if SM.fit(rs, s):
                rows.append((rgid, rpath, p))
                placed = True
                break
        if not placed:
            clusters.append((s, local_gid, p))
            rows.append((local_gid, p, p))
            local_gid += 1
    return bucket_key, rows, local_gid


def dedup_facet(facet, nproc, sm_cfg, out_dir, ledger, fingerprint_only=False, bucket_parallel=True):
    cifs = list_cifs(facet)
    joined = join_ledger(cifs, ledger, facet)

    t0 = time.time()
    with Pool(nproc) as pool:
        results = pool.map(fp_one, joined, chunksize=20)
    t_fp = time.time() - t0

    buckets = defaultdict(list)
    natoms_of = {}
    errs = 0
    for p, key, n in results:
        if isinstance(key, str) and key.startswith("ERR:"):
            errs += 1
            continue
        buckets[key].append(p)
        natoms_of[p] = n

    if fingerprint_only:
        hist = Counter(len(m) for m in buckets.values())
        print(f"[{facet}] fingerprint-only: original={len(cifs)} buckets={len(buckets)}  "
              f"bucket size distribution={dict(sorted(hist.items()))}  err={errs}  "
              f"elapsed={t_fp:.1f}s(nproc={nproc})")
        return len(cifs), len(buckets)

    rows = []   # (group_id, rep, member)
    reps = []
    gid = 0

    singleton_keys = [k for k, m in buckets.items() if len(m) == 1]
    multi_keys = [k for k, m in buckets.items() if len(m) > 1]

    # Single-structure buckets are returned immediately without SM (same as the current behaviour)
    for k in singleton_keys:
        p = buckets[k][0]
        reps.append(p)
        rows.append((gid, p, p))
        gid += 1

    # Multi-structure buckets are checked with SM per bucket (bucket-level parallelism)
    if multi_keys:
        tasks = [(k, buckets[k], sm_cfg) for k in multi_keys]
        if bucket_parallel and len(tasks) > 1:
            with Pool(nproc) as pool:
                bucket_results = pool.map(_sm_cluster_one_bucket, tasks, chunksize=1)
        else:
            bucket_results = [_sm_cluster_one_bucket(t) for t in tasks]
        for _bucket_key, local_rows, n_clusters in bucket_results:
            offset = gid
            for local_gid, rep_path, mem_path in local_rows:
                rows.append((local_gid + offset, rep_path, mem_path))
            reps.extend(sorted({r for _lg, r, _m in local_rows}))
            gid += n_clusters

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{facet}_groups.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["facet", "group_id", "representative", "member", "num_atoms"])
        for gid_, rep_, mem_ in rows:
            w.writerow([facet, gid_, rep_, mem_, natoms_of.get(rep_, -1)])
    t_total = time.time() - t0
    print(f"[{facet}] original={len(cifs)} -> unique representatives={len(reps)}  "
          f"reduction={100*(1-len(reps)/max(1,len(cifs))):.1f}%  err={errs}  "
          f"elapsed={t_total:.1f}s(fp={t_fp:.1f}s, nproc={nproc}, mode=exact multi-key)")
    return len(cifs), len(reps)


def run_calibration(config):
    """Check known equivalent/non-equivalent pairs with SM (--calibration).

    Returns:
        True if all pairs behaved as expected, False otherwise.
    """
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.analysis.structure_matcher import StructureMatcher

    sm_cfg = config["sm_presets"]["dedup_prerelax"]
    SM = StructureMatcher(
        ltol=sm_cfg["ltol"], stol=sm_cfg["stol"], angle_tol=sm_cfg["angle_tol"],
        primitive_cell=False, scale=sm_cfg["scale"], attempt_supercell=False,
    )
    pairs_cfg = config["sm_presets"]["calibration_pairs"]
    ok = True

    for path_a, path_b in pairs_cfg.get("equivalent", []):
        pa = PROJECT_ROOT / path_a
        pb = PROJECT_ROOT / path_b
        sa = AseAtomsAdaptor.get_structure(ase_read(pa))
        sb = AseAtomsAdaptor.get_structure(ase_read(pb))
        fit = SM.fit(sa, sb)
        status = "PASS" if fit else "FAIL(expected equivalent, got SM.fit=False)"
        if not fit:
            ok = False
        print(f"[calibration][equivalent] {path_a} vs {path_b}: {status}", file=sys.stderr)

    for path_a, path_b in pairs_cfg.get("non_equivalent", []):
        pa = PROJECT_ROOT / path_a
        pb = PROJECT_ROOT / path_b
        sa = AseAtomsAdaptor.get_structure(ase_read(pa))
        sb = AseAtomsAdaptor.get_structure(ase_read(pb))
        fit = SM.fit(sa, sb)
        status = "PASS" if not fit else "FAIL(expected non-equivalent, got SM.fit=True; consider stol=0.05)"
        if fit:
            ok = False
        print(f"[calibration][non_equivalent] {path_a} vs {path_b}: {status}", file=sys.stderr)

    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument("facet", choices=["111", "100", "110", "all"])
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--fingerprint-only", action="store_true",
                     help="print only fingerprint bucket results, without SM (for debugging and measurement)")
    ap.add_argument("--calibration", action="store_true",
                     help="check the calibration pairs in yaml with SM, then exit (no production run)")
    args = ap.parse_args()

    config = load_config(args.config)

    if args.calibration:
        ok = run_calibration(config)
        sys.exit(0 if ok else 1)

    sm_cfg = config["sm_presets"]["dedup_prerelax"]
    dedup_cfg = config.get("dedup", {})
    ledger_path = dedup_cfg.get("join_ledger_path", "01_enumerate/output/enumerate_ledger.csv")
    bucket_parallel = dedup_cfg.get("bucket_parallel", True)
    out_dir = PROJECT_ROOT / "02_dedup" / "output"

    ledger = load_ledger(ledger_path)

    targets = ["111", "100", "110"] if args.facet == "all" else [args.facet]
    ti = to = 0
    for fc in targets:
        a, b = dedup_facet(
            fc, args.nproc, sm_cfg, out_dir, ledger,
            fingerprint_only=args.fingerprint_only,
            bucket_parallel=bucket_parallel,
        )
        ti += a; to += b
    if len(targets) > 1:
        label = "buckets" if args.fingerprint_only else "unique representatives"
        print(f"\nTotal: {ti} -> {to} ({label})  reduction={100*(1-to/max(1,ti)):.1f}%")
