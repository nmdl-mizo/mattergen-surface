#!/usr/bin/env python3
"""Stage 2 dedup: verification script for the replacement of the fingerprint by the per-atom distance profile.

Based on the fingerprint design review,
after the dist_hash of dedup.py fp_one() was replaced (flat sorted vector of all pair distances -> per-atom
distance-profile matrix), this script verifies the following
(the replacement of the fingerprint by the per-atom distance-profile hash):


1. Rebuild the buckets of all facets with the new fingerprint (dedup.py fp_one, per-atom version)
   and print the list of the 10 largest buckets.
   (The histogram output of --fingerprint-only is only an aggregation of {size: count}, so a
   list of the actual bucket sizes in descending order is hard to read from it; it is made explicit here.)
2. Confirm that the calibration equivalent pair (02_dedup/calibration/equivalent_translated_{A,B}.cif)
   falls into the same bucket under the new fingerprint (dist_hash, n_atoms and site_types agree).
   The calibration-pair CIFs are not in enumerate_ledger.csv (newly generated), so
   instead of the whole fp_one() key, the three components dist_hash/site_types/n_atoms
   (independent of the ledger) are compared directly.
3. Among the large buckets (>100 structures) of the old scheme (dist_hash before the replacement: md5 of the sorted vector
   of all pair distances flattened into one), pick the largest one other than the 274-member bucket of facet 111
   (old rough group 207), check how it is split under the new fingerprint, and then
   check 5 representative pairs between different sub-buckets with SM.fit using the sm_presets.dedup_prerelax settings
   (over-splitting check: if even one pair gives True, a truly equivalent pair was wrongly
   separated, a sign of over-splitting).

Execution environment: ssh to the compute server, conda activate mace-mh
  (source ${PROJECT_ROOT}/miniconda3/etc/profile.d/conda.sh && conda activate mace-mh)
  same production env as dedup.py / run.py. Do not run it on the login host
  (heavy computation goes to the compute server).

Usage: python 02_dedup/scripts/probe_peratom_fingerprint.py --config config/pipeline.yaml
"""
import sys
import random
import hashlib
import argparse
from pathlib import Path
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from ase.io import read as ase_read

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dedup import PROJECT_ROOT, load_config, list_cifs, load_ledger, join_ledger, fp_one
from site_type_recovery import recover_site_types


def old_dist_hash_one(path):
    """Old scheme (equivalent to dedup.py fp_one before the replacement): md5 of the vector in which all pair distances
    are flattened into one and sorted. Reproduced here for the before/after comparison (dedup.py itself has
    only the per-atom version after the change)."""
    a = ase_read(path)
    d = a.get_all_distances(mic=True)
    iu = np.triu_indices(len(a), 1)
    v = np.sort(np.round(d[iu], 2))
    return path, hashlib.md5(v.tobytes()).hexdigest()


def new_dist_hash_one(path):
    """New scheme: same logic as the dist_hash computation of the current dedup.py fp_one()
    (md5 of the per-atom distance-profile matrix)."""
    a = ase_read(path)
    d = a.get_all_distances(mic=True)
    n = d.shape[0]
    m = np.sort(np.round(d + np.eye(n) * 1e9, 2), axis=1)[:, :-1]
    m = m[np.lexsort(m.T[::-1])]
    return path, hashlib.md5(np.ascontiguousarray(m).tobytes()).hexdigest()


def top10_buckets(ledger, nproc):
    """Completion condition 2: rebuild the buckets of the new fingerprint (dedup.py fp_one, including multi-key) for all facets
    and extract and print the top 10 in descending order of size."""
    all_sizes = []
    for facet in ["111", "100", "110"]:
        cifs = list_cifs(facet)
        joined = join_ledger(cifs, ledger, facet)
        with Pool(nproc) as pool:
            results = pool.map(fp_one, joined, chunksize=20)
        buckets = defaultdict(list)
        for p, key, n in results:
            if isinstance(key, str) and key.startswith("ERR:"):
                continue
            buckets[key].append(p)
        for members in buckets.values():
            all_sizes.append((len(members), facet))
    all_sizes.sort(key=lambda x: -x[0])
    print("=== Top 10 buckets by size (new fingerprint, including multi-key, all facets merged) ===")
    for size, facet in all_sizes[:10]:
        print(f"  size={size} facet={facet}")
    return all_sizes


def check_calibration_bucket(config):
    """Completion condition 3: check whether the calibration equivalent pair falls into the same bucket under the new fingerprint
    (decided by agreement of the three components dist_hash / site_types / n_atoms, independent of the ledger)."""
    print("\n=== Check that the calibration equivalent pair is in the same bucket under the new fingerprint ===")
    pairs_cfg = config["sm_presets"]["calibration_pairs"]
    all_ok = True
    for path_a, path_b in pairs_cfg.get("equivalent", []):
        pa = PROJECT_ROOT / path_a
        pb = PROJECT_ROOT / path_b
        _, ha = new_dist_hash_one(pa)
        _, hb = new_dist_hash_one(pb)
        sa = recover_site_types(str(pa))
        sb = recover_site_types(str(pb))
        na = len(ase_read(pa))
        nb = len(ase_read(pb))
        same_bucket = (ha == hb) and (sa == sb) and (na == nb)
        status = "same bucket" if same_bucket else "different buckets (abnormal, suspected over-splitting)"
        print(f"  {path_a} vs {path_b}: dist_hash {'match' if ha == hb else 'mismatch'}, "
              f"site_types {'match' if sa == sb else 'mismatch'}({sa} vs {sb}), "
              f"n_atoms {'match' if na == nb else 'mismatch'}({na} vs {nb}) -> {status}")
        if not same_bucket:
            all_ok = False
    return all_ok


def check_oversplit(config, ledger, nproc, target_facet="111", exclude_size=274):
    """Completion condition 5: among the large buckets (>100 structures, excluding the 274-member one) of the old dist hash (before the replacement),
    pick the largest one for target_facet, check its split under the new fingerprint, and then
    check 5 representative pairs between different sub-buckets with SM (dedup_prerelax settings)."""
    print(f"\n=== Over-splitting check: large old-dist-hash bucket ({target_facet} facet, "
          f"excluding {exclude_size} members) re-checked with the new fingerprint ===")
    cifs = list_cifs(target_facet)
    joined = join_ledger(cifs, ledger, target_facet)
    paths = [p for p, _row in joined]

    with Pool(nproc) as pool:
        old_results = pool.map(old_dist_hash_one, paths, chunksize=20)
    old_buckets = defaultdict(list)
    for p, h in old_results:
        old_buckets[h].append(p)

    candidates = [(len(m), h, m) for h, m in old_buckets.items() if len(m) != exclude_size]
    candidates.sort(key=lambda x: -x[0])
    if not candidates:
        print("  Not applicable (there is no large bucket other than the specified size)")
        return None
    size, old_hash, members = candidates[0]
    print(f"  Selected: old bucket size={size} (old dist_hash={old_hash[:12]}...)")

    with Pool(nproc) as pool:
        new_results = pool.map(new_dist_hash_one, members, chunksize=5)
    new_buckets = defaultdict(list)
    for p, h in new_results:
        new_buckets[h].append(p)
    print(f"  Split under the new fingerprint: {len(new_buckets)} sub-buckets, "
          f"size distribution (descending)={sorted([len(m) for m in new_buckets.values()], reverse=True)}")

    sub_keys = list(new_buckets.keys())
    reps = [new_buckets[k][0] for k in sub_keys]
    if len(reps) < 2:
        print("  Only one sub-bucket, so the over-splitting check is impossible (it was not split in the first place)")
        return None
    all_pairs = [(i, j) for i in range(len(reps)) for j in range(i + 1, len(reps))]
    random.seed(42)
    random.shuffle(all_pairs)
    sample_pairs = all_pairs[:5]
    print(f"  Candidate pairs between sub-buckets={len(all_pairs)}; 5 drawn with seed=42")

    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm_cfg = config["sm_presets"]["dedup_prerelax"]
    SM = StructureMatcher(
        ltol=sm_cfg["ltol"], stol=sm_cfg["stol"], angle_tol=sm_cfg["angle_tol"],
        primitive_cell=False, scale=sm_cfg["scale"], attempt_supercell=False,
    )
    all_false = True
    for i, j in sample_pairs:
        pa, pb = reps[i], reps[j]
        sa = AseAtomsAdaptor.get_structure(ase_read(pa))
        sb = AseAtomsAdaptor.get_structure(ase_read(pb))
        fit = SM.fit(sa, sb)
        status = "PASS (non-equivalent)" if not fit else "FAIL (suspected over-splitting: SM.fit=True)"
        print(f"  sub[{i}]={pa}\n    vs sub[{j}]={pb}\n    SM.fit={fit} -> {status}")
        if fit:
            all_false = False
    return all_false


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument("--nproc", type=int, default=8)
    args = ap.parse_args()
    config = load_config(args.config)
    dedup_cfg = config.get("dedup", {})
    ledger_path = dedup_cfg.get("join_ledger_path", "01_enumerate/output/enumerate_ledger.csv")
    ledger = load_ledger(ledger_path)

    top10_buckets(ledger, args.nproc)
    calib_ok = check_calibration_bucket(config)
    oversplit_ok = check_oversplit(config, ledger, args.nproc, target_facet="111", exclude_size=274)

    print("\n=== Summary ===")
    print(f"  Calibration equivalent pair in the same bucket: {'OK' if calib_ok else 'NG (stop condition)'}")
    print(f"  Over-splitting check (all 5 pairs expected False): "
          f"{'OK' if oversplit_ok else 'NG (stop condition, suspected over-splitting)' if oversplit_ok is False else 'not run'}")


if __name__ == "__main__":
    main()
