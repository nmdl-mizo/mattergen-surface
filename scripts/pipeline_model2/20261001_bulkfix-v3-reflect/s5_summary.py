#!/usr/bin/env python
"""Summary of the generation smoke run (no verdict): V3/results/smoke_summary.csv (one row per structure, 192 rows) and smoke_summary.txt.

Inputs: V3/gen/smoke_{t1,tm,t3}/ (output of gen_v3.py: gen_<i>.cif, samples.csv, gen_check.csv) and V3/results/constants.json.
Proximity = min_dist_pre < 2.0 A (same definition as min_dist_mic / broken_pre (a) in SRC/scripts/c3_aggregate.py). No relaxation.
Machine-checks and prints check 1 (192 CIFs, FIXED displacement < 1e-6 A, MASTER z in [lo,hi] (tolerance 1e-5 A), N in 53-59, 192 rows) and
check 2 (the sequence of N is identical for the 3 targets). No interpretation or verdict.
Usage (python of mace-mh, CPU): python s5_summary.py --run <V3> --src <SRC> [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
csv.field_size_limit(sys.maxsize)
import numpy as np  # noqa: E402

ARMS = ("smoke_t1", "smoke_tm", "smoke_t3")
TOL_FIXED_A, TOL_Z_A, MIN_DIST_A = 1e-6, 1e-5, 2.0
N_FIX = 32


def read_rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def min_dist_mic(atoms):
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run, src = Path(args.run), Path(args.src)
    out_csv, out_txt = run / "results" / "smoke_summary.csv", run / "results" / "smoke_summary.txt"
    print(f"run={run} arms={ARMS} inputs={[str(run / 'gen' / a) for a in ARMS]} out={out_csv},{out_txt}")
    for a in ARMS:
        print(f"  {a}: dir exists={(run / 'gen' / a).exists()}")
    if args.dry_run:
        print("S5_SUMMARY_DRYRUN_OK")
        return 0
    for p in (out_csv, out_txt):
        if p.exists():
            print(f"FATAL: {p} already exists (overwriting is forbidden)", file=sys.stderr)
            return 2
    from ase.io import read  # noqa: E402

    consts = json.loads((run / "results" / "constants.json").read_text())
    lo, hi = float(consts["Z_LO_FRAC"]), float(consts["Z_HI_FRAC"])
    tg = consts["targets_abs_top"]  # new definition label_offset=gamma_top_asym (a missing key raises KeyError)
    tmap = {"smoke_t1": tg["t_1"], "smoke_tm": tg["t_m"], "smoke_t3": tg["t_3"]}
    scaf = read(src / "templates" / "N56.cif")
    z0 = scaf.get_positions()[:, 2]
    fixed_ref = scaf.get_scaled_positions(wrap=True)[np.argsort(z0, kind="stable")[:N_FIX]]
    lines, recs, nseq = [], [], {}

    def w(s=""):
        print(s)
        lines.append(s)

    for arm in ARMS:
        d = run / "gen" / arm
        samples = read_rows(d / "samples.csv")
        nseq[arm] = [int(r["N"]) for r in samples]
        for r in samples:
            i, N = int(r["idx"]), int(r["N"])
            a = read(d / f"gen_{i}.cif")
            md = min_dist_mic(a)
            c = float(a.cell[2, 2])
            fp = a.get_scaled_positions(wrap=False)
            dd = fp[:N_FIX] - fixed_ref
            dd[:, :2] = (dd[:, :2] + 0.5) % 1.0 - 0.5
            fdev = float(np.linalg.norm(dd @ a.cell.array, axis=1).max())
            mz = fp[N_FIX:, 2]
            zout = float(max((lo - mz.min()) * c, (mz.max() - hi) * c, 0.0))
            recs.append(dict(
                target=arm, target_gamma_abs=tmap[arm], idx=i, N=N, n_atoms=len(a), all_Pt=all(z == 78 for z in a.get_atomic_numbers()),
                min_dist_pre=md, near_lt2=int(md < MIN_DIST_A), fixed_dev_A=fdev,
                master_z_min_A=float(mz.min() * c), master_z_max_A=float(mz.max() * c),
                master_z_min_frac=float(mz.min()), master_z_max_frac=float(mz.max()), z_outside_band_A=zout,
                ok=int(fdev < TOL_FIXED_A and zout <= TOL_Z_A and 53 <= N <= 59 and len(a) == N)))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(recs[0]))
        wr.writeheader()
        wr.writerows(recs)
    w(f"== check 1 == smoke_summary.csv {len(recs)} rows (expected 192); structure ok (FIXED<{TOL_FIXED_A} Å, z in band(±{TOL_Z_A} Å), N 53-59, n_atoms==N) = "
      f"{sum(r['ok'] for r in recs)}/{len(recs)}; all_Pt={all(r['all_Pt'] for r in recs)}; max FIXED dev={max(r['fixed_dev_A'] for r in recs):.3e} Å; "
      f"band [{lo:.6f},{hi:.6f}]")
    w("== check 2 == the sequence of N is identical for the 3 targets: "
      f"{nseq['smoke_t1'] == nseq['smoke_tm'] == nseq['smoke_t3']} (first 16: {nseq['smoke_t1'][:16]})")
    w("\n== per target (description only, no verdict) ==")
    for arm in ARMS:
        sel = [r for r in recs if r["target"] == arm]
        w(f"{arm} target_gamma_abs={tmap[arm]!r} n={len(sel)} near(min_dist_pre<2.0)={sum(r['near_lt2'] for r in sel)} "
          f"min_dist_pre: min={min(r['min_dist_pre'] for r in sel):.3f} median={float(np.median([r['min_dist_pre'] for r in sel])):.3f} "
          f"MASTER z[Å] min={min(r['master_z_min_A'] for r in sel):.3f} max={max(r['master_z_max_A'] for r in sel):.3f}")
        w(f"   N distribution {dict(sorted(Counter(r['N'] for r in sel).items()))}; N distribution of near pairs {dict(sorted(Counter(r['N'] for r in sel if r['near_lt2']).items()))}")
    out_txt.write_text("\n".join(lines) + "\n")
    w(f"S5_SUMMARY_DONE rows={len(recs)} -> {out_csv}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(2)
