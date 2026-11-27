#!/usr/bin/env python
"""e1b_collect.py - stage E1b: from the single points of L1 and L4 (64 samples each) of the final epoch 749, compute gamma_pre and write EV/results/e749_samples.csv (arm, i, N, gamma_pre, min_dist_pre, broken_pre). No relaxation.
broken_pre follows the same rule as in the main evaluation (same components as e3_aggregate: minimum distance < 2.0 A, FIXED displacement >= 1e-3 A, MASTER z outside the band, single-point failure / missing CIF / atom count / non-Pt).
Not used for verdicts or wording (description only). Usage (mace-mh env, CPU): python e1b_collect.py [--ev <root>] [--out <csv>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e3_aggregate as e3  # noqa: E402
import e_common as ec  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ev", default=ec.EV, help="location of gen_e749/ and sp_e749/")
    ap.add_argument("--out", default=f"{ec.EV}/results/e749_samples.csv")
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        ec.fatal(f"{out} already exists (overwriting is forbidden)")
    from ase.io import read

    C = ec.load_consts()
    z_lo, z_hi = float(C["Z_LO_FRAC"]), float(C["Z_HI_FRAC"])
    fixed_ref, _ = e3.load_scaffold()
    nseq = pd.read_csv(f"{ec.EV}/results/n_seq.csv")["N"].to_numpy()
    ev = Path(args.ev)
    rows = []
    for arm in ("L1", "L4"):
        samples = e3.read_csv_rows(ev / "gen_e749" / arm / "samples.csv")
        if len(samples) != args.n:
            ec.fatal(f"{arm}: samples.csv has {len(samples)} rows != {args.n}")
        sp = {}
        for r in e3.read_csv_rows(ev / "sp_e749" / f"{arm}.csv"):
            e = r["energy_eV"]
            try:
                sp[e3.sample_key(r["file"])] = (float(e) if e and not str(e).startswith("ERR") else None, int(r["n_atoms"]) if r.get("n_atoms") else None)
            except ValueError:
                sp[e3.sample_key(r["file"])] = (None, None)
        for s in samples:
            i, N = int(s["idx"]), int(s["N"])
            if N != int(nseq[i]):
                ec.fatal(f"{arm} i={i}: N={N} does not match {int(nseq[i])} in n_seq.csv")
            rs = []
            gen = Path(ec.resolve(str(ev / "gen_e749" / arm / f"gen_{i}.cif")))
            min_pre = np.nan
            if not gen.exists():
                rs.append("gen_cif_missing")
            else:
                a = read(str(gen))
                if len(a) != N:
                    rs.append("n_atoms")
                else:
                    if not all(z == 78 for z in a.get_atomic_numbers()):
                        rs.append("non_Pt")
                    min_pre = ec.min_dist_mic(a)
                    if min_pre < ec.MIN_DIST_A:
                        rs.append("min_dist_pre")
                    frac = np.asarray(a.get_scaled_positions(wrap=False), float)
                    cell = np.asarray(a.cell.array, float)
                    if e3.min_image_fixed_dev(frac[: ec.N_FIX], fixed_ref, cell) >= ec.FIXED_DEV_TOL:
                        rs.append("fixed_dev")
                    mz = frac[ec.N_FIX:, 2]
                    if max((z_lo - mz.min()) * cell[2, 2], (mz.max() - z_hi) * cell[2, 2], 0.0) > ec.Z_TOL_A:
                        rs.append("master_z_out")
            E, nat = sp.get(f"{arm}/gen_{i}.cif", (None, None))
            if E is None or not np.isfinite(E):
                rs.append("sp_missing_or_fail")
            elif nat is not None and nat != N:
                rs.append("sp_n_atoms")
            g = ec.gamma_abs(E, N, C) if (E is not None and np.isfinite(E)) else np.nan
            rows.append(dict(arm=arm, i=i, N=N, gamma_pre=g, min_dist_pre=min_pre, broken_pre=bool(rs), broken_pre_reason=";".join(rs)))
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    for arm in ("L1", "L4"):
        m = d["arm"] == arm
        ok = m & ~d["broken_pre"]
        print(f"{arm}: n={int(m.sum())} non-broken={int(ok.sum())} broken_pre={int((m & d['broken_pre']).sum())} gamma_pre median={d.loc[ok, 'gamma_pre'].median():.4f}")
    print(f"e749_samples.csv: {len(d)} rows -> {out}")
    print("E1B_COLLECT_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
