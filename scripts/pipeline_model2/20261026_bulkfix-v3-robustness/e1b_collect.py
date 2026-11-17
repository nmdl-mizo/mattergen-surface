#!/usr/bin/env python
"""e1b_collect.py — 設計図72 r2 §3-1b 段E1b: 最終 epoch 749 の L1・L4（各 64 件）の単点から γ_pre を出し EV/results/e749_samples.csv（arm, i, N, gamma_pre, min_dist_pre, broken_pre）を書く。緩和しない。
broken_pre は §3-0 と同じ規則（e3_aggregate と同じ部品: 最小距離 < 2.0 Å・FIXED のずれ ≥ 1e-3 Å・MASTER z が帯の外・単点の失敗/CIF 欠落/原子数/非 Pt）。
判定・言い回しには使わない（記述のみ）。使い方（mace-mh env・CPU）: python e1b_collect.py [--ev <root>] [--out <csv>]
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
    ap.add_argument("--ev", default=ec.EV, help="gen_e749/・sp_e749/ の置き場")
    ap.add_argument("--out", default=f"{ec.EV}/results/e749_samples.csv")
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        ec.fatal(f"{out} が既に存在（上書き禁止）")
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
            ec.fatal(f"{arm}: samples.csv の行数 {len(samples)} != {args.n}")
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
                ec.fatal(f"{arm} i={i}: N={N} が n_seq.csv の {int(nseq[i])} と不一致")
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
        print(f"{arm}: n={int(m.sum())} 非 broken={int(ok.sum())} broken_pre={int((m & d['broken_pre']).sum())} γ_pre 中央値={d.loc[ok, 'gamma_pre'].median():.4f}")
    print(f"e749_samples.csv: {len(d)} 行 -> {out}")
    print("E1B_COLLECT_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
