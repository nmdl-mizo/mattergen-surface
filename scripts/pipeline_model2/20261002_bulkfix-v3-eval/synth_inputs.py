#!/usr/bin/env python
"""synth_inputs.py - synthetic input for dry runs (not a deliverable; output under EV/tmp/synth/).

From the structures of the new train set, build the same forms as the outputs of E1 and E2 (gen/<arm>/gen_<i>.cif, samples.csv, prior_sha.csv, sp/<arm>.csv, relax/<arm>/shard_0/summary.csv and the relaxed CIFs).
  - As-generated structure: put the FIXED 32 atoms on the scaffold (SRC/templates/N56.cif); MASTER is the MASTER of the relaxed train structure with z brought into the reflection band (so broken (c)=0).
  - Single-point energy: back-computed from the train label gamma with e_common.energy_from_gamma (so gamma_pre of e3_aggregate returns to the train label; this checks the round trip of the formula).
  - After relaxation: the relaxed CIF of train (reordered with FIXED first). The energy is the label plus N(0, 0.01^2).
  - Choice of samples: for each (i,k) of L, 85% are train structures within +-0.10 (oracle-like) and 15% are unconditional draws. U is unconditional draws.
  - Injected defects (to check the paths): single-point ERR 3%, minimum-distance violation 3%, relaxation non-convergence 3%.
  - prior_sha: by default it agrees for all pairs (pair analysis). With --sha-mismatch, a separate tree EV/tmp/synth_strat/ containing only prior_sha.csv with 5 pairs of L3 mismatching is made (to check the switch to the N-stratified analysis).
Usage (mace-mh env, CPU): python synth_inputs.py [--out <dir>]
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from ase import Atoms  # noqa: E402

import e_common as ec  # noqa: E402
import e3_aggregate as e3  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ec.EV}/tmp/synth")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    import p2_common as pc

    out = Path(args.out)
    if out.exists():
        ec.fatal(f"{out} already exists (overwriting is forbidden)")
    rng = np.random.default_rng(args.seed)
    C = ec.load_consts()
    z_lo, z_hi = float(C["Z_LO_FRAC"]), float(C["Z_HI_FRAC"])
    t = ec.load_targets()
    nseq = pd.read_csv(f"{ec.EV}/results/n_seq.csv")["N"].to_numpy()
    train = ec.read_split("train")
    by_n = {}
    for j, r in enumerate(train):
        by_n.setdefault(r["N"], []).append(j)
    fixed_ref, cell_ref = e3.load_scaffold()
    n_expect = dict(L1=128, L2=128, L3=128, L4=128, U=64)
    sha_of = {}
    stats = {}
    for arm in ec.ARMS:
        gdir, rdir = out / "gen" / arm, out / "relax" / arm / "shard_0"
        gdir.mkdir(parents=True), rdir.mkdir(parents=True)
        (out / "sp").mkdir(exist_ok=True)
        k = ec.K_OF.get(arm)
        samples, sp_rows, rx_rows, shas = [], [], [], []
        n_inj = dict(sp_err=0, min_dist=0, not_conv=0)
        for i in range(n_expect[arm]):
            N = int(nseq[i])
            idx = np.array(by_n[N])
            gg = np.array([train[j]["gamma"] for j in idx])
            if k and rng.random() < 0.85:
                m = np.abs(gg - t[k]) <= ec.HIT_A
                s = int(rng.choice(idx[m])) if m.any() else int(idx[np.argmin(np.abs(gg - t[k]))])
            else:
                s = int(rng.choice(idx))
            row = train[s]
            a = ec.read_cif_text(row["cif"])
            roles = row["roles"]
            assert (roles[: ec.N_FIX] == 0).all() and (roles[ec.N_FIX:] == 1).all(), "surface_role of train does not have FIXED first"
            frac = np.asarray(a.get_scaled_positions(wrap=False), float)
            mf = frac[ec.N_FIX:].copy()
            mf[:, 2] = np.clip(mf[:, 2], z_lo + 1e-6, z_hi - 1e-6)
            if rng.random() < 0.03:           # inject a minimum-distance violation (move one MASTER atom to 0.1 A from its neighbour)
                mf[0] = mf[1] + np.array([0.01, 0.0, 0.0])
                n_inj["min_dist"] += 1
            atoms_g = Atoms("Pt" * N, scaled_positions=np.vstack([fixed_ref, mf]), cell=cell_ref, pbc=True)
            (gdir / f"gen_{i}.cif").write_text(pc.cif_text(atoms_g))
            samples.append(dict(idx=i, N=N, seed=42, target_gamma_abs=(t[k] if k else 0.0)))
            shas.append(hashlib.sha256(f"prior-{i}-{N}".encode()).hexdigest())
            gpath = f"{ec.NFS}/fcc-surface/runs/20261002_bulkfix-v3-eval/tmp/synth/gen/{arm}/gen_{i}.cif"
            if rng.random() < 0.03:
                sp_rows.append(dict(file=gpath, energy_eV="ERR:synthetic", n_atoms=""))
                n_inj["sp_err"] += 1
            else:
                sp_rows.append(dict(file=gpath, energy_eV=f"{ec.energy_from_gamma(row['gamma'], N, C):.6f}", n_atoms=N))
            # after relaxation (the train structure itself, with FIXED first)
            a_post = Atoms("Pt" * N, scaled_positions=frac, cell=np.asarray(a.cell.array, float), pbc=True)
            rname = f"{arm}__gen_{i}_relaxed.cif"
            (rdir / rname).write_text(pc.cif_text(a_post))
            conv = "True"
            if rng.random() < 0.03:
                conv = "False"
                n_inj["not_conv"] += 1
            g_post = row["gamma"] + rng.normal(0, 0.01)
            rx_rows.append(dict(src=gpath, relaxed_cif=f"{ec.NFS}/fcc-surface/runs/20261002_bulkfix-v3-eval/tmp/synth/relax/{arm}/shard_0/{rname}",
                                energy_eV=f"{ec.energy_from_gamma(g_post, N, C):.6f}", fmax_final=0.005, steps=10, converged=conv,
                                cell_drift_A=0.0, opt="synthetic", sec=0.0))
        pd.DataFrame(samples).to_csv(gdir / "samples.csv", index=False)
        pd.DataFrame(dict(idx=range(len(shas)), N=[s_["N"] for s_ in samples], prior_sha256_master_f32=shas)).to_csv(gdir / "prior_sha.csv", index=False)
        pd.DataFrame(sp_rows).to_csv(out / "sp" / f"{arm}.csv", index=False)
        pd.DataFrame(rx_rows).to_csv(rdir / "summary.csv", index=False)
        sha_of[arm] = shas
        stats[arm] = n_inj
    print(f"synthetic tree -> {out}  injected={stats}")
    # for checking the switch to the N-stratified analysis: a tree with only prior_sha.csv
    strat = Path(str(out) + "_strat")
    for arm in ec.ARMS:
        (strat / "gen" / arm).mkdir(parents=True)
        shutil.copy(out / "gen" / arm / "prior_sha.csv", strat / "gen" / arm / "prior_sha.csv")
    d = pd.read_csv(strat / "gen" / "L3" / "prior_sha.csv")
    d.loc[[3, 17, 40, 77, 100], "prior_sha256_master_f32"] = "0" * 64
    d.to_csv(strat / "gen" / "L3" / "prior_sha.csv", index=False)
    print(f"mismatch tree (prior sha of 5 pairs of L3 rewritten) -> {strat}")
    print("SYNTH_INPUTS_DONE")


if __name__ == "__main__":
    main()
