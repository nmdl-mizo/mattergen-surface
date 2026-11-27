#!/usr/bin/env python
"""e3_aggregate.py - aggregation: join the generated structures, single points and relaxations of the 5 arms (L1-L4 128 each, U 64) per sample into EV/results/eval_samples.csv (no verdicts).

Inputs (default: directly under EV; dry runs with synthetic input replace it with --ev):
  gen/<arm>/{gen_<i>.cif, samples.csv, gen_check.csv, prior_sha.csv}   output of gen_v3.py (the FIXED 32 atoms come first, then MASTER)
  sp/<arm>.csv                                                         file,energy_eV,n_atoms (single-point script; MACE single point of the as-generated structure)
  relax/<arm>/shard_*/summary.csv and the relaxed CIFs                  output of pipeline/relax_slabs.py (src,relaxed_cif,energy_eV,converged,...)
  results/{split_keys,enum_keys_post,attractors_v3,targets,n_seq}.csv/json (reference tables; replace with --ref-dir)
Adapted from: SRC/scripts/c3_aggregate.py (process_sample, min_dist, max_disp, count self-consistency). The formula of gamma is e_common.gamma_abs (constants in V3/results/constants.json).

broken_pre: (a) minimum interatomic distance (minimum image) < 2.0 A (b) FIXED displacement >= 1e-3 A (c) MASTER z outside [Z_LO_FRAC, Z_HI_FRAC] (zero by construction under reflection; stop as an implementation defect if nonzero)
            (d) single-point failure, missing CIF, atom-count mismatch, non-Pt.
broken_post: broken_pre, or non-convergence of the relaxation, minimum distance after relaxation < 2.0 A, or the minimum z of MASTER after relaxation below the maximum z of FIXED.
tied_group: within pair i, samples whose MASTER coordinates differ by < 1e-4 A at most belong to the same group ("i:<index of the representative arm>"). Judged by coordinates, not by gamma. Empty for U.
match_split: empty string for broken_post rows. Otherwise unassignable -> multi_split -> train -> val -> test -> enum_other -> novel (e_common.classify_match).
Usage (mace-mh env, CPU): python e3_aggregate.py [--ev <root>] [--ref-dir <dir>] [--out-dir <dir>] [--expect-l 128 --expect-u 64]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e_common as ec  # noqa: E402

COLS = ["arm", "i", "N", "target", "in_range", "gamma_pre", "gamma_post", "d_gamma_relax", "min_dist_pre", "min_dist_post", "broken_pre",
        "broken_pre_reason", "broken_post", "converged", "max_disp_relax", "key_pre", "n_unmatched_pre", "key_post", "n_unmatched_post",
        "attr_match_post", "match_split", "tied_group"]


def sample_key(p: str) -> str:
    pp = Path(p)
    return f"{pp.parent.name}/{pp.name}"


def read_csv_rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def min_image_fixed_dev(frac: np.ndarray, ref_frac: np.ndarray, cell: np.ndarray) -> float:
    """Same formula as min_image_fixed_dev of gen_v3.py (minimum image for xy, z as is, maximum of the Cartesian distance)."""
    d = frac - ref_frac
    d[:, :2] = (d[:, :2] + 0.5) % 1.0 - 0.5
    return float(np.linalg.norm(d @ cell, axis=1).max())


def load_scaffold():
    from ase.io import read

    a = read(ec.resolve(f"{ec.SRC}/templates/N56.cif"), index=0)
    frac = np.asarray(a.get_scaled_positions(wrap=True), float)
    cell = np.asarray(a.cell.array, float)
    z = (frac @ cell)[:, 2]
    return frac[np.argsort(z, kind="stable")[: ec.N_FIX]], cell


def pairing_status(ev_root: str, n_l: int = ec.N_PAIRS, n_u: int = ec.N_U) -> dict:
    """Pairing: paired if the prior sha agrees for all pairs of L1-L4 (U agrees with L1 for i<64); stratified if even one differs."""
    sha = {}
    for a in ec.ARMS:
        p = Path(ev_root) / "gen" / a / "prior_sha.csv"
        if not p.exists():
            return dict(status="unknown", reason=f"{p} is missing (not generated with --log-prior-sha)")
        d = pd.read_csv(p)
        sha[a] = dict(zip(d["idx"].astype(int), d["prior_sha256_master_f32"]))
    base = ec.ARMS_L[0]   # the reference is L3 (L1 in the robustness evaluation)
    n_chk = n_eq = 0
    per_arm = {}
    for a in ec.ARMS_L[1:]:
        e = sum(1 for i in range(n_l) if sha[base].get(i) is not None and sha[a].get(i) == sha[base][i])
        per_arm[a] = e
        n_chk += n_l
        n_eq += e
    eu = sum(1 for i in range(n_u) if sha[base].get(i) is not None and sha["U"].get(i) == sha[base][i])
    per_arm[f"U(i<{n_u})"] = eu
    n_chk += n_u
    n_eq += eu
    st = "paired" if n_eq == n_chk else "stratified"
    return dict(status=st, n_checked=n_chk, n_equal=n_eq, equal_rate=n_eq / n_chk, per_arm_equal_vs_base=per_arm,
                note=f"{base} is the reference; compared the prior sha256 of the MASTER rows of L4 (128 pairs) and U (first {n_u} pairs) against it")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ev", default=ec.EV, help="location of gen/sp/relax/n_seq (default EV)")
    ap.add_argument("--ref-dir", default=f"{ec.EV}/results", help="split_keys/enum_keys_post/attractors_v3/targets (default EV/results)")
    ap.add_argument("--out-dir", default=f"{ec.EV}/results")
    ap.add_argument("--expect-l", type=int, default=ec.N_PAIRS)
    ap.add_argument("--expect-u", type=int, default=ec.N_U)
    ap.add_argument("--allow-z-outside", action="store_true", help="only for dry runs with synthetic input (does not stop on broken (c))")
    args = ap.parse_args()
    t0 = time.time()
    ev, ref, out = Path(args.ev), Path(args.ref_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("eval_samples.csv", "eval_extra.csv", "pairing.json"):
        if (out / f).exists():
            ec.fatal(f"{out / f} already exists (overwriting is forbidden)")

    from ase.io import read
    from ase.geometry import find_mic

    import p2_common as pc

    C = ec.load_consts()
    z_lo, z_hi = float(C["Z_LO_FRAC"]), float(C["Z_HI_FRAC"])
    t = {k: float(json.loads((ref / "targets.json").read_text())[f"t_{k}"]) for k in (1, 2, 3, 4)}
    # Reference tables (from ref-dir; ec.load_ref_tables is fixed to EV/results, so they are read here)
    sk = pd.read_csv(ref / "split_keys.csv", keep_default_na=False)
    key_sets = {s: set(sk.loc[(sk["split"] == s) & (sk["n_unmatched"] == 0), "key_post"]) for s in ("train", "val", "test")}
    ek = pd.read_csv(ref / "enum_keys_post.csv", keep_default_na=False)
    enum_set = set(ek.loc[ek["n_unmatched"] == 0, "key_post"])
    at = pd.read_csv(ref / "attractors_v3.csv", keep_default_na=False)
    att_keys = set(at.loc[at["n_unmatched"] == 0, "key_post"])
    by_n = {}
    for r in ec.read_split("train"):
        by_n.setdefault(r["N"], []).append(r["gamma"])
    inr_tab = ec.in_range_table(by_n, t)
    model, _rows, _crow = ec.make_site_model()
    fixed_ref, cell_ref = load_scaffold()
    nseq = pd.read_csv(ev / "results" / "n_seq.csv")["N"].to_numpy() if (ev / "results" / "n_seq.csv").exists() else \
        pd.read_csv(ref / "n_seq.csv")["N"].to_numpy()
    print(f"targets={t}  A={C['A']}  z band=[{z_lo:.6f},{z_hi:.6f}]  n_seq head={nseq[:8].tolist()}  ev={ev}")

    rows, extra = [], []
    stop_c = []
    n_expect = {a: args.expect_l for a in ec.ARMS_L}
    n_expect[ec.ARM_U] = args.expect_u
    pre_master = {}   # (arm, i) -> (MASTER fractional coordinates, cell diagonal)
    for arm in ec.ARMS:
        gdir = ev / "gen" / arm
        samples = read_csv_rows(gdir / "samples.csv")
        if len(samples) != n_expect[arm]:
            ec.fatal(f"{arm}: samples.csv has {len(samples)} rows != expected {n_expect[arm]}")
        sp = {}
        for r in read_csv_rows(ev / "sp" / f"{arm}.csv"):
            k = sample_key(r["file"])
            if k in sp:
                ec.fatal(f"{arm}: duplicate file in the single points: {k}")
            e = r["energy_eV"]
            try:
                ev_ = float(e) if e and not str(e).startswith("ERR") else None
            except ValueError:
                ev_ = None
            sp[k] = dict(E=ev_, raw=e, n=int(r["n_atoms"]) if r.get("n_atoms") else None)
        relax = {}
        for r in pc.read_all_summary_rows(str(ev / "relax" / arm)):
            if not r.get("src"):
                continue
            k = sample_key(r["src"])
            if k in relax:
                ec.fatal(f"{arm}: duplicate src in the relaxation summary: {k}")
            relax[k] = r
        for s in samples:
            i, N = int(s["idx"]), int(s["N"])
            if N != int(nseq[i]):
                ec.fatal(f"{arm} i={i}: N={N} does not match {int(nseq[i])} in n_seq.csv (sequence check)")
            key = f"{arm}/gen_{i}.cif"
            k_lv = ec.K_OF.get(arm)
            target = t[k_lv] if k_lv else None
            in_range = bool(inr_tab[(N, k_lv)]) if k_lv else None
            rs = []
            atoms_pre = None
            gen = Path(ec.resolve(str(gdir / f"gen_{i}.cif")))
            if not gen.exists():
                rs.append("gen_cif_missing")
            else:
                atoms_pre = read(str(gen))
                if len(atoms_pre) != N:
                    rs.append(f"n_atoms={len(atoms_pre)}!={N}")
                    atoms_pre = None
            min_pre = fixed_dev = z_out = np.nan
            if atoms_pre is not None:
                if not all(z == 78 for z in atoms_pre.get_atomic_numbers()):
                    rs.append("non_Pt")
                min_pre = ec.min_dist_mic(atoms_pre)
                if min_pre < ec.MIN_DIST_A:
                    rs.append("min_dist_pre")
                frac = np.asarray(atoms_pre.get_scaled_positions(wrap=False), float)
                cellm = np.asarray(atoms_pre.cell.array, float)
                fixed_dev = min_image_fixed_dev(frac[: ec.N_FIX], fixed_ref, cellm)
                if fixed_dev >= ec.FIXED_DEV_TOL:
                    rs.append("fixed_dev")
                mz = frac[ec.N_FIX:, 2]
                z_out = float(max((z_lo - mz.min()) * cellm[2, 2], (mz.max() - z_hi) * cellm[2, 2], 0.0))
                if z_out > ec.Z_TOL_A:
                    rs.append("master_z_out")
                    stop_c.append((arm, i, z_out))
                if abs(pc.compute_area(atoms_pre) - float(C["A"])) > ec.AREA_TOL:
                    ec.fatal(f"{key}: area differs from A in constants.json by more than 1e-4 Å^2")
                fm, cd = ec.master_frac_and_cell(atoms_pre, np.arange(ec.N_FIX, N))
                pre_master[(arm, i)] = (fm, cd)
            spr = sp.get(key)
            E_sp = None
            if spr is None:
                rs.append("sp_missing")
            elif spr["E"] is None or not np.isfinite(spr["E"]):
                rs.append("sp_fail")
            elif spr["n"] is not None and spr["n"] != N:
                rs.append("sp_n_atoms")
            else:
                E_sp = spr["E"]
            broken_pre = bool(rs)
            gamma_pre = ec.gamma_abs(E_sp, N, C) if E_sp is not None else np.nan
            # --- after relaxation ---
            rp = []
            atoms_post = None
            E_rx = None
            conv = ""
            rrow = relax.get(key)
            if rrow is None:
                rp.append("no_summary_row")
            else:
                conv = rrow.get("converged", "")
                if conv.startswith("ERR"):
                    rp.append("err")
                elif conv != "True":
                    rp.append("not_converged")
                else:
                    rc = Path(pc.resolve(rrow.get("relaxed_cif", "")))
                    if not rrow.get("relaxed_cif") or not rc.exists():
                        rp.append("relaxed_cif_missing")
                    else:
                        a = read(str(rc))
                        if len(a) != N:
                            rp.append("post_n_atoms")
                        else:
                            atoms_post = a
                            try:
                                E_rx = float(rrow["energy_eV"])
                            except (ValueError, KeyError, TypeError):
                                rp.append("post_energy_missing")
            min_post = np.nan
            if atoms_post is not None:
                min_post = ec.min_dist_mic(atoms_post)
                if min_post < ec.MIN_DIST_A:
                    rp.append("min_dist_post")
                zp = atoms_post.positions[:, 2]
                if zp[ec.N_FIX:].min() < zp[: ec.N_FIX].max():
                    rp.append("master_below_fixed_post")
            broken_post = bool(broken_pre or rp)
            gamma_post = ec.gamma_abs(E_rx, N, C) if E_rx is not None else np.nan
            max_disp = np.nan
            if atoms_pre is not None and atoms_post is not None:
                _, dl = find_mic(atoms_post.positions - atoms_pre.positions, atoms_pre.cell, pbc=True)
                max_disp = float(np.max(dl))
            key_pre = key_post = ""
            nun_pre = nun_post = ""
            if atoms_pre is not None:
                res = model.assign(atoms_pre)
                key_pre, nun_pre = res["key"], int(res["n_unmatched"])
            if atoms_post is not None:
                res = model.assign(atoms_post)
                key_post, nun_post = res["key"], int(res["n_unmatched"])
            attr = bool(atoms_post is not None and nun_post == 0 and key_post in att_keys)
            if broken_post:
                ms = ""
            else:
                ms = ec.classify_match(nun_post, key_post, key_sets, enum_set)
            rows.append(dict(arm=arm, i=i, N=N, target=target, in_range=in_range, gamma_pre=gamma_pre, gamma_post=gamma_post,
                             d_gamma_relax=(gamma_post - gamma_pre) if (np.isfinite(gamma_pre) and np.isfinite(gamma_post)) else np.nan,
                             min_dist_pre=min_pre, min_dist_post=min_post, broken_pre=broken_pre, broken_pre_reason=";".join(rs),
                             broken_post=broken_post, converged=conv, max_disp_relax=max_disp, key_pre=key_pre, n_unmatched_pre=nun_pre,
                             key_post=key_post, n_unmatched_post=nun_post, attr_match_post=attr, match_split=ms, tied_group=""))
            extra.append(dict(arm=arm, i=i, fixed_dev_A=fixed_dev, master_z_out_A=z_out, broken_post_reason=";".join(rp)))
    if stop_c and not args.allow_z_outside:
        print(f"STOP: broken_pre (c) (MASTER z outside the reflection band): {len(stop_c)} found. By construction it should be 0 under reflection, so stopping as an implementation defect: {stop_c[:5]}", file=sys.stderr)
        return 3

    # --- tied_group (samples within pair i whose MASTER coordinates agree within 1e-4 A) ---
    df = pd.DataFrame(rows)
    for i in sorted(df.loc[df["arm"].isin(ec.ARMS_L), "i"].unique()):
        ms_list = [pre_master.get((a, int(i)), (None, None))[0] for a in ec.ARMS_L]
        cd = next((pre_master[(a, int(i))][1] for a in ec.ARMS_L if (a, int(i)) in pre_master), None)
        if cd is None:
            continue
        gids = ec.assign_tied_groups(ms_list, cd)
        for a, gg in zip(ec.ARMS_L, gids):
            if gg >= 0:
                df.loc[(df["arm"] == a) & (df["i"] == int(i)), "tied_group"] = f"{int(i)}:{gg}"

    # --- count self-consistency ---
    n_tot = len(df)
    exp_tot = sum(n_expect.values())
    if n_tot != exp_tot:
        ec.fatal(f"eval_samples row count {n_tot} != expected {exp_tot}")
    n_nb_post = int((~df["broken_post"]).sum())
    n_ms = int((df["match_split"] != "").sum())
    if n_ms != n_nb_post:
        ec.fatal(f"match_split non-empty rows {n_ms} != non-broken_post count {n_nb_post}")
    pairing = pairing_status(str(ev))
    df[COLS].to_csv(out / "eval_samples.csv", index=False)
    pd.DataFrame(extra).to_csv(out / "eval_extra.csv", index=False)
    (out / "pairing.json").write_text(json.dumps(pairing, indent=1, ensure_ascii=False) + "\n")
    ex = pd.DataFrame(extra)
    print(f"eval_samples.csv: {n_tot} rows (expected {exp_tot})  broken_pre={int(df['broken_pre'].sum())}  broken_post={int(df['broken_post'].sum())}  "
          f"match_split non-empty rows={n_ms} (non-broken_post={n_nb_post})")
    print(f"related checks: broken_pre (c)=0 expected ({len(stop_c)} found)  max FIXED displacement={np.nanmax(ex['fixed_dev_A']):.3e} Å (< 1e-6 required)  max MASTER z excursion={np.nanmax(ex['master_z_out_A']):.3e} Å")
    print(f"match_split breakdown: {df.loc[df['match_split'] != '', 'match_split'].value_counts().to_dict()}")
    print(f"pairing: {pairing}")
    print(f"E3_AGGREGATE_DONE elapsed={time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
