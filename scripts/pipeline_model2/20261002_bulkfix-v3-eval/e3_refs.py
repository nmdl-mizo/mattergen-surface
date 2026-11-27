#!/usr/bin/env python
"""e3_refs.py - reference tables (split_keys, enum_keys_post, attractors_v3) and a witness. Can run ahead of the end of training (CPU).

Subcommands:
  build    create EV/results/{split_keys,enum_keys_post,attractors_v3}.csv (FATAL if they exist; no overwriting). Print the numbers of the reference tables to stdout.
  witness  add normal noise of sigma=0.05 A to MASTER of 20 relaxed CIFs of the new train set -> is match_split=train for 20/20 (same construction as the noise in the calibration script).
           Also print the train count when the same 20 are classified by the enumeration key (the train key set built from the keys of SRC/results/key2gamma.csv). Raw output: EV/logs/witness_matchsplit.txt.

The placement signature is SRC/scripts/topology_key24.py (SiteModel.assign; same procedure as SRC/scripts/a4_build.py:219-225, 444-447: relaxed clean-slab structure + ad_z of topology_meta.json).
key_post = key of the structure after relaxation. The key set of each split is built only from rows with n_unmatched=0. Usage (mace-mh env, CPU): python e3_refs.py build | witness
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e_common as ec  # noqa: E402

CLEAN_KEY = "V[-]|A[-]"


def cmd_build(args):
    import p2_common as pc
    from ase.io import read

    res_dir = Path(ec.EV) / "results"
    outs = {n: res_dir / n for n in ("split_keys.csv", "enum_keys_post.csv", "attractors_v3.csv")}
    for p in outs.values():
        if p.exists():
            ec.fatal(f"{p} already exists (overwriting is forbidden)")
    t0 = time.time()
    model, rows_all, crow = ec.make_site_model()
    print(f"SiteModel: ad_z={model.ad_z} group_order={model.group_order} layer_z={[round(x, 3) for x in model.layer_z]}  clean={crow['relaxed_cif']}")

    # --- split_keys ---
    sk, by_split = [], {}
    for split in ("train", "val", "test"):
        rows = ec.read_split(split)
        by_split[split] = rows
        for r in rows:
            a = ec.read_cif_text(r["cif"])
            if len(a) != r["N"]:
                ec.fatal(f"{r['material_id']}: CIF atom count {len(a)} != surface_role length {r['N']}")
            res = model.assign(a)
            sk.append(dict(material_id=r["material_id"], split=split, key_post=res["key"], n_unmatched=int(res["n_unmatched"])))
    sk = pd.DataFrame(sk, columns=["material_id", "split", "key_post", "n_unmatched"])
    if sk["material_id"].duplicated().any():
        ec.fatal("material_id is duplicated across splits")
    print(f"split_keys: {len(sk)} rows ({time.time() - t0:.0f}s)")

    # --- enum_keys_post (converged structures of SRC/relax/out_asym; same reference set as c3_aggregate.py:267-278) ---
    ek = []
    for r in rows_all:
        if not pc.is_converged(r):
            continue
        p = Path(pc.resolve(r["relaxed_cif"]))
        if not p.exists():
            continue
        a = read(str(p))
        res = model.assign(a)
        ek.append(dict(material_id=pc.material_id_from_relaxed(r["relaxed_cif"]), key_post=res["key"], n_unmatched=int(res["n_unmatched"])))
    ek = pd.DataFrame(ek, columns=["material_id", "key_post", "n_unmatched"])
    print(f"enum_keys_post: {len(ek)} rows (converged) ({time.time() - t0:.0f}s)")

    # --- attractors_v3 (new train: min_gamma and clean per N) ---
    tr = pd.DataFrame([dict(material_id=r["material_id"], N=r["N"], gamma=r["gamma"]) for r in by_split["train"]])
    trk = sk[sk["split"] == "train"].set_index("material_id")
    att = []
    for N, sub in sorted(tr.groupby("N")):
        m = sub.loc[sub["gamma"].idxmin()]
        att.append(dict(N_slab=int(N), material_id=m["material_id"], role="min_gamma", key_post=trk.loc[m["material_id"], "key_post"],
                        n_unmatched=int(trk.loc[m["material_id"], "n_unmatched"])))
    clean_rows = [mid for mid in trk.index if trk.loc[mid, "key_post"] == CLEAN_KEY and trk.loc[mid, "n_unmatched"] == 0
                  and int(tr.loc[tr["material_id"] == mid, "N"].iloc[0]) == 56]
    if len(clean_rows) != 1:
        ec.fatal(f"new train has key={CLEAN_KEY} (N=56, n_unmatched=0) structures: {len(clean_rows)} found (expected 1): {clean_rows}")
    att.append(dict(N_slab=56, material_id=clean_rows[0], role="clean", key_post=CLEAN_KEY, n_unmatched=0))
    att = pd.DataFrame(att, columns=["N_slab", "material_id", "role", "key_post", "n_unmatched"])

    res_dir.mkdir(parents=True, exist_ok=True)
    sk.to_csv(outs["split_keys.csv"], index=False)
    ek.to_csv(outs["enum_keys_post.csv"], index=False)
    att.to_csv(outs["attractors_v3.csv"], index=False)

    # --- numbers of the reference tables ---
    print("=== reference tables")
    print(f"split_keys.csv rows = {len(sk)} (expected 1,014)")
    tot0 = 0
    for s in ("train", "val", "test"):
        d = sk[sk["split"] == s]
        z = int((d["n_unmatched"] == 0).sum())
        tot0 += z
        print(f"  {s}: rows {len(d)}  n_unmatched=0: {z}  n_unmatched>0: {len(d) - z}  distinct key(n_unmatched=0): {d.loc[d['n_unmatched'] == 0, 'key_post'].nunique()}")
    print(f"  n_unmatched=0 total = {tot0}/{len(sk)} (rough expectation about 830)")
    ks = {s: set(sk.loc[(sk["split"] == s) & (sk["n_unmatched"] == 0), "key_post"]) for s in ("train", "val", "test")}
    shared = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared[f"{a}&{b}"] = len(ks[a] & ks[b])
    allsh = ks["train"] & ks["val"] & ks["test"]
    multi = {k for k in set().union(*ks.values()) if sum(k in ks[s] for s in ks) >= 2}
    print(f"  keys shared across splits (distinct): per pair={shared} common to all 3={len(allsh)} total keys in 2 or more splits={len(multi)} (expected: a few)")
    print(f"enum_keys_post.csv rows = {len(ek)}  n_unmatched=0: {int((ek['n_unmatched'] == 0).sum())}  distinct key: {ek.loc[ek['n_unmatched'] == 0, 'key_post'].nunique()}")
    print(f"attractors_v3.csv rows = {len(att)} (min_gamma {int((att['role'] == 'min_gamma').sum())} + clean 1)  rows with n_unmatched>0: {int((att['n_unmatched'] > 0).sum())}")
    print(att.to_string(index=False))
    print(f"E3_REFS_BUILD_DONE ({time.time() - t0:.0f}s)")


def cmd_witness(args):
    """Witness. The raw output goes to the caller (stdout of sbatch) or --log."""
    t0 = time.time()
    key_sets, enum_set, att_keys, sk = ec.load_ref_tables()
    model, _rows, _crow = ec.make_site_model()
    train = ec.read_split("train")
    skt = sk[sk["split"] == "train"].set_index("material_id")
    shared = set().union(*[key_sets[a] & key_sets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))])
    # Candidates: new-train structures with n_unmatched=0 whose key is not shared with another split (the others can become unassignable/multi_split as well as train by the rule, so they are excluded from the mechanism check)
    cand = [r for r in train if skt.loc[r["material_id"], "n_unmatched"] == 0 and skt.loc[r["material_id"], "key_post"] not in shared]
    n_excl = len(train) - len(cand)
    rng = np.random.default_rng(args.seed)
    pick = [cand[i] for i in rng.permutation(len(cand))[: args.n]]

    # Enumeration key (earlier method): the "train key set" built from the keys of SRC/results/key2gamma.csv. A material_id not in key2gamma is not added to the set.
    k2g = pd.read_csv(ec.resolve(f"{ec.SRC}/results/key2gamma.csv"), keep_default_na=False)
    enum_key_of = dict(zip(k2g["material_id"], k2g["key"]))
    train_enum_keys = {enum_key_of[r["material_id"]] for r in train if r["material_id"] in enum_key_of}
    n_missing = sum(1 for r in train if r["material_id"] not in enum_key_of)

    lines = []

    def w(s=""):
        print(s)
        lines.append(s)

    w(f"# AC-E0c witness {time.strftime('%F %T')} seed={args.seed} sigma={args.sigma} Å n={args.n}")
    w(f"candidates: of {len(train)} new-train structures, {len(cand)} have n_unmatched=0 and a key not shared with other splits ({n_excl} excluded; shared keys={len(shared)}). From default_rng({args.seed}).permutation take the first {args.n} structures")
    w(f"enumeration-key method: train key set built from the keys of key2gamma.csv = {len(train_enum_keys)} (new-train structures whose material_id is not in key2gamma: {n_missing})")
    n_train_new = n_train_enum = 0
    rows = []
    for r in pick:
        a = ec.read_cif_text(r["cif"])
        master = np.where(r["roles"] == 1)[0]
        b = a.copy()
        pos = b.positions.copy()
        pos[master] += rng.normal(0.0, args.sigma, size=(len(master), 3))
        b.positions = pos
        res = model.assign(b)
        ms = ec.classify_match(res["n_unmatched"], res["key"], key_sets, enum_set)
        ms_enum = "train" if (res["n_unmatched"] == 0 and res["key"] in train_enum_keys) else "not_train"
        n_train_new += int(ms == "train")
        n_train_enum += int(ms_enum == "train")
        rows.append((r["material_id"], r["N"], res["n_unmatched"], ms, ms_enum))
        w(f"  {r['material_id']} N={r['N']} n_unmatched={res['n_unmatched']} match_split(new, post-relaxation key)={ms}  enumeration-key method={ms_enum}")
    w(f"witness: match_split=train in {n_train_new}/{len(pick)} (expected 20/20)")
    w(f"        the same {len(pick)} structures classified by the enumeration-key method: train count = {n_train_enum}/{len(pick)} (record of the failing side of the earlier method; expected about 8/20)")
    w(f"        verdict: {'PASS' if n_train_new == len(pick) else 'FAIL'}")
    w(f"E3_REFS_WITNESS_DONE ({time.time() - t0:.0f}s)")
    if args.log:
        p = Path(args.log)
        if p.exists():
            ec.fatal(f"{p} already exists (overwriting is forbidden)")
        p.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    p = sub.add_parser("witness")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=20261002)
    p.add_argument("--log", default=None)
    p.set_defaults(fn=cmd_witness)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
