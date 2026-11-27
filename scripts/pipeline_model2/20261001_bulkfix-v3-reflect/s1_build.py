#!/usr/bin/env python
"""Stage S1: new label (absolute value of the defect-side top surface), independent test split, and addition of a num-atoms distribution key.

1. Concatenate SRC/data/csv/{train,val}.csv (1,014 rows; assert that material_id has no duplicates). test.csv (a copy of val) is not used.
2. gamma_abs = surface_energy_J_m2 (gamma_rel) + gamma_clean_sym (V3/results/constants.json). The column name stays surface_energy_J_m2.
3. Split gamma_abs into 3 strata by terciles (numpy.quantile(..., [1/3, 2/3]); stratum = (g>=q1)+(g>=q2)) and shuffle each stratum with random.Random(42).shuffle
   (implementer's choice: create a fresh Random(42) per stratum and shuffle each stratum; input order is the file order train.csv then val.csv),
   then per stratum test=round(0.1*n_s), val=round(0.1*n_s), and the rest is train.
4. Output V3/data/csv/{train,val,test}.csv (the same four columns as the original) and V3/results/split_summary.csv.
5. From the N counts of the new train set build p=count/sum(count) and **add** to NUM_ATOMS_DISTRIBUTIONS in WT/mattergen/common/data/num_atoms_distribution.py
   the keys SURF_PT110_CELL24_V3 and SURF_PT110_CELL24_V3_N52AUX (p(52)=0.25; 53-59 use p of V3 times 0.75)
   (existing lines are untouched, append only. The format is the same {'p','n','surface'} as SURF_PT110_CELL23_93. surface = N-32 (number of MASTER atoms) is the implementer's choice).
6. Append values derived from the split (aux_q01 etc.) and the generation targets (absolute values) to constants.json.
Measure three consistency checks and write them to V3/results/s1_ac.json and stdout. The frequency check (from_num_atoms_distribution) needs torch, so it is
done by the separate script s1_check_numatoms.py (on a GPU node).

Usage (python of mace-mh, on a CPU cluster node):
  python s1_build.py --run <V3> --src <SRC> --wt <WT>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
csv.field_size_limit(sys.maxsize)
import numpy as np  # noqa: E402

COLS = ["material_id", "surface_energy_J_m2", "surface_role", "cif"]
KEY_V3 = "SURF_PT110_CELL24_V3"
KEY_AUX = "SURF_PT110_CELL24_V3_N52AUX"
N_FIXED = 32
P52 = 0.25
T_M_GAMMA_REL = 0.66663091  # value from the plan (gamma_rel). Converted to an absolute value alongside t_1 and t_3 of targets.json


def resolve(p: str) -> str:
    for c in (p, p.replace("${NFS_MOUNT_SERVER}", "${NFS_MOUNT_LOCAL}", 1), p.replace("${NFS_MOUNT_SERVER}", "${NFS_MOUNT_HOME}", 1)):
        if Path(c).exists():
            return c
    return p


def read_rows(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in COLS})


def n_atoms_of(row) -> int:
    return len(json.loads(row["surface_role"]))


def dict_block(key: str, entries: list[tuple[float, int]]) -> str:
    lines = [f'    "{key}": [']
    for p, n in entries:
        lines.append(f"        {{'p': {p!r}, 'n': {n}, 'surface': {n - N_FIXED}}},")
    lines.append("    ],")
    return "\n".join(lines) + "\n"


def add_keys_to_distribution_file(path: Path, blocks: str, keys: list[str]):
    """Insert blocks just before the closing brace of the dict without changing existing lines (append only)."""
    txt = path.read_text()
    for k in keys:
        if f'"{k}"' in txt:
            raise SystemExit(f"FATAL: {path}: key {k} already exists (adding twice is forbidden)")
    assert txt.endswith("\n}\n"), "unexpected end of num_atoms_distribution.py (closing brace of the dict)"
    new = txt[: -len("}\n")] + blocks + "}\n"
    path.write_text(new)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--wt", required=True)
    args = ap.parse_args()
    run, src, wt = Path(resolve(args.run)), Path(resolve(args.src)), Path(resolve(args.wt))
    sys.path.insert(0, str(src / "scripts"))
    import p2_common as pc  # noqa: E402

    t0 = time.time()
    f_const = run / "results" / "constants.json"
    consts = json.loads(f_const.read_text())  # FileNotFoundError if absent (S0 not finished)
    gcs = float(consts["gamma_clean_sym"])
    out_csv = run / "data" / "csv"
    out_csv.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "test"):
        if (out_csv / f"{sp}.csv").exists():
            print(f"FATAL: {out_csv / sp}.csv already exists (overwriting is forbidden)", file=sys.stderr)
            return 2
    if "aux_q01" in consts:
        print("FATAL: constants.json already has aux_q01 (re-running S1 is forbidden)", file=sys.stderr)
        return 2

    # ---- 1. concatenate -----------------------------------------------------------------
    rows = read_rows(src / "data" / "csv" / "train.csv") + read_rows(src / "data" / "csv" / "val.csv")
    ids = [r["material_id"] for r in rows]
    assert len(rows) == 1014, len(rows)
    assert len(set(ids)) == len(ids), "duplicate material_id"
    for r in rows:
        r["_rel"] = float(r["surface_energy_J_m2"])
        r["_abs"] = r["_rel"] + gcs
        r["_N"] = n_atoms_of(r)
    g = np.array([r["_abs"] for r in rows])
    q1, q2 = (float(x) for x in np.quantile(g, [1 / 3, 2 / 3]))
    tier = [int(r["_abs"] >= q1) + int(r["_abs"] >= q2) for r in rows]
    print(f"gamma_clean_sym={gcs!r} quantiles q1={q1!r} q2={q2!r} tier_counts={Counter(tier)}")

    # ---- 3. split -----------------------------------------------------------------
    split_of = {}
    tier_info = {}
    for t in (0, 1, 2):
        members = [r for r, tt in zip(rows, tier) if tt == t]
        rng = random.Random(42)
        rng.shuffle(members)
        n = len(members)
        nt, nv = round(0.1 * n), round(0.1 * n)
        for r in members[:nt]:
            split_of[r["material_id"]] = "test"
        for r in members[nt:nt + nv]:
            split_of[r["material_id"]] = "val"
        for r in members[nt + nv:]:
            split_of[r["material_id"]] = "train"
        tier_info[t] = dict(n=n, test=nt, val=nv, train=n - nt - nv)
    assert len(split_of) == 1014

    # ---- 2./4. write out ------------------------------------------------------------
    sp_rows = {s: [] for s in ("train", "val", "test")}
    for r, tt in zip(rows, tier):
        rr = dict(material_id=r["material_id"], surface_energy_J_m2=r["_abs"], surface_role=r["surface_role"], cif=r["cif"])
        rr["_tier"], rr["_N"] = tt, r["_N"]
        sp_rows[split_of[r["material_id"]]].append(rr)
    for s in sp_rows:
        write_rows(out_csv / f"{s}.csv", sp_rows[s])

    ns = ["53", "54", "55", "56", "57", "58", "59"]
    with open(run / "results" / "split_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "tier", "n"] + [f"N{n}" for n in ns] + ["gamma_abs_min", "gamma_abs_median", "gamma_abs_max"])
        for s in ("train", "val", "test"):
            for t in (0, 1, 2, "all"):
                sel = [r for r in sp_rows[s] if t == "all" or r["_tier"] == t]
                cn = Counter(r["_N"] for r in sel)
                gg = np.array([r["surface_energy_J_m2"] for r in sel])
                w.writerow([s, t, len(sel)] + [cn.get(int(n), 0) for n in ns] +
                           ([repr(float(gg.min())), repr(float(np.median(gg))), repr(float(gg.max()))] if len(gg) else ["", "", ""]))
    print("split counts:", {s: len(v) for s, v in sp_rows.items()}, "tiers:", tier_info)

    # ---- check 1 (re-read the written CSVs and verify) ---------------------------------
    rel_by_id = {r["material_id"]: r["_rel"] for r in rows}
    max_diff, n_all, id_sets = 0.0, 0, {}
    for s in ("train", "val", "test"):
        back = read_rows(out_csv / f"{s}.csv")
        id_sets[s] = {b["material_id"] for b in back}
        assert len(id_sets[s]) == len(back)
        for b in back:
            max_diff = max(max_diff, abs(float(b["surface_energy_J_m2"]) - rel_by_id[b["material_id"]] - gcs))
        n_all += len(back)
    inter = (len(id_sets["train"] & id_sets["val"]), len(id_sets["train"] & id_sets["test"]), len(id_sets["val"] & id_sets["test"]))
    ac1 = dict(n_total=n_all, n_by_split={s: len(v) for s, v in sp_rows.items()}, max_abs_diff_gamma_abs_minus_rel_minus_gcs=max_diff,
               n_union=len(id_sets["train"] | id_sets["val"] | id_sets["test"]), intersections_tv_tt_vt=inter,
               **{"pass": bool(n_all == 1014 and max_diff < 1e-9 and inter == (0, 0, 0) and
                               len(id_sets["train"] | id_sets["val"] | id_sets["test"]) == 1014)})
    print("AC-S1-1", json.dumps(ac1))

    # ---- AC-S1-2 -----------------------------------------------------------------
    ac2_rows = {str(t): dict(n=v["n"], test=v["test"], val=v["val"], train=v["train"],
                             test_expect=round(0.1 * v["n"]), val_expect=round(0.1 * v["n"])) for t, v in tier_info.items()}
    tot = {s: len(sp_rows[s]) for s in sp_rows}
    ac2 = dict(per_tier=ac2_rows, totals=tot,
               **{"pass": bool(all(v["test"] == v["test_expect"] and v["val"] == v["val_expect"] for v in ac2_rows.values())
                               and 101 <= tot["test"] <= 102 and 101 <= tot["val"] <= 102 and 810 <= tot["train"] <= 812)})
    print("AC-S1-2", json.dumps(ac2))

    # ---- check 3: recompute gamma_rel for 5 structures from the relaxation energies --------------------------------
    from ase.io import read  # noqa: E402

    srows = pc.read_all_summary_rows(str(src / "relax" / "out_asym"))
    clean = pc.find_clean_rows(srows)
    assert len(clean) == 1, f"clean rows: {len(clean)} found"
    E_clean = float(clean[0]["energy_eV"])
    by_mid = {}
    for r in srows:
        if r.get("src") and pc.is_converged(r):
            by_mid.setdefault(pc.material_id_from_src(r["src"]), []).append(r)
    ids_sorted = sorted(rel_by_id)
    pick = random.Random(7).sample(ids_sorted, 5)
    recs = []
    for mid in pick:
        cand = by_mid[mid]
        assert len(cand) == 1, (mid, len(cand))
        a = read(resolve(cand[0]["relaxed_cif"]))
        A = pc.compute_area(a)
        gr = pc.gamma_rel(float(cand[0]["energy_eV"]), len(a), E_clean, A)
        recs.append(dict(material_id=mid, N=len(a), gamma_rel_recomputed=gr, gamma_rel_csv=rel_by_id[mid], abs_diff=abs(gr - rel_by_id[mid])))
    ac3 = dict(E_clean=E_clean, picks=recs, max_abs_diff=max(r["abs_diff"] for r in recs))
    ac3["pass"] = bool(ac3["max_abs_diff"] < 1e-6)
    print("AC-S1-3", json.dumps(ac3))

    # ---- 5. num-atoms distribution keys ----------------------------------------------------------
    cn_train = Counter(r["_N"] for r in sp_rows["train"])
    tot_tr = sum(cn_train.values())
    ent_v3 = [(cn_train[n] / tot_tr, n) for n in sorted(cn_train)]
    ent_aux = [(P52, 52)] + [(p * 0.75, n) for p, n in ent_v3]
    blocks = (
        "    # New train set of bulk-fixed v3 (V3/data/csv/train.csv): probabilities from the N counts.\n"
        "    # Source: split_summary.csv of this run (generated by s1_build.py). 'surface' = N-32 (number of MASTER atoms).\n"
        + dict_block(KEY_V3, ent_v3)
        + "    # Auxiliary arm: p(52)=0.25, N=53-59 are the p of the key above times 0.75 (sum 1).\n"
        + dict_block(KEY_AUX, ent_aux)
    )
    dist_py = wt / "mattergen" / "common" / "data" / "num_atoms_distribution.py"
    add_keys_to_distribution_file(dist_py, blocks, [KEY_V3, KEY_AUX])
    print(f"appended keys to num_atoms_distribution.py: {KEY_V3} {[(round(p, 6), n) for p, n in ent_v3]}")
    print(f"  {KEY_AUX}: sum(p)={sum(p for p, _ in ent_aux)!r}")

    # ---- 6. append to constants.json ---------------------------------------------------
    gtr = np.array([r["surface_energy_J_m2"] for r in sp_rows["train"]])
    tj = json.load(open(src / "results" / "targets.json"))
    consts.update(
        aux_q01=float(np.quantile(gtr, 0.01)),
        gamma_abs_quantiles_all=dict(q1=q1, q2=q2),
        n_train=len(sp_rows["train"]), n_val=len(sp_rows["val"]), n_test=len(sp_rows["test"]),
        train_N_counts={str(n): cn_train[n] for n in sorted(cn_train)},
        train_gamma_abs_mean=float(gtr.mean()),
        expected_global_step=750 * math.ceil(math.ceil(len(sp_rows["train"]) / 16) / 4),
        targets_gamma_rel=dict(t_1=tj["t_1"], t_m=T_M_GAMMA_REL, t_3=tj["t_3"]),
        targets_gamma_abs=dict(t_1=tj["t_1"] + gcs, t_m=T_M_GAMMA_REL + gcs, t_3=tj["t_3"] + gcs),
        aux_t1=tj["t_1"] + gcs,
        num_atoms_keys=dict(V3=KEY_V3, V3_N52AUX=KEY_AUX),
        s1_date=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    tmp = f_const.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(consts, indent=1, ensure_ascii=False))
    tmp.replace(f_const)
    (run / "results" / "s1_ac.json").write_text(json.dumps(dict(AC_S1_1=ac1, AC_S1_2=ac2, AC_S1_3=ac3), indent=1, ensure_ascii=False))
    print("CONSTANTS_ADDED", json.dumps({k: consts[k] for k in ("aux_q01", "aux_t1", "n_train", "expected_global_step", "targets_gamma_abs", "train_gamma_abs_mean")}))
    allpass = ac1["pass"] and ac2["pass"] and ac3["pass"]
    print(f"S1_DONE all_pass={allpass} sec={time.time() - t0:.1f}")
    return 0 if allpass else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(2)
