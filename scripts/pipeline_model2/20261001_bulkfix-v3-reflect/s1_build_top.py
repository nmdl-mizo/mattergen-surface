#!/usr/bin/env python
"""Stage S1 (re-run): new label and split with the label constant replaced by gamma_top_asym (label_offset).

A separate script that runs the same procedure as s1_build.py (r2, gamma_clean_sym), which is left unchanged, with the new constant.
- Inputs and split rule are the same as in s1_build.py (concatenate train.csv then val.csv, gamma terciles (g>=q1)+(g>=q2), shuffle each stratum with random.Random(42),
  test=val=round(0.1 n_s)). Label = gamma_rel + label_offset (label_offset = gamma_top_asym in constants.json).
- Output: V3/data/csv_top/{train,val,test}.csv (the existing V3/data/csv/ is only read), V3/results/split_summary_top.csv, s1_top_ac.json.
- Added to constants.json (existing keys are not deleted): label_offset_key="gamma_top_asym", label_offset, aux_q01_top (1st percentile of gamma in the new train set),
  aux_t1_top, targets_abs_top{t_1,t_m,t_3}, n_train_top, train_gamma_top_mean. Stops if `label_offset` already exists (no re-run).
- Check 1 (for all rows the maximum absolute value of label - gamma_rel(original) - label_offset < 1e-9, 1,014 rows, no duplicates) and check R3 (the material_id set of each split in csv_top
  is exactly equal to that of the same split in csv/). num_atoms_distribution.py of WT is not touched (the N counts come from the same id set, so the r2 keys stay valid; guaranteed by R3).
The numatoms-key check (needs torch) runs test_ac_s1_4_numatoms_key_matches_train of the tests with V3_CSV_DIR=csv_top on a GPU node (s1_top_check.sbatch).
Usage (python of mace-mh, on a CPU cluster node): python s1_build_top.py --run <V3> --src <SRC>
"""
from __future__ import annotations

import argparse, csv, json, random, sys, time, traceback
from pathlib import Path

sys.dont_write_bytecode = True
csv.field_size_limit(sys.maxsize)
import numpy as np  # noqa: E402

COLS = ["material_id", "surface_energy_J_m2", "surface_role", "cif"]


def read_rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--src", required=True)
    a = ap.parse_args()
    run, src = Path(a.run), Path(a.src)
    fc = run / "results" / "constants.json"
    consts = json.loads(fc.read_text())
    if "label_offset" in consts:
        print("FATAL: constants.json already has label_offset (re-running is forbidden)", file=sys.stderr)
        return 2
    off = float(consts["gamma_top_asym"])  # stops with KeyError if absent
    out = run / "data" / "csv_top"
    out.mkdir(parents=True, exist_ok=True)
    for s in ("train", "val", "test"):
        if (out / f"{s}.csv").exists():
            print(f"FATAL: {out / s}.csv already exists (overwriting is forbidden)", file=sys.stderr)
            return 2
    rows = read_rows(src / "data/csv/train.csv") + read_rows(src / "data/csv/val.csv")
    assert len(rows) == 1014 and len({r["material_id"] for r in rows}) == 1014
    for r in rows:
        r["_rel"] = float(r["surface_energy_J_m2"])
        r["_g"] = r["_rel"] + off
        r["_N"] = len(json.loads(r["surface_role"]))
    g = np.array([r["_g"] for r in rows])
    q1, q2 = (float(x) for x in np.quantile(g, [1 / 3, 2 / 3]))
    tier = [int(r["_g"] >= q1) + int(r["_g"] >= q2) for r in rows]
    split_of, info = {}, {}
    for t in (0, 1, 2):
        m = [r for r, tt in zip(rows, tier) if tt == t]
        random.Random(42).shuffle(m)
        n = len(m); nt = nv = round(0.1 * n)
        for r in m[:nt]: split_of[r["material_id"]] = "test"
        for r in m[nt:nt + nv]: split_of[r["material_id"]] = "val"
        for r in m[nt + nv:]: split_of[r["material_id"]] = "train"
        info[t] = dict(n=n, test=nt, val=nv, train=n - nt - nv)
    sp = {s: [] for s in ("train", "val", "test")}
    for r, tt in zip(rows, tier):
        sp[split_of[r["material_id"]]].append(dict(material_id=r["material_id"], surface_energy_J_m2=r["_g"],
                                                   surface_role=r["surface_role"], cif=r["cif"], _tier=tt, _N=r["_N"]))
    for s, v in sp.items():
        with open(out / f"{s}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            for r in v:
                w.writerow({k: r[k] for k in COLS})
    ns = list(range(53, 60))
    with open(run / "results" / "split_summary_top.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "tier", "n"] + [f"N{n}" for n in ns] + ["gamma_top_min", "gamma_top_median", "gamma_top_max"])
        for s in ("train", "val", "test"):
            for t in (0, 1, 2, "all"):
                sel = [r for r in sp[s] if t == "all" or r["_tier"] == t]
                gg = np.array([r["surface_energy_J_m2"] for r in sel])
                w.writerow([s, t, len(sel)] + [sum(r["_N"] == n for r in sel) for n in ns] +
                           [repr(float(gg.min())), repr(float(np.median(gg))), repr(float(gg.max()))])

    # Check 1 (re-read the written CSVs)
    rel = {r["material_id"]: r["_rel"] for r in rows}
    md, ids = 0.0, {}
    for s in sp:
        back = read_rows(out / f"{s}.csv")
        ids[s] = {b["material_id"] for b in back}
        assert len(ids[s]) == len(back)
        for b in back:
            md = max(md, abs(float(b["surface_energy_J_m2"]) - rel[b["material_id"]] - off))
    allids = ids["train"] | ids["val"] | ids["test"]
    ac1 = dict(n_by_split={s: len(v) for s, v in sp.items()}, n_union=len(allids), label_offset=off, max_abs_diff=md,
               intersections=[len(ids["train"] & ids["val"]), len(ids["train"] & ids["test"]), len(ids["val"] & ids["test"])])
    ac1["pass"] = bool(md < 1e-9 and len(allids) == 1014 and ac1["intersections"] == [0, 0, 0])
    # Check R3: the material_id set equals that of the same split in csv/
    r3 = {}
    for s in sp:
        old = {b["material_id"] for b in read_rows(run / "data" / "csv" / f"{s}.csv")}
        r3[s] = dict(n_old=len(old), n_top=len(ids[s]), identical=old == ids[s])
    r3["pass"] = all(v["identical"] for v in r3.values())
    print("AC-S1-1", json.dumps(ac1)); print("AC-S1-R3", json.dumps(r3))
    print(f"tiers q1={q1!r} q2={q2!r} {info}")

    gtr = np.array([r["surface_energy_J_m2"] for r in sp["train"]])
    tg = consts["targets_gamma_rel"]
    consts.update(
        label_offset_key="gamma_top_asym", label_offset=off,
        aux_q01_top=float(np.quantile(gtr, 0.01)),
        aux_t1_top=tg["t_1"] + off,
        targets_abs_top=dict(t_1=tg["t_1"] + off, t_m=tg["t_m"] + off, t_3=tg["t_3"] + off),
        n_train_top=len(sp["train"]), train_gamma_top_mean=float(gtr.mean()),
        gamma_top_quantiles_all=dict(q1=q1, q2=q2), s1_top_date=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    tmp = fc.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(consts, indent=1, ensure_ascii=False))
    tmp.replace(fc)
    (run / "results" / "s1_top_ac.json").write_text(json.dumps(dict(AC_S1_1=ac1, AC_S1_R3=r3), indent=1, ensure_ascii=False))
    print("CONSTANTS_ADDED", json.dumps({k: consts[k] for k in ("label_offset_key", "label_offset", "aux_q01_top", "aux_t1_top", "targets_abs_top", "n_train_top", "train_gamma_top_mean")}))
    ok = ac1["pass"] and r3["pass"]
    print(f"S1_TOP_DONE all_pass={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(2)
