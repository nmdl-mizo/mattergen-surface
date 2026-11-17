#!/usr/bin/env python
"""設計図71 r3 段S1（再実行）: ラベル定数を gamma_top_asym（label_offset）に差し替えた新ラベルと分割。

s1_build.py（r2・gamma_clean_sym）は変更せず、同じ手順を新定数で実行する別スクリプト。
- 入力・分割規則は s1_build.py と同じ（train.csv→val.csv の順に結合、gamma の三分位 (g>=q1)+(g>=q2)、層ごとに random.Random(42) で shuffle、
  test=val=round(0.1 n_s)）。ラベル = γ_rel + label_offset（label_offset = constants.json の gamma_top_asym）。
- 出力: V3/data/csv_top/{train,val,test}.csv（既存の V3/data/csv/ は読むだけ）、V3/results/split_summary_top.csv、s1_top_ac.json。
- constants.json に追加（既存キーは消さない）: label_offset_key="gamma_top_asym"、label_offset、aux_q01_top（新 train の gamma の 1 パーセンタイル）、
  aux_t1_top、targets_abs_top{t_1,t_m,t_3}、n_train_top、train_gamma_top_mean。`label_offset` が既にあれば停止（再実行禁止）。
- AC-S1-1（全行で label - γ_rel(元) - label_offset の最大絶対値 < 1e-9、1,014 件、重複 0）、AC-S1-R3（csv_top の各 split の material_id 集合が
  csv/ の同じ split と完全一致）。WT の num_atoms_distribution.py は触らない（N 件数は同一 id 集合なので r2 のキーのまま有効。R3 が保証）。
AC-S1-4（torch が要る）は tests の test_ac_s1_4_numatoms_key_matches_train を V3_CSV_DIR=csv_top で GPU ノードで実行する（s1_top_check.sbatch）。
使い方（mace-mh の python・hx17-22）: python s1_build_top.py --run <V3> --src <SRC>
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
        print("FATAL: constants.json に label_offset が既にある（再実行禁止）", file=sys.stderr)
        return 2
    off = float(consts["gamma_top_asym"])  # KeyError で停止（C1）
    out = run / "data" / "csv_top"
    out.mkdir(parents=True, exist_ok=True)
    for s in ("train", "val", "test"):
        if (out / f"{s}.csv").exists():
            print(f"FATAL: {out / s}.csv が既に存在（上書き禁止）", file=sys.stderr)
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

    # AC-S1-1（書き出した CSV を読み直す）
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
    # AC-S1-R3: csv/ の同じ split と material_id 集合が完全一致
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
