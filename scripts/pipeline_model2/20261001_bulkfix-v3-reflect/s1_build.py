#!/usr/bin/env python
"""設計図71 §3-1b 段S1: 新ラベル（欠陥側上面の絶対値）と独立テスト分割、原子数分布キーの追加。

1. SRC/data/csv/{train,val}.csv を結合（1,014 行・material_id 重複 0 を assert）。test.csv（val の複写）は使わない。
2. gamma_abs = surface_energy_J_m2（γ_rel）+ gamma_clean_sym（V3/results/constants.json）。列名は surface_energy_J_m2 のまま。
3. gamma_abs の三分位（numpy.quantile(..., [1/3, 2/3])。層 = (g>=q1)+(g>=q2)）で 3 層に分け、各層を random.Random(42).shuffle
   （【実装者判断】層ごとに新しい Random(42) を作って各層を shuffle。入力順は train.csv→val.csv のファイル順）、
   層ごとに test=round(0.1*n_s)、val=round(0.1*n_s)、残りを train。
4. 出力 V3/data/csv/{train,val,test}.csv（元と同じ4列）、V3/results/split_summary.csv。
5. 新 train の N 件数から p=count/Σcount を作り、WT/mattergen/common/data/num_atoms_distribution.py の NUM_ATOMS_DISTRIBUTIONS に
   キー MIYAMOTO_SF_PT110_CELL24_V3 と MIYAMOTO_SF_PT110_CELL24_V3_N52AUX（p(52)=0.25、53〜59 は V3 の p×0.75）を**追加**する
   （既存行は無改変・追記のみ。形式は MIYAMOTO_SF_PT110_CELL23_93 と同じ {'p','n','surface'}。surface = N-32（MASTER 数）は【実装者判断】）。
6. constants.json に split 由来の値（aux_q01 ほか）と生成目標（絶対値）を追記する。
AC-S1-1〜3 を実測して V3/results/s1_ac.json と標準出力へ。AC-S1-4（from_num_atoms_distribution の頻度）は torch が要るので
別スクリプト s1_check_numatoms.py（GPU ノード）で行う。

使い方（mace-mh の python・nfsxx-in の hx17-22）:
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
KEY_V3 = "MIYAMOTO_SF_PT110_CELL24_V3"
KEY_AUX = "MIYAMOTO_SF_PT110_CELL24_V3_N52AUX"
N_FIXED = 32
P52 = 0.25
T_M_GAMMA_REL = 0.66663091  # 設計図71 §3-5 の記載値（γ_rel）。targets.json の t_1・t_3 と並べて絶対値化する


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
    """既存行は変えず、辞書の閉じ括弧の直前に blocks を挿入する（追記のみ）。"""
    txt = path.read_text()
    for k in keys:
        if f'"{k}"' in txt:
            raise SystemExit(f"FATAL: {path} に既に {k} がある（二重追加禁止）")
    assert txt.endswith("\n}\n"), "num_atoms_distribution.py の末尾が想定外（辞書の閉じ括弧）"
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
    consts = json.loads(f_const.read_text())  # 無ければ FileNotFoundError（S0 未完了）
    gcs = float(consts["gamma_clean_sym"])
    out_csv = run / "data" / "csv"
    out_csv.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "test"):
        if (out_csv / f"{sp}.csv").exists():
            print(f"FATAL: {out_csv / sp}.csv が既に存在（上書き禁止）", file=sys.stderr)
            return 2
    if "aux_q01" in consts:
        print("FATAL: constants.json に aux_q01 が既にある（S1 の再実行禁止）", file=sys.stderr)
        return 2

    # ---- 1. 結合 -----------------------------------------------------------------
    rows = read_rows(src / "data" / "csv" / "train.csv") + read_rows(src / "data" / "csv" / "val.csv")
    ids = [r["material_id"] for r in rows]
    assert len(rows) == 1014, len(rows)
    assert len(set(ids)) == len(ids), "material_id に重複"
    for r in rows:
        r["_rel"] = float(r["surface_energy_J_m2"])
        r["_abs"] = r["_rel"] + gcs
        r["_N"] = n_atoms_of(r)
    g = np.array([r["_abs"] for r in rows])
    q1, q2 = (float(x) for x in np.quantile(g, [1 / 3, 2 / 3]))
    tier = [int(r["_abs"] >= q1) + int(r["_abs"] >= q2) for r in rows]
    print(f"gamma_clean_sym={gcs!r} quantiles q1={q1!r} q2={q2!r} tier_counts={Counter(tier)}")

    # ---- 3. 分割 -----------------------------------------------------------------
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

    # ---- 2./4. 書き出し ------------------------------------------------------------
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

    # ---- AC-S1-1（書き出した CSV を読み直して検査）---------------------------------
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

    # ---- AC-S1-3: 5 構造で γ_rel を緩和エネルギーから再計算 --------------------------------
    from ase.io import read  # noqa: E402

    srows = pc.read_all_summary_rows(str(src / "relax" / "out_asym"))
    clean = pc.find_clean_rows(srows)
    assert len(clean) == 1, f"清浄行が {len(clean)} 件"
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

    # ---- 5. 原子数分布キー ----------------------------------------------------------
    cn_train = Counter(r["_N"] for r in sp_rows["train"])
    tot_tr = sum(cn_train.values())
    ent_v3 = [(cn_train[n] / tot_tr, n) for n in sorted(cn_train)]
    ent_aux = [(P52, 52)] + [(p * 0.75, n) for p, n in ent_v3]
    blocks = (
        "    # 設計図71（2026-10-01）: バルク固定 v3 の新 train（V3/data/csv/train.csv）の N 件数から確率化。\n"
        "    # 出典: fcc-surface/runs/20261001_bulkfix-v3-reflect/results/split_summary.csv（s1_build.py が生成）。'surface' = N-32（MASTER 数）。\n"
        + dict_block(KEY_V3, ent_v3)
        + "    # 設計図71 §3-7: 補助の腕 S6。p(52)=0.25、N=53〜59 は上のキーの p に 0.75 を掛けた値（合計 1）。\n"
        + dict_block(KEY_AUX, ent_aux)
    )
    dist_py = wt / "mattergen" / "common" / "data" / "num_atoms_distribution.py"
    add_keys_to_distribution_file(dist_py, blocks, [KEY_V3, KEY_AUX])
    print(f"num_atoms_distribution.py にキー追記: {KEY_V3} {[(round(p, 6), n) for p, n in ent_v3]}")
    print(f"  {KEY_AUX}: sum(p)={sum(p for p, _ in ent_aux)!r}")

    # ---- 6. constants.json 追記 ---------------------------------------------------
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
