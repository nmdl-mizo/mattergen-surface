#!/usr/bin/env python
"""e3_refs.py — 設計図72 §3-3 参照表（split_keys・enum_keys_post・attractors_v3）と AC-E0c の witness。S4（学習）の完了を待たず先行できる（CPU）。

サブコマンド:
  build    EV/results/{split_keys,enum_keys_post,attractors_v3}.csv を作る（既存なら FATAL。上書き禁止）。AC-E0b の数値を標準出力へ。
  witness  AC-E0c: 新 train の緩和済み CIF 20 件の MASTER に σ=0.05 Å の正規ノイズ → match_split=train が 20/20 か（CAL:435-444 の NZ と同じ構成）。
           同じ 20 件を列挙 key（SRC/results/key2gamma.csv の key で作った train の key 集合）で分類した場合の train 件数を併記。生出力 EV/logs/witness_matchsplit.txt。

配置の署名は SRC/scripts/topology_key24.py（SiteModel.assign。SRC/scripts/a4_build.py:219-225・444-447 と同じ手順: 清浄スラブの緩和済み構造 + topology_meta.json の ad_z）。
key_post = 緩和後の構造に対する key。split の key 集合は n_unmatched=0 の行だけで作る。使い方（mace-mh env・CPU）: python e3_refs.py build | witness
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
            ec.fatal(f"{p} が既に存在（上書き禁止）")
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
                ec.fatal(f"{r['material_id']}: CIF の原子数 {len(a)} != surface_role の長さ {r['N']}")
            res = model.assign(a)
            sk.append(dict(material_id=r["material_id"], split=split, key_post=res["key"], n_unmatched=int(res["n_unmatched"])))
    sk = pd.DataFrame(sk, columns=["material_id", "split", "key_post", "n_unmatched"])
    if sk["material_id"].duplicated().any():
        ec.fatal("split をまたいで material_id が重複している")
    print(f"split_keys: {len(sk)} 行 ({time.time() - t0:.0f}s)")

    # --- enum_keys_post（SRC/relax/out_asym の converged 構造。c3_aggregate.py:267-278 の参照集合と同じ） ---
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
    print(f"enum_keys_post: {len(ek)} 行（converged）({time.time() - t0:.0f}s)")

    # --- attractors_v3（新 train: N 別の min_gamma と clean） ---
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
        ec.fatal(f"新 train に key={CLEAN_KEY}（N=56・n_unmatched=0）の構造が {len(clean_rows)} 件（期待 1）: {clean_rows}")
    att.append(dict(N_slab=56, material_id=clean_rows[0], role="clean", key_post=CLEAN_KEY, n_unmatched=0))
    att = pd.DataFrame(att, columns=["N_slab", "material_id", "role", "key_post", "n_unmatched"])

    res_dir.mkdir(parents=True, exist_ok=True)
    sk.to_csv(outs["split_keys.csv"], index=False)
    ek.to_csv(outs["enum_keys_post.csv"], index=False)
    att.to_csv(outs["attractors_v3.csv"], index=False)

    # --- AC-E0b の数値 ---
    print("=== AC-E0b 参照表")
    print(f"split_keys.csv 行数 = {len(sk)}（期待 1,014）")
    tot0 = 0
    for s in ("train", "val", "test"):
        d = sk[sk["split"] == s]
        z = int((d["n_unmatched"] == 0).sum())
        tot0 += z
        print(f"  {s}: 行 {len(d)}  n_unmatched=0: {z}  n_unmatched>0: {len(d) - z}  distinct key(n_unmatched=0): {d.loc[d['n_unmatched'] == 0, 'key_post'].nunique()}")
    print(f"  n_unmatched=0 の合計 = {tot0}/{len(sk)}（審査者の推測 約 830）")
    ks = {s: set(sk.loc[(sk["split"] == s) & (sk["n_unmatched"] == 0), "key_post"]) for s in ("train", "val", "test")}
    shared = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared[f"{a}&{b}"] = len(ks[a] & ks[b])
    allsh = ks["train"] & ks["val"] & ks["test"]
    multi = {k for k in set().union(*ks.values()) if sum(k in ks[s] for s in ks) >= 2}
    print(f"  分割をまたぐ共有 key（distinct）: 対ごと={shared} 3 者共通={len(allsh)} 2 者以上に属する key の総数={len(multi)}（期待: 数件）")
    print(f"enum_keys_post.csv 行数 = {len(ek)}  n_unmatched=0: {int((ek['n_unmatched'] == 0).sum())}  distinct key: {ek.loc[ek['n_unmatched'] == 0, 'key_post'].nunique()}")
    print(f"attractors_v3.csv 行数 = {len(att)}（min_gamma {int((att['role'] == 'min_gamma').sum())} + clean 1）  n_unmatched>0 の行: {int((att['n_unmatched'] > 0).sum())}")
    print(att.to_string(index=False))
    print(f"E3_REFS_BUILD_DONE ({time.time() - t0:.0f}s)")


def cmd_witness(args):
    """AC-E0c。生出力は呼び出し側（sbatch の stdout）または --log へ。"""
    t0 = time.time()
    key_sets, enum_set, att_keys, sk = ec.load_ref_tables()
    model, _rows, _crow = ec.make_site_model()
    train = ec.read_split("train")
    skt = sk[sk["split"] == "train"].set_index("material_id")
    shared = set().union(*[key_sets[a] & key_sets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))])
    # 候補: n_unmatched=0 かつ key が他の split と共有されていない train 構造（そうでない構造は規則上 train にも unassignable/multi_split にもなりうるので mechanism の検査から除く）
    cand = [r for r in train if skt.loc[r["material_id"], "n_unmatched"] == 0 and skt.loc[r["material_id"], "key_post"] not in shared]
    n_excl = len(train) - len(cand)
    rng = np.random.default_rng(args.seed)
    pick = [cand[i] for i in rng.permutation(len(cand))[: args.n]]

    # 列挙 key（r0 方式）: SRC/results/key2gamma.csv の key で作った「train の key 集合」。material_id が key2gamma に無ければ集合に入れない。
    k2g = pd.read_csv(ec.resolve(f"{ec.SRC}/results/key2gamma.csv"), keep_default_na=False)
    enum_key_of = dict(zip(k2g["material_id"], k2g["key"]))
    train_enum_keys = {enum_key_of[r["material_id"]] for r in train if r["material_id"] in enum_key_of}
    n_missing = sum(1 for r in train if r["material_id"] not in enum_key_of)

    lines = []

    def w(s=""):
        print(s)
        lines.append(s)

    w(f"# AC-E0c witness {time.strftime('%F %T')} seed={args.seed} sigma={args.sigma} Å n={args.n}")
    w(f"候補: 新 train {len(train)} 件のうち n_unmatched=0 かつ key が他 split と共有されない {len(cand)} 件（除外 {n_excl} 件。共有 key={len(shared)}）。そこから default_rng({args.seed}).permutation の先頭 {args.n} 件")
    w(f"列挙 key 方式: key2gamma.csv の key で作った train の key 集合 = {len(train_enum_keys)} 個（新 train のうち key2gamma に material_id が無い {n_missing} 件）")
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
        w(f"  {r['material_id']} N={r['N']} n_unmatched={res['n_unmatched']} match_split(新・緩和後 key)={ms}  列挙 key 方式={ms_enum}")
    w(f"AC-E0c: match_split=train は {n_train_new}/{len(pick)}（期待 20/20）")
    w(f"        同じ {len(pick)} 件を列挙 key 方式で分類した train 件数 = {n_train_enum}/{len(pick)}（r0 方式の落ちる側の記録。見込み ≈ 8/20）")
    w(f"        判定: {'PASS' if n_train_new == len(pick) else 'FAIL'}")
    w(f"E3_REFS_WITNESS_DONE ({time.time() - t0:.0f}s)")
    if args.log:
        p = Path(args.log)
        if p.exists():
            ec.fatal(f"{p} が既に存在（上書き禁止）")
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
