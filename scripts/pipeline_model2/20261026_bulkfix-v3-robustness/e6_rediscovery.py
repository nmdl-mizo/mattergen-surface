#!/usr/bin/env python
"""e6_rediscovery.py — 設計図72 §3-6 再発見の記述統計（判定に使わない）→ EV/results/rediscovery.csv（縦持ち）。

1. 標本水準: 腕×match_split の件数。分母＝n_unmatched_post=0 の非 broken_post 件数（unassignable と broken_post は分母に入れず別行で件数だけ記す）。
2. 配置水準: split ごとの被覆率 c_split ＝ 再発見された distinct key_post 数 ÷ その split の key 解決可能な（n_unmatched=0 の）distinct key_post 数。
   再発見 ＝ 生成物（全腕・非 broken_post・n_unmatched_post=0）の key_post が、その split の key 集合に入っていること。
3. R = c_test / c_train と 95% CI（標本を復元抽出するブートストラップ 10,000 回・default_rng(0)）。
4. 偶然水準: 全腕の resolved 標本が各 split に落ちた割合と、split の key 数シェア。
5. 「key_pre ∉ train の key_post 集合 かつ key_post ∈ test」の件数（生成直後の時点で未学習の配置を出した件数。n_unmatched_pre=0 の標本のみ）。
言い回しの条件は設計図72 §9-5（再発見は新規配置の発見ではない。novel は列挙空間の外に限定）。使い方（mace-mh env・CPU）:
  python e6_rediscovery.py [--eval <eval_samples.csv>] [--ref-dir <dir>] [--out <csv>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e_common as ec  # noqa: E402
from e4_judge import read_eval  # noqa: E402

SPLITS = ("train", "val", "test")


def coverage(keys_gen: pd.Series, key_sets: dict) -> dict:
    kg = set(keys_gen)
    return {s: (len(kg & key_sets[s]), len(key_sets[s])) for s in SPLITS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=f"{ec.EV}/results/eval_samples.csv")
    ap.add_argument("--ref-dir", default=f"{ec.EV}/results")
    ap.add_argument("--out", default=f"{ec.EV}/results/rediscovery.csv")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        ec.fatal(f"{out} が既に存在（上書き禁止）")
    d = read_eval(args.eval)
    ref = Path(args.ref_dir)
    sk = pd.read_csv(ref / "split_keys.csv", keep_default_na=False)
    key_sets = {s: set(sk.loc[(sk["split"] == s) & (sk["n_unmatched"] == 0), "key_post"]) for s in SPLITS}
    rows = []

    def add(level, arm, split, metric, value, num=None, den=None, lo=None, hi=None, note=""):
        rows.append(dict(level=level, arm=arm, split=split, metric=metric, value=value, num=num, den=den, ci_lo=lo, ci_hi=hi, note=note))

    res = d[(~d["broken_post"]) & (d["n_unmatched_post"] == 0)].copy()      # resolved（分母）
    cats = ["train", "val", "test", "multi_split", "enum_other", "novel"]
    # --- 1. 標本水準 ---
    for arm in list(ec.ARMS) + ["all"]:
        a = d if arm == "all" else d[d["arm"] == arm]
        r = res if arm == "all" else res[res["arm"] == arm]
        den = len(r)
        add("sample", arm, "", "n_arm", len(a))
        add("sample", arm, "", "n_broken_post", int(a["broken_post"].sum()))
        add("sample", arm, "", "n_unassignable", int((a["match_split"] == "unassignable").sum()))
        add("sample", arm, "", "n_resolved(denominator)", den)
        for c in cats:
            n = int((r["match_split"] == c).sum())
            add("sample", arm, c, "count_share", n / den if den else np.nan, n, den)
    # --- 2・3. 配置水準 ---
    rng = np.random.default_rng(0)
    for arm in list(ec.ARMS) + ["all"]:
        r = res if arm == "all" else res[res["arm"] == arm]
        cov = coverage(r["key_post"], key_sets)
        for s in SPLITS:
            n, m = cov[s]
            add("config", arm, s, "c_split", n / m if m else np.nan, n, m, note="distinct key_post（再発見）÷ split の key 解決可能な distinct key_post")
        if arm in ("all",) + ec.ARMS_L:
            keys = r["key_post"].to_numpy()
            Rs = []
            for _ in range(args.n_boot):
                kb = pd.unique(keys[rng.integers(0, len(keys), len(keys))]) if len(keys) else []
                kb = set(kb)
                ctr = len(kb & key_sets["train"]) / len(key_sets["train"])
                cte = len(kb & key_sets["test"]) / len(key_sets["test"])
                Rs.append(cte / ctr if ctr > 0 else np.nan)
            ctr, cte = cov["train"][0] / cov["train"][1], cov["test"][0] / cov["test"][1]
            add("config", arm, "test/train", "R", cte / ctr if ctr > 0 else np.nan, None, None,
                float(np.nanquantile(Rs, 0.025)) if np.isfinite(Rs).any() else np.nan, float(np.nanquantile(Rs, 0.975)) if np.isfinite(Rs).any() else np.nan,
                note="R = c_test / c_train。標本の復元抽出ブートストラップ 95% CI")
    # --- 4. 偶然水準 ---
    tot_keys = sum(len(key_sets[s]) for s in SPLITS)
    for s in SPLITS:
        n = int((res["match_split"] == s).sum())
        add("chance", "all", s, "sample_share_in_split", n / len(res) if len(res) else np.nan, n, len(res))
        add("chance", "all", s, "key_count_share", len(key_sets[s]) / tot_keys, len(key_sets[s]), tot_keys)
    # --- 5. 生成直後に未学習の配置で、緩和後 test に入ったもの ---
    ok = (~d["broken_post"]) & (pd.to_numeric(d["n_unmatched_pre"], errors="coerce") == 0) & (d["n_unmatched_post"] == 0)
    m = ok & (~d["key_pre"].isin(key_sets["train"])) & d["key_post"].isin(key_sets["test"])
    for arm in list(ec.ARMS) + ["all"]:
        mm = m if arm == "all" else m & (d["arm"] == arm)
        add("pre_unseen", arm, "test", "n(key_pre∉train かつ key_post∈test)", int(mm.sum()), int(mm.sum()), int(ok.sum() if arm == "all" else (ok & (d["arm"] == arm)).sum()))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"rediscovery.csv: {len(rows)} 行 -> {out}")
    allcov = coverage(res["key_post"], key_sets)
    print("c_split(all): " + "  ".join(f"{s}={allcov[s][0]}/{allcov[s][1]}" for s in SPLITS))
    print("E6_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
