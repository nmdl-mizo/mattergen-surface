#!/usr/bin/env python
"""e6_rediscovery.py - descriptive statistics of rediscovery (not used for verdicts) -> EV/results/rediscovery.csv (long format).

1. Sample level: counts per arm x match_split. Denominator = number of non-broken_post samples with n_unmatched_post=0 (unassignable and broken_post are not in the denominator; only their counts are given in separate rows).
2. Configuration level: coverage c_split per split = number of rediscovered distinct key_post / number of distinct key_post of that split whose key is resolvable (n_unmatched=0).
   Rediscovered = the key_post of a generated structure (all arms, non-broken_post, n_unmatched_post=0) is in the key set of that split.
3. R = c_test / c_train and its 95% CI (bootstrap with 10,000 resamplings of the samples with replacement, default_rng(0)).
4. Chance level: the fraction of resolved samples of all arms that fall into each split, and the key-count share of each split.
5. Number of "key_pre not in the key_post set of train and key_post in test" (configurations that were unseen in training right after generation; only samples with n_unmatched_pre=0).
Condition for the wording: rediscovery is not the discovery of a new configuration; novel is limited to outside the enumerated space. Usage (mace-mh env, CPU):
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
        ec.fatal(f"{out} already exists (overwriting is forbidden)")
    d = read_eval(args.eval)
    ref = Path(args.ref_dir)
    sk = pd.read_csv(ref / "split_keys.csv", keep_default_na=False)
    key_sets = {s: set(sk.loc[(sk["split"] == s) & (sk["n_unmatched"] == 0), "key_post"]) for s in SPLITS}
    rows = []

    def add(level, arm, split, metric, value, num=None, den=None, lo=None, hi=None, note=""):
        rows.append(dict(level=level, arm=arm, split=split, metric=metric, value=value, num=num, den=den, ci_lo=lo, ci_hi=hi, note=note))

    res = d[(~d["broken_post"]) & (d["n_unmatched_post"] == 0)].copy()      # resolved (denominator)
    cats = ["train", "val", "test", "multi_split", "enum_other", "novel"]
    # --- 1. sample level ---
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
    # --- 2, 3. configuration level ---
    rng = np.random.default_rng(0)
    for arm in list(ec.ARMS) + ["all"]:
        r = res if arm == "all" else res[res["arm"] == arm]
        cov = coverage(r["key_post"], key_sets)
        for s in SPLITS:
            n, m = cov[s]
            add("config", arm, s, "c_split", n / m if m else np.nan, n, m, note="distinct key_post (rediscovered) / distinct key_post of the split whose key is resolvable")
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
                note="R = c_test / c_train. Bootstrap 95% CI by resampling the sample with replacement")
    # --- 4. chance level ---
    tot_keys = sum(len(key_sets[s]) for s in SPLITS)
    for s in SPLITS:
        n = int((res["match_split"] == s).sum())
        add("chance", "all", s, "sample_share_in_split", n / len(res) if len(res) else np.nan, n, len(res))
        add("chance", "all", s, "key_count_share", len(key_sets[s]) / tot_keys, len(key_sets[s]), tot_keys)
    # --- 5. generated structures unseen in training that land in test after relaxation ---
    ok = (~d["broken_post"]) & (pd.to_numeric(d["n_unmatched_pre"], errors="coerce") == 0) & (d["n_unmatched_post"] == 0)
    m = ok & (~d["key_pre"].isin(key_sets["train"])) & d["key_post"].isin(key_sets["test"])
    for arm in list(ec.ARMS) + ["all"]:
        mm = m if arm == "all" else m & (d["arm"] == arm)
        add("pre_unseen", arm, "test", "n(key_pre∉train and key_post∈test)", int(mm.sum()), int(mm.sum()), int(ok.sum() if arm == "all" else (ok & (d["arm"] == arm)).sum()))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"rediscovery.csv: {len(rows)} rows -> {out}")
    allcov = coverage(res["key_post"], key_sets)
    print("c_split(all): " + "  ".join(f"{s}={allcov[s][0]}/{allcov[s][1]}" for s in SPLITS))
    print("E6_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
