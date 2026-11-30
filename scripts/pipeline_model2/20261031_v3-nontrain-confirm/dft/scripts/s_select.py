#!/usr/bin/python3 -I
"""spec115 Step 1: Select up to 15 structures that are outside the training data (NT) and inside the window (hit) (standard library only. On the management node use /usr/bin/python3 -I).

  s_select.py select --out <selection.json> [--eval-samples <csv>] [--targets <json>]
  s_select.py --check <selection.json> [--eval-samples <csv>] [--targets <json>]

Rule (spec105 §3-5 and spec115 §3 Step 1. The magnitude and the rank of gamma are not used. Only the truth value of hit is used):
  hit_k = (broken_post is false) and |gamma_post - t_k| <= 0.10     NT = match_split in {val,test,enum_other,novel}
  group L3: arm=L3 and NT and hit_3 / group L4: arm=L4 and NT and hit_4 / group U: arm=U and NT and (hit_3 or hit_4)
  In each group, (a) novel structures in the order (seed ascending, i ascending), up to 3, (b) then val/test structures in the same order, up to 2. enum_other is not selected. in_range is not used to narrow the choice.
The definition is the same formula as v105_gate.py:9,19,20 (it is not imported).
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import sys
from pathlib import Path

HIT_A = 0.10
NT_SET = ("val", "test", "enum_other", "novel")
N_ROWS = 3840
N_NOVEL, N_VT = 3, 2
GROUPS = ("L3", "L4", "U")
RUN = "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm"
EVAL_DEFAULT = RUN + "/results/eval_samples.csv"
TARGETS_DEFAULT = RUN + "/results/targets.json"
MAX_N = 15


def fail(msg):
    print(f"CHECK-FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def parse_bool(s, where):
    if s == "True":
        return True
    if s == "False":
        return False
    fail(f"broken_post must be 'True'/'False' but it is not: {s!r} ({where})")


def load_targets(path):
    t = json.load(open(path))
    return {3: float(t["t_3"]), 4: float(t["t_4"])}


def load_rows(path, t, n_rows=N_ROWS):
    rows, seen = [], set()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            where = f"seed={r['seed']} arm={r['arm']} i={r['i']}"
            broken = parse_bool(r["broken_post"], where)
            key = (int(r["seed"]), r["arm"], int(r["i"]))
            if key in seen:
                fail(f"(seed,arm,i) duplicate: {key}")
            seen.add(key)
            hit = {3: False, 4: False}
            if not broken:
                g = float(r["gamma_post"])
                if not math.isfinite(g):
                    fail(f"gamma_post is not finite in a row where broken_post is false: {where}")
                for k in (3, 4):
                    hit[k] = abs(g - t[k]) <= HIT_A
            rows.append({"seed": key[0], "arm": key[1], "i": key[2], "N": int(r["N"]), "in_range": r["in_range"],
                         "gamma_post": r["gamma_post"], "match_split": r["match_split"], "broken": broken,
                         "hit3": hit[3], "hit4": hit[4], "nt": r["match_split"] in NT_SET})
    if len(rows) != n_rows:
        fail(f"number of rows of eval_samples {len(rows)} != {n_rows}")
    return rows


def in_group(r, g):
    if r["arm"] != g or not r["nt"]:
        return False
    return {"L3": r["hit3"], "L4": r["hit4"], "U": r["hit3"] or r["hit4"]}[g]


def k_hit(r, g):
    if g == "L3":
        return "3"
    if g == "L4":
        return "4"
    return ",".join(str(k) for k in (3, 4) if r[f"hit{k}"])


def resolve_cif(r):
    pat = f"{RUN}/gen_s{r['seed']}/relax/{r['arm']}/shard_*/{r['arm']}__gen_{r['i']}_relaxed.cif"
    hits = sorted(glob.glob(pat))
    if len(hits) != 1:
        fail(f"s{r['seed']}_{r['arm']}_{r['i']}: {pat}: {len(hits)} found (expected 1)")
    return hits[0]


def pools_of(rows):
    """Candidates of each group ((seed,i) ascending) returned per split."""
    pools = {}
    for g in GROUPS:
        cand = sorted((r for r in rows if in_group(r, g)), key=lambda r: (r["seed"], r["i"]))
        pools[g] = {"novel": [r for r in cand if r["match_split"] == "novel"],
                    "val": [r for r in cand if r["match_split"] == "val"],
                    "test": [r for r in cand if r["match_split"] == "test"],
                    "enum_other": [r for r in cand if r["match_split"] == "enum_other"]}
    return pools


def select(rows, resolve=True):
    pools = pools_of(rows)
    items, counts = [], {}
    for g in GROUPS:
        p = pools[g]
        counts[g] = {"novel": len(p["novel"]), "val": len(p["val"]), "test": len(p["test"]),
                     "enum_other_not_selectable": len(p["enum_other"])}
        vt = sorted(p["val"] + p["test"], key=lambda r: (r["seed"], r["i"]))
        chosen = p["novel"][:N_NOVEL] + vt[:N_VT]
        for r in chosen:
            items.append({"struct_id": f"s{r['seed']}_{r['arm']}_{r['i']}", "seed": r["seed"], "arm": r["arm"], "i": r["i"],
                          "N": r["N"], "k_hit": k_hit(r, g), "match_split": r["match_split"], "in_range": r["in_range"],
                          "gamma_post": r["gamma_post"], "cif_post": resolve_cif(r) if resolve else None})
    return {"rule": "spec105 §3-5", "n": len(items), "pool_counts": counts, "items": items}


def cmd_select(a):
    out = Path(a.out)
    if out.exists():
        fail(f"{out} already exists (not overwritten)")
    rows = load_rows(a.eval_samples, load_targets(a.targets))
    sel = select(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(sel, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"SELECT: n={sel['n']} -> {out} sha256={hashlib.sha256(out.read_bytes()).hexdigest()}")
    for g in GROUPS:
        print(f"  {g}: pool={sel['pool_counts'][g]} ids=" + ",".join(i["struct_id"] for i in sel["items"] if i["arm"] == g))


def cmd_check(a):
    sel = json.load(open(a.check))
    items = sel["items"]
    errs = []
    if sel["n"] != len(items):
        errs.append(f"n={sel['n']} != len(items)={len(items)}")
    if len(items) > MAX_N:
        errs.append(f"n={len(items)} > {MAX_N}")
    ids = [it["struct_id"] for it in items]
    if len(set(ids)) != len(ids):
        errs.append("duplicate in struct_id")
    for it in items:
        if it["struct_id"] != f"s{it['seed']}_{it['arm']}_{it['i']}":
            errs.append(f"struct_id format mismatch: {it['struct_id']}")
        if it["match_split"] == "enum_other":
            errs.append(f"enum_other is selected: {it['struct_id']}")
        if it["match_split"] not in ("novel", "val", "test"):
            errs.append(f"match_split is not novel/val/test: {it['struct_id']} {it['match_split']!r}")
    # Upper limit and order per group (novel block -> val/test block, within each block (seed,i) ascending. The order of the groups is L3,L4,U)
    gseq = [it["arm"] for it in items]
    order = [g for g in GROUPS if g in gseq]
    if gseq != sorted(gseq, key=lambda g: GROUPS.index(g)):
        errs.append(f"The order of the groups is not L3,L4,U: {gseq}")
    for g in GROUPS:
        its = [it for it in items if it["arm"] == g]
        nov = [it for it in its if it["match_split"] == "novel"]
        vt = [it for it in its if it["match_split"] in ("val", "test")]
        if len(its) > N_NOVEL + N_VT:
            errs.append(f"Group {g}: {len(its)} items > {N_NOVEL + N_VT}")
        if len(nov) > N_NOVEL:
            errs.append(f"Group {g}: novel {len(nov)} > {N_NOVEL}")
        if len(vt) > N_VT:
            errs.append(f"Group {g}: val/test {len(vt)} > {N_VT}")
        if its != nov + vt:
            errs.append(f"Group {g}: the novel block is not before the val/test block")
        for blk, nm in ((nov, "novel"), (vt, "val/test")):
            ks = [(it["seed"], it["i"]) for it in blk]
            if ks != sorted(ks):
                errs.append(f"Group {g} {nm}: (seed,i) not in ascending order: {ks}")
    # AC-3: existence of cif_post and glob resolves to exactly 1 file
    for it in items:
        pat = f"{RUN}/gen_s{it['seed']}/relax/{it['arm']}/shard_*/{it['arm']}__gen_{it['i']}_relaxed.cif"
        h = sorted(glob.glob(pat))
        if len(h) != 1 or h[0] != it["cif_post"] or not Path(it["cif_post"]).is_file():
            errs.append(f"{it['struct_id']}: cif_post inconsistent glob={len(h)} files cif_post={it['cif_post']}")
    # Agreement with the independent recomputation (does it follow the rule? hit, NT and order are re-derived from the CSV)
    rows = load_rows(a.eval_samples, load_targets(a.targets))
    ref = select(rows)
    if ref["items"] != items or ref["pool_counts"] != sel["pool_counts"] or ref["n"] != sel["n"]:
        errs.append("the selection recomputed from the CSV does not agree with selection.json")
    if errs:
        for e in errs:
            print("CHECK-FAIL:", e, file=sys.stderr)
        return 1
    per = {g: sum(1 for it in items if it["arm"] == g) for g in GROUPS}
    print(f"CHECK PASS: n={sel['n']} (<= {MAX_N}) per_group={per} enum_other=0 order=(seed,i) ascending cif_post={len(items)}/{len(items)} exist, glob 1 each, recomputation agrees")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=["select"])
    ap.add_argument("--check")
    ap.add_argument("--out")
    ap.add_argument("--eval-samples", default=EVAL_DEFAULT)
    ap.add_argument("--targets", default=TARGETS_DEFAULT)
    a = ap.parse_args()
    if a.check:
        return cmd_check(a)
    if a.cmd == "select" and a.out:
        cmd_select(a)
        return 0
    ap.error("specify either select --out <path> or --check <selection.json>")


if __name__ == "__main__":
    sys.exit(main())
