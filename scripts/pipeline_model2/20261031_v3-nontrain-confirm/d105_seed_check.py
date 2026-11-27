#!/usr/bin/python3 -I
"""d105_seed_check.py - seed checks (standard library only; /usr/bin/python3 -I on the login host).
Check 2: R105/gen_s45-54/n_seq.csv each have 128 rows (excluding the header), idx is 0..127, N is an integer in 53..59, and the 10 files are mutually different.
Check 7: seeds 45-54 do not appear in the seed of gen_meta.json, the seed column of samples.csv, or the content of n_seq*.csv of the 3 existing runs (the earlier robustness run, the main evaluation, and levels)
      (no existing n_seq has the same content as one of the 10 of R105). Read-only.
rc 0=PASS / 1=FAIL.
"""
import csv, glob, json, os, sys
R105 = "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm"
OLD = {"R99": "${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness",
       "EV": "${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval",
       "levels": "${PROJECT_ROOT}/fcc-surface/runs/20261005_bulkfix-v3-levels"}
SEEDS = range(45, 55)
fail = []
mine = {}
print("== AC-2: n_seq.csv ==")
for s in SEEDS:
    p = f"{R105}/gen_s{s}/n_seq.csv"
    rows = list(csv.DictReader(open(p, newline="")))
    Ns = [int(r["N"]) for r in rows]
    ok = len(rows) == 128 and [int(r["idx"]) for r in rows] == list(range(128)) and all(53 <= n <= 59 for n in Ns)
    mine[s] = tuple(Ns)
    print(f"seed {s}: rows={len(rows)} idx 0..127 & N in 53..59 -> {ok}")
    if not ok: fail.append(f"AC-2 seed {s}")
if len(set(mine.values())) != 10:
    fail.append("n_seq files are not mutually distinct")
print(f"the 10 files are mutually distinct: {len(set(mine.values())) == 10}")
print("== seeds of the existing runs ==")
seen = {}
nfile = 0
for tag, root in OLD.items():
    n_meta = n_smp = n_nseq = 0
    for p in glob.glob(f"{root}/**/gen_meta.json", recursive=True):
        n_meta += 1
        try: sd = json.load(open(p)).get("seed")
        except Exception as e: fail.append(f"cannot read {p}: {e}"); continue
        seen.setdefault((tag, "gen_meta"), set()).add(sd)
        if sd in SEEDS: fail.append(f"AC-7 gen_meta seed={sd}: {p}")
    for p in glob.glob(f"{root}/**/samples.csv", recursive=True):
        n_smp += 1
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                sd = r.get("seed")
                seen.setdefault((tag, "samples"), set()).add(sd)
                if sd is not None and sd.isdigit() and int(sd) in SEEDS: fail.append(f"AC-7 samples.csv seed={sd}: {p}"); break
    for p in glob.glob(f"{root}/**/n_seq*.csv", recursive=True):
        n_nseq += 1
        try: Ns = tuple(int(r["N"]) for r in csv.DictReader(open(p, newline="")))
        except Exception: continue
        for s, m in mine.items():
            k = min(len(Ns), len(m))
            if k >= 64 and Ns[:k] == m[:k]: fail.append(f"n_seq is identical to seed {s} (first {k} rows): {p}")
    print(f"{tag}: gen_meta.json {n_meta} files / samples.csv {n_smp} files / n_seq*.csv {n_nseq} files  seed values (gen_meta)={sorted(map(str, seen.get((tag, 'gen_meta'), [])))}")
print("RESULT:", "FAIL " + "; ".join(fail) if fail else "PASS (seeds 45-54 do not appear in gen_meta, samples.csv or n_seq of the 3 existing runs)")
sys.exit(1 if fail else 0)
