#!/usr/bin/python3 -I
"""d105_merge.py - merge the per-seed eval_samples.csv (output of e3_aggregate.py; gen_s<seed>/results/) into one file (3,840 rows).
The seed is added at the start of the columns. FATAL unless each input seed has 128 rows each for L3, L4 and U (384 rows in total). Output R105/results/eval_samples.csv (FATAL if it exists = no overwriting). Standard library only.
"""
import csv, sys
R105 = "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm"
import os
if not os.path.isdir(R105):
    R105 = "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm"
OUT = f"{R105}/results/eval_samples.csv"
if os.path.exists(OUT):
    sys.exit(f"FATAL: {OUT} already exists (overwriting is forbidden)")
allrows, header = [], None
for s in range(45, 55):
    p = f"{R105}/gen_s{s}/results/eval_samples.csv"
    if not os.path.exists(p):
        sys.exit(f"FATAL: {p} is missing (do not merge before all 10 seeds exist)")
    with open(p, newline="") as f:
        rd = csv.DictReader(f)
        if header is None:
            header = rd.fieldnames
        elif rd.fieldnames != header:
            sys.exit(f"FATAL: seed {s} has different columns from the others")
        rows = list(rd)
    cnt = {}
    for r in rows:
        cnt[r["arm"]] = cnt.get(r["arm"], 0) + 1
    if cnt != {"L3": 128, "L4": 128, "U": 128}:
        sys.exit(f"FATAL: seed {s} row counts per arm {cnt} are not 128 each for L3/L4/U")
    for r in rows:
        allrows.append({"seed": s, **r})
if len(allrows) != 3840:
    sys.exit(f"FATAL: total {len(allrows)} rows != 3840")
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["seed"] + header)
    w.writeheader(); w.writerows(allrows)
print(f"D105_MERGE_DONE {OUT} rows={len(allrows)}")
