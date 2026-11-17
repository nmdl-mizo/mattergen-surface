#!/usr/bin/python3 -I
"""d105_merge.py — 設計図105: seed 別の eval_samples.csv（e3_aggregate.py の出力。gen_s<seed>/results/）を 1 本（3,840 行）に束ねる。
列の先頭に seed を足す。入力の各 seed は L3・L4・U が各 128 行（計 384 行）でなければ FATAL。出力 R105/results/eval_samples.csv（既存なら FATAL＝上書き禁止）。標準ライブラリのみ。
"""
import csv, sys
R105 = "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm"
import os
if not os.path.isdir(R105):
    R105 = "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm"
OUT = f"{R105}/results/eval_samples.csv"
if os.path.exists(OUT):
    sys.exit(f"FATAL: {OUT} が既に存在（上書き禁止）")
allrows, header = [], None
for s in range(45, 55):
    p = f"{R105}/gen_s{s}/results/eval_samples.csv"
    if not os.path.exists(p):
        sys.exit(f"FATAL: {p} が無い（10 seed が揃う前に束ねない）")
    with open(p, newline="") as f:
        rd = csv.DictReader(f)
        if header is None:
            header = rd.fieldnames
        elif rd.fieldnames != header:
            sys.exit(f"FATAL: seed {s} の列が他と違う")
        rows = list(rd)
    cnt = {}
    for r in rows:
        cnt[r["arm"]] = cnt.get(r["arm"], 0) + 1
    if cnt != {"L3": 128, "L4": 128, "U": 128}:
        sys.exit(f"FATAL: seed {s} の腕別行数 {cnt} が L3/L4/U 各 128 でない")
    for r in rows:
        allrows.append({"seed": s, **r})
if len(allrows) != 3840:
    sys.exit(f"FATAL: 合計 {len(allrows)} 行 != 3840")
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["seed"] + header)
    w.writeheader(); w.writerows(allrows)
print(f"D105_MERGE_DONE {OUT} rows={len(allrows)}")
