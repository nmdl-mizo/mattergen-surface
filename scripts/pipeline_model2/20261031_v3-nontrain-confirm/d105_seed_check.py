#!/usr/bin/python3 -I
"""d105_seed_check.py — 設計図105 AC-2・AC-7（標準ライブラリのみ。統括機で /usr/bin/python3 -I）。
AC-2: R105/gen_s45〜54/n_seq.csv が各 128 行（ヘッダ除く）・idx が 0..127・N が 53..59 の整数、10 本が互いに異なる。
AC-7: 既存 3 run（R99・EV・levels）の gen_meta.json の seed・samples.csv の seed 列・n_seq*.csv の内容に、seed 45〜54 が現れない
      （n_seq は R105 の 10 本と内容が同一のものが既存側に無いこと）。読み取り専用。
rc 0=PASS / 1=FAIL。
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
    fail.append("AC-2 n_seq が互いに異なる、でない")
print(f"10 本が互いに異なる: {len(set(mine.values())) == 10}")
print("== AC-7: 既存 run の seed ==")
seen = {}
nfile = 0
for tag, root in OLD.items():
    n_meta = n_smp = n_nseq = 0
    for p in glob.glob(f"{root}/**/gen_meta.json", recursive=True):
        n_meta += 1
        try: sd = json.load(open(p)).get("seed")
        except Exception as e: fail.append(f"AC-7 読めない {p}: {e}"); continue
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
            if k >= 64 and Ns[:k] == m[:k]: fail.append(f"AC-7 n_seq が seed {s} と同一（先頭 {k} 行）: {p}")
    print(f"{tag}: gen_meta.json {n_meta} 本 / samples.csv {n_smp} 本 / n_seq*.csv {n_nseq} 本  seed 値(gen_meta)={sorted(map(str, seen.get((tag, 'gen_meta'), [])))}")
print("RESULT:", "FAIL " + "; ".join(fail) if fail else "PASS（seed 45〜54 は既存 3 run の gen_meta・samples.csv・n_seq に無い）")
sys.exit(1 if fail else 0)
