#!/usr/bin/env python
"""d105_smoke.py - smoke test (CPU, mace-mh env; run on the CPU partition of SLURM).
(1) wilson/newcombe_diff of v105_gate.py agree with the copy (R105/scripts/e4_lib.py) of e4_lib.py:236-254 of the earlier robustness run (the maximum difference is measured on a wide grid).
(2) R105/scripts/e3_aggregate.py + e_common.py with the arms changed to L3, L4 and U reproduce the aggregation of gen_s43 of the earlier robustness run (real data; 128 each for L3 and L4, 64 for U) with the same values as its existing eval_samples.csv (all columns of L3, L4 and U; a regression check).
     The input is only read from the earlier run. The output goes to R105/tmp/smoke_s43/ (new). U has 64 samples, so --expect-u 64.
rc 0 = all PASS.
"""
import importlib.util, itertools, json, math, os, subprocess, sys
R105 = "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm"
R99 = "${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness"
sys.path.insert(0, f"{R105}/scripts")
os.environ["V3R_EVAL_ROOT"] = R105
sys.dont_write_bytecode = True
import e4_lib
spec = importlib.util.spec_from_file_location("v105_gate", f"{R105}/scripts/v105_gate.py"); gm = importlib.util.module_from_spec(spec); spec.loader.exec_module(gm)
ok = True
mx = 0.0; n = 0
for x1, n1, x2, n2 in itertools.product((0, 1, 4, 7, 16, 64), (128, 1280), (0, 2, 9, 40, 128), (64, 128, 1280)):
    if x1 > n1 or x2 > n2: continue
    a = e4_lib.newcombe_diff(x1, n1, x2, n2); b = gm.newcombe_diff(x1, n1, x2, n2)
    mx = max(mx, max(abs(p - q) for p, q in zip(a, b))); n += 1
    w1, w2 = e4_lib.wilson(x1, n1), gm.wilson(x1, n1)
    mx = max(mx, max(abs(p - q) for p, q in zip(w1, w2)))
print(f"(1) newcombe/wilson agreement: {n} pairs, maximum difference {mx:.3e} -> {'PASS' if mx < 1e-12 else 'FAIL'}"); ok &= mx < 1e-12
out = f"{R105}/tmp/smoke_s43/results"
if os.path.exists(out):
    print(f"FATAL: {out} already exists"); sys.exit(2)
cmd = [sys.executable, f"{R105}/scripts/e3_aggregate.py", "--ev", f"{R99}/gen_s43", "--ref-dir", f"{R105}/results", "--out-dir", out, "--expect-l", "128", "--expect-u", "64"]
p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ))
print("(2) e3_aggregate rc =", p.returncode); print(p.stdout[-1500:]); print(p.stderr[-800:])
if p.returncode != 0:
    sys.exit(1)
import numpy as np, pandas as pd
a = pd.read_csv(f"{out}/eval_samples.csv", keep_default_na=False)
b = pd.read_csv(f"{R99}/gen_s43/results/eval_samples.csv", keep_default_na=False)
b = b[b["arm"].isin(["L3", "L4", "U"])]
print(f"rows of this run={len(a)} existing earlier run (L3/L4/U)={len(b)}")
key = ["arm", "i"]
a = a.sort_values(key).reset_index(drop=True); b = b.sort_values(key).reset_index(drop=True)
same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
bad = []
if same_shape:
    for c in a.columns:
        if c == "tied_group":   # the group id of tied is assigned within pairs that include L1 and L2, so with fewer arms the values naturally differ (a column not used for verdicts)
            continue
        x, y = a[c], b[c]
        if x.dtype.kind == "f" or y.dtype.kind == "f":
            xv = pd.to_numeric(x, errors="coerce").to_numpy(float); yv = pd.to_numeric(y, errors="coerce").to_numpy(float)
            eq = np.all((np.isnan(xv) & np.isnan(yv)) | (np.abs(xv - yv) <= 1e-9 * (1 + np.abs(yv))))
        else:
            eq = (x.astype(str) == y.astype(str)).all()
        if not eq: bad.append(c)
ok2 = same_shape and not bad
print(f"(2) all columns except tied_group agree with the existing eval_samples (L3/L4/U) of the earlier run: shape match={same_shape} mismatching columns={bad} -> {'PASS' if ok2 else 'FAIL'}"); ok &= ok2
print("match_split breakdown:", a.loc[a["match_split"] != "", "match_split"].value_counts().to_dict())
print("D105_SMOKE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
