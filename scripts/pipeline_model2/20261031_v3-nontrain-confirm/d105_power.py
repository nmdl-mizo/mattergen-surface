#!/usr/bin/python3 -I
"""d105_power.py - reproduction of the power calculation (standard library only; /usr/bin/python3 -I).
Formula: SE = sqrt(p1(1-p1)/n + p0(1-p0)/n), power = Phi(Δ/SE - 1.96) (Wald approximation of the power of L95>0; same formula as the reviewer's calculation script). Power that both PASS = product (L3 and L4 are treated as independent samples).
Input values: n=1280 each. L4: p1=0.031, p0=0.005 (U(t4) 0/64 is set to 0.005). L3: p1=0.055, p0=0.031.
Addition (decision margin): power for Δ = 0.010/0.015/0.020/0.025/0.030 with p0 fixed.
In addition, count the PASS boundary of the Newcombe interval itself (the minimum number of L successes giving L95>0 when U=0, n=1280/1280) with newcombe_diff of v105_gate.py.
"""
import importlib.util, math
spec = importlib.util.spec_from_file_location("v105_gate", "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm/scripts/v105_gate.py")
gm = importlib.util.module_from_spec(spec); spec.loader.exec_module(gm)
Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
def power(p1, p0, n):
    se = math.sqrt(p1 * (1 - p1) / n + p0 * (1 - p0) / n)
    return p1 - p0, se, (p1 - p0) / se, Phi((p1 - p0) / se - 1.96)
n = 1280
print(f"formula: SE = sqrt(p1(1-p1)/n + p0(1-p0)/n), power = Phi(Δ/SE - 1.96), n = {n} each")
res = {}
for name, p1, p0 in (("L4", 0.031, 0.005), ("L3", 0.055, 0.031)):
    d, se, z, pw = power(p1, p0, n); res[name] = pw
    print(f"{name}: p1={p1} p0={p0} -> Δ={d:.3f} SE={se:.4f} Δ/SE={z:.2f} power={pw:.3f}")
print(f"power that both PASS ≈ {res['L3'] * res['L4']:.3f} (product)")
print("\nDecision margin (power for each true Δ with p0 fixed)")
for name, p0 in (("L3 p0=0.031", 0.031), ("L4 p0=0.005", 0.005), ("L3 p0=0.016", 0.016)):
    print(f"{name}: " + "  ".join(f"Δ={dd:.3f}:{power(p0 + dd, p0, n)[3]:.2f}" for dd in (0.010, 0.015, 0.020, 0.025, 0.030)))
print("\nPASS boundary (Newcombe, n=1280/1280; minimum number of L successes giving L95>0 when U=u)")
for u in (0, 7, 20, 40):
    L = next(l for l in range(0, n) if gm.newcombe_diff(l, n, u, n)[1] > 0)
    print(f"U={u}: L≥{L} (Δ={(L - u) / n:.4f})")
