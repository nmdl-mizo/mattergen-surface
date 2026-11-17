#!/usr/bin/python3 -I
"""d105_power.py — 設計図105 §3-4 の検出力の再現（標準ライブラリのみ。/usr/bin/python3 -I）。
式: SE = sqrt(p1(1-p1)/n + p0(1-p0)/n)、検出力 = Φ(Δ/SE − 1.96)（L95>0 の検出力の Wald 近似。審査書 c29_d105_calc.py と同じ式）。両 PASS の検出力 = 積（L3・L4 は別標本の独立近似）。
入力値（設計図 §3-4・§2-2）: n=1280 ずつ。L4: p1=0.031・p0=0.005（U(t4) 0/64 を 0.005 に置く）。L3: p1=0.055・p0=0.031。
追加（決定マージン。C14・審査書 R3）: p0 固定で Δ = 0.010/0.015/0.020/0.025/0.030 のときの検出力。
さらに Newcombe 区間そのものの PASS 境界（U=0 のとき L95>0 となる最小の L 件数、n=1280/1280）を v105_gate.py の newcombe_diff で数える。
"""
import importlib.util, math
spec = importlib.util.spec_from_file_location("v105_gate", "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm/scripts/v105_gate.py")
gm = importlib.util.module_from_spec(spec); spec.loader.exec_module(gm)
Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
def power(p1, p0, n):
    se = math.sqrt(p1 * (1 - p1) / n + p0 * (1 - p0) / n)
    return p1 - p0, se, (p1 - p0) / se, Phi((p1 - p0) / se - 1.96)
n = 1280
print(f"式: SE = sqrt(p1(1-p1)/n + p0(1-p0)/n)、検出力 = Phi(Δ/SE - 1.96)、n = {n} ずつ")
res = {}
for name, p1, p0 in (("L4", 0.031, 0.005), ("L3", 0.055, 0.031)):
    d, se, z, pw = power(p1, p0, n); res[name] = pw
    print(f"{name}: p1={p1} p0={p0} -> Δ={d:.3f} SE={se:.4f} Δ/SE={z:.2f} 検出力={pw:.3f}")
print(f"両方 PASS の検出力 ≈ {res['L3'] * res['L4']:.3f}（積）")
print("\n決定マージン（p0 固定、真の Δ ごとの検出力）")
for name, p0 in (("L3 p0=0.031", 0.031), ("L4 p0=0.005", 0.005), ("L3 p0=0.016", 0.016)):
    print(f"{name}: " + "  ".join(f"Δ={dd:.3f}:{power(p0 + dd, p0, n)[3]:.2f}" for dd in (0.010, 0.015, 0.020, 0.025, 0.030)))
print("\nPASS 境界（Newcombe、n=1280/1280、U=u のとき L95>0 となる最小の L 件数）")
for u in (0, 7, 20, 40):
    L = next(l for l in range(0, n) if gm.newcombe_diff(l, n, u, n)[1] > 0)
    print(f"U={u}: L≥{L}（Δ={(L - u) / n:.4f}）")
