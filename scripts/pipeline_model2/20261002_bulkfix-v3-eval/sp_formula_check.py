#!/usr/bin/env python
"""sp_formula_check.py — γ の式（e_common.gamma_abs・定数は V3/results/constants.json）の実測検算（設計図72 §3-0）。
新 train の緩和済み構造（FIXED は緩和で動かない）を MACE-MH-1(omat_pbe, float64) で単点にかけた E_sp から γ を計算し、csv_top のラベルと比べる。
緩和済み構造の単点は緩和後のエネルギーと一致するはずなので、|γ − ラベル| は MACE の再現性（CPU/GPU・丸め）の範囲に収まる。CPU で 12 構造。成果物ではない（ログ EV/logs/sp_formula_check.txt）。
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import e_common as ec
from mace.calculators import mace_mp

C = ec.load_consts()
rows = ec.read_split("train")
rng = np.random.default_rng(1)
pick = sorted(rng.choice(len(rows), size=12, replace=False).tolist())
calc = mace_mp(model=ec.resolve("${PROJECT_ROOT}/MatterGen_Pt_v2/02_relax/models/mace-mh-1.model"), device="cpu", default_dtype="float64", head="omat_pbe")
out = []
for j in pick:
    a = ec.read_cif_text(rows[j]["cif"])
    a.calc = calc
    E = float(a.get_potential_energy())
    g = ec.gamma_abs(E, len(a), C)
    out.append(abs(g - rows[j]["gamma"]))
    print(f"{rows[j]['material_id']} N={len(a)} E_sp={E:.6f} gamma_from_E={g:.6f} label={rows[j]['gamma']:.6f} diff={g - rows[j]['gamma']:+.2e}")
print(f"最大 |γ(E_sp) − ラベル| = {max(out):.3e} J/m^2（12 構造・CPU float64。期待 < 1e-3）")
print("SP_FORMULA_CHECK_DONE")
