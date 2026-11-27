#!/usr/bin/env python
"""sp_formula_check.py - numerical check of the formula of gamma (e_common.gamma_abs; constants in V3/results/constants.json).
Compute gamma from E_sp obtained by running MACE-MH-1(omat_pbe, float64) single points on the relaxed structures of the new train set (FIXED atoms do not move on relaxation) and compare with the labels of csv_top.
A single point of a relaxed structure should agree with the energy after relaxation, so |gamma - label| should fall within the reproducibility of MACE (CPU/GPU, rounding). 12 structures on CPU. Not a deliverable (log EV/logs/sp_formula_check.txt).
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
print(f"max |gamma(E_sp) - label| = {max(out):.3e} J/m^2 (12 structures, CPU float64; expected < 1e-3)")
print("SP_FORMULA_CHECK_DONE")
