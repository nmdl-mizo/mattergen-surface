"""spec126 Step 3-1/3-3: Compute Δγ of the ideal (1x3) (relative to clean_110) from OUTCAR and write it to results/dgamma_1x3.json.

Usage (after the DFT has finished, on the login node of nfsxx):
  ulimit -v 8000000; timeout 900 ${PROJECT_ROOT}/miniconda3/envs/mace-mh/bin/python -B dgamma_1x3.py \
      ${PROJECT_ROOT}/fcc-surface/runs/20261110_pt110-3x3-1x3-reference/inputs/one_by_three/OUTCAR
  Options: --out <json> (default results/dgamma_1x3.json), --expect-n <N> (default 54. Change it only when a different structure is given for verification)
The formula, μ, E0 and area are the same as the canonical s7_delta_gamma.py run_b (dgamma_lib.py). If the relaxation does not end with "reached required accuracy" (the OUTCAR line above), it
exits without printing a value (same as the converged requirement of run_b).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dgamma_lib import REF_JSON, RELAX_DIR, build_context, dgamma, e0_from_outcar, n_atoms_from_outcar
from poscar_io import RUN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outcar")
    ap.add_argument("--out", default=f"{RUN}/results/dgamma_1x3.json")
    ap.add_argument("--expect-n", type=int, default=54)
    a = ap.parse_args()

    txt = open(a.outcar, errors="replace").read()
    if "reached required accuracy" not in txt:
        sys.exit(f"ERROR: {a.outcar} does not end with 'reached required accuracy' (not converged or still running). No value is printed")
    ctx = build_context()
    n = n_atoms_from_outcar(a.outcar)
    if n != a.expect_n:
        sys.exit(f"ERROR: number of atoms in OUTCAR {n} != expected {a.expect_n}")
    e0 = e0_from_outcar(ctx, a.outcar)
    d = dgamma(ctx, e0, n)
    e23, n23 = ctx["e0n"]("cand_epa_-4.8_gen_23")
    d23 = dgamma(ctx, e23, n23)
    ref = json.load(open(REF_JSON))
    out = {
        "outcar": os.path.abspath(a.outcar), "E0_eV": e0, "N": n,
        "E0_ref_clean_110_eV": ctx["e_ref"], "N_ref": ctx["n_ref"],
        "mu_DFT_eV": ctx["mu"], "area_A2": ctx["area"], "conv_eVA2_to_Jm2": ctx["conv"],
        "dgamma_Jm2": d,
        "gen_23_recomputed_dgamma_Jm2": d23, "gen_23_reference_json_Jm2": next(
            r["dgamma_dft_Jm2"] for r in ref["dgamma_dft_table"] if r["name"] == "cand_epa_-4.8_gen_23"),
        "formula": "(E0_slab - E0_ref - (N - N_ref)*mu)/area * conv  (s7_delta_gamma.py:dgamma_dft_Jm2, d_main of run_b)",
        "note": "Numbers only. Whether it is identical to or different from gen_23 is not judged here (spec126 §7)",
    }
    json.dump(out, open(a.out, "w"), indent=2, ensure_ascii=False)
    print(json.dumps({"dgamma_Jm2": d, "E0_eV": e0, "N": n, "gen_23_recomputed": d23}))


if __name__ == "__main__":
    main()
