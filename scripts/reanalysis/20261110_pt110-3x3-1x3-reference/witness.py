"""spec126 AC3 (passing side), AC4 (failing side) and §5b(iii): witness of the degenerate case. Raw output: results/witness.json

AC3: Recompute Δγ of gen_23 with the same function, the same μ and the same E0 as the canonical one, and check that it agrees with −0.0592 (4 decimal places).
AC4: With the same comparison function, does it disagree if the gen_23 E0 is replaced by the gen_106 E0?
Degenerate case: Putting clean_110 itself in as the slab gives Δγ = 0 (exactly).
Run: ulimit -v 8000000; timeout 900 <mace-mh python> -B witness.py
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dgamma_lib import NUMBERS_YAML, REF_JSON, RELAX_DIR, build_context, dgamma, e0_from_outcar
from poscar_io import RUN

TARGET = -0.0592  # numbers.yaml:43 (spec126 §5-1 source (ii))
ND = 4


def matches(value, target=TARGET, nd=ND):
    """comparison function of AC3/AC4: agreement after rounding to nd decimal places."""
    return round(value, nd) == round(target, nd)


def main():
    ctx = build_context()
    ref = json.load(open(REF_JSON))
    tbl = {r["name"]: r for r in ref["dgamma_dft_table"]}
    # actually read the value of numbers.yaml (value on line 43)
    ylines = open(NUMBERS_YAML).read().split("\n")
    m = re.match(r"\s*value:\s*(-?[0-9.]+)", ylines[42])
    numbers_yaml_value = float(m.group(1)) if m else None

    n23, n106 = "cand_epa_-4.8_gen_23", "cand_epa_-4.3_gen_106"
    e23, N23 = ctx["e0n"](n23)
    e106, N106 = ctx["e0n"](n106)
    d23 = dgamma(ctx, e23, N23)
    # Does E0 agree with the csv also when OUTCAR is read directly (clean_110, gen_23)
    e23_outcar = e0_from_outcar(ctx, f"{RELAX_DIR}/{n23}/OUTCAR")
    eclean_outcar = e0_from_outcar(ctx, f"{RELAX_DIR}/clean_110/OUTCAR")

    ac3 = {
        "gen_23_E0_eV": e23, "gen_23_N": N23, "E0_ref_clean_110_eV": ctx["e_ref"], "N_ref": ctx["n_ref"],
        "mu_eV": ctx["mu"], "mu_ref_json_eV": ref["mu_DFT"]["mu_eV"], "mu_abs_diff_eV": abs(ctx["mu"] - ref["mu_DFT"]["mu_eV"]),
        "area_A2": ctx["area"], "area_ref_json_A2": ref["eps_DFT"]["area_A2"], "conv": ctx["conv"],
        "dgamma_recomputed_Jm2": d23,
        "dgamma_ref_json_Jm2": tbl[n23]["dgamma_dft_Jm2"],
        "abs_diff_vs_json_Jm2": abs(d23 - tbl[n23]["dgamma_dft_Jm2"]),
        "numbers_yaml_L43_value": numbers_yaml_value, "target_used": TARGET, "round_decimals": ND,
        "rounded_recomputed": round(d23, ND),
        "match": matches(d23),
        "E0_outcar_vs_csv": {"gen_23": [e23_outcar, e23], "clean_110": [eclean_outcar, ctx["e_ref"]],
                             "outcar_parser_matches_csv": bool(abs(e23_outcar - e23) < 1e-8 and abs(eclean_outcar - ctx["e_ref"]) < 1e-8)},
    }
    ac3["pass"] = bool(ac3["match"] and numbers_yaml_value == TARGET and ac3["mu_abs_diff_eV"] < 1e-9
                       and ac3["abs_diff_vs_json_Jm2"] < 1e-9 and ac3["E0_outcar_vs_csv"]["outcar_parser_matches_csv"])

    # AC4: Replace the gen_23 E0 with the gen_106 E0 (N stays that of gen_23) -> it should disagree. The reference value with N also taken from gen_106 (64) is also recorded
    d_swap_e0 = dgamma(ctx, e106, N23)
    d_swap_both = dgamma(ctx, e106, N106)
    ac4 = {
        "gen_106_E0_eV": e106, "gen_106_N": N106,
        "dgamma_with_gen106_E0_gen23_N_Jm2": d_swap_e0, "match_vs_target": matches(d_swap_e0),
        "dgamma_with_gen106_E0_and_N_Jm2": d_swap_both, "gen_106_dgamma_ref_json_Jm2": tbl[n106]["dgamma_dft_Jm2"],
        "match_vs_target_E0_and_N": matches(d_swap_both),
        "abs_diff_both_vs_json_gen106": abs(d_swap_both - tbl[n106]["dgamma_dft_Jm2"]),
        "expect": "both disagree (match=False)",
    }
    ac4["pass"] = bool((not ac4["match_vs_target"]) and (not ac4["match_vs_target_E0_and_N"]) and ac4["abs_diff_both_vs_json_gen106"] < 1e-9)

    # resolution of the comparison function (C16/C21): When E0 is shifted by 1 meV, does the agreement break at 4-decimal rounding? / a guide to the smallest shift of E0 that breaks it
    res_probe = []
    for de in (0.0, 0.001, 0.003, 0.01):
        v = dgamma(ctx, e23 + de, N23)
        res_probe.append({"dE0_eV": de, "dgamma": v, "match": matches(v)})
    resolution = {"note": "The comparison of AC3 uses 4-decimal rounding. 1 Δγ unit, 0.0001 J/m^2, corresponds in E0 to about 0.00063 eV",
                  "E0_per_1e-4_Jm2_eV": 1e-4 * ctx["area"] / ctx["conv"], "probe": res_probe}

    # degenerate case: putting clean_110 itself in as the slab gives exactly 0
    d_clean = dgamma(ctx, ctx["e_ref"], ctx["n_ref"])
    degenerate = {"slab": "clean_110 (E0_ref, N_ref)", "dgamma_Jm2": d_clean, "exactly_zero": bool(d_clean == 0.0)}
    # For reference: the same property as the s7 I5 check (dgamma_dft of clean_110 == 0.0)
    degenerate["json_I5"] = ref["checks"]["I5"]

    out = {"AC3": ac3, "AC4": ac4, "degenerate_clean_as_slab": degenerate, "comparison_resolution": resolution,
           "python": sys.executable, "s7_module": ctx["s7"].__file__}
    json.dump(out, open(f"{RUN}/results/witness.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps({"AC3_pass": ac3["pass"], "AC3_value": d23, "AC4_pass": ac4["pass"],
                      "AC4_swap_E0_value": d_swap_e0, "degenerate": d_clean}, ensure_ascii=False))


if __name__ == "__main__":
    main()
