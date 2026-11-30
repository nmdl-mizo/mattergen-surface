"""spec126 Step 1: Row occupancy table (5 structures + ideal (1x3)) and StructureMatcher comparison of gen_23 vs ideal (1x3).

Output: results/step1_row_occupancy.csv, results/step1_occupancy_meta.json (boundary value, sensitivity, reference positions), results/step1_match.json
Run: ulimit -v 8000000; timeout 900 <mace-mh python> -B step1_row_occupancy.py
"""
from __future__ import annotations

import csv
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure

from layers import BOUNDARY_DEFAULT, clean_reference, decompose, table_of
from poscar_io import RUN, SRC_DIR, read_vasp

NAMES = ["clean_110", "cand_epa_-4.8_gen_23", "cand_epa_-4.3_gen_106", "cand_epa_-4.6_gen_42", "cand_uncond_gen_126"]
IDEAL = f"{RUN}/inputs/one_by_three/POSCAR"
BOUNDARIES = [0.5, 0.7, 0.9]  # [implementer's choice] This table uses 0.7 Å (half of the interlayer distance of clean_110, ≈1.4 Å). The sensitivity is checked with ±0.2 Å


def load_all():
    s = {n: read_vasp(f"{SRC_DIR}/{n}/CONTCAR") for n in NAMES}
    s["ideal_1x3"] = read_vasp(IDEAL)
    return s


def to_pmg(st, idx=None):
    idx = np.arange(st["n"]) if idx is None else np.asarray(idx)
    return Structure(Lattice(st["lattice"]), ["Pt"] * len(idx), st["frac"][idx], coords_are_cartesian=False)


def main():
    structs = load_all()
    ref = clean_reference(structs["clean_110"])
    tabs, decs = {}, {}
    for b in BOUNDARIES:
        tabs[b] = {k: table_of(decompose(v, ref, boundary=b)) for k, v in structs.items()}
    for k, v in structs.items():
        decs[k] = decompose(v, ref, boundary=BOUNDARY_DEFAULT)
    sens_same = {str(b): bool(tabs[b] == tabs[BOUNDARY_DEFAULT]) for b in BOUNDARIES}

    # CSV (boundary 0.7 Å)
    with open(f"{RUN}/results/step1_row_occupancy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["structure", "layer", "col0", "col1", "col2"])
        for k in structs:
            for name, occ in tabs[BOUNDARY_DEFAULT][k]:
                w.writerow([k, name, *occ])

    meta = {
        "boundary_A": BOUNDARY_DEFAULT,
        "boundary_sensitivity_table_unchanged": sens_same,
        "boundaries_tested_A": BOUNDARIES,
        "ad_gap_A": 1.0,
        "z_top_nominal_A(clean_110 CONTCAR top layer mean)": ref["z_top_nominal"],
        "z_second_nominal_A": ref["z_second_nominal"],
        "column_reference_x(parity0=top-type, parity1=second-type)": {str(k): v for k, v in ref["refs"].items()},
        "layer_info": {k: [{kk: L[kk] for kk in ("name", "n", "z_mean", "occ", "max_dx")} for L in d["layers"]] for k, d in decs.items()},
        "max_abs_dx_to_column_reference": float(max(L["max_dx"] for d in decs.values() for L in d["layers"])),
        "note_max_dx": "guide to the ambiguity of the row assignment: The midpoint of adjacent reference positions is 1/6=0.1667. The smaller max_dx is than that, the more unique the assignment",
    }
    json.dump(meta, open(f"{RUN}/results/step1_occupancy_meta.json", "w"), indent=2, ensure_ascii=False)

    # --- StructureMatcher ---
    sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    g23, ideal = structs["cand_epa_-4.8_gen_23"], structs["ideal_1x3"]
    def part_idx(name):
        d = decs[name]
        return np.array(sorted(i for L in d["layers"] for i in L["idx"]))
    full_pair = (to_pmg(g23), to_pmg(ideal))
    part_pair = (to_pmg(g23, part_idx("cand_epa_-4.8_gen_23")), to_pmg(ideal, part_idx("ideal_1x3")))
    res = {
        "matcher": {"ltol": 0.2, "stol": 0.3, "angle_tol": 5, "other_defaults": "primitive_cell=True, scale=True, attempt_supercell=False"},
        "gen_23_vs_ideal_1x3": {
            "full_structure": {"N_gen_23": g23["n"], "N_ideal": ideal["n"], "fit": bool(sm.fit(*full_pair)),
                               "note": "Since N differs, False by definition (spec126 Step 1-3)"},
            "top2_plus_adsorbate_substructure": {
                "N_gen_23_part": int(len(part_idx("cand_epa_-4.8_gen_23"))), "N_ideal_part": int(len(part_idx("ideal_1x3"))),
                "fit": bool(sm.fit(*part_pair)),
                "occupancy_gen_23": table_of(decs["cand_epa_-4.8_gen_23"]), "occupancy_ideal": table_of(decs["ideal_1x3"]),
                "note": "If the numbers of atoms of the substructures differ, the compositions differ, so False by definition",
            },
        },
    }
    # control for the passing/failing side of the comparator (C12): It should agree with the ideal (1x3) translated by 1/3 along a, and not with clean_110
    shifted = ideal.copy()
    shifted["frac"] = ideal["frac"].copy()
    shifted["frac"][:, 0] = (shifted["frac"][:, 0] + 1.0 / 3.0) % 1.0
    res["controls_matcher_can_pass_and_fail"] = {
        "ideal_vs_ideal_translated_by_a/3_full": bool(sm.fit(to_pmg(ideal), to_pmg(shifted))),
        "ideal_vs_ideal_translated_by_a/3_part": bool(sm.fit(to_pmg(ideal, part_idx("ideal_1x3")), to_pmg(shifted, part_idx("ideal_1x3")))),
        "ideal_vs_clean_110_part_(expect False)": bool(sm.fit(to_pmg(ideal, part_idx("ideal_1x3")),
                                                               to_pmg(structs["clean_110"], part_idx("clean_110")))),
    }
    json.dump(res, open(f"{RUN}/results/step1_match.json", "w"), indent=2, ensure_ascii=False)

    # automatic judgment of AC2
    tab = dict(tabs[BOUNDARY_DEFAULT]["clean_110"])
    ti = dict(tabs[BOUNDARY_DEFAULT]["ideal_1x3"])
    ac2 = {
        "clean_110_all_333": bool(tab.get("top") == (3, 3, 3) and tab.get("second") == (3, 3, 3) and len(tab) == 2),
        "ideal_top_is_perm_of_300": bool(sorted(ti["top"]) == [0, 0, 3]),
        "ideal_second_is_perm_of_330": bool(sorted(ti["second"]) == [0, 3, 3]),
    }
    print(json.dumps({"ac2": ac2, "sensitivity_unchanged": sens_same, "max_dx": meta["max_abs_dx_to_column_reference"]}))
    for k in structs:
        print(k, tabs[BOUNDARY_DEFAULT][k])
    print(json.dumps(res["gen_23_vs_ideal_1x3"]["full_structure"]), json.dumps(res["controls_matcher_can_pass_and_fail"]))
    print(json.dumps(ac2))


if __name__ == "__main__":
    main()
