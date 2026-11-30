"""spec126 Step 0: From the relaxed CONTCAR of clean_110, make the ideal (1x3) missing-row (N=54) and output the check.

Usage (on the login node of nfsxx):
  ulimit -v 8000000; timeout 900 ${PROJECT_ROOT}/miniconda3/envs/mace-mh/bin/python -B step0_make_structure.py
Inputs are read only. Output: inputs/one_by_three/POSCAR (the copies of INCAR/KPOINTS/POTCAR are made by step2_prepare_inputs.sh),
results/step0_structure_check.json
"""
from __future__ import annotations

import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from layers import clean_reference, decompose
from poscar_io import RUN, SRC_DIR, min_dist, read_vasp, write_vasp

KEEP_TOP_X = 0.0  # [implementer's choice] reference x of the top-layer row to keep (only the translational degree of freedom. Row 0 of clean)


def pdist(a, b):
    return abs(((a - b + 0.5) % 1.0) - 0.5)


def build_ideal(clean: dict, ref: dict):
    """Split the free atoms of each layer into 2 groups by z -> rows along a of each layer; from the top layer remove 2 rows (6 atoms), and from the 2nd layer 1 row (3 atoms)."""
    z = clean["frac"][:, 2] * clean["lattice"][2, 2]
    free_idx = np.where(clean["free"])[0]
    assert len(free_idx) == 18
    zf = z[free_idx]
    split = np.sort(zf)
    # split into 2 groups: cut at the largest z gap
    cut = np.argmax(np.diff(split))
    zc = 0.5 * (split[cut] + split[cut + 1])
    top = free_idx[zf > zc]
    second = free_idx[zf <= zc]
    assert len(top) == 9 and len(second) == 9, (len(top), len(second))
    def cols(idx):
        xs = np.round(clean["frac"][idx, 0] % 1.0, 3) % 1.0
        d = {}
        for i, x in zip(idx, xs):
            d.setdefault(float(x), []).append(int(i))
        return d
    ctop, csec = cols(top), cols(second)
    assert len(ctop) == 3 and len(csec) == 3 and all(len(v) == 3 for v in list(ctop.values()) + list(csec.values()))
    # top-layer row to keep: the row closest to KEEP_TOP_X
    keep_top = min(ctop, key=lambda x: pdist(x, KEEP_TOP_X))
    # row removed in the 2nd layer: the row farthest along a (in periodic distance) from the remaining top-layer rows
    far = max(csec, key=lambda x: pdist(x, keep_top))
    dists = {x: pdist(x, keep_top) for x in csec}
    # uniqueness (no ties at the same distance)
    srt = sorted(dists.values())
    assert srt[-1] - srt[-2] > 1e-3, f"the farthest row in the 2nd layer is not unique: {dists}"
    remove = [i for x, v in ctop.items() if x != keep_top for i in v] + csec[far]
    assert len(remove) == 9
    keep = [i for i in range(clean["n"]) if i not in set(remove)]
    info = {"kept_top_x": keep_top, "removed_top_x": [x for x in ctop if x != keep_top],
            "removed_second_x": far, "second_col_dist_to_kept_top": {str(k): v for k, v in dists.items()},
            "removed_atom_indices": sorted(remove)}
    return keep, info


def main():
    clean = read_vasp(f"{SRC_DIR}/clean_110/CONTCAR")
    ref = clean_reference(clean)
    keep, info = build_ideal(clean, ref)
    frac = clean["frac"][keep]
    free = clean["free"][keep]
    out_dir = f"{RUN}/inputs/one_by_three"
    os.makedirs(out_dir, exist_ok=True)
    write_vasp(f"{out_dir}/POSCAR", clean["lattice"], frac, free, comment="Pt110 3x3 ideal (1x3) missing-row from clean_110 CONTCAR")

    # The check re-reads the written POSCAR and is done independently with the same layer/row decision as Step 1 (layers.decompose)
    p = read_vasp(f"{out_dir}/POSCAR")
    dec = decompose(p, ref)
    by = {L["name"]: L for L in dec["layers"]}
    ncol_top = int(sum(1 for c in by["top"]["occ"] if c > 0))
    ncol_second = int(sum(1 for c in by["second"]["occ"] if c > 0))
    nfix = int((~p["free"]).sum())
    fixed_same = bool(np.allclose(p["frac"][~p["free"]], clean["frac"][~clean["free"]], atol=1e-10)
                      and np.array_equal(np.where(~p["free"])[0], np.arange(45)))
    md = min_dist(p["lattice"], p["frac"])
    md_clean = min_dist(clean["lattice"], clean["frac"])
    # failing side of the check: Applying the same check to clean_110 gives 3 / 3 rows (not 1 / 2)
    dec_c = decompose(clean, ref)
    byc = {L["name"]: L for L in dec_c["layers"]}
    res = {
        "N": int(p["n"]), "n_fixed": nfix,
        "n_cols_top": ncol_top, "n_cols_second": ncol_second,
        "occupancy_top": by["top"]["occ"], "occupancy_second": by["second"]["occ"],
        "n_adsorbate_layers": int(sum(1 for L in dec["layers"] if L["name"].startswith("ad"))),
        "min_interatomic_distance_A": md,
        "min_interatomic_distance_clean_110_contcar_A": md_clean,
        "b_over_3_A": float(p["lattice"][1, 1] / 3),
        "fixed_atoms_identical_to_clean_110_and_first_45": fixed_same,
        "construction": info,
        "ac1_pass": bool(p["n"] == 54 and nfix == 45 and ncol_top == 1 and ncol_second == 2 and md >= 2.6 and fixed_same),
        "ac1_criteria": "N=54, fixed=45, top cols=1, second cols=2, min dist >= 2.6 A",
        "checker_applied_to_clean_110": {"n_cols_top": int(sum(1 for c in byc["top"]["occ"] if c > 0)),
                                         "n_cols_second": int(sum(1 for c in byc["second"]["occ"] if c > 0)),
                                         "note": "Applying the check function to the clean surface gives 3/3 (it is not a degenerate function that returns 1/2)"},
        "z_top_nominal_A": ref["z_top_nominal"], "z_second_nominal_A": ref["z_second_nominal"],
        "poscar": f"{out_dir}/POSCAR",
    }
    json.dump(res, open(f"{RUN}/results/step0_structure_check.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("N", "n_fixed", "n_cols_top", "n_cols_second", "min_interatomic_distance_A", "ac1_pass")}))


if __name__ == "__main__":
    main()
