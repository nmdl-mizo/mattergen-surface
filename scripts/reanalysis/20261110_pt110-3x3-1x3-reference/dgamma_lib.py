"""Common part of the Δγ calculation (spec126 Step 3). How to take the formula, μ and E0 follows the canonical s7_delta_gamma.py, and its functions are imported and used.

- dgamma_dft_Jm2, bm_fit: PAPER/12_paper/scripts/s7_delta_gamma.py (loaded with importlib. __pycache__ is not written)
- μ_DFT: run_b (:324 onward): the same procedure. For the 7 bulk points (bulk_a_list) of dft_trackg_energies.csv, E0 is fitted with bm_fit,
         mu = E_min_cell / n_bulk. n_clean and E0_clean are those of the clean_110 row of the same csv.
- area: For facet=110 in delta_gamma_mace.csv, area_A2 (it must be unique). Conversion conv: pipeline.yaml evaluate.delta_gamma.ev_per_a2_to_j_per_m2.
- E0 from OUTCAR: dft_utils.parse_last_energy_sigma0 (same as collect.py. The last energy(sigma->0)).
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys

sys.dont_write_bytecode = True
import yaml

NFS = "${NFS_MOUNT_LOCAL}" if os.path.isdir("${NFS_MOUNT_LOCAL}") else "${NFS_MOUNT_SERVER}"
PAPER = NFS + "/${PROJECT_DIR}/pt-surface-model-for-paper"
GEN = "gen-epasurf-s42-20260808"
S7 = PAPER + "/12_paper/scripts/s7_delta_gamma.py"
DFT_UTILS = PAPER + "/11_dft/scripts/dft_utils.py"
ENERGIES = PAPER + f"/11_dft/output/{GEN}/dft_trackg_energies.csv"
MACE_CSV = PAPER + f"/10_evaluate/output/{GEN}/delta_gamma/delta_gamma_mace.csv"
CONFIG = PAPER + "/config/pipeline.yaml"
REF_JSON = PAPER + f"/12_paper/output/delta_gamma_dft_{GEN}.json"
NUMBERS_YAML = NFS + "/${PROJECT_DIR}/fcc-surface/paper/jjap-pt-surface/numbers.yaml"
RELAX_DIR = PAPER + f"/11_dft/output/{GEN}/relax_trackg"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def load_modules():
    return _load(S7, "s7_delta_gamma"), _load(DFT_UTILS, "dft_utils")


def build_context():
    s7, du = load_modules()
    cfg = yaml.safe_load(open(CONFIG))
    tg = cfg["dft"]["track_g"]
    dgc = cfg["evaluate"]["delta_gamma"]
    conv = dgc["ev_per_a2_to_j_per_m2"]
    rows = {r["name"]: r for r in csv.DictReader(open(ENERGIES))}

    def e0n(name):
        r = rows[name]
        assert r["converged"] == "True" and r["E0_eV"] != "" and r["n_atoms"] != "", name
        return float(r["E0_eV"]), int(r["n_atoms"])

    pts = []
    for a in tg["bulk_a_list"]:
        e, n = e0n(f"bulk_a{format(float(a), 'g')}")
        pts.append((float(a), e, n))
    fit = s7.bm_fit([p[0] for p in pts], [p[1] for p in pts])
    n_bulk = pts[0][2]
    mu = fit["E_min_cell"] / n_bulk
    e_ref, n_ref = e0n("clean_110")
    areas = sorted({float(r["area_A2"]) for r in csv.DictReader(open(MACE_CSV)) if r["facet"] == dgc["dft_facet"]})
    assert len(areas) == 1, areas
    return {"s7": s7, "du": du, "conv": conv, "mu": mu, "mu_fit": fit, "n_bulk": n_bulk, "area": areas[0],
            "e_ref": e_ref, "n_ref": n_ref, "rows": rows, "e0n": e0n, "bulk_points": pts}


def dgamma(ctx, e0_slab, n):
    """Call the canonical function dgamma_dft_Jm2 with the same arguments as d_main of run_b (μ is mu_DFT of the BM fit)."""
    return ctx["s7"].dgamma_dft_Jm2(e0_slab, ctx["e_ref"], n, ctx["n_ref"], ctx["mu"], ctx["area"], ctx["conv"])


def e0_from_outcar(ctx, outcar_path):
    return float(ctx["du"].parse_last_energy_sigma0(__import__("pathlib").Path(outcar_path)))


def n_atoms_from_outcar(outcar_path):
    """Atom count of OUTCAR, taken from 'number of ions' (NIONS)."""
    import re
    with open(outcar_path, errors="replace") as f:
        for line in f:
            m = re.search(r"NIONS\s*=\s*(\d+)", line)
            if m:
                return int(m.group(1))
    raise SystemExit(f"ERROR: NIONS not found in {outcar_path}")
