#!/usr/bin/env python3
"""Stage 10g: Delta-gamma_MACE table of the generated structures, self-checks W1-W5, and DFT candidate selection (CPU).

Definition of the quantity, procedure and gates are as in the design document of the Delta-gamma analysis.
That design document is the reference. The formulas, thresholds and label rules are not reworded here.

  Δγ_MACE(s) = [E_slab(s) − E_ref,f − (N(s) − N_ref,f)·μ_MACE] / A_f × 16.02176634   [J/m²]
  N = N_top + nfix. N_ref,f = number of atoms of the clean slab (63). A_f = |a x b| (cell of the clean slab)

Input (everything is self-contained; the old environment is not read):
  10_evaluate/output/<gen>/relax_generated_summary.csv, post_relax_epa.csv, relax/converged/**
  10_evaluate/stats/novelty_unique_postrelax_<gen>.csv
  10_evaluate/output/<gen>/<reference_relax.out_subdir>/ (output of 10f)
  00_raw/output/bulk_epa.json (mu_MACE), 03_relax/output/relax_summary.csv, 04_dataset/output/dataset.csv
Output: 10_evaluate/output/<gen>/delta_gamma/
  delta_gamma_mace.csv, delta_gamma_thresholds.json, dft_candidates_G.csv,
  delta_gamma_train.csv, delta_gamma_mace_verdict.json

If a self-check (W1-W5) is FAIL, write only the verdict JSON (no other output) and exit non-zero
(implementer's decision: to leave the evidence of the FAIL so that the downstream candidate step can stop).

MACE is used only for the 4-atom single point (CPU) of the strain sensitivity of mu. It is run inside the GPU job (right after 10f).
Call: --substage 10g of run.py. Direct execution is prohibited (go through runner.py).
Thresholds and paths are read from yaml (evaluate.delta_gamma, evaluate.reference_relax, evaluate.novelty).
"""
from __future__ import annotations

import csv
import datetime
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from ase.io import read

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUT_COLUMNS = [
    "id", "cond", "facet", "N", "N_top", "n_nonPt", "energy_eV", "E_ref", "mu", "area_A2",
    "dgamma_Jm2", "dgamma_strained_Jm2", "excluded", "pristine_match", "sub_pristine",
    "topo_label", "occ_L6", "occ_L7", "occ_L8", "novel", "matched_ref_material_id",
]
KEY = ["id", "cond"]


# ============================================================================
# pure functions (the part that can be tested with synthetic input)
# ============================================================================


def dgamma_Jm2(
    e_slab: Any, e_ref: float, n: Any, n_ref: int, mu: float, area_A2: float, conv: float
) -> Any:
    """Delta-gamma_MACE = [E_slab - E_ref - (N - N_ref)*mu] / A * conv. numpy arrays are also accepted."""
    return (np.asarray(e_slab, dtype=float) - e_ref - (np.asarray(n, dtype=float) - n_ref) * mu) / area_A2 * conv


def lower_layer_check(atoms: Any, ref: Any, nfix: int, tol_A: float) -> tuple[float, bool, bool]:
    """W4: match the lowest nfix atoms in z of the generated slab to the lowest nfix atoms of the clean slab by nearest neighbour (periodic boundary is
    the mic of ase = get_distances). Returns (maximum displacement in A, whether it is a bijection, whether it matches).

    The equivalence relation of "match" is "atom-by-atom correspondence" (the nearest neighbours are a bijection and the displacement of each atom <= tol). It is not
    replaced by set matching (comparison after sorting).
    """
    from ase.geometry import get_distances

    ig = np.argsort(atoms.get_positions()[:, 2], kind="stable")[:nfix]
    ir = np.argsort(ref.get_positions()[:, 2], kind="stable")[:nfix]
    d = get_distances(atoms.get_positions()[ig], ref.get_positions()[ir], cell=ref.cell, pbc=True)[1]
    nearest = d.argmin(axis=1)
    max_disp = float(d.min(axis=1).max())
    bijective = len(set(int(k) for k in nearest)) == len(ig)
    return max_disp, bijective, bool(bijective and max_disp <= tol_A)


def compute_rows(
    df: pd.DataFrame,
    e_ref: dict[str, float],
    n_ref: dict[str, int],
    area: dict[str, float],
    mu: float,
    conv: float,
    mu_strained: float | None = None,
) -> pd.DataFrame:
    """Delta-gamma of all rows and exclusion (step 4). Required columns of df: facet, N, energy_eV, n_nonPt, lower_ok.
    X1 (n_nonPt>0) is applied first, then X2 (lower_ok is False). Excluded rows get NaN as Delta-gamma."""
    out = df.copy()
    out["E_ref"] = out["facet"].map(e_ref)
    out["area_A2"] = out["facet"].map(area)
    nr = out["facet"].map(n_ref)
    out["mu"] = mu
    excluded = np.where(out["n_nonPt"] > 0, "X1", np.where(~out["lower_ok"], "X2", ""))
    out["excluded"] = excluded
    dg = (out["energy_eV"] - out["E_ref"] - (out["N"] - nr) * mu) / out["area_A2"] * conv
    out["dgamma_Jm2"] = dg.where(out["excluded"] == "", np.nan)
    if mu_strained is not None:
        dgs = (out["energy_eV"] - out["E_ref"] - (out["N"] - nr) * mu_strained) / out["area_A2"] * conv
        out["dgamma_strained_Jm2"] = dgs.where(out["excluded"] == "", np.nan)
    return out


def eps_delta(
    abs_dg: list[float], floor: float, mult: float, quantile: float, n_min: int
) -> dict[str, Any]:
    """eps_f and delta_f per facet and the G38-1 verdict.
    n>=n_min and eps <= floor/mult -> PASS (delta=floor). n>=n_min and eps > floor/mult -> FLAG (delta=mult*eps).
    n<n_min -> FLAG (delta=floor). The degenerate case eps=0 is governed by the floor (a branch defined in advance)."""
    n = len(abs_dg)
    eps = float(np.percentile(np.asarray(abs_dg, dtype=float), quantile, method="linear")) if n else None
    if n < n_min:
        return {"n_match": n, "eps": eps, "delta": floor, "verdict": "FLAG",
                "note": f"n_match={n} < {n_min}: delta = floor"}
    delta = max(mult * eps, floor)
    verdict = "PASS" if eps <= floor / mult else "FLAG"
    return {"n_match": n, "eps": eps, "delta": delta, "verdict": verdict, "note": ""}


def g38_2_verdict(n_candidates: int) -> str:
    """Number of candidates >= 1 -> PASS, 0 -> FLAG (DFT only does the parity of clean_110 and the existing (110))."""
    return "PASS" if n_candidates >= 1 else "FLAG"


def worst(verdicts: list[str]) -> str:
    """FAIL if there is any FAIL; FLAG if there is no FAIL but a FLAG; PASS if all PASS."""
    if "FAIL" in verdicts:
        return "FAIL"
    return "FLAG" if "FLAG" in verdicts else "PASS"


def self_checks(
    *,
    e_ref: dict[str, float],
    e_stage3_ref: dict[str, float],
    ref_self_dgamma: dict[str, float],
    w2b_dgamma: float | None,
    ctrl_dgamma: dict[str, float],
    w4_n_mismatch: int,
    w4_n_total: int,
    n_rows: int,
    n_x1: int,
    n_x2: int,
    n_valid: int,
    cfg: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Verdicts of W1-W5. The thresholds are taken from cfg (evaluate.delta_gamma.checks)."""
    ck = cfg["checks"]
    res: dict[str, dict[str, Any]] = {}

    # W1: reproduction of the reference (|E_ref - E_stage3(v0_a0)| per facet). Exceeding it gives FLAG (no power to FAIL)
    diffs = {f: abs(e_ref[f] - e_stage3_ref[f]) for f in e_ref}
    res["W1"] = {
        "observed": diffs, "expected": f"each <= {ck['w1_tol_eV']} eV",
        "verdict": "PASS" if all(v <= ck["w1_tol_eV"] for v in diffs.values()) else "FLAG",
    }

    # W2: positive control of the formula. (a) passing the reference itself through the formula gives Delta-gamma=0.0 (exactly) (b) |Delta-gamma| of uncond gen_0 (100) <= tol
    a_ok = all(v == 0.0 for v in ref_self_dgamma.values())
    b_ok = w2b_dgamma is not None and abs(w2b_dgamma) <= ck["w2b_tol_Jm2"]
    res["W2"] = {
        "observed": {"ref_self": ref_self_dgamma, "w2b_dgamma_Jm2": w2b_dgamma},
        "expected": f"ref_self == 0.0 exactly; |w2b| <= {ck['w2b_tol_Jm2']} J/m2",
        "verdict": "PASS" if (a_ok and b_ok) else "FAIL",
    }

    # W3: negative control of the formula. If both are > +w3_pos -> PASS. If either is <= 0 -> FAIL. 0<Delta-gamma<=w3_pos -> FLAG
    vals = list(ctrl_dgamma.values())
    if any((not math.isfinite(v)) or v <= 0.0 for v in vals) or not vals:
        v3 = "FAIL"
    elif all(v > ck["w3_pos_Jm2"] for v in vals):
        v3 = "PASS"
    else:
        v3 = "FLAG"
    res["W3"] = {
        "observed": ctrl_dgamma, "expected": f"both > +{ck['w3_pos_Jm2']} J/m2 (FAIL if any <= 0)",
        "verdict": v3,
    }

    # W4: agreement of the lower layers. mismatch rate <= flag_rate -> PASS, exceeding it gives FLAG (mismatched rows are excluded by X2)
    rate = w4_n_mismatch / w4_n_total if w4_n_total else float("nan")
    res["W4"] = {
        "observed": {"n_mismatch": w4_n_mismatch, "n_total": w4_n_total, "rate": rate},
        "expected": f"rate <= {ck['w4_flag_rate']} (mismatch rows are excluded as X2)",
        "verdict": "PASS" if (w4_n_total and rate <= ck["w4_flag_rate"]) else "FLAG",
    }

    # W5: counts
    ok5 = (n_rows == ck["n_rows_expected"] and n_x1 == ck["n_nonpt_expected"]
           and n_valid == n_rows - n_x1 - n_x2)
    res["W5"] = {
        "observed": {"n_rows": n_rows, "X1": n_x1, "X2": n_x2, "n_valid": n_valid},
        "expected": {"n_rows": ck["n_rows_expected"], "X1": ck["n_nonpt_expected"],
                     "n_valid": "n_rows - X1 - X2"},
        "verdict": "PASS" if ok5 else "FAIL",
    }
    return res


# --- topology labels of (110) (step 8; for description) ------------------------------


def reference_layer_z(ref_atoms: Any, tol_A: float) -> dict[int, float]:
    """z of the 6th and 7th layers of the clean (110) relaxed in 10f (mean per layer), and the 8th layer = z7 + (z7 - z6)."""
    z = ref_atoms.get_positions()[:, 2]
    order = np.argsort(z, kind="stable")
    layers: list[list[int]] = [[int(order[0])]]
    for a, b in zip(order[:-1], order[1:]):
        if z[b] - z[a] > tol_A:
            layers.append([])
        layers[-1].append(int(b))
    if len(layers) != 7:
        raise ValueError(f"reference_layer_z: expected 7 z layers in the clean (110) slab, got {len(layers)}")
    z6 = float(np.mean(z[layers[5]]))
    z7 = float(np.mean(z[layers[6]]))
    return {6: z6, 7: z7, 8: z7 + (z7 - z6)}


def topology(atoms: Any, nfix: int, z_ref: dict[int, float], cfg: dict[str, Any]) -> dict[str, Any]:
    """Assign the movable atoms (all atoms except the lowest nfix in z) to the columns along the 6th/7th/8th layers and the [1-10] direction, and return the occupation per column and
    the label. The label is the first one that applies from the top (mutually exclusive):
      1 other: unassigned>=1 or the occupation of the 6th layer is not (3,3,3)
      2 pristine-like: 7th layer (3,3,3) and 8th layer empty
      3 L7-row-vacant: there is a column with occupation 0 in the 7th layer
      4 L8-row-added: 7th layer (3,3,3) and a column with occupation >= l8_added_min_occ in the 8th layer
      5 other: everything else
    """
    tc = cfg["topology"]
    n_col = tc["col_period"]
    cols = {
        7: [k / n_col for k in range(n_col)],
        6: [(k + 0.5) / n_col for k in range(n_col)],
        8: [(k + 0.5) / n_col for k in range(n_col)],
    }
    z = atoms.get_positions()[:, 2]
    frac_a = atoms.get_scaled_positions(wrap=True)[:, 0]
    mov = np.argsort(z, kind="stable")[nfix:]
    occ = {6: [0] * n_col, 7: [0] * n_col, 8: [0] * n_col}
    n_unassigned = 0
    for i in mov:
        layer = None
        for k in (6, 7, 8):
            if abs(z[i] - z_ref[k]) <= tc["layer_tol_A"]:
                layer = k
                break
        if layer is None:
            n_unassigned += 1
            continue
        diffs = [abs((frac_a[i] - c + 0.5) % 1.0 - 0.5) for c in cols[layer]]
        j = int(np.argmin(diffs))
        if diffs[j] > tc["col_tol_frac"]:
            n_unassigned += 1
            continue
        occ[layer][j] += 1
    o6, o7, o8 = tuple(occ[6]), tuple(occ[7]), tuple(occ[8])
    full = (3,) * n_col
    if n_unassigned >= 1 or o6 != full:
        label = "other"
    elif o7 == full and sum(o8) == 0:
        label = "pristine-like"
    elif min(o7) == 0:
        label = "L7-row-vacant"
    elif o7 == full and max(o8) >= tc["l8_added_min_occ"]:
        label = "L8-row-added"
    else:
        label = "other"
    return {"label": label, "occ_L6": o6, "occ_L7": o7, "occ_L8": o8, "n_unassigned": n_unassigned}


def _occ_str(o: tuple[int, ...]) -> str:
    return "-".join(str(x) for x in o)


# --- selection of DFT candidates (step 9) ---------------------------------------------------


def dedup_greedy(
    rows: list[dict[str, Any]], fit_fn: Callable[[dict[str, Any], dict[str, Any]], bool]
) -> list[dict[str, Any]]:
    """Sort by ascending Delta-gamma and drop rows for which fit_fn is True against a representative above (greedy). Returns the representatives."""
    ordered = sorted(rows, key=lambda r: (r["dgamma_Jm2"], r["id"], r["cond"]))
    reps: list[dict[str, Any]] = []
    for r in ordered:
        if any(fit_fn(r, k) for k in reps):
            continue
        reps.append(r)
    return reps


def select_candidates(
    rows: list[dict[str, Any]],
    fit_fn: Callable[[dict[str, Any], dict[str, Any]], bool],
    top_k: int,
    sig_cap: int,
) -> list[dict[str, Any]]:
    """rows are the (110) rows of sub_pristine (with dgamma_Jm2, N_top, occ_L7, occ_L8, topo_label).
    1) sort by ascending Delta-gamma and drop rows for which fit_fn is True against a representative above (greedy duplicate removal)
    2) skip if the signature (N_top, occ_L7, occ_L8, topo_label) has already been taken sig_cap times
    3) top top_k
    """
    reps = dedup_greedy(rows, fit_fn)
    chosen: list[dict[str, Any]] = []
    sig_count: dict[tuple, int] = {}
    for r in reps:
        sig = (r["N_top"], r["occ_L7"], r["occ_L8"], r["topo_label"])
        if sig_count.get(sig, 0) >= sig_cap:
            continue
        sig_count[sig] = sig_count.get(sig, 0) + 1
        chosen.append(r)
        if len(chosen) >= top_k:
            break
    return chosen


# ============================================================================
# input/output and execution
# ============================================================================


def _natural_key(s: str) -> list[Any]:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=PROJECT_ROOT, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"ERROR: input not found: {path}")
    return pd.read_csv(path, dtype={"id": str, "cond": str, "facet": str})


def _require_cfg(config: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")
    ev = config.get("evaluate", {})
    for k in ("delta_gamma", "reference_relax", "relax_generated", "novelty"):
        if k not in ev:
            sys.exit(f"ERROR: config.evaluate.{k} is unset")
    dg = ev["delta_gamma"]
    need = ["delta_floor_Jm2", "eps_quantile", "eps_mult", "n_match_min", "dft_top_k", "dft_sig_cap",
            "dft_facet", "facets", "ev_per_a2_to_j_per_m2", "delta_aux_Jm2", "bulk_epa_json",
            "stage3_summary", "stage3_ref_stem", "dataset_csv", "checks", "topology"]
    missing = [k for k in need if k not in dg]
    if missing:
        sys.exit(f"ERROR: config.evaluate.delta_gamma missing key(s): {missing}")
    return gen_id, dg, ev


def mu_strained_default(config: dict[str, Any]) -> float:
    """MACE single point of the fcc 4-atom cubic cell of the strained lattice (a = dft.track_g.bulk_a_slab), divided by 4 (CPU)."""
    import relax_generated
    from ase.build import bulk

    a = config["dft"]["track_g"]["bulk_a_slab"]
    calc = relax_generated.load_calc(config, "cpu")
    at = bulk("Pt", "fcc", a=float(a), cubic=True)
    at.calc = calc
    return float(at.get_potential_energy()) / len(at)


def _stage3_refs(config: dict[str, Any], dg: dict[str, Any], root: Path) -> dict[str, float]:
    s3 = pd.read_csv(root / dg["stage3_summary"], dtype=str)
    s3["material_id"] = s3["src"].map(lambda p: Path(p).stem)
    out: dict[str, float] = {}
    for f in dg["facets"]:
        stem = dg["stage3_ref_stem"].format(facet=f)
        hit = s3[(s3["material_id"] == stem) & (s3["converged"] == "True")]
        if len(hit) != 1:
            sys.exit(f"ERROR: Stage 3 reference {stem!r}: expected 1 converged row, found {len(hit)}")
        out[f] = float(hit.iloc[0]["energy_eV"])
    return out


def execute(
    config: dict[str, Any],
    out_dir: Path,
    ref_dir: Path,
    project_root: Path = PROJECT_ROOT,
    mu_strained_fn: Callable[[dict[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Main body of 10g. run() decides the output location and calls it. For tests or dry runs before production, out_dir/ref_dir are replaced."""
    from pymatgen.io.ase import AseAtomsAdaptor

    import cut_topn
    import struct_utils

    gen_id, dg, ev = _require_cfg(config)
    conv = dg["ev_per_a2_to_j_per_m2"]
    nfix = ev["relax_generated"]["nfix"]
    facets = dg["facets"]
    out_stage10 = project_root / "10_evaluate" / "output" / gen_id

    # --- step 1: inner join of the inputs by (id,cond) ---
    rlx = _read_csv(out_stage10 / "relax_generated_summary.csv")
    pre = _read_csv(out_stage10 / "post_relax_epa.csv")
    nov = _read_csv(project_root / "10_evaluate" / "stats" / f"novelty_unique_postrelax_{gen_id}.csv")
    for name, d in (("relax_generated_summary", rlx), ("post_relax_epa", pre), ("novelty", nov)):
        if d.duplicated(subset=KEY).any():
            sys.exit(f"ERROR: {name}: duplicated (id,cond) keys")
    df = (
        rlx[KEY + ["facet", "energy_eV", "converged"]]
        .merge(pre[KEY + ["facet", "N_top"]], on=KEY, how="inner", validate="one_to_one", suffixes=("", "_pre"))
        .merge(nov[KEY + ["facet", "n_nonPt", "novel", "matched_ref_material_id"]],
               on=KEY, how="inner", validate="one_to_one", suffixes=("", "_nov"))
    )
    if len(df) != len(rlx) or len(df) != len(pre) or len(df) != len(nov):
        sys.exit(f"ERROR: join row counts differ: rlx={len(rlx)} pre={len(pre)} nov={len(nov)} joined={len(df)}")
    if not ((df["facet"] == df["facet_pre"]) & (df["facet"] == df["facet_nov"])).all():
        sys.exit("ERROR: facet disagrees across the joined inputs")
    if not df["converged"].astype(str).eq("True").all():
        sys.exit("ERROR: non-converged rows in relax_generated_summary.csv (Stage 10 gate requires all True)")
    df = df.drop(columns=["facet_pre", "facet_nov", "converged"])
    df["N_top"] = df["N_top"].astype(int)
    df["N"] = df["N_top"] + nfix
    df["energy_eV"] = df["energy_eV"].astype(float)
    df["n_nonPt"] = df["n_nonPt"].astype(int)
    df["novel"] = df["novel"].astype(str)
    df["matched_ref_material_id"] = df["matched_ref_material_id"].fillna("").astype(str)

    # --- step 2: reference and mu ---
    refsum = pd.read_csv(ref_dir / "reference_relax_summary.csv", dtype={"name": str})
    refrow = {r["name"]: r for r in refsum.to_dict("records")}
    pristine_path = {f: project_root / ev["reference_relax"]["inputs"][f"ref_{f}"] for f in facets}
    e_ref = {f: float(refrow[f"ref_{f}"]["energy_eV"]) for f in facets}
    n_ref = {f: int(refrow[f"ref_{f}"]["n_atoms"]) for f in facets}
    pristine = {f: read(str(pristine_path[f])) for f in facets}
    area = {f: float(np.linalg.norm(np.cross(pristine[f].cell[0], pristine[f].cell[1]))) for f in facets}
    ref_relaxed = {f: read(str(ref_dir / f"ref_{f}_relaxed.cif")) for f in facets}
    with open(project_root / dg["bulk_epa_json"], encoding="utf-8") as fh:
        mu = float(json.load(fh)["epa_eV"])
    e_stage3_ref = _stage3_refs(config, dg, project_root)

    # --- for W4: read each generated structure and check the consistency of the atom count and the agreement of the lower layers ---
    conv_dir = out_stage10 / "relax" / "converged"
    atoms_by_key: dict[tuple[str, str], Any] = {}
    lower_ok: list[bool] = []
    max_disp_all: list[float] = []
    ck = dg["checks"]
    for r in df.itertuples(index=False):
        cif = conv_dir / r.cond / f"{r.id}_relaxed.cif"
        if not cif.exists():
            sys.exit(f"ERROR: relaxed CIF not found: {cif}")
        at = read(str(cif))
        if len(at) != r.N:
            sys.exit(f"ERROR: {cif}: {len(at)} atoms != N_top+nfix = {r.N} (post_relax_epa.csv)")
        md, _bij, ok = lower_layer_check(at, ref_relaxed[r.facet], nfix, ck["w4_tol_A"])
        lower_ok.append(ok)
        max_disp_all.append(md)
        atoms_by_key[(r.id, r.cond)] = at
    df["lower_ok"] = lower_ok

    # --- step 4: Delta-gamma and exclusion ---
    ms_fn = mu_strained_fn or mu_strained_default
    mu_s = float(ms_fn(config))
    tbl = compute_rows(df, e_ref, n_ref, area, mu, conv, mu_strained=mu_s)

    # --- step 5: agreement with the clean slab ---
    matcher = struct_utils.build_matcher(ev["novelty"])
    n_top_clean = {f: n_ref[f] - nfix for f in facets}
    clean_top = {f: AseAtomsAdaptor.get_structure(cut_topn.cut_topn_atoms(ref_relaxed[f], n_top_clean[f]))
                 for f in facets}
    struct_cache: dict[tuple[str, str], Any] = {}

    def _top_struct(key: tuple[str, str], n_top: int) -> Any:
        if key not in struct_cache:
            struct_cache[key] = AseAtomsAdaptor.get_structure(cut_topn.cut_topn_atoms(atoms_by_key[key], n_top))
        return struct_cache[key]

    match = []
    for r in tbl.itertuples(index=False):
        ok = (r.excluded == "" and r.n_nonPt == 0 and r.N_top == n_top_clean[r.facet])
        if ok:
            ok = bool(matcher.fit(_top_struct((r.id, r.cond), r.N_top), clean_top[r.facet]))
        match.append(ok)
    tbl["pristine_match"] = match

    th: dict[str, Any] = {}
    for f in facets:
        sel = tbl[(tbl["facet"] == f) & tbl["pristine_match"]]
        th[f] = eps_delta(
            [abs(v) for v in sel["dgamma_Jm2"].tolist()],
            dg["delta_floor_Jm2"], dg["eps_mult"], dg["eps_quantile"], dg["n_match_min"],
        )
    delta_f = tbl["facet"].map({f: th[f]["delta"] for f in facets})

    # --- step 6: sub_pristine ---
    tbl["sub_pristine"] = (tbl["dgamma_Jm2"] < -delta_f) & (tbl["excluded"] == "")
    strained_sub = (tbl["dgamma_strained_Jm2"] < -delta_f) & (tbl["excluded"] == "")

    # --- step 3: self-checks W1-W5 (includes the controls and W2b, so evaluated here) ---
    ctrl = {}
    for name in ("ctrl_111_vac", "ctrl_111_ad"):
        rr = refrow[name]
        ctrl[name] = float(dgamma_Jm2(float(rr["energy_eV"]), e_ref["111"], int(rr["n_atoms"]),
                                      n_ref["111"], mu, area["111"], conv))
    ref_self = {f: float(dgamma_Jm2(e_ref[f], e_ref[f], n_ref[f], n_ref[f], mu, area[f], conv)) for f in facets}
    wr = ck["w2b_row"]
    sel_b = tbl[(tbl["id"] == wr["id"]) & (tbl["cond"] == wr["cond"]) & (tbl["facet"] == wr["facet"])]
    w2b_note = "configured row"
    if len(sel_b) == 1 and int(sel_b.iloc[0]["N_top"]) == wr["n_top"] and sel_b.iloc[0]["excluded"] == "":
        w2b_row = sel_b.iloc[0]
    else:
        alt = tbl[(tbl["facet"] == wr["facet"]) & (tbl["N_top"] == wr["n_top"]) & tbl["pristine_match"]]
        if alt.empty:
            w2b_row = None
        else:
            w2b_row = alt.loc[sorted(alt.index, key=lambda i: _natural_key(alt.at[i, "id"]))[0]]
            w2b_note = f"fallback row id={w2b_row['id']} cond={w2b_row['cond']} (configured row unusable)"
    w2b_dg = None if w2b_row is None else float(w2b_row["dgamma_Jm2"])
    n_x1 = int((tbl["excluded"] == "X1").sum())
    n_x2 = int((tbl["excluded"] == "X2").sum())
    checks = self_checks(
        e_ref=e_ref, e_stage3_ref=e_stage3_ref, ref_self_dgamma=ref_self, w2b_dgamma=w2b_dg,
        ctrl_dgamma=ctrl, w4_n_mismatch=int((~df["lower_ok"]).sum()), w4_n_total=len(df),
        n_rows=len(tbl), n_x1=n_x1, n_x2=n_x2, n_valid=int(tbl["dgamma_Jm2"].notna().sum()), cfg=dg,
    )
    checks["W2"]["observed"]["w2b_row"] = w2b_note
    checks["W4"]["observed"]["max_displacement_A"] = float(max(max_disp_all)) if max_disp_all else None
    g38_0 = worst([c["verdict"] for c in checks.values()])

    verdict: dict[str, Any] = {
        "gen_id": gen_id,
        "generated_at": datetime.datetime.now().astimezone().isoformat(),
        "git_head": _git_head(),
        "checks": checks,
        "G38-0": g38_0,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    verdict_path = out_dir / "delta_gamma_mace_verdict.json"
    if g38_0 == "FAIL":
        verdict_path.write_text(json.dumps(verdict, indent=2, ensure_ascii=False, default=str))
        sys.exit(
            f"ERROR: 10g self-check FAIL ({[k for k, c in checks.items() if c['verdict'] == 'FAIL']}); "
            f"only {verdict_path.name} was written (design 38 §3-3 step 3)."
        )
    verdict["G38-1"] = {f: {"verdict": th[f]["verdict"], "n_match": th[f]["n_match"]} for f in facets}

    # --- step 7: sensitivity of mu ---
    valid = tbl["dgamma_Jm2"].notna()
    sens = {
        "mu_MACE": mu, "mu_MACE_strained": mu_s, "strained_a_A": config["dft"]["track_g"]["bulk_a_slab"],
        "max_abs_diff_Jm2": float((tbl["dgamma_strained_Jm2"] - tbl["dgamma_Jm2"]).abs().max()),
        "n_sub_pristine_changed": int((tbl["sub_pristine"] != strained_sub).sum()),
    }

    # --- step 8: topology label of (110) ---
    tc = dg["topology"]
    z_ref = reference_layer_z(ref_relaxed["110"], tc["layer_tol_A"])
    labels, o6s, o7s, o8s = [], [], [], []
    for r in tbl.itertuples(index=False):
        if r.facet == "110" and r.excluded == "":
            t = topology(atoms_by_key[(r.id, r.cond)], nfix, z_ref, dg)
            labels.append(t["label"]); o6s.append(_occ_str(t["occ_L6"]))
            o7s.append(_occ_str(t["occ_L7"])); o8s.append(_occ_str(t["occ_L8"]))
        else:
            labels.append(""); o6s.append(""); o7s.append(""); o8s.append("")
    tbl["topo_label"], tbl["occ_L6"], tbl["occ_L7"], tbl["occ_L8"] = labels, o6s, o7s, o8s

    # --- step 9: DFT candidates ---
    cand_rows = [
        {"id": r.id, "cond": r.cond, "dgamma_Jm2": r.dgamma_Jm2, "N_top": r.N_top, "occ_L7": r.occ_L7,
         "occ_L8": r.occ_L8, "topo_label": r.topo_label, "novel": r.novel}
        for r in tbl.itertuples(index=False)
        if r.facet == dg["dft_facet"] and r.excluded == "" and r.sub_pristine
    ]

    def _fit(a: dict[str, Any], b: dict[str, Any]) -> bool:
        if a["N_top"] != b["N_top"]:
            return False
        return bool(matcher.fit(_top_struct((a["id"], a["cond"]), a["N_top"]),
                                _top_struct((b["id"], b["cond"]), b["N_top"])))

    n_distinct_110 = len(dedup_greedy(cand_rows, _fit))
    chosen = select_candidates(cand_rows, _fit, dg["dft_top_k"], dg["dft_sig_cap"])
    dft_root = project_root / "11_dft" / "output" / gen_id / "relax"
    cand_out = []
    for rank, r in enumerate(chosen, start=1):
        outcar = dft_root / r["cond"] / r["id"] / "OUTCAR"
        existing = outcar.exists() and "reached required accuracy" in outcar.read_text(errors="replace")
        cand_out.append({"rank": rank, "id": r["id"], "cond": r["cond"], "dgamma_Jm2": r["dgamma_Jm2"],
                         "topo_label": r["topo_label"], "novel": r["novel"], "dft_existing": bool(existing)})
    verdict["G38-2"] = {"verdict": g38_2_verdict(len(cand_out)), "n_candidates": len(cand_out),
                        "n_sub_pristine_110": len(cand_rows)}

    # auxiliary delta table (not used for the decision)
    arm = np.where(tbl["cond"] == "uncond", "uncond", "cond")
    aux: dict[str, Any] = {}
    for d in dg["delta_aux_Jm2"]:
        aux[str(d)] = {
            f: {a: int(((tbl["facet"] == f) & (arm == a) & (tbl["dgamma_Jm2"] < -d) & (tbl["excluded"] == "")).sum())
                for a in ("cond", "uncond")}
            for f in facets
        }

    # --- step 10: baseline rate of the training data ---
    train = _train_baseline(config, dg, project_root, e_stage3_ref, area, n_ref, mu, nfix, th)

    # --- step 11: output ---
    tbl_out = tbl.copy()
    tbl_out["occ_L6"] = tbl_out["occ_L6"]
    tbl_out[OUT_COLUMNS].to_csv(out_dir / "delta_gamma_mace.csv", index=False, lineterminator="\n")
    (out_dir / "delta_gamma_thresholds.json").write_text(json.dumps({
        "facets": th, "mu_sensitivity": sens, "aux_delta_counts": aux,
        "excluded_counts": {"X1": n_x1, "X2": n_x2},
        "n_distinct_sub_pristine_110": n_distinct_110,
        "train_rates": train["rates"], "train_join": train["join"],
        "topology_z_ref": {str(k): v for k, v in z_ref.items()},
    }, indent=2, ensure_ascii=False, default=str))
    with open(out_dir / "dft_candidates_G.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "id", "cond", "dgamma_Jm2", "topo_label", "novel", "dft_existing"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(cand_out)
    train["table"].to_csv(out_dir / "delta_gamma_train.csv", index=False, lineterminator="\n")
    verdict_path.write_text(json.dumps(verdict, indent=2, ensure_ascii=False, default=str))
    print(
        f"[10g] rows={len(tbl)} X1={n_x1} X2={n_x2} G38-0={g38_0} "
        f"G38-1={ {f: th[f]['verdict'] for f in facets} } G38-2={verdict['G38-2']['verdict']} "
        f"candidates={len(cand_out)} -> {out_dir}"
    )
    return verdict


def _train_baseline(
    config: dict[str, Any], dg: dict[str, Any], root: Path, e_stage3_ref: dict[str, float],
    area: dict[str, float], n_ref: dict[str, int], mu: float, nfix: int, th: dict[str, Any],
) -> dict[str, Any]:
    """Delta-gamma_train of the training data (dataset.csv) (based on the Stage 3 relaxation energy).
    Join: dataset.material_id == stem(relax_summary.src) (the same convention as build_provenance_index of 04_dataset/scripts/build_dataset.py).
    N = n_atoms + dataset.cut_remove_bottom."""
    conv = dg["ev_per_a2_to_j_per_m2"]
    ds = pd.read_csv(root / dg["dataset_csv"], dtype={"material_id": str, "facet": str, "split": str})
    s3 = pd.read_csv(root / dg["stage3_summary"], dtype=str)
    s3["material_id"] = s3["src"].map(lambda p: Path(p).stem)
    s3 = s3[s3["converged"] == "True"].drop_duplicates(subset="material_id")
    j = ds.merge(s3[["material_id", "energy_eV"]], on="material_id", how="left", suffixes=("", "_s3"))
    n_unjoined = int(j["energy_eV"].isna().sum())
    print(f"[10g] train join: key=material_id==stem(src), dataset={len(ds)} joined={len(j) - n_unjoined} unjoined={n_unjoined}")
    j = j[j["energy_eV"].notna()].copy()
    j["energy_eV"] = j["energy_eV"].astype(float)
    cut = config["dataset"]["cut_remove_bottom"]
    j["N"] = j["n_atoms"].astype(int) + cut
    j["E_ref"] = j["facet"].map(e_stage3_ref)
    j["area_A2"] = j["facet"].map(area)
    nr = j["facet"].map(n_ref)
    j["dgamma_train_Jm2"] = (j["energy_eV"] - j["E_ref"] - (j["N"] - nr) * mu) / j["area_A2"] * conv
    j["delta_f"] = j["facet"].map({f: th[f]["delta"] for f in th})
    j["sub_pristine"] = j["dgamma_train_Jm2"] < -j["delta_f"]
    rates: dict[str, Any] = {}
    for f in th:
        rates[f] = {}
        for sp, g in j[j["facet"] == f].groupby("split"):
            k = int(g["sub_pristine"].sum())
            rates[f][sp] = {"n": int(len(g)), "k": k, "rate": k / len(g) if len(g) else None}
    table = j[["material_id", "split", "facet", "N", "energy_eV", "E_ref", "area_A2",
               "dgamma_train_Jm2", "delta_f", "sub_pristine"]]
    return {"table": table, "rates": rates,
            "join": {"n_dataset": int(len(ds)), "n_unjoined": n_unjoined, "key": "material_id == stem(src)"}}


def run(config: dict[str, Any]) -> None:
    gen_id, _dg, ev = _require_cfg(config)
    base = PROJECT_ROOT / "10_evaluate" / "output" / gen_id
    ref_dir = base / ev["reference_relax"]["out_subdir"]
    if not (ref_dir / "10f_DONE").exists():
        sys.exit(f"ERROR: {ref_dir / '10f_DONE'} not found. Run --substage 10f first (design 38 §3-1).")
    execute(config, base / "delta_gamma", ref_dir)
