#!/usr/bin/env python3
"""Stage 4: dataset construction (post-relax dedup -> cut -> surface label ->
EPA label -> split), single unified flow.

Ported from (integrated sources; their functions are merged as
reference implementations, not copied directly):
  - post-relax dedup: ${PROJECT_ROOT}/MatterGen_Pt_v2/03_dataset/scripts/post_relax_dedup.py
  - cut:              ${PROJECT_ROOT}/MatterGen_Pt_v2/03_dataset/scripts/cut18.py
  - EPA label:        ${PROJECT_ROOT}/MatterGen_Pt_v2/03_dataset/scripts/build_epa_labels.py
  - split:            ${PROJECT_ROOT}/MatterGen_Pt_v2/03_dataset/scripts/split_merged_356.py

Changes made when porting:
  - The 4 scripts are merged into a single flow (the old double flow 193/189 is abolished)
  - All parameters are injected from pipeline.yaml (sm_presets.dedup_postrelax,
    dataset.cut_remove_bottom, dataset.split, etc.)
  - The cutting method is changed from "keep the top 18 in z" to "remove 45 atoms in ascending z".
    assert input N in [61,65], remaining N = N-45 in [16,20]
  - The surface label is changed from the fixed z-rank-9 rule to a geometry-based one (z-gap layer clustering)
  - The EPA label is computed on the SP-EPA of the cut unit (N=16-20) throughout. assert N in [16,20]
  - The split stratification key is replaced from the old gamma terciles by EPA terciles (the gamma step is abolished entirely)
  - The stratification key of the post-relax dedup is changed from facet alone to facet x number of atoms N (N varies with the number of defects,
    so N=61-65 can still be mixed after relaxation. SM comparison is limited to structures with the same number of atoms, on the safe side)
  - The assignment of representative selection and source/facet/n_vac/n_ad is restored by joining the
    representative path of 02_dedup/output/*_groups.csv (which contains {facet}_{sym|asym}/...) and
    01_enumerate/output/enumerate_ledger.csv (filename, facet, mode, n_vac, n_ad, n_atoms)
    via 03_relax/output/relax_summary.csv (there is no equivalent of the old gamma_labels.csv
    in this pipeline, so the provenance is reconstructed in a traceable form)

Processing flow (main):
  Step 1: post-relax dedup (SM: sm_presets.dedup_postrelax, stratified by facet x number of atoms)
  Step 2: cutting of the generation unit (remove dataset.cut_remove_bottom atoms in ascending z)
  Step 3: surface label (geometry-based, z-gap layer clustering)
  Step 4: EPA label (MACE SP of the cut unit -> EPA = E_SP / N, N in [16,20])
  Step 5: split (stratified by source x facet x EPA tercile, seed=dataset.split.seed, ratio=dataset.split.ratio)

Output: 04_dataset/output/dataset.csv, 04_dataset/output/sigma_train.json,
      04_dataset/output/postrelax_groups.csv, 04_dataset/output/cut/*.cif

Usage:
  python build_dataset.py --config <pipeline.yaml> [--device cuda|cpu]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ase.io import read as ase_read
from ase.io import write as ase_write

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PAD = 12.0  # vacuum-normalization padding [A] for the post-relax dedup (follows the old post_relax_dedup.py)


# --------------------------------------------------------------------------
# config / io helpers
# --------------------------------------------------------------------------


def load_config(config_path: str) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        sys.exit(f"ERROR: config not found: {path}")
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        sys.exit(f"ERROR: {path} did not parse to a mapping.")
    return config


def resolve_mace_model(mace_model_cfg: dict[str, Any]) -> str | None:
    """Same approach as 00_raw/scripts/run.py and 03_relax/scripts/relax_slabs.py."""
    path = mace_model_cfg.get("path")
    if path is None or path == "<FILL>":
        print(
            "WARNING: external.mace_model.path is unset (\"<FILL>\"); "
            "falling back to mace_mp() default model."
        )
        return None
    return path


def load_mace_calc(config: dict[str, Any], device: str):
    from mace.calculators import mace_mp

    mace_cfg = config["external"]["mace_model"]
    model = resolve_mace_model(mace_cfg)
    return mace_mp(model=model, device=device, default_dtype="float64", head=mace_cfg["head"])


# --------------------------------------------------------------------------
# provenance join: 03_relax converged set -> facet/source/n_vac/n_ad
# --------------------------------------------------------------------------


def load_relax_summary() -> dict[str, dict[str, str]]:
    """Turn 03_relax/output/relax_summary.csv into a dict relaxed_cif path -> row.
    Only rows with converged=='True' (downstream refers only to converged/).
    """
    summary_path = PROJECT_ROOT / "03_relax" / "output" / "relax_summary.csv"
    if not summary_path.exists():
        sys.exit(f"ERROR: {summary_path} not found. Run Stage 3 first.")
    rows: dict[str, dict[str, str]] = {}
    with open(summary_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("converged") == "True" and row.get("relaxed_cif"):
                rows[row["relaxed_cif"]] = row
    return rows


def load_enumerate_ledger() -> dict[str, dict[str, str]]:
    """Turn 01_enumerate/output/enumerate_ledger.csv into a dict filename(stem) -> row."""
    ledger_path = PROJECT_ROOT / "01_enumerate" / "output" / "enumerate_ledger.csv"
    if not ledger_path.exists():
        sys.exit(f"ERROR: {ledger_path} not found. Run Stage 1 first.")
    rows: dict[str, dict[str, str]] = {}
    with open(ledger_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[Path(row["filename"]).stem] = row
    return rows


def infer_source(src_path: str) -> str:
    """Restore source (sym/asym) from the src path of a 02_dedup representative
    (.../01_enumerate/output/{facet}_{sym|asym}/...).
    """
    for part in Path(src_path).parts:
        if part.endswith("_sym"):
            return "sym"
        if part.endswith("_asym"):
            return "asym"
    return "unknown"


def build_provenance_index() -> list[dict[str, Any]]:
    """For each converged 03_relax structure, restore facet/source/n_vac/n_ad/material_id/energy_eV
    via relax_summary.csv (src = 02_dedup representative path) + enumerate_ledger.csv.
    """
    relax_rows = load_relax_summary()
    ledger = load_enumerate_ledger()

    entries: list[dict[str, Any]] = []
    n_ledger_miss = 0
    for relaxed_cif, row in relax_rows.items():
        src = row["src"]  # 02_dedup representative path (= original enumerate CIF)
        stem = Path(src).stem
        source = infer_source(src)
        ledger_row = ledger.get(stem)
        if ledger_row is None:
            n_ledger_miss += 1
            continue
        entries.append(
            {
                "material_id": stem,
                "facet": ledger_row["facet"],
                "source": source,
                "n_vac": ledger_row["n_vac"],
                "n_ad": ledger_row["n_ad"],
                "relaxed_cif": relaxed_cif,
                "energy_eV": float(row["energy_eV"]),
            }
        )
    if n_ledger_miss:
        print(f"  WARNING: {n_ledger_miss} relaxed structures had no enumerate_ledger match (skipped)")
    return entries


# --------------------------------------------------------------------------
# Step 1: post-relax dedup
# --------------------------------------------------------------------------


def vac_normalize(atoms):
    """Vacuum normalization: shrink c to the atomic z thickness + PAD and re-centre the slab (follows the old post_relax_dedup.py)."""
    a = atoms.copy()
    z = a.positions[:, 2]
    thick = z.max() - z.min()
    cnew = thick + PAD
    cell = a.cell.array.copy()
    cell[2] = [0.0, 0.0, cnew]
    a.set_cell(cell, scale_atoms=False)
    a.positions[:, 2] -= z.min() - PAD / 2.0
    return a


def step1_postrelax_dedup(
    entries: list[dict[str, Any]], sm_cfg: dict[str, Any], out_dir: Path
) -> list[dict[str, Any]]:
    """Stratify by facet x number of atoms N and run SM matching. Each cluster representative = minimum energy.
    Write the group ledger to postrelax_groups.csv and return the list of representative entries.
    """
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.ase import AseAtomsAdaptor

    SM = StructureMatcher(
        ltol=sm_cfg["ltol"], stol=sm_cfg["stol"], angle_tol=sm_cfg["angle_tol"],
        primitive_cell=False, scale=sm_cfg["scale"], attempt_supercell=False,
    )

    # stratify by facet x number of atoms N (the input N does not change by relaxation = one of 61-65)
    strata: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        natom = len(ase_read(e["relaxed_cif"]))
        e["_natom"] = natom
        strata[(e["facet"], natom)].append(e)

    group_rows = []
    representatives: list[dict[str, Any]] = []
    for (facet, natom), members in sorted(strata.items()):
        structs = []
        for m in members:
            at = vac_normalize(ase_read(m["relaxed_cif"]))
            structs.append(AseAtomsAdaptor.get_structure(at))

        clusters: list[dict[str, Any]] = []
        for i, s in enumerate(structs):
            placed = False
            for cl in clusters:
                if SM.fit(structs[cl["rep_i"]], s):
                    cl["members"].append(i)
                    placed = True
                    break
            if not placed:
                clusters.append({"rep_i": i, "members": [i]})

        for gid, cl in enumerate(clusters):
            mids = [members[i]["material_id"] for i in cl["members"]]
            rep_i = min(cl["members"], key=lambda i: members[i]["energy_eV"])
            rep_mid = members[rep_i]["material_id"]
            for mid in mids:
                group_rows.append(
                    {"facet": facet, "natom": natom, "group_id": f"{facet}_{natom}_{gid}", "representative": rep_mid, "member": mid}
                )
            representatives.append(members[rep_i])

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "postrelax_groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["facet", "natom", "group_id", "representative", "member"])
        w.writeheader()
        w.writerows(group_rows)

    print(f"Step 1 post-relax dedup: {len(entries)} -> {len(representatives)} representatives")
    return representatives


# --------------------------------------------------------------------------
# Step 2: cut (D8: z-ascending remove-bottom-N)
# --------------------------------------------------------------------------


def step2_cut(entries: list[dict[str, Any]], n_remove_bottom: int, out_dir: Path) -> list[dict[str, Any]]:
    """Remove n_remove_bottom atoms in ascending z from the relaxed structure and cut out the generation unit.
    assert input N in [61,65], remaining N = N-n_remove_bottom in [16,20].
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cut_entries = []
    for e in entries:
        a = ase_read(e["relaxed_cif"])
        n_in = len(a)
        assert 61 <= n_in <= 65, f"{e['relaxed_cif']}: input N={n_in} out of [61,65]"
        z = a.get_positions()[:, 2]
        order = np.argsort(z)  # ascending z
        keep_idx = order[n_remove_bottom:]  # remove the lowest n_remove_bottom -> keep the rest
        cut = a[keep_idx]
        n_out = len(cut)
        assert 16 <= n_out <= 20, (
            f"{e['relaxed_cif']}: cut N={n_out} out of [16,20] "
            f"(input N={n_in}, removed={n_remove_bottom})"
        )
        out_cif = out_dir / f"{e['material_id']}_cut.cif"
        ase_write(out_cif, cut)
        e = dict(e)
        e["cut_cif"] = str(out_cif)
        e["n_atoms"] = n_out
        cut_entries.append(e)
    print(f"Step 2 cut (remove_bottom={n_remove_bottom}): {len(cut_entries)} structures")
    return cut_entries


# --------------------------------------------------------------------------
# Step 3: surface label (D2: geometric layer clustering)
# --------------------------------------------------------------------------


def geometric_surface_label(cut_cif_path: str, z_gap_A: float) -> list[bool]:
    """Assign a geometry-based surface label to the cut structure.

    Definition:
      adatom + outermost atomic layer = True / atomic layers on the bulk side = False
      The cut unit is "2 atomic layers - vacancies + adatoms", so this is
      equivalent to "only the lowest z layer is False, all the others are True".

    The layers are split by the **absolute gap in Cartesian z (A)**. With fractional coordinates, because
    the cut structure keeps the cell of the original slab (c=28.4-36.6 A), the effective threshold
    would fluctuate between 1.42 and 1.83 A from structure to structure and cut into the band of the Pt interlayer distance.
    """
    from pymatgen.core import Structure

    struct = Structure.from_file(cut_cif_path)
    n = len(struct)
    cart_z = np.array([site.coords[2] for site in struct])   # NOTE: coords, not frac_coords

    order = np.argsort(cart_z)
    sorted_z = cart_z[order]
    gaps = np.diff(sorted_z)

    above = np.where(gaps > z_gap_A)[0]
    if len(above) == 0:
        raise ValueError(
            f"{cut_cif_path}: no layer separation found "
            f"(max adjacent z-gap={gaps.max():.4f} A <= threshold={z_gap_A} A). "
            f"N={n}. The layers collapsed into one: either the threshold or the data is abnormal."
        )
    n_bottom = int(above[0]) + 1          # counted from the bottom up to the first break = layers on the bulk side

    surface = np.ones(n, dtype=bool)
    for sorted_pos in range(n_bottom):
        surface[order[sorted_pos]] = False
    return surface.tolist()


def step3_surface_label(entries: list[dict[str, Any]], z_gap_A: float) -> list[dict[str, Any]]:
    n_bottom_hist: dict[int, int] = {}
    for e in entries:
        surf = geometric_surface_label(e["cut_cif"], z_gap_A)
        e["surface"] = surf
        nb = len(surf) - sum(surf)
        n_bottom_hist[nb] = n_bottom_hist.get(nb, 0) + 1
    print(f"Step 3 surface label (geometric, |dz|>{z_gap_A} A, bottom-layer=False): {len(entries)} structures")
    print(f"  bottom-layer size histogram: {dict(sorted(n_bottom_hist.items()))}")
    for nb, cnt in sorted(n_bottom_hist.items()):
        if nb != 9:
            print(f"  NOTE: {cnt} structure(s) have bottom layer of {nb} atoms (expected 9) "
                  f"- possible atom movement across layers. Recorded only; not stopping")
    return entries


# --------------------------------------------------------------------------
# Step 4: EPA label
# --------------------------------------------------------------------------


def step4_epa_label(entries: list[dict[str, Any]], calc) -> list[dict[str, Any]]:
    """MACE SP of the cut unit -> EPA = E_SP / N. assert N in [16,20]."""
    for e in entries:
        a = ase_read(e["cut_cif"])
        n = len(a)
        assert 16 <= n <= 20, f"{e['cut_cif']}: N={n} out of [16,20]"
        assert n == e["n_atoms"], f"{e['cut_cif']}: N mismatch {n} != {e['n_atoms']}"
        a.calc = calc
        e_sp = float(a.get_potential_energy())
        e["sp_energy_eV"] = e_sp
        e["epa_eV"] = e_sp / n
    print(f"Step 4 EPA label: {len(entries)} structures")
    return entries


# --------------------------------------------------------------------------
# Step 5: split (D9: source x facet x EPA tercile stratification)
# --------------------------------------------------------------------------


def step5_split(entries: list[dict[str, Any]], split_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Stratify by source (sym/asym) x facet x EPA tercile and assign train/val/test.
    The ratio and seed are injected from dataset.split of pipeline.yaml.
    """
    import random

    seed = split_cfg["seed"]
    ratio = split_cfg["ratio"]

    by_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_group[(e["source"], e["facet"])].append(e)

    strata: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for (src, fac), rs in by_group.items():
        epa_vals = np.array([r["epa_eV"] for r in rs])
        if len(rs) >= 3:
            q1, q2 = np.quantile(epa_vals, [1 / 3, 2 / 3])
        else:
            q1 = q2 = epa_vals.max()
        for r in rs:
            v = r["epa_eV"]
            t = 0 if v <= q1 else (1 if v <= q2 else 2)
            strata[(src, fac, t)].append(r)

    rng = random.Random(seed)
    for key in sorted(strata.keys()):
        rs = strata[key][:]
        rng.shuffle(rs)
        n = len(rs)
        n_train = round(n * ratio[0])
        n_val = round(n * ratio[1])
        for i, r in enumerate(rs):
            if i < n_train:
                r["split"] = "train"
            elif i < n_train + n_val:
                r["split"] = "val"
            else:
                r["split"] = "test"

    n_train = sum(1 for e in entries if e["split"] == "train")
    n_val = sum(1 for e in entries if e["split"] == "val")
    n_test = sum(1 for e in entries if e["split"] == "test")
    print(f"Step 5 split: train={n_train} val={n_val} test={n_test} (total={len(entries)})")
    return entries


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4: dataset construction")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    config = load_config(args.config)
    sm_cfg = config["sm_presets"]["dedup_postrelax"]
    dataset_cfg = config["dataset"]
    n_remove_bottom = dataset_cfg["cut_remove_bottom"]
    z_gap_A = dataset_cfg["surface_z_gap_A"]     # <- stop with KeyError. Do not use .get(..., 0.5)

    out_dir = PROJECT_ROOT / "04_dataset" / "output"
    cut_dir = out_dir / "cut"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Provenance join: 03_relax converged set -> facet/source/n_vac/n_ad
    entries = build_provenance_index()
    if not entries:
        sys.exit("ERROR: no provenance entries built (check Stage 1/2/3 outputs)")
    print(f"Loaded {len(entries)} converged structures with provenance")

    # Step 1: post-relax dedup
    entries = step1_postrelax_dedup(entries, sm_cfg, out_dir)

    # Step 2: cut (D8)
    entries = step2_cut(entries, n_remove_bottom, cut_dir)

    # Step 3: surface label (D2)
    entries = step3_surface_label(entries, z_gap_A)

    # Step 4: EPA label
    calc = load_mace_calc(config, args.device)
    entries = step4_epa_label(entries, calc)

    # Step 5: split (D9)
    entries = step5_split(entries, dataset_cfg["split"])

    # --- outputs ---
    dataset_csv = out_dir / "dataset.csv"
    fieldnames = [
        "material_id", "facet", "source", "n_vac", "n_ad", "n_atoms",
        "epa_eV", "surface", "split", "cut_cif",
    ]
    with open(dataset_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for e in entries:
            w.writerow(
                {
                    "material_id": e["material_id"],
                    "facet": e["facet"],
                    "source": e["source"],
                    "n_vac": e["n_vac"],
                    "n_ad": e["n_ad"],
                    "n_atoms": e["n_atoms"],
                    "epa_eV": f"{e['epa_eV']:.6f}",
                    "surface": json.dumps(e["surface"]),
                    "split": e["split"],
                    "cut_cif": e["cut_cif"],
                }
            )
    print(f"-> {dataset_csv} ({len(entries)} rows)")

    epa_values = np.array([e["epa_eV"] for e in entries])
    train_epa = np.array([e["epa_eV"] for e in entries if e["split"] == "train"])
    sigma_train = {
        "sigma_train_eV": float(train_epa.std(ddof=0)),
        "ddof": 0,
        "population": "train split EPA values",
        "n_train": int(len(train_epa)),
        "mean_all_eV": float(epa_values.mean()),
        "std_all_eV": float(epa_values.std(ddof=0)),
        "n_all": int(len(epa_values)),
    }
    sigma_path = out_dir / "sigma_train.json"
    with open(sigma_path, "w", encoding="utf-8") as f:
        json.dump(sigma_train, f, indent=2)
    print(f"-> {sigma_path} (sigma_train={sigma_train['sigma_train_eV']:.4f} eV)")

    dataset_id = f"ds-{__import__('datetime').date.today().strftime('%Y%m%d')}-N{len(entries)}"
    print(f"dataset_id (for registry, not auto-written): {dataset_id}")
    print("Stage 4 complete.")


if __name__ == "__main__":
    main()
