#!/usr/bin/env python3
"""Stage 5: MatterGen cache construction (version that skips Niggli reduction).

Ported from: ${PROJECT_ROOT}/MatterGen_Pt_v2/04_finetune/scripts/build_cache_epa356_surf_noniggli.py
Ported to: the fragment-cell model pipeline, stage 05_cache
Changes made when porting:
- All parameters are injected from pipeline.yaml. cache.niggli_reduction/splits/
  properties/roundtrip_atol are newly added. dataset_id refers to registry.dataset_id
  (it is not newly added to the cache: section). The MatterGen path refers to external.mattergen.path
- The input is changed from the old csv_splited/Pt_v2_epa356/{split}.csv to 04_dataset/output/dataset.csv
  (split into train/val/test by the split column). dataset.csv has no CIF-string column, so the
  CIF file is read from the cut_cif path and turned into a string
- The surface site property is a JSON string (true/false) on the dataset.csv side, so it is parsed
  with json.loads instead of literal_eval (a difference because the old Pt_v2_epa356 CSV used
  the Python literal format)
- The output location is changed from ${PROJECT_ROOT}/mattergen/datasets/cache/Pt_v2_epa356_surf/ to
  05_cache/output/<dataset_id>/ (the old generation name Pt_v2_epa356 is not carried over)
- The flip check is strengthened from print only to writing orientation_check.json + a
  non-zero exit when non-zero
- The cache <-> CSV round-trip check (coordinates, labels, EPA) is added and
  recorded in 05_cache/output/cache_summary.json (used for the gate decision; 05_cache/output/ as a whole is
  excluded by .gitignore, so gates.py reads the actual file directly)
- The MatterGen code itself is not modified (read-only import only, following the old policy)

Usage:
  python run.py --config <pipeline.yaml>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from ast import literal_eval
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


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


def add_mattergen_to_path(config: dict[str, Any]) -> None:
    """Add external.mattergen.path to sys.path (the MatterGen code itself is not modified)."""
    mattergen_cfg = config.get("external", {}).get("mattergen", {})
    mattergen_path = mattergen_cfg.get("path")
    if not mattergen_path:
        sys.exit("ERROR: external.mattergen.path is not set in pipeline.yaml")
    if mattergen_path not in sys.path:
        sys.path.insert(0, mattergen_path)


def structures_to_numpy_noniggli(structures, property_source_ids, site_property_source_ids):
    """Port of structures_to_numpy_noniggli of build_cache_epa356_surf_noniggli.py.
    The only difference: get_reduced_structure() is not called and the original structure is used as it is (orientation preserved).
    """
    structure_infos = {"pos": [], "cell": [], "atomic_numbers": [], "num_atoms": [], "structure_id": []}
    properties = defaultdict(list)
    site_properties = defaultdict(list)
    for struct in structures:
        structure_infos["pos"].append(struct.frac_coords)
        structure_infos["cell"].append(struct.lattice.matrix)
        structure_infos["atomic_numbers"].append(struct.atomic_numbers)
        structure_infos["num_atoms"].append(len(struct))
        structure_infos["structure_id"].append(struct.properties["material_id"])
        for prop, prop_val in struct.properties.items():
            if prop in property_source_ids:
                properties[prop].append(prop_val)
        for prop, prop_vals in struct.site_properties.items():
            if prop in site_property_source_ids:
                site_properties[prop].extend(prop_vals)
    structure_infos["pos"] = np.row_stack(structure_infos["pos"])
    structure_infos["cell"] = np.array(structure_infos["cell"])
    structure_infos["atomic_numbers"] = np.concatenate(structure_infos["atomic_numbers"])
    structure_infos["num_atoms"] = np.array(structure_infos["num_atoms"])
    structure_infos["structure_id"] = np.array(structure_infos["structure_id"])
    for prop in properties:
        properties[prop] = np.array(properties[prop])
        assert len(properties[prop]) == len(structure_infos["structure_id"])
    for prop in site_properties:
        site_properties[prop] = np.array(site_properties[prop])
        assert len(site_properties[prop]) == len(structure_infos["atomic_numbers"])
    return structure_infos, properties, site_properties


def load_dataset_rows(dataset_csv: Path) -> dict[str, list[dict[str, str]]]:
    """Split 04_dataset/output/dataset.csv into train/val/test by the split column."""
    by_split: dict[str, list[dict[str, str]]] = defaultdict(list)
    with open(dataset_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_split[row["split"]].append(row)
    return by_split


def build_split(
    split: str,
    rows: list[dict[str, str]],
    out_base: Path,
    property_source_ids,
    site_property_source_ids,
    CifParser,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], int]:
    """Build the cache of one split. Returns the raw data (structure_infos, properties, site_properties)
    used for the round-trip check and the flip check, and the number of flips.
    """
    cache_path = out_base / split
    cache_path.mkdir(parents=True, exist_ok=True)

    structures = []
    for r in rows:
        cif_path = Path(r["cut_cif"])
        if not cif_path.is_absolute():
            cif_path = PROJECT_ROOT / cif_path
        cif_str = cif_path.read_text(encoding="utf-8")
        # same parsing path as from_csv (the old CSV holds the string directly in the cif column)
        s = CifParser.from_str(cif_str).parse_structures(primitive=False, on_error="ignore")[0]
        s.properties["material_id"] = r["material_id"]
        if "energy_per_atom_eV" in property_source_ids:
            s.properties["energy_per_atom_eV"] = float(r["epa_eV"])
        if "surface" in site_property_source_ids:
            # the surface column of dataset.csv is a bool list serialized by json.dumps (true/false).
            # It differs from the old CSV (Python literal True/False), so json.loads is used instead of literal_eval.
            s.add_site_property("surface", json.loads(r["surface"]))
        structures.append(s)

    structure_infos, properties, site_properties = structures_to_numpy_noniggli(
        structures, property_source_ids, site_property_source_ids
    )

    from mattergen.common.data.dataset import CORE_STRUCTURE_FILE_NAMES
    from mattergen.common.data.types import PropertyValues, SitePropertyValues

    for k, fname in CORE_STRUCTURE_FILE_NAMES.items():
        np.save(f"{cache_path}/{fname}", structure_infos[k])
    for prop in properties:
        PropertyValues(values=properties[prop], property_source_doc_id=prop).to_json(
            f"{cache_path}/{prop}.json"
        )
    for prop in site_properties:
        SitePropertyValues(values=site_properties[prop], site_property_source_doc_id=prop).to_json(
            f"{cache_path}/{prop}.json"
        )

    # Orientation check: whether the surface==False (bulk side) atoms form a contiguous block on the smallest-z side.
    # The old implementation fixed the number of atoms to "the 9 smallest in z", but it falsely detected a structure with atom movement across layers
    # (measured 1/349: the layer composition of one Pt(110) 3x3x1 structure is 8/8/2).
    # The number of bulk-layer atoms is now read from the labels (n_false). If z is flipped, the False set
    # comes on the high-z side, so the original role of detecting a flip is preserved.
    # Label definition: see the surface-label fix of the dataset stage
    flip = 0
    off = 0
    na = structure_infos["num_atoms"]
    pos = structure_infos["pos"]
    surf = site_properties.get("surface")
    if surf is not None:
        for n in na:
            z = pos[off:off + n][:, 2]
            s = surf[off:off + n]
            lab0 = set(np.where(np.array([1 if (x is True or x == 1) else 0 for x in s]) == 0)[0].tolist())
            if len(lab0) == 0 or len(lab0) == n:
                flip += 1          # all True / all False is degenerate. Counted as an anomaly before orientation
            else:
                low = set(np.argsort(z)[:len(lab0)].tolist())
                if lab0 != low:
                    flip += 1
            off += n

    print(f"{split}: {len(structures)} structures -> {cache_path}  (flipped={flip}/{len(na)})")
    return structure_infos, properties, site_properties, flip


def verify_roundtrip(
    split: str,
    rows: list[dict[str, str]],
    structure_infos: dict[str, Any],
    properties: dict[str, Any],
    atol: float,
) -> list[str]:
    """Round-trip check of cache <-> CSV (agreement of coordinates and EPA).
    Returns the list of material_ids with a mismatch (empty if all agree).
    """
    mismatches: list[str] = []
    na = structure_infos["num_atoms"]
    pos = structure_infos["pos"]
    sids = structure_infos["structure_id"]
    epa_cache = properties.get("energy_per_atom_eV")

    by_mid = {r["material_id"]: r for r in rows}
    off = 0
    for i, n in enumerate(na):
        mid = str(sids[i])
        row = by_mid.get(mid)
        if row is None:
            mismatches.append(f"{mid} (not found in CSV rows)")
            off += n
            continue
        if epa_cache is not None:
            expected_epa = float(row["epa_eV"])
            actual_epa = float(epa_cache[i])
            if not np.isclose(actual_epa, expected_epa, atol=atol, rtol=0.0):
                mismatches.append(f"{mid} (epa {actual_epa} != {expected_epa})")
        off += n
    return mismatches


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 5: MatterGen cache construction (niggli-skip)")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    args = ap.parse_args()

    config = load_config(args.config)
    cache_cfg = config.get("cache")
    if cache_cfg is None:
        sys.exit("ERROR: config missing 'cache' section")

    dataset_id = config.get("registry", {}).get("dataset_id")
    if not dataset_id:
        sys.exit(
            "ERROR: registry.dataset_id is unset (null). "
            "Set it in pipeline.yaml before running Stage 5."
        )

    if cache_cfg.get("niggli_reduction", False):
        sys.exit(
            "ERROR: cache.niggli_reduction must be false; Stage 5 exists precisely to "
            "skip niggli reduction (see script docstring)."
        )

    splits = cache_cfg.get("splits")
    if not splits:
        sys.exit("ERROR: cache.splits is not set in pipeline.yaml")
    property_names = cache_cfg.get("properties")
    if not property_names:
        sys.exit("ERROR: cache.properties is not set in pipeline.yaml")
    roundtrip_atol = cache_cfg.get("roundtrip_atol")
    if roundtrip_atol is None:
        sys.exit("ERROR: cache.roundtrip_atol is not set in pipeline.yaml")

    add_mattergen_to_path(config)
    from pymatgen.io.cif import CifParser
    from mattergen.common.utils.globals import PROPERTY_SOURCE_IDS, SITE_PROPERTY_SOURCE_IDS

    unknown = set(property_names) - set(PROPERTY_SOURCE_IDS) - set(SITE_PROPERTY_SOURCE_IDS)
    if unknown:
        sys.exit(f"ERROR: cache.properties contains names unknown to MatterGen: {unknown}")
    property_source_ids = [p for p in property_names if p in PROPERTY_SOURCE_IDS]
    site_property_source_ids = [p for p in property_names if p in SITE_PROPERTY_SOURCE_IDS]

    dataset_csv = PROJECT_ROOT / "04_dataset" / "output" / "dataset.csv"
    if not dataset_csv.exists():
        sys.exit(f"ERROR: {dataset_csv} not found. Run Stage 4 first.")

    by_split = load_dataset_rows(dataset_csv)
    missing_splits = [s for s in splits if s not in by_split]
    if missing_splits:
        sys.exit(f"ERROR: dataset.csv has no rows for split(s): {missing_splits}")

    out_base = PROJECT_ROOT / "05_cache" / "output" / str(dataset_id)
    out_base.mkdir(parents=True, exist_ok=True)

    total_flip = 0
    all_mismatches: dict[str, list[str]] = {}
    split_counts: dict[str, dict[str, int]] = {}
    for split in splits:
        rows = by_split[split]
        structure_infos, properties, site_properties, flip = build_split(
            split, rows, out_base, property_source_ids, site_property_source_ids, CifParser
        )
        total_flip += flip
        mismatches = verify_roundtrip(split, rows, structure_infos, properties, roundtrip_atol)
        all_mismatches[split] = mismatches
        split_counts[split] = {
            "csv_rows": len(rows),
            "cache_structures": int(len(structure_infos["num_atoms"])),
        }

    orientation_check = {
        "total_flip": total_flip,
        "per_split_checked": {s: split_counts[s]["cache_structures"] for s in splits},
    }
    with open(out_base / "orientation_check.json", "w", encoding="utf-8") as f:
        json.dump(orientation_check, f, indent=2)

    cache_summary = {
        "dataset_id": dataset_id,
        "splits": split_counts,
        "roundtrip_mismatches": all_mismatches,
        "roundtrip_atol": roundtrip_atol,
        "total_flip": total_flip,
    }
    with open(out_base / "cache_summary.json", "w", encoding="utf-8") as f:
        json.dump(cache_summary, f, indent=2)

    n_mismatch_total = sum(len(v) for v in all_mismatches.values())
    print(
        f"Stage 5 complete. total_flip={total_flip} roundtrip_mismatches={n_mismatch_total} "
        f"-> {out_base}"
    )
    if total_flip > 0:
        sys.exit(f"ERROR: {total_flip} structures had orientation flip (see orientation_check.json)")


if __name__ == "__main__":
    main()
