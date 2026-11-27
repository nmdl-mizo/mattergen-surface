#!/usr/bin/env python3
"""Stage 10b: novelty / unique decision + unwrap_z synthetic test (novelty_unique.py).

At the two evaluation points prerelax (CIFs right after Stage 7 generation) and postrelax (after the cutting of topn/ in 10a),
decide the novelty (against the 349 training references, regardless of split, `evaluate.novelty.reference_split:
all`) and the uniqueness (duplicate removal) within a cond.
Also output the `unwrap_z` synthetic test (a check of the discriminating power of the gate).

Input:
  prerelax:  07_generate/output/<gen_id>/generated_index.csv
             + <cond>/cif/<cif_name>
             + 08_epa_raw/output/<gen_id>/epa_raw.csv (n_nonPt carried over)
  postrelax: 10_evaluate/output/<gen_id>/topn/<cond>/<id>_topN.cif
             + 10_evaluate/output/<gen_id>/relax_generated_summary.csv (facet carried over)
             + 08_epa_raw/output/<gen_id>/epa_raw.csv (n_nonPt carried over)
  reference: cut_cif column of 04_dataset/output/dataset.csv (349 structures)

Output: 10_evaluate/stats/{novelty_unique_prerelax,novelty_unique_postrelax,
      unwrap_synthetic_test}_<gen_id>.csv
      columns: id, cond, facet, n_atoms, n_nonPt, novel, unique,
      matched_ref_material_id, matched_dup_id (n_nonPt is an added column)

Preprocessing order (strict): unwrap_z() -> vac_normalize().

Revision: in the full Stage 8 run, 23 of 2,944 structures
turned out to contain non-Pt atoms. The **calculation logic of novelty/unique is not changed**
(it is computed for all structures; non-Pt structures are not excluded. All 349 references are pure Pt, so non-Pt structures
become novel almost automatically by definition. Only the n_nonPt column is added, as a
visualization so that this is not misread as a novelty achievement).

Source (reference; following the self-containment rule, the logic was read and understood and then physically
re-implemented. Not imported): the old environment
${PROJECT_ROOT}/MatterGen_Pt_v2/06_evaluate/scripts/02_novelty.py:45-84
(the maximum-gap splitting algorithm of `unwrap_z` and the PAD=12.0 convention of
`vac_normalize`). A change to this source algorithm
was formally accepted at an earlier revision of the design.

Implementer's decisions:
- The facet column of prerelax is left blank. The dependency table of the design states that "10b prerelax
  depends only on Stage 7 + Stage 4 and does not wait for Stage 9", and
  generated_index.csv of Stage 7 has no facet column, so
  the facet cannot be decided without reading recon_summary.csv of Stage 9.
- `NOVELTY_VAC_PAD_A` (pad_A of vac_normalize, following PAD=12.0 of the legacy 02_novelty.py)
  has no corresponding yaml key in the design, so it was made a module
  constant (see also the docstring of struct_utils.py).
- The shift amount of the unwrap_z synthetic test uses the data-dependent formula
  `s = (1 - (z_min+z_max)/2) mod 1`. The fixed value +0.5 (initial version) cannot create a split because the
  z frac range of the 349 references clusters at [0.5397, 0.7130]
  (0/349 rows straddle 0.5), so it was withdrawn and corrected.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

from ase.io import read
from pymatgen.io.ase import AseAtomsAdaptor

import struct_utils

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATS_DIR = PROJECT_ROOT / "10_evaluate" / "stats"

# old environment ${PROJECT_ROOT}/MatterGen_Pt_v2/06_evaluate/scripts/02_novelty.py: PAD=12.0
# (a geometric constant; there is no yaml key in the design; see the docstring of struct_utils.py)
NOVELTY_VAC_PAD_A = 12.0

def _synthetic_shift_params(zf) -> tuple[float, float, float]:
    """The shift amount is decided by a data-dependent formula.

    s = (1 - (z_min + z_max)/2) mod 1
    To put the fractional-z midpoint of the slab exactly on the cell boundary z=0=1,
    the shifted slab always splits into two groups, one near c~0 and one near c~1.
    The fixed value +0.5 cannot create a split because the fractional z of the reference data clusters at [0.5397, 0.7130],
    so it must not be used (found by measurement in the initial version).

    Returns:
        (z_min, z_max, shift_frac)
    """
    z_min = float(zf.min())
    z_max = float(zf.max())
    shift_frac = (1.0 - (z_min + z_max) / 2.0) % 1.0
    return z_min, z_max, shift_frac


def _bool_str(v: str | None) -> bool:
    return (v or "").strip().lower() in ("true", "1")


def load_reference_buckets(config: dict[str, Any]) -> dict[int, list[tuple[str, Any]]]:
    """Read the cut_cif column of 04_dataset/output/dataset.csv and return the pymatgen Structures,
    already unwrapped -> vac_normalized, bucketed by n_atoms."""
    novelty_cfg = config["evaluate"]["novelty"]
    ref_split = novelty_cfg["reference_split"]

    dataset_csv = PROJECT_ROOT / "04_dataset" / "output" / "dataset.csv"
    if not dataset_csv.exists():
        sys.exit(f"ERROR: {dataset_csv} not found.")
    with open(dataset_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if ref_split == "all":
        selected = rows
    elif ref_split == "train":
        selected = [r for r in rows if r["split"] == "train"]
    else:
        sys.exit(
            f"ERROR: evaluate.novelty.reference_split={ref_split!r} not supported "
            "(only 'all'/'train' implemented)."
        )
    if not selected:
        sys.exit(f"ERROR: reference set is empty (reference_split={ref_split!r}).")

    buckets: dict[int, list[tuple[str, Any]]] = {}
    for r in selected:
        atoms = read(r["cut_cif"])
        processed = struct_utils.vac_normalize(struct_utils.unwrap_z(atoms), pad_A=NOVELTY_VAC_PAD_A)
        struct = AseAtomsAdaptor.get_structure(processed)
        buckets.setdefault(len(processed), []).append((r["material_id"], struct))
    return buckets


def load_nonpt_lookup(gen_id: str) -> dict[tuple[str, str], int]:
    """(id, cond) -> n_nonPt of 08_epa_raw/output/<gen_id>/epa_raw.csv.

    Used only to add the n_nonPt column to novelty_unique_<phase>_<GEN>.csv.
    The decision logic of novelty/unique itself does not refer to this value
    (it is computed for all structures; non-Pt structures are not excluded).
    """
    epa_raw_csv = PROJECT_ROOT / "08_epa_raw" / "output" / gen_id / "epa_raw.csv"
    if not epa_raw_csv.exists():
        sys.exit(f"ERROR: {epa_raw_csv} not found. Run Stage 8 first.")
    lookup: dict[tuple[str, str], int] = {}
    with open(epa_raw_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lookup[(r["id"], r["cond"])] = int(r["n_nonPt"])
    return lookup


def load_prerelax_targets(gen_id: str, nonpt_lookup: dict[tuple[str, str], int]) -> list[dict[str, str]]:
    gen_root = PROJECT_ROOT / "07_generate" / "output" / gen_id
    index_csv = gen_root / "generated_index.csv"
    if not index_csv.exists():
        sys.exit(f"ERROR: {index_csv} not found. Run Stage 7 first.")

    targets: list[dict[str, str]] = []
    with open(index_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not _bool_str(r.get("parse_ok")):
                continue
            cif_name = r.get("cif_name") or ""
            if not cif_name:
                continue
            cond = r["condition"]
            struct_id = Path(cif_name).stem
            cif_path = gen_root / cond / "cif" / cif_name
            key = (struct_id, cond)
            if key not in nonpt_lookup:
                sys.exit(
                    f"ERROR: id={struct_id!r} cond={cond!r} (generated_index.csv) not found in "
                    "epa_raw.csv (n_nonPt lookup)."
                )
            # The facet cannot be decided without Stage 9 (10b prerelax does not
            # depend on Stage 9). Record it as blank.
            targets.append(
                {
                    "id": struct_id,
                    "cond": cond,
                    "facet": "",
                    "cif_path": str(cif_path),
                    "n_nonpt": nonpt_lookup[key],
                }
            )
    targets.sort(key=lambda t: (t["cond"], t["id"]))
    return targets


def load_postrelax_targets(gen_id: str, nonpt_lookup: dict[tuple[str, str], int]) -> list[dict[str, str]]:
    out_dir = PROJECT_ROOT / "10_evaluate" / "output" / gen_id
    topn_dir = out_dir / "topn"
    relax_summary_csv = out_dir / "relax_generated_summary.csv"
    if not topn_dir.exists():
        sys.exit(f"ERROR: {topn_dir} not found. Run --substage 10a-merge (cut_topn) first.")
    if not relax_summary_csv.exists():
        sys.exit(f"ERROR: {relax_summary_csv} not found. Run --substage 10a-merge first.")

    facet_lookup: dict[tuple[str, str], str] = {}
    with open(relax_summary_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            facet_lookup[(r["id"], r["cond"])] = r["facet"]

    targets: list[dict[str, str]] = []
    for cif_path in sorted(topn_dir.rglob("*.cif")):
        cond = cif_path.parent.name
        struct_id = cif_path.stem
        if struct_id.endswith("_topN"):
            struct_id = struct_id[: -len("_topN")]
        facet = facet_lookup.get((struct_id, cond), "")
        key = (struct_id, cond)
        if key not in nonpt_lookup:
            sys.exit(
                f"ERROR: id={struct_id!r} cond={cond!r} (topn/) not found in "
                "epa_raw.csv (n_nonPt lookup)."
            )
        targets.append(
            {
                "id": struct_id,
                "cond": cond,
                "facet": facet,
                "cif_path": str(cif_path),
                "n_nonpt": nonpt_lookup[key],
            }
        )
    targets.sort(key=lambda t: (t["cond"], t["id"]))
    return targets


def evaluate_phase(
    targets: list[dict[str, str]],
    ref_buckets: dict[int, list[tuple[str, Any]]],
    matcher,
    unique_scope: str,
) -> list[dict[str, Any]]:
    """Decide novelty and unique."""
    if unique_scope != "within_cond":
        sys.exit(
            f"ERROR: evaluate.novelty.unique_scope={unique_scope!r} not supported "
            "(only 'within_cond' implemented)."
        )

    rows: list[dict[str, Any]] = []
    for t in targets:
        atoms = read(t["cif_path"])
        processed = struct_utils.vac_normalize(struct_utils.unwrap_z(atoms), pad_A=NOVELTY_VAC_PAD_A)
        struct = AseAtomsAdaptor.get_structure(processed)
        n_atoms = len(struct)
        bucket = ref_buckets.get(n_atoms, [])
        matched_ref = None
        for material_id, ref_struct in bucket:
            if matcher.fit(struct, ref_struct):
                matched_ref = material_id
                break
        rows.append(
            {
                "id": t["id"],
                "cond": t["cond"],
                "facet": t["facet"],
                "n_atoms": n_atoms,
                "n_nonPt": t["n_nonpt"],
                "novel": matched_ref is None,
                "matched_ref_material_id": matched_ref or "",
                "unique": False,
                "matched_dup_id": "",
                "_struct": struct,
            }
        )

    # unique: compare the novel=True structures within a cond against each other (all pairs) and remove duplicates
    # (the one that appears first is kept as "unique=True", and later matches are treated as dup).
    by_cond: dict[str, list[int]] = {}
    for idx, r in enumerate(rows):
        if r["novel"]:
            by_cond.setdefault(r["cond"], []).append(idx)

    for _cond, idxs in by_cond.items():
        kept: list[int] = []
        for idx in idxs:
            struct_i = rows[idx]["_struct"]
            n_i = rows[idx]["n_atoms"]
            dup_of = None
            for kept_idx in kept:
                if rows[kept_idx]["n_atoms"] != n_i:
                    continue
                if matcher.fit(struct_i, rows[kept_idx]["_struct"]):
                    dup_of = rows[kept_idx]["id"]
                    break
            if dup_of is not None:
                rows[idx]["unique"] = False
                rows[idx]["matched_dup_id"] = dup_of
            else:
                rows[idx]["unique"] = True
                kept.append(idx)

    return rows


def write_phase_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    fieldnames = [
        "id", "cond", "facet", "n_atoms", "n_nonPt", "novel", "unique",
        "matched_ref_material_id", "matched_dup_id",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})


def run_synthetic_test(config: dict[str, Any], matcher) -> list[dict[str, Any]]:
    """unwrap_z synthetic test."""
    novelty_cfg = config["evaluate"]["novelty"]
    n_cases = novelty_cfg["synthetic_test_cases"]

    dataset_csv = PROJECT_ROOT / "04_dataset" / "output" / "dataset.csv"
    with open(dataset_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    selected = sorted(rows, key=lambda r: r["material_id"])[:n_cases]
    if len(selected) < n_cases:
        sys.exit(
            f"ERROR: reference set has only {len(selected)} rows, need >= "
            f"synthetic_test_cases={n_cases}."
        )

    out_rows: list[dict[str, Any]] = []
    for i, r in enumerate(selected):
        atoms = read(r["cut_cif"])
        orig_struct = AseAtomsAdaptor.get_structure(
            struct_utils.vac_normalize(struct_utils.unwrap_z(atoms), pad_A=NOVELTY_VAC_PAD_A)
        )

        zf = atoms.get_scaled_positions(wrap=True)[:, 2]
        z_min, z_max, shift_frac = _synthetic_shift_params(zf)

        shifted = atoms.copy()
        scaled = shifted.get_scaled_positions(wrap=True)
        scaled[:, 2] = (scaled[:, 2] + shift_frac) % 1.0
        shifted.set_scaled_positions(scaled)
        shifted.wrap()

        before_struct = AseAtomsAdaptor.get_structure(
            struct_utils.vac_normalize(shifted, pad_A=NOVELTY_VAC_PAD_A)
        )
        matched_before = matcher.fit(orig_struct, before_struct)

        after_struct = AseAtomsAdaptor.get_structure(
            struct_utils.vac_normalize(struct_utils.unwrap_z(shifted), pad_A=NOVELTY_VAC_PAD_A)
        )
        matched_after = matcher.fit(orig_struct, after_struct)

        out_rows.append(
            {
                "case_id": f"case{i}",
                "src_material_id": r["material_id"],
                "z_min": z_min,
                "z_max": z_max,
                "shift_frac": shift_frac,
                "matched_before_unwrap": matched_before,
                "matched_after_unwrap": matched_after,
            }
        )
    return out_rows


def write_synthetic_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    fieldnames = [
        "case_id", "src_material_id", "z_min", "z_max", "shift_frac",
        "matched_before_unwrap", "matched_after_unwrap",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run(config: dict[str, Any]) -> None:
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    novelty_cfg = config.get("evaluate", {}).get("novelty")
    if novelty_cfg is None:
        sys.exit("ERROR: config missing 'evaluate.novelty' section")

    STATS_DIR.mkdir(parents=True, exist_ok=True)
    matcher = struct_utils.build_matcher(novelty_cfg)
    ref_buckets = load_reference_buckets(config)
    nonpt_lookup = load_nonpt_lookup(gen_id)

    prerelax_targets = load_prerelax_targets(gen_id, nonpt_lookup)
    if not prerelax_targets:
        sys.exit("ERROR: 0 prerelax targets (generated_index.csv had no parse_ok rows).")
    prerelax_rows = evaluate_phase(prerelax_targets, ref_buckets, matcher, novelty_cfg["unique_scope"])
    write_phase_csv(prerelax_rows, STATS_DIR / f"novelty_unique_prerelax_{gen_id}.csv")
    print(f"[10b] prerelax: n={len(prerelax_rows)} novel={sum(r['novel'] for r in prerelax_rows)}")

    postrelax_targets = load_postrelax_targets(gen_id, nonpt_lookup)
    if not postrelax_targets:
        sys.exit("ERROR: 0 postrelax targets (topn/ is empty).")
    postrelax_rows = evaluate_phase(postrelax_targets, ref_buckets, matcher, novelty_cfg["unique_scope"])
    write_phase_csv(postrelax_rows, STATS_DIR / f"novelty_unique_postrelax_{gen_id}.csv")
    print(f"[10b] postrelax: n={len(postrelax_rows)} novel={sum(r['novel'] for r in postrelax_rows)}")

    synthetic_rows = run_synthetic_test(config, matcher)
    write_synthetic_csv(synthetic_rows, STATS_DIR / f"unwrap_synthetic_test_{gen_id}.csv")
    n_before_false = sum(1 for r in synthetic_rows if not r["matched_before_unwrap"])
    n_after_true = sum(1 for r in synthetic_rows if r["matched_after_unwrap"])
    print(
        f"[10b] synthetic test: n={len(synthetic_rows)} "
        f"matched_before_unwrap False={n_before_false} matched_after_unwrap True={n_after_true}"
    )
