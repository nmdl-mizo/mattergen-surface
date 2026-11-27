#!/usr/bin/env python3
"""Stage 10a: single point after cutting -> post-relax EPA (sp_epa.py).

Source (MACE loading convention): 03_relax/scripts/relax_slabs.py / 08_epa_raw/scripts/run.py.
The cutting changes the number of atoms and the cell, so the final relaxation energy is not reused, and a single point is taken again
(see the design).

Input: 10_evaluate/output/<gen_id>/topn/<cond>/<id>_topN.cif
      + 10_evaluate/output/<gen_id>/relax_generated_summary.csv (source of the facet carry-over)
Output: 10_evaluate/output/<gen_id>/post_relax_epa.csv
      columns: id, cond, facet, N_top, E_SP, EPA_post

Call: --substage 10a-merge of run.py calls run() of this module after cut_topn.run()
(see the note on the implementer's decision at the top of cut_topn.py).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

from ase.io import read

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_mace_model(mace_model_cfg: dict[str, Any]) -> str | None:
    """Same approach as 00_raw/scripts/run.py, 03_relax/scripts/relax_slabs.py and 08_epa_raw/scripts/run.py."""
    path = mace_model_cfg.get("path")
    if path is None or path == "<FILL>":
        print(
            "WARNING: external.mace_model.path is unset (\"<FILL>\"); "
            "falling back to mace_mp() default model."
        )
        return None
    return path


def load_calc(config: dict[str, Any], device: str):
    """Load the MACE calculator once and return it.

    This is the path that actually loads MACE. Do not call it on the login host (no GPU).
    """
    from mace.calculators import mace_mp

    mace_cfg = config["external"]["mace_model"]
    model = resolve_mace_model(mace_cfg)
    return mace_mp(model=model, device=device, default_dtype="float64", head=mace_cfg["head"])


def _load_facet_lookup(relax_summary_csv: Path) -> dict[tuple[str, str], str]:
    """Carry-over table (id, cond) -> facet of relax_generated_summary.csv."""
    if not relax_summary_csv.exists():
        sys.exit(f"ERROR: {relax_summary_csv} not found. Run --substage 10a-merge first.")
    lookup: dict[tuple[str, str], str] = {}
    with open(relax_summary_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lookup[(r["id"], r["cond"])] = r["facet"]
    return lookup


def run(config: dict[str, Any]) -> None:
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None or "device" not in rg_cfg:
        sys.exit("ERROR: config missing 'evaluate.relax_generated.device'")
    device = rg_cfg["device"]

    out_dir = PROJECT_ROOT / "10_evaluate" / "output" / gen_id
    topn_dir = out_dir / "topn"
    if not topn_dir.exists():
        sys.exit(f"ERROR: {topn_dir} not found. Run cut_topn (--substage 10a-merge) first.")

    cifs = sorted(topn_dir.rglob("*.cif"))
    if not cifs:
        sys.exit(f"ERROR: no topN CIFs found under {topn_dir}")

    facet_lookup = _load_facet_lookup(out_dir / "relax_generated_summary.csv")

    calc = load_calc(config, device)

    rows: list[dict[str, Any]] = []
    for cif_path in cifs:
        cond = cif_path.parent.name
        struct_id = cif_path.stem
        if struct_id.endswith("_topN"):
            struct_id = struct_id[: -len("_topN")]
        facet = facet_lookup.get((struct_id, cond))
        if facet is None:
            sys.exit(
                f"ERROR: no facet entry for (id={struct_id!r}, cond={cond!r}) in "
                f"relax_generated_summary.csv (topn CIF {cif_path})."
            )
        atoms = read(str(cif_path))
        atoms.calc = calc
        e_sp = float(atoms.get_potential_energy())
        n_top = len(atoms)
        rows.append(
            {
                "id": struct_id,
                "cond": cond,
                "facet": facet,
                "N_top": n_top,
                "E_SP": e_sp,
                # The denominator of EPA is the actual number of atoms (do not divide by a fixed 18).
                "EPA_post": e_sp / n_top,
            }
        )

    epa_csv = out_dir / "post_relax_epa.csv"
    with open(epa_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "cond", "facet", "N_top", "E_SP", "EPA_post"])
        w.writeheader()
        for r in rows:
            # Write the measured value as it is (no rounding): to satisfy the check that "EPA_post x N_top == E_SP
            # within a relative error of 1e-9", the Python float repr
            # (round-trip exact) is used as it is. No rounding to .6f etc. is done.
            w.writerow(
                {
                    "id": r["id"],
                    "cond": r["cond"],
                    "facet": r["facet"],
                    "N_top": r["N_top"],
                    "E_SP": repr(r["E_SP"]),
                    "EPA_post": repr(r["EPA_post"]),
                }
            )

    print(f"[sp_epa] wrote {len(rows)} row(s) -> {epa_csv}")
