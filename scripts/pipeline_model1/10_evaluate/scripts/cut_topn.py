#!/usr/bin/env python3
"""Stage 10a: adaptive top-N cutting (cut_topn.py).

Source (reference: not an import/open in the code, but a physical
re-implementation made after reading and understanding the logic; it is
recommended to state the concrete path in the docstring): the fixed-atom-count cutting script
of the old generation under the old environment ${PROJECT_ROOT}/MatterGen_Pt_v2/06_evaluate/scripts/
(the vacuum convention `VAC=10.0`, roughly lines 25-35 of the relevant function). Following the
self-containment rule, the logic was read and understood and then physically re-implemented (not imported).
About the name: the file name and function name of the old implementation carry a suffix that suggests a fixed 18 atoms,
but with `--nbulk 45` the substance is an "adaptive top-N with N = total number of atoms - 45",
not a fixed 18 atoms. This implementation does not carry over the misleading old naming at all and
uses `cut_topn` (the check by grep for the historical naming pattern is kept,
so the old file name itself is not written directly in this file).

Input: 10_evaluate/output/<gen_id>/relax/converged/<cond>/<id>_relaxed.cif
Output: 10_evaluate/output/<gen_id>/topn/<cond>/<id>_topN.cif

Call: the --substage 10a-merge of run.py calls run() of this module after relax_generated.merge()
(there is no dedicated value for cut_topn in the --substage list, and
in the verification command sequence there is no separate call between 10a-merge and 10b either,
so it was chosen to run it as the tail processing of 10a-merge. Implementer's decision.
Details: see the ambiguities noted in the final report).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
from ase.io import read, write

import struct_utils

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Add 10 A of vacuum above and below.
# The same geometric convention as VAC=10.0 of the old-generation
# cutting script under the old environment ${PROJECT_ROOT}/MatterGen_Pt_v2/06_evaluate/scripts/:
# expressed as struct_utils.vac_normalize(pad_A=2*VAC).
# It is a geometric constant for drawing, not a physical parameter/threshold, so, as in the old implementation, it is kept as a
# module constant (there is no such key in the yaml).
VAC_EACH_SIDE_A = 10.0
VAC_PAD_A = 2 * VAC_EACH_SIDE_A


def cut_topn_atoms(atoms: Any, n: int) -> Any:
    """Take the top n atoms in ascending z (= high-z side = surface side) and rebuild the c axis.

    Args:
        atoms: input structure (ase.Atoms compatible).
        n: number of atoms to cut out (= total number of atoms - nfix).

    Returns:
        a copy of the rebuilt structure (vac_normalize applied, PBC True).
    """
    order = np.argsort(atoms.positions[:, 2])
    top = atoms[order[-n:]]
    return struct_utils.vac_normalize(top, pad_A=VAC_PAD_A)


def run(config: dict[str, Any]) -> None:
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None:
        sys.exit("ERROR: config missing 'evaluate.relax_generated' section")
    if "nfix" not in rg_cfg or "n_top_range" not in rg_cfg:
        sys.exit("ERROR: config.evaluate.relax_generated missing 'nfix'/'n_top_range'")
    nfix = rg_cfg["nfix"]
    n_top_range = rg_cfg["n_top_range"]

    # Handling of structures outside the N_top range. Default 'assert' (even when the key is absent it falls back to
    # 'assert' = the defence of the canonical arm is unchanged. No silent fallback).
    # NOTE: limited to the g40 arm. Remove from the config when returning to the canonical arm.
    out_of_range_mode = rg_cfg.get("n_top_out_of_range", "assert")
    if out_of_range_mode not in ("assert", "exclude"):
        sys.exit(
            "ERROR: evaluate.relax_generated.n_top_out_of_range must be "
            f"'assert' or 'exclude', got {out_of_range_mode!r}"
        )

    out_dir = PROJECT_ROOT / "10_evaluate" / "output" / gen_id
    conv_dir = out_dir / "relax" / "converged"
    if not conv_dir.exists():
        sys.exit(f"ERROR: {conv_dir} not found. Run --substage 10a (+ 10a-merge) first.")

    cifs = sorted(conv_dir.rglob("*.cif"))
    if not cifs:
        sys.exit(f"ERROR: no converged CIFs found under {conv_dir}")

    topn_dir = out_dir / "topn"
    n_written = 0
    exclusions: list[dict[str, Any]] = []
    for cif_path in cifs:
        cond = cif_path.parent.name
        stem = cif_path.stem
        if stem.endswith("_relaxed"):
            stem = stem[: -len("_relaxed")]
        atoms = read(str(cif_path))
        n = len(atoms) - nfix

        # Only in exclude mode, structures outside the range are excluded from topn/sp and
        # recorded (NOTE: limited to the g40 arm; remove when returning to the canonical arm). In assert mode (default),
        # this branch is not taken, and the existing assert line right after (unchanged) is reached.
        if out_of_range_mode == "exclude" and not (n_top_range[0] <= n <= n_top_range[1]):
            print(f"[cut_topn] EXCLUDED id={stem} cond={cond} N_top={n}")
            exclusions.append(
                {
                    "id": stem,
                    "cond": cond,
                    "n_top": n,
                    "reason": f"N_top={n} out of range {n_top_range}",
                }
            )
            continue

        # no silent fallback: stop with an exception when out of range.
        assert n_top_range[0] <= n <= n_top_range[1], (
            f"cut_topn: N={n} out of range {n_top_range} for {cif_path} "
            f"(len(atoms)={len(atoms)}, nfix={nfix})"
        )
        top = cut_topn_atoms(atoms, n)
        dest_dir = topn_dir / cond
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{stem}_topN.cif"
        write(str(dest), top)
        n_written += 1

    if exclusions:
        excl_csv = out_dir / "cut_topn_exclusions.csv"
        with open(excl_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["id", "cond", "n_top", "reason"])
            w.writeheader()
            w.writerows(exclusions)
        print(f"[cut_topn] wrote {len(exclusions)} exclusion(s) -> {excl_csv}")

    print(f"[cut_topn] wrote {n_written} topN CIF(s) -> {topn_dir}")
