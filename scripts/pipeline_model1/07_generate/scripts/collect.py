#!/usr/bin/env python3
"""Stage 7: collect generated structures into generated_index.csv.

Reads every <gen_id>/<condition>/generated_crystals.extxyz found under
07_generate/output/<gen_id>/ and writes one row per structure to
07_generate/output/<gen_id>/generated_index.csv with the schema fixed by
the stage design, extended (cif_name/sep_up/sep_down/
sep_either/need_flip_label):
    condition, epa_target, struct_idx, n_atoms, n_surface_label,
    z_span, n_bottom_layer, parse_ok, cif_name, sep_up, sep_down,
    sep_either, need_flip_label

Before aggregating each condition, also extracts that condition's
generated_crystals_cif.zip into <cond_dir>/cif/*.cif (via
`extract_cifs()`) -- Stage 7 only emits generated_crystals.extxyz and
generated_crystals_cif.zip; no loose *.cif files exist until this step
runs, which is what Stage 8/9 (08_epa_raw, 09_reconstruct) require as
input.

Does not require all 16 conditions to be present (measure
reality, don't assume completeness from config) -- gates.py's
gate_07_generate is what judges condition-set completeness (G7-1) and
exact counts (G7-2) against config/pipeline.yaml.

Also provides `surface_sep_metrics()`, the G7-5 per-structure surface-label
geometric-separation check, physically re-implemented here (not imported)
per the self-containment rule of the pipeline (no cross-stage imports)
from the established legacy implementation
MatterGen_Pt_v2/06_evaluate/scripts/surface_label_check.py:31-51
(`analyze_frame`). gates.py's gate_07_generate imports this function from
here (mirroring the gate_02_dedup precedent of importing from
02_dedup/scripts/dedup.py) rather than duplicating the logic a third time.
`generated_index.csv`'s schema is unchanged by this (design §3-3, and the
2026-08-08 coordinator correction that added this function explicitly
left run.py/collect.py's other specs untouched) -- surface_sep_metrics is
not persisted as a CSV column here; gate_07_generate re-reads the extxyz
files directly for G7-5, exactly as the legacy script does.

Design reference: docs/design/10_stage7_generate.md §3-3, §9-1 (G7-5).

Usage:
    python collect.py --config config/pipeline.yaml
"""
from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ase.io import read as ase_read

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FIELDNAMES = [
    "condition",
    "epa_target",
    "struct_idx",
    "n_atoms",
    "n_surface_label",
    "z_span",
    "n_bottom_layer",
    "parse_ok",
    "cif_name",
    "sep_up",
    "sep_down",
    "sep_either",
    "need_flip_label",
]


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


def surface_sep_metrics(atoms) -> dict[str, Any] | None:
    """Per-structure geometric consistency indicators of the surface label.

    physically copied (not imported) from the established legacy
    implementation MatterGen_Pt_v2/06_evaluate/scripts/surface_label_check.py
    :31-51 (`analyze_frame`), per the 2026-08-08 coordinator correction to
    docs/design/10_stage7_generate.md §9-1: an earlier, independently
    reimplemented judgment (Cartesian z, no periodic-wrap handling) measured
    57.2% on the same 2,944-structure legacy generation output the
    established script measures at 64.6% sep_rate_strict; to avoid two
    competing definitions of the same metric, this function
    reproduces the established script's exact procedure instead:
    fractional (not Cartesian) z, wrapped to the minimum image around the
    bulk-label (0) median before comparison (absorbs cut-cell vacuum-layer
    periodic wraparound; no separate "wrap" bucket is used, unlike an
    earlier draft of this design).

    2026-08-09: extended to the orientation-independent
    G7-5r metrics (`sep_up`/`sep_down`/`sep_either`/`min_misassign`) plus the
    D7-A/D7-B diagnostic measurements (`delta_z_ang`, `bulk_zspan_ang`,
    `cell_is_oblique`), per decision-records/2026-08-09_surface-metric-
    orientation-defect.md. `strict`/`mean_ok` are kept for backward
    compatibility; `strict` is identical to `sep_up`.

    Returns None if the `surface` array is absent, or either label (0/1)
    is entirely missing from the structure (mirrors the legacy script's
    early-return conditions).
    """
    lab = atoms.arrays.get("surface")
    if lab is None:
        return None
    lab = np.asarray(lab).astype(int)
    if (lab == 0).sum() == 0 or (lab == 1).sum() == 0:
        return None
    zf = atoms.get_scaled_positions()[:, 2]
    z0_med = np.median(zf[lab == 0])
    zc = zf - np.round(zf - z0_med)
    z0 = zc[lab == 0]
    z1 = zc[lab == 1]
    # --- end of the existing part (do not change) ---

    sep_up = bool(z0.max() < z1.min())      # same as the existing strict
    sep_down = bool(z1.max() < z0.min())    # flipped (upside-down) version
    sep_either = bool(sep_up or sep_down)
    assert not (sep_up and sep_down), "sep_up and sep_down cannot both hold (impossible in principle)"

    # conversion factor from fractional z to Cartesian z
    cell = atoms.get_cell()
    cz = float(cell[2][2])
    # degree of non-orthogonality (a flag so that the gates side can count the cases)
    off_axis = max(abs(float(cell[2][0])), abs(float(cell[2][1])))
    cell_is_oblique = bool(off_axis > 0.01 * abs(cz))

    # D7-B measured quantity 1: inter-group gap dz (defined only when separation succeeds; None otherwise)
    if sep_up:
        delta_z_ang = float(z1.min() - z0.max()) * cz
    elif sep_down:
        delta_z_ang = float(z0.min() - z1.max()) * cz
    else:
        delta_z_ang = None

    # D7-B measured quantity 2: z spread of the bulk-label group (after re-centring, Cartesian A)
    bulk_zspan_ang = float(z0.max() - z0.min()) * cz

    # minimum number of misassigned atoms, independent of orientation
    # Uses the **same procedure** as min_misassigned() of the established implementation
    # (the scratch orientation-independent check), which is the source of the reference
    # values {1 atom: 66, 2 atoms: 4, >=4: 1} of the earlier decision record.
    # Scan the split point i over 0..n and minimize the sum of the errors on both sides:
    #   up   : assume 0 is below and 1 is above -> (number of 1s on the lower side) + (number of 0s on the upper side)
    #   down : assume 1 is below and 0 is above -> (number of 0s on the lower side) + (number of 1s on the upper side)
    # NOTE: the first pseudo-code used its own definition ("fix the split point at n1 and count only the bulk atoms on the upper side"),
    #   which returned {1:67, 2:3} on the same data and disagreed with the reported {1:66, 2:4} in one case.
    #   To avoid two reference definitions of one metric, it is unified to the established implementation.
    lab_sorted = lab[np.argsort(zc)]
    n = len(lab_sorted)
    cum1 = np.concatenate([[0], np.cumsum(lab_sorted)])   # cum1[i] = number of 1s in [0,i)
    total1 = int(cum1[-1])
    total0 = n - total1
    i_arr = np.arange(n + 1)
    ones_lo = cum1
    zeros_lo = i_arr - cum1
    ones_hi = total1 - ones_lo
    zeros_hi = total0 - zeros_lo
    mis_up = int((ones_lo + zeros_hi).min())
    mis_down = int((zeros_lo + ones_hi).min())
    min_misassign = int(min(mis_up, mis_down))

    return {
        "strict": sep_up,        # kept for backward compatibility (the meaning is sep_up)
        "mean_ok": bool(z0.mean() < z1.mean()),
        "sep_up": sep_up,
        "sep_down": sep_down,
        "sep_either": sep_either,
        "delta_z_ang": delta_z_ang,
        "bulk_zspan_ang": bulk_zspan_ang,
        "min_misassign": min_misassign,
        "cell_is_oblique": cell_is_oblique,
    }


def extract_cifs(cond_dir: Path) -> tuple[int, Path]:
    """Extract generated_crystals_cif.zip to <cond_dir>/cif/ and return (count, extraction destination).

    Guard: n_cif > 0 is mandatory. Zero files raise an exception, and
    the mere fact that "it was extracted" is not treated as success. The pseudo-code of the design
    is implemented as it is (idempotent: re-extraction into an existing destination and overwriting are allowed).
    """
    zp = cond_dir / "generated_crystals_cif.zip"
    if not zp.exists():
        raise FileNotFoundError(f"{zp} not found (Stage 7 may not have completed)")
    out_dir = cond_dir / "cif"
    out_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(zp) as zf:
        members = [n for n in zf.namelist() if n.endswith(".cif")]
        if not members:
            raise RuntimeError(f"{zp} contains no .cif file")
        zf.extractall(out_dir, members=members)
    n_cif = len(list(out_dir.glob("*.cif")))
    if n_cif != len(members):
        raise RuntimeError(f"extracted count mismatch: {len(members)} files in the zip vs {n_cif} files after extraction")
    return n_cif, out_dir


def compute_n_bottom_layer(atoms, z_gap_A: float) -> int:
    """Number of atoms in the lowest-z layer. One-dimensional clustering: sort the Cartesian z ascending and
    split the clusters where the adjacent gap exceeds z_gap_A. z_gap_A reuses
    config['dataset']['surface_z_gap_A'] (the absolute Cartesian-z
    gap threshold established in Stage 4).
    The design does not specify how to compute this field,
    so reusing the existing threshold of the project is the implementer's decision.
    """
    z = atoms.get_positions()[:, 2]
    order = np.argsort(z)
    z_sorted = z[order]
    groups: list[list[int]] = [[int(order[0])]]
    for i in range(1, len(z_sorted)):
        if z_sorted[i] - z_sorted[i - 1] > z_gap_A:
            groups.append([])
        groups[-1].append(int(order[i]))
    return len(groups[0])


def epa_target_for_condition(cond_name: str, epa_values: list[float]) -> float | None:
    if cond_name == "uncond":
        return None
    prefix = "epa_"
    if not cond_name.startswith(prefix):
        sys.exit(f"ERROR: unrecognized condition directory name: {cond_name!r}")
    raw = cond_name[len(prefix):]
    try:
        value = float(raw)
    except ValueError:
        sys.exit(f"ERROR: could not parse epa_target from condition dir name: {cond_name!r}")
    # Sanity-check against the configured sweep (no silent fallback: an
    # on-disk directory that doesn't correspond to any configured EPA target
    # is a real discrepancy, not something to paper over).
    if not any(abs(value - e) < 1e-9 for e in epa_values):
        sys.exit(
            f"ERROR: condition dir {cond_name!r} does not match any configured "
            f"generate.epa_values entry: {epa_values}"
        )
    return value


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 7: collect generated structures")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    args = ap.parse_args()

    cfg = load_config(args.config)

    gen_id = cfg["registry"]["gen_id"]
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null). Run 07_generate/scripts/run.py first.")

    g = cfg["generate"]
    epa_values = g["epa_values"]
    z_gap_A = cfg["dataset"]["surface_z_gap_A"]

    out_root = PROJECT_ROOT / "07_generate" / "output" / str(gen_id)
    if not out_root.exists():
        sys.exit(f"ERROR: {out_root} not found. Run 07_generate/scripts/run.py first.")

    rows: list[dict[str, Any]] = []
    n_parse_fail_structs = 0
    n_parse_fail_files = 0

    cond_dirs = sorted(p for p in out_root.iterdir() if p.is_dir())
    if not cond_dirs:
        sys.exit(f"ERROR: no condition subdirectories found under {out_root}")

    for cond_dir in cond_dirs:
        xyz_path = cond_dir / "generated_crystals.extxyz"
        if not xyz_path.exists():
            continue
        cond_name = cond_dir.name
        epa_target = epa_target_for_condition(cond_name, epa_values)

        # zip extraction (before the aggregation). Done only for conditions where an extxyz exists (= Stage 7
        # has completed). collect.py does not
        # require all 16 conditions to be present (see the docstring at the top of this file), so the zip extraction also
        # follows this existing leniency and is not called for condition directories where the extxyz has not arrived
        # (implementer's decision. In real operation after a gen_id has completed, extxyz/zip exist for every condition,
        # so there is practically no difference).
        n_cif, _cif_dir = extract_cifs(cond_dir)

        try:
            frames = ase_read(str(xyz_path), index=":")
        except Exception as exc:  # noqa: BLE001 - record, don't swallow
            n_parse_fail_files += 1
            print(f"[collect.py] PARSE FAIL (whole file): {xyz_path}: {exc}", file=sys.stderr)
            rows.append({
                "condition": cond_name,
                "epa_target": epa_target,
                "struct_idx": None,
                "n_atoms": None,
                "n_surface_label": None,
                "z_span": None,
                "n_bottom_layer": None,
                "parse_ok": False,
                "cif_name": None,
                "sep_up": None,
                "sep_down": None,
                "sep_either": None,
                "need_flip_label": None,
            })
            n_parse_fail_structs += 1
            continue

        if len(frames) != n_cif:
            raise RuntimeError(
                f"[collect.py] number of extxyz structures ({len(frames)}) != number of extracted CIFs ({n_cif}) "
                f"for condition {cond_name!r} under {cond_dir}"
            )

        for struct_idx, atoms in enumerate(frames):
            n_atoms = len(atoms)
            surf = atoms.arrays.get("surface")
            n_surface_label = int(np.asarray(surf).sum()) if surf is not None else None
            z = atoms.get_positions()[:, 2]
            z_span = float(z.max() - z.min())
            n_bottom_layer = compute_n_bottom_layer(atoms, z_gap_A)

            m = surface_sep_metrics(atoms)
            if m is None:
                sep_up: Any = ""
                sep_down: Any = ""
                sep_either: Any = ""
                need_flip_label: Any = ""
            else:
                sep_up = m["sep_up"]
                sep_down = m["sep_down"]
                sep_either = m["sep_either"]
                # need_flip_label: same semantics as need_flip of Stage 9.
                # Non-separation (neither sep_up nor sep_down holds) is not collapsed into False
                # (no silent fallback). It is recorded as an empty string.
                if m["sep_up"]:
                    need_flip_label = False
                elif m["sep_down"]:
                    need_flip_label = True
                else:
                    need_flip_label = ""

            rows.append({
                "condition": cond_name,
                "epa_target": epa_target,
                "struct_idx": struct_idx,
                "n_atoms": n_atoms,
                "n_surface_label": n_surface_label,
                "z_span": round(z_span, 6),
                "n_bottom_layer": n_bottom_layer,
                "parse_ok": True,
                "cif_name": f"gen_{struct_idx}.cif",
                "sep_up": sep_up,
                "sep_down": sep_down,
                "sep_either": sep_either,
                "need_flip_label": need_flip_label,
            })

    index_csv = out_root / "generated_index.csv"
    with open(index_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"[collect.py] wrote {index_csv} ({len(rows)} rows)")
    print(f"[collect.py] parse failures: {n_parse_fail_structs} structure-rows "
          f"({n_parse_fail_files} whole-file failures)")
    by_cond = Counter(r["condition"] for r in rows)
    print(f"[collect.py] rows per condition: {dict(sorted(by_cond.items()))}")


if __name__ == "__main__":
    main()
