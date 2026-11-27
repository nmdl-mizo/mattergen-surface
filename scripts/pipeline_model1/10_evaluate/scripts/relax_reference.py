#!/usr/bin/env python3
"""Stage 10f: MACE relaxation of the reference slabs (3 clean facets + 2 (111) controls).

Make E_ref,f subtracted by Delta-gamma_MACE of the generated structures (the energy of the clean slab relaxed by the same procedure as Stage 10a), and the negative controls of the formula
(ctrl_111_vac, ctrl_111_ad).
A GPU is required (MACE is not run on the login host).

Input: yaml `evaluate.reference_relax` (inputs / controls / out_subdir).
Output: 10_evaluate/output/<gen_id>/<out_subdir>/ (outside `relax/` and `topn/`, so it is not picked up by the rglob of the
      downstream checks)
        reference_relax_summary.csv  columns name,src,n_atoms,energy_eV,fmax_final,steps,converged,opt
        <name>_relaxed.cif
        ctrl_inputs/<name>_input.cif (pre-relaxation input of the controls; a separate directory that the glob of the completion marker does not count)
        10f_DONE (write_done_marker, min_count=5, non-recursive)

The relaxation uses `relax_generated.relax_one` (fixed atoms np.argsort(z)[:nfix]) as it is, and
nfix/fmax/bfgs_steps/fire_steps/timeout are referenced by key from `evaluate.relax_generated`.
If even one structure has not converged, the summary is written but the completion marker is not, and the script exits non-zero.

Call: --substage 10f of run.py. Direct execution is prohibited (go through runner.py).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from ase import Atoms
from ase.io import read, write

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SUMMARY_FIELDNAMES = [
    "name", "src", "n_atoms", "energy_eV", "fmax_final", "steps", "converged", "opt",
]


# --- construction of the structures (pure functions. MACE is not called. Testable) -----------------------------


def z_layers(atoms: Atoms, tol_A: float) -> list[list[int]]:
    """Split the atom indices into layers in ascending z. A new layer starts where the difference of adjacent z exceeds tol_A."""
    z = atoms.get_positions()[:, 2]
    order = np.argsort(z, kind="stable")
    layers: list[list[int]] = [[int(order[0])]]
    for a, b in zip(order[:-1], order[1:]):
        if z[b] - z[a] > tol_A:
            layers.append([])
        layers[-1].append(int(b))
    return layers


def build_vacancy_top_layer(atoms: Atoms, tol_A: float) -> tuple[Atoms, int]:
    """Remove, among the atoms of the top layer (z >= z_max - tol_A), the one with the smallest index. (new structure, removed index)"""
    z = atoms.get_positions()[:, 2]
    top = [i for i in range(len(atoms)) if z[i] >= z.max() - tol_A]
    drop = min(top)
    keep = [i for i in range(len(atoms)) if i != drop]
    return atoms[keep], drop


def _top_layer_neighbors(
    atoms: Atoms, i0: int, top: list[int], tol_A: float
) -> list[tuple[int, tuple[int, int], np.ndarray]]:
    """Enumerate the nearest neighbours of atom i0 within the top layer (around the distance d_nn), including periodic images (in-plane shifts).
    The elements are (index, (s1, s2), position). In ascending order of index and shift."""
    cell = atoms.cell.array
    pos = atoms.get_positions()
    cands = []
    for j in top:
        for s1 in (-1, 0, 1):
            for s2 in (-1, 0, 1):
                if j == i0 and s1 == 0 and s2 == 0:
                    continue
                p = pos[j] + s1 * cell[0] + s2 * cell[1]
                cands.append((float(np.linalg.norm(p - pos[i0])), j, (s1, s2), p))
    d_nn = min(c[0] for c in cands)
    near = [(j, s, p) for d, j, s, p in cands if abs(d - d_nn) <= tol_A / 2.0]
    near.sort(key=lambda t: (t[0], t[1]))
    return near


def build_adatom_fcc_hollow(atoms: Atoms, tol_A: float) -> tuple[Atoms, dict[str, Any]]:
    """Add one atom at the fcc hollow position above the top layer.

    - height: z of the top layer (layer mean) + layer spacing (median of the differences of the z-cluster means)
    - in-plane position: among the triangles formed by three adjacent atoms of the top layer, the centroid of the one that has no atom
      directly below (2nd layer = one below the top layer) (= fcc hollow; if there is an atom below it is hcp hollow). It is chosen
      from the triangles that contain the atom with the smallest top-layer index as a vertex (for reproducibility; the first fcc in the ascending order of (index, shift) is taken)
    Return value dict: the vertex indices (with shifts) of the chosen triangle, the height, the centroid, etc. (for the log).
    """
    layers = z_layers(atoms, tol_A)
    if len(layers) < 3:
        raise ValueError(f"adatom: need >=3 z layers, got {len(layers)}")
    z = atoms.get_positions()[:, 2]
    pos = atoms.get_positions()
    cell = atoms.cell.array
    layer_z = [float(np.mean(z[l])) for l in layers]
    spacing = float(np.median(np.diff(layer_z)))
    top, second = layers[-1], layers[-2]
    i0 = min(top)
    near = _top_layer_neighbors(atoms, i0, top, tol_A)

    def _has_atom_below(c_xy: np.ndarray) -> bool:
        for j in second:
            for s1 in (-1, 0, 1):
                for s2 in (-1, 0, 1):
                    p = pos[j, :2] + s1 * cell[0, :2] + s2 * cell[1, :2]
                    if np.linalg.norm(p - c_xy) < tol_A:
                        return True
        return False

    chosen = None
    d_pair_ref = np.linalg.norm(near[0][2] - pos[i0])
    for a in range(len(near)):
        for b in range(a + 1, len(near)):
            dab = float(np.linalg.norm(near[a][2] - near[b][2]))
            if abs(dab - d_pair_ref) > tol_A / 2.0:
                continue
            centroid = (pos[i0] + near[a][2] + near[b][2]) / 3.0
            if not _has_atom_below(centroid[:2]):
                chosen = (near[a], near[b], centroid)
                break
        if chosen:
            break
    if chosen is None:
        raise ValueError("adatom: no fcc hollow triangle found at the top layer")
    (ja, sa, _), (jb, sb, _), centroid = chosen
    new_pos = np.array([centroid[0], centroid[1], layer_z[-1] + spacing])
    out = atoms.copy()
    out += Atoms("Pt", positions=[new_pos])
    info = {
        "triangle_vertices": [(i0, (0, 0)), (ja, sa), (jb, sb)],
        "z_top_layer": layer_z[-1], "layer_spacing": spacing,
        "position": [float(x) for x in new_pos],
    }
    return out, info


CONTROL_BUILDERS: dict[str, Callable[..., tuple[Atoms, Any]]] = {
    "vacancy_top_layer": build_vacancy_top_layer,
    "adatom_fcc_hollow": build_adatom_fcc_hollow,
}


# --- execution -----------------------------------------------------------------------


def _require(config: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")
    ev = config.get("evaluate", {})
    rr = ev.get("reference_relax")
    if rr is None or not all(k in rr for k in ("inputs", "controls", "out_subdir")):
        sys.exit("ERROR: config.evaluate.reference_relax missing key(s) (inputs/controls/out_subdir)")
    rg = ev.get("relax_generated")
    need = ["nfix", "fmax", "bfgs_steps", "fire_steps", "per_structure_timeout_sec", "device"]
    if rg is None or any(k not in rg for k in need):
        sys.exit(f"ERROR: config.evaluate.relax_generated missing key(s) among {need}")
    return gen_id, rr, rg


def relax_all(
    config: dict[str, Any], calc: Any, out_dir: Path, project_root: Path = PROJECT_ROOT
) -> list[dict[str, Any]]:
    """Relax the 3 references + 2 controls and write them to out_dir (MACE loading and VRAM check are done by the caller).
    Write the summary CSV and the relaxed CIFs, and return the list of rows."""
    import relax_generated

    _, rr, rg = _require(config)
    nfix, fmax = rg["nfix"], rg["fmax"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ctrl_dir = out_dir / "ctrl_inputs"
    ctrl_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, str]] = []  # (name, src_cif)
    for name, rel in rr["inputs"].items():
        src = project_root / rel
        if not src.exists():
            sys.exit(f"ERROR: reference input not found: {src}")
        jobs.append((name, str(src)))

    tol = rr["controls"]["layer_tol_A"]
    for name, spec in rr["controls"].items():
        if name == "layer_tol_A":
            continue
        base = spec["base"]
        if base not in rr["inputs"]:
            sys.exit(f"ERROR: control {name}: base {base!r} is not in reference_relax.inputs")
        builder = CONTROL_BUILDERS.get(spec["kind"])
        if builder is None:
            sys.exit(f"ERROR: control {name}: unknown kind {spec['kind']!r} (known: {sorted(CONTROL_BUILDERS)})")
        new_atoms, info = builder(read(str(project_root / rr["inputs"][base])), tol)
        print(f"[10f] control {name}: kind={spec['kind']} info={info}")
        dest = ctrl_dir / f"{name}_input.cif"
        write(str(dest), new_atoms)
        jobs.append((name, str(dest)))

    rows: list[dict[str, Any]] = []
    for name, src in jobs:
        res = relax_generated.relax_one(
            src, calc, nfix, fmax, rg["bfgs_steps"], rg["fire_steps"], rg["per_structure_timeout_sec"]
        )
        relaxed = out_dir / f"{name}_relaxed.cif"
        write(str(relaxed), res["atoms"])
        rows.append({
            "name": name, "src": src, "n_atoms": len(res["atoms"]),
            "energy_eV": repr(res["energy_eV"]), "fmax_final": repr(res["fmax_final"]),
            "steps": res["steps"], "converged": res["converged"], "opt": res["opt"],
        })
        print(f"[10f] {name}: N={len(res['atoms'])} E={res['energy_eV']:.6f} fmax={res['fmax_final']:.4f} conv={res['converged']}")

    with open(out_dir / "reference_relax_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
        w.writeheader()
        w.writerows(rows)
    return rows


def finalize(rows: list[dict[str, Any]], out_dir: Path) -> None:
    """Exit non-zero if even one structure has not converged (the completion marker is not written). If all converged, call
    write_done_marker (non-recursive default, min_count=5)."""
    import runner_guards_local as guards

    bad = [r["name"] for r in rows if not r["converged"]]
    if bad:
        sys.exit(f"ERROR: 10f: unconverged reference relaxation(s): {bad} (no done marker; LESSONS C1)")
    guards.write_done_marker(dir=str(out_dir), glob="*_relaxed.cif", min_count=5, marker="10f_DONE")
    print(f"[10f] DONE {len(rows)} structures -> {out_dir}")


def run(config: dict[str, Any]) -> None:
    import relax_generated
    import runner_guards_local as guards

    gen_id, rr, rg = _require(config)
    out_dir = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / rr["out_subdir"]

    # Check the free physical VRAM just before the start (same threshold as 10a)
    guards.vram_precheck(min_free_gib=relax_generated.VRAM_MIN_FREE_GIB)
    calc = relax_generated.load_calc(config, rg["device"])

    rows = relax_all(config, calc, out_dir)
    finalize(rows, out_dir)
