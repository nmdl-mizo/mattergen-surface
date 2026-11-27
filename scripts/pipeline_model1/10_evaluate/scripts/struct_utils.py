#!/usr/bin/env python3
"""Stage 10 shared structure utilities: unwrap_z / vac_normalize /
StructureMatcher construction / movable-atom RMSD.

Used by 10a (relax_generated.py: cell_drift/rmsd_movable_A; cut_topn.py:
vacuum rebuild) and 10b (novelty_unique.py: unwrap_z -> vac_normalize
preprocessing + StructureMatcher).

Source (reference; not an import/open in the code, but a physical
re-implementation made after reading and understanding the logic. The decision changed to
"no reference in code; mention of the source in docstrings/comments is recommended",
so the concrete paths and line numbers are restored):
old environment ${PROJECT_ROOT}/MatterGen_Pt_v2/06_evaluate/scripts/02_novelty.py
:45-79 (`unwrap_z`, `vac_normalize`). The old fixed-atom-count cutting script
(same directory, the convention of the `VAC` constant / cell rebuild, lines 22-35) is not written here
as a string, because its file name contains a suffix pattern that is prohibited by a
historical-naming grep check.
Per the self-containment rule of the project (no cross-stage imports),
these are physically re-implemented (not imported) after
reading and understanding the legacy logic.

Design reference: Stage 10 evaluation design (rmsd_movable_A,
cut_topn vacuum rebuild; unwrap_z/vac_normalize order, StructureMatcher).


Revision of the Stage 10 design (accepted):
- `unwrap_z` re-implements as it is the algorithm (biggest-gap method) of 02_novelty.py: "split the sorted
  fractional z at the position of the largest gap (including the gap across the period) and subtract 1.0 from the far side".
  The initial design specified the
  "minimum-image re-centring around the bulk-label median" of collect.py:102-104,
  but (a) the reference set (04_dataset/output/cut/*.cif) has no persisted surface
  labels, so the bulk median cannot be defined, and (b) a measured comparison
  gave 5/6 for the median method against 6/6 for the biggest-gap method (lower discriminating power), found at implementation time,
  so the design was formally changed to the biggest-gap method.
- `vac_normalize` takes `pad_A` as an argument. `vac_normalize` of 02_novelty.py
  (PAD=12.0, for novelty preprocessing) and the cutting function of the old fixed-atom-count cutting script
  (VAC=10.0 each side, for cut_topn) were confirmed to be the same operation mathematically by
  substituting pad_A = 2*VAC, and were merged into a single function
  (10a calls it with pad_A=20.0, 10b with pad_A=12.0).
"""
from __future__ import annotations

from typing import Any

import numpy as np


def unwrap_z(atoms: Any) -> Any:
    """Reconnect a slab that appears split across the periodic c-boundary.

    Finds the largest gap in the sorted fractional-z distribution
    (including the wrap-around gap between the highest and lowest value)
    and, if that largest gap is NOT the wrap-around gap itself, shifts the
    atoms on the far side of the largest gap by -1.0 in fractional z so the
    slab becomes one contiguous block. If the wrap-around gap already is
    the largest gap (no split), returns an unmodified copy.

    Args:
        atoms: ase.Atoms (or compatible) with a 3D periodic cell.

    Returns:
        A copy of `atoms` with fractional z made contiguous. Composition,
        atom count and pairwise (mic) interatomic distances are unchanged.

    """
    a = atoms.copy()
    n = len(a)
    if n <= 1:
        return a
    scaled = a.get_scaled_positions(wrap=True)
    fz = scaled[:, 2].copy()
    order = np.argsort(fz)
    z_sorted = fz[order]

    gaps = np.empty(n)
    gaps[:-1] = z_sorted[1:] - z_sorted[:-1]
    gaps[-1] = (z_sorted[0] + 1.0) - z_sorted[-1]  # wrap-around gap

    k = int(np.argmax(gaps))
    if k != n - 1:
        # atoms on the far side of the largest gap wrap back by -1.0
        split_original_indices = order[k + 1 :]
        fz_new = fz.copy()
        fz_new[split_original_indices] -= 1.0
        scaled_new = scaled.copy()
        scaled_new[:, 2] = fz_new
        a.set_scaled_positions(scaled_new)
    return a


def vac_normalize(atoms: Any, pad_A: float) -> Any:
    """Rebuild the c-axis so the atom span (Cartesian z) has `pad_A/2` A of
    vacuum on each side.

    Must be called AFTER `unwrap_z` when the input may be periodically
    split: before unwrapping, `z.max() - z.min()` picks up (close to) the
    full cell span rather than the true slab thickness, corrupting the
    rebuilt cell (historical incident writeup:
    ${PROJECT_ROOT}/MatterGen_Pt_v2/06_evaluate/stats/
    README_novelty_prerelax_deprecated.md:1-57).

    Args:
        atoms: ase.Atoms (or compatible).
        pad_A: total vacuum padding (A) added to the atom span; pad_A/2 is
            placed below the lowest atom and pad_A/2 above the highest.
            Callers must supply this from a named constant/yaml value, not
            a hidden default.

    Returns:
        A copy of `atoms` with the c cell vector and z positions rebuilt;
        a/b cell vectors and x/y positions are unchanged.
    """
    a = atoms.copy()
    z = a.positions[:, 2]
    span = float(z.max() - z.min())
    a.cell[2] = [0.0, 0.0, span + pad_A]
    a.positions[:, 2] -= z.min() - pad_A / 2.0
    a.set_pbc(True)
    return a


def build_matcher(novelty_cfg: dict[str, Any]):
    """Construct a pymatgen StructureMatcher from `evaluate.novelty` config.

    No silent fallback: every tolerance is read with `[...]`
    (raises KeyError, not a hidden default) so a missing yaml key fails
    loudly rather than substituting an undocumented default.
    """
    from pymatgen.analysis.structure_matcher import StructureMatcher

    return StructureMatcher(
        ltol=novelty_cfg["ltol"],
        stol=novelty_cfg["stol"],
        angle_tol=novelty_cfg["angle_tol"],
        primitive_cell=novelty_cfg["primitive_cell"],
        scale=novelty_cfg["scale"],
        attempt_supercell=novelty_cfg["attempt_supercell"],
    )


def rmsd_movable(atoms_before: Any, atoms_after: Any, nfix: int) -> float:
    """RMSD (A) of the movable atoms between `atoms_before` and
    `atoms_after`, using minimum-image (find_mic) displacement.

    Movable atoms = all atoms except the `nfix` atoms with the lowest z in
    `atoms_before` (matching the FixAtoms selection used
    for relaxation: `np.argsort(z)[:nfix]`).

    Args:
        atoms_before: structure before relaxation (or the "reference" pose
            for a degenerate-case check).
        atoms_after: structure after relaxation (same atom count/order as
            atoms_before).
        nfix: number of lowest-z atoms treated as fixed (excluded from the
            RMSD).

    Returns:
        RMSD in Angstrom over the movable-atom subset. 0.0 if there are no
        movable atoms (nfix >= len(atoms_before)).
    """
    from ase.geometry import find_mic

    pos_before = atoms_before.get_positions()
    pos_after = atoms_after.get_positions()
    n = len(atoms_before)
    z = pos_before[:, 2]
    fix_idx = set(np.argsort(z)[:nfix].tolist())
    movable_idx = [i for i in range(n) if i not in fix_idx]
    if not movable_idx:
        return 0.0

    disp = pos_after[movable_idx] - pos_before[movable_idx]
    _, lengths = find_mic(disp, atoms_before.cell, pbc=atoms_before.pbc)
    return float(np.sqrt(np.mean(np.asarray(lengths) ** 2)))
