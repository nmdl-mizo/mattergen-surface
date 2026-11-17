#!/usr/bin/env python3
"""Stage 10 shared structure utilities: unwrap_z / vac_normalize /
StructureMatcher construction / movable-atom RMSD.

Used by 10a (relax_generated.py: cell_drift/rmsd_movable_A; cut_topn.py:
vacuum rebuild) and 10b (novelty_unique.py: unwrap_z -> vac_normalize
preprocessing + StructureMatcher).

移植元（出典。コード上の import/open ではなく、ロジックを読んで理解した上での
物理的な再実装。r1改訂で判定が「コード上の参照禁止・docstring/コメントでの
出典言及は推奨」に変わったため、具体パス・行番号を復元する。設計図13 §11
r1-3、§5 A1）:
旧環境 ${PROJECT_ROOT}/MatterGen_Pt_v2/06_evaluate/scripts/02_novelty.py
:45-79 (`unwrap_z`, `vac_normalize`)。旧固定原子数切り出しスクリプト
（同ディレクトリ、`VAC`定数 / cell 再構築の規約、行22-35）は、ファイル名が
A5 で禁止する接尾辞パターンを含むためここでは文字列として書かない
（A5 の歴史的命名パターン grep 検査は本改訂の対象外で維持）。
Per pt-surface-model-for-paper CLAUDE.md
自己完結の原則 #2, these are physically re-implemented (not imported) after
reading and understanding the legacy logic; see docs/design/13_stage10_evaluate.md
§2-4 point 2 and §3-2.

Design reference: docs/design/13_stage10_evaluate.md §3-1 (rmsd_movable_A,
cut_topn vacuum rebuild), §3-2 (unwrap_z/vac_normalize order, StructureMatcher).

設計図13 §11 r1-2（2026-08-09改訂・受理済み）:
- `unwrap_z` は 02_novelty.py の「フラクショナル z のソート列で最大ギャップ
  (周期をまたぐギャップを含む) の位置で分割し、その向こう側を -1.0 する」
  アルゴリズム（biggest-gap 法）をそのまま再実装する。r0 の設計図は
  collect.py:102-104 の「bulk ラベル中央値まわりでの最小イメージ再中心化」を
  指定していたが、(a) 参照集合（04_dataset/output/cut/*.cif）には surface
  ラベルが persist されておらず bulk 中央値を定義できない、(b) 実測比較で
  median 法は 6/6 -> 5/6 で biggest-gap 法(6/6)より判別力が低いことが実装時に
  判明し、r1 で biggest-gap 法へ正式に変更された（設計図§3-2点2）。
- `vac_normalize` は `pad_A` を引数化した。02_novelty.py の `vac_normalize`
  (PAD=12.0, novelty 前処理用) と旧固定原子数切り出しスクリプトの
  切り出し関数 (VAC=10.0 each side, cut_topn 用) は、pad_A = 2*VAC の
  代入で数式的に同一操作であることを確認した上で単一関数に統合した
  （10a は pad_A=20.0、10b は pad_A=12.0 で呼ぶ）。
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
        atom count and pairwise (mic) interatomic distances are unchanged
        (see design 13 §5b(iv), A30).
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
    rebuilt cell (design 13 §3-2; historical incident writeup:
    ${PROJECT_ROOT}/MatterGen_Pt_v2/06_evaluate/stats/
    README_novelty_prerelax_deprecated.md:1-57).

    Args:
        atoms: ase.Atoms (or compatible).
        pad_A: total vacuum padding (A) added to the atom span; pad_A/2 is
            placed below the lowest atom and pad_A/2 above the highest.
            Callers must supply this from a named constant/yaml value, not
            a hidden default (LESSONS C1).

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

    No silent fallback (LESSONS C1): every tolerance is read with `[...]`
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
    `atoms_before` (design 13 §3-1, matching the FixAtoms selection used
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
