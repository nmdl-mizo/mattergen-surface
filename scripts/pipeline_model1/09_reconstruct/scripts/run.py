#!/usr/bin/env python3
"""
Reconstruct generated Pt surface slabs by matching the generated 18-atom region
to facet-specific FCC layer registries.

移植元: ${PROJECT_ROOT}/MatterGen_Pt_v2/06_evaluate/scripts/03_reconstruct_generated_v4.py
        (MatterGen_Pt_v3側の同名ファイルとdiff済み・差分なしを確認の上、v2側を採用)
移植先: pt-surface-model-for-paper 09_reconstruct（Stage 9）

変更履歴（移植元ヘッダより。v9設計図§4 W9解消のため全履歴を明記）:
  v2: 参照 = raw clean(v0a0) 63原子スラブ。bottom45を凍結したnfix45緩和と整合させるため。
  v3: 2層(9/9)分類時の向き判定を層のz幅(ばらつき)で決定的に行うよう変更。旧v2の
      「111の2層を無条件flip」「2層scoreの縮退によるfallback誤判定」を撤廃
      (v2a2-111でγ崩壊, Δγ最大6.3 J/m^2が再発した反省による修正)。
  v4: 可変原子数(空孔16-20)対応。is_valid_two/three_layer_counts の範囲判定を追加。
  本版(pt-surface-model-for-paper Stage 9移植): v3の向き判定ロジックはそのまま維持
      （γ崩壊再発防止のため。EPAのみを扱う本論文でも構造の向きは効くとの判断、
      docs/design/03_stage5_8_9_transplant.md §4）。以下を変更:
      - 全ハードコード定数（angle_tol_deg等）をpipeline.yamlのreconstruct:節から
        yaml注入(D5)。ROTATION_CANDIDATES/STACKING_PERIODは幾何学的アルゴリズム
        定数（facet対称性・積層周期）としてコード内に残す（yaml注入対象外の判断、
        報告に明記）
      - 参照スラブパスを旧 surface-db 直下パスから 00_raw/output/pristine_<facet>.cif
        へ変更（facet名は括弧なし 111/100/110 表記に統一）
      - 入力探索を <generated_dir>/model{M}/{cond}/*.cif から
        07_generate/output/<gen_id>/<cond>/**/*.cif（Stage 7出力構成。
        07_generate/scripts/collect.py が <cond>/cif/*.cif へ zip 展開した
        loose CIF を rglob で再帰的に拾う）へ変更
        （2026-08-09 設計図12: 当初 <model_id> を想定していたが、Stage 7 の
        実出力識別子は gen_id）
      - 出力を 09_reconstruct/output/<gen_id>/<cond>/*.cif、
        recon_summary.csv（列: id, cond, facet, status, skip_reason,
        oversized_layer, need_flip_geom, flip_rule）へ変更
        （列構成は設計図§4指定に統一。need_flip_geom/flip_rule は
        設計図12 §3-5・診断D9-A用の追加列。判定ロジック自体は無変更、
        出力に記録するのみ）
      - oversized_layer 判定を新規追加（戦略文書 W11「oversized_layer未反映」解消。
        G9で0でなければ分類ロジックへの反映を強制するための検出フラグ。移植元には
        該当ロジックが存在しないため、is_valid_two/three_layer_counts の範囲を
        superset(z-gapで層は分割できたが規定原子数レンジを超える層がある)かどうかを
        診断する diagnose_oversized_layer() を新設。実装者判断、最終報告に明記）
      - OppositeSide相当の処理は移植元に存在しないため除去対象なし（D10確認済み）
      - --config によるyaml注入方式のCLIに統一（旧argparseの generated_dir/output-dir/
        shard/models/conds引数は廃止。shard機能は本移植では扱わない=範囲外）

Algorithm（移植元ヘッダそのまま）
---------
1. Classify the facet from the generated lattice.
2. Convert the generated structure to the reference slab lattice.
3. Split the generated region into 2 or 3 z layers using a z-gap threshold.
4. For 3-layer structures, identify subsurface/surface/adlayer by atom counts
   and flip the structure if the adlayer is on the low-z side.
5. For each allowed in-plane rotation, score translations against the
   facet-specific FCC registry for the fixed layer partition.
6. Choose the orientation/rotation/translation that minimizes the registry
   mismatch and then replace the top 18 atoms of the 7-layer slab.

Z-alignment (subsurface-anchor variant):
  The z-shift is determined by anchoring the generated subsurface layer
  (bulk-side, lowest z group) to the subsurface layer of the reference top-18.
  This preserves the correct bulk-surface interface spacing regardless of
  whether the generated structure has 2 or 3 layers (adatom case).

使い方:
  python run.py --config <pipeline.yaml>
"""

from __future__ import annotations

import argparse
import csv as _csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml
from pymatgen.core import Structure

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# facet名は 00_raw/output/pristine_<facet>.cif の命名（括弧なし）に統一。
# 内部アルゴリズム（ROTATION_CANDIDATES等）は移植元の "(1_1_1)" 表記キーのまま
# 使うため、facet名の対応表を用意する。
FACET_NAME_MAP = {"111": "(1_1_1)", "100": "(1_0_0)", "110": "(1_1_0)"}

# --- アルゴリズム定数（幾何学的性質＝facet対称性・積層周期に由来。yaml注入対象外の判断） ---
ROTATION_CANDIDATES = {
    "(1_1_1)": (0.0, 60.0, 120.0, 180.0, 240.0, 300.0),
    "(1_0_0)": (0.0, 90.0),
    "(1_1_0)": (0.0, 90.0, 180.0, 270.0),
}

STACKING_PERIOD = {
    "(1_1_1)": 3,
    "(1_0_0)": 2,
    "(1_1_0)": 2,
}


@dataclass
class ReferenceContext:
    facet: str
    reference_slab: Structure
    subsurface_xy: list[tuple[float, float]]
    surface_xy: list[tuple[float, float]]
    adlayer_xy: list[tuple[float, float]]
    subsurface_z: float
    surface_z: float
    adlayer_z: float


@dataclass
class AlignmentInfo:
    orientation_name: str
    z_flipped: bool
    rotation_angle_deg: float
    layer_mode: str
    layer_counts_low_to_high: str
    shift_frac_x: float
    shift_frac_y: float
    shift_z_A: float
    score_rmse_A: float
    xy_rmse_A: float
    z_penalty_A: float
    per_layer_rmse_A: str


@dataclass
class LayerClassification:
    oriented_structure: Structure
    layer_mode: str
    layer_counts_low_to_high: tuple[int, ...]
    orientation_name: str
    z_flipped: bool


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


def _approx(x: float, target: float, tol: float) -> bool:
    return abs(float(x) - float(target)) <= float(tol)


def _same_len(a: float, b: float, rtol: float, atol: float) -> bool:
    a = float(a)
    b = float(b)
    return abs(a - b) <= max(float(atol), float(rtol) * max(abs(a), abs(b)))


def classify_facet_from_lattice(structure: Structure, angle_tol_deg: float, ab_rtol: float, ab_atol: float) -> str | None:
    lat = structure.lattice
    a, b = float(lat.a), float(lat.b)
    alpha, beta, gamma = float(lat.alpha), float(lat.beta), float(lat.gamma)
    is_a_eq_b = _same_len(a, b, ab_rtol, ab_atol)
    is_90_90_90 = (
        _approx(alpha, 90.0, angle_tol_deg)
        and _approx(beta, 90.0, angle_tol_deg)
        and _approx(gamma, 90.0, angle_tol_deg)
    )
    is_90_90_120 = (
        _approx(alpha, 90.0, angle_tol_deg)
        and _approx(beta, 90.0, angle_tol_deg)
        and _approx(gamma, 120.0, angle_tol_deg)
    )
    if is_90_90_120 and is_a_eq_b:
        return "(1_1_1)"
    if is_90_90_90 and is_a_eq_b:
        return "(1_0_0)"
    if is_90_90_90 and not is_a_eq_b:
        return "(1_1_0)"
    return None


def unwrap_fractional_z(z_values: Sequence[float]) -> list[float]:
    if not z_values:
        return []

    sorted_indices = sorted(range(len(z_values)), key=lambda i: z_values[i])
    first_idx = sorted_indices[0]
    unwrapped_sorted = [float(z_values[first_idx])]
    unwrapped_map = {first_idx: unwrapped_sorted[0]}

    for idx in sorted_indices[1:]:
        z = float(z_values[idx])
        prev = unwrapped_sorted[-1]
        while z - prev > 0.5:
            z -= 1.0
        while z - prev < -0.5:
            z += 1.0
        unwrapped_sorted.append(z)
        unwrapped_map[idx] = z

    return [unwrapped_map[i] for i in range(len(z_values))]


def structure_with_unwrapped_cart_coords(structure: Structure, target_lattice) -> Structure:
    unwrapped_z = unwrap_fractional_z([float(fc[2]) for fc in structure.frac_coords])
    cart_coords = [
        structure.lattice.get_cartesian_coords([float(fc[0]), float(fc[1]), uz])
        for fc, uz in zip(structure.frac_coords, unwrapped_z)
    ]
    return Structure(
        lattice=target_lattice,
        species=structure.species,
        coords=cart_coords,
        coords_are_cartesian=True,
    )


def rotate_structure_about_axis(structure: Structure, axis_cart: Sequence[float], angle_deg: float) -> Structure:
    theta = math.radians(float(angle_deg))
    ux, uy, uz = (float(axis_cart[0]), float(axis_cart[1]), float(axis_cart[2]))
    norm = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux /= norm
    uy /= norm
    uz /= norm
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    one_c = 1.0 - cos_t
    coords = [site.coords for site in structure]
    cx = sum(float(c[0]) for c in coords) / float(len(coords))
    cy = sum(float(c[1]) for c in coords) / float(len(coords))
    cz = sum(float(c[2]) for c in coords) / float(len(coords))

    rotated = []
    for x, y, z in coords:
        px = float(x) - cx
        py = float(y) - cy
        pz = float(z) - cz
        rx = (
            (cos_t + ux * ux * one_c) * px
            + (ux * uy * one_c - uz * sin_t) * py
            + (ux * uz * one_c + uy * sin_t) * pz
        )
        ry = (
            (uy * ux * one_c + uz * sin_t) * px
            + (cos_t + uy * uy * one_c) * py
            + (uy * uz * one_c - ux * sin_t) * pz
        )
        rz = (
            (uz * ux * one_c - uy * sin_t) * px
            + (uz * uy * one_c + ux * sin_t) * py
            + (cos_t + uz * uz * one_c) * pz
        )
        rotated.append((cx + rx, cy + ry, cz + rz))

    return Structure(
        lattice=structure.lattice,
        species=structure.species,
        coords=rotated,
        coords_are_cartesian=True,
    )


def rotate_structure_about_z(structure: Structure, angle_deg: float) -> Structure:
    theta = math.radians(float(angle_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    coords = [site.coords for site in structure]
    cx = sum(float(c[0]) for c in coords) / float(len(coords))
    cy = sum(float(c[1]) for c in coords) / float(len(coords))
    rotated = []
    for x, y, z in coords:
        dx = float(x) - cx
        dy = float(y) - cy
        rx = cx + cos_t * dx - sin_t * dy
        ry = cy + sin_t * dx + cos_t * dy
        rotated.append((rx, ry, float(z)))
    return Structure(
        lattice=structure.lattice,
        species=structure.species,
        coords=rotated,
        coords_are_cartesian=True,
    )


def flip_structure_z(structure: Structure) -> Structure:
    a_axis = structure.lattice.matrix[0]
    c_axis = structure.lattice.matrix[2]
    rotated = rotate_structure_about_axis(structure, a_axis, 180.0)
    return rotate_structure_about_axis(rotated, c_axis, 180.0)


def get_top_n_indices_by_fractional_z(structure: Structure, n: int) -> list[int]:
    annotated = structure.copy()
    annotated.add_site_property("original_index", list(range(len(structure))))
    sorted_struct = annotated.get_sorted_structure(
        key=lambda site: (site.frac_coords[2], site.frac_coords[0], site.frac_coords[1]),
        reverse=True,
    )
    return sorted(int(site.properties["original_index"]) for site in sorted_struct[:n])


def sorted_layer_groups_desc(structure: Structure, atoms_per_layer: int = 9) -> list[list]:
    sorted_struct = structure.get_sorted_structure(
        key=lambda site: (site.frac_coords[2], site.frac_coords[0], site.frac_coords[1]),
        reverse=True,
    )
    return [list(sorted_struct[i : i + atoms_per_layer]) for i in range(0, len(sorted_struct), atoms_per_layer)]


def layer_xy_frac(layer_sites) -> list[tuple[float, float]]:
    return [(float(site.frac_coords[0]) % 1.0, float(site.frac_coords[1]) % 1.0) for site in layer_sites]


def mean_layer_z(layer_sites) -> float:
    return sum(float(site.coords[2]) for site in layer_sites) / float(len(layer_sites))


def build_reference_context(reference_slab: Structure, facet: str) -> ReferenceContext:
    layers = sorted_layer_groups_desc(reference_slab, atoms_per_layer=9)
    period = STACKING_PERIOD[facet]
    top_layer = layers[0]
    subsurface_layer = layers[1]
    periodic_source_layer = layers[period - 1]

    surface_z = mean_layer_z(top_layer)
    subsurface_z = mean_layer_z(subsurface_layer)
    adlayer_z = surface_z + (surface_z - subsurface_z)

    return ReferenceContext(
        facet=facet,
        reference_slab=reference_slab,
        subsurface_xy=layer_xy_frac(subsurface_layer),
        surface_xy=layer_xy_frac(top_layer),
        adlayer_xy=layer_xy_frac(periodic_source_layer),
        subsurface_z=subsurface_z,
        surface_z=surface_z,
        adlayer_z=adlayer_z,
    )


def reference_layer_spacing(reference_context: ReferenceContext) -> float:
    return abs(float(reference_context.surface_z) - float(reference_context.subsurface_z))


def periodic_shift_component(delta: float) -> float:
    return delta - round(delta)


def minimal_inplane_distance_sq(
    lattice,
    frac_a: tuple[float, float],
    frac_b: tuple[float, float],
) -> float:
    ax, ay = frac_a
    bx, by = frac_b
    best = math.inf
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            dx = (ax - bx) + float(ix)
            dy = (ay - by) + float(iy)
            cart = lattice.get_cartesian_coords([dx, dy, 0.0])
            dist2 = float(cart[0]) ** 2 + float(cart[1]) ** 2
            if dist2 < best:
                best = dist2
    return best


def min_assignment_cost(cost_matrix: list[list[float]]) -> float:
    if not cost_matrix:
        return 0.0
    n_rows = len(cost_matrix)
    n_cols = len(cost_matrix[0])
    if n_rows > n_cols:
        return math.inf

    dp = {0: 0.0}
    for row in cost_matrix:
        next_dp: dict[int, float] = {}
        for mask, acc in dp.items():
            for col in range(n_cols):
                if mask & (1 << col):
                    continue
                next_mask = mask | (1 << col)
                value = acc + row[col]
                prev = next_dp.get(next_mask)
                if prev is None or value < prev:
                    next_dp[next_mask] = value
        dp = next_dp
    return min(dp.values()) if dp else math.inf


def layer_assignment_sse(
    lattice,
    source_xy: Sequence[tuple[float, float]],
    target_xy: Sequence[tuple[float, float]],
) -> float:
    if len(source_xy) > len(target_xy):
        return math.inf
    cost_matrix = [
        [minimal_inplane_distance_sq(lattice, src, tgt) for tgt in target_xy]
        for src in source_xy
    ]
    return min_assignment_cost(cost_matrix)


def candidate_xy_shifts(
    source_groups: Sequence[Sequence[tuple[float, float]]],
    target_groups: Sequence[Sequence[tuple[float, float]]],
) -> list[tuple[float, float]]:
    candidates: set[tuple[float, float]] = set()
    for src_points, tgt_points in zip(source_groups, target_groups):
        for sx, sy in src_points:
            for tx, ty in tgt_points:
                dx = periodic_shift_component(tx - sx)
                dy = periodic_shift_component(ty - sy)
                candidates.add((round(dx, 6), round(dy, 6)))
    return sorted(candidates)


def shift_frac_xy(
    points: Sequence[tuple[float, float]],
    dx: float,
    dy: float,
) -> list[tuple[float, float]]:
    return [((x + dx) % 1.0, (y + dy) % 1.0) for x, y in points]


def sorted_indices_by_cart_z(structure: Structure) -> list[int]:
    return sorted(range(len(structure)), key=lambda i: float(structure[i].coords[2]))


def indices_from_counts(sorted_indices: Sequence[int], counts: Sequence[int]) -> list[list[int]]:
    groups: list[list[int]] = []
    cursor = 0
    for count in counts:
        groups.append(list(sorted_indices[cursor : cursor + count]))
        cursor += count
    return groups


def z_penalty(
    structure: Structure,
    groups: Sequence[Sequence[int]],
    target_z: Sequence[float],
    z_spacing_weight: float,
    z_spread_weight: float,
) -> tuple[float, float]:
    z_means = []
    spread_sse = 0.0
    for group in groups:
        coords_z = [float(structure[i].coords[2]) for i in group]
        z_mean = sum(coords_z) / float(len(coords_z))
        z_means.append(z_mean)
        spread_sse += sum((z - z_mean) ** 2 for z in coords_z)

    spacing_sse = 0.0
    for i in range(len(z_means) - 1):
        spacing_sse += ((z_means[i + 1] - z_means[i]) - (target_z[i + 1] - target_z[i])) ** 2

    total_penalty = z_spacing_weight * spacing_sse + z_spread_weight * spread_sse
    # Anchor z-shift to the subsurface (bulk-side, index 0) layer only.
    shift_z = z_means[0] - float(target_z[0])
    return total_penalty, shift_z


def per_layer_rmse_text(layer_sse: Sequence[float], counts: Sequence[int]) -> str:
    names = ["sub", "surf", "ad"]
    parts = []
    for name, sse, count in zip(names, layer_sse, counts):
        parts.append(f"{name}={math.sqrt(sse / float(count)):.4f}")
    return ",".join(parts)


def apply_cart_shift(
    structure: Structure,
    shift_frac_x: float,
    shift_frac_y: float,
    shift_z: float,
) -> Structure:
    shift_cart = structure.lattice.get_cartesian_coords([shift_frac_x, shift_frac_y, 0.0])
    shifted = [
        (
            float(site.coords[0]) + float(shift_cart[0]),
            float(site.coords[1]) + float(shift_cart[1]),
            float(site.coords[2]) + float(shift_z),
        )
        for site in structure
    ]
    return Structure(
        lattice=structure.lattice,
        species=structure.species,
        coords=shifted,
        coords_are_cartesian=True,
    )


def split_positions_by_z_gap(
    structure: Structure,
    z_threshold: float,
) -> list[int]:
    sorted_indices = sorted_indices_by_cart_z(structure)
    z_sorted = [float(structure[i].coords[2]) for i in sorted_indices]
    split_positions = []
    for pos in range(len(z_sorted) - 1):
        if (z_sorted[pos + 1] - z_sorted[pos]) >= float(z_threshold):
            split_positions.append(pos + 1)
    return split_positions


def counts_from_splits(n_atoms: int, split_positions: Sequence[int]) -> tuple[int, ...]:
    bounds = [0, *split_positions, n_atoms]
    return tuple(bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1))


def is_valid_two_layer_counts(counts: Sequence[int], surface_min_count: int) -> bool:
    # v4: 可変原子(16-20)対応。subsurfaceは常にfull9層、surfaceは空孔で6-9。
    # ∴2層のどちらか一方がexactly9、他方が[surface_min_count, 9]。(9,9)も含む。
    if len(counts) != 2:
        return False
    a, b = int(counts[0]), int(counts[1])
    return (a == 9 and surface_min_count <= b <= 9) or (b == 9 and surface_min_count <= a <= 9)


def is_valid_three_layer_counts(
    counts: Sequence[int],
    surface_min_count: int,
    surface_max_count: int,
    subsurface_min_count: int,
    subsurface_max_count: int,
    adlayer_min_count: int,
    adlayer_max_count: int,
) -> bool:
    if len(counts) != 3:
        return False
    low, mid, high = (int(counts[0]), int(counts[1]), int(counts[2]))
    if not (surface_min_count <= mid <= surface_max_count):
        return False
    return (
        (subsurface_min_count <= low <= subsurface_max_count and adlayer_min_count <= high <= adlayer_max_count)
        or (subsurface_min_count <= high <= subsurface_max_count and adlayer_min_count <= low <= adlayer_max_count)
    )


def diagnose_oversized_layer(
    structure: Structure,
    reference_context: ReferenceContext,
    params: dict[str, float],
) -> bool:
    """oversized_layer 診断（新規追加。移植元に該当ロジックなし）。

    choose_layer_counts_from_structure が候補なしで失敗する原因のうち、
    「z-gapによる層分割自体はできたが、いずれかの層の原子数が想定レンジの
    上限を超えている」ケースを oversized_layer=True として検出する
    （戦略文書 W11: G9で0でなければ分類ロジックへの反映を強制するためのフラグ）。
    レンジ内に収まる分割案が1つも無い場合は False（他要因の失敗）とする。
    """
    z_threshold = reference_layer_spacing(reference_context) * params["zsplit_threshold_factor"]
    split_positions = split_positions_by_z_gap(structure, z_threshold)
    n_atoms = len(structure)

    def _exceeds_two(counts: tuple[int, ...]) -> bool:
        a, b = int(counts[0]), int(counts[1])
        return a > 9 or b > 9

    def _exceeds_three(counts: tuple[int, ...]) -> bool:
        low, mid, high = (int(counts[0]), int(counts[1]), int(counts[2]))
        return (
            mid > params["surface_max_count"]
            or (low > params["subsurface_max_count"] and high > params["adlayer_max_count"])
            or (high > params["subsurface_max_count"] and low > params["adlayer_max_count"])
        )

    for split in split_positions:
        counts = counts_from_splits(n_atoms, (split,))
        if _exceeds_two(counts):
            return True

    for i in range(len(split_positions)):
        for j in range(i + 1, len(split_positions)):
            counts = counts_from_splits(n_atoms, (split_positions[i], split_positions[j]))
            if _exceeds_three(counts):
                return True

    return False


def choose_layer_counts_from_structure(
    structure: Structure,
    reference_context: ReferenceContext,
    params: dict[str, float],
) -> tuple[str, tuple[int, ...]]:
    z_threshold = reference_layer_spacing(reference_context) * params["zsplit_threshold_factor"]
    sorted_indices = sorted_indices_by_cart_z(structure)
    split_positions = split_positions_by_z_gap(structure, z_threshold)
    n_atoms = len(structure)
    candidates: list[tuple[float, str, tuple[int, ...]]] = []

    if len(split_positions) >= 1:
        for split in split_positions:
            counts = counts_from_splits(n_atoms, (split,))
            if is_valid_two_layer_counts(counts, params["surface_min_count"]):
                gap_score = float(structure[sorted_indices[split]].coords[2]) - float(
                    structure[sorted_indices[split - 1]].coords[2]
                )
                candidates.append((gap_score, "2-layer", counts))

    if len(split_positions) >= 2:
        for i in range(len(split_positions) - 1):
            for j in range(i + 1, len(split_positions)):
                split_pair = (split_positions[i], split_positions[j])
                counts = counts_from_splits(n_atoms, split_pair)
                if is_valid_three_layer_counts(
                    counts,
                    params["surface_min_count"],
                    params["surface_max_count"],
                    params["subsurface_min_count"],
                    params["subsurface_max_count"],
                    params["adlayer_min_count"],
                    params["adlayer_max_count"],
                ):
                    gap_score = (
                        float(structure[sorted_indices[split_pair[0]]].coords[2])
                        - float(structure[sorted_indices[split_pair[0] - 1]].coords[2])
                        + float(structure[sorted_indices[split_pair[1]]].coords[2])
                        - float(structure[sorted_indices[split_pair[1] - 1]].coords[2])
                    )
                    candidates.append((gap_score, "3-layer", counts))

    if not candidates:
        raise RuntimeError(
            f"Could not determine a valid 2-layer/3-layer split from z gaps (threshold={z_threshold:.4f} A)."
        )

    _, mode, counts = max(candidates, key=lambda item: (item[0], len(item[2])))
    return mode, counts


def classify_generated_layers(
    generated: Structure,
    reference_context: ReferenceContext,
    params: dict[str, float],
) -> LayerClassification:
    base = structure_with_unwrapped_cart_coords(generated, reference_context.reference_slab.lattice)
    mode, counts = choose_layer_counts_from_structure(base, reference_context, params)

    if mode == "2-layer":
        low_count, high_count = int(counts[0]), int(counts[1])  # counts は low→high z 順
        if low_count != high_count:
            # v4: 可変原子(空孔)。full9層=subsurface(バルク側=低z)、部分層(<9)=surface(高z)。
            # 低z側が部分層なら反転してfull9を低zへ持っていく(向きは数で決定的)。
            need_flip = low_count < high_count
            final_counts = tuple(reversed(counts)) if need_flip else tuple(counts)
            return LayerClassification(
                oriented_structure=flip_structure_z(base) if need_flip else base,
                layer_mode=mode,
                layer_counts_low_to_high=final_counts,
                orientation_name="z_flipped" if need_flip else "as_is",
                z_flipped=need_flip,
            )
        # (9,9): v3と同一。「z幅(ばらつき)が大きい層を表面側(高z)」で決定的に決める。
        sorted_idx = sorted_indices_by_cart_z(base)  # low→high
        half = len(base) // 2
        low_group, high_group = sorted_idx[:half], sorted_idx[half:]

        def _zspread(idxs):
            zs = [float(base[i].coords[2]) for i in idxs]
            return max(zs) - min(zs)

        width_low, width_high = _zspread(low_group), _zspread(high_group)
        need_flip = width_low > width_high
        return LayerClassification(
            oriented_structure=flip_structure_z(base) if need_flip else base,
            layer_mode=mode,
            layer_counts_low_to_high=counts,
            orientation_name="z_flipped" if need_flip else "as_is",
            z_flipped=need_flip,
        )

    low, _mid, high = counts
    if params["subsurface_min_count"] <= low <= params["subsurface_max_count"] and params["adlayer_min_count"] <= high <= params["adlayer_max_count"]:
        return LayerClassification(
            oriented_structure=base,
            layer_mode=mode,
            layer_counts_low_to_high=counts,
            orientation_name="as_is",
            z_flipped=False,
        )
    if params["subsurface_min_count"] <= high <= params["subsurface_max_count"] and params["adlayer_min_count"] <= low <= params["adlayer_max_count"]:
        return LayerClassification(
            oriented_structure=flip_structure_z(base),
            layer_mode=mode,
            layer_counts_low_to_high=tuple(reversed(counts)),
            orientation_name="z_flipped",
            z_flipped=True,
        )

    raise RuntimeError(f"Unexpected 3-layer classification counts: {counts}")


def evaluate_orientation(
    oriented: Structure,
    facet: str,
    reference_context: ReferenceContext,
    orientation_name: str,
    z_flipped: bool,
    layer_mode: str,
    counts: Sequence[int],
    params: dict[str, float],
) -> tuple[Structure, AlignmentInfo]:
    best_key: tuple[float, float] | None = None
    best_structure: Structure | None = None
    best_info: AlignmentInfo | None = None

    for angle in ROTATION_CANDIDATES[facet]:
        rotated = rotate_structure_about_z(oriented, angle)
        sorted_indices = sorted_indices_by_cart_z(rotated)
        frac_xy_by_index = {
            idx: (
                float(rotated[idx].frac_coords[0]) % 1.0,
                float(rotated[idx].frac_coords[1]) % 1.0,
            )
            for idx in range(len(rotated))
        }

        groups = indices_from_counts(sorted_indices, counts)
        source_groups = [[frac_xy_by_index[idx] for idx in group] for group in groups]

        if layer_mode == "2-layer":
            target_groups = [reference_context.subsurface_xy, reference_context.surface_xy]
            target_z = [reference_context.subsurface_z, reference_context.surface_z]
        else:
            target_groups = [
                reference_context.subsurface_xy,
                reference_context.surface_xy,
                reference_context.adlayer_xy,
            ]
            target_z = [
                reference_context.subsurface_z,
                reference_context.surface_z,
                reference_context.adlayer_z,
            ]

        shifts = candidate_xy_shifts(source_groups, target_groups)
        for shift_x, shift_y in shifts:
            layer_sse = []
            for src_points, tgt_points in zip(source_groups, target_groups):
                shifted_points = shift_frac_xy(src_points, shift_x, shift_y)
                layer_sse.append(layer_assignment_sse(rotated.lattice, shifted_points, tgt_points))

            if any(not math.isfinite(sse) for sse in layer_sse):
                continue

            xy_sse = sum(layer_sse)
            z_penalty_sse, shift_z = z_penalty(
                rotated, groups, target_z, params["z_spacing_weight"], params["z_spread_weight"]
            )
            total_sse = xy_sse + z_penalty_sse
            total_rmse = math.sqrt(total_sse / float(len(rotated)))
            xy_rmse = math.sqrt(xy_sse / float(len(rotated)))
            sort_key = (total_rmse, xy_rmse)

            if best_key is None or sort_key < best_key:
                best_key = sort_key
                best_structure = apply_cart_shift(rotated, shift_x, shift_y, -shift_z)
                best_info = AlignmentInfo(
                    orientation_name=orientation_name,
                    z_flipped=z_flipped,
                    rotation_angle_deg=float(angle),
                    layer_mode=layer_mode,
                    layer_counts_low_to_high="/".join(str(c) for c in counts),
                    shift_frac_x=float(shift_x),
                    shift_frac_y=float(shift_y),
                    shift_z_A=float(-shift_z),
                    score_rmse_A=total_rmse,
                    xy_rmse_A=xy_rmse,
                    z_penalty_A=math.sqrt(z_penalty_sse / float(len(rotated))),
                    per_layer_rmse_A=per_layer_rmse_text(layer_sse, counts),
                )

    if best_structure is None or best_info is None:
        raise RuntimeError("No valid alignment candidate was found.")
    return best_structure, best_info


def align_generated_structure(
    generated: Structure,
    facet: str,
    reference_context: ReferenceContext,
    params: dict[str, float],
    need_flip_label: bool | None = None,
) -> tuple[Structure, AlignmentInfo, bool, bool, str]:
    """r1 (design 12 §10-3(b)): `need_flip_label` を渡すと、9:9 縮退時
    （`resolve_flip_decision()` が `flip_rule_raw == "2layer_width"` と判定した
    ケース）に限り、幾何の z 幅判定を surface ラベル由来の判定へ置き換える。
    `classify_generated_layers()` / `evaluate_orientation()` は無変更のまま、
    引数も追加せずに呼び出す（design 12 §10-2 の禁止事項の解除範囲に厳密に従う）。

    Returns:
        (best_struct, best_info, need_flip_geom, need_flip_used, flip_rule)
    """
    if not (16 <= len(generated) <= 20):
        raise ValueError(f"Generated structure must have 16-20 atoms, got {len(generated)}")

    classification = classify_generated_layers(generated, reference_context, params)
    need_flip_geom, need_flip_used, flip_rule = resolve_flip_decision(classification, need_flip_label)

    if need_flip_used == need_flip_geom:
        # ラベル上書きなし（r0 と完全に同一の経路）。
        oriented_structure = classification.oriented_structure
        orientation_name = classification.orientation_name
    else:
        # ラベルが幾何判定と食い違う場合のみ到達（flip_rule=="2layer_label" 限定）。
        # classify_generated_layers() 内部の base を独立に再計算する
        # （structure_with_unwrapped_cart_coords は純関数であり、内部の base と
        # ビット同一の結果を返す）。flip_structure_z を2重適用して
        # oriented_structure を反転前に戻す方式は採らない: 生成構造の格子角は
        # 理想値からわずかにずれており（実測 beta≈90.22°など）、
        # flip_structure_z の2重適用は厳密な恒等変換にならず ~0.08Å の
        # 数値誤差が生じることを確認済み。
        base = structure_with_unwrapped_cart_coords(generated, reference_context.reference_slab.lattice)
        oriented_structure = flip_structure_z(base)
        orientation_name = "z_flipped"

    best_struct, best_info = evaluate_orientation(
        oriented=oriented_structure,
        facet=facet,
        reference_context=reference_context,
        orientation_name=orientation_name,
        z_flipped=need_flip_used,
        layer_mode=classification.layer_mode,
        counts=classification.layer_counts_low_to_high,
        params=params,
    )

    # v3: 旧版の「2層は反転も試してscore最小を採る」fallbackは撤廃（維持）。
    # 2層のscoreはflip/非flipで縮退する(111対称性)ため向き判定に使えず、
    # 誤った向きを選んでγを崩壊させる原因だった。向きはclassify_generated_layersが
    # 層のz幅で決定的に決める(表面=幅大=高z)ので、ここで上書きしない。
    # r1 (design 12 §10-2): 9:9 縮退分岐に限り、ユーザー裁定によりラベルでの
    # 上書きを許可する例外を上の resolve_flip_decision() 経由で実装した。
    # 他分岐（2layer_count/3layer）は無変更のまま。
    return best_struct, best_info, need_flip_geom, need_flip_used, flip_rule


def build_reconstructed_slab(reference_slab: Structure, aligned_generated: Structure) -> Structure:
    replace_indices = set(get_top_n_indices_by_fractional_z(reference_slab, 18))
    bulk_sites = [site for i, site in enumerate(reference_slab) if i not in replace_indices]
    new_sites = bulk_sites + list(aligned_generated)
    return Structure(
        lattice=reference_slab.lattice,
        species=[site.specie for site in new_sites],
        coords=[site.frac_coords for site in new_sites],
        coords_are_cartesian=False,
    )


def infer_flip_rule(layer_mode: str, layer_counts_low_to_high: str) -> str:
    """design 12 §3-5: recon_summary.csv の flip_rule 列用。

    classify_generated_layers() / evaluate_orientation() の判定ロジックには
    一切手を入れず（design 12 §7 禁止事項）、AlignmentInfo が既に保持している
    layer_mode と layer_counts_low_to_high（`evaluate_orientation()` 内の
    `layer_counts_low_to_high="/".join(str(c) for c in counts)` 由来の
    "low/high" 文字列）から事後的に復元する。

    is_valid_two_layer_counts の制約（2層のどちらか一方が厳密に9で、他方は
    [surface_min_count, 9]）上、2層で counts の両要素が等値になるのは
    (9,9) のときに限られる。したがって classify_generated_layers 内の
    分岐（両要素が異なるなら個数規則 "2layer_count"、等しい (=9,9縮退)
    なら z幅規則 "2layer_width"）は、この counts の等値判定だけで判定式
    そのものに触れずに再現できる。
    """
    if layer_mode == "3-layer":
        return "3layer"
    if layer_mode == "2-layer":
        parts = layer_counts_low_to_high.split("/")
        if len(parts) == 2 and parts[0] == parts[1]:
            return "2layer_width"
        return "2layer_count"
    return ""


def resolve_flip_decision(
    classification: LayerClassification,
    need_flip_label: bool | None,
) -> tuple[bool, bool, str]:
    """design 12 §10-3(b): 9:9 縮退時（`infer_flip_rule()` が `"2layer_width"` と
    判定したケース）に限り、幾何の z 幅判定を surface ラベル由来の判定へ置き換える。

    `classify_generated_layers()` には一切触れず、その戻り値
    （`LayerClassification`）と外部から渡された `need_flip_label` だけから
    決定する（判定関数への引数追加はしない）。`need_flip_label` は
    `07_generate/output/<gen_id>/generated_index.csv` 由来の
    `True`/`False`/`None`（`None` = ラベル非分離で判定不能）。

    Returns:
        (need_flip_geom, need_flip_used, flip_rule)
        need_flip_geom: classify_generated_layers() が決めた生の判定値（無変更）
        need_flip_used: 実際に再構成の向きとして使う値
        flip_rule: "2layer_count" | "2layer_label" | "2layer_width_fallback" | "3layer"
    """
    need_flip_geom = classification.z_flipped
    flip_rule_raw = infer_flip_rule(
        classification.layer_mode,
        "/".join(str(c) for c in classification.layer_counts_low_to_high),
    )
    if flip_rule_raw == "2layer_width":
        if need_flip_label is not None:
            # ラベルで上書き（design 12 §10-2 のユーザー裁定に基づく唯一の例外）。
            return need_flip_geom, bool(need_flip_label), "2layer_label"
        # ラベル非分離 -> 従来どおり幾何判定にフォールバック（式自体は無変更）。
        return need_flip_geom, need_flip_geom, "2layer_width_fallback"
    # 2layer_count / 3layer は不変（ラベルを一切参照しない）。
    return need_flip_geom, need_flip_geom, flip_rule_raw


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 9: reconstruct generated cells into reference slabs")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    args = ap.parse_args()

    config = load_config(args.config)
    recon_cfg = config.get("reconstruct")
    if recon_cfg is None:
        sys.exit("ERROR: config missing 'reconstruct' section")

    required_keys = [
        "angle_tol_deg",
        "ab_equal_rtol",
        "ab_equal_atol",
        "min_substrate_layer_count",
        "subsurface_min_count",
        "subsurface_max_count",
        "adlayer_min_count",
        "adlayer_max_count",
        "surface_min_count",
        "surface_max_count",
        "zsplit_threshold_factor",
        "z_spacing_weight",
        "z_spread_weight",
    ]
    missing = [k for k in required_keys if k not in recon_cfg]
    if missing:
        sys.exit(f"ERROR: config.reconstruct missing key(s): {missing}")
    params = {k: recon_cfg[k] for k in required_keys}

    # gen_id 化（design 12 §3-4）。silent fallback は作らない（LESSONS C1）:
    # gen_id が取得できなければ model_id へフォールバックせず sys.exit する。
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit(
            "ERROR: registry.gen_id is unset (null). "
            "Set it in pipeline.yaml before running Stage 9."
        )

    facets = [str(f) for f in config["enumerate"]["facets"]]

    generated_root = PROJECT_ROOT / "07_generate" / "output" / str(gen_id)
    if not generated_root.exists():
        sys.exit(f"ERROR: {generated_root} not found. Run Stage 7 first.")

    # r1 (design 12 §10-3(a)): surface ラベル由来の need_flip_label を
    # generated_index.csv から読む。CIF の _atom_site_surface には依存しない
    # （§2-3 の r0 判断を維持）。無ければ silent fallback を作らず sys.exit する
    # (LESSONS C1 / A14)。
    index_csv = generated_root / "generated_index.csv"
    if not index_csv.exists():
        sys.exit(
            f"ERROR: {index_csv} not found. Run 07_generate/scripts/collect.py first "
            "(need_flip_label is required for the r1 2layer_width->label override; "
            "design 12 §10-3(a))."
        )
    label_lookup: dict[tuple[str, str], bool | None] = {}
    with open(index_csv, newline="", encoding="utf-8") as f:
        for idx_row in _csv.DictReader(f):
            cif_name = idx_row.get("cif_name") or ""
            if not cif_name:
                continue
            stem = Path(cif_name).stem
            raw_label = (idx_row.get("need_flip_label") or "").strip()
            key = (idx_row.get("condition", ""), stem)
            label_lookup[key] = None if raw_label == "" else (raw_label.lower() in ("true", "1"))

    output_dir = PROJECT_ROOT / "09_reconstruct" / "output" / str(gen_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_contexts: dict[str, ReferenceContext] = {}
    for facet in facets:
        ref_path = PROJECT_ROOT / "00_raw" / "output" / f"pristine_{facet}.cif"
        if not ref_path.exists():
            sys.exit(f"ERROR: reference slab not found: {ref_path}")
        internal_facet = FACET_NAME_MAP[facet]
        reference_contexts[internal_facet] = build_reference_context(
            Structure.from_file(str(ref_path)), internal_facet
        )

    input_cifs = sorted(p for p in generated_root.rglob("*.cif") if p.is_file())
    if not input_cifs:
        sys.exit(f"ERROR: no CIF files found under {generated_root}")

    rows: list[dict[str, Any]] = []
    n_ok = 0
    skip_reasons: dict[str, int] = {}
    n_oversized = 0

    def _skip(struct_id: str, cond: str, reason: str, facet: str = "", oversized: bool = False):
        nonlocal n_oversized
        skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
        if oversized:
            n_oversized += 1
        rows.append(
            {
                "id": struct_id,
                "cond": cond,
                "facet": facet,
                "status": "skipped",
                "skip_reason": reason,
                "oversized_layer": oversized,
                # design 12 §3-5/§10-3: 判定に到達しなかったので空文字（未到達を
                # False に潰さない）。
                "need_flip_geom": "",
                "need_flip_used": "",
                "flip_rule": "",
            }
        )

    for cif_path in input_cifs:
        rel = cif_path.relative_to(generated_root)  # <cond>/cif/<id>.cif (design 12 §3-1)
        cond = rel.parts[0] if len(rel.parts) >= 2 else ""
        struct_id = cif_path.stem
        try:
            generated = Structure.from_file(str(cif_path))
        except Exception:
            _skip(struct_id, cond, "read_error")
            continue

        internal_facet = classify_facet_from_lattice(
            generated, params["angle_tol_deg"], params["ab_equal_rtol"], params["ab_equal_atol"]
        )
        if internal_facet is None or internal_facet not in reference_contexts:
            _skip(struct_id, cond, "facet_unclassified")
            continue

        facet_label = [k for k, v in FACET_NAME_MAP.items() if v == internal_facet][0]

        # r1 (design 12 §10-3(a)): (condition, cif_name の stem) で引く。
        # 見つからない場合も None 扱い（ラベル利用不能 -> フォールバック。
        # silent corruption ではなく、r0 以前と同じ幾何フォールバック挙動）。
        need_flip_label = label_lookup.get((cond, struct_id))

        try:
            aligned, info, need_flip_geom, need_flip_used, flip_rule = align_generated_structure(
                generated=generated,
                facet=internal_facet,
                reference_context=reference_contexts[internal_facet],
                params=params,
                need_flip_label=need_flip_label,
            )
            reconstructed = build_reconstructed_slab(
                reference_contexts[internal_facet].reference_slab, aligned
            )
        except Exception:
            base = structure_with_unwrapped_cart_coords(
                generated, reference_contexts[internal_facet].reference_slab.lattice
            )
            oversized = diagnose_oversized_layer(base, reference_contexts[internal_facet], params)
            _skip(struct_id, cond, "alignment_failed", facet_label, oversized=oversized)
            continue

        out_sub = output_dir / cond
        out_sub.mkdir(parents=True, exist_ok=True)
        recon_cif = out_sub / f"{struct_id}_recon7L.cif"
        reconstructed.to(fmt="cif", filename=str(recon_cif))
        # design 12 §10-3(b): need_flip_geom は classify_generated_layers() が
        # 決めた生の判定値（無変更）。need_flip_used は実際に再構成に使った値
        # （2layer_label のときのみ両者が食い違いうる）。flip_rule は
        # align_generated_structure() が resolve_flip_decision() 経由で返す。
        # D9-A/G9-A の一致率は need_flip_geom で測る（need_flip_used で測ると
        # ラベル上書き分が自明に一致し意味を失う。design 12 §10-3(b)）。
        rows.append(
            {
                "id": struct_id,
                "cond": cond,
                "facet": facet_label,
                "status": "ok",
                "skip_reason": "",
                "oversized_layer": False,
                "need_flip_geom": need_flip_geom,
                "need_flip_used": need_flip_used,
                "flip_rule": flip_rule,
            }
        )
        n_ok += 1

    summary_path = output_dir / "recon_summary.csv"
    fieldnames = [
        "id", "cond", "facet", "status", "skip_reason", "oversized_layer",
        "need_flip_geom", "need_flip_used", "flip_rule",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as fp:
        w = _csv.DictWriter(fp, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"[recon] ok={n_ok}/{len(rows)}  skip={skip_reasons}  oversized_layer={n_oversized}")
    print(f"Saved reconstructed CIFs under: {output_dir}  (summary: {summary_path})")


if __name__ == "__main__":
    main()
