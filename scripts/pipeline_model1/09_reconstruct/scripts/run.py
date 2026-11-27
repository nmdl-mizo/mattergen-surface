#!/usr/bin/env python3
"""
Reconstruct generated Pt surface slabs by matching the generated 18-atom region
to facet-specific FCC layer registries.

Ported from: ${PROJECT_ROOT}/MatterGen_Pt_v2/06_evaluate/scripts/03_reconstruct_generated_v4.py
        (diffed against the file of the same name on the MatterGen_Pt_v3 side; no difference was found, so the v2 side is adopted)
Ported to: the fragment-cell model pipeline, stage 09_reconstruct

Change history (from the header of the source; the whole history is stated here):
  v2: reference = raw clean (v0a0) 63-atom slab. To be consistent with the nfix45 relaxation that freezes the bottom 45.
  v3: the orientation decision for the 2-layer (9/9) classification is made deterministically by the z width (spread) of the layers. The old v2
      "unconditionally flip the 2 layers of 111" and "misjudgment by fallback due to degenerate 2-layer scores" were removed
      (a fix made after a collapse of gamma recurred in one of the 111 cases, with a maximum Delta-gamma of 6.3 J/m^2).
  v4: support for a variable number of atoms (16-20 with vacancies). Added the range checks of is_valid_two/three_layer_counts.
  This version (port into the fragment-cell model pipeline): the orientation logic of v3 is kept as it is
      (to prevent a recurrence of the gamma collapse; the structure orientation matters even for the EPA-only
      treatment of this work). The following are changed:
      - All hard-coded constants (angle_tol_deg etc.) are injected from yaml, from the reconstruct: section of
        pipeline.yaml. ROTATION_CANDIDATES/STACKING_PERIOD are left in the code as geometric algorithm
        constants (facet symmetry and stacking period; they are kept out of the
        yaml injection)
      - The reference slab path is changed from the old path directly under surface-db to 00_raw/output/pristine_<facet>.cif
        (facet names are unified to the notation 111/100/110 without parentheses)
      - The input search is changed from <generated_dir>/model{M}/{cond}/*.cif to
        07_generate/output/<gen_id>/<cond>/**/*.cif (output layout of Stage 7.
        The loose CIFs that 07_generate/scripts/collect.py extracted from the zip into
        <cond>/cif/*.cif are picked up recursively with rglob)
        (initially <model_id> was assumed, but the actual output
        identifier of Stage 7 is gen_id)
      - The output is changed to 09_reconstruct/output/<gen_id>/<cond>/*.cif and
        recon_summary.csv (columns: id, cond, facet, status, skip_reason,
        oversized_layer, need_flip_geom, flip_rule)
        (the column layout follows the design.
        need_flip_geom/flip_rule are additional columns for the orientation diagnostic. The decision logic itself is
        unchanged; they are only recorded in the output)
      - The oversized_layer decision is newly added (a detection flag so that, if it is not 0 at the gate,
        reflection into the classification logic is forced. The source has no
        corresponding logic, so diagnose_oversized_layer() is newly added to diagnose
        whether the layer could be split by the z-gap but a layer exceeds the prescribed range of the number of atoms, i.e. whether the range of
        is_valid_two/three_layer_counts is a superset. Implementer's decision)
      - There is no OppositeSide-equivalent processing in the source, so there is nothing to remove
      - The CLI is unified to the yaml-injection style via --config (the old argparse arguments generated_dir/output-dir/
        shard/models/conds are abolished. The shard function is out of scope for this port)

Algorithm (as in the header of the source)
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

Usage:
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

# facet names are unified to the naming of 00_raw/output/pristine_<facet>.cif (without parentheses).
# The internal algorithm (ROTATION_CANDIDATES etc.) uses the "(1_1_1)" notation keys of the source
# as they are, so a correspondence table of the facet names is provided.
FACET_NAME_MAP = {"111": "(1_1_1)", "100": "(1_0_0)", "110": "(1_1_0)"}

# --- algorithm constants (derived from geometric properties = facet symmetry and stacking period; outside yaml injection by decision) ---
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
    # v4: support for a variable number of atoms (16-20). The subsurface is always the full 9 layers; the surface is 6-9 because of vacancies.
    # Hence one of the 2 layers is exactly 9 and the other is in [surface_min_count, 9]. (9,9) is also included.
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
    """oversized_layer diagnosis (newly added; the source has no corresponding logic).

    Among the causes for choose_layer_counts_from_structure failing without a candidate,
    the case "the layers could be split by the z-gap, but the number of atoms of one of the layers
    exceeds the upper limit of the expected range" is detected as oversized_layer=True
    (a flag so that, if it is not 0 at the gate, reflection into the classification logic is forced).
    If there is no split within the range at all, it is False (failure due to another cause).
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
        low_count, high_count = int(counts[0]), int(counts[1])  # counts are in low->high z order
        if low_count != high_count:
            # v4: variable number of atoms (vacancies). Full 9 layer = subsurface (bulk side = low z), partial layer (<9) = surface (high z).
            # If the low-z side is the partial layer, flip it to bring the full 9 layer to low z (the orientation is determined deterministically by the counts).
            need_flip = low_count < high_count
            final_counts = tuple(reversed(counts)) if need_flip else tuple(counts)
            return LayerClassification(
                oriented_structure=flip_structure_z(base) if need_flip else base,
                layer_mode=mode,
                layer_counts_low_to_high=final_counts,
                orientation_name="z_flipped" if need_flip else "as_is",
                z_flipped=need_flip,
            )
        # (9,9): same as v3. Decided deterministically as "the layer with the larger z width (spread) is the surface side (high z)".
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
    """`need_flip_label` override: when it is given, only in the 9:9 degenerate case
    (the case where `resolve_flip_decision()` judged `flip_rule_raw == "2layer_width"`),
    the geometric z-width decision is replaced by a decision derived from the surface label.
    `classify_generated_layers()` / `evaluate_orientation()` are called unchanged,
    without adding arguments (strictly within the range in which the prohibition was lifted).

    Returns:
        (best_struct, best_info, need_flip_geom, need_flip_used, flip_rule)
    """
    if not (16 <= len(generated) <= 20):
        raise ValueError(f"Generated structure must have 16-20 atoms, got {len(generated)}")

    classification = classify_generated_layers(generated, reference_context, params)
    need_flip_geom, need_flip_used, flip_rule = resolve_flip_decision(classification, need_flip_label)

    if need_flip_used == need_flip_geom:
        # no label override (exactly the same path as before).
        oriented_structure = classification.oriented_structure
        orientation_name = classification.orientation_name
    else:
        # Reached only when the label disagrees with the geometric decision (limited to flip_rule=="2layer_label").
        # The base inside classify_generated_layers() is recomputed independently
        # (structure_with_unwrapped_cart_coords is a pure function and returns a result
        # bit-identical to the internal base). The method of applying flip_structure_z twice
        # to bring oriented_structure back to before the flip is not adopted: the lattice angles of the generated structures
        # deviate slightly from the ideal values (e.g. measured beta=90.22 deg), and
        # applying flip_structure_z twice is not an exact identity transformation; it was confirmed that
        # a numerical error of ~0.08 A arises.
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

    # v3: the old fallback "for 2 layers also try the flip and take the minimum score" is removed (kept).
    # The score of the 2 layers is degenerate between flip and non-flip (111 symmetry), so it cannot be used for the orientation decision,
    # and it was a cause of choosing the wrong orientation and collapsing gamma. The orientation is decided deterministically by classify_generated_layers
    # from the z width of the layers (surface = large width = high z), so it is not overwritten here.
    # Exception: only in the 9:9 degenerate branch, overriding by the label is allowed
    # (implemented via resolve_flip_decision() above).
    # The other branches (2layer_count/3layer) are unchanged.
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
    """Used for the flip_rule column of recon_summary.csv.

    The decision logic of classify_generated_layers() / evaluate_orientation() is not touched at all
    (prohibition); it is restored after the fact from what AlignmentInfo already holds,
    layer_mode and layer_counts_low_to_high (the string derived from
    `layer_counts_low_to_high="/".join(str(c) for c in counts)` inside `evaluate_orientation()`,
    in "low/high" form).

    By the constraint of is_valid_two_layer_counts (for 2 layers, one of the two is exactly 9 and the other is in
    [surface_min_count, 9]), both elements of counts for 2 layers are equal
    only for (9,9). Hence the branch inside classify_generated_layers
    (if the two elements differ: the count rule "2layer_count"; if equal (=9,9 degenerate):
    the z-width rule "2layer_width") can be reproduced from this equality test of counts alone
    without touching the decision formula itself.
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
    """Only in the 9:9 degenerate case (the case where `infer_flip_rule()` judged `"2layer_width"`),
    replace the geometric z-width decision by a decision derived from the surface label.

    `classify_generated_layers()` is not touched at all; the decision is made only from its return value
    (`LayerClassification`) and the externally given `need_flip_label`
    (no argument is added to the decision function). `need_flip_label` is derived from
    `07_generate/output/<gen_id>/generated_index.csv`:
    `True`/`False`/`None` (`None` = the label is not separated, so no decision is possible).

    Returns:
        (need_flip_geom, need_flip_used, flip_rule)
        need_flip_geom: the raw decision value decided by classify_generated_layers() (unchanged)
        need_flip_used: the value actually used as the reconstruction orientation
        flip_rule: "2layer_count" | "2layer_label" | "2layer_width_fallback" | "3layer"
    """
    need_flip_geom = classification.z_flipped
    flip_rule_raw = infer_flip_rule(
        classification.layer_mode,
        "/".join(str(c) for c in classification.layer_counts_low_to_high),
    )
    if flip_rule_raw == "2layer_width":
        if need_flip_label is not None:
            # override by the label (the only exception).
            return need_flip_geom, bool(need_flip_label), "2layer_label"
        # label not separated -> fall back to the geometric decision as before (the formula itself is unchanged)
        return need_flip_geom, need_flip_geom, "2layer_width_fallback"
    # 2layer_count / 3layer are unchanged (the label is not referenced at all).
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

    # use gen_id. No silent fallback is made:
    # if gen_id cannot be obtained, do not fall back to model_id; call sys.exit.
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

    # Read need_flip_label derived from the surface label from generated_index.csv.
    # It does not depend on _atom_site_surface of the CIF.
    # If it is missing, no silent fallback is made; call sys.exit.
    #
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
                # Not reached the decision, so an empty string (the unreached case is not
                # collapsed into False).
                "need_flip_geom": "",
                "need_flip_used": "",
                "flip_rule": "",
            }
        )

    for cif_path in input_cifs:
        rel = cif_path.relative_to(generated_root)  # <cond>/cif/<id>.cif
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

        # Look up by (condition, stem of cif_name).
        # A missing entry is also treated as None (label unusable -> fallback.
        # Not silent corruption; the same geometric fallback behaviour as before.)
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
        # need_flip_geom is the raw decision value decided by classify_generated_layers()
        # (unchanged). need_flip_used is the value actually used for the reconstruction
        # (the two can differ only for 2layer_label). flip_rule is returned by
        # align_generated_structure() via resolve_flip_decision().
        # The agreement rate of the orientation diagnostic is measured with need_flip_geom (measuring with need_flip_used would make
        # the label-overridden part agree trivially and lose its meaning.).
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
