#!/usr/bin/env python3
"""Stage 0: raw materials fixation for pt-surface-model-for-paper.

Fixes the source CIF (mp-126, Pt conventional standard), fully relaxes the
bulk cell to obtain E/atom under MACE-MH-1 (omat_pbe head), and generates
three pristine (defect-free) reference slabs (111/100/110) used as the
zero-defect baseline for every later stage.

Usage:
    python run.py --config config/pipeline.yaml [--device cuda|cpu]

Design reference: docs/design/12_stage0_raw_materials.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: Path) -> dict[str, Any]:
    """Load a pipeline.yaml config file as a dict.

    Raises:
        SystemExit: if the file is missing or fails to parse.
    """
    if not config_path.exists():
        sys.exit(f"ERROR: config not found: {config_path}")
    try:
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        sys.exit(f"ERROR: failed to parse {config_path}: {exc}")
    if not isinstance(config, dict):
        sys.exit(f"ERROR: {config_path} did not parse to a mapping.")
    return config


def resolve_device(requested: str | None) -> str:
    """Resolve the compute device for MACE.

    If the user did not pass --device, prefer cuda when available and fall
    back to cpu otherwise. If the user explicitly requested cuda but it is
    unavailable, fall back to cpu with a warning rather than hard-failing,
    so this script stays runnable for CPU-only smoke checks (design doc
    section "Notes": "fall back to cpu if no GPU").
    """
    try:
        import torch

        cuda_available = torch.cuda.is_available()
    except ImportError:
        cuda_available = False

    if requested is None:
        return "cuda" if cuda_available else "cpu"
    if requested == "cuda" and not cuda_available:
        print("WARNING: --device cuda requested but no CUDA device found; falling back to cpu.")
        return "cpu"
    return requested


def resolve_mace_model(mace_model_cfg: dict[str, Any]) -> str | None:
    """Resolve the mace_mp `model` argument from pipeline.yaml.

    external.mace_model.path may still be the placeholder "<FILL>" (not
    yet registered). In that case, return None so mace_mp() falls back to
    its bundled default model instead of failing on a literal "<FILL>"
    path.
    """
    path = mace_model_cfg.get("path")
    if path is None or path == "<FILL>":
        print("WARNING: external.mace_model.path is unset (\"<FILL>\"); "
              "falling back to mace_mp() default model.")
        return None
    return path


def relax_bulk(cif_path: Path, config: dict[str, Any], device: str) -> dict[str, Any]:
    """Fully relax the bulk Pt cell (cell + positions) with MACE-MH-1.

    Returns a dict with cif_sha256, epa_eV, a0_ang, natom, fmax_achieved,
    plus the relaxed ase.Atoms object under key "atoms" for downstream use
    by the caller (not serialized).
    """
    from ase.filters import FrechetCellFilter
    from ase.io import read as ase_read
    from ase.optimize import FIRE
    from mace.calculators import mace_mp

    mace_cfg = config["external"]["mace_model"]
    model = resolve_mace_model(mace_cfg)

    bulk = ase_read(str(cif_path))
    calc = mace_mp(
        model=model,
        device=device,
        default_dtype="float64",
        head=mace_cfg["head"],
    )
    bulk.calc = calc

    ecf = FrechetCellFilter(bulk)
    opt = FIRE(ecf)
    opt.run(fmax=0.001, steps=500)

    forces = bulk.get_forces()
    fmax_achieved = float(abs(forces).max())
    epa = float(bulk.get_potential_energy() / len(bulk))
    a0 = float(bulk.cell.cellpar()[0])

    cif_sha256 = hashlib.sha256(cif_path.read_bytes()).hexdigest()

    return {
        "cif_sha256": cif_sha256,
        "epa_eV": epa,
        "a0_ang": a0,
        "natom": len(bulk),
        "fmax_achieved": fmax_achieved,
    }


def _identify_layers(slab, z_tol: float = 0.01) -> list[list[int]]:
    """Cluster the sites of a slab into atomic layers by fractional z.

    Sites are grouped so that consecutive (sorted) fractional-z values
    within z_tol of each other fall in the same layer; a gap larger than
    z_tol starts a new layer. Returns a list of layers (each a list of
    site indices into `slab`), ordered from smallest z to largest z.
    """
    indexed = sorted(
        range(len(slab)), key=lambda i: slab[i].frac_coords[2]
    )
    layers: list[list[int]] = []
    prev_z: float | None = None
    for i in indexed:
        z = slab[i].frac_coords[2]
        if prev_z is None or (z - prev_z) > z_tol:
            layers.append([])
        layers[-1].append(i)
        prev_z = z
    return layers


def generate_pristine_slab(
    facet_str: int,
    config: dict[str, Any],
    output_dir: Path,
) -> Path:
    """Build one pristine (defect-free) reference slab from the pre-built
    base CIF for this facet, following the legacy pipeline's method:
    read the 1x1 base slab -> make a 3x3x1 supercell -> trim to the top
    n_layers atomic layers (by fractional z).

    The base CIFs already encode the correct surface termination/vacuum
    for each facet (see docs/design/02_script_transplant_ledger.md); this
    function does not call pymatgen's SlabGenerator at all, avoiding the
    facet-dependent atoms-per-layer surprises that made the previous
    SlabGenerator-based approach diverge from the legacy 63-atom slabs
    for the 100/110 facets.

    Validates that the trimmed slab has exactly
    (atoms in top n_layers of the 3x3x1 supercell) == 63 atoms for every
    facet (7 layers x 9 atoms/layer for a 3x3x1 supercell of a 1
    atom/layer primitive base CIF). Raises AssertionError if not.
    """
    from pymatgen.core import Structure

    base_cifs = config["paths"]["base_cifs"]
    base_path = PROJECT_ROOT / base_cifs[str(facet_str)]
    if not base_path.exists():
        sys.exit(f"ERROR: base CIF not found for facet {facet_str}: {base_path}")

    slab = Structure.from_file(str(base_path))

    sc = config["enumerate"]["supercell"]
    slab.make_supercell([sc[0], sc[1], sc[2]])

    n_target_layers = config["enumerate"]["n_layers"]
    layers = _identify_layers(slab)
    assert len(layers) >= n_target_layers, (
        f"facet {facet_str}: base CIF supercell has only {len(layers)} "
        f"layers, need at least {n_target_layers}"
    )

    # Keep the top n_target_layers layers (largest z = surface side);
    # if the base CIF already has exactly n_target_layers, this is a
    # no-op trim.
    keep_layers = layers[-n_target_layers:]
    keep_indices = sorted(i for layer in keep_layers for i in layer)

    trimmed = Structure.from_sites([slab[i] for i in keep_indices])

    expected_natom = 63
    assert len(trimmed) == expected_natom, (
        f"facet {facet_str}: trimmed pristine slab atom count mismatch. "
        f"got {len(trimmed)}, expected {expected_natom} "
        f"(n_layers={n_target_layers}, supercell={sc})"
    )

    out_path = output_dir / f"pristine_{facet_str}.cif"
    trimmed.to(filename=str(out_path))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: raw materials fixation")
    parser.add_argument("--config", required=True, help="Path to pipeline.yaml")
    parser.add_argument(
        "--device",
        default=None,
        choices=["cuda", "cpu"],
        help="Compute device for MACE (default: cuda if available, else cpu)",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config = load_config(config_path)

    cif_path = PROJECT_ROOT / config["paths"]["raw_cif"]
    if not cif_path.exists():
        sys.exit(f"ERROR: raw CIF not found: {cif_path}")

    output_dir = PROJECT_ROOT / "00_raw" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    # 1. Bulk relaxation -> E/atom
    bulk_result = relax_bulk(cif_path, config, device)
    epa_path = output_dir / "bulk_epa.json"
    with open(epa_path, "w", encoding="utf-8") as f:
        json.dump(bulk_result, f, indent=2)
    print(f"Bulk E/atom: {bulk_result['epa_eV']:.6f} eV -> {epa_path}")

    # 2. Pristine reference slabs (defect-free) per facet, built from the
    #    pre-built base CIFs (config["paths"]["base_cifs"]) rather than
    #    pymatgen's SlabGenerator.
    for facet_str in config["enumerate"]["facets"]:
        out_path = generate_pristine_slab(facet_str, config, output_dir)
        print(f"Pristine facet {facet_str}: {out_path}")

    print("Stage 0 complete.")


if __name__ == "__main__":
    main()
