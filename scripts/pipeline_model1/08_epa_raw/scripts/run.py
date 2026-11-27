#!/usr/bin/env python3
"""Stage 8: single-point EPA calculation right after generation (before reconstruction).

Ported from: ${PROJECT_ROOT}/Analysis/Calculate/calc_generated_energy_simple.py
Ported to: the fragment-cell model pipeline, stage 08_epa_raw
Changes made when porting (the output design is an exception to "minimal changes" here:
the search and output layers are replaced, while the core of the energy calculation is reused):
- Search layer: the old recursive search of root_dir for `cifs` folders is replaced by
  enumeration of the condition directories `<gen_id>/<cond>/cif/*.cif` of Stage 7
  (initially `<model_id>/<cond>/*.cif` was assumed, but
  the actual output identifier of Stage 7 is gen_id, and Stage 7 itself does not write loose CIFs either; they are
  produced by the zip extraction of 07_generate/scripts/collect.py)
- Output layer: the old "generated_energy_simple.csv distributed to the parent directory of each cifs folder"
  is aggregated into a single 08_epa_raw/output/<gen_id>/epa_raw.csv
  (columns: id, cond, N_gen, E_SP, EPA, n_nonPt)
- The MACE call convention follows 03_relax/scripts/relax_slabs.py
  (mace_mp(model=path, device=, default_dtype="float64", head=) + the
  mace_mp() default fallback when <FILL>). The old direct MACECalculator(model_paths=...) specification
  + multiprocessing worker scheme does not fit naturally
  with the single-process execution model via runner.py, so it is serialized into reuse of the model within a single process (the calc
  is reused inside the for loop)
- The timeout is replaced from the queue timeout via multiprocessing by a simple
  signal.alarm-based timeout (a change accompanying the serialization. UNIX only; GPU synchronous calls assumed)
- No relaxation is done (the old script only did single-point calculations, with no relaxation loop; nothing to remove)
- The broken-structure filter (detect_broken_structure) and the timeout handling are reused as in the old logic
- The "skip if the CSV already exists" logic is removed (it would hinder provenance tracking)
- All hard-coded model_path/root_dir/timeout/distance thresholds/device are replaced by yaml injection
  (epa_raw: section. The MACE model path refers to external.mace_model, and gen_id refers to
  registry.gen_id)
- SP failures are not swallowed; the number of failures is recorded and written to epa_raw_failures.json
  (for the check "count = number of generated structures (0 SP failures)")

Usage:
  python run.py --config <pipeline.yaml>
"""
from __future__ import annotations

import argparse
import csv
import json
import signal
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml
from ase.data import chemical_symbols, covalent_radii
from ase.io import read

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PT_ATOMIC_NUMBER = 78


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


def resolve_mace_model(mace_model_cfg: dict[str, Any]) -> str | None:
    """Same approach as 00_raw/scripts/run.py and 03_relax/scripts/relax_slabs.py."""
    path = mace_model_cfg.get("path")
    if path is None or path == "<FILL>":
        print(
            "WARNING: external.mace_model.path is unset (\"<FILL>\"); "
            "falling back to mace_mp() default model."
        )
        return None
    return path


def load_calc(config: dict[str, Any], device: str):
    from mace.calculators import mace_mp

    mace_cfg = config["external"]["mace_model"]
    model = resolve_mace_model(mace_cfg)
    return mace_mp(model=model, device=device, default_dtype="float64", head=mace_cfg["head"])


def iter_structure_files(structure_dir: Path) -> list[Path]:
    """Port of iter_structure_files of calc_generated_energy_simple.py."""
    supported_name_prefixes = ("poscar", "contcar")
    supported_suffixes = {".cif", ".vasp", ".poscar"}

    candidates: list[Path] = []
    for path in structure_dir.rglob("*"):
        if not path.is_file():
            continue
        name_lower = path.name.lower()
        if name_lower.startswith(supported_name_prefixes):
            candidates.append(path)
            continue
        if path.suffix.lower() in supported_suffixes:
            candidates.append(path)

    unique_by_resolved = {p.resolve(): p for p in candidates}
    unique = list(unique_by_resolved.values())
    unique.sort(key=lambda p: str(p.relative_to(structure_dir)))
    return unique


def read_structure(structure_file: Path):
    try:
        return read(str(structure_file))
    except Exception:
        return read(str(structure_file), format="vasp")


def detect_broken_structure(
    atoms,
    min_distance_abs: float,
    min_distance_scale: float,
    max_abs_position: float = 1.0e4,
) -> Optional[str]:
    """Port of detect_broken_structure of calc_generated_energy_simple.py (numerical behaviour unchanged)."""
    num_atoms = len(atoms)
    if num_atoms == 0:
        return "no atoms"

    positions = atoms.get_positions()
    if not np.isfinite(positions).all():
        return "non-finite atomic positions (NaN/Inf)"
    if np.max(np.abs(positions)) > max_abs_position:
        return f"atomic positions exceed threshold ({max_abs_position:.1f} A)"

    cell = np.asarray(atoms.cell)
    if not np.isfinite(cell).all():
        return "non-finite cell parameters (NaN/Inf)"

    if num_atoms < 2:
        return None

    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    flat_idx = int(np.argmin(distances))
    i, j = np.unravel_index(flat_idx, distances.shape)
    min_dist = float(distances[i, j])

    zi = int(atoms.numbers[i])
    zj = int(atoms.numbers[j])
    ri = covalent_radii[zi] if 0 <= zi < len(covalent_radii) else 0.0
    rj = covalent_radii[zj] if 0 <= zj < len(covalent_radii) else 0.0
    threshold = max(min_distance_abs, min_distance_scale * (ri + rj))

    if min_dist < threshold:
        si = chemical_symbols[zi] if 0 <= zi < len(chemical_symbols) else str(zi)
        sj = chemical_symbols[zj] if 0 <= zj < len(chemical_symbols) else str(zj)
        return f"too-short interatomic distance ({si}-{sj}: {min_dist:.3f} A < {threshold:.3f} A)"

    return None


class _TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _TimeoutError()


def compute_energy_with_timeout(atoms, calc, timeout_sec: float) -> tuple[Optional[float], Optional[str]]:
    """Compute the SP energy within a single process. The timeout is disabled if timeout_sec<=0.
    Serialized from the multiprocessing worker + queue timeout (old implementation) to a signal.alarm-based scheme
    (to be consistent with the single-process execution model of runner.py).
    """
    atoms.calc = calc
    if timeout_sec <= 0:
        try:
            return float(atoms.get_potential_energy()), None
        except Exception as exc:  # pragma: no cover - defensive
            return None, f"{type(exc).__name__}: {exc}"

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(int(timeout_sec))
    try:
        energy = float(atoms.get_potential_energy())
        return energy, None
    except _TimeoutError:
        return None, f"calculation timeout (> {timeout_sec:.1f}s)"
    except Exception as exc:  # pragma: no cover - defensive
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def find_condition_dirs(generated_root: Path) -> list[Path]:
    """Enumerate the condition directories of the form <generated_root>/<cond>/."""
    if not generated_root.exists():
        return []
    return sorted(p for p in generated_root.iterdir() if p.is_dir())


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 8: raw (pre-reconstruction) single-point EPA")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    args = ap.parse_args()

    config = load_config(args.config)
    epa_raw_cfg = config.get("epa_raw")
    if epa_raw_cfg is None:
        sys.exit("ERROR: config missing 'epa_raw' section")

    device = epa_raw_cfg.get("device")
    timeout_sec = epa_raw_cfg.get("timeout_sec")
    min_interatomic_dist = epa_raw_cfg.get("min_interatomic_dist")
    n_gen_range = epa_raw_cfg.get("n_gen_range")
    if device is None:
        sys.exit("ERROR: epa_raw.device is not set in pipeline.yaml")
    if timeout_sec is None:
        sys.exit("ERROR: epa_raw.timeout_sec is not set in pipeline.yaml")
    if min_interatomic_dist is None:
        sys.exit("ERROR: epa_raw.min_interatomic_dist is not set in pipeline.yaml")
    if not n_gen_range:
        sys.exit("ERROR: epa_raw.n_gen_range is not set in pipeline.yaml")

    # use gen_id. No silent fallback is made:
    # if gen_id cannot be obtained, do not fall back to model_id; call sys.exit.
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit(
            "ERROR: registry.gen_id is unset (null). "
            "Set it in pipeline.yaml before running Stage 8."
        )

    generated_root = PROJECT_ROOT / "07_generate" / "output" / str(gen_id)
    if not generated_root.exists():
        sys.exit(f"ERROR: {generated_root} not found. Run Stage 7 first.")

    cond_dirs = find_condition_dirs(generated_root)
    if not cond_dirs:
        sys.exit(f"ERROR: no condition directories found under {generated_root}")

    # zero-file guard (newly added): even if the condition directories exist,
    # if there are 0 structure files across all conditions, do not proceed with an empty list; call sys.exit.
    structure_files_by_cond: dict[str, list[Path]] = {
        cond_dir.name: iter_structure_files(cond_dir) for cond_dir in cond_dirs
    }
    total_structure_files = sum(len(v) for v in structure_files_by_cond.values())
    if total_structure_files == 0:
        sys.exit(
            f"ERROR: no structure files (.cif/.vasp/.poscar) found under any condition "
            f"directory in {generated_root}"
        )

    calc = load_calc(config, device)

    out_dir = PROJECT_ROOT / "08_epa_raw" / "output" / str(gen_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    n_gen_out_of_range: list[str] = []

    for cond_dir in cond_dirs:
        cond = cond_dir.name
        structure_files = structure_files_by_cond[cond]
        for structure_file in structure_files:
            struct_id = structure_file.stem
            try:
                atoms = read_structure(structure_file)
            except Exception as exc:
                failures.append({"id": struct_id, "cond": cond, "reason": f"read_error: {exc}"})
                continue

            broken_reason = detect_broken_structure(
                atoms,
                min_distance_abs=min_interatomic_dist,
                min_distance_scale=0.55,
            )
            if broken_reason is not None:
                failures.append({"id": struct_id, "cond": cond, "reason": f"broken: {broken_reason}"})
                continue

            energy, error_reason = compute_energy_with_timeout(atoms, calc, timeout_sec)
            if error_reason is not None:
                failures.append({"id": struct_id, "cond": cond, "reason": error_reason})
                continue

            n_gen = len(atoms)
            if not (n_gen_range[0] <= n_gen <= n_gen_range[1]):
                n_gen_out_of_range.append(struct_id)

            n_nonpt = int(sum(1 for z in atoms.numbers if int(z) != PT_ATOMIC_NUMBER))

            rows.append(
                {
                    "id": struct_id,
                    "cond": cond,
                    "N_gen": n_gen,
                    "E_SP": energy,
                    "EPA": energy / n_gen if n_gen else 0.0,
                    "n_nonPt": n_nonpt,
                }
            )

    epa_raw_csv = out_dir / "epa_raw.csv"
    with open(epa_raw_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "cond", "N_gen", "E_SP", "EPA", "n_nonPt"])
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "id": r["id"],
                    "cond": r["cond"],
                    "N_gen": r["N_gen"],
                    "E_SP": f"{r['E_SP']:.6f}",
                    "EPA": f"{r['EPA']:.6f}",
                    "n_nonPt": r["n_nonPt"],
                }
            )

    failures_path = out_dir / "epa_raw_failures.json"
    with open(failures_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_failures": len(failures),
                "failures": failures,
                "n_gen_out_of_range": n_gen_out_of_range,
                "n_gen_range": n_gen_range,
            },
            f,
            indent=2,
        )

    print(
        f"Stage 8 complete. rows={len(rows)} failures={len(failures)} "
        f"n_gen_out_of_range={len(n_gen_out_of_range)} -> {epa_raw_csv}"
    )
    if failures:
        sys.exit(f"ERROR: {len(failures)} structures failed SP evaluation (see {failures_path})")


if __name__ == "__main__":
    main()
