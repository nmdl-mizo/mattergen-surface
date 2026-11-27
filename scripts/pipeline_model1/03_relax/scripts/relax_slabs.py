#!/usr/bin/env python3
"""Stage 3: MACE relaxation of Stage 2 representative slabs.

Ported from: ${PROJECT_ROOT}/MatterGen_Pt_v2/02_relax/scripts/relax_slabs.py
Ported to: the fragment-cell model pipeline, stage 03_relax
Changes made when porting:
- All parameters (nfix/fmax/optimizer/cell_filter/head/model etc.) are injected from yaml, from the relax section of
  pipeline.yaml + external.mace_model (removes a source of stale defaults).
  No CLI defaults are held (--nfix/--fmax cannot be overridden on the command line)
- nfix=45 is applied uniformly to all structures (sym/asym alike; the old version used inconsistent values, sym=36/asym=45)
- The input directory is changed to the representative CIFs of 02_dedup/output/ (the representative column of *_groups.csv,
  deduplicated). The old direct --filelist/--facet specification is abolished
- The output directory is changed to 03_relax/output/
- Physical isolation of converged=False structures: converged structures are written to 03_relax/output/converged/ and non-converged ones to
  03_relax/output/nonconverged/ separately. Downstream stages refer only to
  converged/
- The MACE model path and head are read from config["external"]["mace_model"]
  (when <FILL>, fall back to the default model of mace_mp(); same approach as 00_raw/scripts/run.py)
- cell_drift is still self-verified and recorded in relax_summary.csv

Usage:
  python relax_slabs.py --config <pipeline.yaml> [--device cuda|cpu] [--limit N] [--shard i/N]

Input: the representative column of 02_dedup/output/{facet}_groups.csv (deduplicated; joined across facets).
Output: 03_relax/output/converged/<stem>_relaxed.cif, 03_relax/output/nonconverged/<stem>_relaxed.cif,
      03_relax/output/relax_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.optimize import BFGS, FIRE

PROJECT_ROOT = Path(__file__).resolve().parents[2]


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
    """Same approach as 00_raw/scripts/run.py: when <FILL> is unregistered, fall back to the mace_mp() default."""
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


def collect_representative_cifs() -> list[str]:
    """Collect the representative column of 02_dedup/output/{facet}_groups.csv across facets,
    remove duplicates and return them in a fixed sorted order (deterministic processing).
    """
    dedup_dir = PROJECT_ROOT / "02_dedup" / "output"
    reps: set[str] = set()
    for csv_path in sorted(dedup_dir.glob("*_groups.csv")):
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                reps.add(row["representative"])
    return sorted(reps)


def _fmax_free(a, fix_idx: np.ndarray) -> float:
    """Maximum force-component norm of the movable atoms after applying the constraints."""
    f = a.get_forces()
    free = np.ones(len(a), dtype=bool)
    free[fix_idx] = False
    return float(np.sqrt((f[free] ** 2).sum(1)).max()) if free.any() else 0.0


def relax_one(
    path: str,
    calc,
    n_fix: int,
    fmax: float,
    bfgs_steps: int,
    fire_steps: int,
) -> tuple[Any, float, float, int, bool, float, str]:
    """Unified relaxation operator. Positions only, lower n_fix layers fixed (ascending z), cell fixed (no cell filter).

    optimizer corresponds to relax.optimizer=[BFGS, FIRE] of pipeline.yaml:
    "BFGS -> if not converged, continue with FIRE from the BFGS end point" (equivalent to the old opt_mode="bfgs+fire", the default operation).
    Returns: (atoms, energy_eV, fmax_final, nsteps, converged, cell_drift_A, opt_used)
    """
    a = read(path)
    z = a.get_positions()[:, 2]
    fix_idx = np.argsort(z)[:n_fix]  # fix the lowest n_fix atoms in ascending z
    a.set_constraint(FixAtoms(indices=fix_idx))
    a.calc = calc
    cell0 = a.cell.array.copy()

    opt = BFGS(a, logfile=None)  # no cell filter = fixed cell
    opt.run(fmax=fmax, steps=bfgs_steps)
    nsteps, opt_used = opt.nsteps, "bfgs"
    if _fmax_free(a, fix_idx) > fmax:
        # BFGS did not converge (oscillation) -> continue with FIRE from the same atoms
        optf = FIRE(a, logfile=None)
        optf.run(fmax=fmax, steps=fire_steps)
        nsteps += optf.nsteps
        opt_used = "bfgs+fire"

    fmax_fin = _fmax_free(a, fix_idx)
    cell_drift = float(np.abs(a.cell.array - cell0).max())  # check that the cell is unchanged (should be 0)
    converged = fmax_fin <= fmax
    return a, float(a.get_potential_energy()), fmax_fin, nsteps, converged, cell_drift, opt_used


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3: MACE relaxation of dedup representatives")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--limit", type=int, default=0, help="for testing: only the first N entries")
    ap.add_argument("--shard", default="", help='split into a SLURM array by "i/N" (round-robin)')
    args = ap.parse_args()

    config = load_config(args.config)
    relax_cfg = config["relax"]
    n_fix = relax_cfg["nfix"]
    fmax = relax_cfg["fmax"]
    bfgs_steps = relax_cfg.get("bfgs_steps", 1000)
    fire_steps = relax_cfg.get("fire_steps", 2000)

    if relax_cfg.get("cell_filter", "none") not in (None, "none"):
        sys.exit(
            f"ERROR: relax.cell_filter={relax_cfg.get('cell_filter')!r} not supported; "
            "Stage 3 relaxation is position-only (cell fixed) per design §3 Stage 3."
        )

    paths = collect_representative_cifs()
    if not paths:
        sys.exit("ERROR: no representative CIFs found under 02_dedup/output/*_groups.csv")

    if args.shard:
        i, n = map(int, args.shard.split("/"))
        paths = paths[i::n]
    if args.limit:
        paths = paths[: args.limit]

    out_dir = PROJECT_ROOT / "03_relax" / "output"
    conv_dir = out_dir / "converged"
    nonconv_dir = out_dir / "nonconverged"
    conv_dir.mkdir(parents=True, exist_ok=True)
    nonconv_dir.mkdir(parents=True, exist_ok=True)

    calc = load_calc(config, args.device)

    summary_path = out_dir / "relax_summary.csv"
    is_new = not summary_path.exists()
    fout = open(summary_path, "a", newline="")
    w = csv.writer(fout)
    if is_new:
        w.writerow(
            [
                "src",
                "relaxed_cif",
                "energy_eV",
                "fmax_final",
                "steps",
                "converged",
                "cell_drift_A",
                "opt",
                "sec",
            ]
        )

    t0 = time.time()
    n_conv = n_nonconv = n_err = 0
    for i, p in enumerate(paths):
        try:
            ts = time.time()
            a, energy, fm, nsteps, converged, drift, opt_used = relax_one(
                p, calc, n_fix, fmax, bfgs_steps, fire_steps
            )
            stem = Path(p).stem
            dest_dir = conv_dir if converged else nonconv_dir
            rc = dest_dir / f"{stem}_relaxed.cif"
            write(rc, a)
            w.writerow(
                [
                    p,
                    str(rc),
                    f"{energy:.6f}",
                    f"{fm:.4f}",
                    nsteps,
                    converged,
                    f"{drift:.2e}",
                    opt_used,
                    f"{time.time() - ts:.1f}",
                ]
            )
            fout.flush()
            if converged:
                n_conv += 1
            else:
                n_nonconv += 1
            if (i + 1) % 20 == 0 or args.limit:
                print(
                    f"  [{i + 1}/{len(paths)}] E={energy:.3f} fmax={fm:.4f} "
                    f"steps={nsteps} conv={converged} opt={opt_used} drift={drift:.1e}"
                )
        except Exception as e:  # pragma: no cover - defensive, mirrors legacy behavior
            n_err += 1
            w.writerow([p, "", "", "", "", f"ERR:{e}", "", "", ""])
            fout.flush()
            print(f"  ERR {p}: {e}")
    fout.close()

    print(
        f"DONE {len(paths)} structures converged={n_conv} nonconverged={n_nonconv} err={n_err} "
        f"{time.time() - t0:.1f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
