#!/usr/bin/env python3
"""Stage 10a: MACE relaxation of Stage 9 reconstructed slabs (+ shard merge).

Source (prototype of the relaxation operator): 03_relax/scripts/relax_slabs.py
(same type for the MACE loading convention, BFGS->FIRE continuation, cell_drift and converged decision).
Source (timeout scheme): 08_epa_raw/scripts/run.py (signal.alarm, serialized single process).

Input: rows with status=='ok' of 09_reconstruct/output/<gen_id>/recon_summary.csv
      + <cond>/<id>_recon7L.cif in the same directory.
Output: 10_evaluate/output/<gen_id>/relax/{converged,nonconverged}/<cond>/<id>_relaxed.cif,
      10_evaluate/output/<gen_id>/relax_generated_summary.shard<i>.csv,
      10_evaluate/output/<gen_id>/10a_DONE_shard<i> (--substage 10a);
      10_evaluate/output/<gen_id>/relax_generated_summary.csv (--substage 10a-merge).

Call: run.py calls relax_shard() / merge() according to --substage 10a / 10a-merge.
Direct execution is prohibited (go through runner.py --stage 10_evaluate --stage-args "...").

Implementer's decisions:
- The threshold `VRAM_MIN_FREE_GIB` of the VRAM precheck has no corresponding yaml key in the design,
  so, following the precedent of 07_generate/scripts/run.py:75-84 (the decision for the same gap),
  the same conservative value (10.0 GiB) was adopted as a module constant
  (the MACE relaxation of this stage should be much lighter than the batch=64 diffusion generation of Stage 7,
  and 10.0 GiB should be a sufficiently conservative lower bound; there is no calibration measurement beyond that).
- The n>0 guard of the shard completion marker is implemented by directly inspecting the length of the list of
  target ids before processing starts. Reason: relax/{converged,nonconverged}/ is
  a directory shared by all shards, so a glob count there
  (runner_guards_local.assert_artifacts) cannot detect that "this shard processed 0 items this time"
  (it would wrongly count the artifacts of existing shards as its own).
  Since sys.exit is called before writing the summary CSV when 0 targets are detected,
  write_done_marker() is called on the shard-specific summary CSV (a file name that does not collide with other shards)
  "after it has already been confirmed that there are >0 targets".
- `per_structure_timeout_sec` is a direct port of the signal.alarm scheme of
  08_epa_raw/scripts/run.py and is applied to the whole of relax_one()
  (the whole relaxation loop) (the design pseudocode does not specify where the timeout applies,
  so the natural interpretation, a "timeout on the whole processing of one structure", was adopted).
"""
from __future__ import annotations

import csv
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ase.constraints import FixAtoms
from ase.io import read, write

import struct_utils

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Implementer's decision (see the docstring above): since the design has no key for the vram precheck threshold,
# the precedent VRAM_MIN_FREE_GIB=10.0 of 07_generate/scripts/run.py:84 is followed.
VRAM_MIN_FREE_GIB = 10.0

SUMMARY_FIELDNAMES = [
    "id",
    "cond",
    "facet",
    "src_cif",
    "relaxed_cif",
    "energy_eV",
    "fmax_final",
    "steps",
    "converged",
    "cell_drift_A",
    "opt",
    "sec",
    "rmsd_movable_A",
    "status",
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
    """Load the MACE calculator once and return it (reused).

    This is the path that actually loads MACE. Do not call it on the login host (no GPU)
    (the function definition itself can be imported, and the actual call occurs only after passing the
    guard inside main()).
    """
    from mace.calculators import mace_mp

    mace_cfg = config["external"]["mace_model"]
    model = resolve_mace_model(mace_cfg)
    return mace_mp(model=model, device=device, default_dtype="float64", head=mace_cfg["head"])


def _fmax_free(atoms, fix_idx: np.ndarray) -> float:
    """Maximum force-component norm of the movable atoms after applying the constraints (same type as 03_relax/scripts/relax_slabs.py)."""
    f = atoms.get_forces()
    free = np.ones(len(atoms), dtype=bool)
    free[fix_idx] = False
    return float(np.sqrt((f[free] ** 2).sum(1)).max()) if free.any() else 0.0


class _TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _TimeoutError()


def relax_one(
    src_cif: str,
    calc,
    nfix: int,
    fmax: float,
    bfgs_steps: int,
    fire_steps: int,
    timeout_sec: float,
) -> dict[str, Any]:
    """Relaxation of one structure + computation of rmsd_movable_A/cell_drift_A.

    Returns:
        dict with keys: atoms, energy_eV, fmax_final, steps, converged,
        cell_drift_A, opt, rmsd_movable_A.
    """
    from ase.optimize import BFGS, FIRE

    old_handler = None
    if timeout_sec and timeout_sec > 0:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(int(timeout_sec))
    try:
        atoms = read(src_cif)
        atoms_before = atoms.copy()
        z = atoms.get_positions()[:, 2]
        fix_idx = np.argsort(z)[:nfix]
        atoms.set_constraint(FixAtoms(indices=fix_idx))
        atoms.calc = calc
        cell0 = atoms.cell.array.copy()

        opt = BFGS(atoms, logfile=None)
        opt.run(fmax=fmax, steps=bfgs_steps)
        nsteps, opt_used = opt.nsteps, "bfgs"
        if _fmax_free(atoms, fix_idx) > fmax:
            optf = FIRE(atoms, logfile=None)
            optf.run(fmax=fmax, steps=fire_steps)
            nsteps += optf.nsteps
            opt_used = "bfgs+fire"

        fmax_fin = _fmax_free(atoms, fix_idx)
        cell_drift = float(np.abs(atoms.cell.array - cell0).max())
        converged = fmax_fin <= fmax
        rmsd = struct_utils.rmsd_movable(atoms_before, atoms, nfix)
        energy = float(atoms.get_potential_energy())
    finally:
        if timeout_sec and timeout_sec > 0:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    return {
        "atoms": atoms,
        "energy_eV": energy,
        "fmax_final": fmax_fin,
        "steps": nsteps,
        "converged": converged,
        "cell_drift_A": cell_drift,
        "opt": opt_used,
        "rmsd_movable_A": rmsd,
    }


def load_targets(gen_id: str) -> tuple[list[dict[str, str]], dict[str, int], dict[str, int]]:
    """Return the rows with status=='ok' of Stage 9 recon_summary.csv as targets, in (cond, id) order.

    Record the counts by status and by skip_reason
    (nothing is silently dropped). Returns: (targets, status_counts, skip_reason_counts).
    """
    recon_dir = PROJECT_ROOT / "09_reconstruct" / "output" / gen_id
    summary_csv = recon_dir / "recon_summary.csv"
    if not summary_csv.exists():
        sys.exit(f"ERROR: {summary_csv} not found. Run Stage 9 first.")

    with open(summary_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    status_counts: dict[str, int] = {}
    skip_reason_counts: dict[str, int] = {}
    for r in rows:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
        if r["status"] != "ok":
            reason = r.get("skip_reason") or "(empty)"
            skip_reason_counts[reason] = skip_reason_counts.get(reason, 0) + 1

    ok_rows = [r for r in rows if r["status"] == "ok"]
    # "Sort the target ids and distribute round-robin". The id is unique only within a cond
    # (struct_idx of 07_generate starts from 0 for each cond), so sort by (cond, id) to
    # obtain a deterministic order (implementer's decision).
    ok_rows.sort(key=lambda r: (r["cond"], r["id"]))

    targets = [
        {
            "id": r["id"],
            "cond": r["cond"],
            "facet": r["facet"],
            "src_cif": str(recon_dir / r["cond"] / f"{r['id']}_recon7L.cif"),
        }
        for r in ok_rows
    ]
    return targets, status_counts, skip_reason_counts


def _parse_shard(shard: str) -> tuple[int, int]:
    if not shard:
        return 0, 1
    i_str, n_str = shard.split("/")
    return int(i_str), int(n_str)


def relax_shard(config: dict[str, Any], shard: str) -> None:
    """`--substage 10a`: run the relaxation of one shard."""
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None:
        sys.exit("ERROR: config missing 'evaluate.relax_generated' section")
    required_keys = [
        "nfix", "fmax", "cell_filter", "device", "opt", "bfgs_steps",
        "fire_steps", "cell_drift_max_A", "n_top_range", "per_structure_timeout_sec",
    ]
    missing = [k for k in required_keys if k not in rg_cfg]
    if missing:
        sys.exit(f"ERROR: config.evaluate.relax_generated missing key(s): {missing}")

    nfix = rg_cfg["nfix"]
    fmax = rg_cfg["fmax"]
    bfgs_steps = rg_cfg["bfgs_steps"]
    fire_steps = rg_cfg["fire_steps"]
    device = rg_cfg["device"]
    timeout_sec = rg_cfg["per_structure_timeout_sec"]

    if rg_cfg["cell_filter"] not in (None, "none"):
        sys.exit(
            f"ERROR: evaluate.relax_generated.cell_filter={rg_cfg['cell_filter']!r} not "
            "supported; Stage 10a relaxation is position-only (cell fixed) per design 13 §3-1."
        )
    if rg_cfg["opt"] != "bfgs+fire":
        sys.exit(
            f"ERROR: evaluate.relax_generated.opt={rg_cfg['opt']!r} not supported; "
            "only 'bfgs+fire' (BFGS then FIRE-continuation-if-unconverged) is implemented."
        )

    targets, status_counts, skip_reason_counts = load_targets(gen_id)
    i, n = _parse_shard(shard)
    shard_targets = targets[i::n]

    print(
        f"[10a shard {i}/{n}] recon_summary status_counts={status_counts} "
        f"skip_reason_counts={skip_reason_counts} shard_targets={len(shard_targets)}/{len(targets)}"
    )

    # n>0 guard: if there are 0 targets, neither the summary CSV is written nor
    # write_done_marker() is called (see "Implementer's decisions" at the top of the docstring).
    if not shard_targets:
        sys.exit(
            f"ERROR: shard {i}/{n} has 0 target structures "
            f"(total targets={len(targets)}); refusing to write an empty completion "
            "marker (LESSONS B3)."
        )

    out_dir = PROJECT_ROOT / "10_evaluate" / "output" / gen_id
    conv_dir = out_dir / "relax" / "converged"
    nonconv_dir = out_dir / "relax" / "nonconverged"
    conv_dir.mkdir(parents=True, exist_ok=True)
    nonconv_dir.mkdir(parents=True, exist_ok=True)

    # Check the free physical VRAM just before the start of the stage.
    import runner_guards_local as guards

    guards.vram_precheck(min_free_gib=VRAM_MIN_FREE_GIB)

    calc = load_calc(config, device)

    shard_csv = out_dir / f"relax_generated_summary.shard{i}.csv"
    n_conv = n_nonconv = n_err = 0
    t0 = time.time()
    with open(shard_csv, "w", newline="", encoding="utf-8") as fout:
        w = csv.DictWriter(fout, fieldnames=SUMMARY_FIELDNAMES)
        w.writeheader()
        for j, tgt in enumerate(shard_targets):
            ts = time.time()
            try:
                result = relax_one(
                    tgt["src_cif"], calc, nfix, fmax, bfgs_steps, fire_steps, timeout_sec
                )
                dest_dir = conv_dir if result["converged"] else nonconv_dir
                dest_dir_cond = dest_dir / tgt["cond"]
                dest_dir_cond.mkdir(parents=True, exist_ok=True)
                relaxed_cif = dest_dir_cond / f"{tgt['id']}_relaxed.cif"
                write(str(relaxed_cif), result["atoms"])
                # Numeric columns are written with repr() without rounding (Python float round-trip exact
                # representation). This is so that the check "converged == (fmax_final<=fmax) holds in all
                # rows" is not broken by a threshold crossing caused by fixed-decimal rounding
                # (if rounded with .6f etc., when fmax_fin is very close to the threshold,
                # the rounded string may cross the threshold and contradict the converged column).
                w.writerow(
                    {
                        "id": tgt["id"],
                        "cond": tgt["cond"],
                        "facet": tgt["facet"],
                        "src_cif": tgt["src_cif"],
                        "relaxed_cif": str(relaxed_cif),
                        "energy_eV": repr(result["energy_eV"]),
                        "fmax_final": repr(result["fmax_final"]),
                        "steps": result["steps"],
                        "converged": result["converged"],
                        "cell_drift_A": repr(result["cell_drift_A"]),
                        "opt": result["opt"],
                        "sec": f"{time.time() - ts:.1f}",
                        "rmsd_movable_A": repr(result["rmsd_movable_A"]),
                        "status": "ok",
                    }
                )
                if result["converged"]:
                    n_conv += 1
                else:
                    n_nonconv += 1
            except Exception as e:  # noqa: BLE001 - record, continue
                n_err += 1
                w.writerow(
                    {
                        "id": tgt["id"],
                        "cond": tgt["cond"],
                        "facet": tgt["facet"],
                        "src_cif": tgt["src_cif"],
                        "relaxed_cif": "",
                        "energy_eV": "",
                        "fmax_final": "",
                        "steps": "",
                        "converged": "",
                        "cell_drift_A": "",
                        "opt": "",
                        "sec": f"{time.time() - ts:.1f}",
                        "rmsd_movable_A": "",
                        "status": f"ERR:{e}",
                    }
                )
                print(f"  ERR {tgt['id']}/{tgt['cond']}: {e}", file=sys.stderr)
            fout.flush()
            if (j + 1) % 20 == 0:
                print(f"  [{j + 1}/{len(shard_targets)}] conv={n_conv} nonconv={n_nonconv} err={n_err}")

    print(
        f"[10a shard {i}/{n}] DONE {len(shard_targets)} structures converged={n_conv} "
        f"nonconverged={n_nonconv} err={n_err} {time.time() - t0:.1f}s -> {shard_csv}"
    )

    guards.write_done_marker(
        dir=str(out_dir),
        glob=f"relax_generated_summary.shard{i}.csv",
        min_count=1,
        marker=f"10a_DONE_shard{i}",
    )


def merge(config: dict[str, Any]) -> None:
    """`--substage 10a-merge`: join the CSVs of all shards."""
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None or "n_shards" not in rg_cfg:
        sys.exit("ERROR: config missing 'evaluate.relax_generated.n_shards'")
    n_shards = rg_cfg["n_shards"]

    out_dir = PROJECT_ROOT / "10_evaluate" / "output" / gen_id

    missing_markers = [
        i for i in range(n_shards) if not (out_dir / f"10a_DONE_shard{i}").exists()
    ]
    if missing_markers:
        sys.exit(f"ERROR: missing shard completion markers for shard(s): {missing_markers}")

    all_rows: list[dict[str, str]] = []
    for i in range(n_shards):
        shard_csv = out_dir / f"relax_generated_summary.shard{i}.csv"
        if not shard_csv.exists():
            sys.exit(f"ERROR: shard csv not found: {shard_csv}")
        with open(shard_csv, newline="", encoding="utf-8") as f:
            all_rows.extend(list(csv.DictReader(f)))

    targets, _status_counts, _skip_reason_counts = load_targets(gen_id)
    if len(all_rows) != len(targets):
        sys.exit(
            f"ERROR: merged row count {len(all_rows)} != target count {len(targets)} "
            "(recon_summary.csv status=='ok' rows)."
        )

    merged_path = out_dir / "relax_generated_summary.csv"
    with open(merged_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
        w.writeheader()
        w.writerows(all_rows)

    print(f"[10a-merge] merged {len(all_rows)} rows from {n_shards} shard(s) -> {merged_path}")
