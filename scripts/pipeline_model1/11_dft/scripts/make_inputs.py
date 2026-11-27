#!/usr/bin/env python3
"""Stage 11 `--substage prep` (and the runtime `sp-from-relax` helper called
by the array task script from inside a SLURM job).

Design reference: docs/design/14_stage11_dft.md §3-2.

On a defect of the design (handled by the implementer's decision):
The design states that the per-structure output location is `inputs/<id>/`, but
`id` (= `gen_<struct_idx>`) is not unique across conds, because the struct_idx of Stage 7
starts from 0 for each cond (see the comment in the docstring of 10_evaluate/scripts/relax_generated.py,
and the measurement: 5 of the 37 candidates
share the same id in different conds). Using only `<id>` as the directory name could make the
POSCAR/INCAR/... of two different structures collide in the same directory (silent data corruption).
This implementation applies to the write side the same `<cond>/<id>/` hierarchy as
`relax/converged/<cond>/<id>_relaxed.cif`, which the same design uses as the read path
(the same convention that all Stage 10 stages use consistently).
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from ase.io import read

import dft_utils
from collect import _TRACK_ASSIGNMENT_SUPPORTED_TRACKS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FACETS = ("111", "100", "110")


def _require_dft_cfg(config: dict[str, Any]) -> dict[str, Any]:
    dft_cfg = config.get("dft")
    if dft_cfg is None:
        sys.exit("ERROR: config missing 'dft' section")
    return dft_cfg


def _load_10d_outputs(gen_id: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    stats_dir = PROJECT_ROOT / "10_evaluate" / "stats"
    candidates_csv = stats_dir / f"dft_candidates_{gen_id}.csv"
    manifest_json = stats_dir / f"dft_selection_manifest_{gen_id}.json"
    if not candidates_csv.exists():
        sys.exit(f"ERROR: {candidates_csv} not found. Run Stage 10 (10d) first.")
    if not manifest_json.exists():
        sys.exit(f"ERROR: {manifest_json} not found. Run Stage 10 (10d) first.")

    with open(candidates_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(manifest_json, encoding="utf-8") as f:
        manifest10d = json.load(f)

    n_candidates = manifest10d.get("n_candidates")
    if n_candidates is None:
        sys.exit(f"ERROR: {manifest_json} missing 'n_candidates'")
    if len(rows) != n_candidates:
        sys.exit(
            f"ERROR: candidate CSV row count ({len(rows)}) != "
            f"dft_selection_manifest n_candidates ({n_candidates}) "
            f"(design 14 §3-2 point 1, W1 re-guard)."
        )

    bad_nonpt = [r["id"] for r in rows if int(r["n_nonPt"]) != 0]
    if bad_nonpt:
        sys.exit(
            f"ERROR: {len(bad_nonpt)} candidate row(s) have n_nonPt != 0 "
            f"(pure_pt violation, design 14 §3-2 point 2): {bad_nonpt[:5]}..."
        )
    return rows, manifest10d


_TRACK_ASSIGNMENT_COLUMNS = [
    "id", "cond", "facet", "epa_target", "epa_raw",
    "novel_prerelax", "unique_prerelax",
    "novel_postrelax", "unique_postrelax",
    "matched_ref_material_id", "track",
]


def _write_track_assignment_csv(
    out_dir: Path, track_d: list[dict[str, Any]], healed: list[dict[str, Any]]
) -> Path:
    """Write `track_assignment.csv` (Track D 18 + healed 19 = 37 rows,
    in ascending (cond, id)). The reference list of Track D/healed."""
    combined = sorted(track_d + healed, key=lambda r: (str(r["cond"]), str(r["id"])))
    path = out_dir / "track_assignment.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_TRACK_ASSIGNMENT_COLUMNS)
        w.writeheader()
        for r in combined:
            w.writerow({
                "id": r["id"],
                "cond": r["cond"],
                "facet": r["facet"],
                "epa_target": r["epa_target"],
                "epa_raw": r["epa_raw"],
                "novel_prerelax": dft_utils.to_bool(r["novel"]),
                "unique_prerelax": dft_utils.to_bool(r["unique"]),
                "novel_postrelax": r["novel_postrelax"],
                "unique_postrelax": r["unique_postrelax"],
                "matched_ref_material_id": r["matched_ref_material_id"],
                "track": r["track"],
            })
    return path


def build_inputs_for_candidate(
    row: dict[str, str],
    config: dict[str, Any],
    out_dir: Path,
    inputs_dirname: str = "inputs",
    mode: str = "relax",
) -> None:
    """§3-2 point 4: build POSCAR/INCAR/KPOINTS/POTCAR/meta.json for one
    selected candidate's *relax* inputs (mode="relax", default).

    `inputs_dirname`/`mode` are optional arguments added for
    the single-point independent submission path of Track V (the defaults keep exactly the same behaviour as the existing calls
    for Track D/healed/all). Calling with `inputs_dirname="inputs_trackv"` and
    `mode="sp"` writes a full set of inputs with the SP INCAR
    (`NSW=0, IBRION=-1`) directly from the CIF after MACE relaxation to `inputs_trackv/<cond>/<id>/`
    (the `relax/` directory is not referenced; the design explicitly instructs reusing "the same generation path as the inputs of Track D
    = build_inputs_for_candidate()").
    """
    gen_id = config["registry"]["gen_id"]
    dft_cfg = _require_dft_cfg(config)
    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None or "nfix" not in rg_cfg:
        sys.exit("ERROR: config missing 'evaluate.relax_generated.nfix'")
    nfix = rg_cfg["nfix"]

    cand_id, cond, facet = row["id"], row["cond"], row["facet"]
    if facet not in FACETS:
        sys.exit(f"ERROR: unexpected facet {facet!r} for id={cand_id} cond={cond} (expected one of {FACETS})")

    src_cif = (
        PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "relax" / "converged" / cond / f"{cand_id}_relaxed.cif"
    )
    if not src_cif.exists():
        sys.exit(f"ERROR: {src_cif} not found (design 14 §3-0-1: must exist; silent fallback banned).")

    atoms = read(str(src_cif))
    n_atoms = len(atoms)
    fix_idx = dft_utils.fixed_atom_indices(atoms, nfix)

    dest_dir = out_dir / inputs_dirname / cond / cand_id
    dest_dir.mkdir(parents=True, exist_ok=True)

    dft_utils.write_selective_dynamics_poscar(atoms, fix_idx, dest_dir / "POSCAR")

    incar_params = dft_utils.build_incar_params(dft_cfg, mode=mode)
    (dest_dir / "INCAR").write_text(dft_utils.render_incar(incar_params))

    kmesh_cfg = dft_cfg.get("kmesh")
    centering = dft_cfg.get("kmesh_centering")
    if kmesh_cfg is None or centering is None:
        sys.exit("ERROR: config.dft missing 'kmesh'/'kmesh_centering'")
    if centering != "gamma":
        sys.exit(f"ERROR: config.dft.kmesh_centering={centering!r} != 'gamma' (design 14 §3-2 point 4d, D6)")
    mesh = kmesh_cfg.get(facet)
    if mesh is None:
        sys.exit(f"ERROR: config.dft.kmesh has no entry for facet {facet!r}")
    (dest_dir / "KPOINTS").write_text(dft_utils.render_kpoints_gamma(mesh))

    potcar_src = dft_utils.resolve_potcar_src(dft_cfg, element="Pt")
    dft_utils.assert_potcar_titel(potcar_src, expected_element="Pt")
    potcar_dst = dest_dir / "POTCAR"
    # The distributed POTCAR is read-only, and shutil.copy duplicates the mode as well, so
    # on a re-run of prep it cannot be overwritten with one's own copy. Copy only the contents after unlinking (idempotent)
    if potcar_dst.exists():
        potcar_dst.unlink()
    shutil.copyfile(potcar_src, potcar_dst)
    potcar_dst.chmod(0o644)

    meta = {
        "id": cand_id,
        "cond": cond,
        "facet": facet,
        "src_cif": str(src_cif),
        "src_cif_sha256": dft_utils.sha256_file(src_cif),
        "n_atoms": n_atoms,
        "nfix": nfix,
        "n_movable": n_atoms - nfix,
        "fixed_atom_indices": sorted(int(i) for i in fix_idx.tolist()),
        "epa_raw_stage8": float(row["epa_raw"]),
        "epa_target": float(row["epa_target"]) if row.get("epa_target") not in (None, "") else None,
    }
    (dest_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def build_sp_inputs_from_relax(config: dict[str, Any], cand_id: str, cond: str) -> None:
    """Runtime helper invoked by the array task script (`--substage
    sp-from-relax`) after the relax OUTCAR/CONTCAR exist: cut the relaxed
    CONTCAR down to the top-N surface unit (same function as 10a, imported
    to avoid definition drift) and write SP inputs into sp/<cond>/<id>/.
    """
    gen_id = config["registry"]["gen_id"]
    dft_cfg = _require_dft_cfg(config)
    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None or "nfix" not in rg_cfg or "n_top_range" not in rg_cfg:
        sys.exit("ERROR: config missing 'evaluate.relax_generated.nfix'/'n_top_range'")
    nfix = rg_cfg["nfix"]
    n_top_range = rg_cfg["n_top_range"]

    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    relax_dir = out_dir / "relax" / cond / cand_id
    contcar = relax_dir / "CONTCAR"
    if not contcar.exists():
        sys.exit(f"ERROR: {contcar} not found (relax must complete before sp-from-relax).")

    meta_path = out_dir / "inputs" / cond / cand_id / "meta.json"
    if not meta_path.exists():
        sys.exit(f"ERROR: {meta_path} not found (run prep first).")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    facet = meta["facet"]

    # The same cutting function of cut_topn.py (import. Physical
    # copy is not allowed = to prevent definition drift). Add 10_evaluate/scripts to sys.path and
    # import the reference module as it is (no copied implementation is made).
    sys.path.insert(0, str(PROJECT_ROOT / "10_evaluate" / "scripts"))
    import cut_topn  # noqa: E402

    atoms = read(str(contcar), format="vasp")
    n = len(atoms) - nfix
    assert n_top_range[0] <= n <= n_top_range[1], (
        f"sp-from-relax: N_top={n} out of range {n_top_range} for id={cand_id} cond={cond} "
        f"(len(atoms)={len(atoms)}, nfix={nfix})"
    )
    top = cut_topn.cut_topn_atoms(atoms, n)

    sp_dir = out_dir / "sp" / cond / cand_id
    sp_dir.mkdir(parents=True, exist_ok=True)
    from ase.io import write

    write(str(sp_dir / "POSCAR"), top, format="vasp", direct=True, sort=False)

    incar_params = dft_utils.build_incar_params(dft_cfg, mode="sp")
    (sp_dir / "INCAR").write_text(dft_utils.render_incar(incar_params))

    kmesh_cfg = dft_cfg["kmesh"]
    mesh = kmesh_cfg.get(facet)
    if mesh is None:
        sys.exit(f"ERROR: config.dft.kmesh has no entry for facet {facet!r}")
    (sp_dir / "KPOINTS").write_text(dft_utils.render_kpoints_gamma(mesh))

    potcar_src = dft_utils.resolve_potcar_src(dft_cfg, element="Pt")
    shutil.copy(potcar_src, sp_dir / "POTCAR")

    sp_meta = {
        "id": cand_id, "cond": cond, "facet": facet,
        "n_top": len(top), "src_contcar": str(contcar),
    }
    (sp_dir / "meta.json").write_text(json.dumps(sp_meta, indent=2, ensure_ascii=False))
    print(f"[sp-from-relax] wrote {len(top)}-atom SP input -> {sp_dir}")


def run_sp_prep_from_relax(
    config: dict[str, Any],
    extra_ids: list[str],
    track: str = "D",
    exclude_ids: list[str] | None = None,
) -> None:
    """Recovery path from the failure of ase being absent on the compute node (fix A / fix D).
    Rows belonging to the relax-completed `track` (default "D") + `extra_ids`:
    the ase-dependent generation of SP inputs (`build_sp_inputs_from_relax()`) is run as a batch on the
    login host instead of the compute node. The same "batch on the login host" pattern as `run_prep_track_v()` (in this file
    around line 865). It only imports and calls the existing
    `build_sp_inputs_from_relax()` and makes no copied
    implementation (to prevent definition drift).

    `exclude_ids`: a list of ids explicitly excluded from the targets fixed by `track`+`extra_ids`.
    If an excluded id does not exist in the targets or is ambiguous,
    sys.exit (no silent skip).
    """
    exclude_ids = exclude_ids or []

    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")
    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id

    # The allowed track values share
    # _TRACK_ASSIGNMENT_SUPPORTED_TRACKS of collect.py (currently ("D", "healed")) by importing it
    # (to prevent definition drift). make_inputs.py does not
    # define its own allow-list. Unknown values cause sys.exit (no silent fallback).
    if track not in _TRACK_ASSIGNMENT_SUPPORTED_TRACKS:
        sys.exit(
            f"ERROR: sp-prep-from-relax --track {track!r} is not supported "
            f"(expected one of {_TRACK_ASSIGNMENT_SUPPORTED_TRACKS}; "
            "design 24 §3-5 D-1)."
        )

    # 1a. Read the rows with track == <track> from track_assignment.csv (the file order matches the row order of the existing
    #     stage11_id_list.csv, confirmed by measurement).
    track_csv = out_dir / "track_assignment.csv"
    if not track_csv.exists():
        sys.exit(f"ERROR: {track_csv} not found.")
    with open(track_csv, newline="", encoding="utf-8") as f:
        track_rows = list(csv.DictReader(f))

    targets: list[tuple[str, str]] = []  # (cond, id), in the order of track_assignment.csv
    for r in track_rows:
        if r.get("track") == track:
            targets.append((r["cond"], r["id"]))

    # 1b. Add extra_ids (in the order given on the CLI). If one does not exist in track_assignment.csv,
    #     exit with ERROR (no silent skip).
    for extra_id in extra_ids:
        matches = [r for r in track_rows if r["id"] == extra_id]
        if not matches:
            sys.exit(
                f"ERROR: --extra-ids id {extra_id!r} not found in {track_csv}"
            )
        if len(matches) > 1:
            # In track_assignment.csv the id can be duplicated across conds (see the module docstring
            # at the top of this file). extra_ids are specified by id only, so
            # if they are not uniquely determined, a wrong cond could be chosen. Stop without a silent fallback.
            sys.exit(
                f"ERROR: --extra-ids id {extra_id!r} is ambiguous in {track_csv} "
                f"({len(matches)} rows share this id across different cond); "
                "cannot disambiguate automatically."
            )
        r = matches[0]
        targets.append((r["cond"], r["id"]))

    # 1c. Duplicates exit with ERROR (no silent dedup).
    seen: set[tuple[str, str]] = set()
    dupes: list[tuple[str, str]] = []
    for t in targets:
        if t in seen:
            dupes.append(t)
        seen.add(t)
    if dupes:
        sys.exit(f"ERROR: duplicate target(s) in sp-prep-from-relax: {dupes}")

    # 1d. Exclude exclude_ids after the targets are fixed. If an excluded id does not exist
    #     in targets or is ambiguous, sys.exit
    #     (no silent skip). Nothing has been written yet at this stage
    #     (as in the breakdown table of the procedure).
    excluded_records: list[dict[str, str]] = []
    for ex_id in exclude_ids:
        ex_matches = [t for t in targets if t[1] == ex_id]
        if not ex_matches:
            sys.exit(
                f"ERROR: --exclude-ids id {ex_id!r} not found among targets "
                f"for track={track!r} (extra_ids={extra_ids})"
            )
        if len(ex_matches) > 1:
            sys.exit(
                f"ERROR: --exclude-ids id {ex_id!r} matches multiple targets "
                f"{ex_matches}; cannot disambiguate automatically."
            )
        ex_cond, ex_cid = ex_matches[0]
        excluded_records.append({"id": ex_cid, "cond": ex_cond})
        targets.remove(ex_matches[0])
    if excluded_records:
        print(
            "[sp-prep-from-relax] excluded "
            f"{len(excluded_records)} id(s) via --exclude-ids: "
            f"{[r['id'] for r in excluded_records]}"
        )

    # 2. Existence guard + check of the actual convergence (the OUTCAR body, not a surface marker).
    #    If even one is missing, sys.exit immediately (no skipping). Nothing is written,
    #    so all checks are done first at this stage before proceeding to 3./4.
    for cond, cid in targets:
        relax_dir = out_dir / "relax" / cond / cid
        contcar = relax_dir / "CONTCAR"
        outcar = relax_dir / "OUTCAR"
        if not contcar.exists() or not outcar.exists():
            sys.exit(f"ERROR: relax artifacts missing for {cond}/{cid} (expected {contcar} and {outcar})")
        outcar_text = outcar.read_text(errors="ignore")
        if "reached required accuracy" not in outcar_text:
            sys.exit(
                f"ERROR: relax not converged for {cond}/{cid} "
                f"('reached required accuracy' not found in {outcar})"
            )

    # 3. Non-empty check of sp/ (no implicit overwriting of existing products). If even one file exists,
    #    exit with ERROR. This is also checked for all entries before writing starts.
    for cond, cid in targets:
        sp_dir = out_dir / "sp" / cond / cid
        if sp_dir.exists() and any(p.is_file() for p in sp_dir.rglob("*")):
            sys.exit(
                f"ERROR: {sp_dir} already contains file(s); refusing to silently "
                "overwrite existing SP inputs. Remove them explicitly (with user "
                "approval) before re-running sp-prep-from-relax."
            )

    # 4. Call the existing build_sp_inputs_from_relax() as it is (no copying).
    summary_records: list[dict[str, Any]] = []
    for cond, cid in targets:
        build_sp_inputs_from_relax(config, cid, cond)
        sp_dir = out_dir / "sp" / cond / cid
        with open(sp_dir / "meta.json", encoding="utf-8") as f:
            sp_meta = json.load(f)
        contcar = out_dir / "relax" / cond / cid / "CONTCAR"
        summary_records.append({
            "id": cid,
            "cond": cond,
            "facet": sp_meta["facet"],
            "n_top": sp_meta["n_top"],
            "contcar_sha256": dft_utils.sha256_file(contcar),
        })

    # 5. CSV id list for the array (the same column layout as the existing stage11_id_list.csv.
    #    The row order = the order of targets (the reference that corresponds 1:1 to the array index).
    #    For track=D the existing file name is kept (backward compatible). For track!=D (healed etc.)
    #    the file names with a track suffix are used
    #    (healed: stage11_sp_recovery_healed_id_list.csv /
    #    sp_prep_recovery_healed_summary.json). This naming rule itself is not stated in the pseudocode of the design
    #    and was derived back from the table of products (implementer's decision).
    name_suffix = "" if track == "D" else f"_{track}"
    id_list_path = out_dir / f"stage11_sp_recovery{name_suffix}_id_list.csv"
    with open(id_list_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["array_index", "id", "cond", "facet"])
        for i, rec in enumerate(summary_records):
            w.writerow([i, rec["id"], rec["cond"], rec["facet"]])
    print(f"[sp-prep-from-relax] wrote {id_list_path} ({len(summary_records)} rows)")

    # 6. Write the generation summary (provenance) to JSON. Record id/cond/facet/n_top/CONTCAR sha256,
    #    and the list of excluded ids.
    summary_path = out_dir / f"sp_prep_recovery{name_suffix}_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "gen_id": gen_id,
                "track": track,
                "n": len(summary_records),
                "targets": summary_records,
                "excluded_ids": excluded_records,
            },
            indent=2, ensure_ascii=False,
        )
    )
    print(f"[sp-prep-from-relax] wrote {summary_path}")
    print(
        f"[sp-prep-from-relax] {len(summary_records)} SP input set(s) generated "
        f"under {out_dir / 'sp'}"
    )


def _write_job_scripts(
    config: dict[str, Any], gen_id: str, selected: list[dict[str, str]],
    pilot: dict[str, str], out_dir: Path,
) -> None:
    """§3-2 point 5-6: array task script + sbatch header + id-list + README."""
    jobs_dir = PROJECT_ROOT / "11_dft" / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "logs").mkdir(parents=True, exist_ok=True)

    dft_cfg = _require_dft_cfg(config)
    slurm_cfg = dft_cfg.get("slurm")
    if slurm_cfg is None:
        sys.exit("ERROR: config.dft.slurm is unset")
    required_slurm_keys = [
        "partition", "nodes", "ntasks", "array_throttle",
        "remote_project_root", "remote_verify_job",
    ]
    missing = [k for k in required_slurm_keys if k not in slurm_cfg]
    if missing:
        sys.exit(f"ERROR: config.dft.slurm missing key(s): {missing}")

    vasp_bin = config.get("external", {}).get("vasp", {}).get("bin")
    if not vasp_bin:
        sys.exit("ERROR: config.external.vasp.bin is unset")

    # Conda environment for calling sp-from-relax, which needs ase on the compute node
    # (an external dependency. No silent fallback).
    compute_python_cfg = config.get("external", {}).get("compute_python", {})
    compute_python_conda_sh = compute_python_cfg.get("conda_sh")
    compute_python_env_name = compute_python_cfg.get("env_name")
    if not compute_python_conda_sh or not compute_python_env_name:
        sys.exit(
            "ERROR: config.external.compute_python.{conda_sh,env_name} is unset"
        )

    # Bug fix (for a measured failure of a SLURM job, RaisedSignal:53):
    # The sbatch and task scripts under jobs/ run on SLURM compute nodes, but
    # those nodes do not have the login-host local path `${PROJECT_ROOT}/...`
    # (=PROJECT_ROOT) (what exists is `${PROJECT_ROOT}/...`).
    # All paths derived from PROJECT_ROOT are replaced by the remote real paths at rendering time.
    # The VASP binary (external.vasp.bin) is a natively remote path from the start, so it is excluded.
    remote_root = slurm_cfg["remote_project_root"]
    remote_verify_job_sh = slurm_cfg["remote_verify_job"]

    def _remotify(local_path: Path) -> str:
        s = str(local_path)
        prefix = str(PROJECT_ROOT)
        if not s.startswith(prefix):
            sys.exit(
                f"ERROR: _remotify: path {s!r} does not start with local PROJECT_ROOT "
                f"{prefix!r}; cannot rewrite to remote_project_root (no silent fallback)."
            )
        return remote_root + s[len(prefix):]

    # id-list: 1 line per selected candidate, in stable (dropped-preserving)
    # order = the `selected` list order (already the manifest order). This
    # is the array-index <-> (id,cond) mapping used as
    # "--array=0-(n_selected-1)".
    id_list_path = out_dir / "stage11_id_list.csv"
    with open(id_list_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["array_index", "id", "cond", "facet"])
        for i, r in enumerate(selected):
            w.writerow([i, r["id"], r["cond"], r["facet"]])

    pilot_idx = next(i for i, r in enumerate(selected) if r["id"] == pilot["id"] and r["cond"] == pilot["cond"])

    config_path = PROJECT_ROOT / "config" / "pipeline.yaml"
    scripts_dir = PROJECT_ROOT / "11_dft" / "scripts"

    task_script = jobs_dir / "task_relax_sp.sh"
    task_script.write_text(f"""#!/bin/bash
# Stage 11 array task: VASP relax -> [continue only once if NSW is exhausted] -> convergence check (actual contents)
# -> cut + SP input generation -> VASP SP -> completion marker.
# design 14 §3-2 point 5, §3-0-4, §5b(i)(ii)/A5, A21, A25.
# This script runs on a SLURM compute node, so
# all paths are rendered as the remote real paths derived from remote_project_root/remote_verify_job (config.dft.slurm)
# (the PROJECT_ROOT local to the login host is not used).
#
# Usage: sbatch relax_sp_array.sbatch starts with --array=0-{len(selected) - 1}
# and passes SLURM_ARRAY_TASK_ID as $1 of this script.
set -euo pipefail

module load intel/2023.2.0
module load intelmpi/2021.10.0
export LD_LIBRARY_PATH=/opt/intel/oneapi/mkl/2021.3.0/lib/intel64:${{LD_LIBRARY_PATH:-}}
export SBATCH_CPU_BIND=socket

TASK_IDX="$1"
ROOT="{_remotify(PROJECT_ROOT)}"
GEN_ID="{gen_id}"
CONFIG="{_remotify(config_path)}"
VASP_BIN="{vasp_bin}"
ID_LIST="$ROOT/11_dft/output/$GEN_ID/stage11_id_list.csv"
SCRIPTS_DIR="{_remotify(scripts_dir)}"
VERIFY_JOB_SH="{remote_verify_job_sh}"
NTASKS="${{SLURM_NTASKS:?}}"

LINE_NO=$((TASK_IDX + 2))  # +1 for header, +1 for 1-index
LINE=$(sed -n "${{LINE_NO}}p" "$ID_LIST")
if [ -z "$LINE" ]; then
    echo "ERROR: no id-list row for array_index=$TASK_IDX in $ID_LIST" >&2
    exit 1
fi
ID=$(echo "$LINE" | cut -d, -f2)
COND=$(echo "$LINE" | cut -d, -f3)

INPUTS_DIR="$ROOT/11_dft/output/$GEN_ID/inputs/$COND/$ID"
RELAX_DIR="$ROOT/11_dft/output/$GEN_ID/relax/$COND/$ID"
SP_DIR="$ROOT/11_dft/output/$GEN_ID/sp/$COND/$ID"
mkdir -p "$RELAX_DIR" "$SP_DIR"

# --- relax ---
cp "$INPUTS_DIR"/POSCAR "$INPUTS_DIR"/INCAR "$INPUTS_DIR"/KPOINTS "$INPUTS_DIR"/POTCAR "$RELAX_DIR"/
cd "$RELAX_DIR"
mpirun -np "$NTASKS" "$VASP_BIN" > vasp_relax.log 2>&1

# --- when NSW is exhausted, continue the relaxation only once, with CONTCAR->POSCAR (design 14 §3-0-4) ---
NSW=$(python3 -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['dft']['nsw_relax'])")
N_IONIC=$(python3 "$SCRIPTS_DIR/dft_utils.py" count-ionic-steps --oszicar "$RELAX_DIR/OSZICAR")
CONTINUATION_USED=0
if [ "$N_IONIC" -ge "$NSW" ]; then
    echo "[task $TASK_IDX] NSW exhausted (n_ionic=$N_IONIC >= NSW=$NSW); continuing once from CONTCAR"
    cp OUTCAR OUTCAR.attempt1
    cp OSZICAR OSZICAR.attempt1
    cp CONTCAR POSCAR
    mpirun -np "$NTASKS" "$VASP_BIN" > vasp_relax_continue.log 2>&1
    CONTINUATION_USED=1
fi
echo "$CONTINUATION_USED" > "$RELAX_DIR/CONTINUATION_USED"

# --- actual-contents check (reuse verify_job.sh as the first choice; leave it in the log. The decision is made by collect.py) ---
bash "$VERIFY_JOB_SH" -t vasp -d "$RELAX_DIR" || true

# --- SP input generation (import the same cutting function of cut_topn.py) ---
# The python3 on the PATH of the compute node (miniconda3 base) has no ase, so
# one's own conda environment that has ase is activated only inside a subshell and called.
# Confining it to the subshell avoids polluting the mpirun/VASP execution environment that follows.
(
  source {compute_python_conda_sh}
  conda activate {compute_python_env_name}
  python3 "$SCRIPTS_DIR/run.py" --config "$CONFIG" --substage sp-from-relax --id "$ID" --cond "$COND"
)

# --- sp ---
cd "$SP_DIR"
mpirun -np "$NTASKS" "$VASP_BIN" > vasp_sp.log 2>&1
bash "$VERIFY_JOB_SH" -t vasp -d "$SP_DIR" || true

# --- completion marker (with a >0 artifacts guard. Conditional on the OUTCAR existing + the energy line being parsed. B3/A21 equivalent) ---
python3 "$SCRIPTS_DIR/dft_utils.py" write-task-done-marker --relax-dir "$RELAX_DIR" --sp-dir "$SP_DIR"
""")
    task_script.chmod(0o755)

    remote_jobs_dir = _remotify(jobs_dir)
    remote_project_root_str = _remotify(PROJECT_ROOT)
    remote_out_dir = _remotify(out_dir)

    sbatch_path = jobs_dir / "relax_sp_array.sbatch"
    sbatch_path.write_text(f"""#!/bin/bash
#SBATCH --job-name=stage11_dft_{gen_id}
#SBATCH --partition={slurm_cfg['partition']}
#SBATCH --nodes={slurm_cfg['nodes']}
#SBATCH --ntasks={slurm_cfg['ntasks']}
#SBATCH --array=0-{len(selected) - 1}%{slurm_cfg['array_throttle']}
#SBATCH --output={remote_jobs_dir}/logs/%x_%A_%a.out
#SBATCH --error={remote_jobs_dir}/logs/%x_%A_%a.err
# NOTE: --time is intentionally omitted (LESSONS D3: xx is a non-GPU/nfsxx
# partition; --time is not attached there).
# NOTE: this file runs on SLURM compute nodes, so all paths are
# derived from dft.slurm.remote_project_root (different from the mount path local to the login host).

set -euo pipefail
cd "{remote_project_root_str}"
bash "{remote_jobs_dir}/task_relax_sp.sh" "$SLURM_ARRAY_TASK_ID"
""")
    sbatch_path.chmod(0o755)

    readme_path = jobs_dir / "README.md"
    readme_path.write_text(f"""# Stage 11 DFT job operation (gen_id={gen_id})

Generated by: `11_dft/scripts/make_inputs.py` (`--substage prep`). Submission and monitoring are
outside the scope of this stage (the job runner does it separately).


**Path note**: the procedure of this file is unified via `ssh nfsxx-in` (based on `dft.slurm.remote_project_root`=
`{remote_root}`). It is a different path from the mount path local to the login host,
and the local path of the login host is not visible from the SLURM compute nodes
(the cause of a past RaisedSignal:53 failure). `runner.py`/`gates.py` are light processes run
on the login host by design, so only the commands run at the repository root use relative paths.

## Pilot submission (array_index={pilot_idx}, id={pilot['id']}, cond={pilot['cond']})

```bash
ssh nfsxx-in "cd {remote_project_root_str}/11_dft/jobs && sbatch --array={pilot_idx} relax_sp_array.sbatch"
```

After completion, acceptance check:

```bash
ssh nfsxx-in "bash {remote_verify_job_sh} -t vasp -d {remote_out_dir}/relax/{pilot['cond']}/{pilot['id']}"
ssh nfsxx-in "bash {remote_verify_job_sh} -t vasp -d {remote_out_dir}/sp/{pilot['cond']}/{pilot['id']}"
python3 runner.py --stage 11_dft --stage-args "--substage collect"   # run on the login host
python3 gates.py --stage 11_dft   # judges PASS(<=0.050) / FLAG(0.050-0.100) / FAIL(>0.100)
```

If it is FAIL, stop without the full submission and ask for the user's decision.
If FLAG, report to the user and then decide on the submission. If PASS, proceed to the full submission below.

## Full submission (all {len(selected)} items, array_index=0-{len(selected) - 1})

```bash
ssh nfsxx-in "cd {remote_project_root_str}/11_dft/jobs && sbatch relax_sp_array.sbatch"
```

The concurrency is `dft.slurm.array_throttle`={slurm_cfg['array_throttle']} (partition `{slurm_cfg['partition']}`;
chosen to match the number of physical nodes).

## When convergence fails

When NSW is exhausted, the task script automatically continues only once, from CONTCAR to POSCAR.
If it still has not converged the second time, collect.py excludes it as `status=nonconverged`
(additional retries or threshold changes by the implementer are prohibited).

## Notes on monitoring

- Do not use `ssh <node> "pgrep -f ..."` for process liveness monitoring. Judge with squeue/sacct and
  the end-of-log markers (`{{cond}}/{{id}}/CONTINUATION_USED`, `sp/{{cond}}/{{id}}/DFT_TASK_DONE`).
- Cancel an array only per task (`<jobid>_<task>`). Do not cancel by the parent ID,
  which would also take down the other RUNNING tasks.

## Assignment of each id (array_index -> id,cond,facet)

`{remote_out_dir}/stage11_id_list.csv` (on the nfsxx-in side) / on the login host, see
`11_dft/output/{gen_id}/stage11_id_list.csv` relative to the repository root
(the content is identical because NFS is shared).
""")

    for f in (task_script, sbatch_path, readme_path):
        text = f.read_text(encoding="utf-8")
        if "${NFS_MOUNT_LOCAL}/" in text:
            sys.exit(
                f"ERROR: {f} still contains a local '${NFS_MOUNT_LOCAL}/' path after remote-path "
                "rewriting (self-check failed; no silent fallback). Fix _write_job_scripts()."
            )

    print(f"[prep] wrote job scripts -> {jobs_dir} (task_relax_sp.sh, relax_sp_array.sbatch, README.md)")


def run_prep(config: dict[str, Any], track: str) -> None:
    """`track` is 'D' (default) / 'healed' / 'all'.

    'D'/'healed' use all of the subset fixed by the post-relaxation novelty (`dft_utils.split_candidates_by_postrelax_novelty`)
    **without thinning**
    (`stratified_rank_spacing_select()` is not applied to Track D. All 18
    structures, untouchable). Only for 'all' is the conventional path kept that applies `stratified_rank_spacing_select()`
    to the 37 candidates.
    """
    if track not in ("D", "healed", "all"):
        sys.exit(f"ERROR: run_prep: unknown track {track!r} (expected 'D'/'healed'/'all')")

    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    rows, manifest10d = _load_10d_outputs(gen_id)
    n_from_10d = manifest10d["n_candidates"]

    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fixing the ids of Track D/healed by the novelty after relaxation
    # + output of the reference track_assignment.csv (always written regardless of the value of --track).
    postrelax_idx = dft_utils.load_postrelax_novelty(gen_id, config)
    track_d, healed = dft_utils.split_candidates_by_postrelax_novelty(rows, postrelax_idx)
    track_assignment_path = _write_track_assignment_csv(out_dir, track_d, healed)
    print(
        f"[prep] wrote {track_assignment_path} "
        f"(track_d={len(track_d)}, healed={len(healed)})"
    )

    dft_cfg = _require_dft_cfg(config)
    n_max = dft_cfg.get("n_max_candidates")
    if n_max is None:
        sys.exit("ERROR: config.dft.n_max_candidates is unset")

    if track == "D":
        selected, dropped = list(track_d), []
        rule = "track_d_full_no_trim_v1"
    elif track == "healed":
        selected, dropped = list(healed), []
        rule = "track_healed_full_no_trim_v1"
    else:  # "all"
        selected, dropped = dft_utils.stratified_rank_spacing_select(rows, n_max)
        rule = "stratified_rank_spacing_v1"
    pilot = dft_utils.select_pilot(selected)

    manifest = {
        "gen_id": gen_id,
        "track": track,
        "n_from_10d": n_from_10d,
        "n_track_d": len(track_d),
        "n_healed": len(healed),
        "n_selected": len(selected),
        "n_max": n_max,
        "rule": rule,
        "pilot_id": pilot["id"],
        "pilot_cond": pilot["cond"],  # added by the implementer's decision (the id is not unique across conds)
        "selected_ids": [r["id"] for r in selected],
        "dropped_ids": [r["id"] for r in dropped],
        "selected": [
            {"id": r["id"], "cond": r["cond"], "facet": r["facet"], "epa_raw": float(r["epa_raw"])}
            for r in selected
        ],
        "dropped": [
            {"id": r["id"], "cond": r["cond"], "facet": r["facet"], "epa_raw": float(r["epa_raw"])}
            for r in dropped
        ],
    }
    manifest_path = out_dir / "stage11_selection_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[prep] wrote {manifest_path} (n_from_10d={n_from_10d}, n_selected={len(selected)}, n_max={n_max})")

    for row in selected:
        build_inputs_for_candidate(row, config, out_dir)
    print(f"[prep] wrote inputs/ for {len(selected)} candidate(s) -> {out_dir / 'inputs'}")

    _write_job_scripts(config, gen_id, selected, pilot, out_dir)


# --- track V: stratified sampling + SP-only submission ---------
#
# A completely independent path (the population, output files and job scripts are all separate from tracks
# D/healed/all). run_prep() itself is not touched at all (to avoid affecting the
# running Track D jobs).

_TRACK_V_ASSIGNMENT_COLUMNS = [
    "cell_facet", "cell_band", "cell_novelty", "cell_n_total", "rank_index",
    "id", "cond", "facet", "epa_target", "EPA_post", "novel", "unique", "selected",
]


def _write_track_v_assignment_csv(
    out_dir: Path,
    cells: dict[tuple[str, str, str], list[dict[str, Any]]],
    n_per_cell: int,
) -> tuple[Path, list[dict[str, Any]]]:
    """Write `track_v_assignment.csv`. Rows for all 18 cells are output
    (`n_per_cell` rows for a non-empty cell, and one row for an empty cell with `cell_n_total=0`/`id=""`,
    `selected=False`).

    Returns:
        (path, selected_rows): `selected_rows` is
        `[{"cell": "<facet>_<band>_<novelty>", "id", "cond", "facet"}, ...]`
        (for generating `stage11_track_v_id_list.csv`. Scan order = array_index order).
    """
    path = out_dir / "track_v_assignment.csv"
    selected_rows: list[dict[str, Any]] = []
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_TRACK_V_ASSIGNMENT_COLUMNS)
        w.writeheader()
        for facet in dft_utils.TRACK_V_FACETS:
            for band in dft_utils.TRACK_V_BANDS:
                for novelty in dft_utils.TRACK_V_NOVELTIES:
                    rows = cells[(facet, band, novelty)]
                    cell_n_total = len(rows)
                    if cell_n_total == 0:
                        w.writerow({
                            "cell_facet": facet, "cell_band": band, "cell_novelty": novelty,
                            "cell_n_total": 0, "rank_index": "", "id": "", "cond": "",
                            "facet": "", "epa_target": "", "EPA_post": "", "novel": "",
                            "unique": "", "selected": False,
                        })
                        continue
                    picks = dft_utils.rank_spacing_pick(rows, n_per_cell)
                    for rank_index, r in enumerate(picks):
                        w.writerow({
                            "cell_facet": facet, "cell_band": band, "cell_novelty": novelty,
                            "cell_n_total": cell_n_total, "rank_index": rank_index,
                            "id": r["id"], "cond": r["cond"], "facet": r["facet"],
                            "epa_target": r["epa_target"], "EPA_post": r["EPA_post"],
                            "novel": r["novel"], "unique": r["unique"], "selected": True,
                        })
                        selected_rows.append({
                            "cell": f"{facet}_{band}_{novelty}",
                            "id": r["id"], "cond": r["cond"], "facet": r["facet"],
                        })
    return path, selected_rows


def _write_track_v_id_list_csv(out_dir: Path, selected_rows: list[dict[str, Any]]) -> Path:
    """Write `stage11_track_v_id_list.csv`
    (`array_index,id,cond,facet,cell`). array_index is the scan order of `selected_rows`
    (= the cell scan order of `_write_track_v_assignment_csv()`). It is written as an ordinary one-header CSV
    so that it can be read with the same `LINE_NO=TASK_IDX+2` indexing format as the Track D one
    (no original format is invented).
    """
    path = out_dir / "stage11_track_v_id_list.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["array_index", "id", "cond", "facet", "cell"])
        for i, r in enumerate(selected_rows):
            w.writerow([i, r["id"], r["cond"], r["facet"], r["cell"]])
    return path


def _remotify_path(local_path: Path, remote_root: str) -> str:
    """Rewrite the local absolute paths under PROJECT_ROOT into the remote
    real paths based on `remote_root` (an independent copy of the logic of the same name inside `_write_job_scripts()`.
    It does not touch the generation path of Track D at all. It prevents the same problem as the cause of a past RaisedSignal:53 failure
    [the SLURM compute nodes cannot see the login-host local path]).
    """
    s = str(local_path)
    prefix = str(PROJECT_ROOT)
    if not s.startswith(prefix):
        sys.exit(
            f"ERROR: _remotify_path: path {s!r} does not start with local "
            f"PROJECT_ROOT {prefix!r}; cannot rewrite to remote_project_root "
            "(no silent fallback)."
        )
    return remote_root + s[len(prefix):]


def _write_track_v_job_scripts(
    config: dict[str, Any], gen_id: str, selected_rows: list[dict[str, Any]], out_dir: Path,
) -> None:
    """Write `task_sp_only.sh` + `sp_only_array.sbatch`.
    They are separate files from `task_relax_sp.sh`/`relax_sp_array.sbatch` (Track D/healed/all), and those are
    not touched at all."""
    jobs_dir = PROJECT_ROOT / "11_dft" / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "logs").mkdir(parents=True, exist_ok=True)

    dft_cfg = _require_dft_cfg(config)
    slurm_cfg = dft_cfg.get("slurm")
    if slurm_cfg is None:
        sys.exit("ERROR: config.dft.slurm is unset")
    required_slurm_keys = [
        "partition", "nodes", "ntasks", "array_throttle",
        "remote_project_root", "remote_verify_job",
    ]
    missing = [k for k in required_slurm_keys if k not in slurm_cfg]
    if missing:
        sys.exit(f"ERROR: config.dft.slurm missing key(s): {missing}")

    vasp_bin = config.get("external", {}).get("vasp", {}).get("bin")
    if not vasp_bin:
        sys.exit("ERROR: config.external.vasp.bin is unset")

    remote_root = slurm_cfg["remote_project_root"]
    remote_verify_job_sh = slurm_cfg["remote_verify_job"]

    n_selected = len(selected_rows)
    remote_root_str = _remotify_path(PROJECT_ROOT, remote_root)
    remote_jobs_dir = _remotify_path(jobs_dir, remote_root)

    task_script = jobs_dir / "task_sp_only.sh"
    task_script.write_text(f"""#!/bin/bash
# Stage 11 array task (track V): VASP single point (SP) submitted independently. No relax
# (NSW=0 with the geometry as it is after the MACE relaxation). The Track D
# task_relax_sp.sh is a different thing and is not touched.
# This script runs on a SLURM compute node, so
# all paths are rendered as the remote real paths derived from remote_project_root/remote_verify_job (config.dft.slurm)
# (the PROJECT_ROOT local to the login host is not used).
#
# Usage: sbatch sp_only_array.sbatch starts with --array=0-{n_selected - 1}
# and passes SLURM_ARRAY_TASK_ID as $1 of this script.
set -euo pipefail

module load intel/2023.2.0
module load intelmpi/2021.10.0
export LD_LIBRARY_PATH=/opt/intel/oneapi/mkl/2021.3.0/lib/intel64:${{LD_LIBRARY_PATH:-}}
export SBATCH_CPU_BIND=socket

TASK_IDX="$1"
ROOT="{remote_root_str}"
GEN_ID="{gen_id}"
VASP_BIN="{vasp_bin}"
ID_LIST="$ROOT/11_dft/output/$GEN_ID/stage11_track_v_id_list.csv"
VERIFY_JOB_SH="{remote_verify_job_sh}"
NTASKS="${{SLURM_NTASKS:?}}"

LINE_NO=$((TASK_IDX + 2))  # +1 for header, +1 for 1-index
LINE=$(sed -n "${{LINE_NO}}p" "$ID_LIST")
if [ -z "$LINE" ]; then
    echo "ERROR: no id-list row for array_index=$TASK_IDX in $ID_LIST" >&2
    exit 1
fi
ID=$(echo "$LINE" | cut -d, -f2)
COND=$(echo "$LINE" | cut -d, -f3)

INPUTS_DIR="$ROOT/11_dft/output/$GEN_ID/inputs_trackv/$COND/$ID"
SP_DIR="$ROOT/11_dft/output/$GEN_ID/sp_trackv/$COND/$ID"
mkdir -p "$SP_DIR"

# --- sp (no relax. Single point with the geometry as it is after the MACE relaxation) ---
cp "$INPUTS_DIR"/POSCAR "$INPUTS_DIR"/INCAR "$INPUTS_DIR"/KPOINTS "$INPUTS_DIR"/POTCAR "$SP_DIR"/
cd "$SP_DIR"
mpirun -np "$NTASKS" "$VASP_BIN" > vasp_sp.log 2>&1
bash "$VERIFY_JOB_SH" -t vasp -d "$SP_DIR" || true
""")
    task_script.chmod(0o755)

    sbatch_path = jobs_dir / "sp_only_array.sbatch"
    sbatch_path.write_text(f"""#!/bin/bash
#SBATCH --job-name=stage11_dft_trackv_{gen_id}
#SBATCH --partition={slurm_cfg['partition']}
#SBATCH --nodes={slurm_cfg['nodes']}
#SBATCH --ntasks={slurm_cfg['ntasks']}
#SBATCH --array=0-{n_selected - 1}%{slurm_cfg['array_throttle']}
#SBATCH --output={remote_jobs_dir}/logs/%x_%A_%a.out
#SBATCH --error={remote_jobs_dir}/logs/%x_%A_%a.err
# NOTE: --time is intentionally omitted (the current partition is on the
# non-GPU/nfsxx side, where --time is not given. When overriding the partition on the CLI at submission,
# recheck the GPU/non-GPU decision at that point).
# NOTE: this file runs on SLURM compute nodes, so all paths are
# derived from dft.slurm.remote_project_root (different from the mount path local to the login host).

set -euo pipefail
cd "{remote_root_str}"
bash "{remote_jobs_dir}/task_sp_only.sh" "$SLURM_ARRAY_TASK_ID"
""")
    sbatch_path.chmod(0o755)

    for f in (task_script, sbatch_path):
        text = f.read_text(encoding="utf-8")
        if "${NFS_MOUNT_LOCAL}/" in text:
            sys.exit(
                f"ERROR: {f} still contains a local '${NFS_MOUNT_LOCAL}/' path after remote-path "
                "rewriting (self-check failed; no silent fallback). Fix _write_track_v_job_scripts()."
            )

    print(f"[prep-V] wrote job scripts -> {jobs_dir} (task_sp_only.sh, sp_only_array.sbatch)")


def build_track_v_sp_inputs_from_topn(row: dict[str, Any], config: dict[str, Any], out_dir: Path) -> None:
    """Generate the SP inputs of Track V
    directly from `10_evaluate/output/{gen_id}/topn/{cond}/{id}_topN.cif` (the very structure that `cut_topn.py:127`
    wrote and `sp_epa.py:78` read to compute `EPA_post`).
    **cut_topn is not applied again** (to prevent double cutting).

    The reuse of `build_inputs_for_candidate()` (the full structure after MACE relaxation) was a mistake
    (the full structure of 62-64 atoms vs `N_top` of 16-20 atoms are by definition different quantities,
    so the parity measurement did not hold). This function is a newly written independent function,
    and does not touch `build_inputs_for_candidate()` (for Track D/healed/all) at all.

    - If the CIF is missing, `FileNotFoundError` (substitution by the full structure is prohibited. No silent
      fallback)
    - selective dynamics is not used (the fixed-index set is empty. SP does not move the structure with nsw=0,
      so it is unnecessary)
    - KPOINTS stay at the registered per-facet values (`cut_topn_atoms` only rebuilds the vacuum layer and
      does not change the in-plane lattice a, b)
    """
    gen_id = config["registry"]["gen_id"]
    dft_cfg = _require_dft_cfg(config)

    cand_id, cond, facet = row["id"], row["cond"], row["facet"]
    if facet not in FACETS:
        sys.exit(f"ERROR: unexpected facet {facet!r} for id={cand_id} cond={cond} (expected one of {FACETS})")

    topn_cif = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "topn" / cond / f"{cand_id}_topN.cif"
    if not topn_cif.exists():
        raise FileNotFoundError(
            f"track V topn CIF not found: {topn_cif} (design 21 r1 §3.5: input must be the "
            "cut_topn-ed structure MACE used for EPA_post; full-structure fallback is banned)."
        )

    atoms = read(str(topn_cif))
    n_atoms = len(atoms)
    n_top_expected = row.get("N_top")
    if n_top_expected is not None and n_atoms != int(n_top_expected):
        sys.exit(
            f"ERROR: track V topn CIF atom count mismatch for id={cand_id} cond={cond}: "
            f"{topn_cif} has {n_atoms} atoms, post_relax_epa.csv N_top={n_top_expected} "
            "(no silent fallback; possible data update)."
        )

    dest_dir = out_dir / "inputs_trackv" / cond / cand_id
    dest_dir.mkdir(parents=True, exist_ok=True)

    # selective dynamics is unnecessary (SP, nsw=0). The fixed indices are left empty.
    dft_utils.write_selective_dynamics_poscar(atoms, [], dest_dir / "POSCAR")

    incar_params = dft_utils.build_incar_params(dft_cfg, mode="sp")
    (dest_dir / "INCAR").write_text(dft_utils.render_incar(incar_params))

    kmesh_cfg = dft_cfg.get("kmesh")
    centering = dft_cfg.get("kmesh_centering")
    if kmesh_cfg is None or centering is None:
        sys.exit("ERROR: config.dft missing 'kmesh'/'kmesh_centering'")
    if centering != "gamma":
        sys.exit(f"ERROR: config.dft.kmesh_centering={centering!r} != 'gamma' (design 14 §3-2 point 4d, D6)")
    mesh = kmesh_cfg.get(facet)
    if mesh is None:
        sys.exit(f"ERROR: config.dft.kmesh has no entry for facet {facet!r}")
    (dest_dir / "KPOINTS").write_text(dft_utils.render_kpoints_gamma(mesh))

    potcar_src = dft_utils.resolve_potcar_src(dft_cfg, element="Pt")
    dft_utils.assert_potcar_titel(potcar_src, expected_element="Pt")
    potcar_dst = dest_dir / "POTCAR"
    # Idempotence on a re-run of prep (copy-overwrite of existing files). The same pattern as build_inputs_for_candidate().
    # (see the same pattern).
    if potcar_dst.exists():
        potcar_dst.unlink()
    shutil.copyfile(potcar_src, potcar_dst)
    potcar_dst.chmod(0o644)

    meta = {
        "id": cand_id,
        "cond": cond,
        "facet": facet,
        "src_topn_cif": str(topn_cif),
        "src_topn_cif_sha256": dft_utils.sha256_file(topn_cif),
        "n_atoms": n_atoms,
        "n_top_expected": n_top_expected,
        "epa_raw_stage8": float(row["epa_raw"]),
        "epa_target": float(row["epa_target"]) if row.get("epa_target") not in (None, "") else None,
    }
    (dest_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def run_prep_track_v(config: dict[str, Any]) -> None:
    """Extraction of Track V (stratified sample, single-point parity) and generation of the SP-only job
    scripts. The population, products and job scripts are all on a path separate from Track D/healed/all,
    and `run_prep()` itself is not touched at all.
    """
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    track_v_cfg = config.get("dft", {}).get("track_v")
    if track_v_cfg is None or "n_per_cell" not in track_v_cfg:
        sys.exit("ERROR: config.dft.track_v.n_per_cell is unset (design 21 §3.4)")
    n_per_cell = track_v_cfg["n_per_cell"]

    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    out_dir.mkdir(parents=True, exist_ok=True)

    population, cells = dft_utils.build_track_v_population(gen_id, config)
    print(f"[prep-V] population (on-target support range) = {len(population)}")

    assignment_path, selected_rows = _write_track_v_assignment_csv(out_dir, cells, n_per_cell)
    print(f"[prep-V] wrote {assignment_path} (selected={len(selected_rows)})")

    id_list_path = _write_track_v_id_list_csv(out_dir, selected_rows)
    print(f"[prep-V] wrote {id_list_path} ({len(selected_rows)} rows)")

    # Generate the SP-only inputs directly from the topn CIF (the very cut_topn-processed structure from which MACE computed EPA_post)
    # (neither the relax directory nor the full structure of
    # build_inputs_for_candidate() is used. Double cut_topn is prohibited).
    population_idx = {(r["id"], r["cond"]): r for r in population}
    for r in selected_rows:
        pop_row = population_idx[(r["id"], r["cond"])]
        build_track_v_sp_inputs_from_topn(pop_row, config, out_dir)
    print(
        f"[prep-V] wrote inputs_trackv/ for {len(selected_rows)} candidate(s) "
        f"-> {out_dir / 'inputs_trackv'}"
    )

    _write_track_v_job_scripts(config, gen_id, selected_rows, out_dir)


# --- track G: clean (110) / bulk E-V scan / dense-k single points ---
#
# A completely independent path, with the duplication of Track V as the precedent. `run_prep()`
# (Track D/healed/all), Track V and the sigma-probe are not touched at all.
# The calculation directory is `11_dft/output/<gen>/relax_trackg/<name>/` (nothing is written to the existing
# `relax/` and `sp/`). The full set of inputs (POSCAR/INCAR/KPOINTS/POTCAR/meta.json) is
# written there directly by prep, and VASP runs in the same directory.
# `relax_trackg/` is in .gitignore (large OUTCARs etc. and writes while running should not make git
# dirty; the same handling as `relax/` and `sp/` of Track D). The record for reproducibility is
# `trackg_<part>_manifest.json` (tracked), which keeps the sha256 of the input files.

TRACK_G_PARTS = ("ref", "ksp", "cand")
TRACK_G_RUN_SUBDIR = "relax_trackg"
TRACK_G_CLEAN_NAME = "clean_110"
TRACK_G_KSP_NAME = "clean_110_k79"


def _require_track_g_cfg(config: dict[str, Any]) -> dict[str, Any]:
    cfg = _require_dft_cfg(config).get("track_g")
    required = [
        "clean_110_src", "bulk_a_list", "bulk_kmesh", "bulk_a_slab",
        "bulk_kmesh_dense", "bulk_a_dense", "clean_kmesh_dense",
    ]
    if cfg is None:
        sys.exit("ERROR: config.dft.track_g is unset (design 38 §3-4)")
    missing = [k for k in required if k not in cfg]
    if missing:
        sys.exit(f"ERROR: config.dft.track_g missing key(s): {missing}")
    return cfg


def _fmt_a(a: float) -> str:
    """Notation of the lattice constant for directory names (3.93 -> '3.93', 3.9774 -> '3.9774')."""
    return format(float(a), "g")


def _load_track_g_candidates_needing_dft(gen_id: str) -> list[dict[str, str]]:
    """Pre-check of `part=cand`.
    Raise an exception unless all the self-check W of `delta_gamma_mace_verdict.json` are PASS or FLAG
    (stop if the verdict is missing or contains FAIL), and return only the rows of `dft_candidates_G.csv` with `dft_existing=False`
    (candidates that already have DFT are not recomputed)."""
    d = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "delta_gamma"
    verdict_path = d / "delta_gamma_mace_verdict.json"
    if not verdict_path.exists():
        sys.exit(f"ERROR: {verdict_path} not found. Run Stage 10 substage 10g first (LESSONS C25).")
    verdict = json.loads(verdict_path.read_text())
    checks = verdict.get("checks")
    if not checks:
        sys.exit(f"ERROR: {verdict_path} has no 'checks' (LESSONS C25).")
    bad = {k: v.get("verdict") for k, v in checks.items() if v.get("verdict") not in ("PASS", "FLAG")}
    if bad:
        sys.exit(f"ERROR: 10g self-check(s) not PASS/FLAG: {bad} (LESSONS C25; design 38 §3-4 step 2).")
    cand_path = d / "dft_candidates_G.csv"
    if not cand_path.exists():
        sys.exit(f"ERROR: {cand_path} not found.")
    with open(cand_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if not dft_utils.to_bool(r["dft_existing"])]


def build_track_g_calc_specs(config: dict[str, Any], part: str) -> list[dict[str, Any]]:
    """Return the list of calculations for each `part` (execution order = array index order).

    kind: 'relax' (relaxation with NSW=200) / 'sp' (NSW=0, IBRION=-1) /
          'sp_from_contcar' (at run time, make the CONTCAR of another calculation the POSCAR and do an SP).
    """
    tg = _require_track_g_cfg(config)
    dft_cfg = _require_dft_cfg(config)
    mesh110 = dft_cfg.get("kmesh", {}).get("110")
    if mesh110 is None:
        sys.exit("ERROR: config.dft.kmesh has no entry for facet '110'")

    if part == "ref":
        specs: list[dict[str, Any]] = [{
            "name": TRACK_G_CLEAN_NAME, "kind": "relax", "mode": "relax",
            "kmesh": list(mesh110), "source": "clean_slab", "a": None,
            "src_name": "",
        }]
        for a in tg["bulk_a_list"] + [tg["bulk_a_slab"]]:
            specs.append({
                "name": f"bulk_a{_fmt_a(a)}", "kind": "sp", "mode": "sp",
                "kmesh": list(tg["bulk_kmesh"]), "source": "bulk_fcc4", "a": float(a),
                "src_name": "",
            })
        specs.append({
            "name": f"bulk_k20_a{_fmt_a(tg['bulk_a_dense'])}", "kind": "sp", "mode": "sp",
            "kmesh": list(tg["bulk_kmesh_dense"]), "source": "bulk_fcc4",
            "a": float(tg["bulk_a_dense"]), "src_name": "",
        })
        return specs
    if part == "ksp":
        return [{
            "name": TRACK_G_KSP_NAME, "kind": "sp_from_contcar", "mode": "sp",
            "kmesh": list(tg["clean_kmesh_dense"]), "source": "contcar_at_runtime",
            "a": None, "src_name": TRACK_G_CLEAN_NAME,
        }]
    if part == "cand":
        gen_id = config["registry"]["gen_id"]
        rows = _load_track_g_candidates_needing_dft(gen_id)
        return [{
            "name": f"cand_{r['cond']}_{r['id']}", "kind": "relax", "mode": "relax",
            "kmesh": list(mesh110), "source": "candidate_cif", "a": None, "src_name": "",
            "id": r["id"], "cond": r["cond"],
            "src_cif": str(PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "relax" / "converged"
                           / r["cond"] / f"{r['id']}_relaxed.cif"),
        } for r in rows]
    raise ValueError(f"build_track_g_calc_specs: unsupported part {part!r}")


def _write_potcar(dft_cfg: dict[str, Any], dest_dir: Path) -> Path:
    potcar_src = dft_utils.resolve_potcar_src(dft_cfg, element="Pt")
    dft_utils.assert_potcar_titel(potcar_src, expected_element="Pt")
    potcar_dst = dest_dir / "POTCAR"
    # The distributed POTCAR is read-only. Copy only the contents after unlinking so that it can be overwritten when prep is re-run
    # (the same idempotence as build_inputs_for_candidate).
    if potcar_dst.exists():
        potcar_dst.unlink()
    shutil.copyfile(potcar_src, potcar_dst)
    potcar_dst.chmod(0o644)
    return potcar_dst


def _write_plain_poscar(atoms: Any, dest_path: Path) -> None:
    """POSCAR without selective dynamics (for the bulk; no FixAtoms)."""
    from ase.io import write

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    write(str(dest_path), atoms, format="vasp", direct=True, sort=False)


def _bulk_fcc4_atoms(a: float) -> Any:
    from ase.build import bulk

    return bulk("Pt", "fcc", a=float(a), cubic=True)


def build_track_g_inputs(
    config: dict[str, Any], part: str, run_root: Path, write_potcar: bool = True,
) -> list[dict[str, Any]]:
    """Write the full set of inputs of all calculations of `part` to `run_root/<name>/`, and return the list of records of each calculation
    (dicts for the manifest).

    - clean_110: from the CIF of `track_g.clean_110_src`. The lowest `evaluate.relax_generated.nfix` atoms in z
      are F F F (the same `fixed_atom_indices` + `write_selective_dynamics_poscar` as Track D),
      INCAR is the relax mode of Track D, KPOINTS is dft.kmesh.110.
    - bulk: fcc Pt 4-atom cubic cell, no selective dynamics, INCAR is the SP mode.
    - clean_110_k79 (ksp): POSCAR is not written (clean_110/CONTCAR is copied at run time).
    Nothing is written into a directory that already has an OUTCAR (the inputs of running or completed calculations are not broken).
    """
    if part not in ("ref", "ksp", "cand"):
        raise ValueError(f"build_track_g_inputs: unsupported part {part!r}")
    dft_cfg = _require_dft_cfg(config)
    tg = _require_track_g_cfg(config)
    centering = dft_cfg.get("kmesh_centering")
    if centering != "gamma":
        sys.exit(f"ERROR: config.dft.kmesh_centering={centering!r} != 'gamma' (design 14 §3-2 point 4d, D6)")
    nfix = config.get("evaluate", {}).get("relax_generated", {}).get("nfix")
    if nfix is None:
        sys.exit("ERROR: config missing 'evaluate.relax_generated.nfix'")

    records: list[dict[str, Any]] = []
    for spec in build_track_g_calc_specs(config, part):
        dest = run_root / spec["name"]
        if (dest / "OUTCAR").exists():
            sys.exit(
                f"ERROR: {dest / 'OUTCAR'} already exists; refusing to overwrite inputs of a "
                "running/finished Track G calculation (design 38 §7)."
            )
        dest.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "name": spec["name"], "kind": spec["kind"], "mode": spec["mode"],
            "kmesh": spec["kmesh"], "source": spec["source"],
        }

        if spec["source"] == "clean_slab":
            src = PROJECT_ROOT / tg["clean_110_src"]
            if not src.exists():
                sys.exit(f"ERROR: {src} not found (design 38 §3-4 [ref] clean_110).")
            atoms = read(str(src))
            fix_idx = dft_utils.fixed_atom_indices(atoms, nfix)
            z = atoms.get_positions()[:, 2]
            fixed_set = {int(k) for k in fix_idx}
            z_fixed_max = max(z[i] for i in range(len(atoms)) if i in fixed_set)
            z_free_min = min(z[i] for i in range(len(atoms)) if i not in fixed_set)
            if not z_free_min - z_fixed_max > 0.1:
                sys.exit(
                    f"ERROR: fixed/free split at nfix={nfix} cuts through a layer "
                    f"(max z fixed={z_fixed_max:.4f}, min z free={z_free_min:.4f})."
                )
            dft_utils.write_selective_dynamics_poscar(atoms, fix_idx, dest / "POSCAR")
            meta.update({
                "src_cif": str(src), "src_cif_sha256": dft_utils.sha256_file(src),
                "n_atoms": len(atoms), "nfix": nfix,
                "fixed_atom_indices": sorted(int(i) for i in fix_idx.tolist()),
            })
        elif spec["source"] == "candidate_cif":
            # Built the same way as Track D (build_inputs_for_candidate: the CIF after MACE relaxation from relax/converged,
            # the lowest nfix atoms in z are F F F). Check the assumption that only Pt and (110) candidates come.
            src = Path(spec["src_cif"])
            if not src.exists():
                sys.exit(f"ERROR: {src} not found (design 14 §3-0-1: must exist; silent fallback banned).")
            atoms = read(str(src))
            if set(atoms.get_chemical_symbols()) != {"Pt"}:
                sys.exit(f"ERROR: {src}: non-Pt atoms in a Track G candidate (POTCAR is Pt only).")
            fix_idx = dft_utils.fixed_atom_indices(atoms, nfix)
            z = atoms.get_positions()[:, 2]
            fixed_set = {int(k) for k in fix_idx}
            gap = float(min(z[i] for i in range(len(atoms)) if i not in fixed_set)
                        - max(z[i] for i in range(len(atoms)) if i in fixed_set))
            dft_utils.write_selective_dynamics_poscar(atoms, fix_idx, dest / "POSCAR")
            meta.update({
                "id": spec["id"], "cond": spec["cond"],
                "src_cif": str(src), "src_cif_sha256": dft_utils.sha256_file(src),
                "n_atoms": len(atoms), "nfix": nfix,
                "fixed_atom_indices": sorted(int(i) for i in fix_idx.tolist()),
                "fixed_free_z_gap_A": gap,
            })
        elif spec["source"] == "bulk_fcc4":
            atoms = _bulk_fcc4_atoms(spec["a"])
            _write_plain_poscar(atoms, dest / "POSCAR")
            meta.update({"n_atoms": len(atoms), "a_ang": spec["a"]})
        elif spec["source"] == "contcar_at_runtime":
            meta.update({"n_atoms": None, "poscar_from": f"{spec['src_name']}/CONTCAR (copied at run time)"})
        else:  # pragma: no cover
            sys.exit(f"ERROR: unknown source {spec['source']!r}")

        (dest / "INCAR").write_text(
            dft_utils.render_incar(dft_utils.build_incar_params(dft_cfg, mode=spec["mode"]))
        )
        (dest / "KPOINTS").write_text(dft_utils.render_kpoints_gamma(spec["kmesh"]))
        if write_potcar:
            _write_potcar(dft_cfg, dest)
        (dest / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

        files = {}
        for fname in ("POSCAR", "INCAR", "KPOINTS", "POTCAR"):
            fp = dest / fname
            if fp.exists():
                files[fname] = dft_utils.sha256_file(fp)
        records.append({**meta, "src_name": spec["src_name"], "input_sha256": files})
    return records


def _write_track_g_job_scripts(
    config: dict[str, Any], gen_id: str, part: str, records: list[dict[str, Any]], out_dir: Path,
) -> None:
    """Write `task_trackg_<part>.sh` + `trackg_<part>_array.sbatch` +
    `stage11_trackg_<part>_id_list.csv`. The header and the VASP launch lines are a copy of `_write_job_scripts`
    (lines 519-625) and `_write_track_v_job_scripts` (module load of intel/intelmpi and
    `mpirun -np "$NTASKS"`; the MPI fix. `srun` alone is not used).
    `--time` is not given (partition on the nfsxx side)."""
    jobs_dir = PROJECT_ROOT / "11_dft" / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "logs").mkdir(parents=True, exist_ok=True)

    dft_cfg = _require_dft_cfg(config)
    slurm_cfg = dft_cfg.get("slurm")
    if slurm_cfg is None:
        sys.exit("ERROR: config.dft.slurm is unset")
    required_slurm_keys = [
        "partition", "nodes", "ntasks", "array_throttle",
        "remote_project_root", "remote_verify_job",
    ]
    missing = [k for k in required_slurm_keys if k not in slurm_cfg]
    if missing:
        sys.exit(f"ERROR: config.dft.slurm missing key(s): {missing}")
    vasp_bin = config.get("external", {}).get("vasp", {}).get("bin")
    if not vasp_bin:
        sys.exit("ERROR: config.external.vasp.bin is unset")

    remote_root = slurm_cfg["remote_project_root"]
    remote_verify_job_sh = slurm_cfg["remote_verify_job"]
    n = len(records)
    remote_root_str = _remotify_path(PROJECT_ROOT, remote_root)
    remote_jobs_dir = _remotify_path(jobs_dir, remote_root)

    id_list_path = out_dir / f"stage11_trackg_{part}_id_list.csv"
    with open(id_list_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["array_index", "name", "kind", "src_name"])
        for i, r in enumerate(records):
            w.writerow([i, r["name"], r["kind"], r["src_name"]])

    if part == "ksp":
        contcar_block = f"""
# --- ksp: make the CONTCAR of the clean_110 relaxation the POSCAR and do a single point (selective dynamics kept as it is) ---
# Exit non-zero if CONTCAR is missing (no silent fallback).
if [ "$KIND" != "sp_from_contcar" ]; then
    echo "ERROR: ksp task expects kind=sp_from_contcar, got '$KIND'" >&2
    exit 1
fi
SRC_CONTCAR="$ROOT/11_dft/output/$GEN_ID/{TRACK_G_RUN_SUBDIR}/$SRC_NAME/CONTCAR"
if [ ! -s "$SRC_CONTCAR" ]; then
    echo "ERROR: $SRC_CONTCAR not found (clean_110 relax has not produced a CONTCAR yet)" >&2
    exit 1
fi
cp "$SRC_CONTCAR" "$RUN_DIR/POSCAR"
"""
    else:
        contcar_block = """
if [ "$KIND" = "sp_from_contcar" ]; then
    echo "ERROR: kind=sp_from_contcar is only valid in the ksp part" >&2
    exit 1
fi
"""

    task_script = jobs_dir / f"task_trackg_{part}.sh"
    task_script.write_text(f"""#!/bin/bash
# Stage 11 array task (track G, part={part}): the full set of inputs is already written by prep to
# {TRACK_G_RUN_SUBDIR}/<name>/, and VASP runs in that directory (no copying).
# task_relax_sp.sh / task_sp_only.sh (Track D/healed/V) are not touched.
# This script runs on a SLURM compute node, so all paths are rendered as the remote real paths
# derived from remote_project_root/remote_verify_job (config.dft.slurm).
#
# Usage: sbatch trackg_{part}_array.sbatch starts with --array=0-{n - 1} and
# passes SLURM_ARRAY_TASK_ID as $1 of this script.
set -euo pipefail

module load intel/2023.2.0
module load intelmpi/2021.10.0
export LD_LIBRARY_PATH=/opt/intel/oneapi/mkl/2021.3.0/lib/intel64:${{LD_LIBRARY_PATH:-}}
export SBATCH_CPU_BIND=socket

TASK_IDX="$1"
ROOT="{remote_root_str}"
GEN_ID="{gen_id}"
VASP_BIN="{vasp_bin}"
ID_LIST="$ROOT/11_dft/output/$GEN_ID/stage11_trackg_{part}_id_list.csv"
VERIFY_JOB_SH="{remote_verify_job_sh}"
NTASKS="${{SLURM_NTASKS:?}}"

LINE_NO=$((TASK_IDX + 2))  # +1 for header, +1 for 1-index
LINE=$(sed -n "${{LINE_NO}}p" "$ID_LIST")
if [ -z "$LINE" ]; then
    echo "ERROR: no id-list row for array_index=$TASK_IDX in $ID_LIST" >&2
    exit 1
fi
NAME=$(echo "$LINE" | cut -d, -f2)
KIND=$(echo "$LINE" | cut -d, -f3)
SRC_NAME=$(echo "$LINE" | cut -d, -f4)

RUN_DIR="$ROOT/11_dft/output/$GEN_ID/{TRACK_G_RUN_SUBDIR}/$NAME"
{contcar_block}
for f in POSCAR INCAR KPOINTS POTCAR; do
    if [ ! -s "$RUN_DIR/$f" ]; then
        echo "ERROR: $RUN_DIR/$f missing (run prep first)" >&2
        exit 1
    fi
done
cd "$RUN_DIR"
mpirun -np "$NTASKS" "$VASP_BIN" > vasp_$KIND.log 2>&1
bash "$VERIFY_JOB_SH" -t vasp -d "$RUN_DIR" || true
""")
    task_script.chmod(0o755)

    sbatch_path = jobs_dir / f"trackg_{part}_array.sbatch"
    sbatch_path.write_text(f"""#!/bin/bash
#SBATCH --job-name=stage11_dft_trackg_{part}_{gen_id}
#SBATCH --partition={slurm_cfg['partition']}
#SBATCH --nodes={slurm_cfg['nodes']}
#SBATCH --ntasks={slurm_cfg['ntasks']}
#SBATCH --array=0-{n - 1}%{slurm_cfg['array_throttle']}
#SBATCH --output={remote_jobs_dir}/logs/%x_%A_%a.out
#SBATCH --error={remote_jobs_dir}/logs/%x_%A_%a.err
# NOTE: --time is intentionally omitted (the current partition is on the
# non-GPU/nfsxx side, where --time is not given. When overriding the partition on the CLI at submission,
# recheck the GPU/non-GPU decision at that point).
# NOTE: this file runs on SLURM compute nodes, so all paths are
# derived from dft.slurm.remote_project_root (different from the mount path local to the login host).

set -euo pipefail
cd "{remote_root_str}"
bash "{remote_jobs_dir}/task_trackg_{part}.sh" "$SLURM_ARRAY_TASK_ID"
""")
    sbatch_path.chmod(0o755)

    for f in (task_script, sbatch_path):
        if "${NFS_MOUNT_LOCAL}/" in f.read_text(encoding="utf-8"):
            sys.exit(
                f"ERROR: {f} still contains a local '${NFS_MOUNT_LOCAL}/' path after remote-path "
                "rewriting (self-check failed; no silent fallback). Fix _write_track_g_job_scripts()."
            )
    print(f"[prep-G] wrote job scripts -> {jobs_dir} ({task_script.name}, {sbatch_path.name}); id list -> {id_list_path}")


def run_prep_track_g(config: dict[str, Any], part: str) -> None:
    """Prep of Track G. `part` is 'ref' / 'ksp' / 'cand'.

    - 'ref' and 'ksp' do not depend on 10g (Delta-gamma_MACE).
    - 'cand' checks the self-check verdict of 10g (all W are PASS or FLAG) and
      makes inputs only for the rows of `dft_candidates_G.csv` with `dft_existing=False`.
    The paths of `run_prep()` (Track D/healed/all) and Track V are not touched.
    """
    if part not in TRACK_G_PARTS:
        sys.exit(f"ERROR: run_prep_track_g: unknown part {part!r} (expected one of {TRACK_G_PARTS})")
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    out_dir.mkdir(parents=True, exist_ok=True)
    run_root = out_dir / TRACK_G_RUN_SUBDIR

    records = build_track_g_inputs(config, part, run_root)
    if part == "cand" and not records:
        print("[prep-G] no candidate needs a new DFT calculation (all dft_existing=True or no candidates); "
              "no inputs / sbatch written (design 38 §3-4).")
        (out_dir / "trackg_cand_manifest.json").write_text(json.dumps(
            {"gen_id": gen_id, "track": "G", "part": part, "n_calcs": 0, "calcs": []}, indent=2))
        return
    manifest_path = out_dir / f"trackg_{part}_manifest.json"
    manifest_path.write_text(json.dumps(
        {"gen_id": gen_id, "track": "G", "part": part, "n_calcs": len(records), "calcs": records},
        indent=2, ensure_ascii=False,
    ))
    print(f"[prep-G] wrote {len(records)} calc input dir(s) -> {run_root} ; manifest -> {manifest_path}")

    _write_track_g_job_scripts(config, gen_id, part, records, out_dir)


# --- sigma-probe: smearing sensitivity input prep ----
#
# A completely independent path. The population is `sp/*/*/OUTCAR` of the existing Track D (the selection logic of any of
# Track D/healed/all/V of the main body is not touched). The scope
# is up to "input preparation" (no sbatch submission).


def find_max_entropy_sp_candidate(gen_id: str) -> dict[str, Any]:
    """Rescan `sp/*/*/OUTCAR` of the existing Track D every time and
    return the candidate with the largest absolute value of -TS/atom (definition: `(TOTEN - energy_without_entropy) /
    N_top`). Do not take the parent's measurement (assumed gen_28) at face value, and
    re-identify it by this scan.

    Returns:
        {"worst": <record>, "all": [<record>, ...]}
        record = {"id", "cond", "n_top", "toten_eV",
                   "energy_without_entropy_eV", "energy_sigma0_eV",
                   "entropy_term_eV_per_atom"}
    """
    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    sp_root = out_dir / "sp"
    outcars = sorted(sp_root.glob("*/*/OUTCAR"))
    if not outcars:
        sys.exit(f"ERROR: no OUTCAR found under {sp_root} (find_max_entropy_sp_candidate).")

    records: list[dict[str, Any]] = []
    for outcar in outcars:
        cand_id = outcar.parent.name
        cond = outcar.parent.parent.name
        meta_path = outcar.parent / "meta.json"
        if not meta_path.exists():
            sys.exit(f"ERROR: {meta_path} not found (find_max_entropy_sp_candidate).")
        with open(meta_path, encoding="utf-8") as f:
            n_top = json.load(f)["n_top"]
        ewo, e0 = dft_utils.parse_last_energy_summary(outcar)
        toten = dft_utils.parse_last_toten(outcar)
        if toten is None:
            sys.exit(f"ERROR: TOTEN unparsable in {outcar} (find_max_entropy_sp_candidate).")
        entropy_term_eV_per_atom = (toten - ewo) / n_top
        records.append({
            "id": cand_id, "cond": cond, "n_top": n_top,
            "toten_eV": toten, "energy_without_entropy_eV": ewo, "energy_sigma0_eV": e0,
            "entropy_term_eV_per_atom": entropy_term_eV_per_atom,
        })
    worst = max(records, key=lambda r: abs(r["entropy_term_eV_per_atom"]))
    return {"worst": worst, "all": records}


def build_sigma_probe_inputs(
    cand_id: str, cond: str, config: dict[str, Any], out_dir: Path,
) -> dict[str, Path]:
    """Input preparation of the smearing probe. **Copy** the existing SP inputs
    (`sp/{cond}/{id}/{POSCAR,POTCAR,KPOINTS}`)
    (the geometry is never regenerated; sha256 agreement is verified), rewrite only the INCAR per arm
    (`dft_utils.SIGMA_PROBE_ARMS` = sigma005/tetra), and write to
    `sp_sigma_probe/{arm}/{cond}/{id}/`. Nothing is written to `sp/{cond}/{id}/`
    (read only).

    Returns:
        {arm: dest_dir, ...}
    """
    dft_cfg = _require_dft_cfg(config)
    src_dir = out_dir / "sp" / cond / cand_id
    for fname in ("POSCAR", "POTCAR", "KPOINTS"):
        src = src_dir / fname
        if not src.exists():
            sys.exit(f"ERROR: {src} not found (build_sigma_probe_inputs: existing SP input missing).")

    written: dict[str, Path] = {}
    for arm in dft_utils.SIGMA_PROBE_ARMS:
        dest_dir = out_dir / "sp_sigma_probe" / arm / cond / cand_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("POSCAR", "POTCAR", "KPOINTS"):
            shutil.copyfile(src_dir / fname, dest_dir / fname)

        incar_params = dft_utils.build_sigma_probe_incar_params(dft_cfg, arm)
        (dest_dir / "INCAR").write_text(dft_utils.render_incar(incar_params))

        meta = {
            "id": cand_id, "cond": cond, "arm": arm,
            "src_sp_dir": str(src_dir),
            "src_poscar_sha256": dft_utils.sha256_file(src_dir / "POSCAR"),
            "note": (
                "POSCAR/POTCAR/KPOINTS copied verbatim from the existing sp/ "
                "input; only INCAR (ISMEAR/SIGMA) differs by arm (design 25 §3-3)."
            ),
        }
        (dest_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        written[arm] = dest_dir
    return written


def _write_sigma_probe_job_scripts(
    config: dict[str, Any], gen_id: str, cand_id: str, cond: str, out_dir: Path,
) -> None:
    """Two SP-only scripts modeled on `task_sp_only.sh`
    (`task_sp_sigma_probe.sh` + `sp_sigma_probe_array.sbatch`). The existing
    `task_relax_sp.sh`/`relax_sp_array.sbatch`, `task_sp_trackd.sh`/
    `sp_recovery_array.sbatch` and `task_sp_only.sh`/`sp_only_array.sbatch`
    are not touched (separate files). **Not submitted** (outside the scope).
    are not touched (separate files). **Not submitted** (outside the scope).
    """
    jobs_dir = PROJECT_ROOT / "11_dft" / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "logs").mkdir(parents=True, exist_ok=True)

    dft_cfg = _require_dft_cfg(config)
    slurm_cfg = dft_cfg.get("slurm")
    if slurm_cfg is None:
        sys.exit("ERROR: config.dft.slurm is unset")
    required_slurm_keys = [
        "partition", "nodes", "ntasks", "array_throttle",
        "remote_project_root", "remote_verify_job",
    ]
    missing = [k for k in required_slurm_keys if k not in slurm_cfg]
    if missing:
        sys.exit(f"ERROR: config.dft.slurm missing key(s): {missing}")

    vasp_bin = config.get("external", {}).get("vasp", {}).get("bin")
    if not vasp_bin:
        sys.exit("ERROR: config.external.vasp.bin is unset")

    remote_root = slurm_cfg["remote_project_root"]
    remote_verify_job_sh = slurm_cfg["remote_verify_job"]
    remote_root_str = _remotify_path(PROJECT_ROOT, remote_root)
    remote_jobs_dir = _remotify_path(jobs_dir, remote_root)

    # id-list: array_index 0="sigma005", 1="tetra" (in the order of dft_utils.SIGMA_PROBE_ARMS.
    # Only 2 rows).
    id_list_path = out_dir / "sigma_probe_id_list.csv"
    with open(id_list_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["array_index", "arm", "id", "cond"])
        for i, arm in enumerate(dft_utils.SIGMA_PROBE_ARMS):
            w.writerow([i, arm, cand_id, cond])

    task_script = jobs_dir / "task_sp_sigma_probe.sh"
    task_script.write_text(f"""#!/bin/bash
# Stage 11 smearing sensitivity probe. An SP-only script modeled on task_sp_only.sh.
# Nothing is written to `sp/{{cond}}/{{id}}/` (the inputs are
# already generated on the login-host side under sp_sigma_probe/). No relax.
# The existing scripts for SP jobs (task_relax_sp.sh etc.) are not touched.
# This script runs on a SLURM compute node, so
# all paths are rendered as the remote real paths derived from remote_project_root/remote_verify_job (config.dft.slurm)
# (the PROJECT_ROOT local to the login host is not used).
#
# Usage: sbatch sp_sigma_probe_array.sbatch starts with --array=0-1 and
# passes SLURM_ARRAY_TASK_ID as $1 of this script.
set -euo pipefail

module load intel/2023.2.0
module load intelmpi/2021.10.0
export LD_LIBRARY_PATH=/opt/intel/oneapi/mkl/2021.3.0/lib/intel64:${{LD_LIBRARY_PATH:-}}
export SBATCH_CPU_BIND=socket

TASK_IDX="$1"
ROOT="{remote_root_str}"
GEN_ID="{gen_id}"
VASP_BIN="{vasp_bin}"
ID_LIST="$ROOT/11_dft/output/$GEN_ID/sigma_probe_id_list.csv"
VERIFY_JOB_SH="{remote_verify_job_sh}"
NTASKS="${{SLURM_NTASKS:?}}"

LINE_NO=$((TASK_IDX + 2))  # +1 for header, +1 for 1-index
LINE=$(sed -n "${{LINE_NO}}p" "$ID_LIST")
if [ -z "$LINE" ]; then
    echo "ERROR: no id-list row for array_index=$TASK_IDX in $ID_LIST" >&2
    exit 1
fi
ARM=$(echo "$LINE" | cut -d, -f2)
ID=$(echo "$LINE" | cut -d, -f3)
COND=$(echo "$LINE" | cut -d, -f4)

SP_DIR="$ROOT/11_dft/output/$GEN_ID/sp_sigma_probe/$ARM/$COND/$ID"
for f in POSCAR INCAR KPOINTS POTCAR; do
    if [ ! -s "$SP_DIR/$f" ]; then
        echo "ERROR: $SP_DIR/$f missing or empty (run --substage sigma-probe-prep first)" >&2
        exit 1
    fi
done

cd "$SP_DIR"
mpirun -np "$NTASKS" "$VASP_BIN" > vasp_sp.log 2>&1
bash "$VERIFY_JOB_SH" -t vasp -d "$SP_DIR" || true
""")
    task_script.chmod(0o755)

    sbatch_path = jobs_dir / "sp_sigma_probe_array.sbatch"
    sbatch_path.write_text(f"""#!/bin/bash
#SBATCH --job-name=stage11_dft_sigmaprobe_{gen_id}
#SBATCH --partition={slurm_cfg['partition']}
#SBATCH --nodes={slurm_cfg['nodes']}
#SBATCH --ntasks={slurm_cfg['ntasks']}
#SBATCH --array=0-1
#SBATCH --output={remote_jobs_dir}/logs/%x_%A_%a.out
#SBATCH --error={remote_jobs_dir}/logs/%x_%A_%a.err
# NOTE: --time is intentionally omitted (the current partition is on the
# non-GPU/nfsxx side, where --time is not given).
# NOTE: this file runs on SLURM compute nodes, so all paths are
# derived from dft.slurm.remote_project_root (different from the mount path local to the login host).
# NOTE: this file is not submitted in this session
# (it is for a separate submission).

set -euo pipefail
cd "{remote_root_str}"
bash "{remote_jobs_dir}/task_sp_sigma_probe.sh" "$SLURM_ARRAY_TASK_ID"
""")
    sbatch_path.chmod(0o755)

    for f in (task_script, sbatch_path):
        text = f.read_text(encoding="utf-8")
        if "${NFS_MOUNT_LOCAL}/" in text:
            sys.exit(
                f"ERROR: {f} still contains a local '${NFS_MOUNT_LOCAL}/' path after remote-path "
                "rewriting (self-check failed; no silent fallback). Fix _write_sigma_probe_job_scripts()."
            )

    print(
        f"[prep-sigma-probe] wrote job scripts -> {jobs_dir} "
        "(task_sp_sigma_probe.sh, sp_sigma_probe_array.sbatch) -- NOT submitted (out of scope)"
    )


def run_prep_sigma_probe(config: dict[str, Any]) -> None:
    """Input preparation of the smearing probe (up to "input preparation"). Rescan the existing
    `sp/*/*/OUTCAR`, re-identify the candidate with the largest -TS (A-E11), and
    write that candidate's existing SP inputs to `sp_sigma_probe/` as copies for the 2 arms (sigma005/tetra)
    with the INCAR rewritten. Jobs are not submitted (outside the scope).
    """
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")
    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id

    scan = find_max_entropy_sp_candidate(gen_id)
    worst = scan["worst"]
    meV = worst["entropy_term_eV_per_atom"] * 1000.0
    print(
        f"[prep-sigma-probe] A-E11 rescan (n_scanned={len(scan['all'])}): "
        f"worst -TS candidate = id={worst['id']} cond={worst['cond']} "
        f"n_top={worst['n_top']} entropy_term={meV:.3f} meV/atom"
    )

    written = build_sigma_probe_inputs(worst["id"], worst["cond"], config, out_dir)
    for arm in dft_utils.SIGMA_PROBE_ARMS:
        print(f"[prep-sigma-probe] wrote {written[arm]} (arm={arm})")

    _write_sigma_probe_job_scripts(config, gen_id, worst["id"], worst["cond"], out_dir)

    summary_path = out_dir / "sigma_probe_prep_summary.json"
    summary_path.write_text(json.dumps({
        "gen_id": gen_id,
        "target": {
            "id": worst["id"], "cond": worst["cond"], "n_top": worst["n_top"],
            "entropy_term_eV_per_atom": worst["entropy_term_eV_per_atom"],
        },
        "n_scanned": len(scan["all"]),
        "all_scanned": scan["all"],
        "arms": list(dft_utils.SIGMA_PROBE_ARMS),
    }, indent=2, ensure_ascii=False))
    print(f"[prep-sigma-probe] wrote {summary_path}")
