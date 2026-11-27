#!/usr/bin/env python3
"""Stage 6: MatterGen fine-tune submission (EPA + surface site-property adapter).

Thin wrapper: does NOT run the training process itself. It generates the
mattergen-finetune launch script (hydra CLI overrides only) and, unless
--dry-run is given, launches it. `finetune.execution` selects how:
- "slurm": generates submit_finetune.sh and submits via
  `ssh nfsix0-in sbatch <path>`, reporting the JOBID.
- "direct": generates run_finetune_direct.sh (same mattergen-finetune
  invocation, no #SBATCH header) and launches it on `finetune.direct_host`
  (a SLURM-external workstation) via `ssh <host> setsid nohup ...`,
  reporting the PID. Added 2026-08-08 because the gpuix partition was
  fully occupied (13 jobs queued) while GPU13-in sat idle.
Training completion is not awaited in either mode.

Design reference: docs/design/08_stage6_finetune.md §3-2/§3-3/§3-3a
(direct-execution mode: 2026-08-08 follow-up task, see run instructions
in the delegation prompt rather than a separate design doc file).

Important constraints (design §7):
- ${PROJECT_ROOT}/mattergen is a shared repo (Sigma5 GB project). This
  script never writes to it; all config changes are hydra CLI overrides.
- No silent fallback: every pipeline.yaml key used here is accessed via
  bracket indexing (raises KeyError if the key is absent) with an explicit
  None-check + sys.exit for registry.* (which may be present but null).

Usage:
    python run.py --config config/pipeline.yaml [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml
from ase.io import read as ase_read

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# design §5 D2/D2c: submit_finetune.sh / run_finetune_direct.sh are strings
# interpreted on a host without ${NFS_MOUNT_LOCAL} (SLURM compute node
# nfsix0-in / gpuix, or the direct-execution host GPU13-in; 2026-08-08
# measured: only the head node and GPU14-in have ${NFS_MOUNT_LOCAL}). On
# GPU14-in, ${NFS_MOUNT_SERVER} is itself a symlink to ${NFS_MOUNT_LOCAL}, so
# PROJECT_ROOT (via Path.resolve(), which follows symlinks per §2-7
# convention) canonicalizes to ${NFS_MOUNT_LOCAL}/...; using it to build any
# path *string* embedded in the launch script would produce a path that
# fails at investment time (log/output-dir creation on the execution host).
# PROJECT_ROOT itself is kept unchanged and still used for this script's own
# filesystem I/O (mkdir/read/write), which works fine via either spelling
# since both resolve to the same inode. NFS_PROJECT_ROOT is used only to
# build the path strings written into submit_finetune.sh / run_finetune_direct.sh,
# and to `cd` into before launching the direct-mode script over ssh (the
# script itself is read from the same NFS-visible location on both ends).
NFS_PROJECT_ROOT = "${PROJECT_ROOT}/pt-surface-model-for-paper"

# site_property_embeddings@<adapter path>.surface: surface
# Matches an active (non-commented) hydra defaults-list line that wires the
# "surface" site property into the adapter. See design §2-5 (known incident:
# job 698203, surface conditioning silently dropped when this line was
# commented out).
SURFACE_LINE_RE = re.compile(r"site_property_embeddings@\S*\.surface:\s*surface\s*$")

# The mattergen-finetune invocation (and its surrounding env setup) MUST be
# byte-identical whether launched via sbatch or directly on a SLURM-external
# host (task acceptance E3). To guarantee this without duplicating text, the
# sbatch-only #SBATCH header and the shared body are kept as two separate
# templates and composed in main(): submit_finetune.sh = SHEBANG + header +
# body; run_finetune_direct.sh = SHEBANG + body (no header). Both are built
# from the exact same format(**kwargs) call, so the shared lines cannot drift.
SHEBANG = "#!/bin/bash\n"

SBATCH_HEADER_TEMPLATE = """#SBATCH --job-name=ft_{model_id}
#SBATCH --partition={partition}
#SBATCH --nodelist={nodelist}
#SBATCH --gres=gpu:1
#SBATCH --time={time_limit}
#SBATCH --output={out_dir}/slurm_%j.log
"""

FINETUNE_BODY_TEMPLATE = """
set -euo pipefail
cd {mattergen_path}
source .venv/bin/activate
export REQUESTS_CA_BUNDLE=$(python -c "import certifi;print(certifi.where())")
export WANDB_API_KEY=$(grep -A2 'machine api.${WANDB_HOST}' ${WANDB_CREDENTIALS_FILE} | grep password | awk '{{print $2}}')

mattergen-finetune \\
  --config-name {config_name} \\
  adapter.model_path={base_model} \\
  data_module={data_module} \\
  data_module.root_dir={cache_dir} \\
  data_module.average_density={average_density} \\
  trainer.accumulate_grad_batches={accumulate_grad_batches} \\
  +trainer.logger.name={model_id} \\
  hydra.run.dir={out_dir}
"""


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


def adapter_surface_line_active(text: str) -> bool:
    """Pure check: does `text` contain an active (non-commented)
    `.../: surface` defaults line?

    Kept side-effect-free so it can be unit-tested directly (design §5 D5).
    """
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if SURFACE_LINE_RE.search(line):
            return True
    return False


def verify_adapter_surface_active(adapter_yaml_path: Path) -> None:
    """Verify the adapter yaml has surface conditioning wired in; sys.exit if not.

    See design §2-5 / §5 D5. This function does file I/O + sys.exit, so the
    D5 positive-control test invokes it (not the pure `adapter_surface_line_active`)
    to confirm the check actually stops execution on a broken copy.
    """
    if not adapter_yaml_path.exists():
        sys.exit(f"ERROR: adapter yaml not found: {adapter_yaml_path}")
    text = adapter_yaml_path.read_text(encoding="utf-8")
    if not adapter_surface_line_active(text):
        sys.exit(
            f"ERROR: {adapter_yaml_path} has no active (non-commented) "
            ": surface defaults line. "
            "Refusing to submit -- this would silently produce a "
            "surface-blind model (docs/design/08_stage6_finetune.md §2-5, "
            "known incident: job 698203)."
        )


def git_state(mattergen_path: Path) -> tuple[dict[str, Any], str]:
    """Record mattergen repo provenance (commit/branch/dirty/diff) per design §2-3."""

    def run_git(*args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(mattergen_path), *args],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            sys.exit(
                f"ERROR: git -C {mattergen_path} {' '.join(args)} failed: {result.stderr}"
            )
        return result.stdout

    commit = run_git("rev-parse", "HEAD").strip()
    branch = run_git("rev-parse", "--abbrev-ref", "HEAD").strip()
    patch = run_git("diff")  # tracked-file changes only (design §2-3)
    diff_files = [f for f in run_git("diff", "--name-only").splitlines() if f]
    diff_sha256 = hashlib.sha256(patch.encode("utf-8")).hexdigest()

    state = {
        "commit": commit,
        "branch": branch,
        "dirty": bool(patch.strip()),
        "diff_sha256": diff_sha256,
        "diff_files": diff_files,
    }
    return state, patch


def localize(p: str) -> str:
    """${NFS_MOUNT_SERVER}/... and ${NFS_MOUNT_LOCAL}/... point to the same physical location, but
    only one of them exists depending on the host (login host = /mnt only, nfsix0-in and compute nodes =
    ${NFS_MOUNT_SERVER} only, GPU14-in = both, via symlink). Return the one that exists. If neither
    exists, stop explicitly with sys.exit (no silent fallback).

    Used for (a) absolute paths read FROM 04_dataset/output/dataset.csv,
    which may have been written on a host with a different spelling than
    the one this script is currently running on (2026-08-08 coordinator
    follow-up: dataset.csv's cut_cif column was written on GPU14-in, where
    Path.resolve() follows ${NFS_MOUNT_SERVER} -> ${NFS_MOUNT_LOCAL}, so it contains
    ${NFS_MOUNT_LOCAL}/... paths that don't exist on nfsix0-in), and (b)
    `external.mattergen.path` (2026-08-08 direct-execution follow-up: the
    head node only has ${NFS_MOUNT_LOCAL}, but the yaml value is the
    ${NFS_MOUNT_SERVER}/... spelling used by the SLURM/direct-execution hosts) for
    *local* filesystem access only (reading the adapter yaml, `git -C`).
    NOT applied to the path *strings* embedded in the generated launch
    script (submit_finetune.sh / run_finetune_direct.sh) -- those must stay
    NFS-literal (${NFS_MOUNT_SERVER}/...) because they are resolved on the
    execution host, not on this script's host.

    Prefix-anchored, single substitution only (does not touch a same-named
    substring appearing later in the path).
    """
    if p.startswith("${NFS_MOUNT_LOCAL}/"):
        alt = "${NFS_MOUNT_SERVER}/" + p[len("${NFS_MOUNT_LOCAL}/"):]
    elif p.startswith("${NFS_MOUNT_SERVER}/"):
        alt = "${NFS_MOUNT_LOCAL}/" + p[len("${NFS_MOUNT_SERVER}/"):]
    else:
        alt = None

    if Path(p).exists():
        return p
    if alt is not None and Path(alt).exists():
        return alt
    tried = [p] if alt is None else [p, alt]
    sys.exit(f"ERROR: path not found on this host (tried: {tried}).")


def compute_average_density(dataset_csv: Path) -> tuple[float, int]:
    """mean(n_atoms / cell_volume) over dataset.csv rows with split == "train".

    cell_volume is read from each row's cut_cif via ase (full cell incl.
    vacuum). Arithmetic mean of per-structure ratios, NOT sum(n)/sum(V).
    See design §3-3a.
    """
    import csv

    if not dataset_csv.exists():
        sys.exit(f"ERROR: {dataset_csv} not found. Run Stage 4 first.")

    ratios: list[float] = []
    with open(dataset_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != "train":
                continue
            n_atoms = int(row["n_atoms"])
            cif_path_raw = row["cut_cif"]
            if Path(cif_path_raw).is_absolute():
                cif_path = Path(localize(cif_path_raw))
            else:
                cif_path = PROJECT_ROOT / cif_path_raw
            atoms = ase_read(str(cif_path))
            volume = atoms.get_volume()
            ratios.append(n_atoms / volume)

    if not ratios:
        sys.exit(f"ERROR: no split=='train' rows found in {dataset_csv}")

    average_density = sum(ratios) / len(ratios)
    return average_density, len(ratios)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 6: MatterGen fine-tune submission")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="generate the launch script and provenance files, but do not sbatch/launch",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)

    registry = cfg["registry"]
    dataset_id = registry["dataset_id"]
    if not dataset_id:
        sys.exit(
            "ERROR: registry.dataset_id is unset (null). "
            "Set it in pipeline.yaml before running Stage 6."
        )
    model_id = registry["model_id"]
    if not model_id:
        sys.exit(
            "ERROR: registry.model_id is unset (null). "
            "Set it in pipeline.yaml before running Stage 6."
        )

    ft = cfg["finetune"]

    cache_dir = PROJECT_ROOT / "05_cache" / "output" / str(dataset_id)
    for sub in ("train", "val", "test"):
        sub_dir = cache_dir / sub
        if not sub_dir.exists():
            if args.dry_run:
                print(f"[run.py] WARNING (dry-run): {sub_dir} not found yet (Stage 5 not yet run)")
            else:
                sys.exit(f"ERROR: {sub_dir} not found. Run Stage 5 first.")

    out_dir = PROJECT_ROOT / "06_finetune" / "output" / str(model_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    mattergen_path = Path(cfg["external"]["mattergen"]["path"])
    # Local-filesystem-only variant (adapter yaml read, git -C): the head
    # node cannot open ${NFS_MOUNT_SERVER}/... directly (2026-08-08 measured), so
    # localize() picks whichever of ${NFS_MOUNT_SERVER}/... or ${NFS_MOUNT_LOCAL}/...
    # actually exists on the host running this script. `mattergen_path`
    # itself (the raw yaml value) stays untouched and is used verbatim for
    # the `cd` line embedded in the generated launch script (see below).
    mattergen_path_local = Path(localize(str(mattergen_path)))

    # --- precheck 1: the surface line of the adapter yaml is valid ---
    adapter_yaml = mattergen_path_local / "mattergen" / "conf" / "adapter" / f"{ft['adapter']}.yaml"
    verify_adapter_surface_active(adapter_yaml)
    print(f"[run.py] adapter surface check OK: {adapter_yaml}")

    # --- precheck 2: record the state of the mattergen repo (provenance) ---
    state, patch = git_state(mattergen_path_local)
    (out_dir / "mattergen_state.patch").write_text(patch, encoding="utf-8")
    with open(out_dir / "mattergen_state.json", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    print(
        f"[run.py] mattergen_state: commit={state['commit'][:12]} branch={state['branch']} "
        f"dirty={state['dirty']} diff_files={len(state['diff_files'])}"
    )

    # --- average_density: computed from the actual data (train split) ---
    dataset_csv = PROJECT_ROOT / "04_dataset" / "output" / "dataset.csv"
    average_density, n_train = compute_average_density(dataset_csv)
    density_str = f"{average_density:.6f}"
    finetune_params = {
        "average_density": float(density_str),
        "method": "mean(n_atoms/cell_volume) over train split, full cell incl. vacuum",
        "n_train": n_train,
        "computed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    with open(out_dir / "finetune_params.json", "w", encoding="utf-8") as f:
        json.dump(finetune_params, f, indent=2)
    print(f"[run.py] average_density={density_str} (n_train={n_train})")

    # --- generate the launch script (direct mode) ---
    # NFS-literal path strings for everything written into the launch script
    # (design §5 D2c). Do NOT use PROJECT_ROOT/out_dir/mattergen_path_local
    # (paths that may resolve through the ${NFS_MOUNT_SERVER} -> ${NFS_MOUNT_LOCAL}
    # symlink) here; the script is interpreted on the execution host (SLURM
    # compute node, or `finetune.direct_host`), neither of which has
    # ${NFS_MOUNT_LOCAL}. `mattergen_path` (the raw, un-localized yaml value)
    # is used for the `cd` line for the same reason.
    out_dir_nfs = f"{NFS_PROJECT_ROOT}/06_finetune/output/{model_id}"
    cache_dir_nfs = f"{NFS_PROJECT_ROOT}/05_cache/output/{dataset_id}"
    template_kwargs = dict(
        model_id=model_id,
        partition=ft["partition"],
        nodelist=ft["nodelist"],
        time_limit=ft["time_limit"],
        out_dir=out_dir_nfs,
        mattergen_path=str(mattergen_path),
        config_name=ft["config_name"],
        base_model=ft["base_model"],
        data_module=ft["data_module"],
        cache_dir=cache_dir_nfs,
        average_density=density_str,
        accumulate_grad_batches=ft["accumulate_grad_batches"],
    )

    execution = ft["execution"]  # "slurm" | "direct"; no .get() (silent fallback ban)
    if execution == "slurm":
        submit_content = (
            SHEBANG
            + SBATCH_HEADER_TEMPLATE.format(**template_kwargs)
            + FINETUNE_BODY_TEMPLATE.format(**template_kwargs)
        )
        script_path = out_dir / "submit_finetune.sh"
        script_path.write_text(submit_content, encoding="utf-8")
        print(f"[run.py] wrote {script_path}")
    elif execution == "direct":
        direct_content = SHEBANG + FINETUNE_BODY_TEMPLATE.format(**template_kwargs)
        script_path = out_dir / "run_finetune_direct.sh"
        script_path.write_text(direct_content, encoding="utf-8")
        print(f"[run.py] wrote {script_path}")
    else:
        sys.exit(
            f"ERROR: finetune.execution must be 'slurm' or 'direct' (got {execution!r})."
        )

    # --- submit (skipped entirely under --dry-run) ---
    if not args.dry_run:
        if execution == "slurm":
            cmd = ["ssh", "nfsix0-in", f"sbatch {shlex.quote(str(script_path))}"]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                sys.exit(f"ERROR: sbatch submission failed: {result.stderr}")
            match = re.search(r"Submitted batch job (\d+)", result.stdout)
            if not match:
                sys.exit(f"ERROR: could not parse JOBID from sbatch output: {result.stdout!r}")
            jobid = match.group(1)
            print(f"[run.py] submitted JOBID={jobid}")
            submission = {
                "mode": "slurm",
                "jobid": jobid,
                "submitted_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            with open(out_dir / "submission.json", "w", encoding="utf-8") as f:
                json.dump(submission, f, indent=2)
        else:  # "direct"
            direct_host = ft["direct_host"]
            script_nfs = f"{out_dir_nfs}/run_finetune_direct.sh"
            now = datetime.datetime.now(datetime.timezone.utc)
            timestamp = now.strftime("%Y%m%d-%H%M%S")
            log_nfs = f"{out_dir_nfs}/direct_{timestamp}.log"
            # No `timeout` here (LESSONS: a prior incident wrapped a
            # long-running launch in `timeout 21000`, and the SSH session
            # was SIGTERM'd before the ~7h04m run finished, corrupting
            # provenance with exit_status: 120). `setsid nohup ... &`
            # detaches the process from the ssh session instead.
            remote_cmd = (
                f"cd {NFS_PROJECT_ROOT} && "
                f"setsid nohup bash {shlex.quote(script_nfs)} "
                f"> {shlex.quote(log_nfs)} 2>&1 < /dev/null & echo STARTED_PID=$!"
            )
            cmd = ["ssh", direct_host, remote_cmd]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                sys.exit(f"ERROR: direct launch on {direct_host} failed: {result.stderr}")
            match = re.search(r"STARTED_PID=(\d+)", result.stdout)
            if not match:
                sys.exit(
                    f"ERROR: could not parse PID from direct launch output: {result.stdout!r}"
                )
            pid = match.group(1)
            print(f"[run.py] direct-launched PID={pid} host={direct_host} log={log_nfs}")
            submission = {
                "mode": "direct",
                "pid": pid,
                "host": direct_host,
                "log": log_nfs,
                "started_at_utc": now.isoformat(),
            }
            with open(out_dir / "submission.json", "w", encoding="utf-8") as f:
                json.dump(submission, f, indent=2)
    else:
        print(f"[run.py] dry-run: skipping launch ({script_path} not executed)")

    print("Stage 6 submitted.")


if __name__ == "__main__":
    main()
