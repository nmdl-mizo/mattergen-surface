#!/usr/bin/env python3
"""Stage 7: MatterGen conditional generation (EPA + surface site property).

Thin wrapper: does NOT run mattergen-generate itself. It validates the
fine-tuned model registered by Stage 6, builds the 16-condition
(uncond + 15 EPA targets) mattergen-generate launch script, and (unless
--dry-run) launches it. `generate.execution` selects how:
- "direct": generates run_generate_direct.sh (no #SBATCH header) and
  launches it on `generate.direct_host` (a SLURM-external workstation,
  GPU13-in) via `ssh <host> setsid nohup ...`, reporting the PID. This is
  the only mode exercised so far (2026-08-08); GPU13-in was measured with
  48.4 GiB free while gpuix sat at 14 PD jobs.
- "slurm": generates submit_generate.sh and submits via
  `ssh nfsix0-in sbatch <path>`, reporting the JOBID. Not exercised yet;
  `generate.partition`/`generate.nodelist`/`generate.time_limit` are not
  present in config/pipeline.yaml as of this writing (design §3-4 only
  specifies direct-mode keys), so this branch will raise a plain KeyError
  if selected without first adding those keys -- intentional fail-loud
  behavior (LESSONS C1), not a silent fallback.

Design reference: docs/design/10_stage7_generate.md §3-1/§3-2.
`--smoke` truncates the condition list to a single uncond condition with
`generate.smoke_num_batches` batches (design §3-2 step 3), for the
calibration-rung smoke run required before the full 16-condition sweep
(design §5, LESSONS D7 discipline).

Important constraints (design §7):
- ${PROJECT_ROOT}/mattergen is a shared repo (Sigma5 GB project). This
  script never writes to it; all invocations use mattergen-generate CLI
  flags only.
- No silent fallback: every pipeline.yaml key used here is accessed via
  bracket indexing (raises KeyError if the key is absent) with an explicit
  None-check + sys.exit for registry.* (which may be present but null).
- Generation completion is not awaited (direct mode detaches via
  `setsid nohup`, mirroring 06_finetune/scripts/run.py). The launch
  script itself writes 07_generate/output/<gen_id>/ALL_DONE via
  runner_guards.py's write_done_marker() (n>0 guard, LESSONS B3) as its
  last step, once every condition attempted in this invocation has
  exited 0. A per-condition VRAM precheck (runner_guards.py
  vram_precheck(), LESSONS B4(1)) runs immediately before each
  mattergen-generate call, inside the launch script itself (GPU13-in has
  no resource isolation and can be shared with other jobs mid-sweep).

Usage:
    python run.py --config config/pipeline.yaml [--dry-run] [--smoke]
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# See 06_finetune/scripts/run.py's NFS_PROJECT_ROOT docstring for the full
# rationale: launch-script path *strings* must stay NFS-literal
# (${NFS_MOUNT_SERVER}/...) because they are resolved on the execution host
# (GPU13-in / nfsix0-in / gpuix), none of which has ${NFS_MOUNT_LOCAL}.
NFS_PROJECT_ROOT = "${PROJECT_ROOT}/pt-surface-model-for-paper"

# Shared infra script (LESSONS registry: ${PROJECT_ROOT}/bin/runner_guards.py).
# Stdlib-only (argparse/subprocess/re/time/datetime/pathlib), so it runs
# fine under the mattergen venv's python3 without any extra install.
RUNNER_GUARDS_NFS_PATH = "${PROJECT_ROOT}/bin/runner_guards.py"

# Conservative floor for the per-condition VRAM precheck embedded in the
# launch script (LESSONS B4(1)). No historical peak-VRAM measurement exists
# specifically for mattergen-generate (inference only, no gradients) at
# batch_size=64; the old SLURM sweep (job 707308) used a `--gres=shard:23`
# allocation successfully at the same batch_size, so 10 GiB is a deliberately
# conservative fraction of that precedent, not a calibrated value. Not
# sourced from pipeline.yaml because design §3-4 does not list a
# `generate.vram_min_free_gib` key (implementer judgment call; see
# delegation report for design 10_stage7_generate.md).
VRAM_MIN_FREE_GIB = 10.0

SHEBANG = "#!/bin/bash\n"

SBATCH_HEADER_TEMPLATE = """#SBATCH --job-name=gen_{gen_id}
#SBATCH --partition={partition}
#SBATCH --nodelist={nodelist}
#SBATCH --gres=gpu:1
#SBATCH --time={time_limit}
#SBATCH --output={out_dir}/slurm_%j.log
"""

# The mattergen-generate invocation (and its surrounding env setup) MUST be
# byte-identical whether launched via sbatch or directly on a SLURM-external
# host (design §3-2 step 4). To guarantee this without duplicating text, the
# sbatch-only #SBATCH header and the shared body are kept as two separate
# templates and composed in main(), exactly mirroring
# 06_finetune/scripts/run.py's SHEBANG + header + body composition.
GENERATE_PREAMBLE_TEMPLATE = """
set -euo pipefail
cd {mattergen_path}
source .venv/bin/activate
export REQUESTS_CA_BUNDLE=$(python -c "import certifi;print(certifi.where())")
"""

# One block per condition (design §3-2 step 4: "1条件あたり1回、for ループで回す").
# `set -euo pipefail` is active for the whole script, but the VRAM precheck
# and mattergen-generate call are captured explicitly (not left to bare -e)
# so the log gets an explicit FAILED marker naming the condition before the
# script exits -- this is the "ログ末尾のマーカ" that liveness/failure
# monitoring is supposed to use instead of `pgrep -f` (LESSONS B4(2)).
CONDITION_BLOCK_TEMPLATE = """
echo "[run_generate] condition={cond_name} start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
python3 {runner_guards_path} vram-precheck --min-free-gib {vram_min_free_gib}
mattergen-generate {out_dir_cond} \\
  --model_path={model_path} \\
  --checkpoint_epoch={checkpoint_epoch} \\
  --num_atoms_distribution={num_atoms_distribution} \\
  --sampling_config_name={sampling_config_name} \\
  --sampling_config_path={sampling_config_path} \\
  --batch_size={batch_size} \\
  --num_batches={num_batches} \\
  --properties_to_condition_on="{props}" \\
  --diffusion_guidance_factor={guidance} \\
  --record_trajectories=False || RC=$?
RC=${{RC:-0}}
if [ "$RC" -ne 0 ]; then
  echo "[run_generate] condition={cond_name} FAILED rc=$RC at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit "$RC"
fi
echo "[run_generate] condition={cond_name} done rc=0 at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"""

# Written once, after every condition block has succeeded (unreachable if
# any condition above failed, since that branch calls `exit`). LESSONS B3:
# n>0 guard via runner_guards.py write-done-marker, not a bare touch.
FOOTER_TEMPLATE = """
python3 {runner_guards_path} write-done-marker --dir {out_dir_root} --glob "*/generated_crystals.extxyz" --min-count {n_conditions}
echo "[run_generate] ALL_DONE marker written at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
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


def localize(p: str) -> str:
    """${NFS_MOUNT_SERVER}/... と ${NFS_MOUNT_LOCAL}/... は同一の物理位置を指すが、ホストに
    よって片方しか存在しない。実在する方を返す。どちらも無ければ sys.exit で明示的に
    停止する（silent fallback 禁止）。physically copied from
    06_finetune/scripts/run.py per project convention #3 (no symlinks / no
    cross-stage imports); see that file's localize() docstring for full
    rationale. NOT applied to path *strings* embedded in the generated
    launch script (those must stay NFS-literal, see NFS_PROJECT_ROOT above).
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


def git_state(mattergen_path: Path) -> tuple[dict[str, Any], str]:
    """Record mattergen repo provenance (commit/branch/dirty/diff).

    Physically copied from 06_finetune/scripts/run.py (project convention
    #3: no symlinks / no cross-stage imports for shared logic).
    """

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
    patch = run_git("diff")  # tracked-file changes only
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


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_conditions(g: dict[str, Any], smoke: bool) -> list[tuple[str, str, int]]:
    """Design §3-2 step 3. Returns [(cond_name, props_literal, num_batches), ...].

    Conditions with num_batches == 0 are dropped from the returned list
    (design 16 §5b / S1-F1,F2: a generic zero-batch skip, not uncond-specific
    -- mattergen-generate's transform.py raises on an empty --num_batches=0
    sample, so such a condition must never reach the launch script). The skip
    is never silent: one line is printed to stdout per dropped condition.
    """
    epa_values = g["epa_values"]
    conditions = [("uncond", "{}", g["num_batches_uncond"])]
    conditions += [
        (f"epa_{e}", "{'energy_per_atom_eV':%s}" % e, g["num_batches_epa"])
        for e in epa_values
    ]
    if smoke:
        cond_name, props, _ = conditions[0]
        conditions = [(cond_name, props, g["smoke_num_batches"])]

    kept = []
    for cond_name, props, num_batches in conditions:
        if num_batches == 0:
            print(f"[run.py] condition {cond_name} skipped (num_batches=0)")
            continue
        kept.append((cond_name, props, num_batches))
    return kept


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 7: MatterGen conditional generation submission")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="generate the launch script and provenance files, but do not launch",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="uncond-only, generate.smoke_num_batches batches (calibration rung before the full sweep)",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)

    registry = cfg["registry"]
    model_id = registry["model_id"]
    if not model_id:
        sys.exit("ERROR: registry.model_id is unset (null). Run Stage 6 first.")
    gen_id = registry["gen_id"]
    if not gen_id:
        sys.exit(
            "ERROR: registry.gen_id is unset (null). "
            "Set it in pipeline.yaml before running Stage 7."
        )

    g = cfg["generate"]

    if g["record_trajectories"] is not False:
        sys.exit(
            "ERROR: generate.record_trajectories must be False -- the launch "
            "script template hardcodes --record_trajectories=False (design "
            f"§2-4, exact reproduction of job 707308). Got: {g['record_trajectories']!r}"
        )

    model_dir_local = PROJECT_ROOT / "06_finetune" / "output" / str(model_id)
    out_root = PROJECT_ROOT / "07_generate" / "output" / str(gen_id)
    out_root.mkdir(parents=True, exist_ok=True)

    # --- 事前検証 a/b: model_state.json の checkpoint sha256 が実ファイルと一致するか ---
    model_state_path = model_dir_local / "model_state.json"
    if not model_state_path.exists():
        sys.exit(f"ERROR: {model_state_path} not found. Register Stage 6 output first.")
    with open(model_state_path, encoding="utf-8") as f:
        model_state = json.load(f)

    checkpoint_epoch = g["checkpoint_epoch"]
    if checkpoint_epoch == "best":
        ckpt_rel, expected_sha = model_state.get("checkpoint_path"), model_state.get("checkpoint_sha256")
    elif checkpoint_epoch == "last":
        ckpt_rel, expected_sha = model_state.get("last_ckpt_path"), model_state.get("last_ckpt_sha256")
    else:
        sys.exit(
            f"ERROR: generate.checkpoint_epoch={checkpoint_epoch!r} is not supported for sha256 "
            "verification (expected 'best' or 'last')."
        )
    if not ckpt_rel or not expected_sha:
        sys.exit(
            f"ERROR: {model_state_path} is missing checkpoint path/sha256 for "
            f"checkpoint_epoch={checkpoint_epoch!r}"
        )
    ckpt_path = PROJECT_ROOT / ckpt_rel
    if not ckpt_path.exists():
        sys.exit(f"ERROR: checkpoint file not found: {ckpt_path}")
    actual_sha = sha256_file(ckpt_path)
    if actual_sha != expected_sha:
        sys.exit(
            f"ERROR: checkpoint sha256 mismatch for {ckpt_path}: "
            f"expected {expected_sha}, got {actual_sha}"
        )
    print(f"[run.py] checkpoint sha256 verified: {ckpt_path} ({actual_sha[:12]}...)")

    # --- 事前検証 c: 直近の G6 ゲート JSON が overall PASS ---
    gate_dir = PROJECT_ROOT / "gates" / "06_finetune"
    gate_files = sorted(gate_dir.glob("gate_*.json")) if gate_dir.exists() else []
    if not gate_files:
        sys.exit(f"ERROR: no G6 gate JSON found in {gate_dir}. Run gates.py --stage 06_finetune first.")
    latest_gate_path = gate_files[-1]
    with open(latest_gate_path, encoding="utf-8") as f:
        latest_gate = json.load(f)
    if latest_gate.get("overall") != "PASS":
        sys.exit(
            f"ERROR: latest G6 gate {latest_gate_path} is not overall PASS "
            f"(overall={latest_gate.get('overall')!r}). Fix Stage 6 before generating."
        )
    print(f"[run.py] G6 gate PASS confirmed: {latest_gate_path}")

    # --- 事前検証 d: sampling_config が実在する ---
    sampling_config_path_raw = g["sampling_config_path"]
    sampling_config_name = g["sampling_config_name"]
    sampling_config_dir_local = Path(localize(sampling_config_path_raw))
    sampling_config_file = sampling_config_dir_local / f"{sampling_config_name}.yaml"
    if not sampling_config_file.exists():
        sys.exit(f"ERROR: sampling config not found: {sampling_config_file}")
    print(f"[run.py] sampling_config found: {sampling_config_file}")

    # --- 事前検証 e: model_path の確定 (design §3-0 P1: model_link は不要) ---
    if not (model_dir_local / "config.yaml").exists():
        sys.exit(
            f"ERROR: {model_dir_local / 'config.yaml'} not found. "
            "--model_path expects config.yaml directly under model_path (design §3-0 P1)."
        )
    model_path_nfs = f"{NFS_PROJECT_ROOT}/06_finetune/output/{model_id}"
    print(f"[run.py] model_path (no model_link, per P1): {model_path_nfs}")

    # --- provenance: mattergen リポの状態 ---
    mattergen_path_raw = cfg["external"]["mattergen"]["path"]
    mattergen_path_local = Path(localize(str(mattergen_path_raw)))
    state, patch = git_state(mattergen_path_local)
    (out_root / "mattergen_state.patch").write_text(patch, encoding="utf-8")
    with open(out_root / "mattergen_state.json", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    print(
        f"[run.py] mattergen_state: commit={state['commit'][:12]} branch={state['branch']} "
        f"dirty={state['dirty']} diff_files={len(state['diff_files'])}"
    )

    # --- 条件リストの構築 (design §3-2 step 3) ---
    conditions = build_conditions(g, args.smoke)
    print(f"[run.py] conditions ({'smoke' if args.smoke else 'full'}): "
          f"{[c[0] for c in conditions]} (num_batches={[c[2] for c in conditions]})")

    # --- 起動スクリプト生成 (design §3-2 step 4) ---
    out_root_nfs = f"{NFS_PROJECT_ROOT}/07_generate/output/{gen_id}"
    body = GENERATE_PREAMBLE_TEMPLATE.format(mattergen_path=str(mattergen_path_raw))
    for cond_name, props, num_batches in conditions:
        body += CONDITION_BLOCK_TEMPLATE.format(
            cond_name=cond_name,
            out_dir_cond=f"{out_root_nfs}/{cond_name}",
            model_path=model_path_nfs,
            checkpoint_epoch=checkpoint_epoch,
            num_atoms_distribution=g["num_atoms_distribution"],
            sampling_config_name=sampling_config_name,
            sampling_config_path=sampling_config_path_raw,
            batch_size=g["batch_size"],
            num_batches=num_batches,
            props=props,
            guidance=g["diffusion_guidance_factor"],
            runner_guards_path=RUNNER_GUARDS_NFS_PATH,
            vram_min_free_gib=VRAM_MIN_FREE_GIB,
        )
    body += FOOTER_TEMPLATE.format(
        runner_guards_path=RUNNER_GUARDS_NFS_PATH,
        out_dir_root=out_root_nfs,
        n_conditions=len(conditions),
    )

    execution = g["execution"]  # "slurm" | "direct"; no .get() (silent fallback ban)
    if execution == "slurm":
        slurm_kwargs = dict(
            gen_id=gen_id,
            partition=g["partition"],
            nodelist=g["nodelist"],
            time_limit=g["time_limit"],
            out_dir=out_root_nfs,
        )
        submit_content = SHEBANG + SBATCH_HEADER_TEMPLATE.format(**slurm_kwargs) + body
        script_path = out_root / "submit_generate.sh"
        script_path.write_text(submit_content, encoding="utf-8")
        print(f"[run.py] wrote {script_path}")
    elif execution == "direct":
        direct_content = SHEBANG + body
        script_path = out_root / "run_generate_direct.sh"
        script_path.write_text(direct_content, encoding="utf-8")
        print(f"[run.py] wrote {script_path}")
    else:
        sys.exit(f"ERROR: generate.execution must be 'slurm' or 'direct' (got {execution!r}).")

    # --- generation_params.json (design §3-2 step 7) ---
    generation_params = {
        "gen_id": gen_id,
        "model_id": model_id,
        "smoke": args.smoke,
        "conditions": [{"name": c, "props": p, "num_batches": nb} for c, p, nb in conditions],
        "batch_size": g["batch_size"],
        "diffusion_guidance_factor": g["diffusion_guidance_factor"],
        "sampling_config_name": sampling_config_name,
        "sampling_config_path": sampling_config_path_raw,
        "num_atoms_distribution": g["num_atoms_distribution"],
        "checkpoint_epoch": checkpoint_epoch,
        "record_trajectories": g["record_trajectories"],
        "reproducibility": "no seed argument in generate.py",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    with open(out_root / "generation_params.json", "w", encoding="utf-8") as f:
        json.dump(generation_params, f, indent=2)

    # --- 起動 (design §3-2 step 5; skipped entirely under --dry-run) ---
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
            with open(out_root / "submission.json", "w", encoding="utf-8") as f:
                json.dump(submission, f, indent=2)
        else:  # "direct"
            direct_host = g["direct_host"]
            script_nfs = f"{out_root_nfs}/run_generate_direct.sh"
            now = datetime.datetime.now(datetime.timezone.utc)
            timestamp = now.strftime("%Y%m%d-%H%M%S")
            log_nfs = f"{out_root_nfs}/direct_{timestamp}.log"
            # No `timeout` here (LESSONS: a prior incident wrapped a
            # long-running launch in `timeout`, and the SSH session was
            # SIGTERM'd before the run finished). `setsid nohup ... &`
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
                sys.exit(f"ERROR: could not parse PID from direct launch output: {result.stdout!r}")
            pid = match.group(1)
            print(f"[run.py] direct-launched PID={pid} host={direct_host} log={log_nfs}")
            submission = {
                "mode": "direct",
                "pid": pid,
                "host": direct_host,
                "log": log_nfs,
                "started_at_utc": now.isoformat(),
            }
            with open(out_root / "submission.json", "w", encoding="utf-8") as f:
                json.dump(submission, f, indent=2)
    else:
        print(f"[run.py] dry-run: skipping launch ({script_path} not executed)")

    print("Stage 7 submitted.")


if __name__ == "__main__":
    main()
