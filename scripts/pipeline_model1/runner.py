#!/usr/bin/env python3
"""Pipeline stage runner for pt-surface-model-for-paper.

Executes a single pipeline stage script under a reproducibility discipline:
  1. Refuses to run on a dirty git working tree (unless --force).
  2. Refuses to run if the upstream stage's latest gate did not PASS
     (unless --force).
  3. Runs the stage script with the config path injected via --config.
  4. Hashes stage input/output directories and writes a provenance
     manifest JSON under provenance/<stage>/run_<timestamp>.json.

Usage:
    python runner.py --stage 00_raw
    python runner.py --stage 03_relax --force "reason for override"
    python runner.py --stage 07_generate --slurm   # not implemented in Phase 1

Design reference: docs/design/11_pipeline_foundation_design.md §3
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent

STAGES: list[str] = [
    "00_raw",
    "01_enumerate",
    "02_dedup",
    "03_relax",
    "04_dataset",
    "05_cache",
    "06_finetune",
    "07_generate",
    "08_epa_raw",
    "09_reconstruct",
    "10_evaluate",
    "11_dft",
    "12_paper",
]


def load_config() -> dict[str, Any]:
    """Load config/pipeline.yaml as a dict.

    Raises:
        SystemExit: if the config file is missing or cannot be parsed.
    """
    config_path = PROJECT_ROOT / "config" / "pipeline.yaml"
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


def check_git_clean() -> None:
    """Abort if the git working tree has uncommitted changes.

    This enforces "code that runs is always committed" (design §5).
    """
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )
    if result.returncode != 0:
        sys.exit(f"ERROR: git status failed: {result.stderr.strip()}")
    if result.stdout.strip():
        sys.exit("ERROR: git working tree is dirty. Commit or stash before running.")


def check_upstream_gate(
    stage: str,
    config: dict[str, Any] | None = None,
    gates_root: Path | None = None,
) -> None:
    """Abort unless the immediately upstream stage's latest gate PASSed.

    00_raw has no upstream and is always allowed to proceed.

    Gate selection is namespaced by gen_id (design
    docs/design/16_guidance40_ablation_rerun.md §2 P0): a gate JSON that
    carries a "gen_id" field is only considered valid upstream evidence for
    the *current* run when it matches config["registry"]["gen_id"]. Gate
    files with no "gen_id" field at all (pre-P0 legacy format, written
    before this namespacing existed) are treated as current-arm records and
    remain valid regardless of the current gen_id, so existing gate files
    are never invalidated, renamed, or rewritten.

    Args:
        stage: stage name being requested (must be in STAGES).
        config: loaded pipeline config (for registry.gen_id). Defaults to
            load_config() when omitted (production path).
        gates_root: root directory containing per-stage gate subdirs.
            Defaults to PROJECT_ROOT / "gates" (production path). Overridable
            for isolated unit testing against a tmp/ directory.
    """
    idx = STAGES.index(stage)
    if idx == 0:
        return
    prev = STAGES[idx - 1]
    root = gates_root if gates_root is not None else PROJECT_ROOT / "gates"
    gate_dir = root / prev
    if not gate_dir.exists():
        sys.exit(
            f"ERROR: no gate results for upstream {prev}. "
            f"Run gates.py --stage {prev} first."
        )
    gate_files = sorted(gate_dir.glob("gate_*.json"))
    if not gate_files:
        sys.exit(f"ERROR: no gate JSON in {gate_dir}")

    if config is None:
        config = load_config()
    current_gen_id = config.get("registry", {}).get("gen_id")

    # Filter to gates that are valid evidence for the *current* gen_id:
    # legacy gates with no "gen_id" field always count (backward
    # compatibility, P0 receiving condition A3); namespaced gates count only
    # when their gen_id matches the current registry.gen_id.
    all_parsed: list[tuple[Path, dict[str, Any]]] = []
    for gf in gate_files:
        try:
            with open(gf, encoding="utf-8") as f:
                gate = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            sys.exit(f"ERROR: failed to read gate file {gf}: {exc}")
        all_parsed.append((gf, gate))

    candidates = [
        (gf, gate)
        for gf, gate in all_parsed
        if gate.get("gen_id") is None or gate.get("gen_id") == current_gen_id
    ]

    if not candidates:
        other_gen_ids = sorted({str(gate.get("gen_id")) for _, gate in all_parsed})
        sys.exit(
            f"ERROR: no gate JSON in {gate_dir} matches current gen_id "
            f"{current_gen_id!r} (found only gate(s) for other gen_id(s): "
            f"{other_gen_ids})."
        )

    # gate_files (and therefore candidates) are in ascending
    # timestamp-in-filename order; take the latest matching gate.
    latest, gate = candidates[-1]

    checks = gate.get("checks", {})
    failed = [name for name, result in checks.items() if result.get("status") != "PASS"]
    if failed:
        sys.exit(
            f"ERROR: upstream gate {prev} has FAIL: {failed}. Fix before proceeding."
        )


def hash_directory(dirpath: Path) -> tuple[str, list[tuple[str, str]]]:
    """Compute per-file sha256 hashes and an aggregate hash for a directory.

    `.git` paths are excluded. Files are visited in sorted relative-path
    order so the aggregate hash is deterministic.

    Args:
        dirpath: directory to hash.

    Returns:
        (aggregate_sha256, [(relative_path, sha256), ...])
    """
    entries: list[tuple[str, str]] = []
    for p in sorted(dirpath.rglob("*")):
        if p.is_file() and ".git" not in p.parts:
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            entries.append((str(p.relative_to(dirpath)), h))
    agg = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return agg, entries


def collect_env_info() -> dict[str, Any]:
    """Collect execution environment metadata for the manifest.

    Best-effort: missing optional packages/tools do not raise.
    """
    import platform

    info: dict[str, Any] = {"host": platform.node()}

    try:
        result = subprocess.run(
            ["conda", "env", "export"], capture_output=True, text=True, timeout=60
        )
        info["conda_env_sha256"] = hashlib.sha256(result.stdout.encode()).hexdigest()
    except (OSError, subprocess.SubprocessError):
        info["conda_env_sha256"] = "unavailable"

    key_versions: dict[str, str] = {}
    try:
        import torch

        key_versions["torch"] = torch.__version__
    except ImportError:
        pass
    try:
        import pymatgen

        key_versions["pymatgen"] = getattr(pymatgen, "__version__", None) or pymatgen.core.__version__
    except (ImportError, AttributeError):
        pass
    try:
        import ase

        key_versions["ase"] = ase.__version__
    except ImportError:
        pass
    if key_versions:
        info["key_versions"] = key_versions

    return info


def write_manifest(
    stage: str,
    config: dict[str, Any],
    start_time: datetime.datetime,
    end_time: datetime.datetime,
    exit_status: int,
    script_path: Path,
    inputs: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
    slurm_ids: list[str] | None = None,
    stage_args: str | None = None,
) -> Path:
    """Write a provenance manifest JSON for a stage run.

    Path is provenance/<stage>/run_<timestamp>_<gen_id>.json when
    config["registry"]["gen_id"] is set (design
    docs/design/16_guidance40_ablation_rerun.md §2 P0), or
    provenance/<stage>/run_<timestamp>.json when it is unset.

    Returns:
        Path to the written manifest JSON.
    """
    ts = start_time.strftime("%Y%m%d-%H%M%S")
    manifest_dir = PROJECT_ROOT / "provenance" / stage
    manifest_dir.mkdir(parents=True, exist_ok=True)

    git_commit_result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )
    git_commit = git_commit_result.stdout.strip() if git_commit_result.returncode == 0 else "unknown"

    config_snap = yaml.dump(config, sort_keys=True).encode()
    config_sha = hashlib.sha256(config_snap).hexdigest()

    gen_id = config.get("registry", {}).get("gen_id")

    manifest = {
        "stage": stage,
        "gen_id": gen_id,
        "started": start_time.isoformat(),
        "ended": end_time.isoformat(),
        "exit_status": exit_status,
        "script": {"path": str(script_path), "git_commit": git_commit},
        "config_snapshot_sha256": config_sha,
        "inputs": inputs,
        "outputs": outputs,
        "env": collect_env_info(),
        "seed": config.get("meta", {}).get("base_seed", 42),
        "slurm_job_ids": slurm_ids or [],
        "stage_args": stage_args or "",
    }

    if gen_id:
        out_path = manifest_dir / f"run_{ts}_{gen_id}.json"
    else:
        out_path = manifest_dir / f"run_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return out_path


def run_slurm(stage: str) -> None:
    """Submit a stage via SLURM.

    Not implemented in Phase 1. SLURM submission + a separate
    `runner.py --stage XX --collect` recovery command are planned for
    Phase 2 (design §3 edge cases).
    """
    raise NotImplementedError(
        "SLURM submission is not implemented in Phase 1. "
        "Run stages directly (without --slurm); SLURM support and "
        "--collect are planned for Phase 2."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline stage runner")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument(
        "--force", default=None, help="Override gate/git-clean checks (reason string required)"
    )
    parser.add_argument(
        "--script", default=None, help="Script to execute (default: <stage>/scripts/run.py)"
    )
    parser.add_argument(
        "--slurm", action="store_true", help="Submit via SLURM instead of direct execution"
    )
    parser.add_argument(
        "--stage-args",
        default=None,
        help=(
            "Extra whitespace-separated arguments passed through verbatim to the stage "
            "script (e.g. '--substage 10a --shard 0/4'). Recorded in the manifest as "
            "stage_args. Omitting this leaves existing-stage behavior unchanged."
        ),
    )
    args = parser.parse_args()

    config = load_config()

    if not args.force:
        check_git_clean()
        check_upstream_gate(args.stage, config)
    else:
        print(f"WARNING: --force mode. Reason: {args.force}")

    if args.slurm:
        run_slurm(args.stage)
        return

    script = Path(args.script) if args.script else PROJECT_ROOT / args.stage / "scripts" / "run.py"
    if not script.exists():
        sys.exit(f"ERROR: script not found: {script}")

    stage_idx = STAGES.index(args.stage)
    input_info: list[dict[str, Any]] = []
    if stage_idx > 0:
        prev_out = PROJECT_ROOT / STAGES[stage_idx - 1] / "output"
        if prev_out.exists():
            agg, _ = hash_directory(prev_out)
            input_info.append({"path": str(prev_out), "agg_sha256": agg})

    cmd = [sys.executable, str(script), "--config", str(PROJECT_ROOT / "config" / "pipeline.yaml")]
    if args.stage_args:
        cmd += args.stage_args.split()

    start = datetime.datetime.now()
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    end = datetime.datetime.now()

    output_dir = PROJECT_ROOT / args.stage / "output"
    output_info: list[dict[str, Any]] = []
    if output_dir.exists():
        agg, entries = hash_directory(output_dir)
        output_info.append({"path": str(output_dir), "n_files": len(entries), "agg_sha256": agg})
        hash_csv = PROJECT_ROOT / "provenance" / args.stage / f"file_hashes_{start.strftime('%Y%m%d-%H%M%S')}.csv"
        hash_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(hash_csv, "w", encoding="utf-8") as f:
            f.write("relative_path,sha256\n")
            for rel, h in entries:
                f.write(f"{rel},{h}\n")

    manifest_path = write_manifest(
        args.stage,
        config,
        start,
        end,
        result.returncode,
        script,
        input_info,
        output_info,
        stage_args=args.stage_args,
    )
    print(f"Manifest: {manifest_path}")

    if result.returncode != 0:
        sys.exit(f"Stage {args.stage} failed with exit code {result.returncode}")
    print(f"Stage {args.stage} completed successfully.")


if __name__ == "__main__":
    main()
