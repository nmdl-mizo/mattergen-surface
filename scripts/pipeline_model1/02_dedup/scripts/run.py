#!/usr/bin/env python3
"""Stage 2 runner: pre-relax duplicate removal for all facets.

Thin wrapper around dedup.py: calls it once with facet="all" and the
project's pipeline.yaml, so `python runner.py --stage 02_dedup` (which
invokes <stage>/scripts/run.py --config <pipeline.yaml>) works uniformly
across stages.

Usage:
    python run.py --config config/pipeline.yaml

Design reference: docs/design/13_stage1_enumerate_stage2_dedup.md (Stage 2, 3.),
Design: multi-key fingerprint + exact StructureMatcher check (fix for the rough-mode false merges)

NOTE: running this script performs the full pre-relax dedup over the
Stage 1 enumeration output (CPU, potentially hours for tens of thousands
of CIFs). dedup.py now always runs exact SM (no more rough-only --exact
flag); see docs/design/04_stage2_dedup_multikey_v2.md for the projected
runtime and the decision on whether to submit the full run via SLURM.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_nproc(cli_nproc: int | None, config_path: Path) -> int:
    """Resolve --nproc. A CLI value takes precedence; otherwise read
    dedup.nproc from config/pipeline.yaml (parameter management rule:
    scripts hold no CLI defaults, values are injected from yaml only).

    If dedup.nproc is missing from the yaml, stop immediately with a KeyError
    (no silent fallback; no fallback to a default value).
    """
    if cli_nproc is not None:
        print(f"[02_dedup] nproc={cli_nproc} (source: --nproc CLI override)")
        return cli_nproc

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    nproc = config["dedup"]["nproc"]
    print(f"[02_dedup] nproc={nproc} (source: pipeline.yaml dedup.nproc)")
    return nproc


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 runner: dedup all facets")
    parser.add_argument("--config", required=True, help="pipeline.yaml path")
    parser.add_argument(
        "--nproc", type=int, default=None,
        help="worker processes for dedup.py (default: read from pipeline.yaml dedup.nproc)",
    )
    parser.add_argument(
        "--fingerprint-only", action="store_true",
        help="pass through to dedup.py --fingerprint-only (debug: skip SM, bucket only)",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    nproc = resolve_nproc(args.nproc, config_path)

    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "dedup.py"),
        "--config", str(config_path),
        "all",
        "--nproc", str(nproc),
    ]
    if args.fingerprint_only:
        cmd.append("--fingerprint-only")

    print(f"[run.py] {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        sys.exit(f"Stage 2 failed with exit code {result.returncode}")
    print("Stage 2 complete.")


if __name__ == "__main__":
    main()
