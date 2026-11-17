#!/usr/bin/env python3
"""Stage 3 runner: MACE relaxation of Stage 2 representative slabs.

Thin wrapper around relax_slabs.py, so `python runner.py --stage 03_relax`
(which invokes <stage>/scripts/run.py --config <pipeline.yaml>) works
uniformly across stages.

Usage:
    python run.py --config config/pipeline.yaml

Design reference: docs/design/01_pipeline_redesign_strategy.md §3 Stage 3

NOTE: running this script performs the full GPU MACE relaxation over the
Stage 2 dedup representative set. It must be run on a GPU node (gpuix),
never on a CPU login node (project rule, CLAUDE.md "MLIPルール"). It is
not executed as part of this implementation task; only syntax-checked.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 runner: MACE relaxation")
    parser.add_argument("--config", required=True, help="pipeline.yaml path")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--limit", type=int, default=0, help="pass through to relax_slabs.py --limit")
    parser.add_argument("--shard", default="", help="pass through to relax_slabs.py --shard")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "relax_slabs.py"),
        "--config", str(config_path),
        "--device", args.device,
    ]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    if args.shard:
        cmd += ["--shard", args.shard]

    print(f"[run.py] {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        sys.exit(f"Stage 3 failed with exit code {result.returncode}")
    print("Stage 3 complete.")


if __name__ == "__main__":
    main()
