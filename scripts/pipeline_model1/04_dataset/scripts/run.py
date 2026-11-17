#!/usr/bin/env python3
"""Stage 4 runner: dataset construction (dedup -> cut -> surface label -> EPA -> split).

Thin wrapper around build_dataset.py, so `python runner.py --stage 04_dataset`
(which invokes <stage>/scripts/run.py --config <pipeline.yaml>) works
uniformly across stages.

Usage:
    python run.py --config config/pipeline.yaml

Design reference: docs/design/01_pipeline_redesign_strategy.md §3 Stage 4

NOTE: Step 4 (EPA label) performs MACE single-point calculations and should
be run on a GPU node (gpuix), per project rule (CLAUDE.md "MLIPルール").
It is not executed as part of this implementation task; only syntax-checked.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 runner: dataset construction")
    parser.add_argument("--config", required=True, help="pipeline.yaml path")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "build_dataset.py"),
        "--config", str(config_path),
        "--device", args.device,
    ]

    print(f"[run.py] {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        sys.exit(f"Stage 4 failed with exit code {result.returncode}")
    print("Stage 4 complete.")


if __name__ == "__main__":
    main()
