#!/usr/bin/env python3
"""Stage 1 runner: enumerate defect structures for all facet x mode combinations.

Reads pipeline.yaml, loops over 3 facets (111/100/110) x 2 modes (sym/asym)
= 6 calls to enumerate_defects.py, then merges the 6 per-run enumeration
ledger CSVs into a single 01_enumerate/output/enumerate_ledger.csv.

Usage:
    python run.py --config config/pipeline.yaml

Design reference: docs/design/13_stage1_enumerate_stage2_dedup.md (Stage 1, 3.)

NOTE: running this script performs the full combinatorial enumeration
(CPU, on the order of hours per facet x mode). It is not executed as part
of this implementation task; only syntax-checked.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent


def load_config(config_path: Path) -> dict[str, Any]:
    """Load a pipeline.yaml config file as a dict.

    Raises:
        SystemExit: if the file is missing or fails to parse.
    """
    if not config_path.exists():
        sys.exit(f"ERROR: config not found: {config_path}")
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        sys.exit(f"ERROR: {config_path} did not parse to a mapping.")
    return config


def run_one(config_path: Path, facet: int, mode: str) -> int:
    """Run enumerate_defects.py once for a single (facet, mode) pair.

    Returns:
        The subprocess return code.
    """
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "enumerate_defects.py"),
        "--config", str(config_path),
        "--facet", str(facet),
        "--mode", mode,
    ]
    print(f"[run.py] facet={facet} mode={mode}: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    return result.returncode


def merge_ledger(output_dir: Path) -> Path:
    """Merge every per-(facet,mode) enumeration ledger CSV under
    01_enumerate/output/<facet>_<mode>/ into a single ledger CSV.

    Returns:
        Path to the merged ledger CSV
        (01_enumerate/output/enumerate_ledger.csv).
    """
    fieldnames = ["filename", "facet", "mode", "n_vac", "n_ad", "n_atoms"]
    merged_rows: list[dict[str, Any]] = []
    for ledger_csv in sorted(output_dir.glob("*_*/*_enumeration_ledger.csv")):
        with open(ledger_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            merged_rows.extend(reader)

    merged_path = output_dir / "enumerate_ledger.csv"
    with open(merged_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged_rows)
    print(f"[run.py] merged ledger: {merged_path} ({len(merged_rows)} rows)")
    return merged_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 runner: enumerate all facet x mode")
    parser.add_argument("--config", required=True, help="pipeline.yaml path")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config = load_config(config_path)

    output_dir = PROJECT_ROOT / "01_enumerate" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    facets = config["enumerate"]["facets"]  # [111, 100, 110]
    modes = ["sym", "asym"]

    failures: list[tuple[int, str, int]] = []
    for facet in facets:
        for mode in modes:
            rc = run_one(config_path, facet, mode)
            if rc != 0:
                failures.append((facet, mode, rc))

    merge_ledger(output_dir)

    if failures:
        for facet, mode, rc in failures:
            print(f"[run.py] FAILED facet={facet} mode={mode} exit={rc}")
        sys.exit(f"Stage 1: {len(failures)}/{len(facets) * len(modes)} runs failed")

    print("Stage 1 complete.")


if __name__ == "__main__":
    main()
