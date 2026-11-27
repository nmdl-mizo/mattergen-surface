#!/usr/bin/env python3
"""Stage 10: run.py - the only entry point called by runner.py.

`--substage` branches to one of 10a/10a-merge/10b/10c/10d/10e/all.
Only 10a requires a GPU and supports shard splitting by `--shard i/N`.
It is called through the `--stage-args` pass-through mechanism of runner.py
(example: `runner.py --stage 10_evaluate --stage-args "--substage 10a --shard 0/4"`).

Implementer's decision: `--substage 10a-merge` runs
relax_generated.merge() -> cut_topn.run() -> sp_epa.run() in this order
together, because the --substage list has no dedicated value for cut_topn/sp_epa and
in the verification command sequence there is no separate call between 10a-merge and 10b
(cut_topn/sp_epa are
per-structure processes that do not depend on shards, so running them together right after the merge does not change the result).
`--substage all` (default) executes the verification command sequence as it is
sequentially in one process (n_shards 10a shard runs -> 10a-merge ->
10b -> 10c -> 10d -> 10e). It does not run in parallel (for parallel execution with several terminals/tmux,
call `--substage 10a --shard i/N` individually).

Design reference: docs/design/13_stage10_evaluate.md §3-0.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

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


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 10: evaluate generated structures")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument(
        "--substage",
        default="all",
        choices=["10a", "10a-merge", "10b", "10c", "10d", "10e", "10f", "10g", "10fg", "all"],
    )
    ap.add_argument("--shard", default="", help='"i/N" for 10a sharding (round-robin)')
    args = ap.parse_args()

    config = load_config(args.config)

    if args.substage == "10a":
        import relax_generated

        relax_generated.relax_shard(config, args.shard)

    elif args.substage == "10a-merge":
        import cut_topn
        import relax_generated
        import sp_epa

        relax_generated.merge(config)
        cut_topn.run(config)
        sp_epa.run(config)

    elif args.substage == "10b":
        import novelty_unique

        novelty_unique.run(config)

    elif args.substage == "10c":
        import condfollow

        condfollow.run(config)

    elif args.substage == "10d":
        import sweep_select

        sweep_select.run(config)

    elif args.substage == "10e":
        import stats_rmsd

        stats_rmsd.run(config)

    elif args.substage == "10f":
        # MACE relaxation of the reference slabs (3 clean facets + 2 (111) controls). A GPU is required.
        # Not included in `all` (the existing pipeline is not changed).
        import relax_reference

        relax_reference.run(config)

    elif args.substage == "10g":
        # Delta-gamma_MACE table, self-checks W1-W5 and DFT candidate selection (CPU. Requires the output of 10f).
        import delta_gamma_mace

        delta_gamma_mace.run(config)

    elif args.substage == "10fg":
        # Run 10f -> 10g sequentially in one process. runner.py requires at start that the
        # git working tree is clean, and each launch writes provenance/ and makes it dirty, so
        # calling `--substage 10f` and `--substage 10g` separately via runner.py in the same job makes the second run
        # rejected. Run both in a single runner launch (10g does not run if 10f exits non-zero).
        import delta_gamma_mace
        import relax_reference

        relax_reference.run(config)
        delta_gamma_mace.run(config)

    elif args.substage == "all":
        import condfollow
        import cut_topn
        import novelty_unique
        import relax_generated
        import sp_epa
        import stats_rmsd
        import sweep_select

        rg_cfg = config.get("evaluate", {}).get("relax_generated")
        if rg_cfg is None or "n_shards" not in rg_cfg:
            sys.exit("ERROR: config missing 'evaluate.relax_generated.n_shards'")
        n_shards = rg_cfg["n_shards"]

        for i in range(n_shards):
            relax_generated.relax_shard(config, f"{i}/{n_shards}")
        relax_generated.merge(config)
        cut_topn.run(config)
        sp_epa.run(config)
        novelty_unique.run(config)
        condfollow.run(config)
        sweep_select.run(config)
        stats_rmsd.run(config)

    else:  # pragma: no cover - argparse choices already restrict this
        sys.exit(f"ERROR: unknown --substage {args.substage!r}")


if __name__ == "__main__":
    main()
