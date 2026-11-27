#!/usr/bin/env python3
"""Stage 12 (12_paper): run.py - the only entry point called by runner.py.

`--substage` branches into s1 (default; computation of manuscript numbers M1-M4) / s2 (guidance 2.0 vs 4.0
ablation comparison) / s3 (computation of manuscript numbers M5-M17, second batch) / s4 (recording of the DFT validation statistics) /
s5 (generation of the 6 contents of the paper graph figures) / s6 (canonicalization of the representative-structure indicators of Fig. 4(b) and the per-track breakdowns)
(following the existing pattern of 10_evaluate/scripts/run.py).
It is called from `python runner.py --stage 12_paper` (direct execution is
prohibited by the project execution rules). The default (when --substage is omitted) keeps the
conventional behaviour of running only s1.

Design reference: docs/design/15_stage12_paper_metrics.md (s1),
docs/design/16_guidance40_ablation_rerun.md §6 (s2),
docs/design/17_stage12_paper_metrics_batch2.md §3, §9 (s3),
docs/design/27_paper_dft_validation_stats.md §3 (s4),
docs/design/29_paper_figures_graphs.md §3 (s5),
docs/design/32_paper_s6_fig4b_and_breakdowns.md §3 (s6)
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
    ap = argparse.ArgumentParser(description="Stage 12 (12_paper): paper metrics")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument(
        "--substage",
        default="s1",
        choices=["s1", "s2", "s3", "s4", "s5", "s6", "s7a", "s7b"],
        help=(
            "s1=computation of manuscript numbers M1-M4 (default) / s2=guidance 2.0 vs 4.0 ablation comparison / "
            "s3=computation of manuscript numbers M5-M17 (second batch) / s4=recording of DFT validation statistics / "
            "s5=generation of the 6 contents of the paper graph figures / "
            "s6=canonicalization of the representative-structure indicators of Fig.4(b) and the per-track breakdowns / "
            "s7a=MACE-side aggregation of Delta-gamma (G38-1 to G38-3, figures) / "
            "s7b=DFT-side decision of Delta-gamma (G38-4, G38-5, figures, summary md)"
        ),
    )
    args = ap.parse_args()

    config = load_config(args.config)

    if args.substage == "s1":
        import s1_manuscript_metrics

        s1_manuscript_metrics.run(config)

    elif args.substage == "s2":
        import s2_guidance_ablation

        s2_guidance_ablation.run(config)

    elif args.substage == "s3":
        import s3_manuscript_metrics_batch2

        s3_manuscript_metrics_batch2.run(config)

    elif args.substage == "s4":
        import s4_dft_validation_stats

        s4_dft_validation_stats.run(config)

    elif args.substage == "s5":
        import s5_figures

        s5_figures.run(config)

    elif args.substage == "s6":
        import s6_fig4b_and_breakdowns

        s6_fig4b_and_breakdowns.run(config)

    elif args.substage == "s7a":
        import s7_delta_gamma

        s7_delta_gamma.run_a(config)

    elif args.substage == "s7b":
        import s7_delta_gamma

        s7_delta_gamma.run_b(config)

    else:  # pragma: no cover - argparse choices already restrict this
        sys.exit(f"ERROR: unknown --substage {args.substage!r}")


if __name__ == "__main__":
    main()
