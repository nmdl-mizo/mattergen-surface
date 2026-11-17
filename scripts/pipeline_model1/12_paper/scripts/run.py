#!/usr/bin/env python3
"""Stage 12 (12_paper): run.py — runner.py が呼ぶ唯一のエントリポイント。

`--substage` で s1（既定・原稿数値算出M1-M4）/ s2（guidance 2.0 vs 4.0
アブレーション比較）/ s3（原稿数値算出M5-M17・第2バッチ）/ s4（DFT検証統計の収載）/
s5（論文グラフ系図版6内容の生成）/ s6（Fig.4(b)代表構造指標とトラック別内訳の正本化）
に分岐する（10_evaluate/scripts/run.py の既存パターンに倣う）。
`python runner.py --stage 12_paper` から呼び出す（直接実行は
禁止・プロジェクトCLAUDE.md 実行規律）。既定(--substage省略時)は s1 のみを実行
する従来挙動を維持する。

Design reference: docs/design/15_stage12_paper_metrics.md（s1）,
docs/design/16_guidance40_ablation_rerun.md §6（s2）,
docs/design/17_stage12_paper_metrics_batch2.md §3, §9（s3）,
docs/design/27_paper_dft_validation_stats.md §3（s4）,
docs/design/29_paper_figures_graphs.md §3（s5）,
docs/design/32_paper_s6_fig4b_and_breakdowns.md §3（s6）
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
            "s1=原稿数値算出M1-M4(既定) / s2=guidance 2.0 vs 4.0 アブレーション比較 / "
            "s3=原稿数値算出M5-M17(第2バッチ) / s4=DFT検証統計の収載 / "
            "s5=論文グラフ系図版6内容の生成 / "
            "s6=Fig.4(b)代表構造指標とトラック別内訳の正本化 / "
            "s7a=Δγ の MACE 側集計（設計図38。G38-1〜G38-3・図） / "
            "s7b=Δγ の DFT 側判定（G38-4・G38-5・図・要約 md）"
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
