#!/usr/bin/env python3
"""Stage 10: run.py — runner.py が呼ぶ唯一のエントリポイント。

`--substage` で 10a/10a-merge/10b/10c/10d/10e/all のいずれかに分岐する
（設計図13 §3-0）。10a のみ GPU 必須・`--shard i/N` によるシャード分割対応。
runner.py の `--stage-args` 透過機構を通して呼び出す
（例: `runner.py --stage 10_evaluate --stage-args "--substage 10a --shard 0/4"`）。

実装者判断（委任報告に明記）: `--substage 10a-merge` は、設計図13 §3-0 の
--substage 列挙に cut_topn/sp_epa 専用の値が存在せず、§6 の検証手順コマンド列
でも 10a-merge と 10b の間に別呼び出しが無いことから、
relax_generated.merge() -> cut_topn.run() -> sp_epa.run() の順で
まとめて実行する構成にした（cut_topn/sp_epa は shard に依存しない
per-structure処理であり、merge直後にまとめて走らせても結果は変わらない）。
`--substage all`（既定）は、設計図§6 の検証手順コマンド列をそのまま
1プロセス内で逐次実行する（n_shards 回の 10a シャード処理 -> 10a-merge ->
10b -> 10c -> 10d -> 10e）。並列実行はしない（複数端末/tmuxでの並列は
§6 の手順どおり `--substage 10a --shard i/N` を個別に呼ぶこと）。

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
        # 設計図38 §3-2: 参照スラブ（清浄3面＋(111)対照2枚）の MACE 緩和。GPU 必須。
        # `all` には含めない（設計図13 の既存パイプラインを変えない）。
        import relax_reference

        relax_reference.run(config)

    elif args.substage == "10g":
        # 設計図38 §3-3: Δγ_MACE 表・自己検査 W1-W5・DFT 候補選定（CPU。10f の出力が前提）。
        import delta_gamma_mace

        delta_gamma_mace.run(config)

    elif args.substage == "10fg":
        # 10f → 10g を 1 プロセスで逐次実行する（設計図38 §3-1 P2+P3）。runner.py は起動時に
        # git 作業ツリーが clean であることを要求し、各起動が provenance/ を書いて dirty にするため、
        # 同一ジョブ内で `--substage 10f` と `--substage 10g` を別々に runner 経由で呼ぶと 2 回目が
        # 拒否される。1 回の runner 起動で両方を流す（10f が非ゼロ終了なら 10g は走らない）。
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
