#!/usr/bin/env python3
"""Stage 10a: 適応的 top-N 切り出し（cut_topn.py）。

移植元（出典。コード上の import/open ではなく、ロジックを読んで理解した上での
物理的な再実装。設計図13 §11 r1-3、§5 A1 により具体パスの docstring 記載は
推奨）: 旧環境 ${PROJECT_ROOT}/MatterGen_Pt_v2/06_evaluate/scripts/ 配下
にあった、旧世代の固定原子数切り出しスクリプト（`VAC=10.0` の真空付与規約、
おおむね該当関数の行25-35）。自己完結の原則#2 に従い、ロジックを読んで
理解した上で物理的に再実装（import しない）。
名前について（設計図13 §3-1点10）: 旧実装のファイル名・関数名は固定18原子を
思わせる接尾辞を持つが、`--nbulk 45` 指定時の実体は「N=総原子数-45 の
適応的top-N」で固定18原子ではない。本実装は誤解を招く旧命名を一切引き継がず
`cut_topn` を用いる（A5の歴史的命名パターン grep 検査は本改訂の対象外で
維持されており、旧ファイル名そのものは本ファイルに直接書かない）。

入力: 10_evaluate/output/<gen_id>/relax/converged/<cond>/<id>_relaxed.cif
出力: 10_evaluate/output/<gen_id>/topn/<cond>/<id>_topN.cif

呼び出し: run.py の --substage 10a-merge が、relax_generated.merge() の後に
本モジュールの run() を呼ぶ（設計図13 §3-0 の --substage 列挙に cut_topn 専用の
値が無く、§6 の検証手順コマンド列でも 10a-merge と 10b の間に別呼び出しが
無いため、10a-merge のテール処理として実行する構成を採った。実装者判断。
詳細は最終報告「設計図の曖昧さ・矛盾」参照）。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
from ase.io import read, write

import struct_utils

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 真空を上下10Åずつ付与（design 13 §3-1点10）。
# 旧環境 ${PROJECT_ROOT}/MatterGen_Pt_v2/06_evaluate/scripts/ 配下の
# 旧世代切り出しスクリプトの VAC=10.0 と同じ幾何規約:
# struct_utils.vac_normalize(pad_A=2*VAC) で表現する。
# 物理パラメータ/閾値ではなく作図上の幾何定数のため、旧実装と同様に
# モジュール定数として持つ（設計図§2-5にこのキーは無い）。
VAC_EACH_SIDE_A = 10.0
VAC_PAD_A = 2 * VAC_EACH_SIDE_A


def cut_topn_atoms(atoms: Any, n: int) -> Any:
    """z 昇順で上位 n 原子（= 高z側 = 表面側）を取り、c 軸を再構築する。

    Args:
        atoms: 入力構造（ase.Atoms 互換）。
        n: 切り出す原子数（= 総原子数 - nfix）。

    Returns:
        再構築済み構造のコピー（vac_normalize 済み、PBC True）。
    """
    order = np.argsort(atoms.positions[:, 2])
    top = atoms[order[-n:]]
    return struct_utils.vac_normalize(top, pad_A=VAC_PAD_A)


def run(config: dict[str, Any]) -> None:
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None:
        sys.exit("ERROR: config missing 'evaluate.relax_generated' section")
    if "nfix" not in rg_cfg or "n_top_range" not in rg_cfg:
        sys.exit("ERROR: config.evaluate.relax_generated missing 'nfix'/'n_top_range'")
    nfix = rg_cfg["nfix"]
    n_top_range = rg_cfg["n_top_range"]

    # 設計図16 §5c（r3追加）: N_top範囲外構造の扱い。既定 'assert'（キー不在時も
    # 'assert' に落ちる＝正本アームの防御は不変。silent fallback 禁止 LESSONS C1）。
    # ★g40アーム限定・設計図16 §5c。正本アーム復帰時に config から削除する。
    out_of_range_mode = rg_cfg.get("n_top_out_of_range", "assert")
    if out_of_range_mode not in ("assert", "exclude"):
        sys.exit(
            "ERROR: evaluate.relax_generated.n_top_out_of_range must be "
            f"'assert' or 'exclude', got {out_of_range_mode!r}"
        )

    out_dir = PROJECT_ROOT / "10_evaluate" / "output" / gen_id
    conv_dir = out_dir / "relax" / "converged"
    if not conv_dir.exists():
        sys.exit(f"ERROR: {conv_dir} not found. Run --substage 10a (+ 10a-merge) first.")

    cifs = sorted(conv_dir.rglob("*.cif"))
    if not cifs:
        sys.exit(f"ERROR: no converged CIFs found under {conv_dir}")

    topn_dir = out_dir / "topn"
    n_written = 0
    exclusions: list[dict[str, Any]] = []
    for cif_path in cifs:
        cond = cif_path.parent.name
        stem = cif_path.stem
        if stem.endswith("_relaxed"):
            stem = stem[: -len("_relaxed")]
        atoms = read(str(cif_path))
        n = len(atoms) - nfix

        # 設計図16 §5c（r3追加）: exclude モードのみ、範囲外構造を topn/sp から除外して
        # 記録する（★g40アーム限定・正本アーム復帰時に削除）。assert モード（既定）では
        # この分岐を通らず、直後の既存 assert 行（不変）に到達する。
        if out_of_range_mode == "exclude" and not (n_top_range[0] <= n <= n_top_range[1]):
            print(f"[cut_topn] EXCLUDED id={stem} cond={cond} N_top={n}")
            exclusions.append(
                {
                    "id": stem,
                    "cond": cond,
                    "n_top": n,
                    "reason": f"N_top={n} out of range {n_top_range}",
                }
            )
            continue

        # silent fallback 禁止（LESSONS C1）: 範囲外は例外で止める。
        assert n_top_range[0] <= n <= n_top_range[1], (
            f"cut_topn: N={n} out of range {n_top_range} for {cif_path} "
            f"(len(atoms)={len(atoms)}, nfix={nfix})"
        )
        top = cut_topn_atoms(atoms, n)
        dest_dir = topn_dir / cond
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{stem}_topN.cif"
        write(str(dest), top)
        n_written += 1

    if exclusions:
        excl_csv = out_dir / "cut_topn_exclusions.csv"
        with open(excl_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["id", "cond", "n_top", "reason"])
            w.writeheader()
            w.writerows(exclusions)
        print(f"[cut_topn] wrote {len(exclusions)} exclusion(s) -> {excl_csv}")

    print(f"[cut_topn] wrote {n_written} topN CIF(s) -> {topn_dir}")
