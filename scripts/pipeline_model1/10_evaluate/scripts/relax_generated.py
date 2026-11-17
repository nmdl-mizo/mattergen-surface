#!/usr/bin/env python3
"""Stage 10a: MACE relaxation of Stage 9 reconstructed slabs (+ shard merge).

移植元（緩和オペレータの原型）: 03_relax/scripts/relax_slabs.py
（MACEロード規約・BFGS->FIRE継続・cell_drift・converged判定は同型）。
移植元（タイムアウト方式）: 08_epa_raw/scripts/run.py（signal.alarm、単一プロセス逐次化）。

入力: 09_reconstruct/output/<gen_id>/recon_summary.csv の status=='ok' 行
      + 同ディレクトリの <cond>/<id>_recon7L.cif。
出力: 10_evaluate/output/<gen_id>/relax/{converged,nonconverged}/<cond>/<id>_relaxed.cif,
      10_evaluate/output/<gen_id>/relax_generated_summary.shard<i>.csv,
      10_evaluate/output/<gen_id>/10a_DONE_shard<i>（--substage 10a）;
      10_evaluate/output/<gen_id>/relax_generated_summary.csv（--substage 10a-merge）。

呼び出し: run.py が --substage 10a / 10a-merge に応じて relax_shard() / merge() を呼ぶ。
直接実行は禁止（runner.py --stage 10_evaluate --stage-args "..." 経由。CLAUDE.md 実行規律）。

実装者判断（委任報告に明記）:
- VRAM precheck の閾値 `VRAM_MIN_FREE_GIB` は設計図13 §2-5 に該当 yaml キーが
  存在しないため、07_generate/scripts/run.py:75-84 の先例（同じギャップに
  対する判断）に倣い、同じ保守的な値(10.0 GiB)をモジュール定数として採用した
  （このステージの MACE 緩和は Stage 7 の batch=64 拡散生成よりずっと軽い処理
  のはずで、10.0 GiB は十分保守的な下限のはず、という以上の較正実測はない）。
- shard 完了マーカの n>0 ガード（A21/LESSONS B3）は、対象 id リストの長さを
  処理開始前に直接検査する形にした。理由: relax/{converged,nonconverged}/ は
  全 shard で共有されるディレクトリのため、そこへの glob カウント
  （runner_guards_local.assert_artifacts）では「このshardが今回0件処理した」
  ことを検出できない（既存shardの成果物を誤って自分の成果と数えてしまう）。
  対象0件を検出した時点で summary CSV を書く前に sys.exit するため、
  write_done_marker() は「対象>0件であることが既に確定した後の」shard専用
  summary CSV（他shardと衝突しないファイル名）に対して呼ぶ。
- `per_structure_timeout_sec` は 08_epa_raw/scripts/run.py の
  signal.alarm 方式をそのまま移植し、relax_one() 全体（緩和ループ全体）に
  適用した（設計図§3-1 のpseudocodeはタイムアウト適用箇所を明記しないため、
  「1構造の処理全体に対するタイムアウト」という自然な解釈を採った）。
"""
from __future__ import annotations

import csv
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ase.constraints import FixAtoms
from ase.io import read, write

import struct_utils

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 実装者判断（上記docstring参照）: 設計図13 §2-5 に vram precheck 閾値キーが
# 無いため、07_generate/scripts/run.py:84 の VRAM_MIN_FREE_GIB=10.0 先例を踏襲。
VRAM_MIN_FREE_GIB = 10.0

SUMMARY_FIELDNAMES = [
    "id",
    "cond",
    "facet",
    "src_cif",
    "relaxed_cif",
    "energy_eV",
    "fmax_final",
    "steps",
    "converged",
    "cell_drift_A",
    "opt",
    "sec",
    "rmsd_movable_A",
    "status",
]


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


def resolve_mace_model(mace_model_cfg: dict[str, Any]) -> str | None:
    """00_raw/scripts/run.py, 03_relax/scripts/relax_slabs.py と同方式。"""
    path = mace_model_cfg.get("path")
    if path is None or path == "<FILL>":
        print(
            "WARNING: external.mace_model.path is unset (\"<FILL>\"); "
            "falling back to mace_mp() default model."
        )
        return None
    return path


def load_calc(config: dict[str, Any], device: str):
    """MACE calculator を1回ロードして返す（設計図§3-1点4: 使い回す）。

    MACE を実際にロードする経路。統括機（GPU なし）では呼び出さないこと
    （LESSONS D1。関数定義自体は import 可能で、実際の呼び出しは main() 内の
    ガードを通過した後にのみ発生する）。
    """
    from mace.calculators import mace_mp

    mace_cfg = config["external"]["mace_model"]
    model = resolve_mace_model(mace_cfg)
    return mace_mp(model=model, device=device, default_dtype="float64", head=mace_cfg["head"])


def _fmax_free(atoms, fix_idx: np.ndarray) -> float:
    """制約反映後の可動原子群の最大力成分ノルム（03_relax/scripts/relax_slabs.py と同型）。"""
    f = atoms.get_forces()
    free = np.ones(len(atoms), dtype=bool)
    free[fix_idx] = False
    return float(np.sqrt((f[free] ** 2).sum(1)).max()) if free.any() else 0.0


class _TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _TimeoutError()


def relax_one(
    src_cif: str,
    calc,
    nfix: int,
    fmax: float,
    bfgs_steps: int,
    fire_steps: int,
    timeout_sec: float,
) -> dict[str, Any]:
    """1構造の緩和 + rmsd_movable_A/cell_drift_A の算出（設計図13 §3-1点5）。

    Returns:
        dict with keys: atoms, energy_eV, fmax_final, steps, converged,
        cell_drift_A, opt, rmsd_movable_A.
    """
    from ase.optimize import BFGS, FIRE

    old_handler = None
    if timeout_sec and timeout_sec > 0:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(int(timeout_sec))
    try:
        atoms = read(src_cif)
        atoms_before = atoms.copy()
        z = atoms.get_positions()[:, 2]
        fix_idx = np.argsort(z)[:nfix]
        atoms.set_constraint(FixAtoms(indices=fix_idx))
        atoms.calc = calc
        cell0 = atoms.cell.array.copy()

        opt = BFGS(atoms, logfile=None)
        opt.run(fmax=fmax, steps=bfgs_steps)
        nsteps, opt_used = opt.nsteps, "bfgs"
        if _fmax_free(atoms, fix_idx) > fmax:
            optf = FIRE(atoms, logfile=None)
            optf.run(fmax=fmax, steps=fire_steps)
            nsteps += optf.nsteps
            opt_used = "bfgs+fire"

        fmax_fin = _fmax_free(atoms, fix_idx)
        cell_drift = float(np.abs(atoms.cell.array - cell0).max())
        converged = fmax_fin <= fmax
        rmsd = struct_utils.rmsd_movable(atoms_before, atoms, nfix)
        energy = float(atoms.get_potential_energy())
    finally:
        if timeout_sec and timeout_sec > 0:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    return {
        "atoms": atoms,
        "energy_eV": energy,
        "fmax_final": fmax_fin,
        "steps": nsteps,
        "converged": converged,
        "cell_drift_A": cell_drift,
        "opt": opt_used,
        "rmsd_movable_A": rmsd,
    }


def load_targets(gen_id: str) -> tuple[list[dict[str, str]], dict[str, int], dict[str, int]]:
    """Stage 9 recon_summary.csv の status=='ok' 行を対象として (cond, id) 順で返す。

    設計図13 §3-1 点1: status別・skip_reason別の件数を記録する
    （黙って落とさない）。戻り値: (targets, status_counts, skip_reason_counts)。
    """
    recon_dir = PROJECT_ROOT / "09_reconstruct" / "output" / gen_id
    summary_csv = recon_dir / "recon_summary.csv"
    if not summary_csv.exists():
        sys.exit(f"ERROR: {summary_csv} not found. Run Stage 9 first.")

    with open(summary_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    status_counts: dict[str, int] = {}
    skip_reason_counts: dict[str, int] = {}
    for r in rows:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
        if r["status"] != "ok":
            reason = r.get("skip_reason") or "(empty)"
            skip_reason_counts[reason] = skip_reason_counts.get(reason, 0) + 1

    ok_rows = [r for r in rows if r["status"] == "ok"]
    # 設計図§3-1点2: 「対象idをソートしラウンドロビン」。id は cond 内でのみ
    # 一意（07_generate の struct_idx が cond ごとに0始まり）なので、決定的な
    # 順序を得るため (cond, id) でソートする（実装者判断）。
    ok_rows.sort(key=lambda r: (r["cond"], r["id"]))

    targets = [
        {
            "id": r["id"],
            "cond": r["cond"],
            "facet": r["facet"],
            "src_cif": str(recon_dir / r["cond"] / f"{r['id']}_recon7L.cif"),
        }
        for r in ok_rows
    ]
    return targets, status_counts, skip_reason_counts


def _parse_shard(shard: str) -> tuple[int, int]:
    if not shard:
        return 0, 1
    i_str, n_str = shard.split("/")
    return int(i_str), int(n_str)


def relax_shard(config: dict[str, Any], shard: str) -> None:
    """`--substage 10a`: 1 shard 分の緩和を実行する。"""
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None:
        sys.exit("ERROR: config missing 'evaluate.relax_generated' section")
    required_keys = [
        "nfix", "fmax", "cell_filter", "device", "opt", "bfgs_steps",
        "fire_steps", "cell_drift_max_A", "n_top_range", "per_structure_timeout_sec",
    ]
    missing = [k for k in required_keys if k not in rg_cfg]
    if missing:
        sys.exit(f"ERROR: config.evaluate.relax_generated missing key(s): {missing}")

    nfix = rg_cfg["nfix"]
    fmax = rg_cfg["fmax"]
    bfgs_steps = rg_cfg["bfgs_steps"]
    fire_steps = rg_cfg["fire_steps"]
    device = rg_cfg["device"]
    timeout_sec = rg_cfg["per_structure_timeout_sec"]

    if rg_cfg["cell_filter"] not in (None, "none"):
        sys.exit(
            f"ERROR: evaluate.relax_generated.cell_filter={rg_cfg['cell_filter']!r} not "
            "supported; Stage 10a relaxation is position-only (cell fixed) per design 13 §3-1."
        )
    if rg_cfg["opt"] != "bfgs+fire":
        sys.exit(
            f"ERROR: evaluate.relax_generated.opt={rg_cfg['opt']!r} not supported; "
            "only 'bfgs+fire' (BFGS then FIRE-continuation-if-unconverged) is implemented."
        )

    targets, status_counts, skip_reason_counts = load_targets(gen_id)
    i, n = _parse_shard(shard)
    shard_targets = targets[i::n]

    print(
        f"[10a shard {i}/{n}] recon_summary status_counts={status_counts} "
        f"skip_reason_counts={skip_reason_counts} shard_targets={len(shard_targets)}/{len(targets)}"
    )

    # B3 n>0 ガード（LESSONS B3、A21）: 対象0件なら summary CSV も書かず、
    # write_done_marker() も呼ばない（docstring 冒頭「実装者判断」参照）。
    if not shard_targets:
        sys.exit(
            f"ERROR: shard {i}/{n} has 0 target structures "
            f"(total targets={len(targets)}); refusing to write an empty completion "
            "marker (LESSONS B3)."
        )

    out_dir = PROJECT_ROOT / "10_evaluate" / "output" / gen_id
    conv_dir = out_dir / "relax" / "converged"
    nonconv_dir = out_dir / "relax" / "nonconverged"
    conv_dir.mkdir(parents=True, exist_ok=True)
    nonconv_dir.mkdir(parents=True, exist_ok=True)

    # LESSONS B4(1)/D6: ステージ開始直前に物理VRAM空きを確認する。
    import runner_guards_local as guards

    guards.vram_precheck(min_free_gib=VRAM_MIN_FREE_GIB)

    calc = load_calc(config, device)

    shard_csv = out_dir / f"relax_generated_summary.shard{i}.csv"
    n_conv = n_nonconv = n_err = 0
    t0 = time.time()
    with open(shard_csv, "w", newline="", encoding="utf-8") as fout:
        w = csv.DictWriter(fout, fieldnames=SUMMARY_FIELDNAMES)
        w.writeheader()
        for j, tgt in enumerate(shard_targets):
            ts = time.time()
            try:
                result = relax_one(
                    tgt["src_cif"], calc, nfix, fmax, bfgs_steps, fire_steps, timeout_sec
                )
                dest_dir = conv_dir if result["converged"] else nonconv_dir
                dest_dir_cond = dest_dir / tgt["cond"]
                dest_dir_cond.mkdir(parents=True, exist_ok=True)
                relaxed_cif = dest_dir_cond / f"{tgt['id']}_relaxed.cif"
                write(str(relaxed_cif), result["atoms"])
                # 数値列は丸めず repr() で書く（Python float の round-trip exact
                # 表現）。A25「converged == (fmax_final<=fmax) が全行で成立する
                # ことを検算」を、固定小数丸め起因の閾値またぎで壊さないため
                # （.6f 等で丸めると、fmax_fin が閾値のごく近傍にある場合に
                # 丸め後の文字列が閾値をまたいで converged 列と矛盾しうる）。
                w.writerow(
                    {
                        "id": tgt["id"],
                        "cond": tgt["cond"],
                        "facet": tgt["facet"],
                        "src_cif": tgt["src_cif"],
                        "relaxed_cif": str(relaxed_cif),
                        "energy_eV": repr(result["energy_eV"]),
                        "fmax_final": repr(result["fmax_final"]),
                        "steps": result["steps"],
                        "converged": result["converged"],
                        "cell_drift_A": repr(result["cell_drift_A"]),
                        "opt": result["opt"],
                        "sec": f"{time.time() - ts:.1f}",
                        "rmsd_movable_A": repr(result["rmsd_movable_A"]),
                        "status": "ok",
                    }
                )
                if result["converged"]:
                    n_conv += 1
                else:
                    n_nonconv += 1
            except Exception as e:  # noqa: BLE001 - record, continue (design 13 §3-1 point 5)
                n_err += 1
                w.writerow(
                    {
                        "id": tgt["id"],
                        "cond": tgt["cond"],
                        "facet": tgt["facet"],
                        "src_cif": tgt["src_cif"],
                        "relaxed_cif": "",
                        "energy_eV": "",
                        "fmax_final": "",
                        "steps": "",
                        "converged": "",
                        "cell_drift_A": "",
                        "opt": "",
                        "sec": f"{time.time() - ts:.1f}",
                        "rmsd_movable_A": "",
                        "status": f"ERR:{e}",
                    }
                )
                print(f"  ERR {tgt['id']}/{tgt['cond']}: {e}", file=sys.stderr)
            fout.flush()
            if (j + 1) % 20 == 0:
                print(f"  [{j + 1}/{len(shard_targets)}] conv={n_conv} nonconv={n_nonconv} err={n_err}")

    print(
        f"[10a shard {i}/{n}] DONE {len(shard_targets)}件 converged={n_conv} "
        f"nonconverged={n_nonconv} err={n_err} {time.time() - t0:.1f}s -> {shard_csv}"
    )

    guards.write_done_marker(
        dir=str(out_dir),
        glob=f"relax_generated_summary.shard{i}.csv",
        min_count=1,
        marker=f"10a_DONE_shard{i}",
    )


def merge(config: dict[str, Any]) -> None:
    """`--substage 10a-merge`: 全shardのCSVを結合する（設計図13 §3-1点9）。"""
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None or "n_shards" not in rg_cfg:
        sys.exit("ERROR: config missing 'evaluate.relax_generated.n_shards'")
    n_shards = rg_cfg["n_shards"]

    out_dir = PROJECT_ROOT / "10_evaluate" / "output" / gen_id

    missing_markers = [
        i for i in range(n_shards) if not (out_dir / f"10a_DONE_shard{i}").exists()
    ]
    if missing_markers:
        sys.exit(f"ERROR: missing shard completion markers for shard(s): {missing_markers}")

    all_rows: list[dict[str, str]] = []
    for i in range(n_shards):
        shard_csv = out_dir / f"relax_generated_summary.shard{i}.csv"
        if not shard_csv.exists():
            sys.exit(f"ERROR: shard csv not found: {shard_csv}")
        with open(shard_csv, newline="", encoding="utf-8") as f:
            all_rows.extend(list(csv.DictReader(f)))

    targets, _status_counts, _skip_reason_counts = load_targets(gen_id)
    if len(all_rows) != len(targets):
        sys.exit(
            f"ERROR: merged row count {len(all_rows)} != target count {len(targets)} "
            "(recon_summary.csv status=='ok' rows)."
        )

    merged_path = out_dir / "relax_generated_summary.csv"
    with open(merged_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
        w.writeheader()
        w.writerows(all_rows)

    print(f"[10a-merge] merged {len(all_rows)} rows from {n_shards} shard(s) -> {merged_path}")
