#!/usr/bin/env python3
"""Stage 3: MACE relaxation of Stage 2 representative slabs.

移植元: ${PROJECT_ROOT}/MatterGen_Pt_v2/02_relax/scripts/relax_slabs.py
移植先: pt-surface-model-for-paper 03_relax（Stage 3）
移植時の変更（docs/design/01_pipeline_redesign_strategy.md §3 Stage 3 準拠）:
- 全パラメータ（nfix/fmax/optimizer/cell_filter/head/model等）を pipeline.yaml の
  relax セクション + external.mace_model から yaml 注入に統一（D5, C1の温床除去）。
  CLIデフォルト値は持たない（--nfix/--fmax はコマンドラインで上書き不可）
- nfix=45 を全構造（sym/asym問わず）に統一適用（D1。旧は sym=36/asym=45 の不統一）
- 入力ディレクトリを 02_dedup/output/ の代表CIF群（*_groups.csv の representative 列、
  重複排除）に変更。旧の --filelist/--facet 直接指定方式は廃止
- 出力ディレクトリを 03_relax/output/ に変更
- converged=False 構造の物理隔離: 収束構造は 03_relax/output/converged/、非収束構造は
  03_relax/output/nonconverged/ へ分離出力する（W4の構造的解消）。下流ステージは
  converged/ のみを参照する
- MACEモデルパス・headは config["external"]["mace_model"] から読む
  （<FILL>のときは mace_mp() のデフォルトモデルへフォールバック。00_raw/scripts/run.py と同方式）
- cell_drift は変わらず自己検証し、relax_summary.csv に記録する

使い方:
  python relax_slabs.py --config <pipeline.yaml> [--device cuda|cpu] [--limit N] [--shard i/N]

入力: 02_dedup/output/{facet}_groups.csv の representative 列（重複排除・facet横断で結合）。
出力: 03_relax/output/converged/<stem>_relaxed.cif, 03_relax/output/nonconverged/<stem>_relaxed.cif,
      03_relax/output/relax_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.optimize import BFGS, FIRE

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


def resolve_mace_model(mace_model_cfg: dict[str, Any]) -> str | None:
    """00_raw/scripts/run.py と同方式: <FILL>未登録時はmace_mp()デフォルトへフォールバック。"""
    path = mace_model_cfg.get("path")
    if path is None or path == "<FILL>":
        print(
            "WARNING: external.mace_model.path is unset (\"<FILL>\"); "
            "falling back to mace_mp() default model."
        )
        return None
    return path


def load_calc(config: dict[str, Any], device: str):
    from mace.calculators import mace_mp

    mace_cfg = config["external"]["mace_model"]
    model = resolve_mace_model(mace_cfg)
    return mace_mp(model=model, device=device, default_dtype="float64", head=mace_cfg["head"])


def collect_representative_cifs() -> list[str]:
    """02_dedup/output/{facet}_groups.csv の representative 列を facet横断で集め、
    重複を除いてソート順固定で返す（決定的処理）。
    """
    dedup_dir = PROJECT_ROOT / "02_dedup" / "output"
    reps: set[str] = set()
    for csv_path in sorted(dedup_dir.glob("*_groups.csv")):
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                reps.add(row["representative"])
    return sorted(reps)


def _fmax_free(a, fix_idx: np.ndarray) -> float:
    """制約反映後の可動原子群の最大力成分ノルム。"""
    f = a.get_forces()
    free = np.ones(len(a), dtype=bool)
    free[fix_idx] = False
    return float(np.sqrt((f[free] ** 2).sum(1)).max()) if free.any() else 0.0


def relax_one(
    path: str,
    calc,
    n_fix: int,
    fmax: float,
    bfgs_steps: int,
    fire_steps: int,
) -> tuple[Any, float, float, int, bool, float, str]:
    """統一緩和オペレータ。位置のみ・下層n_fix固定（z昇順）・セル固定（cell filterなし）。

    optimizer は pipeline.yaml の relax.optimizer=[BFGS, FIRE] に対応する
    「BFGS → 未収束ならFIREをBFGS終点から継続」方式（旧opt_mode="bfgs+fire"相当、既定運用）。
    戻り値: (atoms, energy_eV, fmax_final, nsteps, converged, cell_drift_A, opt_used)
    """
    a = read(path)
    z = a.get_positions()[:, 2]
    fix_idx = np.argsort(z)[:n_fix]  # z昇順で下位 n_fix を固定
    a.set_constraint(FixAtoms(indices=fix_idx))
    a.calc = calc
    cell0 = a.cell.array.copy()

    opt = BFGS(a, logfile=None)  # cell filter なし = セル固定
    opt.run(fmax=fmax, steps=bfgs_steps)
    nsteps, opt_used = opt.nsteps, "bfgs"
    if _fmax_free(a, fix_idx) > fmax:
        # BFGSが未収束(振動) → 同じ原子からFIRE継続
        optf = FIRE(a, logfile=None)
        optf.run(fmax=fmax, steps=fire_steps)
        nsteps += optf.nsteps
        opt_used = "bfgs+fire"

    fmax_fin = _fmax_free(a, fix_idx)
    cell_drift = float(np.abs(a.cell.array - cell0).max())  # セル不変の確認(0のはず)
    converged = fmax_fin <= fmax
    return a, float(a.get_potential_energy()), fmax_fin, nsteps, converged, cell_drift, opt_used


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3: MACE relaxation of dedup representatives")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--limit", type=int, default=0, help="テスト用: 先頭N件のみ")
    ap.add_argument("--shard", default="", help='"i/N" でSLURMアレイ分割(round-robin)')
    args = ap.parse_args()

    config = load_config(args.config)
    relax_cfg = config["relax"]
    n_fix = relax_cfg["nfix"]
    fmax = relax_cfg["fmax"]
    bfgs_steps = relax_cfg.get("bfgs_steps", 1000)
    fire_steps = relax_cfg.get("fire_steps", 2000)

    if relax_cfg.get("cell_filter", "none") not in (None, "none"):
        sys.exit(
            f"ERROR: relax.cell_filter={relax_cfg.get('cell_filter')!r} not supported; "
            "Stage 3 relaxation is position-only (cell fixed) per design §3 Stage 3."
        )

    paths = collect_representative_cifs()
    if not paths:
        sys.exit("ERROR: no representative CIFs found under 02_dedup/output/*_groups.csv")

    if args.shard:
        i, n = map(int, args.shard.split("/"))
        paths = paths[i::n]
    if args.limit:
        paths = paths[: args.limit]

    out_dir = PROJECT_ROOT / "03_relax" / "output"
    conv_dir = out_dir / "converged"
    nonconv_dir = out_dir / "nonconverged"
    conv_dir.mkdir(parents=True, exist_ok=True)
    nonconv_dir.mkdir(parents=True, exist_ok=True)

    calc = load_calc(config, args.device)

    summary_path = out_dir / "relax_summary.csv"
    is_new = not summary_path.exists()
    fout = open(summary_path, "a", newline="")
    w = csv.writer(fout)
    if is_new:
        w.writerow(
            [
                "src",
                "relaxed_cif",
                "energy_eV",
                "fmax_final",
                "steps",
                "converged",
                "cell_drift_A",
                "opt",
                "sec",
            ]
        )

    t0 = time.time()
    n_conv = n_nonconv = n_err = 0
    for i, p in enumerate(paths):
        try:
            ts = time.time()
            a, energy, fm, nsteps, converged, drift, opt_used = relax_one(
                p, calc, n_fix, fmax, bfgs_steps, fire_steps
            )
            stem = Path(p).stem
            dest_dir = conv_dir if converged else nonconv_dir
            rc = dest_dir / f"{stem}_relaxed.cif"
            write(rc, a)
            w.writerow(
                [
                    p,
                    str(rc),
                    f"{energy:.6f}",
                    f"{fm:.4f}",
                    nsteps,
                    converged,
                    f"{drift:.2e}",
                    opt_used,
                    f"{time.time() - ts:.1f}",
                ]
            )
            fout.flush()
            if converged:
                n_conv += 1
            else:
                n_nonconv += 1
            if (i + 1) % 20 == 0 or args.limit:
                print(
                    f"  [{i + 1}/{len(paths)}] E={energy:.3f} fmax={fm:.4f} "
                    f"steps={nsteps} conv={converged} opt={opt_used} drift={drift:.1e}"
                )
        except Exception as e:  # pragma: no cover - defensive, mirrors legacy behavior
            n_err += 1
            w.writerow([p, "", "", "", "", f"ERR:{e}", "", "", ""])
            fout.flush()
            print(f"  ERR {p}: {e}")
    fout.close()

    print(
        f"DONE {len(paths)}件 converged={n_conv} nonconverged={n_nonconv} err={n_err} "
        f"{time.time() - t0:.1f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
