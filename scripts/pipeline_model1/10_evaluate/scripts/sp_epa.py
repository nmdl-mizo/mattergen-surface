#!/usr/bin/env python3
"""Stage 10a: 切り出し後の single-point -> post-relax EPA（sp_epa.py）。

移植元（MACEロード規約）: 03_relax/scripts/relax_slabs.py / 08_epa_raw/scripts/run.py。
切り出しで原子数・セルが変わるため、緩和最終エネルギーを流用せず single-point を取り直す
（設計図13 §3-1点11）。

入力: 10_evaluate/output/<gen_id>/topn/<cond>/<id>_topN.cif
      + 10_evaluate/output/<gen_id>/relax_generated_summary.csv（facet の引き継ぎ元）
出力: 10_evaluate/output/<gen_id>/post_relax_epa.csv
      列: id, cond, facet, N_top, E_SP, EPA_post

呼び出し: run.py の --substage 10a-merge が、cut_topn.run() の後に本モジュールの
run() を呼ぶ（詳細は cut_topn.py 冒頭の実装者判断の注記を参照）。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

from ase.io import read

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_mace_model(mace_model_cfg: dict[str, Any]) -> str | None:
    """00_raw/scripts/run.py, 03_relax/scripts/relax_slabs.py, 08_epa_raw/scripts/run.py と同方式。"""
    path = mace_model_cfg.get("path")
    if path is None or path == "<FILL>":
        print(
            "WARNING: external.mace_model.path is unset (\"<FILL>\"); "
            "falling back to mace_mp() default model."
        )
        return None
    return path


def load_calc(config: dict[str, Any], device: str):
    """MACE calculator を1回ロードして返す。

    MACE を実際にロードする経路。統括機（GPU なし）では呼び出さないこと（LESSONS D1）。
    """
    from mace.calculators import mace_mp

    mace_cfg = config["external"]["mace_model"]
    model = resolve_mace_model(mace_cfg)
    return mace_mp(model=model, device=device, default_dtype="float64", head=mace_cfg["head"])


def _load_facet_lookup(relax_summary_csv: Path) -> dict[tuple[str, str], str]:
    """relax_generated_summary.csv の (id, cond) -> facet 引き継ぎテーブル。"""
    if not relax_summary_csv.exists():
        sys.exit(f"ERROR: {relax_summary_csv} not found. Run --substage 10a-merge first.")
    lookup: dict[tuple[str, str], str] = {}
    with open(relax_summary_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lookup[(r["id"], r["cond"])] = r["facet"]
    return lookup


def run(config: dict[str, Any]) -> None:
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None or "device" not in rg_cfg:
        sys.exit("ERROR: config missing 'evaluate.relax_generated.device'")
    device = rg_cfg["device"]

    out_dir = PROJECT_ROOT / "10_evaluate" / "output" / gen_id
    topn_dir = out_dir / "topn"
    if not topn_dir.exists():
        sys.exit(f"ERROR: {topn_dir} not found. Run cut_topn (--substage 10a-merge) first.")

    cifs = sorted(topn_dir.rglob("*.cif"))
    if not cifs:
        sys.exit(f"ERROR: no topN CIFs found under {topn_dir}")

    facet_lookup = _load_facet_lookup(out_dir / "relax_generated_summary.csv")

    calc = load_calc(config, device)

    rows: list[dict[str, Any]] = []
    for cif_path in cifs:
        cond = cif_path.parent.name
        struct_id = cif_path.stem
        if struct_id.endswith("_topN"):
            struct_id = struct_id[: -len("_topN")]
        facet = facet_lookup.get((struct_id, cond))
        if facet is None:
            sys.exit(
                f"ERROR: no facet entry for (id={struct_id!r}, cond={cond!r}) in "
                f"relax_generated_summary.csv (topn CIF {cif_path})."
            )
        atoms = read(str(cif_path))
        atoms.calc = calc
        e_sp = float(atoms.get_potential_energy())
        n_top = len(atoms)
        rows.append(
            {
                "id": struct_id,
                "cond": cond,
                "facet": facet,
                "N_top": n_top,
                "E_SP": e_sp,
                # 設計図13 §3-1点11: EPA の分母は実原子数（固定18で割らない）。
                "EPA_post": e_sp / n_top,
            }
        )

    epa_csv = out_dir / "post_relax_epa.csv"
    with open(epa_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "cond", "facet", "N_top", "E_SP", "EPA_post"])
        w.writeheader()
        for r in rows:
            # 実測値をそのまま書く（丸めない）: A10「EPA_post x N_top == E_SP
            # を相対誤差1e-9以内で検算する」を満たすため、Python の float repr
            # (round-trip exact) をそのまま使う。.6f 等への丸めは行わない。
            w.writerow(
                {
                    "id": r["id"],
                    "cond": r["cond"],
                    "facet": r["facet"],
                    "N_top": r["N_top"],
                    "E_SP": repr(r["E_SP"]),
                    "EPA_post": repr(r["EPA_post"]),
                }
            )

    print(f"[sp_epa] wrote {len(rows)} row(s) -> {epa_csv}")
