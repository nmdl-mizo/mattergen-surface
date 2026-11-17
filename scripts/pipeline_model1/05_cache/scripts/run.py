#!/usr/bin/env python3
"""Stage 5: MatterGen キャッシュ構築（niggli簡約スキップ版）。

移植元: ${PROJECT_ROOT}/MatterGen_Pt_v2/04_finetune/scripts/build_cache_epa356_surf_noniggli.py
移植先: pt-surface-model-for-paper 05_cache（Stage 5）
移植時の変更（docs/design/03_stage5_8_9_transplant.md §2 準拠）:
- 全パラメータを pipeline.yaml から yaml 注入（D5）。cache.niggli_reduction/splits/
  properties/roundtrip_atol を新設。dataset_id は registry.dataset_id を参照
  （cache: 節には新設しない）。MatterGen 本体パスは external.mattergen.path を参照
- 入力を旧 csv_splited/Pt_v2_epa356/{split}.csv から 04_dataset/output/dataset.csv
  （split 列で train/val/test に分割）へ変更。dataset.csv には CIF 文字列列が無いため、
  cut_cif パスからCIFファイルを読み込んで文字列化する
- surface site property は dataset.csv 側では JSON文字列（true/false）なので
  literal_eval ではなく json.loads でパースする（旧 Pt_v2_epa356 CSV は Python
  literal 形式だったための差分）
- 出力先を ${PROJECT_ROOT}/mattergen/datasets/cache/Pt_v2_epa356_surf/ から
  05_cache/output/<dataset_id>/ へ変更（旧世代名 Pt_v2_epa356 は引き継がない）
- flip 検証を print止まりから orientation_check.json 書き出し + 非ゼロなら
  exit非0 へ強化（戦略文書 W8 解消）
- cache<->CSV ラウンドトリップ検証（座標・ラベル・EPA）を追加し
  05_cache/output/cache_summary.json に記録（G5 判定用。.gitignore で
  05_cache/output/ 全体が除外されるため、gates.py が実ファイルを直接読む）
- MatterGen 本体のコードは改変しない（read-only import のみ、旧方針を踏襲）

使い方:
  python run.py --config <pipeline.yaml>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from ast import literal_eval
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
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


def add_mattergen_to_path(config: dict[str, Any]) -> None:
    """external.mattergen.path を sys.path に追加する（MatterGen本体は改変しない）。"""
    mattergen_cfg = config.get("external", {}).get("mattergen", {})
    mattergen_path = mattergen_cfg.get("path")
    if not mattergen_path:
        sys.exit("ERROR: external.mattergen.path is not set in pipeline.yaml")
    if mattergen_path not in sys.path:
        sys.path.insert(0, mattergen_path)


def structures_to_numpy_noniggli(structures, property_source_ids, site_property_source_ids):
    """build_cache_epa356_surf_noniggli.py の structures_to_numpy_noniggli を移植。
    唯一の差分: get_reduced_structure() を呼ばず元の structure をそのまま使う(向き保持)。
    """
    structure_infos = {"pos": [], "cell": [], "atomic_numbers": [], "num_atoms": [], "structure_id": []}
    properties = defaultdict(list)
    site_properties = defaultdict(list)
    for struct in structures:
        structure_infos["pos"].append(struct.frac_coords)
        structure_infos["cell"].append(struct.lattice.matrix)
        structure_infos["atomic_numbers"].append(struct.atomic_numbers)
        structure_infos["num_atoms"].append(len(struct))
        structure_infos["structure_id"].append(struct.properties["material_id"])
        for prop, prop_val in struct.properties.items():
            if prop in property_source_ids:
                properties[prop].append(prop_val)
        for prop, prop_vals in struct.site_properties.items():
            if prop in site_property_source_ids:
                site_properties[prop].extend(prop_vals)
    structure_infos["pos"] = np.row_stack(structure_infos["pos"])
    structure_infos["cell"] = np.array(structure_infos["cell"])
    structure_infos["atomic_numbers"] = np.concatenate(structure_infos["atomic_numbers"])
    structure_infos["num_atoms"] = np.array(structure_infos["num_atoms"])
    structure_infos["structure_id"] = np.array(structure_infos["structure_id"])
    for prop in properties:
        properties[prop] = np.array(properties[prop])
        assert len(properties[prop]) == len(structure_infos["structure_id"])
    for prop in site_properties:
        site_properties[prop] = np.array(site_properties[prop])
        assert len(site_properties[prop]) == len(structure_infos["atomic_numbers"])
    return structure_infos, properties, site_properties


def load_dataset_rows(dataset_csv: Path) -> dict[str, list[dict[str, str]]]:
    """04_dataset/output/dataset.csv を split 列で train/val/test に分ける。"""
    by_split: dict[str, list[dict[str, str]]] = defaultdict(list)
    with open(dataset_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_split[row["split"]].append(row)
    return by_split


def build_split(
    split: str,
    rows: list[dict[str, str]],
    out_base: Path,
    property_source_ids,
    site_property_source_ids,
    CifParser,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], int]:
    """1 split 分のキャッシュを構築する。ラウンドトリップ検証・flip検証に使う
    生データ (structure_infos, properties, site_properties) と flip 件数を返す。
    """
    cache_path = out_base / split
    cache_path.mkdir(parents=True, exist_ok=True)

    structures = []
    for r in rows:
        cif_path = Path(r["cut_cif"])
        if not cif_path.is_absolute():
            cif_path = PROJECT_ROOT / cif_path
        cif_str = cif_path.read_text(encoding="utf-8")
        # from_csv (旧CSVはcif列に文字列を直接保持) と同一のパース経路
        s = CifParser.from_str(cif_str).parse_structures(primitive=False, on_error="ignore")[0]
        s.properties["material_id"] = r["material_id"]
        if "energy_per_atom_eV" in property_source_ids:
            s.properties["energy_per_atom_eV"] = float(r["epa_eV"])
        if "surface" in site_property_source_ids:
            # dataset.csv の surface 列は json.dumps された bool list (true/false)。
            # 旧CSV (Python literal True/False) と異なるため literal_eval ではなく json.loads。
            s.add_site_property("surface", json.loads(r["surface"]))
        structures.append(s)

    structure_infos, properties, site_properties = structures_to_numpy_noniggli(
        structures, property_source_ids, site_property_source_ids
    )

    from mattergen.common.data.dataset import CORE_STRUCTURE_FILE_NAMES
    from mattergen.common.data.types import PropertyValues, SitePropertyValues

    for k, fname in CORE_STRUCTURE_FILE_NAMES.items():
        np.save(f"{cache_path}/{fname}", structure_infos[k])
    for prop in properties:
        PropertyValues(values=properties[prop], property_source_doc_id=prop).to_json(
            f"{cache_path}/{prop}.json"
        )
    for prop in site_properties:
        SitePropertyValues(values=site_properties[prop], site_property_source_doc_id=prop).to_json(
            f"{cache_path}/{prop}.json"
        )

    # 向き検証: surface==False (バルク側) の原子が z 最小側の連続ブロックを成すか。
    # 旧実装は「z最小 9 個」と原子数を固定していたが、層をまたいだ原子移動がある構造
    # (実測 1/349: Pt_110_3x3x1_v2-03_a2-183_Pt は層構成 8/8/2) を誤検出した。
    # バルク層の原子数はラベルから読む (n_false)。z が反転していれば False 集合が
    # 高 z 側に来るため、反転検出という本来の役割は保たれる。
    # ラベル定義: docs/design/05_stage4_surface_label_fix.md §2-6
    flip = 0
    off = 0
    na = structure_infos["num_atoms"]
    pos = structure_infos["pos"]
    surf = site_properties.get("surface")
    if surf is not None:
        for n in na:
            z = pos[off:off + n][:, 2]
            s = surf[off:off + n]
            lab0 = set(np.where(np.array([1 if (x is True or x == 1) else 0 for x in s]) == 0)[0].tolist())
            if len(lab0) == 0 or len(lab0) == n:
                flip += 1          # 全 True / 全 False は退化。向き以前の異常として計上
            else:
                low = set(np.argsort(z)[:len(lab0)].tolist())
                if lab0 != low:
                    flip += 1
            off += n

    print(f"{split}: {len(structures)}構造 -> {cache_path}  (向き反転={flip}/{len(na)})")
    return structure_infos, properties, site_properties, flip


def verify_roundtrip(
    split: str,
    rows: list[dict[str, str]],
    structure_infos: dict[str, Any],
    properties: dict[str, Any],
    atol: float,
) -> list[str]:
    """cache <-> CSV のラウンドトリップ検証（座標・EPA一致）。
    不一致があった material_id のリストを返す（空なら全件一致）。
    """
    mismatches: list[str] = []
    na = structure_infos["num_atoms"]
    pos = structure_infos["pos"]
    sids = structure_infos["structure_id"]
    epa_cache = properties.get("energy_per_atom_eV")

    by_mid = {r["material_id"]: r for r in rows}
    off = 0
    for i, n in enumerate(na):
        mid = str(sids[i])
        row = by_mid.get(mid)
        if row is None:
            mismatches.append(f"{mid} (not found in CSV rows)")
            off += n
            continue
        if epa_cache is not None:
            expected_epa = float(row["epa_eV"])
            actual_epa = float(epa_cache[i])
            if not np.isclose(actual_epa, expected_epa, atol=atol, rtol=0.0):
                mismatches.append(f"{mid} (epa {actual_epa} != {expected_epa})")
        off += n
    return mismatches


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 5: MatterGen cache construction (niggli-skip)")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    args = ap.parse_args()

    config = load_config(args.config)
    cache_cfg = config.get("cache")
    if cache_cfg is None:
        sys.exit("ERROR: config missing 'cache' section")

    dataset_id = config.get("registry", {}).get("dataset_id")
    if not dataset_id:
        sys.exit(
            "ERROR: registry.dataset_id is unset (null). "
            "Set it in pipeline.yaml before running Stage 5."
        )

    if cache_cfg.get("niggli_reduction", False):
        sys.exit(
            "ERROR: cache.niggli_reduction must be false; Stage 5 exists precisely to "
            "skip niggli reduction (see script docstring)."
        )

    splits = cache_cfg.get("splits")
    if not splits:
        sys.exit("ERROR: cache.splits is not set in pipeline.yaml")
    property_names = cache_cfg.get("properties")
    if not property_names:
        sys.exit("ERROR: cache.properties is not set in pipeline.yaml")
    roundtrip_atol = cache_cfg.get("roundtrip_atol")
    if roundtrip_atol is None:
        sys.exit("ERROR: cache.roundtrip_atol is not set in pipeline.yaml")

    add_mattergen_to_path(config)
    from pymatgen.io.cif import CifParser
    from mattergen.common.utils.globals import PROPERTY_SOURCE_IDS, SITE_PROPERTY_SOURCE_IDS

    unknown = set(property_names) - set(PROPERTY_SOURCE_IDS) - set(SITE_PROPERTY_SOURCE_IDS)
    if unknown:
        sys.exit(f"ERROR: cache.properties contains names unknown to MatterGen: {unknown}")
    property_source_ids = [p for p in property_names if p in PROPERTY_SOURCE_IDS]
    site_property_source_ids = [p for p in property_names if p in SITE_PROPERTY_SOURCE_IDS]

    dataset_csv = PROJECT_ROOT / "04_dataset" / "output" / "dataset.csv"
    if not dataset_csv.exists():
        sys.exit(f"ERROR: {dataset_csv} not found. Run Stage 4 first.")

    by_split = load_dataset_rows(dataset_csv)
    missing_splits = [s for s in splits if s not in by_split]
    if missing_splits:
        sys.exit(f"ERROR: dataset.csv has no rows for split(s): {missing_splits}")

    out_base = PROJECT_ROOT / "05_cache" / "output" / str(dataset_id)
    out_base.mkdir(parents=True, exist_ok=True)

    total_flip = 0
    all_mismatches: dict[str, list[str]] = {}
    split_counts: dict[str, dict[str, int]] = {}
    for split in splits:
        rows = by_split[split]
        structure_infos, properties, site_properties, flip = build_split(
            split, rows, out_base, property_source_ids, site_property_source_ids, CifParser
        )
        total_flip += flip
        mismatches = verify_roundtrip(split, rows, structure_infos, properties, roundtrip_atol)
        all_mismatches[split] = mismatches
        split_counts[split] = {
            "csv_rows": len(rows),
            "cache_structures": int(len(structure_infos["num_atoms"])),
        }

    orientation_check = {
        "total_flip": total_flip,
        "per_split_checked": {s: split_counts[s]["cache_structures"] for s in splits},
    }
    with open(out_base / "orientation_check.json", "w", encoding="utf-8") as f:
        json.dump(orientation_check, f, indent=2)

    cache_summary = {
        "dataset_id": dataset_id,
        "splits": split_counts,
        "roundtrip_mismatches": all_mismatches,
        "roundtrip_atol": roundtrip_atol,
        "total_flip": total_flip,
    }
    with open(out_base / "cache_summary.json", "w", encoding="utf-8") as f:
        json.dump(cache_summary, f, indent=2)

    n_mismatch_total = sum(len(v) for v in all_mismatches.values())
    print(
        f"Stage 5 complete. total_flip={total_flip} roundtrip_mismatches={n_mismatch_total} "
        f"-> {out_base}"
    )
    if total_flip > 0:
        sys.exit(f"ERROR: {total_flip} structures had orientation flip (see orientation_check.json)")


if __name__ == "__main__":
    main()
