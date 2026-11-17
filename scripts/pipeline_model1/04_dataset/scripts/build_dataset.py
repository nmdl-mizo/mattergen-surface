#!/usr/bin/env python3
"""Stage 4: dataset construction (post-relax dedup -> cut -> surface label ->
EPA label -> split), single unified flow.

移植元（統合元、直接コピーではなく参考実装として機能を統合。docs/design/
01_pipeline_redesign_strategy.md §3 Stage 4 準拠）:
  - post-relax dedup: ${PROJECT_ROOT}/MatterGen_Pt_v2/03_dataset/scripts/post_relax_dedup.py
  - 切り出し:         ${PROJECT_ROOT}/MatterGen_Pt_v2/03_dataset/scripts/cut18.py
  - EPAラベル:        ${PROJECT_ROOT}/MatterGen_Pt_v2/03_dataset/scripts/build_epa_labels.py
  - split:            ${PROJECT_ROOT}/MatterGen_Pt_v2/03_dataset/scripts/split_merged_356.py

移植時の変更:
  - 4スクリプトを単一フローに統合（旧193/189二重フロー廃止, D4/W7解消）
  - 全パラメータを pipeline.yaml から yaml 注入（D5, sm_presets.dedup_postrelax,
    dataset.cut_remove_bottom, dataset.split 等）
  - 切り出し方式を「z上位18残し」から「z昇順45原子削除」へ変更（D8）。
    assert 入力N∈[61,65]、残N=N-45∈[16,20]
  - surfaceラベルを固定z-rank9則から幾何ベース（z-gap層クラスタリング）へ変更（D2）
  - EPAラベルの算出母数を切り出し単位(N=16-20)のSP-EPAに統一。assert N∈[16,20]（W5解消）
  - split層化キーを旧γ三分位からEPA三分位へ置換（D9。γ工程は全廃）
  - post-relax dedupの層別キーを facet単独から facet×N原子数へ変更（欠陥数でNが可変な
    ため、緩和後もN=61-65が混在しうる。SM比較を同一原子数同士に限定して安全側に倒す）
  - 代表選択・source/facet/n_vac/n_adの付与は、02_dedup/output/*_groups.csvの
    representativeパス（{facet}_{sym|asym}/...を含む）と、01_enumerate/output/
    enumerate_ledger.csv（filename, facet, mode, n_vac, n_ad, n_atoms）を
    03_relax/output/relax_summary.csv 経由でjoinして復元する（旧gamma_labels.csv相当は
    本パイプラインに存在しないため、来歴を辿れる形で再構成）

処理フロー（main）:
  Step 1: post-relax dedup（SM: sm_presets.dedup_postrelax, facet×N原子数で層別）
  Step 2: 生成単位切り出し（D8: z昇順に dataset.cut_remove_bottom 原子を削除）
  Step 3: surfaceラベル（D2: 幾何ベース, z-gap層クラスタリング）
  Step 4: EPAラベル（切り出し単位のMACE SP -> EPA = E_SP / N, N∈[16,20]）
  Step 5: split（source×facet×EPA三分位で層化, seed=dataset.split.seed, ratio=dataset.split.ratio）

出力: 04_dataset/output/dataset.csv, 04_dataset/output/sigma_train.json,
      04_dataset/output/postrelax_groups.csv, 04_dataset/output/cut/*.cif

使い方:
  python build_dataset.py --config <pipeline.yaml> [--device cuda|cpu]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ase.io import read as ase_read
from ase.io import write as ase_write

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PAD = 12.0  # post-relax dedup用の真空正規化パディング[A]（旧post_relax_dedup.py踏襲）


# --------------------------------------------------------------------------
# config / io helpers
# --------------------------------------------------------------------------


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


def load_mace_calc(config: dict[str, Any], device: str):
    from mace.calculators import mace_mp

    mace_cfg = config["external"]["mace_model"]
    model = resolve_mace_model(mace_cfg)
    return mace_mp(model=model, device=device, default_dtype="float64", head=mace_cfg["head"])


# --------------------------------------------------------------------------
# provenance join: 03_relax converged set -> facet/source/n_vac/n_ad
# --------------------------------------------------------------------------


def load_relax_summary() -> dict[str, dict[str, str]]:
    """03_relax/output/relax_summary.csv を relaxed_cif パス -> row の辞書にする。
    converged=='True' の行のみ（下流は converged/ のみ参照, W4)。
    """
    summary_path = PROJECT_ROOT / "03_relax" / "output" / "relax_summary.csv"
    if not summary_path.exists():
        sys.exit(f"ERROR: {summary_path} not found. Run Stage 3 first.")
    rows: dict[str, dict[str, str]] = {}
    with open(summary_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("converged") == "True" and row.get("relaxed_cif"):
                rows[row["relaxed_cif"]] = row
    return rows


def load_enumerate_ledger() -> dict[str, dict[str, str]]:
    """01_enumerate/output/enumerate_ledger.csv を filename(stem) -> row の辞書にする。"""
    ledger_path = PROJECT_ROOT / "01_enumerate" / "output" / "enumerate_ledger.csv"
    if not ledger_path.exists():
        sys.exit(f"ERROR: {ledger_path} not found. Run Stage 1 first.")
    rows: dict[str, dict[str, str]] = {}
    with open(ledger_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[Path(row["filename"]).stem] = row
    return rows


def infer_source(src_path: str) -> str:
    """02_dedup代表のsrcパス（.../01_enumerate/output/{facet}_{sym|asym}/...）から
    source(sym/asym)を復元する。
    """
    for part in Path(src_path).parts:
        if part.endswith("_sym"):
            return "sym"
        if part.endswith("_asym"):
            return "asym"
    return "unknown"


def build_provenance_index() -> list[dict[str, Any]]:
    """03_relax収束構造それぞれについて、facet/source/n_vac/n_ad/material_id/energy_eVを
    relax_summary.csv(src=02_dedup代表パス) + enumerate_ledger.csv 経由で復元する。
    """
    relax_rows = load_relax_summary()
    ledger = load_enumerate_ledger()

    entries: list[dict[str, Any]] = []
    n_ledger_miss = 0
    for relaxed_cif, row in relax_rows.items():
        src = row["src"]  # 02_dedup representative path (= original enumerate CIF)
        stem = Path(src).stem
        source = infer_source(src)
        ledger_row = ledger.get(stem)
        if ledger_row is None:
            n_ledger_miss += 1
            continue
        entries.append(
            {
                "material_id": stem,
                "facet": ledger_row["facet"],
                "source": source,
                "n_vac": ledger_row["n_vac"],
                "n_ad": ledger_row["n_ad"],
                "relaxed_cif": relaxed_cif,
                "energy_eV": float(row["energy_eV"]),
            }
        )
    if n_ledger_miss:
        print(f"  WARNING: {n_ledger_miss} relaxed structures had no enumerate_ledger match (skipped)")
    return entries


# --------------------------------------------------------------------------
# Step 1: post-relax dedup
# --------------------------------------------------------------------------


def vac_normalize(atoms):
    """真空正規化: c を 原子z厚+PAD に縮小し、スラブを中央に再センター（旧post_relax_dedup.py踏襲）。"""
    a = atoms.copy()
    z = a.positions[:, 2]
    thick = z.max() - z.min()
    cnew = thick + PAD
    cell = a.cell.array.copy()
    cell[2] = [0.0, 0.0, cnew]
    a.set_cell(cell, scale_atoms=False)
    a.positions[:, 2] -= z.min() - PAD / 2.0
    return a


def step1_postrelax_dedup(
    entries: list[dict[str, Any]], sm_cfg: dict[str, Any], out_dir: Path
) -> list[dict[str, Any]]:
    """facet×N原子数で層別してSMマッチング。各クラスタ代表=energy最小。
    group台帳を postrelax_groups.csv に書き出し、代表entryのリストを返す。
    """
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.ase import AseAtomsAdaptor

    SM = StructureMatcher(
        ltol=sm_cfg["ltol"], stol=sm_cfg["stol"], angle_tol=sm_cfg["angle_tol"],
        primitive_cell=False, scale=sm_cfg["scale"], attempt_supercell=False,
    )

    # facet x N原子数で層別（入力Nは緩和で変化しない=61-65のいずれか）
    strata: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        natom = len(ase_read(e["relaxed_cif"]))
        e["_natom"] = natom
        strata[(e["facet"], natom)].append(e)

    group_rows = []
    representatives: list[dict[str, Any]] = []
    for (facet, natom), members in sorted(strata.items()):
        structs = []
        for m in members:
            at = vac_normalize(ase_read(m["relaxed_cif"]))
            structs.append(AseAtomsAdaptor.get_structure(at))

        clusters: list[dict[str, Any]] = []
        for i, s in enumerate(structs):
            placed = False
            for cl in clusters:
                if SM.fit(structs[cl["rep_i"]], s):
                    cl["members"].append(i)
                    placed = True
                    break
            if not placed:
                clusters.append({"rep_i": i, "members": [i]})

        for gid, cl in enumerate(clusters):
            mids = [members[i]["material_id"] for i in cl["members"]]
            rep_i = min(cl["members"], key=lambda i: members[i]["energy_eV"])
            rep_mid = members[rep_i]["material_id"]
            for mid in mids:
                group_rows.append(
                    {"facet": facet, "natom": natom, "group_id": f"{facet}_{natom}_{gid}", "representative": rep_mid, "member": mid}
                )
            representatives.append(members[rep_i])

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "postrelax_groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["facet", "natom", "group_id", "representative", "member"])
        w.writeheader()
        w.writerows(group_rows)

    print(f"Step 1 post-relax dedup: {len(entries)} -> {len(representatives)} representatives")
    return representatives


# --------------------------------------------------------------------------
# Step 2: cut (D8: z-ascending remove-bottom-N)
# --------------------------------------------------------------------------


def step2_cut(entries: list[dict[str, Any]], n_remove_bottom: int, out_dir: Path) -> list[dict[str, Any]]:
    """緩和済み構造からz昇順に n_remove_bottom 原子を削除し、生成単位を切り出す（D8）。
    assert 入力N∈[61,65]、残N=N-n_remove_bottom∈[16,20]。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cut_entries = []
    for e in entries:
        a = ase_read(e["relaxed_cif"])
        n_in = len(a)
        assert 61 <= n_in <= 65, f"{e['relaxed_cif']}: input N={n_in} out of [61,65]"
        z = a.get_positions()[:, 2]
        order = np.argsort(z)  # z昇順
        keep_idx = order[n_remove_bottom:]  # 下位n_remove_bottom削除 -> 残りを保持
        cut = a[keep_idx]
        n_out = len(cut)
        assert 16 <= n_out <= 20, (
            f"{e['relaxed_cif']}: cut N={n_out} out of [16,20] "
            f"(input N={n_in}, removed={n_remove_bottom})"
        )
        out_cif = out_dir / f"{e['material_id']}_cut.cif"
        ase_write(out_cif, cut)
        e = dict(e)
        e["cut_cif"] = str(out_cif)
        e["n_atoms"] = n_out
        cut_entries.append(e)
    print(f"Step 2 cut (remove_bottom={n_remove_bottom}): {len(cut_entries)} structures")
    return cut_entries


# --------------------------------------------------------------------------
# Step 3: surface label (D2: geometric layer clustering)
# --------------------------------------------------------------------------


def geometric_surface_label(cut_cif_path: str, z_gap_A: float) -> list[bool]:
    """切り出し後の構造に幾何ベースのsurfaceラベルを付与する。

    定義（2026-08-08 ユーザー確定, docs/design/05_stage4_surface_label_fix.md §2-6）:
      アドアトム + 最表面原子層 = True / バルク側の原子層 = False
      切り出し単位は「2原子層 - 空孔 + アドアトム」なので、
      「z最下層のみ False、それ以外すべて True」と等価。

    層分割は **Cartesian z（Å）の絶対 gap** で行う。fractional を使うと、
    切り出し構造が元スラブのセル（c=28.4-36.6 A）を保持するため実効閾値が
    構造ごとに 1.42-1.83 A で揺れ、Pt の層間距離の帯に食い込む（§2-5 欠陥A）。
    """
    from pymatgen.core import Structure

    struct = Structure.from_file(cut_cif_path)
    n = len(struct)
    cart_z = np.array([site.coords[2] for site in struct])   # ★ frac_coords ではなく coords

    order = np.argsort(cart_z)
    sorted_z = cart_z[order]
    gaps = np.diff(sorted_z)

    above = np.where(gaps > z_gap_A)[0]
    if len(above) == 0:
        raise ValueError(
            f"{cut_cif_path}: no layer separation found "
            f"(max adjacent z-gap={gaps.max():.4f} A <= threshold={z_gap_A} A). "
            f"N={n}. 層が1つに潰れている＝閾値かデータのどちらかが異常。"
        )
    n_bottom = int(above[0]) + 1          # 下から数えて最初の切れ目まで = バルク側の層

    surface = np.ones(n, dtype=bool)
    for sorted_pos in range(n_bottom):
        surface[order[sorted_pos]] = False
    return surface.tolist()


def step3_surface_label(entries: list[dict[str, Any]], z_gap_A: float) -> list[dict[str, Any]]:
    n_bottom_hist: dict[int, int] = {}
    for e in entries:
        surf = geometric_surface_label(e["cut_cif"], z_gap_A)
        e["surface"] = surf
        nb = len(surf) - sum(surf)
        n_bottom_hist[nb] = n_bottom_hist.get(nb, 0) + 1
    print(f"Step 3 surface label (geometric, |dz|>{z_gap_A} A, bottom-layer=False): {len(entries)} structures")
    print(f"  bottom-layer size histogram: {dict(sorted(n_bottom_hist.items()))}")
    for nb, cnt in sorted(n_bottom_hist.items()):
        if nb != 9:
            print(f"  NOTE: {cnt} structure(s) have bottom layer of {nb} atoms (expected 9) "
                  f"- 層をまたいだ原子移動の可能性。記録のみ、停止しない")
    return entries


# --------------------------------------------------------------------------
# Step 4: EPA label
# --------------------------------------------------------------------------


def step4_epa_label(entries: list[dict[str, Any]], calc) -> list[dict[str, Any]]:
    """切り出し単位のMACE SP -> EPA = E_SP / N。assert N∈[16,20]（W5解消）。"""
    for e in entries:
        a = ase_read(e["cut_cif"])
        n = len(a)
        assert 16 <= n <= 20, f"{e['cut_cif']}: N={n} out of [16,20]"
        assert n == e["n_atoms"], f"{e['cut_cif']}: N mismatch {n} != {e['n_atoms']}"
        a.calc = calc
        e_sp = float(a.get_potential_energy())
        e["sp_energy_eV"] = e_sp
        e["epa_eV"] = e_sp / n
    print(f"Step 4 EPA label: {len(entries)} structures")
    return entries


# --------------------------------------------------------------------------
# Step 5: split (D9: source x facet x EPA tercile stratification)
# --------------------------------------------------------------------------


def step5_split(entries: list[dict[str, Any]], split_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """source(sym/asym) x facet x EPA三分位で層化し、train/val/testに割り当てる。
    比率・seedは pipeline.yaml の dataset.split から注入。
    """
    import random

    seed = split_cfg["seed"]
    ratio = split_cfg["ratio"]

    by_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_group[(e["source"], e["facet"])].append(e)

    strata: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for (src, fac), rs in by_group.items():
        epa_vals = np.array([r["epa_eV"] for r in rs])
        if len(rs) >= 3:
            q1, q2 = np.quantile(epa_vals, [1 / 3, 2 / 3])
        else:
            q1 = q2 = epa_vals.max()
        for r in rs:
            v = r["epa_eV"]
            t = 0 if v <= q1 else (1 if v <= q2 else 2)
            strata[(src, fac, t)].append(r)

    rng = random.Random(seed)
    for key in sorted(strata.keys()):
        rs = strata[key][:]
        rng.shuffle(rs)
        n = len(rs)
        n_train = round(n * ratio[0])
        n_val = round(n * ratio[1])
        for i, r in enumerate(rs):
            if i < n_train:
                r["split"] = "train"
            elif i < n_train + n_val:
                r["split"] = "val"
            else:
                r["split"] = "test"

    n_train = sum(1 for e in entries if e["split"] == "train")
    n_val = sum(1 for e in entries if e["split"] == "val")
    n_test = sum(1 for e in entries if e["split"] == "test")
    print(f"Step 5 split: train={n_train} val={n_val} test={n_test} (total={len(entries)})")
    return entries


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4: dataset construction")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    config = load_config(args.config)
    sm_cfg = config["sm_presets"]["dedup_postrelax"]
    dataset_cfg = config["dataset"]
    n_remove_bottom = dataset_cfg["cut_remove_bottom"]
    z_gap_A = dataset_cfg["surface_z_gap_A"]     # ← KeyError で止める。.get(..., 0.5) にしないこと

    out_dir = PROJECT_ROOT / "04_dataset" / "output"
    cut_dir = out_dir / "cut"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Provenance join: 03_relax converged set -> facet/source/n_vac/n_ad
    entries = build_provenance_index()
    if not entries:
        sys.exit("ERROR: no provenance entries built (check Stage 1/2/3 outputs)")
    print(f"Loaded {len(entries)} converged structures with provenance")

    # Step 1: post-relax dedup
    entries = step1_postrelax_dedup(entries, sm_cfg, out_dir)

    # Step 2: cut (D8)
    entries = step2_cut(entries, n_remove_bottom, cut_dir)

    # Step 3: surface label (D2)
    entries = step3_surface_label(entries, z_gap_A)

    # Step 4: EPA label
    calc = load_mace_calc(config, args.device)
    entries = step4_epa_label(entries, calc)

    # Step 5: split (D9)
    entries = step5_split(entries, dataset_cfg["split"])

    # --- outputs ---
    dataset_csv = out_dir / "dataset.csv"
    fieldnames = [
        "material_id", "facet", "source", "n_vac", "n_ad", "n_atoms",
        "epa_eV", "surface", "split", "cut_cif",
    ]
    with open(dataset_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for e in entries:
            w.writerow(
                {
                    "material_id": e["material_id"],
                    "facet": e["facet"],
                    "source": e["source"],
                    "n_vac": e["n_vac"],
                    "n_ad": e["n_ad"],
                    "n_atoms": e["n_atoms"],
                    "epa_eV": f"{e['epa_eV']:.6f}",
                    "surface": json.dumps(e["surface"]),
                    "split": e["split"],
                    "cut_cif": e["cut_cif"],
                }
            )
    print(f"-> {dataset_csv} ({len(entries)} rows)")

    epa_values = np.array([e["epa_eV"] for e in entries])
    train_epa = np.array([e["epa_eV"] for e in entries if e["split"] == "train"])
    sigma_train = {
        "sigma_train_eV": float(train_epa.std(ddof=0)),
        "ddof": 0,
        "population": "train split EPA values",
        "n_train": int(len(train_epa)),
        "mean_all_eV": float(epa_values.mean()),
        "std_all_eV": float(epa_values.std(ddof=0)),
        "n_all": int(len(epa_values)),
    }
    sigma_path = out_dir / "sigma_train.json"
    with open(sigma_path, "w", encoding="utf-8") as f:
        json.dump(sigma_train, f, indent=2)
    print(f"-> {sigma_path} (sigma_train={sigma_train['sigma_train_eV']:.4f} eV)")

    dataset_id = f"ds-{__import__('datetime').date.today().strftime('%Y%m%d')}-N{len(entries)}"
    print(f"dataset_id (for registry, not auto-written): {dataset_id}")
    print("Stage 4 complete.")


if __name__ == "__main__":
    main()
