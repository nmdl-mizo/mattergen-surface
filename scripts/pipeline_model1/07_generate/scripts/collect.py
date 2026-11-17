#!/usr/bin/env python3
"""Stage 7: collect generated structures into generated_index.csv.

Reads every <gen_id>/<condition>/generated_crystals.extxyz found under
07_generate/output/<gen_id>/ and writes one row per structure to
07_generate/output/<gen_id>/generated_index.csv with the schema fixed by
design §3-3, extended by design 12 §3-2 (cif_name/sep_up/sep_down/
sep_either/need_flip_label):
    condition, epa_target, struct_idx, n_atoms, n_surface_label,
    z_span, n_bottom_layer, parse_ok, cif_name, sep_up, sep_down,
    sep_either, need_flip_label

Before aggregating each condition, also extracts that condition's
generated_crystals_cif.zip into <cond_dir>/cif/*.cif (design 12 §3-1,
`extract_cifs()`) -- Stage 7 only emits generated_crystals.extxyz and
generated_crystals_cif.zip; no loose *.cif files exist until this step
runs, which is what Stage 8/9 (08_epa_raw, 09_reconstruct) require as
input.

Does not require all 16 conditions to be present (LESSONS B3: measure
reality, don't assume completeness from config) -- gates.py's
gate_07_generate is what judges condition-set completeness (G7-1) and
exact counts (G7-2) against config/pipeline.yaml.

Also provides `surface_sep_metrics()`, the G7-5 per-structure surface-label
geometric-separation check, physically re-implemented here (not imported)
per the self-containment rule (pt-surface-model-for-paper/CLAUDE.md
"自己完結の原則" #2/#3) from the established legacy implementation
MatterGen_Pt_v2/06_evaluate/scripts/surface_label_check.py:31-51
(`analyze_frame`). gates.py's gate_07_generate imports this function from
here (mirroring the gate_02_dedup precedent of importing from
02_dedup/scripts/dedup.py) rather than duplicating the logic a third time.
`generated_index.csv`'s schema is unchanged by this (design §3-3, and the
2026-08-08 coordinator correction that added this function explicitly
left run.py/collect.py's other specs untouched) -- surface_sep_metrics is
not persisted as a CSV column here; gate_07_generate re-reads the extxyz
files directly for G7-5, exactly as the legacy script does.

Design reference: docs/design/10_stage7_generate.md §3-3, §9-1 (G7-5).

Usage:
    python collect.py --config config/pipeline.yaml
"""
from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ase.io import read as ase_read

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FIELDNAMES = [
    "condition",
    "epa_target",
    "struct_idx",
    "n_atoms",
    "n_surface_label",
    "z_span",
    "n_bottom_layer",
    "parse_ok",
    "cif_name",
    "sep_up",
    "sep_down",
    "sep_either",
    "need_flip_label",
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


def surface_sep_metrics(atoms) -> dict[str, Any] | None:
    """G7-5r / D7-A / D7-B の 1 構造あたりの surface ラベル幾何整合指標。

    physically copied (not imported) from the established legacy
    implementation MatterGen_Pt_v2/06_evaluate/scripts/surface_label_check.py
    :31-51 (`analyze_frame`), per the 2026-08-08 coordinator correction to
    docs/design/10_stage7_generate.md §9-1: an earlier, independently
    reimplemented judgment (Cartesian z, no periodic-wrap handling) measured
    57.2% on the same 2,944-structure legacy generation output the
    established script measures at 64.6% sep_rate_strict; to avoid two
    competing definitions of the same metric (LESSONS C4), this function
    reproduces the established script's exact procedure instead:
    fractional (not Cartesian) z, wrapped to the minimum image around the
    bulk-label (0) median before comparison (absorbs cut-cell vacuum-layer
    periodic wraparound; no separate "wrap" bucket is used, unlike an
    earlier draft of this design).

    2026-08-09 (design 11 §3-1): extended to the orientation-independent
    G7-5r metrics (`sep_up`/`sep_down`/`sep_either`/`min_misassign`) plus the
    D7-A/D7-B diagnostic measurements (`delta_z_ang`, `bulk_zspan_ang`,
    `cell_is_oblique`), per decision-records/2026-08-09_surface-metric-
    orientation-defect.md. `strict`/`mean_ok` are kept for backward
    compatibility; `strict` is identical to `sep_up`.

    Returns None if the `surface` array is absent, or either label (0/1)
    is entirely missing from the structure (mirrors the legacy script's
    early-return conditions).
    """
    lab = atoms.arrays.get("surface")
    if lab is None:
        return None
    lab = np.asarray(lab).astype(int)
    if (lab == 0).sum() == 0 or (lab == 1).sum() == 0:
        return None
    zf = atoms.get_scaled_positions()[:, 2]
    z0_med = np.median(zf[lab == 0])
    zc = zf - np.round(zf - z0_med)
    z0 = zc[lab == 0]
    z1 = zc[lab == 1]
    # --- 既存ここまで（変更禁止。design 11 §2-4） ---

    sep_up = bool(z0.max() < z1.min())      # 既存 strict と同一
    sep_down = bool(z1.max() < z0.min())    # 上下反転版
    sep_either = bool(sep_up or sep_down)
    assert not (sep_up and sep_down), "sep_up と sep_down の同時成立は原理的に不可能"

    # 分率 z → カルテシアン z の変換係数
    cell = atoms.get_cell()
    cz = float(cell[2][2])
    # 非直交の度合い（gates 側で件数集計するためのフラグ）
    off_axis = max(abs(float(cell[2][0])), abs(float(cell[2][1])))
    cell_is_oblique = bool(off_axis > 0.01 * abs(cz))

    # D7-B 測定量1: 群間ギャップ Δz（分離成功時のみ定義。非分離は None）
    if sep_up:
        delta_z_ang = float(z1.min() - z0.max()) * cz
    elif sep_down:
        delta_z_ang = float(z0.min() - z1.max()) * cz
    else:
        delta_z_ang = None

    # D7-B 測定量2: bulk ラベル群の z 広がり（再中心化後・カルテシアン Å）
    bulk_zspan_ang = float(z0.max() - z0.min()) * cz

    # 向き非依存の最小誤割当原子数
    # 【2026-08-09 訂正 r1】確立済み実装 scratch/2026-08-08_s1_orientation_independent_check.py
    # :11-30 の min_misassigned() と**同一手順**にする（決定記録の {1原子:66, 2原子:4, >=4:1}
    # および runs/20260809_d7b_old_reference/ の参照値の出典）。
    # 分割点 i を 0..n で全探索し、両側の誤りの合計を最小化する:
    #   up   : 0 が下・1 が上 と仮定 → (下側の 1 の数) + (上側の 0 の数)
    #   down : 1 が下・0 が上 と仮定 → (下側の 0 の数) + (上側の 1 の数)
    # ※ r0 の擬似コードは「分割点を n1 に固定し上側の bulk 数のみ数える」独自定義で、
    #   同一データに対し {1:67, 2:3} を返し既報 {1:66, 2:4} と1件食い違った。
    #   指標の正本を2つ作らないため（LESSONS C4）、確立済み実装側に統一する。
    lab_sorted = lab[np.argsort(zc)]
    n = len(lab_sorted)
    cum1 = np.concatenate([[0], np.cumsum(lab_sorted)])   # cum1[i] = [0,i) の 1 の数
    total1 = int(cum1[-1])
    total0 = n - total1
    i_arr = np.arange(n + 1)
    ones_lo = cum1
    zeros_lo = i_arr - cum1
    ones_hi = total1 - ones_lo
    zeros_hi = total0 - zeros_lo
    mis_up = int((ones_lo + zeros_hi).min())
    mis_down = int((zeros_lo + ones_hi).min())
    min_misassign = int(min(mis_up, mis_down))

    return {
        "strict": sep_up,        # 後方互換のため残す（意味は sep_up）
        "mean_ok": bool(z0.mean() < z1.mean()),
        "sep_up": sep_up,
        "sep_down": sep_down,
        "sep_either": sep_either,
        "delta_z_ang": delta_z_ang,
        "bulk_zspan_ang": bulk_zspan_ang,
        "min_misassign": min_misassign,
        "cell_is_oblique": cell_is_oblique,
    }


def extract_cifs(cond_dir: Path) -> tuple[int, Path]:
    """generated_crystals_cif.zip を <cond_dir>/cif/ へ展開し、(件数, 展開先) を返す。

    LESSONS B3: n_cif > 0 を必須ガードとする。0 件は例外にし、
    「展開した」という事実だけで成功扱いにしない。設計図12 §3-1 の擬似コードを
    そのまま実装（冪等性: 既存展開先への再展開・上書きを許容する）。
    """
    zp = cond_dir / "generated_crystals_cif.zip"
    if not zp.exists():
        raise FileNotFoundError(f"{zp} が無い（Stage 7 が完走していない可能性）")
    out_dir = cond_dir / "cif"
    out_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(zp) as zf:
        members = [n for n in zf.namelist() if n.endswith(".cif")]
        if not members:
            raise RuntimeError(f"{zp} に .cif が1件も含まれていない")
        zf.extractall(out_dir, members=members)
    n_cif = len(list(out_dir.glob("*.cif")))
    if n_cif != len(members):
        raise RuntimeError(f"展開件数不一致: zip内 {len(members)} 件 vs 展開後 {n_cif} 件")
    return n_cif, out_dir


def compute_n_bottom_layer(atoms, z_gap_A: float) -> int:
    """z 最小層の原子数。Cartesian z を昇順ソートし、隣接ギャップが z_gap_A を
    超える箇所でクラスタを区切る 1 次元クラスタリング。z_gap_A は
    config['dataset']['surface_z_gap_A']（Stage 4 で確立済みの Cartesian z
    絶対ギャップ閾値、docs/design/05_stage4_surface_label_fix.md §2-7）を
    再利用する。design §3-3 はこのフィールドの算出手順を明記していないため、
    プロジェクト既存の閾値を流用するのが実装者判断（委任報告に明記）。
    """
    z = atoms.get_positions()[:, 2]
    order = np.argsort(z)
    z_sorted = z[order]
    groups: list[list[int]] = [[int(order[0])]]
    for i in range(1, len(z_sorted)):
        if z_sorted[i] - z_sorted[i - 1] > z_gap_A:
            groups.append([])
        groups[-1].append(int(order[i]))
    return len(groups[0])


def epa_target_for_condition(cond_name: str, epa_values: list[float]) -> float | None:
    if cond_name == "uncond":
        return None
    prefix = "epa_"
    if not cond_name.startswith(prefix):
        sys.exit(f"ERROR: unrecognized condition directory name: {cond_name!r}")
    raw = cond_name[len(prefix):]
    try:
        value = float(raw)
    except ValueError:
        sys.exit(f"ERROR: could not parse epa_target from condition dir name: {cond_name!r}")
    # Sanity-check against the configured sweep (no silent fallback: an
    # on-disk directory that doesn't correspond to any configured EPA target
    # is a real discrepancy, not something to paper over).
    if not any(abs(value - e) < 1e-9 for e in epa_values):
        sys.exit(
            f"ERROR: condition dir {cond_name!r} does not match any configured "
            f"generate.epa_values entry: {epa_values}"
        )
    return value


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 7: collect generated structures")
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    args = ap.parse_args()

    cfg = load_config(args.config)

    gen_id = cfg["registry"]["gen_id"]
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null). Run 07_generate/scripts/run.py first.")

    g = cfg["generate"]
    epa_values = g["epa_values"]
    z_gap_A = cfg["dataset"]["surface_z_gap_A"]

    out_root = PROJECT_ROOT / "07_generate" / "output" / str(gen_id)
    if not out_root.exists():
        sys.exit(f"ERROR: {out_root} not found. Run 07_generate/scripts/run.py first.")

    rows: list[dict[str, Any]] = []
    n_parse_fail_structs = 0
    n_parse_fail_files = 0

    cond_dirs = sorted(p for p in out_root.iterdir() if p.is_dir())
    if not cond_dirs:
        sys.exit(f"ERROR: no condition subdirectories found under {out_root}")

    for cond_dir in cond_dirs:
        xyz_path = cond_dir / "generated_crystals.extxyz"
        if not xyz_path.exists():
            continue
        cond_name = cond_dir.name
        epa_target = epa_target_for_condition(cond_name, epa_values)

        # zip 展開（集約処理の前。design 12 §3-1）。extxyz が存在する条件（=Stage 7
        # が完走した条件）に限定して行う。collect.py は全16条件が揃っていることを
        # 要求しない（本ファイル冒頭docstring）ため、zip抽出もこの既存の寛容さに
        # 合わせ、extxyz 未着の条件ディレクトリでは呼ばない（実装者判断。
        # gen_id 完走後の実運用ではどの条件も extxyz/zip が揃って生成される
        # ため実質的な差はない）。
        n_cif, _cif_dir = extract_cifs(cond_dir)

        try:
            frames = ase_read(str(xyz_path), index=":")
        except Exception as exc:  # noqa: BLE001 - record, don't swallow (LESSONS C1)
            n_parse_fail_files += 1
            print(f"[collect.py] PARSE FAIL (whole file): {xyz_path}: {exc}", file=sys.stderr)
            rows.append({
                "condition": cond_name,
                "epa_target": epa_target,
                "struct_idx": None,
                "n_atoms": None,
                "n_surface_label": None,
                "z_span": None,
                "n_bottom_layer": None,
                "parse_ok": False,
                "cif_name": None,
                "sep_up": None,
                "sep_down": None,
                "sep_either": None,
                "need_flip_label": None,
            })
            n_parse_fail_structs += 1
            continue

        if len(frames) != n_cif:
            raise RuntimeError(
                f"[collect.py] extxyz構造数({len(frames)}) != 展開CIF件数({n_cif}) "
                f"for condition {cond_name!r} under {cond_dir}"
            )

        for struct_idx, atoms in enumerate(frames):
            n_atoms = len(atoms)
            surf = atoms.arrays.get("surface")
            n_surface_label = int(np.asarray(surf).sum()) if surf is not None else None
            z = atoms.get_positions()[:, 2]
            z_span = float(z.max() - z.min())
            n_bottom_layer = compute_n_bottom_layer(atoms, z_gap_A)

            m = surface_sep_metrics(atoms)
            if m is None:
                sep_up: Any = ""
                sep_down: Any = ""
                sep_either: Any = ""
                need_flip_label: Any = ""
            else:
                sep_up = m["sep_up"]
                sep_down = m["sep_down"]
                sep_either = m["sep_either"]
                # need_flip_label: Stage 9 の need_flip と同じ意味論（design 12 §3-2）。
                # 非分離（sep_up/sep_down がいずれも成立しない）を False に潰さない
                # (LESSONS C1)。空文字で記録する。
                if m["sep_up"]:
                    need_flip_label = False
                elif m["sep_down"]:
                    need_flip_label = True
                else:
                    need_flip_label = ""

            rows.append({
                "condition": cond_name,
                "epa_target": epa_target,
                "struct_idx": struct_idx,
                "n_atoms": n_atoms,
                "n_surface_label": n_surface_label,
                "z_span": round(z_span, 6),
                "n_bottom_layer": n_bottom_layer,
                "parse_ok": True,
                "cif_name": f"gen_{struct_idx}.cif",
                "sep_up": sep_up,
                "sep_down": sep_down,
                "sep_either": sep_either,
                "need_flip_label": need_flip_label,
            })

    index_csv = out_root / "generated_index.csv"
    with open(index_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"[collect.py] wrote {index_csv} ({len(rows)} rows)")
    print(f"[collect.py] parse failures: {n_parse_fail_structs} structure-rows "
          f"({n_parse_fail_files} whole-file failures)")
    by_cond = Counter(r["condition"] for r in rows)
    print(f"[collect.py] rows per condition: {dict(sorted(by_cond.items()))}")


if __name__ == "__main__":
    main()
