#!/usr/bin/env python3
"""Stage 10f: 参照スラブ（清浄 3 面＋(111) 対照 2 枚）の MACE 緩和。

設計図38 §3-2（docs/design/38_delta_gamma_and_110_dft_check.md）。生成構造の Δγ_MACE が
差し引く E_ref,f（清浄スラブを Stage 10a と同じ手順で緩和したエネルギー）と、式の負の対照
（W3: ctrl_111_vac・ctrl_111_ad）を作る。GPU 必須（LESSONS D1。MACE を統括機で走らせない）。

入力: yaml `evaluate.reference_relax`（inputs / controls / out_subdir）。
出力: 10_evaluate/output/<gen_id>/<out_subdir>/（`relax/`・`topn/` の外。G10-3(b)・G10-6 の rglob
      に入らない）
        reference_relax_summary.csv  列 name,src,n_atoms,energy_eV,fmax_final,steps,converged,opt
        <name>_relaxed.cif
        ctrl_inputs/<name>_input.cif（対照の緩和前入力。完了マーカの glob に数えない別ディレクトリ）
        10f_DONE（write_done_marker・min_count=5・非再帰）

緩和は `relax_generated.relax_one`（固定原子 np.argsort(z)[:nfix]）をそのまま使い、
nfix/fmax/bfgs_steps/fire_steps/timeout は `evaluate.relax_generated` をキー参照する。
未収束が 1 件でもあれば summary は書くが完了マーカは書かず非ゼロ終了する（LESSONS C1）。

呼び出し: run.py の --substage 10f。直接実行は禁止（runner.py 経由）。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from ase import Atoms
from ase.io import read, write

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SUMMARY_FIELDNAMES = [
    "name", "src", "n_atoms", "energy_eV", "fmax_final", "steps", "converged", "opt",
]


# --- 構造の構成（純関数。MACE を呼ばない。テスト可能）-----------------------------


def z_layers(atoms: Atoms, tol_A: float) -> list[list[int]]:
    """z 昇順に原子 index を層へ分ける。隣り合う z の差が tol_A 超で新しい層。"""
    z = atoms.get_positions()[:, 2]
    order = np.argsort(z, kind="stable")
    layers: list[list[int]] = [[int(order[0])]]
    for a, b in zip(order[:-1], order[1:]):
        if z[b] - z[a] > tol_A:
            layers.append([])
        layers[-1].append(int(b))
    return layers


def build_vacancy_top_layer(atoms: Atoms, tol_A: float) -> tuple[Atoms, int]:
    """最上層（z ≥ z_max − tol_A）の原子のうち index 最小の 1 個を除く。(新構造, 除いた index)"""
    z = atoms.get_positions()[:, 2]
    top = [i for i in range(len(atoms)) if z[i] >= z.max() - tol_A]
    drop = min(top)
    keep = [i for i in range(len(atoms)) if i != drop]
    return atoms[keep], drop


def _top_layer_neighbors(
    atoms: Atoms, i0: int, top: list[int], tol_A: float
) -> list[tuple[int, tuple[int, int], np.ndarray]]:
    """最上層内で原子 i0 の最近接（距離 d_nn 付近）を、周期像（面内シフト）込みで列挙する。
    要素は (index, (s1, s2), 位置)。index・シフトの昇順。"""
    cell = atoms.cell.array
    pos = atoms.get_positions()
    cands = []
    for j in top:
        for s1 in (-1, 0, 1):
            for s2 in (-1, 0, 1):
                if j == i0 and s1 == 0 and s2 == 0:
                    continue
                p = pos[j] + s1 * cell[0] + s2 * cell[1]
                cands.append((float(np.linalg.norm(p - pos[i0])), j, (s1, s2), p))
    d_nn = min(c[0] for c in cands)
    near = [(j, s, p) for d, j, s, p in cands if abs(d - d_nn) <= tol_A / 2.0]
    near.sort(key=lambda t: (t[0], t[1]))
    return near


def build_adatom_fcc_hollow(atoms: Atoms, tol_A: float) -> tuple[Atoms, dict[str, Any]]:
    """最上層の上に fcc hollow 位置へ 1 原子を足す（設計図38 §3-2 手順1）。

    - 高さ: 最上層 z（層の平均）+ 層間隔（z クラスタ平均の差の中央値）
    - 面内位置: 最上層の隣り合う 3 原子が作る三角形のうち、直下（第 2 層＝最上層の一つ下）に原子が
      ない（＝fcc hollow。直下にあれば hcp hollow）ものの重心。最上層 index 最小の原子を頂点に含む
      三角形から選ぶ（再現性のため。三角形は (index, シフト) の昇順で最初の fcc を採る）
    戻り値の dict: 選んだ三角形の頂点 index（シフト付き）・高さ・重心など（ログ用）。
    """
    layers = z_layers(atoms, tol_A)
    if len(layers) < 3:
        raise ValueError(f"adatom: need >=3 z layers, got {len(layers)}")
    z = atoms.get_positions()[:, 2]
    pos = atoms.get_positions()
    cell = atoms.cell.array
    layer_z = [float(np.mean(z[l])) for l in layers]
    spacing = float(np.median(np.diff(layer_z)))
    top, second = layers[-1], layers[-2]
    i0 = min(top)
    near = _top_layer_neighbors(atoms, i0, top, tol_A)

    def _has_atom_below(c_xy: np.ndarray) -> bool:
        for j in second:
            for s1 in (-1, 0, 1):
                for s2 in (-1, 0, 1):
                    p = pos[j, :2] + s1 * cell[0, :2] + s2 * cell[1, :2]
                    if np.linalg.norm(p - c_xy) < tol_A:
                        return True
        return False

    chosen = None
    d_pair_ref = np.linalg.norm(near[0][2] - pos[i0])
    for a in range(len(near)):
        for b in range(a + 1, len(near)):
            dab = float(np.linalg.norm(near[a][2] - near[b][2]))
            if abs(dab - d_pair_ref) > tol_A / 2.0:
                continue
            centroid = (pos[i0] + near[a][2] + near[b][2]) / 3.0
            if not _has_atom_below(centroid[:2]):
                chosen = (near[a], near[b], centroid)
                break
        if chosen:
            break
    if chosen is None:
        raise ValueError("adatom: no fcc hollow triangle found at the top layer")
    (ja, sa, _), (jb, sb, _), centroid = chosen
    new_pos = np.array([centroid[0], centroid[1], layer_z[-1] + spacing])
    out = atoms.copy()
    out += Atoms("Pt", positions=[new_pos])
    info = {
        "triangle_vertices": [(i0, (0, 0)), (ja, sa), (jb, sb)],
        "z_top_layer": layer_z[-1], "layer_spacing": spacing,
        "position": [float(x) for x in new_pos],
    }
    return out, info


CONTROL_BUILDERS: dict[str, Callable[..., tuple[Atoms, Any]]] = {
    "vacancy_top_layer": build_vacancy_top_layer,
    "adatom_fcc_hollow": build_adatom_fcc_hollow,
}


# --- 実行 -----------------------------------------------------------------------


def _require(config: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")
    ev = config.get("evaluate", {})
    rr = ev.get("reference_relax")
    if rr is None or not all(k in rr for k in ("inputs", "controls", "out_subdir")):
        sys.exit("ERROR: config.evaluate.reference_relax missing key(s) (inputs/controls/out_subdir)")
    rg = ev.get("relax_generated")
    need = ["nfix", "fmax", "bfgs_steps", "fire_steps", "per_structure_timeout_sec", "device"]
    if rg is None or any(k not in rg for k in need):
        sys.exit(f"ERROR: config.evaluate.relax_generated missing key(s) among {need}")
    return gen_id, rr, rg


def relax_all(
    config: dict[str, Any], calc: Any, out_dir: Path, project_root: Path = PROJECT_ROOT
) -> list[dict[str, Any]]:
    """参照 3 枚＋対照 2 枚を緩和して out_dir へ書く（MACE ロード・VRAM 検査は呼び出し側）。
    summary CSV と relaxed CIF を書き、行のリストを返す。"""
    import relax_generated

    _, rr, rg = _require(config)
    nfix, fmax = rg["nfix"], rg["fmax"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ctrl_dir = out_dir / "ctrl_inputs"
    ctrl_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, str]] = []  # (name, src_cif)
    for name, rel in rr["inputs"].items():
        src = project_root / rel
        if not src.exists():
            sys.exit(f"ERROR: reference input not found: {src}")
        jobs.append((name, str(src)))

    tol = rr["controls"]["layer_tol_A"]
    for name, spec in rr["controls"].items():
        if name == "layer_tol_A":
            continue
        base = spec["base"]
        if base not in rr["inputs"]:
            sys.exit(f"ERROR: control {name}: base {base!r} is not in reference_relax.inputs")
        builder = CONTROL_BUILDERS.get(spec["kind"])
        if builder is None:
            sys.exit(f"ERROR: control {name}: unknown kind {spec['kind']!r} (known: {sorted(CONTROL_BUILDERS)})")
        new_atoms, info = builder(read(str(project_root / rr["inputs"][base])), tol)
        print(f"[10f] control {name}: kind={spec['kind']} info={info}")
        dest = ctrl_dir / f"{name}_input.cif"
        write(str(dest), new_atoms)
        jobs.append((name, str(dest)))

    rows: list[dict[str, Any]] = []
    for name, src in jobs:
        res = relax_generated.relax_one(
            src, calc, nfix, fmax, rg["bfgs_steps"], rg["fire_steps"], rg["per_structure_timeout_sec"]
        )
        relaxed = out_dir / f"{name}_relaxed.cif"
        write(str(relaxed), res["atoms"])
        rows.append({
            "name": name, "src": src, "n_atoms": len(res["atoms"]),
            "energy_eV": repr(res["energy_eV"]), "fmax_final": repr(res["fmax_final"]),
            "steps": res["steps"], "converged": res["converged"], "opt": res["opt"],
        })
        print(f"[10f] {name}: N={len(res['atoms'])} E={res['energy_eV']:.6f} fmax={res['fmax_final']:.4f} conv={res['converged']}")

    with open(out_dir / "reference_relax_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
        w.writeheader()
        w.writerows(rows)
    return rows


def finalize(rows: list[dict[str, Any]], out_dir: Path) -> None:
    """未収束が 1 件でもあれば非ゼロ終了（完了マーカは書かない・LESSONS C1）。全収束なら
    write_done_marker（非再帰の既定・min_count=5。設計図37）。"""
    import runner_guards_local as guards

    bad = [r["name"] for r in rows if not r["converged"]]
    if bad:
        sys.exit(f"ERROR: 10f: unconverged reference relaxation(s): {bad} (no done marker; LESSONS C1)")
    guards.write_done_marker(dir=str(out_dir), glob="*_relaxed.cif", min_count=5, marker="10f_DONE")
    print(f"[10f] DONE {len(rows)} structures -> {out_dir}")


def run(config: dict[str, Any]) -> None:
    import relax_generated
    import runner_guards_local as guards

    gen_id, rr, rg = _require(config)
    out_dir = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / rr["out_subdir"]

    # LESSONS B4(1)/D6: 開始直前に物理 VRAM 空きを確認（10a と同じ閾値）
    guards.vram_precheck(min_free_gib=relax_generated.VRAM_MIN_FREE_GIB)
    calc = relax_generated.load_calc(config, rg["device"])

    rows = relax_all(config, calc, out_dir)
    finalize(rows, out_dir)
