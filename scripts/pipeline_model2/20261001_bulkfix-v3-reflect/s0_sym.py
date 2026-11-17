#!/usr/bin/env python
"""設計図71 §3-1 段S0: 清浄な上下対称スラブ（7 層 56 原子）の緩和と gamma_clean_sym。

手順（設計図71 §3-1）:
  1. 足場 SRC/templates/N56.cif から FIXED 32 原子（z 昇順で下位 32）を取り、z で 4 層に分ける（許容 0.01 Å）。d=(z4-z1)/3。
  2. 第 k 層（k=5,6,7）= 第 k-2 層の xy そのまま・z に 2d を足す。-> V3/s0/sym_unrelaxed.cif（56 原子、セルは足場と同一）。
  3. 中央層（第 4 層、8 原子）を FixAtoms で固定し、残り 48 原子を MACE-MH-1（omat_pbe・float64）で BFGS 緩和（fmax 0.01、steps 1000）。
  4. 値を V3/results/constants.json に書く（式で計算。手で丸めた値を使わない）。
AC-S0-1〜4 の実測値は V3/results/s0_ac.json に書き、結果を標準出力へ出す。停止条件（AC-S0-2 不一致・AC-S0-4 で 1.5 未満）は
rc=10 で終了し、constants.json を書かない（値を変えて進めない）。

使い方（mace-mh env の python・計算ノードで）:
  python s0_sym.py --run <V3> --src <SRC>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

MU = -6.097387
K_EV2J = 16.02176634
E_ASYM_CLEAN = -319.66805          # SRC/relax/out_asym/shard_0/summary.csv:2（再読込して一致を確認する）
HEAD = "omat_pbe"
MODEL = "${PROJECT_ROOT}/MatterGen_Pt_v2/02_relax/models/mace-mh-1.model"
Z_HI_A = 22.20
LAYER_TOL = 0.01
FMAX = 0.01
STEPS = 1000


def resolve(p: str) -> str:
    for c in (p, p.replace("${NFS_MOUNT_SERVER}", "${NFS_MOUNT_LOCAL}", 1), p.replace("${NFS_MOUNT_SERVER}", "${NFS_MOUNT_HOME}", 1)):
        if Path(c).exists():
            return c
    return p


def layers_by_z(z: np.ndarray, tol: float) -> list[np.ndarray]:
    """z 昇順に並べ、隣との差が tol を超えたところで層を分ける。各層の原子 index（z 昇順）を返す。"""
    order = np.argsort(z, kind="stable")
    groups, cur = [], [order[0]]
    for i in order[1:]:
        if z[i] - z[cur[-1]] <= tol:
            cur.append(i)
        else:
            groups.append(np.array(cur))
            cur = [i]
    groups.append(np.array(cur))
    return groups


def min_dist(atoms) -> float:
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--enum-cif", default=None, help="清浄スラブ緩和前 CIF（既定: SRC/enum 配下の _v0-01_a0-01_ を1件に特定）")
    args = ap.parse_args()
    run, src = Path(resolve(args.run)), Path(resolve(args.src))
    sys.path.insert(0, str(src / "scripts"))
    import p2_common as pc  # noqa: E402  （cif_text・compute_area を再利用。バイトコードは書かない）
    from ase.io import read  # noqa: E402
    from ase.constraints import FixAtoms  # noqa: E402
    from ase.optimize import BFGS  # noqa: E402

    t0 = time.time()
    out_s0 = run / "s0"
    out_res = run / "results"
    out_s0.mkdir(parents=True, exist_ok=True)
    out_res.mkdir(parents=True, exist_ok=True)
    f_unrel, f_rel = out_s0 / "sym_unrelaxed.cif", out_s0 / "sym_relaxed.cif"
    f_const, f_ac = out_res / "constants.json", out_res / "s0_ac.json"
    for p in (f_unrel, f_rel, f_const):
        if p.exists():
            print(f"FATAL: {p} が既に存在（上書き禁止）", file=sys.stderr)
            return 2

    # ---- 足場・層構成 -------------------------------------------------------------
    scaf = read(src / "templates" / "N56.cif")
    assert len(scaf) == 56 and set(scaf.get_chemical_symbols()) == {"Pt"}
    cell = scaf.cell.array.copy()
    pos = scaf.get_positions()
    z = pos[:, 2]
    fixed_idx = np.argsort(z, kind="stable")[:32]
    fz = z[fixed_idx]
    lay = layers_by_z(fz, LAYER_TOL)
    assert len(lay) == 4 and all(len(g) == 8 for g in lay), [len(g) for g in lay]
    lay = [fixed_idx[g] for g in lay]  # 足場全体での index に直す
    zl = [float(z[g].mean()) for g in lay]
    d = (zl[3] - zl[0]) / 3.0
    spread = [float(np.ptp(z[g])) for g in lay]
    print(f"scaffold cell={cell.tolist()}")
    print(f"layers z={zl} spread={spread} d={d!r}")
    for k in range(3):
        assert abs((zl[k + 1] - zl[k]) - d) < 5e-3, f"層間隔が等間隔でない: {zl}"

    new_pos = [pos[g] for g in lay]  # 第1〜4層（足場の座標そのまま）
    for k in (4, 5, 6):  # 第5〜7層（0 始まり）= 第 k-2 層（1 始まりの k-2 = 0 始まり k-2）に 2d
        p = new_pos[k - 2].copy()
        p[:, 2] += 2.0 * d
        new_pos.append(p)
    P = np.vstack(new_pos)
    from ase import Atoms
    sym = Atoms("Pt56", positions=P, cell=cell, pbc=True)
    f_unrel.write_text(pc.cif_text(sym))
    sym_u = read(f_unrel)  # 書き出し後の読み直し（以降の計算はこの構造）

    # ---- AC-S0-1 ---------------------------------------------------------------
    zz = sym_u.get_positions()[:, 2]
    lay_all = layers_by_z(zz, LAYER_TOL)
    z_layers = [float(zz[g].mean()) for g in lay_all]
    z_top_fixed = zl[3]
    exp = [z_top_fixed + d * m for m in (1, 2, 3)]
    scaf32 = scaf[fixed_idx]
    md_scaf32 = min_dist(scaf32)
    md_sym = min_dist(sym_u)
    ac1 = dict(
        n_atoms=len(sym_u),
        cell_max_abs_diff=float(np.abs(sym_u.cell.array - cell).max()),
        n_layers=len(lay_all),
        layer_sizes=[int(len(g)) for g in lay_all],
        z_layers=z_layers,
        z5_7=z_layers[4:7],
        z5_7_expected=exp,
        z5_7_maxdev=float(max(abs(a - b) for a, b in zip(z_layers[4:7], exp))),
        min_dist_sym=md_sym,
        min_dist_scaffold_fixed32=md_scaf32,
        min_dist_diff=abs(md_sym - md_scaf32),
    )
    ac1["pass"] = bool(ac1["n_atoms"] == 56 and ac1["cell_max_abs_diff"] == 0.0 and ac1["n_layers"] == 7
                       and ac1["z5_7_maxdev"] <= 1e-4 and ac1["min_dist_diff"] < 1e-6)
    print("AC-S0-1", json.dumps(ac1))

    # ---- 清浄スラブ緩和前 CIF（列挙）-------------------------------------------------
    if args.enum_cif:
        enum_cif = Path(resolve(args.enum_cif))
    else:
        hits = sorted((src / "enum").rglob("*_v0-01_a0-01_*.cif"))
        assert len(hits) == 1, f"清浄スラブ列挙 CIF が {len(hits)} 件: {hits}"
        enum_cif = hits[0]
    print(f"enum clean cif = {enum_cif}")
    enum_atoms = read(enum_cif)

    # ---- MACE 単点・緩和 -----------------------------------------------------------
    import torch  # noqa: E402
    from mace.calculators import mace_mp  # noqa: E402

    print(f"torch={torch.__version__} cuda={torch.cuda.is_available()}"
          f" dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO'}")
    calc = mace_mp(model=resolve(MODEL), device=args.device, default_dtype="float64", head=HEAD)
    sym_u.calc = calc
    E_unrel = float(sym_u.get_potential_energy())
    enum_atoms.calc = calc
    E_enum = float(enum_atoms.get_potential_energy())
    dE = abs(E_unrel - E_enum)
    ac2 = dict(E_sym_unrelaxed=E_unrel, E_enum_clean_unrelaxed=E_enum, abs_dE=dE, enum_cif=str(enum_cif),
               enum_n_atoms=len(enum_atoms), enum_cell_c=float(enum_atoms.cell.lengths()[2]),
               **{"pass": bool(dE < 1e-3)})
    print("AC-S0-2", json.dumps(ac2))
    if not ac2["pass"]:
        f_ac.write_text(json.dumps(dict(AC_S0_1=ac1, AC_S0_2=ac2, STOP="AC-S0-2 不一致"), indent=1, ensure_ascii=False))
        print("STOP: AC-S0-2 不一致。値を変えて進めず報告する", file=sys.stderr)
        return 10

    mid = lay_all[3]
    relax = sym_u.copy()
    relax.set_constraint(FixAtoms(indices=mid))
    relax.calc = calc
    opt = BFGS(relax, logfile=None)
    opt.run(fmax=FMAX, steps=STEPS)
    f = relax.get_forces()
    free = np.ones(len(relax), bool)
    free[mid] = False
    fmax_fin = float(np.sqrt((f[free] ** 2).sum(1)).max())
    E_sym = float(relax.get_potential_energy())
    relax.set_constraint()
    f_rel.write_text(pc.cif_text(relax))

    # ---- AC-S0-3 -----------------------------------------------------------------
    p0, p1 = sym_u.get_positions(), relax.get_positions()
    disp = p1 - p0
    lay_bot, lay_top = lay_all[0], lay_all[6]
    dz_bot, dz_top = float(disp[lay_bot, 2].mean()), float(disp[lay_top, 2].mean())
    ac3 = dict(nsteps=int(opt.nsteps), fmax_final=fmax_fin, converged=bool(fmax_fin < FMAX),
               mid_layer_max_disp=float(np.abs(disp[mid]).max()),
               dz_layer1_mean=dz_bot, dz_layer7_mean=dz_top, dz_sum_abs=abs(dz_bot + dz_top),
               dz_layer_means_all=[float(disp[g, 2].mean()) for g in lay_all],
               dxy_max_all=float(np.abs(disp[:, :2]).max()),
               E_sym=E_sym, E_unrel=E_unrel, E_sym_lt_E_unrel=bool(E_sym < E_unrel))
    ac3["pass"] = bool(ac3["converged"] and ac3["mid_layer_max_disp"] == 0.0 and ac3["dz_sum_abs"] < 0.005
                       and ac3["E_sym_lt_E_unrel"] and dz_bot * dz_top < 0)
    print("AC-S0-3", json.dumps(ac3))

    # ---- 定数（式で計算。§3-0・§3-1 4.） ---------------------------------------------
    A = pc.compute_area(sym_u)
    c_ref = float(cell[2, 2])
    z_lo_frac = float(z_top_fixed / c_ref)
    z_hi_frac = float(Z_HI_A / c_ref)
    L = z_hi_frac - z_lo_frac
    # 足場の FIXED 最上面（z 昇順 32 原子の最大 z）
    fixed_top_z = float(fz.max())
    gamma_clean_sym = (E_sym - 56 * MU) / (2 * A) * K_EV2J
    gamma_unrel = (E_unrel - 56 * MU) / (2 * A) * K_EV2J
    gamma_top_asym = (E_ASYM_CLEAN - 56 * MU) / A * K_EV2J - gamma_unrel
    gamma_asym_half = (E_ASYM_CLEAN - 56 * MU) / A / 2 * K_EV2J  # AC-S0-4 の机上値 1.9697
    ac4 = dict(gamma_clean_sym=gamma_clean_sym, limit=1.9697, desk_asym_half=gamma_asym_half,
               gamma_clean_sym_lt_limit=bool(gamma_clean_sym < 1.9697), ge_1p5=bool(gamma_clean_sym >= 1.5))
    ac4["pass"] = bool(ac4["gamma_clean_sym_lt_limit"] and ac4["ge_1p5"])
    print("AC-S0-4", json.dumps(ac4))

    consts = dict(
        C_REF=c_ref, FIXED_TOP_Z_A=fixed_top_z, Z_HI_A=Z_HI_A,
        Z_LO_FRAC=z_lo_frac, Z_LO_FRAC_desk_literal=0.45514380397081866,
        Z_HI_FRAC=z_hi_frac, L=L, L_A=L * c_ref,
        MU=MU, A=A, K_EV2J=K_EV2J, E_ASYM_CLEAN=E_ASYM_CLEAN,
        layer_spacing_d=d,
        E_sym=E_sym, E_unrel=E_unrel, fmax_final=fmax_fin, nsteps=int(opt.nsteps),
        gamma_clean_sym=gamma_clean_sym, gamma_unrel=gamma_unrel, gamma_top_asym=gamma_top_asym,
        gamma_top_asym_minus_clean_sym=gamma_top_asym - gamma_clean_sym,
        model=MODEL, head=HEAD, dtype="float64", date=time.strftime("%Y-%m-%dT%H:%M:%S"),
        source="s0_sym.py（設計図71 §3-0・§3-1）。A はセルから計算した全桁（desk 値 88.603316 は丸め）",
    )
    ac4_stop = (gamma_clean_sym < 1.5)
    f_ac.write_text(json.dumps(dict(AC_S0_1=ac1, AC_S0_2=ac2, AC_S0_3=ac3, AC_S0_4=ac4), indent=1, ensure_ascii=False))
    if ac4_stop:
        print("STOP: AC-S0-4 gamma_clean_sym < 1.5。値を変えて進めず報告する", file=sys.stderr)
        return 10
    f_const.write_text(json.dumps(consts, indent=1, ensure_ascii=False))
    print("CONSTANTS", json.dumps(consts))
    allpass = ac1["pass"] and ac2["pass"] and ac3["pass"] and ac4["pass"]
    print(f"S0_DONE all_pass={allpass} sec={time.time() - t0:.1f}")
    return 0 if allpass else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(2)
