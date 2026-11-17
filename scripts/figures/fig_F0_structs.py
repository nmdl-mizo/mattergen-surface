"""Fig. 1 (F0) 用の補助モジュール: 構造の選定・読込と、正射影による原子の描画。

描画規約は fig_F2_pt110_stable_candidates.py に合わせる（原子半径 1.30 Å、縁 0.25 灰・線幅 0.35、
z の低い原子を先に描く、上端の持ち上がり原子は黒縁）。F2 は上面図、ここでは側面図（視線は表面に平行で列方向）。
実行環境: ase, pandas, numpy, matplotlib が必要。
"""
import glob
import os
from pathlib import Path

import numpy as np
from ase.io import read
from matplotlib.patches import Circle

REPO = Path(__file__).resolve().parents[2]
DATA = str(REPO / "data")
DS_CSV = f"{DATA}/model1/training/dataset.csv"
CUT_DIR = f"{DATA}/model1/training/cut"
RELAXED_DIR = f"{DATA}/model1/training/relaxed_examples"
GEN23 = f"{DATA}/model1/dft/relax_trackg/cand_epa_-4.8_gen_23/CONTCAR"
TRAIN_CSV = f"{DATA}/model2/training/train.csv"
EVAL_DIR = f"{DATA}/model2/eval_seed42"
R_ATOM = 1.30  # Å（F2 と同じ）


# ---------------------------------------------------------------- 構造の選定・読込
def load_model1_training():
    """Model 1 学習データ（dataset.csv, split=train）から各面方位の清浄面（空孔 0・吸着 0）。
    (100) には清浄面が無いので欠陥数最小のもの。全スラブは 03_relax の緩和済み CIF、
    断片は cut CIF の原子数 n_atoms（上位 z の n_atoms 原子）。固定 45 原子 = 残り。"""
    import csv
    rows = list(csv.DictReader(open(DS_CSV)))
    out, info = {}, []
    for facet in ("111", "100", "110"):
        cand = [r for r in rows if r["facet"] == facet and r["split"] == "train"]
        dmin = min(int(r["n_vac"]) + int(r["n_ad"]) for r in cand)
        pick = [r for r in cand if int(r["n_vac"]) + int(r["n_ad"]) == dmin]
        pick.sort(key=lambda r: r["material_id"])
        r = pick[0]
        full = read(f"{RELAXED_DIR}/{r['material_id']}_relaxed.cif")
        cut = read(f"{CUT_DIR}/{r['material_id']}_cut.cif")
        n_frag = int(r["n_atoms"])
        assert len(cut) == n_frag
        order = np.argsort(full.positions[:, 2])
        frag_idx = order[-n_frag:]
        assert np.allclose(np.sort(full.positions[frag_idx, 2]), np.sort(cut.positions[:, 2]), atol=1e-3)
        is_frag = np.zeros(len(full), bool)
        is_frag[frag_idx] = True
        assert (~is_frag).sum() == 45, (facet, (~is_frag).sum())
        out[facet] = (full, is_frag)
        info.append((facet, r["material_id"], int(r["n_vac"]), int(r["n_ad"]), len(full), n_frag, len(pick)))
    return out, info


def load_gen23():
    atoms = read(GEN23)
    assert len(atoms) == 63
    return atoms


def load_model2_training_example():
    """Model 2 学習 CSV(train)の 1 件: 空孔 1・吸着 1（v1-01_a1-01）の 56 原子。surface_role: 0=固定 / 1=可動。"""
    import ast
    import io

    import pandas as pd
    t = pd.read_csv(TRAIN_CSV)
    mid = "asym__Pt_110_1x1_mace_2x4x1_v1-01_a1-01_Pt"
    row = t[t.material_id == mid]
    assert len(row) == 1
    row = row.iloc[0]
    atoms = read(io.StringIO(row["cif"]), format="cif")
    role = np.array(ast.literal_eval(row["surface_role"]))
    assert len(atoms) == len(role) == 56 and (role == 0).sum() == 32
    return mid, atoms, role.astype(bool)


def load_eval_levels():
    """L1..L4 各水準から、非 broken_post の γ_post が水準の中央値に最も近い 1 構造（緩和後 CIF）。"""
    import pandas as pd
    df = pd.read_csv(f"{EVAL_DIR}/results/eval_samples.csv")
    picks = []
    for arm in ("L1", "L2", "L3", "L4"):
        d = df[(df.arm == arm) & (~df.broken_post.astype(bool))]
        med = float(d.gamma_post.median())
        # 同距離（偶数件の中央値は中点なので上下の 2 点が同距離になりうる）は i の小さい方（距離は 1e-9 で丸めて比較）
        key = sorted(zip(np.round(np.abs(d.gamma_post.to_numpy(float) - med), 9), d.i.to_numpy(int)))[0]
        r = d[d.i == key[1]].iloc[0]
        f = glob.glob(f"{EVAL_DIR}/relax/{arm}/shard_*/{arm}__gen_{int(r.i)}_relaxed.cif")
        assert len(f) == 1, f
        atoms = read(f[0])
        assert len(atoms) == int(r.N)
        picks.append(dict(arm=arm, i=int(r.i), gamma_post=float(r.gamma_post), median=med, target=float(r.target),
                          n=len(atoms), path=f[0], atoms=atoms))
    return picks, df


# ---------------------------------------------------------------- 正射影
def project(atoms, iv=None, elev=0.0, azim=0.0, tile=True):
    """正射影した (u, v, depth, idx) の配列を返す。

    iv: 視線方向に取るセルベクトル（0 か 1。表面内の列方向）。elev=0 なら側面図。
    elev>0 は斜視（上から見下ろす角度 [deg]）。azim は視線を z 軸まわりに回す角度 [deg]。
    tile=True: 周期方向の像を加えて、1 周期＋両端の像の窓に切り出す（elev=0 のとき）。
    """
    cell = atoms.cell.array
    pos = atoms.get_positions()
    ev = cell[iv] / np.linalg.norm(cell[iv])
    th = np.deg2rad(azim)
    rot = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    ev = rot @ ev
    z = np.array([0.0, 0.0, 1.0])
    right = np.cross(ev, z)
    right /= np.linalg.norm(right)
    el = np.deg2rad(elev)
    dvec = np.cos(el) * ev - np.sin(el) * z
    up = np.cos(el) * z + np.sin(el) * ev
    idx = np.arange(len(atoms))
    if tile:
        frac = atoms.get_scaled_positions(wrap=True)
        pos = frac @ cell
        other = cell[1 - iv]
        W = abs(other @ right)
        u0 = pos @ right
        lo = u0.min()
        P, I = [], []
        for k in (-1, 0, 1):
            p = pos + k * other
            u = p @ right
            m = (u >= lo - R_ATOM - 1e-6) & (u <= lo + W + R_ATOM + 1e-6)
            P.append(p[m])
            I.append(idx[m])
        pos = np.vstack(P)
        idx = np.concatenate(I)
    u = pos @ right
    v = pos @ up
    d = pos @ dvec
    return np.column_stack([u, v, d]), idx


def draw_atoms(ax, proj, idx, colors, s, x0, y0, edge_special=None, shade=0.0):
    """proj の (u,v,d) を原点 (x0,y0)＝(u 最小, v 最小) 基準・縮尺 s [units/Å] で ax に描く。
    colors: 原子ごとの色（idx で引く）。edge_special: 原子ごとの bool（黒縁）。
    戻り値: (幅, 高さ)  [units。Å × s]"""
    umin, vmin = proj[:, 0].min() - R_ATOM, proj[:, 1].min() - R_ATOM
    dmin, dmax = proj[:, 2].min(), proj[:, 2].max()
    order = np.argsort(-proj[:, 2])  # 奥(大きい d)から先に描く
    for j in order:
        i = idx[j]
        col = colors[i]
        if shade > 0 and dmax > dmin:
            f = (proj[j, 2] - dmin) / (dmax - dmin)
            col = _blend(col, "#FFFFFF", shade * f)
        sp = bool(edge_special[i]) if edge_special is not None else False
        ax.add_patch(Circle((x0 + (proj[j, 0] - umin) * s, y0 + (proj[j, 1] - vmin) * s), R_ATOM * s,
                            facecolor=col, edgecolor="black" if sp else "0.25",
                            lw=0.7 if sp else 0.3, zorder=3))
    w = proj[:, 0].max() + R_ATOM - umin
    h = proj[:, 1].max() + R_ATOM - vmin
    return w * s, h * s


def extent(proj):
    return (proj[:, 0].max() - proj[:, 0].min() + 2 * R_ATOM, proj[:, 1].max() - proj[:, 1].min() + 2 * R_ATOM)


def _blend(c1, c2, t):
    from matplotlib.colors import to_rgb
    a, b = np.array(to_rgb(c1)), np.array(to_rgb(c2))
    return tuple(a * (1 - t) + b * t)
