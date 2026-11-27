"""Helper module for Fig. 1 (F0): structure selection and loading, and drawing of atoms by orthographic projection.

The drawing conventions follow fig_F2_pt110_stable_candidates.py (atom radius 1.30 Å, edge gray 0.25 and line width 0.35,
atoms with low z are drawn first, raised atoms at the top have black edges). F2 is a top view; here it is a side view (the line of sight is parallel to the surface, along the column direction).
Requirements: ase, pandas, numpy, matplotlib.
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
R_ATOM = 1.30  # Å (same as F2)


# ---------------------------------------------------------------- structure selection and loading
def load_model1_training():
    """Clean surface (0 vacancies, 0 adsorbates) for each facet from the Model 1 training data (dataset.csv, split=train).
    (100) has no clean surface, so the one with the fewest defects is used. All slabs are relaxed CIFs;
    the fragment is the n_atoms atoms of the cut CIF (the n_atoms atoms with the highest z). The 45 fixed atoms = the rest."""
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
    """One entry of the Model 2 training CSV (train): 1 vacancy, 1 adsorbate (v1-01_a1-01), 56 atoms. surface_role: 0=fixed / 1=mobile."""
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
    """For each level L1..L4, the one structure (relaxed CIF) whose non-broken_post gamma_post is closest to the median of the level."""
    import pandas as pd
    df = pd.read_csv(f"{EVAL_DIR}/results/eval_samples.csv")
    picks = []
    for arm in ("L1", "L2", "L3", "L4"):
        d = df[(df.arm == arm) & (~df.broken_post.astype(bool))]
        med = float(d.gamma_post.median())
        # Ties in distance (the median of an even count is a midpoint, so two points can be equidistant) go to the smaller i (distances are rounded to 1e-9 before comparison)
        key = sorted(zip(np.round(np.abs(d.gamma_post.to_numpy(float) - med), 9), d.i.to_numpy(int)))[0]
        r = d[d.i == key[1]].iloc[0]
        f = glob.glob(f"{EVAL_DIR}/relax/{arm}/shard_*/{arm}__gen_{int(r.i)}_relaxed.cif")
        assert len(f) == 1, f
        atoms = read(f[0])
        assert len(atoms) == int(r.N)
        picks.append(dict(arm=arm, i=int(r.i), gamma_post=float(r.gamma_post), median=med, target=float(r.target),
                          n=len(atoms), path=f[0], atoms=atoms))
    return picks, df


# ---------------------------------------------------------------- orthographic projection
def project(atoms, iv=None, elev=0.0, azim=0.0, tile=True):
    """Return an array of orthographically projected (u, v, depth, idx).

    iv: cell vector taken as the line-of-sight direction (0 or 1; column direction within the surface). elev=0 gives a side view.
    elev>0 gives an oblique view (angle of looking down from above [deg]). azim is the angle by which the line of sight is rotated about the z axis [deg].
    tile=True: add images in the periodic direction and cut out a window of one period plus the images at both ends (when elev=0).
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
    """Draw proj (u,v,d) on ax with origin (x0,y0) = (min u, min v) and scale s [units/Å].
    colors: color per atom (indexed by idx). edge_special: bool per atom (black edge).
    Returns: (width, height)  [units; Å x s]"""
    umin, vmin = proj[:, 0].min() - R_ATOM, proj[:, 1].min() - R_ATOM
    dmin, dmax = proj[:, 2].min(), proj[:, 2].max()
    order = np.argsort(-proj[:, 2])  # draw from the back (large d) first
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
