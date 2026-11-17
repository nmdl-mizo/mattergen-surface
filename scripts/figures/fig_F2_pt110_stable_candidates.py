#!/usr/bin/env python3
"""Fig. F2 (double column, 178 mm): low-energy Pt(110) structures not matched to the fine-tuning structures.

(a) MLIP (MACE) vs DFT delta-gamma of the 4 conditioned-generation candidates
    (ACSIN-16 poster F2B_r4 definition: the unconditioned candidate gen_126, which matches
    a training structure, is excluded -> 4 candidates). Source: delta_gamma_dft JSON, G38-4.candidates.
(b) Top views of the pristine Pt(110) 3x3 slab and the most stable generated structure
    (DFT-relaxed CONTCARs). Outermost two layers (9 atoms each) coloured; deeper layers grey.

Run: python scripts/figures/fig_F2_pt110_stable_candidates.py  (output dir: env FIG_OUT_DIR, default ./fig_out)
No numeric values are drawn as text. Numbers used are dumped to $FIG_OUT_DIR/F2_numbers.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # paperfig.py copy (identical to ~/.claude/skills/paper-figures/assets/paperfig.py v1.1.0)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from paperfig import COL_2, OKABE_ITO, save_fig, setup_style

REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
DATA = f"{REPO}/data"
DG_JSON = f"{DATA}/model1/summary/delta_gamma_dft_gen-epasurf-s42-20260808.json"
TRACKG = f"{DATA}/model1/dft/relax_trackg"
CLEAN = f"{TRACKG}/clean_110/CONTCAR"
BEST_DIR = "cand_epa_-4.8_gen_23"
OUTDIR = os.environ.get("FIG_OUT_DIR", "fig_out")
SCRATCH = OUTDIR
MINUS = "−"

# expected (poster F2B_r4 / numbers/F2B_r4.json; DFT 3 of 4 negative; best -0.0592)
EXP_DFT = {"gen_23": -0.059250, "gen_106": -0.036490, "gen_115": -0.035419, "gen_42": 0.047134}
C_MLIP, C_DFT = OKABE_ITO[2], OKABE_ITO[5]
C_L1, C_L2, C_DEEP, C_RAISED = OKABE_ITO[6], OKABE_ITO[2], "0.82", "black"


def load_candidates():
    d = json.load(open(DG_JSON, encoding="utf-8"))
    cands = [c for c in d["G38-4"]["candidates"] if c["cond"] != "uncond"]
    assert len(cands) == 4, len(cands)
    assert all(str(c["novel"]) == "True" for c in cands)
    got = {c["id"]: c["dgamma_dft_Jm2"] for c in cands}
    assert set(got) == set(EXP_DFT) and all(abs(got[k] - v) < 5e-6 for k, v in EXP_DFT.items()), got
    assert sum(1 for v in got.values() if v < 0) == 3
    return cands


def layers(atoms):
    """Rank atoms by z: the 9 highest = surface layer (3x3 cell), next 9 = second layer, rest deeper.
    Raised atoms: layer-1 atoms > 0.5 A above the median z of layer 1."""
    z = atoms.positions[:, 2]
    order = np.argsort(-z)
    lay = np.full(len(atoms), 3)
    lay[order[:9]] = 1
    lay[order[9:18]] = 2
    zm = np.median(z[lay == 1])
    raised = (lay == 1) & (z > zm + 0.5)
    return lay, raised


def draw_top(ax, atoms, title):
    cell = atoms.cell.array
    ax_len, ay_len = cell[0, 0], cell[1, 1]
    lay, raised = layers(atoms)
    pos = atoms.positions.copy()
    pos[:, 0] %= ax_len
    pos[:, 1] %= ay_len
    z = atoms.positions[:, 2]
    r = 1.30
    for i in np.argsort(z):   # draw low z first
        col = {1: C_L1, 2: C_L2, 3: C_DEEP}[lay[i]]
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                x, y = pos[i, 0] + sx * ax_len, pos[i, 1] + sy * ay_len
                if -r - 0.1 < x < ax_len + r + 0.1 and -r - 0.1 < y < ay_len + r + 0.1:
                    ax.add_patch(Circle((x, y), r, facecolor=col, edgecolor="black" if raised[i] else "0.25",
                                        lw=1.1 if raised[i] else 0.35, zorder=2 + (lay[i] == 1) * 2 + raised[i]))
    ax.add_patch(Rectangle((0, 0), ax_len, ay_len, fill=False, edgecolor="black", lw=0.6, ls=(0, (4, 2)), zorder=10))
    ax.set_xlim(-r - 0.2, ax_len + r + 0.2)
    ax.set_ylim(-r - 0.2, ay_len + r + 0.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=8)
    return int(raised.sum())


def main():
    cands = load_candidates()
    clean = read(CLEAN)
    best = read(f"{TRACKG}/{BEST_DIR}/CONTCAR")
    assert len(clean) == 63 and len(best) == 63
    best_id = min(cands, key=lambda c: c["dgamma_dft_Jm2"])["id"]
    assert best_id == "gen_23" and BEST_DIR.endswith(best_id)

    cands_sorted = sorted(cands, key=lambda c: float(c["cond"].replace("epa_", "")))   # by target EPA
    setup_style()
    fig = plt.figure(figsize=(COL_2, COL_2 * 0.50))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15])
    a = fig.add_subplot(gs[:, 0])
    bt = fig.add_subplot(gs[0, 1])
    bb = fig.add_subplot(gs[1, 1])

    xs = np.arange(len(cands_sorted))
    mlip = np.array([c["dgamma_mace_Jm2"] for c in cands_sorted])
    dft = np.array([c["dgamma_dft_Jm2"] for c in cands_sorted])
    a.axhline(0, color="black", lw=0.7, zorder=1)
    a.axhspan(-0.14, 0, color="0.93", zorder=0)
    for x, m, d in zip(xs, mlip, dft):
        a.plot([x, x], [m, d], color="0.5", lw=0.8, zorder=2)
    a.scatter(xs, mlip, s=34, facecolor="white", edgecolor=C_MLIP, lw=1.3, zorder=4, label="MLIP (MACE)")
    a.scatter(xs, dft, s=34, color=C_DFT, zorder=5, label="DFT")
    ib = [c["id"] for c in cands_sorted].index(best_id)
    a.scatter([xs[ib]], [dft[ib]], s=120, facecolor="none", edgecolor="black", lw=0.9, zorder=6)
    a.set_xticks(xs)
    a.set_xticklabels([c["cond"].replace("epa_", "").replace("-", MINUS) for c in cands_sorted])
    a.set_xlim(-0.6, len(xs) - 0.4)
    a.set_ylim(-0.14, 0.07)
    a.set_xlabel("Target fragment EPA [eV/atom]")
    a.set_ylabel("Δγ [J/m²]")
    h, l = a.get_legend_handles_labels()
    h.append(Line2D([], [], marker="o", ls="", markersize=8, markerfacecolor="none", markeredgecolor="black",
                    markeredgewidth=0.9))
    l.append("Structure shown in (b)")
    a.legend(h, l, loc="upper left", borderaxespad=0.3, labelspacing=0.3, handletextpad=0.4)
    a.text(-0.20, 1.0, "(a)", transform=a.transAxes, fontsize=9, fontweight="bold", va="top")

    n_r0 = draw_top(bt, clean, "Pristine Pt(110)")
    n_r1 = draw_top(bb, best, "Most stable generated structure (DFT-relaxed)")
    assert n_r0 == 0 and n_r1 == 3, (n_r0, n_r1)
    bt.text(-0.08, 1.12, "(b)", transform=bt.transAxes, fontsize=9, fontweight="bold", va="top")
    leg = [Line2D([], [], marker="o", ls="", markersize=6, markerfacecolor=C_L1, markeredgecolor="0.25", label="Outermost layer"),
           Line2D([], [], marker="o", ls="", markersize=6, markerfacecolor=C_L2, markeredgecolor="0.25", label="Second layer"),
           Line2D([], [], marker="o", ls="", markersize=6, markerfacecolor=C_DEEP, markeredgecolor="0.25", label="Deeper layers"),
           Line2D([], [], marker="o", ls="", markersize=6, markerfacecolor=C_L1, markeredgecolor="black", markeredgewidth=1.1,
                  label="Raised row")]
    bt.legend(handles=leg, loc="upper left", bbox_to_anchor=(1.0, 1.0), ncol=1, borderaxespad=0.0,
              labelspacing=0.3, handletextpad=0.3)

    save_fig(fig, "F2_pt110_stable_candidates", OUTDIR)
    with open(os.path.join(SCRATCH, "F2_numbers.json"), "w", encoding="utf-8") as f:
        json.dump(dict(json=DG_JSON, clean_cif=CLEAN, best_cif=f"{TRACKG}/{BEST_DIR}/CONTCAR",
                       candidates=[{k: c[k] for k in ("rank", "id", "cond", "dgamma_mace_Jm2", "dgamma_dft_Jm2")}
                                   for c in cands],
                       n_negative_dft=int((dft < 0).sum()), best_dgamma_dft=float(dft.min()),
                       raised_atoms=dict(pristine=n_r0, best=n_r1)), f, indent=1)
    print("OK n_neg_dft", int((dft < 0).sum()), "best", dft.min(), "raised", n_r0, n_r1)


if __name__ == "__main__":
    main()
