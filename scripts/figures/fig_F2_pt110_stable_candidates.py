#!/usr/bin/env python3
"""Fig. F2 (double column, 178 mm): low-energy Pt(110) structures not matched to the fine-tuning structures.

(a) MLIP (MACE) vs DFT delta-gamma of the 4 conditioned-generation candidates
    (ACSIN-16 poster F2B_r4 definition: gen_126 is excluded -> 4 candidates; gen_126 is a structure from the old
    w = 2.0 unconditional generation, outside the manuscript's population. Ranks in the manuscript are ascending MLIP
    delta-gamma within the conditioned-generation structures, i.e. 1, 2, 3, 4; the "rank" key dumped below keeps the
    poster numbering 1, 2, 3, 5.) Source: delta_gamma_dft JSON, G38-4.candidates.
(b) Three VESTA side views (oblique, near the b axis; cell drawn for 3 periods along a), top to bottom: the pristine
    Pt(110) 3x3 slab, the ideal (1x3) missing-row structure, and the most stable generated structure
    (all DFT-relaxed CONTCARs); same scale, no layer colouring. The (a) frame spans from the top of the visible content of
    the top (b) image to the bottom of the visible content of the bottom (b) image (spec159 r3); the panel marks
    "(a)" and "(b)" sit at the same figure height.
    (a) also draws the ideal (1x3) DFT delta-gamma (numbers.yaml N123) as a dashed horizontal line (spec159 r2).

Inputs: below this repository: data/model1/summary/delta_gamma_dft_gen-epasurf-s42-20260808.json, data/model1/dft/relax_trackg/{clean_110,cand_epa_-4.8_gen_23}/CONTCAR and ledgers/numbers.yaml (N123).
        The three VESTA screenshots of (b) are NOT published: they are looked up below FIG_EXTRA_INPUTS (same relative path as in the authors' figures/ directory:
        vesta/F3b/screenshots/*_sc3_pptx.jpg). Without them the script prints "This input is not published. The figure is in figures/png/." and exits with a non-zero status.
Run: FIG_EXTRA_INPUTS=<directory that contains vesta/F3b/screenshots/> python scripts/figures/fig_F2_pt110_stable_candidates.py
(output directory: environment variable FIG_OUT_DIR, default ./fig_out).
No numeric values are drawn as text. Numbers used are dumped to $FIG_OUT_DIR/F2_numbers.json.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)  # paperfig.py copy (v1.1.0)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image
from scipy import ndimage
from ase.io import read
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from paperfig import COL_2, OKABE_ITO, save_fig, setup_style

VESTA_DIR = "vesta/F3b/screenshots"   # below FIG_EXTRA_INPUTS (not published)
DG_JSON = os.path.join(REPO, "data/model1/summary/delta_gamma_dft_gen-epasurf-s42-20260808.json")
TRACKG = os.path.join(REPO, "data/model1/dft/relax_trackg")
CLEAN = f"{TRACKG}/clean_110/CONTCAR"
BEST_DIR = "cand_epa_-4.8_gen_23"
# Input images for (b): VESTA exports, a direction drawn for 3 periods, all 8394 x 4712 px (spec159 r2-1)
IMG_TOP_REL = f"{VESTA_DIR}/F3b_top_pristine_Pt110_3x3_DFT-relaxed_sc3_pptx.jpg"
IMG_MID_REL = f"{VESTA_DIR}/F3b_ideal-1x3_missing-row_Pt110_3x3_DFT-relaxed_sc3_pptx.jpg"
IMG_BOTTOM_REL = f"{VESTA_DIR}/F3b_bottom_most-stable_gen23_target-4.8_DFT-relaxed_sc3_pptx.jpg"
WP_TRIALS = (2442, 3000, 3500, 4000)   # common preliminary width (px) for measure_period_px, tried in this order
NUMBERS_YAML = os.path.join(REPO, "ledgers/numbers.yaml")
# Raised-row atom centres in ORIGINAL pixel coordinates of IMG_BOTTOM (read from the screenshot, +-15 px). Empty list = no marks.
RAISED_MARKS_PX = []   # was [(695, 409), (1452, 415)]; marks dropped (user ruling 2026-11-20)
ARROW_TIP_GAP, ARROW_LEN = 45, 70   # px: arrow tip above the atom centre (atom top ~ one radius above centre), arrow length
OUTDIR = os.environ.get("FIG_OUT_DIR", "fig_out")
SCRATCH = OUTDIR
MINUS = "−"
LEGEND_LOC = "upper left"   # (a) legend position; checked by eye against points/lines (spec159 r2-4)
FIG_H_CANDIDATES = [round(0.40 + 0.05 * i, 2) for i in range(9)]   # 0.40 .. 0.80; chosen in main() (spec159 r2-2)

# expected (poster F2B_r4 / numbers/F2B_r4.json; DFT 3 of 4 negative; best -0.0592)
EXP_DFT = {"gen_23": -0.059250, "gen_106": -0.036490, "gen_115": -0.035419, "gen_42": 0.047134}
C_MLIP, C_DFT = OKABE_ITO[2], OKABE_ITO[5]
C_L1, C_L2, C_DEEP, C_RAISED = OKABE_ITO[6], OKABE_ITO[2], "0.82", "black"


def extra_input(rel):
    """Input that is not published (the original PowerPoint / VESTA files; decision of the authors). It is looked up below the directory given by the
    environment variable FIG_EXTRA_INPUTS (unset by default), with the same relative path as in the authors' figures/ directory."""
    base = os.environ.get("FIG_EXTRA_INPUTS")
    p = os.path.join(base, rel) if base else None
    if p is None or not os.path.isfile(p):
        print("This input is not published. The figure is in figures/png/.", file=sys.stderr)
        print("(expected: FIG_EXTRA_INPUTS/%s)" % rel, file=sys.stderr)
        sys.exit(1)
    return p


def load_candidates():
    d = json.load(open(DG_JSON, encoding="utf-8"))
    # drop gen_126 (old w = 2.0 unconditional generation; outside the manuscript population)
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


def to_rgb_u8(img):
    """Any imread result (float 0-1 / uint8, gray / RGB / RGBA) -> uint8 RGB (RGBA composited on white)."""
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(np.round(img * 255), 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[2] == 4:   # RGBA (PowerPoint PNG): composite on white
        al = img[..., 3:4].astype(float) / 255
        img = np.round(img[..., :3] * al + 255 * (1 - al)).astype(np.uint8)
    return img


def measure_period_px(img, white_thr=245, open_px=41, atom_r_px=70, band_h=30, lag_range=(150, 260)):
    """Period P (px) of the atoms along a, measured on the front-most (lowest) atom row.
    Atom block = bounding box of the non-white mask after a morphological opening with an open_px square
    (thin text / arrows / the small VESTA axis ball vanish; the large spheres stay), so VESTA axis widget and
    PowerPoint labels are excluded even when they touch the atoms in the column projection. Band: band_h rows
    centred atom_r_px above the block's bottom edge (~ one atom radius, i.e. through the front atoms' centres).
    Per-column mean brightness in the band -> unbiased autocorrelation of the mean-subtracted signal ->
    first local maximum with lag in lag_range, refined by a parabola. Raises if there is none.
    Returns (P, info dict)."""
    img = to_rgb_u8(img)
    mask = img.min(axis=2) < white_thr
    blob = ndimage.binary_opening(mask, structure=np.ones((open_px, open_px), bool))
    if not blob.any():
        raise ValueError("measure_period_px: no atom block found")
    cols = np.where(blob.any(axis=0))[0]
    rows = np.where(blob.any(axis=1))[0]
    c0, c1 = int(cols[0]), int(cols[-1])
    bottom = int(rows[-1])
    yc = bottom - atom_r_px
    y0, y1 = yc - band_h // 2, yc + band_h // 2
    sig = img[y0:y1, c0:c1 + 1].astype(float).mean(axis=(0, 2))
    sig = sig - sig.mean()
    n = len(sig)
    lo, hi = lag_range
    ac = np.array([np.dot(sig[:n - k], sig[k:]) / (n - k) for k in range(0, hi + 2)])
    P = None
    for k in range(lo, hi + 1):
        if ac[k] > ac[k - 1] and ac[k] >= ac[k + 1] and ac[k] > 0:
            d = ac[k - 1] - 2 * ac[k] + ac[k + 1]
            P = k + (0.5 * (ac[k - 1] - ac[k + 1]) / d if d != 0 else 0.0)
            break
    if P is None:
        raise ValueError(f"measure_period_px: no autocorrelation maximum in lags {lag_range}")
    assert 150 <= P <= 260, P
    return float(P), dict(atom_cols=(c0, c1), atom_rows=(int(rows[0]), bottom), band_rows=(y0, y1))


def rescale_img(img, factor):
    """Resize (bilinear) a uint8 RGB image by factor; pixel count changes."""
    img = to_rgb_u8(img)
    h, w = img.shape[:2]
    return np.asarray(Image.fromarray(img).resize((int(round(w * factor)), int(round(h * factor))), Image.BILINEAR))


def crop_atoms(img, white_thr=245, pad=20):
    """Crop a VESTA screenshot to the bounding box of all non-white pixels (min(RGB) < white_thr),
    which includes the VESTA axis widget and any annotation drawn later; pad px of margin on each side.
    Raises ValueError if there is no non-white pixel.
    Returns (cropped, (x0, x1, y0, y1)) with half-open pixel ranges in the original image."""
    img = to_rgb_u8(img)
    mask = img[..., :3].min(axis=2) < white_thr
    if not mask.any():
        raise ValueError("crop_atoms: no non-white pixels (blank image)")
    cols = np.where(mask.any(axis=0))[0]
    rows = np.where(mask.any(axis=1))[0]
    h, w = mask.shape
    x0, x1 = max(int(cols[0]) - pad, 0), min(int(cols[-1]) + pad + 1, w)
    y0, y1 = max(int(rows[0]) - pad, 0), min(int(rows[-1]) + pad + 1, h)
    print(f"crop_atoms: non-white bbox x=[{cols[0]},{cols[-1]}] y=[{rows[0]},{rows[-1]}] "
          f"crop x=[{x0},{x1}) y=[{y0},{y1}) size={x1 - x0}x{y1 - y0}")
    return img[y0:y1, x0:x1], (x0, x1, y0, y1)


def draw_vesta(ax, crop, W, H, title):
    """Show a cropped screenshot in pixel units (1 data unit = 1 original pixel), centred in a W x H box."""
    h, w = crop.shape[:2]
    ox, oy = (W - w) / 2, (H - h) / 2
    ax.imshow(crop, extent=(ox, ox + w, oy + h, oy), interpolation="lanczos")
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=8)
    return ox, oy


def content_rows(crop, white_thr=245, pad=20):
    """Rows (first, last) of non-white content inside a crop_atoms() output; asserts that both margins equal pad
    (crop_atoms did not clip at the image border), so that data y = oy + pad / oy + h - pad is exact (spec159 r3-1)."""
    mask = crop.min(axis=2) < white_thr
    rows = np.where(mask.any(axis=1))[0]
    r0, r1 = int(rows[0]), int(rows[-1])
    assert r0 == pad and crop.shape[0] - 1 - r1 == pad, (r0, r1, crop.shape)
    return r0, r1


def load_n123():
    """Ideal (1x3) DFT delta-gamma = numbers.yaml id N123 'value' (never hard-coded; raises if absent)."""
    d = yaml.safe_load(open(NUMBERS_YAML, encoding="utf-8"))
    hit = [n for n in d["numbers"] if n.get("id") == "N123"]
    if len(hit) != 1 or not isinstance(hit[0].get("value"), float):
        raise ValueError(f"numbers.yaml N123 not found / not a float: {hit}")
    return float(hit[0]["value"])


def prepare_images():
    """Load the three sc3 screenshots, pre-shrink them by ONE common factor (width Wp, first of WP_TRIALS for which
    measure_period_px succeeds on all three), then rescale top and middle so that P equals the bottom's (reference).
    Returns (crops dict, info dict)."""
    paths = dict(top=extra_input(IMG_TOP_REL), mid=extra_input(IMG_MID_REL), bottom=extra_input(IMG_BOTTOM_REL))
    raw = {k: plt.imread(v) for k, v in paths.items()}
    shapes = {k: tuple(v.shape) for k, v in raw.items()}
    assert len(set(shapes.values())) == 1, shapes   # r2-1: the three original sizes must agree
    h0, w0 = raw["bottom"].shape[:2]
    tried = []
    for Wp in WP_TRIALS:
        pre_fac = Wp / w0
        pre = {k: rescale_img(v, pre_fac) for k, v in raw.items()}
        try:
            meas = {k: measure_period_px(v) for k, v in pre.items()}
        except ValueError as e:
            tried.append((Wp, str(e)))
            print(f"Wp={Wp}: measure_period_px failed ({e}); trying the next Wp")
            continue
        break
    else:
        raise ValueError(f"measure_period_px failed for every Wp in {WP_TRIALS}: {tried}")
    del raw
    P = {k: meas[k][0] for k in pre}
    inf = {k: meas[k][1] for k in pre}
    fac = {k: P["bottom"] / P[k] for k in pre}
    res = {k: (pre[k] if k == "bottom" else rescale_img(pre[k], fac[k])) for k in pre}
    P2 = {k: measure_period_px(res[k])[0] for k in pre}
    rel = {k: abs(P2[k] - P["bottom"]) / P["bottom"] for k in pre}
    print(f"original size {w0}x{h0} px (all three identical); common preliminary width Wp={Wp} px "
          f"(factor {pre_fac:.6f}; earlier failures: {tried if tried else 'none'}) -> {pre['bottom'].shape[1]}x{pre['bottom'].shape[0]}")
    for k in ("top", "mid", "bottom"):
        print(f"period P (px) {k}: before={P[k]:.3f} fac={fac[k]:.5f} after={P2[k]:.3f} rel.diff vs bottom={rel[k] * 100:.3f}% ; "
              f"atom cols={inf[k]['atom_cols']} rows={inf[k]['atom_rows']} band rows={inf[k]['band_rows']}")
    for k in ("top", "mid"):
        assert rel[k] <= 0.01, (k, rel[k])
    crops, boxes = {}, {}
    for k in ("top", "mid", "bottom"):
        crops[k], boxes[k] = crop_atoms(res[k])
    return crops, dict(Wp=Wp, pre_fac=pre_fac, original_px=[int(w0), int(h0)], P=P, P2=P2, fac=fac, rel=rel,
                       boxes=boxes, paths=paths, failed_trials=tried)


def build_figure(fig_h, crops, W, H, cands_sorted, best_id, n123):
    """Whole figure at height COL_2*fig_h. Returns (fig, dict of axes). Draws once (constrained layout + aspect)."""
    fig = plt.figure(figsize=(COL_2, COL_2 * fig_h))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.15])
    a = fig.add_subplot(gs[:, 0])
    bt = fig.add_subplot(gs[0, 1])
    bm = fig.add_subplot(gs[1, 1])
    bb = fig.add_subplot(gs[2, 1])

    xs = np.arange(len(cands_sorted))
    mlip = np.array([c["dgamma_mace_Jm2"] for c in cands_sorted])
    dft = np.array([c["dgamma_dft_Jm2"] for c in cands_sorted])
    a.axhline(0, color="black", lw=0.7, zorder=1)                                  # top panel of (b): clean, d-gamma = 0
    a.axhline(n123, color="0.35", ls="--", lw=0.9, zorder=3)                       # middle panel of (b): ideal (1x3), N123
    a.axhspan(-0.14, 0, color="0.93", zorder=0)
    for x, m, d in zip(xs, mlip, dft):
        a.plot([x, x], [m, d], color="0.5", lw=0.8, zorder=2)
    a.scatter(xs, mlip, s=34, facecolor="white", edgecolor=C_MLIP, lw=1.3, zorder=4, label="MLIP")
    a.scatter(xs, dft, s=34, color=C_DFT, zorder=5, label="DFT")
    ib = [c["id"] for c in cands_sorted].index(best_id)
    a.scatter([xs[ib]], [dft[ib]], s=120, facecolor="none", edgecolor="black", lw=0.9, zorder=6)
    a.scatter([xs[ib]], [mlip[ib]], s=120, facecolor="none", edgecolor="black", lw=0.9, zorder=6)   # spec177 (prof. review C62): ring on the MLIP point of the same structure too
    a.set_xticks(xs)
    a.set_xticklabels([c["cond"].replace("epa_", "").replace("-", MINUS) for c in cands_sorted])
    a.set_xlim(-0.6, len(xs) - 0.4)
    a.set_ylim(-0.14, 0.07)
    lo, hi = a.get_ylim()
    assert lo < n123 < hi, (n123, lo, hi)
    a.set_xlabel("Target fragment EPA [eV/atom]")
    a.set_ylabel("Δγ [J/m²]")
    h, l = a.get_legend_handles_labels()
    h += [Line2D([], [], color="black", lw=0.7),
          Line2D([], [], color="0.35", ls="--", lw=0.9),
          Line2D([], [], marker="o", ls="", markersize=8, markerfacecolor="none", markeredgecolor="black",
                 markeredgewidth=0.9)]
    l += ["Top panel of (b)", "Middle panel of (b)", "Bottom panel of (b)"]
    a.legend(h, l, loc=LEGEND_LOC, borderaxespad=0.3, labelspacing=0.3, handletextpad=0.4)

    # panel marks: created as axes texts so that constrained layout reserves the same margins as in r2 (same scale);
    # main() then moves both to a common figure y (spec159 r3-1)
    mark_a = a.text(-0.20, 1.0, "(a)", transform=a.transAxes, fontsize=9, fontweight="bold", va="top")
    draw_vesta(bt, crops["top"], W, H, "Pristine Pt(110)")
    draw_vesta(bm, crops["mid"], W, H, "Idealized (1×3) missing-row structure (DFT-relaxed)")
    draw_vesta(bb, crops["bottom"], W, H, "Most stable generated structure (DFT-relaxed)")
    mark_b = bt.text(-0.08, 1.12, "(b)", transform=bt.transAxes, fontsize=9, fontweight="bold", va="top")
    fig.canvas.draw()
    return fig, dict(a=a, bt=bt, bm=bm, bb=bb, mark_a=mark_a, mark_b=mark_b)


def main():
    cands = load_candidates()
    # the three (b) screenshots are checked first, so that the script stops before any work when they are missing
    for rel in (IMG_TOP_REL, IMG_MID_REL, IMG_BOTTOM_REL):
        extra_input(rel)
    clean = read(CLEAN)
    best = read(f"{TRACKG}/{BEST_DIR}/CONTCAR")
    assert len(clean) == 63 and len(best) == 63
    best_id = min(cands, key=lambda c: c["dgamma_dft_Jm2"])["id"]
    assert best_id == "gen_23" and BEST_DIR.endswith(best_id)
    n123 = load_n123()
    print(f"N123 (ideal (1x3) DFT d-gamma, numbers.yaml) = {n123!r}")

    cands_sorted = sorted(cands, key=lambda c: float(c["cond"].replace("epa_", "")))   # by target EPA
    dft = np.array([c["dgamma_dft_Jm2"] for c in cands_sorted])
    setup_style()

    n_r0 = int(layers(clean)[1].sum())   # verification only (not drawn)
    n_r1 = int(layers(best)[1].sum())
    assert n_r0 == 0 and n_r1 == 3, (n_r0, n_r1)

    crops, im = prepare_images()
    P_b = im["P2"]["bottom"]
    W = max(c.shape[1] for c in crops.values())
    H = max(c.shape[0] for c in crops.values())
    mm = lambda v, fig: v / fig.dpi * 25.4

    # r2-2: smallest FIG_H (0.40 .. 0.80, step 0.05) at which the three (b) images are width-limited
    chosen = None
    for fh in FIG_H_CANDIDATES:
        fig, ax = build_figure(fh, crops, W, H, cands_sorted, best_id, n123)
        rels, mpp = [], []
        for k in ("bt", "bm", "bb"):
            full_w = ax[k].get_position(original=True).width * fig.get_figwidth() * 25.4 / W      # mm/px, full column width
            act = ax[k].get_window_extent().width
            act_mm = mm(act, fig) / W
            mpp.append(act_mm)
            rels.append(abs(act_mm - full_w) / full_w)
        ok = max(rels) < 0.005
        print(f"FIG_H={fh:.2f}: figure height={COL_2 * fh * 25.4:.2f} mm; mm/px (bt,bm,bb)="
              f"{mpp[0]:.6f},{mpp[1]:.6f},{mpp[2]:.6f}; width-limited rel.diff={max(rels) * 100:.3f}% "
              f"-> {'width-limited' if ok else 'height-limited'}; one a-period on the figure={mpp[2] * P_b:.3f} mm")
        if ok and chosen is None:
            chosen = fh
            keep = (fig, ax)
        else:
            plt.close(fig)
        if chosen is not None:
            break
    if chosen is None:
        raise ValueError("no FIG_H in 0.40..0.80 gives width-limited (b) panels")
    FIG_H = chosen
    fig, ax = keep
    a, bt, bm, bb = ax["a"], ax["bt"], ax["bm"], ax["bb"]
    print(f"chosen FIG_H={FIG_H} (figure height {COL_2 * FIG_H * 25.4:.2f} mm); r1 version was FIG_H=0.80 (142.4 mm), 2-row version 0.56")

    # scale check: figure length per original pixel identical for the three images, aspect equal
    sc = [(axx.get_window_extent().width / W, axx.get_window_extent().height / H) for axx in (bt, bm, bb)]
    print(f"scale mm/px (x,y) top={mm(sc[0][0], fig):.6f},{mm(sc[0][1], fig):.6f} "
          f"middle={mm(sc[1][0], fig):.6f},{mm(sc[1][1], fig):.6f} "
          f"bottom={mm(sc[2][0], fig):.6f},{mm(sc[2][1], fig):.6f}; W,H={W},{H}")
    for k in (1, 2):
        assert abs(sc[0][0] - sc[k][0]) < 1e-9 and abs(sc[0][1] - sc[k][1]) < 1e-9
    for k in (0, 1, 2):
        assert abs(sc[k][0] - sc[k][1]) < 1e-6 * sc[k][0]   # aspect equal
    period_mm = mm(sc[2][0], fig) * P_b
    print(f"FIG_H={FIG_H}: one atom period along a on the figure = {period_mm:.3f} mm "
          f"(P_b={P_b:.2f} px x {mm(sc[2][0], fig):.6f} mm/px)")
    print("crop boxes (x0,x1,y0,y1):", {k: im["boxes"][k] for k in ("top", "mid", "bottom")})

    # r3-1: (a) frame = visible content of the top (b) image (top edge) .. visible content of the bottom (b) image
    # (bottom edge). draw_vesta puts the crop at data (ox, ox+w, oy+h, oy); content top = oy + pad, bottom = oy + h - pad
    # (pad = 20 px of crop_atoms, counted in the cropped image). Constrained layout must be switched off first,
    # otherwise the next draw would undo set_position.
    fig.set_layout_engine("none")
    to_fig = fig.transFigure.inverted()
    def content_y_fig(axx, crop, edge):
        r0, r1 = content_rows(crop)
        h_c = crop.shape[0]
        oy = (H - h_c) / 2
        y_data = oy + r0 if edge == "top" else oy + r1 + 1   # top edge of first content row / bottom edge of last
        return float(to_fig.transform(axx.transData.transform((W / 2, y_data)))[1])
    y_top = content_y_fig(bt, crops["top"], "top")
    y_bot = content_y_fig(bb, crops["bottom"], "bottom")
    # the frame is a stroked spine centred on the axes edge: inset the edge by half the spine width so that the OUTER
    # edge of the stroke (what is seen) coincides with the content edge
    half_lw = 0.5 * a.spines["top"].get_linewidth() / 72 / fig.get_figheight()   # figure fraction
    pa = a.get_position()
    a.set_position([pa.x0, y_bot + half_lw, pa.width, (y_top - half_lw) - (y_bot + half_lw)])
    pt = bt.get_position()
    y_mark = pt.y0 + 1.12 * pt.height           # same height as the old "(b)" (axes y = 1.12 of bt), va = top
    x_a = pa.x0 + (-0.20) * pa.width            # same x as the old "(a)" (axes x = -0.20 of a)
    x_b = pt.x0 + (-0.08) * pt.width            # same x as the old "(b)" (axes x = -0.08 of bt)
    for mk, xm in ((ax["mark_a"], x_a), (ax["mark_b"], x_b)):
        mk.set_transform(fig.transFigure)
        mk.set_position((xm, y_mark))
    fig.canvas.draw()
    pa = a.get_position()
    fw, fh_in = fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4
    y_top2 = content_y_fig(bt, crops["top"], "top")
    y_bot2 = content_y_fig(bb, crops["bottom"], "bottom")
    d_top = abs((pa.y1 + half_lw) - y_top2) * fh_in   # axes edge + half stroke = outer edge of the frame
    d_bot = abs((pa.y0 - half_lw) - y_bot2) * fh_in
    dpi_save = 600
    print(f"height match (a) frame vs (b) visible content: top edge diff={d_top:.4f} mm, bottom edge diff={d_bot:.4f} mm "
          f"((a) {pa.y0 * fh_in:.2f}..{pa.y1 * fh_in:.2f} mm, (b) content {y_bot2 * fh_in:.2f}..{y_top2 * fh_in:.2f} mm "
          f"from figure bottom; at {dpi_save} dpi: top {y_top2 * fh_in / 25.4 * dpi_save:.1f} px, bottom {y_bot2 * fh_in / 25.4 * dpi_save:.1f} px "
          f"above the figure bottom)")
    assert d_top <= 0.2 and d_bot <= 0.2, (d_top, d_bot)
    print(f"panel marks: y(top of text)={y_mark * fh_in:.3f} mm from figure bottom for both; x(a)={x_a * fw:.2f} mm, x(b)={x_b * fw:.2f} mm")
    rend = fig.canvas.get_renderer()
    tb = a.get_tightbbox(rend)
    fb = fig.bbox
    print(f"(a) tight bbox px x=[{tb.x0:.1f},{tb.x1:.1f}] y=[{tb.y0:.1f},{tb.y1:.1f}] within figure x=[0,{fb.x1:.1f}] y=[0,{fb.y1:.1f}]")
    assert tb.x0 >= 0 and tb.y0 >= 0 and tb.x1 <= fb.x1 and tb.y1 <= fb.y1, (tb, fb)
    tb_b = fig.get_tightbbox(rend)   # all artists incl. titles and (b) label, inches
    print(f"whole-figure tight bbox (in) x=[{tb_b.x0:.3f},{tb_b.x1:.3f}] y=[{tb_b.y0:.3f},{tb_b.y1:.3f}] "
          f"figure size {fig.get_figwidth():.3f} x {fig.get_figheight():.3f} in")
    assert tb_b.x0 >= -1e-6 and tb_b.y0 >= -1e-6 and tb_b.x1 <= fig.get_figwidth() + 1e-6 and tb_b.y1 <= fig.get_figheight() + 1e-6
    print(f"ideal (1x3) dashed line y (N123) = {n123!r} within a.ylim={a.get_ylim()}")

    save_fig(fig, "F2_pt110_stable_candidates", OUTDIR)
    sha = lambda p_: hashlib.sha256(open(p_, "rb").read()).hexdigest()
    with open(os.path.join(SCRATCH, "F2_numbers.json"), "w", encoding="utf-8") as f:
        json.dump(dict(json=DG_JSON, clean_cif=CLEAN, best_cif=f"{TRACKG}/{BEST_DIR}/CONTCAR",
                       candidates=[{k: c[k] for k in ("rank", "id", "cond", "dgamma_mace_Jm2", "dgamma_dft_Jm2")}
                                   for c in cands],
                       n_negative_dft=int((dft < 0).sum()), best_dgamma_dft=float(dft.min()),
                       raised_atoms=dict(pristine=n_r0, best=n_r1),
                       ideal_1x3_dgamma_dft=dict(value=n123, source="numbers.yaml:N123"),
                       fig_h=FIG_H, prescale_width_px=int(im["Wp"]), prescale_factor=float(im["pre_fac"]),
                       vesta_images={k: dict(path=im["paths"][k], sha256=sha(im["paths"][k]),
                                             original_px=im["original_px"], P_before_px=float(im["P"][k]),
                                             fac=float(im["fac"][k]), P_after_px=float(im["P2"][k]),
                                             rel_diff_vs_bottom=float(im["rel"][k]))
                                     for k in ("top", "mid", "bottom")}), f, indent=1)
    print("OK n_neg_dft", int((dft < 0).sum()), "best", dft.min(), "raised", n_r0, n_r1)


if __name__ == "__main__":
    main()
