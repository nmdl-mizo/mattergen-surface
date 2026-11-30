"""S1 (SI Fig. S2): Flow chart of the classification of the generated structures (spec161. In spec164 the unassignable branch was replaced by StructureMatcher matching. The older version is figures/png/_pre-164/). Counts are not written.
Sources of what is drawn (read only. Numbers are not shown in the figure):
  Definition of in-window: runs/20261031_v3-nontrain-confirm/scripts/v105_gate.py:9
              (broken_post is false and |gamma_post - t_k| <= 0.10 J/m^2)
  Assignment and tolerance: runs/20260929_bulkfix-p2-cell24/scripts/topology_key24.py:43 (TOL = 0.6 A),
              :149-176 (assign), 32 canonicalization operations (:121-147)
  Order of priority of the classes: runs/20261031_v3-nontrain-confirm/scripts/e_common.py:182-193
              (unassignable -> multi_split -> train -> val -> test -> enum_other -> novel)
              multi_split is counted as train (2026-11-27 cmt_mwyswft1).
              2026-11-27 simplification (approved by the user on 2026-11-27): The figure judges 1 item per branch.
                StructureMatcher branch = 'Does it match a structure of the train split?' (Yes: Match training, No: Not used in training)
                Key branch = 'Does the key match the training split (parameter updates)?' (Yes: Match training, No: Not used in training)
                Reason: Each of the 3 keys that span splits contains train, and multi_split has already been recounted as train,
                      and multiple splits of StructureMatcher is 0 in all the data. The numbers do not change.
                The distinctions among validation / test / enum_other / novel / off-lattice are not drawn in the figure; they are put together in 1 box, Not used in training.
2026-11-27 Cleaning up of Fig. S2 (approved by the user on 2026-11-27): The annotation box of the site lattice (note4) and the dotted leader line were deleted, and the processing box p5 was made 1 line
  to 'Site-occupancy key (vacancies + adatoms)', the duplicate judgment d9 was changed to the wording 'within the same arm and the same window', and the layout was tightened by the freed space (figure height 97 -> 85).
  Repeated/unique: docs/design/160_jjap_fig5_stacked_breakdown.md §3-1 (key_post appears 2 or more times within the same bar = repeated)
  StructureMatcher settings: runs/20261031_v3-nontrain-confirm/scripts/sm_reclassify.py (SETTING_MAIN: ltol 0.2, stol 0.025, angle_tol 5). Matching is done only for the unassignable ones in the window (spec164 §11).
Colors are the same as Fig. 5 (fig_F4_nontrain_extraction.py):
  Match training = OKABE_ITO[5], Not used in training = OKABE_ITO[6], Unassignable etc. = "0.75".
2026-11-27 Tidying of line breaks (RHW cmt_mwyuhue2): Automatic wrapping (textwrap) was stopped, and line breaks are put explicitly at the breaks of semantic units.
  Parenthetical notes, numbered references (Fig. 5), numbers with units and train-split are not broken in the middle. The wording is not changed (SPEC is the original text without line breaks).
Check: (1) The wording list of the design document §3 (9 items after the simplification) agrees with the strings in the figure (assert. Line breaks are normalized to spaces before comparing.
          A witness shows that the normalization does not miss differences other than line breaks. A check that units that must not be broken fit in 1 line is also added)
      (2) The text of each node fits in its own box (measured after drawing and asserted)
Run: python scripts/figures/fig_S1_structure_classification_flow.py (output directory is the environment variable FIG_OUT_DIR, default ./fig_out). No data file is read.
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # paperfig.py
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from paperfig import COL_2, OKABE_ITO, save_fig, setup_style

OUT = Path(os.environ.get("FIG_OUT_DIR", "fig_out"))

# ---- Wording list of the design document §3 (canonical. Compared with the strings in the figure) ----
SPEC = {
    1: ["Generated structure after MLIP relaxation"],
    2: ["Geometry check passed?", "Broken: excluded (counted as outside the window)"],
    3: [r"$|\gamma - t_k|$ ≤ 0.10 J/m²?", "Outside the target window"],  # 2026-11-27 RHW cmt_mwyswft1: t_k as a subscript (mathtext)
    4: ["Every movable atom within 0.6 Å of a site?"],
    "4b": ["StructureMatcher with training structures of the same atom count (ltol 0.2, stol 0.025, angle 5°)",
           "Matches a train-split structure?"],
    5: ["Site-occupancy key (vacancies + adatoms)"],
    7: ["Key matches the training split?", "Match training"],
    8: ["Not used in training"],   # 2026-11-27 simplification: The 5 small boxes were abolished and made 1 box (approved by the user)
    9: ["Same configuration as another not-used structure of the same arm and window?", "Repeated", "Unique"],
    "yn": ["Yes", "No"],
}

BLUE, VERM, GRAY = OKABE_ITO[5], OKABE_ITO[6], "0.75"
FS = 7.5          # body text (7 pt or larger)
FS_NOTE = 7.0

setup_style()
H = 85.0
fig, ax = plt.subplots(figsize=(COL_2, COL_2 * 0.9 * H / 96.0))
ax.set_xlim(0, 100)
ax.set_ylim(0, H)
ax.axis("off")

NODES = []      # (name, text_artist, patch)
DRAWN = []      # Wording put in the figure (original text before normalizing line breaks and spaces)
SEGS = []       # Line segments of arrows and leader lines (x0, y0, x1, y1, name). Used for the checks of crossings and of penetrating boxes


def box(name, lines, cx, cy, w, h, fc="white", ec="black", fs=FS, tc="black", hatch=None,
        text_bbox=None, ls="-", rounding=1.2, style="round"):
    """lines: List of lines with explicit line breaks (no automatic wrapping)."""
    text = "\n".join(lines)
    patch = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                           boxstyle=(f"round,pad=0,rounding_size={rounding}" if style == "round" else "square,pad=0"),
                           fc=fc, ec=ec, lw=0.8, ls=ls, hatch=hatch, zorder=2)
    ax.add_patch(patch)
    t = ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=tc,
                zorder=4, linespacing=1.15, bbox=text_bbox)
    DRAWN.append(text)
    NODES.append((name, t, patch))
    return patch


def arrow(x0, y0, x1, y1, label=None, lx=0.0, ly=0.0, ha="left", va="center"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", shrinkA=0, shrinkB=0,
                                mutation_scale=7), zorder=3)
    SEGS.append((x0, y0, x1, y1, label or "arrow"))
    if label:
        ax.text((x0 + x1) / 2 + lx, (y0 + y1) / 2 + ly, label, ha=ha, va=va, fontsize=FS, zorder=4,
                fontweight="bold")
        DRAWN.append(label)


def poly_arrow(pts, label=None, lpos=None, ha="left", va="center"):
    """Polyline arrow (arrowhead on the last segment)."""
    for (xa, ya), (xb, yb_) in zip(pts[:-2], pts[1:-1]):
        ax.plot([xa, xb], [ya, yb_], color="black", lw=0.8, zorder=3, solid_capstyle="butt")
        SEGS.append((xa, ya, xb, yb_, "poly"))
    (xa, ya), (xb, yb_) = pts[-2], pts[-1]
    arrow(xa, ya, xb, yb_)
    if label:
        ax.text(lpos[0], lpos[1], label, ha=ha, va=va, fontsize=FS, zorder=4, fontweight="bold")
        DRAWN.append(label)


# ---- Layout (spec164: the upper part was widened upward by 30 and the StructureMatcher branch was put in the right column) ----
XM, WM = 28.0, 44.0                  # center and width of the main column
XR, WR = 78.0, 40.0                  # center and width of the right column (terminals)
HD, HT = 6.5, 5.0                    # height of the decision boxes and terminals
DY = -11.0                          # the upper part was lowered by 12 to close the vertical blank left by deleting the annotation box (figure height 97 -> 85. Old: 108 -> 97)
yS, y2, y3, y4 = 93.0 + DY, 83.0 + DY, 73.5 + DY, 64.0 + DY
y5, y7 = 40.5, 27.0            # main column: processing box (key), decision box for the key and the training split
yb = lambda y, h=HD: y - h / 2       # bottom edge
yt = lambda y, h=HD: y + h / 2       # top edge
XE = XM + WM / 2                     # right edge of the main column
XL = XR - WR / 2                     # left edge of the right column

# 1 start box
box("start", ["Generated structure after MLIP relaxation"], XM, yS, WM, 5.0, fc="0.93")
arrow(XM, yS - 2.5, XM, yt(y2))

# 2 Geometry check
box("d2", ["Geometry check passed?"], XM, y2, WM, HD)
box("t2", ["Broken: excluded", "(counted as outside the window)"], XR, y2, WR, HT, fc=GRAY)
arrow(XE, y2, XL, y2, "No", ly=1.3, ha="center", va="bottom")
arrow(XM, yb(y2), XM, yt(y3), "Yes", lx=1.0)

# 3 window decision
box("d3", [r"$|\gamma - t_k|$ ≤ 0.10 J/m²?"], XM, y3, WM, HD)
box("t3", ["Outside the target window"], XR, y3, WR, HT, fc="white", ec="0.5")
arrow(XE, y3, XL, y3, "No", ly=1.3, ha="center", va="bottom")
arrow(XM, yb(y3), XM, yt(y4), "Yes", lx=1.0)

# 4 assignability decision. No goes to the StructureMatcher branch (4b) in the right column
box("d4", ["Every movable atom", "within 0.6 Å of a site?"], XM, y4, WM, HD)
arrow(XM, yb(y4), XM, yt(y5, 5.0), "Yes", lx=1.0)

# 4b StructureMatcher branch (decision on the left of the right column, terminal on the right)
XC, WC = 71.0, 34.0                  # Branch column (x 54-88). A width that holds the 1st line of StructureMatcher (41 characters)
XT, WT = 91.5, 13.0                  # Branch terminal (x 85-98)
WDT = 19.0                           # Branch decision box (x 61.5-80.5). Space for the length of the Yes arrow is kept between it and the terminal
ySM, yD = y4, y4 - 12.0
box("psm", ["StructureMatcher with training structures", "of the same atom count",
            "(ltol 0.2, stol 0.025, angle 5°)"], XC, ySM, WC, 8.0, fc="0.93", style="square", rounding=0)
arrow(XE, y4, XC - WC / 2, ySM)
ax.text((XE + XC - WC / 2) / 2, y4 - 2.3, "No", ha="center", va="center", fontsize=FS, zorder=4, fontweight="bold")
DRAWN.append("No")
box("dt", ["Matches a train-split", "structure?"], XC, yD, WDT, HD)
arrow(XC, ySM - 4.0, XC, yt(yD), None)
box("tt", ["Match training"], XT, yD, WT, 5.0, fc=BLUE, ec=BLUE, tc="white")
arrow(XC + WDT / 2, yD, XT - WT / 2, yD, "Yes", ly=1.3, ha="center", va="bottom")
yPATH, XMAR = yb(yD) - 4.5, 99.3      # The No of the branch (not used in training) goes through the right margin to the large box below
# 5 processing box (key)
box("p5", ["Site-occupancy key (vacancies + adatoms)"], XM, y5, WM, 5.0, fc="0.93", style="square", rounding=0)
arrow(XM, y5 - 2.5, XM, yt(y7))

# 7 agreement with the training split
box("d7", ["Key matches the training split?"], XM, y7, WM, HD)
box("t7", ["Match training"], XR, y7, WR, HT, fc=BLUE, ec=BLUE, tc="white")
arrow(XE, y7, XL, y7, "Yes", ly=1.3, ha="center", va="bottom")

# 8 Not used in training (1 box. 2026-11-27 simplification)
BX0, BX1, BY0, BY1 = 2.0, 98.0, 13.0, 19.0
yb7 = yb(y7)
arrow(XM, yb7, XM, BY1, "No", lx=1.0)
poly_arrow([(XC, yb(yD)), (XC, yPATH), (XMAR, yPATH), (XMAR, (BY0 + BY1) / 2), (BX1, (BY0 + BY1) / 2)], "No",
           (XC + 1.0, (yb(yD) + yPATH) / 2))
big = FancyBboxPatch((BX0, BY0), BX1 - BX0, BY1 - BY0, boxstyle="round,pad=0,rounding_size=1.2",
                     fc=VERM, ec=VERM, lw=0.8, zorder=2)
ax.add_patch(big)
tbig = ax.text((BX0 + BX1) / 2, (BY0 + BY1) / 2, "Not used in training", ha="center", va="center", fontsize=FS, color="white",
               fontweight="bold", zorder=4)
DRAWN.append("Not used in training")
NODES.append(("big", tbig, big))

# 9 Repeated/unique
XD, WD, y9 = 50.0, 38.0, 4.5
arrow(XD, BY0, XD, yt(y9, 8.0), None)
box("d9", ["Same configuration as another not-used", "structure of the same arm and window?"], XD, y9, WD, 8.0)
XRP = 86.0
box("rep", ["Repeated"], XRP, y9, 20.0, HT, fc=VERM, ec="white", tc="black", hatch="////",
    text_bbox=dict(fc="white", ec="none", pad=1.6))
box("uni", ["Unique"], 14.0, y9, 20.0, HT, fc=VERM, ec=VERM, tc="white")
arrow(XD + WD / 2, y9, XRP - 10.0, y9, "Yes", ly=1.3, ha="center", va="bottom")
arrow(XD - WD / 2, y9, 14.0 + 10.0, y9, "No", ly=1.3, ha="center", va="bottom")

# ---- Check 1: agreement with the wording list (line breaks are normalized to spaces before comparing) ----
norm = lambda s: re.sub(r"\s+", " ", s).strip()


def wording_diff(drawn, spec):
    """Symmetric difference of the wording sets of SPEC and DRAWN (differences only in line breaks and consecutive spaces are ignored)."""
    return {norm(d) for d in drawn} ^ {norm(l) for v in spec.values() for l in v}


# witness (C12): Differences only in line breaks pass, and differences other than line breaks always fail
_ref = {1: ["Match a train-split structure?"]}
assert not wording_diff(["Match a\ntrain-split\nstructure?"], _ref)                  # passing input (differs only in line breaks)
assert wording_diff(["Match a\ntrain split\nstructure?"], _ref)                       # failing input (missing hyphen)
assert wording_diff(["Match a train-\nsplit structure?"], _ref)                       # failing input (a line break inside a word becomes a space and does not match)
assert wording_diff(["Matches a\ntrain-split\nstructure?"], _ref)                    # failing input (different word)
assert wording_diff(["Match a\ntrain-split\nstructure"], _ref)                       # failing input (missing symbol)
print("witness OK: The normalization allows differences only in line breaks and rejects missing hyphens, line breaks inside words, different words and missing symbols")

# Units that must not be broken (parenthetical notes, numbered references, numbers with units, train-split) fit in 1 line
KEEP = ["(counted as outside the window)", "within 0.6 Å of a site?", "(ltol 0.2, stol 0.025, angle 5°)",
        "Matches a train-split", "Site-occupancy key (vacancies + adatoms)",
        "another not-used", "same arm and window?"]


def keep_violations(texts, keep):
    """Does each unit of keep fit inside 1 line in every box of texts? (Returns those that appear in the full text of a box but not within 1 line.)"""
    bad = []
    for u in keep:
        for t in texts:
            if norm(u) in norm(t) and not any(u in ln for ln in t.split("\n")):
                bad.append((u, t))
    return bad


assert not keep_violations(["a (x, y)?\nb"], ["(x, y)?"])                           # witness: passes if it is in 1 line
assert keep_violations(["a (x,\ny)?\nb"], ["(x, y)?"])                             # witness: fails if it is broken in the middle
assert keep_violations(["Same configuration as another\nnot-used structure of the same arm and window?"], ["another not-used"])   # witness: fails if d9 is broken at a wrong place
assert keep_violations(["Same configuration as another not-used structure of the same arm\nand window?"], ["same arm and window?"])   # witness: same as above (2nd line side)
for t in (t_.get_text() for _, t_, _ in NODES):
    assert "\n" not in t or all(ln.strip() for ln in t.split("\n")), ("empty line", t)
assert not keep_violations([t_.get_text() for _, t_, _ in NODES], KEEP), keep_violations(
    [t_.get_text() for _, t_, _ in NODES], KEEP)
assert sum(1 for u in KEEP for _, t_, _ in NODES if norm(u) in norm(t_.get_text())) >= len(KEEP)   # all of them exist
print("assert OK: units that must not be broken", len(KEEP), "each fit in 1 line")
print("--- lines of each box (explicit line breaks) ---")
for n, t_, _ in NODES:
    print(f"  [{n}]", " | ".join(t_.get_text().split("\n")))

shown = [norm(t.get_text()) for _, t, _ in NODES]          # Strings actually drawn in the figure (line breaks normalized to spaces)
shown_all = [norm(s) for s in shown] + [norm(t.get_text()) for t in ax.texts]
for item, labels in SPEC.items():
    for lab in labels:
        assert norm(lab) in shown_all, ("wording not in the figure", item, lab)
spec_flat = {norm(l) for v in SPEC.values() for l in v}
assert not wording_diff(DRAWN, SPEC), ("the wording list and the strings of the figure do not agree", wording_diff(DRAWN, SPEC))
assert len(SPEC) - 1 == 9      # 8 items + StructureMatcher branch (4b). In the simplification (2026-11-27) the multi-split decision (formerly 6) was removed
print(f"assert OK: §3: all 9 items ({len(spec_flat)} wordings + Yes/No) are in the figure")

# ---- Check 2: each text fits in its own box / boxes do not overlap ----
fig.canvas.draw()
rend = fig.canvas.get_renderer()
inv = ax.transData.inverted()


def data_bbox(art):
    bb = art.get_window_extent(rend)
    (x0, y0), (x1, y1) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
    return x0, y0, x1, y1


EPS = 0.2
for name, t, p in NODES:
    tx0, ty0, tx1, ty1 = data_bbox(t)
    px0, py0, px1, py1 = p.get_x(), p.get_y(), p.get_x() + p.get_width(), p.get_y() + p.get_height()
    assert tx0 >= px0 + EPS and tx1 <= px1 - EPS and ty0 >= py0 + EPS and ty1 <= py1 - EPS, (
        "text sticks out of its box", name, (tx0, ty0, tx1, ty1), (px0, py0, px1, py1))
print("assert OK: all texts fit inside their own boxes")

rects = {n: (p.get_x(), p.get_y(), p.get_x() + p.get_width(), p.get_y() + p.get_height())
         for n, _, p in NODES}
names = list(rects)
assert {"dt", "tt", "d7", "t7", "big", "psm"} <= set(rects)      # boxes of decisions and outcomes that remain after the simplification (instead of the old tm and d6)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        ax0, ay0, ax1, ay1 = rects[a]
        bx0, by0, bx1, by1 = rects[b]
        assert ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0, ("boxes overlap", a, b)
print(f"assert OK: {len(names)} boxes do not overlap each other")

# ---- Check 3: arrows and leader lines do not cross each other / do not penetrate other boxes ----
def seg_cross(a, b):
    """Do they cross in the interior? (Sharing an end point or an end point merely lying on the other line is excluded.)"""
    (x1, y1, x2, y2), (x3, y3, x4, y4) = a[:4], b[:4]
    d = (x2 - x1) * (y4 - y3) - (y2 - y1) * (x4 - x3)
    if abs(d) < 1e-12:
        return False
    tt = ((x3 - x1) * (y4 - y3) - (y3 - y1) * (x4 - x3)) / d
    uu = ((x3 - x1) * (y2 - y1) - (y3 - y1) * (x2 - x1)) / d
    e = 1e-6
    return e < tt < 1 - e and e < uu < 1 - e


for i, a in enumerate(SEGS):
    for b in SEGS[i + 1:]:
        assert not seg_cross(a, b), ("arrows cross", a, b)
for sg in SEGS:
    for n, (rx0, ry0, rx1, ry1) in rects.items():
        m = 0.3
        ix0, iy0, ix1, iy1 = rx0 + m, ry0 + m, rx1 - m, ry1 - m
        x0, y0, x1, y1 = sg[:4]
        # Does a segment (horizontal or vertical only) pass through the inside of a box (the shrunk rectangle)?
        if abs(y0 - y1) < 1e-9:
            hit_ = iy0 < y0 < iy1 and not (max(x0, x1) <= ix0 or min(x0, x1) >= ix1)
        else:
            hit_ = ix0 < x0 < ix1 and not (max(y0, y1) <= iy0 or min(y0, y1) >= iy1)
        assert not hit_, ("an arrow penetrates a box", sg, n)
print(f"assert OK: {len(SEGS)} arrows and leader lines do not cross each other and do not penetrate boxes")

print(save_fig(fig, "S1_structure_classification_flow", str(OUT)))
