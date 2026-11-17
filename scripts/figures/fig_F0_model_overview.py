"""F0 (Fig. 1): 2つのモデル（断片 EPA 条件・3×3 モデル vs バルク固定 γ 条件・2×4 モデル）のワークフロー概要図。
各箱の上部に図（実構造の側面図または模式図）、下部に要点の文字。構造の選定と描画は fig_F0_structs.py。
実行: python scripts/figures/fig_F0_model_overview.py（ase・pandas・matplotlib が必要。出力先は環境変数 FIG_OUT_DIR、既定 ./fig_out）
乱数（模式図のノイズ点群）は固定 seed。
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from paperfig import COL_2, OKABE_ITO, save_fig, setup_style

import fig_F0_structs as S

REPO = Path(__file__).resolve().parents[2]

BLUE = OKABE_ITO[5]    # #0072B2 (Model 1)
SKY = OKABE_ITO[2]     # #56B4E9
VERM = OKABE_ITO[6]    # #D55E00 (Model 2)
FIXED = "0.80"         # 固定原子（灰）
BLUE_BG = "#EEF5FA"
VERM_BG = "#FDF2EC"
TXT = 5.9              # 箱内の文字
H_UNITS = 67.2         # y 軸の長さ（x 軸 100 に対し 178 mm : 120 mm）

setup_style()
fig, ax = plt.subplots(figsize=(COL_2, COL_2 * H_UNITS / 100.0))
ax.set_xlim(0, 100)
ax.set_ylim(0, H_UNITS)
ax.set_aspect("equal")
ax.axis("off")

rng = np.random.default_rng(20261117)


# ------------------------------------------------------------------ 箱
def draw_box(x, y, w, h, title, lines, ec, tcol, lw=0.8, fc="#FFFFFF", text_h=None):
    if text_h is None:
        text_h = 6.9 if y > 20 else 8.8   # 上段(a)は最大 4 行、下段(b)は最大 5 行
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0",
                                facecolor=fc, edgecolor=ec, linewidth=lw))
    ax.text(x + w / 2, y + h - 0.7, title, ha="center", va="top", fontsize=6.6, fontweight="bold", color=tcol)
    ax.text(x + w / 2, y + 0.6 + text_h - 0.2, "\n".join(lines), ha="center", va="top", fontsize=TXT,
            color="#222222", linespacing=1.3)
    # 図の領域: 文字領域の上 〜 タイトルの下
    fy0 = y + 0.6 + text_h + 0.5
    fy1 = y + h - 3.3
    return (x + 0.7, fy0, w - 1.4, fy1 - fy0)


def arrow(x1, y1, x2, y2, color, lw=1.0, hl=3.0, hw=2.0, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                 color=color, linewidth=lw, mutation_scale=1.0,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=5))


def small_label(x, y, s, fs=5.4, ha="center", va="center", color="#333333", style="normal"):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, fontstyle=style)


def legend_dot(x, y, col, label, fs=5.4):
    ax.add_patch(Circle((x, y), 0.55, facecolor=col, edgecolor="0.25", lw=0.3, zorder=4))
    ax.text(x + 0.95, y, label, ha="left", va="center", fontsize=fs, color="#333333")


# ------------------------------------------------------------------ 実構造の側面図（複数を並べる）
def side_row(zone, items, colors_fn, ytop_pad=0.0, label_h=1.9, gap_A=0.9, bottom_reserve=0.0, special_fn=None,
             tags=None, view=None):
    """zone=(x,y,w,h) に items を横に並べる。items: [(atoms, iv)]。縮尺は全体が収まる共通値。"""
    x, y, w, h = zone
    projs = []
    for atoms, iv in items:
        p, idx = S.project(atoms, iv=iv, elev=0.0, tile=True)
        projs.append((p, idx))
    exts = [S.extent(p) for p, _ in projs]
    tot_w = sum(e[0] for e in exts) + gap_A * (len(items) - 1)
    max_h = max(e[1] for e in exts)
    s = min(w / tot_w, (h - label_h - bottom_reserve) / max_h)
    used_w = tot_w * s
    cx = x + (w - used_w) / 2
    yb = y + bottom_reserve + label_h
    for k, ((atoms, iv), (p, idx)) in enumerate(zip(items, projs)):
        col, sp = colors_fn(k, atoms), (special_fn(k, atoms) if special_fn else None)
        wk, hk = S.draw_atoms(ax, p, idx, col, s, cx, yb, edge_special=sp)
        if tags is not None:
            small_label(cx + wk / 2, y + bottom_reserve + label_h / 2, tags[k], fs=5.6)
        cx += wk + gap_A * s
    return s


# ================================================================== 構造データ
m1, m1_info = S.load_model1_training()
gen23 = S.load_gen23()
m2_mid, m2_atoms, m2_role = S.load_model2_training_example()
levels, eval_df = S.load_eval_levels()
for r in m1_info:
    print("M1 train", r)
print("M1 gen", S.GEN23)
print("M2 train", m2_mid)
for L in levels:
    print("M2 level", L["arm"], "i", L["i"], "gamma_post %.4f" % L["gamma_post"], "median %.4f" % L["median"],
          "N", L["n"], L["path"])

# ================================================================== 行の枠
ROW_H = 32.8
ROWS = {"a": 34.0, "b": 0.6}
INNER_B, INNER_T = 1.2, 4.4   # 行内の箱の下余白・上余白（見出し用）
GAP = 2.2
WID = {"a": [22.5, 21.4, 20.2, 24.3], "b": [20.4, 20.4, 25.6, 22.0]}


def row_frame(key, color, bg, title):
    y0 = ROWS[key]
    ax.add_patch(FancyBboxPatch((1.0, y0), 98.0, ROW_H, boxstyle="round,pad=0.25,rounding_size=1.3",
                                facecolor=bg, edgecolor=color, linewidth=1.0))
    ax.text(2.5, y0 + ROW_H - 0.9, title, ha="left", va="top", fontsize=8.2, fontweight="bold", color=color)
    xs, x = [], 2.5
    for w in WID[key]:
        xs.append(x)
        x += w + GAP
    return y0 + INNER_B, ROW_H - INNER_B - INNER_T, xs


# ================================================================== (a) Model 1
ya, ha_, xa = row_frame("a", BLUE, BLUE_BG,
                        "(a) Model 1: Fragment-EPA conditioned model (3×3 slabs, cell & fragment diffusion)")
wa = WID["a"]

# a-1 学習データ
z = draw_box(xa[0], ya, wa[0], ha_, "1. Training Data",
             ["349 point-defect structures", "(no reconstruction examples)", "Condition: fragment EPA (eV/atom)"],
             BLUE, BLUE)
facets = ("111", "100", "110")
items = [(m1[f][0], 0 if f != "110" else 1) for f in facets]


def col_m1(k, atoms):
    is_frag = m1[facets[k]][1]
    return [BLUE if f else FIXED for f in is_frag]


s_a1 = side_row((z[0], z[1], z[2], z[3] - 2.2), items, col_m1,
                label_h=1.8, bottom_reserve=0.0, tags=[f"({f})" for f in facets])
fx = z[0] + 0.6
legend_dot(fx + 0.4, z[1] + z[3] - 1.0, BLUE, "fragment (16–20)")
legend_dot(fx + 11.6, z[1] + z[3] - 1.0, FIXED, "fixed (45)")

# a-2 MatterGen 微調整: ノイズ → 断片＋セルが整う 3 コマ
z = draw_box(xa[1], ya, wa[1], ha_, "2. MatterGen Fine-Tuning",
             ["3D periodic wrap (VESDE)", "No fixed atoms / no mask", "Cond.: fragment EPA +", "surface-atom role (0/1)"],
             BLUE, BLUE)
zx, zy, zw, zh = z
n_pan = 3
pw, agap = 4.4, 2.4
pan_total = n_pan * pw + (n_pan - 1) * agap
px0 = zx + (zw - pan_total) / 2
tgt = [(0.55 + 1.15 * i, 2.0) for i in range(4)] + [(1.12 + 1.15 * i, 3.2) for i in range(3)]  # 整った断片（2 層）
tgt = np.array(tgt)
noise = rng.uniform([0.3, 0.6], [pw - 0.3, 5.9], size=(len(tgt), 2))
shear = [0.8, 0.4, 0.0]
frame_h = 8.4
fy_b = zy + 3.4
for k in range(n_pan):
    tmix = k / (n_pan - 1)
    sh = shear[k]
    x0 = px0 + k * (pw + agap)
    ax.add_patch(Polygon([(x0, fy_b), (x0 + pw, fy_b), (x0 + pw + sh, fy_b + frame_h), (x0 + sh, fy_b + frame_h)],
                         closed=True, fill=False, edgecolor="0.35", lw=0.6, ls=(0, (3, 1.5)), zorder=2))
    pts = (1 - tmix) * noise + tmix * tgt
    if k == 1:
        pts = pts + rng.normal(0, 0.18, pts.shape)
    for (px, py) in pts:
        ax.add_patch(Circle((x0 + px + sh * (py / frame_h) * 0.8, fy_b + 0.4 + py * 0.9), 0.5,
                            facecolor=BLUE, alpha=0.35 + 0.65 * tmix, edgecolor="0.25", lw=0.25, zorder=3))
    if k < n_pan - 1:
        arrow(x0 + pw + 0.3 + sh, fy_b + frame_h / 2, x0 + pw + agap - 0.1, fy_b + frame_h / 2, BLUE, lw=0.8, hl=1.6, hw=1.1)
small_label(zx + zw / 2, zy + 1.3, "coords + species + cell", fs=5.6, style="italic")

# a-3 スラブ補完: 断片(青)＋固定 45 原子(灰) = 63 原子スラブ
z = draw_box(xa[2], ya, wa[2], ha_, "3. Slab Completion",
             ["Generate top 16–20 atoms", "& cell; attach fixed", "45-atom slab -> 61–65 atoms", "Relax with MACE-MH-1"],
             BLUE, BLUE)
top18 = np.zeros(len(gen23), bool)
top18[np.argsort(gen23.positions[:, 2])[-18:]] = True
col_g = [BLUE if t else FIXED for t in top18]
s_a3 = side_row((z[0], z[1], z[2], z[3] - 1.6), [(gen23, 1)], lambda k, a: col_g, label_h=0.0)
legend_dot(z[0] + 1.2, z[1] + z[3] - 0.7, BLUE, "generated")
legend_dot(z[0] + 8.6, z[1] + z[3] - 0.7, FIXED, "fixed")


# a-4 観察された挙動: gen_23 の斜視図（F2 と同じ層の塗り分け: 最外層・第 2 層・それ以下、持ち上がり列は黒縁）
z = draw_box(xa[3], ya, wa[3], ha_, "4. Observed Behavior",
             ["• Facet selection: (111)→(100)→(110)",
              "• Non-training low-γ Pt(110) row",
              "  structure (DFT Δγ = −0.0592 J/m²)",
              "• No low-γ enrichment"],
             BLUE, BLUE, lw=1.1)
zpos = gen23.positions[:, 2]
order = np.argsort(-zpos)
lay = np.full(len(gen23), 3)
lay[order[:9]] = 1
lay[order[9:18]] = 2
zm = np.median(zpos[lay == 1])
raised = (lay == 1) & (zpos > zm + 0.5)
assert raised.sum() == 3, raised.sum()
col4 = [{1: BLUE, 2: SKY, 3: FIXED}[l] for l in lay]
p4, i4 = S.project(gen23, iv=1, elev=36.0, azim=25.0, tile=False)
w4, h4 = S.extent(p4)
s4 = min((z[2] - 0.4) / w4, (z[3] - 2.4) / h4)
S.draw_atoms(ax, p4, i4, col4, s4, z[0] + (z[2] - w4 * s4) / 2, z[1] + 1.8 + (z[3] - 2.4 - h4 * s4) / 2,
             edge_special=raised, shade=0.22)
small_label(z[0] + z[2] / 2, z[1] + 0.9, "blue: top two layers; outlined: raised row", fs=5.0, style="italic")

for a_, b_ in zip(range(3), range(1, 4)):
    ymid = ya + ha_ / 2
    arrow(xa[a_] + wa[a_] + 0.55, ymid, xa[b_] - 0.55, ymid, BLUE)

# ================================================================== (b) Model 2
yb, hb_, xb = row_frame("b", VERM, VERM_BG,
                        "(b) Model 2: Bulk-fixed γ-conditioned model (Pt(110) 2×4, coordinate-only reflected diffusion)")
wb = WID["b"]

# b-1 学習データ: 2×4 学習スラブ（下 32 原子=固定、可動=橙）
z = draw_box(xb[0], yb, wb[0], hb_, "1. Training Data",
             ["1,014 unique structures", "(0–3 vac × 0–3 adatoms)", "Bottom 32 atoms fixed", "Condition: surface energy γ", "(1.82–3.48 J/m², MLIP)"],
             VERM, VERM)
col_b1 = [VERM if f else FIXED for f in m2_role]
side_row((z[0], z[1], z[2], z[3] - 2.0), [(m2_atoms, 1)], lambda k, a: col_b1, label_h=0.0)
legend_dot(z[0] + 0.9, z[1] + z[3] - 0.9, FIXED, "fixed (32)")
legend_dot(z[0] + 8.0, z[1] + z[3] - 0.9, VERM, "movable")

# b-2 改変 MatterGen: 固定層の上でノイズ→整う、上側 z 境界で反射
z = draw_box(xb[1], yb, wb[1], hb_, "2. Modified MatterGen",
             ["Diffuse: movable coords only", "Non-periodic z + reflection", "Cond.: γ + fixed/free role"],
             VERM, VERM)
zx, zy, zw, zh = z
pw2, g2 = 7.6, 1.6
px0 = zx + (zw - (2 * pw2 + g2)) / 2
cap_h = 3.3
fy_b = zy + cap_h
ph = zh - cap_h - 0.4
band_h = 2.4
tgt2 = np.array([(0.9 + 1.3 * i, band_h + 0.9) for i in range(5)] + [(1.55 + 1.3 * i, band_h + 2.0) for i in range(4)])
noise2 = np.column_stack([rng.uniform(0.6, pw2 - 0.6, len(tgt2)), rng.uniform(band_h + 0.7, ph - 1.3, len(tgt2))])
for k in range(2):
    x0 = px0 + k * (pw2 + g2)
    ax.add_patch(Polygon([(x0, fy_b), (x0 + pw2, fy_b), (x0 + pw2, fy_b + ph), (x0, fy_b + ph)], closed=True,
                         fill=False, edgecolor="0.25", lw=0.8, zorder=2))     # セル枠（固定）
    ax.add_patch(Polygon([(x0, fy_b), (x0 + pw2, fy_b), (x0 + pw2, fy_b + band_h), (x0, fy_b + band_h)], closed=True,
                         facecolor=FIXED, edgecolor="0.4", lw=0.4, zorder=2))  # 固定層（灰の帯）
    ax.plot([x0, x0 + pw2], [fy_b + ph, fy_b + ph], color=VERM, lw=0.9, ls=(0, (3, 1.5)), zorder=4)  # 上側 z 境界
    pts = noise2 if k == 0 else tgt2
    for (px, py) in pts:
        ax.add_patch(Circle((x0 + px, fy_b + py), 0.5, facecolor=VERM, alpha=0.4 if k == 0 else 1.0,
                            edgecolor="0.25", lw=0.25, zorder=3))
    if k == 0:
        # 反射する矢印: 可動原子から上へ→境界で折り返し→下へ
        ax_x = x0 + pw2 * 0.72
        ax.plot([ax_x, ax_x + 0.9], [fy_b + 3.3, fy_b + ph - 0.05], color="0.1", lw=0.8, zorder=6)
        arrow(ax_x + 0.9, fy_b + ph - 0.05, ax_x + 1.8, fy_b + 3.6, "0.1", lw=0.8, hl=1.6, hw=1.1)
arrow(px0 + pw2 + 0.2, fy_b + ph / 2, px0 + pw2 + g2 - 0.1, fy_b + ph / 2, VERM, lw=0.8, hl=1.6, hw=1.1)
small_label(zx + zw / 2, zy + 1.6, "coordinates only, reflected\nat z boundary; cell fixed", fs=5.2, style="italic")

# b-3 条件付き生成: L1..L4 各 1 構造（緩和後、水準の中央値 γ_post に最も近い）
z = draw_box(xb[2], yb, wb[2], hb_, "3. Conditional Generation",
             ["CFG (w = 2.0) vs Uncond (w = 0)", "Fixed scaffold; relax top (MACE)",
              "DFT check on subset"],
             VERM, VERM)


def col_lv(k, atoms):
    n = len(atoms)
    zz = atoms.positions[:, 2]
    fixed = np.zeros(n, bool)
    fixed[np.argsort(zz)[:32]] = True
    return [FIXED if f else VERM for f in fixed]


s_b3 = side_row((z[0], z[1] + 1.8, z[2], z[3] - 1.8), [(L["atoms"], 1) for L in levels], col_lv, label_h=2.2,
                tags=[f"{L['arm']}  {L['target']:.2f}" for L in levels])
small_label(z[0] + z[2] / 2, z[1] + 0.9, "target γ [J/m²] (median-γ sample per level)", fs=5.2, style="italic")

# b-4 観察された挙動: Fig. 4(f) の縮小版
z = draw_box(xb[3], yb, wb[3], hb_, "4. Observed Behavior",
             ["• Target-window retrieval", "  at L3, L4 (10/10 gen seeds)", "• Generalizes outside",
              "  model-fitting split (+4–5 pp)", "• DFT enrichment unverified"],
             VERM, VERM, lw=1.1)
ins = ax.inset_axes([z[0] + 3.6, z[1] + 2.4, z[2] - 4.4, z[3] - 3.0], transform=ax.transData)
ok = ~eval_df["broken_post"].astype(bool)
tg = {L["arm"]: L["target"] for L in levels}
ins.plot([1.9, 3.0], [1.9, 3.0], ls=":", color="#374151", lw=0.7, zorder=1)
for arm in ("L1", "L2", "L3", "L4"):
    d = eval_df[(eval_df.arm == arm) & ok]
    t = tg[arm]
    jit = rng.uniform(-0.03, 0.03, len(d))
    ins.scatter(t + jit, d.gamma_post.to_numpy(float), s=1.6, color=VERM, alpha=0.5, edgecolors="none", zorder=3)
    ins.scatter([t], [d.gamma_post.mean()], marker="D", s=7, facecolor="black", edgecolor=VERM, linewidth=0.5, zorder=5)
ins.set_xlim(1.9, 3.0)
ins.set_ylim(1.6, 3.68)
ins.set_xticks([2.0, 2.5, 3.0])
ins.set_yticks([2.0, 3.0])
ins.tick_params(labelsize=4.8, length=1.5, width=0.4, pad=1.0)
for sp_ in ("top", "right"):
    ins.spines[sp_].set_visible(False)
for sp_ in ("left", "bottom"):
    ins.spines[sp_].set_linewidth(0.4)
ins.set_xlabel("target γ", fontsize=5.2, labelpad=0.5)
ins.set_ylabel("γ_post", fontsize=5.2, labelpad=0.5)
ins.patch.set_alpha(0)

for a_, b_ in zip(range(3), range(1, 4)):
    ymid = yb + hb_ / 2
    arrow(xb[a_] + wb[a_] + 0.55, ymid, xb[b_] - 0.55, ymid, VERM)

print(save_fig(fig, "F0_model_overview", os.environ.get("FIG_OUT_DIR", "fig_out")))
