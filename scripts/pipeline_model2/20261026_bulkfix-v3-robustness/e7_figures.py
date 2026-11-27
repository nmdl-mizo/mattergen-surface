#!/usr/bin/env python
"""e7_figures.py - figures F1-F9 (material for the user's visual judgement). Follows the figure conventions (Okabe-Ito, axes with units, COL_2 width, rasterized scatter).

Important: this figure script does not read judge.json or estimates.json (machine verdicts are disclosed after the visual check). Medians etc. are computed directly from eval_samples.csv.
Output: png and pdf of <out-dir>/F1_... to F9_... (the default of the style helper is PNG only, but pdf is also required, so pdf=True is given explicitly). Each figure shows n and the number of excluded samples.
Inputs: eval_samples.csv (required), targets.json, V3/data/csv_top/train.csv (distribution of gamma), p2_samples.csv and k4_samples.csv of the existing model (F6),
      split_keys.csv, the source of rediscovery (F7), split_loss.csv and val_curve.csv (F8; if missing, that figure is not made, reported as "no input", and the exit code is 3).
Usage (mace-mh env, CPU): python e7_figures.py [--results-dir <dir>] [--out-dir <dir>] [--ev-root <dir>] [--only F1,F2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e_common as ec  # noqa: E402
import e3_aggregate as e3  # noqa: E402
import e4_lib as lib  # noqa: E402
from e4_judge import read_eval  # noqa: E402

from paperfig import COL_1, COL_2, OKABE_ITO, save_fig, setup_style  # noqa: E402  (a copy of paperfig.py of the figure-style helper; placed in the same scripts/ directory)

COL = {"L1": OKABE_ITO[2], "L2": OKABE_ITO[3], "L3": OKABE_ITO[5], "L4": OKABE_ITO[7], "U": "#555555"}
LAB = {"L1": "L1 (q10)", "L2": "L2 (q50)", "L3": "L3 (mid)", "L4": "L4 (q90)", "U": "U (uncond.)"}
XPOS = {"L1": 1, "L2": 2, "L3": 3, "L4": 4, "U": 5.4}
RED = OKABE_ITO[6]


def savef(fig, name, out_dir):
    save_fig(fig, name, out_dir, pdf=True)
    plt.close(fig)
    print(f"  wrote {out_dir}/{name}.png/.pdf")


def jitter(rng, n, w=0.18):
    return rng.uniform(-w, w, size=n)


def ylim_shared(d, train_g):
    v = np.r_[d.loc[~d["broken_pre"], "gamma_pre"].dropna().to_numpy(), d.loc[~d["broken_post"], "gamma_post"].dropna().to_numpy()]
    lo, hi = float(min(v.min(), train_g.min())), float(max(np.quantile(v, 0.995), np.quantile(train_g, 0.995)))
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + 3 * pad


def tracking_fig(d, t, train_g, which, ylim, name, out_dir):
    """F1/F2: x axis = arm, y axis = gamma. Non-broken points (jittered) and box plots, a band of +-0.10 at each t_k, numeric medians. Broken ones are shown as x at the top with their count. The gamma distribution of the new train set on the right."""
    rng = np.random.default_rng(0)
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(COL_2, COL_2 * 0.52), gridspec_kw=dict(width_ratios=[5, 1], wspace=0.03), sharey=True)
    for k, a in enumerate(ec.ARMS_L, start=1):
        ax.axhspan(t[k] - ec.HIT_A, t[k] + ec.HIT_A, color=COL[a], alpha=0.13, lw=0)
        ax.axhline(t[k], color=COL[a], lw=0.6, ls=":")
        axh.axhline(t[k], color=COL[a], lw=0.8)
        ax.text(0.45, t[k] + 0.012, f"t{k}={t[k]:.3f}", fontsize=6, color=COL[a], va="bottom")
    n_ex = {}
    ytop = ylim[1] - 0.02 * (ylim[1] - ylim[0])
    for a in ec.ARMS:
        m = d["arm"] == a
        br = d.loc[m, f"broken_{which}"].to_numpy(bool)
        g = d.loc[m, f"gamma_{which}"].to_numpy(float)
        ok = ~br & np.isfinite(g)
        x = XPOS[a] + jitter(rng, ok.sum())
        ax.scatter(x, g[ok], s=5, color=COL[a], alpha=0.75, lw=0, rasterized=True, zorder=3)
        if ok.sum():
            ax.boxplot([g[ok]], positions=[XPOS[a]], widths=0.5, showfliers=False, manage_ticks=False, patch_artist=False,
                       medianprops=dict(color="black", lw=1.0), boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
            ax.text(XPOS[a] + 0.3, np.median(g[ok]), f"{np.median(g[ok]):.3f}", fontsize=6, va="center", ha="left")
        nb = int(br.sum())
        if nb:
            ax.scatter(XPOS[a] + jitter(rng, nb, 0.12), np.full(nb, ytop), marker="x", s=8, color=RED, lw=0.7, zorder=4)
            ax.text(XPOS[a], ytop - 0.045 * (ylim[1] - ylim[0]), f"x {nb}", fontsize=6, color=RED, ha="center")
        out_of_range = int((m & (d["in_range"] == False)).sum()) if a != "U" else 0  # noqa: E712
        n_ex[a] = (int(ok.sum()), nb, out_of_range)
    ax.set_xticks([XPOS[a] for a in ec.ARMS])
    ax.set_xticklabels([f"{LAB[a]}\nn={n_ex[a][0]}, x{n_ex[a][1]}" + (f", oor {n_ex[a][2]}" if n_ex[a][2] else "") for a in ec.ARMS], fontsize=6)
    ax.set_xlim(0.3, 6.1)
    ax.set_ylim(*ylim)
    ax.set_ylabel(f"gamma_{which} [J/m$^2$]")
    ax.set_title(f"{'F1' if which == 'pre' else 'F2'}: top-surface gamma {'before' if which == 'pre' else 'after'} relaxation  "
                 "", fontsize=6)
    fig.text(0.5, -0.03, "n = non-broken, x = broken (shown at top), oor = target outside the train range for that N, shaded band = target +-0.10; "
             "right: train gamma histogram", ha="center", fontsize=6)
    bins = np.arange(np.floor(ylim[0] * 20) / 20, ylim[1] + 0.05, 0.05)
    axh.hist(train_g, bins=bins, orientation="horizontal", color="0.55", lw=0)
    axh.set_xlabel(f"train count (n={len(train_g)})", fontsize=7)
    axh.tick_params(labelleft=False)
    savef(fig, f"F{1 if which == 'pre' else 2}_tracking_{'pre' if which == 'pre' else 'post'}", out_dir)


def f3_pairs(d, t, out_dir, pairing):
    if pairing != "paired":
        print("  F3: not made because pairing != paired (only for the pair analysis)")
        return False
    L = d[d["arm"].isin(ec.ARMS_L)]
    piv = L.pivot(index="i", columns="arm", values="gamma_pre")
    brk = L.pivot(index="i", columns="arm", values="broken_pre")
    ok = (~brk.astype(bool)).all(axis=1)
    piv = piv.loc[ok[ok].index]
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(COL_2, COL_2 * 0.45), gridspec_kw=dict(width_ratios=[3, 1], wspace=0.25))
    for _, r in piv.iterrows():
        ax.plot([1, 2, 3, 4], [r["L1"], r["L2"], r["L3"], r["L4"]], color="0.5", lw=0.4, alpha=0.35)
    med = [np.median(piv[a]) for a in ec.ARMS_L]
    ax.plot([1, 2, 3, 4], med, color="black", lw=2.0, marker="o", ms=4)
    for k in (1, 2, 3, 4):
        ax.axhline(t[k], color=COL[f"L{k}"], lw=0.6, ls=":")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels([LAB[a] for a in ec.ARMS_L], fontsize=6)
    ax.set_ylabel("gamma_pre of top surface [J/m$^2$]")
    ax.set_title(f"F3: pairs (same seed/N), pre-relax. n pairs with all 4 non-broken = {len(piv)} / {L['i'].nunique()}; thick = median", fontsize=6.5)
    di = (piv["L4"] - piv["L1"]).to_numpy()
    axh.hist(di, bins=20, color=COL["L4"], lw=0)
    axh.axvline(0, color="black", lw=1.0)
    axh.set_xlabel("d_i = gamma(L4) - gamma(L1) [J/m$^2$]")
    axh.set_ylabel("count of pairs")
    axh.set_title(f"median d_i={np.median(di):.3f}; P(d_i>0)={np.mean(di > 0):.2f}", fontsize=6.5)
    savef(fig, "F3_pairs_pre", out_dir)
    return True


def f4_target_vs_achieved(d, t, out_dir):
    rng = np.random.default_rng(1)
    fig, axs = plt.subplots(1, 2, figsize=(COL_2, COL_2 * 0.5), sharey=True)
    for ax, which in zip(axs, ("pre", "post")):
        lo, hi = 1.75, 3.5
        ax.fill_between([lo, hi], [lo - ec.HIT_A, hi - ec.HIT_A], [lo + ec.HIT_A, hi + ec.HIT_A], color="0.85", lw=0)
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.6)
        for k, a in enumerate(ec.ARMS_L, start=1):
            m = (d["arm"] == a) & ~d[f"broken_{which}"]
            g = d.loc[m, f"gamma_{which}"].to_numpy(float)
            ax.scatter(t[k] + jitter(rng, len(g), 0.02), g, s=5, color=COL[a], alpha=0.7, lw=0, rasterized=True)
            ax.plot([t[k] - 0.04, t[k] + 0.04], [np.median(g)] * 2, color="black", lw=1.5)
        nb = int(d.loc[d["arm"].isin(ec.ARMS_L), f"broken_{which}"].sum())
        ax.set_xlabel("target t_k [J/m$^2$]")
        ax.set_title(f"F4 {which}: n non-broken={int(((d['arm'].isin(ec.ARMS_L)) & ~d[f'broken_{which}']).sum())}, broken excluded={nb}  \n(grey band = +-0.10)", fontsize=6)
    axs[0].set_ylabel("achieved gamma [J/m$^2$]")
    axs[0].set_ylim(1.75, 3.5)
    savef(fig, "F4_target_vs_achieved", out_dir)


def f5_health(d, out_dir):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(COL_2, COL_2 * 0.4), gridspec_kw=dict(width_ratios=[1, 1.2]))
    w = 0.38
    for j, which in enumerate(("pre", "post")):
        r = [d.loc[d["arm"] == a, f"broken_{which}"].mean() for a in ec.ARMS]
        ax.bar(np.arange(5) + (j - 0.5) * w, r, w, color=[OKABE_ITO[6], "0.5"][j], label=f"broken_{which}")
    ax.axhline(0.20, color="black", lw=0.6, ls="--")
    ax.set_xticks(range(5))
    ax.set_xticklabels(ec.ARMS)
    ax.set_ylabel("broken rate")
    ax.set_title("F5: broken rate per arm (n = " + ", ".join(f"{a} {int((d['arm'] == a).sum())}" for a in ec.ARMS) + ")\ndashed = 0.20", fontsize=6)
    ax.legend()
    md = d["min_dist_pre"].dropna().to_numpy()
    ax2.hist(md, bins=60, color="0.45", lw=0)
    ax2.axvline(ec.MIN_DIST_A, color=RED, lw=1.0)
    ax2.set_xlabel("min interatomic distance before relaxation [A]")
    ax2.set_ylabel("count")
    ax2.set_title(f"min_dist_pre: n={len(md)}; < 2.0 A: {int((md < ec.MIN_DIST_A).sum())}", fontsize=6.5)
    savef(fig, "F5_health", out_dir)


def old_model_frame():
    """Existing model (k1/k2/k3/unc from SRC/results/p2_samples.csv, k4 from P4/results/k4_samples.csv). Aligned to absolute values with gamma_rel + label_offset."""
    import json

    C = ec.load_consts()
    off = float(C["label_offset"])
    tj = json.loads(Path(ec.resolve(f"{ec.SRC}/results/targets.json")).read_text())
    t_m = float(C["targets_gamma_rel"]["t_m"])
    rel_t = {"k1": tj["t_1"], "k2": tj["t_2"], "k4": t_m, "k3": tj["t_3"]}
    a = pd.read_csv(ec.resolve(f"{ec.SRC}/results/p2_samples.csv"))
    b = pd.read_csv(ec.resolve(f"{ec.P4}/results/k4_samples.csv"))
    x = pd.concat([a[a["arm"].isin(["k1", "k2", "k3", "unc"])], b[b["arm"] == "k4"]], ignore_index=True)
    x["gamma_pre_abs"] = x["gamma_pre"] + off
    x["gamma_post_abs"] = x["gamma_post"] + off
    x["target_abs"] = x["arm"].map(lambda s: rel_t[s] + off if s in rel_t else np.nan)
    for c in ("broken_pre", "broken_post"):
        x[c] = x[c].astype(str).str.lower().isin(("true", "1"))
    return x


def f6_compare(d, t, out_dir):
    old = old_model_frame()
    rng = np.random.default_rng(2)
    fig, axs = plt.subplots(1, 2, figsize=(COL_2, COL_2 * 0.5), sharey=True)
    for ax, which in zip(axs, ("pre", "post")):
        ytop = 3.6
        for model, off_x, color, marker in (("old", -0.03, "0.35", "s"), ("new", 0.03, None, "o")):
            if model == "old":
                groups = [(old["arm"] == s, old.loc[old["arm"] == s, "target_abs"].iloc[0], f"old {s}") for s in ("k1", "k2", "k4", "k3")]
                frame, gcol, bcol = old, f"gamma_{which}_abs", f"broken_{which}"
            else:
                groups = [(d["arm"] == a, t[k], a) for k, a in enumerate(ec.ARMS_L, start=1)]
                frame, gcol, bcol = d, f"gamma_{which}", f"broken_{which}"
            for m, tx, lab in groups:
                g = frame.loc[m & ~frame[bcol], gcol].to_numpy(float)
                nb = int((m & frame[bcol]).sum())
                c = color or COL[lab]
                ax.scatter(tx + off_x + jitter(rng, len(g), 0.012), g, s=4, color=c, alpha=0.6, lw=0, marker=marker, rasterized=True)
                if len(g):
                    ax.plot([tx + off_x - 0.025, tx + off_x + 0.025], [np.median(g)] * 2, color="black", lw=1.2)
                if nb:
                    ax.scatter([tx + off_x], [ytop], marker="x", s=8, color=RED, lw=0.7)
                    ax.text(tx + off_x, ytop - 0.08, f"x{nb}", fontsize=5.5, color=RED, ha="center")
        ax.plot([1.9, 3.1], [1.9, 3.1], "k--", lw=0.5)
        ax.set_xlabel("target gamma [J/m$^2$]")
        ax.set_title(f"F6 {which}: grey squares = current model, colored circles = v3 (x = broken)", fontsize=6)
    axs[0].set_ylabel("achieved gamma [J/m$^2$]")
    fig.text(0.5, -0.02, "current model: gamma_rel + label_offset, N allocation fixed (ALLOC_L); v3: N drawn per sample", ha="center", fontsize=6)
    axs[0].set_ylim(1.7, 3.75)
    savef(fig, "F6_compare_current_model", out_dir)


def f7_rediscovery(d, results_dir, out_dir):
    sk = pd.read_csv(f"{results_dir}/split_keys.csv", keep_default_na=False) if Path(f"{results_dir}/split_keys.csv").exists() else pd.read_csv(f"{ec.EV}/results/split_keys.csv", keep_default_na=False)
    key_sets = {s: set(sk.loc[(sk["split"] == s) & (sk["n_unmatched"] == 0), "key_post"]) for s in ("train", "val", "test")}
    res = d[(~d["broken_post"]) & (d["n_unmatched_post"] == 0)]
    cats = ["train", "val", "test", "multi_split", "enum_other", "novel"]
    colors = [OKABE_ITO[5], OKABE_ITO[3], OKABE_ITO[1], OKABE_ITO[4], "0.6", OKABE_ITO[6]]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(COL_2, COL_2 * 0.42), gridspec_kw=dict(width_ratios=[1.3, 1]))
    bottom = np.zeros(len(ec.ARMS))
    for c, col in zip(cats, colors):
        v = np.array([np.mean(res.loc[res["arm"] == a, "match_split"] == c) if (res["arm"] == a).any() else 0 for a in ec.ARMS])
        ax.bar(range(len(ec.ARMS)), v, bottom=bottom, color=col, label=c, lw=0)
        bottom += v
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"{a}\nn={int((res['arm'] == a).sum())}" for a in ec.ARMS], fontsize=6)
    ax.set_ylabel("share of resolved samples")
    ax.set_title(f"F7: match_split of post-relax structures (resolved non-broken: n={len(res)}; excluded: unassignable {int((d['match_split'] == 'unassignable').sum())}, broken_post {int(d['broken_post'].sum())})", fontsize=6)
    ax.legend(ncol=3, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    gen = set(res["key_post"])
    union = set().union(*key_sets.values())
    c_union = len(gen & union) / len(union)
    for j, s in enumerate(("train", "val", "test")):
        n, m = len(gen & key_sets[s]), len(key_sets[s])
        p, lo, hi = lib.wilson(n, m)
        ax2.errorbar([j], [p], yerr=[[p - lo], [hi - p]], fmt="o", color=colors[j], capsize=2)
        ax2.text(j + 0.1, p, f"{n}/{m}", fontsize=6, va="center")
    ax2.axhline(c_union, color="black", ls="--", lw=0.7)
    ax2.text(2.45, c_union, "chance = coverage of union", fontsize=5.5, va="bottom", ha="right")
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(["train", "val", "test"])
    ax2.set_xlim(-0.4, 2.6)
    ax2.set_ylabel("c_split = rediscovered distinct keys / split keys")
    ax2.set_title("coverage per split (all arms pooled; bars = Wilson 95%)", fontsize=6)
    savef(fig, "F7_rediscovery", out_dir)


def f8_overfit(results_dir, out_dir):
    p1, p2 = Path(f"{results_dir}/split_loss.csv"), Path(f"{results_dir}/val_curve.csv")
    if not (p1.exists() and p2.exists()):
        print(f"  F8: no input ({p1.name}: {p1.exists()}, {p2.name}: {p2.exists()}). Make it after the production output of E5 exists")
        return False
    sl = pd.read_csv(p1)
    vc = pd.read_csv(p2)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(COL_2, COL_2 * 0.4), gridspec_kw=dict(width_ratios=[1, 1.5]))
    reps = sl[sl["rep"].astype(str).str.isdigit()].copy()
    reps["loss"] = reps["loss"].astype(float)
    for j, s in enumerate(("train", "val", "test")):
        v = reps.loc[reps["split"] == s, "loss"].to_numpy()
        ax.bar(j, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, color=[OKABE_ITO[5], OKABE_ITO[3], OKABE_ITO[1]][j], capsize=3, lw=0)
        ax.scatter(np.full(len(v), j), v, s=6, color="black", zorder=3)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["train", "val", "test"])
    ax.set_ylabel("denoising loss (pos, MASTER only) [a.u.]")
    mt = reps.loc[reps["split"] == "test", "loss"].mean()
    mr = reps.loc[reps["split"] == "train", "loss"].mean()
    ax.set_title(f"F8: same t and noise seed for 3 splits; test/train = {mt / mr:.3f}  (n reps = {reps['rep'].nunique()})", fontsize=6)
    ax2.plot(vc["epoch"], vc["val_loss"], color=OKABE_ITO[3], lw=0.8)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("validation loss (training log) [a.u.]")
    ax2.set_title(f"val loss every {int(vc['epoch'].diff().median()) if len(vc) > 1 else '?'} epochs (n={len(vc)})", fontsize=6)
    savef(fig, "F8_overfit", out_dir)
    return True


def f9_relax(d, out_dir):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(COL_2, COL_2 * 0.4))
    for a_, col, lab, ylab in ((ax, "d_gamma_relax", "d_gamma_relax", "gamma_post - gamma_pre [J/m$^2$]"), (ax2, "max_disp_relax", "max_disp", "max atomic displacement on relaxation [A]")):
        data, ns = [], []
        for a in ec.ARMS:
            m = (d["arm"] == a) & ~d["broken_post"] & d[col].notna()
            data.append(d.loc[m, col].to_numpy(float))
            ns.append(int(m.sum()))
        bp = a_.boxplot(data, positions=range(5), widths=0.5, showfliers=True, patch_artist=True, flierprops=dict(markersize=2, alpha=0.5))
        for patch, a in zip(bp["boxes"], ec.ARMS):
            patch.set_facecolor(COL[a])
            patch.set_alpha(0.6)
        a_.set_xticks(range(5))
        a_.set_xticklabels([f"{a}\nn={n}" for a, n in zip(ec.ARMS, ns)], fontsize=6)
        a_.set_ylabel(ylab)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_title(f"F9: relaxation shift of gamma (non-broken_post; excluded broken_post = {int(d['broken_post'].sum())})", fontsize=6.5)
    ax2.set_title("F9: max displacement", fontsize=6.5)
    savef(fig, "F9_relax", out_dir)


def f10_e749(d, t, results_dir, ylim, out_dir):
    """F10 (reference, description only): gamma_pre of L1 and L4 at the production epoch 664 (i<64) and the final epoch 749. Same y range as F1, band of +-0.10. Median and broken count are shown."""
    p = Path(f"{results_dir}/e749_samples.csv")
    if not p.exists():
        print(f"  F10: no input ({p.name}). Make it after the single points of E1b (e1b_sp.sbatch) exist")
        return False
    e7 = pd.read_csv(p)
    e7["broken_pre"] = e7["broken_pre"].astype(str).str.lower().isin(("true", "1"))
    rng = np.random.default_rng(10)
    fig, ax = plt.subplots(figsize=(COL_1 * 1.5, COL_1 * 1.1))
    pos = {("L1", 664): 1.0, ("L1", 749): 2.0, ("L4", 664): 3.6, ("L4", 749): 4.6}
    ytop = ylim[1] - 0.02 * (ylim[1] - ylim[0])
    for arm, k in (("L1", 1), ("L4", 4)):
        ax.axhspan(t[k] - ec.HIT_A, t[k] + ec.HIT_A, color=COL[arm], alpha=0.13, lw=0)
        ax.axhline(t[k], color=COL[arm], lw=0.6, ls=":")
        for ep, frame in ((664, d[(d["arm"] == arm) & (d["i"] < 64)].rename(columns={"gamma_pre": "g", "broken_pre": "b"})),
                          (749, e7[e7["arm"] == arm].rename(columns={"gamma_pre": "g", "broken_pre": "b"}))):
            g = frame.loc[~frame["b"], "g"].to_numpy(float)
            g = g[np.isfinite(g)]
            nb = int(frame["b"].sum())
            x = pos[(arm, ep)]
            ax.scatter(x + jitter(rng, len(g), 0.2), g, s=6, color=COL[arm], alpha=0.8 if ep == 664 else 0.45, lw=0, rasterized=True, marker="o" if ep == 664 else "s")
            if len(g):
                ax.boxplot([g], positions=[x], widths=0.6, showfliers=False, manage_ticks=False, medianprops=dict(color="black", lw=1.0), boxprops=dict(lw=0.6),
                           whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
                ax.text(x + 0.35, np.median(g), f"{np.median(g):.3f}", fontsize=6, va="center")
            if nb:
                ax.scatter([x], [ytop], marker="x", s=8, color=RED, lw=0.7)
                ax.text(x, ytop - 0.045 * (ylim[1] - ylim[0]), f"x {nb}", fontsize=6, color=RED, ha="center")
    ax.set_xticks(list(pos.values()))
    ax.set_xticklabels([f"{a}\nepoch {e}\nn={int((((d['arm'] == a) & (d['i'] < 64) & ~d['broken_pre']).sum()) if e == 664 else ((e7['arm'] == a) & ~e7['broken_pre']).sum())}" for (a, e) in pos], fontsize=6)
    ax.set_xlim(0.3, 5.5)
    ax.set_ylim(*ylim)
    ax.set_ylabel("gamma_pre [J/m$^2$]")
    ax.set_title("F10 (reference): epoch 664 (production, i<64) vs epoch 749 (final); x = broken", fontsize=6)
    savef(fig, "F10_epoch664_vs_749", out_dir)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=f"{ec.EV}/results")
    ap.add_argument("--out-dir", default=f"{ec.EV}/figures")
    ap.add_argument("--ev-root", default=ec.EV, help="location of gen/ for deciding pairing (prior sha)")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    setup_style()
    d = read_eval(f"{args.results_dir}/eval_samples.csv")
    t = ec.load_targets()
    train_g = np.array([r["gamma"] for r in ec.read_split("train")])
    only = set(x for x in args.only.split(",") if x)
    want = lambda n: (not only) or (n in only)  # noqa: E731
    out_dir = args.out_dir
    pairing = e3.pairing_status(args.ev_root)["status"]
    print(f"e7_figures: n={len(d)} pairing={pairing} out={out_dir}")
    ylim = ylim_shared(d, train_g)
    if want("F1"):
        tracking_fig(d, t, train_g, "pre", ylim, "F1", out_dir)
    if want("F2"):
        tracking_fig(d, t, train_g, "post", ylim, "F2", out_dir)
    if want("F3"):
        f3_pairs(d, t, out_dir, pairing)
    if want("F4"):
        f4_target_vs_achieved(d, t, out_dir)
    if want("F5"):
        f5_health(d, out_dir)
    if want("F6"):
        f6_compare(d, t, out_dir)
    if want("F7"):
        f7_rediscovery(d, args.results_dir, out_dir)
    ok8 = True
    if want("F8"):
        ok8 = f8_overfit(args.results_dir, out_dir)
    if want("F9"):
        f9_relax(d, out_dir)
    if want("F10"):
        f10_e749(d, t, args.results_dir, ylim, out_dir)
    print("E7_FIGURES_DONE")
    return 0 if ok8 else 3


if __name__ == "__main__":
    sys.exit(main())
