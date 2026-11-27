#!/usr/bin/env python
"""novel_only_tracking.py - recount the tracking of the v3 evaluation using only the configurations that do not match the training set (description only; no PASS/FAIL and no verdict on whether tracking exists).

Inputs (existing, read-only; no new generation or relaxation): EV/results/{eval_samples.csv, judge.json, estimates.json, targets.json, split_keys.csv}
Outputs (new only): EV/results/novel_only/{summary.json, novel_only_tables.md, group_labels.csv, fig_novel_only_tracking.png/.pdf}

Definition of the groups (source in code: e_common.classify_match, e3_aggregate)
  match_split is decided by key_post (placement signature of SiteModel) of the structure "after relaxation". The same groups (by post-relaxation key) are used for the gamma_pre aggregation.
  novel_strict   : match_split == "novel" (n_unmatched_post=0 and in neither the key sets of train/val/test nor enum_keys_post = outside the enumerated space). The "novel 47" of the notes
  non_train      : n_unmatched_post=0 and key_post is not in the key set of train (val, test, enum_other, novel, and multi_split not containing train)
  train_match    : match_split == "train" (the "403" of the notes)
  all            : all non-broken_post samples (same population as arm_stats of estimates.json)
  other_nontrain : for the figure. unassignable plus everything that is neither novel_strict nor train_match
Definition of the statistics
  The target t_k of level k is in targets.json. L samples only (U has no target). Median and IQR use the numpy.quantile default (linear).
  Spearman(k, gamma): scipy.stats.spearmanr. The 95% CI is a bootstrap with 10,000 resamplings of the samples with replacement and default_rng(BOOT_SEED) (percentile method; resamples with only one level of k are excluded as NaN and counted).
  hit: |gamma - t_k| <= 0.10 (e_common.HIT_A). The denominator is the number of non-broken samples of that arm. The difference uses the Newcombe 95% CI (e4_lib.newcombe_diff = same as the existing estimates.json).
  Pair analysis: uses e4_judge.make_table and e4_lib (T_of, perm_null, tied_info) as they are. Remaining samples = L samples that are in_range, non-broken and belong to the group. Tied pairs (identical by coordinates) are excluded.
         The permutation null nq uses default_rng(0) and 10,000 permutations (same as judge.json). thr_in is only copied from judge.json "for reference" and is not used for verdicts.
Usage (mace-mh env, CPU): python novel_only_tracking.py [--overwrite]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

import e_common as ec  # noqa: E402
import e4_lib as lib  # noqa: E402
from e4_judge import make_table, read_eval  # noqa: E402

EV = ec.EV
RES = f"{EV}/results"
OUT = f"{RES}/novel_only"
BOOT_SEED = 0
N_BOOT = 10000
GROUPS = ("novel_strict", "non_train", "train_match", "all")
LEVEL_ARMS = ec.ARMS_L


# ----------------------------------------------------------------------------------------------
def build_groups(d: pd.DataFrame, train_keys: set) -> dict:
    nunp = pd.to_numeric(d["n_unmatched_post"], errors="coerce")
    resolved = (~d["broken_post"]) & (nunp == 0)
    g = {}
    g["novel_strict"] = (d["match_split"] == "novel") & ~d["broken_post"]
    g["train_match"] = (d["match_split"] == "train") & ~d["broken_post"]
    g["non_train"] = resolved & ~d["key_post"].isin(train_keys)
    g["all"] = ~d["broken_post"]
    g["other_nontrain"] = ~(g["novel_strict"] | g["train_match"])
    return {k: v.to_numpy(bool) for k, v in g.items()}


def level_stats(v: np.ndarray) -> dict:
    v = np.asarray(v, float)
    if len(v) == 0:
        return dict(n=0, median=None, q25=None, q75=None, min=None, max=None)
    return dict(n=int(len(v)), median=float(np.median(v)), q25=float(np.quantile(v, 0.25)), q75=float(np.quantile(v, 0.75)),
                min=float(v.min()), max=float(v.max()))


def spearman_boot(k, g, rng, n_boot=N_BOOT):
    k, g = np.asarray(k, float), np.asarray(g, float)
    n = len(k)
    if n < 3 or len(np.unique(k)) < 2:
        return dict(n=int(n), rho=None, ci95=[None, None], n_boot_valid=0, n_levels=int(len(np.unique(k))))
    rho = float(spearmanr(k, g)[0])
    idx = rng.integers(0, n, size=(n_boot, n))
    kk, gg = k[idx], g[idx]
    rk, rg = rankdata(kk, axis=1), rankdata(gg, axis=1)
    rk -= rk.mean(axis=1, keepdims=True)
    rg -= rg.mean(axis=1, keepdims=True)
    den = np.sqrt((rk ** 2).sum(1) * (rg ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (rk * rg).sum(1) / den
    r = r[np.isfinite(r)]
    lo, hi = (float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))) if len(r) else (None, None)
    return dict(n=int(n), rho=rho, ci95=[lo, hi], n_boot_valid=int(len(r)), n_levels=int(len(np.unique(k))))


def pair_block(d: pd.DataFrame, which: str, gmask: np.ndarray, thr_in: float, n_perm: int) -> dict:
    """Pair analysis restricted to the group gmask (same length as d). L samples only. Same procedure as judge_table(mode=paired) (e4_lib.py:210-225)."""
    tab = make_table(d, which)
    L = tab["arm"] >= 1
    k, i, g = tab["arm"][L], tab["i"][L], tab["g"][L]
    broken, inr, tg = tab["broken"][L], tab["inr"][L], tab["tg"][L]
    gm = gmask[L]
    rem = inr & ~broken & gm
    tied, n_elig = lib.tied_info(i, rem, tg)
    in_tied = np.isin(i, list(tied)) if tied else np.zeros(len(i), bool)
    uni = rem & ~in_tied
    out = dict(n_L_samples_in_group=int((gm & ~broken).sum()), n_remaining_inrange=int(rem.sum()))
    # distribution of the number of remaining samples per pair (remaining = inr and non-broken and in the group)
    cnt = pd.Series(i[rem]).value_counts()
    all_pairs = np.unique(i)
    per_pair = np.array([int(cnt.get(p, 0)) for p in all_pairs])
    out["n_pairs_total"] = int(len(all_pairs))
    out["pairs_by_n_remaining"] = {str(m): int((per_pair == m).sum()) for m in (0, 1, 2, 3, 4)}
    out["n_pairs_ge2"] = int((per_pair >= 2).sum())
    out["n_pairs_ge3"] = int((per_pair >= 3).sum())
    out["n_pairs_all4"] = int((per_pair == 4).sum())
    # version that ignores inr (for reference)
    cnt2 = pd.Series(i[gm & ~broken]).value_counts()
    pp2 = np.array([int(cnt2.get(p, 0)) for p in all_pairs])
    out["pairs_by_n_group_ignoring_inrange"] = {str(m): int((pp2 == m).sum()) for m in (0, 1, 2, 3, 4)}
    # pairs in which both ends (L1 and L4) remain
    s1 = set(i[rem & (k == 1)].tolist())
    s4 = set(i[rem & (k == 4)].tolist())
    out["n_pairs_L1_and_L4"] = int(len(s1 & s4))
    out["n_pairs_adjacent"] = {f"L{a}-L{a+1}": int(len(set(i[rem & (k == a)].tolist()) & set(i[rem & (k == a + 1)].tolist()))) for a in (1, 2, 3)}
    out["n_pairs_eligible_ge2_before_tied_removal"] = int(n_elig)
    out["n_pairs_tied"] = int(len(tied))
    out["n_samples_in_T"] = int(uni.sum())
    # agreement and disagreement of sample pairs within a pair (order of k versus order of gamma)
    conc = disc = tie = 0
    ku, iu, gu = k[uni], i[uni], g[uni]
    for p in np.unique(iu):
        m = iu == p
        kp, gp = ku[m], gu[m]
        for a in range(len(kp)):
            for b in range(a + 1, len(kp)):
                if kp[a] == kp[b]:
                    continue
                s = np.sign(kp[b] - kp[a]) * np.sign(gp[b] - gp[a])
                if s > 0:
                    conc += 1
                elif s < 0:
                    disc += 1
                else:
                    tie += 1
    out["within_pair_sample_pairs"] = dict(concordant=conc, discordant=disc, tie=tie, total=conc + disc + tie)
    # T and the permutation null
    ku, iu, gu = k[uni], i[uni], g[uni]
    n_in_groups = int(len(lib._drop_small(iu, ku, gu)[0])) if len(ku) else 0
    out["n_samples_in_groups_ge2"] = n_in_groups
    if n_in_groups >= 3:
        T = lib.T_of(ku, iu, gu)
        nq = lib.perm_null(ku, iu, gu, np.random.default_rng(0), n_perm)
        out.update(T=None if np.isnan(T) else float(T), nq=None if np.isnan(nq) else float(nq), n_perm=n_perm, perm_seed=0)
    else:
        out.update(T=None, nq=None, n_perm=n_perm, perm_seed=0, note="fewer than 3 remaining samples (T undefined)")
    out["thr_in_reference_only"] = thr_in
    return out


def hit_counts(gam, t_k):
    gam = np.asarray(gam, float)
    return int((np.abs(gam - t_k) <= ec.HIT_A).sum()), int(len(gam))


def fmt(x, nd=3):
    return "NA" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


# ----------------------------------------------------------------------------------------------
def make_figure(d, groups, t, out_dir, summary):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import matplotlib.transforms as mtrans

    from paperfig import COL_2, OKABE_ITO, save_fig, setup_style

    setup_style()
    spec = [("train_match", OKABE_ITO[5], -0.27, "train-matched"), ("other_nontrain", "0.55", 0.0, "other"), ("novel_strict", OKABE_ITO[6], 0.27, "novel")]
    # "other" in the figure = neither train_match nor novel (val/test/enum/multi/unassignable).
    fig, axes = plt.subplots(1, 2, figsize=(COL_2, COL_2 * 0.46), sharey=True)
    rng = np.random.default_rng(0)
    allg = np.concatenate([d["gamma_pre"].to_numpy(float), d["gamma_post"].to_numpy(float)])
    allg = allg[np.isfinite(allg)]
    ylo, yhi = float(min(allg.min(), min(t.values()))), float(max(allg.max(), max(t.values())))
    pad = 0.04 * (yhi - ylo)
    for ax, which, title in zip(axes, ("pre", "post"), ("(a) before relaxation", "(b) after relaxation")):
        for gname, col, off, lab in spec:
            for k in (1, 2, 3, 4):
                m = groups[gname] & (d["arm"] == f"L{k}").to_numpy() & ~d[f"broken_{which}"].to_numpy()
                v = d.loc[m, f"gamma_{which}"].to_numpy(float)
                if gname == "other_nontrain":
                    m = m  # same formula (defined above)
                x = k + off + rng.uniform(-0.07, 0.07, size=len(v))
                big = gname == "novel_strict"
                ax.scatter(x, v, s=9 if big else 3.5, color=col, alpha=0.9 if big else 0.55, linewidths=0.3 if big else 0,
                           edgecolors="black" if big else "none", zorder=3 if big else 2, rasterized=True)
                if len(v):
                    ax.hlines(np.median(v), k + off - 0.11, k + off + 0.11, color="black" if big else col, lw=1.4, zorder=4)
                trans = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
                ax.text(k + off, 0.012, str(len(v)), transform=trans, ha="center", va="bottom", fontsize=5.5, color=col if not big else "black")
        for k in (1, 2, 3, 4):
            ax.hlines(t[k], k - 0.42, k + 0.42, color="black", ls="--", lw=0.8, zorder=1)
            ax.text(k - 0.43, t[k], f"t{k}", fontsize=5.5, ha="right", va="center")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xticklabels([f"L{k}\n(target {t[k]:.3f})" for k in (1, 2, 3, 4)], fontsize=6)
        ax.set_xlim(0.45, 4.6)
        ax.set_ylim(ylo - 0.10 * (yhi - ylo), yhi + pad)
        ax.set_xlabel("conditioning level (target gamma [J/m$^2$])")
        ax.set_title(title)
    axes[0].set_ylabel("gamma [J/m$^2$]")
    n_by = {gname: int((groups[gname] & d["arm"].isin(LEVEL_ARMS).to_numpy()).sum()) for gname in ("train_match", "other_nontrain", "novel_strict")}
    handles = [Line2D([], [], marker="o", ls="", color=OKABE_ITO[5], ms=3, label=f"train-matched (L samples n={n_by['train_match']})"),
               Line2D([], [], marker="o", ls="", color="0.55", ms=3, label=f"other: val/test/enum/unassignable (n={n_by['other_nontrain']})"),
               Line2D([], [], marker="o", ls="", color=OKABE_ITO[6], mec="black", mew=0.3, ms=4, label=f"novel (n={n_by['novel_strict']})"),
               Line2D([], [], color="black", ls="--", lw=0.8, label="target t$_k$"),
               Line2D([], [], color="black", lw=1.4, label="median of the group (numbers = n per group)")]
    axes[1].legend(handles=handles, loc="upper left", fontsize=5.5, handlelength=1.2)
    fig.tight_layout()
    save_fig(fig, "fig_novel_only_tracking", out_dir, pdf=True)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing outputs under results/novel_only/ (only its own outputs)")
    args = ap.parse_args()
    t0 = time.time()
    out_dir = Path(OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in ("summary.json", "novel_only_tables.md", "group_labels.csv", "fig_novel_only_tracking.png", "fig_novel_only_tracking.pdf"):
        if (out_dir / f).exists() and not args.overwrite:
            ec.fatal(f"{out_dir / f} already exists (use --overwrite to overwrite)")

    d = read_eval(f"{RES}/eval_samples.csv")
    d["n_unmatched_post"] = pd.to_numeric(d["n_unmatched_post"], errors="coerce")
    d["n_unmatched_pre"] = pd.to_numeric(d["n_unmatched_pre"], errors="coerce")
    judge = json.loads(Path(f"{RES}/judge.json").read_text())
    est = json.loads(Path(f"{RES}/estimates.json").read_text())
    t = ec.load_targets()
    thr_in = float(judge["G_72_K"]["thr_in"])
    n_perm = int(judge["n_perm"])
    sk = pd.read_csv(f"{RES}/split_keys.csv", keep_default_na=False)
    key_sets = {s: set(sk.loc[(sk["split"] == s) & (sk["n_unmatched"] == 0), "key_post"]) for s in ("train", "val", "test")}
    groups = build_groups(d, key_sets["train"])
    summary = dict(created=time.strftime("%FT%T"), script=f"{EV}/scripts/novel_only_tracking.py", n_samples=int(len(d)),
                   boot_seed=BOOT_SEED, n_boot=N_BOOT, perm_seed=0, n_perm=n_perm, thr_in_reference_only=thr_in,
                   targets={f"t_{k}": t[k] for k in (1, 2, 3, 4)}, source=dict(eval_samples=f"{RES}/eval_samples.csv", judge=f"{RES}/judge.json",
                                                                                estimates=f"{RES}/estimates.json", split_keys=f"{RES}/split_keys.csv"))

    # ---- 1. definitions and counts -------------------------------------------------------------------------
    nunp = d["n_unmatched_post"]
    ms_counts = d["match_split"].value_counts().to_dict()
    nov = groups["novel_strict"]
    nt = groups["non_train"]
    nontrain_all = ~groups["train_match"]
    defs = dict(
        n_total=int(len(d)), match_split_counts={k if k else "(empty=broken_post)": int(v) for k, v in ms_counts.items()},
        n_train_match=int(groups["train_match"].sum()), n_novel_strict=int(nov.sum()), n_non_train_resolved=int(nt.sum()),
        n_not_train_match=int(nontrain_all.sum()),
        n_unassignable=int((d["match_split"] == "unassignable").sum()),
        distinct_key_post_novel_strict=int(d.loc[nov, "key_post"].nunique()),
        distinct_key_post_non_train=int(d.loc[nt, "key_post"].nunique()),
        distinct_key_post_train_match=int(d.loc[groups["train_match"], "key_post"].nunique()),
        distinct_key_post_all_resolved=int(d.loc[(~d["broken_post"]) & (nunp == 0), "key_post"].nunique()),
        novel_by_arm={a: int((nov & (d["arm"] == a).to_numpy()).sum()) for a in ec.ARMS},
        non_train_by_arm={a: int((nt & (d["arm"] == a).to_numpy()).sum()) for a in ec.ARMS},
        train_match_by_arm={a: int((groups["train_match"] & (d["arm"] == a).to_numpy()).sum()) for a in ec.ARMS},
        n_multi_split_without_train=int(((d["match_split"] == "multi_split") & nt).sum()),
        novel_with_key_pre_in_train_keys=int((nov & (d["n_unmatched_pre"] == 0).to_numpy() & d["key_pre"].isin(key_sets["train"]).to_numpy()).sum()),
        novel_with_key_pre_unresolved=int((nov & (d["n_unmatched_pre"] != 0).to_numpy()).sum()),
        relation_note="not_train_match(173) = sum of the counts of unassignable+val+test+multi_split+enum_other+novel. These are sample counts, not numbers of distinct configurations (novel 47 is also a count)",
    )
    defs["distinct_key_post_by_arm_novel"] = {a: int(d.loc[nov & (d["arm"] == a).to_numpy(), "key_post"].nunique()) for a in ec.ARMS}
    summary["definitions"] = defs

    # ---- baseline check: reproduce the existing estimates.json and judge.json on the whole population ----------------------------
    chk = dict(median_maxabs_diff=0.0, hit_maxabs_diff=0.0)
    for which in ("pre", "post"):
        for a in ec.ARMS:
            m = (d["arm"] == a).to_numpy() & ~d[f"broken_{which}"].to_numpy()
            med = float(np.median(d.loc[m, f"gamma_{which}"]))
            chk["median_maxabs_diff"] = max(chk["median_maxabs_diff"], abs(med - est["arm_stats"][which][a]["median"]))
        for k in (1, 2, 3, 4):
            m = (d["arm"] == f"L{k}").to_numpy() & ~d[f"broken_{which}"].to_numpy()
            x, n = hit_counts(d.loc[m, f"gamma_{which}"], t[k])
            e = est["hit_rate"][which][f"L{k}"]
            chk["hit_maxabs_diff"] = max(chk["hit_maxabs_diff"], abs(x - e["n_hit"]), abs(n - e["n"]))
    base = {}
    for which, gate in (("pre", "G_72_1"), ("post", "G_72_2")):
        pb = pair_block(d, which, groups["all"], thr_in, n_perm)
        base[which] = dict(T=pb["T"], nq=pb["nq"], judge_T=judge[gate]["T"], judge_nq=judge[gate]["nq"],
                           abs_diff_T=abs(pb["T"] - judge[gate]["T"]), abs_diff_nq=abs(pb["nq"] - judge[gate]["nq"]),
                           n_samples_in_T=pb["n_samples_in_T"], judge_n_samples=judge[gate]["n_samples"],
                           n_pairs_tied=pb["n_pairs_tied"], judge_n_pairs_tied=judge[gate]["n_pairs_tied"])
        if base[which]["abs_diff_T"] > 1e-9 or base[which]["abs_diff_nq"] > 1e-9 or pb["n_samples_in_T"] != judge[gate]["n_samples"]:
            summary["baseline_check"] = dict(estimates=chk, pair=base)
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float) + "\n")
            ec.fatal(f"baseline check failed: cannot reproduce T/nq/n of judge.json on the whole population {base[which]}")
    if chk["median_maxabs_diff"] > 1e-9 or chk["hit_maxabs_diff"] > 0:
        ec.fatal(f"baseline check failed: cannot reproduce the medians and hit of estimates.json {chk}")
    summary["baseline_check"] = dict(estimates=chk, pair=base, note="baseline check: the existing estimates.json (medians, hit) and judge.json (T, nq, n) were reproduced on the whole population (all)")

    # ---- 2. statistics per level ------------------------------------------------------------------------
    summary["level_stats"] = {}
    for which in ("pre", "post"):
        summary["level_stats"][which] = {}
        for gname in GROUPS:
            summary["level_stats"][which][gname] = {}
            for a in ec.ARMS:
                m = groups[gname] & (d["arm"] == a).to_numpy() & ~d[f"broken_{which}"].to_numpy()
                st = level_stats(d.loc[m, f"gamma_{which}"].to_numpy(float))
                st["target"] = t[ec.K_OF[a]] if a in ec.K_OF else None
                st["median_minus_target"] = (st["median"] - st["target"]) if (st["median"] is not None and st["target"] is not None) else None
                summary["level_stats"][which][gname][a] = st
    # Spearman (k vs gamma)
    rng = np.random.default_rng(BOOT_SEED)
    summary["spearman_k_gamma"] = {}
    for which in ("pre", "post"):
        summary["spearman_k_gamma"][which] = {}
        for gname in GROUPS:
            Lm = groups[gname] & d["arm"].isin(LEVEL_ARMS).to_numpy() & ~d[f"broken_{which}"].to_numpy()
            kk = d.loc[Lm, "arm"].map(ec.K_OF).to_numpy(float)
            gg = d.loc[Lm, f"gamma_{which}"].to_numpy(float)
            res_all = spearman_boot(kk, gg, rng)
            Lr = Lm & (d["in_range"] == True).to_numpy()  # noqa: E712
            kr = d.loc[Lr, "arm"].map(ec.K_OF).to_numpy(float)
            gr = d.loc[Lr, f"gamma_{which}"].to_numpy(float)
            res_inr = spearman_boot(kr, gr, rng)
            summary["spearman_k_gamma"][which][gname] = dict(all_L_samples=res_all, in_range_only=res_inr)

    # ---- 2c. hit rate (compare L_k with U restricted to novel) ---------------------------------------------
    summary["hit_rate"] = {}
    for which in ("pre", "post"):
        summary["hit_rate"][which] = {}
        for gname in ("novel_strict", "non_train", "all"):
            hb = {}
            Um = groups[gname] & (d["arm"] == "U").to_numpy() & ~d[f"broken_{which}"].to_numpy()
            gu = d.loc[Um, f"gamma_{which}"].to_numpy(float)
            Uall = (d["arm"] == "U").to_numpy() & ~d[f"broken_{which}"].to_numpy()
            gu_all = d.loc[Uall, f"gamma_{which}"].to_numpy(float)
            for k in (1, 2, 3, 4):
                m = groups[gname] & (d["arm"] == f"L{k}").to_numpy() & ~d[f"broken_{which}"].to_numpy()
                xl, nl = hit_counts(d.loc[m, f"gamma_{which}"], t[k])
                xu, nu = hit_counts(gu, t[k])
                p, lo, hi = lib.wilson(xl, nl)
                pu, lou, hiu = lib.wilson(xu, nu)
                dd, dlo, dhi = lib.newcombe_diff(xl, nl, xu, nu) if nl and nu else (float("nan"),) * 3
                xa, na = hit_counts(gu_all, t[k])
                d2, d2lo, d2hi = lib.newcombe_diff(xl, nl, xa, na) if nl and na else (float("nan"),) * 3
                hb[f"L{k}"] = dict(n=nl, n_hit=xl, hit=p, hit_wilson95=[lo, hi],
                                   U_same_group_n=nu, U_same_group_n_hit=xu, U_same_group_hit=pu, U_same_group_wilson95=[lou, hiu],
                                   diff_vs_U_same_group=dd, diff_newcombe95=[dlo, dhi],
                                   supplementary_vs_U_all=dict(U_n=na, U_n_hit=xa, diff=d2, diff_newcombe95=[d2lo, d2hi]))
            summary["hit_rate"][which][gname] = hb

    # ---- 3. pair analysis --------------------------------------------------------------------------------
    summary["pair_analysis"] = {}
    for which in ("pre", "post"):
        summary["pair_analysis"][which] = {}
        for gname in ("novel_strict", "non_train", "train_match", "all"):
            summary["pair_analysis"][which][gname] = pair_block(d, which, groups[gname], thr_in, n_perm)

    # ---- outputs ---------------------------------------------------------------------------------------
    lab = d[["arm", "i", "N", "match_split", "key_post", "gamma_pre", "gamma_post", "in_range"]].copy()
    for gname in ("novel_strict", "non_train", "train_match"):
        lab[gname] = groups[gname]
    lab.to_csv(out_dir / "group_labels.csv", index=False)
    write_tables(summary, out_dir / "novel_only_tables.md")
    make_figure(d, groups, t, str(out_dir), summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float) + "\n")
    print(f"NOVEL_ONLY_DONE elapsed={time.time() - t0:.0f}s -> {out_dir}")
    return 0


def write_tables(S: dict, path: Path):
    L = []
    D = S["definitions"]
    L.append("# Recount of tracking restricted to novel (description only; no verdict)\n")
    L.append(f"- generated: {S['created']} / script: `{S['script']}`")
    L.append(f"- inputs: `{S['source']['eval_samples']}` and others. bootstrap seed={S['boot_seed']}, {S['n_boot']} resamplings; permutation seed={S['perm_seed']}, {S['n_perm']} permutations")
    L.append("- group definitions: novel_strict = match_split==novel (the post-relaxation key is in none of train/val/test and the enumerated space) / non_train = the post-relaxation key is not in the key set of train (unassignable is not included) / train_match = match_split==train / all = all samples. match_split is decided from the relaxed structure, so the same groups are used for gamma_pre\n")
    L.append("## Counts\n")
    L.append(f"- total {D['n_total']}. match_split: {D['match_split_counts']}")
    L.append(f"- train_match {D['n_train_match']} / novel_strict {D['n_novel_strict']} (distinct key {D['distinct_key_post_novel_strict']}) / non_train {D['n_non_train_resolved']} (distinct key {D['distinct_key_post_non_train']}) / everything except train (including unassignable) {D['n_not_train_match']}")
    L.append(f"- novel by arm: {D['novel_by_arm']}, non_train: {D['non_train_by_arm']}, train_match: {D['train_match_by_arm']}\n")
    for which in ("pre", "post"):
        L.append(f"## gamma_{which} (J/m²) by level: n, median, IQR (q25-q75)\n")
        L.append("| group | arm | target | n | median | q25 | q75 | median - target |")
        L.append("|---|---|---|---|---|---|---|---|")
        for g in GROUPS:
            for a in ec.ARMS:
                s = S["level_stats"][which][g][a]
                L.append(f"| {g} | {a} | {fmt(s['target'])} | {s['n']} | {fmt(s['median'])} | {fmt(s['q25'])} | {fmt(s['q75'])} | {fmt(s['median_minus_target'])} |")
        L.append("")
    L.append("## Spearman(level k, gamma) (95% CI by sample bootstrap; samples are resampled ignoring the pair structure)\n")
    L.append("| time point | group | subset | n | rho | 95% CI | valid resamples |")
    L.append("|---|---|---|---|---|---|---|")
    for which in ("pre", "post"):
        for g in GROUPS:
            for key, name in (("all_L_samples", "all L samples"), ("in_range_only", "in_range only")):
                r = S["spearman_k_gamma"][which][g][key]
                L.append(f"| {which} | {g} | {name} | {r['n']} | {fmt(r['rho'])} | [{fmt(r['ci95'][0])}, {fmt(r['ci95'][1])}] | {r['n_boot_valid']} |")
    L.append("")
    L.append("## hit rate (|gamma - t_k| <= 0.10): difference between L_k and U (restricted to the same group) (Newcombe 95% CI)\n")
    L.append("| time point | group | level | n(L) | hit(L) | n(U, same group) | hit(U, same group) | difference | 95% CI | reference: difference vs the whole U (U n) | 95% CI |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for which in ("pre", "post"):
        for g in ("novel_strict", "non_train", "all"):
            for k in (1, 2, 3, 4):
                h = S["hit_rate"][which][g][f"L{k}"]
                sp = h["supplementary_vs_U_all"]
                L.append(f"| {which} | {g} | L{k} | {h['n']} | {h['n_hit']}/{h['n']}={fmt(h['hit'])} | {h['U_same_group_n']} | {h['U_same_group_n_hit']}/{h['U_same_group_n']} | {fmt(h['diff_vs_U_same_group'])} | "
                         f"[{fmt(h['diff_newcombe95'][0])}, {fmt(h['diff_newcombe95'][1])}] | {fmt(sp['diff'])} (U n={sp['U_n']}) | [{fmt(sp['diff_newcombe95'][0])}, {fmt(sp['diff_newcombe95'][1])}] |")
    L.append("")
    L.append("## Pair analysis (L1-L4 with the same seed and N). thr_in is copied for reference only and not used for verdicts\n")
    L.append(f"- thr_in (value in judge.json, calibrated in the overall design) = {fmt(S['thr_in_reference_only'], 4)}\n")
    L.append("| time point | group | remaining samples (inr, non-broken) | pairs per number of remaining {0,1,2,3,4} | pairs>=2 | pairs=4 | L1&L4 pairs | tied pairs | remaining (excluding tied) | samples contributing to T (within pairs>=2) | agree/disagree/equal (sample pairs within a pair) | T | nq(q97.5) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for which in ("pre", "post"):
        for g in ("novel_strict", "non_train", "train_match", "all"):
            p = S["pair_analysis"][which][g]
            w = p["within_pair_sample_pairs"]
            L.append(f"| {which} | {g} | {p['n_remaining_inrange']} | {list(p['pairs_by_n_remaining'].values())} | {p['n_pairs_ge2']} | {p['n_pairs_all4']} | {p['n_pairs_L1_and_L4']} | {p['n_pairs_tied']} | "
                     f"{p['n_samples_in_T']} | {p['n_samples_in_groups_ge2']} | {w['concordant']}/{w['discordant']}/{w['tie']} | {fmt(p.get('T'))} | {fmt(p.get('nq'))} |")
    L.append("")
    L.append("## Baseline check (reproducing the existing results on the whole population)\n")
    L.append(f"- maximum absolute difference from the medians of estimates.json {S['baseline_check']['estimates']['median_maxabs_diff']:.2e}; maximum difference of n and n_hit of hit {S['baseline_check']['estimates']['hit_maxabs_diff']}")
    for which, b in S["baseline_check"]["pair"].items():
        L.append(f"- {which}: T={b['T']:.6f} (judge {b['judge_T']:.6f}) nq={b['nq']:.6f} (judge {b['judge_nq']:.6f}) n samples {b['n_samples_in_T']} (judge {b['judge_n_samples']})")
    Path(path).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
