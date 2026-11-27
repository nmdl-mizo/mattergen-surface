#!/usr/bin/env python
"""e4_judge.py - production verdicts and estimates. Inputs are eval_samples.csv, calibration.json and prior_sha.csv (to decide whether pairing holds).

Subcommands:
  judge      EV/results/judge.json (discriminability, soundness, tracking verdict (gamma_pre, primary) and tracking verdict (gamma_post, secondary)). Writes pairing (paired|stratified).
             prior sha agrees for all pairs of L1-L4 (U for i<64) -> pair analysis; any single mismatch -> N-stratified analysis (the preregistered alternative; both are not produced and then chosen between).
             **Before looking at judge.json, present the figures to the user. The figure script e7_figures.py does not read judge.json.**
  estimates  EV/results/estimates.json (estimates not used for verdicts: per-arm medians and 95% CI, Delta41 and the ratio, d_i, hit rate and its difference from U (Newcombe 95% CI),
             Spearman(k, Delta gamma_relax), Spearman(k, gamma_config); rediscovery is in e6).
The permutation null uses 10,000 permutations and numpy.random.default_rng(0) (the two tracking verdicts each start from default_rng(0) separately). Usage (mace-mh env, CPU): python e4_judge.py judge | estimates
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
from scipy.stats import spearmanr  # noqa: E402

import e3_aggregate as e3  # noqa: E402
import e4_lib as lib  # noqa: E402
import e_common as ec  # noqa: E402

ARM_ID = {"U": 0, "L1": 1, "L2": 2, "L3": 3, "L4": 4}
RES_DIR = f"{ec.EV}/results"   # location of outputs and eval_samples (default EV/results; dry runs with synthetic input replace it with --results-dir)
EV_ROOT = ec.EV                # location of gen/<arm>/prior_sha.csv (--ev-root)
CAL_PATH = None                # default EV/results/calibration.json (--cal)


def read_eval(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"tied_group": str, "match_split": str, "broken_pre_reason": str,
                                                                          "key_pre": str, "key_post": str, "converged": str})
    for c in ("broken_pre", "broken_post", "attr_match_post"):
        d[c] = d[c].astype(str).str.lower().isin(("true", "1"))
    d["in_range"] = d["in_range"].astype(str).str.lower().map({"true": True, "false": False})
    return d


def make_table(d: pd.DataFrame, which: str) -> dict:
    """eval_samples -> input of e4_lib.judge_table. which: 'pre' (broken_pre, gamma_pre) or 'post'."""
    g = d[f"gamma_{which}"].to_numpy(float)
    br = d[f"broken_{which}"].to_numpy(bool)
    if (~br & ~np.isfinite(g)).any():
        ec.fatal(f"there are rows where gamma_{which} is not finite although the sample is non-broken")
    g = np.where(np.isfinite(g), g, 0.0)
    arm = d["arm"].map(ARM_ID).to_numpy(int)
    i = d["i"].to_numpy(int)
    tgs = d["tied_group"].fillna("").astype(str).to_numpy()
    tg = np.array([(int(s.split(":")[0]) * 10 + int(s.split(":")[1])) if (a >= 1 and s) else (-1 - 10 * ii - a) for s, a, ii in zip(tgs, arm, i)])
    inr = d["in_range"].map(lambda x: True if x is None or (isinstance(x, float) and np.isnan(x)) else bool(x)).to_numpy(bool)
    return dict(arm=arm, i=i, N=d["N"].to_numpy(int), g=g, broken=br, inr=inr, attr=d["attr_match_post"].to_numpy(bool), tg=tg)


def health_from(d: pd.DataFrame, which: str) -> dict:
    h = {}
    for a in ec.ARMS:
        m = d["arm"] == a
        h[a] = (int(d.loc[m, f"broken_{which}"].sum()), int(m.sum()))
    return lib.health(h)


def cmd_judge(args):
    out_p = Path(RES_DIR) / "judge.json"
    if out_p.exists():
        ec.fatal(f"{out_p} already exists (overwriting is forbidden)")
    t0 = time.time()
    d = read_eval(f"{RES_DIR}/eval_samples.csv")
    cal = json.loads(Path(CAL_PATH or f"{ec.EV}/results/calibration.json").read_text())
    pairing = e3.pairing_status(EV_ROOT)
    if pairing["status"] == "unknown":
        ec.fatal(f"cannot decide whether pairing holds: {pairing['reason']}")
    mode = "paired" if pairing["status"] == "paired" else "strat"
    C = cal[mode]
    out = dict(pairing=pairing["status"], pairing_detail=pairing, analysis_mode=mode,
               G_72_K=dict(discriminable=C["discriminable"], thr_in=C["thr_in"], null_in_q97_5=C["null_in"]["q97_5"],
                           oracle_in_median=C["oracle_in"]["median"], mode=mode, other_mode_not_used=("strat" if mode == "paired" else "paired")),
               n_perm=args.n_perm, perm_seed=0, created=time.strftime("%FT%T"))
    L = d[d["arm"].isin(ec.ARMS_L)]
    out["in_range_excluded"] = dict(n_ik_out_of_range=int((L["in_range"] == False).sum()), n_ik=int(len(L)),  # noqa: E712
                                    by_N_arm={f"N{n}_{a}": int(c) for (n, a), c in L[L["in_range"] == False].groupby(["N", "arm"]).size().items()})  # noqa: E712
    if not C["discriminable"]:
        out["note"] = "discriminable=false: the tracking verdicts are not made and are reported only"
        out["G_72_1"] = out["G_72_2"] = None
        out_p.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float) + "\n")
        print("discriminable=false: the tracking verdicts are not made")
        return 4
    for which, gate in (("pre", "G_72_1"), ("post", "G_72_2")):
        h = health_from(d, which)
        tab = make_table(d, which)
        rng = np.random.default_rng(0)
        r = lib.judge_table(tab, C["thr_in"], rng, args.n_perm, mode=mode, health_info=h)
        r["health"] = h
        r["thr_in"] = C["thr_in"]
        r["gamma"] = f"gamma_{which}"
        r["broken"] = f"broken_{which}"
        out[gate] = r
        if which == "pre":
            out["G_72_0"] = dict(verdict=("FLAG" if h["flag"] else "OK"), **h)
        print(f"[{gate} {which}] mode={mode} verdict={r['verdict']} reasons={r['reasons']} T={r['T']:.4f} nq={r['nq']:.4f} T_worst={r['T_worst']:.4f} "
              f"T_best={r['T_best']:.4f} thr_in={C['thr_in']:.4f} tied_rate={r.get('tied_rate')}  health_flag={h['flag']}")
    out_p.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float) + "\n")
    print(f"E4_JUDGE_DONE elapsed={time.time() - t0:.0f}s -> {out_p}")
    return 0


def config_gamma_by_key(C) -> dict:
    """key_post -> placement gamma (J/m^2, absolute value). For material_ids that have a key_post (split_keys and enum_keys_post), take the csv_top label,
    otherwise gamma_rel_post + label_offset of SRC/results/key2gamma.csv, and collect the median (implementer's choice)."""
    sk = pd.read_csv(f"{ec.EV}/results/split_keys.csv", keep_default_na=False)
    ek = pd.read_csv(f"{ec.EV}/results/enum_keys_post.csv", keep_default_na=False)
    label = {}
    for s in ("train", "val", "test"):
        for r in ec.read_split(s):
            label[r["material_id"]] = r["gamma"]
    k2g = pd.read_csv(ec.resolve(f"{ec.SRC}/results/key2gamma.csv"), keep_default_na=False)
    rel = {m: float(v) for m, v in zip(k2g["material_id"], k2g["gamma_rel_post"]) if v not in ("", None)}
    off = float(C["label_offset"])
    vals = {}
    for df in (sk[sk["n_unmatched"] == 0], ek[ek["n_unmatched"] == 0]):
        for m, k in zip(df["material_id"], df["key_post"]):
            g = label.get(m)
            if g is None and m in rel:
                g = rel[m] + off
            if g is not None:
                vals.setdefault(k, {})[m] = g
    return {k: float(np.median(list(v.values()))) for k, v in vals.items()}


def cmd_estimates(args):
    out_p = Path(RES_DIR) / "estimates.json"
    if out_p.exists():
        ec.fatal(f"{out_p} already exists (overwriting is forbidden)")
    d = read_eval(f"{RES_DIR}/eval_samples.csv")
    C = ec.load_consts()
    t = ec.load_targets()
    pairing = e3.pairing_status(EV_ROOT)
    rng = np.random.default_rng(1)
    est = dict(pairing=pairing["status"], t=t, n_boot=args.n_boot, boot_seed=1, definitions=dict(
        d_gamma_relax="gamma_post - gamma_pre", hit="|gamma - t_k| <= 0.10. The denominator is the number of non-broken samples of that arm (broken_pre for pre, broken_post for post)",
        hit_diff_ci="Newcombe hybrid score (combining Wilson intervals) 95% CI (an implementer's choice extending the Wilson 95% CI to a difference of two proportions)",
        gamma_config="key_post -> material_id -> csv_top label, otherwise gamma_rel_post + label_offset of key2gamma. If one key has several material_ids, the median (implementer's choice)"))
    arm_stats = {}
    for which in ("pre", "post"):
        arm_stats[which] = {}
        for a in ec.ARMS:
            m = (d["arm"] == a) & ~d[f"broken_{which}"]
            v = d.loc[m, f"gamma_{which}"].to_numpy(float)
            med, lo, hi = lib.boot_median_ci(v, rng, args.n_boot)
            arm_stats[which][a] = dict(n=int(m.sum()), n_arm=int((d["arm"] == a).sum()), median=med, median_ci95=[lo, hi],
                                       q10=float(np.quantile(v, 0.1)) if len(v) else None, q90=float(np.quantile(v, 0.9)) if len(v) else None)
    arm_stats["d_gamma_relax"] = {}
    for a in ec.ARMS:
        m = (d["arm"] == a) & ~d["broken_post"] & d["d_gamma_relax"].notna()
        v = d.loc[m, "d_gamma_relax"].to_numpy(float)
        med, lo, hi = lib.boot_median_ci(v, rng, args.n_boot)
        arm_stats["d_gamma_relax"][a] = dict(n=int(m.sum()), median=med, median_ci95=[lo, hi],
                                             q10=float(np.quantile(v, 0.1)) if len(v) else None, q90=float(np.quantile(v, 0.9)) if len(v) else None)
    est["arm_stats"] = arm_stats
    est["delta41"] = {}
    for which in ("pre", "post"):
        m1, m4 = arm_stats[which]["L1"]["median"], arm_stats[which]["L4"]["median"]
        est["delta41"][which] = dict(delta41=m4 - m1, ratio=(m4 - m1) / (t[4] - t[1]))
    # d_i (pair analysis only)
    if pairing["status"] == "paired":
        est["d_i"] = {}
        for which in ("pre", "post"):
            a1 = d[(d["arm"] == "L1")].set_index("i")
            a4 = d[(d["arm"] == "L4")].set_index("i")
            ok = (~a1[f"broken_{which}"]) & (~a4[f"broken_{which}"].reindex(a1.index).fillna(True))
            di = (a4[f"gamma_{which}"].reindex(a1.index) - a1[f"gamma_{which}"])[ok].to_numpy(float)
            est["d_i"][which] = dict(n=int(len(di)), median=float(np.median(di)) if len(di) else None,
                                     p_positive=float(np.mean(di > 0)) if len(di) else None)
    # hit rate
    est["hit_rate"] = {}
    tr = np.array([r["gamma"] for r in ec.read_split("train")])
    est["train_within_0p10_of_t"] = {f"t{k}": float(np.mean(np.abs(tr - t[k]) <= ec.HIT_A)) for k in (1, 2, 3, 4)}
    for which in ("pre", "post"):
        hb = {}
        Um = (d["arm"] == "U") & ~d[f"broken_{which}"]
        gu = d.loc[Um, f"gamma_{which}"].to_numpy(float)
        for k in (1, 2, 3, 4):
            m = (d["arm"] == f"L{k}") & ~d[f"broken_{which}"]
            gl = d.loc[m, f"gamma_{which}"].to_numpy(float)
            xl, nl = int((np.abs(gl - t[k]) <= ec.HIT_A).sum()), int(len(gl))
            xu, nu = int((np.abs(gu - t[k]) <= ec.HIT_A).sum()), int(len(gu))
            p, lo, hi = lib.wilson(xl, nl)
            pu, lou, hiu = lib.wilson(xu, nu)
            dd, dlo, dhi = lib.newcombe_diff(xl, nl, xu, nu)
            hb[f"L{k}"] = dict(hit=p, hit_wilson95=[lo, hi], n=nl, n_hit=xl, U_hit_at_t=pu, U_wilson95=[lou, hiu], U_n=nu, U_n_hit=xu,
                               diff=dd, diff_newcombe95=[dlo, dhi])
        est["hit_rate"][which] = hb
    # Spearman(k, Delta gamma_relax) and Spearman(k, gamma_config)
    Lm = d["arm"].isin(ec.ARMS_L) & ~d["broken_post"] & d["d_gamma_relax"].notna()
    kk = d.loc[Lm, "arm"].map(ec.K_OF).to_numpy(float)
    rho, p = spearmanr(kk, d.loc[Lm, "d_gamma_relax"].to_numpy(float)) if Lm.sum() >= 3 else (float("nan"), float("nan"))
    est["spearman_k_dgamma_relax"] = dict(rho=float(rho), p=float(p), n=int(Lm.sum()))
    cg = config_gamma_by_key(C)
    Rm = d["arm"].isin(ec.ARMS_L) & ~d["broken_post"] & (d["n_unmatched_post"] == 0) & d["key_post"].isin(list(cg))
    kk = d.loc[Rm, "arm"].map(ec.K_OF).to_numpy(float)
    gc = d.loc[Rm, "key_post"].map(cg).to_numpy(float)
    rho, p = spearmanr(kk, gc) if Rm.sum() >= 3 else (float("nan"), float("nan"))
    est["spearman_k_gamma_config"] = dict(rho=float(rho), p=float(p), n=int(Rm.sum()), n_L_nonbroken_post=int((d["arm"].isin(ec.ARMS_L) & ~d["broken_post"]).sum()))
    out_p.write_text(json.dumps(est, indent=1, ensure_ascii=False, default=float) + "\n")
    for which in ("pre", "post"):
        print(f"[{which}] median: " + " ".join(f"{a}={arm_stats[which][a]['median']:.4f}(n={arm_stats[which][a]['n']})" for a in ec.ARMS)
              + f"  Delta41={est['delta41'][which]['delta41']:.4f} ratio={est['delta41'][which]['ratio']:.3f}")
    print("E4_ESTIMATES_DONE ->", out_p)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("judge")
    p.add_argument("--n-perm", type=int, default=10000)
    p.set_defaults(fn=cmd_judge)
    p = sub.add_parser("estimates")
    p.add_argument("--n-boot", type=int, default=10000)
    p.set_defaults(fn=cmd_estimates)
    for q in sub.choices.values():
        q.add_argument("--results-dir", default=None, help="location of eval_samples.csv and output dir (default EV/results)")
        q.add_argument("--ev-root", default=None, help="location of gen/<arm>/prior_sha.csv (default EV)")
        q.add_argument("--cal", default=None, help="calibration.json (default EV/results/calibration.json)")
    args = ap.parse_args()
    global RES_DIR, EV_ROOT, CAL_PATH
    RES_DIR = args.results_dir or RES_DIR
    EV_ROOT = args.ev_root or EV_ROOT
    CAL_PATH = args.cal
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
