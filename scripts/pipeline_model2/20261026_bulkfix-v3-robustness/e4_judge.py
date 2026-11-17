#!/usr/bin/env python
"""e4_judge.py — 設計図72 §3-4・§9-1 の本番判定と推定値。入力は eval_samples.csv・calibration.json・prior_sha.csv（対の成立の判定）。

サブコマンド:
  judge      EV/results/judge.json（G-72-K・G-72-0・G-72-1（γ_pre・主）・G-72-2（γ_post・副））。pairing（paired|stratified）を書く。
             prior sha が L1〜L4 の全対で一致（U は i<64）→ 対解析、1 対でも不一致 → N 層別解析（事前登録の代替。両方を出して良い方を選ぶことはしない）。
             **親は judge.json を見る前に図をユーザーへ提示する（§9-3）。図スクリプト e7_figures.py は judge.json を読まない。**
  estimates  EV/results/estimates.json（判定に使わない推定値: 腕別の中央値と 95% CI、Δ41・比、d_i、hit rate と U との差（Newcombe 95% CI）、
             Spearman(k, Δγ_relax)、Spearman(k, γ_config)、再発見は e6）。
置換ヌルは 10,000 回・numpy.random.default_rng(0)（G-72-1 と G-72-2 は別々に default_rng(0) から始める）。使い方（mace-mh env・CPU）: python e4_judge.py judge | estimates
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
RES_DIR = f"{ec.EV}/results"   # 出力・eval_samples の置き場（既定 EV/results。合成入力のドライランは --results-dir で差し替え）
EV_ROOT = ec.EV                # gen/<arm>/prior_sha.csv の置き場（--ev-root）
CAL_PATH = None                # 既定 EV/results/calibration.json（--cal）


def read_eval(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"tied_group": str, "match_split": str, "broken_pre_reason": str,
                                                                          "key_pre": str, "key_post": str, "converged": str})
    for c in ("broken_pre", "broken_post", "attr_match_post"):
        d[c] = d[c].astype(str).str.lower().isin(("true", "1"))
    d["in_range"] = d["in_range"].astype(str).str.lower().map({"true": True, "false": False})
    return d


def make_table(d: pd.DataFrame, which: str) -> dict:
    """eval_samples → e4_lib.judge_table の入力。which: 'pre'（broken_pre・gamma_pre）か 'post'。"""
    g = d[f"gamma_{which}"].to_numpy(float)
    br = d[f"broken_{which}"].to_numpy(bool)
    if (~br & ~np.isfinite(g)).any():
        ec.fatal(f"非 broken なのに γ_{which} が有限でない行がある")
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
        ec.fatal(f"{out_p} が既に存在（上書き禁止）")
    t0 = time.time()
    d = read_eval(f"{RES_DIR}/eval_samples.csv")
    cal = json.loads(Path(CAL_PATH or f"{ec.EV}/results/calibration.json").read_text())
    pairing = e3.pairing_status(EV_ROOT)
    if pairing["status"] == "unknown":
        ec.fatal(f"対の成立を判定できない: {pairing['reason']}")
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
        out["note"] = "G-72-K: discriminable=false。G-72-1・G-72-2 は判定せず報告（§9-1）"
        out["G_72_1"] = out["G_72_2"] = None
        out_p.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float) + "\n")
        print("G-72-K false: G-72-1/2 は判定しない")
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
    """key_post → 配置 γ（J/m²・絶対値）。key_post を持つ material_id（split_keys と enum_keys_post）の、csv_top のラベル、
    なければ SRC/results/key2gamma.csv の gamma_rel_post + label_offset、を集めて中央値（実装者判断）。"""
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
        ec.fatal(f"{out_p} が既に存在（上書き禁止）")
    d = read_eval(f"{RES_DIR}/eval_samples.csv")
    C = ec.load_consts()
    t = ec.load_targets()
    pairing = e3.pairing_status(EV_ROOT)
    rng = np.random.default_rng(1)
    est = dict(pairing=pairing["status"], t=t, n_boot=args.n_boot, boot_seed=1, definitions=dict(
        d_gamma_relax="gamma_post − gamma_pre（設計図72 §3-0）", hit="|γ − t_k| ≤ 0.10。分母はその腕の非 broken 件数（pre は broken_pre、post は broken_post）",
        hit_diff_ci="Newcombe の hybrid score（Wilson 区間を合成）95% CI（設計図72 の「Wilson 95% CI」を 2 割合の差に拡張した実装者判断）",
        gamma_config="key_post → material_id → csv_top のラベル、無ければ key2gamma の gamma_rel_post + label_offset。1 つの key に複数の material_id があれば中央値（実装者判断）"))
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
    # d_i（対解析のときだけ）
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
    # Spearman(k, Δγ_relax)・Spearman(k, γ_config)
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
        print(f"[{which}] 中央値: " + " ".join(f"{a}={arm_stats[which][a]['median']:.4f}(n={arm_stats[which][a]['n']})" for a in ec.ARMS)
              + f"  Δ41={est['delta41'][which]['delta41']:.4f} 比={est['delta41'][which]['ratio']:.3f}")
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
        q.add_argument("--results-dir", default=None, help="eval_samples.csv の置き場・出力先（既定 EV/results）")
        q.add_argument("--ev-root", default=None, help="gen/<arm>/prior_sha.csv の置き場（既定 EV）")
        q.add_argument("--cal", default=None, help="calibration.json（既定 EV/results/calibration.json）")
    args = ap.parse_args()
    global RES_DIR, EV_ROOT, CAL_PATH
    RES_DIR = args.results_dir or RES_DIR
    EV_ROOT = args.ev_root or EV_ROOT
    CAL_PATH = args.cal
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
