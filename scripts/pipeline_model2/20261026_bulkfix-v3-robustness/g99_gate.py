#!/usr/bin/env python
"""g99_gate.py - decision script for the gate preregistration table, the witnesses and the reading rules of the robustness evaluation.

Usage (mace-mh env, as a CPU job of SLURM; not run on the login host):
  python g99_gate.py --run <run root> gate    [--out <g99_gate.json>] [--md <g99_gate.md>]   read the real data, judge all gates, and output the composition rules and the reading rules
  python g99_gate.py --run <run root> witness [--out-dir <tmp/g99_witness>]                      measure and save all witnesses. Runs e4_judge.py judge as a child process

Inputs (relative to the run root; a gate without input is reported as "no input" and counted neither as FLAG nor as PASS):
  gen_s43/results/{eval_samples.csv,judge.json}   A(43)          gen_s44/results/...  A(44)          gen_m43/results/...  B (model of training seed 43, generation seed 42)
  gen_m44/results/...  B (model of training seed 44, generation seed 42; "no input" if eval_samples.csv is missing, FATAL if it exists and n_rows is not 576)
  dft/results/dft_table.csv   columns: struct_id, arm, k, i, N, gamma_mace_post, E_dft, delta_gamma_dft, gamma_dft_abs, converged, role (sample|clean)   D1, D2
  r1rep/results/facet_counts.json   {"rep1": {"-5.2": {"target": "111", "match": int, "requested": 128}, "-5.0": {…}, "-4.9": {…}}, "rep2": {…}}   E(1), E(2)
  seed 42 (existing; read-only): E_/results/eval_samples.csv and judge.json (used for the A_hit of "42 (existing)" in reading rule (i))
Definitions:
  G-99-0(s)  e4_lib.health (broken_post after relaxation; the same aggregation as the soundness used by decide of A_T, G_72_2). PASS = flag is false, FAIL = the broken rate of some arm > 0.50, otherwise FLAG.
  A_hit(s)   hit difference of L3 and L4 after relaxation (Newcombe 95%, conditioned - U. The denominator is the number of non-broken samples of the arm, and hit means |gamma_post - t_k| <= 0.10). PASS = L95 > 0 for both L3 and L4, FAIL = U95 < 0 for either, otherwise FLAG.
  A_T(s)     reads G_72_2.verdict of judge.json as it is (output of the canonical e4_lib.decide).
  D1  rho_DM = Spearman(gamma_DFT_abs, gamma_MACE_post) (sample rows, converged, at most 50). PASS = L95 >= 0.60 and n_valid >= 30, FAIL = U95 < 0.30, otherwise FLAG (n_valid < 30 is not PASS = FLAG. FAIL holds with U95 < 0.30 regardless of n).
  D2  rho_kD = Spearman(k, gamma_DFT_abs) (sample rows of the L arms). PASS = L95 > 0, FAIL = U95 < 0, otherwise FLAG. Not judged when D1 is FAIL.
  E(r) face agreement rate match/requested for the 3 targets (Wilson 95%). PASS = L95 >= 0.70 for all 3 targets, FAIL = U95 < 0.50 for any one, otherwise FLAG. The denominator is fixed to the requested number 128.
  The CI of D1 and D2 is the percentile of a structure-level bootstrap with 10000 resamplings (seed 1). The decision order is FAIL -> PASS -> FLAG for all gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

THR_IN = 0.2941424852371579            # fixed with all digits (paired.thr_in of E_/results/calibration.json; not recalibrated)
HIT_A = 0.10
BROKEN_FAIL = 0.50
N_BOOT = 10000
BOOT_SEED = 1
D1_PASS_L95, D1_FAIL_U95, D1_MIN_N = 0.60, 0.30, 30
E_PASS_L95, E_FAIL_U95, E_REQUESTED = 0.70, 0.50, 128
E_TARGETS = {"-5.2": "111", "-5.0": "100", "-4.9": "110"}   # the 3 targets (rows of the earlier assets): -5.2 -> (111), -5.0 -> (100), -4.9 -> (110)
ER1_ORIG = {"-5.2": 111, "-5.0": 121, "-4.9": 112}           # original face-selection counts (denominator 128)
GAMMA_OFFSET = 1.8949                                          # gamma_DFT_abs = 1.8949 + delta_gamma_DFT
NFS_E = "${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval"      # seen from the compute node. Switching with the login-host view (${NFS_MOUNT_LOCAL}) is done by rs()
SEED42_EVAL = f"{NFS_E}/results/eval_samples.csv"
SEED42_JUDGE = f"{NFS_E}/results/judge.json"
ARMS_L = ("L1", "L2", "L3", "L4")
M44_ROWS = 128 * 4 + 64   # expected number of rows of eval_samples.csv of m44 (128 each for L1-L4 plus 64 for U). If it exists with a different row count, FATAL (no judgement with missing arms)
M44_NOTE = "m44 was added because m43 was FLAG (sequential addition). "   # placed at the same position at the start of the sentence in every branch
K_OF = {"L1": 1, "L2": 2, "L3": 3, "L4": 4}

_L = {}   # lazily loaded libraries (imported after V3R_EVAL_ROOT is set)


def libs(run: str):
    if _L:
        return _L
    os.environ["V3R_EVAL_ROOT"] = run     # --run is a required argument. Set it explicitly here (no fallback to a default)
    sys.path.insert(0, str(Path(run) / "scripts"))
    import numpy as np
    import pandas as pd
    from scipy.stats import rankdata

    import e4_judge as e4j
    import e4_lib as lib
    import e_common as ec

    _L.update(np=np, pd=pd, rankdata=rankdata, e4j=e4j, lib=lib, ec=ec, run=run)
    return _L


def rs(p: str) -> str:
    """Return whichever of ${NFS_MOUNT_SERVER} and ${NFS_MOUNT_LOCAL} exists (same as e_common.resolve)."""
    return libs(_L["run"])["ec"].resolve(p)


def _json_default(o):
    import numpy as np
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(f"type that cannot be converted to JSON: {type(o)}")


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------
# individual gates (the input is a DataFrame or numbers. The witnesses also call these directly)
# ----------------------------------------------------------------------------------------------
def gate_g990(df) -> dict:
    """G-99-0: e4_lib.health (after relaxation). In the order FAIL -> PASS -> FLAG."""
    h = libs(_L["run"])["e4j"].health_from(df, "post")
    rates = h["rates"]
    if any(r > BROKEN_FAIL for r in rates.values()):
        v = "FAIL"
    elif not h["flag"]:
        v = "PASS"
    else:
        v = "FLAG"
    return dict(verdict=v, rates=rates, spread_L=h["spread_L"], flag_abs=h["flag_abs"], flag_spread=h["flag_spread"], flag=h["flag"])


def hit_table(df, t) -> dict:
    """Hit per level after relaxation (the denominator is the number of non-broken_post samples of the arm) and the difference from U (Newcombe 95%). All of k=1..4 are output (the judgement uses only 3 and 4)."""
    L = libs(_L["run"])
    np, lib = L["np"], L["lib"]
    out = {}
    um = (df["arm"] == "U") & ~df["broken_post"]
    gu = df.loc[um, "gamma_post"].to_numpy(float)
    for k in (1, 2, 3, 4):
        m = (df["arm"] == f"L{k}") & ~df["broken_post"]
        gl = df.loc[m, "gamma_post"].to_numpy(float)
        xl, nl = int((np.abs(gl - t[k]) <= HIT_A).sum()), int(len(gl))
        xu, nu = int((np.abs(gu - t[k]) <= HIT_A).sum()), int(len(gu))
        d, lo, hi = lib.newcombe_diff(xl, nl, xu, nu)
        out[k] = dict(x=xl, n=nl, xu=xu, nu=nu, diff=d, lo=lo, hi=hi)
    return out


def gate_ahit(df, t, g990_verdict: str | None = None) -> dict:
    """A_hit / B_hit. raw is the judgement that does not look at G-99-0. final is the value after the composition rule (G-99-0 FAIL -> not judgeable, FLAG -> PASS capped to FLAG)."""
    ht = hit_table(df, t)
    neg = [k for k in (3, 4) if ht[k]["hi"] < 0]
    pos = [k for k in (3, 4) if ht[k]["lo"] > 0]
    raw = "FAIL" if neg else ("PASS" if len(pos) == 2 else "FLAG")
    final = raw
    note = ""
    if g990_verdict == "FAIL":
        final, note = "not judgeable", "G-99-0 is FAIL (composition rule)"
    elif g990_verdict == "FLAG" and raw == "PASS":
        final, note = "FLAG", "PASS capped to FLAG because G-99-0 is FLAG (composition rule)"
    return dict(raw=raw, verdict=final, note=note, L3=ht[3], L4=ht[4], levels=ht)


def gate_at(judge: dict, g990: dict | None = None) -> dict:
    """A_T / B_T: use G_72_2.verdict of judge.json as it is (canonical e4_lib.decide). An exception if thr_in differs from THR_IN in any digit (recalibration crept in)."""
    g = judge.get("G_72_2")
    thr = judge.get("G_72_K", {}).get("thr_in")
    if thr is None or float(thr) != THR_IN:
        raise SystemExit(f"FATAL: thr_in={thr!r} of judge.json does not match {THR_IN!r} in all digits (recalibration crept in)")
    if g is None:
        return dict(verdict="FLAG", reasons=["discriminable=false (no G_72_2)"], mode=judge.get("analysis_mode"))
    out = dict(verdict=g["verdict"], reasons=list(g["reasons"]), mode=judge.get("analysis_mode"), T=g["T"], nq=g["nq"], T_worst=g["T_worst"],
               T_best=g["T_best"], T_34=g.get("T_34"), nq_34=g.get("nq_34"), tied_rate=g.get("tied_rate"), health_flag=g.get("health_flag"))
    if g990 is not None:
        if g990["verdict"] == "FAIL":
            out["final"] = "not judgeable"
            out["note"] = "G-99-0 is FAIL (composition rule)"
        else:
            out["final"] = g["verdict"]
        if bool(g.get("health_flag")) != bool(g990["flag"]):
            raise SystemExit("FATAL: flag of G-99-0 and G_72_2.health_flag of judge.json disagree (they should be the same aggregation)")
    if judge.get("analysis_mode") != "paired":
        out["warn"] = f"analysis_mode={judge.get('analysis_mode')!r} (not paired. thr_in was checked against the paired value, but confirm that pairing holds)"
    return out


def boot_spearman(x, y, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    """Percentile 95% interval of a structure-level bootstrap (resampling with replacement). Returns (rho, lo, hi, n_boot_valid)."""
    L = libs(_L["run"])
    np, rankdata, lib = L["np"], L["rankdata"], L["lib"]
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = lib.spearman_fast(x, y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    rx, ry = rankdata(x[idx], axis=1), rankdata(y[idx], axis=1)
    rxc, ryc = rx - rx.mean(1, keepdims=True), ry - ry.mean(1, keepdims=True)
    den = np.sqrt((rxc ** 2).sum(1) * (ryc ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (rxc * ryc).sum(1) / den
    r = r[np.isfinite(r)]
    lo, hi = (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))) if len(r) else (float("nan"), float("nan"))
    return float(rho), lo, hi, int(len(r))


def _valid_rows(tab):
    L = libs(_L["run"])
    np = L["np"]
    conv = tab["converged"].astype(str).str.strip().str.lower().isin(("true", "1", "yes"))
    ok = (tab["role"].astype(str).str.strip() == "sample") & conv & np.isfinite(tab["gamma_dft_abs"].astype(float)) & np.isfinite(tab["gamma_mace_post"].astype(float))
    return tab[ok]


def gate_d1(tab) -> dict:
    v = _valid_rows(tab)
    n = len(v)
    if n < 3:
        return dict(verdict="FLAG", n_valid=n, reason="n_valid < 3 (rho cannot be defined)")
    rho, lo, hi, nb = boot_spearman(v["gamma_dft_abs"].astype(float), v["gamma_mace_post"].astype(float))
    if hi < D1_FAIL_U95:
        verdict = "FAIL"
    elif lo >= D1_PASS_L95 and n >= D1_MIN_N:
        verdict = "PASS"
    else:
        verdict = "FLAG"
    d = dict(verdict=verdict, rho=rho, L95=lo, U95=hi, n_valid=n, n_boot_valid=nb)
    if n < D1_MIN_N:
        d["reason"] = f"n_valid={n} < {D1_MIN_N} (not PASS)"
    return d


def gate_d2(tab, d1: dict | None) -> dict:
    if d1 is not None and d1.get("verdict") == "FAIL":
        return dict(verdict="not judged", reason="D1 is FAIL (MACE and DFT are on different scales. Composition rule)")
    L = libs(_L["run"])
    v = _valid_rows(tab)
    v = v[v["arm"].isin(ARMS_L)]
    n = len(v)
    if n < 3:
        return dict(verdict="FLAG", n_valid=n, reason="valid rows of the L arms < 3")
    k = v["arm"].map(K_OF).to_numpy(float)
    g = v["gamma_dft_abs"].astype(float).to_numpy()
    rho, lo, hi, nb = boot_spearman(k, g)
    verdict = "FAIL" if hi < 0 else ("PASS" if lo > 0 else "FLAG")
    # description (not used for verdicts): rho(k, N), rho(k, number of adsorbed atoms), hit of DFT
    t = L["ec"].load_targets()
    Nn = v["N"].astype(float).to_numpy()
    desc = dict(rho_k_N=L["lib"].spearman_fast(k, Nn), rho_k_nads=L["lib"].spearman_fast(k, Nn - 56.0),
                dft_hit=int((L["np"].abs(g - L["np"].array([t[int(kk)] for kk in k])) <= HIT_A).sum()), n=n)
    return dict(verdict=verdict, rho=rho, L95=lo, U95=hi, n_valid=n, n_boot_valid=nb, description=desc)


def gate_e(counts_r: dict) -> dict:
    """E(r): counts_r = {"-5.2": {"target": "111", "match": int, "requested": 128}, ...}. The keys and targets are fixed to the 3 targets. The denominator is the requested number 128."""
    L = libs(_L["run"])
    lib = L["lib"]
    if set(counts_r) != set(E_TARGETS):
        raise SystemExit(f"FATAL: target keys of facet_counts {sorted(counts_r)} differ from {sorted(E_TARGETS)} (expected)")
    per = {}
    for key, tf in E_TARGETS.items():
        c = counts_r[key]
        if str(c["target"]) != tf:
            raise SystemExit(f"FATAL: target {key} has face {c['target']!r} (expected {tf!r})")
        if int(c["requested"]) != E_REQUESTED:
            raise SystemExit(f"FATAL: target {key} requested={c['requested']} is not {E_REQUESTED} (the denominator is fixed to the requested number)")
        m = int(c["match"])
        if not 0 <= m <= E_REQUESTED:
            raise SystemExit(f"FATAL: target {key} match={m} is out of range")
        p, lo, hi = lib.wilson(m, E_REQUESTED)
        per[key] = dict(target=tf, match=m, requested=E_REQUESTED, rate=p, L95=lo, U95=hi)
    if any(v["U95"] < E_FAIL_U95 for v in per.values()):
        verdict = "FAIL"
    elif all(v["L95"] >= E_PASS_L95 for v in per.values()):
        verdict = "PASS"
    else:
        verdict = "FLAG"
    return dict(verdict=verdict, per_target=per)


# ----------------------------------------------------------------------------------------------
# loading of real data, composition rules and reading rules
# ----------------------------------------------------------------------------------------------
READING_TEXT = {
    "2c": "2c is descriptive only (no gate). How to read it: 'increases monotonically with gs' may be written only if the L95 of the Theil–Sen slope is > 0 at both levels (L3 and L4). "
          "If the broken rate at gs 4 is higher than at gs 2 by 0.10 or more, add 'more breakage at higher strength'. Arms meeting the e4_lib.health criterion (arm broken rate > 0.20) are left out of the slope. "
          "If an arm is dropped and only 3 gs points remain, give the slope but state '3 points'. The difference between the re-relaxation (ctrl_relax) and the γ_post of E_ is descriptive only (median and maximum) and is not used for judgement.",
}


def _seed_block(run: Path, rel: str, t, expect_rows: int | None = None) -> dict:
    d = run / rel / "results"
    ev, jd = d / "eval_samples.csv", d / "judge.json"
    out = dict(inputs=dict(eval_samples=str(ev), judge=str(jd), eval_present=ev.exists(), judge_present=jd.exists()),
               G990=dict(verdict="no input"), A_hit=dict(verdict="no input"), A_T=dict(verdict="no input"))
    L = libs(_L["run"])
    if ev.exists():
        df = L["e4j"].read_eval(str(ev))
        out["n_rows"] = int(len(df))
        if expect_rows is not None and out["n_rows"] != expect_rows:
            raise SystemExit(f"FATAL: {ev}: n_rows={out['n_rows']}, expected {expect_rows} (no judgement with missing arms)")
        out["G990"] = gate_g990(df)
        out["A_hit"] = gate_ahit(df, t, out["G990"]["verdict"])
        out["inputs"]["eval_sha256"] = sha256(ev)
    if jd.exists():
        out["A_T"] = gate_at(json.loads(jd.read_text()), out["G990"] if "flag" in out["G990"] else None)
        out["inputs"]["judge_sha256"] = sha256(jd)
    return out


def _num(x, sign: bool = False) -> str:
    """Notation: negative numbers use U+2212 (−), and with sign=True a plus is added to positive numbers (e.g. +0.142, −0.070)."""
    return ("−" if x < 0 else ("+" if sign else "")) + f"{abs(x):.3f}"


def _diff_ci(d: dict) -> str:
    return f"{_num(d['diff'], True)} [{_num(d['lo'])}, {_num(d['hi'])}]"


def _sign_word(d: dict, first: bool) -> str:
    """Where the confidence interval of the difference lies relative to 0. first=True is the first half of a sentence (the form that continues with a comma)."""
    if d["lo"] > 0:
        return "positive, and " if first else "positive"
    if d["hi"] < 0:
        return "negative, and " if first else "negative"
    return "uncertain because the confidence interval spans 0, and " if first else "uncertain because the confidence interval spans 0"


def reading_ii(res: dict) -> dict:
    """Robustness to the training seed. Read seed 42 (discovery sample), m43 and m44 without pooling. Every branch puts M44_NOTE (disclosure of the sequential addition) at the start of the sentence.
    Five branches according to B_hit of m44 (after the composition rule): PASS / FLAG / FAIL / not judgeable (G-99-0(m44) is FAIL) / no input (at freeze time)."""
    m43, m44 = res["m43"], res["m44"]
    b43, b44 = m43["A_hit"].get("verdict"), m44["A_hit"].get("verdict")
    out = dict(B_hit=b43, B_hit_m43=b43, B_hit_m44=b44)
    if b43 != "FLAG":
        out["text"] = f"(ii') presupposes that B_hit of m43 is FLAG. B_hit(m43)={b43}, so read according to the earlier rule (ii) (B_hit(m44)={b44})"
        return out
    if b44 == "PASS":
        a43 = m43["A_hit"]
        out["text"] = (M44_NOTE + "The retrieval at L3 and L4 seen for training seed 42 (discovery sample) reproduced for one (44) of the two independent training seeds. "
                       f"For the other (43), the L4 difference {_diff_ci(a43['L4'])} is {_sign_word(a43['L4'], True)}the L3 difference {_diff_ci(a43['L3'])} is {_sign_word(a43['L3'], False)}"
                       f" (m44: L3 difference {_diff_ci(m44['A_hit']['L3'])}, L4 difference {_diff_ci(m44['A_hit']['L4'])}. The values of the three models are in the descriptive table)")
    elif b44 == "FLAG":
        a = m44["A_hit"]
        txt = (M44_NOTE + "Neither of the two independent training seeds (43, 44) settles the difference at both L3 and L4. "
               f"The values of L3, L4 and U of each are as in the descriptive table (m43: L3 difference {_diff_ci(m43['A_hit']['L3'])}, L4 difference {_diff_ci(m43['A_hit']['L4'])}. "
               f"m44: L3 difference {_diff_ci(a['L3'])}, L4 difference {_diff_ci(a['L4'])}). The claim is limited to the model of training seed 42")
        if a.get("raw") == "PASS":   # capped to FLAG by G-99-0(m44) being FLAG. Add the reason
            g = m44["G990"]
            txt += (". This FLAG is a cap (raw is PASS): PASS is capped to FLAG because G-99-0(m44) is FLAG. Reason for G-99-0: "
                    f"broken rate {', '.join(f'{k}={v:.3f}' for k, v in g['rates'].items())}, flag_abs={g.get('flag_abs')}, flag_spread={g.get('flag_spread')} (spread_L={g.get('spread_L')})")
        out["text"] = txt
    elif b44 == "FAIL":
        out["text"] = M44_NOTE + "In m44, the conditioned arm falls below the unconditioned arm (U95 < 0) at L3 or L4. The retrieval at L3 and L4 depends on the training seed"
    elif b44 == "not judgeable":
        rates = m44["G990"]["rates"]
        over = ", ".join(f"{k}={v:.3f}" for k, v in rates.items() if v > BROKEN_FAIL)
        out["text"] = M44_NOTE + f"Robustness to the training seed is not settled (m44 fails the validity check; arms with a broken rate above {BROKEN_FAIL:.2f}: {over})"
    elif b44 == "no input":
        out["text"] = (M44_NOTE + "Missing at freeze time: the one training seed other than 42 (43) does not settle it. m44 is still training and incomplete. "
                       "If B_hit(m44) is available before submission, it replaces this in (ii') (the freeze is not delayed to wait for the result of m44)")
    else:
        out["text"] = f"unexpected B_hit(m44)={b44!r}"
    return out


def hit_rate_table(res: dict) -> dict:
    """Description: post-relaxation hit rates of 3 models (seed 42, m43, m44) x {L3, L4, U} (Wilson 95%). Not used for judgement.
    The judgement of hit for U changes with the target, so U is split into two columns, U@t3 (U counted with the target of L3) and U@t4. The denominator is the number of non-broken_post samples of the arm (same as hit_table of gate_ahit)."""
    lib = libs(_L["run"])["lib"]
    out = {}
    for key in ("seed42", "m43", "m44"):
        a = res[key]["A_hit"]
        if "levels" not in a:
            out[key] = dict(verdict="no input")
            continue
        row = {}
        for k in (3, 4):
            lv = a["levels"][k]
            for nm, x, n in ((f"L{k}", lv["x"], lv["n"]), (f"U@t{k}", lv["xu"], lv["nu"])):
                p, lo, hi = lib.wilson(int(x), int(n))
                row[nm] = dict(x=int(x), n=int(n), rate=p, L95=lo, U95=hi)
        out[key] = row
    return out


def reading(res: dict) -> dict:
    """Reading rules (rule type). If an input is missing, the result is 'not settled'."""
    r = {}
    # (i) generation seeds
    ah = {"42": res["seed42"]["A_hit"]["verdict"], "43": res["s43"]["A_hit"].get("verdict"), "44": res["s44"]["A_hit"].get("verdict")}
    missing = [s for s, v in ah.items() if v == "no input"]
    n_pass = sum(1 for v in ah.values() if v == "PASS")
    if missing:
        txt = f"Not settled (waiting for input: seed {','.join(missing)}). PASS so far: {n_pass} seeds"
    elif n_pass == 3:
        txt = "with 3 generation seeds, the retrieval at L3 and L4 reproduces (seed 42 is the discovery sample, 43 and 44 are confirmation samples)"
    elif n_pass == 2:
        txt = "write 'reproduced in 2 of 3' and show the values of all 3 in the table"
    else:
        txt = "treat it as a result that depends on seed 42, and rewrite the claim more weakly"
    r["i_generation_seed"] = dict(A_hit=ah, n_pass=n_pass, text=txt)
    # (ii') training seeds (replaces the earlier rule (ii))
    r["ii_ckpt"] = reading_ii(res)
    # (iii) qualifier on the ordering
    lim = {}
    for lbl, key in (("A(43)", "s43"), ("A(44)", "s44"), ("B(m43)", "m43"), ("B(m44)", "m44")):
        h, tv = res[key]["A_hit"].get("verdict"), res[key]["A_T"].get("final", res[key]["A_T"].get("verdict"))
        reasons = res[key]["A_T"].get("reasons") or []
        if h != "PASS":
            s = "no qualifier is added (hit is not PASS)"
        elif tv == "PASS":
            s = "'the ordering is also preserved' may be added"
        elif tv == "FLAG" and any(x.startswith("one_sided") for x in reasons):
            s = "the difference in hit reproduces. The ordering of adjacent levels is unresolved"
        elif tv in ("no input",):
            s = "Not settled (waiting for input of T)"
        else:
            s = f"the ordering verdict is {tv} (reasons {reasons}). Used as a qualifier but not as the core of the claim"
        lim[lbl] = dict(A_hit=h, T=tv, text=s)
    r["iii_order_qualifier"] = lim
    # (iv) MLIP
    d1, d2 = res["D1"], res["D2"]
    if d1["verdict"] == "no input":
        t4 = "Not settled (waiting for DFT input)"
    elif d2["verdict"] == "PASS":
        t4 = "the ordering of levels also agrees in DFT (n=40)"
    elif d2["verdict"] == "FLAG":
        t4 = "with n=40 the DFT ordering cannot be established (report ρ and the CI as they are, and limit the claim to the MACE level)"
    elif d2["verdict"] == "FAIL":
        t4 = "limit the claim to the MACE level and state that the ordering disappears in DFT"
    else:
        t4 = "D2 is not judged because D1 is FAIL. MACE and DFT are on different scales, so limit the claim to the MACE level"
    r["iv_mlip"] = dict(D1=d1["verdict"], D2=d2["verdict"], text=t4)
    # (v) R1
    e1, e2 = res["E"]["rep1"]["verdict"], res["E"]["rep2"]["verdict"]
    if "no input" in (e1, e2):
        t5 = "Not settled (waiting for input of the regeneration)"
    elif e1 == e2 == "PASS":
        t5 = "the face selection reproduces in two independent regenerations (Wilson 95%). There is only one training seed"
    else:
        t5 = "one of the two is FLAG or FAIL. Report both values"
    r["v_r1"] = dict(E1=e1, E2=e2, text=t5)
    r["2c"] = READING_TEXT["2c"]
    return r


def evaluate(run: str, m44_root: str | None = None) -> dict:
    """m44_root: for witnesses. Only the inputs of m44 (gen_m44/results/...) are read from this root (default is run; not used in production)."""
    L = libs(run)
    ec, pd = L["ec"], L["pd"]
    t = ec.load_targets()
    runp = Path(run)
    res = {"created": time.strftime("%FT%T"), "run": run, "thr_in": THR_IN, "targets": {str(k): v for k, v in t.items()}}
    # seed 42 (existing)
    e42 = L["e4j"].read_eval(rs(SEED42_EVAL))
    g42 = gate_g990(e42)
    res["seed42"] = dict(G990=g42, A_hit=gate_ahit(e42, t, g42["verdict"]), A_T=gate_at(json.loads(Path(rs(SEED42_JUDGE)).read_text()), g42),
                         inputs=dict(eval_samples=rs(SEED42_EVAL), eval_sha256=sha256(rs(SEED42_EVAL)), judge=rs(SEED42_JUDGE), judge_sha256=sha256(rs(SEED42_JUDGE))))
    for key, rel in (("s43", "gen_s43"), ("s44", "gen_s44"), ("m43", "gen_m43"), ("m44", "gen_m44")):
        res[key] = _seed_block(Path(m44_root) if (key == "m44" and m44_root) else runp, rel, t, M44_ROWS if key == "m44" else None)
    # D1 and D2
    dft = runp / "dft" / "results" / "dft_table.csv"
    if dft.exists():
        tab = pd.read_csv(dft, keep_default_na=False, na_values=[""])
        need = {"struct_id", "arm", "k", "i", "N", "gamma_mace_post", "E_dft", "delta_gamma_dft", "gamma_dft_abs", "converged", "role"}
        if not need <= set(tab.columns):
            raise SystemExit(f"FATAL: columns of dft_table.csv are missing: {sorted(need - set(tab.columns))}")
        res["D1"] = gate_d1(tab)
        res["D2"] = gate_d2(tab, res["D1"])
        res["D_inputs"] = dict(path=str(dft), sha256=sha256(dft), n_rows=int(len(tab)), n_sample=int((tab["role"] == "sample").sum()), n_clean=int((tab["role"] == "clean").sum()))
    else:
        res["D1"] = dict(verdict="no input", path=str(dft))
        res["D2"] = dict(verdict="no input", path=str(dft))
    # E
    fc = runp / "r1rep" / "results" / "facet_counts.json"
    res["E"] = {}
    if fc.exists():
        j = json.loads(fc.read_text())
        for rep in ("rep1", "rep2"):
            res["E"][rep] = gate_e(j[rep]) if rep in j else dict(verdict="no input", reason=f"{rep} is not in facet_counts.json")
        res["E_inputs"] = dict(path=str(fc), sha256=sha256(fc))
    else:
        for rep in ("rep1", "rep2"):
            res["E"][rep] = dict(verdict="no input", path=str(fc))
    res["2c"] = dict(verdict="descriptive only", reading=READING_TEXT["2c"])
    res["composite_rules"] = [
        "Seeds with G-99-0(s) = FAIL: A_hit(s) and A_T(s) are not judged (recorded as not judgeable)",
        "Seeds with G-99-0(s) = FLAG: A_hit(s) is computed, but the cap is FLAG even if it is PASS. A_T(s) is set to FLAG by the canonical decide as 'soundness'",
        "D2 is not judged when D1 is FAIL",
        "Values pooled over seeds are not used for judgement. A gate without input is 'no input' (counted neither as FLAG nor as PASS)",
    ]
    res["description_hit_rates"] = hit_rate_table(res)
    res["reading"] = reading(res)
    return res


def render_text(res: dict) -> str:
    def f(x, nd=3):
        return "NA" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))

    lines = ["# g99_gate", f"- Created: {res['created']}  run: {res['run']}  thr_in={res['thr_in']!r}", ""]
    lines += ["## Gate verdicts", "| gate | target | verdict | values |", "|---|---|---|---|"]
    for key, lbl in (("seed42", "42(existing)"), ("s43", "43"), ("s44", "44"), ("m43", "m43(generation seed 42)"), ("m44", "m44(generation seed 42)")):
        b = res[key]
        g = b["G990"]
        lines.append(f"| G-99-0 | {lbl} | {g['verdict']} | broken rate " + (", ".join(f"{a}={f(v)}" for a, v in g["rates"].items()) if "rates" in g else "") + " |")
        a = b["A_hit"]
        if "L3" in a:
            lines.append(f"| A_hit(B_hit) | {lbl} | {a['verdict']}(raw {a['raw']}) | L3 {f(a['L3']['diff'])} [{f(a['L3']['lo'])}, {f(a['L3']['hi'])}] ({a['L3']['x']}/{a['L3']['n']} vs {a['L3']['xu']}/{a['L3']['nu']}); "
                         f"L4 {f(a['L4']['diff'])} [{f(a['L4']['lo'])}, {f(a['L4']['hi'])}] ({a['L4']['x']}/{a['L4']['n']} vs {a['L4']['xu']}/{a['L4']['nu']}) {a['note']} |")
        else:
            lines.append(f"| A_hit(B_hit) | {lbl} | {a['verdict']} | |")
        t = b["A_T"]
        lines.append(f"| A_T(B_T) | {lbl} | {t.get('final', t['verdict'])}(canonical {t['verdict']}) | " + (f"T={f(t.get('T'))} nq={f(t.get('nq'))} T_34={f(t.get('T_34'))} nq_34={f(t.get('nq_34'))} reasons={t.get('reasons')} {t.get('warn', '')}" if 'T' in t else "") + " |")
    d1, d2 = res["D1"], res["D2"]
    lines.append(f"| D1 | ρ_DM | {d1['verdict']} | " + (f"ρ={f(d1.get('rho'))} [{f(d1.get('L95'))}, {f(d1.get('U95'))}] n_valid={d1.get('n_valid')} {d1.get('reason', '')}" if 'rho' in d1 or 'n_valid' in d1 else "") + " |")
    lines.append(f"| D2 | ρ_kD | {d2['verdict']} | " + (f"ρ={f(d2.get('rho'))} [{f(d2.get('L95'))}, {f(d2.get('U95'))}] n_valid={d2.get('n_valid')} {d2.get('reason', '')}" if 'rho' in d2 else d2.get('reason', '')) + " |")
    for rep in ("rep1", "rep2"):
        e = res["E"][rep]
        lines.append(f"| E({rep[-1]}) | facet agreement rate | {e['verdict']} | " + (", ".join(f"{k}→{v['target']}: {v['match']}/{v['requested']} [{f(v['L95'])}, {f(v['U95'])}]" for k, v in e["per_target"].items()) if "per_target" in e else e.get("reason", "")) + " |")
    lines.append("| 2c | gs sweep | descriptive only | |")
    lines += ["", "## Composition rules"] + [f"- {x}" for x in res["composite_rules"]]

    def cell(d):
        return f"{d['x']}/{d['n']} = {f(d['rate'])} [{f(d['L95'])}, {f(d['U95'])}]"

    lines += ["", "## Description: post-relaxation hit rates for 3 models × {L3, L4, U} (Wilson 95%; not used for judgement)",
              "| model (training seed) | L3 | U (target t3) | L4 | U (target t4) |", "|---|---|---|---|---|"]
    for key, lbl in (("seed42", "42 (discovery sample)"), ("m43", "m43"), ("m44", "m44")):
        d = res["description_hit_rates"][key]
        lines.append(f"| {lbl} | " + (" | ".join(cell(d[c]) for c in ("L3", "U@t3", "L4", "U@t4")) if "L3" in d else " | ".join(["no input"] * 4)) + " |")
    r = res["reading"]
    lines += ["", "## How to read the preregistered rules (applied result)",
              f"- (i) Generation seeds: A_hit = {r['i_generation_seed']['A_hit']}, {r['i_generation_seed']['n_pass']} PASS → {r['i_generation_seed']['text']}",
              f"- (ii') Training seeds: B_hit(m43) = {r['ii_ckpt']['B_hit_m43']}, B_hit(m44) = {r['ii_ckpt']['B_hit_m44']} → {r['ii_ckpt']['text']}"]
    for lbl, v in r["iii_order_qualifier"].items():
        lines.append(f"- (iii) Qualifier on the ordering {lbl}: hit={v['A_hit']} T={v['T']} → {v['text']}")
    lines += [f"- (iv) MLIP: D1={r['iv_mlip']['D1']} D2={r['iv_mlip']['D2']} → {r['iv_mlip']['text']}",
              f"- (v) R1: E(1)={r['v_r1']['E1']} E(2)={r['v_r1']['E2']} → {r['v_r1']['text']}",
              f"- 2c: {r['2c']}", "",
              "Check with a perfect model: for a model with a large hit difference that also agrees with DFT, A_hit, B_hit, D2 and E are all PASS. A_T has little margin in T_34 and can be FLAG, but by (iii) the core of the claim is not weakened."]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------
# witness
# ----------------------------------------------------------------------------------------------
def _payload_cols(df):
    keep = {"arm", "i", "N", "target", "in_range", "tied_group"}
    return [c for c in df.columns if c not in keep]


def _apply_src(df, src_idx):
    """Take the 'content other than the label' of row j of out from row src_idx[j] of df (keeping the dtype of each column)."""
    out = df.copy()
    for c in _payload_cols(df):
        out[c] = df[c].to_numpy()[src_idx]
    return out


def permute_pairs(df, seed: int):
    """For each pair i, permute the 'content other than the label' (gamma, broken, structure key etc.) of the 4 rows L1-L4 (permute the k labels within the pair)."""
    L = libs(_L["run"])
    np = L["np"]
    rng = np.random.default_rng(seed)
    src = np.arange(len(df))
    pos = {(a, int(i)): j for j, (a, i) in enumerate(zip(df["arm"], df["i"]))}
    for i in sorted(int(x) for x in df.loc[df["arm"].isin(ARMS_L), "i"].unique()):
        idx = [pos[(a, i)] for a in ARMS_L]
        perm = rng.permutation(4)
        for j, p in enumerate(perm):
            src[idx[j]] = idx[p]
    return _apply_src(df, src)


def swap_l3_l4(df):
    """For each pair i, swap the contents (gamma, broken etc.) of L3 and L4."""
    L = libs(_L["run"])
    np = L["np"]
    src = np.arange(len(df))
    pos = {(a, int(i)): j for j, (a, i) in enumerate(zip(df["arm"], df["i"]))}
    for i in sorted(int(x) for x in df.loc[df["arm"].isin(("L3", "L4")), "i"].unique()):
        j3, j4 = pos[("L3", i)], pos[("L4", i)]
        src[j3], src[j4] = j4, j3
    return _apply_src(df, src)


def post_from_pre(df):
    out = df.copy()
    out["gamma_post"] = out["gamma_pre"]
    out["broken_post"] = out["broken_pre"]
    return out


def synth_hits(df, t, x3, x4, xu3, xu4):
    """Synthetic hit counts: x3 for L3 and x4 for L4 (from the first rows), xu3 for U at t3 and xu4 at t4. The others get values that are not hits (t_k+0.5, 1.0 for U). broken_post is all False."""
    out = df.copy()
    out["broken_post"] = False
    for k, x in ((3, x3), (4, x4)):
        m = out.index[out["arm"] == f"L{k}"]
        g = [t[k]] * x + [t[k] + 0.5] * (len(m) - x)
        out.loc[m, "gamma_post"] = g
    mu = out.index[out["arm"] == "U"]
    g = [t[3]] * xu3 + [t[4]] * xu4 + [1.0] * (len(mu) - xu3 - xu4)
    out.loc[mu, "gamma_post"] = g
    return out


def set_broken(df, arm_rates: dict):
    """Set broken_post to True only for the first n rows (ascending i) of each arm (arm_rates: arm -> count)."""
    out = df.copy()
    out["broken_post"] = False
    for a, n in arm_rates.items():
        m = out.index[out["arm"] == a][:n]
        out.loc[m, "broken_post"] = True
    return out


def make_dft_table(e42, n_u=10, per_arm=10):
    """Choose 50 by the rule (per_arm each over the common i that are non-broken_post in all 4 arms L1-L4 in ascending order, and n_u non-broken rows with i<64 for U in ascending order; gamma is not looked at),
    and build a DataFrame with the same columns as dft_table.csv. gamma_mace_post is the value of E_ seed 42. The DFT-side values are filled in by the caller."""
    L = libs(_L["run"])
    np, pd = L["np"], L["pd"]
    ok = e42[~e42["broken_post"]]
    common = None
    for a in ARMS_L:
        s = set(ok.loc[ok["arm"] == a, "i"])
        common = s if common is None else common & s
    ci = sorted(common)[:per_arm]
    rows = []
    for a in ARMS_L:
        for i in ci:
            r = e42[(e42["arm"] == a) & (e42["i"] == i)].iloc[0]
            rows.append(dict(struct_id=f"{a}_{i}", arm=a, k=K_OF[a], i=int(i), N=int(r["N"]), gamma_mace_post=float(r["gamma_post"])))
    ui = sorted(ok.loc[(ok["arm"] == "U") & (ok["i"] < 64), "i"])[:n_u]
    for i in ui:
        r = e42[(e42["arm"] == "U") & (e42["i"] == i)].iloc[0]
        rows.append(dict(struct_id=f"U_{i}", arm="U", k=0, i=int(i), N=int(r["N"]), gamma_mace_post=float(r["gamma_post"])))
    t = pd.DataFrame(rows)
    t["E_dft"] = np.nan
    t["delta_gamma_dft"] = np.nan
    t["gamma_dft_abs"] = np.nan
    t["converged"] = True
    t["role"] = "sample"
    return t


def _fill(t, gdft):
    t = t.copy()
    t["gamma_dft_abs"] = gdft
    t["delta_gamma_dft"] = t["gamma_dft_abs"] - GAMMA_OFFSET
    clean = dict(struct_id="clean", arm="clean", k=0, i=-1, N=56, gamma_mace_post=float("nan"), E_dft=float("nan"), delta_gamma_dft=0.0,
                 gamma_dft_abs=GAMMA_OFFSET, converged=True, role="clean")
    L = libs(_L["run"])
    return L["pd"].concat([t, L["pd"].DataFrame([clean])], ignore_index=True)


def run_witness(run: str, outdir: Path) -> int:
    L = libs(run)
    np, pd, ec, e4j, lib = L["np"], L["pd"], L["ec"], L["e4j"], L["lib"]
    outdir.mkdir(parents=True, exist_ok=True)
    t = ec.load_targets()
    e42 = e4j.read_eval(rs(SEED42_EVAL))
    rows = []   # (gate, case, expected, actual, detail)

    def rec(gate, case, expected, actual, detail):
        ok = (expected == actual)
        rows.append(dict(gate=gate, case=case, expected=expected, actual=actual, ok=ok, detail=detail))
        print(f"[{gate}/{case}] expected={expected} actual={actual} -> {'OK' if ok else 'NG'}  {detail}", flush=True)

    # ---- G-99-0 ----
    g = gate_g990(e42)
    rec("G-99-0", "PASS: E_ seed 42 as it is", "PASS", g["verdict"], f"rates={g['rates']} flag={g['flag']}")
    d = set_broken(e42, {"L2": 71})
    g = gate_g990(d)
    rec("G-99-0", "FAIL: set broken of L2 to 71/128=55.5%", "FAIL", g["verdict"], f"rates={ {a: round(v, 4) for a, v in g['rates'].items()} }")
    d = set_broken(e42, {"L1": 32, "L2": 13, "L3": 13, "L4": 13, "U": 6})
    g = gate_g990(d)
    rec("G-99-0", "FLAG: broken of L1 25% (32/128), others about 10% (13/128) (U 6/64)", "FLAG", g["verdict"], f"rates={ {a: round(v, 4) for a, v in g['rates'].items()} } spread_L={g['spread_L']:.4f}")
    g990_fail_data, g990_flag_data = set_broken(e42, {"L2": 71}), set_broken(e42, {"L1": 32, "L2": 13, "L3": 13, "L4": 13, "U": 6})

    # ---- A_hit ----
    a = gate_ahit(e42, t, "PASS")
    ok_nums = (abs(a["L3"]["diff"] - 0.180) < 5e-4 and abs(a["L3"]["lo"] - 0.082) < 5e-4 and abs(a["L3"]["hi"] - 0.261) < 5e-4
               and abs(a["L4"]["diff"] - 0.164) < 5e-4 and abs(a["L4"]["lo"] - 0.086) < 5e-4 and abs(a["L4"]["hi"] - 0.238) < 5e-4)
    rec("A_hit", "PASS: E_ seed 42 (agrees with the reference values L3 +0.180 [0.082, 0.261], L4 +0.164 [0.086, 0.238])", "PASS", a["verdict"] if ok_nums else "numbers mismatch",
        f"L3 {a['L3']['diff']:.4f} [{a['L3']['lo']:.4f}, {a['L3']['hi']:.4f}] ({a['L3']['x']}/{a['L3']['n']} vs {a['L3']['xu']}/{a['L3']['nu']}); L4 {a['L4']['diff']:.4f} [{a['L4']['lo']:.4f}, {a['L4']['hi']:.4f}] ({a['L4']['x']}/{a['L4']['n']} vs {a['L4']['xu']}/{a['L4']['nu']})")
    d = synth_hits(e42, t, 0, 0, 10, 10)
    a = gate_ahit(d, t, "PASS")
    rec("A_hit", "FAIL: set the hits of L3 and L4 to 0 and U to 10/64 (10 at t3 and 10 at t4)", "FAIL", a["verdict"],
        f"L3 {a['L3']['diff']:.4f} [{a['L3']['lo']:.4f}, {a['L3']['hi']:.4f}]; L4 {a['L4']['diff']:.4f} [{a['L4']['lo']:.4f}, {a['L4']['hi']:.4f}]")
    d = synth_hits(e42, t, int(e42.loc[(e42['arm'] == 'L3') & (abs(e42['gamma_post'] - t[3]) <= HIT_A)].shape[0]), 6, 0, 0)
    # make L3 match the actual number of hits of E_ (27/128), and set L4 to 6/128 and U to 0/64
    a = gate_ahit(d, t, "PASS")
    ok_nums = abs(a["L4"]["diff"] - 0.047) < 5e-4 and abs(a["L4"]["lo"] + 0.015) < 5e-4 and abs(a["L4"]["hi"] - 0.098) < 5e-4
    rec("A_hit", "FLAG: set L4 to 6/128 and U to 0/64 (reference value +0.047 [−0.015, 0.098])", "FLAG", a["verdict"] if ok_nums else "numbers mismatch",
        f"L3 {a['L3']['diff']:.4f} [{a['L3']['lo']:.4f}, {a['L3']['hi']:.4f}] ({a['L3']['x']}/{a['L3']['n']}); L4 {a['L4']['diff']:.4f} [{a['L4']['lo']:.4f}, {a['L4']['hi']:.4f}] ({a['L4']['x']}/{a['L4']['n']} vs {a['L4']['xu']}/{a['L4']['nu']})")
    # composition rules
    a = gate_ahit(g990_fail_data, t, "FAIL")
    rec("composition rule", "a seed with G-99-0 FAIL makes A_hit not judgeable", "not judgeable", a["verdict"], a["note"])
    a = gate_ahit(g990_flag_data, t, "FLAG")
    rec("composition rule", "a seed with G-99-0 FLAG caps PASS of A_hit to FLAG (data whose raw is PASS)", "FLAG", a["verdict"], f"raw={a['raw']} {a['note']}")
    rec("composition rule", "(precondition of the cap above: raw is PASS)", "PASS", a["raw"], "A_hit raw of the synthetic data with G-99-0 FLAG")

    # ---- A_T (run e4_judge.py judge as a child process. The canonical decision is e4_lib.decide) ----
    def judge_case(name, df):
        d = outdir / "judge" / name
        d.mkdir(parents=True, exist_ok=True)
        df.to_csv(d / "eval_samples.csv", index=False)
        env = dict(os.environ, V3R_EVAL_ROOT=run)
        cmd = [sys.executable, str(Path(run) / "scripts" / "e4_judge.py"), "judge", "--results-dir", str(d), "--ev-root", rs(NFS_E), "--cal", str(Path(run) / "results" / "calibration.json")]
        (d / "cmd.txt").write_text(" ".join(cmd) + "\n")
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        (d / "stdout.txt").write_text(p.stdout)
        (d / "stderr.txt").write_text(p.stderr)
        if p.returncode != 0 or not (d / "judge.json").exists():
            raise SystemExit(f"FATAL: e4_judge judge failed rc={p.returncode} ({name}): {p.stderr[-500:]}")
        return json.loads((d / "judge.json").read_text()), e4j.read_eval(str(d / "eval_samples.csv"))

    ej = json.loads(Path(rs(SEED42_JUDGE)).read_text())
    r = gate_at(ej, gate_g990(e42))
    rec("A_T", "PASS: E_ seed 42 (after relaxation. Canonical G_72_2=PASS) as it is", "PASS", r["verdict"], f"T={r['T']:.4f} nq={r['nq']:.4f} T_34={r['T_34']:.4f} nq_34={r['nq_34']:.4f}")
    j, dfr = judge_case("pass_pre_as_post", post_from_pre(e42))
    r = gate_at(j, gate_g990(dfr))
    same = abs(r["T"] - ej["G_72_1"]["T"]) < 1e-12 and abs(r["nq"] - ej["G_72_1"]["nq"]) < 1e-12
    rec("A_T", "PASS: E_ seed 42 before relaxation (gamma_post:=gamma_pre, broken_post:=broken_pre; literal reading of the rule)", "PASS", r["verdict"] if same else "differs from G_72_1 of E_",
        f"T={r['T']:.4f} nq={r['nq']:.4f} (G_72_1 of E_: T={ej['G_72_1']['T']:.4f} nq={ej['G_72_1']['nq']:.4f})")
    fail_seed = None
    for seed in range(0, 6):
        dfp = permute_pairs(e42, seed)
        j, dfr = judge_case(f"fail_perm_seed{seed}", dfp)
        r = gate_at(j, gate_g990(dfr))
        print(f"   (k-label permutation seed={seed}: verdict={r['verdict']} T={r['T']:.4f} nq={r['nq']:.4f} T_best={r['T_best']:.4f})", flush=True)
        if r["verdict"] == "FAIL":
            fail_seed = seed
            break
    rec("A_T", f"FAIL: permute the k labels within each pair (permutation seed={fail_seed}; the first one with T<nq counting from seed 0)", "FAIL", r["verdict"], f"T={r['T']:.4f} nq={r['nq']:.4f} T_best={r['T_best']:.4f} thr_in={THR_IN}")
    dfs = swap_l3_l4(e42)
    j, dfr = judge_case("flag_swap34", dfs)
    r = gate_at(j, gate_g990(dfr))
    has34 = any(x == "one_sided(T_34)" for x in r["reasons"])
    rec("A_T", "FLAG: swap gamma of L3 and L4 of E_ within each pair (one_sided T_34 < nq_34)", "FLAG", r["verdict"] if has34 else f"FLAG but the reasons lack one_sided(T_34): {r['reasons']}" if r["verdict"] == "FLAG" else r["verdict"],
        f"T={r['T']:.4f} nq={r['nq']:.4f} T_34={r['T_34']:.4f} nq_34={r['nq_34']:.4f} reasons={r['reasons']}")
    j2, dfr2 = judge_case("g990_fail_l2_broken55", g990_fail_data)
    r2 = gate_at(j2, gate_g990(dfr2))
    rec("composition rule", "a seed with G-99-0 FAIL (55% broken in L2) makes A_T not judgeable (final; the canonical verdict is recorded separately)", "not judgeable", r2["final"], f"canonical verdict={r2['verdict']} reasons={r2['reasons']} {r2.get('note', '')}")
    j3, dfr3 = judge_case("g990_flag_l1_broken25", g990_flag_data)
    r3 = gate_at(j3, gate_g990(dfr3))
    rec("composition rule", "a seed with G-99-0 FLAG (25% broken in L1) gets FLAG for A_T from the canonical decide with 'soundness'", "FLAG", r3["verdict"] if "soundness" in r3["reasons"] else f"{r3['verdict']} (reasons lack soundness: {r3['reasons']})",
        f"T={r3['T']:.4f} nq={r3['nq']:.4f} T_worst={r3['T_worst']:.4f} reasons={r3['reasons']}")

    # ---- D1 and D2 ----
    base = make_dft_table(e42)
    n_sel = len(base)
    rec("D1/D2 input", "selection is 4 arms x 10 + U 10 = 50", "50", str(n_sel), f"per arm: {base['arm'].value_counts().to_dict()}")
    gm = base["gamma_mace_post"].to_numpy(float)
    z = np.random.default_rng(0).normal(0.0, 1.0, size=n_sel)
    d1 = gate_d1(_fill(base, gm + 0.01 * z))
    rec("D1", "PASS: gamma_DFT := gamma_MACE + N(0, 0.01), seed 0", "PASS", d1["verdict"], f"ρ={d1['rho']:.4f} [{d1['L95']:.4f}, {d1['U95']:.4f}] n_valid={d1['n_valid']}")
    d1f = gate_d1(_fill(base, -gm))
    rec("D1", "FAIL: gamma_DFT := -gamma_MACE (rho=-1)", "FAIL", d1f["verdict"], f"ρ={d1f['rho']:.4f} [{d1f['L95']:.4f}, {d1f['U95']:.4f}]")
    grid = []
    for s100 in range(1, 121):
        sg = s100 / 200.0
        dd = gate_d1(_fill(base, gm + sg * z))
        grid.append((sg, dd["rho"], dd["L95"], dd["U95"], dd["verdict"]))
    cand = [x for x in grid if 0.30 <= x[2] <= 0.60]
    if not cand:
        raise SystemExit("FATAL: D1 FLAG witness: no sigma in the scan range gives L95 in 0.30-0.60 (check d1_flag_sigma_scan.txt)")
    pick = min(cand, key=lambda x: abs(x[2] - 0.45))
    (outdir / "d1_flag_sigma_scan.txt").write_text("sigma rho L95 U95 verdict  (seed 0, N(0,sigma))\n" + "\n".join(f"{a:.3f} {b:.4f} {c:.4f} {d_:.4f} {e}" for a, b, c, d_, e in grid) + "\n")
    d1l = gate_d1(_fill(base, gm + pick[0] * z))
    rec("D1", f"FLAG: gamma_DFT := gamma_MACE + N(0, sigma={pick[0]:.3f}), seed 0. L95 in 0.30-0.60 (sigma scan in d1_flag_sigma_scan.txt)", "FLAG", d1l["verdict"],
        f"σ={pick[0]:.3f} ρ={d1l['rho']:.4f} [{d1l['L95']:.4f}, {d1l['U95']:.4f}] n_valid={d1l['n_valid']}")
    # n_valid < 30 -> not PASS (FLAG)
    small = _fill(base, gm + 0.01 * z)
    small.loc[small.index[:25], "converged"] = False      # make 25 of the 50 not converged, leaving 25 valid
    d1s = gate_d1(small)
    rec("D1", "FLAG: n_valid=25 < 30 (the data itself is equivalent to PASS)", "FLAG", d1s["verdict"], f"ρ={d1s['rho']:.4f} [{d1s['L95']:.4f}, {d1s['U95']:.4f}] n_valid={d1s['n_valid']} {d1s.get('reason', '')}")
    rec("D1", "(precondition of the above: the same data with n>=30 is PASS)", "PASS", d1["verdict"], "")
    Lm = base["arm"].isin(ARMS_L).to_numpy()
    kk = base["k"].to_numpy()
    order = np.argsort(kk[Lm], kind="stable")
    gl = np.sort(gm[Lm])
    asc = np.full(n_sel, np.nan)
    asc_L = np.empty(Lm.sum())
    asc_L[order] = gl                       # assign gamma in ascending order to the ascending order of k
    asc[Lm] = asc_L
    asc[~Lm] = gm[~Lm]
    desc_ = np.full(n_sel, np.nan)
    desc_L = np.empty(Lm.sum())
    desc_L[order] = gl[::-1]
    desc_[Lm] = desc_L
    desc_[~Lm] = gm[~Lm]
    r = gate_d2(_fill(base, asc), None)
    rec("D2", "PASS: gamma arranged in ascending order of k", "PASS", r["verdict"], f"ρ={r['rho']:.4f} [{r['L95']:.4f}, {r['U95']:.4f}] n={r['n_valid']}")
    r = gate_d2(_fill(base, desc_), None)
    rec("D2", "FAIL: gamma arranged in descending order of k", "FAIL", r["verdict"], f"ρ={r['rho']:.4f} [{r['L95']:.4f}, {r['U95']:.4f}] n={r['n_valid']}")
    pick2 = None
    scan2 = []
    for s in range(0, 200):
        perm = np.random.default_rng(s).permutation(Lm.sum())
        pl = np.empty(Lm.sum())
        pl[:] = gl[perm]
        g_ = np.array(gm)
        g_[Lm] = pl
        rr = gate_d2(_fill(base, g_), None)
        scan2.append((s, rr["rho"], rr["L95"], rr["U95"], rr["verdict"]))
        if pick2 is None and abs(rr["rho"]) < 0.3 and rr["verdict"] == "FLAG":
            pick2 = (s, g_, rr)
    (outdir / "d2_flag_seed_scan.txt").write_text("seed rho L95 U95 verdict  (permute gamma of the L arms with default_rng(seed).permutation)\n" + "\n".join(f"{a} {b:.4f} {c:.4f} {d_:.4f} {e}" for a, b, c, d_, e in scan2) + "\n")
    if pick2 is None:
        raise SystemExit("FATAL: D2 FLAG witness: no seed in 0-199 gives |ρ|<0.3 and FLAG")
    rec("D2", f"FLAG: seed={pick2[0]} that gives |ρ|<0.3 after permuting gamma (the first FLAG found by scanning from seed 0; d2_flag_seed_scan.txt)", "FLAG", pick2[2]["verdict"],
        f"seed={pick2[0]} ρ={pick2[2]['rho']:.4f} [{pick2[2]['L95']:.4f}, {pick2[2]['U95']:.4f}] n={pick2[2]['n_valid']}")
    r = gate_d2(_fill(base, desc_), d1f)
    rec("composition rule", "D2 is not judged when D1 is FAIL", "not judged", r["verdict"], r.get("reason", ""))

    # ---- E ----
    cnt = lambda a, b, c: {"-5.2": dict(target="111", match=a, requested=128), "-5.0": dict(target="100", match=b, requested=128), "-4.9": dict(target="110", match=c, requested=128)}
    e = gate_e(cnt(111, 121, 112))
    rec("E", "PASS: original (111, 121, 112 / 128)", "PASS", e["verdict"], ", ".join(f"{k}: {v['match']}/128 [{v['L95']:.3f}, {v['U95']:.3f}]" for k, v in e["per_target"].items()))
    e = gate_e(cnt(111, 121, 50))
    rec("E", "FAIL: set one target to 50/128", "FAIL", e["verdict"], ", ".join(f"{k}: {v['match']}/128 [{v['L95']:.3f}, {v['U95']:.3f}]" for k, v in e["per_target"].items()))
    e = gate_e(cnt(111, 121, 96))
    rec("E", "FLAG: set one target to 96/128", "FLAG", e["verdict"], ", ".join(f"{k}: {v['match']}/128 [{v['L95']:.3f}, {v['U95']:.3f}]" for k, v in e["per_target"].items()))
    try:
        gate_e({"-5.2": dict(target="111", match=111, requested=127), "-5.0": dict(target="100", match=121, requested=128), "-4.9": dict(target="110", match=112, requested=128)})
        rec("E", "an input whose denominator is not 128 raises an exception", "FATAL", "passed through", "")
    except SystemExit as ex:
        rec("E", "an input whose denominator is not 128 raises an exception", "FATAL", "FATAL", str(ex))

    # ---- no input (counted neither as FLAG nor as PASS) ----
    emp = outdir / "empty_run"
    (emp / "results").mkdir(parents=True, exist_ok=True)
    for f in ("targets.json", "calibration.json"):
        if not (emp / "results" / f).exists():
            (emp / "results" / f).write_bytes((Path(run) / "results" / f).read_bytes())
    res = evaluate_with_empty(run, emp)
    unent = [k for k in ("D1", "D2") if res[k]["verdict"] == "no input"] + [f"E.{k}" for k, v in res["E"].items() if v["verdict"] == "no input"] + [k for k in ("s43", "s44", "m43", "m44") if res[k]["A_hit"]["verdict"] == "no input"]
    rec("no input", "a gate without input is reported as 'no input' and counted neither as PASS nor as FLAG", "D1,D2,E.rep1,E.rep2,s43,s44,m43,m44", ",".join(unent), f"reading(i)={res['reading']['i_generation_seed']['text']}")
    rec("no input", "reading (i): no conclusion is drawn if some seed has no input", "True", str("Not settled" in res["reading"]["i_generation_seed"]["text"]), "")

    allok = all(r_["ok"] for r_ in rows)
    (outdir / "witness_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    md = ["# g99_gate witness", f"- Measured: {time.strftime('%FT%T')}  run: {run}", "", "| gate | case | expected | measured | OK | numbers |", "|---|---|---|---|---|---|"]
    md += [f"| {r_['gate']} | {r_['case']} | {r_['expected']} | {r_['actual']} | {'OK' if r_['ok'] else 'NG'} | {r_['detail']} |" for r_ in rows]
    md += ["", f"- Fixed values of the FLAG witnesses: D1 σ={pick[0]:.3f} (seed 0) / D2 permutation seed={pick2[0]} / k-label permutation seed of A_T={fail_seed}"]
    (outdir / "witness_table.md").write_text("\n".join(md) + "\n")
    print(("G99_WITNESS_ALL_OK" if allok else "G99_WITNESS_HAS_NG"), f"n={len(rows)} ng={sum(1 for r_ in rows if not r_['ok'])}")
    return 0 if allok else 1


def evaluate_with_empty(run: str, empty_run: Path) -> dict:
    """Evaluate for a run root with no input at all (for the 'no input' witness). The scripts are the real ones (the libs have been initialized with run)."""
    L = libs(run)
    ec = L["ec"]
    t = ec.load_targets()
    res = {"seed42": None}
    e42 = L["e4j"].read_eval(rs(SEED42_EVAL))
    g42 = gate_g990(e42)
    res["seed42"] = dict(G990=g42, A_hit=gate_ahit(e42, t, g42["verdict"]), A_T=gate_at(json.loads(Path(rs(SEED42_JUDGE)).read_text()), g42))
    for key, rel in (("s43", "gen_s43"), ("s44", "gen_s44"), ("m43", "gen_m43"), ("m44", "gen_m44")):
        res[key] = _seed_block(empty_run, rel, t)
    res["D1"] = dict(verdict="no input")
    res["D2"] = dict(verdict="no input")
    res["E"] = {"rep1": dict(verdict="no input"), "rep2": dict(verdict="no input")}
    res["reading"] = reading(res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run root (set in V3R_EVAL_ROOT; the place that has scripts/ and results/)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--out", default=None)
    g.add_argument("--md", default=None)
    w = sub.add_parser("witness")
    w.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    run = str(Path(a.run).resolve())
    libs(run)
    if a.cmd == "gate":
        res = evaluate(run)
        txt = render_text(res)
        print(txt)
        if a.out:
            if Path(a.out).exists():
                raise SystemExit(f"FATAL: {a.out} already exists (overwriting is forbidden)")
            Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_json_default) + "\n")
        if a.md:
            if Path(a.md).exists():
                raise SystemExit(f"FATAL: {a.md} already exists (overwriting is forbidden)")
            Path(a.md).write_text(txt)
        return 0
    od = Path(a.out_dir) if a.out_dir else Path(run) / "tmp" / "g99_witness"
    return run_witness(run, od)


if __name__ == "__main__":
    sys.exit(main())
