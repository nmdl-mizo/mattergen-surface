#!/usr/bin/env python
"""e4_calib.py - targets, calibration and verdict witness. No GPU needed (CPU). The anchor is the new train set (810, not extended). The test set is not used.

Subcommands:
  targets    EV/results/targets.json (t_1=q10, t_2=q50, t_4=q90, t_3=(t_2+t_4)/2; gamma of the new train set).
  calibrate  EV/results/calibration.json: calibrate thr_in for both the pair analysis (preregistered primary) and the N-stratified analysis (preregistered alternative when pairing does not hold),
             using the N column before generation (the first 128 rows of EV/results/n_seq.csv). Which one is used is decided after generation by the prior sha (e4_judge.py; both are not produced and then chosen between).
  witness    8 verdict-witness rows + self-check + supplementary witnesses. Raw output EV/logs/e4_witness.txt, summary EV/results/e4_witness.json.
             Exit 5 if a stop criterion is met (oracle PASS < 0.9, or PASS > 0.05 for the one-sided, attractor or production-type null).

null_in: for each pair i and level k, samples drawn from new-train structures with N_i independently of the level -> T (1,000 times) -> q97.5.
oracle_in: for each pair i and level k, draw one new-train structure with N_i and |gamma - t_k| <= 0.10 (exclude out-of-range (i,k); if none is found within range, the structure of N_i whose gamma is closest to t_k) -> median of T.
thr_in = max(q97.5 of null_in, 0.3 x median of oracle_in) (the coefficient 0.3 is inherited from the earlier calibration). discriminable = median of oracle_in > 2 x q97.5 of null_in.
Random numbers: numpy.random.SeedSequence(entropy=20261002, spawn_key=(tid,)) (independent per task; reproducible regardless of the number of workers).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e4_lib as lib  # noqa: E402
import e_common as ec  # noqa: E402

SEED = 20261002
LEVELS = (1, 2, 3, 4)
COEF = 0.3


def _rng(tid: int):
    return np.random.default_rng(np.random.SeedSequence(entropy=SEED, spawn_key=(tid,)))


# ----------------------------------------------------------------------------------------------
# Reference of the new train set (gamma, N, placement signature, MASTER coordinates)
# ----------------------------------------------------------------------------------------------
class TrainPool:
    def __init__(self, with_coords: bool = True):
        rows = ec.read_split("train")
        key_sets, enum_set, att_keys, sk = ec.load_ref_tables()
        skt = sk[sk["split"] == "train"].set_index("material_id")
        self.mid = [r["material_id"] for r in rows]
        self.N = np.array([r["N"] for r in rows], dtype=int)
        self.g = np.array([r["gamma"] for r in rows], dtype=float)
        self.attr = np.array([bool(skt.loc[m, "n_unmatched"] == 0 and skt.loc[m, "key_post"] in att_keys) for m in self.mid])
        self.by_n = {int(n): np.where(self.N == n)[0] for n in np.unique(self.N)}
        self.by_n_gamma = {n: self.g[idx] for n, idx in self.by_n.items()}
        at = pd.read_csv(f"{ec.EV}/results/attractors_v3.csv", keep_default_na=False)
        pos = {m: j for j, m in enumerate(self.mid)}
        self.att_idx = {int(r.N_slab): pos[r.material_id] for r in at[at["role"] == "min_gamma"].itertuples()}
        self.master, self.cell_diag = None, None
        self.dup = np.arange(len(rows))
        if with_coords:
            self.master = []
            for r in rows:
                a = ec.read_cif_text(r["cif"])
                fr, cd = ec.master_frac_and_cell(a, np.where(r["roles"] == 1)[0])
                if self.cell_diag is None:
                    self.cell_diag = cd
                elif np.abs(cd - self.cell_diag).max() > 1e-6:
                    ec.fatal(f"{r['material_id']}: cell differs from the other structures")
                self.master.append(fr)
            for n, idx in self.by_n.items():
                gids = ec.assign_tied_groups([self.master[j] for j in idx], self.cell_diag)
                for p_, j in enumerate(idx):
                    self.dup[j] = idx[gids[p_]]

    def n_dup_structs(self) -> int:
        return int((self.dup != np.arange(len(self.dup))).sum())


def load_nseq(n: int = ec.N_PAIRS) -> np.ndarray:
    d = pd.read_csv(f"{ec.EV}/results/n_seq.csv")
    if len(d) < n or list(d["idx"][:n]) != list(range(n)):
        ec.fatal(f"n_seq.csv is invalid ({len(d)} rows)")
    return d["N"].to_numpy()[:n].astype(int)


def make_slots(nseq):
    i_arr = np.repeat(np.arange(len(nseq)), 4)
    k_arr = np.tile(np.array(LEVELS), len(nseq))
    return i_arr, k_arr, nseq[i_arr]


def inrange_arr(pool, t, N_arr, k_arr):
    tab = ec.in_range_table(pool.by_n_gamma, t)
    return np.array([tab[(int(n), int(k))] for n, k in zip(N_arr, k_arr)])


def oracle_cands(pool, t):
    cand = {}
    for n, idx in pool.by_n.items():
        gg = pool.g[idx]
        for k in LEVELS:
            m = np.abs(gg - t[k]) <= ec.HIT_A
            cand[(n, k)] = idx[m] if m.any() else idx[[int(np.argmin(np.abs(gg - t[k])))]]
    return cand


def draw_structs(pool, N_arr, k_arr, rng, oracle_levels=(), cand=None):
    """Index of the train structure for each sample. By default independent of the level (null). Only for the levels in oracle_levels, draw from structures within +-0.10."""
    s = np.empty(len(N_arr), dtype=int)
    for n in np.unique(N_arr):
        sel = N_arr == n
        s[sel] = rng.choice(pool.by_n[int(n)], size=int(sel.sum()))
    for (n, k), c in (cand or {}).items():
        if k in oracle_levels:
            sel = (N_arr == n) & (k_arr == k)
            if sel.any():
                s[sel] = rng.choice(c, size=int(sel.sum()))
    return s


def build_table(pool, nseq, s, k_arr, i_arr, inr_arr, rng, broken=None):
    """Synthetic sample of L (512 rows) + U (64 rows; only for the denominator of the soundness rate; non-broken)."""
    nL = len(s)
    nU = ec.N_U
    return dict(
        arm=np.r_[k_arr, np.zeros(nU, int)], i=np.r_[i_arr, np.arange(nU)], N=np.r_[nseq[i_arr], nseq[:nU]],
        g=np.r_[pool.g[s], np.zeros(nU)], broken=np.r_[np.zeros(nL, bool) if broken is None else broken, np.zeros(nU, bool)],
        inr=np.r_[inr_arr, np.ones(nU, bool)], attr=np.r_[pool.attr[s], np.zeros(nU, bool)],
        tg=np.r_[pool.dup[s], -1 - np.arange(nU)])


def table_health(tab) -> dict:
    d = {}
    for name, a in (("L1", 1), ("L2", 2), ("L3", 3), ("L4", 4), ("U", 0)):
        m = tab["arm"] == a
        d[name] = (int(tab["broken"][m].sum()), int(m.sum()))
    return lib.health(d)


# ----------------------------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------------------------
def T_paired_arrays(k, i, g, inr, tg):
    """T of the pair analysis (for calibration; no broken). Excludes tied pairs and out-of-range ones."""
    tied, _ = lib.tied_info(i, inr, tg)
    uni = inr & ~np.isin(i, list(tied)) if tied else inr
    return lib.T_of(k[uni], i[uni], g[uni])


def calibrate_core(pool, t, nseq, n_reps: int, tid_base: int):
    i_arr, k_arr, N_arr = make_slots(nseq)
    inr = inrange_arr(pool, t, N_arr, k_arr)
    cand = oracle_cands(pool, t)
    res = {}
    for name, olv, tid in (("null_in", (), tid_base), ("oracle_in", LEVELS, tid_base + 10)):
        rng = _rng(tid)
        Tp, Ts, tied_frac = [], [], []
        for _ in range(n_reps):
            s = draw_structs(pool, N_arr, k_arr, rng, oracle_levels=olv, cand=cand)
            g, tg = pool.g[s], pool.dup[s]
            Tp.append(T_paired_arrays(k_arr, i_arr, g, inr, tg))
            Ts.append(lib.T_of(k_arr[inr], N_arr[inr], g[inr]))
            tied, n_el = lib.tied_info(i_arr, inr, tg)
            tied_frac.append(len(tied) / n_el if n_el else float("nan"))
        res[name] = dict(paired=np.array(Tp), strat=np.array(Ts), tied_pair_frac=np.array(tied_frac))
    out = dict(n_pairs=int(len(nseq)), n_ik=int(len(k_arr)), n_ik_out_of_range=int((~inr).sum()),
               out_of_range_by_N_k={f"N{n}_L{k}": int(((N_arr == n) & (k_arr == k) & ~inr).sum())
                                    for n in sorted(set(N_arr.tolist())) for k in LEVELS if ((N_arr == n) & (k_arr == k) & ~inr).any()},
               n_oracle_nearest_fallback=int(sum(1 for (n, k), c in cand.items() if len(c) == 1 and abs(pool.g[c[0]] - t[k]) > ec.HIT_A
                                                  and ec.in_range_table(pool.by_n_gamma, t)[(n, k)])))
    for mode in ("paired", "strat"):
        nul, orc = res["null_in"][mode], res["oracle_in"][mode]
        nq = float(np.nanquantile(nul, 0.975))
        om = float(np.nanmedian(orc))
        thr = max(nq, COEF * om)
        out[mode] = dict(
            null_in=dict(q97_5=nq, median=float(np.nanmedian(nul)), sd=float(np.nanstd(nul)), n_nan=int(np.isnan(nul).sum()), reps=int(n_reps)),
            oracle_in=dict(median=om, q2_5=float(np.nanquantile(orc, 0.025)), q97_5=float(np.nanquantile(orc, 0.975)), sd=float(np.nanstd(orc)),
                           n_nan=int(np.isnan(orc).sum()), reps=int(n_reps)),
            thr_in=float(thr), thr_components=dict(null_q97_5=nq, coef=COEF, coef_x_oracle_median=COEF * om),
            discriminable=bool(om > 2 * nq),
            decision_margin=dict(null_sd=float(np.nanstd(nul)), oracle_sd=float(np.nanstd(orc)), thr_in_minus_null_q97_5=float(thr - nq)))
    out["paired"]["tied_pair_frac_mean"] = dict(null=float(np.nanmean(res["null_in"]["tied_pair_frac"])),
                                                oracle=float(np.nanmean(res["oracle_in"]["tied_pair_frac"])))
    return out


def cmd_targets(args):
    p = Path(ec.EV) / "results" / "targets.json"
    if p.exists():
        ec.fatal(f"{p} already exists (overwriting is forbidden)")
    rows = ec.read_split("train")
    g = np.array([r["gamma"] for r in rows])
    t = ec.compute_targets(g)
    by_n = {}
    for r in rows:
        by_n.setdefault(r["N"], []).append(r["gamma"])
    inr = ec.in_range_table(by_n, t)
    j = dict(t_1=t[1], t_2=t[2], t_3=t[3], t_4=t[4], n_train=len(rows), min=float(g.min()), max=float(g.max()),
             quantile_method="numpy.quantile default (linear). t_1=q10, t_2=q50, t_4=q90, t_3=(t_2+t_4)/2",
             arms={"L1": t[1], "L2": t[2], "L3": t[3], "L4": t[4], "U": None},
             n_by_N={str(n): len(v) for n, v in sorted(by_n.items())},
             min_by_N={str(n): float(min(v)) for n, v in sorted(by_n.items())}, max_by_N={str(n): float(max(v)) for n, v in sorted(by_n.items())},
             out_of_range_N_k={f"N{n}_L{k}": True for (n, k), v in sorted(inr.items()) if not v},
             reviewer_hand_calc=[2.0854, 2.3047, 2.5517, 2.7987],
             source="surface_energy_J_m2 of V3/data/csv_top/train.csv (absolute value of gamma of the top surface)")
    p.write_text(json.dumps(j, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(j, indent=1, ensure_ascii=False))
    print("E4_TARGETS_DONE")


def cmd_calibrate(args):
    out_p = Path(ec.EV) / "results" / "calibration.json"
    if out_p.exists():
        ec.fatal(f"{out_p} already exists (overwriting is forbidden)")
    t0 = time.time()
    t = ec.load_targets()
    pool = TrainPool()
    nseq = load_nseq()
    print(f"targets={t}  train={len(pool.g)}  counts per N={ {n: len(v) for n, v in sorted(pool.by_n.items())} }  train structures with duplicated coordinates={pool.n_dup_structs()}")
    print(f"N column (first 16)={nseq[:16].tolist()} counts per N={ {int(n): int((nseq == n).sum()) for n in np.unique(nseq)} }")
    cal = calibrate_core(pool, t, nseq, args.reps, tid_base=900)
    cal.update(seed=SEED, targets={str(k): v for k, v in t.items()}, n_seq_first16=nseq[:16].tolist(),
               N_counts={str(int(n)): int((nseq == n).sum()) for n in np.unique(nseq)},
               coef_note="the coefficient 0.3 is inherited from the earlier calibration",
               note_pairing="paired is the preregistered primary analysis. stratified is the preregistered alternative used when the prior sha does not agree for all pairs. e4_judge.py decides which one to use from the prior sha",
               created=time.strftime("%FT%T"))
    # summary keys (primary = paired)
    P = cal["paired"]
    cal["ac_e0"] = dict(null_in_q97_5=P["null_in"]["q97_5"], oracle_in_median=P["oracle_in"]["median"], thr_in=P["thr_in"],
                        discriminable=P["discriminable"], n_ik_out_of_range=cal["n_ik_out_of_range"], n_ik=cal["n_ik"])
    out_p.write_text(json.dumps(cal, indent=1, ensure_ascii=False) + "\n")
    for mode in ("paired", "strat"):
        m = cal[mode]
        print(f"[{mode}] null_in q97.5={m['null_in']['q97_5']:.4f} (median {m['null_in']['median']:.4f} sd {m['null_in']['sd']:.4f} n_nan {m['null_in']['n_nan']})  "
              f"oracle_in median={m['oracle_in']['median']:.4f} (q2.5 {m['oracle_in']['q2_5']:.4f} q97.5 {m['oracle_in']['q97_5']:.4f} sd {m['oracle_in']['sd']:.4f} n_nan {m['oracle_in']['n_nan']})  "
              f"thr_in={m['thr_in']:.4f} (0.3×oracle={m['thr_components']['coef_x_oracle_median']:.4f})  discriminable={m['discriminable']}")
    print(f"out-of-range (i,k) = {cal['n_ik_out_of_range']}/{cal['n_ik']}  breakdown={cal['out_of_range_by_N_k']}  number of oracle nearest-structure fallbacks (N,k)={cal['n_oracle_nearest_fallback']}")
    print(f"mean fraction of tied pairs in the pair analysis: {P['tied_pair_frac_mean']}")
    print(f"E4_CALIBRATE_DONE discriminable(paired)={P['discriminable']} elapsed={time.time() - t0:.0f}s")
    sys.exit(0 if P["discriminable"] else 4)


# ----------------------------------------------------------------------------------------------
# witness
# ----------------------------------------------------------------------------------------------
_W = {}


def _init_worker():
    pool = TrainPool()
    cal = json.loads((Path(ec.EV) / "results" / "calibration.json").read_text())
    t = ec.load_targets()
    nseq = load_nseq()
    i_arr, k_arr, N_arr = make_slots(nseq)
    _W.update(pool=pool, cal=cal, t=t, nseq=nseq, i_arr=i_arr, k_arr=k_arr, N_arr=N_arr,
              inr=inrange_arr(pool, t, N_arr, k_arr), cand=oracle_cands(pool, t))


def make_witness_table(kind: str, rng):
    W = _W
    pool, nseq, i_arr, k_arr, N_arr, inr, cand = W["pool"], W["nseq"], W["i_arr"], W["k_arr"], W["N_arr"], W["inr"], W["cand"]
    nL = len(k_arr)
    broken = np.zeros(nL, bool)
    if kind in ("oracle", "health", "attractor", "strat_oracle"):
        s = draw_structs(pool, N_arr, k_arr, rng, oracle_levels=LEVELS, cand=cand)
    elif kind in ("null", "strat_null", "attractor_X1"):
        s = draw_structs(pool, N_arr, k_arr, rng)
    elif kind == "oneside":
        s = draw_structs(pool, N_arr, k_arr, rng, oracle_levels=(4,), cand=cand)
    elif kind in ("dup", "prodnull"):
        s_pair = np.empty(len(nseq), int)
        for n in np.unique(nseq):
            sel = nseq == n
            s_pair[sel] = rng.choice(pool.by_n[int(n)], size=int(sel.sum()))
        s = s_pair[i_arr]
    else:
        raise ValueError(kind)
    tab = build_table(pool, nseq, s, k_arr, i_arr, inr, rng, broken=broken)
    tg = tab["tg"].copy()
    if kind in ("dup", "prodnull"):
        g = pool.g[s].copy()
        cd = pool.cell_diag
        for i in range(len(nseq)):
            sl = np.where(i_arr == i)[0]
            coords = []
            for j in sl:
                m = pool.master[s[j]]
                if kind == "prodnull":
                    m = m + rng.normal(0.0, 1e-3, size=m.shape) / cd[None, :]   # independent 1e-3 A perturbation per arm (not tied)
                coords.append(m)
            gids = ec.assign_tied_groups(coords, cd)       # tied is judged by coordinates (same function as production)
            for j, gg in zip(sl, gids):
                tg[j] = i * 10 + gg
        if kind == "prodnull":
            g = g + rng.normal(0.0, 0.02, size=len(g))     # independent N(0, 0.02^2) J/m^2 per arm
        tab["g"][:nL] = g
    tab["tg"] = tg
    if kind == "health":
        sel = np.where(k_arr == 4)[0]
        m = rng.permutation(len(sel))[: int(np.floor(0.3 * len(sel)))]
        tab["broken"][sel[m]] = True
    if kind in ("attractor", "attractor_X1"):
        for lv, frac in ((1, 0.6), (2, 0.3)):
            sel = np.where(k_arr == lv)[0]
            m = sel[rng.permutation(len(sel))[: int(np.floor(frac * len(sel)))]]
            for j in m:
                a = pool.att_idx[int(N_arr[j])]
                tab["g"][j] = pool.g[a]
                tab["attr"][j] = True
                tab["tg"][j] = pool.dup[a]
    return tab


def run_witness(kind: str, n_iter: int, inner_perm: int, tid: int):
    t0 = time.time()
    rng = _rng(tid)
    cal = _W["cal"]
    mode = "strat" if kind.startswith("strat_") else "paired"
    thr = cal[mode]["thr_in"]
    ver, rs, Ts, trs, h0, pre = [], [], [], [], [], []
    for _ in range(n_iter):
        tab = make_witness_table(kind, rng)
        hi = table_health(tab)
        r = lib.judge_table(tab, thr, rng, inner_perm, mode=mode, health_info=hi)
        ver.append(r["verdict"])
        rs.append(r["reasons"])
        Ts.append(r["T"])
        trs.append(r.get("tied_rate", float("nan")))
        h0.append(hi["flag"])
    n = float(len(ver))
    pr = {v: ver.count(v) / n for v in ("PASS", "FAIL", "FLAG")}

    def frac_reason(prefix):
        return float(np.mean([any(x.startswith(prefix) for x in r) for r in rs]))

    return dict(kind=kind, mode=mode, n_iter=n_iter, inner_perm=inner_perm, thr_in=thr, probs=pr,
                reason_rates={p: frac_reason(p) for p in ("one_sided", "attractor", "soundness", "condition_ignored", "weak_tracking", "not_evaluated", "T_undefined")},
                T_median=float(np.nanmedian(Ts)), T_q10=float(np.nanquantile(Ts, 0.1)), T_q90=float(np.nanquantile(Ts, 0.9)),
                tied_rate_min=float(np.nanmin(trs)) if not np.all(np.isnan(trs)) else None,
                tied_rate_median=float(np.nanmedian(trs)) if not np.all(np.isnan(trs)) else None,
                health_flag_rate=float(np.mean(h0)), elapsed_s=time.time() - t0)


def run_k_false(tid: int):
    t = dict(_W["t"])
    t_flat = {k: t[2] for k in LEVELS}
    pool, nseq = _W["pool"], _W["nseq"]
    c = calibrate_core(pool, t_flat, nseq, 1000, tid_base=tid)
    P = c["paired"]
    return dict(kind="K_false", null_q97_5=P["null_in"]["q97_5"], oracle_median=P["oracle_in"]["median"], thr_in=P["thr_in"],
                discriminable=P["discriminable"], n_ik_out_of_range=c["n_ik_out_of_range"])


def self_checks(w):
    """Measure agreement with the reference statistics, the fast permutation null and the equivalence of tied (check that the check itself works on both the failing and the passing side)."""
    from p1_s0b_calib import compute_T, compute_u  # reference implementation of the earlier recipe (unchanged)
    rng = _rng(777)
    pool, i_arr, k_arr, N_arr, inr, cand, nseq = (_W[x] for x in ("pool", "i_arr", "k_arr", "N_arr", "inr", "cand", "nseq"))
    w("=== self-check")
    # (a) u_within and T_of agree with compute_u and compute_T of the earlier calibration (group = pair i; groups with fewer than 2 remaining samples are dropped by T_of, so the comparison side drops them first)
    mu = mt = 0.0
    for _ in range(20):
        s = draw_structs(pool, N_arr, k_arr, rng, oracle_levels=LEVELS if rng.random() < 0.5 else (), cand=cand)
        g = pool.g[s]
        gid2, k2, g2 = lib._drop_small(i_arr[inr], k_arr[inr], g[inr])
        mu = max(mu, float(np.abs(lib.u_within(gid2, g2) - compute_u(gid2, g2)).max()))
        mt = max(mt, abs(lib.T_of(k2, gid2, g2) - compute_T(k2, gid2, g2)))
    w(f"(a) u_within vs compute_u of the earlier calibration (group = pair i): max difference {mu:.2e}  T_of vs compute_T: max difference {mt:.2e} (20 samples; expected < 1e-12)")
    # (b) agreement of the q97.5 of the fast permutation null and of the naive permutation (calling compute_T per permutation)
    s = draw_structs(pool, N_arr, k_arr, rng)
    i2, k2, g2 = lib._drop_small(i_arr[inr], k_arr[inr], pool.g[s][inr])
    fast = lib.perm_null(k2, i2, g2, rng, n_perm=4000)
    ks = pd.Series(k2)
    Ts = []
    for _ in range(1000):
        kp = ks.groupby(i2).transform(lambda x: rng.permutation(x.to_numpy())).to_numpy()
        Ts.append(compute_T(kp, i2, g2))
    slow = float(np.quantile(Ts, 0.975))
    w(f"(b) permutation-null q97.5: fast (4000 permutations)={fast:.4f}  naive (calling compute_T per permutation, 1000 permutations)={slow:.4f}  difference={abs(fast - slow):.4f} (tolerance 0.03)")
    # (c) tied is judged by coordinates: 4 copies of one structure are tied, 4 different structures of the same N are not tied
    bad = 0
    for _ in range(100):
        n = int(rng.choice([m for m, v in pool.by_n.items() if len(v) >= 4]))
        idx = pool.by_n[n]
        s0 = int(rng.choice(idx))
        same = ec.assign_tied_groups([pool.master[s0]] * 4, pool.cell_diag)
        diff4 = rng.choice(idx, size=4, replace=False)
        diff = ec.assign_tied_groups([pool.master[int(x)] for x in diff4], pool.cell_diag)
        bad += int(len(set(same)) != 1) + int(len(set(diff)) != 4)
    w(f"(c) tied (judged by coordinates): 4 copies of one structure form 1 group, 4 different structures of the same N form 4 groups: mismatches {bad}/200 (expected 0)")
    # (d) degenerate: T is NaN for constant input (not rounded to 0); tied_rate=1 when all samples are identical
    nanT = lib.T_of(np.array([1, 2, 3, 4] * 3), np.repeat(np.arange(3), 4), np.full(12, 0.5))
    w(f"(d) degenerate: 3 pairs with constant gamma -> T = {nanT} (expected nan)")
    return dict(u_diff=mu, T_diff=mt, null_fast=fast, null_slow=slow, null_diff=abs(fast - slow), tied_mismatch=bad, nan_T=bool(np.isnan(nanT)))


def cmd_witness(args):
    t0 = time.time()
    sfx = "_r3" if args.r3 else ""   # r3 (the attractor row) is written under a separate name. The output of r1 is not overwritten
    out_log, out_json = Path(ec.EV) / "logs" / f"e4_witness{sfx}.txt", Path(ec.EV) / "results" / f"e4_witness{sfx}.json"
    for p in (out_log, out_json):
        if p.exists():
            ec.fatal(f"{p} already exists (overwriting is forbidden)")
    lines = []

    def w(s=""):
        print(s, flush=True)
        lines.append(s)

    cal = json.loads((Path(ec.EV) / "results" / "calibration.json").read_text())
    w(f"# verdict witness{' (r3: only the attractor row uses a replaced null sample)' if args.r3 else ''}  {time.strftime('%F %T')}  seed={SEED}  iterations {args.n_iter} per row  permutations inside the permutation null {args.inner_perm} (production e4_judge uses 10,000)")
    w(f"thr_in(paired)={cal['paired']['thr_in']:.4f}  thr_in(strat)={cal['strat']['thr_in']:.4f}  null_in q97.5={cal['paired']['null_in']['q97_5']:.4f}  oracle_in median={cal['paired']['oracle_in']['median']:.4f}")
    _init_worker()
    sc = self_checks(w)

    registered = ["oracle", "null", "dup", "prodnull", "health", "oneside", "attractor"]
    supp = ["attractor_X1", "strat_oracle", "strat_null"]
    tasks = [(k, 100 + j) for j, k in enumerate(registered + supp)]
    if args.r3:
        # r3: the "attractor" row replaces the null sample (attractor_X1). The kind and random tid of the other rows are the same as in r1 (only the attractor row differs from r1).
        # The supplementary attractor_X1 was promoted to a registered row, so it is not duplicated (tid 107 stays unused).
        supp = ["strat_oracle", "strat_null"]
        tasks = [(("attractor_X1" if k == "attractor" else k), tid) for k, tid in tasks if k != "attractor_X1"]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futs = {k: ex.submit(run_witness, k, args.n_iter, args.inner_perm, tid) for k, tid in tasks}
        fk = ex.submit(run_k_false, 200)
        for k in registered + supp:
            results[k] = futs["attractor_X1" if (args.r3 and k == "attractor") else k].result()
        results["K_false"] = fk.result()

    def pr(r):
        p = r["probs"]
        return f"PASS={p['PASS']:.3f} FAIL={p['FAIL']:.3f} FLAG={p['FLAG']:.3f}"

    w("")
    w("=== verdict witness (the 8 preregistered rows; synthesized from structures of the new train set)")
    rows = []
    r = results["oracle"]
    ok = r["probs"]["PASS"] >= 0.9
    rows.append(("PASS (oracle sample, broken 0)", f"PASS≥0.9", f"{pr(r)}  T median={r['T_median']:.3f} (q10 {r['T_q10']:.3f})", ok))
    r = results["null"]
    ok = r["probs"]["FAIL"] >= 0.9
    rows.append(("FAIL (independent draw)", "FAIL≥0.9", f"{pr(r)}  T median={r['T_median']:.3f}", ok))
    r = results["dup"]
    ok = (r["tied_rate_min"] == 1.0) and r["probs"]["FAIL"] == 1.0
    rows.append(("FAIL (condition ignored, duplicated)", "tied_rate=1.0 -> FAIL", f"{pr(r)}  tied_rate min={r['tied_rate_min']} median={r['tied_rate_median']}  reason 'condition_ignored' rate={r['reason_rates']['condition_ignored']:.3f}", ok))
    r = results["prodnull"]
    ok = r["probs"]["FAIL"] >= 0.9 and abs(r["T_median"]) < 0.05
    rows.append(("FAIL (production-type null: duplicated + independent N(0,0.02^2) + 1e-3 A coordinate perturbation)", "median of T about 0, FAIL>=0.9",
                 f"{pr(r)}  T median={r['T_median']:.4f}  tied_rate max/median={r['tied_rate_median']}", ok))
    r = results["health"]
    ok = r["probs"]["FLAG"] == 1.0 and r["health_flag_rate"] == 1.0
    rows.append(("FLAG (soundness, 30% broken in L4)", "soundness FLAG -> verdict FLAG", f"{pr(r)}  soundness-FLAG rate={r['health_flag_rate']:.3f}  reason 'soundness' rate={r['reason_rates']['soundness']:.3f}", ok))
    r = results["oneside"]
    ok = r["probs"]["PASS"] <= 0.05 and r["reason_rates"]["one_sided"] >= 0.9
    rows.append(("FLAG (one-sided, only L4 is oracle)", "PASS<=0.05, reason 'one_sided'>=0.9", f"{pr(r)}  reason 'one_sided' rate={r['reason_rates']['one_sided']:.3f}  T median={r['T_median']:.3f}", ok))
    r = results["attractor"]
    ok = r["probs"]["PASS"] <= 0.05 and r["reason_rates"]["attractor"] >= 0.9
    att_lab = ("r3: 60% of L1 and 30% of L2 of the null sample replaced by min_gamma (same construction as X1)" if args.r3 else "60% of L1 and 30% of L2 of the oracle replaced by min_gamma")
    rows.append((f"FLAG (attractor: {att_lab})", "PASS<=0.05, reason 'attractor'>=0.9",
                 f"{pr(r)}  reason 'attractor' rate={r['reason_rates']['attractor']:.3f}  T median={r['T_median']:.3f}", ok))
    r = results["K_false"]
    ok = (r["discriminable"] is False)
    rows.append(("discriminability false (calibrated with t_1..t_4 all set to t_2)", "discriminable=false",
                 f"discriminable={r['discriminable']}  oracle_in median={r['oracle_median']:.4f}  null_in q97.5={r['null_q97_5']:.4f}  thr_in={r['thr_in']:.4f}", ok))
    for name, exp, got, ok in rows:
        w(f"[{'OK' if ok else 'NG'}] {name}\n      expected: {exp}\n      measured: {got}")

    w("")
    w("=== supplementary (outside the preregistration; to check whether the witnesses in the table could fail to pass or fail to fail; not used for verdicts)")
    if not args.r3:
      r = results["attractor_X1"]
      w(f"[supplement S1] attractor type X1 (same construction as X1 of an earlier calibration: 60% of L1 and 30% of L2 of the **null sample** replaced by min_gamma): {pr(r)}  reason 'attractor' rate={r['reason_rates']['attractor']:.3f}  T median={r['T_median']:.3f}")
      r = results["attractor"]
      w(f"[supplement S1'] reason breakdown as registered (replacement of the oracle sample): one_sided rate={r['reason_rates']['one_sided']:.3f} attractor rate={r['reason_rates']['attractor']:.3f} weak_tracking rate={r['reason_rates']['weak_tracking']:.3f} soundness rate={r['reason_rates']['soundness']:.3f}")
    r = results["oracle"]
    w(f"[supplement S2] reason breakdown of the oracle (when not PASS): one_sided rate={r['reason_rates']['one_sided']:.3f} attractor rate={r['reason_rates']['attractor']:.3f} soundness rate={r['reason_rates']['soundness']:.3f}")
    for k, lab in (("strat_oracle", "S3 N-stratified oracle (thr_in from the stratified calibration)"), ("strat_null", "S4 N-stratified independent draw")):
        r = results[k]
        w(f"[supplement {lab}] {pr(r)}  T median={r['T_median']:.3f}  thr_in={r['thr_in']:.4f}")

    # --- stop criteria ---
    stop = []
    if results["oracle"]["probs"]["PASS"] < 0.9:
        stop.append(f"oracle PASS rate {results['oracle']['probs']['PASS']:.3f} < 0.9")
    for k, lab in (("oneside", "one-sided"), ("attractor", "attractor"), ("prodnull", "production-type null")):
        if results[k]["probs"]["PASS"] > 0.05:
            stop.append(f"{lab} PASS rate {results[k]['probs']['PASS']:.3f} > 0.05")
    w("")
    w(f"stop criteria (oracle PASS rate<0.9; PASS rate>0.05 for one-sided, attractor and production-type null) met by: {len(stop)} rows")
    for s_ in stop:
        w(f"  - {s_}")
    n_ng = sum(1 for _, _, _, ok in rows if not ok)
    w(f"witness rows (of 8) not meeting expectation: {n_ng}")
    w(f"E4_WITNESS_DONE elapsed={time.time() - t0:.0f}s stop_triggered={bool(stop)}")
    out_log.write_text("\n".join(lines) + "\n")
    out_json.write_text(json.dumps(dict(self_checks=sc, results=results, stop=stop, rows=[dict(name=a, expect=b, got=c, ok=bool(d)) for a, b, c, d in rows],
                                        params=dict(seed=SEED, n_iter=args.n_iter, inner_perm=args.inner_perm)), indent=1, ensure_ascii=False, default=float) + "\n")
    sys.exit(5 if stop else 0)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("targets").set_defaults(fn=cmd_targets)
    p = sub.add_parser("calibrate")
    p.add_argument("--reps", type=int, default=1000)
    p.set_defaults(fn=cmd_calibrate)
    p = sub.add_parser("witness")
    p.add_argument("--n-iter", type=int, default=1000)
    p.add_argument("--inner-perm", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--r3", action="store_true", help="the r3 construction (attractor row = replaced null sample). Output goes to e4_witness_r3.{txt,json}")
    p.set_defaults(fn=cmd_witness)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
