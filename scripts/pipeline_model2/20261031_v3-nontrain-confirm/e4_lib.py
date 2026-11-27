"""e4_lib.py - statistics and verdicts (single source of truth). Imported by e4_calib.py (calibration and witness) and e4_judge.py (production).

Idea of the statistics:
  Within pair i (4 samples L1-L4 with the same seed and the same N): u = mean rank of gamma / number of remaining samples. T = Spearman(k, u). Remaining = L samples that are non-broken and in range (in_range).
  Pairs with fewer than 2 remaining samples are not included in T (u carries no order information). Pairs that are tied (the structures of the remaining samples are identical by coordinates) are also excluded from T.
  T_12, T_23, T_34, T_nonattr, T_worst and T_best are computed by recomputing u from the respective sample sets (same convention as _T_dir, T_nonattr and T_worst of the earlier recipe).
  The permutation null nq is the q97.5 of T with the level labels of the remaining samples permuted within each pair (u is invariant, so it is computed with inner products of ranks; same idea as perm_null_q975_fast of the earlier calibration).
  The N-stratified analysis (the preregistered alternative when pairing does not hold) uses the same functions with gid = N (same quantities as T_in and permutation_null_q975 of the earlier recipe; no ties).
Agreement with the reference compute_T/compute_u of the earlier calibration script is measured in the self-check of e4_calib.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

BIG = 1.0e6
LEVELS = (1, 2, 3, 4)
HEALTH_ABS = 0.20   # soundness: upper limit of the broken rate in all 5 arms
HEALTH_SPREAD = 0.10  # soundness: upper limit of max - min of the broken rate over L1-L4
TIED_RATE_MAX = 0.5   # tracking verdict (1): tied_rate > 0.5 -> FAIL (condition_ignored)


# ----------------------------------------------------------------------------------------------
# Basic components
# ----------------------------------------------------------------------------------------------
def _drop_small(gid, *arrs, min_size: int = 2):
    gid = np.asarray(gid)
    _, inv, cnt = np.unique(gid, return_inverse=True, return_counts=True)
    m = cnt[inv] >= min_size
    return (gid[m],) + tuple(np.asarray(a)[m] for a in arrs)


def u_within(gid, g) -> np.ndarray:
    """Mean rank of gamma within the group (gid) / number of samples in the group (compute_u of the earlier calibration with the group set to gid; vectorized)."""
    s = pd.Series(np.asarray(g, dtype=float))
    gid = np.asarray(gid)
    r = s.groupby(gid).rank(method="average").to_numpy()
    n = s.groupby(gid).transform("size").to_numpy()
    return r / n


def spearman_fast(x, y) -> float:
    rx, ry = rankdata(x), rankdata(y)
    rxc, ryc = rx - rx.mean(), ry - ry.mean()
    den = float(np.sqrt((rxc ** 2).sum() * (ryc ** 2).sum()))
    if den == 0.0:
        return float("nan")
    return float((rxc * ryc).sum() / den)


def T_of(k, gid, g) -> float:
    """T = Spearman(k, u). Groups with fewer than 2 remaining samples are dropped. A degenerate (constant) case gives NaN (not rounded to 0)."""
    gid2, k2, g2 = _drop_small(gid, k, g)
    if len(k2) < 3:
        return float("nan")
    return spearman_fast(k2, u_within(gid2, g2))


def perm_null(k, gid, g, rng, n_perm: int = 10000, q: float = 0.975, return_all: bool = False):
    """Quantile of T with the k labels permuted within each group (NaN excluded)."""
    gid2, k2, g2 = _drop_small(gid, k, g)
    if len(k2) < 3:
        return (float("nan"), None) if return_all else float("nan")
    u = u_within(gid2, g2)
    rk = rankdata(k2)
    ru = rankdata(u)
    ruc = ru - ru.mean()
    nu = float(np.sqrt((ruc ** 2).sum()))
    if nu == 0.0 or np.all(rk == rk[0]):
        return (float("nan"), None) if return_all else float("nan")
    order = np.argsort(gid2, kind="stable")
    sg = gid2[order]
    bounds = np.flatnonzero(np.r_[True, sg[1:] != sg[:-1], True])
    sizes = np.diff(bounds)
    M = np.empty((n_perm, len(k2)), dtype=float)
    for s in np.unique(sizes):
        starts = bounds[:-1][sizes == s]
        idx = order[starts[:, None] + np.arange(s)[None, :]]
        sub = np.broadcast_to(rk[idx], (n_perm,) + idx.shape).copy()
        M[:, idx] = rng.permuted(sub, axis=2)
    Mc = M - rk.mean()
    nk = np.sqrt((Mc ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        Ts = (Mc @ ruc) / (nk * nu)
    Ts = Ts[np.isfinite(Ts)]
    v = float(np.quantile(Ts, q)) if len(Ts) else float("nan")
    return (v, Ts) if return_all else v


def extreme_g(k, g, broken, direction: str) -> np.ndarray:
    """Replace broken gamma by extreme values (worst: top +BIG for L1 and L2, bottom -BIG for L3 and L4; best is the reverse)."""
    k = np.asarray(k)
    gx = np.asarray(g, dtype=float).copy()
    broken = np.asarray(broken, bool)
    lo = k <= 2
    if direction == "worst":
        gx[broken & lo] = BIG
        gx[broken & ~lo] = -BIG
    elif direction == "best":
        gx[broken & lo] = -BIG
        gx[broken & ~lo] = BIG
    else:
        raise ValueError(direction)
    return gx


# ----------------------------------------------------------------------------------------------
# tied and soundness
# ----------------------------------------------------------------------------------------------
def tied_info(pair, rem, tg):
    """Tied decision per pair. rem: bool of the remaining (non-broken and in range) L samples, tg: structure group id (same value within a pair = identical by coordinates).
    Returns (tied_pair_ids:set, n_eligible_pairs:int). eligible = pairs with 2 or more remaining samples. tied = eligible and the remaining samples have only one kind of tg."""
    df = pd.DataFrame(dict(pair=np.asarray(pair)[rem], tg=np.asarray(tg)[rem]))
    if df.empty:
        return set(), 0
    a = df.groupby("pair")["tg"].agg(n="size", nu="nunique")
    elig = a[a["n"] >= 2]
    tied = set(elig.index[elig["nu"] == 1].tolist())
    return tied, int(len(elig))


def health(broken_by_arm: dict) -> dict:
    """Soundness for the two verdict stages. broken_by_arm: arm -> (n_broken, n) (the 5 arms L1..L4 and U).
    OK: rate <= 0.20 in all 5 arms and max-min of the L1-L4 rates <= 0.10. Otherwise FLAG."""
    rates = {a: (nb / n if n else float("nan")) for a, (nb, n) in broken_by_arm.items()}
    lr = [rates[a] for a in ("L1", "L2", "L3", "L4") if a in rates]
    flag_abs = any(r > HEALTH_ABS for r in rates.values())
    spread = (max(lr) - min(lr)) if lr else float("nan")
    flag_spread = bool(spread > HEALTH_SPREAD)
    return dict(rates=rates, spread_L=spread, flag_abs=bool(flag_abs), flag_spread=flag_spread, flag=bool(flag_abs or flag_spread))


# ----------------------------------------------------------------------------------------------
# Full set of statistics and verdict
# ----------------------------------------------------------------------------------------------
def core_stats(k, gid, g, broken, attr, rng, n_perm: int) -> dict:
    """From the L samples that are in range and not tied (k, gid, g, broken, attr), return the full set of statistics and the permutation null."""
    k, gid, g = np.asarray(k), np.asarray(gid), np.asarray(g, dtype=float)
    broken, attr = np.asarray(broken, bool), np.asarray(attr, bool)
    keep = ~broken
    st = {}
    st["n_samples"] = int(keep.sum())
    st["T"] = T_of(k[keep], gid[keep], g[keep])
    st["nq"] = perm_null(k[keep], gid[keep], g[keep], rng, n_perm)
    gw = extreme_g(k, g, broken, "worst")
    gb = extreme_g(k, g, broken, "best")
    st["T_worst"] = T_of(k, gid, gw)
    st["T_best"] = T_of(k, gid, gb)
    for lv, name in (((1, 2), "12"), ((2, 3), "23"), ((3, 4), "34")):
        m = keep & np.isin(k, lv)
        st[f"T_{name}"] = T_of(k[m], gid[m], g[m])
        st[f"nq_{name}"] = perm_null(k[m], gid[m], g[m], rng, n_perm)
    m = keep & ~attr
    st["T_nonattr"] = T_of(k[m], gid[m], g[m])
    st["nq_nonattr"] = perm_null(k[m], gid[m], g[m], rng, n_perm)
    st["n_nonattr"] = int(m.sum())
    return st


def decide(st: dict, thr_in: float, tied_rate: float | None, health_flag: bool, mode: str = "paired") -> tuple[str, list[str]]:
    """Verdict order of the two verdict stages (the single place that holds it). Returns: (verdict, list of reasons)."""
    if mode == "paired":
        if tied_rate is None or np.isnan(tied_rate):
            return "FLAG", ["no_pairs(zero pairs with 2 or more remaining)"]
        if tied_rate > TIED_RATE_MAX:
            return "FAIL", ["condition_ignored(tied_rate>0.5)"]
    T, nq, Tw, Tb = st["T"], st["nq"], st["T_worst"], st["T_best"]
    if np.isnan(T) or np.isnan(nq):
        return "FLAG", ["T_undefined"]
    cand = bool(T >= thr_in and Tw >= nq)
    if cand:
        reasons = []
        if health_flag:
            reasons.append("soundness")
        for name in ("12", "23", "34"):
            a, b = st[f"T_{name}"], st[f"nq_{name}"]
            if np.isnan(a) or np.isnan(b):
                reasons.append(f"not_evaluated(T_{name})")
            elif a < b:
                reasons.append(f"one_sided(T_{name})")
        a, b = st["T_nonattr"], st["nq_nonattr"]
        if np.isnan(a) or np.isnan(b):
            reasons.append("not_evaluated(T_nonattr)")
        elif a < b:
            reasons.append("attractor")
        return ("FLAG" if reasons else "PASS"), reasons
    if T < nq and Tb < thr_in:
        return "FAIL", []
    return "FLAG", ["weak_tracking"]


def judge_table(tab: dict, thr_in: float, rng, n_perm: int, mode: str = "paired", health_info: dict | None = None) -> dict:
    """Entry point shared by synthetic and production inputs. tab: dict of arrays (arm: 0=U, 1..4=L, i, N, g, broken, inr, attr, tg).
    mode='paired': pair i is the group, tied pairs are removed. mode='strat': the group is N and ties are not handled (preregistered alternative).
    health_info: return value of health() (soundness of one of the verdict stages). If None, treated as sound (used in part of the witness)."""
    arm = np.asarray(tab["arm"])
    L = arm >= 1
    k = arm[L]
    i, N = np.asarray(tab["i"])[L], np.asarray(tab["N"])[L]
    g, broken = np.asarray(tab["g"], float)[L], np.asarray(tab["broken"], bool)[L]
    inr, attr, tg = np.asarray(tab["inr"], bool)[L], np.asarray(tab["attr"], bool)[L], np.asarray(tab["tg"])[L]
    out = dict(mode=mode)
    if mode == "paired":
        rem = inr & ~broken
        tied, n_elig = tied_info(i, rem, tg)
        n_tied = len(tied)
        out.update(n_pairs_eligible=n_elig, n_pairs_tied=n_tied, tied_rate=(n_tied / n_elig if n_elig else float("nan")))
        in_tied = np.isin(i, list(tied)) if tied else np.zeros(len(i), bool)
        uni = inr & ~in_tied
        gid = i
        tr = out["tied_rate"]
    elif mode == "strat":
        uni = inr
        gid = N
        tr = None
    else:
        raise ValueError(mode)
    st = core_stats(k[uni], gid[uni], g[uni], broken[uni], attr[uni], rng, n_perm)
    flag_h = bool(health_info["flag"]) if health_info else False
    v, reasons = decide(st, thr_in, tr, flag_h, mode)
    out.update(st)
    out.update(verdict=v, reasons=reasons, health_flag=flag_h)
    return out


# ----------------------------------------------------------------------------------------------
# Helpers for estimation (Wilson, Newcombe, bootstrap)
# ----------------------------------------------------------------------------------------------
def wilson(x: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(p), float(c - h), float(c + h))


def newcombe_diff(x1: int, n1: int, x2: int, n2: int):
    """Newcombe 95% interval (combining Wilson intervals) for the difference p1-p2 of two proportions."""
    p1, l1, u1 = wilson(x1, n1)
    p2, l2, u2 = wilson(x2, n2)
    d = p1 - p2
    lo = d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return float(d), float(lo), float(hi)


def boot_median_ci(v, rng, n_boot: int = 10000):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (float("nan"), float("nan"), float("nan"))
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    meds = np.median(v[idx], axis=1)
    return float(np.median(v)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))
