"""common.py -- shared part of Part A (standard library only; run with /usr/bin/python3).

Shared helpers for the audit reanalysis scripts (r1-r7)
Canonical definition of hit: v105_gate.py:9 in the confirmation run (loaded from the `CONF` directory below)
  hit_k(x) = [broken_post is false] AND |gamma_post - t_k| <= 0.10 (the denominator is the number of rows of the arm; exclusions count as misses)
"""
import csv
import importlib.util
import json
import math
import os
import random
import sys

sys.dont_write_bytecode = True   # do not create __pycache__ on the side of the existing runs

FS = "${PROJECT_ROOT}/fcc-surface"
RUN = FS + "/runs/20261112_jjap-audit-reanalysis"
RES = RUN + "/results"
EV = FS + "/runs/20261002_bulkfix-v3-eval"
RB = FS + "/runs/20261026_bulkfix-v3-robustness"
CONF = FS + "/runs/20261031_v3-nontrain-confirm"
TARGETS_JSON = EV + "/results/targets.json"
BOOT_SEED = 20261112
HIT_A = 0.10
SEEDS10 = tuple(range(45, 55))

SPLIT_ALL = ("train", "val", "test", "enum_other", "novel", "unassignable", "multi_split")
NT_SET = ("val", "test", "enum_other", "novel")
NT_NOVAL_SET = ("test", "enum_other", "novel")
STRATA = ("all", "NT", "NT_noval", "outside_enum")


def _load_v105():
    p = CONF + "/scripts/v105_gate.py"
    spec = importlib.util.spec_from_file_location("v105_gate", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V105 = _load_v105()
newcombe_diff = V105.newcombe_diff     # v105_gate.py:51-57 (imported, not copied)
wilson = V105.wilson                   # v105_gate.py:41-48
quantile = V105.quantile               # v105_gate.py:73-79 (linear interpolation = numpy.quantile default)


def load_targets():
    d = json.load(open(TARGETS_JSON))
    return {k: float(d["t_%d" % k]) for k in (1, 2, 3, 4)}


TARGETS = load_targets()


def _to_float(s):
    return float(s) if s != "" else None


def load_eval(path, gen_seed=None, train_seed=42):
    """List of row dicts. For a CSV without a seed column, it is filled by the gen_seed argument.
    gamma_post is float (None if empty); broken_post is converted from 'True'/'False' to bool (anything else raises ValueError)."""
    rows = []
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        has_seed = "seed" in (rd.fieldnames or [])
        if not has_seed and gen_seed is None:
            raise ValueError("gen_seed was not given for a CSV without a seed column: " + path)
        for r in rd:
            r = dict(r)
            bp = r["broken_post"]
            if bp == "True":
                r["broken_post"] = True
            elif bp == "False":
                r["broken_post"] = False
            else:
                raise ValueError("broken_post is neither True nor False: %r (%s)" % (bp, path))
            r["gamma_post"] = _to_float(r["gamma_post"])
            r["max_disp_relax"] = _to_float(r["max_disp_relax"])
            r["min_dist_post"] = _to_float(r["min_dist_post"])
            r["n_unmatched_post"] = int(r["n_unmatched_post"]) if r["n_unmatched_post"] != "" else None
            r["i"] = int(r["i"])
            r["seed"] = int(r["seed"]) if has_seed else int(gen_seed)
            r["train_seed"] = int(train_seed)
            rows.append(r)
    return rows


def hit(row, k, a=HIT_A):
    """Same expression as v105_gate.py:9. False if gamma_post is None."""
    if row["gamma_post"] is None:
        return False
    return (not row["broken_post"]) and abs(row["gamma_post"] - TARGETS[k]) <= a


def TIER(row):
    """Return the category from match_split: train/val/test/enum_other/novel/unassignable/multi_split.
    Rows with broken_post true have an empty match_split (same convention as v105_gate.py:100-101) -> 'broken' (hit is false, so they do not fall in the window).
    Any other unknown value (including empty) raises ValueError."""
    ms = row["match_split"]
    if ms in SPLIT_ALL:
        return ms
    if ms == "" and row["broken_post"] is True:
        return "broken"
    raise ValueError("unknown match_split: %r (broken_post=%r)" % (ms, row.get("broken_post")))


def in_stratum(row, k, tier, a=HIT_A):
    if not hit(row, k, a):
        return False
    if tier == "all":
        return True
    t = TIER(row)
    if tier == "NT":
        return t in NT_SET
    if tier == "NT_noval":
        return t in NT_NOVAL_SET
    if tier == "outside_enum":
        return t == "novel"
    raise ValueError("unknown stratum: " + tier)


def count(rows, k, tier, a=HIT_A):
    return sum(1 for r in rows if in_stratum(r, k, tier, a))


def arm_rows(rows, arm):
    return [r for r in rows if r["arm"] == arm]


def by_seed(rows):
    d = {}
    for r in rows:
        d.setdefault(r["seed"], []).append(r)
    return d


def seed_table(rows, k, tier, a=HIT_A):
    """List of (x_c, n_c, x_u, n_u, d_s) per seed (ascending seed). Arm L_k and U (judged at t_k)."""
    out = []
    for s, rs in sorted(by_seed(rows).items()):
        L = arm_rows(rs, "L%d" % k)
        U = arm_rows(rs, "U")
        xc, nc = count(L, k, tier, a), len(L)
        xu, nu = count(U, k, tier, a), len(U)
        out.append(dict(seed=s, x_c=xc, n_c=nc, x_u=xu, n_u=nu, d_s=xc / nc - xu / nu))
    return out


def cluster_bootstrap(ds, B=10000, seed=BOOT_SEED):
    """Resample the seed indices with replacement and take mean(d_s). Percentiles 2.5/97.5 (v105_gate.quantile).
    random.Random(seed) is recreated at every call (independent and reproducible per pair)."""
    rng = random.Random(seed)
    m = len(ds)
    means = []
    for _ in range(B):
        means.append(sum(ds[rng.randrange(m)] for _ in range(m)) / m)
    means.sort()
    return quantile(means, 0.025), quantile(means, 0.975)


def summarize_ds(tab, boot=True, B=10000):
    ds = [t["d_s"] for t in tab]
    srt = sorted(ds)
    m = len(srt)
    med = srt[m // 2] if m % 2 else (srt[m // 2 - 1] + srt[m // 2]) / 2
    xc, nc = sum(t["x_c"] for t in tab), sum(t["n_c"] for t in tab)
    xu, nu = sum(t["x_u"] for t in tab), sum(t["n_u"] for t in tab)
    d, lo, hi = newcombe_diff(xc, nc, xu, nu)
    out = dict(n_seed=m, mean_ds=sum(ds) / m, median_ds=med,
               n_pos=sum(1 for v in ds if v > 0), n_neg=sum(1 for v in ds if v < 0), n_zero=sum(1 for v in ds if v == 0),
               pooled_xc=xc, pooled_nc=nc, pooled_xu=xu, pooled_nu=nu,
               pooled_d=d, pooled_lo=lo, pooled_hi=hi)
    if boot:
        blo, bhi = cluster_bootstrap(ds, B=B)
        out.update(boot_lo=blo, boot_hi=bhi, boot_B=B, boot_seed=BOOT_SEED)
    return out


# ---------------------------------------------------------------- location of the samples
def load_10seed():
    rows = load_eval(CONF + "/results/eval_samples.csv")
    seeds = sorted({r["seed"] for r in rows})
    if tuple(seeds) != SEEDS10 or len(rows) != 3840:
        raise ValueError("the 10-seed sample is not seeds 45-54 x 3840 rows: %s %d" % (seeds, len(rows)))
    return rows


def load_explore():
    """Exploration sample: training seed 42 x generation seeds 42 (EV), 43, 44 (RB/gen_s43, gen_s44)."""
    rows = load_eval(EV + "/results/eval_samples.csv", gen_seed=42)
    rows += load_eval(RB + "/gen_s43/results/eval_samples.csv", gen_seed=43)
    rows += load_eval(RB + "/gen_s44/results/eval_samples.csv", gen_seed=44)
    return rows


def load_trainseed(ts):
    """Training seeds 43/44 (generation seed 42)."""
    return load_eval(RB + "/gen_m%d/results/eval_samples.csv" % ts, gen_seed=42, train_seed=ts)


def fmt(x, nd=4):
    if x is None:
        return ""
    if isinstance(x, float):
        return ("%." + str(nd) + "f") % x
    return str(x)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)
