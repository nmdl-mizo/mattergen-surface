#!/usr/bin/python3 -I
"""v105_gate.py - verdicts of the confirmation on configurations outside the training set (standard library only; /usr/bin/python3 -I on the login host; also works with the python of mace-mh on compute nodes).

Design: the preregistered design of the confirmation (r1) and its review.
Input: eval_samples.csv (in production, R105/results/eval_samples.csv made by d105_merge.py; columns seed, arm, i, gamma_post, broken_post, n_unmatched_post, match_split, etc.).
  Production is **FATAL unless there are 3,840 rows** (no partial aggregation). All cells of seed 45-54 x arms L3, L4, U x 128 samples must be present.
  Only with `--witness` are the row-count and cell-layout checks skipped (without a seed column, seed=42 is assumed; row 8 of the witness table). The range check of values (the 7 values of match_split; empty only for rows with broken_post true) is always performed.
Definition of the quantities:
  hit_k(x) = [broken_post is false] and |gamma_post - t_k| <= 0.10. NT(x) = match_split in {val, test, enum_other, novel}. The denominator is the requested number (rows of the arm; exclusions count as misses).
  Δ_k = p_NT(L_k) - p_NT(U) (Newcombe 95%). Δ^all_k uses hit_k only (regardless of split). RR_k = P(hit|NT, L_k)/P(hit|train, L_k) (Katz 95%).
  S_k = Δ_k/Δ^all_k (resampling seeds with replacement, 10,000 times, random.Random(1). Replicates with Δ^all <= 0 cannot be defined and are removed, with the count reported).
Gates: G-105-0 (broken rate and unassignable rate of the pooled arms), G-105-H (Δ^all_k), G-105-NT (Δ_k). Decision order FAIL -> PASS -> FLAG. Composition rules, (s1)-(s4), the branches and wording of the main text, and the description.
Output: --out-prefix.json / .md (in production the default is R105/results/v105_gate.{json,md}; FATAL if they exist = no overwriting).
Implementer's choices (points where the design gives no explicit formula): (1) the denominator of the unassignable rate is the requested number of the arm and the numerator is the rows with match_split=="unassignable". (2) When x of RR is 0: x0=0 and x1>0 gives +inf (treated as >=1), x1=0 and x0>0 gives 0,
  both 0 or an empty population is undefined (the branch is RR_undefined). The Katz interval is computed only when x1>0 and x0>0. (3) The lower side of (s1) (unassignable counted as train) does not change the numerator of Δ_k, so it is equivalent to the main judgement. Only the upper side (counted as NT) is a real sensitivity.
"""
import argparse, csv, hashlib, json, math, os, random, sys

HIT_A = 0.10
NT_SET = ("val", "test", "enum_other", "novel")
SPLIT7 = ("unassignable", "multi_split", "train", "val", "test", "enum_other", "novel")
KS = (3, 4)
ARM_OF = {3: "L3", 4: "L4"}
U = "U"
SEEDS_PROD = tuple(range(45, 55))
N_CELL = 128
N_TOTAL = 3840
R105 = next((c for c in ("${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm", "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm") if os.path.isdir(c)),
            "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm")   # compute nodes use ${NFS_MOUNT_SERVER}, the login host uses ${NFS_MOUNT_LOCAL}
Z95 = 1.959963984540054
G0_BROKEN_FAIL, G0_ABS = 0.50, 0.20
BOOT_N, BOOT_SEED = 10000, 1


def fatal(msg, rc=2):
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(rc)


# ---------------------------------------------------------------- statistics (same formulas as e4_lib.py:236-254)
def wilson(x, n, z=Z95):
    if n == 0:
        return (float("nan"),) * 3
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (p, c - h, c + h)


def newcombe_diff(x1, n1, x2, n2):
    p1, l1, u1 = wilson(x1, n1)
    p2, l2, u2 = wilson(x2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (d, lo, hi)


def katz_rr(x1, n1, x0, n0):
    """RR = (x1/n1)/(x0/n0). The interval is the logarithmic (Katz) 95% one. Returns dict(rr, lo, hi, status)."""
    if n1 == 0 or n0 == 0 or (x1 == 0 and x0 == 0):
        return dict(rr=None, lo=None, hi=None, status="undefined", x1=x1, n1=n1, x0=x0, n0=n0)
    if x0 == 0:
        return dict(rr=float("inf"), lo=None, hi=None, status="inf", x1=x1, n1=n1, x0=x0, n0=n0)
    if x1 == 0:
        return dict(rr=0.0, lo=None, hi=None, status="zero", x1=x1, n1=n1, x0=x0, n0=n0)
    rr = (x1 / n1) / (x0 / n0)
    se = math.sqrt(1 / x1 - 1 / n1 + 1 / x0 - 1 / n0)
    return dict(rr=rr, lo=math.exp(math.log(rr) - Z95 * se), hi=math.exp(math.log(rr) + Z95 * se), status="ok", x1=x1, n1=n1, x0=x0, n0=n0)


def quantile(sorted_v, q):
    """Linear interpolation (same as the numpy.quantile default)."""
    m = len(sorted_v)
    pos = q * (m - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, m - 1)
    return sorted_v[lo] + (sorted_v[hi] - sorted_v[lo]) * (pos - lo)


# ---------------------------------------------------------------- input
def load_rows(path, witness):
    rows = []
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        need = ["arm", "i", "gamma_post", "broken_post", "n_unmatched_post", "match_split"]
        miss = [c for c in need if c not in (rd.fieldnames or [])]
        if miss:
            fatal(f"the input lacks columns: {miss} ({path})")
        has_seed = "seed" in rd.fieldnames
        if not has_seed and not witness:
            fatal("no seed column (required in production)")
        for r in rd:
            bp = r["broken_post"]
            if bp not in ("True", "False"):
                fatal(f"broken_post is not True/False: {bp!r}")
            broken = bp == "True"
            ms = r["match_split"]
            if broken and ms != "":
                fatal(f"match_split={ms!r} in a row with broken_post true (it should be empty): arm={r['arm']} i={r['i']}")
            if (not broken) and ms not in SPLIT7:
                fatal(f"match_split={ms!r} of a row with broken_post false is none of the 7 values (including empty): arm={r['arm']} i={r['i']}")
            g = r["gamma_post"]
            try:
                gv = float(g) if g != "" else float("nan")
            except ValueError:
                fatal(f"gamma_post is not a number: {g!r}")
            if (not broken) and not math.isfinite(gv):
                fatal(f"gamma_post is not finite in a row with broken_post false: arm={r['arm']} i={r['i']}")
            rows.append(dict(seed=int(r["seed"]) if has_seed else 42, arm=r["arm"], i=int(r["i"]), gamma=gv, broken=broken, ms=ms))
    return rows


def check_production(rows):
    if len(rows) != N_TOTAL:
        fatal(f"the input has {len(rows)} rows (production must have {N_TOTAL} rows; partial aggregation is forbidden)")
    cell = {}
    for r in rows:
        cell.setdefault((r["seed"], r["arm"]), []).append(r["i"])
    want = {(s, a) for s in SEEDS_PROD for a in ("L3", "L4", U)}
    if set(cell) != want:
        fatal(f"the (seed, arm) cells are not seed 45-54 x L3, L4, U: extra={sorted(set(cell) - want)[:5]} missing={sorted(want - set(cell))[:5]}")
    for k, v in cell.items():
        if sorted(v) != list(range(N_CELL)):
            fatal(f"cell {k} has i outside 0..{N_CELL - 1} (duplicates or gaps): n={len(v)}")


# ---------------------------------------------------------------- aggregation
def is_hit(r, t):
    return (not r["broken"]) and abs(r["gamma"] - t) <= HIT_A


def cnt(rows, pred):
    return sum(1 for r in rows if pred(r))


def arm_rows(rows, arm):
    return [r for r in rows if r["arm"] == arm]


def nt_pred(extra=()):
    s = set(NT_SET) | set(extra)
    return lambda r: r["ms"] in s


def delta_block(rows, t, k, pred_cls):
    """pred_cls(r): rows counted as 'NT'. If None, the split is ignored (Δ^all)."""
    L, Uu = arm_rows(rows, ARM_OF[k]), arm_rows(rows, U)
    f = (lambda r: is_hit(r, t[k])) if pred_cls is None else (lambda r: is_hit(r, t[k]) and pred_cls(r))
    xL, xU = cnt(L, f), cnt(Uu, f)
    d, lo, hi = newcombe_diff(xL, len(L), xU, len(Uu))
    return dict(xL=xL, nL=len(L), xU=xU, nU=len(Uu), pL=xL / len(L), pU=xU / len(Uu), d=d, lo=lo, hi=hi)


def verdict(blocks):
    """Decision order FAIL -> PASS -> FLAG. blocks: {k: block}."""
    if any(b["hi"] < 0 for b in blocks.values()):
        return "FAIL"
    if all(b["lo"] > 0 for b in blocks.values()):
        return "PASS"
    return "FLAG"


def gate0(rows):
    per = {}
    for a in ("L3", "L4", U):
        R = arm_rows(rows, a)
        n = len(R)
        per[a] = dict(n=n, broken=cnt(R, lambda r: r["broken"]), unassignable=cnt(R, lambda r: r["ms"] == "unassignable"))
        per[a]["broken_rate"] = per[a]["broken"] / n
        per[a]["unassignable_rate"] = per[a]["unassignable"] / n
    if any(v["broken_rate"] > G0_BROKEN_FAIL for v in per.values()):
        v = "FAIL"
    elif all(v["broken_rate"] <= G0_ABS and v["unassignable_rate"] <= G0_ABS for v in per.values()):
        v = "PASS"
    else:
        v = "FLAG"
    return dict(verdict=v, per_arm=per)


def seed_counts(rows, t, k, seeds):
    out = {}
    for s in seeds:
        Rs = [r for r in rows if r["seed"] == s]
        L, Uu = arm_rows(Rs, ARM_OF[k]), arm_rows(Rs, U)
        f_nt = lambda r: is_hit(r, t[k]) and r["ms"] in NT_SET
        f_all = lambda r: is_hit(r, t[k])
        out[s] = dict(nL=len(L), nU=len(Uu), xL_nt=cnt(L, f_nt), xU_nt=cnt(Uu, f_nt), xL_all=cnt(L, f_all), xU_all=cnt(Uu, f_all))
    return out


def bootstrap_S(sc, rng):
    seeds = sorted(sc)
    if len(seeds) < 2:
        return dict(lo=None, hi=None, n_valid=0, n_excluded=0, note="only one seed, so no bootstrap")
    vals, excl = [], 0
    for _ in range(BOOT_N):
        pick = [rng.choice(seeds) for _ in seeds]
        s = {key: sum(sc[p][key] for p in pick) for key in ("nL", "nU", "xL_nt", "xU_nt", "xL_all", "xU_all")}
        d_nt = s["xL_nt"] / s["nL"] - s["xU_nt"] / s["nU"]
        d_all = s["xL_all"] / s["nL"] - s["xU_all"] / s["nU"]
        if d_all > 0:
            vals.append(d_nt / d_all)
        else:
            excl += 1
    if not vals:
        return dict(lo=None, hi=None, n_valid=0, n_excluded=excl, note="no replicate with Δ^all>0")
    vals.sort()
    return dict(lo=quantile(vals, 0.025), hi=quantile(vals, 0.975), n_valid=len(vals), n_excluded=excl,
                note="10,000 bootstrap resamples at the seed level (random.Random(1)), replicates with Δ^all>0 only. The 95% interval is the 2.5/97.5 percentile")


def analyze(rows, t, witness):
    seeds = sorted({r["seed"] for r in rows})
    out = dict(n_rows=len(rows), seeds=seeds, targets={f"t_{k}": t[k] for k in KS}, witness_mode=witness)
    g0 = gate0(rows)
    out["G-105-0"] = g0
    nt = nt_pred()
    nt_up = nt_pred(("unassignable",))
    main = {k: delta_block(rows, t, k, nt) for k in KS}
    allb = {k: delta_block(rows, t, k, None) for k in KS}
    upper = {k: delta_block(rows, t, k, nt_up) for k in KS}
    lower = {k: delta_block(rows, t, k, nt) for k in KS}   # unassignable counted as train = the numerator of NT does not change
    novel = {k: delta_block(rows, t, k, lambda r: r["ms"] == "novel") for k in KS}
    v_nt, v_h = verdict(main), verdict(allb)
    v_up, v_lo = verdict(upper), verdict(lower)
    s1_cap = (v_nt == "PASS") and (v_up != "PASS" or v_lo != "PASS")
    out["G-105-NT"] = dict(standalone=v_nt, delta={str(k): main[k] for k in KS})
    out["G-105-H"] = dict(standalone=v_h, delta_all={str(k): allb[k] for k in KS})
    # composition rules
    reasons = []
    if g0["verdict"] == "FAIL":
        h_final, nt_final = "not judgeable", "not judgeable"
        reasons.append("G-105-0 is FAIL -> G-105-H and G-105-NT are not judgeable")
    else:
        h_final = v_h
        if v_h != "PASS":
            nt_final = "descriptive only"
            reasons.append(f"G-105-H is {v_h} -> the NT result is kept descriptive")
        else:
            nt_final = v_nt
            if v_nt == "PASS" and g0["verdict"] == "FLAG":
                nt_final = "FLAG"
                reasons.append("G-105-0 is FLAG -> the PASS of NT is capped to FLAG")
            if v_nt == "PASS" and s1_cap:
                nt_final = "FLAG"
                reasons.append(f"(s1) sensitivity (upper {v_up}, lower {v_lo}) moves it out of PASS -> capped to FLAG")
    out["final"] = dict(G0=g0["verdict"], H=h_final, NT=nt_final, reasons=reasons)
    out["s1"] = dict(main=v_nt, upper=dict(verdict=v_up, delta={str(k): upper[k] for k in KS}), lower=dict(verdict=v_lo, delta={str(k): lower[k] for k in KS}),
                     cap=s1_cap, note="The lower bound (unassignable counted as train) does not change the numerator of NT, so it is equivalent to the main judgement. The upper bound counts unassignable as NT")
    out["s2_novel_only"] = dict(verdict=verdict(novel), delta={str(k): novel[k] for k in KS})
    # (s3) per seed
    s3 = {}
    for k in KS:
        rowsk = []
        for s in seeds:
            Rs = [r for r in rows if r["seed"] == s]
            b = delta_block(Rs, t, k, nt)
            rowsk.append(dict(seed=s, **b))
        ds = [x["d"] for x in rowsk]
        s3[str(k)] = dict(per_seed=rowsk, d_min=min(ds), d_max=max(ds), n_seed_positive_L95=sum(1 for x in rowsk if x["lo"] > 0),
                          n_seed_positive_point=sum(1 for x in rowsk if x["d"] > 0), n_seeds=len(rowsk))
    out["s3_per_seed"] = s3
    # (s4) in-window counts by NT breakdown, description
    s4, desc = {}, {}
    for k in KS:
        s4[str(k)] = {}
        for a in (ARM_OF[k], U):
            R = arm_rows(rows, a)
            s4[str(k)][a] = {m: cnt(R, lambda r, m=m: is_hit(r, t[k]) and r["ms"] == m) for m in SPLIT7}
    for a in ("L3", "L4", U):
        R = arm_rows(rows, a)
        desc[a] = dict(n=len(R), match_split={m: cnt(R, lambda r, m=m: r["ms"] == m) for m in SPLIT7}, broken_post=cnt(R, lambda r: r["broken"]))
    share = {}
    for k in KS:
        for a in (ARM_OF[k], U):
            R = arm_rows(rows, a)
            h = cnt(R, lambda r: is_hit(r, t[k]))
            hn = cnt(R, lambda r: is_hit(r, t[k]) and r["ms"] in NT_SET)
            p, lo, hi = wilson(hn, h) if h else (None, None, None)
            share[f"{a}@t{k}"] = dict(hit_all=h, hit_nt=hn, share=p, wilson_lo=lo, wilson_hi=hi)
    out["s4_nt_breakdown_hits"] = s4
    out["descriptive"] = dict(arm_match_split=desc, nt_share_of_window_hits=share)
    # RR and S
    rr, S = {}, {}
    rng = random.Random(BOOT_SEED)
    for k in KS:
        L = arm_rows(rows, ARM_OF[k])
        f = lambda r: is_hit(r, t[k])
        nNT, nTr = cnt(L, lambda r: r["ms"] in NT_SET), cnt(L, lambda r: r["ms"] == "train")
        xNT, xTr = cnt(L, lambda r: f(r) and r["ms"] in NT_SET), cnt(L, lambda r: f(r) and r["ms"] == "train")
        rr[str(k)] = katz_rr(xNT, nNT, xTr, nTr)
        sc = seed_counts(rows, t, k, seeds)
        d_all = allb[k]["d"]
        bs = bootstrap_S(sc, rng)
        S[str(k)] = dict(point=(main[k]["d"] / d_all) if d_all > 0 else None, delta=main[k]["d"], delta_all=d_all, **bs)
    out["RR"], out["S"] = rr, S
    # branches
    def rr_cls(k):
        r = rr[str(k)]
        if r["status"] == "undefined": return "undefined"
        return "ge1" if (r["rr"] >= 1) else "lt1"
    cls = {k: rr_cls(k) for k in KS}
    if g0["verdict"] == "FAIL":
        branch = "not judgeable"
    elif h_final != "PASS":
        branch = "H_pipeline"
    elif nt_final == "PASS":
        if "undefined" in cls.values(): branch = "RR_undefined"
        elif all(c == "ge1" for c in cls.values()): branch = "H_gen"
        else: branch = "H_partial"
    elif nt_final == "FLAG":
        branch = "NT_FLAG"
    elif nt_final == "FAIL":
        branch = "NT_FAIL"
    else:
        branch = "undefined"
    out["branch"] = dict(name=branch, rr_class=cls)
    out["text"] = branch_text(out, branch)
    return out


def f3(x, sign=True):
    return "n/a" if x is None else (f"{x:+.3f}" if sign else f"{x:.3f}")


def ci(b):
    return f"{b['d']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}]"


def rr_str(r):
    if r["rr"] is None: return "undefined"
    if r["status"] == "inf": return "∞ (0 in-window structures with training configurations)"
    if r["status"] == "zero": return "0 (0 in-window structures outside the training set)"
    return f"{r['rr']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"


def s_str(s):
    if s["point"] is None: return "n/a"
    if s["lo"] is None: return f"{s['point']:.2f} (no interval)"
    return f"{s['point']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]"


def branch_text(o, branch):
    d3, d4 = o["G-105-NT"]["delta"]["3"], o["G-105-NT"]["delta"]["4"]
    r3, r4 = o["RR"]["3"], o["RR"]["4"]
    s3, s4 = o["S"]["3"], o["S"]["4"]
    pre = "For v3 (the model with training seed 42), "
    smp = "(Seed 42 is the discovery sample and seeds 45 to 54 are the confirmation sample. The confirmation sample has n = 1280 per arm.)"
    if branch == "not judgeable":
        return "G-105-0 (soundness) is FAIL, so G-105-H and G-105-NT are not judgeable. Investigate the samples and the pipeline (the broken rate of an arm exceeded 0.50)."
    if branch == "H_pipeline":
        return "G-105-H (positive control) is not PASS. Suspect a problem in the samples or the pipeline (all 5 existing v3 runs have A_hit PASS). The NT result is kept descriptive."
    if branch == "H_gen":
        return (f"{pre}even when restricted to configurations absent from the training data (structures whose site key does not match train), the in-window rates of L3 and L4 are higher than for the unconditional arm (Δ_3 = {ci(d3)}, Δ_4 = {ci(d4)}). "
                f"Structures outside the training set fall into the window at a rate equal to or higher than structures with training configurations (RR_3 = {rr_str(r3)}, RR_4 = {rr_str(r4)}). The effect of conditioning cannot be explained by retrieval of training configurations alone. {smp}")
    if branch == "H_partial":
        return (f"{pre}even when restricted to configurations absent from the training data, the in-window rates of L3 and L4 are higher than for the unconditional arm (Δ_3 = {ci(d3)}, Δ_4 = {ci(d4)}). "
                f"However, most of the in-window increment comes from structures with training configurations (S_3 = {s_str(s3)}, S_4 = {s_str(s4)}), and the rate at which structures outside the training set fall into the window is lower than for structures with training configurations (RR_3 = {rr_str(r3)}, RR_4 = {rr_str(r4)}). "
                f"The claim is that the effect is mainly retrieval and also extends to configurations outside the training set. {smp}")
    if branch == "RR_undefined":
        return f"{pre}NT is PASS (Δ_3 = {ci(d3)}, Δ_4 = {ci(d4)}) but RR is undefined (RR_3 = {rr_str(r3)}, RR_4 = {rr_str(r4)}), so H_gen and H_partial cannot be separated. The decision is left to the authors."
    if branch == "NT_FLAG":
        extra = "(includes the cap from G-105-0 or (s1): " + "; ".join(o["final"]["reasons"]) + ")" if o["final"]["reasons"] else ""
        sh = o["descriptive"]["nt_share_of_window_hits"]
        shs = " (measured: share of structures outside the training set among those in the window: L3 " + f"{sh['L3@t3']['hit_nt']}/{sh['L3@t3']['hit_all']}, L4 {sh['L4@t4']['hit_nt']}/{sh['L4@t4']['hit_all']}. Replace the phrase '20 to 30%' of the preregistered wording with the measured values)"
        return (f"{pre}20 to 30% of the structures in the window had configurations absent from the training data{shs}. The difference in the in-window rate restricted to configurations outside the training set is not settled with n = 1280 (Δ_3 = {ci(d3)}, Δ_4 = {ci(d4)}). "
                f"The claim stays at the level of retrieval. {extra}{smp}")
    if branch == "NT_FAIL":
        return f"{pre}when restricted to configurations absent from the training data, conditioning does not raise the in-window rate (Δ_3 = {ci(d3)}, Δ_4 = {ci(d4)}). The effect of conditioning comes from retrieval of training configurations. State this as the scope of applicability. {smp}"
    return "branch undefined"


def render_md(o):
    L = []
    w = L.append
    w("# v105_gate verdict")
    w("")
    w(f"- Mode: {'witness (no row-count check)' if o['witness_mode'] else 'production (3,840 rows)'} / rows {o['n_rows']} / seed {o['seeds']}")
    w(f"- Targets: t_3 = {o['targets']['t_3']!r}, t_4 = {o['targets']['t_4']!r}")
    fi = o["final"]
    w(f"- **Final**: G-105-0 = {fi['G0']} / G-105-H = {fi['H']} ({o['G-105-H']['standalone']} on its own) / G-105-NT = {fi['NT']} ({o['G-105-NT']['standalone']} on its own)")
    for r in fi["reasons"]:
        w(f"  - {r}")
    w(f"- **Branch**: {o['branch']['name']} (RR classes {o['branch']['rr_class']})")
    w("")
    w("## G-105-0 (pooled arms)")
    w("| arm | n | broken_post | unassignable |"); w("|---|---|---|---|")
    for a, v in o["G-105-0"]["per_arm"].items():
        w(f"| {a} | {v['n']} | {v['broken']} ({v['broken_rate']:.3f}) | {v['unassignable']} ({v['unassignable_rate']:.3f}) |")
    w(f"- verdict: {o['G-105-0']['verdict']}")
    w("")
    for name, key, field in (("G-105-NT (Δ_k: NT∧hit)", "G-105-NT", "delta"), ("G-105-H (Δ^all_k: everything inside the window)", "G-105-H", "delta_all")):
        w(f"## {name}")
        w("| k | L count/n | U count/n | Δ [Newcombe 95%] |"); w("|---|---|---|---|")
        for k in ("3", "4"):
            b = o[key][field][k]
            w(f"| {k} | {b['xL']}/{b['nL']} | {b['xU']}/{b['nU']} | {ci(b)} |")
        w(f"- Verdict on its own: {o[key]['standalone']}")
        w("")
    w("## Magnitude (RR_k, S_k)")
    for k in ("3", "4"):
        r, s = o["RR"][k], o["S"][k]
        w(f"- k={k}: RR = {rr_str(r)} (NT∧hit {r['x1']}/{r['n1']} ÷ train∧hit {r['x0']}/{r['n0']}). S = {s_str(s)} (Δ={s['delta']:+.4f}, Δ^all={s['delta_all']:+.4f}; {s.get('note','')}; valid {s.get('n_valid')}, excluded {s.get('n_excluded')})")
    w("")
    w("## Sensitivity (not used for judgement, except that (s1) is used to cap a PASS)")
    s1 = o["s1"]
    w(f"- (s1) main {s1['main']} / upper bound (unassignable counted as NT) {s1['upper']['verdict']}: " + ", ".join(f"Δ_{k}={ci(s1['upper']['delta'][k])}" for k in ("3", "4")) + f" / lower bound {s1['lower']['verdict']} / cap={s1['cap']}")
    s2 = o["s2_novel_only"]
    w(f"- (s2) novel only, {s2['verdict']}: " + ", ".join(f"Δ_{k}={ci(s2['delta'][k])} ({s2['delta'][k]['xL']} vs {s2['delta'][k]['xU']})" for k in ("3", "4")))
    for k in ("3", "4"):
        s3 = o["s3_per_seed"][k]
        w(f"- (s3) k={k}: per-seed Δ minimum {s3['d_min']:+.3f}, maximum {s3['d_max']:+.3f}; seeds with point estimate >0: {s3['n_seed_positive_point']}/{s3['n_seeds']}; seeds with per-seed L95>0: {s3['n_seed_positive_L95']}/{s3['n_seeds']}")
        w("  - " + ", ".join(f"s{x['seed']}: {x['xL']}/{x['nL']} vs {x['xU']}/{x['nU']} ({x['d']:+.3f})" for x in s3["per_seed"]))
    w("- (s4) in-window counts by NT breakdown")
    for k in ("3", "4"):
        for a, v in o["s4_nt_breakdown_hits"][k].items():
            w(f"  - t{k} {a}: " + " ".join(f"{m}={v[m]}" for m in SPLIT7))
    w("")
    w("## Descriptive only")
    for a, v in o["descriptive"]["arm_match_split"].items():
        w(f"- {a}: n={v['n']} broken_post={v['broken_post']} " + " ".join(f"{m}={v['match_split'][m]}" for m in SPLIT7))
    for k, v in o["descriptive"]["nt_share_of_window_hits"].items():
        w(f"- NT share of the in-window count, {k}: {v['hit_nt']}/{v['hit_all']}" + ("" if v["share"] is None else f" = {v['share']:.3f} (Wilson 95% [{v['wilson_lo']:.3f}, {v['wilson_hi']:.3f}])"))
    w("")
    w("## Wording for the main text")
    w(o["text"])
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=f"{R105}/results/eval_samples.csv")
    ap.add_argument("--targets", default=f"{R105}/results/targets.json")
    ap.add_argument("--witness", action="store_true", help="skip the row-count and cell-layout checks (seed 42 if there is no seed column). Requires --out-prefix")
    ap.add_argument("--out-prefix", default=None)
    a = ap.parse_args()
    if a.witness and not a.out_prefix:
        fatal("--witness requires --out-prefix (do not write to the production output location)")
    prefix = a.out_prefix or f"{R105}/results/v105_gate"
    if not a.witness and os.path.abspath(prefix) != f"{R105}/results/v105_gate":
        fatal("production does not accept --out-prefix (the output is fixed to R105/results/v105_gate.{json,md})")
    for ext in (".json", ".md"):
        if os.path.exists(prefix + ext):
            fatal(f"{prefix + ext} already exists (overwriting is forbidden)")
    tj = json.load(open(a.targets))
    t = {k: float(tj[f"t_{k}"]) for k in KS}
    rows = load_rows(a.input, a.witness)
    if not a.witness:
        check_production(rows)
    else:
        for arm in ("L3", "L4", U):
            if not arm_rows(rows, arm):
                fatal(f"the input has no arm {arm} (missing)")
    o = analyze(rows, t, a.witness)
    o["input"] = dict(path=a.input, sha256=hashlib.sha256(open(a.input, "rb").read()).hexdigest(), targets_path=a.targets)
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    json.dump(o, open(prefix + ".json", "w"), ensure_ascii=False, indent=1, allow_nan=True)
    open(prefix + ".md", "w").write(render_md(o))
    fi = o["final"]
    print(f"V105_GATE G0={fi['G0']} H={fi['H']} NT={fi['NT']} (standalone H={o['G-105-H']['standalone']} NT={o['G-105-NT']['standalone']}) branch={o['branch']['name']} -> {prefix}.{{json,md}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
