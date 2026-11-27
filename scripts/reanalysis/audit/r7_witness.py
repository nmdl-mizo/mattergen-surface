"""r7_witness.py -- re-reads the output files of r1-r6, checks them against the acceptance conditions AC-A1 to AC-A10 of Part A of the plan, and saves the result to results/witness_A.txt.
Run (after r1-r6): ulimit -v 4000000; timeout 600 /usr/bin/python3 r7_witness.py
Even if an AC mismatches, the definitions and thresholds are not changed. MISMATCH is printed and the exit code is 1.
"""
import csv
import importlib.util
import json
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

OUT = []
BAD = []


def P(s=""):
    print(s)
    OUT.append(s)


def check(ac, observed, expected, ok=None):
    ok = (observed == expected) if ok is None else ok
    P("%-8s | observed %s | expected %s | %s" % (ac, observed, expected, "match" if ok else "MISMATCH"))
    if not ok:
        BAD.append(ac)


def main():
    P("# witness_A — acceptance checks of Part A of the audit reanalysis (raw output of r7_witness.py)")
    P("")
    # ---------------- AC-A1
    rows = list(csv.DictReader(open(c.RES + "/r1_seed_paired.csv")))
    r10 = [r for r in rows if r["sample_set"] == "10seed"]
    check("AC-A1a", len(r10), 80)
    check("AC-A1b", sorted({(int(r["n_c"]), int(r["n_u"])) for r in r10}), [(128, 128)])
    check("AC-A1c", sorted({(int(r["gen_seed"])) for r in r10}), list(range(45, 55)))

    # ---------------- AC-A2 (pooled from the csv)
    def pooled(k, tier):
        sub = [r for r in r10 if int(r["k"]) == k and r["tier"] == tier]
        return (sum(int(r["x_c"]) for r in sub), sum(int(r["n_c"]) for r in sub), sum(int(r["x_u"]) for r in sub), sum(int(r["n_u"]) for r in sub))
    exp = {(3, "all"): (284, 1280, 92, 1280), (4, "all"): (230, 1280, 19, 1280), (3, "NT"): (82, 1280, 31, 1280), (4, "NT"): (70, 1280, 4, 1280)}
    for key, e in exp.items():
        check("AC-A2 k=%d %s" % key, pooled(*key), e)

    # Independent check of AC-A2: are the values the same with v105_gate.py's own load_rows / delta_block (the canonical source of hit)?
    V = c.V105
    vrows = V.load_rows(c.CONF + "/results/eval_samples.csv", False)
    tt = {3: c.TARGETS[3], 4: c.TARGETS[4]}
    for k in (3, 4):
        ball = V.delta_block(vrows, tt, k, None)
        bnt = V.delta_block(vrows, tt, k, V.nt_pred())
        check("v105 independent k=%d all" % k, (ball["xL"], ball["nL"], ball["xU"], ball["nU"]), exp[(k, "all")])
        check("v105 independent k=%d NT" % k, (bnt["xL"], bnt["nL"], bnt["xU"], bnt["nU"]), exp[(k, "NT")])
    # Confirm that the check can fail (C12): with half-width 0.05 the same comparison would mismatch
    r10rows = c.load_10seed()
    x005 = c.count(c.arm_rows(r10rows, "L3"), 3, "all", a=0.05)
    P("C12 negative control: in-window count of L3 at half-width 0.05 = %d (%s the AC-A2 expected value 284)" % (x005, "differs from" if x005 != 284 else "same as (the check may not fail)"))
    if x005 == 284:
        BAD.append("C12-negative-control")

    # Compare the per-seed NT values of each stratum with the hand-computed values of v105_gate.md (s3)
    md = open(c.CONF + "/results/v105_gate.md").read()
    for k in (3, 4):
        m = re.search(r"- \(s3\) k=%d:.*?\n((?:  - .*\n)+)" % k, md)
        vals = re.findall(r"s(\d+): (\d+)/128 vs (\d+)/128", m.group(1))
        mine = c.seed_table(r10rows, k, "NT")
        ok = [(int(a), int(b), int(d)) for a, b, d in vals] == [(t["seed"], t["x_c"], t["x_u"]) for t in mine]
        check("v105_gate.md (s3) k=%d per-seed NT" % k, [(t["seed"], t["x_c"], t["x_u"]) for t in mine][:3] + ["..."], [(int(a), int(b), int(d)) for a, b, d in vals][:3] + ["..."], ok=ok)

    # ---------------- AC-A3 / A4
    def npos(k, tier):
        return sum(1 for r in r10 if int(r["k"]) == k and r["tier"] == tier and float(r["d_s"]) > 0)
    check("AC-A3 k=3 all", npos(3, "all"), 10)
    check("AC-A3 k=4 all", npos(4, "all"), 10)
    check("AC-A4 k=3 NT", npos(3, "NT"), 9)
    check("AC-A4 k=4 NT", npos(4, "NT"), 10)

    # ---------------- AC-A5
    lines = open(c.RES + "/r1_summary.md").read().split("\n")
    i0 = lines.index("## 10-seed sample (primary)")
    tab = [l for l in lines[i0:] if re.match(r"\| [34] \| ", l)][:8]
    okrow = [bool(re.search(r"\| \d+/1280 \| \d+/1280 \| .*\[[+-]\d\.\d+, [+-]\d\.\d+\] \| .* \| \[[+-]\d\.\d+, [+-]\d\.\d+\] \|", l)) for l in tab]
    check("AC-A5", (len(tab), all(okrow)), (8, True))
    check("AC-A5 intervals side by side", "pooled difference [Newcombe 95%] | mean(d_s) | cluster bootstrap 95%" in lines[i0 + 2], True)

    # ---------------- AC-A6
    r3 = open(c.RES + "/r3_epa_vs_dgamma.md").read()
    m = re.search(r"Unjoined on the post_relax_epa\.csv side: (\d+)", r3)
    n_all = re.search(r"\| all_facets \| (\d+) \|", r3)
    P("AC-A6   | unjoined on the post_relax_epa.csv side = %s / unjoined on the delta_gamma_mace.csv side = %s / n over all facets = %s (expected: n ≤ 2916. No expected value for the number unjoined)" % (
        m.group(1), re.search(r"unjoined on the delta_gamma_mace\.csv side: (\d+)", r3).group(1), n_all.group(1)))
    if not (m and n_all and int(n_all.group(1)) <= 2916):
        BAD.append("AC-A6")

    # ---------------- AC-A7 (re-read from the r4 csv + independent computation from gamma_dft_abs of dft_table)
    r4 = list(csv.DictReader(open(c.RES + "/r4_dft50_si_table.csv")))
    def cnt4(arm, k, col):
        sub = [r for r in r4 if r["arm"] == arm and int(r["k"]) == k and r["converged"] == "True"]
        return sum(1 for r in sub if r[col] == "True"), len(sub)
    check("AC-A7 mlip L3", cnt4("L3", 3, "hit_mlip"), (2, 10))
    check("AC-A7 mlip L4", cnt4("L4", 4, "hit_mlip"), (2, 10))
    check("AC-A7 mlip U@t3", cnt4("U", 3, "hit_mlip"), (0, 10))
    check("AC-A7 mlip U@t4", cnt4("U", 4, "hit_mlip"), (0, 10))
    check("AC-A7 all 50 converged=True", sum(1 for r in r4 if r["converged"] == "True" and r["arm"] != "U") + sum(1 for r in r4 if r["converged"] == "True" and r["arm"] == "U" and int(r["k"]) == 3), 50)
    check("AC-A7 dft L3", cnt4("L3", 3, "hit_dft_aligned"), (1, 10))
    check("AC-A7 dft L4", cnt4("L4", 4, "hit_dft_aligned"), (0, 10))
    check("AC-A7 dft U@t3", cnt4("U", 3, "hit_dft_aligned"), (1, 10))
    check("AC-A7 dft U@t4", cnt4("U", 4, "hit_dft_aligned"), (0, 10))
    # Equivalence (d_aggregate.py:96): does it agree with |gamma_dft_abs − t_k| ≤ 0.10?
    dft = [r for r in csv.DictReader(open(c.RB + "/dft/results/dft_table.csv")) if r["role"] == "sample"]
    alt = {}
    for r in dft:
        for k in ([3, 4] if r["arm"] == "U" else [int(r["k"])]):
            alt[(r["arm"], k)] = alt.get((r["arm"], k), 0) + int(abs(float(r["gamma_dft_abs"]) - c.TARGETS[k]) <= 0.10)
    mine = {}
    for r in r4:
        mine[(r["arm"], int(r["k"]))] = mine.get((r["arm"], int(r["k"])), 0) + int(r["hit_dft_aligned"] == "True")
    check("AC-A7 equivalence(gamma_dft_abs)", alt, mine)

    # ---------------- AC-A8
    spec = importlib.util.spec_from_file_location("n09", c.FS + "/paper/jjap-pt-surface/scratch/n09_fisher_recompute.py")
    n09 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(n09)
    right, left = n09.fisher_tails(26, 1920, 26, 1024)
    check("AC-A8", "%.4f" % right, "0.9923")
    P("         (the right tail %.10f / left tail %.10f / expected 0.99226 rounded to 4 digits gives 0.9923)" % (right, left))

    # ---------------- AC-A9
    r6 = list(csv.DictReader(open(c.RES + "/r6_novelty_tiers.csv")))
    got = {r["tier"]: int(r["count"]) for r in r6 if r["sample_set"] == "explore(gen42)" and r["arm"] == "ALL"}
    want = {"train": 403, "val": 40, "test": 44, "novel": 47, "unassignable": 40, "multi_split": 1, "enum_other": 1}
    check("AC-A9", {k: got[k] for k in want}, want)
    check("AC-A9 total", sum(got.values()), 576)

    # ---------------- AC-A10 (C12 witness)
    P("")
    P("## Raw output of the AC-A10 demonstration (common.TIER / common.hit / load_eval)")
    base = dict(arm="L3", i=0, gamma_post=2.55, broken_post=False, match_split="train")
    # inputs that fail
    try:
        c.TIER(dict(base, match_split="foo"))
        P("TIER(match_split='foo') -> no exception (FAIL)")
        BAD.append("AC-A10 TIER foo")
    except ValueError as e:
        P("TIER(match_split='foo') -> ValueError: %s" % e)
    try:
        c.TIER(dict(base, match_split=""))
        P("TIER(match_split='' , broken_post=False) -> no exception (FAIL)")
        BAD.append("AC-A10 TIER empty")
    except ValueError as e:
        P("TIER(match_split='' , broken_post=False) -> ValueError: %s" % e)
    r = c.hit(dict(base, gamma_post=None), 3)
    P("hit(gamma_post=None, k=3) -> %r" % r)
    if r is not False:
        BAD.append("AC-A10 hit None")
    # inputs that pass
    P("TIER(match_split='val') -> %r" % c.TIER(dict(base, match_split="val")))
    P("TIER(match_split='', broken_post=True) -> %r" % c.TIER(dict(base, match_split="", broken_post=True)))
    t3 = c.TARGETS[3]
    P("hit(gamma_post=t_3+0.05) -> %r (expected True)" % c.hit(dict(base, gamma_post=t3 + 0.05), 3))
    P("hit(gamma_post=t_3+0.15) -> %r (expected False)" % c.hit(dict(base, gamma_post=t3 + 0.15), 3))
    P("hit(broken_post=True, gamma_post=t_3) -> %r (expected False)" % c.hit(dict(base, gamma_post=t3, broken_post=True), 3))
    if not (c.hit(dict(base, gamma_post=t3 + 0.05), 3) is True and c.hit(dict(base, gamma_post=t3 + 0.15), 3) is False
            and c.hit(dict(base, gamma_post=t3, broken_post=True), 3) is False):
        BAD.append("AC-A10 hit positive/negative")
    # load_eval: broken_post other than True/False -> ValueError; no seed column + no gen_seed -> ValueError
    with tempfile.TemporaryDirectory() as td:
        p = td + "/x.csv"
        hdr = "arm,i,gamma_post,max_disp_relax,min_dist_post,n_unmatched_post,broken_post,match_split\n"
        open(p, "w").write(hdr + "L3,0,2.5,0.1,2.5,0,yes,train\n")
        try:
            c.load_eval(p, gen_seed=1)
            P("load_eval(broken_post='yes') -> no exception (FAIL)")
            BAD.append("AC-A10 load_eval bool")
        except ValueError as e:
            P("load_eval(broken_post='yes') -> ValueError: %s" % e)
        open(p, "w").write(hdr + "L3,0,,0.1,2.5,0,True,\n")
        rr = c.load_eval(p, gen_seed=1)
        P("load_eval(gamma_post='') -> gamma_post=%r broken_post=%r seed=%r" % (rr[0]["gamma_post"], rr[0]["broken_post"], rr[0]["seed"]))
        try:
            c.load_eval(p)
            P("load_eval(no seed column, no gen_seed) -> no exception (FAIL)")
            BAD.append("AC-A10 load_eval seed")
        except ValueError as e:
            P("load_eval(no seed column, no gen_seed) -> ValueError: %s" % e)

    # degenerate-case check of the displacement computation (r4)
    spec = importlib.util.spec_from_file_location("r4", os.path.dirname(os.path.abspath(__file__)) + "/r4_dft50_si_table.py")
    r4m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r4m)
    la, fa, na = r4m.read_vasp(c.RB + "/dft/calc/s43_L1_0/POSCAR")
    d0 = r4m.disp_frac(la, fa, fa)
    fb = [list(x) for x in fa]
    fb[0][0] += 1.0
    fb[1][2] -= 1.0
    d1 = r4m.disp_frac(la, fa, fb)
    fc = [list(x) for x in fa]
    fc[2][1] += 0.1
    d2 = r4m.disp_frac(la, fa, fc)
    P("disp_frac(itself) = %.6f (expected 0) / shift by one lattice vector = %.6f (expected 0) / shift atom 2 by 0.1 along the b axis = %.6f Å (expected 0.1 × |b| = %.6f)" % (d0, d1, d2, 0.1 * la[1][1]))
    if not (d0 == 0.0 and d1 < 1e-9 and abs(d2 - 0.1 * la[1][1]) < 1e-9):
        BAD.append("disp_frac")

    P("")
    P("## Summary: MISMATCH %d %s" % (len(BAD), BAD))
    open(c.RES + "/witness_A.txt", "w").write("\n".join(OUT) + "\n")
    sys.exit(1 if BAD else 0)


if __name__ == "__main__":
    main()
