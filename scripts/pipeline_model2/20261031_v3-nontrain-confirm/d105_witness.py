#!/usr/bin/python3 -I
"""d105_witness.py - verdict witness (standard library only; /usr/bin/python3 -I on the login host).
Make synthetic CSVs (seed 45-54 x arms L3, L4, U x 128 rows = 3,840 rows, the production layout), run v105_gate.py with --witness, and compare with the expectation.
Row 8 uses the real data of seed 42 (EV). Additions: W9 = (s1) cap, P1 = row-count check in production mode (576 rows and 3,839 rows are FATAL), P2 = the synthetic table passes the production layout check.
Usage: /usr/bin/python3 -I d105_witness.py <work directory>   The output goes to stdout (saved to R105/logs/d105_witness.txt). rc 0 = all rows agree.
"""
import csv, importlib.util, json, math, os, subprocess, sys

R105 = "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm"
GATE = f"{R105}/scripts/v105_gate.py"
EV = "${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval"
T = json.load(open(f"{R105}/results/targets.json"))
T3, T4 = float(T["t_3"]), float(T["t_4"])
COLS = ["seed", "arm", "i", "gamma_post", "broken_post", "n_unmatched_post", "match_split"]


def cat_row(cat):
    """cat -> (gamma, broken, n_unmatched, match_split)"""
    k = cat.split(":")
    kind = k[0]
    if kind == "nt":       # nt:3 or nt:4 (inside the window and outside training; cycle through val/test/novel)
        return ((T3 if k[1] == "3" else T4), False, 0, "novel")
    if kind == "tr":       # tr:3 inside the window with a training configuration
        return ((T3 if k[1] == "3" else T4), False, 0, "train")
    if kind == "ua":       # ua:3 inside the window with unassignable
        return ((T3 if k[1] == "3" else T4), False, 3, "unassignable")
    if kind == "un":       # unassignable, outside the window
        return (1.0, False, 3, "unassignable")
    if kind == "br":
        return (float("nan"), True, "", "")
    if kind == "fi":       # outside the window, train
        return (1.0, False, 0, "train")
    raise ValueError(cat)


def build(path, spec):
    """spec: {arm: [(cat, count), ...]} (total 1280, the rest is filler). Put row j at seed=45+j%10, i=j//10."""
    rows = []
    for arm in ("L3", "L4", "U"):
        cats = []
        for c, n in spec.get(arm, []):
            cats += [c] * n
        assert len(cats) <= 1280, (arm, len(cats))
        cats += ["fi"] * (1280 - len(cats))
        for j, c in enumerate(cats):
            g, b, nu, ms = cat_row(c)
            rows.append([45 + j % 10, arm, j // 10, "" if (isinstance(g, float) and math.isnan(g)) else repr(g), "True" if b else "False", nu, ms])
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(COLS); w.writerows(rows)
    return len(rows)


def run_gate(csv_path, prefix, extra=()):
    p = subprocess.run(["/usr/bin/python3", "-I", GATE, "--witness", "--input", csv_path, "--targets", f"{R105}/results/targets.json", "--out-prefix", prefix, *extra],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return None, p.stderr.strip()
    return json.load(open(prefix + ".json")), p.stdout.strip()


def main():
    wd = sys.argv[1]
    os.makedirs(wd, exist_ok=True)
    L = lambda k, nt, tr: {"L3": [("nt:3", nt), ("tr:3", tr)], "L4": [("nt:4", nt), ("tr:4", tr)]}
    cases = []
    def W(name, desc, spec, expect):
        cases.append((name, desc, spec, expect))
    base = lambda nt, tr: {"L3": [("nt:3", nt), ("tr:3", tr)], "L4": [("nt:4", nt), ("tr:4", tr)]}
    s = base(64, 100); s["U"] = []
    W("W1", "NT∧hit 64/1280 for L, 0 for U", s, dict(G0="PASS", Hs="PASS", NTs="PASS", NT="PASS", branch="H_gen"))
    s = base(0, 200); s["U"] = [("nt:3", 64), ("nt:4", 64)]
    W("W2", "L 0, U 64 (200 of L inside the window with train; H is PASS)", s, dict(G0="PASS", Hs="PASS", NTs="FAIL", NT="FAIL", branch="NT_FAIL"))
    s = base(16, 100); s["U"] = [("nt:3", 16), ("nt:4", 16)]
    W("W3", "16 for both L and U", s, dict(G0="PASS", Hs="PASS", NTs="FLAG", NT="FLAG", branch="NT_FLAG"))
    s = base(64, 100); s["U"] = [("br", 768)]
    W("W4", "broken rate of U 0.6", s, dict(G0="FAIL", Hs=None, NTs=None, NT="not judgeable", branch="not judgeable"))
    s = {"L3": [("nt:3", 64), ("tr:3", 100)], "L4": [("nt:4", 16), ("tr:4", 100)], "U": [("nt:4", 16)]}
    W("W5", "k=3 PASS, k=4 FLAG", s, dict(G0="PASS", Hs="PASS", NTs="FLAG", NT="FLAG", branch="NT_FLAG"))
    s = base(64, 100); s["U"] = [("un", 320)]
    W("W6", "unassignable rate of U 0.25 (G-105-0 FLAG); NT alone is PASS", s, dict(G0="FLAG", Hs="PASS", NTs="PASS", NT="FLAG", branch="NT_FLAG"))
    s = base(64, 0); s["U"] = [("tr:3", 64), ("tr:4", 64)]
    W("W7", "L and U equal over the whole window (G-105-H FLAG); NT alone is PASS", s, dict(G0="PASS", Hs="FLAG", NTs="PASS", NT="descriptive only", branch="H_pipeline"))
    s = base(64, 100); s["U"] = [("ua:3", 55), ("ua:4", 55)]
    W("W9", "(s1) cap: counting the 55 unassignable inside the window of U as NT takes it out of PASS", s, dict(G0="PASS", Hs="PASS", NTs="PASS", NT="FLAG", branch="NT_FLAG"))
    ok_all = True
    print(f"# d105 witness  ({len(cases)} synthetic tables + real data of seed 42 + production-mode checks)")
    print("| # | input | expected (G0/H alone/NT alone/NT final/branch) | measured | verdict |"); print("|---|---|---|---|---|")
    spec_mod = importlib.util.spec_from_file_location("v105_gate", GATE); gm = importlib.util.module_from_spec(spec_mod); spec_mod.loader.exec_module(gm)
    for name, desc, spec, ex in cases:
        p = f"{wd}/{name}.csv"
        n = build(p, spec)
        o, msg = run_gate(p, f"{wd}/{name}")
        if o is None:
            print(f"| {name} | {desc} | {ex} | execution failed: {msg} | FAIL |"); ok_all = False; continue
        got = dict(G0=o["final"]["G0"], Hs=o["G-105-H"]["standalone"] if o["final"]["G0"] != "FAIL" else None,
                   NTs=o["G-105-NT"]["standalone"] if o["final"]["G0"] != "FAIL" else None, NT=o["final"]["NT"], branch=o["branch"]["name"])
        ok = all(got[k] == ex[k] for k in ex)
        ok_all &= ok
        d3, d4 = o["G-105-NT"]["delta"]["3"], o["G-105-NT"]["delta"]["4"]
        print(f"| {name} | {desc} ({n} rows) | {ex['G0']}/{ex['Hs']}/{ex['NTs']}/{ex['NT']}/{ex['branch']} | {got['G0']}/{got['Hs']}/{got['NTs']}/{got['NT']}/{got['branch']} (Δ_3 {d3['xL']} vs {d3['xU']} L95 {d3['lo']:+.4f} U95 {d3['hi']:+.4f}, Δ_4 {d4['xL']} vs {d4['xU']} L95 {d4['lo']:+.4f} U95 {d4['hi']:+.4f}) | {'PASS' if ok else 'FAIL'} |")
        # the synthetic table passes the production layout check (P2)
        rows = gm.load_rows(p, False); gm.check_production(rows)
    # W8: real data of seed 42
    pr = subprocess.run(["/usr/bin/python3", "-I", GATE, "--witness", "--input", f"{EV}/results/eval_samples.csv", "--targets", f"{EV}/results/targets.json", "--out-prefix", f"{wd}/W8_seed42"], capture_output=True, text=True)
    if pr.returncode != 0:
        print(f"| W8 | real data of seed 42 | Δ_3=+0.023 Δ_4=+0.031 RR_4≈0.63 | execution failed {pr.stderr.strip()} | FAIL |"); ok_all = False
    else:
        o = json.load(open(f"{wd}/W8_seed42.json"))
        d3, d4, r4 = o["G-105-NT"]["delta"]["3"], o["G-105-NT"]["delta"]["4"], o["RR"]["4"]
        ok = round(d3["d"], 3) == 0.023 and round(d4["d"], 3) == 0.031 and abs(r4["rr"] - 0.63) < 0.005 and (round(d3["lo"], 3), round(d3["hi"], 3), round(d4["lo"], 3), round(d4["hi"], 3)) == (-0.057, 0.082, -0.028, 0.078)
        ok_all &= ok
        print(f"| W8 | real data of seed 42 (EV/results/eval_samples.csv, 576 rows, --witness) | Δ_3=+0.023 [-0.057,+0.082] Δ_4=+0.031 [-0.028,+0.078] RR_4≈0.63 | Δ_3={d3['d']:+.4f} [{d3['lo']:+.3f},{d3['hi']:+.3f}] Δ_4={d4['d']:+.4f} [{d4['lo']:+.3f},{d4['hi']:+.3f}] RR_4={r4['rr']:.4f} ({r4['x1']}/{r4['n1']} ÷ {r4['x0']}/{r4['n0']}) RR_3={o['RR']['3']['rr']:.3f} | {'PASS' if ok else 'FAIL'} |")
    # P1: production mode is FATAL unless there are 3,840 rows
    print("\n## row-count check in production mode (without --witness)")
    out = f"{wd}/P1_should_not_exist"
    for label, path in (("576 rows (EV seed 42)", f"{EV}/results/eval_samples.csv"),):
        pr = subprocess.run(["/usr/bin/python3", "-I", GATE, "--input", path, "--targets", f"{R105}/results/targets.json"], capture_output=True, text=True)
        ok = pr.returncode == 2 and ("3840" in pr.stderr or "no seed column" in pr.stderr)
        ok_all &= ok
        print(f"- {label}: rc={pr.returncode} stderr={pr.stderr.strip()[:160]} -> {'PASS' if ok else 'FAIL'}")
    full = f"{wd}/W1.csv"; trunc = f"{wd}/P1_trunc.csv"
    lines = open(full).read().splitlines(keepends=True)
    open(trunc, "w").write("".join(lines[:-1]))   # 3,839 rows
    pr = subprocess.run(["/usr/bin/python3", "-I", GATE, "--input", trunc, "--targets", f"{R105}/results/targets.json"], capture_output=True, text=True)
    ok = pr.returncode == 2 and "3839" in pr.stderr
    ok_all &= ok
    print(f"- 3,839 rows (one row removed from W1): rc={pr.returncode} stderr={pr.stderr.strip()[:160]} -> {'PASS' if ok else 'FAIL'}")
    pr = subprocess.run(["/usr/bin/python3", "-I", GATE, "--witness", "--input", trunc, "--targets", f"{R105}/results/targets.json", "--out-prefix", f"{wd}/P1_trunc_w"], capture_output=True, text=True)
    ok = pr.returncode == 0
    ok_all &= ok
    print(f"- the same 3,839 rows with --witness: rc={pr.returncode} (the row-count check is skipped and it passes) -> {'PASS' if ok else 'FAIL'}")
    print(f"- the synthetic tables W1-W9 pass the production layout check (3,840 rows, seed 45-54 x L3/L4/U x i 0..127): already done in each row above (an exception otherwise)")
    # do not write to the production default output location on our own
    print(f"- --witness without --out-prefix: ", end="")
    pr = subprocess.run(["/usr/bin/python3", "-I", GATE, "--witness", "--input", full], capture_output=True, text=True)
    ok = pr.returncode == 2
    ok_all &= ok
    print(f"rc={pr.returncode} {pr.stderr.strip()[:100]} -> {'PASS' if ok else 'FAIL'}")
    print(f"\nWITNESS_ALL: {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
