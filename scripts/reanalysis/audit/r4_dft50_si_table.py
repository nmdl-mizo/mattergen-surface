"""r4_dft50_si_table.py -- R4: supplementary table of the 50 DFT structures.
Run: ulimit -v 4000000; timeout 600 /usr/bin/python3 r4_dft50_si_table.py
Output: results/r4_dft50_si_table.csv, .md

Implementer's choice (deviation from the plan): the plan says to import poscar_io.py of the reference run for reading POSCAR/CONTCAR,
  but poscar_io.py imports numpy at the top (:4). /usr/bin/python3 has no numpy (ModuleNotFoundError was measured), so it cannot be imported.
  Therefore the same reading as poscar_io.read_vasp (:13-38: line 1 scale, lines 2-4 lattice, line 5 elements, line 6 atom counts, Selective dynamics, Direct)
  was reimplemented with the standard library.
"""
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

DFT = c.RB + "/dft"
GAMMA_OFFSET = 1.8949          # d_aggregate.py:28
HIT_A = 0.10
ARMS = ("L1", "L2", "L3", "L4", "U")


def read_vasp(path):
    """Standard-library version of poscar_io.read_vasp (:13-38). Returns: lattice (3x3 list), frac (list of 3), n."""
    lines = open(path).read().split("\n")
    scale = float(lines[1].split()[0])
    lat = [[float(x) * scale for x in lines[i].split()[:3]] for i in (2, 3, 4)]
    sym = lines[5].split()
    cnt = [int(x) for x in lines[6].split()]
    if sym != ["Pt"] or len(cnt) != 1:
        raise ValueError("not a single-element Pt structure: %s %s %s" % (path, sym, cnt))
    n = cnt[0]
    i = 7
    if lines[i].strip().lower().startswith("s"):
        i += 1
    if not lines[i].strip().lower().startswith("d"):
        raise ValueError("only Direct is supported: " + path)
    i += 1
    frac = [[float(x) for x in lines[i + k].split()[:3]] for k in range(n)]
    return lat, frac, n


def disp_frac(la, fa, fb):
    """Maximum over atoms of the per-atom displacement (minimum image, 27-neighbor search) (Å). The lattice is la."""
    best = 0.0
    shifts = [(a, b, cc) for a in (-1, 0, 1) for b in (-1, 0, 1) for cc in (-1, 0, 1)]
    for p, q in zip(fa, fb):
        df = [q[t] - p[t] for t in range(3)]
        df = [x - round(x) for x in df]            # first approximation of the minimum image
        m = 1e9
        for s in shifts:                           # search 27 neighbors so that the minimum image is obtained even for a non-orthogonal lattice
            v = [df[t] + s[t] for t in range(3)]
            cart = [sum(v[t] * la[t][u] for t in range(3)) for u in range(3)]
            r = math.sqrt(sum(x * x for x in cart))
            if r < m:
                m = r
        best = max(best, m)
    return best


def max_disp(sid):
    d = "%s/calc/%s" % (DFT, sid)
    la, fa, na = read_vasp(d + "/POSCAR")
    lb, fb, nb = read_vasp(d + "/CONTCAR")
    if na != nb:
        raise ValueError("number of atoms differs: %s POSCAR %d CONTCAR %d" % (sid, na, nb))
    for i in range(3):
        for j in range(3):
            if abs(la[i][j] - lb[i][j]) > 1e-6:
                raise ValueError("lattice differs between POSCAR and CONTCAR: " + sid)
    return disp_frac(la, fa, fb)


def main():
    t = c.TARGETS
    rows = list(csv.DictReader(open(DFT + "/results/dft_table.csv")))
    samp = [r for r in rows if r["role"] == "sample"]
    if len(samp) != 50:
        raise ValueError("role=sample is not 50 rows: %d" % len(samp))
    out = []
    summ = {}
    for r in samp:
        arm = r["arm"]
        ks = [3, 4] if arm == "U" else [int(r["k"])]
        if arm != "U" and int(r["k"]) != int(arm[1]):
            raise ValueError("arm and k do not match: " + r["struct_id"])
        conv = r["converged"] == "True"
        if r["converged"] not in ("True", "False"):
            raise ValueError("converged is neither True nor False: " + r["struct_id"])
        gm = float(r["gamma_mace_post"])
        ddft = float(r["delta_gamma_dft"]) if r["delta_gamma_dft"] != "" else None
        md = max_disp(r["struct_id"])
        for k in ks:
            delta_k = t[k] - GAMMA_OFFSET
            hit_m = abs(gm - t[k]) <= HIT_A
            hit_d = (abs(ddft - delta_k) <= HIT_A) if ddft is not None else None
            out.append([r["struct_id"], arm, k, r["i"], r["N"], r["converged"], "%.6f" % gm, "%.6f" % (gm - GAMMA_OFFSET),
                        "%.6f" % ddft if ddft is not None else "", "%.6f" % delta_k, hit_m, hit_d, "%.4f" % md])
            key = (arm, k)
            s = summ.setdefault(key, dict(n=0, n_conv=0, n_unconv=0, hit_mlip=0, hit_dft=0))
            s["n"] += 1
            if conv:
                s["n_conv"] += 1
                s["hit_mlip"] += int(hit_m)
                s["hit_dft"] += int(bool(hit_d))
            else:
                s["n_unconv"] += 1
    c.write_csv(c.RES + "/r4_dft50_si_table.csv",
                ["struct_id", "arm", "k", "i", "N", "converged", "gamma_mace_post", "dgamma_mlip", "delta_gamma_dft", "delta_k",
                 "hit_mlip", "hit_dft_aligned", "max_disp_dft_A"], out)
    L = ["# R4 supplementary table of the 50 DFT structures", "",
         "- Input: `%s/results/dft_table.csv` (50 rows with role=sample), POSCAR and CONTCAR in the calculation directory `%s/calc/<struct_id>/`" % (DFT, DFT),
         "- dgamma_mlip = gamma_mace_post − %.4f, δ_k = t_k − %.4f (t_k: %s. t_3=%.6f, t_4=%.6f)" % (GAMMA_OFFSET, GAMMA_OFFSET, c.TARGETS_JSON, t[3], t[4]),
         "- hit_mlip = |gamma_mace_post − t_k| ≤ 0.10, hit_dft_aligned = |delta_gamma_dft − δ_k| ≤ 0.10. The 10 U structures are expanded into 2 rows, k=3 and k=4 (the CSV has 60 rows)",
         "- max_disp_dft_A = maximum over atoms of the displacement between POSCAR and CONTCAR (minimum image, 27-neighbor search) (Å)",
         "- Selection rule (summary of d_select.py:5-6,63-68): from the post-relaxation eval_samples.csv of gen_s43, the first 10 common i in ascending order for which broken_post is false in all four arms L1-L4; for U, the first 10 i in ascending order with i<64 and broken_post false (50 in total; the gamma and hit columns are not read)",
         "- Implementation note: poscar_io.py imports numpy and so cannot be imported from /usr/bin/python3; the same reading was reimplemented with the standard library (top of r4_dft50_si_table.py)", "",
         "## Summary per arm (unconverged ones are not counted as out of window but in a separate column; x is the count among the converged ones, n_conv is the number of converged ones)", "",
         "| arm | k | rows | converged n_conv | unconverged | hit_mlip x/n_conv | hit_dft_aligned x/n_conv |", "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for k in ([3, 4] if arm == "U" else [int(arm[1])]):
            s = summ[(arm, k)]
            L.append("| %s | %d | %d | %d | %d | %d/%d | %d/%d |" % (arm, k, s["n"], s["n_conv"], s["n_unconv"], s["hit_mlip"], s["n_conv"], s["hit_dft"], s["n_conv"]))
    mx = [float(r[-1]) for r in out]
    L += ["", "- max_disp_dft_A: min %.4f, max %.4f (%d rows)" % (min(mx), max(mx), len(mx))]
    L += ["", "## 50 structures (U expanded into 2 rows)", "",
          "| struct_id | arm | k | i | N | converged | gamma_mace_post | dgamma_mlip | delta_gamma_dft | δ_k | hit_mlip | hit_dft_aligned | max_disp_dft_A |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        L.append("| " + " | ".join(str(x) for x in r) + " |")
    open(c.RES + "/r4_dft50_si_table.md", "w").write("\n".join(L) + "\n")
    print("r4 done: rows=%d" % len(out))


if __name__ == "__main__":
    main()
