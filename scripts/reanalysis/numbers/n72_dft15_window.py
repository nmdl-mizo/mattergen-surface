"""N72-N76: window-retention summary of the 15 DFT structures.
Input: dft_table.csv. The source of t_3 and t_4 is runs/20261031_v3-nontrain-confirm/dft/dft_summary.md:3-4.
In window = converged and |gamma_dft_abs - t_k| <= 0.10. The denominator is the number of selected structures (including unconverged ones).
"""
import csv
import json

CSV = "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm/dft/results/dft_table.csv"
OUT = "${PROJECT_ROOT}/fcc-surface/paper/jjap-pt-surface/scratch/n72_dft15_window.json"
T = {3: 2.5516762083896127, 4: 2.798655087213802}  # dft_summary.md:3
TOL = 0.10


def tobool(s):
    if s == "True":
        return True
    if s == "False":
        return False
    raise ValueError("unknown bool: %r" % s)


rows = [r for r in csv.DictReader(open(CSV)) if r["role"] != "clean"]
per_arm = {"L3": {"n": 0, "in": 0}, "L4": {"n": 0, "in": 0}, "U": {"n": 0, "in": 0}}
n_in = 0
n_unconv = 0
out_ids, out_res, in_abs = [], [], []
for r in rows:
    arm = r["arm"]
    if arm not in per_arm:
        raise ValueError("unexpected arm: %r" % arm)
    k = int(r["k_hit"])
    conv = tobool(r["converged"])
    inw = conv and abs(float(r["gamma_dft_abs"]) - T[k]) <= TOL
    per_arm[arm]["n"] += 1
    if not conv:
        n_unconv += 1
    if inw:
        per_arm[arm]["in"] += 1
        n_in += 1
        in_abs.append(abs(float(r["residual"])))
    else:
        out_ids.append(r["struct_id"])
        out_res.append(float(r["residual"]))

res = {
    "n_total": len(rows),
    "n_in_window": n_in,
    "per_arm": per_arm,
    "n_unconverged": n_unconv,
    "out_ids": out_ids,
    "out_residual_min": min(out_res),
    "out_residual_max": max(out_res),
    "out_all_negative": all(x < 0 for x in out_res),
    "in_abs_residual_max": max(in_abs),
}
assert res["n_total"] == 15
assert res["n_in_window"] == 9
assert per_arm == {"L3": {"n": 5, "in": 4}, "L4": {"n": 5, "in": 2}, "U": {"n": 5, "in": 3}}
assert res["n_unconverged"] == 1
assert res["out_all_negative"] is True
assert round(res["out_residual_min"], 2) == -0.74 and round(res["out_residual_max"], 2) == -0.38
assert round(res["in_abs_residual_max"], 2) == 0.14
json.dump(res, open(OUT, "w"), indent=2)
print("ASSERTS PASSED"); print(json.dumps(res, indent=2))
