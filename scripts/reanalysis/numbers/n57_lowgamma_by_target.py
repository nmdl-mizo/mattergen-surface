"""N61: low-gamma (110) structures (k_sub_pristine) by target EPA, and how many came from targets
outside the (110) training EPA range.
Run: ulimit -v 4000000; timeout 200 /usr/bin/python3 -I n57_lowgamma_by_target.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = "${PROJECT_ROOT}/pt-surface-model-for-paper/12_paper/output/delta_gamma_mace_gen-epasurf-s42-20260808.json"
OUT = os.path.join(HERE, "n57_lowgamma_by_target.json")
# (110) training EPA maximum: numbers.yaml N45 population ("max -4.599780"; dataset.csv facet=110)
TRAIN_110_EPA_MAX = -4.599780

d = json.load(open(SRC))
bt = d["by_target_breakdown"]["110"]  # by_target_breakdown.110 (:236-273 in SRC)
cond_keys = [k for k in bt if k.startswith("epa_")]
k_by_target = {k.split("_")[1]: bt[k]["k_sub_pristine"] for k in cond_keys}
n_gen_by_target = {k.split("_")[1]: bt[k]["n_generated"] for k in cond_keys}
k_total = sum(k_by_target.values())
n_requested = d["G38-3"]["110"]["arms"]["cond"]["n_requested"]
assert k_total == 26, k_total
assert n_requested == 1920, n_requested  # (110) test arm: requested = 15 targets x 128

outside = sorted((t for t in k_by_target if float(t) > TRAIN_110_EPA_MAX), key=float)
k_outside = sum(k_by_target[t] for t in outside)
out = dict(
    source=SRC, train_110_epa_max=TRAIN_110_EPA_MAX,
    k_by_target=k_by_target, n_generated_in_110_by_target=n_gen_by_target,
    k_total=k_total, n_requested_cond=n_requested,
    outside_targets=outside, k_outside=k_outside,
    expected_k_outside=12, k_outside_as_expected=(k_outside == 12),
)
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print("outside", outside, "k_outside", k_outside, "k_total", k_total, "requested", n_requested)
