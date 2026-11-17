"""N53-N56: facet counts at 15 target EPA values (3x3 EPA-conditioned model, 128 requests each).
Run: ulimit -v 4000000; timeout 200 /usr/bin/python3 -I n54_facet_15targets.py
"""
import csv, json, os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
PM = "${PROJECT_ROOT}/pt-surface-model-for-paper"
RECON = f"{PM}/09_reconstruct/output/gen-epasurf-s42-20260808/recon_summary.csv"
POST = f"{PM}/10_evaluate/output/gen-epasurf-s42-20260808/post_relax_epa.csv"
F1B = "${PROJECT_ROOT}/fcc-surface/docs/conference/acsin16/figs_v3/numbers/F1B.json"  # counts_by_target :5-126
OUT = os.path.join(HERE, "n54_facet_15targets.json")
FACETS = ["111", "100", "110"]
N_EXISTING = {"-5.2": ("111", 111), "-5.0": ("100", 121), "-4.9": ("110", 112)}  # numbers.yaml N2/N3/N4
THRESH = 123  # majority < 123 of 128 => switch target


def read(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


recon, post = read(RECON), read(POST)
f1b = json.load(open(F1B))["F1B"]["counts_by_target"]
conds = sorted({r["cond"] for r in recon if r["cond"].startswith("epa_")}, key=lambda c: float(c.split("_")[1]))
assert len(conds) == 15, conds
targets = [c.split("_")[1] for c in conds]
res = {}
for c, t in zip(conds, targets):
    req = sum(1 for r in recon if r["cond"] == c)
    rows = [r for r in post if r["cond"] == c]
    cnt = Counter(r["facet"].strip() for r in rows)
    assert set(cnt) <= set(FACETS), (c, set(cnt))
    d = {f: cnt.get(f, 0) for f in FACETS}
    d["requested"] = req
    d["lost"] = req - len(rows)
    assert req == 128, (c, req)
    ref = f1b[t]
    refd = {"111": ref["111"], "100": ref["100"], "110": ref["110"], "requested": ref["requested"], "lost": ref["excluded"]}
    assert d == refd, f"MISMATCH {t}: csv={d} F1B={refd}"
    res[t] = d
for t, (f, n) in N_EXISTING.items():
    assert res[t][f] == n, (t, res[t])

majority = {t: {"facet": max(FACETS, key=lambda f: d[f]), "count": max(d[f] for f in FACETS)} for t, d in res.items()}
switch_targets = [t for t in targets if majority[t]["count"] < THRESH]
outside = [t for t in targets if t not in switch_targets]
min_out = min(majority[t]["count"] for t in outside)
lost_total = sum(d["lost"] for d in res.values())
seq = [majority[t]["facet"] for t in targets]  # ascending target EPA
order = {"111": 0, "100": 1, "110": 2}
monotone = all(order[a] <= order[b] for a, b in zip(seq, seq[1:]))
out = dict(
    targets=targets, counts_by_target=res, majority=majority,
    target_min=targets[0], target_max=targets[-1], n_targets=len(targets),
    threshold_majority_lt=THRESH,
    switch_targets=switch_targets, switch_min=switch_targets[0], switch_max=switch_targets[-1],
    min_majority_outside=min_out, lost_total=lost_total, requested_total=sum(d["requested"] for d in res.values()),
    majority_sequence=seq, monotone=monotone,
    expected_switch_targets=["-5.2", "-5.0", "-4.9"], switch_as_expected=(switch_targets == ["-5.2", "-5.0", "-4.9"]),
)
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print("switch", switch_targets, "min_out", min_out, "lost", lost_total, "monotone", monotone)
print(" ".join(f"{t}:{majority[t]['facet']}/{majority[t]['count']}" for t in targets))
