"""Summarize the fragment EPA of the 349 training structures by facet, and give the fraction of the variance explained by the differences between facets (η²).
Input: scratch/2026-11-26_train_dgamma_by_facet/train_dgamma_per_structure.csv (epa_eV is a transcription of the values of dataset.csv).
Run: /usr/bin/python3 -I train_epa_by_facet.py (management node; only aggregates the csv)"""
import csv, json, statistics as st, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
src = HERE.parent / "2026-11-26_train_dgamma_by_facet" / "train_dgamma_per_structure.csv"
rows = list(csv.DictReader(open(src, encoding="utf8")))
assert len(rows) == 349, len(rows)
allv = [float(r["epa_eV"]) for r in rows]
m = st.mean(allv); sst = sum((v - m) ** 2 for v in allv); ssw = 0.0; fac = {}
for f in ["111", "100", "110"]:
    v = [float(r["epa_eV"]) for r in rows if r["facet"] == f]
    mf = st.mean(v); ssw += sum((a - mf) ** 2 for a in v)
    fac[f] = {"n": len(v), "min": min(v), "max": max(v), "mean": mf, "sd": st.stdev(v)}
out = {"source": str(src), "n": len(allv), "eta2_between_facets": 1 - ssw / sst, "facets": fac,
       "gap_mean_111_to_100": fac["100"]["mean"] - fac["111"]["mean"],
       "gap_mean_100_to_110": fac["110"]["mean"] - fac["100"]["mean"]}
json.dump(out, open(HERE / "summary.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(out, indent=2))
