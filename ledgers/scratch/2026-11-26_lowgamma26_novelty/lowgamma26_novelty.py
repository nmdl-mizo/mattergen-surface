#!/usr/bin/python3
"""Novelty summary, on (110), of the 26 conditionally generated structures with Δγ_MLIP < -δ (only cross-checks existing CSVs; MLIP and StructureMatcher are not called)"""
import csv, json, collections, sys
P = "${PROJECT_ROOT}/pt-surface-model-for-paper"
G = "gen-epasurf-s42-20260808"
DG = f"{P}/10_evaluate/output/{G}/delta_gamma"
OUT = "${PROJECT_ROOT}/fcc-surface/paper/jjap-pt-surface/scratch/2026-11-26_lowgamma26_novelty"
rd = lambda p: list(csv.DictReader(open(p, newline="", encoding="utf-8")))
dg = rd(f"{DG}/delta_gamma_mace.csv")
nov = rd(f"{P}/10_evaluate/stats/novelty_unique_postrelax_{G}.csv")
ds = rd(f"{P}/04_dataset/output/dataset.csv")
tr = rd(f"{DG}/delta_gamma_train.csv")
thr = json.load(open(f"{DG}/delta_gamma_thresholds.json"))
ref = json.load(open(f"{P}/12_paper/output/delta_gamma_mace_{G}.json"))
delta110 = thr["facets"]["110"]["delta"]
nk = {(r["cond"], r["id"]): r for r in nov}
assert len(nk) == len(nov)
split = {r["material_id"]: r["split"] for r in ds}
chk = {"n_dataset": len(ds), "split_counts": dict(collections.Counter(r["split"] for r in ds)),
       "n_novelty_rows": len(nov), "n_delta_rows": len(dg), "delta110": delta110}
# Consistency: Do novel/matched in the delta csv agree in all rows with those derived from the novelty csv?
mism = [r["id"] for r in dg if (nk[(r["cond"], r["id"])]["novel"], nk[(r["cond"], r["id"])]["matched_ref_material_id"]) != (r["novel"], r["matched_ref_material_id"])]
chk["delta_vs_novelty_mismatch_rows"] = len(mism)
# Are unique/matched_dup_id empty in the novel=False rows? (the reason why following dup is not needed)
nf = [r for r in nov if r["novel"] == "False"]
chk["novel_false_rows"] = len(nf)
chk["novel_false_with_dup_id"] = sum(1 for r in nf if r["matched_dup_id"])
chk["novel_false_without_ref"] = sum(1 for r in nf if not r["matched_ref_material_id"])
chk["novel_true_with_ref"] = sum(1 for r in nov if r["novel"] == "True" and r["matched_ref_material_id"])
chk["novel_true_rows"] = sum(1 for r in nov if r["novel"] == "True")
chk["novel_true_dup_rows(unique=False)"] = sum(1 for r in nov if r["novel"] == "True" and r["unique"] == "False")
sel = [r for r in dg if r["cond"] != "uncond" and r["facet"] == "110" and r["sub_pristine"] == "True"]
chk["n_selected"] = len(sel)
bt = collections.Counter(r["cond"] for r in sel)
chk["by_cond"] = dict(sorted(bt.items()))
chk["by_target_breakdown_json"] = {k: v["k_sub_pristine"] for k, v in ref["by_target_breakdown"]["110"].items() if k != "uncond" and v["k_sub_pristine"]}
chk["by_cond_matches_json"] = chk["by_cond"] == chk["by_target_breakdown_json"]
chk["max_dgamma_in_sel"] = max(float(r["dgamma_Jm2"]) for r in sel)
chk["all_below_-delta"] = all(float(r["dgamma_Jm2"]) < -delta110 for r in sel)
chk["ids_unique_within_26(cond,id)"] = len({(r["cond"], r["id"]) for r in sel}) == 26
chk["id_collisions_across_cond_in_26"] = len(sel) - len({r["id"] for r in sel})
rows = []
for r in sorted(sel, key=lambda r: float(r["dgamma_Jm2"])):
    n = nk[(r["cond"], r["id"])]
    m = n["matched_ref_material_id"]
    rows.append({"id": r["id"], "cond": r["cond"], "target_EPA_eV": r["cond"].replace("epa_", ""),
                 "dgamma_mlip_Jm2": float(r["dgamma_Jm2"]), "novel": n["novel"] == "True",
                 "unique": n["unique"] == "True", "matched_dup_id": n["matched_dup_id"],
                 "matched_ref_material_id": m, "matched_ref_split": split.get(m, "") if m else "",
                 "topo_label": r["topo_label"]})
nn = sum(r["novel"] for r in rows)
mc = collections.Counter(r["matched_ref_material_id"] for r in rows if not r["novel"])
trs = {r["material_id"]: r for r in tr}
low_tr = [r["material_id"] for r in tr if r["sub_pristine"] == "True"]
lowhit = {k: mc.get(k, 0) for k in low_tr}
lowinfo = {k: {"split": trs[k]["split"], "dgamma_train_Jm2": float(trs[k]["dgamma_train_Jm2"])} for k in low_tr}
# 4 candidates
dft = [("gen_23", "epa_-4.8"), ("gen_106", "epa_-4.3"), ("gen_115", "epa_-4.9"), ("gen_42", "epa_-4.6")]
byk = {(r["cond"], r["id"]): r for r in rows}
dres = []
for i, c in dft:
    r = byk.get((c, i))
    dres.append({"id": i, "cond": c, "in_26": r is not None, "row": r})
res = {"checks": chk, "n_selected": len(rows), "n_novel_true": nn, "n_matched": len(rows) - nn,
       "matched_by_ref": dict(mc.most_common()), "matched_split_counts": dict(collections.Counter(r["matched_ref_split"] for r in rows if not r["novel"])),
       "train_low_gamma_structs": lowinfo, "hits_on_low_gamma_train": lowhit, "hits_on_low_gamma_train_total": sum(lowhit.values()),
       "dft_candidates": dres, "rows": rows}
json.dump(res, open(f"{OUT}/lowgamma26_novelty.json", "w", ensure_ascii=False and None or None, ) if False else open(f"{OUT}/lowgamma26_novelty.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with open(f"{OUT}/lowgamma26_novelty.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False, indent=1))
for r in rows: print(r)
