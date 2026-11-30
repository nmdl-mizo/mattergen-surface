"""Aggregate Δγ_MLIP of the training data (dataset.csv, 349 structures) by facet x split (light processing; reads existing outputs only).
The formula, μ, clean-surface reference, area and N are the same as 10_evaluate/scripts/delta_gamma_mace.py::_train_baseline:
  Δγ = [E_slab - E_ref - (N - N_ref) mu] / A * 16.02176634   [J/m2]
  N = dataset.n_atoms + dataset.cut_remove_bottom(45), E_ref = relaxation energy of the Stage3 clean v0-01_a0-01,
  N_ref = 63, A = |a x b| (00_raw/output/pristine_<f>.cif), mu = 00_raw/output/bulk_epa.json epa_eV
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ase.io import read

R = Path("${PROJECT_ROOT}/pt-surface-model-for-paper")
OUT = Path("${PROJECT_ROOT}/fcc-surface/paper/jjap-pt-surface/scratch/2026-11-26_train_dgamma_by_facet")
CONV = 16.02176634
CUT = 45
NREF = 63
FACETS = ["111", "100", "110"]

mu = float(json.load(open(R / "00_raw/output/bulk_epa.json"))["epa_eV"])
s3 = pd.read_csv(R / "03_relax/output/relax_summary.csv", dtype=str)
s3["material_id"] = s3["src"].map(lambda p: Path(p).stem)
n_s3_all = len(s3)
s3c = s3[s3["converged"] == "True"]
n_s3_conv = len(s3c)
dup = int(s3c.duplicated(subset="material_id").sum())
s3c = s3c.drop_duplicates(subset="material_id")

eref, area, ref_src = {}, {}, {}
for f in FACETS:
    stem = f"Pt_{f}_3x3x1_v0-01_a0-01_Pt"
    hit = s3c[s3c["material_id"] == stem]
    assert len(hit) == 1, (f, len(hit))
    eref[f] = float(hit.iloc[0]["energy_eV"])
    ref_src[f] = hit.iloc[0]["src"]
    at = read(str(R / f"00_raw/output/pristine_{f}.cif"))
    assert len(at) == NREF
    area[f] = float(np.linalg.norm(np.cross(at.cell[0], at.cell[1])))

ds = pd.read_csv(R / "04_dataset/output/dataset.csv", dtype={"material_id": str, "facet": str, "split": str})
j = ds.merge(s3c[["material_id", "energy_eV"]], on="material_id", how="left", suffixes=("", "_s3"))
n_unjoined = int(j["energy_eV"].isna().sum())
excluded_ids = j.loc[j["energy_eV"].isna(), "material_id"].tolist()
j = j[j["energy_eV"].notna()].copy()
j["energy_eV"] = j["energy_eV"].astype(float)
j["N"] = j["n_atoms"].astype(int) + CUT
j["N_check_63_minus_vac_plus_ad"] = NREF - j["n_vac"].astype(int) + j["n_ad"].astype(int)
n_N_mismatch = int((j["N"] != j["N_check_63_minus_vac_plus_ad"]).sum())
j["E_ref"] = j["facet"].map(eref)
j["area_A2"] = j["facet"].map(area)
j["dgamma_Jm2"] = (j["energy_eV"] - j["E_ref"] - (j["N"] - NREF) * mu) / j["area_A2"] * CONV
j["is_clean_ref"] = j["material_id"].isin([f"Pt_{f}_3x3x1_v0-01_a0-01_Pt" for f in FACETS])

# Check against the existing pipeline output (does recomputing with the same formula agree?)
old = pd.read_csv(R / "10_evaluate/output/gen-epasurf-s42-20260808/delta_gamma/delta_gamma_train.csv", dtype={"material_id": str, "facet": str})
m = j.merge(old[["material_id", "dgamma_train_Jm2"]], on="material_id", how="outer", indicator=True)
cross = {"n_both": int((m["_merge"] == "both").sum()), "n_only_new": int((m["_merge"] == "left_only").sum()),
         "n_only_old": int((m["_merge"] == "right_only").sum()),
         "max_abs_diff_Jm2": float((m["dgamma_Jm2"] - m["dgamma_train_Jm2"]).abs().max())}

j.drop(columns=["surface", "cut_cif"]).to_csv(OUT / "train_dgamma_per_structure.csv", index=False, lineterminator="\n")

def agg(g):
    d = g["dgamma_Jm2"]
    i = d.idxmin()
    r = g.loc[i]
    return {"n": int(len(g)), "n_lt0": int((d < 0).sum()), "n_lt_m0.01": int((d < -0.01).sum()),
            "min_Jm2": float(d.min()), "min_id": r["material_id"], "min_n_vac": int(r["n_vac"]),
            "min_n_ad": int(r["n_ad"]), "min_source": r["source"], "min_split": r["split"],
            "n_clean_ref_in_group": int(g["is_clean_ref"].sum())}

summ = {}
for f in FACETS:
    summ[f] = {}
    gf = j[j["facet"] == f]
    for sp in ["train", "val", "test"]:
        summ[f][sp] = agg(gf[gf["split"] == sp])
    summ[f]["all"] = agg(gf)
neg = j[j["dgamma_Jm2"] < 0].sort_values(["facet", "dgamma_Jm2"])
neg_list = neg[["material_id", "facet", "split", "source", "n_vac", "n_ad", "N", "energy_eV", "dgamma_Jm2"]].to_dict("records")
neg.drop(columns=["surface", "cut_cif"]).to_csv(OUT / "train_dgamma_negative.csv", index=False, lineterminator="\n")

out = {
    "formula": "dgamma = [E_slab - E_ref - (N - N_ref)*mu]/A * 16.02176634 [J/m2]; N = n_atoms + cut_remove_bottom(45)",
    "mu_eV_per_atom": mu, "mu_src": str(R / "00_raw/output/bulk_epa.json") + " key=epa_eV",
    "E_ref_eV": eref, "E_ref_src": str(R / "03_relax/output/relax_summary.csv") + " (rows src stem Pt_<f>_3x3x1_v0-01_a0-01_Pt, converged=True, col energy_eV)",
    "N_ref": NREF, "area_A2": area, "area_src": str(R / "00_raw/output/pristine_<f>.cif") + " |a x b|",
    "cut_remove_bottom": CUT, "cut_src": str(R / "config/pipeline.yaml") + " dataset.cut_remove_bottom (line 117)",
    "dataset_csv": str(R / "04_dataset/output/dataset.csv"), "n_dataset": int(len(ds)),
    "relax_summary_rows": n_s3_all, "relax_summary_converged": n_s3_conv, "dup_converged_ids": dup,
    "n_unjoined": n_unjoined, "unjoined_ids": excluded_ids,
    "n_N_mismatch_vs_63_minus_vac_plus_ad": n_N_mismatch,
    "cross_check_vs_existing_delta_gamma_train_csv": cross,
    "by_facet_split": summ, "negative_structures": neg_list,
    "n_clean_ref_rows_included": int(j["is_clean_ref"].sum()),
    "note": "Whether the clean reference itself (Δγ=0) of dataset.csv is included is given by n_clean_ref_in_group",
}
json.dump(out, open(OUT / "summary.json", "w"), indent=2, ensure_ascii=False, default=str)
print(json.dumps({k: out[k] for k in ["mu_eV_per_atom","E_ref_eV","area_A2","n_dataset","relax_summary_rows","relax_summary_converged","n_unjoined","n_N_mismatch_vs_63_minus_vac_plus_ad","cross_check_vs_existing_delta_gamma_train_csv","n_clean_ref_rows_included"]}, indent=1, default=str))
for f in FACETS:
    for sp in ["train","val","test","all"]:
        print(f, sp, summ[f][sp])
print("NEG:")
for r in neg_list: print(r)
