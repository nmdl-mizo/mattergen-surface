"""r3_epa_vs_dgamma.py -- R3: Spearman correlation between the fragment EPA and the MLIP slab Δγ.
Run: ulimit -v 4000000; timeout 600 /usr/bin/python3 r3_epa_vs_dgamma.py
Output: results/r3_epa_vs_dgamma.csv, .md

Join key: the plan says "inner join on id", but the id of the two CSVs is not unique (1,013 distinct ids for 2,916 rows; the same id is used under several conds).
  The number of distinct (id, cond) is 2,916 on both sides, so the join key is (id, cond) (implementer's choice; stated in the md).
"""
import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

PM = "${PROJECT_ROOT}/pt-surface-model-for-paper"
GEN = PM + "/10_evaluate/output/gen-epasurf-s42-20260808"
F_EPA = GEN + "/post_relax_epa.csv"
F_DG = GEN + "/delta_gamma/delta_gamma_mace.csv"
F_TRAIN_DG = GEN + "/delta_gamma/delta_gamma_train.csv"
F_DATASET = PM + "/04_dataset/output/dataset.csv"
B = 2000


def avg_ranks(v):
    n = len(v)
    order = sorted(range(n), key=v.__getitem__)
    r = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and v[order[j + 1]] == v[order[i]]:
            j += 1
        a = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            r[order[t]] = a
        i = j + 1
    return r


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sab = saa = sbb = 0.0
    for x, y in zip(a, b):
        sab += (x - ma) * (y - mb)
        saa += (x - ma) ** 2
        sbb += (y - mb) ** 2
    if saa == 0 or sbb == 0:
        return None
    return sab / (saa * sbb) ** 0.5


def spearman(x, y):
    return pearson(avg_ranks(x), avg_ranks(y))


def boot_ci(x, y, rng, B=B):
    n = len(x)
    vals = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        r = spearman([x[i] for i in idx], [y[i] for i in idx])
        if r is not None:
            vals.append(r)
    vals.sort()
    return c.quantile(vals, 0.025), c.quantile(vals, 0.975), len(vals)


def table(rows, label, ntop_key, out, notes):
    """rows: dict(facet, ntop, x(EPA), y(dgamma)). Per stratum, rho and a bootstrap interval (random.Random(BOOT_SEED), re-created for each stratum)."""
    def add(stratum, sub):
        n = len(sub)
        if n < 10:
            out.append([label, stratum, n, "", "", "", "rho not computed because n<10"])
            return
        x = [r["x"] for r in sub]
        y = [r["y"] for r in sub]
        rho = spearman(x, y)
        lo, hi, nb = boot_ci(x, y, random.Random(c.BOOT_SEED))
        out.append([label, stratum, n, "%.6f" % rho, "%.6f" % lo, "%.6f" % hi, "bootstrap B=%d valid %d" % (B, nb)])
        return rho

    add("all_facets", rows)
    facets = sorted({r["facet"] for r in rows})
    rhos, ns = {}, {}
    for f in facets:
        sub = [r for r in rows if r["facet"] == f]
        rhos[f] = add("facet=%s" % f, sub)
        ns[f] = len(sub)
    nts = sorted({r["ntop"] for r in rows if r["facet"] == "110"})
    for nt in nts:
        add("facet=110_Ntop=%s" % nt, [r for r in rows if r["facet"] == "110" and r["ntop"] == nt])
    # n-weighted mean of the per-facet rho stratified by facet (bootstrap resamples within each facet)
    use = [f for f in facets if rhos[f] is not None]
    wavg = sum(ns[f] * rhos[f] for f in use) / sum(ns[f] for f in use)
    rng = random.Random(c.BOOT_SEED)
    vals = []
    groups = {f: ([r["x"] for r in rows if r["facet"] == f], [r["y"] for r in rows if r["facet"] == f]) for f in use}
    for _ in range(B):
        acc = 0.0
        w = 0
        ok = True
        for f in use:
            x, y = groups[f]
            n = len(x)
            idx = [rng.randrange(n) for _ in range(n)]
            r = spearman([x[i] for i in idx], [y[i] for i in idx])
            if r is None:
                ok = False
                break
            acc += n * r
            w += n
        if ok:
            vals.append(acc / w)
    vals.sort()
    out.append([label, "facet_weighted_mean(n-weighted)", sum(ns[f] for f in use), "%.6f" % wavg,
                "%.6f" % c.quantile(vals, 0.025), "%.6f" % c.quantile(vals, 0.975), "bootstrap B=%d valid %d (resampled within facet)" % (B, len(vals))])
    if nts and any(nt not in ("16", "17", "18", "19", "20") for nt in nts):
        notes.append("%s: N_top of (110) has values other than 16-20: %s" % (label, nts))


def main():
    notes = []
    out = []
    # ---- 1. join of gen
    epa = list(csv.DictReader(open(F_EPA)))
    dg = list(csv.DictReader(open(F_DG)))
    ke = {(r["id"], r["cond"]): r for r in epa}
    kd = {(r["id"], r["cond"]): r for r in dg}
    if len(ke) != len(epa) or len(kd) != len(dg):
        raise ValueError("(id, cond) is not unique")
    only_epa = sorted(set(ke) - set(kd))
    only_dg = sorted(set(kd) - set(ke))
    joined = sorted(set(ke) & set(kd))
    ntop_mismatch = 0
    rows_j = []
    n_excl = 0
    n_dg_empty_nonexcl = 0
    excl_counts = {}
    for k in joined:
        e, d = ke[k], kd[k]
        if e["facet"] != d["facet"]:
            raise ValueError("facet differs between the two: %s %s vs %s" % (k, e["facet"], d["facet"]))
        if e["N_top"] != d["N_top"]:
            ntop_mismatch += 1
        if d["excluded"] != "":
            n_excl += 1
            excl_counts[d["excluded"]] = excl_counts.get(d["excluded"], 0) + 1
            continue
        if d["dgamma_Jm2"] == "" or e["EPA_post"] == "":
            n_dg_empty_nonexcl += 1
            continue
        rows_j.append(dict(facet=d["facet"], ntop=d["N_top"], x=float(e["EPA_post"]), y=float(d["dgamma_Jm2"])))
    n_gen = len(rows_j)
    table(rows_j, "gen", "N_top", out, notes)

    # ---- 3. 349 training structures (epa_eV of dataset.csv = SP-EPA label of the cut-out unit)
    tr_status = ""
    out_train = []
    ds = list(csv.DictReader(open(F_DATASET)))
    td = list(csv.DictReader(open(F_TRAIN_DG)))
    kds = {r["material_id"]: r for r in ds}
    ktd = {r["material_id"]: r for r in td}
    if len(kds) != len(ds) or len(ktd) != len(td):
        raise ValueError("material_id is not unique")
    tj = sorted(set(kds) & set(ktd))
    rows_t = []
    split_mis = 0
    for m in tj:
        a, b = kds[m], ktd[m]
        if a["facet"] != b["facet"]:
            raise ValueError("train: facet differs between the two: " + m)
        if a["split"] != b["split"]:
            split_mis += 1
        if b["dgamma_train_Jm2"] == "" or a["epa_eV"] == "":
            continue
        rows_t.append(dict(facet=a["facet"], ntop=a["n_atoms"], x=float(a["epa_eV"]), y=float(b["dgamma_train_Jm2"])))
    table(rows_t, "train", "n_atoms", out_train, notes)
    out += out_train

    c.write_csv(c.RES + "/r3_epa_vs_dgamma.csv", ["sample_set", "stratum", "n", "spearman_rho", "boot_lo", "boot_hi", "note"], out)

    L = ["# R3 Spearman correlation between the fragment EPA and the MLIP slab Δγ", "",
         "## Inputs and join",
         "- Generated structures: fragment EPA = `%s` (column EPA_post), MLIP slab Δγ = `%s` (column dgamma_Jm2)" % (F_EPA, F_DG),
         "- **The join key is (id, cond)** (the id alone is not unique: post_relax_epa.csv has %d rows but %d distinct id and %d distinct (id, cond). The same holds for delta_gamma_mace.csv)" % (
             len(epa), len({r["id"] for r in epa}), len(ke)),
         "- post_relax_epa.csv: %d rows / delta_gamma_mace.csv: %d rows" % (len(epa), len(dg)),
         "- Joined: %d. **Unjoined on the post_relax_epa.csv side: %d**, unjoined on the delta_gamma_mace.csv side: %d" % (len(joined), len(only_epa), len(only_dg)),
         "- Rows whose facet column differs between the two: 0 (the implementation stops with ValueError if any; it ran to completion)",
         "- Rows whose N_top column differs between the two: %d" % ntop_mismatch,
         "- Rows excluded because the excluded column of delta_gamma_mace.csv is not empty: %d (%s)" % (n_excl, ", ".join("%s: %d" % kv for kv in sorted(excl_counts.items()))),
         "- Rows with an empty excluded column but a missing dgamma/EPA: %d" % n_dg_empty_nonexcl,
         "- **Number of rows used for ρ (all facets) n = %d** (≤ 2,916)" % n_gen,
         "- Breakdown by facet (after exclusion): " + ", ".join("%s: %d" % (f, sum(1 for r in rows_j if r["facet"] == f)) for f in sorted({r['facet'] for r in rows_j})),
         "- Spearman ρ is the Pearson correlation with ties handled by average ranks. The interval is a bootstrap resampling the joined rows with replacement (random.Random(%d), B=%d, re-created for each stratum, 2.5/97.5 percentiles). Strata with n<10 report n only" % (c.BOOT_SEED, B),
         "- Facet-weighted mean: the n-weighted mean of the per-facet ρ. The interval resamples within each facet with replacement and takes the same weighted mean B times", "",
         "## Generated structures (gen)", "",
         "| stratum | n | ρ | 95% bootstrap interval |", "|---|---|---|---|"]
    for r in out:
        if r[0] == "gen":
            L.append("| %s | %s | %s | %s |" % (r[1], r[2], r[3] if r[3] else "-(%s)" % r[6], "[%s, %s]" % (r[4], r[5]) if r[4] else "-"))
    L += ["", "## 349 training structures (added; implementer's choice)", "",
          "- Fragment EPA label of the training side: `%s` (column epa_eV. build_dataset.py:352-362 \"MACE single point of the cut-out unit → EPA = E_SP / N\", N∈[16,20]). MLIP slab Δγ: `%s` (column dgamma_train_Jm2)" % (F_DATASET, F_TRAIN_DG),
          "- Join key: material_id. dataset.csv %d rows, delta_gamma_train.csv %d rows, joined %d, used %d. Mismatches in the split column: %d. Facet mismatches: 0 (ValueError if any)" % (len(ds), len(td), len(tj), len(rows_t), split_mis),
          "- Note: the EPA of the training side is a single-point label of the cut-out unit (before relaxation), whereas the generated side uses the post-relaxation EPA_post, so the definitions are not identical",
          "- N_top of the strata uses n_atoms of dataset.csv", "",
          "| stratum | n | ρ | 95% bootstrap interval |", "|---|---|---|---|"]
    for r in out:
        if r[0] == "train":
            L.append("| %s | %s | %s | %s |" % (r[1], r[2], r[3] if r[3] else "-(%s)" % r[6], "[%s, %s]" % (r[4], r[5]) if r[4] else "-"))
    for n_ in notes:
        L.append("")
        L.append("- Note: " + n_)
    open(c.RES + "/r3_epa_vs_dgamma.md", "w").write("\n".join(L) + "\n")
    print("r3 done: joined=%d only_epa=%d only_dg=%d excluded=%d n_gen=%d n_train=%d" % (len(joined), len(only_epa), len(only_dg), n_excl, n_gen, len(rows_t)))


if __name__ == "__main__":
    main()
