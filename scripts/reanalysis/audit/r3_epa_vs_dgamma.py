"""r3_epa_vs_dgamma.py — 設計図129 §3 A-3（R3: fragment EPA と MLIP スラブ Δγ の Spearman）。
実行: ulimit -v 4000000; timeout 600 /usr/bin/python3 r3_epa_vs_dgamma.py
出力: results/r3_epa_vs_dgamma.csv, .md

結合キー: 設計図は「id で内部結合」とするが、両 CSV の id は一意でない（2,916 行に対し distinct id 1,013。複数の cond で同じ id を使う）。
  distinct (id, cond) は両側とも 2,916 なので、結合キーは (id, cond) とした（実装者判断・md に明記）。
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
    """rows: dict(facet, ntop, x(EPA), y(dgamma))。層ごとに ρ と bootstrap 区間（random.Random(BOOT_SEED)、層ごとに作り直し）。"""
    def add(stratum, sub):
        n = len(sub)
        if n < 10:
            out.append([label, stratum, n, "", "", "", "n<10 のため ρ を出さない"])
            return
        x = [r["x"] for r in sub]
        y = [r["y"] for r in sub]
        rho = spearman(x, y)
        lo, hi, nb = boot_ci(x, y, random.Random(c.BOOT_SEED))
        out.append([label, stratum, n, "%.6f" % rho, "%.6f" % lo, "%.6f" % hi, "bootstrap B=%d 有効 %d" % (B, nb)])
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
    # facet で層別した ρ の n 加重平均（bootstrap は facet 内で復元抽出）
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
    out.append([label, "facet_weighted_mean(n加重)", sum(ns[f] for f in use), "%.6f" % wavg,
                "%.6f" % c.quantile(vals, 0.025), "%.6f" % c.quantile(vals, 0.975), "bootstrap B=%d 有効 %d（facet 内で復元抽出）" % (B, len(vals))])
    if nts and any(nt not in ("16", "17", "18", "19", "20") for nt in nts):
        notes.append("%s: (110) の N_top に 16-20 以外の値あり: %s" % (label, nts))


def main():
    notes = []
    out = []
    # ---- 1. gen の結合
    epa = list(csv.DictReader(open(F_EPA)))
    dg = list(csv.DictReader(open(F_DG)))
    ke = {(r["id"], r["cond"]): r for r in epa}
    kd = {(r["id"], r["cond"]): r for r in dg}
    if len(ke) != len(epa) or len(kd) != len(dg):
        raise ValueError("(id, cond) が一意でない")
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
            raise ValueError("facet が両者で違う: %s %s vs %s" % (k, e["facet"], d["facet"]))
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

    # ---- 3. 学習 349 件（dataset.csv の epa_eV = 切り出し単位の SP-EPA ラベル）
    tr_status = ""
    out_train = []
    ds = list(csv.DictReader(open(F_DATASET)))
    td = list(csv.DictReader(open(F_TRAIN_DG)))
    kds = {r["material_id"]: r for r in ds}
    ktd = {r["material_id"]: r for r in td}
    if len(kds) != len(ds) or len(ktd) != len(td):
        raise ValueError("material_id が一意でない")
    tj = sorted(set(kds) & set(ktd))
    rows_t = []
    split_mis = 0
    for m in tj:
        a, b = kds[m], ktd[m]
        if a["facet"] != b["facet"]:
            raise ValueError("train: facet が両者で違う: " + m)
        if a["split"] != b["split"]:
            split_mis += 1
        if b["dgamma_train_Jm2"] == "" or a["epa_eV"] == "":
            continue
        rows_t.append(dict(facet=a["facet"], ntop=a["n_atoms"], x=float(a["epa_eV"]), y=float(b["dgamma_train_Jm2"])))
    table(rows_t, "train", "n_atoms", out_train, notes)
    out += out_train

    c.write_csv(c.RES + "/r3_epa_vs_dgamma.csv", ["sample_set", "stratum", "n", "spearman_rho", "boot_lo", "boot_hi", "note"], out)

    L = ["# R3 fragment EPA と MLIP スラブ Δγ の Spearman 相関（設計図129 A-3）", "",
         "## 入力と結合",
         "- 生成物: fragment EPA = `%s`（列 EPA_post）、MLIP スラブ Δγ = `%s`（列 dgamma_Jm2）" % (F_EPA, F_DG),
         "- **結合キーは (id, cond)**（設計図は id と書くが、id は一意でない: post_relax_epa.csv は %d 行に対し distinct id %d、distinct (id, cond) %d。delta_gamma_mace.csv も同じ）" % (
             len(epa), len({r["id"] for r in epa}), len(ke)),
         "- post_relax_epa.csv: %d 行 / delta_gamma_mace.csv: %d 行" % (len(epa), len(dg)),
         "- 結合できた件数: %d。**post_relax_epa.csv 側の未結合: %d 件**、delta_gamma_mace.csv 側の未結合: %d 件" % (len(joined), len(only_epa), len(only_dg)),
         "- facet 列が両者で違う行: 0 件（あれば ValueError で停止する実装。停止せず完走）",
         "- N_top 列が両者で違う行: %d 件" % ntop_mismatch,
         "- delta_gamma_mace.csv の excluded 列が空でない行を除外: %d 件（%s）" % (n_excl, ", ".join("%s: %d" % kv for kv in sorted(excl_counts.items()))),
         "- excluded 空だが dgamma/EPA が欠損の行: %d 件" % n_dg_empty_nonexcl,
         "- **ρ の計算に使った行数（全 facet）n = %d**（≤ 2,916）" % n_gen,
         "- 内訳 facet（使用後）: " + ", ".join("%s: %d" % (f, sum(1 for r in rows_j if r["facet"] == f)) for f in sorted({r['facet'] for r in rows_j})),
         "- Spearman ρ は同順位を平均順位で扱ったピアソン相関。区間は結合行の復元抽出 bootstrap（random.Random(%d)、B=%d、層ごとに作り直し、2.5/97.5 パーセンタイル）。n<10 の層は n のみ" % (c.BOOT_SEED, B),
         "- facet 加重平均: facet ごとの ρ の n 加重平均。区間は facet 内で復元抽出して同じ加重平均を B 回取る", "",
         "## 生成物（gen）", "",
         "| 層 | n | ρ | 95% bootstrap 区間 |", "|---|---|---|---|"]
    for r in out:
        if r[0] == "gen":
            L.append("| %s | %s | %s | %s |" % (r[1], r[2], r[3] if r[3] else "-(%s)" % r[6], "[%s, %s]" % (r[4], r[5]) if r[4] else "-"))
    L += ["", "## 学習データ 349 件（追加・実装者判断）", "",
          "- 学習側の fragment EPA ラベル: `%s`（列 epa_eV。build_dataset.py:352-362「切り出し単位の MACE SP → EPA = E_SP / N」、N∈[16,20]）。MLIP スラブ Δγ: `%s`（列 dgamma_train_Jm2）" % (F_DATASET, F_TRAIN_DG),
          "- 結合キー: material_id。dataset.csv %d 行、delta_gamma_train.csv %d 行、結合 %d 件、使用 %d 件。split 列の不一致 %d 件。facet 不一致 0 件（あれば ValueError）" % (len(ds), len(td), len(tj), len(rows_t), split_mis),
          "- 注意: 学習側の EPA は切り出し単位の一点計算ラベル（緩和前）、生成物側は緩和後の EPA_post で、定義が同一ではない",
          "- 層の N_top には dataset.csv の n_atoms を使用", "",
          "| 層 | n | ρ | 95% bootstrap 区間 |", "|---|---|---|---|"]
    for r in out:
        if r[0] == "train":
            L.append("| %s | %s | %s | %s |" % (r[1], r[2], r[3] if r[3] else "-(%s)" % r[6], "[%s, %s]" % (r[4], r[5]) if r[4] else "-"))
    for n_ in notes:
        L.append("")
        L.append("- 注記: " + n_)
    open(c.RES + "/r3_epa_vs_dgamma.md", "w").write("\n".join(L) + "\n")
    print("r3 done: joined=%d only_epa=%d only_dg=%d excluded=%d n_gen=%d n_train=%d" % (len(joined), len(only_epa), len(only_dg), n_excl, n_gen, len(rows_t)))


if __name__ == "__main__":
    main()
