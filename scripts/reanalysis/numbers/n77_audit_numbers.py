#!/usr/bin/env python3
"""N77 以降の数値 ID（設計図130）を出典から再計算し、numbers.yaml と assert で照合する。

使い方（統括機の /usr/bin/python3。計算は読み取りと整数・浮動小数の整形のみ）:
  /usr/bin/python3 n77_audit_numbers.py                  # 台帳と出典を照合。全 PASS で rc=0、1 件でも不一致なら rc=1
  /usr/bin/python3 n77_audit_numbers.py --emit           # numbers.yaml に追記する YAML 断片を標準出力へ（台帳を作るときだけ使う）
  /usr/bin/python3 n77_audit_numbers.py --r1-json P      # r1_summary.json の代わりに P を出典として読む（改竄 witness 用）
  /usr/bin/python3 n77_audit_numbers.py --numbers-yaml P # numbers.yaml の代わりに P を読む（台帳の改竄 witness 用）
出典（読み取りのみ）:
  再解析: ${PROJECT_ROOT}/fcc-surface/runs/20261112_jjap-audit-reanalysis/results/（r1 json, r3 csv, r4 csv, r5 csv, r6_checks.md）
  (1×3): ${PROJECT_ROOT}/fcc-surface/runs/20261110_pt110-3x3-1x3-reference/results/dgamma_1x3.json
  3 x 3 の 4 候補: ${PROJECT_ROOT}/fcc-surface/docs/conference/acsin16/poster_html/figs_r2/numbers/F2B_r4.json
推定量の種別: M10・M11 の N77〜N85 は「seed 別の差 d_s の平均」と「seed を単位にした bootstrap のパーセンタイル（B=10000、2.5/97.5）」。
  pooled Newcombe は r1_summary.json の pooled_* で、本文には使わない（AC-4 で cluster と併記して固定する）。
"""
import argparse
import csv
import json
import os
import re
import sys

import yaml

PD = "${PROJECT_ROOT}/fcc-surface/paper/jjap-pt-surface"
RE = "${PROJECT_ROOT}/fcc-surface/runs/20261112_jjap-audit-reanalysis/results"
R1_JSON = RE + "/r1_summary.json"
R1_MD = RE + "/r1_summary.md"
R3_CSV = RE + "/r3_epa_vs_dgamma.csv"
R4_CSV = RE + "/r4_dft50_si_table.csv"
R4_MD = RE + "/r4_dft50_si_table.md"
R5_CSV = RE + "/r5_facet_failure_sensitivity.csv"
R5_MD = RE + "/r5_facet_failure_sensitivity.md"
R6_MD = RE + "/r6_checks.md"
G1X3 = "${PROJECT_ROOT}/fcc-surface/runs/20261110_pt110-3x3-1x3-reference/results/dgamma_1x3.json"
F2B = "${PROJECT_ROOT}/fcc-surface/docs/conference/acsin16/poster_html/figs_r2/numbers/F2B_r4.json"
ENUM = "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm/results/enum_keys_post.csv"
M43 = "${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/gen_m43/results/eval_samples.csv"
OUT3 = "${PROJECT_ROOT}/fcc-surface/runs/20261110_pt110-3x3-1x3-reference/inputs/one_by_three/OUTCAR"
INC24 = "${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/dft/calc/s43_L1_0/INCAR"
NOVPY = "${PROJECT_ROOT}/pt-surface-model-for-paper/10_evaluate/scripts/novelty_unique.py"
NOVYAML = "${PROJECT_ROOT}/pt-surface-model-for-paper/config/pipeline.yaml"
AGG24 = "${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/dft/scripts/d_aggregate.py"
DGLIB = "${PROJECT_ROOT}/fcc-surface/runs/20261110_pt110-3x3-1x3-reference/scripts/dgamma_lib.py"

DIPJ = "${PROJECT_ROOT}/fcc-surface/runs/20261112_pt110-3x3-dipole-sensitivity/results/dgamma_dipole.json"
SEEDREP = "${PROJECT_ROOT}/fcc-surface/runs/20261111_coarse-epa-trainseed-rep"
GATE1001 = SEEDREP + "/results/gate127_gen-epasurf-ts1001-20261111_r1.json"
GATE1002 = SEEDREP + "/results/gate127_gen-epasurf-ts1002-20261111_r1.json"
SEEDREP_MD = SEEDREP + "/dft/summary_seedrep_dft.md"

MINUS = "−"


def f3(x, sign=False):
    s = f"{abs(x):.3f}"
    if x < 0 and float(s) != 0:
        return MINUS + s
    return ("+" if sign else "") + s


def f4(x, sign=False):
    s = f"{abs(x):.4f}"
    if x < 0 and float(s) != 0:
        return MINUS + s
    return ("+" if sign else "") + s


def f5(x):
    s = f"{abs(x):.5f}"
    if x < 0 and float(s) != 0:
        return MINUS + s
    return s


def sci2(x, exp):
    """有効 2 桁の「±a.b × 10⁻ⁿ」表記（指数は呼び出し側が固定。不整合は例外）。"""
    m = abs(x) / (10.0 ** exp)
    assert 1.0 <= m < 10.0, (x, exp)
    sup = "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(c)] if c.isdigit() else "⁻" for c in str(exp))
    return ("−" if x < 0 else "+") + f"{m:.1f} × 10{sup}"


def f2(x):
    s = f"{abs(x):.2f}"
    return (MINUS if x < 0 else "") + s


def ci3(lo, hi):
    return "[" + f3(lo) + ", " + f3(hi) + "]"


def read_lines(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read().split("\n")


def lineno(path, pattern, after=0):
    """pattern を含む最初の行番号（1 始まり）。after 行より後ろから探す。無ければ例外（黙って 0 にしない）。"""
    for i, l in enumerate(read_lines(path), 1):
        if i > after and pattern in l:
            return i
    raise ValueError(f"{path}: {pattern!r} が after={after} より後に無い")


def json_line(path, block, key):
    """JSON テキスト中で '"block": {' の後ろに最初に現れる '"key":' の行番号。"""
    b = lineno(path, f'"{block}": {{')
    return lineno(path, f'"{key}":', after=b)


def build_spec(r1_path):
    """(id, 追加キー付きの dict) のリスト。value と text は出典から計算する。"""
    r1 = json.load(open(r1_path))["10seed"]
    spec = []

    def add(i, value, unit, text, text_en, src_path, src_line, denominator, population, rounding, **extra):
        d = dict(id=i, value=value, unit=unit, text=text, text_en=text_en,
                 source=f"{src_path}:L{src_line}", denominator=denominator, population=population, rounding=rounding)
        d.update(extra)
        spec.append(d)

    base_pop = ("設計図129 A-1。10 seed 標本（学習 seed 42 のモデル、生成 seed 45–54）。hit = broken_post が偽かつ |γ_post − t_k| ≤ 0.10。"
                "分母は腕の行数（除外は miss）。推定量は seed 別の差 d_s = x_c/n_c − x_u/n_u の平均と、seed の添字 10 個を復元抽出する bootstrap"
                "（random.Random(20261112)、B=10000、パーセンタイル 2.5/97.5 の線形補間）。")

    # --- M10: 確認標本の seed 単位の結果（k=3, k=4 の all） ---
    for k, idm, idc in ((3, "N77", "N78"), (4, "N79", "N80")):
        e = r1[f"k{k}_all"]
        assert e["n_seed"] == 10 and e["n_pos"] == 10 and e["n_neg"] == 0 and e["n_zero"] == 0
        lm = json_line(r1_path, f"k{k}_all", "mean_ds")
        lc = json_line(r1_path, f"k{k}_all", "boot_lo")
        pop = base_pop + f"階層 all（窓内全体）、L{k}（目標 t_{k}）。pooled 差（参考）{f4(e['pooled_d'], True)} [{f4(e['pooled_lo'], True)}, {f4(e['pooled_hi'], True)}]。"
        add(idm, e["mean_ds"], "", f3(e["mean_ds"], True), f3(e["mean_ds"], True), r1_path, lm,
            "128 vs 128 を 10 seed（seed 別の差の平均）", "seed 別の差 d_s の平均。" + pop, "小数 3 桁（{:.4f}）".format(e["mean_ds"]))
        add(idc, e["boot_lo"], "", ci3(e["boot_lo"], e["boot_hi"]), ci3(e["boot_lo"], e["boot_hi"]), r1_path, lc,
            "128 vs 128 を 10 seed", "seed-cluster bootstrap 95% 区間（[{:.4f}, {:.4f}]）。value は下限。".format(e["boot_lo"], e["boot_hi"]) + pop, "小数 3 桁")
    add("N81", 10, "", "10 本すべて（10/10）", "all ten seeds", r1_path, json_line(r1_path, "k3_all", "n_pos"),
        "10 seed", "d_s > 0 の seed 数。k=3 は n_pos=10・n_neg=0・n_zero=0、k=4 も n_pos=10・n_neg=0・n_zero=0（assert 済み）。" + base_pop, "整数")

    # --- M11: model-fitting split の外（NT_noval）と列挙外（outside_enum）。推定量は cluster bootstrap ---
    pops = {
        "NT_noval": "階層 NT_noval = hit ∧ match_split ∈ {test, enum_other, novel}（val を除く model-fitting split の外）。",
        "outside_enum": "階層 outside_enum = hit ∧ match_split == novel（列挙外）。",
    }
    for tier, ids in (("NT_noval", ("N82", "N83")), ("outside_enum", ("N84", "N85"))):
        for k, i in zip((3, 4), ids):
            e = r1[f"k{k}_{tier}"]
            l = json_line(r1_path, f"k{k}_{tier}", "boot_lo")
            t = f3(e["mean_ds"], True) + " " + ci3(e["boot_lo"], e["boot_hi"])
            add(i, e["mean_ds"], "", t, t, r1_path, l, "1280 vs 1280（10 seed 合算の行数。seed 別は 128 vs 128）",
                f"L{k}。" + pops[tier] + "seed 別の差の平均と seed-cluster bootstrap 95% 区間。pooled Newcombe（参考）"
                + f"{f4(e['pooled_d'], True)} [{f4(e['pooled_lo'], True)}, {f4(e['pooled_hi'], True)}]。" + base_pop, "小数 3 桁")
    # 3,857
    n_enum = sum(1 for _ in open(ENUM, encoding="utf-8")) - 1
    add("N86", n_enum, "", "3,857 件", f"{n_enum:,} configurations", ENUM, n_enum + 1, "",
        "親列挙（空孔 0–3 個 × 吸着原子 0–3 個）のサイト占有キー。enum_keys_post.csv はヘッダ 1 行 + 3,857 行。照合に使った列挙は空孔 4 個・吸着 4 個を含まない（r6_checks.md §3 (iii)）。",
        "整数")

    # --- M8: 統計の方法 ---
    add("N87", r1["k3_all"]["boot_B"], "", "1 万回", "10,000 resamples", r1_path, json_line(r1_path, "k3_all", "boot_B"),
        "", "seed-cluster bootstrap の反復回数 B（k3_all.boot_B。全階層で 10000）。", "整数")
    for k in ("k3_all", "k4_all", "k3_NT_noval", "k4_NT_noval", "k3_outside_enum", "k4_outside_enum"):
        assert r1[k]["boot_B"] == 10000, k
    seeds10 = [p["seed"] for p in r1["k3_all"]["per_seed"]]
    assert seeds10 == list(range(45, 55)), seeds10
    add("N88", 42, "", "42〜44", "42–44", R1_MD, lineno(R1_MD, "探索標本（学習 seed 42"), "",
        "探索標本 = 学習 seed 42 のモデルによる生成 seed 42・43・44（r1_summary.md の見出し）。各 seed で L_k 128 件・U 64 件。", "整数")
    add("N89", 45, "", "45〜54", "45–54", r1_path, json_line(r1_path, "k3_all", "per_seed"), "",
        "確認標本 = 生成 seed 45–54 の 10 本（per_seed の seed 列が 45..54 であることを assert 済み）。", "整数")
    add("N90", 43, "", "43・44", "43 and 44", R1_MD, lineno(R1_MD, "学習 seed 43/44"), "",
        "追加で学習した 2 本（学習 seed 43 と 44）。生成 seed 42 の 1 本ずつの感度ラン（r1_summary.md の見出し）。学習間のばらつきの推定には使わない。", "整数")

    # --- M4 ---
    rows5 = list(csv.DictReader(open(R5_CSV, encoding="utf-8")))
    assert len(rows5) == 15 and sum(1 for r in rows5 if r["majority_changed"] == "True") == 0
    add("N91", 0, "", "15 目標のいずれ（0/15）", "any of the 15 targets", R5_MD, lineno(R5_MD, "0 / 15"), "15（目標数）",
        "失敗（スラブ補完で構造が得られなかった要求 17/1,920）を除外した場合と、失敗を分母 128 に入れた場合で、多数派の面が変わる目標の数。r5_facet_failure_sensitivity.csv の majority_changed が True の行は 0 / 15 行（assert 済み）。",
        "整数")

    # --- M3: 断片 EPA の定義（下位 45 原子を除く） ---
    MS = "${PROJECT_ROOT}/fcc-surface/docs/model-specs/pt3facet-epasurf-trainseed.md"
    l35 = read_lines(MS)[34]
    assert "z の低い順に 45 原子を削除" in l35 and "上側 16〜20 原子" in l35
    add("N132", 45, "", "z の低い順の 45 原子", "the lowest 45 atoms", MS, 35, "",
        "学習用スラブ（3×3、7 層、63 原子が基本）を MACE-MH-1 で緩和した後、z の低い順に 45 原子を削除して残した上側 16〜20 原子（セルは緩和後のまま）。pt3facet-epasurf-trainseed.md:35。", "整数")

    # --- M5 ---
    f2b = json.load(open(F2B))
    ranks = [c["rank"] for c in f2b["candidates"]]
    assert ranks == [1, 2, 3, 5], ranks
    add("N92", 4, "", "MLIP の Δγ の順位が 1・2・3・5 位", "ranked 1, 2, 3, and 5", F2B, lineno(F2B, '"rank": 1'), "4（DFT 候補）",
        "DFT 4 候補 = 条件付き生成の MLIP Δγ の順位 1・2・3・5 位（F2B_r4.json の candidates[].rank）。順位 4 は無条件生成の gen_126 で、学習構造に一致するため除外（fig_F2 スクリプト冒頭）。", "整数")

    # --- M6 ---
    novcfg = yaml.safe_load(open(NOVYAML))["evaluate"]["novelty"]
    assert (novcfg["ltol"], novcfg["stol"], novcfg["angle_tol"], novcfg["scale"], novcfg["primitive_cell"], novcfg["attempt_supercell"], novcfg["reference_split"]) == (0.2, 0.025, 5.0, False, False, False, "all")
    add("N93", 349, "", "349 件の fine-tune 構造", "349 fine-tuning structures", NOVPY, lineno(NOVPY, "学習参照 349 件"),
        "349", "novelty の照合参照 = dataset.csv の cut_cif 349 件（split 不問、reference_split: all）。novelty_unique.py の docstring と pipeline.yaml の reference_split。", "整数")
    add("N94", 0.025, "", "ltol 0.2、stol 0.025、角度許容 5°", "ltol 0.2, stol 0.025, angle tolerance 5°", NOVYAML,
        lineno(NOVYAML, "stol: 0.025", after=lineno(NOVYAML, "reference_split: all") - 1), "",
        "pymatgen StructureMatcher の許容値（evaluate.novelty: ltol 0.2, stol 0.025, angle_tol 5.0, scale false, primitive_cell false, attempt_supercell false）。判定: 生成構造の緩和後の表面側原子（z の展開と真空の正規化後）が、同じ原子数の参照と fit するかどうか。一致が無ければ novel。出典の実装は novelty_unique.py の evaluate_phase。",
        "")

    # --- M7 ---
    l1 = read_lines(OUT3)[0]
    assert "vasp.6.4.2" in l1, l1
    add("N95", "6.4.2", "", "6.4.2", "6.4.2", OUT3, 1, "", "VASP のバージョン。3×3 の (1×3) 計算の OUTCAR 1 行目と 2×4 の DFT 50 件の OUTCAR 1 行目が同一（vasp.6.4.2 20Jul23）。", "")
    inc = {m.group(1): m.group(2).strip() for m in (re.match(r"^(\w+)\s*=\s*(.*)$", l) for l in read_lines(INC24)) if m}
    assert inc["EDIFF"].upper() == "1E-6" and inc["ISPIN"] == "1" and inc["ISMEAR"] == "1" and inc["SIGMA"] == "0.2", inc
    add("N96", 1e-6, "eV", "10⁻⁶ eV", "10⁻⁶ eV", INC24, lineno(INC24, "EDIFF"), "",
        "電子ステップの収束条件 EDIFF=1E-6。ISPIN=1（スピン分極なし）、ISMEAR=1、SIGMA=0.2。3×3 の INCAR も EDIFF=1e-06・ISPIN=1。", "")
    add("N97", 0.10, "J/m²", "0.10 J/m²", "0.10 J m⁻²", R4_MD, lineno(R4_MD, "hit_dft_aligned = |delta_gamma_dft − δ_k| ≤ 0.10"), "",
        "reference-aligned の窓の幅 |Δγ_DFT − δ_k| ≤ 0.10。MLIP の窓（N15）と同じ値。", "小数 2 桁")
    mu_lines = read_lines(DGLIB)
    assert "bm_fit" in "\n".join(mu_lines[:8]) and "7 点" in "\n".join(mu_lines[:8])
    agg = read_lines(AGG24)
    assert "MU_DFT = -6.095686" in agg[26], agg[26]
    add("N98", 7, "", "バルク 7 点", "seven bulk points", DGLIB, 4, "7",
        "3×3 の μ_bulk = 同条件のバルク 7 点（bulk_a_list）の Birch–Murnaghan フィットの平衡値（dgamma_lib.py:4-5、64）。2×4 の μ_bulk = MLIP 格子でのバルク 1 点の DFT 計算（d_aggregate.py:27 の MU_DFT = −6.095686。E0 = −24.382745 eV の 4 原子 conventional を 4 で割った値。docs/design/50_p0-mr-yardstick-dft-and-pt-flagship-relax.md:22）。",
        "整数")

    # --- M9 ---
    ts = json.load(open(r1_path))["trainseed"]
    assert (ts["ts43_k3_all"]["x_u"], ts["ts43_k3_all"]["n_u"]) == (8, 64)
    add("N99", 8, "", "64 件中 8 件", "8 of 64", R1_MD, lineno(R1_MD, "| 43 | 3 |"), "64（無条件の要求数）",
        "学習 seed 43（m43）の L3 目標での無条件 64 件中の窓内件数（x_u/n_u = 8/64）。L3 は 22/128 vs 8/64。", "整数")
    m43 = list(csv.DictReader(open(M43, encoding="utf-8")))
    l4 = [r for r in m43 if r["arm"] == "L4"]
    nb = sum(1 for r in l4 if r["broken_post"] == "False")
    assert len(l4) == 128 and nb == 127, (len(l4), nb)
    add("N100", 127, "", "127 件", "127", R6_MD, lineno(R6_MD, "L4 の行数 128、broken_post 真の行 1 件"), "128（要求数）",
        "学習 seed 43（m43）の L4 の非 broken 件数。128 行のうち broken_post が真の行が 1 件（i=45）で、図 3 は非 broken を分母にする。gen_m43/results/eval_samples.csv から再集計して一致。", "整数")

    # --- M12 ---
    rows4 = list(csv.DictReader(open(R4_CSV, encoding="utf-8")))

    def cnt(arm, k, col):
        sel = [r for r in rows4 if r["arm"] == arm and int(r["k"]) == k and r["converged"] == "True"]
        n = len(sel)
        x = sum(1 for r in sel if r[col] == "True")
        return x, n

    assert len([r for r in rows4 if r["arm"] != "U"]) == 40 and len([r for r in rows4 if r["arm"] == "U"]) == 20
    ph = ("設計図129 A-4。DFT 50 件（学習 seed 42 モデルの生成 seed 43 標本から、L1〜L4 と無条件 U の各腕 10 件を生成番号の先頭から、γ を見ずに選択。N57）。"
          "hit_dft_aligned = |Δγ_DFT − δ_k| ≤ 0.10（δ_k = t_k − 1.8949）、hit_mlip = |γ_MLIP − t_k| ≤ 0.10。U は k=3 と k=4 の両方の目標で判定。未収束は 0 件。")
    items = [("N102", "L3", 3, "hit_dft_aligned", "L3 の DFT"), ("N103", "U", 3, "hit_dft_aligned", "U の t_3 での DFT"),
             ("N104", "L4", 4, "hit_dft_aligned", "L4 の DFT"), ("N105", "U", 4, "hit_dft_aligned", "U の t_4 での DFT"),
             ("N106", "L3", 3, "hit_mlip", "L3 の MLIP"), ("N107", "U", 3, "hit_mlip", "U の t_3 での MLIP"),
             ("N108", "L4", 4, "hit_mlip", "L4 の MLIP"), ("N109", "U", 4, "hit_mlip", "U の t_4 での MLIP")]
    for i, arm, k, col, lab in items:
        x, n = cnt(arm, k, col)
        assert n == 10
        add(i, x, "", f"10 件中 {x} 件", f"{x} of {n}", R4_CSV, lineno(R4_CSV, f"s43_{arm}_0,{arm},{k},") if arm != "U" else lineno(R4_CSV, f"s43_U_0,U,{k},"),
            "10（各腕の収束した件数）", lab + "の窓内件数。" + ph, "整数")
    add("N101", 10, "", "各腕 10 件", "10 per arm", R4_MD, lineno(R4_MD, "| L1 | 1 | 10 |"), "", "DFT 50 件の各腕の件数。" + ph, "整数")

    # --- M13/M14: 3×3 の DFT 候補と (1×3) ---
    pc = ("3×3 Pt(110)、63 原子（同じセル・同じ DFT 条件、下 5 層固定）。Δγ は同じ拘束の清浄 Pt(110) スラブを基準にした値。"
          "F2B_r4.json の candidates[]（rank・cond・dgamma_mace_Jm2・dgamma_dft_Jm2）。")
    tg = {"epa_-4.8": f"{MINUS}4.8", "epa_-4.3": f"{MINUS}4.3", "epa_-4.9": f"{MINUS}4.9", "epa_-4.6": f"{MINUS}4.6"}
    for j, c in enumerate(f2b["candidates"]):
        assert c["novel"] is True
        r = c["rank"]
        t = tg[c["cond"]]
        add(f"N{110 + j}", r, "", f"{t} eV/atom、{r} 位", f"{t} eV/atom, rank {r}", F2B,
            lineno(F2B, f'"rank": {r}'), "", pc + f"行ラベル: 目標 {t} eV/atom・MLIP の Δγ の順位 {r}（ID は本文に出さない）。", "整数")
    for j, c in enumerate(f2b["candidates"]):
        add(f"N{114 + j}", c["dgamma_mace_Jm2"], "J/m²", f4(c["dgamma_mace_Jm2"], True) if c["dgamma_mace_Jm2"] > 0 else f4(c["dgamma_mace_Jm2"]),
            f4(c["dgamma_mace_Jm2"], True) if c["dgamma_mace_Jm2"] > 0 else f4(c["dgamma_mace_Jm2"]), F2B,
            lineno(F2B, '"dgamma_mace_Jm2"', after=lineno(F2B, f'"rank": {c["rank"]}') - 1), "", pc + "MLIP（MACE-MH-1）緩和後の Δγ。", "小数 4 桁")
    for j, c in enumerate(f2b["candidates"]):
        t = f4(c["dgamma_dft_Jm2"], True) if c["dgamma_dft_Jm2"] > 0 else f4(c["dgamma_dft_Jm2"])
        add(f"N{118 + j}", c["dgamma_dft_Jm2"], "J/m²", t, t, F2B,
            lineno(F2B, '"dgamma_dft_Jm2"', after=lineno(F2B, f'"rank": {c["rank"]}') - 1), "", pc + "DFT（イオン緩和、補正なし）の Δγ。", "小数 4 桁")
    add("N122", 0, "", "0（基準）", "0 (reference)", G1X3, 1, "", "清浄 Pt(110) 3×3 スラブの Δγ は定義により 0（基準）。dgamma_lib の退化検算 degenerate_clean_as_slab が厳密に 0.0。", "")
    g = json.load(open(G1X3))
    assert abs(g["dgamma_Jm2"] - (-0.05271476207377718)) < 1e-15 and abs(g["gen_23_recomputed"] - (-0.05924956243441811)) < 1e-15
    assert abs(g["gen_23_recomputed"] - f2b["candidates"][0]["dgamma_dft_Jm2"]) < 1e-12
    pg = "理想 (1×3) ミッシングロー構造（3×3 セル、N=54）。dgamma_1x3.json（dgamma_lib.py の式、3×3 の clean_110 参照）。"
    add("N123", g["dgamma_Jm2"], "J/m²", f4(g["dgamma_Jm2"]), f4(g["dgamma_Jm2"]), G1X3, 1, "", pg + "DFT 緩和の Δγ（補正なし）。", "小数 4 桁")
    add("N124", g["gen_23_recomputed"], "J/m²", f4(g["gen_23_recomputed"]), f4(g["gen_23_recomputed"]), G1X3, 1, "",
        pg + "gen_23 の再計算値（F2B_r4.json の gen_23 の DFT Δγ と一致を assert 済み）。", "小数 4 桁")
    diff = abs(g["dgamma_Jm2"] - g["gen_23_recomputed"])
    add("N125", diff, "J/m²", f"{diff:.4f}", f"{diff:.4f}", G1X3, 1, "", pg + "|Δγ(1×3) − Δγ(gen_23)|。", "小数 4 桁")
    add("N126", 0.01, "J/m²", "0.01", "0.01", RE + "/r6_checks.md", lineno(R6_MD, "b_DFT = max(0.01"), "",
        "計算前に定めた判定帯 b_DFT = max(0.01, 3·ε_DFT) の下限 0.01 J/m²（docs/model-specs/pt3facet-epasurf-trainseed.md:87）。収束試験は 0.01 を分解しない（r6_checks.md §3 (i)）。", "")

    # --- M15: fragment EPA と MLIP スラブ Δγ の順位相関 ---
    rows3 = [r for r in csv.DictReader(open(R3_CSV, encoding="utf-8")) if r["sample_set"] == "gen"]
    rho = {r["stratum"]: float(r["spearman_rho"]) for r in rows3}
    fam = [rho["facet=100"], rho["facet=110"], rho["facet=111"]]
    nt = [rho[f"facet=110_Ntop={n}"] for n in (16, 17, 18, 19, 20)]
    allf = rho["all_facets"]
    p3 = "設計図129 A-3。生成物（学習 seed 42 の EPA 条件モデル、3×3、gen-epasurf-s42-20260808）の fragment EPA（EPA_post）と MLIP スラブ Δγ の Spearman ρ。結合キー (id, cond)、2,891 行（excluded 25 件を除く）。"
    for i, v, lab, pat in (("N127", min(fam), "最小（facet 100/110/111 の層）", "facet=100,"), ("N128", max(fam), "最大（facet 100/110/111 の層）", "facet=111,"),
                           ("N129", min(nt), "最小（(110) の N_top 16〜20 の層）", "facet=110_Ntop=17,"), ("N130", max(nt), "最大（(110) の N_top 16〜20 の層）", "facet=110_Ntop=16,")):
        add(i, v, "", f2(v), f2(v), R3_CSV, lineno(R3_CSV, "gen," + pat), "", p3 + lab + f"（{v:.6f}）。", "小数 2 桁")
    add("N131", allf, "", f2(allf), f2(allf), R3_CSV, lineno(R3_CSV, "gen,all_facets"), "", p3 + f"全 facet をまとめた層（n=2,891、ρ={allf:.6f}）。", "小数 2 桁")

    # --- 設計図134: 双極子感度（N161〜N166）・粗い段 seed 追試（N167〜N178） ---
    dj = json.load(open(DIPJ))
    assert dj["all_converged"] is True

    def dip_line(st, key):
        """トップレベルの st ブロック（structures 内の同名ブロックではない）の key の行番号。"""
        l0 = lineno(DIPJ, '"all_converged"')
        return lineno(DIPJ, f'"{key}":', after=lineno(DIPJ, f'"{st}": {{', after=l0))

    pdip = ("設計図134 §3-A・§3-D。3×3 Pt(110)、63 原子（理想 (1×3) は 54 原子）。双極子補正あり（LDIPOL = .TRUE.、IDIPOL = 3、DIPOL の z は清浄スラブの中央 0.474191）の再緩和。"
            "Δγ(dip) は補正ありの清浄スラブを基準にし、Δγ(nodip) は補正なしの値（dgamma_dipole.py が計算済み。E_ref を混ぜない）。run: runs/20261112_pt110-3x3-dipole-sensitivity（all_converged=true）。")
    for i, st, key, val_chk, lab in (
        ("N161", "gen_23", "dgamma_dip_Jm2", -0.059251693340288125, "最安定の生成構造 gen_23 の補正ありの Δγ"),
        ("N162", "ideal_1x3", "dgamma_dip_Jm2", -0.0527079619536938, "理想 (1×3) の補正ありの Δγ"),
        ("N163", "gen_23", "dgamma_nodip_Jm2", -0.05924956243441811, "gen_23 の補正なしの Δγ"),
        ("N164", "ideal_1x3", "dgamma_nodip_Jm2", -0.05271476207377718, "理想 (1×3) の補正なしの Δγ"),
    ):
        v = dj[st][key]
        assert abs(v - val_chk) < 1e-12, (i, v)
        t = f5(v) + " J/m²"
        add(i, v, "J/m²", t, t, DIPJ, dip_line(st, key), "", pdip + lab + "。", "小数 5 桁")
    for i, st, val_chk, lab in (
        ("N165", "gen_23", -2.1309058700139105e-06, "gen_23 の補正あり − 補正なし"),
        ("N166", "ideal_1x3", 6.80012008337505e-06, "理想 (1×3) の補正あり − 補正なし"),
    ):
        v = dj[st]["diff_dip_minus_nodip_Jm2"]
        assert abs(v - val_chk) < 1e-12, (i, v)
        assert abs(v - (dj[st]["dgamma_dip_Jm2"] - dj[st]["dgamma_nodip_Jm2"])) < 1e-12
        t = sci2(v, -6) + " J/m²"
        add(i, v, "J/m²", t, t, DIPJ, dip_line(st, "diff_dip_minus_nodip_Jm2"), "", pdip + lab + "（Table 1 の 4 桁表示 1×10⁻⁴ より 2 桁小さい）。", "有効 2 桁")

    seedrep_pop = ("設計図134 §3-C・設計図127。粗い段（断片 EPA 条件・3×3）を同じデータで学習 seed だけ変えて学習した追加の 2 本のうち学習 seed {sd} のモデルの gate127 判定（r1。V・F1・F2 とも PASS、"
                   "values_are_reference_only_because_V_not_PASS=false）。15 目標×128 件＝1,920 要求（設計図127 §3-5 :81）。run: runs/20261111_coarse-epa-trainseed-rep。")
    gates = {}
    for sd, gp in (("1001", GATE1001), ("1002", GATE1002)):
        g = json.load(open(gp))
        assert g["verdicts"] == {"F1": "PASS", "F2": "PASS", "V": "PASS"} and g["values_are_reference_only_because_V_not_PASS"] is False
        assert sum(len(v) for v in g["F1"]["T"].values()) == 15 and g["F1"]["m"] == 15
        gates[sd] = (gp, g)
    exp_g = {"1001": (116, 25, 21, 6), "1002": (97, 16, 13, 5)}
    for sd in ("1001", "1002"):
        g = gates[sd][1]
        assert (g["F1"]["majority_min_count"], g["F2"]["k2"], g["F2"]["k2_strong"], g["F2"]["k2_types"]) == exp_g[sd], sd
    ids = {  # (ID, seed, block, key, text_en, text, 分母, 説明, 丸め)
        "N167": ("1001", "F1", "m", "15/15", "15/15", "15 目標", "多数派が確定した目標数 m（いずれかの面の Wilson 95% 下限が 1/2 超）。"),
        "N168": ("1002", "F1", "m", "15/15", "15/15", "15 目標", "多数派が確定した目標数 m（いずれかの面の Wilson 95% 下限が 1/2 超）。"),
        "N169": ("1001", "F1", "majority_min_count", "116 of 128", "128 件中 116", "128 件", "多数派の件数が最小の目標（-5.0 eV/atom）での多数派の件数。"),
        "N170": ("1002", "F1", "majority_min_count", "97 of 128", "128 件中 97", "128 件", "多数派の件数が最小の目標（-5.0 eV/atom）での多数派の件数。"),
        "N171": ("1001", "F2", "k2", "25 of 1920 requests", "1920 要求中 25", "1,920 要求", "F2 の k2（MLIP 上で、清浄面より低い γ をもち学習データに一致しない構造の数。MLIP の値）。"),
        "N172": ("1002", "F2", "k2", "16 of 1920 requests", "1920 要求中 16", "1,920 要求", "F2 の k2（MLIP 上で、清浄面より低い γ をもち学習データに一致しない構造の数。MLIP の値）。"),
        "N173": ("1001", "F2", "k2_strong", "21 with MLIP Δγ < −0.05 J/m²", "うち MLIP の Δγ が −0.05 J/m² 未満は 21", "k2 の 25 件", "F2 の k2_strong（k2 のうち MLIP の Δγ < −0.05 J/m²）。"),
        "N174": ("1002", "F2", "k2_strong", "13 with MLIP Δγ < −0.05 J/m²", "うち MLIP の Δγ が −0.05 J/m² 未満は 13", "k2 の 16 件", "F2 の k2_strong（k2 のうち MLIP の Δγ < −0.05 J/m²）。"),
        "N175": ("1001", "F2", "k2_types", "6 distinct types", "6 型", "k2 の 25 件", "F2 の k2 の構造の型数。"),
        "N176": ("1002", "F2", "k2_types", "5 distinct types", "5 型", "k2 の 16 件", "F2 の k2 の構造の型数。"),
    }
    for i, (sd, blk, key, ten, tja, den, lab) in ids.items():
        gp, g = gates[sd]
        add(i, g[blk][key], "", tja, ten, gp, json_line(gp, blk, key), den, seedrep_pop.format(sd=sd) + lab, "整数")

    rows = []
    for ln, l in enumerate(read_lines(SEEDREP_MD), 1):
        m = re.match(r"^\|\s*([123])\s*\|\s*(gen_\d+)\s*\|[^|]*\|[^|]*\|[^|]*\|\s*(-?\d+\.\d+)\s*\|[^|]*\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*$", l)
        if m:
            rows.append((ln, m.group(2), float(m.group(3)), m.group(4), m.group(5)))
    assert len(rows) == 6, rows
    assert all(r[3] == "収束" and r[4] == "STABLE" for r in rows), rows
    pdf = ("設計図134 §3-C。追加 2 本（学習 seed 1001・1002）それぞれの MLIP の Δγ が低い順 3 構造（計 6 件）の DFT 緩和（設計図132。記述のみ・合否に使わない）。"
           "本番構造との同一性は構造照合をしていない。出典 " + SEEDREP_MD + " の Δγ_DFT 列・判定帯列（b_DFT = ±0.01 J/m²）。")
    dmax = max(r[2] for r in rows)
    dmin = min(r[2] for r in rows)
    assert dmax == -0.0333 and dmin == -0.0592, (dmax, dmin)
    add("N177", len(rows), "", "6 件すべて", "all six", SEEDREP_MD, rows[0][0], "6 件",
        pdf + "判定帯列が STABLE の行数（ts1001 の 3 行・ts1002 の 3 行、いずれも収束）。", "整数")
    lmax = [r[0] for r in rows if r[2] == dmax][0]
    add("N178", dmax, "J/m²", f"{MINUS}0.059〜{MINUS}0.033 J/m²", f"{MINUS}0.059 to {MINUS}0.033 J/m²", SEEDREP_MD, lmax, "6 件",
        pdf + f"value は Δγ_DFT 列の最大 {dmax}（{lmax} 行）、最小は {dmin}（{[r[0] for r in rows if r[2] == dmin][0]} 行、ts1001 と ts1002 の rank 1 の 2 件）。", "小数 3 桁")
    return spec


def emit(spec):
    out = []
    for d in spec:
        out.append(f"  - id: {d['id']}")
        for k in ("value", "unit", "text", "text_en", "source", "denominator", "population", "rounding"):
            v = d[k]
            if k == "value":
                if isinstance(v, float):
                    r = repr(v)
                    if "e" in r and "." not in r.split("e")[0]:
                        r = r.replace("e", ".0e")
                    out.append(f"    value: {r}")
                else:
                    out.append(f"    value: {json.dumps(v)}")
            else:
                out.append(f"    {k}: {json.dumps(v, ensure_ascii=False)}")
    return "\n".join(out) + "\n"


def check_source_line(src):
    m = re.match(r"^(.*):L(\d+)$", src)
    if not m:
        return f"source が path:Lnn 形式でない {src}"
    p, n = m.group(1), int(m.group(2))
    if not os.path.isfile(p):
        return f"ファイルが無い {p}"
    nl = len(read_lines(p)) if not p.endswith("enum_keys_post.csv") else sum(1 for _ in open(p, encoding="utf-8"))
    if n < 1 or n > nl + 1:
        return f"行 {n} が無い（{p} は {nl} 行）"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--r1-json", default=R1_JSON)
    ap.add_argument("--numbers-yaml", default=PD + "/numbers.yaml")
    a = ap.parse_args()
    spec = build_spec(a.r1_json)
    if a.emit:
        sys.stdout.write(emit(spec))
        return 0

    nums = {str(n["id"]): n for n in yaml.safe_load(open(a.numbers_yaml))["numbers"]}
    fails = []

    def chk(name, ok, msg=""):
        print(("PASS " if ok else "FAIL ") + name + ("" if ok else " :: " + msg))
        if not ok:
            fails.append(name)

    # --- AC-4 の固定期待値（設計図130 §5）。出典 r1_summary.md の primary 表と dgamma_1x3.json ---
    r1 = json.load(open(a.r1_json))["10seed"]
    exp = {
        ("k3_all", "mean_ds"): 0.1500, ("k3_all", "boot_lo"): 0.1305, ("k3_all", "boot_hi"): 0.1703,
        ("k4_all", "mean_ds"): 0.1648, ("k4_all", "boot_lo"): 0.1453, ("k4_all", "boot_hi"): 0.1875,
        ("k3_NT_noval", "mean_ds"): 0.0250, ("k3_NT_noval", "pooled_lo"): 0.0118, ("k3_NT_noval", "pooled_hi"): 0.0389,
        ("k3_NT_noval", "boot_lo"): 0.0125, ("k3_NT_noval", "boot_hi"): 0.0383,
        ("k3_outside_enum", "mean_ds"): 0.0063, ("k3_outside_enum", "boot_lo"): -0.0031, ("k3_outside_enum", "boot_hi"): 0.0164,
        ("k4_outside_enum", "mean_ds"): 0.0086, ("k4_outside_enum", "boot_lo"): 0.0047, ("k4_outside_enum", "boot_hi"): 0.0125,
    }
    for (blk, key), v in exp.items():
        chk(f"AC4 {blk}.{key} == {v:+.4f}", round(r1[blk][key], 4) == v, f"{round(r1[blk][key], 4)} != {v}")
    g = json.load(open(G1X3))
    f2b = json.load(open(F2B))
    chk("AC4 (1x3) == -0.0527", round(g["dgamma_Jm2"], 4) == -0.0527)
    chk("AC4 gen_23 == -0.0592", round(g["gen_23_recomputed"], 4) == -0.0592)
    chk("AC4 diff == 0.0065", round(abs(g["dgamma_Jm2"] - g["gen_23_recomputed"]), 4) == 0.0065)

    # --- 台帳と出典の照合 ---
    for d in spec:
        i = d["id"]
        n = nums.get(i)
        if n is None:
            chk(f"{i} が numbers.yaml にある", False, "無い")
            continue
        okv = (abs(float(n["value"]) - float(d["value"])) <= 1e-12 * max(1.0, abs(float(d["value"])))) if isinstance(d["value"], (int, float)) else (n["value"] == d["value"])
        chk(f"{i} value 台帳==出典 ({d['value']})", okv, f"台帳 {n['value']!r} != 出典 {d['value']!r}")
        chk(f"{i} text_en 台帳==出典 ({d['text_en']})", str(n.get("text_en")) == d["text_en"], f"台帳 {n.get('text_en')!r} != 出典 {d['text_en']!r}")
        chk(f"{i} text 台帳==出典 ({d['text']})", str(n.get("text")) == d["text"], f"台帳 {n.get('text')!r} != 出典 {d['text']!r}")
        chk(f"{i} source 台帳==出典", str(n.get("source")) == d["source"], f"台帳 {n.get('source')!r} != 出典 {d['source']!r}")
        msg = check_source_line(d["source"])
        chk(f"{i} source の行が実在", msg is None, msg or "")

    # --- 既存 ID の改訂（M7・M9・M14・M15・M19）が台帳に入っているか ---
    rev = {
        "N12": ("text_en", "1,014 structures (810 used for parameter updates, 102 for validation, 102 for testing)"),
        "N40": ("text_en", "1.8949 J m⁻²"),
        "N30": ("text_en", f"{MINUS}0.1505 J m⁻²"),
        "N57": ("text_en", "10 per level"),
        "N44": ("text_en", "1,920 structures (15 target fragment EPA values \u00d7 128)"),
        "N60": ("text_en", "4 structures (maximum displacement > 1 \u00c5; in all four \u0394\u03b3_DFT is lower than the MLIP \u0394\u03b3)"),
    }
    for i, (k, v) in rev.items():
        chk(f"{i}.{k} 改訂", str(nums[i].get(k)) == v, f"{nums[i].get(k)!r} != {v!r}")
    chk("N35 は status: retired", str(nums["N35"].get("status")) == "retired")
    # 母集団の再検算: N12 の内訳 810+102+102、N40 の値、N30 の値
    chk("N12 内訳 810+102+102 == 1014", 810 + 102 + 102 == int(nums["N12"]["value"]))
    chk("N40 value == 1.8949", float(nums["N40"]["value"]) == 1.8949)
    print("RESULT: n77_audit " + ("FAIL (" + ", ".join(fails[:20]) + (" ..." if len(fails) > 20 else "") + ")" if fails else "PASS (%d ids)" % len(spec)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
