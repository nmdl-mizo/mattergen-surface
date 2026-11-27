#!/usr/bin/env python3
"""Recompute the numeric IDs from N77 onward from their sources and compare them with numbers.yaml by assert.

Usage (/usr/bin/python3 of the overseer machine; the computation is only reading and formatting of integers and floats):
  /usr/bin/python3 n77_audit_numbers.py                  # compare the ledger with the sources. rc=0 if all PASS, rc=1 if any one mismatches
  /usr/bin/python3 n77_audit_numbers.py --emit           # print to standard output the YAML fragment to be appended to numbers.yaml (use only when building the ledger)
  /usr/bin/python3 n77_audit_numbers.py --r1-json P      # read P as the source instead of r1_summary.json (for a tampering witness)
  /usr/bin/python3 n77_audit_numbers.py --numbers-yaml P # read P instead of numbers.yaml (for a ledger tampering witness)
Sources (read only):
  Reanalysis: ${PROJECT_ROOT}/fcc-surface/runs/20261112_jjap-audit-reanalysis/results/ (r1 json, r3 csv, r4 csv, r5 csv, r6_checks.md)
  (1×3): ${PROJECT_ROOT}/fcc-surface/runs/20261110_pt110-3x3-1x3-reference/results/dgamma_1x3.json
  4 candidates of 3 x 3: ${PROJECT_ROOT}/fcc-surface/docs/conference/acsin16/poster_html/figs_r2/numbers/F2B_r4.json
Kind of estimator: N77 to N85 are "the mean of the per-seed differences d_s" and "the percentiles of a bootstrap with the seed as the unit (B=10000, 2.5/97.5)".
  The pooled Newcombe is pooled_* of r1_summary.json and is not used in the main text (it is fixed together with the cluster one).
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
    """Notation "±a.b × 10⁻ⁿ" with 2 significant digits (the exponent is fixed by the caller; an inconsistency raises an exception)."""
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
    """Line number (1-based) of the first line containing pattern, searching after the line given by after. Raises an exception if there is none (does not silently return 0)."""
    for i, l in enumerate(read_lines(path), 1):
        if i > after and pattern in l:
            return i
    raise ValueError(f"{path}: {pattern!r} not found (after={after} given)")


def json_line(path, block, key):
    """Line number of the first '"key":' that appears after '"block": {' in the JSON text."""
    b = lineno(path, f'"{block}": {{')
    return lineno(path, f'"{key}":', after=b)


def build_spec(r1_path):
    """List of (id, dict with additional keys). value and text are computed from the sources."""
    r1 = json.load(open(r1_path))["10seed"]
    spec = []

    def add(i, value, unit, text, text_en, src_path, src_line, denominator, population, rounding, **extra):
        d = dict(id=i, value=value, unit=unit, text=text, text_en=text_en,
                 source=f"{src_path}:L{src_line}", denominator=denominator, population=population, rounding=rounding)
        d.update(extra)
        spec.append(d)

    base_pop = ("10-seed sample (model with training seed 42, generation seeds 45–54). hit = broken_post is false and |γ_post − t_k| ≤ 0.10. "
                "The denominator is the number of rows of the arm (exclusions count as misses). The estimator is the mean of the per-seed differences d_s = x_c/n_c − x_u/n_u and a bootstrap that resamples the 10 seed indices with replacement "
                "(random.Random(20261112), B=10000, linear interpolation of the 2.5/97.5 percentiles).")

    # --- M10: per-seed results of the confirmation sample (all of k=3 and k=4) ---
    for k, idm, idc in ((3, "N77", "N78"), (4, "N79", "N80")):
        e = r1[f"k{k}_all"]
        assert e["n_seed"] == 10 and e["n_pos"] == 10 and e["n_neg"] == 0 and e["n_zero"] == 0
        lm = json_line(r1_path, f"k{k}_all", "mean_ds")
        lc = json_line(r1_path, f"k{k}_all", "boot_lo")
        pop = base_pop + f" Stratum all (everything inside the window), L{k} (target t_{k}). Pooled difference (reference) {f4(e['pooled_d'], True)} [{f4(e['pooled_lo'], True)}, {f4(e['pooled_hi'], True)}]."
        add(idm, e["mean_ds"], "", f3(e["mean_ds"], True), f3(e["mean_ds"], True), r1_path, lm,
            "128 vs 128 over 10 seeds (mean of the per-seed differences)", "Mean of the per-seed differences d_s. " + pop, "3 decimals ({:.4f})".format(e["mean_ds"]))
        add(idc, e["boot_lo"], "", ci3(e["boot_lo"], e["boot_hi"]), ci3(e["boot_lo"], e["boot_hi"]), r1_path, lc,
            "128 vs 128 over 10 seeds", "Seed-cluster bootstrap 95% interval ([{:.4f}, {:.4f}]). value is the lower limit. ".format(e["boot_lo"], e["boot_hi"]) + pop, "3 decimals")
    add("N81", 10, "", "all ten seeds", "all ten seeds", r1_path, json_line(r1_path, "k3_all", "n_pos"),
        "10 seed", "Number of seeds with d_s > 0. For k=3, n_pos=10, n_neg=0, n_zero=0; for k=4 also n_pos=10, n_neg=0, n_zero=0 (checked by assert). " + base_pop, "integer")

    # --- M11: outside the model-fitting split (NT_noval) and outside the enumeration (outside_enum). The estimator is the cluster bootstrap ---
    pops = {
        "NT_noval": "Stratum NT_noval = hit ∧ match_split ∈ {test, enum_other, novel} (outside the model-fitting split, excluding val). ",
        "outside_enum": "Stratum outside_enum = hit ∧ match_split == novel (outside the enumeration). ",
    }
    for tier, ids in (("NT_noval", ("N82", "N83")), ("outside_enum", ("N84", "N85"))):
        for k, i in zip((3, 4), ids):
            e = r1[f"k{k}_{tier}"]
            l = json_line(r1_path, f"k{k}_{tier}", "boot_lo")
            t = f3(e["mean_ds"], True) + " " + ci3(e["boot_lo"], e["boot_hi"])
            add(i, e["mean_ds"], "", t, t, r1_path, l, "1280 vs 1280 (rows pooled over the 10 seeds; 128 vs 128 per seed)",
                f"L{k}. " + pops[tier] + "Mean of the per-seed differences and the seed-cluster bootstrap 95% interval. Pooled Newcombe (reference) "
                + f"{f4(e['pooled_d'], True)} [{f4(e['pooled_lo'], True)}, {f4(e['pooled_hi'], True)}]. " + base_pop, "3 decimals")
    # 3,857
    n_enum = sum(1 for _ in open(ENUM, encoding="utf-8")) - 1
    add("N86", n_enum, "", "3,857 configurations", f"{n_enum:,} configurations", ENUM, n_enum + 1, "",
        "Site-occupancy keys of the parent enumeration (0–3 vacancies × 0–3 adsorbed atoms). enum_keys_post.csv has 1 header line + 3,857 lines. The enumeration used for matching does not contain 4 vacancies or 4 adsorbed atoms (r6_checks.md §3 (iii)).",
        "integer")

    # --- M8: statistical methods ---
    add("N87", r1["k3_all"]["boot_B"], "", "10,000 resamples", "10,000 resamples", r1_path, json_line(r1_path, "k3_all", "boot_B"),
        "", "Number of iterations B of the seed-cluster bootstrap (k3_all.boot_B; 10000 for all strata).", "integer")
    for k in ("k3_all", "k4_all", "k3_NT_noval", "k4_NT_noval", "k3_outside_enum", "k4_outside_enum"):
        assert r1[k]["boot_B"] == 10000, k
    seeds10 = [p["seed"] for p in r1["k3_all"]["per_seed"]]
    assert seeds10 == list(range(45, 55)), seeds10
    add("N88", 42, "", "42–44", "42–44", R1_MD, lineno(R1_MD, "Discovery sample (training seed 42"), "",
        "Discovery sample = generation seeds 42, 43, 44 of the model with training seed 42 (heading of r1_summary.md). 128 structures for L_k and 64 for U in each seed.", "integer")
    add("N89", 45, "", "45–54", "45–54", r1_path, json_line(r1_path, "k3_all", "per_seed"), "",
        "Confirmation sample = the 10 generation seeds 45–54 (the seed column of per_seed is asserted to be 45..54).", "integer")
    add("N90", 43, "", "43 and 44", "43 and 44", R1_MD, lineno(R1_MD, "Training seeds 43/44"), "",
        "The 2 additionally trained models (training seeds 43 and 44). One sensitivity run each with generation seed 42 (heading of r1_summary.md). Not used for estimating the variation between trainings.", "integer")

    # --- M4 ---
    rows5 = list(csv.DictReader(open(R5_CSV, encoding="utf-8")))
    assert len(rows5) == 15 and sum(1 for r in rows5 if r["majority_changed"] == "True") == 0
    add("N91", 0, "", "any of the 15 targets", "any of the 15 targets", R5_MD, lineno(R5_MD, "0 / 15"), "15 (number of targets)",
        "Number of targets whose majority facet changes between excluding failures (requests for which slab completion produced no structure: 17/1,920) and including failures in the denominator of 128. The number of rows with majority_changed True in r5_facet_failure_sensitivity.csv is 0 of 15 (checked by assert).",
        "integer")

    # --- M3: definition of the fragment EPA (excluding the lowest 45 atoms) ---
    MS = "${PROJECT_ROOT}/fcc-surface/docs/model-specs/pt3facet-epasurf-trainseed.md"
    l35 = read_lines(MS)[34]
    assert "z \u306e\u4f4e\u3044\u9806\u306b 45 \u539f\u5b50\u3092\u524a\u9664" in l35 and "\u4e0a\u5074 16\u301c20 \u539f\u5b50" in l35
    add("N132", 45, "", "the lowest 45 atoms", "the lowest 45 atoms", MS, 35, "",
        "The upper 16–20 atoms left after relaxing the training slab (3×3, 7 layers, 63 atoms basically) with MACE-MH-1 and deleting the 45 atoms lowest in z (the cell stays as relaxed). pt3facet-epasurf-trainseed.md:35.", "integer")

    # --- M5 ---
    f2b = json.load(open(F2B))
    ranks = [c["rank"] for c in f2b["candidates"]]
    assert ranks == [1, 2, 3, 5], ranks
    add("N92", 4, "", "ranked 1, 2, 3, and 5", "ranked 1, 2, 3, and 5", F2B, lineno(F2B, '"rank": 1'), "4 (DFT candidates)",
        "4 DFT candidates = ranks 1, 2, 3, 5 of the MLIP Δγ in conditional generation (candidates[].rank of F2B_r4.json). Rank 4 is gen_126 of unconditional generation and is excluded because it matches a training structure (top of the fig_F2 script).", "integer")

    # --- M6 ---
    novcfg = yaml.safe_load(open(NOVYAML))["evaluate"]["novelty"]
    assert (novcfg["ltol"], novcfg["stol"], novcfg["angle_tol"], novcfg["scale"], novcfg["primitive_cell"], novcfg["attempt_supercell"], novcfg["reference_split"]) == (0.2, 0.025, 5.0, False, False, False, "all")
    add("N93", 349, "", "349 fine-tuning structures", "349 fine-tuning structures", NOVPY, lineno(NOVPY, "\u5b66\u7fd2\u53c2\u7167 349 \u4ef6"),
        "349", "Reference for the novelty matching = the 349 cut_cif of dataset.csv (any split, reference_split: all). The docstring of novelty_unique.py and reference_split of pipeline.yaml.", "integer")
    add("N94", 0.025, "", "ltol 0.2, stol 0.025, angle tolerance 5°", "ltol 0.2, stol 0.025, angle tolerance 5°", NOVYAML,
        lineno(NOVYAML, "stol: 0.025", after=lineno(NOVYAML, "reference_split: all") - 1), "",
        "Tolerances of pymatgen StructureMatcher (evaluate.novelty: ltol 0.2, stol 0.025, angle_tol 5.0, scale false, primitive_cell false, attempt_supercell false). Judgment: whether the surface-side atoms of the generated structure after relaxation (after expanding z and normalizing the vacuum) fit a reference with the same number of atoms. If none matches, it is novel. The source implementation is evaluate_phase of novelty_unique.py.",
        "")

    # --- M7 ---
    l1 = read_lines(OUT3)[0]
    assert "vasp.6.4.2" in l1, l1
    add("N95", "6.4.2", "", "6.4.2", "6.4.2", OUT3, 1, "", "VASP version. The first line of the OUTCAR of the 3×3 (1×3) calculation and that of the 2×4 DFT 50 structures are identical (vasp.6.4.2 20Jul23).", "")
    inc = {m.group(1): m.group(2).strip() for m in (re.match(r"^(\w+)\s*=\s*(.*)$", l) for l in read_lines(INC24)) if m}
    assert inc["EDIFF"].upper() == "1E-6" and inc["ISPIN"] == "1" and inc["ISMEAR"] == "1" and inc["SIGMA"] == "0.2", inc
    add("N96", 1e-6, "eV", "10⁻⁶ eV", "10⁻⁶ eV", INC24, lineno(INC24, "EDIFF"), "",
        "Convergence criterion of the electronic steps EDIFF=1E-6. ISPIN=1 (no spin polarization), ISMEAR=1, SIGMA=0.2. The INCAR of 3×3 also has EDIFF=1e-06 and ISPIN=1.", "")
    add("N97", 0.10, "J/m²", "0.10 J/m²", "0.10 J m⁻²", R4_MD, lineno(R4_MD, "hit_dft_aligned = |delta_gamma_dft − δ_k| ≤ 0.10"), "",
        "Width of the reference-aligned window |Δγ_DFT − δ_k| ≤ 0.10. Same value as the MLIP window (N15).", "2 decimals")
    mu_lines = read_lines(DGLIB)
    assert "bm_fit" in "\n".join(mu_lines[:8]) and "7 \u70b9" in "\n".join(mu_lines[:8])
    agg = read_lines(AGG24)
    assert "MU_DFT = -6.095686" in agg[26], agg[26]
    add("N98", 7, "", "seven bulk points", "seven bulk points", DGLIB, 4, "7",
        "μ_bulk of 3×3 = equilibrium value of a Birch–Murnaghan fit to the 7 bulk points under the same conditions (bulk_a_list) (dgamma_lib.py:4-5, 64). μ_bulk of 2×4 = DFT calculation of 1 bulk point at the MLIP lattice (MU_DFT = −6.095686 in d_aggregate.py:27, the 4-atom conventional cell with E0 = −24.382745 eV divided by 4).",
        "integer")

    # --- M9 ---
    ts = json.load(open(r1_path))["trainseed"]
    assert (ts["ts43_k3_all"]["x_u"], ts["ts43_k3_all"]["n_u"]) == (8, 64)
    add("N99", 8, "", "8 of 64", "8 of 64", R1_MD, lineno(R1_MD, "| 43 | 3 |"), "64 (number of unconditional requests)",
        "Number in the window among the 64 unconditional structures at the L3 target for training seed 43 (m43) (x_u/n_u = 8/64). L3 is 22/128 vs 8/64.", "integer")
    m43 = list(csv.DictReader(open(M43, encoding="utf-8")))
    l4 = [r for r in m43 if r["arm"] == "L4"]
    nb = sum(1 for r in l4 if r["broken_post"] == "False")
    assert len(l4) == 128 and nb == 127, (len(l4), nb)
    add("N100", 127, "", "127", "127", R6_MD, lineno(R6_MD, "L4 has 128 rows"), "128 (number requested)",
        "Number of non-broken structures in L4 for training seed 43 (m43). One of the 128 rows has broken_post true (i=45), and Fig. 3 uses the non-broken ones as the denominator. Recounted from gen_m43/results/eval_samples.csv and found to agree.", "integer")

    # --- M12 ---
    rows4 = list(csv.DictReader(open(R4_CSV, encoding="utf-8")))

    def cnt(arm, k, col):
        sel = [r for r in rows4 if r["arm"] == arm and int(r["k"]) == k and r["converged"] == "True"]
        n = len(sel)
        x = sum(1 for r in sel if r[col] == "True")
        return x, n

    assert len([r for r in rows4 if r["arm"] != "U"]) == 40 and len([r for r in rows4 if r["arm"] == "U"]) == 20
    ph = ("The 50 DFT structures (from the generation seed 43 sample of the model with training seed 42, the first 10 structures by generation number in each of the arms L1 to L4 and unconditional U, selected without looking at γ; N57). "
          "hit_dft_aligned = |Δγ_DFT − δ_k| ≤ 0.10 (δ_k = t_k − 1.8949), hit_mlip = |γ_MLIP − t_k| ≤ 0.10. U is judged against both the k=3 and k=4 targets. There are 0 unconverged structures.")
    items = [("N102", "L3", 3, "hit_dft_aligned", "DFT of L3"), ("N103", "U", 3, "hit_dft_aligned", "DFT of U at t_3"),
             ("N104", "L4", 4, "hit_dft_aligned", "DFT of L4"), ("N105", "U", 4, "hit_dft_aligned", "DFT of U at t_4"),
             ("N106", "L3", 3, "hit_mlip", "MLIP of L3"), ("N107", "U", 3, "hit_mlip", "MLIP of U at t_3"),
             ("N108", "L4", 4, "hit_mlip", "MLIP of L4"), ("N109", "U", 4, "hit_mlip", "MLIP of U at t_4")]
    for i, arm, k, col, lab in items:
        x, n = cnt(arm, k, col)
        assert n == 10
        add(i, x, "", f"hit {x} of 10", f"{x} of {n}", R4_CSV, lineno(R4_CSV, f"s43_{arm}_0,{arm},{k},") if arm != "U" else lineno(R4_CSV, f"s43_U_0,U,{k},"),
            "10 (number of converged structures in each arm)", lab + ": in-window count. " + ph, "integer")
    add("N101", 10, "", "10 per arm", "10 per arm", R4_MD, lineno(R4_MD, "| L1 | 1 | 10 |"), "", "Number of structures in each arm of the 50 DFT structures. " + ph, "integer")

    # --- M13/M14: DFT candidates of 3×3 and (1×3) ---
    pc = ("3×3 Pt(110), 63 atoms (same cell and same DFT conditions, lower 5 layers fixed). Δγ is a value relative to the clean Pt(110) slab with the same constraints. "
          "candidates[] of F2B_r4.json (rank, cond, dgamma_mace_Jm2, dgamma_dft_Jm2).")
    tg = {"epa_-4.8": f"{MINUS}4.8", "epa_-4.3": f"{MINUS}4.3", "epa_-4.9": f"{MINUS}4.9", "epa_-4.6": f"{MINUS}4.6"}
    for j, c in enumerate(f2b["candidates"]):
        assert c["novel"] is True
        r = c["rank"]
        t = tg[c["cond"]]
        add(f"N{110 + j}", r, "", f"{t} eV/atom, rank {r}.", f"{t} eV/atom, rank {r}", F2B,
            lineno(F2B, f'"rank": {r}'), "", pc + f"Row label: target {t} eV/atom, rank {r} of the MLIP Δγ (the ID does not appear in the main text).", "integer")
    for j, c in enumerate(f2b["candidates"]):
        add(f"N{114 + j}", c["dgamma_mace_Jm2"], "J/m²", f4(c["dgamma_mace_Jm2"], True) if c["dgamma_mace_Jm2"] > 0 else f4(c["dgamma_mace_Jm2"]),
            f4(c["dgamma_mace_Jm2"], True) if c["dgamma_mace_Jm2"] > 0 else f4(c["dgamma_mace_Jm2"]), F2B,
            lineno(F2B, '"dgamma_mace_Jm2"', after=lineno(F2B, f'"rank": {c["rank"]}') - 1), "", pc + "Δγ after MLIP (MACE-MH-1) relaxation.", "4 decimals")
    for j, c in enumerate(f2b["candidates"]):
        t = f4(c["dgamma_dft_Jm2"], True) if c["dgamma_dft_Jm2"] > 0 else f4(c["dgamma_dft_Jm2"])
        add(f"N{118 + j}", c["dgamma_dft_Jm2"], "J/m²", t, t, F2B,
            lineno(F2B, '"dgamma_dft_Jm2"', after=lineno(F2B, f'"rank": {c["rank"]}') - 1), "", pc + "Δγ from DFT (ionic relaxation, no correction).", "4 decimals")
    add("N122", 0, "", "0 (reference)", "0 (reference)", G1X3, 1, "", "Δγ of the clean Pt(110) 3×3 slab is 0 (reference) by definition. The degenerate check degenerate_clean_as_slab of dgamma_lib gives exactly 0.0.", "")
    g = json.load(open(G1X3))
    assert abs(g["dgamma_Jm2"] - (-0.05271476207377718)) < 1e-15 and abs(g["gen_23_recomputed"] - (-0.05924956243441811)) < 1e-15
    assert abs(g["gen_23_recomputed"] - f2b["candidates"][0]["dgamma_dft_Jm2"]) < 1e-12
    pg = "Ideal (1×3) missing-row structure (3×3 cell, N=54). dgamma_1x3.json (formula of dgamma_lib.py, with the 3×3 clean_110 as reference). "
    add("N123", g["dgamma_Jm2"], "J/m²", f4(g["dgamma_Jm2"]), f4(g["dgamma_Jm2"]), G1X3, 1, "", pg + "Δγ from DFT relaxation (no correction).", "4 decimals")
    add("N124", g["gen_23_recomputed"], "J/m²", f4(g["gen_23_recomputed"]), f4(g["gen_23_recomputed"]), G1X3, 1, "",
        pg + "Recomputed value of gen_23 (asserted to agree with the DFT Δγ of gen_23 in F2B_r4.json).", "4 decimals")
    diff = abs(g["dgamma_Jm2"] - g["gen_23_recomputed"])
    add("N125", diff, "J/m²", f"{diff:.4f}", f"{diff:.4f}", G1X3, 1, "", pg + "|Δγ(1×3) − Δγ(gen_23)|.", "4 decimals")
    add("N126", 0.01, "J/m²", "0.01", "0.01", RE + "/r6_checks.md", lineno(R6_MD, "b_DFT = max(0.01"), "",
        "Lower limit 0.01 J/m² of the judgment band b_DFT = max(0.01, 3·ε_DFT) fixed before the calculation (docs/model-specs/pt3facet-epasurf-trainseed.md:87). The convergence test does not resolve 0.01 (r6_checks.md §3 (i)).", "")

    # --- M15: rank correlation between the fragment EPA and the MLIP slab Δγ ---
    rows3 = [r for r in csv.DictReader(open(R3_CSV, encoding="utf-8")) if r["sample_set"] == "gen"]
    rho = {r["stratum"]: float(r["spearman_rho"]) for r in rows3}
    fam = [rho["facet=100"], rho["facet=110"], rho["facet=111"]]
    nt = [rho[f"facet=110_Ntop={n}"] for n in (16, 17, 18, 19, 20)]
    allf = rho["all_facets"]
    p3 = "Spearman ρ between the fragment EPA (EPA_post) and the MLIP slab Δγ of the generated structures (EPA-conditioned model with training seed 42, 3×3, gen-epasurf-s42-20260808). Join key (id, cond), 2,891 rows (excluding the 25 excluded structures). "
    for i, v, lab, pat in (("N127", min(fam), "minimum (strata of facets 100/110/111)", "facet=100,"), ("N128", max(fam), "maximum (strata of facets 100/110/111)", "facet=111,"),
                           ("N129", min(nt), "minimum (strata of N_top 16–20 of (110))", "facet=110_Ntop=17,"), ("N130", max(nt), "maximum (strata of N_top 16–20 of (110))", "facet=110_Ntop=16,")):
        add(i, v, "", f2(v), f2(v), R3_CSV, lineno(R3_CSV, "gen," + pat), "", p3 + lab + f" ({v:.6f}).", "2 decimals")
    add("N131", allf, "", f2(allf), f2(allf), R3_CSV, lineno(R3_CSV, "gen,all_facets"), "", p3 + f"Stratum pooling all facets (n=2,891, ρ={allf:.6f}).", "2 decimals")

    # --- dipole sensitivity (N161–N166) and coarse-stage seed replication (N167–N178) ---
    dj = json.load(open(DIPJ))
    assert dj["all_converged"] is True

    def dip_line(st, key):
        """Line number of key in the top-level st block (not the same-named block inside structures)."""
        l0 = lineno(DIPJ, '"all_converged"')
        return lineno(DIPJ, f'"{key}":', after=lineno(DIPJ, f'"{st}": {{', after=l0))

    pdip = ("3×3 Pt(110), 63 atoms (the ideal (1×3) has 54 atoms). Re-relaxation with the dipole correction (LDIPOL = .TRUE., IDIPOL = 3, z of DIPOL at the center of the clean slab, 0.474191). "
            "Δγ(dip) is relative to the clean slab with the correction, and Δγ(nodip) is the value without the correction (already computed by dgamma_dipole.py; E_ref is not mixed). run: runs/20261112_pt110-3x3-dipole-sensitivity (all_converged=true).")
    for i, st, key, val_chk, lab in (
        ("N161", "gen_23", "dgamma_dip_Jm2", -0.059251693340288125, "Δγ with the correction of gen_23, the most stable generated structure"),
        ("N162", "ideal_1x3", "dgamma_dip_Jm2", -0.0527079619536938, "Δγ with the correction of the ideal (1×3)"),
        ("N163", "gen_23", "dgamma_nodip_Jm2", -0.05924956243441811, "Δγ without the correction of gen_23"),
        ("N164", "ideal_1x3", "dgamma_nodip_Jm2", -0.05271476207377718, "Δγ without the correction of the ideal (1×3)"),
    ):
        v = dj[st][key]
        assert abs(v - val_chk) < 1e-12, (i, v)
        t = f5(v) + " J/m²"
        add(i, v, "J/m²", t, t, DIPJ, dip_line(st, key), "", pdip + lab + ".", "5 decimals")
    for i, st, val_chk, lab in (
        ("N165", "gen_23", -2.1309058700139105e-06, "gen_23: with correction − without correction"),
        ("N166", "ideal_1x3", 6.80012008337505e-06, "ideal (1×3): with correction − without correction"),
    ):
        v = dj[st]["diff_dip_minus_nodip_Jm2"]
        assert abs(v - val_chk) < 1e-12, (i, v)
        assert abs(v - (dj[st]["dgamma_dip_Jm2"] - dj[st]["dgamma_nodip_Jm2"])) < 1e-12
        t = sci2(v, -6) + " J/m²"
        add(i, v, "J/m²", t, t, DIPJ, dip_line(st, "diff_dip_minus_nodip_Jm2"), "", pdip + lab + " (two digits smaller than the 4-digit display 1×10⁻⁴ of Table 1).", "2 significant digits")

    seedrep_pop = ("Coarse stage (fragment EPA condition, 3×3): of the 2 additional models trained on the same data with only the training seed changed, the gate judgment of the model with training seed {sd} (r1; V, F1 and F2 all PASS, "
                   "values_are_reference_only_because_V_not_PASS=false). 15 targets × 128 = 1,920 requests. run: runs/20261111_coarse-epa-trainseed-rep.")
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
    ids = {  # (ID, seed, block, key, text_en, text, denominator, description, rounding)
        "N167": ("1001", "F1", "m", "15/15", "15/15", "15 targets", "Number m of targets for which the majority is settled (the Wilson 95% lower bound of some facet exceeds 1/2)."),
        "N168": ("1002", "F1", "m", "15/15", "15/15", "15 targets", "Number m of targets for which the majority is settled (the Wilson 95% lower bound of some facet exceeds 1/2)."),
        "N169": ("1001", "F1", "majority_min_count", "116 of 128", "116 of 128", "128", "Number in the majority at the target with the smallest majority count (-5.0 eV/atom)."),
        "N170": ("1002", "F1", "majority_min_count", "97 of 128", "97 of 128", "128", "Number in the majority at the target with the smallest majority count (-5.0 eV/atom)."),
        "N171": ("1001", "F2", "k2", "25 of 1920 requests", "25 of 1920 requests", "1,920 requests", "k2 of F2 (number of structures that have a γ lower than the clean surface on the MLIP and do not match the training data; MLIP value)."),
        "N172": ("1002", "F2", "k2", "16 of 1920 requests", "16 of 1920 requests", "1,920 requests", "k2 of F2 (number of structures that have a γ lower than the clean surface on the MLIP and do not match the training data; MLIP value)."),
        "N173": ("1001", "F2", "k2_strong", "21 with MLIP Δγ < −0.05 J/m²", "21 with MLIP Δγ < −0.05 J/m²", "the 25 of k2", "k2_strong of F2 (those of k2 with MLIP Δγ < −0.05 J/m²)."),
        "N174": ("1002", "F2", "k2_strong", "13 with MLIP Δγ < −0.05 J/m²", "13 with MLIP Δγ < −0.05 J/m²", "the 16 of k2", "k2_strong of F2 (those of k2 with MLIP Δγ < −0.05 J/m²)."),
        "N175": ("1001", "F2", "k2_types", "6 distinct types", "6 distinct types", "the 25 of k2", "Number of structure types among the k2 structures of F2."),
        "N176": ("1002", "F2", "k2_types", "5 distinct types", "5 distinct types", "the 16 of k2", "Number of structure types among the k2 structures of F2."),
    }
    for i, (sd, blk, key, ten, tja, den, lab) in ids.items():
        gp, g = gates[sd]
        add(i, g[blk][key], "", tja, ten, gp, json_line(gp, blk, key), den, seedrep_pop.format(sd=sd) + lab, "integer")

    rows = []
    for ln, l in enumerate(read_lines(SEEDREP_MD), 1):
        m = re.match(r"^\|\s*([123])\s*\|\s*(gen_\d+)\s*\|[^|]*\|[^|]*\|[^|]*\|\s*(-?\d+\.\d+)\s*\|[^|]*\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*$", l)
        if m:
            rows.append((ln, m.group(2), float(m.group(3)), m.group(4), m.group(5)))
    assert len(rows) == 6, rows
    assert all(r[3] == "\u53ce\u675f" and r[4] == "STABLE" for r in rows), rows
    pdf = ("The DFT relaxation of the 3 structures with the lowest MLIP Δγ (6 in total) for each of the 2 additional models (training seeds 1001 and 1002) (description only; not used for pass/fail). "
           "No structure matching was done for identity with the production structures. Source: " + SEEDREP_MD + " (Δγ_DFT column and judgment-band column; b_DFT = ±0.01 J/m²).")
    dmax = max(r[2] for r in rows)
    dmin = min(r[2] for r in rows)
    assert dmax == -0.0333 and dmin == -0.0592, (dmax, dmin)
    add("N177", len(rows), "", "all six", "all six", SEEDREP_MD, rows[0][0], "6",
        pdf + "Number of rows whose judgment-band column is STABLE (3 rows of ts1001 and 3 rows of ts1002, all converged).", "integer")
    lmax = [r[0] for r in rows if r[2] == dmax][0]
    add("N178", dmax, "J/m²", f"{MINUS}0.059 to {MINUS}0.033 J/m²", f"{MINUS}0.059 to {MINUS}0.033 J/m²", SEEDREP_MD, lmax, "6",
        pdf + f"value is the maximum of the Δγ_DFT column, {dmax} (line {lmax}); the minimum is {dmin} (line {[r[0] for r in rows if r[2] == dmin][0]}, the 2 rank-1 structures of ts1001 and ts1002).", "3 decimals")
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
        return f"source is not in path:Lnn form {src}"
    p, n = m.group(1), int(m.group(2))
    if not os.path.isfile(p):
        return f"file does not exist {p}"
    nl = len(read_lines(p)) if not p.endswith("enum_keys_post.csv") else sum(1 for _ in open(p, encoding="utf-8"))
    if n < 1 or n > nl + 1:
        return f"line {n} does not exist ({p} has {nl} lines)"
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

    # --- fixed expected values of AC-4. Sources: the primary table of r1_summary.md and dgamma_1x3.json ---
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

    # --- comparison of the ledger with the sources ---
    for d in spec:
        i = d["id"]
        n = nums.get(i)
        if n is None:
            chk(f"{i} is in numbers.yaml", False, "missing")
            continue
        okv = (abs(float(n["value"]) - float(d["value"])) <= 1e-12 * max(1.0, abs(float(d["value"])))) if isinstance(d["value"], (int, float)) else (n["value"] == d["value"])
        chk(f"{i} value ledger==source ({d['value']})", okv, f"ledger {n['value']!r} != source {d['value']!r}")
        chk(f"{i} text_en ledger==source ({d['text_en']})", str(n.get("text_en")) == d["text_en"], f"ledger {n.get('text_en')!r} != source {d['text_en']!r}")
        chk(f"{i} text ledger==source ({d['text']})", str(n.get("text")) == d["text"], f"ledger {n.get('text')!r} != source {d['text']!r}")
        chk(f"{i} source ledger==source", str(n.get("source")) == d["source"], f"ledger {n.get('source')!r} != source {d['source']!r}")
        msg = check_source_line(d["source"])
        chk(f"{i} source line exists", msg is None, msg or "")

    # --- whether the revisions of existing IDs (M7, M9, M14, M15, M19) are in the ledger ---
    rev = {
        "N12": ("text_en", "1,014 structures (810 used for parameter updates, 102 for validation, 102 for testing)"),
        "N40": ("text_en", "1.8949 J m⁻²"),
        "N30": ("text_en", f"{MINUS}0.1505 J m⁻²"),
        "N57": ("text_en", "10 per level"),
        "N44": ("text_en", "1,920 structures (15 target fragment EPA values \u00d7 128)"),
        "N60": ("text_en", "4 structures (maximum displacement > 1 \u00c5; in all four \u0394\u03b3_DFT is lower than the MLIP \u0394\u03b3)"),
    }
    for i, (k, v) in rev.items():
        chk(f"{i}.{k} revised", str(nums[i].get(k)) == v, f"{nums[i].get(k)!r} != {v!r}")
    chk("N35 has status: retired", str(nums["N35"].get("status")) == "retired")
    # recheck of the population: breakdown of N12 810+102+102, value of N40, value of N30
    chk("N12 breakdown 810+102+102 == 1014", 810 + 102 + 102 == int(nums["N12"]["value"]))
    chk("N40 value == 1.8949", float(nums["N40"]["value"]) == 1.8949)
    print("RESULT: n77_audit " + ("FAIL (" + ", ".join(fails[:20]) + (" ..." if len(fails) > 20 else "") + ")" if fails else "PASS (%d ids)" % len(spec)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
