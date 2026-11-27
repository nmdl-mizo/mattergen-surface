"""r6_novelty_tiers.py -- R6: the 6 novelty tiers and the checklist items.
Run: ulimit -v 4000000; timeout 600 /usr/bin/python3 r6_novelty_tiers.py
Output: results/r6_novelty_tiers.csv, results/r6_checks.md (the recomputation of N9 imports and uses scratch/n09_fisher_recompute.py of the manuscript directory)

For the evidence lines of the document search (item 3), it is checked at run time that "the line contains the expected substring" (ValueError otherwise).
The search range is a grep over ${PROJECT_ROOT}/fcc-surface/docs/ and ${PROJECT_ROOT}/fcc-surface/runs/ as planned.
"""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

TIERS = ("train", "val", "test", "enum_other", "novel", "unassignable", "multi_split", "broken")
N09 = c.FS + "/paper/jjap-pt-surface/scratch/n09_fisher_recompute.py"


def summ(vals):
    v = sorted(x for x in vals if x is not None)
    n = len(v)
    if n == 0:
        return "n=0"
    med = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
    return "n=%d min %.4f median %.4f mean %.4f max %.4f" % (n, v[0], med, sum(v) / n, v[-1])


def cite(path, line, must):
    """Check that the substring `must` really exists on line `line` of `path`, and return '`path:line`'."""
    txt = open(path).read().split("\n")[line - 1]
    if must not in txt:
        raise ValueError("expected string not found on the cited line: %s:%d  expected %r  actual %r" % (path, line, must, txt[:120]))
    return "`%s:%d`" % (path, line)


def main():
    rows10 = c.load_10seed()
    rowsx = c.load_eval(c.EV + "/results/eval_samples.csv", gen_seed=42)
    out = []
    md = []
    for name, rows in (("10seed(gen45-54)", rows10), ("explore(gen42)", rowsx)):
        arms = sorted({r["arm"] for r in rows})
        tot = {t: 0 for t in TIERS}
        for arm in arms:
            rs = c.arm_rows(rows, arm)
            cnt = {t: 0 for t in TIERS}
            for r in rs:
                cnt[c.TIER(r)] += 1
            for t in TIERS:
                out.append([name, arm, t, cnt[t], len(rs)])
                tot[t] += cnt[t]
            md.append("| %s | %s | %d | " % (name, arm, len(rs)) + " | ".join(str(cnt[t]) for t in TIERS) + " |")
        md.append("| %s | all arms | %d | " % (name, len(rows)) + " | ".join(str(tot[t]) for t in TIERS) + " |")
        for t in TIERS:
            out.append([name, "ALL", t, tot[t], len(rows)])
    c.write_csv(c.RES + "/r6_novelty_tiers.csv", ["sample_set", "arm", "tier", "count", "n_arm"], out)

    L = ["# R6 Novelty tiers and checklist items", "",
         "## 1. Count table: arm x TIER", "",
         "- 10-seed sample: `%s/results/eval_samples.csv` (3,840 rows). Exploration sample (generation seed 42): `%s/results/eval_samples.csv` (576 rows)" % (c.CONF, c.EV),
         "- TIER is the value of match_split. Rows with broken_post true have an empty match_split and are counted in the 'broken' column (0 rows in this table)",
         "", "| sample | arm | n | " + " | ".join(TIERS) + " |", "|---|---|---|" + "---|" * len(TIERS)] + md

    # 40 unassignable (generation seed 42)
    un = [r for r in rowsx if c.TIER(r) == "unassignable"]
    rest = [r for r in rowsx if c.TIER(r) != "unassignable"]
    L += ["", "### Unassignable (unassignable): %d (generation seed 42 sample, match_split of %s/results/eval_samples.csv)" % (len(un), c.EV), "",
          "- by arm: " + ", ".join("%s: %d" % (a, sum(1 for r in un if r["arm"] == a)) for a in sorted({r["arm"] for r in rowsx})),
          "- broken_post true: %d / %d" % (sum(1 for r in un if r["broken_post"]), len(un)),
          "- min_dist_post (Å): " + summ([r["min_dist_post"] for r in un]),
          "- max_disp_relax (Å): " + summ([r["max_disp_relax"] for r in un]),
          "- n_unmatched_post: " + summ([float(r["n_unmatched_post"]) for r in un]),
          "- distribution (value of n_unmatched_post: count): " + ", ".join("%d: %d" % (v, sum(1 for r in un if r["n_unmatched_post"] == v)) for v in sorted({r["n_unmatched_post"] for r in un})),
          "", "For reference (the %d other than unassignable):" % len(rest), "",
          "- broken_post true: %d / %d" % (sum(1 for r in rest if r["broken_post"]), len(rest)),
          "- min_dist_post (Å): " + summ([r["min_dist_post"] for r in rest]),
          "- max_disp_relax (Å): " + summ([r["max_disp_relax"] for r in rest]),
          "- n_unmatched_post: " + summ([float(r["n_unmatched_post"]) for r in rest])]

    # 2. n=127 of L4 for training seed 43
    m43 = c.load_trainseed(43)
    L4 = c.arm_rows(m43, "L4")
    br = [r for r in L4 if r["broken_post"]]
    L += ["", "## 2. Why L4 of training seed 43 has n=127", "",
          "- Input: `%s/gen_m43/results/eval_samples.csv`. L4 has %d rows, %d rows with broken_post true and %d with broken_post false" % (c.RB, len(L4), len(br), len(L4) - len(br)),
          "- In `%s/gen_m43/results/estimates.json`, :53 (L4.n), :110, :164, :197 (pre.n) and :202 (post.n) are n=127" % c.RB]
    for r in br:
        inwin = (r["gamma_post"] is not None) and abs(r["gamma_post"] - c.TARGETS[4]) <= c.HIT_A
        L.append("- Row with broken_post true: arm=%s i=%d N=%s broken_pre=%s(%s) broken_post=%s gamma_pre=%.4f gamma_post=%.4f min_dist_pre=%.4f min_dist_post=%.4f max_disp_relax=%.4f key_post=%s n_unmatched_post=%s match_split=%r. "
                 "|gamma_post − t_4| = %.4f (in-window judgment if broken were ignored: %s)" % (
                     r["arm"], r["i"], r["N"], r["broken_pre"], r["broken_pre_reason"], r["broken_post"], float(r["gamma_pre"]), r["gamma_post"],
                     float(r["min_dist_pre"]), r["min_dist_post"], r["max_disp_relax"], r["key_post"], r["n_unmatched_post"], r["match_split"],
                     abs(r["gamma_post"] - c.TARGETS[4]), "in window" if inwin else "outside window"))
    other = [(r["arm"], r["i"]) for r in m43 if r["broken_post"] and r["arm"] != "L4"]
    L.append("- broken_post true in other arms of gen_m43: %d%s" % (len(other), "" if not other else " " + str(other)))
    L.append("- In this analysis the denominator is fixed at 128 rows and this one row counts as a miss (same convention as v105_gate.py:9)")

    # 3. document search
    d = c.FS + "/docs/"
    r_ = c.FS + "/runs/"
    L += ["", "## 3. Document search (grep range: only `%sdocs/` and `%sruns/`)" % (c.FS + "/", c.FS + "/"), ""]
    L += ["### (i) Origin of b_DFT=0.01 J/m²", "",
          "- Definition: " + cite(d + "model-specs/pt3facet-epasurf-trainseed.md", 87, "b_DFT = max(0.01, 3·ε_DFT)") + " and " + cite(d + "model-specs/pt3facet-epasurf-trainseed.yaml", 294, "b_DFT = max(0.01, 3·ε_DFT)")
          + ". 'The band is not a fixed ±0.01 J/m² but b_DFT = max(0.01, 3·ε_DFT)'; ε_DFT is a pre-registered formula built from the difference between k meshes (7×9×1 and 5×7×1) of clean_110 and the difference between 20³ and 16³ of the bulk μ. Approval: "
          + cite(d + "model-specs/pt3facet-epasurf-trainseed.md", 9, "2026-11-11T19:59:05"),
          "- There is no statement on this line of why 0.01 itself was set as the lower bound of the max (within the grep range no document was found that describes the derivation of 0.01)",
          "- Record of the same 0.01 being used in another line of work: " + cite(d + "design/31_g2-dft-arbitration-preregistration.md", 35, "0.01 J/m²") + " (the G2 arbitration for Ir. Confirmed = stable beyond −0.01, gray = within ±0.01. Both the system and the structures differ from this case)",
          "- Statements using 0.01 as the judgment band in the (1×3) comparison of 3×3: " + cite(d + "decisions/2026-11-11_jjap-additions-final-1x3-in-stm-out-and-manuscript-unhold.md", 12, "b_DFT=0.01")
          + ", " + cite(d + "autopilot/2026-11-10_night-report-appeal.md", 7, "\u5224\u5b9a\u5e2f 0.01 J/m²") + ", " + cite(d + "design/126_pt110_3x3_one_by_three_reference.md", 2, "b_DFT=0.01 \u306e\u5185\u5074") + " (in that plan, the only line mentioning \"b_DFT\" or \"0.01\" is this status line. It is a note on the result and does not write the derivation of 0.01)",
          "- Document recording a measured value of ε_DFT: not found within the grep range (`ε_DFT`, `eps_dft`). 0.0037 is a different quantity, the k-point sensitivity ε_k of the 2×4, N=52 system: " + cite(r_ + "20261006_pt110-n52-mr-dft/NOTE.md", 3, "ε_k = 0.0037"),
          "- Remark on the evaluation-document side: " + cite(d + "reviews/2026-11-12_chatgpt-reply2-evaluation-and-plan.md", 25, "b_DFT=0.01 \u306e\u6839\u62e0\u304c\u8a2d\u8a08\u56f3126 \u3068\u6c7a\u5b9a\u8a18\u9332\u306e\u4e2d\u306b\u898b\u5f53\u305f\u3089\u306a\u3044"), ""]
    L += ["### (ii) Record of why the settings differ between 3×3 (LASPH unspecified) and 2×4 (LASPH=.TRUE.)", "",
          "- Fact: the INCAR of 3×3 `%s/runs/20261110_pt110-3x3-1x3-reference/inputs/one_by_three/INCAR` has no lines for LASPH, LMAXMIX, AMIX, BMIX, ISYM (grep: 0 hits)" % c.FS,
          "- Fact: the INCAR of the 50 DFT structures of 2×4, `%s/dft/calc/s43_L1_0/INCAR`, has LASPH = .TRUE. (:5), LMAXMIX = 4 (:11), AMIX = 0.1 (:12), BMIX = 0.01 (:13), ISYM = 0 (:22)" % c.RB,
          "- Design record of the 3×3 side: " + cite(d + "design/126_pt110_3x3_one_by_three_reference.md", 5, "\u65e2\u5b58\u306e 3×3 \u7de9\u548c\uff08relax_trackg\uff09\u3068\u540c\u4e00\u306b\u3059\u308b") + ", " + cite(d + "design/126_pt110_3x3_one_by_three_reference.md", 33, "clean_110 \u3068\u540c\u3058 INCAR")
          + ". The source of the transcription is relax_trackg (under `${PROJECT_ROOT}/pt-surface-model-for-paper/11_dft/`, line 15 of that plan), which is outside the search range (docs/ and runs/)",
          "- Settings listed on the preregistration card of 3×3: the line of DFT settings in `%smodel-specs/pt3facet-epasurf-trainseed.md:86` has no word LASPH (grep: 0 hits)" % d,
          "- Design record of the 2×4 side: " + cite(d + "design/99_bulkfix_v3_robustness_2a_2e.md", 144, "genMR_relax") + " (the INCAR is identical to genMR_relax of 20261006_pt110-n52-mr-dft). "
          + cite(d + "design/80_pt110_n52_mr_dft_check.md", 19, "DFT \u8a2d\u5b9a\u306e\u6b63\u672c") + " (the canonical one is 20260924_p0-mr-yardstick/inputs/pt_pristine_2x3/INCAR), and that INCAR also has LASPH = .TRUE. (:5). "
          + cite(d + "design/80_pt110_n52_mr_dft_check.md", 41, "ISYM = 0") + " (ISYM=0 was added so as not to mix the effects of k and ISYM)",
          "- Examples of plans that wrote INCARs containing LASPH=.TRUE. (the reason for the setting is not written): " + cite(d + "design/31_g2-dft-arbitration-preregistration.md", 54, "LASPH=.TRUE.") + ", " + cite(d + "design/38_cell-robustness-dft.md", 392, "LASPH=.TRUE."),
          "- **No record stating why LASPH etc. were changed between 3×3 and 2×4 was found within the grep range**",
          "- Remark on the evaluation-document side: " + cite(d + "reviews/2026-11-12_jjap-external-audit-evaluation.md", 42, "LASPH\u30fbISYM\u30fbAMIX"), ""]
    L += ["### (iii) Route by which the enumeration 'four vacancies or four adatoms' in manuscript EN:68 was used for matching", "",
          "- Manuscript `%s/paper/jjap-pt-surface/manuscript_en.md:68` says '...both configurations contained in the full enumeration with four vacancies or four adatoms and configurations absent from every enumeration...'" % c.FS,
          "- Where the reference set enum_keys_post.csv for matching is built: " + cite(r_ + "20261002_bulkfix-v3-eval/scripts/e3_refs.py", 59, "enum_keys_post") + " (assign is applied to the converged structures of `SRC/relax/out_asym`, :60-71). SRC = " + cite(r_ + "20261002_bulkfix-v3-eval/scripts/e_common.py", 33, "20260929_bulkfix-p2-cell24"),
          "- Conditions of that enumeration: " + cite(r_ + "20260929_bulkfix-p2-cell24/NOTE.md", 2, "\u7a7a\u5b540\u301c3 x \u5438\u77400\u301c3") + ", count: " + cite(r_ + "20260929_bulkfix-p2-cell24/NOTE.md", 8, "3,857")
          + " (output vac3_ad3); no enumerated CIF has max_row_vac of 4: " + cite(r_ + "20260929_bulkfix-p2-cell24/NOTE.md", 41, "4 \u306f 0 \u4ef6"),
          "- Number of rows of enum_keys_post.csv (excluding the header) 3,857: `%s/results/enum_keys_post.csv` (wc -l = 3858)" % c.CONF,
          "- Usage in match_split: " + cite(d + "design/72_bulkfix-v3-eval-paired-4level.md", 66, "enum_other"),
          "- **No route by which an enumeration with 4 vacancies or 4 adatoms was used for matching was found within the grep range (patterns such as 'vacancies <= 4', 'adatoms <= 4', '4 vacancies'). The enumeration condition of enum_keys_post used for matching is 'vacancies 0-3 x adatoms 0-3' (3,857 structures)**", ""]
    L += ["### (iv) Record of using val for the checkpoint selection", "",
          "- " + cite(d + "model-specs/bulkfix-v3-pt110.md", 110, "\u691c\u8a3c\u30ed\u30b9\u304c\u6700\u826f\u306e\u30c1\u30a7\u30c3\u30af\u30dd\u30a4\u30f3\u30c8\uff08epoch 664\u3001loss_val=1.92\uff09") + " (the best-validation-loss ckpt is used for the production evaluation; the same line says it is decided before looking at the results)",
          "- " + cite(d + "model-specs/bulkfix-v3-pt110.md", 98, "v3 \u3067 epoch 664 \u3092\u9078\u3093\u3060\u306e\u3068\u540c\u3058\u898f\u5247") + " (the replicate model of training seed 43 also uses the ckpt with the smallest val)",
          "- " + cite(d + "design/99_bulkfix_v3_robustness_2a_2e.md", 72, "v3 \u3067 epoch 664 \u3092\u9078\u3093\u3060\u306e\u3068\u540c\u3058\u898f\u5247") + ", " + cite(d + "design/111_k1_zero_shot_4x8_cell.md", 14, "epoch=664-loss_val=1.92.ckpt")
          + ", " + cite(d + "design/105_v3_nontrain_hit_confirmation.md", 45, "epoch 664") + " (the ckpt used to generate the 10-seed sample)",
          "- Reference: the ckpt fixing of the v3a line is also best validation loss: " + cite(d + "design/93_v3a_ckpt_view_best_val.autopilot-draft.md", 1, "\u691c\u8a3c\u30ed\u30b9\u6700\u826f"), ""]

    # 4. N9
    spec = importlib.util.spec_from_file_location("n09", N09)
    n09 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(n09)
    right, left, ref = n09.fisher_tails(26, 1920, 26, 1024)[0], n09.fisher_tails(26, 1920, 26, 1024)[1], None
    line = open(n09.SRC_JSON).read().split("\n")[176]
    if '"fisher_one_sided_p"' not in line:
        raise ValueError("fisher_one_sided_p is not on json:177")
    ref = float(line.split(":")[1].strip().rstrip(","))
    ok4 = ("%.4f" % right) == "0.9923"
    L += ["## 4. Recomputation of N9 (Fisher one-sided)", "",
          "- Script: `%s` (sum of the hypergeometric distribution via math.comb; summed exactly with Fraction and converted to float at the end)" % N09,
          "- 2×2 table: conditional 26/1920, unconditional 26/1024 (denominator of N9 in `numbers.yaml`: \"26/1920 vs 26/1024 (requested)\")",
          "- Direction of the one-sided test: following the population of N9 in numbers.yaml, \"alternative hypothesis = the rate with condition is higher than without\", the right tail P(X_cond ≥ 26)",
          "- Recomputed value right tail = %.10f (4 digits %.4f). Left tail (reference, opposite direction) = %.10f" % (right, right, left),
          "- Original value `%s:177` fisher_one_sided_p = %.16f. Absolute difference %.3e" % (n09.SRC_JSON, ref, abs(ref - right)),
          "- Agreement with the expected value 0.99226 of the plan (4 digits 0.9923): %s. The value of N9 in numbers.yaml is 0.992 (3 decimals, `numbers.yaml:79`), and the value 0.99226 itself is not written in numbers.yaml (the population sentence has p=0.9922581)" % ("agree" if ok4 else "disagree")]
    open(c.RES + "/r6_checks.md", "w").write("\n".join(L) + "\n")
    print("r6 done: N9 right=%.10f ok4=%s unassignable(gen42)=%d" % (right, ok4, len(un)))


if __name__ == "__main__":
    main()
