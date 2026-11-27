"""r1_seed_paired.py -- R1: seed-wise paired comparison. Run: ulimit -v 4000000; timeout 600 /usr/bin/python3 r1_seed_paired.py
Output: results/r1_seed_paired.csv, r1_summary.json, r1_summary.md
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

KS = (3, 4)


def main():
    csv_rows = []
    summ = {"10seed": {}, "explore": {}, "trainseed": {}}

    # 1-2. 10-seed sample (primary)
    rows10 = c.load_10seed()
    for k in KS:
        for tier in c.STRATA:
            tab = c.seed_table(rows10, k, tier)
            for t in tab:
                csv_rows.append(["10seed", 42, t["seed"], k, tier, t["x_c"], t["n_c"], t["x_u"], t["n_u"], repr(t["d_s"])])
            s = c.summarize_ds(tab, boot=True)
            s["per_seed"] = tab
            summ["10seed"]["k%d_%s" % (k, tier)] = s

    # 3. exploration sample (training seed 42 x generation seeds 42, 43, 44; no bootstrap is produced)
    rowsx = c.load_explore()
    for k in KS:
        for tier in c.STRATA:
            tab = c.seed_table(rowsx, k, tier)
            for t in tab:
                csv_rows.append(["explore", 42, t["seed"], k, tier, t["x_c"], t["n_c"], t["x_u"], t["n_u"], repr(t["d_s"])])
            s = c.summarize_ds(tab, boot=False)
            s["per_seed"] = tab
            summ["explore"]["k%d_%s" % (k, tier)] = s

    # 4. training seeds 43/44 (one generation seed 42 each; k=1..4 x stratum all; not pooled)
    for ts in (43, 44):
        rows = c.load_trainseed(ts)
        for k in (1, 2, 3, 4):
            tab = c.seed_table(rows, k, "all")
            t = tab[0]
            csv_rows.append(["trainseed", ts, t["seed"], k, "all", t["x_c"], t["n_c"], t["x_u"], t["n_u"], repr(t["d_s"])])
            d, lo, hi = c.newcombe_diff(t["x_c"], t["n_c"], t["x_u"], t["n_u"])
            nb = sum(1 for r in c.arm_rows(rows, "L%d" % k) if r["broken_post"])
            summ["trainseed"]["ts%d_k%d_all" % (ts, k)] = dict(
                train_seed=ts, gen_seed=t["seed"], k=k, x_c=t["x_c"], n_c=t["n_c"], x_u=t["x_u"], n_u=t["n_u"],
                d=d, lo=lo, hi=hi, n_c_broken_post=nb)

    c.write_csv(c.RES + "/r1_seed_paired.csv",
                ["sample_set", "train_seed", "gen_seed", "k", "tier", "x_c", "n_c", "x_u", "n_u", "d_s"], csv_rows)
    json.dump(summ, open(c.RES + "/r1_summary.json", "w"), indent=1, ensure_ascii=False)

    # md
    L = []
    L.append("# R1 seed-wise paired comparison")
    L.append("")
    L.append("- Source: 10-seed sample %s/results/eval_samples.csv (training seed 42, generation seeds 45-54, arms L3/L4/U with 128 each)" % c.CONF)
    L.append("- hit = [broken_post false] ∧ |gamma_post − t_k| ≤ 0.10 (v105_gate.py:9). The denominator is the number of rows of the arm (exclusions count as misses). t_3=%.6f, t_4=%.6f (%s)" % (c.TARGETS[3], c.TARGETS[4], c.TARGETS_JSON))
    L.append("- Strata: all = all in window / NT = hit∧{val,test,enum_other,novel} / NT_noval = hit∧{test,enum_other,novel} / outside_enum = hit∧novel")
    L.append("- d_s = x_c/n_c − x_u/n_u (x_c: number of hit_h in arm L_k; x_u: number of hit_h of arm U judged at t_k)")
    L.append("- cluster bootstrap: resample the 10 seed indices with replacement and take mean(d_s). random.Random(%d) (recreated for each pair), B=10000, percentiles 2.5/97.5 (linear interpolation)" % c.BOOT_SEED)
    L.append("- pooled Newcombe 95%: import v105_gate.newcombe_diff (x/n pooled over the 10 seeds)")
    L.append("")
    L.append("## 10-seed sample (primary)")
    L.append("")
    L.append("| k | stratum | L_k x/n | U@t_k x/n | pooled difference [Newcombe 95%] | mean(d_s) | cluster bootstrap 95% | median(d_s) | #(d_s>0) | #(d_s<0) | #(d_s=0) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in KS:
        for tier in c.STRATA:
            s = summ["10seed"]["k%d_%s" % (k, tier)]
            L.append("| %d | %s | %d/%d | %d/%d | %+.4f [%+.4f, %+.4f] | %+.4f | [%+.4f, %+.4f] | %+.4f | %d | %d | %d |" % (
                k, tier, s["pooled_xc"], s["pooled_nc"], s["pooled_xu"], s["pooled_nu"],
                s["pooled_d"], s["pooled_lo"], s["pooled_hi"], s["mean_ds"], s["boot_lo"], s["boot_hi"],
                s["median_ds"], s["n_pos"], s["n_neg"], s["n_zero"]))
    L.append("")
    L.append("### Per seed (10-seed sample, x_c/n_c vs x_u/n_u)")
    L.append("")
    for k in KS:
        for tier in c.STRATA:
            s = summ["10seed"]["k%d_%s" % (k, tier)]
            L.append("- k=%d %s: " % (k, tier) + ", ".join("s%d: %d/%d vs %d/%d (%+.4f)" % (t["seed"], t["x_c"], t["n_c"], t["x_u"], t["n_u"], t["d_s"]) for t in s["per_seed"]))
    L.append("")
    L.append("## Discovery sample (training seed 42 × generation seeds 42, 43, 44; no bootstrap)")
    L.append("")
    L.append("- Source: %s/results/eval_samples.csv (generation seed 42), %s/gen_s43/results/eval_samples.csv, %s/gen_s44/results/eval_samples.csv. 128 each for L_k, 64 each for U" % (c.EV, c.RB, c.RB))
    L.append("")
    L.append("| k | stratum | L_k x/n | U@t_k x/n | pooled difference [Newcombe 95%] | mean(d_s) | median(d_s) | #(d_s>0) | #(d_s<0) | #(d_s=0) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for k in KS:
        for tier in c.STRATA:
            s = summ["explore"]["k%d_%s" % (k, tier)]
            L.append("| %d | %s | %d/%d | %d/%d | %+.4f [%+.4f, %+.4f] | %+.4f | %+.4f | %d | %d | %d |" % (
                k, tier, s["pooled_xc"], s["pooled_nc"], s["pooled_xu"], s["pooled_nu"],
                s["pooled_d"], s["pooled_lo"], s["pooled_hi"], s["mean_ds"], s["median_ds"], s["n_pos"], s["n_neg"], s["n_zero"]))
    L.append("")
    L.append("### Per generation seed (discovery sample)")
    L.append("")
    for k in KS:
        for tier in c.STRATA:
            s = summ["explore"]["k%d_%s" % (k, tier)]
            L.append("- k=%d %s: " % (k, tier) + ", ".join("gen_s%d: %d/%d vs %d/%d (%+.4f)" % (t["seed"], t["x_c"], t["n_c"], t["x_u"], t["n_u"], t["d_s"]) for t in s["per_seed"]))
    L.append("")
    L.append("## Training seeds 43/44 (one generation seed 42 each; stratum all; not pooled)")
    L.append("")
    L.append("- Source: %s/gen_m43/results/eval_samples.csv, %s/gen_m44/results/eval_samples.csv. 128 rows each for L, 64 rows for U" % (c.RB, c.RB))
    L.append("")
    L.append("| training seed | k | L_k x/n | U@t_k x/n | difference [Newcombe 95%] | number of rows with broken_post true in n_c |")
    L.append("|---|---|---|---|---|---|")
    for ts in (43, 44):
        for k in (1, 2, 3, 4):
            s = summ["trainseed"]["ts%d_k%d_all" % (ts, k)]
            L.append("| %d | %d | %d/%d | %d/%d | %+.4f [%+.4f, %+.4f] | %d |" % (ts, k, s["x_c"], s["n_c"], s["x_u"], s["n_u"], s["d"], s["lo"], s["hi"], s["n_c_broken_post"]))
    L.append("")
    L.append("- Note: for training seed 43, L4 has 1 row with broken_post true out of 128 rows (see r6_checks.md). The denominator is fixed at 128 rows and that row counts as a miss (same as v105_gate.py:9)")
    open(c.RES + "/r1_summary.md", "w").write("\n".join(L) + "\n")
    print("r1 done: rows(csv)=%d" % len(csv_rows))


if __name__ == "__main__":
    main()
