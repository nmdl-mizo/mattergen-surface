"""r2_window_sensitivity.py -- R2: sensitivity to the window width. Run: ulimit -v 4000000; timeout 600 /usr/bin/python3 r2_window_sensitivity.py
For the 10-seed sample, k in {3,4}, stratum all, with window half-widths a in {0.05, 0.10, 0.15}. The primary half-width 0.10 is not changed (sensitivity analysis).
Output: results/r2_window_sensitivity.csv, .md
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

A_LIST = (0.05, 0.10, 0.15)
KS = (3, 4)


def main():
    rows = c.load_10seed()
    out = []
    md = []
    for k in KS:
        for a in A_LIST:
            tab = c.seed_table(rows, k, "all", a=a)
            s = c.summarize_ds(tab, boot=True)
            out.append([k, "%.2f" % a, s["pooled_xc"], s["pooled_nc"], s["pooled_xu"], s["pooled_nu"],
                        "%.6f" % (s["pooled_xc"] / s["pooled_nc"]), "%.6f" % (s["pooled_xu"] / s["pooled_nu"]),
                        "%.6f" % s["mean_ds"], "%.6f" % s["boot_lo"], "%.6f" % s["boot_hi"],
                        s["n_pos"], s["n_neg"], s["n_zero"]])
            md.append("| %d | %.2f | %d/%d (%.4f) | %d/%d (%.4f) | %+.4f | [%+.4f, %+.4f] | %d | %d | %d |" % (
                k, a, s["pooled_xc"], s["pooled_nc"], s["pooled_xc"] / s["pooled_nc"],
                s["pooled_xu"], s["pooled_nu"], s["pooled_xu"] / s["pooled_nu"],
                s["mean_ds"], s["boot_lo"], s["boot_hi"], s["n_pos"], s["n_neg"], s["n_zero"]))
    c.write_csv(c.RES + "/r2_window_sensitivity.csv",
                ["k", "a", "x_c", "n_c", "x_u", "n_u", "p_cond", "p_uncond", "mean_ds", "boot_lo", "boot_hi", "n_pos", "n_neg", "n_zero"], out)
    L = ["# R2 sensitivity to the window width", "",
         "- Source: %s/results/eval_samples.csv (10-seed sample, training seed 42, generation seeds 45-54). Stratum all, hit = [broken_post false] ∧ |gamma_post − t_k| ≤ a" % c.CONF,
         "- conditional = in-window rate of arm L_k; unconditional = in-window rate of arm U judged at t_k. The denominator is 1280 each (10 seeds x 128)",
         "- mean(d_s) and the interval use the same cluster bootstrap as R1 (random.Random(%d), B=10000, seed indices resampled with replacement, 2.5/97.5 percentiles)" % c.BOOT_SEED,
         "- The a=0.10 rows must agree with the values in v105_gate.md (L3 284/1280 vs 92/1280, L4 230/1280 vs 19/1280)", "",
         "| k | half-width a | conditional x/n | unconditional x/n | mean(d_s) | cluster bootstrap 95% | #(d_s>0) | #(d_s<0) | #(d_s=0) |",
         "|---|---|---|---|---|---|---|---|---|"] + md
    open(c.RES + "/r2_window_sensitivity.md", "w").write("\n".join(L) + "\n")
    print("r2 done")


if __name__ == "__main__":
    main()
