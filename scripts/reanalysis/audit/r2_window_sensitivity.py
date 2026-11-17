"""r2_window_sensitivity.py — 設計図129 §3 A-2（R2: 窓幅の感度）。実行: ulimit -v 4000000; timeout 600 /usr/bin/python3 r2_window_sensitivity.py
10 seed 標本の k∈{3,4}・階層 all で、窓の半幅 a∈{0.05, 0.10, 0.15}。主の半幅 0.10 は変えない（感度解析）。
出力: results/r2_window_sensitivity.csv, .md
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
    L = ["# R2 窓幅の感度（設計図129 A-2）", "",
         "- 出典: %s/results/eval_samples.csv（10 seed 標本、学習 seed 42、生成 seed 45-54）。階層 all、hit = [broken_post 偽] ∧ |gamma_post − t_k| ≤ a" % c.CONF,
         "- 条件付き = 腕 L_k の窓内率、無条件 = 腕 U を t_k で判定した窓内率。分母は各 1280（10 seed × 128）",
         "- mean(d_s) と区間は A-1 と同じ cluster bootstrap（random.Random(%d)、B=10000、seed の添字を復元抽出、2.5/97.5 パーセンタイル）" % c.BOOT_SEED,
         "- a=0.10 の行は v105_gate.md の値（L3 284/1280 対 92/1280、L4 230/1280 対 19/1280）と一致しなければならない（AC-A2）", "",
         "| k | 半幅 a | 条件付き x/n | 無条件 x/n | mean(d_s) | cluster bootstrap 95% | #(d_s>0) | #(d_s<0) | #(d_s=0) |",
         "|---|---|---|---|---|---|---|---|---|"] + md
    open(c.RES + "/r2_window_sensitivity.md", "w").write("\n".join(L) + "\n")
    print("r2 done")


if __name__ == "__main__":
    main()
