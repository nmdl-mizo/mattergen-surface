"""r1_seed_paired.py — 設計図129 §3 A-1（R1: seed 単位の対比較）。実行: ulimit -v 4000000; timeout 600 /usr/bin/python3 r1_seed_paired.py
出力: results/r1_seed_paired.csv, r1_summary.json, r1_summary.md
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

    # 1-2. 10 seed 標本（primary）
    rows10 = c.load_10seed()
    for k in KS:
        for tier in c.STRATA:
            tab = c.seed_table(rows10, k, tier)
            for t in tab:
                csv_rows.append(["10seed", 42, t["seed"], k, tier, t["x_c"], t["n_c"], t["x_u"], t["n_u"], repr(t["d_s"])])
            s = c.summarize_ds(tab, boot=True)
            s["per_seed"] = tab
            summ["10seed"]["k%d_%s" % (k, tier)] = s

    # 3. 探索標本（学習 seed 42 × 生成 seed 42, 43, 44。bootstrap は出さない）
    rowsx = c.load_explore()
    for k in KS:
        for tier in c.STRATA:
            tab = c.seed_table(rowsx, k, tier)
            for t in tab:
                csv_rows.append(["explore", 42, t["seed"], k, tier, t["x_c"], t["n_c"], t["x_u"], t["n_u"], repr(t["d_s"])])
            s = c.summarize_ds(tab, boot=False)
            s["per_seed"] = tab
            summ["explore"]["k%d_%s" % (k, tier)] = s

    # 4. 学習 seed 43/44（生成 seed 42 が 1 本ずつ。k=1..4 × 階層 all。合算しない）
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
    L.append("# R1 seed 単位の対比較（設計図129 A-1）")
    L.append("")
    L.append("- 出典: 10 seed 標本 %s/results/eval_samples.csv（学習 seed 42、生成 seed 45-54、腕 L3/L4/U 各 128）" % c.CONF)
    L.append("- hit = [broken_post 偽] ∧ |gamma_post − t_k| ≤ 0.10（v105_gate.py:9）。分母は腕の行数（除外は miss）。t_3=%.6f, t_4=%.6f（%s）" % (c.TARGETS[3], c.TARGETS[4], c.TARGETS_JSON))
    L.append("- 階層: all=窓内全体 / NT=hit∧{val,test,enum_other,novel} / NT_noval=hit∧{test,enum_other,novel} / outside_enum=hit∧novel")
    L.append("- d_s = x_c/n_c − x_u/n_u（x_c: 腕 L_k の hit_h 件数、x_u: 腕 U を t_k で判定した hit_h 件数）")
    L.append("- cluster bootstrap: seed の添字 10 個を復元抽出し mean(d_s)。random.Random(%d)（組ごとに作り直し）、B=10000、パーセンタイル 2.5/97.5（線形補間）" % c.BOOT_SEED)
    L.append("- pooled Newcombe 95%: v105_gate.newcombe_diff を import（10 seed 合算の x/n）")
    L.append("")
    L.append("## 10 seed 標本（primary）")
    L.append("")
    L.append("| k | 階層 | L_k x/n | U@t_k x/n | pooled 差 [Newcombe 95%] | mean(d_s) | cluster bootstrap 95% | median(d_s) | #(d_s>0) | #(d_s<0) | #(d_s=0) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in KS:
        for tier in c.STRATA:
            s = summ["10seed"]["k%d_%s" % (k, tier)]
            L.append("| %d | %s | %d/%d | %d/%d | %+.4f [%+.4f, %+.4f] | %+.4f | [%+.4f, %+.4f] | %+.4f | %d | %d | %d |" % (
                k, tier, s["pooled_xc"], s["pooled_nc"], s["pooled_xu"], s["pooled_nu"],
                s["pooled_d"], s["pooled_lo"], s["pooled_hi"], s["mean_ds"], s["boot_lo"], s["boot_hi"],
                s["median_ds"], s["n_pos"], s["n_neg"], s["n_zero"]))
    L.append("")
    L.append("### seed 別（10 seed 標本、x_c/n_c 対 x_u/n_u）")
    L.append("")
    for k in KS:
        for tier in c.STRATA:
            s = summ["10seed"]["k%d_%s" % (k, tier)]
            L.append("- k=%d %s: " % (k, tier) + "、".join("s%d: %d/%d 対 %d/%d (%+.4f)" % (t["seed"], t["x_c"], t["n_c"], t["x_u"], t["n_u"], t["d_s"]) for t in s["per_seed"]))
    L.append("")
    L.append("## 探索標本（学習 seed 42 × 生成 seed 42・43・44。bootstrap なし）")
    L.append("")
    L.append("- 出典: %s/results/eval_samples.csv（生成 seed 42）、%s/gen_s43/results/eval_samples.csv、%s/gen_s44/results/eval_samples.csv。L_k 各 128、U 各 64" % (c.EV, c.RB, c.RB))
    L.append("")
    L.append("| k | 階層 | L_k x/n | U@t_k x/n | pooled 差 [Newcombe 95%] | mean(d_s) | median(d_s) | #(d_s>0) | #(d_s<0) | #(d_s=0) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for k in KS:
        for tier in c.STRATA:
            s = summ["explore"]["k%d_%s" % (k, tier)]
            L.append("| %d | %s | %d/%d | %d/%d | %+.4f [%+.4f, %+.4f] | %+.4f | %+.4f | %d | %d | %d |" % (
                k, tier, s["pooled_xc"], s["pooled_nc"], s["pooled_xu"], s["pooled_nu"],
                s["pooled_d"], s["pooled_lo"], s["pooled_hi"], s["mean_ds"], s["median_ds"], s["n_pos"], s["n_neg"], s["n_zero"]))
    L.append("")
    L.append("### 生成 seed 別（探索標本）")
    L.append("")
    for k in KS:
        for tier in c.STRATA:
            s = summ["explore"]["k%d_%s" % (k, tier)]
            L.append("- k=%d %s: " % (k, tier) + "、".join("gen_s%d: %d/%d 対 %d/%d (%+.4f)" % (t["seed"], t["x_c"], t["n_c"], t["x_u"], t["n_u"], t["d_s"]) for t in s["per_seed"]))
    L.append("")
    L.append("## 学習 seed 43/44（生成 seed 42 が各 1 本。階層 all。合算しない）")
    L.append("")
    L.append("- 出典: %s/gen_m43/results/eval_samples.csv、%s/gen_m44/results/eval_samples.csv。L 各 128 行、U 64 行" % (c.RB, c.RB))
    L.append("")
    L.append("| 学習 seed | k | L_k x/n | U@t_k x/n | 差 [Newcombe 95%] | n_c 内の broken_post 真の行数 |")
    L.append("|---|---|---|---|---|---|")
    for ts in (43, 44):
        for k in (1, 2, 3, 4):
            s = summ["trainseed"]["ts%d_k%d_all" % (ts, k)]
            L.append("| %d | %d | %d/%d | %d/%d | %+.4f [%+.4f, %+.4f] | %d |" % (ts, k, s["x_c"], s["n_c"], s["x_u"], s["n_u"], s["d"], s["lo"], s["hi"], s["n_c_broken_post"]))
    L.append("")
    L.append("- 注記: 学習 seed 43 の L4 は行数 128 のうち broken_post 真が 1 行（r6_checks.md 参照）。分母は行数 128 に固定し、その行は miss に数える（v105_gate.py:9 と同じ）")
    open(c.RES + "/r1_summary.md", "w").write("\n".join(L) + "\n")
    print("r1 done: rows(csv)=%d" % len(csv_rows))


if __name__ == "__main__":
    main()
