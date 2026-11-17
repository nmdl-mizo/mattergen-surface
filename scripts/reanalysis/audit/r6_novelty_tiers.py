"""r6_novelty_tiers.py — 設計図129 §3 A-6（R6: novelty の 6 区分と確認項目）。
実行: ulimit -v 4000000; timeout 600 /usr/bin/python3 r6_novelty_tiers.py
出力: results/r6_novelty_tiers.csv, results/r6_checks.md（N9 の再計算は paper/jjap-pt-surface/scratch/n09_fisher_recompute.py を import して使う）

文書探索（項目 3）の根拠行は、実行時に「その行に期待する部分文字列があるか」を検査する（無ければ ValueError）。
探索範囲は設計図どおり ${PROJECT_ROOT}/fcc-surface/docs/ と ${PROJECT_ROOT}/fcc-surface/runs/ の grep。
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
    return "n=%d 最小 %.4f 中央値 %.4f 平均 %.4f 最大 %.4f" % (n, v[0], med, sum(v) / n, v[-1])


def cite(path, line, must):
    """path の line 行目に部分文字列 must が実在することを検査して '`path:line`' を返す。"""
    txt = open(path).read().split("\n")[line - 1]
    if must not in txt:
        raise ValueError("引用行に期待文字列が無い: %s:%d  期待 %r  実際 %r" % (path, line, must, txt[:120]))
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
        md.append("| %s | 全腕 | %d | " % (name, len(rows)) + " | ".join(str(tot[t]) for t in TIERS) + " |")
        for t in TIERS:
            out.append([name, "ALL", t, tot[t], len(rows)])
    c.write_csv(c.RES + "/r6_novelty_tiers.csv", ["sample_set", "arm", "tier", "count", "n_arm"], out)

    L = ["# R6 novelty の区分と確認項目（設計図129 A-6）", "",
         "## 1. 腕 × TIER の件数表", "",
         "- 10 seed 標本: `%s/results/eval_samples.csv`（3,840 行）。探索標本（生成 seed 42）: `%s/results/eval_samples.csv`（576 行）" % (c.CONF, c.EV),
         "- TIER は match_split の値。broken_post 真の行は match_split が空のため 'broken' 列に数える（本表では 0 件）",
         "", "| 標本 | 腕 | n | " + " | ".join(TIERS) + " |", "|---|---|---|" + "---|" * len(TIERS)] + md

    # 割付不能 40 件（生成 seed 42）
    un = [r for r in rowsx if c.TIER(r) == "unassignable"]
    rest = [r for r in rowsx if c.TIER(r) != "unassignable"]
    L += ["", "### 割付不能（unassignable）%d 件（生成 seed 42 標本、%s/results/eval_samples.csv の match_split）" % (len(un), c.EV), "",
          "- 腕別: " + ", ".join("%s: %d" % (a, sum(1 for r in un if r["arm"] == a)) for a in sorted({r["arm"] for r in rowsx})),
          "- broken_post 真: %d / %d" % (sum(1 for r in un if r["broken_post"]), len(un)),
          "- min_dist_post（Å）: " + summ([r["min_dist_post"] for r in un]),
          "- max_disp_relax（Å）: " + summ([r["max_disp_relax"] for r in un]),
          "- n_unmatched_post: " + summ([float(r["n_unmatched_post"]) for r in un]),
          "- 分布（n_unmatched_post の値: 件数）: " + ", ".join("%d: %d" % (v, sum(1 for r in un if r["n_unmatched_post"] == v)) for v in sorted({r["n_unmatched_post"] for r in un})),
          "", "参考（割付不能以外の %d 件）:" % len(rest), "",
          "- broken_post 真: %d / %d" % (sum(1 for r in rest if r["broken_post"]), len(rest)),
          "- min_dist_post（Å）: " + summ([r["min_dist_post"] for r in rest]),
          "- max_disp_relax（Å）: " + summ([r["max_disp_relax"] for r in rest]),
          "- n_unmatched_post: " + summ([float(r["n_unmatched_post"]) for r in rest])]

    # 2. 学習 seed 43 の L4 の n=127
    m43 = c.load_trainseed(43)
    L4 = c.arm_rows(m43, "L4")
    br = [r for r in L4 if r["broken_post"]]
    L += ["", "## 2. 学習 seed 43 の L4 で n=127 になる理由", "",
          "- 入力: `%s/gen_m43/results/eval_samples.csv`。L4 の行数 %d、broken_post 真の行 %d 件、broken_post 偽 %d 件" % (c.RB, len(L4), len(br), len(L4) - len(br)),
          "- `%s/gen_m43/results/estimates.json` の :53（L4.n）・:110・:164・:197（pre.n）・:202（post.n）が n=127" % c.RB]
    for r in br:
        inwin = (r["gamma_post"] is not None) and abs(r["gamma_post"] - c.TARGETS[4]) <= c.HIT_A
        L.append("- broken_post 真の行: arm=%s i=%d N=%s broken_pre=%s(%s) broken_post=%s gamma_pre=%.4f gamma_post=%.4f min_dist_pre=%.4f min_dist_post=%.4f max_disp_relax=%.4f key_post=%s n_unmatched_post=%s match_split=%r。"
                 "|gamma_post − t_4| = %.4f（broken を外した場合の窓内判定: %s）" % (
                     r["arm"], r["i"], r["N"], r["broken_pre"], r["broken_pre_reason"], r["broken_post"], float(r["gamma_pre"]), r["gamma_post"],
                     float(r["min_dist_pre"]), r["min_dist_post"], r["max_disp_relax"], r["key_post"], r["n_unmatched_post"], r["match_split"],
                     abs(r["gamma_post"] - c.TARGETS[4]), "窓内" if inwin else "窓外"))
    other = [(r["arm"], r["i"]) for r in m43 if r["broken_post"] and r["arm"] != "L4"]
    L.append("- gen_m43 の他の腕で broken_post 真: %d 件%s" % (len(other), "" if not other else " " + str(other)))
    L.append("- 本分析では分母を行数 128 に固定し、この 1 行は miss に数える（v105_gate.py:9 と同じ規約）")

    # 3. 文書探索
    d = c.FS + "/docs/"
    r_ = c.FS + "/runs/"
    L += ["", "## 3. 文書探索（grep 範囲: `%sdocs/` と `%sruns/` のみ）" % (c.FS + "/", c.FS + "/"), ""]
    L += ["### (i) b_DFT=0.01 J/m² の出所", "",
          "- 定義: " + cite(d + "model-specs/pt3facet-epasurf-trainseed.md", 87, "b_DFT = max(0.01, 3·ε_DFT)") + " と " + cite(d + "model-specs/pt3facet-epasurf-trainseed.yaml", 294, "b_DFT = max(0.01, 3·ε_DFT)")
          + "。「帯は ±0.01 J/m² の固定ではなく b_DFT = max(0.01, 3·ε_DFT)」で、ε_DFT は clean_110 の k 点 (7×9×1 と 5×7×1) 差とバルク μ の 20³ と 16³ の差から作る事前登録の式。承認: "
          + cite(d + "model-specs/pt3facet-epasurf-trainseed.md", 9, "2026-11-11T19:59:05"),
          "- 0.01 そのものが max の下限値として置かれた理由の記述は、この行には無い（grep の範囲で、0.01 の導出を述べた文書は見つからない）",
          "- 同じ 0.01 が別系統で使われた記録: " + cite(d + "design/31_g2-dft-arbitration-preregistration.md", 35, "0.01 J/m²") + "（Ir の G2 裁定。確証=−0.01 を超えて安定、灰色=±0.01 以内。系も構造も本件と別）",
          "- 3×3 の (1×3) 比較で 0.01 を判定帯として使った記述: " + cite(d + "decisions/2026-11-11_jjap-additions-final-1x3-in-stm-out-and-manuscript-unhold.md", 12, "b_DFT=0.01")
          + "、" + cite(d + "autopilot/2026-11-10_night-report-appeal.md", 7, "判定帯 0.01 J/m²") + "、" + cite(d + "design/126_pt110_3x3_one_by_three_reference.md", 2, "b_DFT=0.01 の内側") + "（設計図126 で「b_DFT」「0.01」に触れる行はこの状態行 1 行のみ。結果の注記で、0.01 の導出は書かれていない）",
          "- ε_DFT の実測値を記録した文書: grep（`ε_DFT`・`eps_dft`）の範囲では見つからない。0.0037 は別量で、2×4・N=52 の k 点感度 ε_k である: " + cite(r_ + "20261006_pt110-n52-mr-dft/NOTE.md", 3, "ε_k = 0.0037"),
          "- 評価文書の側の指摘: " + cite(d + "reviews/2026-11-12_chatgpt-reply2-evaluation-and-plan.md", 25, "b_DFT=0.01 の根拠が設計図126 と決定記録の中に見当たらない"), ""]
    L += ["### (ii) 3×3（LASPH 未指定）と 2×4（LASPH=.TRUE.）で設定が違う理由の記録", "",
          "- 事実: 3×3 の INCAR `%s/runs/20261110_pt110-3x3-1x3-reference/inputs/one_by_three/INCAR` に LASPH・LMAXMIX・AMIX・BMIX・ISYM の行は無い（grep 0 件）" % c.FS,
          "- 事実: 2×4 の DFT 50 件の INCAR `%s/dft/calc/s43_L1_0/INCAR` には LASPH = .TRUE.（:5）、LMAXMIX = 4（:11）、AMIX = 0.1（:12）、BMIX = 0.01（:13）、ISYM = 0（:22）がある" % c.RB,
          "- 3×3 側の設計記録: " + cite(d + "design/126_pt110_3x3_one_by_three_reference.md", 5, "既存の 3×3 緩和（relax_trackg）と同一にする") + "、" + cite(d + "design/126_pt110_3x3_one_by_three_reference.md", 33, "clean_110 と同じ INCAR")
          + "。転記元は relax_trackg（`${PROJECT_ROOT}/pt-surface-model-for-paper/11_dft/` 配下、設計図126:15）で、探索範囲（docs/ と runs/）の外",
          "- 3×3 の事前登録カードの設定列挙: `%smodel-specs/pt3facet-epasurf-trainseed.md:86`（DFT 設定の行）に LASPH の語は無い（grep 0 件）" % d,
          "- 2×4 側の設計記録: " + cite(d + "design/99_bulkfix_v3_robustness_2a_2e.md", 144, "genMR_relax") + "（INCAR は 20261006_pt110-n52-mr-dft の genMR_relax と同一）。"
          + cite(d + "design/80_pt110_n52_mr_dft_check.md", 19, "DFT 設定の正本") + "（正本は 20260924_p0-mr-yardstick/inputs/pt_pristine_2x3/INCAR）、その INCAR にも LASPH = .TRUE.（:5）がある。"
          + cite(d + "design/80_pt110_n52_mr_dft_check.md", 41, "ISYM = 0") + "（ISYM=0 を足した理由は k と ISYM の差を混ぜないため）",
          "- LASPH=.TRUE. を含む INCAR を書いた設計図の例（設定の理由は書かれていない）: " + cite(d + "design/31_g2-dft-arbitration-preregistration.md", 54, "LASPH=.TRUE.") + "、" + cite(d + "design/38_cell-robustness-dft.md", 392, "LASPH=.TRUE."),
          "- **3×3 と 2×4 で LASPH 等を変えた理由を述べた記録は、grep の範囲では見つからない**",
          "- 評価文書の側の指摘: " + cite(d + "reviews/2026-11-12_jjap-external-audit-evaluation.md", 42, "LASPH・ISYM・AMIX"), ""]
    L += ["### (iii) 原稿 EN:68 の「four vacancies or four adatoms」の列挙を照合に使った経路", "",
          "- 原稿 `%s/paper/jjap-pt-surface/manuscript_en.md:68` に「…both configurations contained in the full enumeration with four vacancies or four adatoms and configurations absent from every enumeration…」とある" % c.FS,
          "- 照合の参照集合 enum_keys_post.csv を作る箇所: " + cite(r_ + "20261002_bulkfix-v3-eval/scripts/e3_refs.py", 59, "enum_keys_post") + "（`SRC/relax/out_asym` の converged 構造に assign を適用、:60-71）。SRC = " + cite(r_ + "20261002_bulkfix-v3-eval/scripts/e_common.py", 33, "20260929_bulkfix-p2-cell24"),
          "- その列挙の条件: " + cite(r_ + "20260929_bulkfix-p2-cell24/NOTE.md", 2, "空孔0〜3 x 吸着0〜3") + "、件数: " + cite(r_ + "20260929_bulkfix-p2-cell24/NOTE.md", 8, "3,857")
          + "（出力 vac3_ad3）、列挙 CIF の max_row_vac は 4 が 0 件: " + cite(r_ + "20260929_bulkfix-p2-cell24/NOTE.md", 41, "4 は 0 件"),
          "- enum_keys_post.csv の行数（ヘッダ除く）3,857: `%s/results/enum_keys_post.csv`（wc -l = 3858）" % c.CONF,
          "- match_split での使い方: " + cite(d + "design/72_bulkfix-v3-eval-paired-4level.md", 66, "enum_other"),
          "- **空孔 4 個または吸着 4 個の列挙を照合に使った経路は、grep の範囲（`空孔≤4`・`吸着≤4`・`4 空孔` 等）では見つからない。照合に使われた enum_keys_post の列挙条件は「空孔 0〜3 × 吸着 0〜3」（3,857 件）**", ""]
    L += ["### (iv) checkpoint の選定に val を使った記録", "",
          "- " + cite(d + "model-specs/bulkfix-v3-pt110.md", 110, "検証ロスが最良のチェックポイント（epoch 664、loss_val=1.92）") + "（本番の評価には検証ロス最良の ckpt を使う。結果を見る前に決める、と同行に記載）",
          "- " + cite(d + "model-specs/bulkfix-v3-pt110.md", 98, "v3 で epoch 664 を選んだのと同じ規則") + "（学習 seed 43 の複製モデルも val 最小の ckpt）",
          "- " + cite(d + "design/99_bulkfix_v3_robustness_2a_2e.md", 72, "v3 で epoch 664 を選んだのと同じ規則") + "、" + cite(d + "design/111_k1_zero_shot_4x8_cell.md", 14, "epoch=664-loss_val=1.92.ckpt")
          + "、" + cite(d + "design/105_v3_nontrain_hit_confirmation.md", 45, "epoch 664") + "（10 seed 標本の生成に使った ckpt）",
          "- 参考: v3a 系の ckpt 固定も検証ロス最良: " + cite(d + "design/93_v3a_ckpt_view_best_val.autopilot-draft.md", 1, "検証ロス最良"), ""]

    # 4. N9
    spec = importlib.util.spec_from_file_location("n09", N09)
    n09 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(n09)
    right, left, ref = n09.fisher_tails(26, 1920, 26, 1024)[0], n09.fisher_tails(26, 1920, 26, 1024)[1], None
    line = open(n09.SRC_JSON).read().split("\n")[176]
    if '"fisher_one_sided_p"' not in line:
        raise ValueError("json:177 に fisher_one_sided_p が無い")
    ref = float(line.split(":")[1].strip().rstrip(","))
    ok4 = ("%.4f" % right) == "0.9923"
    L += ["## 4. N9 の再計算（Fisher 片側）", "",
          "- スクリプト: `%s`（math.comb による超幾何分布の和。Fraction で厳密に和を取り最後に float）" % N09,
          "- 2×2 表: 条件あり 26/1920、無条件 26/1024（`numbers.yaml` N9 の denominator「26/1920 vs 26/1024（要求数）」）",
          "- 片側の向き: numbers.yaml N9 の population「対立仮説=条件ありの率が無条件より高い」に従い右裾 P(X_cond ≥ 26)",
          "- 再計算値 右裾 = %.10f（4 桁 %.4f）。左裾（参考、逆向き）= %.10f" % (right, right, left),
          "- 元の値 `%s:177` fisher_one_sided_p = %.16f。差の絶対値 %.3e" % (n09.SRC_JSON, ref, abs(ref - right)),
          "- 設計図の期待値 0.99226（4 桁 0.9923）との一致: %s。numbers.yaml N9 の value は 0.992（小数 3 桁、`numbers.yaml:79`）で、0.99226 という値そのものは numbers.yaml に書かれていない（population の文に p=0.9922581 とある）" % ("一致" if ok4 else "不一致")]
    open(c.RES + "/r6_checks.md", "w").write("\n".join(L) + "\n")
    print("r6 done: N9 right=%.10f ok4=%s unassignable(gen42)=%d" % (right, ok4, len(un)))


if __name__ == "__main__":
    main()
