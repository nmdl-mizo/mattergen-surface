# R6 novelty の区分と確認項目（設計図129 A-6）

## 1. 腕 × TIER の件数表

- 10 seed 標本: `${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm/results/eval_samples.csv`（3,840 行）。探索標本（生成 seed 42）: `${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/eval_samples.csv`（576 行）
- TIER は match_split の値。broken_post 真の行は match_split が空のため 'broken' 列に数える（本表では 0 件）

| 標本 | 腕 | n | train | val | test | enum_other | novel | unassignable | multi_split | broken |
|---|---|---|---|---|---|---|---|---|---|---|
| 10seed(gen45-54) | L3 | 1280 | 793 | 103 | 102 | 0 | 107 | 173 | 2 | 0 |
| 10seed(gen45-54) | L4 | 1280 | 842 | 138 | 126 | 0 | 121 | 45 | 8 | 0 |
| 10seed(gen45-54) | U | 1280 | 828 | 83 | 91 | 1 | 116 | 160 | 1 | 0 |
| 10seed(gen45-54) | 全腕 | 3840 | 2463 | 324 | 319 | 1 | 344 | 378 | 11 | 0 |
| explore(gen42) | L1 | 128 | 109 | 1 | 12 | 0 | 4 | 2 | 0 | 0 |
| explore(gen42) | L2 | 128 | 79 | 11 | 8 | 0 | 14 | 16 | 0 | 0 |
| explore(gen42) | L3 | 128 | 85 | 8 | 10 | 0 | 13 | 11 | 1 | 0 |
| explore(gen42) | L4 | 128 | 88 | 16 | 7 | 1 | 11 | 5 | 0 | 0 |
| explore(gen42) | U | 64 | 42 | 4 | 7 | 0 | 5 | 6 | 0 | 0 |
| explore(gen42) | 全腕 | 576 | 403 | 40 | 44 | 1 | 47 | 40 | 1 | 0 |

### 割付不能（unassignable）40 件（生成 seed 42 標本、${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/eval_samples.csv の match_split）

- 腕別: L1: 2, L2: 16, L3: 11, L4: 5, U: 6
- broken_post 真: 0 / 40
- min_dist_post（Å）: n=40 最小 2.4089 中央値 2.5338 平均 2.5286 最大 2.5913
- max_disp_relax（Å）: n=40 最小 0.0047 中央値 0.0168 平均 0.6268 最大 3.6398
- n_unmatched_post: n=40 最小 1.0000 中央値 1.5000 平均 1.6250 最大 6.0000
- 分布（n_unmatched_post の値: 件数）: 1: 20, 2: 18, 3: 1, 6: 1

参考（割付不能以外の 536 件）:

- broken_post 真: 0 / 536
- min_dist_post（Å）: n=536 最小 2.3895 中央値 2.5655 平均 2.5536 最大 2.6926
- max_disp_relax（Å）: n=536 最小 0.0030 中央値 0.0093 平均 0.5890 最大 4.6230
- n_unmatched_post: n=536 最小 0.0000 中央値 0.0000 平均 0.0000 最大 0.0000

## 2. 学習 seed 43 の L4 で n=127 になる理由

- 入力: `${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/gen_m43/results/eval_samples.csv`。L4 の行数 128、broken_post 真の行 1 件、broken_post 偽 127 件
- `${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/gen_m43/results/estimates.json` の :53（L4.n）・:110・:164・:197（pre.n）・:202（post.n）が n=127
- broken_post 真の行: arm=L4 i=45 N=57 broken_pre=True(min_dist_pre) broken_post=True gamma_pre=10.9397 gamma_post=2.7353 min_dist_pre=1.3389 min_dist_post=2.3495 max_disp_relax=2.4586 key_post=V[L3x0y0,L3x0y4]|A[holx1y1,topx0y2] n_unmatched_post=1 match_split=''。|gamma_post − t_4| = 0.0633（broken を外した場合の窓内判定: 窓内）
- gen_m43 の他の腕で broken_post 真: 0 件
- 本分析では分母を行数 128 に固定し、この 1 行は miss に数える（v105_gate.py:9 と同じ規約）

## 3. 文書探索（grep 範囲: `${PROJECT_ROOT}/fcc-surface/docs/` と `${PROJECT_ROOT}/fcc-surface/runs/` のみ）

### (i) b_DFT=0.01 J/m² の出所

- 定義: `${PROJECT_ROOT}/fcc-surface/docs/model-specs/pt3facet-epasurf-trainseed.md:87` と `${PROJECT_ROOT}/fcc-surface/docs/model-specs/pt3facet-epasurf-trainseed.yaml:294`。「帯は ±0.01 J/m² の固定ではなく b_DFT = max(0.01, 3·ε_DFT)」で、ε_DFT は clean_110 の k 点 (7×9×1 と 5×7×1) 差とバルク μ の 20³ と 16³ の差から作る事前登録の式。承認: `${PROJECT_ROOT}/fcc-surface/docs/model-specs/pt3facet-epasurf-trainseed.md:9`
- 0.01 そのものが max の下限値として置かれた理由の記述は、この行には無い（grep の範囲で、0.01 の導出を述べた文書は見つからない）
- 同じ 0.01 が別系統で使われた記録: `${PROJECT_ROOT}/fcc-surface/docs/design/31_g2-dft-arbitration-preregistration.md:35`（Ir の G2 裁定。確証=−0.01 を超えて安定、灰色=±0.01 以内。系も構造も本件と別）
- 3×3 の (1×3) 比較で 0.01 を判定帯として使った記述: `${PROJECT_ROOT}/fcc-surface/docs/decisions/2026-11-11_jjap-additions-final-1x3-in-stm-out-and-manuscript-unhold.md:12`、`${PROJECT_ROOT}/fcc-surface/docs/autopilot/2026-11-10_night-report-appeal.md:7`、`${PROJECT_ROOT}/fcc-surface/docs/design/126_pt110_3x3_one_by_three_reference.md:2`（設計図126 で「b_DFT」「0.01」に触れる行はこの状態行 1 行のみ。結果の注記で、0.01 の導出は書かれていない）
- ε_DFT の実測値を記録した文書: grep（`ε_DFT`・`eps_dft`）の範囲では見つからない。0.0037 は別量で、2×4・N=52 の k 点感度 ε_k である: `${PROJECT_ROOT}/fcc-surface/runs/20261006_pt110-n52-mr-dft/NOTE.md:3`
- 評価文書の側の指摘: `${PROJECT_ROOT}/fcc-surface/docs/reviews/2026-11-12_chatgpt-reply2-evaluation-and-plan.md:25`

### (ii) 3×3（LASPH 未指定）と 2×4（LASPH=.TRUE.）で設定が違う理由の記録

- 事実: 3×3 の INCAR `${PROJECT_ROOT}/fcc-surface/runs/20261110_pt110-3x3-1x3-reference/inputs/one_by_three/INCAR` に LASPH・LMAXMIX・AMIX・BMIX・ISYM の行は無い（grep 0 件）
- 事実: 2×4 の DFT 50 件の INCAR `${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/dft/calc/s43_L1_0/INCAR` には LASPH = .TRUE.（:5）、LMAXMIX = 4（:11）、AMIX = 0.1（:12）、BMIX = 0.01（:13）、ISYM = 0（:22）がある
- 3×3 側の設計記録: `${PROJECT_ROOT}/fcc-surface/docs/design/126_pt110_3x3_one_by_three_reference.md:5`、`${PROJECT_ROOT}/fcc-surface/docs/design/126_pt110_3x3_one_by_three_reference.md:33`。転記元は relax_trackg（`${PROJECT_ROOT}/pt-surface-model-for-paper/11_dft/` 配下、設計図126:15）で、探索範囲（docs/ と runs/）の外
- 3×3 の事前登録カードの設定列挙: `${PROJECT_ROOT}/fcc-surface/docs/model-specs/pt3facet-epasurf-trainseed.md:86`（DFT 設定の行）に LASPH の語は無い（grep 0 件）
- 2×4 側の設計記録: `${PROJECT_ROOT}/fcc-surface/docs/design/99_bulkfix_v3_robustness_2a_2e.md:144`（INCAR は 20261006_pt110-n52-mr-dft の genMR_relax と同一）。`${PROJECT_ROOT}/fcc-surface/docs/design/80_pt110_n52_mr_dft_check.md:19`（正本は 20260924_p0-mr-yardstick/inputs/pt_pristine_2x3/INCAR）、その INCAR にも LASPH = .TRUE.（:5）がある。`${PROJECT_ROOT}/fcc-surface/docs/design/80_pt110_n52_mr_dft_check.md:41`（ISYM=0 を足した理由は k と ISYM の差を混ぜないため）
- LASPH=.TRUE. を含む INCAR を書いた設計図の例（設定の理由は書かれていない）: `${PROJECT_ROOT}/fcc-surface/docs/design/31_g2-dft-arbitration-preregistration.md:54`、`${PROJECT_ROOT}/fcc-surface/docs/design/38_cell-robustness-dft.md:392`
- **3×3 と 2×4 で LASPH 等を変えた理由を述べた記録は、grep の範囲では見つからない**
- 評価文書の側の指摘: `${PROJECT_ROOT}/fcc-surface/docs/reviews/2026-11-12_jjap-external-audit-evaluation.md:42`

### (iii) 原稿 EN:68 の「four vacancies or four adatoms」の列挙を照合に使った経路

- 原稿 `${PROJECT_ROOT}/fcc-surface/paper/jjap-pt-surface/manuscript_en.md:68` に「…both configurations contained in the full enumeration with four vacancies or four adatoms and configurations absent from every enumeration…」とある
- 照合の参照集合 enum_keys_post.csv を作る箇所: `${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/scripts/e3_refs.py:59`（`SRC/relax/out_asym` の converged 構造に assign を適用、:60-71）。SRC = `${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/scripts/e_common.py:33`
- その列挙の条件: `${PROJECT_ROOT}/fcc-surface/runs/20260929_bulkfix-p2-cell24/NOTE.md:2`、件数: `${PROJECT_ROOT}/fcc-surface/runs/20260929_bulkfix-p2-cell24/NOTE.md:8`（出力 vac3_ad3）、列挙 CIF の max_row_vac は 4 が 0 件: `${PROJECT_ROOT}/fcc-surface/runs/20260929_bulkfix-p2-cell24/NOTE.md:41`
- enum_keys_post.csv の行数（ヘッダ除く）3,857: `${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm/results/enum_keys_post.csv`（wc -l = 3858）
- match_split での使い方: `${PROJECT_ROOT}/fcc-surface/docs/design/72_bulkfix-v3-eval-paired-4level.md:66`
- **空孔 4 個または吸着 4 個の列挙を照合に使った経路は、grep の範囲（`空孔≤4`・`吸着≤4`・`4 空孔` 等）では見つからない。照合に使われた enum_keys_post の列挙条件は「空孔 0〜3 × 吸着 0〜3」（3,857 件）**

### (iv) checkpoint の選定に val を使った記録

- `${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.md:110`（本番の評価には検証ロス最良の ckpt を使う。結果を見る前に決める、と同行に記載）
- `${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.md:98`（学習 seed 43 の複製モデルも val 最小の ckpt）
- `${PROJECT_ROOT}/fcc-surface/docs/design/99_bulkfix_v3_robustness_2a_2e.md:72`、`${PROJECT_ROOT}/fcc-surface/docs/design/111_k1_zero_shot_4x8_cell.md:14`、`${PROJECT_ROOT}/fcc-surface/docs/design/105_v3_nontrain_hit_confirmation.md:45`（10 seed 標本の生成に使った ckpt）
- 参考: v3a 系の ckpt 固定も検証ロス最良: `${PROJECT_ROOT}/fcc-surface/docs/design/93_v3a_ckpt_view_best_val.autopilot-draft.md:1`

## 4. N9 の再計算（Fisher 片側）

- スクリプト: `${PROJECT_ROOT}/fcc-surface/paper/jjap-pt-surface/scratch/n09_fisher_recompute.py`（math.comb による超幾何分布の和。Fraction で厳密に和を取り最後に float）
- 2×2 表: 条件あり 26/1920、無条件 26/1024（`numbers.yaml` N9 の denominator「26/1920 vs 26/1024（要求数）」）
- 片側の向き: numbers.yaml N9 の population「対立仮説=条件ありの率が無条件より高い」に従い右裾 P(X_cond ≥ 26)
- 再計算値 右裾 = 0.9922581348（4 桁 0.9923）。左裾（参考、逆向き）= 0.0162180079
- 元の値 `${PROJECT_ROOT}/pt-surface-model-for-paper/12_paper/output/delta_gamma_mace_gen-epasurf-s42-20260808.json:177` fisher_one_sided_p = 0.9922581348234951。差の絶対値 0.000e+00
- 設計図の期待値 0.99226（4 桁 0.9923）との一致: 一致。numbers.yaml N9 の value は 0.992（小数 3 桁、`numbers.yaml:79`）で、0.99226 という値そのものは numbers.yaml に書かれていない（population の文に p=0.9922581 とある）
