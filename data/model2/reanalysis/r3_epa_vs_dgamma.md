# R3 fragment EPA と MLIP スラブ Δγ の Spearman 相関（設計図129 A-3）

## 入力と結合
- 生成物: fragment EPA = `${PROJECT_ROOT}/pt-surface-model-for-paper/10_evaluate/output/gen-epasurf-s42-20260808/post_relax_epa.csv`（列 EPA_post）、MLIP スラブ Δγ = `${PROJECT_ROOT}/pt-surface-model-for-paper/10_evaluate/output/gen-epasurf-s42-20260808/delta_gamma/delta_gamma_mace.csv`（列 dgamma_Jm2）
- **結合キーは (id, cond)**（設計図は id と書くが、id は一意でない: post_relax_epa.csv は 2916 行に対し distinct id 1013、distinct (id, cond) 2916。delta_gamma_mace.csv も同じ）
- post_relax_epa.csv: 2916 行 / delta_gamma_mace.csv: 2916 行
- 結合できた件数: 2916。**post_relax_epa.csv 側の未結合: 0 件**、delta_gamma_mace.csv 側の未結合: 0 件
- facet 列が両者で違う行: 0 件（あれば ValueError で停止する実装。停止せず完走）
- N_top 列が両者で違う行: 0 件
- delta_gamma_mace.csv の excluded 列が空でない行を除外: 25 件（X1: 22, X2: 3）
- excluded 空だが dgamma/EPA が欠損の行: 0 件
- **ρ の計算に使った行数（全 facet）n = 2891**（≤ 2,916）
- 内訳 facet（使用後）: 100: 517, 110: 1453, 111: 921
- Spearman ρ は同順位を平均順位で扱ったピアソン相関。区間は結合行の復元抽出 bootstrap（random.Random(20261112)、B=2000、層ごとに作り直し、2.5/97.5 パーセンタイル）。n<10 の層は n のみ
- facet 加重平均: facet ごとの ρ の n 加重平均。区間は facet 内で復元抽出して同じ加重平均を B 回取る

## 生成物（gen）

| 層 | n | ρ | 95% bootstrap 区間 |
|---|---|---|---|
| all_facets | 2891 | -0.225272 | [-0.268763, -0.181725] |
| facet=100 | 517 | 0.630992 | [0.568087, 0.687239] |
| facet=110 | 1453 | 0.633625 | [0.594588, 0.670000] |
| facet=111 | 921 | 0.832238 | [0.806908, 0.853832] |
| facet=110_Ntop=16 | 27 | 0.931624 | [0.812194, 0.971727] |
| facet=110_Ntop=17 | 183 | 0.796108 | [0.692156, 0.867521] |
| facet=110_Ntop=18 | 801 | 0.859845 | [0.823053, 0.892662] |
| facet=110_Ntop=19 | 287 | 0.845560 | [0.781822, 0.898407] |
| facet=110_Ntop=20 | 155 | 0.799861 | [0.706419, 0.864374] |
| facet_weighted_mean(n加重) | 2891 | 0.696427 | [0.672647, 0.717943] |

## 学習データ 349 件（追加・実装者判断）

- 学習側の fragment EPA ラベル: `${PROJECT_ROOT}/pt-surface-model-for-paper/04_dataset/output/dataset.csv`（列 epa_eV。build_dataset.py:352-362「切り出し単位の MACE SP → EPA = E_SP / N」、N∈[16,20]）。MLIP スラブ Δγ: `${PROJECT_ROOT}/pt-surface-model-for-paper/10_evaluate/output/gen-epasurf-s42-20260808/delta_gamma/delta_gamma_train.csv`（列 dgamma_train_Jm2）
- 結合キー: material_id。dataset.csv 349 行、delta_gamma_train.csv 349 行、結合 349 件、使用 349 件。split 列の不一致 0 件。facet 不一致 0 件（あれば ValueError）
- 注意: 学習側の EPA は切り出し単位の一点計算ラベル（緩和前）、生成物側は緩和後の EPA_post で、定義が同一ではない
- 層の N_top には dataset.csv の n_atoms を使用

| 層 | n | ρ | 95% bootstrap 区間 |
|---|---|---|---|
| all_facets | 349 | -0.478599 | [-0.553589, -0.393106] |
| facet=100 | 90 | 0.702120 | [0.545991, 0.819797] |
| facet=110 | 178 | 0.527186 | [0.392064, 0.643654] |
| facet=111 | 81 | 0.780149 | [0.623619, 0.886557] |
| facet=110_Ntop=16 | 3 | -(n<10 のため ρ を出さない) | - |
| facet=110_Ntop=17 | 23 | 0.919960 | [0.770031, 0.975990] |
| facet=110_Ntop=18 | 100 | 0.907783 | [0.837884, 0.946753] |
| facet=110_Ntop=19 | 33 | 0.827874 | [0.589597, 0.949338] |
| facet=110_Ntop=20 | 19 | 0.954386 | [0.815067, 0.998221] |
| facet_weighted_mean(n加重) | 349 | 0.631008 | [0.545504, 0.703465] |
