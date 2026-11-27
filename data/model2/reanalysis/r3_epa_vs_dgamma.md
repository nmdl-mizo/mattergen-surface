# R3 Spearman correlation between the fragment EPA and the MLIP slab Δγ

## Inputs and join
- Generated structures: fragment EPA = `${PROJECT_ROOT}/pt-surface-model-for-paper/10_evaluate/output/gen-epasurf-s42-20260808/post_relax_epa.csv` (column EPA_post), MLIP slab Δγ = `${PROJECT_ROOT}/pt-surface-model-for-paper/10_evaluate/output/gen-epasurf-s42-20260808/delta_gamma/delta_gamma_mace.csv` (column dgamma_Jm2)
- **The join key is (id, cond)** (the id alone is not unique: post_relax_epa.csv has 2916 rows but 1013 distinct id and 2916 distinct (id, cond). The same holds for delta_gamma_mace.csv)
- post_relax_epa.csv: 2916 rows / delta_gamma_mace.csv: 2916 rows
- Joined: 2916. **Unjoined on the post_relax_epa.csv side: 0**, unjoined on the delta_gamma_mace.csv side: 0
- Rows whose facet column differs between the two: 0 (the implementation stops with ValueError if any; it ran to completion)
- Rows whose N_top column differs between the two: 0
- Rows excluded because the excluded column of delta_gamma_mace.csv is not empty: 25 (X1: 22, X2: 3)
- Rows with an empty excluded column but a missing dgamma/EPA: 0
- **Number of rows used for ρ (all facets) n = 2891** (≤ 2,916)
- Breakdown by facet (after exclusion): 100: 517, 110: 1453, 111: 921
- Spearman ρ is the Pearson correlation with ties handled by average ranks. The interval is a bootstrap resampling the joined rows with replacement (random.Random(20261112), B=2000, re-created for each stratum, 2.5/97.5 percentiles). Strata with n<10 report n only
- Facet-weighted mean: the n-weighted mean of the per-facet ρ. The interval resamples within each facet with replacement and takes the same weighted mean B times

## Generated structures (gen)

| stratum | n | ρ | 95% bootstrap interval |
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
| facet_weighted_mean(n-weighted) | 2891 | 0.696427 | [0.672647, 0.717943] |

## 349 training structures (added; implementer's choice)

- Fragment EPA label of the training side: `${PROJECT_ROOT}/pt-surface-model-for-paper/04_dataset/output/dataset.csv` (column epa_eV. build_dataset.py:352-362 "MACE single point of the cut-out unit → EPA = E_SP / N", N∈[16,20]). MLIP slab Δγ: `${PROJECT_ROOT}/pt-surface-model-for-paper/10_evaluate/output/gen-epasurf-s42-20260808/delta_gamma/delta_gamma_train.csv` (column dgamma_train_Jm2)
- Join key: material_id. dataset.csv 349 rows, delta_gamma_train.csv 349 rows, joined 349, used 349. Mismatches in the split column: 0. Facet mismatches: 0 (ValueError if any)
- Note: the EPA of the training side is a single-point label of the cut-out unit (before relaxation), whereas the generated side uses the post-relaxation EPA_post, so the definitions are not identical
- N_top of the strata uses n_atoms of dataset.csv

| stratum | n | ρ | 95% bootstrap interval |
|---|---|---|---|
| all_facets | 349 | -0.478599 | [-0.553589, -0.393106] |
| facet=100 | 90 | 0.702120 | [0.545991, 0.819797] |
| facet=110 | 178 | 0.527186 | [0.392064, 0.643654] |
| facet=111 | 81 | 0.780149 | [0.623619, 0.886557] |
| facet=110_Ntop=16 | 3 | -(ρ not computed because n<10) | - |
| facet=110_Ntop=17 | 23 | 0.919960 | [0.770031, 0.975990] |
| facet=110_Ntop=18 | 100 | 0.907783 | [0.837884, 0.946753] |
| facet=110_Ntop=19 | 33 | 0.827874 | [0.589597, 0.949338] |
| facet=110_Ntop=20 | 19 | 0.954386 | [0.815067, 0.998221] |
| facet_weighted_mean(n-weighted) | 349 | 0.631008 | [0.545504, 0.703465] |
