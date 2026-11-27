# R6 Novelty classes and checks

## 1. Table of counts by arm × TIER

- 10-seed sample: `${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm/results/eval_samples.csv` (3,840 rows). Discovery sample (generation seed 42): `${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/eval_samples.csv` (576 rows)
- TIER is the value of match_split. Rows with broken_post true have an empty match_split and are counted in the 'broken' column (0 rows in this table)

| sample | arm | n | train | val | test | enum_other | novel | unassignable | multi_split | broken |
|---|---|---|---|---|---|---|---|---|---|---|
| 10seed(gen45-54) | L3 | 1280 | 793 | 103 | 102 | 0 | 107 | 173 | 2 | 0 |
| 10seed(gen45-54) | L4 | 1280 | 842 | 138 | 126 | 0 | 121 | 45 | 8 | 0 |
| 10seed(gen45-54) | U | 1280 | 828 | 83 | 91 | 1 | 116 | 160 | 1 | 0 |
| 10seed(gen45-54) | all arms | 3840 | 2463 | 324 | 319 | 1 | 344 | 378 | 11 | 0 |
| explore(gen42) | L1 | 128 | 109 | 1 | 12 | 0 | 4 | 2 | 0 | 0 |
| explore(gen42) | L2 | 128 | 79 | 11 | 8 | 0 | 14 | 16 | 0 | 0 |
| explore(gen42) | L3 | 128 | 85 | 8 | 10 | 0 | 13 | 11 | 1 | 0 |
| explore(gen42) | L4 | 128 | 88 | 16 | 7 | 1 | 11 | 5 | 0 | 0 |
| explore(gen42) | U | 64 | 42 | 4 | 7 | 0 | 5 | 6 | 0 | 0 |
| explore(gen42) | all arms | 576 | 403 | 40 | 44 | 1 | 47 | 40 | 1 | 0 |

### Unassignable: 40 structures (generation seed 42 sample, match_split in ${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/eval_samples.csv)

- By arm: L1: 2, L2: 16, L3: 11, L4: 5, U: 6
- broken_post true: 0 / 40
- min_dist_post (Å): n=40 minimum 2.4089 median 2.5338 mean 2.5286 maximum 2.5913
- max_disp_relax (Å): n=40 minimum 0.0047 median 0.0168 mean 0.6268 maximum 3.6398
- n_unmatched_post: n=40 minimum 1.0000 median 1.5000 mean 1.6250 maximum 6.0000
- Distribution (value of n_unmatched_post: count): 1: 20, 2: 18, 3: 1, 6: 1

For reference (the 536 structures other than unassignable):

- broken_post true: 0 / 536
- min_dist_post (Å): n=536 minimum 2.3895 median 2.5655 mean 2.5536 maximum 2.6926
- max_disp_relax (Å): n=536 minimum 0.0030 median 0.0093 mean 0.5890 maximum 4.6230
- n_unmatched_post: n=536 minimum 0.0000 median 0.0000 mean 0.0000 maximum 0.0000

## 2. Why n=127 for L4 of training seed 43

- Input: `${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/gen_m43/results/eval_samples.csv`. L4 has 128 rows, 1 row with broken_post true and 127 with broken_post false
- In `${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/gen_m43/results/estimates.json`, lines :53 (L4.n), :110, :164, :197 (pre.n) and :202 (post.n) give n=127
- The row with broken_post true: arm=L4 i=45 N=57 broken_pre=True(min_dist_pre) broken_post=True gamma_pre=10.9397 gamma_post=2.7353 min_dist_pre=1.3389 min_dist_post=2.3495 max_disp_relax=2.4586 key_post=V[L3x0y0,L3x0y4]|A[holx1y1,topx0y2] n_unmatched_post=1 match_split=''. |gamma_post − t_4| = 0.0633 (in-window judgement if broken were ignored: inside the window)
- No other arm of gen_m43 has a row with broken_post true: 0
- In this analysis the denominator is fixed at the 128 rows and this one row is counted as a miss (same convention as v105_gate.py:9)

## 3. Search of the documents (grep scope: the internal design and run records only)

### (i) Origin of b_DFT=0.01 J/m²

- Definition: the model-specification card of the coarse-stage model (internal record). "The band is not a fixed ±0.01 J/m² but b_DFT = max(0.01, 3·ε_DFT)", where ε_DFT is a preregistered formula built from the difference between the k-point meshes (7×9×1 and 5×7×1) of clean_110 and the difference between the 20³ and 16³ meshes of the bulk μ. The card was approved before the runs
- This line gives no reason why 0.01 itself was put in as the lower bound of the max (within the grep scope, no document describing the derivation of 0.01 was found)
- Record of the same 0.01 used in another line of work: the preregistration of a DFT arbitration for Ir (confirmed = stable beyond −0.01, grey = within ±0.01; the system and structures differ from this study)
- Records that use 0.01 as the judgement band in the 3×3 (1×3) comparison: an internal decision record, an internal night report, and the header of the design record of the 3×3 reference (the only line of that design touching "b_DFT" and "0.01" is a status line; it is a remark on the result and does not give a derivation of 0.01)
- Document recording a measured value of ε_DFT: none within the grep scope (`ε_DFT`, `eps_dft`). 0.0037 is a different quantity, the k-point sensitivity ε_k of the 2×4, N=52 calculation (see the NOTE of the n52 run)
- Remark on the evaluation side: an internal evaluation document of the external audit reply

### (ii) Record of why the settings differ between 3×3 (LASPH unspecified) and 2×4 (LASPH=.TRUE.)

- Fact: the INCAR of the 3×3 run `${PROJECT_ROOT}/fcc-surface/runs/20261110_pt110-3x3-1x3-reference/inputs/one_by_three/INCAR` has no lines for LASPH, LMAXMIX, AMIX, BMIX or ISYM (0 grep hits)
- Fact: the INCAR of the 2×4 DFT 50 structures `${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/dft/calc/s43_L1_0/INCAR` has LASPH = .TRUE. (:5), LMAXMIX = 4 (:11), AMIX = 0.1 (:12), BMIX = 0.01 (:13), ISYM = 0 (:22)
- Design record of the 3×3 side: internal design record of the 3×3 reference (two places). The source of the transcription is relax_trackg (under `${PROJECT_ROOT}/pt-surface-model-for-paper/11_dft/`), which lies outside the search scope (the design and run records)
- Enumeration of the settings in the preregistered card of the 3×3 (the DFT settings line of the model-specification card): the word LASPH does not occur (0 grep hits)
- Design record of the 2×4 side: the design record of the robustness runs (the INCAR is identical to that of genMR_relax of the n52 MR DFT run). The design record of the n52 MR DFT check (the canonical INCAR is that of the pristine 2x3 reference of the MR yardstick run), whose INCAR also has LASPH = .TRUE. (:5). The same record states that ISYM=0 was added so that the k-point difference and the ISYM difference are not mixed
- Examples of design records that wrote an INCAR with LASPH=.TRUE. (no reason for the setting is given): the design records of the Ir arbitration and of the cell-robustness DFT
- **No record stating why LASPH and the other settings were changed between 3×3 and 2×4 was found within the grep scope**
- Remark on the evaluation side: an internal evaluation document of the external audit

### (iii) Route by which the enumeration of "four vacancies or four adatoms" in the manuscript (EN:68) was used for matching

- The manuscript (manuscript_en.md:68) says "…both configurations contained in the full enumeration with four vacancies or four adatoms and configurations absent from every enumeration…"
- Where the reference set enum_keys_post.csv for matching is built: `${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/scripts/e3_refs.py:59` (assign applied to the converged structures of `SRC/relax/out_asym`, :60-71). SRC = `${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/scripts/e_common.py:33`
- Conditions of that enumeration and the counts: the NOTE of the cell24 enumeration run (output vac3_ad3; no enumerated CIF has max_row_vac equal to 4)
- Number of rows of enum_keys_post.csv (header excluded) 3,857: `${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm/results/enum_keys_post.csv` (wc -l = 3858)
- Use in match_split: the design record of the paired 4-level evaluation of the bulk-fixed model
- **No route by which an enumeration with 4 vacancies or 4 adatoms was used for matching was found within the grep scope (searched for "vacancies ≤4", "adatoms ≤4", "4 vacancies", etc.). The enumeration condition of enum_keys_post used for matching is "0 to 3 vacancies × 0 to 3 adatoms" (3,857 entries)**

### (iv) Record of using val in the selection of the checkpoint

- The model-specification card of the bulk-fixed model (line 110): the evaluation of the production run uses the checkpoint with the best validation loss, decided before looking at the results
- The same card (line 98): the replicate model of training seed 43 also uses the checkpoint with the minimum val
- Design records of the robustness runs, of the zero-shot 4x8 cell and of the non-training hit confirmation (the checkpoint used to generate the 10-seed sample)
- For reference: the checkpoint for the v3a line was also fixed at the best validation loss (internal design draft)

## 4. Recomputation of N9 (Fisher one-sided)

- Script: `${PROJECT_ROOT}/fcc-surface/paper/jjap-pt-surface/scratch/n09_fisher_recompute.py` (sum of the hypergeometric distribution via math.comb; the sum is taken exactly with Fraction and converted to float at the end)
- 2×2 table: with condition 26/1920, unconditional 26/1024 (denominator of N9 in `numbers.yaml`: "26/1920 vs 26/1024 (requested)")
- Direction of the one-sided test: following the population of N9 in numbers.yaml, "alternative hypothesis = the rate with condition is higher than unconditional", the right tail P(X_cond ≥ 26)
- Recomputed value: right tail = 0.9922581348 (0.9923 to 4 digits). Left tail (for reference, opposite direction) = 0.0162180079
- Original value `${PROJECT_ROOT}/pt-surface-model-for-paper/12_paper/output/delta_gamma_mace_gen-epasurf-s42-20260808.json:177` fisher_one_sided_p = 0.9922581348234951. Absolute difference 0.000e+00
- Agreement with the expected value 0.99226 (0.9923 to 4 digits) of the design: agrees. The value of N9 in numbers.yaml is 0.992 (3 decimals, `numbers.yaml:79`); the value 0.99226 itself is not written in numbers.yaml (the population sentence has p=0.9922581)
