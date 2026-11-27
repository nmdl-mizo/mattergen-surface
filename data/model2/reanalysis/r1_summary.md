# R1 Per-seed paired comparison

- Source: 10-seed sample ${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm/results/eval_samples.csv (training seed 42, generation seeds 45-54, 128 per arm L3/L4/U)
- hit = [broken_post is false] ∧ |gamma_post − t_k| ≤ 0.10 (v105_gate.py:9). The denominator is the number of rows of the arm (exclusions count as misses). t_3=2.551676, t_4=2.798655 (${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/targets.json)
- Strata: all = everything inside the window / NT = hit∧{val,test,enum_other,novel} / NT_noval = hit∧{test,enum_other,novel} / outside_enum = hit∧novel
- d_s = x_c/n_c − x_u/n_u (x_c: number of hit_h in arm L_k, x_u: number of hit_h in arm U judged at t_k)
- cluster bootstrap: resample 10 seed indices with replacement and take mean(d_s). random.Random(20261112) (re-created for each combination), B=10000, percentiles 2.5/97.5 (linear interpolation)
- pooled Newcombe 95%: imports v105_gate.newcombe_diff (x/n pooled over the 10 seeds)

## 10-seed sample (primary)

| k | stratum | L_k x/n | U@t_k x/n | pooled difference [Newcombe 95%] | mean(d_s) | cluster bootstrap 95% | median(d_s) | #(d_s>0) | #(d_s<0) | #(d_s=0) |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | all | 284/1280 | 92/1280 | +0.1500 [+0.1232, +0.1769] | +0.1500 | [+0.1305, +0.1703] | +0.1484 | 10 | 0 | 0 |
| 3 | NT | 82/1280 | 31/1280 | +0.0398 [+0.0241, +0.0562] | +0.0398 | [+0.0258, +0.0539] | +0.0430 | 9 | 1 | 0 |
| 3 | NT_noval | 55/1280 | 23/1280 | +0.0250 [+0.0118, +0.0389] | +0.0250 | [+0.0125, +0.0383] | +0.0234 | 9 | 1 | 0 |
| 3 | outside_enum | 21/1280 | 13/1280 | +0.0063 [-0.0029, +0.0158] | +0.0063 | [-0.0031, +0.0164] | +0.0039 | 5 | 2 | 3 |
| 4 | all | 230/1280 | 19/1280 | +0.1648 [+0.1432, +0.1875] | +0.1648 | [+0.1453, +0.1875] | +0.1484 | 10 | 0 | 0 |
| 4 | NT | 70/1280 | 4/1280 | +0.0516 [+0.0394, +0.0655] | +0.0516 | [+0.0375, +0.0672] | +0.0469 | 10 | 0 | 0 |
| 4 | NT_noval | 49/1280 | 3/1280 | +0.0359 [+0.0257, +0.0480] | +0.0359 | [+0.0242, +0.0477] | +0.0391 | 10 | 0 | 0 |
| 4 | outside_enum | 12/1280 | 1/1280 | +0.0086 [+0.0032, +0.0156] | +0.0086 | [+0.0047, +0.0125] | +0.0078 | 8 | 0 | 2 |

### Per seed (10-seed sample, x_c/n_c vs x_u/n_u)

- k=3 all: s45: 34/128 vs 6/128 (+0.2188), s46: 27/128 vs 9/128 (+0.1406), s47: 33/128 vs 11/128 (+0.1719), s48: 28/128 vs 6/128 (+0.1719), s49: 29/128 vs 13/128 (+0.1250), s50: 28/128 vs 8/128 (+0.1562), s51: 30/128 vs 12/128 (+0.1406), s52: 22/128 vs 8/128 (+0.1094), s53: 27/128 vs 6/128 (+0.1641), s54: 26/128 vs 13/128 (+0.1016)
- k=3 NT: s45: 8/128 vs 2/128 (+0.0469), s46: 6/128 vs 2/128 (+0.0312), s47: 10/128 vs 6/128 (+0.0312), s48: 3/128 vs 0/128 (+0.0234), s49: 12/128 vs 6/128 (+0.0469), s50: 10/128 vs 3/128 (+0.0547), s51: 9/128 vs 3/128 (+0.0469), s52: 6/128 vs 1/128 (+0.0391), s53: 12/128 vs 1/128 (+0.0859), s54: 6/128 vs 7/128 (-0.0078)
- k=3 NT_noval: s45: 7/128 vs 1/128 (+0.0469), s46: 4/128 vs 1/128 (+0.0234), s47: 5/128 vs 4/128 (+0.0078), s48: 3/128 vs 0/128 (+0.0234), s49: 9/128 vs 4/128 (+0.0391), s50: 5/128 vs 3/128 (+0.0156), s51: 6/128 vs 3/128 (+0.0234), s52: 2/128 vs 1/128 (+0.0078), s53: 9/128 vs 0/128 (+0.0703), s54: 5/128 vs 6/128 (-0.0078)
- k=3 outside_enum: s45: 2/128 vs 0/128 (+0.0156), s46: 2/128 vs 0/128 (+0.0156), s47: 0/128 vs 3/128 (-0.0234), s48: 2/128 vs 0/128 (+0.0156), s49: 4/128 vs 3/128 (+0.0078), s50: 2/128 vs 2/128 (+0.0000), s51: 2/128 vs 3/128 (-0.0078), s52: 1/128 vs 1/128 (+0.0000), s53: 5/128 vs 0/128 (+0.0391), s54: 1/128 vs 1/128 (+0.0000)
- k=4 all: s45: 17/128 vs 1/128 (+0.1250), s46: 22/128 vs 4/128 (+0.1406), s47: 21/128 vs 3/128 (+0.1406), s48: 22/128 vs 0/128 (+0.1719), s49: 20/128 vs 2/128 (+0.1406), s50: 26/128 vs 2/128 (+0.1875), s51: 20/128 vs 2/128 (+0.1406), s52: 21/128 vs 1/128 (+0.1562), s53: 34/128 vs 3/128 (+0.2422), s54: 27/128 vs 1/128 (+0.2031)
- k=4 NT: s45: 5/128 vs 0/128 (+0.0391), s46: 9/128 vs 1/128 (+0.0625), s47: 9/128 vs 1/128 (+0.0625), s48: 2/128 vs 0/128 (+0.0156), s49: 6/128 vs 1/128 (+0.0391), s50: 10/128 vs 0/128 (+0.0781), s51: 6/128 vs 0/128 (+0.0469), s52: 3/128 vs 0/128 (+0.0234), s53: 14/128 vs 1/128 (+0.1016), s54: 6/128 vs 0/128 (+0.0469)
- k=4 NT_noval: s45: 5/128 vs 0/128 (+0.0391), s46: 8/128 vs 1/128 (+0.0547), s47: 4/128 vs 1/128 (+0.0234), s48: 1/128 vs 0/128 (+0.0078), s49: 3/128 vs 0/128 (+0.0234), s50: 6/128 vs 0/128 (+0.0469), s51: 6/128 vs 0/128 (+0.0469), s52: 1/128 vs 0/128 (+0.0078), s53: 10/128 vs 1/128 (+0.0703), s54: 5/128 vs 0/128 (+0.0391)
- k=4 outside_enum: s45: 1/128 vs 0/128 (+0.0078), s46: 2/128 vs 1/128 (+0.0078), s47: 1/128 vs 0/128 (+0.0078), s48: 0/128 vs 0/128 (+0.0000), s49: 1/128 vs 0/128 (+0.0078), s50: 1/128 vs 0/128 (+0.0078), s51: 2/128 vs 0/128 (+0.0156), s52: 0/128 vs 0/128 (+0.0000), s53: 3/128 vs 0/128 (+0.0234), s54: 1/128 vs 0/128 (+0.0078)

## Discovery sample (training seed 42 × generation seeds 42, 43, 44; no bootstrap)

- Source: ${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/eval_samples.csv (generation seed 42), ${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/gen_s43/results/eval_samples.csv, ${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/gen_s44/results/eval_samples.csv. 128 per L_k, 64 per U

| k | stratum | L_k x/n | U@t_k x/n | pooled difference [Newcombe 95%] | mean(d_s) | median(d_s) | #(d_s>0) | #(d_s<0) | #(d_s=0) |
|---|---|---|---|---|---|---|---|---|---|
| 3 | all | 74/384 | 8/192 | +0.1510 [+0.0982, +0.1981] | +0.1510 | +0.1719 | 3 | 0 | 0 |
| 3 | NT | 26/384 | 3/192 | +0.0521 [+0.0160, +0.0835] | +0.0521 | +0.0547 | 3 | 0 | 0 |
| 3 | NT_noval | 17/384 | 3/192 | +0.0286 [-0.0050, +0.0561] | +0.0286 | +0.0391 | 2 | 0 | 1 |
| 3 | outside_enum | 6/384 | 0/192 | +0.0156 [-0.0057, +0.0337] | +0.0156 | +0.0156 | 3 | 0 | 0 |
| 4 | all | 63/384 | 1/192 | +0.1589 [+0.1177, +0.1994] | +0.1589 | +0.1641 | 3 | 0 | 0 |
| 4 | NT | 12/384 | 0/192 | +0.0312 [+0.0076, +0.0538] | +0.0312 | +0.0312 | 3 | 0 | 0 |
| 4 | NT_noval | 11/384 | 0/192 | +0.0286 [+0.0053, +0.0506] | +0.0286 | +0.0234 | 3 | 0 | 0 |
| 4 | outside_enum | 2/384 | 0/192 | +0.0052 [-0.0148, +0.0188] | +0.0052 | +0.0078 | 2 | 0 | 1 |

### Per generation seed (discovery sample)

- k=3 all: gen_s42: 27/128 vs 2/64 (+0.1797), gen_s43: 28/128 vs 3/64 (+0.1719), gen_s44: 19/128 vs 3/64 (+0.1016)
- k=3 NT: gen_s42: 7/128 vs 2/64 (+0.0234), gen_s43: 12/128 vs 1/64 (+0.0781), gen_s44: 7/128 vs 0/64 (+0.0547)
- k=3 NT_noval: gen_s42: 4/128 vs 2/64 (+0.0000), gen_s43: 8/128 vs 1/64 (+0.0469), gen_s44: 5/128 vs 0/64 (+0.0391)
- k=3 outside_enum: gen_s42: 2/128 vs 0/64 (+0.0156), gen_s43: 1/128 vs 0/64 (+0.0078), gen_s44: 3/128 vs 0/64 (+0.0234)
- k=4 all: gen_s42: 21/128 vs 0/64 (+0.1641), gen_s43: 18/128 vs 0/64 (+0.1406), gen_s44: 24/128 vs 1/64 (+0.1719)
- k=4 NT: gen_s42: 4/128 vs 0/64 (+0.0312), gen_s43: 6/128 vs 0/64 (+0.0469), gen_s44: 2/128 vs 0/64 (+0.0156)
- k=4 NT_noval: gen_s42: 3/128 vs 0/64 (+0.0234), gen_s43: 6/128 vs 0/64 (+0.0469), gen_s44: 2/128 vs 0/64 (+0.0156)
- k=4 outside_enum: gen_s42: 1/128 vs 0/64 (+0.0078), gen_s43: 1/128 vs 0/64 (+0.0078), gen_s44: 0/128 vs 0/64 (+0.0000)

## Training seeds 43/44 (one generation seed 42 each; stratum all; not pooled)

- Source: ${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/gen_m43/results/eval_samples.csv, ${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/gen_m44/results/eval_samples.csv. 128 rows per L, 64 rows for U

| training seed | k | L_k x/n | U@t_k x/n | difference [Newcombe 95%] | number of rows with broken_post true within n_c |
|---|---|---|---|---|---|
| 43 | 1 | 67/128 | 23/64 | +0.1641 [+0.0145, +0.3001] | 0 |
| 43 | 2 | 29/128 | 17/64 | -0.0391 [-0.1743, +0.0833] | 0 |
| 43 | 3 | 22/128 | 8/64 | +0.0469 [-0.0699, +0.1428] | 0 |
| 43 | 4 | 18/128 | 0/64 | +0.1406 [+0.0652, +0.2114] | 1 |
| 44 | 1 | 67/128 | 28/64 | +0.0859 [-0.0630, +0.2283] | 0 |
| 44 | 2 | 30/128 | 17/64 | -0.0312 [-0.1670, +0.0915] | 0 |
| 44 | 3 | 36/128 | 5/64 | +0.2031 [+0.0871, +0.2975] | 0 |
| 44 | 4 | 26/128 | 0/64 | +0.2031 [+0.1202, +0.2810] | 0 |

- Note: for L4 of training seed 43, 1 of the 128 rows has broken_post true (see r6_checks.md). The denominator is fixed at the 128 rows and that row is counted as a miss (same as v105_gate.py:9)
