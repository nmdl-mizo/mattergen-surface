# R2 Sensitivity to the window width

- Source: ${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm/results/eval_samples.csv (10-seed sample, training seed 42, generation seeds 45-54). Stratum all, hit = [broken_post is false] ∧ |gamma_post − t_k| ≤ a
- Conditioned = in-window rate of arm L_k; unconditional = in-window rate of arm U judged at t_k. The denominator is 1280 for each (10 seeds × 128)
- mean(d_s) and the interval use the same cluster bootstrap as R1 (random.Random(20261112), B=10000, resampling the seed indices, 2.5/97.5 percentiles)
- The row for a=0.10 must agree with the values in v105_gate.md (L3 284/1280 vs 92/1280, L4 230/1280 vs 19/1280)

| k | half-width a | conditioned x/n | unconditional x/n | mean(d_s) | cluster bootstrap 95% | #(d_s>0) | #(d_s<0) | #(d_s=0) |
|---|---|---|---|---|---|---|---|---|
| 3 | 0.05 | 189/1280 (0.1477) | 61/1280 (0.0477) | +0.1000 | [+0.0844, +0.1156] | 10 | 0 | 0 |
| 3 | 0.10 | 284/1280 (0.2219) | 92/1280 (0.0719) | +0.1500 | [+0.1305, +0.1703] | 10 | 0 | 0 |
| 3 | 0.15 | 382/1280 (0.2984) | 135/1280 (0.1055) | +0.1930 | [+0.1719, +0.2102] | 10 | 0 | 0 |
| 4 | 0.05 | 98/1280 (0.0766) | 6/1280 (0.0047) | +0.0719 | [+0.0625, +0.0805] | 10 | 0 | 0 |
| 4 | 0.10 | 230/1280 (0.1797) | 19/1280 (0.0148) | +0.1648 | [+0.1453, +0.1875] | 10 | 0 | 0 |
| 4 | 0.15 | 335/1280 (0.2617) | 25/1280 (0.0195) | +0.2422 | [+0.2266, +0.2594] | 10 | 0 | 0 |
