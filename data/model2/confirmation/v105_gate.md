# v105_gate verdict

- Mode: production (3,840 rows) / rows 3840 / seed [45, 46, 47, 48, 49, 50, 51, 52, 53, 54]
- Targets: t_3 = 2.5516762083896127, t_4 = 2.798655087213802
- **Final**: G-105-0 = PASS / G-105-H = PASS (PASS on its own) / G-105-NT = PASS (PASS on its own)
- **Branch**: H_partial (RR classes {3: 'ge1', 4: 'lt1'})

## G-105-0 (pooled arms)
| arm | n | broken_post | unassignable |
|---|---|---|---|
| L3 | 1280 | 0 (0.000) | 173 (0.135) |
| L4 | 1280 | 0 (0.000) | 45 (0.035) |
| U | 1280 | 0 (0.000) | 160 (0.125) |
- verdict: PASS

## G-105-NT (Δ_k: NT∧hit)
| k | L count/n | U count/n | Δ [Newcombe 95%] |
|---|---|---|---|
| 3 | 82/1280 | 31/1280 | +0.040 [+0.024, +0.056] |
| 4 | 70/1280 | 4/1280 | +0.052 [+0.039, +0.066] |
- Verdict on its own: PASS

## G-105-H (Δ^all_k: everything inside the window)
| k | L count/n | U count/n | Δ [Newcombe 95%] |
|---|---|---|---|
| 3 | 284/1280 | 92/1280 | +0.150 [+0.123, +0.177] |
| 4 | 230/1280 | 19/1280 | +0.165 [+0.143, +0.187] |
- Verdict on its own: PASS

## Magnitude (RR_k, S_k)
- k=3: RR = 1.23 [0.98, 1.54] (NT∧hit 82/312 ÷ train∧hit 170/793). S = 0.27 [0.18, 0.36] (Δ=+0.0398, Δ^all=+0.1500; 10,000 bootstrap resamples at the seed level (random.Random(1)), replicates with Δ^all>0 only. The 95% interval is the 2.5/97.5 percentile; valid 10000, excluded 0)
- k=4: RR = 0.98 [0.76, 1.26] (NT∧hit 70/385 ÷ train∧hit 157/842). S = 0.31 [0.23, 0.38] (Δ=+0.0516, Δ^all=+0.1648; 10,000 bootstrap resamples at the seed level (random.Random(1)), replicates with Δ^all>0 only. The 95% interval is the 2.5/97.5 percentile; valid 10000, excluded 0)

## Sensitivity (not used for judgement, except that (s1) is used to cap a PASS)
- (s1) main PASS / upper bound (unassignable counted as NT) PASS: Δ_3=+0.052 [+0.033, +0.071], Δ_4=+0.053 [+0.041, +0.067] / lower bound PASS / cap=False
- (s2) novel only, FLAG: Δ_3=+0.006 [-0.003, +0.016] (21 vs 13), Δ_4=+0.009 [+0.003, +0.016] (12 vs 1)
- (s3) k=3: per-seed Δ minimum -0.008, maximum +0.086; seeds with point estimate >0: 9/10; seeds with per-seed L95>0: 1/10
  - s45: 8/128 vs 2/128 (+0.047), s46: 6/128 vs 2/128 (+0.031), s47: 10/128 vs 6/128 (+0.031), s48: 3/128 vs 0/128 (+0.023), s49: 12/128 vs 6/128 (+0.047), s50: 10/128 vs 3/128 (+0.055), s51: 9/128 vs 3/128 (+0.047), s52: 6/128 vs 1/128 (+0.039), s53: 12/128 vs 1/128 (+0.086), s54: 6/128 vs 7/128 (-0.008)
- (s3) k=4: per-seed Δ minimum +0.016, maximum +0.102; seeds with point estimate >0: 10/10; seeds with per-seed L95>0: 7/10
  - s45: 5/128 vs 0/128 (+0.039), s46: 9/128 vs 1/128 (+0.062), s47: 9/128 vs 1/128 (+0.062), s48: 2/128 vs 0/128 (+0.016), s49: 6/128 vs 1/128 (+0.039), s50: 10/128 vs 0/128 (+0.078), s51: 6/128 vs 0/128 (+0.047), s52: 3/128 vs 0/128 (+0.023), s53: 14/128 vs 1/128 (+0.102), s54: 6/128 vs 0/128 (+0.047)
- (s4) in-window counts by NT breakdown
  - t3 L3: unassignable=32 multi_split=0 train=170 val=27 test=34 enum_other=0 novel=21
  - t3 U: unassignable=17 multi_split=0 train=44 val=8 test=10 enum_other=0 novel=13
  - t4 L4: unassignable=3 multi_split=0 train=157 val=21 test=37 enum_other=0 novel=12
  - t4 U: unassignable=1 multi_split=0 train=14 val=1 test=2 enum_other=0 novel=1

## Descriptive only
- L3: n=1280 broken_post=0 unassignable=173 multi_split=2 train=793 val=103 test=102 enum_other=0 novel=107
- L4: n=1280 broken_post=0 unassignable=45 multi_split=8 train=842 val=138 test=126 enum_other=0 novel=121
- U: n=1280 broken_post=0 unassignable=160 multi_split=1 train=828 val=83 test=91 enum_other=1 novel=116
- NT share of the in-window count, L3@t3: 82/284 = 0.289 (Wilson 95% [0.239, 0.344])
- NT share of the in-window count, U@t3: 31/92 = 0.337 (Wilson 95% [0.249, 0.438])
- NT share of the in-window count, L4@t4: 70/230 = 0.304 (Wilson 95% [0.248, 0.367])
- NT share of the in-window count, U@t4: 4/19 = 0.211 (Wilson 95% [0.085, 0.433])

## Wording for the main text
For v3 (the model with training seed 42), even when restricted to configurations absent from the training data, the in-window rates of L3 and L4 are higher than for the unconditional arm (Δ_3 = +0.040 [+0.024, +0.056], Δ_4 = +0.052 [+0.039, +0.066]). However, most of the in-window increment comes from structures with training configurations (S_3 = 0.27 [0.18, 0.36], S_4 = 0.31 [0.23, 0.38]), and the rate at which structures outside the training set fall into the window is lower than for structures with training configurations (RR_3 = 1.23 [0.98, 1.54], RR_4 = 0.98 [0.76, 1.26]). The claim is that the effect is mainly retrieval and also extends to configurations outside the training set. (Seed 42 is the discovery sample and seeds 45 to 54 are the confirmation sample. The confirmation sample has n = 1280 per arm.)
