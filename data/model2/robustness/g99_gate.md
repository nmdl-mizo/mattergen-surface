# g99_gate
- Created: 2026-10-30T11:29:25  run: ${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness  thr_in=0.2941424852371579

## Gate verdicts
| gate | target | verdict | values |
|---|---|---|---|
| G-99-0 | 42(existing) | PASS | broken rate L1=0.000, L2=0.000, L3=0.000, L4=0.000, U=0.000 |
| A_hit(B_hit) | 42(existing) | PASS(raw PASS) | L3 0.180 [0.082, 0.261] (27/128 vs 2/64); L4 0.164 [0.086, 0.238] (21/128 vs 0/64)  |
| A_T(B_T) | 42(existing) | PASS(canonical PASS) | T=0.586 nq=0.094 T_34=0.203 nq_34=0.171 reasons=[]  |
| G-99-0 | 43 | PASS | broken rate L1=0.000, L2=0.000, L3=0.000, L4=0.000, U=0.000 |
| A_hit(B_hit) | 43 | PASS(raw PASS) | L3 0.172 [0.068, 0.257] (28/128 vs 3/64); L4 0.141 [0.065, 0.211] (18/128 vs 0/64)  |
| A_T(B_T) | 43 | PASS(canonical PASS) | T=0.538 nq=0.091 T_34=0.171 nq_34=0.171 reasons=[]  |
| G-99-0 | 44 | PASS | broken rate L1=0.000, L2=0.000, L3=0.000, L4=0.000, U=0.000 |
| A_hit(B_hit) | 44 | PASS(raw PASS) | L3 0.102 [0.005, 0.180] (19/128 vs 3/64); L4 0.172 [0.083, 0.249] (24/128 vs 1/64)  |
| A_T(B_T) | 44 | PASS(canonical PASS) | T=0.614 nq=0.095 T_34=0.187 nq_34=0.171 reasons=[]  |
| G-99-0 | m43(generation seed 42) | PASS | broken rate L1=0.000, L2=0.000, L3=0.000, L4=0.008, U=0.000 |
| A_hit(B_hit) | m43(generation seed 42) | FLAG(raw FLAG) | L3 0.047 [-0.070, 0.143] (22/128 vs 8/64); L4 0.142 [0.066, 0.213] (18/127 vs 0/64)  |
| A_T(B_T) | m43(generation seed 42) | PASS(canonical PASS) | T=0.526 nq=0.093 T_34=0.230 nq_34=0.180 reasons=[]  |
| G-99-0 | m44(generation seed 42) | PASS | broken rate L1=0.000, L2=0.000, L3=0.000, L4=0.000, U=0.000 |
| A_hit(B_hit) | m44(generation seed 42) | PASS(raw PASS) | L3 0.203 [0.087, 0.298] (36/128 vs 5/64); L4 0.203 [0.120, 0.281] (26/128 vs 0/64)  |
| A_T(B_T) | m44(generation seed 42) | PASS(canonical PASS) | T=0.683 nq=0.093 T_34=0.366 nq_34=0.187 reasons=[]  |
| D1 | ρ_DM | PASS | ρ=0.900 [0.694, 0.997] n_valid=50  |
| D2 | ρ_kD | FLAG | ρ=0.207 [-0.141, 0.533] n_valid=40  |
| E(1) | facet agreement rate | PASS | -5.2→111: 109/128 [0.780, 0.903], -5.0→100: 124/128 [0.922, 0.988], -4.9→110: 110/128 [0.789, 0.909] |
| E(2) | facet agreement rate | PASS | -5.2→111: 106/128 [0.753, 0.884], -5.0→100: 123/128 [0.912, 0.983], -4.9→110: 106/128 [0.753, 0.884] |
| 2c | gs sweep | descriptive only | |

## Composition rules
- Seeds with G-99-0(s) = FAIL: A_hit(s) and A_T(s) are not judged (recorded as not judgeable)
- Seeds with G-99-0(s) = FLAG: A_hit(s) is computed, but the cap is FLAG even if it is PASS. A_T(s) is set to FLAG by the canonical decide as 'soundness'
- D2 is not judged when D1 is FAIL
- Values pooled over seeds are not used for judgement. A gate with no input is 'no input' (counted neither as FLAG nor as PASS)

## Description: post-relaxation hit rates for 3 models × {L3, L4, U} (Wilson 95%; not used for judgement)
| model (training seed) | L3 | U (target t3) | L4 | U (target t4) |
|---|---|---|---|---|
| 42 (discovery sample) | 27/128 = 0.211 [0.149, 0.290] | 2/64 = 0.031 [0.009, 0.107] | 21/128 = 0.164 [0.110, 0.238] | 0/64 = 0.000 [0.000, 0.057] |
| m43 | 22/128 = 0.172 [0.116, 0.247] | 8/64 = 0.125 [0.065, 0.228] | 18/127 = 0.142 [0.092, 0.213] | 0/64 = 0.000 [0.000, 0.057] |
| m44 | 36/128 = 0.281 [0.211, 0.365] | 5/64 = 0.078 [0.034, 0.170] | 26/128 = 0.203 [0.143, 0.281] | 0/64 = 0.000 [0.000, 0.057] |

## How to read the preregistered rules (applied result)
- (i) Generation seeds: A_hit = {'42': 'PASS', '43': 'PASS', '44': 'PASS'}, 3 PASS → with 3 generation seeds, the retrieval at L3 and L4 reproduces (seed 42 is the discovery sample, 43 and 44 are confirmation samples)
- (ii') Training seeds: B_hit(m43) = FLAG, B_hit(m44) = PASS → m44 was added because m43 was FLAG (sequential addition). The retrieval at L3 and L4 seen for training seed 42 (discovery sample) reproduced for one (44) of the two independent training seeds. For the other (43), the L4 difference +0.142 [0.066, 0.213] is positive, and the confidence interval of the L3 difference +0.047 [−0.070, 0.143] spans 0 (m44: L3 difference +0.203 [0.087, 0.298], L4 difference +0.203 [0.120, 0.281]. The values of the three models are in the descriptive table)
- (iii) Qualifier on the ordering A(43): hit=PASS T=PASS → 'the ordering is also preserved' may be added
- (iii) Qualifier on the ordering A(44): hit=PASS T=PASS → 'the ordering is also preserved' may be added
- (iii) Qualifier on the ordering B(m43): hit=FLAG T=PASS → no qualifier is added (hit is not PASS)
- (iii) Qualifier on the ordering B(m44): hit=PASS T=PASS → 'the ordering is also preserved' may be added
- (iv) MLIP: D1=PASS D2=FLAG → with n=40 the DFT ordering cannot be established (report ρ and the CI as they are, and limit the claim to the MACE level)
- (v) R1: E(1)=PASS E(2)=PASS → the face selection reproduces in two independent regenerations (Wilson 95%). There is only one training seed
- 2c: 2c is descriptive only (no gate). How to read it: 'increases monotonically with gs' may be written only if the L95 of the Theil–Sen slope is > 0 at both levels (L3 and L4). If the broken rate at gs 4 is higher than at gs 2 by 0.10 or more, add 'more breakage at higher strength'. Arms meeting the e4_lib.health criterion (arm broken rate > 0.20) are left out of the slope. If an arm is dropped and only 3 gs points remain, give the slope but state '3 points'. The difference between the re-relaxation (ctrl_relax) and the γ_post of E_ is descriptive only (median and maximum) and is not used for judgement.

Check with a perfect model: for a model with a large hit difference that also agrees with DFT, A_hit, B_hit, D2 and E are all PASS. A_T has little margin in T_34 and can be FLAG, but by (iii) the core of the claim is not weakened.
