# 設計図132: 粗い段 seed 追試の F2 候補 DFT 確認（記述のみ・合否に使わない）

Δγ_DFT = [E0_slab − E0_ref,110 − (N − N_ref)·μ_DFT] / A_110 × 16.02176634 [J/m²]（本番 s7_delta_gamma.dgamma_dft_Jm2）。
清浄面 E0・μ_DFT・面積・判定帯 b_DFT は本番の値を再利用。判定帯の語彙は本番どおり STABLE / INDETERMINATE / UNSTABLE。

## gen-epasurf-ts1001-20261111

判定帯 b_DFT = ±0.01 J/m²。候補数 3

| rank | id | cond | N | Δγ_MACE [J/m²] | Δγ_DFT [J/m²] | Δγ_DFT,strained [J/m²] | 収束 | 判定帯 |
|---|---|---|---|---|---|---|---|---|
| 1 | gen_124 | epa_-4.9 | 63 | -0.1168 | -0.0592 | -0.0592 | 収束 | STABLE |
| 2 | gen_46 | epa_-4.5 | 62 | -0.0723 | -0.0333 | -0.0332 | 収束 | STABLE |
| 3 | gen_99 | epa_-4.5 | 64 | -0.0717 | -0.0365 | -0.0366 | 収束 | STABLE |

## gen-epasurf-ts1002-20261111

判定帯 b_DFT = ±0.01 J/m²。候補数 3

| rank | id | cond | N | Δγ_MACE [J/m²] | Δγ_DFT [J/m²] | Δγ_DFT,strained [J/m²] | 収束 | 判定帯 |
|---|---|---|---|---|---|---|---|---|
| 1 | gen_116 | epa_-4.8 | 63 | -0.1169 | -0.0592 | -0.0592 | 収束 | STABLE |
| 2 | gen_81 | epa_-4.4 | 64 | -0.0717 | -0.0365 | -0.0366 | 収束 | STABLE |
| 3 | gen_45 | epa_-4.6 | 65 | -0.0693 | -0.0354 | -0.0356 | 収束 | STABLE |

