# Pt(110) 2x4 N=52 MR の DFT 確認: 集計（設計図80）

- 集計対象: `${PROJECT_ROOT}/fcc-surface/runs/20261006_pt110-n52-mr-dft/calc/<名前>_{relax,sp541,sp861}/OUTCAR`。μ = -6.095686（eV/atom）、A = 88.60331625 Å^2
- 式: Δγ(X) = [E(X) − E(clean) − (N_X − 56)·μ]/A × 16.02176634。E は OUTCAR の最終 energy(sigma->0)。clean は同じ段の値
- 格子は MACE 格子のまま DFT にかけている（設計図50 の DFT 格子 −0.107 と同一量ではない）

## 各計算

| 名前 | 段 | N | E_sigma0 (eV) | ionic | max SCF | timing | reached accuracy | 収束 | Δγ (J/m²) |
|---|---|---|---|---|---|---|---|---|---|
| clean | A(relax) | 56 | -320.993878 | 8 | 53 | True | True | True | +0.000000 |
| genMR | A(relax) | 52 | -297.443432 | 15 | 38 | True | True | True | -0.150501 |
| handMR | A(relax) | 52 | -297.443358 | 15 | 35 | True | True | True | -0.150488 |
| adMR | A(relax) | 60 | -346.215252 | 15 | 40 | True | True | True | -0.151646 |
| clean | B(sp541) | 56 | -320.141996 | 1 | 53 | True | False | True | +0.000000 |
| genMR | B(sp541) | 52 | -296.400491 | 1 | 38 | True | False | True | -0.115953 |
| handMR | B(sp541) | 52 | -296.399816 | 1 | 35 | True | False | True | -0.115831 |
| adMR | B(sp541) | 60 | -345.368454 | 1 | 40 | True | False | True | -0.152565 |
| clean | C(sp861) | 56 | -321.038699 | 1 | 31 | True | False | True | +0.000000 |
| genMR | C(sp861) | 52 | -297.467857 | 1 | 34 | True | False | True | -0.146813 |
| handMR | C(sp861) | 52 | -297.467866 | 1 | 34 | True | False | True | -0.146814 |
| adMR | C(sp861) | 60 | -346.234264 | 1 | 35 | True | False | True | -0.146979 |

## Δγ・ε_k・Δγ_MACE との比

| X | Δγ_A | Δγ_B | Δγ_C | ε_k=|Δγ_C−Δγ_A| | Δγ_MACE | Δγ_A/Δγ_MACE | Δγ_B/Δγ_MACE | Δγ_C/Δγ_MACE |
|---|---|---|---|---|---|---|---|---|
| genMR | -0.150501 | -0.115953 | -0.146813 | 0.003688 | -0.162066 | +0.9286 | +0.7155 | +0.9059 |
| handMR | -0.150488 | -0.115831 | -0.146814 | 0.003673 | -0.162065 | +0.9286 | +0.7147 | +0.9059 |
| adMR | -0.151646 | -0.152565 | -0.146979 | 0.004667 | -0.199108 | +0.7616 | +0.7662 | +0.7382 |

## ゲート G-80-1

- θ = max(0.010, 3·ε_k(genMR)) = 0.011065 J/m²
- **verdict: STABLE**（Δγ_A=-0.150501 <= -θ(=0.011065)）
- 前段条件: genMR_relax・clean_relax・genMR_sp861・clean_sp861 の 4 本の収束 = relax:genMR=True, relax:clean=True, sp861:genMR=True, sp861:clean=True

## 記述量（verdict に影響しない）

- |Δγ_A(genMR) − Δγ_A(handMR)| = 0.000013（記述フラグ gen≠hand: False。θ 超なら True）
- Δγ_A(adMR) − Δγ_A(genMR) = -0.001145

### 緩和の原子別最大変位（POSCAR→CONTCAR・最小像）

| 名前 | 最大変位 (Å) | 原子 index(0始まり) | 平均変位 (Å) |
|---|---|---|---|
| clean | 0.1204 | 12 | 0.0378 |
| genMR | 0.1407 | 7 | 0.0583 |
| handMR | 0.1403 | 7 | 0.0584 |
| adMR | 0.1620 | 13 | 0.0404 |

段B は速報（MACE 幾何の単点）で判定に使わない。結果の解釈（ポスター文言）はここに書かない。
