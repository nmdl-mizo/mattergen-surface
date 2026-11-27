# DFT check of the Pt(110) 2x4 N=52 MR structure: summary

- Aggregated: `${PROJECT_ROOT}/fcc-surface/runs/20261006_pt110-n52-mr-dft/calc/<name>_{relax,sp541,sp861}/OUTCAR`. μ = -6.095686 (eV/atom), A = 88.60331625 Å^2
- Formula: Δγ(X) = [E(X) − E(clean) − (N_X − 56)·μ]/A × 16.02176634. E is the final energy(sigma->0) in the OUTCAR. clean is the value of the same stage
- The MACE lattice is kept as is in the DFT calculation (this is not the same quantity as the DFT lattice of -0.107 used earlier)

## Individual calculations

| name | stage | N | E_sigma0 (eV) | ionic | max SCF | timing | reached accuracy | converged | Δγ (J/m²) |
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

## Ratios to Δγ, ε_k and Δγ_MACE

| X | Δγ_A | Δγ_B | Δγ_C | ε_k=|Δγ_C−Δγ_A| | Δγ_MACE | Δγ_A/Δγ_MACE | Δγ_B/Δγ_MACE | Δγ_C/Δγ_MACE |
|---|---|---|---|---|---|---|---|---|
| genMR | -0.150501 | -0.115953 | -0.146813 | 0.003688 | -0.162066 | +0.9286 | +0.7155 | +0.9059 |
| handMR | -0.150488 | -0.115831 | -0.146814 | 0.003673 | -0.162065 | +0.9286 | +0.7147 | +0.9059 |
| adMR | -0.151646 | -0.152565 | -0.146979 | 0.004667 | -0.199108 | +0.7616 | +0.7662 | +0.7382 |

## Gate G-80-1

- θ = max(0.010, 3·ε_k(genMR)) = 0.011065 J/m²
- **verdict: STABLE** (Δγ_A=-0.150501 <= -θ(=0.011065))
- Precondition: convergence of the 4 runs genMR_relax, clean_relax, genMR_sp861 and clean_sp861 = relax:genMR=True, relax:clean=True, sp861:genMR=True, sp861:clean=True

## Descriptive quantities (do not affect the verdict)

- |Δγ_A(genMR) − Δγ_A(handMR)| = 0.000013 (descriptive flag gen≠hand: False. True if above θ)
- Δγ_A(adMR) − Δγ_A(genMR) = -0.001145

### Maximum displacement per atom in the relaxation (POSCAR→CONTCAR, minimum image)

| name | max displacement (Å) | atom index (0-based) | mean displacement (Å) |
|---|---|---|---|
| clean | 0.1204 | 12 | 0.0378 |
| genMR | 0.1407 | 7 | 0.0583 |
| handMR | 0.1403 | 7 | 0.0584 |
| adMR | 0.1620 | 13 | 0.0404 |

Stage B is a quick preliminary result (single point on the MACE geometry) and is not used for judgement. The interpretation of the results (poster wording) is not written here.
