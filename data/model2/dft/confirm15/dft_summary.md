# Summary of the 15 DFT calculations

- Window: |gamma_dft_abs − t_k| ≤ 0.10 (t_3 = 2.5516762083896127, t_4 = 2.798655087213802). "Remains in the window in DFT" = converged ∧ inside the window.
- The denominator is the number of selected structures (unconverged ones are counted, not excluded). Residual = gamma_dft_abs − gamma_mace_post; statistics use converged rows only.
- These are descriptive quantities, not a judgement gate. No ordering comparison between L3 and L4 is written.

## Group L3
- Selected: 5
- Converged: 5 / 5 (unconverged 0)
- Residual (5 converged): median -0.0095, range [-0.3753, +0.0200] J/m^2
- Number remaining in the window in DFT (k=3, t_3): 4 / 5 (converged denominator 5)

## Group L4
- Selected: 5
- Converged: 4 / 5 (unconverged 1)
- Residual (4 converged): median -0.3941, range [-0.7383, -0.0061] J/m^2
- Number remaining in the window in DFT (k=4, t_4): 2 / 5 (converged denominator 4)

## Group U
- Selected: 5
- Converged: 5 / 5 (unconverged 0)
- Residual (5 converged): median -0.0060, range [-0.7382, +0.0576] J/m^2
- Number remaining in the window in DFT (k=3, t_3; 4 rows with 3 in k_hit): 3 / 4 (converged denominator 4)
- Number remaining in the window in DFT (k=4, t_4; 1 row with 4 in k_hit): 0 / 1 (converged denominator 1)

