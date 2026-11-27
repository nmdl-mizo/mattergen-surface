# R4: table of the 50 DFT structures (supplementary data)

- Input: `${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/dft/results/dft_table.csv` (50 rows with role=sample), and POSCAR and CONTCAR in the calculation directory `${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/dft/calc/<struct_id>/`
- dgamma_mlip = gamma_mace_post − 1.8949, δ_k = t_k − 1.8949 (t_k: ${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/targets.json. t_3=2.551676, t_4=2.798655)
- hit_mlip = |gamma_mace_post − t_k| ≤ 0.10, hit_dft_aligned = |delta_gamma_dft − δ_k| ≤ 0.10. The 10 U structures are expanded into 2 rows, k=3 and k=4 (the CSV has 60 rows)
- max_disp_dft_A = maximum over atoms of the displacement between POSCAR and CONTCAR (minimum image, 27-neighbour search) (Å)
- Selection rule (summary of d_select.py:5-6,63-68): from the post-relaxation eval_samples.csv of gen_s43, the first 10 indices i, in ascending order, for which broken_post is false in all four arms L1 to L4; for U, the first 10 indices i<64 with broken_post false, in ascending order (50 in total; the gamma and hit columns are not read)
- Implementation note: poscar_io.py imports numpy and so cannot be imported from /usr/bin/python3, so the same reading was reimplemented with the standard library (top of r4_dft50_si_table.py)

## Summary per arm (unconverged structures are not counted as outside the window but go in a separate column; x is the count among the converged, n_conv is the number of converged structures)

| arm | k | rows | converged n_conv | unconverged | hit_mlip x/n_conv | hit_dft_aligned x/n_conv |
|---|---|---|---|---|---|---|
| L1 | 1 | 10 | 10 | 0 | 3/10 | 4/10 |
| L2 | 2 | 10 | 10 | 0 | 3/10 | 3/10 |
| L3 | 3 | 10 | 10 | 0 | 2/10 | 1/10 |
| L4 | 4 | 10 | 10 | 0 | 2/10 | 0/10 |
| U | 3 | 10 | 10 | 0 | 0/10 | 1/10 |
| U | 4 | 10 | 10 | 0 | 0/10 | 0/10 |

- max_disp_dft_A: minimum 0.0196, maximum 2.6945 (60 rows)

## 50 structures (U is expanded into 2 rows)

| struct_id | arm | k | i | N | converged | gamma_mace_post | dgamma_mlip | delta_gamma_dft | δ_k | hit_mlip | hit_dft_aligned | max_disp_dft_A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s43_L1_0 | L1 | 1 | 0 | 55 | True | 2.309589 | 0.414689 | 0.395904 | 0.190464 | False | False | 0.1629 |
| s43_L1_1 | L1 | 1 | 1 | 57 | True | 2.052808 | 0.157908 | 0.179514 | 0.190464 | True | True | 0.1010 |
| s43_L1_2 | L1 | 1 | 2 | 55 | True | 2.212371 | 0.317471 | 0.310237 | 0.190464 | False | False | 0.0824 |
| s43_L1_3 | L1 | 1 | 3 | 56 | True | 2.130456 | 0.235556 | 0.214561 | 0.190464 | True | True | 0.0913 |
| s43_L1_4 | L1 | 1 | 4 | 56 | True | 2.008758 | 0.113858 | 0.119479 | 0.190464 | True | True | 0.0863 |
| s43_L1_5 | L1 | 1 | 5 | 58 | True | 1.922406 | 0.027506 | 0.046769 | 0.190464 | False | False | 0.0921 |
| s43_L1_6 | L1 | 1 | 6 | 57 | True | 1.971040 | 0.076140 | 0.094305 | 0.190464 | False | True | 0.0964 |
| s43_L1_7 | L1 | 1 | 7 | 56 | True | 1.894919 | 0.000019 | -0.000037 | 0.190464 | False | False | 0.0196 |
| s43_L1_8 | L1 | 1 | 8 | 54 | True | 1.853300 | -0.041600 | -0.035639 | 0.190464 | False | False | 0.0608 |
| s43_L1_9 | L1 | 1 | 9 | 57 | True | 2.225377 | 0.330477 | 0.336682 | 0.190464 | False | False | 0.0710 |
| s43_L2_0 | L2 | 2 | 0 | 55 | True | 2.079845 | 0.184945 | 0.194178 | 0.409797 | False | False | 0.0914 |
| s43_L2_1 | L2 | 2 | 1 | 57 | True | 2.074610 | 0.179710 | 0.203893 | 0.409797 | False | False | 0.0666 |
| s43_L2_2 | L2 | 2 | 2 | 55 | True | 2.333553 | 0.438653 | 0.434372 | 0.409797 | True | True | 0.4644 |
| s43_L2_3 | L2 | 2 | 3 | 56 | True | 2.230335 | 0.335435 | 0.347710 | 0.409797 | True | True | 0.0950 |
| s43_L2_4 | L2 | 2 | 4 | 56 | True | 1.917236 | 0.022336 | 0.025935 | 0.409797 | False | False | 0.0940 |
| s43_L2_5 | L2 | 2 | 5 | 58 | True | 2.039624 | 0.144724 | 0.164865 | 0.409797 | False | False | 0.0845 |
| s43_L2_6 | L2 | 2 | 6 | 57 | True | 2.058133 | 0.163233 | 0.164031 | 0.409797 | False | False | 0.0866 |
| s43_L2_7 | L2 | 2 | 7 | 56 | True | 2.226823 | 0.331923 | 0.345454 | 0.409797 | True | True | 0.1208 |
| s43_L2_8 | L2 | 2 | 8 | 54 | True | 2.128159 | 0.233259 | 0.229735 | 0.409797 | False | False | 0.1438 |
| s43_L2_9 | L2 | 2 | 9 | 57 | True | 2.130998 | 0.236098 | 0.231809 | 0.409797 | False | False | 0.0917 |
| s43_L3_0 | L3 | 3 | 0 | 55 | True | 2.187428 | 0.292528 | 0.290441 | 0.656776 | False | False | 0.0618 |
| s43_L3_1 | L3 | 3 | 1 | 57 | True | 2.385679 | 0.490779 | 0.476159 | 0.656776 | False | False | 0.1061 |
| s43_L3_2 | L3 | 3 | 2 | 55 | True | 1.997264 | 0.102364 | 0.099629 | 0.656776 | False | False | 0.0888 |
| s43_L3_3 | L3 | 3 | 3 | 56 | True | 2.541408 | 0.646508 | 0.468907 | 0.656776 | True | False | 1.8619 |
| s43_L3_4 | L3 | 3 | 4 | 56 | True | 2.501725 | 0.606825 | 0.585644 | 0.656776 | True | True | 0.0926 |
| s43_L3_5 | L3 | 3 | 5 | 58 | True | 2.728909 | 0.834009 | 0.811146 | 0.656776 | False | False | 0.0960 |
| s43_L3_6 | L3 | 3 | 6 | 57 | True | 2.100672 | 0.205772 | 0.216471 | 0.656776 | False | False | 0.1151 |
| s43_L3_7 | L3 | 3 | 7 | 56 | True | 2.433364 | 0.538464 | 0.468832 | 0.656776 | False | False | 1.4638 |
| s43_L3_8 | L3 | 3 | 8 | 54 | True | 1.875020 | -0.019880 | -0.019484 | 0.656776 | False | False | 0.0549 |
| s43_L3_9 | L3 | 3 | 9 | 57 | True | 2.216527 | 0.321627 | 0.321580 | 0.656776 | False | False | 0.1323 |
| s43_L4_0 | L4 | 4 | 0 | 55 | True | 1.997265 | 0.102365 | 0.099543 | 0.903755 | False | False | 0.0899 |
| s43_L4_1 | L4 | 4 | 1 | 57 | True | 2.852383 | 0.957483 | 0.022254 | 0.903755 | True | False | 2.6945 |
| s43_L4_2 | L4 | 4 | 2 | 55 | True | 2.285572 | 0.390672 | 0.391838 | 0.903755 | False | False | 0.1792 |
| s43_L4_3 | L4 | 4 | 3 | 56 | True | 2.173889 | 0.278989 | 0.283267 | 0.903755 | False | False | 0.1101 |
| s43_L4_4 | L4 | 4 | 4 | 56 | True | 2.882405 | 0.987505 | 0.636829 | 0.903755 | True | False | 1.3878 |
| s43_L4_5 | L4 | 4 | 5 | 58 | True | 2.558751 | 0.663851 | 0.649992 | 0.903755 | False | False | 0.0670 |
| s43_L4_6 | L4 | 4 | 6 | 57 | True | 1.967271 | 0.072371 | 0.083668 | 0.903755 | False | False | 0.0756 |
| s43_L4_7 | L4 | 4 | 7 | 56 | True | 1.985833 | 0.090933 | 0.125723 | 0.903755 | False | False | 0.1184 |
| s43_L4_8 | L4 | 4 | 8 | 54 | True | 1.853307 | -0.041593 | -0.035646 | 0.903755 | False | False | 0.0607 |
| s43_L4_9 | L4 | 4 | 9 | 57 | True | 2.394714 | 0.499814 | 0.485698 | 0.903755 | False | False | 0.1166 |
| s43_U_0 | U | 3 | 0 | 55 | True | 2.218135 | 0.323235 | 0.327778 | 0.656776 | False | False | 0.1644 |
| s43_U_0 | U | 4 | 0 | 55 | True | 2.218135 | 0.323235 | 0.327778 | 0.903755 | False | False | 0.1644 |
| s43_U_1 | U | 3 | 1 | 57 | True | 2.422063 | 0.527163 | 0.570967 | 0.656776 | False | True | 0.0685 |
| s43_U_1 | U | 4 | 1 | 57 | True | 2.422063 | 0.527163 | 0.570967 | 0.903755 | False | False | 0.0685 |
| s43_U_2 | U | 3 | 2 | 55 | True | 2.132776 | 0.237876 | 0.247990 | 0.656776 | False | False | 0.1072 |
| s43_U_2 | U | 4 | 2 | 55 | True | 2.132776 | 0.237876 | 0.247990 | 0.903755 | False | False | 0.1072 |
| s43_U_3 | U | 3 | 3 | 56 | True | 2.211448 | 0.316548 | 0.316596 | 0.656776 | False | False | 0.0532 |
| s43_U_3 | U | 4 | 3 | 56 | True | 2.211448 | 0.316548 | 0.316596 | 0.903755 | False | False | 0.0532 |
| s43_U_4 | U | 3 | 4 | 56 | True | 2.173959 | 0.279059 | 0.276346 | 0.656776 | False | False | 0.1187 |
| s43_U_4 | U | 4 | 4 | 56 | True | 2.173959 | 0.279059 | 0.276346 | 0.903755 | False | False | 0.1187 |
| s43_U_5 | U | 3 | 5 | 58 | True | 2.258555 | 0.363655 | 0.362523 | 0.656776 | False | False | 0.1248 |
| s43_U_5 | U | 4 | 5 | 58 | True | 2.258555 | 0.363655 | 0.362523 | 0.903755 | False | False | 0.1248 |
| s43_U_6 | U | 3 | 6 | 57 | True | 2.139003 | 0.244103 | 0.258284 | 0.656776 | False | False | 0.0940 |
| s43_U_6 | U | 4 | 6 | 57 | True | 2.139003 | 0.244103 | 0.258284 | 0.903755 | False | False | 0.0940 |
| s43_U_7 | U | 3 | 7 | 56 | True | 1.917285 | 0.022385 | 0.025908 | 0.656776 | False | False | 0.0961 |
| s43_U_7 | U | 4 | 7 | 56 | True | 1.917285 | 0.022385 | 0.025908 | 0.903755 | False | False | 0.0961 |
| s43_U_8 | U | 3 | 8 | 54 | True | 2.214366 | 0.319466 | 0.346486 | 0.656776 | False | False | 0.1237 |
| s43_U_8 | U | 4 | 8 | 54 | True | 2.214366 | 0.319466 | 0.346486 | 0.903755 | False | False | 0.1237 |
| s43_U_9 | U | 3 | 9 | 57 | True | 2.118906 | 0.224006 | 0.222856 | 0.656776 | False | False | 0.1015 |
| s43_U_9 | U | 4 | 9 | 57 | True | 2.118906 | 0.224006 | 0.222856 | 0.903755 | False | False | 0.1015 |
