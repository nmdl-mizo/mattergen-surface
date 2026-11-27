# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

# "n" is the number of atoms
# "p" is the probability of the number of atoms
NUM_ATOMS_DISTRIBUTIONS = {
    "ALEX_MP_20": [
        {"p": 0.0002303828963737732, "n": 1},
        {"p": 0.002804088967292211, "n": 2},
        {"p": 0.019342289742695216, "n": 3},
        {"p": 0.1636343889258233, "n": 4},
        {"p": 0.04668051158167732, "n": 5},
        {"p": 0.07808005476530565, "n": 6},
        {"p": 0.027247714272549548, "n": 7},
        {"p": 0.1150400537121267, "n": 8},
        {"p": 0.048984340545415055, "n": 9},
        {"p": 0.12620539622566992, "n": 10},
        {"p": 0.03577352703049611, "n": 11},
        {"p": 0.14591300741832927, "n": 12},
        {"p": 0.0060031200426537475, "n": 13},
        {"p": 0.028628366058675234, "n": 14},
        {"p": 0.02022761830161729, "n": 15},
        {"p": 0.04473213051520198, "n": 16},
        {"p": 0.0013033089566287742, "n": 17},
        {"p": 0.038699389814443035, "n": 18},
        {"p": 0.0070135136024644384, "n": 19},
        {"p": 0.04345679662456145, "n": 20},
    ],
    "KAWAGUCHI_2024": [
        {"p": 0.436, "n": 4, "intercalant": 1},
        {"p": 0.340, "n": 5, "intercalant": 1},
        {"p": 0.011, "n": 7, "intercalant": 1},
        {"p": 0.197, "n": 8, "intercalant": 2},
        {"p": 0.005, "n": 14, "intercalant": 2},
        {"p": 0.005, "n": 18, "intercalant": 2},
        {"p": 0.005, "n": 27, "intercalant": 3},
    ],
    "SURF": [
        {"p": 1.0, "n": 18, "surface": 9},
    ],
    "SURF_COMPREHENSIVE": [
        {'p': 0.7489655172413793, 'n': 18, 'surface': 9},
        {'p': 0.13448275862068965, 'n': 19, 'surface': 10},
        {'p': 0.09655172413793103, 'n': 17, 'surface': 8},
        {'p': 0.018620689655172412, 'n': 20, 'surface': 11},
        {'p': 0.001379310344827586, 'n': 16, 'surface': 7},
    ],
    "SURF_COMPREHENSIVE_FULL": [
        {'p': 0.7603997989837512, 'n': 18, 'surface': 9},
        {'p': 0.1633815400078173, 'n': 19, 'surface': 10},
        {'p': 0.07253336311351834, 'n': 17, 'surface': 8},
        {'p': 0.0020101624881344576, 'n': 16, 'surface': 7},
        {'p': 0.0016751354067787146, 'n': 20, 'surface': 11},
    ],
    "SURF_ALL_TRUE": [
        {"p": 1.0, "n": 18, "surface": 18},
    ],
    "SURF_NO_LABEL": [
        {"p": 1.0, "n": 18},
    ],
    "SURF_MERGED356": [
        {'p': 0.019662921348314606, 'n': 16, 'surface': 7},
        {'p': 0.13202247191011237, 'n': 17, 'surface': 8},
        {'p': 0.5421348314606742, 'n': 18, 'surface': 9},
        {'p': 0.20224719101123595, 'n': 19, 'surface': 10},
        {'p': 0.10393258426966293, 'n': 20, 'surface': 11},
    ],
    "GB": [
        {"p": 1.0, "n": 10, "interface": 5},
    ],
    "GB_ALL_TRUE": [
        {"p": 1.0, "n": 10, "interface": 10},
    ],
    "GB_NO_LABEL": [
        {"p": 1.0, "n": 10},
    ],
    "GB_4LAYER": [
        {"p": 1.0, "n": 20, "interface": 10},
    ],
    "GB_4LAYER_ALL_TRUE": [
        {"p": 1.0, "n": 20, "interface": 20},
    ],
    "GB_4LAYER_NO_LABEL": [
        {"p": 1.0, "n": 20},
    ],
    "GB_FULLCELL": [
        {"p": 0.76, "n": 144},
        {"p": 0.24, "n": 160},
    ],
    "SIGMA5_FULLCELL_60": [
        {"p": 1.0, "n": 60},
    ],
    "SURF_V3_FULLSLAB": [
        {"p": 0.01966, "n": 61},
        {"p": 0.13202, "n": 62},
        {"p": 0.54213, "n": 63},
        {"p": 0.20225, "n": 64},
        {"p": 0.10393, "n": 65},
    ],
    "SURF_AU110_174": [
        {'p': 0.005747126436781609, 'n': 16, 'surface': 7},
        {'p': 0.1206896551724138, 'n': 17, 'surface': 8},
        {'p': 0.5402298850574713, 'n': 18, 'surface': 9},
        {'p': 0.25287356321839083, 'n': 19, 'surface': 10},
        {'p': 0.08045977011494253, 'n': 20, 'surface': 11},
    ],
    "SURF_IR110_78": [
        {'p': 1.0, 'n': 18, 'surface': 9},
    ],
    "SURF_CU110_66": [
        {'p': 1.0, 'n': 18, 'surface': 9},
    ],
    "SURF_IR110_V2_138": [
        {'p': 0.014492753623188406, 'n': 16, 'surface': 7},
        {'p': 0.13768115942028986, 'n': 17, 'surface': 8},
        {'p': 0.5507246376811594, 'n': 18, 'surface': 9},
        {'p': 0.21739130434782608, 'n': 19, 'surface': 10},
        {'p': 0.07971014492753623, 'n': 20, 'surface': 11},
    ],
    # TRAJ-01 vanilla baseline: all structures have 110 atoms
    # (fixed; used for standard MatterGen generation without the GB mechanism). Existing entries
    # are unchanged; append only.
    "GB_CU11_110": [{"p": 1.0, "n": 110}],
    # Distribution for the v3 dataset: the 173 structures of v2 plus 6 structures of the vac3_adatom0 class (179 in total)
    # were re-split 80:10:10 (EPA-tertile stratified, seed=42; train = 143 structures). Probabilities are
    # derived from the measured n histogram of the train split {15:4,16:3,17:17,18:77,19:31,20:11}.
    # Source: step1_split_audit.train_n_histogram of the pre-flight results of that split
    # (measured and verified, 2026-09-01).
    # Existing keys (SURF_IR110_V2_138 etc.) are unchanged; append only.
    "SURF_IR110_V3_143": [
        {'p': 0.027972027972027972, 'n': 15, 'surface': 6},
        {'p': 0.02097902097902098, 'n': 16, 'surface': 7},
        {'p': 0.11888111888111888, 'n': 17, 'surface': 8},
        {'p': 0.5384615384615384, 'n': 18, 'surface': 9},
        {'p': 0.21678321678321677, 'n': 19, 'surface': 10},
        {'p': 0.07692307692307693, 'n': 20, 'surface': 11},
    ],
    "SURF_PT110_CELL23_93": [
        {'p': 0.03225806451612903, 'n': 10, 'surface': 4},
        {'p': 0.15053763440860216, 'n': 11, 'surface': 5},
        {'p': 0.44086021505376344, 'n': 12, 'surface': 6},
        {'p': 0.23655913978494625, 'n': 13, 'surface': 7},
        {'p': 0.13978494623655913, 'n': 14, 'surface': 8},
    ],
    "SURF_AU110_CELL23_100": [
        {'p': 0.03, 'n': 10, 'surface': 4},
        {'p': 0.14, 'n': 11, 'surface': 5},
        {'p': 0.47, 'n': 12, 'surface': 6},
        {'p': 0.22, 'n': 13, 'surface': 7},
        {'p': 0.14, 'n': 14, 'surface': 8},
    ],
    "SURF_IR110_CELL23_93": [
        {'p': 0.03225806451612903, 'n': 10, 'surface': 4},
        {'p': 0.15053763440860216, 'n': 11, 'surface': 5},
        {'p': 0.45161290322580644, 'n': 12, 'surface': 6},
        {'p': 0.22580645161290322, 'n': 13, 'surface': 7},
        {'p': 0.13978494623655913, 'n': 14, 'surface': 8},
    ],
    "SURF_CU110_CELL23_81": [
        {'p': 0.037037037037037035, 'n': 10, 'surface': 4},
        {'p': 0.14814814814814814, 'n': 11, 'surface': 5},
        {'p': 0.4567901234567901, 'n': 12, 'surface': 6},
        {'p': 0.20987654320987653, 'n': 13, 'surface': 7},
        {'p': 0.14814814814814814, 'n': 14, 'surface': 8},
    ],
    "SURF_AG110_CELL23_86": [
        {'p': 0.03488372093023256, 'n': 10, 'surface': 4},
        {'p': 0.1511627906976744, 'n': 11, 'surface': 5},
        {'p': 0.43023255813953487, 'n': 12, 'surface': 6},
        {'p': 0.23255813953488372, 'n': 13, 'surface': 7},
        {'p': 0.1511627906976744, 'n': 14, 'surface': 8},
    ],
    "SURF_PD110_CELL23_85": [
        {'p': 0.03529411764705882, 'n': 10, 'surface': 4},
        {'p': 0.1411764705882353, 'n': 11, 'surface': 5},
        {'p': 0.4470588235294118, 'n': 12, 'surface': 6},
        {'p': 0.23529411764705882, 'n': 13, 'surface': 7},
        {'p': 0.1411764705882353, 'n': 14, 'surface': 8},
    ],
    "SURF_RH110_CELL23_85": [
        {'p': 0.03529411764705882, 'n': 10, 'surface': 4},
        {'p': 0.15294117647058825, 'n': 11, 'surface': 5},
        {'p': 0.4470588235294118, 'n': 12, 'surface': 6},
        {'p': 0.2235294117647059, 'n': 13, 'surface': 7},
        {'p': 0.1411764705882353, 'n': 14, 'surface': 8},
    ],
    "SURF_CELL23_N9": [
        {'p': 1.0, 'n': 9, 'surface': 3},
    ],
    # Probabilities derived from the N counts of the new train split of the bulk-fixed v3 model (train.csv).
    # Source: split_summary.csv generated by the build script. 'surface' = N-32 (number of MASTER atoms).
    "SURF_PT110_CELL24_V3": [
        {'p': 0.003703703703703704, 'n': 53, 'surface': 21},
        {'p': 0.03580246913580247, 'n': 54, 'surface': 22},
        {'p': 0.13209876543209875, 'n': 55, 'surface': 23},
        {'p': 0.3802469135802469, 'n': 56, 'surface': 24},
        {'p': 0.2851851851851852, 'n': 57, 'surface': 25},
        {'p': 0.11851851851851852, 'n': 58, 'surface': 26},
        {'p': 0.044444444444444446, 'n': 59, 'surface': 27},
    ],
    # Auxiliary arm S6: p(52)=0.25; for N=53..59 the p of the key above multiplied by 0.75 (sum 1).
    "SURF_PT110_CELL24_V3_N52AUX": [
        {'p': 0.25, 'n': 52, 'surface': 20},
        {'p': 0.002777777777777778, 'n': 53, 'surface': 21},
        {'p': 0.026851851851851852, 'n': 54, 'surface': 22},
        {'p': 0.09907407407407406, 'n': 55, 'surface': 23},
        {'p': 0.2851851851851852, 'n': 56, 'surface': 24},
        {'p': 0.2138888888888889, 'n': 57, 'surface': 25},
        {'p': 0.08888888888888889, 'n': 58, 'surface': 26},
        {'p': 0.03333333333333333, 'n': 59, 'surface': 27},
    ],
}
