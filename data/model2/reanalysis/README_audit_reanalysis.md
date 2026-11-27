# 20261112_jjap-audit-reanalysis

Part A of the audit reanalysis (descriptive reanalysis R1 to R6 of existing CSV/JSON files). The DFT part (Part B) is a separate run.

- Run: `cd scripts && for s in r*.py; do ulimit -v 4000000; timeout 600 /usr/bin/python3 $s || exit 1; done` (/usr/bin/python3, standard library only)
- Common part: `scripts/common.py` (hit, TIER, bootstrap. The reference definition of hit is runs/20261031_v3-nontrain-confirm/scripts/v105_gate.py)
- Results: `results/` (r1 to r6, and `witness_A.txt`, the raw output of the acceptance checks)
- Recomputation of N9: `${PROJECT_ROOT}/fcc-surface/paper/jjap-pt-surface/scratch/n09_fisher_recompute.py`
