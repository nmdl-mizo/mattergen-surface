#!/bin/bash
#SBATCH --get-user-env
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16000M
# Arm A (w=0 unconditional 1,024 requests): matching of the gen_23 type with StructureMatcher is applied. Copied script scripts/gen23_match.py (the differences from the original 20261127_acsurf-s42-resample are 3 points).
# CPU partition, so --time is not given (D3 of the authors' internal rules). The env is the same mace-mh python as the original witness_gen23.sbatch.
#   (1) arm A     : --uncond-as-cond (all rows cond=uncond are the population)
#   (2) positive control : the old production gen-epasurf-s42-20260808 with the same arguments as the original (no flag) -> should agree with the production entry of gen23_match_existing.json
set -uo pipefail
R=${PROJECT_ROOT}/fcc-surface/runs/20261204_w0-arm-a-gen23-match
PM=${PROJECT_ROOT}/pt-surface-model-for-paper
PY=${PROJECT_ROOT}/miniconda3/envs/mace-mh/bin/python
[ -n "${SLURM_JOB_ID-}" ] || { echo "FATAL: run only through sbatch (D1 of the authors' internal rules)" >&2; exit 2; }
ulimit -v 16000000; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$R" || exit 3
mkdir -p results logs
echo "Job started: $(date) JobID=$SLURM_JOB_ID Node=${SLURMD_NODENAME-none}"
echo "=== (1) arm A ==="
$PY scripts/gen23_match.py --uncond-as-cond --gen gen-epasurf-s42-w0kept-20261119 --root $PM --n-req 1024 \
  --novelty-config $PM/config/pipeline.yaml --out $R/results/gen23_match_armA.json 2>&1 | tee $R/logs/gen23_match_armA.log
rcA=${PIPESTATUS[0]}
echo "=== (2) positive control (prod s42, original semantics) ==="
$PY scripts/gen23_match.py --gen gen-epasurf-s42-20260808 --root $PM \
  --novelty-config $PM/config/pipeline.yaml --out $R/results/gen23_match_poscontrol_prod.json 2>&1 | tee $R/logs/gen23_match_poscontrol_prod.log
rcP=${PIPESTATUS[0]}
echo "rcA=$rcA rcP=$rcP $(date)"
[ "$rcA" -eq 0 ] && [ "$rcP" -eq 0 ]
