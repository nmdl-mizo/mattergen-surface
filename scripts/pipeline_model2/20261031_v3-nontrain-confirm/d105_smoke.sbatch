#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=d105-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12000M
# Smoke test (d105_smoke.py). CPU (-p ix14-23, no --time).
set -uo pipefail
NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261031_v3-nontrain-confirm
PY=$NFS/miniconda3/envs/mace-mh/bin/python
export PYTHONDONTWRITEBYTECODE=1 V3R_EVAL_ROOT="$RUN"
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
"$PY" "$RUN/scripts/d105_smoke.py"
rc=$?
echo "D105_SMOKE_SBATCH_DONE rc=$rc $(date)"
exit "$rc"
