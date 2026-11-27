#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3-s1-top
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/s1_build_top_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/s1_build_top_%j.err
# Stage S1 re-run (CPU, hx nodes of the CPU cluster, no --time). Header adapted from SRC/scripts/a4_build.sbatch.
# Prerequisite: V3/results/constants.json (containing gamma_top_asym). WT is not touched. New keys (label_offset etc.) are appended to constants.json.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
RUN=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect
SRC=${PROJECT_ROOT}/fcc-surface/runs/20260929_bulkfix-p2-cell24
WT=${MATTERGEN_MODEL2}
PY=${PROJECT_ROOT}/miniconda3/envs/mace-mh/bin/python
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
"$PY" "$RUN/scripts/s1_build_top.py" --run "$RUN" --src "$SRC" 
RC=$?
echo "S1_SBATCH_DONE rc=$RC $(date)"
exit $RC
