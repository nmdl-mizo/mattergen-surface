#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3-s1-build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/s1_build_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/s1_build_%j.err
# Stage S1 (CPU, hx nodes of the CPU cluster, no --time). Header adapted from SRC/scripts/a4_build.sbatch.
# Prerequisite: V3/results/constants.json (gamma_clean_sym written by S0). Appends keys to num_atoms_distribution.py of WT (append only).
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
RUN=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect
SRC=${PROJECT_ROOT}/fcc-surface/runs/20260929_bulkfix-p2-cell24
WT=${MATTERGEN_MODEL2}
PY=${PROJECT_ROOT}/miniconda3/envs/mace-mh/bin/python
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
"$PY" "$RUN/scripts/s1_build.py" --run "$RUN" --src "$SRC" --wt "$WT"
RC=$?
echo "S1_SBATCH_DONE rc=$RC $(date)"
exit $RC
