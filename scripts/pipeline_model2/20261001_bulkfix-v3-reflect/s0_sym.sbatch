#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=gpuix
#SBATCH --gres=shard:6
#SBATCH --job-name=v3-s0-sym
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/s0_sym_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/s0_sym_%j.err
#
# Relaxation of the clean up-down symmetric slab (MACE-MH-1, float64). Submit to the gpuix partition.
# Header adapted from SRC/scripts/a6_csv2ds.sbatch (gpuix, shard:6, --time=00:30:00).
# --time rationale: 00:30:00 as specified; the BFGS relaxation of 56 atoms plus two single points is expected to take tens of seconds.
# Environment: mace-mh (same PY as in SRC/scripts/a4_build.sbatch).
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
RUN=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect
SRC=${PROJECT_ROOT}/fcc-surface/runs/20260929_bulkfix-p2-cell24
PY=${PROJECT_ROOT}/miniconda3/envs/mace-mh/bin/python
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
"$PY" "$RUN/scripts/s0_sym.py" --run "$RUN" --src "$SRC"
RC=$?
echo "S0_SBATCH_DONE rc=$RC $(date)"
exit $RC
