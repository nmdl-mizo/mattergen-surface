#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3ev-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
# Generic wrapper that runs one python script of the mace-mh env on CPU (hx nodes of the CPU cluster, no --time) (copy of V3/scripts/run_mace_cpu.sbatch).
# Usage (on the CPU cluster login node): sbatch --wait --output=<log> --error=<log> run_cpu.sbatch <script.py> [args...]
# MatterGen (WT venv, torch_scatter) does not run on hx (GLIBC_2.32 is missing). It is not used here.
# Environment: same PY as SRC/scripts/a3_topology_build.sbatch (topology_key24 has also been run in this env).
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
PY=${PROJECT_ROOT}/miniconda3/envs/mace-mh/bin/python
[ "$#" -ge 1 ] || { echo "usage: run_cpu.sbatch <script.py> [args...]" >&2; exit 2; }
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} cmd=$PY $*"
"$PY" "$@"
RC=$?
echo "RUN_CPU_DONE rc=$RC $(date)"
exit $RC
