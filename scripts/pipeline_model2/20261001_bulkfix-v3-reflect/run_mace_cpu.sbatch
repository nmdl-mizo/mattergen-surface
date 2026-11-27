#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3-cpu-task
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
# Generic wrapper that runs one python script of the mace-mh environment on CPU (hx nodes of the CPU cluster; no --time).
# Usage (on the CPU cluster login node): sbatch --output=<log> --error=<log> run_mace_cpu.sbatch <script.py> [args...]
#   Examples: s5_summary.py, s6_aggregate.py, s6_rowvac_control.py, cx_aggregate.py, each with --dry-run.
# Environment: same PY as SRC/scripts/a4_build.sbatch. The WT MatterGen (torch_scatter) does not run on hx, so it is not used here.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
PY=${PROJECT_ROOT}/miniconda3/envs/mace-mh/bin/python
[ "$#" -ge 1 ] || { echo "usage: run_mace_cpu.sbatch <script.py> [args...]" >&2; exit 2; }
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} cmd=$PY $*"
"$PY" "$@"
RC=$?
echo "RUN_MACE_CPU_DONE rc=$RC $(date)"
exit $RC
