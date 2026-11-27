#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3ev-wtpy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12000M
# Wrapper that runs the python of the WT venv (with wandb; torch_scatter is not used) on CPU (hx nodes, no --time). Usage: sbatch run_wtpy.sbatch <script.py> [args...]
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
PY=${PROJECT_ROOT}/mattergen/.venv/bin/python
echo "started $(date) node=$(hostname) cmd=$PY $*"
"$PY" "$@"; RC=$?
echo "RUN_WTPY_DONE rc=$RC $(date)"; exit $RC
