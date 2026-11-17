#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3ev-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
# 設計図72: CPU（nfsxx-in の hx17-22・--time なし）で mace-mh env の python スクリプトを1本実行する汎用の包み（V3/scripts/run_mace_cpu.sbatch の複写）。
# 使い方（nfsxx-in で）: sbatch --wait --output=<log> --error=<log> run_cpu.sbatch <script.py> [args...]
# MatterGen（WT の venv・torch_scatter）は hx では動かない（GLIBC_2.32 不足）。ここでは使わない。
# 環境: SRC/scripts/a3_topology_build.sbatch と同じ PY（topology_key24 もこの env で動いた実績）。
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
PY=${PROJECT_ROOT}/miniconda3/envs/mace-mh/bin/python
[ "$#" -ge 1 ] || { echo "usage: run_cpu.sbatch <script.py> [args...]" >&2; exit 2; }
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} cmd=$PY $*"
"$PY" "$@"
RC=$?
echo "RUN_CPU_DONE rc=$RC $(date)"
exit $RC
