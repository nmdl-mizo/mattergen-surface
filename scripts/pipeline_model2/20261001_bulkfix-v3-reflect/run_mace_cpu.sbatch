#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3-cpu-task
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
# 設計図71: CPU（nfsxx-in の hx17-22・--time なし）で mace-mh の python スクリプトを1本実行する汎用の包み。
# 使い方（nfsxx-in で）: sbatch --output=<log> --error=<log> run_mace_cpu.sbatch <script.py> [args...]
#   例: s5_summary.py・s6_aggregate.py・s6_rowvac_control.py・cx_aggregate.py とそれぞれの --dry-run。
# 環境: SRC/scripts/a4_build.sbatch と同じ PY。WT の MatterGen（torch_scatter）は hx では動かないので、ここでは使わない。
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
PY=${PROJECT_ROOT}/miniconda3/envs/mace-mh/bin/python
[ "$#" -ge 1 ] || { echo "usage: run_mace_cpu.sbatch <script.py> [args...]" >&2; exit 2; }
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} cmd=$PY $*"
"$PY" "$@"
RC=$?
echo "RUN_MACE_CPU_DONE rc=$RC $(date)"
exit $RC
