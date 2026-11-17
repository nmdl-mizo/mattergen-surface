#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3-s1-top
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/s1_build_top_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/s1_build_top_%j.err
# 設計図71 §3-1b r3 段S1 再実行（CPU・nfsxx-in の hx17-22・--time なし）。ヘッダの転用元: SRC/scripts/a4_build.sbatch。
# 前提: V3/results/constants.json（gamma_top_asym を含む）。WT には触らない。constants.json に新キー（label_offset ほか）を追記する。
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
RUN=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect
SRC=${PROJECT_ROOT}/fcc-surface/runs/20260929_bulkfix-p2-cell24
WT=${PROJECT_ROOT}/mattergen/.claude/worktrees/bulkfix-cell23
PY=${PROJECT_ROOT}/miniconda3/envs/mace-mh/bin/python
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
"$PY" "$RUN/scripts/s1_build_top.py" --run "$RUN" --src "$SRC" 
RC=$?
echo "S1_SBATCH_DONE rc=$RC $(date)"
exit $RC
