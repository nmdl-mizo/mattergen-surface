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
# 設計図71 §3-1 段S0: 清浄上下対称スラブの緩和（MACE-MH-1・float64）。nfsix0-in の gpuix へ投入。
# ヘッダの転用元: SRC/scripts/a6_csv2ds.sbatch（gpuix・shard:6・--time=00:30:00）。
# --time の根拠（D3）: 設計図71 §3-1 5. が 00:30:00 と指定。56 原子の BFGS 緩和＋単点2回で数十秒の見込み。
# 環境: mace-mh（SRC/scripts/a4_build.sbatch の PY と同じ）。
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
