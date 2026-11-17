#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=gpuix
#SBATCH --gres=shard:6
#SBATCH --job-name=v3-dryrun-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20000M
#SBATCH --time=00:30:00
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/dryrun_gpu_job_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/dryrun_gpu_job_%j.err
# 設計図71 §5・依頼の「後段のスクリプトを作るだけ」: 後段スクリプトのドライラン（torch が要るので gpuix の計算ノードで。生成・学習はしない）。
#   gen_v3_run.sbatch（GEN_DRYRUN=1）を5腕、cx_gen.sbatch（CX_DRYRUN=1）を ctrl・hi22 で実行し、生出力を
#   V3/logs/dryrun_gen_v3.txt と CX/logs/dryrun_c1x_band.txt に保存する。--time=00:30:00（D3。ドライランは数分）。
set -uo pipefail
RUN=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect
CX=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-bandhi-causal
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
rc_all=0
{
  echo "# gen_v3_run.sbatch GEN_DRYRUN=1 $(date -Iseconds) node=$(hostname)"
  for A in smoke_t1 smoke_tm smoke_t3 aux_t1 aux_q01; do
    echo "--- arm=$A"
    GEN_DRYRUN=1 bash "$RUN/scripts/gen_v3_run.sbatch" --arm "$A" 2>&1 | grep -v "UserWarning\|Warning:\|torch.load\|warn" ; r=${PIPESTATUS[0]}
    echo "rc=$r"; [ "$r" -eq 0 ] || rc_all=1
  done
} > "$RUN/logs/dryrun_gen_v3.txt" 2>&1
{
  echo "# cx_gen.sbatch CX_DRYRUN=1 (c1x_band.py --plan-only) $(date -Iseconds) node=$(hostname)"
  for T in ctrl hi22; do
    echo "--- arm-tag=$T"
    CX_DRYRUN=1 bash "$CX/scripts/cx_gen.sbatch" --arm-tag "$T" 2>&1 | grep -v "UserWarning\|Warning:\|torch.load\|warn" ; r=${PIPESTATUS[0]}
    echo "rc=$r"; [ "$r" -eq 0 ] || rc_all=1
  done
} > "$CX/logs/dryrun_c1x_band.txt" 2>&1
cat "$RUN/logs/dryrun_gen_v3.txt" "$CX/logs/dryrun_c1x_band.txt"
echo "DRYRUN_GPU_DONE rc=$rc_all $(date)"
exit $rc_all
