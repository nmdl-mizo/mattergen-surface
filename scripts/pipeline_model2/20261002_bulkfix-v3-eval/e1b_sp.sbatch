#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-e1b-sp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e1b_sp_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e1b_sp_%j.err
# 設計図72 r2 §3-1b 段E1b の単点: EV/gen_e749/{L1,L4}（各 64 件）の生成直後構造の MACE 単点（R1/scripts/p1_s4_sp.py）→ EV/sp_e749/<arm>.csv、続けて e1b_collect.py で EV/results/e749_samples.csv。緩和しない。
# **partition・gres・time は #SBATCH に書かない**（投入側 CLI。gpuix: --gres=shard:10 と --time=00:20:00（未実測の見積り。128 件・1 件 1 秒未満の見込み）／gpuxx2: --gres=gpu:1・--time なし）。GPU14・tokyo・gpuyx は不可。
# 前提: e1_gen_5arms.sbatch の E1b 段の完走（EV/gen_e749/{L1,L4}/ALL_DONE）。環境変数 E1B_EV: 合成入力のドライラン用に EV を差し替える。E1B_DEVICE=cpu は合成入力のドライランだけ。
set -uo pipefail
NFS=${PROJECT_ROOT}
EV="${E1B_EV:-$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval}"
R1=$NFS/fcc-surface/runs/20260927_bulkfix-p1-pt
PY=$NFS/miniconda3/envs/mace-mh/bin/python
SPCHK="$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval/scripts/sp_check.sh"   # 単点 CSV 検査の共有関数（E2 と同じコード）
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} EV=$EV"
. "$SPCHK" || { echo "FATAL: $SPCHK を読めない" >&2; exit 2; }
source "$NFS/miniconda3/etc/profile.d/conda.sh"
conda activate mace-mh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DEV=cuda; [ "${E1B_DEVICE-}" = "cpu" ] && DEV=cpu
[ "$DEV" = "cuda" ] && { "$PY" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib 10 || { echo "FATAL: VRAM 不足" >&2; exit 4; }; }
mkdir -p "$EV/sp_e749" "$EV/logs" "$EV/results"
for A in L1 L4; do
  F="$EV/gen_e749/$A/filelist.txt"; OUT="$EV/sp_e749/$A.csv"
  [ -s "$F" ] && [ -e "$EV/gen_e749/$A/ALL_DONE" ] || { echo "FATAL: $A の filelist／ALL_DONE が無い" >&2; exit 1; }
  [ "$(grep -c . "$F")" -eq 64 ] || { echo "FATAL: $A の filelist の行数 != 64" >&2; exit 1; }
  [ -e "$OUT" ] && { echo "FATAL: $OUT が既に存在（上書き禁止）" >&2; exit 2; }
  "$PY" "$R1/scripts/p1_s4_sp.py" --filelist "$F" --out "$OUT" --device "$DEV"; rc=$?
  # 検査は sp_check.sh の sp_arm_ok（e2_sp.sbatch と同じ。ERR≥1・rc≠0・行数≠64・件数が整数でない、のどれでも FATAL）
  sp_arm_ok "$PY" "$OUT" 64 "$rc"; chk=$?
  echo "arm=$A rc=$rc rows=${SP_ROWS-?} ERR=${SP_NERR-?} sp_check_rc=$chk"
  [ "$chk" -eq 0 ] || { echo "FATAL: arm=$A の単点が不完全" >&2; exit 9; }
done
if [ -n "${E1B_EV-}" ]; then
  "$PY" "$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval/scripts/e1b_collect.py" --ev "$EV" --out "$EV/results/e749_samples.csv"
else
  "$PY" "$EV/scripts/e1b_collect.py"
fi
rc=$?
echo "E1B_SP_DONE rc=$rc $(date)"; exit $rc
