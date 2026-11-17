#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=g99-sp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
# 設計図99 §3-A 4.（A-judge の前提）: 生成直後構造の MACE 単点（MACE-MH-1・omat_pbe・float64）。E_/scripts/e2_sp.sbatch の複写で、EV と腕の表を環境変数化した。
# e3_aggregate.py が sp/<arm>.csv を読む（gamma_pre・broken_pre (d)）ので、設計図99 の工程表には明示がないが A-judge の前に必要（実装者判断。報告に記載）。
# **partition・gres・time は #SBATCH に書かない**（投入側 CLI）: gpuix・--gres=shard:10・--time=00:30:00（E_ の実測: 5 腕 576 件で 72 s）。
# 環境変数（必須）: G_ROOT（サブ run のルート）、G_ARMS（"L1:128 L2:128 L3:128 L4:128 U:64" の形。腕名:件数）、G_TAG。
# 検査: 各腕で filelist の行数 = CSV の行数 = 期待、energy_eV に非有限が無いこと（sp_check.sh）。腕ごとの目印 $RUN/logs/sp_${G_TAG}_<arm>_DONE（既にあれば停止）。
set -uo pipefail
NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261026_bulkfix-v3-robustness
R1=$NFS/fcc-surface/runs/20260927_bulkfix-p1-pt
PY=$NFS/miniconda3/envs/mace-mh/bin/python
SPCHK="$RUN/scripts/sp_check.sh"
: "${G_ROOT:?}" "${G_ARMS:?}" "${G_TAG:?}"
case "$G_ROOT" in "$RUN"/*) : ;; *) echo "FATAL: G_ROOT が RUN 配下でない: $G_ROOT" >&2; exit 2 ;; esac
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} root=$G_ROOT arms=$G_ARMS"
. "$SPCHK" || { echo "FATAL: $SPCHK を読めない" >&2; exit 2; }
source "$NFS/miniconda3/etc/profile.d/conda.sh"
conda activate mace-mh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$G_ROOT/sp" "$RUN/logs"
"$PY" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib 10 || { echo "FATAL: VRAM 不足" >&2; exit 4; }
for spec in $G_ARMS; do
  A="${spec%%:*}"; EXP="${spec##*:}"
  F="$G_ROOT/gen/$A/filelist.txt"; OUT="$G_ROOT/sp/$A.csv"; DONE="$RUN/logs/sp_${G_TAG}_${A}_DONE"
  [ -e "$DONE" ] && { echo "FATAL: $DONE が既にある（再投入禁止）" >&2; exit 2; }
  [ -s "$F" ] && [ -e "$G_ROOT/gen/$A/ALL_DONE" ] || { echo "FATAL: $A の filelist／ALL_DONE が無い" >&2; exit 1; }
  [ "$(grep -c . "$F")" -eq "$EXP" ] || { echo "FATAL: $A の filelist の行数 != $EXP" >&2; exit 1; }
  [ -e "$OUT" ] && { echo "FATAL: $OUT が既に存在（上書き禁止）" >&2; exit 2; }
  "$PY" "$R1/scripts/p1_s4_sp.py" --filelist "$F" --out "$OUT" --device cuda
  rc=$?
  sp_arm_ok "$PY" "$OUT" "$EXP" "$rc"; chk=$?
  echo "arm=$A rc=$rc rows=${SP_ROWS-?} (期待 $EXP) ERR=${SP_NERR-?} sp_check_rc=$chk"
  if [ "$chk" -ne 0 ]; then echo "$((rc == 0 ? 9 : rc))" > "$DONE"; echo "FATAL: arm=$A の単点が不完全" >&2; exit 9; fi
  echo 0 > "$DONE"
done
echo "G_SP_DONE rc=0 $(date)"
