#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-e2-sp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e2_sp_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e2_sp_%j.err
# 設計図72 §3-2 段E2 の単点: 5 腕 576 件の生成直後構造の MACE 単点（MACE-MH-1・omat_pbe・float64。R1/scripts/p1_s4_sp.py をそのまま実行）→ EV/sp/<arm>.csv（file,energy_eV,n_atoms。腕ごとに別ファイル・C32）。
# **partition・gres・time は #SBATCH に書かない**（投入側 CLI。gpuix: --gres=shard:10 と --time=00:30:00（未実測の見積り。単点は 1 構造あたり 1 秒未満の見込み）／gpuxx2: --gres=gpu:1・--time なし）。GPU14・tokyo・gpuyx は不可。
# 前提: E1 の完走（EV/gen/<arm>/ALL_DONE と filelist.txt が 5 腕とも）。afterok 依存で投入するなら E1 の jobid を --dependency=afterok:<id> で渡す（同じクラスタ内に限る。D21）。
# 検査: 各腕で filelist の行数 = CSV の行数 = 期待（L 128・U 64）、energy_eV に ERR が無いこと（B3/§5b(ii) E_sp の有限性）。違反は rc≠0。腕ごとの目印 EV/logs/e2_sp_<arm>_DONE。環境変数 E2_DRYRUN=1 は解決済みの値だけ表示して終了。
# 環境変数 E2_EV: 合成入力のドライラン用に EV を差し替える（既定は本番の EV）。
set -uo pipefail
NFS=${PROJECT_ROOT}
EV="${E2_EV:-$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval}"
R1=$NFS/fcc-surface/runs/20260927_bulkfix-p1-pt
PY=$NFS/miniconda3/envs/mace-mh/bin/python
SPCHK="$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval/scripts/sp_check.sh"   # 単点 CSV 検査の共有関数（E1b と同じコード。EV を差し替えても本番のものを使う）
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} EV=$EV"
. "$SPCHK" || { echo "FATAL: $SPCHK を読めない" >&2; exit 2; }
if [ "${E2_DRYRUN-0}" = "1" ]; then
  for A in L1 L2 L3 L4 U; do echo "E2_DRYRUN arm=$A filelist=$EV/gen/$A/filelist.txt out=$EV/sp/$A.csv"; done; exit 0
fi
source "$NFS/miniconda3/etc/profile.d/conda.sh"
conda activate mace-mh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$EV/sp" "$EV/logs"
DEV=cuda
[ "${E2_DEVICE-}" = "cpu" ] && DEV=cpu     # 合成入力のドライランだけ CPU を許す
[ "$DEV" = "cuda" ] && { "$PY" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib 10 || { echo "FATAL: VRAM 不足" >&2; exit 4; }; }
for A in L1 L2 L3 L4 U; do
  case "$A" in U) EXP=64 ;; *) EXP=128 ;; esac
  F="$EV/gen/$A/filelist.txt"; OUT="$EV/sp/$A.csv"; DONE="$EV/logs/e2_sp_${A}_DONE"
  [ -e "$DONE" ] && { echo "FATAL: $DONE が既にある（再投入禁止）" >&2; exit 2; }
  [ -s "$F" ] && [ -e "$EV/gen/$A/ALL_DONE" ] || { echo "FATAL: $A の filelist／ALL_DONE が無い" >&2; exit 1; }
  [ "$(grep -c . "$F")" -eq "$EXP" ] || { echo "FATAL: $A の filelist の行数 != $EXP" >&2; exit 1; }
  [ -e "$OUT" ] && { echo "FATAL: $OUT が既に存在（上書き禁止）" >&2; exit 2; }
  "$PY" "$R1/scripts/p1_s4_sp.py" --filelist "$F" --out "$OUT" --device "$DEV"
  rc=$?
  # 検査は sp_check.sh の sp_arm_ok（件数は整数 1 つだけを返すものから取る。評価エラーも不合格に倒す fail-closed）。ERR 判定は energy_eV 列が有限の実数でない行数
  sp_arm_ok "$PY" "$OUT" "$EXP" "$rc"; chk=$?
  echo "arm=$A rc=$rc rows=${SP_ROWS-?} (期待 $EXP) ERR=${SP_NERR-?} sp_check_rc=$chk"
  if [ "$chk" -ne 0 ]; then echo "$((rc == 0 ? 9 : rc))" > "$DONE"; echo "FATAL: arm=$A の単点が不完全" >&2; exit 9; fi
  echo 0 > "$DONE"
done
echo "E2_SP_DONE rc=0 $(date)"
