#!/bin/bash
#
# 設計図71 §3-7 4.: 段S6 の緩和の launcher（ジョブスクリプトではない）。SRC/scripts/c2_relax_launch.sh（設計図67 §3-4）の複写で、
# 入出力だけ差し替えた。各 SLURM ヘッド（gpuix→nfsix0-in／gpuxx2→nfsxx-in）上で bash 実行し、腕ごとに緩和 array を「1回だけ」投入する。
# 投入するのは s6_relax_run.sbatch（腕の生成物の実在・件数を検査して、正本 pipeline/relax_slabs.sbatch を bash で呼ぶだけの薄い包み）。
# pipeline/relax_slabs.sbatch は変更しない。配列は分割投入しない（SLURM_ARRAY_TASK_COUNT が --shard i/N の分母）。
# 条件は設計図71 §3-7 4.: MACE-MH-1（omat_pbe・float64、config の mace_model_path）、fmax 0.01、steps 1000、下 32 原子固定（config の nfix=32）。
#
# 使い方:
#   bash s6_relax_launch.sh --arm aux_t1|aux_q01 --partition gpuix|gpuxx2 [--time HH:MM:SS] --deps id1:id2:... [--array-n M] [--dry-run]
#   gpuix は --time 必須、gpuxx2 は --time 禁止（D3）。tokyo・gpuyx は不可。array 本数 M の既定は 4（128 件/4 = 32 件/タスク。実装者判断。
#   c2 は 544 件/12 ≒ 45 件/タスク）。afterok の依存は生成ジョブの id（D21: 投入時指定。dry-run は英数字の名前も可）。
# 出力: 投入する sbatch 行を `[sbatch] ...` で表示。--dry-run 以外は sbatch --parsable の ID を `RELAX_JOBID=<id>` で表示。
#   結果: V3/relax_gen/<arm>/shard_<i>/summary.csv と <parent>__gen_<idx>_relaxed.cif（parent = 腕名なので腕どうしで名前が衝突しない）。
set -uo pipefail

ARM="" PARTITION="" TIME="" DEPS="" ARRAY_N=4 DRY=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --arm) ARM="${2:?}"; shift 2 ;;
    --partition) PARTITION="${2:?}"; shift 2 ;;
    --time) TIME="${2:?}"; shift 2 ;;
    --deps) DEPS="${2:?}"; shift 2 ;;
    --array-n) ARRAY_N="${2:?}"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "FATAL: 未知の引数 $1" >&2; exit 2 ;;
  esac
done
case "$ARM" in aux_t1|aux_q01) : ;; *) echo "FATAL: --arm は aux_t1 か aux_q01: '$ARM'" >&2; exit 2 ;; esac
case "$PARTITION" in
  gpuix)
    GRES="shard:23"
    [ -n "$TIME" ] || { echo "FATAL: gpuix は --time 必須（D3。既定値なし）" >&2; exit 2; } ;;
  gpuxx2)
    GRES="gpu:1"
    [ -z "$TIME" ] || { echo "FATAL: gpuxx2 に --time は付けない（D3）" >&2; exit 2; } ;;
  *) echo "FATAL: --partition は gpuix か gpuxx2（tokyo・gpuyx を含むそれ以外は不可）: '$PARTITION'" >&2; exit 2 ;;
esac
[ -z "$TIME" ] || [[ "$TIME" =~ ^([0-9]+-)?[0-9]{1,2}:[0-9]{2}:[0-9]{2}$ ]] || { echo "FATAL: --time の形式: $TIME" >&2; exit 2; }
[[ "$ARRAY_N" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: --array-n は正の整数: $ARRAY_N" >&2; exit 2; }
if [ "$DRY" = 1 ]; then
  [[ "$DEPS" =~ ^[A-Za-z0-9_]+(:[A-Za-z0-9_]+)*$ ]] || { echo "FATAL: --deps の形式（dry-run は id か英数字の名前を ':' 区切り）: '$DEPS'" >&2; exit 2; }
else
  [[ "$DEPS" =~ ^[0-9]+(:[0-9]+)*$ ]] || { echo "FATAL: --deps は数字の jobid を ':' 区切り: '$DEPS'" >&2; exit 2; }
fi

RUN=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect
PIPELINE=${PROJECT_ROOT}/fcc-surface/pipeline
LAST=$((ARRAY_N - 1))

export RELAX_CONFIG="$PIPELINE/configs/Pt110_cell24.json"
export RELAX_FILELIST="$RUN/gen/$ARM/filelist.txt"      # gen_v3.py が書く（s6_relax_run.sbatch が実行時に件数を検査する。D21(b)）
export RELAX_OUT="$RUN/relax_gen/$ARM"
export RELAX_FMAX=0.01
export RELAX_STEPS=1000
export S6_ARM="$ARM"

TIME_OPT=()
[ -z "$TIME" ] || TIME_OPT=(--time="$TIME")
CMD=(sbatch --parsable --export=ALL --partition="$PARTITION" --gres="$GRES" ${TIME_OPT[@]+"${TIME_OPT[@]}"}
     --array="0-${LAST}" --dependency="afterok:${DEPS}" --job-name="v3-s6-relax-${ARM}"
     --output="$RUN/logs/s6_relax_${ARM}_%A_%a.out" --error="$RUN/logs/s6_relax_${ARM}_%A_%a.err"
     "$RUN/scripts/s6_relax_run.sbatch")

ENVS="S6_ARM=$S6_ARM RELAX_CONFIG=$RELAX_CONFIG RELAX_FILELIST=$RELAX_FILELIST RELAX_OUT=$RELAX_OUT RELAX_FMAX=$RELAX_FMAX RELAX_STEPS=$RELAX_STEPS"
echo "[sbatch] $ENVS ${CMD[*]}"
if [ "$DRY" = 1 ]; then
  echo "(dry-run: 投入しない)"
  exit 0
fi

[ -e "$RELAX_OUT" ] && { echo "FATAL: RELAX_OUT が既にある（再投入禁止）: $RELAX_OUT" >&2; exit 2; }
mkdir -p "$RUN/logs"
JID=$("${CMD[@]}") || { echo "FATAL: sbatch 失敗" >&2; exit 1; }
echo "RELAX_JOBID=$JID"
