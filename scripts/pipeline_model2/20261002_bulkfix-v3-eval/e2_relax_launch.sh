#!/bin/bash
#
# 設計図72 §3-2 段E2 の緩和の launcher（ジョブスクリプトではない）。V3/scripts/s6_relax_launch.sh の複写で、腕を L1〜L4・U にした。
# 各 SLURM ヘッド（gpuix→nfsix0-in／gpuxx2→nfsxx-in）上で bash 実行し、腕ごとに緩和 array を「1回だけ」投入する。
# 条件（§3-0）: MACE-MH-1（omat_pbe・float64、config の mace_model_path）、fmax 0.01、steps 1000、下 32 原子固定（config の nfix=32）。pipeline/relax_slabs.sbatch は変更しない。
# 使い方:
#   bash e2_relax_launch.sh --partition gpuix|gpuxx2 [--time HH:MM:SS] [--deps id1:id2:...] [--arms L1,L2,L3,L4,U] [--array-n M] [--dry-run]
#   gpuix は --time 必須（D3。値は E1 後に実績×1.5 で決める。未実測）、gpuxx2 は --time 禁止。tokyo・gpuyx・GPU12〜14 は不可。--deps は E1 の jobid（afterok。D21）で省略可（省略すると --dependency を付けない。E1 が完了済みなら省略する）。
#   array 本数 M の既定は 4（128 件/4 = 32 件/タスク。U は 64/4 = 16 件）。dry-run は英数字の名前の --deps を許す。
# 出力: 投入する sbatch 行を `[sbatch] ...` で表示。--dry-run 以外は腕ごとに `RELAX_JOBID_<arm>=<id>`。
#   結果: EV/relax/<arm>/shard_<i>/summary.csv と <arm>__gen_<idx>_relaxed.cif（parent = 腕名なので腕どうしで名前が衝突しない）。
# 環境変数 E2_RUN（ラン dir の差し替え。dry-run 専用）。
set -uo pipefail
PARTITION="" TIME="" DEPS="" ARMS="L1,L2,L3,L4,U" ARRAY_N=4 DRY=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --partition) PARTITION="${2:?}"; shift 2 ;;
    --time) TIME="${2:?}"; shift 2 ;;
    --deps) DEPS="${2:?}"; shift 2 ;;
    --arms) ARMS="${2:?}"; shift 2 ;;
    --array-n) ARRAY_N="${2:?}"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "FATAL: 未知の引数 $1" >&2; exit 2 ;;
  esac
done
case "$PARTITION" in
  gpuix) GRES="shard:23"; [ -n "$TIME" ] || { echo "FATAL: gpuix は --time 必須（D3。既定値なし）" >&2; exit 2; } ;;
  gpuxx2) GRES="gpu:1"; [ -z "$TIME" ] || { echo "FATAL: gpuxx2 に --time は付けない（D3）" >&2; exit 2; } ;;
  *) echo "FATAL: --partition は gpuix か gpuxx2（tokyo・gpuyx を含むそれ以外は不可）: '$PARTITION'" >&2; exit 2 ;;
esac
[ -z "$TIME" ] || [[ "$TIME" =~ ^([0-9]+-)?[0-9]{1,2}:[0-9]{2}:[0-9]{2}$ ]] || { echo "FATAL: --time の形式: $TIME" >&2; exit 2; }
[[ "$ARRAY_N" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: --array-n は正の整数: $ARRAY_N" >&2; exit 2; }
if [ -n "$DEPS" ]; then   # --deps 省略可（省略時は --dependency を付けない。依存先が完了済みだと afterok は投入時に拒否されるため）
  if [ "$DRY" = 1 ]; then
    [[ "$DEPS" =~ ^[A-Za-z0-9_]+(:[A-Za-z0-9_]+)*$ ]] || { echo "FATAL: --deps の形式（dry-run は id か英数字の名前を ':' 区切り）: '$DEPS'" >&2; exit 2; }
  else
    [[ "$DEPS" =~ ^[0-9]+(:[0-9]+)*$ ]] || { echo "FATAL: --deps は数字の jobid を ':' 区切り: '$DEPS'" >&2; exit 2; }
  fi
fi
IFS=',' read -r -a ARM_LIST <<< "$ARMS"
for a in "${ARM_LIST[@]}"; do case "$a" in L1|L2|L3|L4|U) : ;; *) echo "FATAL: 未知の腕: '$a'" >&2; exit 2 ;; esac; done

RUN="${E2_RUN:-${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval}"
PIPELINE=${PROJECT_ROOT}/fcc-surface/pipeline
LAST=$((ARRAY_N - 1))
TIME_OPT=(); [ -z "$TIME" ] || TIME_OPT=(--time="$TIME")
DEP_OPT=(); [ -z "$DEPS" ] || DEP_OPT=(--dependency="afterok:${DEPS}")
mkdir -p "$RUN/logs" 2>/dev/null || true
for ARM in "${ARM_LIST[@]}"; do
  export RELAX_CONFIG="$PIPELINE/configs/Pt110_cell24.json" RELAX_FILELIST="$RUN/gen/$ARM/filelist.txt" RELAX_OUT="$RUN/relax/$ARM"
  export RELAX_FMAX=0.01 RELAX_STEPS=1000 E2_ARM="$ARM" E2_RUN="$RUN"
  CMD=(sbatch --parsable --export=ALL --partition="$PARTITION" --gres="$GRES" ${TIME_OPT[@]+"${TIME_OPT[@]}"}
       --array="0-${LAST}" ${DEP_OPT[@]+"${DEP_OPT[@]}"} --job-name="v3ev-e2-relax-${ARM}"
       --output="$RUN/logs/e2_relax_${ARM}_%A_%a.out" --error="$RUN/logs/e2_relax_${ARM}_%A_%a.err" "$RUN/scripts/e2_relax_run.sbatch")
  echo "[sbatch] E2_ARM=$ARM RELAX_CONFIG=$RELAX_CONFIG RELAX_FILELIST=$RELAX_FILELIST RELAX_OUT=$RELAX_OUT RELAX_FMAX=$RELAX_FMAX RELAX_STEPS=$RELAX_STEPS ${CMD[*]}"
  if [ "$DRY" = 1 ]; then continue; fi
  [ -e "$RELAX_OUT" ] && { echo "FATAL: RELAX_OUT が既にある（再投入禁止）: $RELAX_OUT" >&2; exit 2; }
  JID=$("${CMD[@]}") || { echo "FATAL: $ARM の sbatch 失敗" >&2; exit 1; }
  echo "RELAX_JOBID_${ARM}=$JID"
done
[ "$DRY" = 1 ] && echo "(dry-run: 投入しない)"
exit 0
