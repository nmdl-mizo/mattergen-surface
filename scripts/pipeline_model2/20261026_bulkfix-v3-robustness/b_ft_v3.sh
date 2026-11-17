#!/bin/bash
# b_ft_v3.sh — 設計図71 §3-4: バルク固定 v3（反射 z・欠陥側 γ 絶対値）の学習 runner。SRC/scripts/b_ft_gpu12.sh の複写。
# 元（設計図66 §2-1）: 段B（全体 FT）を GPU12（SLURM 外・単一 GPU）で1本実行する runner。
# 設計図71 での差分は次の4点だけ（それ以外は元のまま。VRAM 空き待ち・WT 検査・出力先既存で停止もそのまま）:
#   (1) RUN を V3（20261001_bulkfix-v3-reflect）へ。(2) CONFIG_NAME を finetune-surface-inpainting-fullft-rolealways-v3reflect へ
#   （WT/mattergen/conf の新 yaml。corruption=SurfaceReflectedVESDE・loss=SurfaceReflectMaterialsLoss）。
#   (3) ホスト検査を gpu12 だけから gpu12/gpu13/gpu14 のいずれかへ広げた（b_ft_gpu13.sh が gpu12 版の複製で hostname だけ変えたのと
#       同じ趣旨。投入先は jobrunner が compute hub で決める）。直 SSH 起動前に compute_hub.py claim、載ったら release（slurm-utils SKILL）。
#   (4) 正常終了（rc=0）のとき runner_guards の write-done-marker で完了マーカ B_FT_<mode>_ALL_DONE を OUTPUT_DIR に書く
#       （設計図71 §3-4 4.・AC-S4-4。成果物 = *last.ckpt が1件以上。書けなければ rc=4）。
# 想定する引数（設計図71 §3-3・§3-4）:
#   --dataset-name Pt_110_gammaabs_cell24_v3 --cache-root ${PROJECT_ROOT}/mattergen/.claude/worktrees/bulkfix-cell23/datasets/cache
#   --out ${PROJECT_ROOT}/mattergen/.claude/worktrees/bulkfix-cell23/outputs/Pt_110_gammaabs_cell24_v3reflect_seed42
#   smoke は --max-epochs 2、prod は --max-epochs 750。期待される global_step = 750*ceil(ceil(n_train/16)/4)（V3/results/constants.json の
#   expected_global_step。n_train=810 -> 9750）。
# 承認（ユーザー発言・逐語）: 2026-09-30 10:0x「段BはGPU12で進めて、w=3は足さない」
#
# 使い方（GPU12 上で実行。ssh GPU12-in 経由）:
#   bash b_ft_v3.sh --mode smoke|prod --dataset-name <名前> --cache-root <cache の親> --out <出力先> \
#                      --max-epochs N --seed N [--resume <ckpt>]   （設計図99: --seed 必須）
#
# 起動行の転記元: runs/20260927_bulkfix-p1-pt/scripts/p1_s2_ft.sbatch
#   :33-42（mattergen_base の単一 last.ckpt 検査）、:44-50（出力先の既存検査）、:52-70（activate・環境変数・
#   mattergen.__file__ の記録）、:72-78（mattergen-finetune）。
#   変更点は次の3つのみ: --config-name finetune-surface-inpainting-fullft-rolealways、データの場所と名前、
#   trainer.max_epochs と +seed=42（＋ --resume 時の +resume_ckpt_path）。
#   hydra.run.dir は p1_s2_ft.sbatch のまま。r2（設計図66 §4c）: 実効 64 のため accumulate=4 と batch_size.train/val/test=16 を上書き。
#   check_val_every_n_epoch は min(5, max_epochs)（設定の既定 5。max_epochs < 5 のときだけ下げる。
#   2026-09-24 の 6930821 は 5 > 1 で checkpoint が保存されなかった）。
#
# 目印（RUN/logs/）: b_ft_<mode>.{out,err}（追記）、b_ft_<mode>.pid、b_ft_<mode>_DONE（中身 rc）、
#   b_ft_<mode>_ABORT、b_ft_<mode>_vram.log（60 秒ごとの GPU 全体の memory.used）、
#   b_ft_<mode>_vram_summary.txt（起動ごとに1行: baseline・peak・own_peak）。
# 環境変数 B_FT_DRYRUN=1: 実行せず解決済みの引数と環境変数だけ表示する（GPU 確認・待機・出力先作成もしない）。
set -uo pipefail

NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261026_bulkfix-v3-robustness   # 設計図99: 複写元は V3（20261001_bulkfix-v3-reflect）。V3/logs の DONE・vram_summary を上書き・削除しないよう RUN だけ新 run に替えた（実装者判断）
LOGS=$RUN/logs
WT="$NFS/mattergen/.claude/worktrees/bulkfix-cell23"
VENV="$NFS/mattergen/.venv"
MODEL_PATH="$NFS/mattergen/outputs/mattergen_base"
CONFIG_NAME=finetune-surface-inpainting-fullft-rolealways-v3reflect

MODE="" DSNAME="" CACHE_ROOT="" OUTPUT_DIR="" MAX_EPOCHS="" RESUME="" SEED=""   # 設計図99 §3-B 1.: SEED は必須引数（元は SEED=42 固定）
while [ "$#" -gt 0 ]; do
  case "$1" in
    --mode) MODE="${2:?}"; shift 2 ;;
    --dataset-name) DSNAME="${2:?}"; shift 2 ;;
    --cache-root) CACHE_ROOT="${2:?}"; shift 2 ;;
    --out) OUTPUT_DIR="${2:?}"; shift 2 ;;
    --max-epochs) MAX_EPOCHS="${2:?}"; shift 2 ;;
    --resume) RESUME="${2:?}"; shift 2 ;;
    --seed) SEED="${2:?}"; shift 2 ;;
    *) echo "ERROR: 未知の引数 $1" >&2; exit 2 ;;
  esac
done
case "$MODE" in smoke|prod) : ;; *) echo "ERROR: --mode は smoke か prod" >&2; exit 2 ;; esac
[ -n "$SEED" ] || { echo "FATAL: --seed は必須（指定がなければ停止。既定値に落とさない）" >&2; exit 2; }
case "$SEED" in ''|*[!0-9]*) echo "FATAL: --seed は整数: '$SEED'" >&2; exit 2 ;; esac
[ -n "$DSNAME" ] && [ -n "$CACHE_ROOT" ] && [ -n "$OUTPUT_DIR" ] && [ -n "$MAX_EPOCHS" ] \
  || { echo "ERROR: --dataset-name --cache-root --out --max-epochs は必須" >&2; exit 2; }
case "$MAX_EPOCHS" in ''|*[!0-9]*) echo "ERROR: --max-epochs は整数" >&2; exit 2 ;; esac
[ "$MAX_EPOCHS" -ge 1 ] || { echo "ERROR: --max-epochs >= 1" >&2; exit 2; }
DATA_ROOT="$CACHE_ROOT/$DSNAME"
CHECK_VAL=$(( MAX_EPOCHS < 5 ? MAX_EPOCHS : 5 ))
DRYRUN="${B_FT_DRYRUN-0}"

# GPU12 は単一 GPU（index 0）。フォールバック構文は使わず明示固定する（LESSONS D19）。
export CUDA_VISIBLE_DEVICES=0

if [ "$DRYRUN" != "1" ]; then
  # 統括機・計算ノードでの誤実行を防ぐ（D1）。直 SSH GPU（gpu12/gpu13/gpu14）上でのみ動く。
  case "$(hostname)" in gpu12|gpu13|gpu14) : ;; *) echo "FATAL: hostname=$(hostname) は gpu12/13/14 でない" >&2; exit 2 ;; esac
  mkdir -p "$LOGS"
  exec >> "$LOGS/b_ft_${MODE}.out" 2>> "$LOGS/b_ft_${MODE}.err"
  echo "$$" > "$LOGS/b_ft_${MODE}.pid"
fi
ABORTFILE="$LOGS/b_ft_${MODE}_ABORT"
DONEFILE="$LOGS/b_ft_${MODE}_DONE"
VRAMLOG="$LOGS/b_ft_${MODE}_vram.log"
VRAMSUM="$LOGS/b_ft_${MODE}_vram_summary.txt"

log() { echo "$(date -Iseconds) [b_ft $MODE] $*"; }

vram_used_mib() { nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
vram_total_mib() { nvidia-smi --id=0 --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' '; }

# 閾値: smoke は 16,000 MiB。prod は「smoke の実測の最大使用量 × 1.3」
#   （smoke の own_peak = 実行中の GPU 全体の最大 memory.used − 起動直前の memory.used の最大値。
#    smoke を経ずに、または smoke が rc=0 でなければ prod は起動しない）。
if [ "$MODE" = "smoke" ]; then
  THRESHOLD=16000
else
  SMOKE_SUM="$LOGS/b_ft_smoke_vram_summary.txt"
  SMOKE_DONE="$LOGS/b_ft_smoke_DONE"
  if [ "$DRYRUN" != "1" ]; then
    [ -s "$SMOKE_SUM" ] && [ -s "$SMOKE_DONE" ] && grep -q '^0$\|rc=0' "$SMOKE_DONE" \
      || { log "FATAL: smoke の DONE(rc=0)／vram_summary が無い。prod は smoke を経ずに起動しない"; exit 2; }
  fi
  if [ -s "$SMOKE_SUM" ]; then
    OWN=$(awk '{for(i=1;i<=NF;i++) if($i ~ /^own_peak=/){split($i,a,"="); if(a[2]+0>m) m=a[2]+0}} END{print m+0}' "$SMOKE_SUM")
  else
    OWN=0
  fi
  # 2026-09-30 14:4x 追記: gpuix の smoke 集計には own_peak= が無いため、b_ft_smoke_vram.log の実測差（69011−33332=35679）を環境変数で渡す
  [ -n "${B_FT_OWN_PEAK_MIB-}" ] && OWN="$B_FT_OWN_PEAK_MIB"
  THRESHOLD=$(awk -v o="$OWN" 'BEGIN{t=o*1.3; printf "%d", (t==int(t))?t:int(t)+1}')
  [ "$DRYRUN" = "1" ] || [ "$THRESHOLD" -gt 0 ] || { log "FATAL: smoke の own_peak が 0"; exit 2; }
fi
WAIT_SEC=300
MAX_CHECKS=24

echo "=== b_ft_v3 START $(date -Iseconds) host=$(hostname) pid=$$ mode=$MODE dataset=$DATA_ROOT out=$OUTPUT_DIR max_epochs=$MAX_EPOCHS check_val=$CHECK_VAL resume=${RESUME:-none} threshold_free_mib=$THRESHOLD ==="

RESUME_ARG=()
[ -n "$RESUME" ] && RESUME_ARG=("+resume_ckpt_path=$RESUME")

if [ "$DRYRUN" = "1" ]; then
  echo "[dry] env: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES PYTHONPATH=$WT PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline"
  echo "[dry] cmd: mattergen-finetune --config-name $CONFIG_NAME adapter.model_path=$MODEL_PATH data_module.root_dir=$DATA_ROOT trainer.accumulate_grad_batches=4 data_module.batch_size.train=16 data_module.batch_size.val=16 data_module.batch_size.test=16 trainer.max_epochs=$MAX_EPOCHS trainer.check_val_every_n_epoch=$CHECK_VAL hydra.run.dir=$OUTPUT_DIR +seed=$SEED ${RESUME_ARG[*]:-}"
  exit 0
fi

# mattergen_base checkpoint が単一(last.ckpt)であることの検査（p1_s2_ft.sbatch:33-42）
ckpt_dir="$MODEL_PATH/checkpoints"
ckpt_list=$(ls -A "$ckpt_dir" 2>/dev/null)
ckpt_count=$(printf '%s\n' "$ckpt_list" | grep -c . || true)
if [ "$ckpt_count" -ne 1 ] || [ "$ckpt_list" != "last.ckpt" ]; then
  echo "FATAL: $ckpt_dir is not a single last.ckpt (found: $ckpt_list)" >&2
  echo "1" > "$DONEFILE"; exit 1
fi
[ -d "$DATA_ROOT/train" ] && [ -d "$DATA_ROOT/val" ] || { echo "FATAL: $DATA_ROOT に train/val が無い" >&2; echo "1" > "$DONEFILE"; exit 1; }

# 出力先が既に存在したら非ゼロ終了（p1_s2_ft.sbatch:44-49。残置 ckpt 混入事故の再発防止）。--resume のときは外す。
if [ -z "$RESUME" ]; then
  if [ -e "$OUTPUT_DIR" ]; then
    echo "FATAL: OUTPUT_DIR already exists: $OUTPUT_DIR" >&2
    echo "1" > "$DONEFILE"; exit 1
  fi
else
  [ -s "$RESUME" ] || { echo "FATAL: --resume の ckpt が無い: $RESUME" >&2; echo "1" > "$DONEFILE"; exit 1; }
  [ -d "$OUTPUT_DIR" ] || { echo "FATAL: --resume なのに出力先が無い: $OUTPUT_DIR" >&2; echo "1" > "$DONEFILE"; exit 1; }
fi

# 開始前の空き VRAM 実測（足りなければ5分待ち・最大24回で ABORT。D2）
TOTAL=$(vram_total_mib)
USED=$(vram_used_mib)
FREE=$((TOTAL - USED))
n=0
while [ "$FREE" -lt "$THRESHOLD" ]; do
  n=$((n + 1))
  if [ "$n" -ge "$MAX_CHECKS" ]; then
    log "ABORT: free=${FREE}MiB < ${THRESHOLD}MiB after $n checks"
    echo "$(date -Iseconds) free=${FREE}MiB threshold=${THRESHOLD}MiB checks=$n" > "$ABORTFILE"
    exit 3
  fi
  log "wait: free=${FREE}MiB < ${THRESHOLD}MiB (check $n/$MAX_CHECKS)"
  sleep "$WAIT_SEC"
  USED=$(vram_used_mib); FREE=$((TOTAL - USED))
done
BASELINE=$USED
log "GPU 空き確認 OK: used=${USED}MiB free=${FREE}MiB threshold=${THRESHOLD}MiB total=${TOTAL}MiB"
rm -f "$ABORTFILE" "$DONEFILE"
[ -z "$RESUME" ] && mkdir -p "$OUTPUT_DIR"

cd "$WT" || { echo "FATAL: cd WT failed"; exit 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT"
export PYTHONDONTWRITEBYTECODE=1
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
export SSL_CERT_FILE="$REQUESTS_CA_BUNDLE"
export WANDB_MODE=offline

MG_FILE=$("$VENV/bin/python" -c "import mattergen; print(mattergen.__file__)")
echo "mattergen.__file__=$MG_FILE"
WT_CANON=$(readlink -f "$WT")
MG_CANON=$(readlink -f "$MG_FILE")
echo "WT_CANON=$WT_CANON MG_CANON=$MG_CANON"
case "$MG_CANON" in
  "$WT_CANON"/*) : ;;
  *) echo "FATAL: mattergen.__file__ が WT 配下でない: $MG_FILE (canon=$MG_CANON, WT_canon=$WT_CANON)" >&2; exit 3 ;;
esac
echo "nvidia-smi: $(nvidia-smi --id=0 --query-gpu=name,memory.total --format=csv,noheader)"

# VRAM 記録（60 秒ごと・GPU 全体の値。親 runner が生きている間だけ動く自己終了ループ）。
RUNNER_PID=$$
echo "# RUN START $(date -Iseconds) mode=$MODE resume=${RESUME:-none} baseline=$BASELINE" >> "$VRAMLOG"
(
  while kill -0 "$RUNNER_PID" 2>/dev/null; do
    echo "$(date +%s) $(vram_used_mib)" >> "$VRAMLOG"
    sleep 60
  done
) > /dev/null 2>&1 &
MON_PID=$!
T_START=$(date +%s)

mattergen-finetune \
  --config-name "$CONFIG_NAME" \
  adapter.model_path="$MODEL_PATH" \
  data_module.root_dir="$DATA_ROOT" \
  trainer.accumulate_grad_batches=4 \
  data_module.batch_size.train=16 \
  data_module.batch_size.val=16 \
  data_module.batch_size.test=16 \
  trainer.max_epochs="$MAX_EPOCHS" \
  trainer.check_val_every_n_epoch="$CHECK_VAL" \
  hydra.run.dir="$OUTPUT_DIR" \
  +seed="$SEED" \
  "${RESUME_ARG[@]}"
rc=$?

T_END=$(date +%s)
kill "$MON_PID" 2>/dev/null
echo "$(date +%s) $(vram_used_mib)" >> "$VRAMLOG"
# この起動区間の最大値（区間は「# RUN START」行の直後から末尾まで）
PEAK=$(awk '/^# RUN START/{n++} n==LAST && !/^#/{if($2+0>m)m=$2+0} END{print m+0}' LAST="$(grep -c '^# RUN START' "$VRAMLOG")" "$VRAMLOG")
echo "$(date -Iseconds) mode=$MODE resume=${RESUME:-none} max_epochs=$MAX_EPOCHS baseline=$BASELINE peak=$PEAK own_peak=$((PEAK - BASELINE)) wall_s=$((T_END - T_START)) rc=$rc" >> "$VRAMSUM"

echo "Job ended at: $(date)"
echo "B_FT_DONE mode=$MODE rc=$rc wall_s=$((T_END - T_START))"
if [ "$rc" -eq 0 ]; then
  # B3: 完了マーカは runner_guards の検査合格時のみ書く（成果物 *last.ckpt が1件以上）
  # 設計図99: --recursive を追加（実装者判断・必須の修正）。runner_guards は設計図74（2026-10-02）で成果物計数の既定が非再帰になり、V3 の prod（10-01 起動）のときの挙動と変わった。
  #   ckpt は OUTPUT_DIR/mattergen-surface/<id>/checkpoints/ にあるので、--recursive が無いと学習が rc=0 でも rc=4 になる（本 run の smoke 1 回目で実測。DONE=4 だと prod の smoke ゲートで止まる）。b_ft_st1.sh（設計図97）も同じ修正。
  /usr/bin/python3 ${PROJECT_ROOT}/bin/runner_guards.py write-done-marker --dir "$OUTPUT_DIR" --glob '*last.ckpt' --recursive \
    --min-count 1 --marker "B_FT_${MODE}_ALL_DONE" || { echo "FATAL: write-done-marker 失敗（last.ckpt なし）" >&2; rc=4; }
fi
echo "$rc" > "$DONEFILE"
exit $rc
