#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=gpuix,a100
#SBATCH --exclude=gpu2,gpu5,gpu6,gpu7,gpu8,gpu9,gpu10,gpu11
#SBATCH --gres=shard:62
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50000M
#
# b_ft_v3_gpuix.sbatch — 設計図101 §3-A: バルク固定 v3 の学習 seed を B_SEED に変えた複製モデル（m44）の学習を gpuix（SLURM）で1本実行する。
# 複写元: S99/b_ft_v3.sh（直 SSH 専用。m43 の記録を保つため変更しない）。差分は次のとおり（設計図101 §3-A）:
#   (1) 学習の引数は m43 の prod と同じ値を定数で持つ（dataset Pt_110_gammatop_cell24_v3・cache-root・config 名・max-epochs 750・check_val 5）。smoke は行わない。
#   (2) seed は環境変数 B_SEED（必須。無ければ rc=2）。出力先は …/outputs/Pt_110_gammatop_cell24_v3reflect_seed${B_SEED}。
#       B_SEED が 42 か 43 なら止める（既存の系統を上書きしない）。出力先が既にあれば止める（上書き禁止）。DONE ファイルが既にあれば止める（前回の記録を消さない）。
#   (3) 直 SSH 専用の部分（CUDA_VISIBLE_DEVICES=0・hostname 検査・exec リダイレクト・nvidia-smi --id=0・空き待ちループ）を外し、
#       CUDA_VISIBLE_DEVICES は設定しない（LESSONS D19）、SLURM_JOB_ID が無ければ止める（rc=2）。ログは sbatch の --output/--error（投入側 CLI）に任せる。
#   (4) 開始時の空き VRAM 検査: runner_guards.py vram-precheck --min-free-gib ${B_MIN_FREE_GIB:-61.02}（61.02 GiB ≒ 62489 MiB = max(45120, 48068) × 1.3）。
#       不足なら rc=6 で止める（rc=3・4 は b_ft_v3.sh の既存の意味と重なるので使わない）。B_MIN_FREE_GIB は witness 用の上書き専用。待機はしない。
#   (5) 実行中は全 GPU の memory.used を 60 秒ごとに記録し、終了時に b_ft_prod_seed${B_SEED}_vram_summary.txt に baseline・peak・own_peak を1行書く。
#   (6) 完了まわりは b_ft_v3.sh と同じ2つ: (a) 出力先に B_FT_prod_ALL_DONE を runner_guards write-done-marker --recursive（*last.ckpt ≥ 1）で書く（失敗は rc=4）、
#       (b) logs/b_ft_prod_seed${B_SEED}_DONE に rc を書く。さらに periodic-epoch=749-step=9750.ckpt が無ければ rc=5（期待 global_step 9750 = 750 × 13 に届いていない）。
# rc の意味: 0=成功 / 1=前提の検査失敗（base ckpt・データ・出力先作成） / 2=引数・環境の検査失敗 / 3=WT 検査失敗 / 4=write-done-marker 失敗 / 5=periodic 749 が無い / 6=VRAM 不足 / その他=学習コマンドの rc。
#
# 使い方（nfsix0-in から。パスは ${NFS_MOUNT_SERVER} 側。--time は投入側で必須（D3）。--output/--error は seed 入りのログ名を渡す）:
#   B_SEED=44 sbatch --parsable --export=ALL --job-name=<名前> --time=12:00:00 \
#     --output=$RUN/logs/b_ft_prod_seed44_%j.out --error=$RUN/logs/b_ft_prod_seed44_%j.err $RUN/scripts/b_ft_v3_gpuix.sbatch
# 環境変数 B_FT_DRYRUN=1: 引数検査（B_SEED・出力先・DONE）まで行い、学習コマンドと記録先を表示して rc=0 で終わる（SLURM 外でも動く。学習は起動しない）。
set -uo pipefail

NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261026_bulkfix-v3-robustness
LOGS=$RUN/logs
WT="$NFS/mattergen/.claude/worktrees/bulkfix-cell23"
VENV="$NFS/mattergen/.venv"
MODEL_PATH="$NFS/mattergen/outputs/mattergen_base"
CONFIG_NAME=finetune-surface-inpainting-fullft-rolealways-v3reflect
DSNAME=Pt_110_gammatop_cell24_v3
CACHE_ROOT="$WT/datasets/cache"
DATA_ROOT="$CACHE_ROOT/$DSNAME"
MAX_EPOCHS=750
CHECK_VAL=$(( MAX_EPOCHS < 5 ? MAX_EPOCHS : 5 ))
MIN_FREE_GIB="${B_MIN_FREE_GIB:-61.02}"
DRYRUN="${B_FT_DRYRUN-0}"
WANDB_GROUP_NAME=fcc-surface   # W&B group = プロジェクト名（2026-11-02 共通規則 docs/handoff/2026-11-02_wandb-logger-fix-instructions.md §3）

# --- 引数検査（B_SEED）---
[ -n "${B_SEED-}" ] || { echo "FATAL: B_SEED は必須（指定がなければ停止。既定値に落とさない）" >&2; exit 2; }
case "$B_SEED" in ''|*[!0-9]*) echo "FATAL: B_SEED は整数: '$B_SEED'" >&2; exit 2 ;; esac
case "$B_SEED" in 42|43) echo "FATAL: B_SEED=$B_SEED は既存の系統（42=v3 本番・43=m43）。上書きしないため停止" >&2; exit 2 ;; esac
OUTPUT_DIR="$WT/outputs/Pt_110_gammatop_cell24_v3reflect_seed${B_SEED}"
WANDB_RUN_NAME="$(basename "$RUN")-b_ft_prod_seed${B_SEED}"   # W&B run 名 = <runs/ のディレクトリ名>-<腕と seed>（自動名にしない。ログ・DONE の b_ft_prod_seed${B_SEED} と対応）
DONEFILE="$LOGS/b_ft_prod_seed${B_SEED}_DONE"
VRAMLOG="$LOGS/b_ft_prod_seed${B_SEED}_vram.log"
VRAMSUM="$LOGS/b_ft_prod_seed${B_SEED}_vram_summary.txt"
[ ! -e "$OUTPUT_DIR" ] || { echo "FATAL: OUTPUT_DIR already exists: $OUTPUT_DIR（上書き禁止）" >&2; exit 2; }
[ ! -e "$DONEFILE" ] || { echo "FATAL: $DONEFILE が既にある（前回の記録。退避してから再投入する）" >&2; exit 2; }

CMD=(mattergen-finetune
  --config-name "$CONFIG_NAME"
  adapter.model_path="$MODEL_PATH"
  data_module.root_dir="$DATA_ROOT"
  trainer.accumulate_grad_batches=4
  data_module.batch_size.train=16
  data_module.batch_size.val=16
  data_module.batch_size.test=16
  trainer.max_epochs="$MAX_EPOCHS"
  trainer.check_val_every_n_epoch="$CHECK_VAL"
  hydra.run.dir="$OUTPUT_DIR"
  +seed="$B_SEED"
  +trainer.logger.name="$WANDB_RUN_NAME"
  +trainer.logger.group="$WANDB_GROUP_NAME")

if [ "$DRYRUN" = "1" ]; then
  echo "[dry] sbatch header: partition=gpuix,a100 exclude=gpu2,gpu5,gpu6,gpu7,gpu8,gpu9,gpu10,gpu11 gres=shard:62 cpus=2 mem=50000M (--time・--output・--error は投入側)"
  echo "[dry] B_SEED=$B_SEED out=$OUTPUT_DIR max_epochs=$MAX_EPOCHS check_val=$CHECK_VAL vram_precheck_min_free_gib=$MIN_FREE_GIB"
  echo "[dry] env: PYTHONPATH=$WT PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=未設定(online) HOME=${PROJECT_ROOT} (CUDA_VISIBLE_DEVICES は設定しない・SLURM 任せ)"
  echo "[dry] cmd: ${CMD[*]}"
  echo "[dry] files: DONE=$DONEFILE VRAMLOG=$VRAMLOG VRAMSUM=$VRAMSUM marker=$OUTPUT_DIR/B_FT_prod_ALL_DONE"
  exit 0
fi

# --- SLURM 外（統括機・ログインノード）での誤実行を防ぐ（D1）---
[ -n "${SLURM_JOB_ID-}" ] || { echo "FATAL: SLURM_JOB_ID が無い。sbatch 経由でのみ実行する" >&2; exit 2; }
mkdir -p "$LOGS"
log() { echo "$(date -Iseconds) [b_ft prod seed${B_SEED}] $*"; }
# これ以降の終了は DONE に rc を残す
finish() { echo "$1" > "$DONEFILE"; echo "B_FT_DONE seed=$B_SEED rc=$1"; exit "$1"; }

echo "Job started at: $(date)  JobID: $SLURM_JOB_ID  Node: ${SLURMD_NODENAME-unknown}  seed=$B_SEED dataset=$DATA_ROOT out=$OUTPUT_DIR max_epochs=$MAX_EPOCHS check_val=$CHECK_VAL"
echo "CUDA_VISIBLE_DEVICES=$(printenv CUDA_VISIBLE_DEVICES || echo '<unset>')"

# --- 前提の検査（b_ft_v3.sh / p1_s2_ft.sbatch:33-42 と同じ）---
ckpt_dir="$MODEL_PATH/checkpoints"
ckpt_list=$(ls -A "$ckpt_dir" 2>/dev/null)
ckpt_count=$(printf '%s\n' "$ckpt_list" | grep -c . || true)
if [ "$ckpt_count" -ne 1 ] || [ "$ckpt_list" != "last.ckpt" ]; then
  echo "FATAL: $ckpt_dir is not a single last.ckpt (found: $ckpt_list)" >&2; finish 1
fi
[ -d "$DATA_ROOT/train" ] && [ -d "$DATA_ROOT/val" ] || { echo "FATAL: $DATA_ROOT に train/val が無い" >&2; finish 1; }

# --- 開始時の空き VRAM 検査（待たない。不足なら rc=6）---
"$VENV/bin/python" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib "$MIN_FREE_GIB" \
  || { echo "FATAL: 空き VRAM が $MIN_FREE_GIB GiB に満たない（vram-precheck が非0）" >&2; finish 6; }
BASELINE_ROW=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | paste -sd' ' - || true)   # pipefail 下の置換: 失敗しうるので || true と空チェック（C37）
[ -n "$BASELINE_ROW" ] || { echo "FATAL: nvidia-smi で memory.used を取れない（baseline が空）" >&2; finish 1; }
log "GPU 空き確認 OK: used_per_gpu(MiB)=$BASELINE_ROW min_free_gib=$MIN_FREE_GIB"

mkdir "$OUTPUT_DIR" || { echo "FATAL: 出力先を作れない（既に存在？）: $OUTPUT_DIR" >&2; finish 1; }
cd "$WT" || { echo "FATAL: cd WT failed" >&2; finish 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT"
export PYTHONDONTWRITEBYTECODE=1
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
export SSL_CERT_FILE="$REQUESTS_CA_BUNDLE"
# W&B は online（WANDB_MODE を設定しない）。HOME は credentials file（W&B 認証）を計算ノードで読むため、gb-inverse 20261003_v3_full_ft/scripts/sbatch_finetune_v3_fullft.sh:44 と同じ指定（722890 で online 同期の実績）
export HOME=${PROJECT_ROOT}

MG_FILE=$("$VENV/bin/python" -c "import mattergen; print(mattergen.__file__)")
echo "mattergen.__file__=$MG_FILE"
WT_CANON=$(readlink -f "$WT")
MG_CANON=$(readlink -f "$MG_FILE")
echo "WT_CANON=$WT_CANON MG_CANON=$MG_CANON"
case "$MG_CANON" in
  "$WT_CANON"/*) : ;;
  *) echo "FATAL: mattergen.__file__ が WT 配下でない: $MG_FILE (canon=$MG_CANON, WT_canon=$WT_CANON)" >&2; finish 3 ;;
esac
echo "nvidia-smi: $(nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | paste -sd';' -)"

# --- VRAM 記録（60 秒ごと・ノード上の全 GPU の memory.used。親が生きている間だけ動く自己終了ループ。D2）---
vram_row() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | paste -sd' ' -; }
RUNNER_PID=$$
echo "# RUN START $(date -Iseconds) seed=$B_SEED node=${SLURMD_NODENAME-unknown} jobid=$SLURM_JOB_ID baseline=$BASELINE_ROW cols=GPU0..GPUn(MiB)" >> "$VRAMLOG"
(
  while kill -0 "$RUNNER_PID" 2>/dev/null; do
    echo "$(date +%s) $(vram_row)" >> "$VRAMLOG"
    sleep 60
  done
) > /dev/null 2>&1 &
MON_PID=$!
T_START=$(date +%s)

"${CMD[@]}"
rc=$?

T_END=$(date +%s)
kill "$MON_PID" 2>/dev/null
echo "$(date +%s) $(vram_row)" >> "$VRAMLOG"
# この起動区間（最後の「# RUN START」以降）の GPU ごとの最大値と、起動直前の値（baseline）との差の最大値（own_peak）
SUMMARY=$(awk -v base="$BASELINE_ROW" '
  /^# RUN START/{n++; next}
  /^#/{next}
  n==LAST{for(i=2;i<=NF;i++) if($i+0>m[i]) m[i]=$i+0; if(NF>mx) mx=NF}
  END{
    split(base, b, " "); s=""; own=0; pk=0
    for(i=2;i<=mx;i++){ s=s (i>2?",":"") m[i]+0; d=m[i]-b[i-1]; if(d>own) own=d; if(m[i]+0>pk) pk=m[i]+0 }
    printf "peak_per_gpu=%s peak=%d own_peak=%d", s, pk, own
  }' LAST="$(grep -c '^# RUN START' "$VRAMLOG")" "$VRAMLOG")
echo "$(date -Iseconds) jobid=$SLURM_JOB_ID node=${SLURMD_NODENAME-unknown} seed=$B_SEED max_epochs=$MAX_EPOCHS baseline_per_gpu=$(echo "$BASELINE_ROW" | tr ' ' ',') $SUMMARY wall_s=$((T_END - T_START)) rc=$rc" >> "$VRAMSUM"

echo "Job ended at: $(date)"
if [ "$rc" -eq 0 ]; then
  # 期待 global_step 9750（= 750 × 13）に届いたこと = periodic-epoch=749-step=9750.ckpt の実在
  PER=$(find "$OUTPUT_DIR" -name 'periodic-epoch=749-step=9750.ckpt' | head -n 1 || true)   # 失敗しても空になるだけ。下で空チェック（C37）
  if [ -z "$PER" ]; then
    echo "FATAL: periodic-epoch=749-step=9750.ckpt が無い（期待 global_step 9750 に届いていない）" >&2; rc=5
  else
    echo "最終 ckpt: $PER"
  fi
fi
if [ "$rc" -eq 0 ]; then
  # B3: 完了マーカは runner_guards の検査合格時のみ書く（成果物 *last.ckpt が1件以上。--recursive 必須: 設計図99 の b_ft_v3.sh の注記と同じ）
  "$VENV/bin/python" "$NFS/bin/runner_guards.py" write-done-marker --dir "$OUTPUT_DIR" --glob '*last.ckpt' --recursive \
    --min-count 1 --marker "B_FT_prod_ALL_DONE" || { echo "FATAL: write-done-marker 失敗（last.ckpt なし）" >&2; rc=4; }
fi
finish "$rc"
