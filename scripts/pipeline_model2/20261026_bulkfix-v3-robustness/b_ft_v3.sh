#!/bin/bash
# b_ft_v3.sh - training runner for bulk-fixed v3 (reflected z, defect-side absolute gamma). Copy of SRC/scripts/b_ft_gpu12.sh.
# Original: a runner that executes stage B (full fine-tuning) once on a single GPU outside SLURM.
# Only the following four differences from the original (everything else is unchanged: waiting for free VRAM, WT check, stopping when the output exists):
#   (1) RUN points to V3 (20261001_bulkfix-v3-reflect). (2) CONFIG_NAME is finetune-surface-inpainting-fullft-rolealways-v3reflect
#   (a new yaml under WT/mattergen/conf; corruption=SurfaceReflectedVESDE, loss=SurfaceReflectMaterialsLoss).
#   (3) The host check was widened from gpu12 only to any of gpu12/gpu13/gpu14 (same intent as b_ft_gpu13.sh, a copy of the gpu12
#       version with only the hostname changed). Claim the host in the compute hub before a direct SSH launch and release it afterwards.
#   (4) On normal exit (rc=0), the runner_guards write-done-marker writes the completion marker B_FT_<mode>_ALL_DONE into OUTPUT_DIR
#       (artifact = at least one *last.ckpt; rc=4 if it cannot be written).
# Expected arguments:
#   --dataset-name Pt_110_gammaabs_cell24_v3 --cache-root ${MATTERGEN_MODEL2}/datasets/cache
#   --out ${MATTERGEN_MODEL2}/outputs/Pt_110_gammaabs_cell24_v3reflect_seed42
#   smoke uses --max-epochs 2, prod uses --max-epochs 750. Expected global_step = 750*ceil(ceil(n_train/16)/4) (expected_global_step in V3/results/constants.json;
#   n_train=810 -> 9750).
# Approval: stage B runs on GPU12, and w=3 is not added.
#
# Usage (run on GPU12, via ssh):
#   bash b_ft_v3.sh --mode smoke|prod --dataset-name <name> --cache-root <parent of cache> --out <output dir> \
#                      --max-epochs N --seed N [--resume <ckpt>]   (--seed is required)
#
# Launch line adapted from: p1_s2_ft.sbatch of an earlier run
#   :33-42 (single last.ckpt check of mattergen_base), :44-50 (check that the output dir exists), :52-70 (activate, environment variables,
#   recording mattergen.__file__), :72-78 (mattergen-finetune).
#   Only three changes: --config-name finetune-surface-inpainting-fullft-rolealways, the data location and name,
#   trainer.max_epochs and +seed=42 (plus +resume_ckpt_path when --resume is used).
#   hydra.run.dir is unchanged from p1_s2_ft.sbatch. r2: for an effective batch of 64, accumulate=4 and batch_size.train/val/test=16 are overridden.
#   check_val_every_n_epoch is min(5, max_epochs) (the config default is 5; lowered only when max_epochs < 5.
#   An earlier run with 5 > 1 saved no checkpoint).
#
# Markers (RUN/logs/): b_ft_<mode>.{out,err} (append), b_ft_<mode>.pid, b_ft_<mode>_DONE (content = rc),
#   b_ft_<mode>_ABORT, b_ft_<mode>_vram.log (memory.used of the whole GPU every 60 s),
#   b_ft_<mode>_vram_summary.txt (one line per launch: baseline, peak, own_peak).
# Env var B_FT_DRYRUN=1: do not run; only print the resolved arguments and environment variables (no GPU check, no waiting, no output dir creation).
set -uo pipefail

NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261026_bulkfix-v3-robustness   # the original is V3 (20261001_bulkfix-v3-reflect). Only RUN was replaced by the new run so that DONE and vram_summary in V3/logs are not overwritten or deleted (implementer's choice)
LOGS=$RUN/logs
WT="$NFS/${MATTERGEN_MODEL2}"
VENV="$NFS/mattergen/.venv"
MODEL_PATH="$NFS/mattergen/outputs/mattergen_base"
CONFIG_NAME=finetune-surface-inpainting-fullft-rolealways-v3reflect

MODE="" DSNAME="" CACHE_ROOT="" OUTPUT_DIR="" MAX_EPOCHS="" RESUME="" SEED=""   # SEED is a required argument (the original had SEED=42 fixed)
while [ "$#" -gt 0 ]; do
  case "$1" in
    --mode) MODE="${2:?}"; shift 2 ;;
    --dataset-name) DSNAME="${2:?}"; shift 2 ;;
    --cache-root) CACHE_ROOT="${2:?}"; shift 2 ;;
    --out) OUTPUT_DIR="${2:?}"; shift 2 ;;
    --max-epochs) MAX_EPOCHS="${2:?}"; shift 2 ;;
    --resume) RESUME="${2:?}"; shift 2 ;;
    --seed) SEED="${2:?}"; shift 2 ;;
    *) echo "ERROR: unknown argument $1" >&2; exit 2 ;;
  esac
done
case "$MODE" in smoke|prod) : ;; *) echo "ERROR: --mode must be smoke or prod" >&2; exit 2 ;; esac
[ -n "$SEED" ] || { echo "FATAL: --seed is required (stop if it is not given; no fallback to a default)" >&2; exit 2; }
case "$SEED" in ''|*[!0-9]*) echo "FATAL: --seed must be an integer: '$SEED'" >&2; exit 2 ;; esac
[ -n "$DSNAME" ] && [ -n "$CACHE_ROOT" ] && [ -n "$OUTPUT_DIR" ] && [ -n "$MAX_EPOCHS" ] \
  || { echo "ERROR: --dataset-name --cache-root --out --max-epochs are required" >&2; exit 2; }
case "$MAX_EPOCHS" in ''|*[!0-9]*) echo "ERROR: --max-epochs must be an integer" >&2; exit 2 ;; esac
[ "$MAX_EPOCHS" -ge 1 ] || { echo "ERROR: --max-epochs >= 1" >&2; exit 2; }
DATA_ROOT="$CACHE_ROOT/$DSNAME"
CHECK_VAL=$(( MAX_EPOCHS < 5 ? MAX_EPOCHS : 5 ))
DRYRUN="${B_FT_DRYRUN-0}"

# GPU12 is a single GPU (index 0). Pin it explicitly instead of using a fallback syntax.
export CUDA_VISIBLE_DEVICES=0

if [ "$DRYRUN" != "1" ]; then
  # Prevent accidental runs on the login node or compute nodes. Runs only on the direct-SSH GPU hosts (gpu12/gpu13/gpu14).
  case "$(hostname)" in gpu12|gpu13|gpu14) : ;; *) echo "FATAL: hostname=$(hostname) is not gpu12/13/14" >&2; exit 2 ;; esac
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

# Threshold: 16,000 MiB for smoke. For prod: "maximum usage measured in smoke x 1.3"
#   (smoke own_peak = maximum memory.used of the whole GPU during the run minus the maximum memory.used just before launch;
#    prod is not launched unless smoke ran and finished with rc=0).
if [ "$MODE" = "smoke" ]; then
  THRESHOLD=16000
else
  SMOKE_SUM="$LOGS/b_ft_smoke_vram_summary.txt"
  SMOKE_DONE="$LOGS/b_ft_smoke_DONE"
  if [ "$DRYRUN" != "1" ]; then
    [ -s "$SMOKE_SUM" ] && [ -s "$SMOKE_DONE" ] && grep -q '^0$\|rc=0' "$SMOKE_DONE" \
      || { log "FATAL: no DONE(rc=0) or vram_summary from smoke. prod is not launched without smoke"; exit 2; }
  fi
  if [ -s "$SMOKE_SUM" ]; then
    OWN=$(awk '{for(i=1;i<=NF;i++) if($i ~ /^own_peak=/){split($i,a,"="); if(a[2]+0>m) m=a[2]+0}} END{print m+0}' "$SMOKE_SUM")
  else
    OWN=0
  fi
  # Note: the smoke summary on gpuix has no own_peak=, so the difference measured in b_ft_smoke_vram.log (69011-33332=35679) is passed via an environment variable
  [ -n "${B_FT_OWN_PEAK_MIB-}" ] && OWN="$B_FT_OWN_PEAK_MIB"
  THRESHOLD=$(awk -v o="$OWN" 'BEGIN{t=o*1.3; printf "%d", (t==int(t))?t:int(t)+1}')
  [ "$DRYRUN" = "1" ] || [ "$THRESHOLD" -gt 0 ] || { log "FATAL: smoke own_peak is 0"; exit 2; }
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

# Check that the mattergen_base checkpoint is a single file (last.ckpt) (p1_s2_ft.sbatch:33-42)
ckpt_dir="$MODEL_PATH/checkpoints"
ckpt_list=$(ls -A "$ckpt_dir" 2>/dev/null)
ckpt_count=$(printf '%s\n' "$ckpt_list" | grep -c . || true)
if [ "$ckpt_count" -ne 1 ] || [ "$ckpt_list" != "last.ckpt" ]; then
  echo "FATAL: $ckpt_dir is not a single last.ckpt (found: $ckpt_list)" >&2
  echo "1" > "$DONEFILE"; exit 1
fi
[ -d "$DATA_ROOT/train" ] && [ -d "$DATA_ROOT/val" ] || { echo "FATAL: no train/val under $DATA_ROOT" >&2; echo "1" > "$DONEFILE"; exit 1; }

# Exit nonzero if the output dir already exists (p1_s2_ft.sbatch:44-49; prevents stale ckpts from being mixed in). Removed when --resume is used.
if [ -z "$RESUME" ]; then
  if [ -e "$OUTPUT_DIR" ]; then
    echo "FATAL: OUTPUT_DIR already exists: $OUTPUT_DIR" >&2
    echo "1" > "$DONEFILE"; exit 1
  fi
else
  [ -s "$RESUME" ] || { echo "FATAL: --resume ckpt is missing: $RESUME" >&2; echo "1" > "$DONEFILE"; exit 1; }
  [ -d "$OUTPUT_DIR" ] || { echo "FATAL: --resume given but the output dir is missing: $OUTPUT_DIR" >&2; echo "1" > "$DONEFILE"; exit 1; }
fi

# Measure free VRAM before starting (if insufficient, wait 5 min; ABORT after at most 24 tries)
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
log "GPU free check OK: used=${USED}MiB free=${FREE}MiB threshold=${THRESHOLD}MiB total=${TOTAL}MiB"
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
  *) echo "FATAL: mattergen.__file__ is not under WT: $MG_FILE (canon=$MG_CANON, WT_canon=$WT_CANON)" >&2; exit 3 ;;
esac
echo "nvidia-smi: $(nvidia-smi --id=0 --query-gpu=name,memory.total --format=csv,noheader)"

# VRAM log (every 60 s, whole-GPU value; a self-terminating loop that runs only while the parent runner is alive).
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
# Maximum within this launch interval (the interval runs from just after the "# RUN START" line to the end)
PEAK=$(awk '/^# RUN START/{n++} n==LAST && !/^#/{if($2+0>m)m=$2+0} END{print m+0}' LAST="$(grep -c '^# RUN START' "$VRAMLOG")" "$VRAMLOG")
echo "$(date -Iseconds) mode=$MODE resume=${RESUME:-none} max_epochs=$MAX_EPOCHS baseline=$BASELINE peak=$PEAK own_peak=$((PEAK - BASELINE)) wall_s=$((T_END - T_START)) rc=$rc" >> "$VRAMSUM"

echo "Job ended at: $(date)"
echo "B_FT_DONE mode=$MODE rc=$rc wall_s=$((T_END - T_START))"
if [ "$rc" -eq 0 ]; then
  # B3: write the completion marker only if the runner_guards check passes (artifact: at least one *last.ckpt)
  # --recursive added (implementer's choice; a required fix). Since a later change of runner_guards, the default of artifact counting is non-recursive, which differs from the behaviour at the time of the V3 production run.
  #   The ckpts are in OUTPUT_DIR/mattergen-surface/<id>/checkpoints/, so without --recursive the exit code becomes rc=4 even if training ends with rc=0 (measured in the first smoke run of this run; DONE=4 stops the smoke gate of prod). The same fix is in b_ft_st1.sh.
  /usr/bin/python3 ${PROJECT_ROOT}/bin/runner_guards.py write-done-marker --dir "$OUTPUT_DIR" --glob '*last.ckpt' --recursive \
    --min-count 1 --marker "B_FT_${MODE}_ALL_DONE" || { echo "FATAL: write-done-marker failed (no last.ckpt)" >&2; rc=4; }
fi
echo "$rc" > "$DONEFILE"
exit $rc
