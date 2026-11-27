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
# b_ft_v3_gpuix.sbatch - run once on gpuix (SLURM) the training of the replicated model (m44) of bulk-fixed v3 with the training seed changed to B_SEED.
# Adapted from: S99/b_ft_v3.sh (for direct SSH only; not changed, to keep the record of m43). Differences:
#   (1) The training arguments have the same values as the prod run of m43 as constants (dataset Pt_110_gammatop_cell24_v3, cache-root, config name, max-epochs 750, check_val 5). No smoke run.
#   (2) The seed is the environment variable B_SEED (required; rc=2 if missing). The output dir is .../outputs/Pt_110_gammatop_cell24_v3reflect_seed${B_SEED}.
#       Stop if B_SEED is 42 or 43 (existing lines are not overwritten). Stop if the output dir already exists (no overwriting). Stop if the DONE file already exists (the earlier record is not erased).
#   (3) The parts specific to direct SSH (CUDA_VISIBLE_DEVICES=0, hostname check, exec redirection, nvidia-smi --id=0, wait loop for free VRAM) were removed,
#       CUDA_VISIBLE_DEVICES is not set, and stop (rc=2) if SLURM_JOB_ID is absent. Logs are left to --output/--error of sbatch (submitting CLI).
#   (4) Free-VRAM check at start: runner_guards.py vram-precheck --min-free-gib ${B_MIN_FREE_GIB:-61.02} (61.02 GiB = about 62489 MiB = max(45120, 48068) x 1.3).
#       Stop with rc=6 if insufficient (rc=3 and 4 overlap with the existing meanings in b_ft_v3.sh, so they are not used). B_MIN_FREE_GIB is an override for witnesses only. No waiting.
#   (5) During the run, memory.used of all GPUs is recorded every 60 s, and at the end one line with baseline, peak and own_peak is written to b_ft_prod_seed${B_SEED}_vram_summary.txt.
#   (6) Completion handling is the same two items as in b_ft_v3.sh: (a) write B_FT_prod_ALL_DONE in the output dir with runner_guards write-done-marker --recursive (*last.ckpt >= 1; failure is rc=4),
#       (b) write rc to logs/b_ft_prod_seed${B_SEED}_DONE. In addition rc=5 if periodic-epoch=749-step=9750.ckpt is absent (the expected global_step 9750 = 750 x 13 was not reached).
# Meaning of rc: 0=success / 1=precondition check failed (base ckpt, data, creating the output dir) / 2=argument or environment check failed / 3=WT check failed / 4=write-done-marker failed / 5=periodic 749 absent / 6=not enough VRAM / other=rc of the training command.
#
# Usage (from the submit host; paths are on the ${NFS_MOUNT_SERVER} side. --time must be given by the submitter. Pass log names containing the seed to --output/--error):
#   B_SEED=44 sbatch --parsable --export=ALL --job-name=<name> --time=12:00:00 \
#     --output=$RUN/logs/b_ft_prod_seed44_%j.out --error=$RUN/logs/b_ft_prod_seed44_%j.err $RUN/scripts/b_ft_v3_gpuix.sbatch
# Env var B_FT_DRYRUN=1: do the argument checks (B_SEED, output dir, DONE), print the training command and the record destinations, and finish with rc=0 (works outside SLURM too; no training is started).
set -uo pipefail

NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261026_bulkfix-v3-robustness
LOGS=$RUN/logs
WT="$NFS/${MATTERGEN_MODEL2}"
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
WANDB_GROUP_NAME=fcc-surface   # W&B group = project name

# --- argument checks (B_SEED) ---
[ -n "${B_SEED-}" ] || { echo "FATAL: B_SEED is required (stop if it is not given; no fallback to a default)" >&2; exit 2; }
case "$B_SEED" in ''|*[!0-9]*) echo "FATAL: B_SEED must be an integer: '$B_SEED'" >&2; exit 2 ;; esac
case "$B_SEED" in 42|43) echo "FATAL: B_SEED=$B_SEED is an existing line (42 = v3 production, 43 = m43). Stopping so as not to overwrite" >&2; exit 2 ;; esac
OUTPUT_DIR="$WT/outputs/Pt_110_gammatop_cell24_v3reflect_seed${B_SEED}"
WANDB_RUN_NAME="$(basename "$RUN")-b_ft_prod_seed${B_SEED}"   # W&B run name = <directory name under runs/>-<arm and seed> (not an automatic name; corresponds to b_ft_prod_seed${B_SEED} of the logs and DONE)
DONEFILE="$LOGS/b_ft_prod_seed${B_SEED}_DONE"
VRAMLOG="$LOGS/b_ft_prod_seed${B_SEED}_vram.log"
VRAMSUM="$LOGS/b_ft_prod_seed${B_SEED}_vram_summary.txt"
[ ! -e "$OUTPUT_DIR" ] || { echo "FATAL: OUTPUT_DIR already exists: $OUTPUT_DIR (overwriting is forbidden)" >&2; exit 2; }
[ ! -e "$DONEFILE" ] || { echo "FATAL: $DONEFILE already exists (the record of the previous run; move it away and resubmit)" >&2; exit 2; }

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
  echo "[dry] sbatch header: partition=gpuix,a100 exclude=gpu2,gpu5,gpu6,gpu7,gpu8,gpu9,gpu10,gpu11 gres=shard:62 cpus=2 mem=50000M (--time, --output and --error are given by the submitter)"
  echo "[dry] B_SEED=$B_SEED out=$OUTPUT_DIR max_epochs=$MAX_EPOCHS check_val=$CHECK_VAL vram_precheck_min_free_gib=$MIN_FREE_GIB"
  echo "[dry] env: PYTHONPATH=$WT PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=unset(online) HOME=${PROJECT_ROOT} (CUDA_VISIBLE_DEVICES is not set; left to SLURM)"
  echo "[dry] cmd: ${CMD[*]}"
  echo "[dry] files: DONE=$DONEFILE VRAMLOG=$VRAMLOG VRAMSUM=$VRAMSUM marker=$OUTPUT_DIR/B_FT_prod_ALL_DONE"
  exit 0
fi

# --- prevent accidental runs outside SLURM (login host or login node) ---
[ -n "${SLURM_JOB_ID-}" ] || { echo "FATAL: no SLURM_JOB_ID. Run only via sbatch" >&2; exit 2; }
mkdir -p "$LOGS"
log() { echo "$(date -Iseconds) [b_ft prod seed${B_SEED}] $*"; }
# From here on, every exit leaves rc in DONE
finish() { echo "$1" > "$DONEFILE"; echo "B_FT_DONE seed=$B_SEED rc=$1"; exit "$1"; }

echo "Job started at: $(date)  JobID: $SLURM_JOB_ID  Node: ${SLURMD_NODENAME-unknown}  seed=$B_SEED dataset=$DATA_ROOT out=$OUTPUT_DIR max_epochs=$MAX_EPOCHS check_val=$CHECK_VAL"
echo "CUDA_VISIBLE_DEVICES=$(printenv CUDA_VISIBLE_DEVICES || echo '<unset>')"

# --- precondition checks (same as b_ft_v3.sh / p1_s2_ft.sbatch:33-42) ---
ckpt_dir="$MODEL_PATH/checkpoints"
ckpt_list=$(ls -A "$ckpt_dir" 2>/dev/null)
ckpt_count=$(printf '%s\n' "$ckpt_list" | grep -c . || true)
if [ "$ckpt_count" -ne 1 ] || [ "$ckpt_list" != "last.ckpt" ]; then
  echo "FATAL: $ckpt_dir is not a single last.ckpt (found: $ckpt_list)" >&2; finish 1
fi
[ -d "$DATA_ROOT/train" ] && [ -d "$DATA_ROOT/val" ] || { echo "FATAL: no train/val under $DATA_ROOT" >&2; finish 1; }

# --- free-VRAM check at start (no waiting; rc=6 if insufficient) ---
"$VENV/bin/python" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib "$MIN_FREE_GIB" \
  || { echo "FATAL: free VRAM is below $MIN_FREE_GIB GiB (vram-precheck returned nonzero)" >&2; finish 6; }
BASELINE_ROW=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | paste -sd' ' - || true)   # command substitution under pipefail can fail, so || true and an emptiness check
[ -n "$BASELINE_ROW" ] || { echo "FATAL: cannot read memory.used with nvidia-smi (baseline is empty)" >&2; finish 1; }
log "GPU free check OK: used_per_gpu(MiB)=$BASELINE_ROW min_free_gib=$MIN_FREE_GIB"

mkdir "$OUTPUT_DIR" || { echo "FATAL: cannot create the output dir (already exists?): $OUTPUT_DIR" >&2; finish 1; }
cd "$WT" || { echo "FATAL: cd WT failed" >&2; finish 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT"
export PYTHONDONTWRITEBYTECODE=1
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
export SSL_CERT_FILE="$REQUESTS_CA_BUNDLE"
# W&B is online (WANDB_MODE is not set). HOME is set so that the credentials file (W&B authentication) can be read on the compute node (same setting as an earlier full fine-tuning script; online sync worked there)
export HOME=${PROJECT_ROOT}

MG_FILE=$("$VENV/bin/python" -c "import mattergen; print(mattergen.__file__)")
echo "mattergen.__file__=$MG_FILE"
WT_CANON=$(readlink -f "$WT")
MG_CANON=$(readlink -f "$MG_FILE")
echo "WT_CANON=$WT_CANON MG_CANON=$MG_CANON"
case "$MG_CANON" in
  "$WT_CANON"/*) : ;;
  *) echo "FATAL: mattergen.__file__ is not under WT: $MG_FILE (canon=$MG_CANON, WT_canon=$WT_CANON)" >&2; finish 3 ;;
esac
echo "nvidia-smi: $(nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | paste -sd';' -)"

# --- VRAM log (every 60 s; memory.used of all GPUs on the node; a self-terminating loop that runs only while the parent is alive) ---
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
# Maximum per GPU in this launch interval (since the last "# RUN START") and the maximum difference from the value just before launch (baseline) (own_peak)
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
  # Reached the expected global_step 9750 (= 750 x 13) = periodic-epoch=749-step=9750.ckpt exists
  PER=$(find "$OUTPUT_DIR" -name 'periodic-epoch=749-step=9750.ckpt' | head -n 1 || true)   # on failure it just becomes empty; checked for emptiness below
  if [ -z "$PER" ]; then
    echo "FATAL: periodic-epoch=749-step=9750.ckpt is absent (the expected global_step 9750 was not reached)" >&2; rc=5
  else
    echo "final ckpt: $PER"
  fi
fi
if [ "$rc" -eq 0 ]; then
  # B3: write the completion marker only if the runner_guards check passes (artifact: at least one *last.ckpt; --recursive is required: same as the note in b_ft_v3.sh)
  "$VENV/bin/python" "$NFS/bin/runner_guards.py" write-done-marker --dir "$OUTPUT_DIR" --glob '*last.ckpt' --recursive \
    --min-count 1 --marker "B_FT_prod_ALL_DONE" || { echo "FATAL: write-done-marker failed (no last.ckpt)" >&2; rc=4; }
fi
finish "$rc"
