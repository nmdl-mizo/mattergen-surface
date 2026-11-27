#!/bin/bash
#
# Launcher for the relaxations of the auxiliary arms (not a job script). Copy of SRC/scripts/c2_relax_launch.sh with only the inputs and outputs replaced.
# Run with bash on a SLURM head node of either cluster (gpuix or gpuxx2); it submits the relaxation array "exactly once" per arm.
# What is submitted is s6_relax_run.sbatch (a thin wrapper that checks the existence and count of the arm's outputs and just calls the reference pipeline/relax_slabs.sbatch with bash).
# pipeline/relax_slabs.sbatch is not changed. The array is not split (SLURM_ARRAY_TASK_COUNT is the denominator of --shard i/N).
# Conditions: MACE-MH-1 (omat_pbe, float64, mace_model_path of the config), fmax 0.01, steps 1000, the lowest 32 atoms fixed (nfix=32 of the config).
#
# Usage:
#   bash s6_relax_launch.sh --arm aux_t1|aux_q01 --partition gpuix|gpuxx2 [--time HH:MM:SS] --deps id1:id2:... [--array-n M] [--dry-run]
#   gpuix requires --time, gpuxx2 forbids --time. tokyo and gpuyx are not allowed. The default array size M is 4 (128 structures / 4 = 32 per task; implementer's choice.
#   c2 has 544 structures / 12 = about 45 per task). The afterok dependency is the id of the generation job (given at submission; a dry run also accepts alphanumeric names).
# Output: prints the sbatch line to be submitted as `[sbatch] ...`. Unless --dry-run, prints the ID from sbatch --parsable as `RELAX_JOBID=<id>`.
#   Results: V3/relax_gen/<arm>/shard_<i>/summary.csv and <parent>__gen_<idx>_relaxed.cif (parent = the arm name, so names never collide between arms).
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
    *) echo "FATAL: unknown argument $1" >&2; exit 2 ;;
  esac
done
case "$ARM" in aux_t1|aux_q01) : ;; *) echo "FATAL: --arm must be aux_t1 or aux_q01: '$ARM'" >&2; exit 2 ;; esac
case "$PARTITION" in
  gpuix)
    GRES="shard:23"
    [ -n "$TIME" ] || { echo "FATAL: gpuix requires --time (no default)" >&2; exit 2; } ;;
  gpuxx2)
    GRES="gpu:1"
    [ -z "$TIME" ] || { echo "FATAL: do not give --time to gpuxx2" >&2; exit 2; } ;;
  *) echo "FATAL: --partition must be gpuix or gpuxx2 (anything else, including tokyo and gpuyx, is not allowed): '$PARTITION'" >&2; exit 2 ;;
esac
[ -z "$TIME" ] || [[ "$TIME" =~ ^([0-9]+-)?[0-9]{1,2}:[0-9]{2}:[0-9]{2}$ ]] || { echo "FATAL: format of --time: $TIME" >&2; exit 2; }
[[ "$ARRAY_N" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: --array-n must be a positive integer: $ARRAY_N" >&2; exit 2; }
if [ "$DRY" = 1 ]; then
  [[ "$DEPS" =~ ^[A-Za-z0-9_]+(:[A-Za-z0-9_]+)*$ ]] || { echo "FATAL: format of --deps (for a dry run: ids or alphanumeric names separated by ':'): '$DEPS'" >&2; exit 2; }
else
  [[ "$DEPS" =~ ^[0-9]+(:[0-9]+)*$ ]] || { echo "FATAL: --deps must be numeric job ids separated by ':'" >&2; exit 2; }
fi

RUN=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect
PIPELINE=${PROJECT_ROOT}/fcc-surface/pipeline
LAST=$((ARRAY_N - 1))

export RELAX_CONFIG="$PIPELINE/configs/Pt110_cell24.json"
export RELAX_FILELIST="$RUN/gen/$ARM/filelist.txt"      # written by gen_v3.py (s6_relax_run.sbatch checks the count at run time)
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
  echo "(dry-run: nothing is submitted)"
  exit 0
fi

[ -e "$RELAX_OUT" ] && { echo "FATAL: RELAX_OUT already exists (resubmission is forbidden): $RELAX_OUT" >&2; exit 2; }
mkdir -p "$RUN/logs"
JID=$("${CMD[@]}") || { echo "FATAL: sbatch failed" >&2; exit 1; }
echo "RELAX_JOBID=$JID"
