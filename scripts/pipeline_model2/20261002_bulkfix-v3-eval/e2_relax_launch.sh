#!/bin/bash
#
# Launcher for the relaxations of stage E2 (not a job script). Copy of V3/scripts/s6_relax_launch.sh with the arms changed to L1-L4 and U.
# Run with bash on a SLURM head node of either cluster (gpuix or gpuxx2); it submits the relaxation array "exactly once" per arm.
# Conditions: MACE-MH-1 (omat_pbe, float64, mace_model_path of the config), fmax 0.01, steps 1000, the lowest 32 atoms fixed (nfix=32 of the config). pipeline/relax_slabs.sbatch is not changed.
# Usage:
#   bash e2_relax_launch.sh --partition gpuix|gpuxx2 [--time HH:MM:SS] [--deps id1:id2:...] [--arms L1,L2,L3,L4,U] [--array-n M] [--dry-run]
#   gpuix requires --time (decide it from measured time x 1.5 after E1; not yet measured), gpuxx2 forbids --time. tokyo, gpuyx and GPU12-14 are not allowed. --deps is the jobid of E1 (afterok) and may be omitted (when omitted, no --dependency is added; omit it if E1 has already finished).
#   The default array size M is 4 (128 structures / 4 = 32 per task; U is 64/4 = 16). A dry run accepts alphanumeric names in --deps.
# Output: prints the sbatch line to be submitted as `[sbatch] ...`. Unless --dry-run, prints `RELAX_JOBID_<arm>=<id>` per arm.
#   Results: EV/relax/<arm>/shard_<i>/summary.csv and <arm>__gen_<idx>_relaxed.cif (parent = the arm name, so names never collide between arms).
# Env var E2_RUN (replaces the run dir; for dry runs only).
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
    *) echo "FATAL: unknown argument $1" >&2; exit 2 ;;
  esac
done
case "$PARTITION" in
  gpuix) GRES="shard:23"; [ -n "$TIME" ] || { echo "FATAL: gpuix requires --time (no default)" >&2; exit 2; } ;;
  gpuxx2) GRES="gpu:1"; [ -z "$TIME" ] || { echo "FATAL: do not give --time to gpuxx2" >&2; exit 2; } ;;
  *) echo "FATAL: --partition must be gpuix or gpuxx2 (anything else, including tokyo and gpuyx, is not allowed): '$PARTITION'" >&2; exit 2 ;;
esac
[ -z "$TIME" ] || [[ "$TIME" =~ ^([0-9]+-)?[0-9]{1,2}:[0-9]{2}:[0-9]{2}$ ]] || { echo "FATAL: format of --time: $TIME" >&2; exit 2; }
[[ "$ARRAY_N" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: --array-n must be a positive integer: $ARRAY_N" >&2; exit 2; }
if [ -n "$DEPS" ]; then   # --deps is optional (when omitted, --dependency is not added, because afterok is rejected at submission if the dependency has already finished)
  if [ "$DRY" = 1 ]; then
    [[ "$DEPS" =~ ^[A-Za-z0-9_]+(:[A-Za-z0-9_]+)*$ ]] || { echo "FATAL: format of --deps (for a dry run: ids or alphanumeric names separated by ':'): '$DEPS'" >&2; exit 2; }
  else
    [[ "$DEPS" =~ ^[0-9]+(:[0-9]+)*$ ]] || { echo "FATAL: --deps must be numeric job ids separated by ':'" >&2; exit 2; }
  fi
fi
IFS=',' read -r -a ARM_LIST <<< "$ARMS"
for a in "${ARM_LIST[@]}"; do case "$a" in L1|L2|L3|L4|U) : ;; *) echo "FATAL: unknown arm: '$a'" >&2; exit 2 ;; esac; done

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
  [ -e "$RELAX_OUT" ] && { echo "FATAL: RELAX_OUT already exists (resubmission is forbidden): $RELAX_OUT" >&2; exit 2; }
  JID=$("${CMD[@]}") || { echo "FATAL: sbatch failed for $ARM" >&2; exit 1; }
  echo "RELAX_JOBID_${ARM}=$JID"
done
[ "$DRY" = 1 ] && echo "(dry-run: nothing is submitted)"
exit 0
