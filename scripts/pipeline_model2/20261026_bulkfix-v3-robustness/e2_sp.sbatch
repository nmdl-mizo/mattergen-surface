#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-e2-sp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e2_sp_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e2_sp_%j.err
# Single points of stage E2: MACE single points (MACE-MH-1, omat_pbe, float64; an earlier single-point script run as is) of the as-generated structures, 576 in 5 arms -> EV/sp/<arm>.csv (file,energy_eV,n_atoms; one file per arm).
# **partition, gres and time are not written in #SBATCH** (given on the submitting CLI. gpuix: --gres=shard:10 and --time=00:30:00 (unmeasured estimate; a single point is expected to take under 1 s per structure) / gpuxx2: --gres=gpu:1, no --time). GPU14, tokyo and gpuyx are not allowed.
# Prerequisite: E1 has finished (EV/gen/<arm>/ALL_DONE and filelist.txt for all 5 arms). If submitting with an afterok dependency, pass the jobid of E1 as --dependency=afterok:<id> (same cluster only).
# Checks: for each arm, filelist line count = CSV row count = expected (L 128, U 64), and energy_eV contains no ERR (finiteness of E_sp). A violation gives rc!=0. Per-arm marker EV/logs/e2_sp_<arm>_DONE. Env var E2_DRYRUN=1 prints only the resolved values and exits.
# Env var E2_EV: replaces EV for dry runs with synthetic input (default is the production EV).
set -uo pipefail
NFS=${PROJECT_ROOT}
EV="${E2_EV:-$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval}"
R1=$NFS/fcc-surface/runs/20260927_bulkfix-p1-pt
PY=$NFS/miniconda3/envs/mace-mh/bin/python
SPCHK="$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval/scripts/sp_check.sh"   # shared function for checking the single-point CSV (same code as E1b; the production one is used even if EV is replaced)
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} EV=$EV"
. "$SPCHK" || { echo "FATAL: cannot read $SPCHK" >&2; exit 2; }
if [ "${E2_DRYRUN-0}" = "1" ]; then
  for A in L1 L2 L3 L4 U; do echo "E2_DRYRUN arm=$A filelist=$EV/gen/$A/filelist.txt out=$EV/sp/$A.csv"; done; exit 0
fi
source "$NFS/miniconda3/etc/profile.d/conda.sh"
conda activate mace-mh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$EV/sp" "$EV/logs"
DEV=cuda
[ "${E2_DEVICE-}" = "cpu" ] && DEV=cpu     # CPU is allowed only for dry runs with synthetic input
[ "$DEV" = "cuda" ] && { "$PY" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib 10 || { echo "FATAL: not enough VRAM" >&2; exit 4; }; }
for A in L1 L2 L3 L4 U; do
  case "$A" in U) EXP=64 ;; *) EXP=128 ;; esac
  F="$EV/gen/$A/filelist.txt"; OUT="$EV/sp/$A.csv"; DONE="$EV/logs/e2_sp_${A}_DONE"
  [ -e "$DONE" ] && { echo "FATAL: $DONE already exists (no resubmission)" >&2; exit 2; }
  [ -s "$F" ] && [ -e "$EV/gen/$A/ALL_DONE" ] || { echo "FATAL: filelist/ALL_DONE of $A is missing" >&2; exit 1; }
  [ "$(grep -c . "$F")" -eq "$EXP" ] || { echo "FATAL: filelist of $A does not have $EXP lines" >&2; exit 1; }
  [ -e "$OUT" ] && { echo "FATAL: $OUT already exists (overwriting is forbidden)" >&2; exit 2; }
  "$PY" "$R1/scripts/p1_s4_sp.py" --filelist "$F" --out "$OUT" --device "$DEV"
  rc=$?
  # The check is sp_arm_ok of sp_check.sh (the count is taken from something that returns exactly one integer; evaluation errors also fail closed). ERR means rows whose energy_eV is not a finite real number
  sp_arm_ok "$PY" "$OUT" "$EXP" "$rc"; chk=$?
  echo "arm=$A rc=$rc rows=${SP_ROWS-?} (expected $EXP) ERR=${SP_NERR-?} sp_check_rc=$chk"
  if [ "$chk" -ne 0 ]; then echo "$((rc == 0 ? 9 : rc))" > "$DONE"; echo "FATAL: single points of arm=$A are incomplete" >&2; exit 9; fi
  echo 0 > "$DONE"
done
echo "E2_SP_DONE rc=0 $(date)"
