#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=g99-sp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
# MACE single points (MACE-MH-1, omat_pbe, float64) of the as-generated structures, the prerequisite of A-judge. A copy of E_/scripts/e2_sp.sbatch with EV and the table of arms turned into environment variables.
# e3_aggregate.py reads sp/<arm>.csv (gamma_pre and broken_pre (d)), so this is needed before A-judge although it is not explicit in the process table (implementer's choice; reported).
# **partition, gres and time are not written in #SBATCH** (submitting CLI): gpuix, --gres=shard:10, --time=00:30:00 (measured in E_: 72 s for 576 structures in 5 arms).
# Environment variables (required): G_ROOT (root of the sub-run), G_ARMS (of the form "L1:128 L2:128 L3:128 L4:128 U:64"; arm name:count), G_TAG.
# Checks: for each arm, filelist line count = CSV row count = expected, and no non-finite energy_eV (sp_check.sh). Per-arm marker $RUN/logs/sp_${G_TAG}_<arm>_DONE (stop if it already exists).
set -uo pipefail
NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261026_bulkfix-v3-robustness
R1=$NFS/fcc-surface/runs/20260927_bulkfix-p1-pt
PY=$NFS/miniconda3/envs/mace-mh/bin/python
SPCHK="$RUN/scripts/sp_check.sh"
: "${G_ROOT:?}" "${G_ARMS:?}" "${G_TAG:?}"
case "$G_ROOT" in "$RUN"/*) : ;; *) echo "FATAL: G_ROOT is not under RUN: $G_ROOT" >&2; exit 2 ;; esac
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} root=$G_ROOT arms=$G_ARMS"
. "$SPCHK" || { echo "FATAL: cannot read $SPCHK" >&2; exit 2; }
source "$NFS/miniconda3/etc/profile.d/conda.sh"
conda activate mace-mh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$G_ROOT/sp" "$RUN/logs"
"$PY" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib 10 || { echo "FATAL: not enough VRAM" >&2; exit 4; }
for spec in $G_ARMS; do
  A="${spec%%:*}"; EXP="${spec##*:}"
  F="$G_ROOT/gen/$A/filelist.txt"; OUT="$G_ROOT/sp/$A.csv"; DONE="$RUN/logs/sp_${G_TAG}_${A}_DONE"
  [ -e "$DONE" ] && { echo "FATAL: $DONE already exists (no resubmission)" >&2; exit 2; }
  [ -s "$F" ] && [ -e "$G_ROOT/gen/$A/ALL_DONE" ] || { echo "FATAL: filelist/ALL_DONE of $A is missing" >&2; exit 1; }
  [ "$(grep -c . "$F")" -eq "$EXP" ] || { echo "FATAL: filelist of $A does not have $EXP lines" >&2; exit 1; }
  [ -e "$OUT" ] && { echo "FATAL: $OUT already exists (overwriting is forbidden)" >&2; exit 2; }
  "$PY" "$R1/scripts/p1_s4_sp.py" --filelist "$F" --out "$OUT" --device cuda
  rc=$?
  sp_arm_ok "$PY" "$OUT" "$EXP" "$rc"; chk=$?
  echo "arm=$A rc=$rc rows=${SP_ROWS-?} (expected $EXP) ERR=${SP_NERR-?} sp_check_rc=$chk"
  if [ "$chk" -ne 0 ]; then echo "$((rc == 0 ? 9 : rc))" > "$DONE"; echo "FATAL: single points of arm=$A are incomplete" >&2; exit 9; fi
  echo 0 > "$DONE"
done
echo "G_SP_DONE rc=0 $(date)"
