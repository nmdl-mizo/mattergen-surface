#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-e1b-sp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e1b_sp_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e1b_sp_%j.err
# Single points of stage E1b: MACE single points of the as-generated structures of EV/gen_e749/{L1,L4} (64 each) (an earlier single-point script) -> EV/sp_e749/<arm>.csv, then e1b_collect.py -> EV/results/e749_samples.csv. No relaxation.
# **partition, gres and time are not written in #SBATCH** (given on the submitting CLI. gpuix: --gres=shard:10 and --time=00:20:00 (unmeasured estimate; 128 structures, expected under 1 s each) / gpuxx2: --gres=gpu:1, no --time). GPU14, tokyo and gpuyx are not allowed.
# Prerequisite: the E1b stage of e1_gen_5arms.sbatch has finished (EV/gen_e749/{L1,L4}/ALL_DONE). Env var E1B_EV: replaces EV for dry runs with synthetic input. E1B_DEVICE=cpu is only for dry runs with synthetic input.
set -uo pipefail
NFS=${PROJECT_ROOT}
EV="${E1B_EV:-$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval}"
R1=$NFS/fcc-surface/runs/20260927_bulkfix-p1-pt
PY=$NFS/miniconda3/envs/mace-mh/bin/python
SPCHK="$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval/scripts/sp_check.sh"   # shared function for checking the single-point CSV (same code as E2)
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} EV=$EV"
. "$SPCHK" || { echo "FATAL: cannot read $SPCHK" >&2; exit 2; }
source "$NFS/miniconda3/etc/profile.d/conda.sh"
conda activate mace-mh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DEV=cuda; [ "${E1B_DEVICE-}" = "cpu" ] && DEV=cpu
[ "$DEV" = "cuda" ] && { "$PY" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib 10 || { echo "FATAL: not enough VRAM" >&2; exit 4; }; }
mkdir -p "$EV/sp_e749" "$EV/logs" "$EV/results"
for A in L1 L4; do
  F="$EV/gen_e749/$A/filelist.txt"; OUT="$EV/sp_e749/$A.csv"
  [ -s "$F" ] && [ -e "$EV/gen_e749/$A/ALL_DONE" ] || { echo "FATAL: filelist/ALL_DONE of $A is missing" >&2; exit 1; }
  [ "$(grep -c . "$F")" -eq 64 ] || { echo "FATAL: filelist of $A does not have 64 lines" >&2; exit 1; }
  [ -e "$OUT" ] && { echo "FATAL: $OUT already exists (overwriting is forbidden)" >&2; exit 2; }
  "$PY" "$R1/scripts/p1_s4_sp.py" --filelist "$F" --out "$OUT" --device "$DEV"; rc=$?
  # The check is sp_arm_ok of sp_check.sh (same as e2_sp.sbatch; FATAL for any of ERR>=1, rc!=0, row count != 64, non-integer count)
  sp_arm_ok "$PY" "$OUT" 64 "$rc"; chk=$?
  echo "arm=$A rc=$rc rows=${SP_ROWS-?} ERR=${SP_NERR-?} sp_check_rc=$chk"
  [ "$chk" -eq 0 ] || { echo "FATAL: single points of arm=$A are incomplete" >&2; exit 9; }
done
if [ -n "${E1B_EV-}" ]; then
  "$PY" "$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval/scripts/e1b_collect.py" --ev "$EV" --out "$EV/results/e749_samples.csv"
else
  "$PY" "$EV/scripts/e1b_collect.py"
fi
rc=$?
echo "E1B_SP_DONE rc=$rc $(date)"; exit $rc
