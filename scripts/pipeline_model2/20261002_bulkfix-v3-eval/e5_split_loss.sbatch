#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-e5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e5_split_loss_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e5_split_loss_%j.err
# Stage E5 (production): denoising loss of train/val/test with the final checkpoint of CK (same t and same noise seed for the 3 splits, 5 repetitions) -> EV/results/split_loss.csv,
# trend of the val loss in the training log (W&B offline) -> EV/results/val_curve.csv. **Submit after training has finished** (exactly one last.ckpt of CK, global_step 9750).
# **partition, gres and time are not written in #SBATCH** (given on the submitting CLI. gpuix: --gres=shard:20 and --time (unmeasured; the seconds per evaluation point were measured in the wiring check under EV/tmp/wiring_test/e5; see EV/NOTE.md) /
#  gpuxx2: --gres=gpu:1, no --time). GPU14, tokyo and gpuyx are not allowed. The training output dir can be replaced with the environment variable V3_CKPT.
# Stop if any output already exists (no overwriting).
set -uo pipefail
NFS=${PROJECT_ROOT}
WT=$NFS/${MATTERGEN_MODEL2}
VENV=$NFS/mattergen/.venv
V3=$NFS/fcc-surface/runs/20261001_bulkfix-v3-reflect
EV=$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval
CKPT="${V3_CKPT:-$WT/outputs/Pt_110_gammatop_cell24_v3reflect_seed42}"
PY=$VENV/bin/python
echo "Job started at: $(date)  JobID: ${SLURM_JOB_ID-none}  Node: ${SLURMD_NODENAME-none}  ckpt=$CKPT"
for f in split_loss.csv val_curve.csv; do [ -e "$EV/results/$f" ] && { echo "FATAL: $EV/results/$f already exists (overwriting is forbidden)" >&2; exit 5; }; done
cd "$WT" || exit 3
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
EXPECT=$("$PY" -c "import json;print(int(json.load(open('$V3/results/constants.json'))['expected_global_step']))")
"$PY" "$EV/scripts/e5_split_loss.py" --ckpt "$CKPT" --expect-step "$EXPECT" --out "$EV/results/split_loss.csv"
rc=$?
echo "e5_split_loss rc=$rc"
[ "$rc" -eq 0 ] || exit "$rc"
W=$(ls -d "$CKPT"/wandb/offline-run-*/run-*.wandb 2>/dev/null)
[ "$(echo "$W" | grep -c .)" -eq 1 ] || { echo "FATAL: the number of W&B .wandb files is not 1: '$W'" >&2; exit 6; }
"$PY" "$EV/scripts/e5_val_curve.py" --wandb-file "$W" --out "$EV/results/val_curve.csv"
rc=$?
echo "E5_DONE rc=$rc $(date)"
exit $rc
