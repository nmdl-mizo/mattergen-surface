#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=gpuix
#SBATCH --gres=shard:30
#SBATCH --job-name=v3-wiring-gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50000M
#SBATCH --time=00:30:00
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/wiring_test_gen_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/wiring_test_gen_%j.err
# Extra wiring check: run gen_v3.py --wiring-test-only with the existing model OLDCKPT (global_step 11250, SurfaceWrappedVESDE) for only 6 samples
# to check that the mixed-N generation path (collate, GuidedPredictorCorrector, SurfaceScaffoldProjector, CIF writing, checks) runs to the end.
# The output goes to V3/tmp/wiring_test/ (not a deliverable). N is drawn from the NUM_ATOMS distribution V3. The environment is the same as gen_v3_run.sbatch.
# --time=00:30:00 (expected to take a few minutes for 1000 steps and 6 samples). gres is shard:30, following the gpuix experience of SRC/scripts/c1_gen.
set -uo pipefail
NFS_ROOT=${PROJECT_ROOT}
WT="$NFS_ROOT/${MATTERGEN_MODEL2}"
VENV="$NFS_ROOT/mattergen/.venv"
SRC="$NFS_ROOT/fcc-surface/runs/20260929_bulkfix-p2-cell24"
RUN="$NFS_ROOT/fcc-surface/runs/20261001_bulkfix-v3-reflect"
OLDCKPT="$WT/outputs/Pt_110_gamma_cell24_bulkfix_fullft_seed42"
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
cd "$WT" || exit 3
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
OUT="$RUN/tmp/wiring_test/gen_old"
"$VENV/bin/python" "$RUN/scripts/gen_v3.py" --ckpt "$OLDCKPT" --target-gamma-abs 2.08 --n-samples 6 --seed 42 --gs 2.0 --batch-size 6 \
  --out "$OUT" --expect-step 11250 --run "$RUN" --src "$SRC" --wt "$WT" --vram-min-gib 10 --wiring-test-only
rc=$?
echo "WIRING_TEST_SBATCH_DONE rc=$rc $(date)"
exit $rc
