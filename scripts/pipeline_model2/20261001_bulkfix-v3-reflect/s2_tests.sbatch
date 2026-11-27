#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=gpuix
#SBATCH --gres=shard:6
#SBATCH --job-name=v3-s2-tests
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/s2_tests_job_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/s2_tests_job_%j.err
#
# Run MC/tests/test_surface_reflect.py on a gpuix compute node (not on the login host).
# The environment reuses the activate lines of SRC/scripts/c1_gen.sbatch as they are (WT venv, PYTHONPATH=WT).
# First check that mattergen.__file__ is under WT and save the result to V3/logs/s2_env_check.txt.
# Raw output: V3/logs/s2_tests.txt (pytest). --time=00:30:00 (a short job).
set -uo pipefail
NFS_ROOT=${PROJECT_ROOT}
WT="$NFS_ROOT/${MATTERGEN_MODEL2}"
VENV="$NFS_ROOT/mattergen/.venv"
RUN="$NFS_ROOT/fcc-surface/runs/20261001_bulkfix-v3-reflect"
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
cd "$WT" || { echo "FATAL: cd WT failed"; exit 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT"
export PYTHONDONTWRITEBYTECODE=1
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
export SSL_CERT_FILE="$REQUESTS_CA_BUNDLE"
export WANDB_MODE=offline
export V3_RUN="$RUN"
{
  echo "date=$(date -Iseconds) node=$(hostname) job=${SLURM_JOB_ID-none} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}"
  "$VENV/bin/python" -c "import mattergen, torch; print(mattergen.__file__, torch.__version__)"
  echo "WT_CANON=$(readlink -f "$WT")"
} > "$RUN/logs/s2_env_check.txt" 2>&1
cat "$RUN/logs/s2_env_check.txt"
MG_FILE=$("$VENV/bin/python" -c "import mattergen; print(mattergen.__file__)" 2>/dev/null | tail -1)
case "$(readlink -f "$MG_FILE")" in
  "$(readlink -f "$WT")"/*) : ;;
  *) echo "FATAL: mattergen.__file__ is not under WT: $MG_FILE" >&2; exit 3 ;;
esac
"$VENV/bin/python" -m pytest mattergen/tests/test_surface_reflect.py -q -s -p no:cacheprovider > "$RUN/logs/s2_tests.txt" 2>&1
RC=$?
echo "S2_TESTS_DONE rc=$RC $(date)"
tail -5 "$RUN/logs/s2_tests.txt"
exit $RC
