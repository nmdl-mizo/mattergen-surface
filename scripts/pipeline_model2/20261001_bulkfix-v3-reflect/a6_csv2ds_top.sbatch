#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=gpuix
#SBATCH --gres=shard:6
#SBATCH --job-name=bulkfix-v3-a6top
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/a6_csv2ds_top_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/a6_csv2ds_top_%j.err
#
# [r3] Copy of a6_csv2ds.sbatch (the original is not edited). The csv is replaced by V3/data/csv_top and the dataset name by Pt_110_gammatop_cell24_v3.
# Create the dataset cache (csv-to-dataset). Copy of SRC/scripts/a6_csv2ds.sbatch (stage A-6 of the earlier recipe). Submit to the gpuix partition.
# Differences from the original: RUN points to V3, DS is Pt_110_gammatop_cell24_v3, new log destination and job name, and env var A6_DRYRUN=1 (print the resolved values and exit;
#   works outside SLURM too). --csv-folder is V3/data/csv_top, --cache-folder is WT/datasets/cache (unchanged). --time is the same 00:30:00 as the original.
# The original comments follow.
# Copied from an earlier csv-to-dataset script (venv activation, CA bundle, check of the WT mattergen). Differences:
#   --csv-folder RUN/data/csv_top, --dataset-name Pt_110_gamma_cell24_bulkfix, the two output locations, and the --time rationale below.
# --time rationale: a similar earlier job took Elapsed = 00:00:14 (102 structures).
#   With about 20x more structures (about 2,000) and 56/42x more atoms: 14 s x 20 x 1.33 = 373 s, x1.5 = about 9 min.
#   The default 00:30:00 is larger (not below measured time x 1.5), so 00:30:00 is kept.
# Note: not usable on hx (CPU) nodes (torch_scatter in this venv needs GLIBC_2.32, which the hx OS lacks; measured 2026-09-30).
# Prerequisite: a4_build.py (build) has finished creating RUN/data/csv_top/{train,val,test}.csv.
# Acceptance: surface_role.json and surface_energy_J_m2.json under WT/datasets/cache/Pt_110_gamma_cell24_bulkfix/train/.
#
# Usage (on the submit host):
#   sbatch --dependency=afterok:<a4_build jobid> a6_csv2ds.sbatch   (a4 runs on a different cluster, so afterok cannot be used;
#   in that case, check that a4 has finished and submit this job on its own)
set -uo pipefail

NFS_ROOT=${PROJECT_ROOT}
WT="$NFS_ROOT/${MATTERGEN_MODEL2}"
VENV="$NFS_ROOT/mattergen/.venv"
RUN="$NFS_ROOT/fcc-surface/runs/20261001_bulkfix-v3-reflect"
DS=Pt_110_gammatop_cell24_v3

echo "J-A6 started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
if [ "${A6_DRYRUN-0}" = "1" ]; then
  echo "A6_DRYRUN RUN=$RUN DS=$DS csv_folder=$RUN/data/csv_top cache_folder=$WT/datasets/cache cache_target=$WT/datasets/cache/$DS (exists: $([ -e "$WT/datasets/cache/$DS" ] && echo yes || echo no))"
  for f in train val test; do echo "A6_DRYRUN csv $f: $([ -s "$RUN/data/csv_top/$f.csv" ] && echo present || echo MISSING)"; done
  echo "A6_DRYRUN cmd: csv-to-dataset --csv-folder $RUN/data/csv_top --dataset-name $DS --cache-folder $WT/datasets/cache"
  exit 0
fi

for f in train val test; do
  [ -s "$RUN/data/csv_top/$f.csv" ] || { echo "FATAL: $RUN/data/csv_top/$f.csv is missing (a4_build not finished?)"; exit 2; }
done
if [ -e "$WT/datasets/cache/$DS" ]; then
  echo "FATAL: $WT/datasets/cache/$DS already exists (overwriting is forbidden)"; exit 5
fi

cd "$WT" || { echo "FATAL: cd WT failed"; exit 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT"
export PYTHONDONTWRITEBYTECODE=1
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
export SSL_CERT_FILE="$REQUESTS_CA_BUNDLE"

MG_FILE=$("$VENV/bin/python" -c "import mattergen; print(mattergen.__file__)")
echo "mattergen.__file__=$MG_FILE"
# On gpuix GPU nodes realpath may resolve to ${NFS_MOUNT_LOCAL}/..., which can differ from $WT as a string.
# Compare realpaths with each other.
WT_CANON=$(readlink -f "$WT")
MG_CANON=$(readlink -f "$MG_FILE")
echo "WT_CANON=$WT_CANON MG_CANON=$MG_CANON"
case "$MG_CANON" in
  "$WT_CANON"/*) : ;;
  *) echo "FATAL: mattergen.__file__ is not under WT: $MG_FILE (canon=$MG_CANON, WT_canon=$WT_CANON)" >&2; exit 3 ;;
esac

csv-to-dataset \
  --csv-folder "$RUN/data/csv_top" \
  --dataset-name "$DS" \
  --cache-folder "$WT/datasets/cache"
RC=$?
echo "csv-to-dataset rc=$RC"

ls -la "$WT/datasets/cache/$DS/train" "$WT/datasets/cache/$DS/val" "$WT/datasets/cache/$DS/test" 2>&1
for f in surface_role.json surface_energy_J_m2.json; do
  [ -s "$WT/datasets/cache/$DS/train/$f" ] || { echo "FAIL: train/$f is missing"; RC=4; }
done
echo "J-A6_DONE rc=$RC"
exit "$RC"
