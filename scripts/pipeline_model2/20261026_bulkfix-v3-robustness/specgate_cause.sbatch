#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3ev-specgate-cause
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2000M
# Determine the cause of a spec gate FAIL in E1 (deprecations_registry_unreadable=FileNotFoundError): measure which paths are visible and which are not from the compute node.
set -uo pipefail
echo "node=$(hostname) job=${SLURM_JOB_ID-none} date=$(date -Iseconds)"
for p in ${PROJECT_ROOT}/docs/deprecations.yaml ${PROJECT_ROOT}/docs/deprecations.yaml \
         ${PROJECT_ROOT}/bin/spec_card.py ${PROJECT_ROOT}/bin/spec_card.py \
         ${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml ${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml \
         ${MATTERGEN_MODEL2}/outputs/Pt_110_gammatop_cell24_v3reflect_seed42/config.yaml; do
  if test -e "$p"; then echo "VISIBLE   $p"; ls -la "$p"; else echo "NOT_FOUND $p"; fi
done
echo "--- existence of ${NFS_MOUNT_LOCAL}:"; ls -ld ${NFS_MOUNT_LOCAL} 2>&1 | head -2
