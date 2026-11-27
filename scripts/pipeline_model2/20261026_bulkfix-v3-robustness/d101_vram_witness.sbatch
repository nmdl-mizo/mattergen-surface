#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=gpuix
#SBATCH --gres=shard:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2000M
# VRAM witness of the training script (a short job within 5 minutes. Submitting CLI: --time=00:05:00 --job-name=d101-vram-wit).
# It only calls runner_guards.py vram-precheck with --min-free-gib 999 (never enough -> rc!=0) and 0 (always enough -> rc=0). Same python and same call as in b_ft_v3_gpuix.sbatch.
set -uo pipefail
NFS=${PROJECT_ROOT}
VENV=$NFS/mattergen/.venv
echo "node=$(hostname) job=${SLURM_JOB_ID-none} date=$(date -Iseconds) CUDA_VISIBLE_DEVICES=$(printenv CUDA_VISIBLE_DEVICES || echo '<unset>')"
echo "nvidia-smi: $(nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader | paste -sd';' -)"
echo "## (1) --min-free-gib 999 (expected: rc!=0)"
"$VENV/bin/python" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib 999
rc999=$?
echo "rc999=$rc999"
echo "## (2) --min-free-gib 0 (expected: rc=0)"
"$VENV/bin/python" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib 0
rc0=$?
echo "rc0=$rc0"
echo "## (3) --min-free-gib 61.02 (the default threshold of b_ft_v3_gpuix.sbatch. Measured at this time. Either result is acceptable)"
"$VENV/bin/python" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib 61.02
rc6102=$?
echo "rc6102=$rc6102"
if [ "$rc999" -ne 0 ] && [ "$rc0" -eq 0 ]; then echo "D101_VRAM_WITNESS PASS (999→rc=$rc999≠0, 0→rc=$rc0)"; exit 0; else echo "D101_VRAM_WITNESS FAIL (999→rc=$rc999, 0→rc=$rc0)"; exit 1; fi
