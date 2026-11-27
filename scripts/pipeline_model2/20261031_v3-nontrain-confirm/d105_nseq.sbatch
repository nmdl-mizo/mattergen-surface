#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=d105-nseq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2000M
# CPU job that makes n_seq.csv for the seeds 45-54 (d105_nseq.py. The partition is given on the submitting CLI: -p ix14-23; --time is not given).
set -uo pipefail
NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261031_v3-nontrain-confirm
PY=$NFS/miniconda3/envs/mace-mh/bin/python
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
"$PY" "$RUN/scripts/d105_nseq.py" --root "$RUN" --seeds 45-54
rc=$?
echo "D105_NSEQ_SBATCH_DONE rc=$rc $(date)"
exit "$rc"
