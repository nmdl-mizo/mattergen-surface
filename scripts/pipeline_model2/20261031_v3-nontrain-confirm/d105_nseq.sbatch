#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=d105-nseq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2000M
# 設計図105 AC-2: seed 45〜54 の n_seq.csv を作る CPU ジョブ（d105_nseq.py。partition は投入側 CLI: -p ix14-23、--time は付けない）。
set -uo pipefail
NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261031_v3-nontrain-confirm
PY=$NFS/miniconda3/envs/mace-mh/bin/python
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
"$PY" "$RUN/scripts/d105_nseq.py" --root "$RUN" --seeds 45-54
rc=$?
echo "D105_NSEQ_SBATCH_DONE rc=$rc $(date)"
exit "$rc"
