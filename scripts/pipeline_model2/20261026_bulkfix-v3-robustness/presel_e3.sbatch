#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=g99-presel-e3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
# Preliminary aggregation to create the selection input (eval_samples.csv after relaxation of s43) before a_judge.
# Run only e3_aggregate.py with a different output location gen_s43/results_presel. Nothing is written to gen_s43/results (the output of judge).
# e3_aggregate.py reads ref-dir/n_seq.csv (when ev/results/n_seq.csv is absent). There is no n_seq.csv in $RUN/results, so
# a reference directory results_presel_ref is made that holds links into $RUN/results plus a copy of gen_s43/n_seq.csv, and passed to --ref-dir (the same input as when judge copies gen_s43/n_seq.csv to results/n_seq.csv).
set -uo pipefail
NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261026_bulkfix-v3-robustness
PY=$NFS/miniconda3/envs/mace-mh/bin/python
export V3R_EVAL_ROOT="$RUN" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
OUT=$RUN/gen_s43/results_presel
REF=$RUN/gen_s43/results_presel_ref
mkdir -p "$OUT" "$REF"
cp "$RUN/gen_s43/n_seq.csv" "$OUT/n_seq.csv"
cp "$RUN/gen_s43/n_seq.csv" "$REF/n_seq.csv"
for f in attractors_v3.csv enum_keys_post.csv split_keys.csv targets.json; do ln -sf "$RUN/results/$f" "$REF/$f"; done
"$PY" "$RUN/scripts/e3_aggregate.py" --ev "$RUN/gen_s43" --ref-dir "$REF" --out-dir "$OUT"
rc=$?
echo "PRESEL_E3_DONE rc=$rc $(date)"
exit "$rc"
