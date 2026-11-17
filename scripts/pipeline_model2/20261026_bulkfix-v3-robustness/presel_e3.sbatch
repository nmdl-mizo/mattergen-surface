#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=g99-presel-e3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
# 設計図99 §3-D-1: 2d の選定入力（s43 の緩和後 eval_samples.csv）を a_judge より前に作るための前段集計。
# e3_aggregate.py だけを別の出力先 gen_s43/results_presel に向けて走らせる。gen_s43/results（judge の出力先）には書かない。
# e3_aggregate.py は ref-dir/n_seq.csv を読む（ev/results/n_seq.csv が無いとき）。$RUN/results に n_seq.csv は無いので、
# $RUN/results へのリンク＋gen_s43/n_seq.csv の複写を並べた参照ディレクトリ results_presel_ref を作って --ref-dir に渡す（judge が results/n_seq.csv に gen_s43/n_seq.csv を複写するのと同じ入力）。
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
