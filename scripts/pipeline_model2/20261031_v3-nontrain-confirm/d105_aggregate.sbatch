#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=d105-agg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
# Per-seed aggregation (e3_aggregate.py; a copy of a_judge.sbatch keeping only the aggregation part. e4_judge is the judge of the earlier evaluations, so it is not used).
# Each task of the array 0-9 handles one seed (45 + task number). CPU (nodes of the gpuix cluster; mace-mh env). The partition is given on the submitting CLI (-p ix14-23); --time is not given.
# Input: gen_s<seed>/{n_seq.csv, gen/<arm>/, sp/<arm>.csv, relax/<arm>/shard_*/}. Output: gen_s<seed>/results/{eval_samples.csv, eval_extra.csv, pairing.json, n_seq.csv, sha256.txt}.
# Completion marker: $RUN/logs/agg_s<seed>_DONE (content = rc). Stop if it already exists (no overwriting).
set -uo pipefail
NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261031_v3-nontrain-confirm
PY=$NFS/miniconda3/envs/mace-mh/bin/python
TASK="${SLURM_ARRAY_TASK_ID:-${D105_TASK:?SLURM_ARRAY_TASK_ID or D105_TASK is required}}"
case "$TASK" in ''|*[!0-9]*) echo "FATAL: the task number is not an integer: $TASK" >&2; exit 2 ;; esac
[ "$TASK" -le 9 ] || { echo "FATAL: the task number must be 0-9: $TASK" >&2; exit 2; }
SEED=$((45 + TASK)); G_ROOT=$RUN/gen_s$SEED
export V3R_EVAL_ROOT="$RUN" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
DONE="$RUN/logs/agg_s${SEED}_DONE"
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} seed=$SEED root=$G_ROOT"
[ -e "$DONE" ] && { echo "FATAL: $DONE already exists (no resubmission)" >&2; exit 2; }
for need in "$G_ROOT/n_seq.csv" "$RUN/results/targets.json" "$RUN/results/split_keys.csv" "$RUN/results/enum_keys_post.csv" "$RUN/results/attractors_v3.csv"; do
  [ -s "$need" ] || { echo "FATAL: $need is missing" >&2; echo 2 > "$DONE"; exit 2; }
done
for a in L3 L4 U; do
  [ -e "$G_ROOT/gen/$a/ALL_DONE" ] && [ -s "$G_ROOT/sp/$a.csv" ] && [ -d "$G_ROOT/relax/$a" ] || { echo "FATAL: gen/ALL_DONE, sp and relax of arm $a of seed $SEED are not all present" >&2; echo 2 > "$DONE"; exit 2; }
done
mkdir -p "$G_ROOT/results"
if [ -e "$G_ROOT/results/n_seq.csv" ]; then cmp -s "$G_ROOT/n_seq.csv" "$G_ROOT/results/n_seq.csv" || { echo "FATAL: results/n_seq.csv differs from n_seq.csv" >&2; echo 2 > "$DONE"; exit 2; }
else cp "$G_ROOT/n_seq.csv" "$G_ROOT/results/n_seq.csv"; fi
echo "=== e3_aggregate ($(date))"
"$PY" "$RUN/scripts/e3_aggregate.py" --ev "$G_ROOT" --ref-dir "$RUN/results" --out-dir "$G_ROOT/results" --expect-l 128 --expect-u 128
rc=$?
echo "rc=$rc"
if [ "$rc" -eq 0 ]; then ( cd "$G_ROOT/results" && sha256sum eval_samples.csv eval_extra.csv pairing.json n_seq.csv > sha256.txt ); fi
echo "$rc" > "$DONE"
echo "D105_AGG_DONE seed=$SEED rc=$rc $(date)"
exit "$rc"
