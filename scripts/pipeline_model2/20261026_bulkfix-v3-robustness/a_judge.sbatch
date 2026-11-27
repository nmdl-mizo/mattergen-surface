#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=g99-judge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
# Judge stages (A-judge and B-judge): the same aggregation as the main evaluation (e3_aggregate.py -> e4_judge.py judge -> estimates). CPU (nodes of the gpuix cluster; mace-mh env; a dependency can be set on the gpuix afterok within the same cluster).
# thr_in is the value of the copied $RUN/results/calibration.json (0.2941424852371579, paired), passed with --cal. nq is computed from the data of each seed (10000 permutations, default_rng(0) = the default of e4_judge).
# Environment variables (required): G_ROOT (root of the sub-run), G_TAG. Optional: G_WAIT_FILE (wait until this file appears; the s43 judgement waits for dft/selection_list.json, which guarantees by mechanism that selection_list.json is older than judge.json),
#   G_WAIT_MAX_SEC (upper limit of the wait in seconds. No default; required when G_WAIT_FILE is given. rc=6 if exceeded).
# Input: $G_ROOT/{n_seq.csv, gen/<arm>/, sp/<arm>.csv, relax/<arm>/shard_*/}. Output: $G_ROOT/results/{eval_samples.csv, eval_extra.csv, pairing.json, judge.json, estimates.json, n_seq.csv}.
# Completion marker: $RUN/logs/judge_${G_TAG}_DONE (content = rc). Stop if it already exists (the judge of the main evaluation must not be overwritten).
set -uo pipefail
NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261026_bulkfix-v3-robustness
PY=$NFS/miniconda3/envs/mace-mh/bin/python
: "${G_ROOT:?}" "${G_TAG:?}"
case "$G_ROOT" in "$RUN"/*) : ;; *) echo "FATAL: G_ROOT is not under RUN: $G_ROOT" >&2; exit 2 ;; esac
export V3R_EVAL_ROOT="$RUN" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
DONE="$RUN/logs/judge_${G_TAG}_DONE"
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} root=$G_ROOT V3R_EVAL_ROOT=$V3R_EVAL_ROOT"
[ -e "$DONE" ] && { echo "FATAL: $DONE already exists (no resubmission)" >&2; exit 2; }
if [ -n "${G_WAIT_FILE-}" ]; then
  : "${G_WAIT_MAX_SEC:?G_WAIT_FILE is set but G_WAIT_MAX_SEC is missing (a self-terminating condition is required)}"
  t0=$(date +%s)
  while [ ! -s "$G_WAIT_FILE" ]; do
    [ $(( $(date +%s) - t0 )) -ge "$G_WAIT_MAX_SEC" ] && { echo "FATAL: $G_WAIT_FILE did not appear after waiting ${G_WAIT_MAX_SEC}s" >&2; echo 6 > "$DONE"; exit 6; }
    sleep 60
  done
  echo "wait finished: confirmed $G_WAIT_FILE ($(stat -c '%y' "$G_WAIT_FILE"))"
fi
for need in "$G_ROOT/n_seq.csv" "$RUN/results/calibration.json" "$RUN/results/targets.json" "$RUN/results/split_keys.csv"; do [ -s "$need" ] || { echo "FATAL: $need is missing" >&2; echo 2 > "$DONE"; exit 2; }; done
mkdir -p "$G_ROOT/results"
if [ -e "$G_ROOT/results/n_seq.csv" ]; then cmp -s "$G_ROOT/n_seq.csv" "$G_ROOT/results/n_seq.csv" || { echo "FATAL: results/n_seq.csv differs from n_seq.csv" >&2; echo 2 > "$DONE"; exit 2; }
else cp "$G_ROOT/n_seq.csv" "$G_ROOT/results/n_seq.csv"; fi
run_step() { echo "=== $* ($(date))"; "$@"; local r=$?; echo "rc=$r"; return $r; }
rc=0
run_step "$PY" "$RUN/scripts/e3_aggregate.py" --ev "$G_ROOT" --ref-dir "$RUN/results" --out-dir "$G_ROOT/results" || rc=$?
if [ "$rc" -eq 0 ]; then run_step "$PY" "$RUN/scripts/e4_judge.py" judge --results-dir "$G_ROOT/results" --ev-root "$G_ROOT" --cal "$RUN/results/calibration.json" || rc=$?; fi
if [ "$rc" -eq 0 ]; then run_step "$PY" "$RUN/scripts/e4_judge.py" estimates --results-dir "$G_ROOT/results" --ev-root "$G_ROOT" --cal "$RUN/results/calibration.json" || rc=$?; fi
if [ "$rc" -eq 0 ]; then ( cd "$G_ROOT/results" && sha256sum eval_samples.csv judge.json estimates.json pairing.json n_seq.csv > sha256.txt ); fi
echo "$rc" > "$DONE"
echo "A_JUDGE_DONE tag=$G_TAG rc=$rc $(date)"
exit "$rc"
