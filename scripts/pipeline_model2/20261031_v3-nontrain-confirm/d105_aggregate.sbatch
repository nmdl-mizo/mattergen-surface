#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=d105-agg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
# 設計図105 §4 工程: seed 別の集計（e3_aggregate.py。a_judge.sbatch の集計部だけを残した複写。e4_judge は 72/99 の判定器なので使わない）。
# array 0-9 の各タスクが 1 seed（45+タスク番号）を担当。CPU（nfsix0-in の ix14-23。mace-mh env）。partition は投入側 CLI（-p ix14-23）、--time は付けない。
# 入力: gen_s<seed>/{n_seq.csv, gen/<arm>/, sp/<arm>.csv, relax/<arm>/shard_*/}。出力: gen_s<seed>/results/{eval_samples.csv, eval_extra.csv, pairing.json, n_seq.csv, sha256.txt}。
# 完了マーカ: $RUN/logs/agg_s<seed>_DONE（中身 rc）。既にあれば停止（上書き禁止）。
set -uo pipefail
NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261031_v3-nontrain-confirm
PY=$NFS/miniconda3/envs/mace-mh/bin/python
TASK="${SLURM_ARRAY_TASK_ID:-${D105_TASK:?SLURM_ARRAY_TASK_ID か D105_TASK が必要}}"
case "$TASK" in ''|*[!0-9]*) echo "FATAL: タスク番号が整数でない: $TASK" >&2; exit 2 ;; esac
[ "$TASK" -le 9 ] || { echo "FATAL: タスク番号は 0-9: $TASK" >&2; exit 2; }
SEED=$((45 + TASK)); G_ROOT=$RUN/gen_s$SEED
export V3R_EVAL_ROOT="$RUN" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
DONE="$RUN/logs/agg_s${SEED}_DONE"
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} seed=$SEED root=$G_ROOT"
[ -e "$DONE" ] && { echo "FATAL: $DONE が既にある（再投入禁止）" >&2; exit 2; }
for need in "$G_ROOT/n_seq.csv" "$RUN/results/targets.json" "$RUN/results/split_keys.csv" "$RUN/results/enum_keys_post.csv" "$RUN/results/attractors_v3.csv"; do
  [ -s "$need" ] || { echo "FATAL: $need が無い" >&2; echo 2 > "$DONE"; exit 2; }
done
for a in L3 L4 U; do
  [ -e "$G_ROOT/gen/$a/ALL_DONE" ] && [ -s "$G_ROOT/sp/$a.csv" ] && [ -d "$G_ROOT/relax/$a" ] || { echo "FATAL: seed $SEED の腕 $a の gen/ALL_DONE・sp・relax が揃っていない" >&2; echo 2 > "$DONE"; exit 2; }
done
mkdir -p "$G_ROOT/results"
if [ -e "$G_ROOT/results/n_seq.csv" ]; then cmp -s "$G_ROOT/n_seq.csv" "$G_ROOT/results/n_seq.csv" || { echo "FATAL: results/n_seq.csv が n_seq.csv と違う" >&2; echo 2 > "$DONE"; exit 2; }
else cp "$G_ROOT/n_seq.csv" "$G_ROOT/results/n_seq.csv"; fi
echo "=== e3_aggregate ($(date))"
"$PY" "$RUN/scripts/e3_aggregate.py" --ev "$G_ROOT" --ref-dir "$RUN/results" --out-dir "$G_ROOT/results" --expect-l 128 --expect-u 128
rc=$?
echo "rc=$rc"
if [ "$rc" -eq 0 ]; then ( cd "$G_ROOT/results" && sha256sum eval_samples.csv eval_extra.csv pairing.json n_seq.csv > sha256.txt ); fi
echo "$rc" > "$DONE"
echo "D105_AGG_DONE seed=$SEED rc=$rc $(date)"
exit "$rc"
