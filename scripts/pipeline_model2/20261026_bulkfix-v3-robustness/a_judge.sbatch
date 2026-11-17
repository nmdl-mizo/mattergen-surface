#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=g99-judge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24000M
# 設計図99 §3-A 4.-5.（A-judge）・§3-B 4.（B-judge）: E_ と同じ集計（e3_aggregate.py → e4_judge.py judge → estimates）。CPU（nfsix0-in の ix14-23。mace-mh env。gpuix の afterok と同じクラスタで依存を張れる）。
# thr_in は複写した $RUN/results/calibration.json の値（0.2941424852371579、paired）を --cal で渡す。nq は seed ごとのデータで出す（置換 10000 回、default_rng(0)＝e4_judge の既定）。
# 環境変数（必須）: G_ROOT（サブ run のルート）、G_TAG。任意: G_WAIT_FILE（このファイルが現れるまで待つ。s43 の判定は dft/selection_list.json を待つ＝AC-7「selection_list.json の mtime が judge.json より前」を機構で保証）、
#   G_WAIT_MAX_SEC（待つ上限秒。既定なし＝G_WAIT_FILE があるときは必須。超えたら rc=6）。
# 入力: $G_ROOT/{n_seq.csv, gen/<arm>/, sp/<arm>.csv, relax/<arm>/shard_*/}。出力: $G_ROOT/results/{eval_samples.csv, eval_extra.csv, pairing.json, judge.json, estimates.json, n_seq.csv}。
# 完了マーカ: $RUN/logs/judge_${G_TAG}_DONE（中身 rc）。既にあれば停止（E_ の judge は上書き禁止）。
set -uo pipefail
NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261026_bulkfix-v3-robustness
PY=$NFS/miniconda3/envs/mace-mh/bin/python
: "${G_ROOT:?}" "${G_TAG:?}"
case "$G_ROOT" in "$RUN"/*) : ;; *) echo "FATAL: G_ROOT が RUN 配下でない: $G_ROOT" >&2; exit 2 ;; esac
export V3R_EVAL_ROOT="$RUN" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
DONE="$RUN/logs/judge_${G_TAG}_DONE"
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none} root=$G_ROOT V3R_EVAL_ROOT=$V3R_EVAL_ROOT"
[ -e "$DONE" ] && { echo "FATAL: $DONE が既にある（再投入禁止）" >&2; exit 2; }
if [ -n "${G_WAIT_FILE-}" ]; then
  : "${G_WAIT_MAX_SEC:?G_WAIT_FILE があるのに G_WAIT_MAX_SEC が無い（自己終了条件が必要・D2）}"
  t0=$(date +%s)
  while [ ! -s "$G_WAIT_FILE" ]; do
    [ $(( $(date +%s) - t0 )) -ge "$G_WAIT_MAX_SEC" ] && { echo "FATAL: $G_WAIT_FILE が ${G_WAIT_MAX_SEC}s 待っても現れない" >&2; echo 6 > "$DONE"; exit 6; }
    sleep 60
  done
  echo "待機終了: $G_WAIT_FILE を確認 ($(stat -c '%y' "$G_WAIT_FILE"))"
fi
for need in "$G_ROOT/n_seq.csv" "$RUN/results/calibration.json" "$RUN/results/targets.json" "$RUN/results/split_keys.csv"; do [ -s "$need" ] || { echo "FATAL: $need が無い" >&2; echo 2 > "$DONE"; exit 2; }; done
mkdir -p "$G_ROOT/results"
if [ -e "$G_ROOT/results/n_seq.csv" ]; then cmp -s "$G_ROOT/n_seq.csv" "$G_ROOT/results/n_seq.csv" || { echo "FATAL: results/n_seq.csv が n_seq.csv と違う" >&2; echo 2 > "$DONE"; exit 2; }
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
