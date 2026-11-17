#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3ev-errcause
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2000M
# 作業2(a): nerr が「0\n0」になる原因の実測。計算ノード上（--get-user-env・set -uo pipefail は e2_sp.sbatch と同じ）で、
# 書き方 A（改修前 e2_sp.sbatch:40 の現行形）と書き方 B（`|| echo 0` を付けた形）を、ERR なし／ERR 1 件の実 CSV に当て、値・終了コード・旧述語の結果を出す。
# 出力は EV/logs/witness_errcheck_cause.txt。
set -uo pipefail
EV=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval
T=$EV/tmp/errcheck
LOG=$EV/logs/witness_errcheck_cause.txt
[ -e "$LOG" ] && { echo "FATAL: $LOG が既に存在" >&2; exit 2; }
exec > >(tee "$LOG") 2>&1
echo "# 作業2(a) 原因の実測 $(date) node=$(hostname) job=${SLURM_JOB_ID-none} bash=$BASH_VERSION grep=$(command -v grep)"
oldpred() { if [ "$1" -ne 0 ] || [ "$2" -ne "$3" ] || [ "$4" -ne 0 ]; then return 0; fi; return 1; }
for f in w_clean5.csv w_err1_of5.csv w_real64_clean.csv w_real64_err1.csv; do
  OUT=$T/$f; EXP=$(( $(/usr/bin/grep -c . "$OUT") - 1 ))   # EXP は表示用（旧 n と同じ式。多行メッセージ無しの CSV のみ）
  echo "=== $f"
  # 書き方 A
  nerr=$(grep -c "ERR" "$OUT" 2>/dev/null); st=$?; nerr=${nerr:-0}
  echo "  A: nerr=\$(grep -c ERR f 2>/dev/null); nerr=\${nerr:-0}      grep の終了コード=$st  nerr=$(printf '%q' "$nerr")  行数=$(printf '%s' "$nerr" | /usr/bin/grep -c '^')"
  oldpred 0 "$EXP" "$EXP" "$nerr" 2>/tmp/_errcause.$$; r=$?; echo "     旧述語 → FATAL 側に入ったか=$([ $r -eq 0 ] && echo はい || echo いいえ)  述語の stderr=[$(cat /tmp/_errcause.$$)]"
  # 書き方 B
  nerr=$(grep -c "ERR" "$OUT" 2>/dev/null || echo 0)
  echo "  B: nerr=\$(grep -c ERR f 2>/dev/null || echo 0)             nerr=$(printf '%q' "$nerr")  行数=$(printf '%s' "$nerr" | /usr/bin/grep -c '^')"
  oldpred 0 "$EXP" "$EXP" "$nerr" 2>/tmp/_errcause.$$; r=$?; echo "     旧述語 → FATAL 側に入ったか=$([ $r -eq 0 ] && echo はい || echo いいえ)  述語の stderr=[$(cat /tmp/_errcause.$$)]"
done
echo "CAUSE_DONE"
