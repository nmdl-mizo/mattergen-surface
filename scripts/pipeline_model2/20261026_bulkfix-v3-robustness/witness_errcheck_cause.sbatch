#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3ev-errcause
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2000M
# Measure the cause of nerr becoming "0\n0". On a compute node (--get-user-env and set -uo pipefail as in e2_sp.sbatch),
# apply form A (the form before the fix in e2_sp.sbatch) and form B (with `|| echo 0` added) to real CSVs without ERR and with 1 ERR, and print the value, exit code and result of the old predicate.
# The output is EV/logs/witness_errcheck_cause.txt.
set -uo pipefail
EV=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval
T=$EV/tmp/errcheck
LOG=$EV/logs/witness_errcheck_cause.txt
[ -e "$LOG" ] && { echo "FATAL: $LOG already exists" >&2; exit 2; }
exec > >(tee "$LOG") 2>&1
echo "# measurement of the cause $(date) node=$(hostname) job=${SLURM_JOB_ID-none} bash=$BASH_VERSION grep=$(command -v grep)"
oldpred() { if [ "$1" -ne 0 ] || [ "$2" -ne "$3" ] || [ "$4" -ne 0 ]; then return 0; fi; return 1; }
for f in w_clean5.csv w_err1_of5.csv w_real64_clean.csv w_real64_err1.csv; do
  OUT=$T/$f; EXP=$(( $(/usr/bin/grep -c . "$OUT") - 1 ))   # EXP is for display (same formula as the old n; only for CSVs without multi-line messages)
  echo "=== $f"
  # form A
  nerr=$(grep -c "ERR" "$OUT" 2>/dev/null); st=$?; nerr=${nerr:-0}
  echo "  A: nerr=\$(grep -c ERR f 2>/dev/null); nerr=\${nerr:-0}      exit code of grep=$st  nerr=$(printf '%q' "$nerr")  lines=$(printf '%s' "$nerr" | /usr/bin/grep -c '^')"
  oldpred 0 "$EXP" "$EXP" "$nerr" 2>/tmp/_errcause.$$; r=$?; echo "     old predicate -> reached the FATAL side=$([ $r -eq 0 ] && echo yes || echo no)  stderr of the predicate=[$(cat /tmp/_errcause.$$)]"
  # form B
  nerr=$(grep -c "ERR" "$OUT" 2>/dev/null || echo 0)
  echo "  B: nerr=\$(grep -c ERR f 2>/dev/null || echo 0)             nerr=$(printf '%q' "$nerr")  lines=$(printf '%s' "$nerr" | /usr/bin/grep -c '^')"
  oldpred 0 "$EXP" "$EXP" "$nerr" 2>/tmp/_errcause.$$; r=$?; echo "     old predicate -> reached the FATAL side=$([ $r -eq 0 ] && echo yes || echo no)  stderr of the predicate=[$(cat /tmp/_errcause.$$)]"
done
echo "CAUSE_DONE"
