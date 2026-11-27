# sp_check.sh - check of the single-point CSV that e2_sp.sbatch and e1b_sp.sbatch `source` (finiteness of E_sp).
# Background: the old check passed nerr=$(grep -c ERR ..) to `if [ "$nerr" -ne 0 ]`; when the value was not a single integer, `[` gave an evaluation error (rc=2),
#       the whole if became false, and a file with ERR did not lead to FATAL (fail-open). Here (1) the count is taken from something that returns exactly one integer and is rejected if it is not an integer,
#       (2) the decision has the form `A && B && C || return`, so an evaluation error also counts as a failure (fail-closed).
# Usage: sp_arm_ok <PY> <csv> <expected rows> <rc of the single-point script>   -> rc 0 = pass / 1 = incomplete (rc!=0, wrong row count, or ERR present) / 3 = the count could not be obtained as an integer
#         After running, SP_ROWS and SP_NERR are set. The reason goes to stderr, the summary line to stdout.
SP_CHECK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

sp_int() {   # sp_int <PY> <csv> rows|nerr : print exactly one integer to stdout. Otherwise print nothing and return rc 1
  local v
  v=$("$1" "$SP_CHECK_DIR/sp_count.py" "$2" "$3" 2>/dev/null) || return 1
  case "$v" in ''|*[!0-9]*) return 1 ;; esac
  printf '%s' "$v"
}

sp_arm_ok() {
  local py="$1" csv="$2" exp="$3" rc="$4"
  SP_ROWS=$(sp_int "$py" "$csv" rows) || { echo "SP_CHECK_FAIL: cannot get rows as an integer: $csv" >&2; return 3; }
  SP_NERR=$(sp_int "$py" "$csv" nerr) || { echo "SP_CHECK_FAIL: cannot get nerr as an integer: $csv" >&2; return 3; }
  echo "sp_check: rc=$rc rows=$SP_ROWS (expected $exp) ERR=$SP_NERR csv=$csv"
  [ "$rc" -eq 0 ] && [ "$SP_ROWS" -eq "$exp" ] && [ "$SP_NERR" -eq 0 ] || { echo "SP_CHECK_FAIL: rc=$rc rows=$SP_ROWS(expected $exp) ERR=$SP_NERR" >&2; return 1; }
  return 0
}
