# sp_check.sh — e2_sp.sbatch・e1b_sp.sbatch が `source` する単点 CSV 検査（設計図72 §5b(ii) E_sp の有限性・LESSONS C12）。
# 経緯: 旧判定は nerr=$(grep -c ERR ..) を `if [ "$nerr" -ne 0 ]` へ渡しており、値が整数 1 つでないと `[` が評価エラー（rc=2）になり
#       if 全体が偽＝ERR があっても FATAL にならなかった（fail-open）。ここでは (1) 件数は整数 1 つだけを返すものから取り、整数でなければ拒否
#       (2) 判定は `A && B && C || return` の形で、評価エラーも「不合格」に倒す（fail-closed）。
# 使い方: sp_arm_ok <PY> <csv> <期待行数> <p1_s4_sp.py の rc>   → rc 0=合格 / 1=不完全（rc≠0・行数違い・ERR あり） / 3=件数を整数で取得できない
#         実行後に SP_ROWS・SP_NERR が設定される。理由は stderr、集計行は stdout。
SP_CHECK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

sp_int() {   # sp_int <PY> <csv> rows|nerr : 整数 1 つだけを stdout へ。それ以外は何も出さず rc 1
  local v
  v=$("$1" "$SP_CHECK_DIR/sp_count.py" "$2" "$3" 2>/dev/null) || return 1
  case "$v" in ''|*[!0-9]*) return 1 ;; esac
  printf '%s' "$v"
}

sp_arm_ok() {
  local py="$1" csv="$2" exp="$3" rc="$4"
  SP_ROWS=$(sp_int "$py" "$csv" rows) || { echo "SP_CHECK_FAIL: rows を整数で取得できない: $csv" >&2; return 3; }
  SP_NERR=$(sp_int "$py" "$csv" nerr) || { echo "SP_CHECK_FAIL: nerr を整数で取得できない: $csv" >&2; return 3; }
  echo "sp_check: rc=$rc rows=$SP_ROWS (期待 $exp) ERR=$SP_NERR csv=$csv"
  [ "$rc" -eq 0 ] && [ "$SP_ROWS" -eq "$exp" ] && [ "$SP_NERR" -eq 0 ] || { echo "SP_CHECK_FAIL: rc=$rc rows=$SP_ROWS(期待 $exp) ERR=$SP_NERR" >&2; return 1; }
  return 0
}
