#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3ev-errwit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2000M
# 作業2 の witness（EV/logs/witness_errcheck.txt に tee）。判定ロジックは本番 sbatch が source する scripts/sp_check.sh の sp_arm_ok をそのまま呼ぶ（別実装で検査しない）。
# 合成 CSV は EV/tmp/errcheck/。実データ形式の入力は tmp/synth_e2sp/sp/U.csv（p1_s4_sp.py の実出力・読み取りのみ）から作る。
set -uo pipefail
NFS=${PROJECT_ROOT}
EV=$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval
T=$EV/tmp/errcheck
PY=$NFS/miniconda3/envs/mace-mh/bin/python
LOG=$EV/logs/witness_errcheck.txt
[ -e "$LOG" ] && { echo "FATAL: $LOG が既に存在（上書き禁止）" >&2; exit 2; }
exec > >(tee "$LOG") 2>&1
echo "# 作業2 witness  $(date)  node=$(hostname) job=${SLURM_JOB_ID-none}  bash=$BASH_VERSION"
. "$EV/scripts/sp_check.sh" || { echo "FATAL: sp_check.sh を読めない"; exit 2; }
REAL=$EV/tmp/synth_e2sp/sp/U.csv   # p1_s4_sp.py の実出力（64 行・CRLF）
mkdir -p "$T"
# --- 合成 CSV（p1_s4_sp.py と同じ列・CRLF）
printf 'file,energy_eV,n_atoms\r\na.cif,-1.000000,3\r\nb.cif,-2.000000,3\r\nc.cif,-3.000000,3\r\nd.cif,-4.000000,3\r\ne.cif,-5.000000,3\r\n' > "$T/w_clean5.csv"
printf 'file,energy_eV,n_atoms\r\na.cif,-1.000000,3\r\nb.cif,ERR:boom,\r\nc.cif,-3.000000,3\r\nd.cif,-4.000000,3\r\ne.cif,-5.000000,3\r\n' > "$T/w_err1_of5.csv"
printf 'file,energy_eV,n_atoms\r\na.cif,-1.000000,3\r\nb.cif,"ERR:bad, with comma\nand newline ""quoted""",\r\nc.cif,-3.000000,3\r\nd.cif,-4.000000,3\r\ne.cif,-5.000000,3\r\n' > "$T/w_err1_multiline.csv"
printf 'file,energy_eV,n_atoms\r\na.cif,-1.000000,3\r\nb.cif,nan,3\r\nc.cif,-3.000000,3\r\nd.cif,-4.000000,3\r\ne.cif,-5.000000,3\r\n' > "$T/w_nan1.csv"
printf 'file,energy_eV,n_atoms\r\na.cif,-1.000000,3\r\nb.cif,-2.000000,3\r\nc.cif,-3.000000,3\r\nd.cif,-4.000000,3\r\n' > "$T/w_short4.csv"
printf 'file,energy_eV,n_atoms\r\na.cif,-1.000000,3\r\nb.cif,ERR:x,\r\nc.cif,ERR:y,\r\nd.cif,-4.000000,3\r\ne.cif,-5.000000,3\r\n' > "$T/w_err2_of5.csv"
cp "$REAL" "$T/w_real64_clean.csv"
"$PY" - <<PYEOF
import csv
rows = list(csv.reader(open("$REAL", newline="")))
rows[7][1] = "ERR:CUDA error: synthetic"; rows[7][2] = ""
csv.writer(open("$T/w_real64_err1.csv", "w", newline="")).writerows(rows)
PYEOF
echo "合成 CSV: $(ls "$T"/w_*.csv | wc -l) 本（$T/w_*.csv）"

NG=0
# case_run <名前> <期待: PASS|FAIL> <csv> <期待行数> <rc>
case_run() {
  local name="$1" want="$2" csv="$3" exp="$4" rc="$5" got st
  echo "--- [$name] csv=$(basename "$csv") 期待行数=$exp 渡す rc=$rc  期待=$want"
  sp_arm_ok "$PY" "$csv" "$exp" "$rc"; st=$?
  if [ "$st" -eq 0 ]; then got=PASS; else got=FAIL; fi
  if [ "$got" = "$want" ]; then echo "    => sp_arm_ok の終了コード=$st → $got  [OK]"; else echo "    => sp_arm_ok の終了コード=$st → $got  [NG: 期待と違う]"; NG=$((NG+1)); fi
}
echo
echo "=== (i) ERR・非有限を含む入力は rc≠0 で落ちる（p1_s4_sp.py の rc は 0 を渡して、ERR 件数の検査単独で落ちることを見る）"
case_run "i-1 ERR 1 件（5 行中）" FAIL "$T/w_err1_of5.csv" 5 0
case_run "i-2 ERR 2 件" FAIL "$T/w_err2_of5.csv" 5 0
case_run "i-3 ERR 1 件・メッセージにカンマ/改行/引用符（csv 引用）" FAIL "$T/w_err1_multiline.csv" 5 0
case_run "i-4 エネルギー nan" FAIL "$T/w_nan1.csv" 5 0
case_run "i-5 実出力形式（64 行・CRLF）に ERR 1 件" FAIL "$T/w_real64_err1.csv" 64 0
echo
echo "=== (ii) ERR を含まない入力は通る"
case_run "ii-1 合成 5 行・ERR 0" PASS "$T/w_clean5.csv" 5 0
case_run "ii-2 実出力（p1_s4_sp.py の出力・64 行・CRLF）" PASS "$T/w_real64_clean.csv" 64 0
echo
echo "=== (iii) 他の不合格経路も落ちる（検査が他を壊していない確認）"
case_run "iii-1 行数不足（4 行・期待 5）" FAIL "$T/w_short4.csv" 5 0
case_run "iii-2 p1_s4_sp.py の rc=1（CSV は clean）" FAIL "$T/w_clean5.csv" 5 1
case_run "iii-3 CSV が無い（件数を整数で取得できない）" FAIL "$T/w_not_exist.csv" 5 0
sp_arm_ok "$PY" "$T/w_not_exist.csv" 5 0 2>/dev/null; echo "    （iii-3 の終了コード=$?。3=件数を整数で取得できない）"

echo
echo "=== (iv) 旧判定式の再現（対照。本番コードではない。旧式は評価エラーで if が偽になる fail-open の形）"
oldpred() {  # e2_sp.sbatch 旧 :42 と同じ述語（rc・n・EXP・nerr を引数で渡す）。FATAL 側に入れば 0 を返す
  if [ "$1" -ne 0 ] || [ "$2" -ne "$3" ] || [ "$4" -ne 0 ]; then return 0; fi; return 1
}
nerr=$'0\n0'
oldpred 0 128 128 "$nerr" 2>/dev/null; r=$?
echo "旧式: rc=0 n=128(期待 128) nerr=\$'0\\n0'（実測した 2 行入り） → FATAL 側に入ったか: $([ $r -eq 0 ] && echo はい || echo いいえ)"
nerr=$'1\n0'
oldpred 0 128 128 "$nerr" 2>/dev/null; r=$?
echo "旧式: rc=0 n=128 nerr=\$'1\\n0'（ERR が 1 件あり件数が 2 行になった場合） → FATAL 側に入ったか: $([ $r -eq 0 ] && echo はい || echo いいえ=ERR を素通り)"
echo "新式: 本番の sp_int（sp_check.sh）に、件数を 2 行や空で返す偽の python（STUB_OUT をそのまま印字する）を渡す。整数 1 つだけ受理し、他は rc≠0 で拒否するはず"
printf '#!/bin/bash\nprintf "%%s\\n" "$STUB_OUT"\n' > "$T/stub_py.sh"; chmod +x "$T/stub_py.sh"
for v in $'0\n0' $'1\n0' '' ' 1' 'ERR' '0' '3'; do
  out=$(STUB_OUT="$v" sp_int "$T/stub_py.sh" /dev/null nerr); st=$?
  echo "   stub が $(printf '%q' "$v") を返す → sp_int の終了コード=$st 出力=$(printf '%q' "$out")  $([ $st -eq 0 ] && echo 受理 || echo 拒否)"
done
echo
echo "WITNESS_ERRCHECK_DONE NG=$NG $(date)"
[ "$NG" -eq 0 ]
