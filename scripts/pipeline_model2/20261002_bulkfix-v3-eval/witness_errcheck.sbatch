#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3ev-errwit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2000M
# Witness for the error check (tee to EV/logs/witness_errcheck.txt). The decision logic calls sp_arm_ok of scripts/sp_check.sh, which the production sbatch scripts source, as it is (the check is not implemented separately).
# The synthetic CSVs go to EV/tmp/errcheck/. Input in the real-data format is made from tmp/synth_e2sp/sp/U.csv (real output of the single-point script; read only).
set -uo pipefail
NFS=${PROJECT_ROOT}
EV=$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval
T=$EV/tmp/errcheck
PY=$NFS/miniconda3/envs/mace-mh/bin/python
LOG=$EV/logs/witness_errcheck.txt
[ -e "$LOG" ] && { echo "FATAL: $LOG already exists (overwriting is forbidden)" >&2; exit 2; }
exec > >(tee "$LOG") 2>&1
echo "# witness  $(date)  node=$(hostname) job=${SLURM_JOB_ID-none}  bash=$BASH_VERSION"
. "$EV/scripts/sp_check.sh" || { echo "FATAL: cannot read sp_check.sh"; exit 2; }
REAL=$EV/tmp/synth_e2sp/sp/U.csv   # real output of the single-point script (64 rows, CRLF)
mkdir -p "$T"
# --- synthetic CSVs (same columns as the single-point script, CRLF)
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
echo "synthetic CSVs: $(ls "$T"/w_*.csv | wc -l) files ($T/w_*.csv)"

NG=0
# case_run <name> <expected: PASS|FAIL> <csv> <expected rows> <rc>
case_run() {
  local name="$1" want="$2" csv="$3" exp="$4" rc="$5" got st
  echo "--- [$name] csv=$(basename "$csv") expected rows=$exp rc passed=$rc  expected=$want"
  sp_arm_ok "$PY" "$csv" "$exp" "$rc"; st=$?
  if [ "$st" -eq 0 ]; then got=PASS; else got=FAIL; fi
  if [ "$got" = "$want" ]; then echo "    => exit code of sp_arm_ok=$st -> $got  [OK]"; else echo "    => exit code of sp_arm_ok=$st -> $got  [NG: differs from the expectation]"; NG=$((NG+1)); fi
}
echo
echo "=== (i) input containing ERR or non-finite values fails with rc!=0 (rc of the single-point script is passed as 0, to see that the ERR-count check alone fails)"
case_run "i-1 1 ERR (of 5 rows)" FAIL "$T/w_err1_of5.csv" 5 0
case_run "i-2 2 ERR" FAIL "$T/w_err2_of5.csv" 5 0
case_run "i-3 1 ERR with comma/newline/quote in the message (csv quoting)" FAIL "$T/w_err1_multiline.csv" 5 0
case_run "i-4 energy nan" FAIL "$T/w_nan1.csv" 5 0
case_run "i-5 1 ERR in the real-output format (64 rows, CRLF)" FAIL "$T/w_real64_err1.csv" 64 0
echo
echo "=== (ii) input without ERR passes"
case_run "ii-1 synthetic 5 rows, 0 ERR" PASS "$T/w_clean5.csv" 5 0
case_run "ii-2 real output (output of the single-point script, 64 rows, CRLF)" PASS "$T/w_real64_clean.csv" 64 0
echo
echo "=== (iii) other failing paths also fail (check that the check does not break the others)"
case_run "iii-1 too few rows (4 rows, expected 5)" FAIL "$T/w_short4.csv" 5 0
case_run "iii-2 rc=1 of the single-point script (CSV is clean)" FAIL "$T/w_clean5.csv" 5 1
case_run "iii-3 no CSV (the count cannot be obtained as an integer)" FAIL "$T/w_not_exist.csv" 5 0
sp_arm_ok "$PY" "$T/w_not_exist.csv" 5 0 2>/dev/null; echo "    (exit code of iii-3 = $?; 3 = the count could not be obtained as an integer)"

echo
echo "=== (iv) reproduction of the old decision formula (a control; not production code. The old form is a fail-open shape in which an evaluation error makes the if false)"
oldpred() {  # the same predicate as the old :42 of e2_sp.sbatch (pass rc, n, EXP, nerr as arguments). Returns 0 if it falls on the FATAL side
  if [ "$1" -ne 0 ] || [ "$2" -ne "$3" ] || [ "$4" -ne 0 ]; then return 0; fi; return 1
}
nerr=$'0\n0'
oldpred 0 128 128 "$nerr" 2>/dev/null; r=$?
echo "old form: rc=0 n=128 (expected 128) nerr=\$'0\\n0' (measured 2-line value) -> reached the FATAL side: $([ $r -eq 0 ] && echo yes || echo no)"
nerr=$'1\n0'
oldpred 0 128 128 "$nerr" 2>/dev/null; r=$?
echo "old form: rc=0 n=128 nerr=\$'1\\n0' (when there is 1 ERR and the count became 2 lines) -> reached the FATAL side: $([ $r -eq 0 ] && echo yes || echo no=passed through ERR)"
echo "new form: give the production sp_int (sp_check.sh) a fake python (printing STUB_OUT as it is) that returns the count as 2 lines or empty. It should accept exactly one integer and reject everything else with rc!=0"
printf '#!/bin/bash\nprintf "%%s\\n" "$STUB_OUT"\n' > "$T/stub_py.sh"; chmod +x "$T/stub_py.sh"
for v in $'0\n0' $'1\n0' '' ' 1' 'ERR' '0' '3'; do
  out=$(STUB_OUT="$v" sp_int "$T/stub_py.sh" /dev/null nerr); st=$?
  echo "   stub returns $(printf '%q' "$v") -> exit code of sp_int=$st output=$(printf '%q' "$out")  $([ $st -eq 0 ] && echo accepted || echo rejected)"
done
echo
echo "WITNESS_ERRCHECK_DONE NG=$NG $(date)"
[ "$NG" -eq 0 ]
