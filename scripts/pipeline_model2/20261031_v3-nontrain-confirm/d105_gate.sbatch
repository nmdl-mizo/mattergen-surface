#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=d105-gate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000M
# 設計図105 §4 工程: 10 seed の集計（d105_aggregate.sbatch の array）が全部成功した後に、束ね（d105_merge.py）→ AC-3・AC-4 の機械検査 → v105_gate.py（判定）。
# CPU（nfsix0-in の ix14-23）。partition は投入側 CLI（-p ix14-23）、--time は付けない。標準ライブラリだけで動く（mace-mh の python を使うが -I）。
# 完了マーカ: $RUN/logs/gate_DONE（中身 rc）。既にあれば停止（上書き禁止）。v105_gate.py は 3,840 行でなければ FATAL。
set -uo pipefail
NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261031_v3-nontrain-confirm
PY=$NFS/miniconda3/envs/mace-mh/bin/python
DONE="$RUN/logs/gate_DONE"
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
[ -e "$DONE" ] && { echo "FATAL: $DONE が既にある（再投入禁止）" >&2; exit 2; }
[ -s "$RUN/logs/d105_freeze.txt" ] || { echo "FATAL: freeze 記録 $RUN/logs/d105_freeze.txt が無い（AC-8）" >&2; echo 2 > "$DONE"; exit 2; }
rc=0
for s in 45 46 47 48 49 50 51 52 53 54; do
  [ "$(cat "$RUN/logs/agg_s${s}_DONE" 2>/dev/null)" = "0" ] || { echo "FATAL: seed $s の集計が rc=0 で完了していない" >&2; rc=2; }
done
[ "$rc" -eq 0 ] && { "$PY" -I "$RUN/scripts/d105_merge.py" || rc=$?; }
[ "$rc" -eq 0 ] && { "$PY" -I "$RUN/scripts/d105_accept.py" ac3 > "$RUN/logs/d105_ac3.txt" 2>&1; r3=$?; tail -n 1 "$RUN/logs/d105_ac3.txt"; "$PY" -I "$RUN/scripts/d105_accept.py" ac4 > "$RUN/logs/d105_ac4.txt" 2>&1; r4=$?; cat "$RUN/logs/d105_ac4.txt"; [ "$r3" -eq 0 ] && [ "$r4" -eq 0 ] || rc=3; }
[ "$rc" -eq 0 ] && { "$PY" -I "$RUN/scripts/v105_gate.py" || rc=$?; }
if [ "$rc" -eq 0 ]; then ( cd "$RUN/results" && sha256sum eval_samples.csv v105_gate.json v105_gate.md > sha256_gate.txt ); fi
echo "$rc" > "$DONE"
echo "D105_GATE_DONE rc=$rc $(date)"
exit "$rc"
