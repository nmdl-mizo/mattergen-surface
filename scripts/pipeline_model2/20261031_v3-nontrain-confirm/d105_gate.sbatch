#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=d105-gate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000M
# Stage after all the 10 per-seed aggregations (the array of d105_aggregate.sbatch) have succeeded: merge (d105_merge.py) -> mechanical checks (d105_accept.py) -> v105_gate.py (verdict).
# CPU (nodes of the gpuix cluster). The partition is given on the submitting CLI (-p ix14-23); --time is not given. Runs with the standard library only (uses the python of mace-mh with -I).
# Completion marker: $RUN/logs/gate_DONE (content = rc). Stop if it already exists (no overwriting). v105_gate.py is FATAL unless there are 3,840 rows.
set -uo pipefail
NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261031_v3-nontrain-confirm
PY=$NFS/miniconda3/envs/mace-mh/bin/python
DONE="$RUN/logs/gate_DONE"
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
[ -e "$DONE" ] && { echo "FATAL: $DONE already exists (no resubmission)" >&2; exit 2; }
[ -s "$RUN/logs/d105_freeze.txt" ] || { echo "FATAL: the freeze record $RUN/logs/d105_freeze.txt is missing" >&2; echo 2 > "$DONE"; exit 2; }
rc=0
for s in 45 46 47 48 49 50 51 52 53 54; do
  [ "$(cat "$RUN/logs/agg_s${s}_DONE" 2>/dev/null)" = "0" ] || { echo "FATAL: the aggregation of seed $s has not finished with rc=0" >&2; rc=2; }
done
[ "$rc" -eq 0 ] && { "$PY" -I "$RUN/scripts/d105_merge.py" || rc=$?; }
[ "$rc" -eq 0 ] && { "$PY" -I "$RUN/scripts/d105_accept.py" ac3 > "$RUN/logs/d105_ac3.txt" 2>&1; r3=$?; tail -n 1 "$RUN/logs/d105_ac3.txt"; "$PY" -I "$RUN/scripts/d105_accept.py" ac4 > "$RUN/logs/d105_ac4.txt" 2>&1; r4=$?; cat "$RUN/logs/d105_ac4.txt"; [ "$r3" -eq 0 ] && [ "$r4" -eq 0 ] || rc=3; }
[ "$rc" -eq 0 ] && { "$PY" -I "$RUN/scripts/v105_gate.py" || rc=$?; }
if [ "$rc" -eq 0 ]; then ( cd "$RUN/results" && sha256sum eval_samples.csv v105_gate.json v105_gate.md > sha256_gate.txt ); fi
echo "$rc" > "$DONE"
echo "D105_GATE_DONE rc=$rc $(date)"
exit "$rc"
