#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3-gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50000M
#
# Wrapper that runs gen_v3.py for one arm (smoke run and auxiliary arms). Environment adapted from SRC/scripts/c1_gen.sbatch (WT venv, PYTHONPATH=WT,
# check that mattergen.__file__ is under WT). **partition, gres and time are not written in #SBATCH**; the submitting side passes them on the CLI
#   (gpuix: --gres=shard:30 and --time required / gpuxx2: --gres=gpu:1, no --time; never submit to tokyo or gpuyx). --job-name/--output/--error are also set by the submitting side.
# Argument: --arm {smoke_t1,smoke_tm,smoke_t3,aux_t1,aux_q01}
#   (r3) The target uses the new definition label_offset=gamma_top_asym. Reads targets_abs_top / aux_t1_top / aux_q01_top of constants.json.
#   smoke_*: target = t_1 / t_m / t_3 (absolute values) of constants.json targets_abs_top, 64 samples, num-atoms key SURF_PT110_CELL24_V3
#   aux_t1 : target = aux_t1_top (= t_1 + label_offset), 128 samples, key SURF_PT110_CELL24_V3_N52AUX
#   aux_q01: target = aux_q01_top (1st percentile of the csv_top train set), 128 samples, same key
#   Common: seed 42, gs 2.0, batch-size 64, checkpoint WT/outputs/Pt_110_gammatop_cell24_v3reflect_seed42 (can be replaced with the environment variable V3_CKPT),
#   --expect-step is expected_global_step of constants.json. Output: V3/gen/<arm>/.
# Markers (V3/logs/): gen_<arm>_DONE (content = rc; if it already exists, stop and do not resubmit). The completion marker V3/gen/<arm>/ALL_DONE is written by gen_v3.py via runner_guards (n_cif>0 guard).
# Env var GEN_DRYRUN=1: gen_v3.py --dry-run (prints arguments, paths, constants, scaffold, the draw of N and the seed; the model is not loaded).
set -uo pipefail

ARM=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --arm) ARM="${2:?}"; shift 2 ;;
    *) echo "ERROR: unknown argument $1" >&2; exit 2 ;;
  esac
done
case "$ARM" in smoke_t1|smoke_tm|smoke_t3|aux_t1|aux_q01) : ;; *) echo "FATAL: --arm must be smoke_t1/smoke_tm/smoke_t3/aux_t1/aux_q01: '$ARM'" >&2; exit 2 ;; esac

NFS_ROOT=${PROJECT_ROOT}
WT="$NFS_ROOT/${MATTERGEN_MODEL2}"
VENV="$NFS_ROOT/mattergen/.venv"
SRC="$NFS_ROOT/fcc-surface/runs/20260929_bulkfix-p2-cell24"
RUN="$NFS_ROOT/fcc-surface/runs/20261001_bulkfix-v3-reflect"
CKPT="${V3_CKPT:-$WT/outputs/Pt_110_gammatop_cell24_v3reflect_seed42}"   # r3
DONE="$RUN/logs/gen_${ARM}_DONE"
PY="$VENV/bin/python"

read -r TARGET NS KEY EXPECT < <("$PY" - "$RUN/results/constants.json" "$ARM" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1])); arm = sys.argv[2]
tg = c["targets_abs_top"]; k = c["num_atoms_keys"]  # new definition label_offset=gamma_top_asym (a missing key raises KeyError)
m = {"smoke_t1": (tg["t_1"], 64, k["V3"]), "smoke_tm": (tg["t_m"], 64, k["V3"]), "smoke_t3": (tg["t_3"], 64, k["V3"]),
     "aux_t1": (c["aux_t1_top"], 128, k["V3_N52AUX"]), "aux_q01": (c["aux_q01_top"], 128, k["V3_N52AUX"])}
t, n, key = m[arm]
print(repr(float(t)), n, key, int(c["expected_global_step"]))
PYEOF
)
echo "Job started at: $(date)  JobID: ${SLURM_JOB_ID-none}  Node: ${SLURMD_NODENAME-none}  arm=$ARM target=$TARGET n=$NS key=$KEY expect_step=$EXPECT ckpt=$CKPT"
[ -n "$TARGET" ] && [ -n "$NS" ] && [ -n "$KEY" ] && [ -n "$EXPECT" ] || { echo "FATAL: cannot resolve the target and counts from constants.json" >&2; exit 2; }

cd "$WT" || { echo "FATAL: cd WT failed"; exit 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT"
export PYTHONDONTWRITEBYTECODE=1
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
export SSL_CERT_FILE="$REQUESTS_CA_BUNDLE"
export WANDB_MODE=offline

MG_FILE=$("$PY" -c "import mattergen; print(mattergen.__file__)")
echo "mattergen.__file__=$MG_FILE"
case "$(readlink -f "$MG_FILE")" in
  "$(readlink -f "$WT")"/*) : ;;
  *) echo "FATAL: mattergen.__file__ is not under WT: $MG_FILE" >&2; exit 3 ;;
esac

if [ "${GEN_DRYRUN-0}" = "1" ]; then
  "$PY" "$RUN/scripts/gen_v3.py" --ckpt "$CKPT" --target-gamma-abs "$TARGET" --n-samples "$NS" --seed 42 --gs 2.0 --batch-size 64 \
    --out "$RUN/gen/$ARM" --expect-step "$EXPECT" --num-atoms-key "$KEY" --run "$RUN" --src "$SRC" --wt "$WT" --dry-run
  exit $?
fi

mkdir -p "$RUN/logs"
if [ -e "$DONE" ]; then
  echo "FATAL: $DONE already exists (resubmitting the same arm is forbidden; the existing DONE is not overwritten)" >&2
  exit 2
fi
"$PY" "$RUN/scripts/gen_v3.py" --ckpt "$CKPT" --target-gamma-abs "$TARGET" --n-samples "$NS" --seed 42 --gs 2.0 --batch-size 64 \
  --out "$RUN/gen/$ARM" --expect-step "$EXPECT" --num-atoms-key "$KEY" --run "$RUN" --src "$SRC" --wt "$WT"
rc=$?
echo "$rc" > "$DONE"
echo "Job ended at: $(date)"
echo "GEN_V3_SBATCH_DONE arm=$ARM rc=$rc"
exit $rc
