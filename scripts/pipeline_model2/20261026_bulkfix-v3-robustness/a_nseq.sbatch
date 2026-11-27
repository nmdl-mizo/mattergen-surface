#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=g99-nseq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20000M
# Dry run that produces only the N sequence of a seed (gen_v3.py --dry-run --n-seq-out), for the A and B stages.
# No generation and no model loading. However, gen_v3.py imports mattergen, so it does not run on CPU nodes (torch_scatter needs GLIBC_2.32)
#   (measured earlier in the main evaluation logs). So it is submitted to a GPU node of gpuix with the smallest shard (submitting CLI: --partition=gpuix --gres=shard:1 --time=00:20:00).
# Environment variables (all required; no fallback to defaults):
#   G_ROOT        root of the sub-run (e.g. gen_s43). Output: $G_ROOT/n_seq.csv (128 rows), $G_ROOT/n_seq_64.csv (dry run of the 64 rows of U)
#   G_SEED        43|44|42
#   G_CKPT        model dir passed to --ckpt (not resolved in a dry run; passed because the argument is required)
#   G_EXPECT_STEP --expect-step (not used in a dry run)
#   G_TAG         tag for log names
#   G_TRAIN_CONFIG, G_SPEC_MODE  model-spec card check (same call and rules as g_gen.sbatch; included even for a dry run to match the spec-card check of job_preflight (MISSING_GATE))
# Optional: G_TRAIN_SEED  training seed of seedonly (default 43; m44 uses 44).
# Optional: G_REF_NSEQ  reference n_seq.csv to compare with (the n_seq.csv of the main evaluation for seed 42). If given, rc=7 when cmp does not match.
# Checks: n_seq.csv has 128 rows (excluding the header), and n_seq_64.csv equals the first 64 rows of n_seq.csv (the N of U equals the first 64 of L; same check as in the main evaluation).
# Completion marker: $RUN/logs/nseq_${G_TAG}_DONE (content = rc). Stop if it already exists (no resubmission).
set -uo pipefail
NFS=${PROJECT_ROOT}
WT=$NFS/${MATTERGEN_MODEL2}
VENV=$NFS/mattergen/.venv
V3=$NFS/fcc-surface/runs/20261001_bulkfix-v3-reflect
SRC=$NFS/fcc-surface/runs/20260929_bulkfix-p2-cell24
RUN=$NFS/fcc-surface/runs/20261026_bulkfix-v3-robustness
. "$RUN/scripts/spec_seed_match.sh" || { echo "FATAL: cannot read $RUN/scripts/spec_seed_match.sh" >&2; exit 2; }   # the seedonly check is a single function (shared with g_gen.sbatch)
: "${G_ROOT:?G_ROOT is not set}" "${G_SEED:?G_SEED is not set}" "${G_CKPT:?G_CKPT is not set}" "${G_EXPECT_STEP:?G_EXPECT_STEP is not set}" "${G_TAG:?G_TAG is not set}" "${G_TRAIN_CONFIG:?}" "${G_SPEC_MODE:?}"
case "$G_SPEC_MODE" in strict|seedonly) : ;; *) echo "FATAL: G_SPEC_MODE must be strict|seedonly: $G_SPEC_MODE" >&2; exit 2 ;; esac
case "$G_ROOT" in "$RUN"/*) : ;; *) echo "FATAL: G_ROOT is not under RUN: $G_ROOT" >&2; exit 2 ;; esac
DONE="$RUN/logs/nseq_${G_TAG}_DONE"
echo "Job started at: $(date)  JobID: ${SLURM_JOB_ID-none}  Node: ${SLURMD_NODENAME-none}  root=$G_ROOT seed=$G_SEED"
[ -e "$DONE" ] && { echo "FATAL: $DONE already exists (no resubmission)" >&2; exit 2; }
[ -e "$G_ROOT/n_seq.csv" ] && { echo "FATAL: $G_ROOT/n_seq.csv already exists (overwriting is forbidden)" >&2; exit 2; }
cd "$WT" || { echo "FATAL: cd WT failed"; exit 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
PY=$VENV/bin/python
MG_FILE=$("$PY" -c "import mattergen; print(mattergen.__file__)")
case "$(readlink -f "$MG_FILE")" in "$(readlink -f "$WT")"/*) : ;; *) echo "FATAL: mattergen.__file__ is not under WT: $MG_FILE" >&2; exit 3 ;; esac
mkdir -p "$G_ROOT" "$RUN/logs"
# --- model-spec card check (same as g_gen.sbatch. strict requires PASS; seedonly passes only when the single mismatch is the seed (42 -> G_TRAIN_SEED, default 43). The check is spec_seed_match.sh) ---
SPEC_CARD=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml
SPEC_LOG="$RUN/logs/spec_card_gate_nseq_${G_TAG}.log"
SPEC_CARD_DEPRECATIONS="$NFS/docs/deprecations.yaml" /usr/bin/python3 ${PROJECT_ROOT}/bin/spec_card.py gate "$SPEC_CARD" --phase gen --train-config "$G_TRAIN_CONFIG" | tee "$SPEC_LOG"
last=$(tail -n 1 "$SPEC_LOG")
if [ "$G_SPEC_MODE" = "strict" ]; then
  [ "$last" = "SPEC_CARD: PASS" ] || { echo "FATAL: spec card gate is not PASS (strict): $last" >&2; echo 3 > "$DONE"; exit 3; }
else
  spec_seed_match "$SPEC_LOG" || { echo "FATAL: seedonly: the mismatch is not exactly the one for the seed (42 -> ${G_TRAIN_SEED:-43}) (NG lines=${SPEC_SEED_NG-?}): $last" >&2; echo 3 > "$DONE"; exit 3; }
  echo "SPEC_CARD seedonly OK"
fi
rc_all=0
for spec in "128 $G_ROOT/n_seq.csv" "64 $G_ROOT/n_seq_64.csv"; do
  set -- $spec
  "$PY" "$V3/scripts/gen_v3.py" --ckpt "$G_CKPT" --target-gamma-abs 2.0 --n-samples "$1" --seed "$G_SEED" --gs 2.0 --batch-size 64 \
    --out "$G_ROOT/.nseq_dryrun_out_$1" --expect-step "$G_EXPECT_STEP" --run "$V3" --src "$SRC" --wt "$WT" --dry-run --n-seq-out "$2" 2>&1 \
    | grep -v "Warning\|warn\|import torch_geometric"
  r=${PIPESTATUS[0]}; echo "rc=$r (n=$1 seed=$G_SEED -> $2)"; [ "$r" -eq 0 ] || rc_all=1
done
if [ "$rc_all" -eq 0 ]; then
  n128=$(( $(grep -c . "$G_ROOT/n_seq.csv") - 1 )); n64=$(( $(grep -c . "$G_ROOT/n_seq_64.csv") - 1 ))
  echo "n_seq.csv rows (excluding header)=$n128  n_seq_64.csv rows=$n64"
  [ "$n128" -eq 128 ] && [ "$n64" -eq 64 ] || { echo "FATAL: row counts are not 128/64" >&2; rc_all=1; }
  if head -n 65 "$G_ROOT/n_seq.csv" | cmp -s - "$G_ROOT/n_seq_64.csv"; then echo "U64==first 64 of L: MATCH"; else echo "U64==first 64 of L: MISMATCH" >&2; rc_all=1; fi
  if [ -n "${G_REF_NSEQ-}" ]; then
    if cmp -s "$G_ROOT/n_seq.csv" "$G_REF_NSEQ"; then echo "REF match: n_seq.csv is identical to $G_REF_NSEQ (128/128)"; else echo "FATAL: does not match REF: $G_REF_NSEQ" >&2; rc_all=7; fi
  fi
fi
echo "$rc_all" > "$DONE"
echo "A_NSEQ_DONE rc=$rc_all $(date)"
exit "$rc_all"
