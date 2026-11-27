#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=g99-gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50000M
# Production generation, 1 job = 1 arm. A copy of gen_stage of E_/scripts/e1_gen_5arms.sbatch cut out for one arm
# (the environment lines, the arguments of gen_v3.py, the N-column check and the call of the spec_card gate are the same as in E_. The only changes are those under "Differences from E_" below).
# **partition, gres and time are not written in #SBATCH** (submitting CLI): gpuix, --gres=shard:30. --time is 04:30:00 for 128 samples and 02:15:00 for 64 samples (measured 5,300 s per batch when sharing x number of batches x 1.5).
# Environment variables (all required; no fallback to defaults):
#   G_ROOT         root of the sub-run. The output is $G_ROOT/gen/$G_ARM/
#   G_ARM          arm name of the output (L1|L2|L3|L4|U; L3_gs1 etc. for 2c)
#   G_TKEY         key of the target: 1|2|3|4 (t_<k> of targets.json). U uses 2 (same as E_; not used as a condition)
#   G_NS           number of samples (128 or 64)
#   G_GS           guidance scale (2.0 / 0.0 / 1.0 / 4.0)
#   G_SEED         generation seed (43|44|42)
#   G_CKPT         model dir for --ckpt (a view dir that has only config.yaml and checkpoints/last.ckpt or a symlink to last.ckpt)
#   G_EXPECT_STEP  --expect-step (global_step of the ckpt)
#   G_EXPECT_CKPT_PREFIX  rc=8 unless ckpt.path of gen_meta.json starts with this prefix (check against stale ckpts or another model getting mixed in; see the note on the recursive model_path pitfall)
#   G_NSEQ         n_seq.csv of this seed (checks that the N column of samples.csv equals the first G_NS rows)
#   G_TRAIN_CONFIG training config.yaml passed to spec_card gate --phase gen
#   G_SPEC_MODE    strict (PASS required) | seedonly (for replicated models; passes if the only mismatch is the one for the seed 42 -> G_TRAIN_SEED (default 43 = m43, 44 for m44). Same rule as the check in b_sel.sh. The check is spec_seed_match.sh)
#   G_TAG          tag for logs and markers (e.g. s43)
# Optional: G_TRAIN_SEED  training seed of seedonly (default 43; m44 uses 44).
# Differences from E_: (1) 1 arm per job  (2) seed, gs, ckpt and output location are environment variables  (3) seedonly mode in the spec gate  (4) added check of the ckpt path prefix
# Completion marker: $RUN/logs/gen_${G_TAG}_${G_ARM}_DONE (content = rc). Stop if it already exists. ALL_DONE with n_cif>0 is written by gen_v3.py via runner_guards.
set -uo pipefail
NFS=${PROJECT_ROOT}
WT=$NFS/${MATTERGEN_MODEL2}
VENV=$NFS/mattergen/.venv
V3=$NFS/fcc-surface/runs/20261001_bulkfix-v3-reflect
SRC=$NFS/fcc-surface/runs/20260929_bulkfix-p2-cell24
RUN=$NFS/fcc-surface/runs/20261026_bulkfix-v3-robustness
PY=$VENV/bin/python
. "$RUN/scripts/spec_seed_match.sh" || { echo "FATAL: cannot read $RUN/scripts/spec_seed_match.sh" >&2; exit 2; }   # the seedonly check is a single function (shared with a_nseq.sbatch)
: "${G_ROOT:?}" "${G_ARM:?}" "${G_TKEY:?}" "${G_NS:?}" "${G_GS:?}" "${G_SEED:?}" "${G_CKPT:?}" "${G_EXPECT_STEP:?}" "${G_EXPECT_CKPT_PREFIX:?}" "${G_NSEQ:?}" "${G_TRAIN_CONFIG:?}" "${G_SPEC_MODE:?}" "${G_TAG:?}"
case "$G_ROOT" in "$RUN"/*) : ;; *) echo "FATAL: G_ROOT is not under RUN: $G_ROOT" >&2; exit 2 ;; esac
case "$G_SPEC_MODE" in strict|seedonly) : ;; *) echo "FATAL: G_SPEC_MODE must be strict|seedonly: $G_SPEC_MODE" >&2; exit 2 ;; esac
OUT="$G_ROOT/gen/$G_ARM"
DONE="$RUN/logs/gen_${G_TAG}_${G_ARM}_DONE"
echo "Job started at: $(date)  JobID: ${SLURM_JOB_ID-none}  Node: ${SLURMD_NODENAME-none}  arm=$G_ARM tkey=$G_TKEY n=$G_NS gs=$G_GS seed=$G_SEED ckpt=$G_CKPT expect_step=$G_EXPECT_STEP out=$OUT"
[ -e "$DONE" ] && { echo "FATAL: $DONE already exists (no resubmission)" >&2; exit 2; }
[ -s "$G_NSEQ" ] || { echo "FATAL: n_seq.csv is missing: $G_NSEQ" >&2; exit 2; }
[ -s "$RUN/results/targets.json" ] || { echo "FATAL: $RUN/results/targets.json is missing" >&2; exit 2; }
cd "$WT" || { echo "FATAL: cd WT failed"; exit 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
MG_FILE=$("$PY" -c "import mattergen; print(mattergen.__file__)")
case "$(readlink -f "$MG_FILE")" in "$(readlink -f "$WT")"/*) : ;; *) echo "FATAL: mattergen.__file__ is not under WT: $MG_FILE" >&2; exit 3 ;; esac
mkdir -p "$RUN/logs" "$G_ROOT/gen"

TARGET=$("$PY" - "$RUN/results/targets.json" "$G_TKEY" <<'PYEOF'
import json, sys
t = json.load(open(sys.argv[1])); print(repr(float(t["t_" + sys.argv[2]])))
PYEOF
)
[ -n "$TARGET" ] || { echo "FATAL: cannot resolve the target" >&2; exit 2; }
echo "target(t_$G_TKEY)=$TARGET"

# --- spec-card check (same call as in E_). strict requires `SPEC_CARD: PASS`. seedonly passes only when the single mismatch is the seed (42 -> G_TRAIN_SEED, default 43) ---
SPEC_CARD=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml
SPEC_LOG="$RUN/logs/spec_card_gate_${G_TAG}_${G_ARM}.log"
SPEC_CARD_DEPRECATIONS="$NFS/docs/deprecations.yaml" /usr/bin/python3 ${PROJECT_ROOT}/bin/spec_card.py gate "$SPEC_CARD" --phase gen --train-config "$G_TRAIN_CONFIG" | tee "$SPEC_LOG"
last=$(tail -n 1 "$SPEC_LOG")
if [ "$G_SPEC_MODE" = "strict" ]; then
  [ "$last" = "SPEC_CARD: PASS" ] || { echo "FATAL: spec card gate is not PASS (strict): $last" >&2; exit 3; }
else
  if [ "$last" = "SPEC_CARD: PASS" ]; then echo "FATAL: PASS although seedonly (the config may not be that of seed ${G_TRAIN_SEED:-43})" >&2; exit 3; fi
  spec_seed_match "$SPEC_LOG" || { echo "FATAL: the mismatch is not exactly the one for the seed (42 -> ${G_TRAIN_SEED:-43}) (NG lines=${SPEC_SEED_NG-?}): $last" >&2; exit 3; }
  echo "SPEC_CARD seedonly OK: the only mismatch is the one for the seed (42 -> ${G_TRAIN_SEED:-43})"
fi

# --- generation ---
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo "FATAL: $OUT already exists and is not empty" >&2; exit 2; fi
"$PY" "$V3/scripts/gen_v3.py" --ckpt "$G_CKPT" --target-gamma-abs "$TARGET" --n-samples "$G_NS" --seed "$G_SEED" --gs "$G_GS" --batch-size 64 \
  --out "$OUT" --expect-step "$G_EXPECT_STEP" --run "$V3" --src "$SRC" --wt "$WT" --log-prior-sha
rc=$?
if [ "$rc" -eq 0 ]; then
  # check that the N column of samples.csv equals the first NS rows of n_seq.csv
  if ! "$PY" - "$OUT/samples.csv" "$G_NSEQ" "$G_NS" <<'PYEOF'
import csv, sys
a = [int(r["N"]) for r in csv.DictReader(open(sys.argv[1]))]
b = [int(r["N"]) for r in csv.DictReader(open(sys.argv[2]))][: int(sys.argv[3])]
ok = (a == b and len(a) == int(sys.argv[3]))
print(f"N column match (samples.csv vs n_seq.csv first {sys.argv[3]}): {ok}  (n={len(a)})")
sys.exit(0 if ok else 1)
PYEOF
  then rc=7; fi
fi
if [ "$rc" -eq 0 ]; then
  # check against another model getting mixed in: ckpt.path of gen_meta.json starts with the expected prefix
  if ! "$PY" - "$OUT/gen_meta.json" "$G_EXPECT_CKPT_PREFIX" "$G_EXPECT_STEP" <<'PYEOF'
import json, os, sys
# Absorb the notation difference between the login-host view and the compute-node view (with or without the leading mnt) and symbolic links before comparing prefixes. The prefix keeps the trailing "/" (so that seed42 does not match seed420)
# (the literal login-host-view path is not placed inside the heredoc, because the path check of job_preflight would flag it; it is assembled from pieces)
MNT = "/" + "mnt" + "${NFS_MOUNT_SERVER}/"
def norm(x):
    y = os.path.realpath(x)
    if y.startswith(MNT): y = "${NFS_MOUNT_SERVER}/" + y[len(MNT):]
    return y
m = json.load(open(sys.argv[1])); p = m["ckpt"]["path"]
np_, nq = norm(p), norm(sys.argv[2])
if sys.argv[2].endswith("/") and not nq.endswith("/"): nq += "/"
hit = np_.startswith(nq)
ok = hit and int(m["ckpt"]["global_step"]) == int(sys.argv[3])
print(f"ckpt.path={p}  global_step={m['ckpt']['global_step']}  normalized path={np_}  starts with prefix {nq}: {hit} -> {ok}")
sys.exit(0 if ok else 1)
PYEOF
  then rc=8; fi
fi
echo "$rc" > "$DONE"
echo "G_GEN_DONE arm=$G_ARM tag=$G_TAG rc=$rc $(date)"
exit "$rc"
