#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-e1-gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e1_gen_5arms_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e1_gen_5arms_%j.err
# Stage E1 (production generation) and stage E1b (reference):
#   E1 : generate the 5 arms L1-L4 (128 samples each) and U (64 samples) **sequentially in one job**, on the same node and the same GPU, with the production checkpoint (best validation loss, epoch=664-loss_val=1.92.ckpt).
#   E1b: then in the same job (same node, same GPU), generate L1 and L4 with 64 samples each (one batch of 64) with the reference final epoch (periodic-epoch=749-step=9750.ckpt) (EV/gen_e749/{L1,L4}/; single points in e1b_sp.sbatch).
# How the checkpoint is chosen: gen_v3.py reads last.ckpt of the model dir (load_epoch="last" is fixed; it is not touched). So **in EV/ckpt_models/e664 and e749 we create view dirs that contain only
#   "config.yaml and checkpoints/last.ckpt (= a relative symbolic link to the intended ckpt)"** and pass them to --ckpt (implementer's choice). resolve_ckpt of gen_v3.py checks
#   that there is exactly one last.ckpt and that global_step == --expect-step; ckpt.path in gen_meta.json keeps the path of the real file the link points to (epoch=664-...ckpt). CK is not rewritten.
# --expect-step is read at run time from EV/results/ckpt_meta.json (the global_step read and confirmed by ckpt_probe.py; e664=8645, e749=9750). If it differs, gen_v3.py stops.
# Right before generation, the model-spec card check (spec_card.py gate --phase gen). Generation is skipped unless the last line is `SPEC_CARD: PASS` (once before E1 and once before E1b).
# How the same node is ensured: this script runs all arms in turn within one allocation, so the node and GPU are automatically fixed (no --nodelist needed).
#   Only when a job fails midway and an arm is resubmitted, pass `--nodelist=<node of the previous arm>` on the submitting CLI so that it runs on the same node as the earlier arms (the node and GPU UUID are recorded in EV/logs/e1_node.txt).
#   **Do not use direct-SSH GPUs** (GPU12-14 are not allowed). tokyo and gpuyx are also not allowed. Submit to gpuix (--gres=shard:30 and --time required) or gpuxx2 (--gres=gpu:1, no --time).
# **partition, gres and time are not written in #SBATCH** (given on the submitting CLI). Examples:
#   gpuix : sbatch --partition=gpuix --gres=shard:30 --time=03:00:00 <this file> (--time is an unmeasured estimate: wiring 8 samples per batch about 280 s x 11 batches (L 8 + U 1 + E1b 2) = about 50 min with margin. Replace by measured time x 1.5 once available)
#   gpuxx2: sbatch --partition=gpuxx2 --gres=gpu:1 <this file>
#   Run job_preflight.sh first (-H <submit host> -p gpuix|gpuxx2 -r 30).
# Prerequisite: EV/results/{targets.json,n_seq.csv,ckpt_meta.json} exist. Targets are resolved from targets.json at run time (not baked in). The output dir is separate for each arm. gen_v3.py runs vram_precheck before each arm.
# Per-arm markers: EV/logs/e1_<arm>_DONE and EV/logs/e1b_<arm>_DONE (content = rc). If one exists, stop (no resubmission). The completion marker <out>/ALL_DONE (n_cif>0) is written by gen_v3.py via runner_guards.
# After each arm, check that the N column of samples.csv equals the first n rows of n_seq.csv. If any arm fails, do not proceed to the next ones.
# Env var E1_DRYRUN=1: gen_v3.py --dry-run (does not load the model or generate; on a GPU node; the spec-card check is still run). E1B=0: skip stage E1b.
set -uo pipefail
NFS=${PROJECT_ROOT}
WT=$NFS/${MATTERGEN_MODEL2}
VENV=$NFS/mattergen/.venv
V3=$NFS/fcc-surface/runs/20261001_bulkfix-v3-reflect
SRC=$NFS/fcc-surface/runs/20260929_bulkfix-p2-cell24
EV=$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval
CK=$WT/outputs/Pt_110_gammatop_cell24_v3reflect_seed42
CKPT_E664="${V3_CKPT:-$EV/ckpt_models/e664}"          # env var V3_CKPT: replaces it with the dir of the existing ckpt for wiring checks (not used in production)
CKPT_E749="${V3_CKPT_E749:-$EV/ckpt_models/e749}"
PY=$VENV/bin/python
echo "Job started at: $(date)  JobID: ${SLURM_JOB_ID-none}  Node: ${SLURMD_NODENAME-none}  ckpt_e664=$CKPT_E664 ckpt_e749=$CKPT_E749"
cd "$WT" || { echo "FATAL: cd WT failed"; exit 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
MG_FILE=$("$PY" -c "import mattergen; print(mattergen.__file__)")
case "$(readlink -f "$MG_FILE")" in "$(readlink -f "$WT")"/*) : ;; *) echo "FATAL: mattergen.__file__ is not under WT: $MG_FILE" >&2; exit 3 ;; esac
mkdir -p "$EV/logs" "$EV/gen" "$EV/gen_e749"
[ -s "$EV/results/targets.json" ] && [ -s "$EV/results/n_seq.csv" ] && [ -s "$EV/results/ckpt_meta.json" ] || { echo "FATAL: EV/results/{targets.json,n_seq.csv,ckpt_meta.json} are missing" >&2; exit 2; }
DRY=(); [ "${E1_DRYRUN-0}" = "1" ] && DRY=(--dry-run)

# Record the node and GPU (evidence that all arms ran on the same GPU; not written in a dry run)
if [ "${#DRY[@]}" -eq 0 ]; then
  { echo "job=${SLURM_JOB_ID-none} node=${SLURMD_NODENAME-none} date=$(date -Iseconds)"; echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}"; nvidia-smi -L 2>&1; } >> "$EV/logs/e1_node.txt"
fi

# Resolve targets and steps at run time
read -r T1 T2 T3 T4 EXP664 EXP749 < <("$PY" - "$EV/results/targets.json" "$EV/results/ckpt_meta.json" <<'PYEOF'
import json, sys
t = json.load(open(sys.argv[1])); m = json.load(open(sys.argv[2]))
print(repr(float(t["t_1"])), repr(float(t["t_2"])), repr(float(t["t_3"])), repr(float(t["t_4"])), int(m["e664"]["global_step"]), int(m["e749"]["global_step"]))
PYEOF
)
[ -n "$T1" ] && [ -n "$T4" ] && [ -n "$EXP664" ] && [ -n "$EXP749" ] || { echo "FATAL: cannot resolve targets and steps" >&2; exit 2; }
echo "targets: L1=$T1 L2=$T2 L3=$T3 L4=$T4 expect_step e664=$EXP664 e749=$EXP749"
# For a wiring check with the existing ckpt (V3_CKPT replaced), match the step to the value of the existing model
[ -n "${E1_EXPECT_STEP-}" ] && { EXP664="$E1_EXPECT_STEP"; EXP749="$E1_EXPECT_STEP"; }

spec_card_gate() {  # $1=log name
  local SPEC_CARD=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml
  # Pass the deprecation registry as a path seen from the compute node (the default of spec_card.py is a mount path seen from the login host, which does not exist on compute nodes; this caused a FileNotFoundError FAIL)
  SPEC_CARD_DEPRECATIONS="$NFS/docs/deprecations.yaml" /usr/bin/python3 ${PROJECT_ROOT}/bin/spec_card.py gate "$SPEC_CARD" --phase gen --train-config "$CK/config.yaml" | tee "$EV/logs/spec_card_gate_$1.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] && tail -n 1 "$EV/logs/spec_card_gate_$1.log" | grep -q '^SPEC_CARD: PASS$'
}

gen_stage() {  # $1=stage name (e1|e1b) $2=arm $3=target $4=count $5=gs $6=ckpt dir $7=expect step $8=output root
  local STAGE="$1" ARM="$2" TARGET="$3" NS="$4" GS="$5" CKPT="$6" EXP="$7" OUTROOT="$8"
  local DONE="$EV/logs/${STAGE}_${ARM}_DONE"
  if [ -e "$DONE" ] && [ "${#DRY[@]}" -eq 0 ]; then echo "FATAL: $DONE already exists (no resubmission)" >&2; return 2; fi
  echo "=== stage=$STAGE arm=$ARM target=$TARGET n=$NS gs=$GS ckpt=$CKPT expect_step=$EXP $(date)"
  "$PY" "$V3/scripts/gen_v3.py" --ckpt "$CKPT" --target-gamma-abs "$TARGET" --n-samples "$NS" --seed 42 --gs "$GS" --batch-size 64 \
    --out "$OUTROOT/$ARM" --expect-step "$EXP" --run "$V3" --src "$SRC" --wt "$WT" --log-prior-sha ${DRY[@]+"${DRY[@]}"}
  local rc=$?
  if [ "$rc" -eq 0 ] && [ "${#DRY[@]}" -eq 0 ]; then
    # check: the N column of this arm equals the first NS rows of n_seq.csv
    if ! "$PY" - "$OUTROOT/$ARM/samples.csv" "$EV/results/n_seq.csv" "$NS" <<'PYEOF'
import csv, sys
a = [int(r["N"]) for r in csv.DictReader(open(sys.argv[1]))]
b = [int(r["N"]) for r in csv.DictReader(open(sys.argv[2]))][: int(sys.argv[3])]
ok = (a == b)
print(f"N column match (samples.csv vs n_seq.csv first {sys.argv[3]}): {ok}")
sys.exit(0 if ok else 1)
PYEOF
    then rc=7; fi
  fi
  [ "${#DRY[@]}" -eq 0 ] && echo "$rc" > "$DONE"
  echo "stage=$STAGE arm=$ARM rc=$rc $(date)"
  return "$rc"
}

# --- Stage E1 (production checkpoint = epoch 664) ---
spec_card_gate e1 || { echo "FATAL: spec card gate is not PASS. Not generating" >&2; exit 3; }
for ARM in L1 L2 L3 L4 U; do
  case "$ARM" in
    L1) TARGET=$T1; NS=128; GS=2.0 ;; L2) TARGET=$T2; NS=128; GS=2.0 ;; L3) TARGET=$T3; NS=128; GS=2.0 ;; L4) TARGET=$T4; NS=128; GS=2.0 ;;
    U)  TARGET=$T2; NS=64;  GS=0.0 ;;   # U: drop the gamma condition but keep the role (gs 0.0; target is not used as a condition)
  esac
  gen_stage e1 "$ARM" "$TARGET" "$NS" "$GS" "$CKPT_E664" "$EXP664" "$EV/gen" || { rc=$?; echo "FATAL: arm=$ARM rc=$rc. Not proceeding" >&2; exit "$rc"; }
done
[ "${#DRY[@]}" -eq 0 ] && echo 0 > "$EV/logs/e1_all_DONE"

# --- Stage E1b (reference: final epoch 749. L1 and L4 with 64 samples each. Description only) ---
if [ "${E1B-1}" = "1" ]; then
  spec_card_gate e1b || { echo "FATAL: spec card gate is not PASS. Not generating E1b" >&2; exit 3; }
  gen_stage e1b L1 "$T1" 64 2.0 "$CKPT_E749" "$EXP749" "$EV/gen_e749" || { rc=$?; echo "FATAL: E1b L1 rc=$rc" >&2; exit "$rc"; }
  gen_stage e1b L4 "$T4" 64 2.0 "$CKPT_E749" "$EXP749" "$EV/gen_e749" || { rc=$?; echo "FATAL: E1b L4 rc=$rc" >&2; exit "$rc"; }
fi
echo "E1_GEN_5ARMS_DONE rc=0 $(date)"
