#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-e5e1-wiring
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e5_e1_wiring_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e5_e1_wiring_%j.err
# Wiring check of the E5 and E1 sbatch scripts (a short GPU job; an extra check by the implementer, not production; the CK being trained is not touched). **partition, gres and time are given on the submitting CLI** (gpuix: --gres=shard:20 --time=00:30:00 / gpuxx2: --gres=gpu:1).
#  (1) Run e1_gen_5arms.sbatch with E1_DRYRUN=1 and V3_CKPT = the existing ckpt (gen_v3.py --dry-run for the 5 arms + 2 arms of E1b; the model is not loaded and nothing is generated; the spec-card check spec_card.py gate is run).
#  (2) e5_split_loss.py --dry-run (counts of the existing dataset cache).
#  (3) e5_split_loss.py --wiring-test-only (existing ckpt OLDCKPT, existing dataset cache Pt_110_gamma_cell24_bulkfix, --n-points 40 --reps 2): check that the evaluation machinery runs to the end and measure the seconds per evaluation point.
#      The output goes to EV/tmp/wiring_test/e5/ (not a deliverable).
#  (4) r2: with the view dirs of the production ckpts (EV/ckpt_models/e664 and e749; only config.yaml and a symbolic link checkpoints/last.ckpt), run gen_v3.py (normal mode, not --wiring-test-only) for only 2 samples,
#      to check that the global_step check of resolve_ckpt (e664=8645, e749=9750), the z check of the config and the model loading all work through the link. The output goes to EV/tmp/ckpt_view_check/<e664|e749>/ (not a deliverable).
set -uo pipefail
NFS=${PROJECT_ROOT}
WT=$NFS/${MATTERGEN_MODEL2}
VENV=$NFS/mattergen/.venv
EV=$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval
OLDCKPT=$WT/outputs/Pt_110_gamma_cell24_bulkfix_fullft_seed42
OLDDS=$WT/datasets/cache/Pt_110_gamma_cell24_bulkfix
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
rc_all=0
echo "=== (1) dry-run of e1_gen_5arms.sbatch"
E1_DRYRUN=1 V3_CKPT="$OLDCKPT" V3_CKPT_E749="$OLDCKPT" E1_EXPECT_STEP=11250 bash "$EV/scripts/e1_gen_5arms.sbatch" 2>&1 | grep -v "Warning\|warn\|import torch_geometric\|^MODELS_PROJECT_ROOT"; r=${PIPESTATUS[0]}; echo "rc=$r"; [ "$r" -eq 0 ] || rc_all=1
cd "$WT" || exit 3
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
echo "=== (2) e5_split_loss.py --dry-run"
"$VENV/bin/python" "$EV/scripts/e5_split_loss.py" --ckpt "$OLDCKPT" --expect-step 11250 --dataset-cache "$OLDDS" --out "$EV/tmp/wiring_test/e5_dry/split_loss.csv" --dry-run 2>&1 | grep -v "Warning\|warn\|import torch_geometric\|^MODELS_PROJECT_ROOT"; r=${PIPESTATUS[0]}; echo "rc=$r"; [ "$r" -eq 0 ] || rc_all=1
echo "=== (3) e5_split_loss.py --wiring-test-only (40 points x 2 repetitions)"
T0=$(date +%s)
"$VENV/bin/python" "$EV/scripts/e5_split_loss.py" --ckpt "$OLDCKPT" --expect-step 11250 --dataset-cache "$OLDDS" --out "$EV/tmp/wiring_test/e5/split_loss.csv" \
  --n-points 40 --reps 2 --wiring-test-only 2>&1 | grep -v "Warning\|warn\|import torch_geometric\|^MODELS_PROJECT_ROOT"; r=${PIPESTATUS[0]}; echo "rc=$r elapsed=$(( $(date +%s) - T0 ))s (including model loading. evaluation points = 40 x 3 splits x 2 repetitions = 240)"; [ "$r" -eq 0 ] || rc_all=1
cat "$EV/tmp/wiring_test/e5/split_loss.csv" 2>/dev/null
echo "=== (4) 2 samples with the view dirs of the production ckpts (normal mode)"
T1=$("$VENV/bin/python" -c "import json;print(repr(float(json.load(open('$EV/results/targets.json'))['t_1'])))")
for V in e664 e749; do
  EXPS=$("$VENV/bin/python" -c "import json;print(int(json.load(open('$EV/results/ckpt_meta.json'))['$V']['global_step']))")
  "$VENV/bin/python" "$NFS/fcc-surface/runs/20261001_bulkfix-v3-reflect/scripts/gen_v3.py" --ckpt "$EV/ckpt_models/$V" --target-gamma-abs "$T1" --n-samples 2 --seed 42 --gs 2.0 --batch-size 2 \
    --out "$EV/tmp/ckpt_view_check/$V" --expect-step "$EXPS" --run "$NFS/fcc-surface/runs/20261001_bulkfix-v3-reflect" --src "$NFS/fcc-surface/runs/20260929_bulkfix-p2-cell24" --wt "$WT" --vram-min-gib 10 --log-prior-sha 2>&1 \
    | grep -v "Warning\|warn\|import torch_geometric\|^MODELS_PROJECT_ROOT\|it/s\]"
  r=${PIPESTATUS[0]}; echo "view=$V expect_step=$EXPS rc=$r"; [ "$r" -eq 0 ] || rc_all=1
  cat "$EV/tmp/ckpt_view_check/$V/gen_meta.json" 2>/dev/null | head -12
done
echo "E5_E1_WIRING_DONE rc=$rc_all $(date)"
exit $rc_all
