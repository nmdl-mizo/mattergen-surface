#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-e5e1-wiring
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e5_e1_wiring_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e5_e1_wiring_%j.err
# 設計図72 の E5・E1 sbatch の配線確認（GPU の短いジョブ。実装者の追加で、本番ではない。学習中の CK は触らない）。**partition・gres・time は投入側 CLI**（gpuix: --gres=shard:20 --time=00:30:00／gpuxx2: --gres=gpu:1）。
#  (1) e1_gen_5arms.sbatch を E1_DRYRUN=1・V3_CKPT=現行 ckpt で実行（gen_v3.py --dry-run を 5 腕 + E1b の 2 腕分。モデルを読まない・生成しない。仕様カード照合 spec_card.py gate は実行する）。
#  (2) e5_split_loss.py --dry-run（現行の dataset cache の件数）。
#  (3) e5_split_loss.py --wiring-test-only（現行 ckpt OLDCKPT・現行の dataset cache Pt_110_gamma_cell24_bulkfix・--n-points 40 --reps 2）: 評価の機構が最後まで走ることと 1 評価点あたりの秒数を確かめる。
#      出力は EV/tmp/wiring_test/e5/（成果物ではない）。
#  (4) r2: 本番 ckpt の view dir（EV/ckpt_models/e664・e749。config.yaml と checkpoints/last.ckpt のシンボリックリンクだけ）で gen_v3.py（--wiring-test-only ではない通常モード）を 2 件だけ走らせ、
#      resolve_ckpt の global_step 検査（e664=8645・e749=9750）・config の z 検査・モデルの読み込みがリンク経由で通ることを確かめる。出力は EV/tmp/ckpt_view_check/<e664|e749>/（成果物ではない）。
set -uo pipefail
NFS=${PROJECT_ROOT}
WT=$NFS/mattergen/.claude/worktrees/bulkfix-cell23
VENV=$NFS/mattergen/.venv
EV=$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval
OLDCKPT=$WT/outputs/Pt_110_gamma_cell24_bulkfix_fullft_seed42
OLDDS=$WT/datasets/cache/Pt_110_gamma_cell24_bulkfix
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
rc_all=0
echo "=== (1) e1_gen_5arms.sbatch の dry-run"
E1_DRYRUN=1 V3_CKPT="$OLDCKPT" V3_CKPT_E749="$OLDCKPT" E1_EXPECT_STEP=11250 bash "$EV/scripts/e1_gen_5arms.sbatch" 2>&1 | grep -v "Warning\|warn\|import torch_geometric\|^MODELS_PROJECT_ROOT"; r=${PIPESTATUS[0]}; echo "rc=$r"; [ "$r" -eq 0 ] || rc_all=1
cd "$WT" || exit 3
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
echo "=== (2) e5_split_loss.py --dry-run"
"$VENV/bin/python" "$EV/scripts/e5_split_loss.py" --ckpt "$OLDCKPT" --expect-step 11250 --dataset-cache "$OLDDS" --out "$EV/tmp/wiring_test/e5_dry/split_loss.csv" --dry-run 2>&1 | grep -v "Warning\|warn\|import torch_geometric\|^MODELS_PROJECT_ROOT"; r=${PIPESTATUS[0]}; echo "rc=$r"; [ "$r" -eq 0 ] || rc_all=1
echo "=== (3) e5_split_loss.py --wiring-test-only（40 点×2 反復）"
T0=$(date +%s)
"$VENV/bin/python" "$EV/scripts/e5_split_loss.py" --ckpt "$OLDCKPT" --expect-step 11250 --dataset-cache "$OLDDS" --out "$EV/tmp/wiring_test/e5/split_loss.csv" \
  --n-points 40 --reps 2 --wiring-test-only 2>&1 | grep -v "Warning\|warn\|import torch_geometric\|^MODELS_PROJECT_ROOT"; r=${PIPESTATUS[0]}; echo "rc=$r elapsed=$(( $(date +%s) - T0 ))s（モデル読み込み込み。評価点 = 40×3 split×2 反復 = 240）"; [ "$r" -eq 0 ] || rc_all=1
cat "$EV/tmp/wiring_test/e5/split_loss.csv" 2>/dev/null
echo "=== (4) 本番 ckpt の view dir で 2 件（通常モード）"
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
