#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-e5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e5_split_loss_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e5_split_loss_%j.err
# 設計図72 §3-5 段E5（本番）: CK の最終 checkpoint で train/val/test の denoising 損失（3 split で同じ t・同じノイズ seed、5 反復）→ EV/results/split_loss.csv、
# 学習ログ（W&B offline）の val 損失の推移 → EV/results/val_curve.csv。**学習の完了後に投入する**（CK の last.ckpt が 1 件・global_step 9750）。
# **partition・gres・time は #SBATCH に書かない**（投入側 CLI。gpuix: --gres=shard:20 と --time（D3。未実測。EV/tmp/wiring_test/e5 の配線確認で 1 評価点あたりの秒数を測ってある: EV/NOTE.md 参照）／
#  gpuxx2: --gres=gpu:1・--time なし）。GPU14・tokyo・gpuyx は不可。環境変数 V3_CKPT で学習出力 dir を差し替え可。
# 既存の出力があれば停止（上書き禁止）。
set -uo pipefail
NFS=${PROJECT_ROOT}
WT=$NFS/mattergen/.claude/worktrees/bulkfix-cell23
VENV=$NFS/mattergen/.venv
V3=$NFS/fcc-surface/runs/20261001_bulkfix-v3-reflect
EV=$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval
CKPT="${V3_CKPT:-$WT/outputs/Pt_110_gammatop_cell24_v3reflect_seed42}"
PY=$VENV/bin/python
echo "Job started at: $(date)  JobID: ${SLURM_JOB_ID-none}  Node: ${SLURMD_NODENAME-none}  ckpt=$CKPT"
for f in split_loss.csv val_curve.csv; do [ -e "$EV/results/$f" ] && { echo "FATAL: $EV/results/$f が既に存在（上書き禁止）" >&2; exit 5; }; done
cd "$WT" || exit 3
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
EXPECT=$("$PY" -c "import json;print(int(json.load(open('$V3/results/constants.json'))['expected_global_step']))")
"$PY" "$EV/scripts/e5_split_loss.py" --ckpt "$CKPT" --expect-step "$EXPECT" --out "$EV/results/split_loss.csv"
rc=$?
echo "e5_split_loss rc=$rc"
[ "$rc" -eq 0 ] || exit "$rc"
W=$(ls -d "$CKPT"/wandb/offline-run-*/run-*.wandb 2>/dev/null)
[ "$(echo "$W" | grep -c .)" -eq 1 ] || { echo "FATAL: W&B の .wandb が 1 件でない: '$W'" >&2; exit 6; }
"$PY" "$EV/scripts/e5_val_curve.py" --wandb-file "$W" --out "$EV/results/val_curve.csv"
rc=$?
echo "E5_DONE rc=$rc $(date)"
exit $rc
