#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=gpuix
#SBATCH --gres=shard:30
#SBATCH --job-name=v3-wiring-gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50000M
#SBATCH --time=00:30:00
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/wiring_test_gen_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/wiring_test_gen_%j.err
# 設計図71（実装者の追加の配線確認）: gen_v3.py --wiring-test-only を、現行モデル OLDCKPT（global_step 11250・SurfaceWrappedVESDE）で6件だけ
# 走らせ、混在 N の生成経路（collate・GuidedPredictorCorrector・SurfaceScaffoldProjector・CIF 書き出し・検査）が最後まで通ることを確かめる。
# 出力は V3/tmp/wiring_test/（成果物ではない）。N は NUM_ATOMS 分布 V3 から抽選。環境は gen_v3_run.sbatch と同じ。
# --time=00:30:00（D3。N=1000 ステップ・6 件で数分の見込み）。gres は SRC/scripts/c1_gen の gpuix 実績に合わせ shard:30。
set -uo pipefail
NFS_ROOT=${PROJECT_ROOT}
WT="$NFS_ROOT/mattergen/.claude/worktrees/bulkfix-cell23"
VENV="$NFS_ROOT/mattergen/.venv"
SRC="$NFS_ROOT/fcc-surface/runs/20260929_bulkfix-p2-cell24"
RUN="$NFS_ROOT/fcc-surface/runs/20261001_bulkfix-v3-reflect"
OLDCKPT="$WT/outputs/Pt_110_gamma_cell24_bulkfix_fullft_seed42"
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
cd "$WT" || exit 3
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
OUT="$RUN/tmp/wiring_test/gen_old"
"$VENV/bin/python" "$RUN/scripts/gen_v3.py" --ckpt "$OLDCKPT" --target-gamma-abs 2.08 --n-samples 6 --seed 42 --gs 2.0 --batch-size 6 \
  --out "$OUT" --expect-step 11250 --run "$RUN" --src "$SRC" --wt "$WT" --vram-min-gib 10 --wiring-test-only
rc=$?
echo "WIRING_TEST_SBATCH_DONE rc=$rc $(date)"
exit $rc
