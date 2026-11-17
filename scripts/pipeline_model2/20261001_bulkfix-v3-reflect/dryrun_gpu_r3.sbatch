#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=gpuix
#SBATCH --gres=shard:6
#SBATCH --job-name=v3-dryrun-r3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20000M
#SBATCH --time=00:30:00
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/dryrun_gpu_r3_job_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/dryrun_gpu_r3_job_%j.err
# 設計図71 r3: label_offset 読み替え後の gen_v3_run.sbatch／gen_v3.py のドライラン（5 腕）と、label_offset が無い constants.json での負例（C1）。
# 生出力は V3/logs/dryrun_gen_v3_r3.txt。AC-S1-4（csv_top の N 比率と V3 キーの頻度）も同じジョブで test を1本実行し V3/logs/s1_top_numatoms.txt へ。
set -uo pipefail
NFS=${PROJECT_ROOT}
RUN=$NFS/fcc-surface/runs/20261001_bulkfix-v3-reflect
SRC=$NFS/fcc-surface/runs/20260929_bulkfix-p2-cell24
WT=$NFS/mattergen/.claude/worktrees/bulkfix-cell23
VENV=$NFS/mattergen/.venv
rc_all=0
{
  echo "# gen_v3_run.sbatch GEN_DRYRUN=1 (r3) $(date -Iseconds) node=$(hostname)"
  for A in smoke_t1 smoke_tm smoke_t3 aux_t1 aux_q01; do
    echo "--- arm=$A"
    GEN_DRYRUN=1 bash "$RUN/scripts/gen_v3_run.sbatch" --arm "$A" 2>&1 | grep -v "UserWarning\|Warning:\|torch.load\|warn"; r=${PIPESTATUS[0]}
    echo "rc=$r"; [ "$r" -eq 0 ] || rc_all=1
  done
  echo "--- 負例: label_offset の無い constants.json（--run $RUN/tmp/r3_negative）。非ゼロ終了が期待"
  export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1
  "$VENV/bin/python" "$RUN/scripts/gen_v3.py" --ckpt "$WT/outputs/Pt_110_gammatop_cell24_v3reflect_seed42" --target-gamma-abs 2.0 --n-samples 4 --seed 42 \
     --batch-size 4 --out "$RUN/gen/none_dryrun" --expect-step 9750 --run "$RUN/tmp/r3_negative" --src "$SRC" --wt "$WT" --dry-run 2>&1 | grep -v "Warning\|warn" | tail -4
  r=${PIPESTATUS[0]}; echo "rc=$r (期待: 非ゼロ)"; [ "$r" -ne 0 ] || rc_all=1
} > "$RUN/logs/dryrun_gen_v3_r3.txt" 2>&1
cat "$RUN/logs/dryrun_gen_v3_r3.txt"
cd "$WT" && source "$VENV/bin/activate" && export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 V3_RUN="$RUN" V3_CSV_DIR=csv_top
"$VENV/bin/python" -m pytest mattergen/tests/test_surface_reflect.py -q -s -p no:cacheprovider -k "ac_s1_4" > "$RUN/logs/s1_top_numatoms.txt" 2>&1
r=$?; echo "AC-S1-4(csv_top) pytest rc=$r"; grep -n "AC-S1-4\|passed\|failed" "$RUN/logs/s1_top_numatoms.txt" | cut -c1-300; [ "$r" -eq 0 ] || rc_all=1
echo "DRYRUN_GPU_R3_DONE rc=$rc_all $(date)"
exit $rc_all
