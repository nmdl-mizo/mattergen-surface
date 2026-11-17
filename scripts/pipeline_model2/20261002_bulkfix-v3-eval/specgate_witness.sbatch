#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3ev-specgate-wit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2000M
# e1_gen_5arms.sbatch の spec_card_gate() を、sbatch 本体から sed で逐語抽出して計算ノードで実走する（コピーによるずれを避ける）。
#   (A) 修正後の関数そのまま            → 最終行 SPEC_CARD: PASS が期待
#   (B) SPEC_CARD_DEPRECATIONS= の接頭辞を取り除いた同じ関数 → FAIL（deprecations_registry_unreadable=FileNotFoundError）が期待
# 実行先: 本番 E1 が走る gpuxx2 ノード（/usr/bin/python3 が新しい。hx17-22 の /usr/bin/python3 は 3.6 で spec_card.py が argparse で落ちる）に、gres なしの CPU ジョブとして投入する（GPU は確保しない）: sbatch --partition=gpuxx2 <このファイル>
set -uo pipefail
NFS=${PROJECT_ROOT}
EV=$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval
WT=$NFS/mattergen/.claude/worktrees/bulkfix-cell23
CK=$WT/outputs/Pt_110_gammatop_cell24_v3reflect_seed42
SRC_SB=$EV/scripts/e1_gen_5arms.sbatch
echo "node=$(hostname) job=${SLURM_JOB_ID-none} date=$(date -Iseconds)"
echo "python: $(/usr/bin/python3 --version 2>&1)  partition=${SLURM_JOB_PARTITION-none}  gres=${SLURM_JOB_GPUS-none}"
FUNC_A=$(sed -n '/^spec_card_gate() {/,/^}/p' "$SRC_SB")
[ -n "$FUNC_A" ] || { echo "FATAL: 関数を抽出できない"; exit 9; }
echo "===== 抽出した関数（修正後・逐語）====="; echo "$FUNC_A"
FUNC_B=$(printf '%s\n' "$FUNC_A" | sed 's/SPEC_CARD_DEPRECATIONS="\$NFS\/docs\/deprecations.yaml" //')
[ "$FUNC_A" != "$FUNC_B" ] || { echo "FATAL: 接頭辞の除去が効いていない（witness 無効）"; exit 9; }
echo "===== (B) 用: 接頭辞を除去した差分 ====="; diff <(echo "$FUNC_A") <(echo "$FUNC_B")

echo; echo "===== (A) 修正後の gate 呼び出し ====="
eval "$FUNC_A"
spec_card_gate witness_pass; rcA=$?
echo "(A) 関数の戻り値 rc=$rcA  最終行: $(tail -n 1 $EV/logs/spec_card_gate_witness_pass.log)"

echo; echo "===== (B) 変数を外した gate 呼び出し（落ちる側）====="
eval "$FUNC_B"
spec_card_gate witness_fail; rcB=$?
echo "(B) 関数の戻り値 rc=$rcB  最終行: $(tail -n 1 $EV/logs/spec_card_gate_witness_fail.log)"
echo "WITNESS_SUMMARY A_rc=$rcA (期待 0) B_rc=$rcB (期待 非0)"
