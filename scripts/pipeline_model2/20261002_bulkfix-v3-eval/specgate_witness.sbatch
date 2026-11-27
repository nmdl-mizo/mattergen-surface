#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=hx17-22
#SBATCH --job-name=v3ev-specgate-wit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2000M
# Extract spec_card_gate() of e1_gen_5arms.sbatch verbatim from the sbatch body with sed and run it on a compute node (to avoid drift caused by copying).
#   (A) the corrected function as it is            -> the last line SPEC_CARD: PASS is expected
#   (B) the same function with the SPEC_CARD_DEPRECATIONS= prefix removed -> FAIL (deprecations_registry_unreadable=FileNotFoundError) is expected
# Where to run: submit as a CPU job without gres (no GPU is reserved) to a gpuxx2 node (where the production E1 runs; its /usr/bin/python3 is newer; the /usr/bin/python3 of the hx nodes is 3.6, on which spec_card.py fails in argparse): sbatch --partition=gpuxx2 <this file>
set -uo pipefail
NFS=${PROJECT_ROOT}
EV=$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval
WT=$NFS/${MATTERGEN_MODEL2}
CK=$WT/outputs/Pt_110_gammatop_cell24_v3reflect_seed42
SRC_SB=$EV/scripts/e1_gen_5arms.sbatch
echo "node=$(hostname) job=${SLURM_JOB_ID-none} date=$(date -Iseconds)"
echo "python: $(/usr/bin/python3 --version 2>&1)  partition=${SLURM_JOB_PARTITION-none}  gres=${SLURM_JOB_GPUS-none}"
FUNC_A=$(sed -n '/^spec_card_gate() {/,/^}/p' "$SRC_SB")
[ -n "$FUNC_A" ] || { echo "FATAL: cannot extract the function"; exit 9; }
echo "===== extracted function (corrected, verbatim) ====="; echo "$FUNC_A"
FUNC_B=$(printf '%s\n' "$FUNC_A" | sed 's/SPEC_CARD_DEPRECATIONS="\$NFS\/docs\/deprecations.yaml" //')
[ "$FUNC_A" != "$FUNC_B" ] || { echo "FATAL: removal of the prefix had no effect (witness invalid)"; exit 9; }
echo "===== difference for (B): prefix removed ====="; diff <(echo "$FUNC_A") <(echo "$FUNC_B")

echo; echo "===== (A) gate call after the correction ====="
eval "$FUNC_A"
spec_card_gate witness_pass; rcA=$?
echo "(A) return value of the function rc=$rcA  last line: $(tail -n 1 $EV/logs/spec_card_gate_witness_pass.log)"

echo; echo "===== (B) gate call with the variable removed (the failing side) ====="
eval "$FUNC_B"
spec_card_gate witness_fail; rcB=$?
echo "(B) return value of the function rc=$rcB  last line: $(tail -n 1 $EV/logs/spec_card_gate_witness_fail.log)"
echo "WITNESS_SUMMARY A_rc=$rcA (expected 0) B_rc=$rcB (expected nonzero)"
