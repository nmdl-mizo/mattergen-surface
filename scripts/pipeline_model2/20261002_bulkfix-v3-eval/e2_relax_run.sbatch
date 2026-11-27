#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-e2-relax
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#
# Relaxation of stage E2: thin wrapper that each task of the array runs first (copy of V3/scripts/s6_relax_run.sbatch with only the inputs and outputs replaced).
# Submitted by e2_relax_launch.sh (partition, gres, time, array and dependency are given on the submitting CLI). The environment variable E2_ARM (L1|L2|L3|L4|U) and RELAX_* are passed with --export=ALL.
# What it does: checks that generation is complete (ALL_DONE) and that the number of filelist lines = no duplicates = number of existing CIFs = expected (L 128, U 64), then runs the reference pipeline/relax_slabs.sbatch with bash (unchanged).
# Relaxation conditions: MACE-MH-1, omat_pbe, float64 (mace_model_path of the config), fmax 0.01, steps 1000, the lowest 32 atoms fixed (nfix=32 of the config).
# Environment variables E2_RUN and E2_NFS_ROOT: replacements for testing (together with RELAX_DRYRUN=1 this can be verified locally on the login host).
set -uo pipefail
NFS_ROOT="${E2_NFS_ROOT:-${PROJECT_ROOT}}"
RUN="${E2_RUN:-$NFS_ROOT/fcc-surface/runs/20261002_bulkfix-v3-eval}"
RELAX_SBATCH="$NFS_ROOT/fcc-surface/pipeline/relax_slabs.sbatch"
ARM="${E2_ARM:?E2_ARM is not set (L1|L2|L3|L4|U)}"
case "$ARM" in L1|L2|L3|L4) EXPECT=128 ;; U) EXPECT=64 ;; *) echo "FATAL: E2_ARM must be L1/L2/L3/L4/U: $ARM" >&2; exit 2 ;; esac
F="$RUN/gen/$ARM/filelist.txt"
[ -s "$F" ] || { echo "FATAL: filelist is missing or empty: $F" >&2; exit 1; }
[ -e "$RUN/gen/$ARM/ALL_DONE" ] || { echo "FATAL: $RUN/gen/$ARM/ALL_DONE is missing (generation not finished)" >&2; exit 1; }
n_lines=$(grep -c . "$F"); n_uniq=$(sort -u "$F" | grep -c .); n_cif=$(find "$RUN/gen/$ARM" -name 'gen_*.cif' | grep -c .)
echo "arm=$ARM filelist=$F lines=$n_lines unique=$n_uniq cif_on_disk=$n_cif expect=$EXPECT"
# fail-closed: even if the count is not an integer and `[` gives an evaluation error, fall to FATAL (older form: "if [ -ne ] || ..." became false on an evaluation error and passed through)
[ "$n_lines" -eq "$n_uniq" ] && [ "$n_lines" -eq "$n_cif" ] && [ "$n_lines" -eq "$EXPECT" ] || {
  echo "FATAL: filelist line count, duplicates, number of existing CIFs and the expected count do not agree (or the count is not an integer)" >&2; exit 1
}
[ -e "$RELAX_SBATCH" ] || { echo "FATAL: $RELAX_SBATCH is missing" >&2; exit 1; }
bash "$RELAX_SBATCH"
