#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3-s6-relax
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#
# Thin wrapper that each task of the relaxation array runs first. Copy of SRC/scripts/c2_relax_run.sbatch with only the inputs and outputs replaced.
# Submitted by s6_relax_launch.sh (partition, gres, time, array and dependency are given on the CLI by the submitter). The environment variable S6_ARM (aux_t1|aux_q01) and RELAX_* are
# passed with --export=ALL. What it does: checks that generation is complete (ALL_DONE) and that the number of filelist lines = no duplicates = number of existing CIFs = 128,
# then runs the reference pipeline/relax_slabs.sbatch with bash (unchanged).
# Environment variables S6_RUN and S6_NFS_ROOT: replacements for testing (together with RELAX_DRYRUN=1 this can be verified locally on the login host).
set -uo pipefail

NFS_ROOT="${S6_NFS_ROOT:-${PROJECT_ROOT}}"
RUN="${S6_RUN:-$NFS_ROOT/fcc-surface/runs/20261001_bulkfix-v3-reflect}"
RELAX_SBATCH="$NFS_ROOT/fcc-surface/pipeline/relax_slabs.sbatch"
ARM="${S6_ARM:?S6_ARM is not set (aux_t1 or aux_q01)}"
case "$ARM" in aux_t1|aux_q01) : ;; *) echo "FATAL: S6_ARM must be aux_t1 or aux_q01: $ARM" >&2; exit 2 ;; esac
EXPECT=128
F="$RUN/gen/$ARM/filelist.txt"

[ -s "$F" ] || { echo "FATAL: filelist is missing or empty: $F" >&2; exit 1; }
[ -e "$RUN/gen/$ARM/ALL_DONE" ] || { echo "FATAL: $RUN/gen/$ARM/ALL_DONE is missing (generation not finished)" >&2; exit 1; }
n_lines=$(grep -c . "$F")
n_uniq=$(sort -u "$F" | grep -c .)
n_cif=$(find "$RUN/gen/$ARM" -name 'gen_*.cif' | grep -c .)
echo "arm=$ARM filelist=$F lines=$n_lines unique=$n_uniq cif_on_disk=$n_cif expect=$EXPECT"
if [ "$n_lines" -ne "$n_uniq" ] || [ "$n_lines" -ne "$n_cif" ] || [ "$n_lines" -ne "$EXPECT" ]; then
  echo "FATAL: filelist line count, duplicates, number of existing CIFs and the expected count do not agree" >&2; exit 1
fi
[ -e "$RELAX_SBATCH" ] || { echo "FATAL: $RELAX_SBATCH is missing" >&2; exit 1; }
bash "$RELAX_SBATCH"
