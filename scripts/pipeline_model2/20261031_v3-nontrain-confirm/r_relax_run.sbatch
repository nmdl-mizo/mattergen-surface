#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=d105-relax
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#
# Thin wrapper that each task of the array runs first, for the relaxation stages. A copy of E_/scripts/e2_relax_run.sbatch with the location of the inputs turned into environment variables.
# Runs the reference pipeline/relax_slabs.sbatch with bash (unchanged). The conditions are the same as in E_: MACE-MH-1, omat_pbe, float64 (mace_model_path of the config), fmax 0.01, steps 1000, the lowest 32 atoms fixed (nfix=32 of the config).
# Environment variables (required; passed with --export=ALL): R_FILELIST (list of CIFs before relaxation), R_EXPECT (expected count), R_CIF_DIR (location of gen_*.cif; for count matching), R_ALLDONE (path of the generation completion marker ALL_DONE),
#   RELAX_CONFIG, RELAX_FILELIST, RELAX_OUT, RELAX_FMAX, RELAX_STEPS (read by relax_slabs.sbatch; set by the launcher).
# Check: filelist line count = no duplicates = number of existing CIFs = expected. rc=1 if they differ (fail-closed, same as E_).
set -uo pipefail
NFS_ROOT=${PROJECT_ROOT}
RELAX_SBATCH="$NFS_ROOT/fcc-surface/pipeline/relax_slabs.sbatch"
: "${R_FILELIST:?}" "${R_EXPECT:?}" "${R_CIF_DIR:?}" "${R_ALLDONE:?}"
F="$R_FILELIST"
[ -s "$F" ] || { echo "FATAL: filelist is missing or empty: $F" >&2; exit 1; }
[ -e "$R_ALLDONE" ] || { echo "FATAL: $R_ALLDONE is missing (generation not finished)" >&2; exit 1; }
n_lines=$(grep -c . "$F"); n_uniq=$(sort -u "$F" | grep -c .); n_cif=$(find "$R_CIF_DIR" -maxdepth 1 -name 'gen_*.cif' | grep -c .)
echo "filelist=$F lines=$n_lines unique=$n_uniq cif_on_disk=$n_cif expect=$R_EXPECT"
[ "$n_lines" -eq "$n_uniq" ] && [ "$n_lines" -eq "$n_cif" ] && [ "$n_lines" -eq "$R_EXPECT" ] || {
  echo "FATAL: filelist line count, duplicates, number of existing CIFs and the expected count do not agree (or the count is not an integer)" >&2; exit 1
}
[ -e "$RELAX_SBATCH" ] || { echo "FATAL: $RELAX_SBATCH is missing" >&2; exit 1; }
bash "$RELAX_SBATCH"
