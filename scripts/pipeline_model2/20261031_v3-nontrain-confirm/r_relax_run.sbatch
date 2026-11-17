#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=d105-relax
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#
# 設計図99 §3-A 3.（A-relax）・§3-C（C-relax・ctrl_relax）: array の各タスクが最初に走る薄い包み。E_/scripts/e2_relax_run.sbatch の複写で、入力の置き場を環境変数化した。
# 正本 pipeline/relax_slabs.sbatch を bash で実行する（変更しない）。条件は E_ と同じ: MACE-MH-1・omat_pbe・float64（config の mace_model_path）、fmax 0.01、steps 1000、下 32 原子固定（config の nfix=32）。
# 環境変数（必須。--export=ALL で渡る）: R_FILELIST（緩和前 CIF の一覧）、R_EXPECT（期待件数）、R_CIF_DIR（gen_*.cif の置き場。件数突合用）、R_ALLDONE（生成の完了マーカ ALL_DONE のパス）、
#   RELAX_CONFIG・RELAX_FILELIST・RELAX_OUT・RELAX_FMAX・RELAX_STEPS（relax_slabs.sbatch が読む。launcher が設定する）。
# 検査: filelist の行数 = 重複なし = 実在 CIF 数 = 期待。違えば rc=1（E_ と同じ fail-closed）。
set -uo pipefail
NFS_ROOT=${PROJECT_ROOT}
RELAX_SBATCH="$NFS_ROOT/fcc-surface/pipeline/relax_slabs.sbatch"
: "${R_FILELIST:?}" "${R_EXPECT:?}" "${R_CIF_DIR:?}" "${R_ALLDONE:?}"
F="$R_FILELIST"
[ -s "$F" ] || { echo "FATAL: filelist が無い／空: $F" >&2; exit 1; }
[ -e "$R_ALLDONE" ] || { echo "FATAL: $R_ALLDONE が無い（生成が完了していない）" >&2; exit 1; }
n_lines=$(grep -c . "$F"); n_uniq=$(sort -u "$F" | grep -c .); n_cif=$(find "$R_CIF_DIR" -maxdepth 1 -name 'gen_*.cif' | grep -c .)
echo "filelist=$F lines=$n_lines unique=$n_uniq cif_on_disk=$n_cif expect=$R_EXPECT"
[ "$n_lines" -eq "$n_uniq" ] && [ "$n_lines" -eq "$n_cif" ] && [ "$n_lines" -eq "$R_EXPECT" ] || {
  echo "FATAL: filelist の行数・重複・実在 CIF 数・期待件数が一致しない（または件数が整数でない）" >&2; exit 1
}
[ -e "$RELAX_SBATCH" ] || { echo "FATAL: $RELAX_SBATCH が無い" >&2; exit 1; }
bash "$RELAX_SBATCH"
