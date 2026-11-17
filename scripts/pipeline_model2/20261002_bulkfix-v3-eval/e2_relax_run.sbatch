#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-e2-relax
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#
# 設計図72 §3-2 段E2 の緩和: array の各タスクが最初に走る薄い包み（V3/scripts/s6_relax_run.sbatch の複写で入出力だけ差し替えた）。
# e2_relax_launch.sh が投入する（partition・gres・time・array・dependency は投入側 CLI）。環境変数 E2_ARM（L1|L2|L3|L4|U）と RELAX_* は --export=ALL で渡る。
# やること: 生成の完了（ALL_DONE）・filelist の行数 = 重複なし = 実在 CIF 数 = 期待（L 128・U 64）を検査し、正本 pipeline/relax_slabs.sbatch を bash で実行する（変更しない）。
# 緩和の条件（§3-0）: MACE-MH-1・omat_pbe・float64（config の mace_model_path）、fmax 0.01、steps 1000、下 32 原子固定（config の nfix=32）。
# 環境変数 E2_RUN・E2_NFS_ROOT: テスト用の差し替え（RELAX_DRYRUN=1 と併用すれば統括機でローカル検証できる）。
set -uo pipefail
NFS_ROOT="${E2_NFS_ROOT:-${PROJECT_ROOT}}"
RUN="${E2_RUN:-$NFS_ROOT/fcc-surface/runs/20261002_bulkfix-v3-eval}"
RELAX_SBATCH="$NFS_ROOT/fcc-surface/pipeline/relax_slabs.sbatch"
ARM="${E2_ARM:?E2_ARM が未設定（L1|L2|L3|L4|U）}"
case "$ARM" in L1|L2|L3|L4) EXPECT=128 ;; U) EXPECT=64 ;; *) echo "FATAL: E2_ARM は L1/L2/L3/L4/U: $ARM" >&2; exit 2 ;; esac
F="$RUN/gen/$ARM/filelist.txt"
[ -s "$F" ] || { echo "FATAL: filelist が無い／空: $F" >&2; exit 1; }
[ -e "$RUN/gen/$ARM/ALL_DONE" ] || { echo "FATAL: $RUN/gen/$ARM/ALL_DONE が無い（生成が完了していない）" >&2; exit 1; }
n_lines=$(grep -c . "$F"); n_uniq=$(sort -u "$F" | grep -c .); n_cif=$(find "$RUN/gen/$ARM" -name 'gen_*.cif' | grep -c .)
echo "arm=$ARM filelist=$F lines=$n_lines unique=$n_uniq cif_on_disk=$n_cif expect=$EXPECT"
# fail-closed: 件数が整数でなく `[` が評価エラーになっても FATAL に倒す（旧: if [ -ne ] || ... は評価エラーで偽になり素通りした）
[ "$n_lines" -eq "$n_uniq" ] && [ "$n_lines" -eq "$n_cif" ] && [ "$n_lines" -eq "$EXPECT" ] || {
  echo "FATAL: filelist の行数・重複・実在 CIF 数・期待件数が一致しない（または件数が整数でない）" >&2; exit 1
}
[ -e "$RELAX_SBATCH" ] || { echo "FATAL: $RELAX_SBATCH が無い" >&2; exit 1; }
bash "$RELAX_SBATCH"
