#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3-s6-relax
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#
# 設計図71 §3-7 4.: S6 緩和 array の各タスクが最初に走る薄い包み。SRC/scripts/c2_relax_run.sbatch の複写で入出力だけ差し替えた。
# s6_relax_launch.sh が投入する（partition・gres・time・array・dependency は投入側 CLI）。環境変数 S6_ARM（aux_t1|aux_q01）と RELAX_* は
# --export=ALL で渡る。やること: 生成の完了（ALL_DONE）・filelist の行数 = 重複なし = 実在 CIF 数 = 128 を検査し、正本
# pipeline/relax_slabs.sbatch を bash で実行する（変更しない）。
# 環境変数 S6_RUN・S6_NFS_ROOT: テスト用の差し替え（RELAX_DRYRUN=1 と併用すれば統括機でローカル検証できる）。
set -uo pipefail

NFS_ROOT="${S6_NFS_ROOT:-${PROJECT_ROOT}}"
RUN="${S6_RUN:-$NFS_ROOT/fcc-surface/runs/20261001_bulkfix-v3-reflect}"
RELAX_SBATCH="$NFS_ROOT/fcc-surface/pipeline/relax_slabs.sbatch"
ARM="${S6_ARM:?S6_ARM が未設定（aux_t1 か aux_q01）}"
case "$ARM" in aux_t1|aux_q01) : ;; *) echo "FATAL: S6_ARM は aux_t1 か aux_q01: $ARM" >&2; exit 2 ;; esac
EXPECT=128
F="$RUN/gen/$ARM/filelist.txt"

[ -s "$F" ] || { echo "FATAL: filelist が無い／空: $F" >&2; exit 1; }
[ -e "$RUN/gen/$ARM/ALL_DONE" ] || { echo "FATAL: $RUN/gen/$ARM/ALL_DONE が無い（生成が完了していない）" >&2; exit 1; }
n_lines=$(grep -c . "$F")
n_uniq=$(sort -u "$F" | grep -c .)
n_cif=$(find "$RUN/gen/$ARM" -name 'gen_*.cif' | grep -c .)
echo "arm=$ARM filelist=$F lines=$n_lines unique=$n_uniq cif_on_disk=$n_cif expect=$EXPECT"
if [ "$n_lines" -ne "$n_uniq" ] || [ "$n_lines" -ne "$n_cif" ] || [ "$n_lines" -ne "$EXPECT" ]; then
  echo "FATAL: filelist の行数・重複・実在 CIF 数・期待件数が一致しない" >&2; exit 1
fi
[ -e "$RELAX_SBATCH" ] || { echo "FATAL: $RELAX_SBATCH が無い" >&2; exit 1; }
bash "$RELAX_SBATCH"
