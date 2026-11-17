#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=gpuix
#SBATCH --gres=shard:6
#SBATCH --job-name=bulkfix-v3-a6top
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/a6_csv2ds_top_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/logs/a6_csv2ds_top_%j.err
#
# 【r3】a6_csv2ds.sbatch の複写（元は編集しない）。csv は V3/data/csv_top、dataset 名は Pt_110_gammatop_cell24_v3 に差し替え。
# 設計図71 §3-3 段S3: dataset cache 作成（csv-to-dataset）。SRC/scripts/a6_csv2ds.sbatch（設計図65 §3-7 段A-6）の複写。nfsix0-in の gpuix へ投入する。
# 設計図71 での差分: RUN を V3 へ、DS を Pt_110_gammatop_cell24_v3 へ、ログの出力先、job-name、環境変数 A6_DRYRUN=1（解決済みの値だけ表示して終了。
#   SLURM 外でも動く）の追加。--csv-folder は V3/data/csv_top、--cache-folder は WT/datasets/cache（元のまま）。--time は元と同じ 00:30:00。
# 以下は元のコメント（設計図65）。
# 複写元: R1/scripts/p1_s1_csv2ds.sbatch（venv activate・CA bundle・WT の mattergen 検査）。差分は
#   --csv-folder RUN/data/csv_top、--dataset-name Pt_110_gamma_cell24_bulkfix、出力先の 2 か所と、下の --time の根拠。
# --time の根拠（D3）: P1 の同種ジョブの実績 Elapsed = 00:00:14（sacct 719415、102 構造。R1/logs/p1_s1_719415.out）。
#   件数が約 20 倍（約 2,000 構造）・原子数が 56/42 倍として 14 s × 20 × 1.33 = 373 s、×1.5 で約 9 分。
#   設計図の既定 00:30:00 のほうが大きい（実績×1.5 を下回らない）ので 00:30:00 のままにする。
# 注意: hx（CPU）ノードでは使えない（この venv の torch_scatter が GLIBC_2.32 を要し hx の OS に無い。2026-09-30 実測）。
# 前提: a4_build.py（build）が RUN/data/csv_top/{train,val,test}.csv を作り終えている。
# 受け入れ（AC-A13）: WT/datasets/cache/Pt_110_gamma_cell24_bulkfix/train/ に surface_role.json と surface_energy_J_m2.json。
#
# 使い方（nfsix0-in で）:
#   sbatch --dependency=afterok:<a4_build の jobid> a6_csv2ds.sbatch   （a4 は nfsxx-in 側の別クラスタなので afterok は使えない。
#   その場合は a4 の完了を確認してから単独で投入する）
set -uo pipefail

NFS_ROOT=${PROJECT_ROOT}
WT="$NFS_ROOT/mattergen/.claude/worktrees/bulkfix-cell23"
VENV="$NFS_ROOT/mattergen/.venv"
RUN="$NFS_ROOT/fcc-surface/runs/20261001_bulkfix-v3-reflect"
DS=Pt_110_gammatop_cell24_v3

echo "J-A6 started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
if [ "${A6_DRYRUN-0}" = "1" ]; then
  echo "A6_DRYRUN RUN=$RUN DS=$DS csv_folder=$RUN/data/csv_top cache_folder=$WT/datasets/cache cache_target=$WT/datasets/cache/$DS (exists: $([ -e "$WT/datasets/cache/$DS" ] && echo yes || echo no))"
  for f in train val test; do echo "A6_DRYRUN csv $f: $([ -s "$RUN/data/csv_top/$f.csv" ] && echo present || echo MISSING)"; done
  echo "A6_DRYRUN cmd: csv-to-dataset --csv-folder $RUN/data/csv_top --dataset-name $DS --cache-folder $WT/datasets/cache"
  exit 0
fi

for f in train val test; do
  [ -s "$RUN/data/csv_top/$f.csv" ] || { echo "FATAL: $RUN/data/csv_top/$f.csv が無い（a4_build 未完了？）"; exit 2; }
done
if [ -e "$WT/datasets/cache/$DS" ]; then
  echo "FATAL: $WT/datasets/cache/$DS が既に存在（上書き禁止）"; exit 5
fi

cd "$WT" || { echo "FATAL: cd WT failed"; exit 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT"
export PYTHONDONTWRITEBYTECODE=1
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
export SSL_CERT_FILE="$REQUESTS_CA_BUNDLE"

MG_FILE=$("$VENV/bin/python" -c "import mattergen; print(mattergen.__file__)")
echo "mattergen.__file__=$MG_FILE"
# nfsix0 の gpu ノードでは realpath が ${NFS_MOUNT_LOCAL}/... に解決され、文字列としての $WT と一致しないことがある。
# realpath 同士で比較する（R1/scripts/p1_s1_csv2ds.sbatch と同じ）。
WT_CANON=$(readlink -f "$WT")
MG_CANON=$(readlink -f "$MG_FILE")
echo "WT_CANON=$WT_CANON MG_CANON=$MG_CANON"
case "$MG_CANON" in
  "$WT_CANON"/*) : ;;
  *) echo "FATAL: mattergen.__file__ が WT 配下でない: $MG_FILE (canon=$MG_CANON, WT_canon=$WT_CANON)" >&2; exit 3 ;;
esac

csv-to-dataset \
  --csv-folder "$RUN/data/csv_top" \
  --dataset-name "$DS" \
  --cache-folder "$WT/datasets/cache"
RC=$?
echo "csv-to-dataset rc=$RC"

ls -la "$WT/datasets/cache/$DS/train" "$WT/datasets/cache/$DS/val" "$WT/datasets/cache/$DS/test" 2>&1
for f in surface_role.json surface_energy_J_m2.json; do
  [ -s "$WT/datasets/cache/$DS/train/$f" ] || { echo "AC-A13 FAIL: train/$f が無い"; RC=4; }
done
echo "J-A6_DONE rc=$RC"
exit "$RC"
