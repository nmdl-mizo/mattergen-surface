#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=w-wait-gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/logs/w_wait_gen_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/logs/w_wait_gen_%j.err
# 設計図104: 別クラスタ（nfsxx-in の gpuxx）で走る g_gen.sbatch の腕ごとの完了を、NFS 上の印で待つ待ち合わせジョブ。
# nfsix0-in 側の後段（relax・sp）の afterok をこのジョブに張る（クラスタ間の afterok は張れないため）。成功（exit 0）のときだけ後段が進む。
# 投入: nfsix0-in の CPU パーティション（-p ix14-23）、--time は付けない。環境変数 W_* は投入側で渡す（--export=ALL）。
# 環境変数（W_TAG・W_ARM は必須。欠けたら exit 2）:
#   W_TAG      g_gen.sbatch の G_TAG（例 m44）
#   W_ARM      L1 | L2 | L3 | L4 | U（それ以外は exit 2）
#   W_MAX_SEC  待つ上限秒（既定 36000。超えたら W_WAIT_TIMEOUT・exit 1）
#   W_POLL     ポーリング間隔秒（既定 300）
#   W_RUN      RUN の場所（既定は本物の RUN。witness 用に上書きする）
# 判定: $W_RUN/logs/gen_<TAG>_<ARM>_DONE（g_gen.sbatch が rc を1行で書く）が現れたら、
#   中身が 0 かつ $W_RUN/gen_<TAG>/gen/<ARM>/ALL_DONE が実在し gen_*.cif が1件以上 → W_WAIT_OK（exit 0）。それ以外 → W_WAIT_FAIL（exit 1）。
# exit: 0=W_WAIT_OK / 1=W_WAIT_FAIL または W_WAIT_TIMEOUT / 2=入力不備
set -uo pipefail
RUN="${W_RUN:-${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness}"
for v in W_TAG W_ARM; do [ -n "${!v-}" ] || { echo "FATAL: $v が無い（必須。exit 2）" >&2; exit 2; }; done
W_MAX_SEC="${W_MAX_SEC:-36000}"; W_POLL="${W_POLL:-300}"
case "$W_ARM" in L1|L2|L3|L4|U) : ;; *) echo "FATAL: W_ARM='$W_ARM' は L1|L2|L3|L4|U のみ" >&2; exit 2 ;; esac
for v in W_MAX_SEC W_POLL; do
  case "${!v}" in ''|*[!0-9]*) echo "FATAL: $v='${!v}' が非負整数でない" >&2; exit 2 ;; esac
done
[ "$W_POLL" -ge 1 ] || { echo "FATAL: W_POLL>=1" >&2; exit 2; }
D="$RUN/logs/gen_${W_TAG}_${W_ARM}_DONE"; G="$RUN/gen_${W_TAG}/gen/${W_ARM}"; AD="$G/ALL_DONE"
echo "w_wait_gen started $(date) job=${SLURM_JOB_ID-none} node=$(hostname) tag=$W_TAG arm=$W_ARM max=$W_MAX_SEC poll=$W_POLL RUN=$RUN D=$D G=$G"
t0=$(date +%s)
while :; do
  if [ -e "$D" ]; then
    rc=$(head -1 "$D" 2>/dev/null | tr -d '[:space:]' || true)
    if [ -z "$rc" ]; then
      echo "DONE は在るが中身が空（書込み途中の可能性）。次のポーリングで再読"
    else
      ALL=0; [ -e "$AD" ] && ALL=1
      n=$(find "$G" -maxdepth 1 -name 'gen_*.cif' 2>/dev/null | grep -c . || true)   # 0 件でも n=0 を返す（grep -c は 0 件で rc=1）
      if [ "$rc" = "0" ] && [ "$ALL" = 1 ] && [ "$n" -gt 0 ]; then
        echo "W_WAIT_OK tag=$W_TAG arm=$W_ARM rc=$rc all_done=$ALL n_cif=$n"; exit 0
      fi
      echo "W_WAIT_FAIL tag=$W_TAG arm=$W_ARM rc=$rc all_done=$ALL n_cif=$n"; exit 1
    fi
  fi
  if [ $(( $(date +%s) - t0 )) -gt "$W_MAX_SEC" ]; then
    echo "W_WAIT_TIMEOUT tag=$W_TAG arm=$W_ARM (${W_MAX_SEC}s 待っても DONE が現れない)"; exit 1
  fi
  sleep "$W_POLL"
done
