#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-priorsha
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e1_priorsha_wiring_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e1_priorsha_wiring_%j.err
# 設計図72 §3-1・AC-E1（前段）・AC-E2（後段）の実装確認（GPU の短いジョブ。実装者の追加の配線確認で、本番生成ではない）。
#  (1) gen_v3.py --dry-run --n-seq-out: seed 42 の N 列 128 件 -> EV/results/n_seq.csv、64 件 -> EV/tmp/n_seq_64.csv（U の 64 件が L の先頭 64 件と一致するか、§3-0）。
#      CPU（nfsix0 の ix14-23）では mattergen の torch_scatter が GLIBC_2.32 を要し import できない（2026-10-02 job 722215 で実測）ので GPU ノードで走らせる。
#  (2) AC-E2 後段: 学習中の CK ではなく現行 ckpt OLDCKPT（Pt_110_gamma_cell24_bulkfix_fullft_seed42）で --wiring-test-only を 3 回、同一 seed・同一引数・同一ジョブ（同一ノード）:
#        plain1（--log-prior-sha なし）・sha1（あり）・plain2（なし）・sha2（あり）。各 8 件。
#      sha1/sha2 と plain1/plain2 の CIF が一致するか（AC-E2）。GPU の非決定性で plain1 と plain2 が既に一致しない可能性があるので、plain1 vs plain2 も比べて基準線にする。
#      prior_sha.csv の行数・重複、sha1 と sha2 で prior_sha が同じか（= prior の乱数列が再現するか。AC-E1 の「prior sha の一致」の前提）も見る。
# 出力は EV/tmp/wiring_test/（成果物ではない）。環境は V3/scripts/gen_v3_run.sbatch・wiring_test_gen.sbatch と同じ。
# **partition・gres・time は #SBATCH に書かない**（投入側 CLI。gpuix: --gres=shard:30 と --time=00:40:00（D3。wiring_test_gen 6 件 4:12 の実績 × 3 回 + 余裕）／
#  gpuxx2: --gres=gpu:1・--time なし。tokyo・gpuyx には投入しない）。
set -uo pipefail
NFS=${PROJECT_ROOT}
WT=$NFS/mattergen/.claude/worktrees/bulkfix-cell23
VENV=$NFS/mattergen/.venv
V3=$NFS/fcc-surface/runs/20261001_bulkfix-v3-reflect
SRC=$NFS/fcc-surface/runs/20260929_bulkfix-p2-cell24
EV=$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval
OLDCKPT=$WT/outputs/Pt_110_gamma_cell24_bulkfix_fullft_seed42
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
cd "$WT" || exit 3
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
MG_FILE=$("$VENV/bin/python" -c "import mattergen; print(mattergen.__file__)")
case "$(readlink -f "$MG_FILE")" in "$(readlink -f "$WT")"/*) : ;; *) echo "FATAL: mattergen.__file__ が WT 配下でない: $MG_FILE" >&2; exit 3 ;; esac
mkdir -p "$EV/results" "$EV/tmp/wiring_test" "$EV/logs"
rc_all=0

echo "=== (1) --n-seq-out の dry-run"
for spec in "128 $EV/results/n_seq.csv" "64 $EV/tmp/n_seq_64.csv"; do
  set -- $spec
  "$VENV/bin/python" "$V3/scripts/gen_v3.py" --ckpt "$OLDCKPT" --target-gamma-abs 2.0 --n-samples "$1" --seed 42 --gs 2.0 --batch-size 64 \
    --out "$EV/tmp/nseq_dryrun_out_$1" --expect-step 11250 --run "$V3" --src "$SRC" --wt "$WT" --dry-run --n-seq-out "$2" 2>&1 | grep -v "Warning\|warn\|import torch_geometric"
  r=${PIPESTATUS[0]}; echo "rc=$r (n=$1 -> $2)"; [ "$r" -eq 0 ] || rc_all=1
done
if [ -s "$EV/results/n_seq.csv" ] && [ -s "$EV/tmp/n_seq_64.csv" ]; then
  echo "n_seq.csv 行数(ヘッダ除く)=$(($(grep -c . "$EV/results/n_seq.csv") - 1))  n_seq_64.csv 行数=$(($(grep -c . "$EV/tmp/n_seq_64.csv") - 1))"
  if head -n 65 "$EV/results/n_seq.csv" | cmp -s - "$EV/tmp/n_seq_64.csv"; then echo "U64==L先頭64: MATCH"; else echo "U64==L先頭64: MISMATCH"; rc_all=1; fi
else
  echo "FATAL: n_seq.csv が出来ていない"; rc_all=1
fi

echo "=== (2) AC-E2 後段: wiring-test 4 回（plain1 / sha1 / plain2 / sha2）各 8 件"
run_gen() {  # $1=ラベル $2...=追加引数
  local label="$1"; shift
  "$VENV/bin/python" "$V3/scripts/gen_v3.py" --ckpt "$OLDCKPT" --target-gamma-abs 2.08 --n-samples 8 --seed 42 --gs 2.0 --batch-size 8 \
    --out "$EV/tmp/wiring_test/$label" --expect-step 11250 --run "$V3" --src "$SRC" --wt "$WT" --vram-min-gib 10 --wiring-test-only "$@" 2>&1 \
    | grep -v "Warning\|warn\|import torch_geometric"
  local r=${PIPESTATUS[0]}; echo "gen $label rc=$r"; return $r
}
run_gen plain1 || rc_all=1
run_gen sha1 --log-prior-sha || rc_all=1
run_gen plain2 || rc_all=1
run_gen sha2 --log-prior-sha || rc_all=1
for p in plain1 sha1 plain2 sha2; do echo "n_cif($p)=$(ls "$EV/tmp/wiring_test/$p"/gen_*.cif 2>/dev/null | wc -l)"; done
echo "--- cmp: CIF 8 件ずつ（sha256 の一致を数える）"
for pair in "plain1 sha1" "plain1 sha2" "plain2 sha1" "plain2 sha2" "plain1 plain2" "sha1 sha2"; do
  set -- $pair
  n_same=0
  for i in 0 1 2 3 4 5 6 7; do
    a=$(sha256sum "$EV/tmp/wiring_test/$1/gen_$i.cif" 2>/dev/null | cut -d' ' -f1); b=$(sha256sum "$EV/tmp/wiring_test/$2/gen_$i.cif" 2>/dev/null | cut -d' ' -f1)
    [ -n "$a" ] && [ "$a" = "$b" ] && n_same=$((n_same + 1))
  done
  echo "CIF 一致 $1 vs $2: $n_same/8"
done
echo "--- prior_sha.csv（--log-prior-sha 実行のみ。plain は書かない）"
ls "$EV/tmp/wiring_test/sha1/prior_sha.csv" "$EV/tmp/wiring_test/sha2/prior_sha.csv" "$EV/tmp/wiring_test/plain1/prior_sha.csv" 2>&1 | head -3
if [ -s "$EV/tmp/wiring_test/sha1/prior_sha.csv" ]; then
  cut -c1-90 "$EV/tmp/wiring_test/sha1/prior_sha.csv"
  echo "distinct sha(sha1)=$(tail -n +2 "$EV/tmp/wiring_test/sha1/prior_sha.csv" | cut -d, -f3 | sort -u | wc -l)/8"
  if cmp -s "$EV/tmp/wiring_test/sha1/prior_sha.csv" "$EV/tmp/wiring_test/sha2/prior_sha.csv"; then echo "prior_sha.csv sha1 vs sha2: MATCH（prior は再現する）"; else echo "prior_sha.csv sha1 vs sha2: DIFFER"; fi
fi
echo "E1_PRIORSHA_WIRING_DONE rc=$rc_all $(date)"
exit $rc_all
