#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=g99-nseq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20000M
# 設計図99 §3-A 1.（A-nseq）・§3-B 4.（B-nseq）: seed の N 列だけを作る予行（gen_v3.py --dry-run --n-seq-out）。
# 生成はしない・モデルを読まない。ただし gen_v3.py は mattergen を import するので、CPU ノード（ix14-23。torch_scatter が GLIBC_2.32 を要する）では動かない
#   （E_/logs/e1_nseq_dryrun_722215.err で実測済み）。そこで gpuix の GPU ノードに最小の shard で投入する（投入側 CLI: --partition=gpuix --gres=shard:1 --time=00:20:00）。
# 環境変数（すべて必須。既定値に落とさない・C1）:
#   G_ROOT        サブ run のルート（gen_s43 など）。出力: $G_ROOT/n_seq.csv（128 行）、$G_ROOT/n_seq_64.csv（U の 64 行の予行）
#   G_SEED        43|44|42
#   G_CKPT        --ckpt に渡す model dir（dry-run では解決されない。引数が必須なので渡す）
#   G_EXPECT_STEP --expect-step（dry-run では使われない）
#   G_TAG         ログ名の目印
#   G_TRAIN_CONFIG・G_SPEC_MODE  仕様カード照合（g_gen.sbatch と同じ呼び方と規則。dry-run でも job_preflight の spec-card 検査（MISSING_GATE）に合わせて入れた）
# 任意: G_TRAIN_SEED  seedonly の学習 seed（既定 43。設計図101: m44 は 44）。
# 任意: G_REF_NSEQ  一致を検査する参照 n_seq.csv（seed 42 のとき E_ の n_seq.csv。AC-6）。指定があれば cmp が一致しなければ rc=7。
# 検査: n_seq.csv が 128 行（ヘッダ除く）、n_seq_64.csv が n_seq.csv の先頭 64 行と一致（U の N が L の先頭 64 と同じ。E_ §3-0 と同じ検査）。
# 完了マーカ: $RUN/logs/nseq_${G_TAG}_DONE（中身 rc）。既にあれば停止（再投入禁止）。
set -uo pipefail
NFS=${PROJECT_ROOT}
WT=$NFS/mattergen/.claude/worktrees/bulkfix-cell23
VENV=$NFS/mattergen/.venv
V3=$NFS/fcc-surface/runs/20261001_bulkfix-v3-reflect
SRC=$NFS/fcc-surface/runs/20260929_bulkfix-p2-cell24
RUN=$NFS/fcc-surface/runs/20261026_bulkfix-v3-robustness
. "$RUN/scripts/spec_seed_match.sh" || { echo "FATAL: $RUN/scripts/spec_seed_match.sh を読めない" >&2; exit 2; }   # 設計図101 §3-C: seedonly 照合は1本の関数（g_gen.sbatch と共通）
: "${G_ROOT:?G_ROOT 未設定}" "${G_SEED:?G_SEED 未設定}" "${G_CKPT:?G_CKPT 未設定}" "${G_EXPECT_STEP:?G_EXPECT_STEP 未設定}" "${G_TAG:?G_TAG 未設定}" "${G_TRAIN_CONFIG:?}" "${G_SPEC_MODE:?}"
case "$G_SPEC_MODE" in strict|seedonly) : ;; *) echo "FATAL: G_SPEC_MODE は strict|seedonly: $G_SPEC_MODE" >&2; exit 2 ;; esac
case "$G_ROOT" in "$RUN"/*) : ;; *) echo "FATAL: G_ROOT が RUN 配下でない: $G_ROOT" >&2; exit 2 ;; esac
DONE="$RUN/logs/nseq_${G_TAG}_DONE"
echo "Job started at: $(date)  JobID: ${SLURM_JOB_ID-none}  Node: ${SLURMD_NODENAME-none}  root=$G_ROOT seed=$G_SEED"
[ -e "$DONE" ] && { echo "FATAL: $DONE が既にある（再投入禁止）" >&2; exit 2; }
[ -e "$G_ROOT/n_seq.csv" ] && { echo "FATAL: $G_ROOT/n_seq.csv が既に存在（上書き禁止）" >&2; exit 2; }
cd "$WT" || { echo "FATAL: cd WT failed"; exit 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
PY=$VENV/bin/python
MG_FILE=$("$PY" -c "import mattergen; print(mattergen.__file__)")
case "$(readlink -f "$MG_FILE")" in "$(readlink -f "$WT")"/*) : ;; *) echo "FATAL: mattergen.__file__ が WT 配下でない: $MG_FILE" >&2; exit 3 ;; esac
mkdir -p "$G_ROOT" "$RUN/logs"
# --- 仕様カード照合（g_gen.sbatch と同じ。strict は PASS 必須、seedonly は不一致が seed(42→G_TRAIN_SEED、既定 43) の 1 件だけのときに限り通す。照合は spec_seed_match.sh）---
SPEC_CARD=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml
SPEC_LOG="$RUN/logs/spec_card_gate_nseq_${G_TAG}.log"
SPEC_CARD_DEPRECATIONS="$NFS/docs/deprecations.yaml" /usr/bin/python3 ${PROJECT_ROOT}/bin/spec_card.py gate "$SPEC_CARD" --phase gen --train-config "$G_TRAIN_CONFIG" | tee "$SPEC_LOG"
last=$(tail -n 1 "$SPEC_LOG")
if [ "$G_SPEC_MODE" = "strict" ]; then
  [ "$last" = "SPEC_CARD: PASS" ] || { echo "FATAL: spec card gate が PASS でない（strict）: $last" >&2; echo 3 > "$DONE"; exit 3; }
else
  spec_seed_match "$SPEC_LOG" || { echo "FATAL: seedonly: 不一致が seed(42→${G_TRAIN_SEED:-43}) の 1 件だけでない（NG 行数=${SPEC_SEED_NG-?}）: $last" >&2; echo 3 > "$DONE"; exit 3; }
  echo "SPEC_CARD seedonly OK"
fi
rc_all=0
for spec in "128 $G_ROOT/n_seq.csv" "64 $G_ROOT/n_seq_64.csv"; do
  set -- $spec
  "$PY" "$V3/scripts/gen_v3.py" --ckpt "$G_CKPT" --target-gamma-abs 2.0 --n-samples "$1" --seed "$G_SEED" --gs 2.0 --batch-size 64 \
    --out "$G_ROOT/.nseq_dryrun_out_$1" --expect-step "$G_EXPECT_STEP" --run "$V3" --src "$SRC" --wt "$WT" --dry-run --n-seq-out "$2" 2>&1 \
    | grep -v "Warning\|warn\|import torch_geometric"
  r=${PIPESTATUS[0]}; echo "rc=$r (n=$1 seed=$G_SEED -> $2)"; [ "$r" -eq 0 ] || rc_all=1
done
if [ "$rc_all" -eq 0 ]; then
  n128=$(( $(grep -c . "$G_ROOT/n_seq.csv") - 1 )); n64=$(( $(grep -c . "$G_ROOT/n_seq_64.csv") - 1 ))
  echo "n_seq.csv 行数(ヘッダ除く)=$n128  n_seq_64.csv 行数=$n64"
  [ "$n128" -eq 128 ] && [ "$n64" -eq 64 ] || { echo "FATAL: 行数が 128/64 でない" >&2; rc_all=1; }
  if head -n 65 "$G_ROOT/n_seq.csv" | cmp -s - "$G_ROOT/n_seq_64.csv"; then echo "U64==L先頭64: MATCH"; else echo "U64==L先頭64: MISMATCH" >&2; rc_all=1; fi
  if [ -n "${G_REF_NSEQ-}" ]; then
    if cmp -s "$G_ROOT/n_seq.csv" "$G_REF_NSEQ"; then echo "REF 一致: $G_REF_NSEQ と n_seq.csv は同一（128/128）"; else echo "FATAL: REF と不一致: $G_REF_NSEQ" >&2; rc_all=7; fi
  fi
fi
echo "$rc_all" > "$DONE"
echo "A_NSEQ_DONE rc=$rc_all $(date)"
exit "$rc_all"
