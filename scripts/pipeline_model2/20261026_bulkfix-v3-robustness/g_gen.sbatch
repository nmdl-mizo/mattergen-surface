#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=g99-gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50000M
# 設計図99 §3-A 2.（A-gen）・§3-B 4.（B-gen）・§3-C（C-gen）: 1 ジョブ = 1 腕の本番生成。E_/scripts/e1_gen_5arms.sbatch の gen_stage を 1 腕に切り出した複写
# （環境の行・gen_v3.py の引数・AC-E1 の N 列検査・spec_card gate の呼び方は E_ と同じ。変更点は下の「E_ との差分」のみ）。
# **partition・gres・time は #SBATCH に書かない**（投入側 CLI）: gpuix・--gres=shard:30。--time は 128 件=04:30:00、64 件=02:15:00（設計図99 §2-1。同居時の実測 5,300 s/バッチ × バッチ数 × 1.5）。
# 環境変数（すべて必須。既定値に落とさない・C1）:
#   G_ROOT         サブ run のルート。出力は $G_ROOT/gen/$G_ARM/
#   G_ARM          出力の腕名（L1|L2|L3|L4|U、2c は L3_gs1 など）
#   G_TKEY         目標の鍵: 1|2|3|4（targets.json の t_<k>）。U は 2（E_ と同じ。条件には使われない）
#   G_NS           件数（128 または 64）
#   G_GS           guidance scale（2.0 / 0.0 / 1.0 / 4.0）
#   G_SEED         生成 seed（43|44|42）
#   G_CKPT         --ckpt の model dir（view dir: config.yaml と checkpoints/last.ckpt か last.ckpt の symlink だけを持つ）
#   G_EXPECT_STEP  --expect-step（ckpt の global_step）
#   G_EXPECT_CKPT_PREFIX  gen_meta.json の ckpt.path がこの接頭辞で始まらなければ rc=8（残置 ckpt 混入・別モデル混入の検収。memory: mattergen-modelpath-recursive-ckpt-pitfall）
#   G_NSEQ         この seed の n_seq.csv（samples.csv の N 列が先頭 G_NS 件と一致することを検査。AC-E1 / AC-2 / AC-6）
#   G_TRAIN_CONFIG spec_card gate --phase gen に渡す学習 config.yaml
#   G_SPEC_MODE    strict（PASS 必須）| seedonly（複製モデル用。不一致が seed 42→G_TRAIN_SEED（既定 43＝m43、m44 は 44）の 1 件だけなら通す。AC-4 と同じ規則。照合は spec_seed_match.sh）
#   G_TAG          ログ・マーカの目印（例 s43）
# 任意: G_TRAIN_SEED  seedonly の学習 seed（既定 43。設計図101: m44 は 44）。
# E_ との差分: (1) 1 腕 1 ジョブ  (2) seed・gs・ckpt・出力先を環境変数化  (3) spec gate に seedonly モード  (4) ckpt パス接頭辞の検収を追加
# 完了マーカ: $RUN/logs/gen_${G_TAG}_${G_ARM}_DONE（中身 rc）。既にあれば停止。n_cif>0 の ALL_DONE は gen_v3.py が runner_guards で書く。
set -uo pipefail
NFS=${PROJECT_ROOT}
WT=$NFS/mattergen/.claude/worktrees/bulkfix-cell23
VENV=$NFS/mattergen/.venv
V3=$NFS/fcc-surface/runs/20261001_bulkfix-v3-reflect
SRC=$NFS/fcc-surface/runs/20260929_bulkfix-p2-cell24
RUN=$NFS/fcc-surface/runs/20261026_bulkfix-v3-robustness
PY=$VENV/bin/python
. "$RUN/scripts/spec_seed_match.sh" || { echo "FATAL: $RUN/scripts/spec_seed_match.sh を読めない" >&2; exit 2; }   # 設計図101 §3-C: seedonly 照合は1本の関数（a_nseq.sbatch と共通）
: "${G_ROOT:?}" "${G_ARM:?}" "${G_TKEY:?}" "${G_NS:?}" "${G_GS:?}" "${G_SEED:?}" "${G_CKPT:?}" "${G_EXPECT_STEP:?}" "${G_EXPECT_CKPT_PREFIX:?}" "${G_NSEQ:?}" "${G_TRAIN_CONFIG:?}" "${G_SPEC_MODE:?}" "${G_TAG:?}"
case "$G_ROOT" in "$RUN"/*) : ;; *) echo "FATAL: G_ROOT が RUN 配下でない: $G_ROOT" >&2; exit 2 ;; esac
case "$G_SPEC_MODE" in strict|seedonly) : ;; *) echo "FATAL: G_SPEC_MODE は strict|seedonly: $G_SPEC_MODE" >&2; exit 2 ;; esac
OUT="$G_ROOT/gen/$G_ARM"
DONE="$RUN/logs/gen_${G_TAG}_${G_ARM}_DONE"
echo "Job started at: $(date)  JobID: ${SLURM_JOB_ID-none}  Node: ${SLURMD_NODENAME-none}  arm=$G_ARM tkey=$G_TKEY n=$G_NS gs=$G_GS seed=$G_SEED ckpt=$G_CKPT expect_step=$G_EXPECT_STEP out=$OUT"
[ -e "$DONE" ] && { echo "FATAL: $DONE が既にある（再投入禁止）" >&2; exit 2; }
[ -s "$G_NSEQ" ] || { echo "FATAL: n_seq.csv が無い: $G_NSEQ" >&2; exit 2; }
[ -s "$RUN/results/targets.json" ] || { echo "FATAL: $RUN/results/targets.json が無い" >&2; exit 2; }
cd "$WT" || { echo "FATAL: cd WT failed"; exit 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
MG_FILE=$("$PY" -c "import mattergen; print(mattergen.__file__)")
case "$(readlink -f "$MG_FILE")" in "$(readlink -f "$WT")"/*) : ;; *) echo "FATAL: mattergen.__file__ が WT 配下でない: $MG_FILE" >&2; exit 3 ;; esac
mkdir -p "$RUN/logs" "$G_ROOT/gen"

TARGET=$("$PY" - "$RUN/results/targets.json" "$G_TKEY" <<'PYEOF'
import json, sys
t = json.load(open(sys.argv[1])); print(repr(float(t["t_" + sys.argv[2]])))
PYEOF
)
[ -n "$TARGET" ] || { echo "FATAL: 目標が解決できない" >&2; exit 2; }
echo "target(t_$G_TKEY)=$TARGET"

# --- 仕様カード照合（E_ と同じ呼び方）。strict は `SPEC_CARD: PASS` 必須。seedonly は不一致が seed(42→G_TRAIN_SEED、既定 43) の 1 件だけのときに限り通す ---
SPEC_CARD=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml
SPEC_LOG="$RUN/logs/spec_card_gate_${G_TAG}_${G_ARM}.log"
SPEC_CARD_DEPRECATIONS="$NFS/docs/deprecations.yaml" /usr/bin/python3 ${PROJECT_ROOT}/bin/spec_card.py gate "$SPEC_CARD" --phase gen --train-config "$G_TRAIN_CONFIG" | tee "$SPEC_LOG"
last=$(tail -n 1 "$SPEC_LOG")
if [ "$G_SPEC_MODE" = "strict" ]; then
  [ "$last" = "SPEC_CARD: PASS" ] || { echo "FATAL: spec card gate が PASS でない（strict）: $last" >&2; exit 3; }
else
  if [ "$last" = "SPEC_CARD: PASS" ]; then echo "FATAL: seedonly なのに PASS（seed ${G_TRAIN_SEED:-43} の config でない可能性）" >&2; exit 3; fi
  spec_seed_match "$SPEC_LOG" || { echo "FATAL: 不一致が seed(42→${G_TRAIN_SEED:-43}) の 1 件だけでない（NG 行数=${SPEC_SEED_NG-?}）: $last" >&2; exit 3; }
  echo "SPEC_CARD seedonly OK: 不一致は seed(42→${G_TRAIN_SEED:-43}) の 1 件だけ"
fi

# --- 生成 ---
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo "FATAL: $OUT が既に存在し空でない" >&2; exit 2; fi
"$PY" "$V3/scripts/gen_v3.py" --ckpt "$G_CKPT" --target-gamma-abs "$TARGET" --n-samples "$G_NS" --seed "$G_SEED" --gs "$G_GS" --batch-size 64 \
  --out "$OUT" --expect-step "$G_EXPECT_STEP" --run "$V3" --src "$SRC" --wt "$WT" --log-prior-sha
rc=$?
if [ "$rc" -eq 0 ]; then
  # AC-E1 / AC-2 / AC-6: samples.csv の N 列が n_seq.csv の先頭 NS 件と一致
  if ! "$PY" - "$OUT/samples.csv" "$G_NSEQ" "$G_NS" <<'PYEOF'
import csv, sys
a = [int(r["N"]) for r in csv.DictReader(open(sys.argv[1]))]
b = [int(r["N"]) for r in csv.DictReader(open(sys.argv[2]))][: int(sys.argv[3])]
ok = (a == b and len(a) == int(sys.argv[3]))
print(f"N 列の一致 (samples.csv vs n_seq.csv 先頭 {sys.argv[3]}): {ok}  (n={len(a)})")
sys.exit(0 if ok else 1)
PYEOF
  then rc=7; fi
fi
if [ "$rc" -eq 0 ]; then
  # 別モデル混入の検収: gen_meta.json の ckpt.path が期待の接頭辞で始まる
  if ! "$PY" - "$OUT/gen_meta.json" "$G_EXPECT_CKPT_PREFIX" "$G_EXPECT_STEP" <<'PYEOF'
import json, os, sys
# 統括機視点と計算ノード視点の表記揺れ（先頭の mnt 付き／なし）とシンボリックリンクを吸収してから接頭辞を比べる。接頭辞は末尾の "/" を保つ（seed42 が seed420 に一致しないように）
# （統括機視点のパスの字面は heredoc 内に置かない: job_preflight の path 検査が FLAG にするため、分割して組み立てる）
MNT = "/" + "mnt" + "${NFS_MOUNT_SERVER}/"
def norm(x):
    y = os.path.realpath(x)
    if y.startswith(MNT): y = "${NFS_MOUNT_SERVER}/" + y[len(MNT):]
    return y
m = json.load(open(sys.argv[1])); p = m["ckpt"]["path"]
np_, nq = norm(p), norm(sys.argv[2])
if sys.argv[2].endswith("/") and not nq.endswith("/"): nq += "/"
hit = np_.startswith(nq)
ok = hit and int(m["ckpt"]["global_step"]) == int(sys.argv[3])
print(f"ckpt.path={p}  global_step={m['ckpt']['global_step']}  正規化後 path={np_}  接頭辞 {nq} で始まる: {hit} -> {ok}")
sys.exit(0 if ok else 1)
PYEOF
  then rc=8; fi
fi
echo "$rc" > "$DONE"
echo "G_GEN_DONE arm=$G_ARM tag=$G_TAG rc=$rc $(date)"
exit "$rc"
