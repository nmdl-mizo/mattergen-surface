#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-e1-gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e1_gen_5arms_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e1_gen_5arms_%j.err
# 設計図72（r2）§3-0・§3-1・§3-1b 段E1（本番生成）と段E1b（参考）:
#   E1 : L1〜L4（各 128 件）と U（64 件）の 5 腕を、**1 ジョブの中で逐次**、同一ノード・同一 GPU で、本番 checkpoint（検証ロス最良の epoch=664-loss_val=1.92.ckpt）で生成する。
#   E1b: 続けて同じジョブ（同一ノード・同一 GPU）で、参考の最終 epoch（periodic-epoch=749-step=9750.ckpt）により L1・L4 を各 64 件（batch 64 の 1 バッチ）生成する（EV/gen_e749/{L1,L4}/。単点は e1b_sp.sbatch）。
# checkpoint の選び方: gen_v3.py は model dir の last.ckpt を読む（load_epoch="last" 固定。設計図の許す変更は 2 引数のみなので触らない）。そこで **EV/ckpt_models/e664 と e749 に
#   「config.yaml と checkpoints/last.ckpt（= 目的の ckpt への相対シンボリックリンク）」だけを持つ view の dir** を作り、--ckpt に渡す（実装者判断）。gen_v3.py の resolve_ckpt が
#   last.ckpt がちょうど 1 件・global_step == --expect-step を検査し、gen_meta.json の ckpt.path にはリンクを辿った実体のパス（epoch=664-...ckpt）が残る。CK は書き換えない。
# --expect-step は EV/results/ckpt_meta.json（ckpt_probe.py が ckpt の global_step を読んで確かめた値。e664=8645・e749=9750）から実行時に読む（D21(b)）。違えば gen_v3.py が停止する。
# 生成の直前に仕様カード照合（spec_card.py gate --phase gen）。最終行が `SPEC_CARD: PASS` でなければ生成しない（E1 の前と E1b の前に 1 回ずつ）。
# 同一ノード固定の方法: このスクリプトは 1 つの割り当ての中で全腕を順に回すので、ノード・GPU は自動的に 1 つに固定される（--nodelist は要らない）。
#   途中で落ちて腕単位に再投入するときだけ、先に走った腕と同じノードにするため `--nodelist=<前の腕の node>` を投入側 CLI で渡す（EV/logs/e1_node.txt に node と GPU UUID を記録する）。
#   **GPU14 は使わない**（直 SSH の GPU12〜14 は不可）。tokyo・gpuyx も不可。gpuix（--gres=shard:30 と --time 必須）か gpuxx2（--gres=gpu:1・--time なし）に投入する。
# **partition・gres・time は #SBATCH に書かない**（投入側 CLI）。例:
#   gpuix : ssh nfsix0-in "sbatch --partition=gpuix --gres=shard:30 --time=03:00:00 <このファイル>"（--time は未実測の見積り: wiring 8 件 1 バッチ 約 280 s × 11 バッチ（L 8 + U 1 + E1b 2）= 約 50 分に余裕。実績が付いたら同種実績×1.5 に直す。PRO 3 台は自主上限 2 台まで）
#   gpuxx2: ssh nfsxx-in  "sbatch --partition=gpuxx2 --gres=gpu:1 <このファイル>"
#   前に job_preflight.sh を通す（-H nfsix0-in|nfsxx-in -p gpuix|gpuxx2 -r 30）。
# 前提: EV/results/{targets.json,n_seq.csv,ckpt_meta.json} がある。目標は targets.json から実行時に解決する（焼き込まない）。腕ごとに出力先を分ける（C32）。各腕の前に gen_v3.py が vram_precheck を実行する（§5b(i)）。
# 腕ごとの目印: EV/logs/e1_<arm>_DONE・EV/logs/e1b_<arm>_DONE（中身 rc）。既にあれば停止（再投入禁止）。n_cif>0 の完了マーカ <out>/ALL_DONE は gen_v3.py が runner_guards で書く。
# 各腕の後に samples.csv の N 列が n_seq.csv の先頭 n 件と一致することを確かめる（AC-E1）。1 腕でも失敗したら後続には進まない。
# 環境変数 E1_DRYRUN=1: gen_v3.py --dry-run（モデルを読まない・生成しない。GPU ノードで。仕様カード照合は実行する）。E1B=0: 段 E1b を飛ばす。
set -uo pipefail
NFS=${PROJECT_ROOT}
WT=$NFS/mattergen/.claude/worktrees/bulkfix-cell23
VENV=$NFS/mattergen/.venv
V3=$NFS/fcc-surface/runs/20261001_bulkfix-v3-reflect
SRC=$NFS/fcc-surface/runs/20260929_bulkfix-p2-cell24
EV=$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval
CK=$WT/outputs/Pt_110_gammatop_cell24_v3reflect_seed42
CKPT_E664="${V3_CKPT:-$EV/ckpt_models/e664}"          # 環境変数 V3_CKPT: 配線確認で現行 ckpt の dir に差し替える（本番では使わない）
CKPT_E749="${V3_CKPT_E749:-$EV/ckpt_models/e749}"
PY=$VENV/bin/python
echo "Job started at: $(date)  JobID: ${SLURM_JOB_ID-none}  Node: ${SLURMD_NODENAME-none}  ckpt_e664=$CKPT_E664 ckpt_e749=$CKPT_E749"
cd "$WT" || { echo "FATAL: cd WT failed"; exit 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
MG_FILE=$("$PY" -c "import mattergen; print(mattergen.__file__)")
case "$(readlink -f "$MG_FILE")" in "$(readlink -f "$WT")"/*) : ;; *) echo "FATAL: mattergen.__file__ が WT 配下でない: $MG_FILE" >&2; exit 3 ;; esac
mkdir -p "$EV/logs" "$EV/gen" "$EV/gen_e749"
[ -s "$EV/results/targets.json" ] && [ -s "$EV/results/n_seq.csv" ] && [ -s "$EV/results/ckpt_meta.json" ] || { echo "FATAL: EV/results/{targets.json,n_seq.csv,ckpt_meta.json} が無い" >&2; exit 2; }
DRY=(); [ "${E1_DRYRUN-0}" = "1" ] && DRY=(--dry-run)

# ノードと GPU の記録（全腕が同一 GPU で走った証拠。dry-run では書かない）
if [ "${#DRY[@]}" -eq 0 ]; then
  { echo "job=${SLURM_JOB_ID-none} node=${SLURMD_NODENAME-none} date=$(date -Iseconds)"; echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}"; nvidia-smi -L 2>&1; } >> "$EV/logs/e1_node.txt"
fi

# 目標・step を実行時に解決
read -r T1 T2 T3 T4 EXP664 EXP749 < <("$PY" - "$EV/results/targets.json" "$EV/results/ckpt_meta.json" <<'PYEOF'
import json, sys
t = json.load(open(sys.argv[1])); m = json.load(open(sys.argv[2]))
print(repr(float(t["t_1"])), repr(float(t["t_2"])), repr(float(t["t_3"])), repr(float(t["t_4"])), int(m["e664"]["global_step"]), int(m["e749"]["global_step"]))
PYEOF
)
[ -n "$T1" ] && [ -n "$T4" ] && [ -n "$EXP664" ] && [ -n "$EXP749" ] || { echo "FATAL: 目標・step が解決できない" >&2; exit 2; }
echo "targets: L1=$T1 L2=$T2 L3=$T3 L4=$T4 expect_step e664=$EXP664 e749=$EXP749"
# 現行 ckpt での配線確認（V3_CKPT 差し替え）のときは step を現行モデルの値に合わせる
[ -n "${E1_EXPECT_STEP-}" ] && { EXP664="$E1_EXPECT_STEP"; EXP749="$E1_EXPECT_STEP"; }

spec_card_gate() {  # $1=ログ名
  local SPEC_CARD=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml
  # 廃止レジストリは計算ノード視点のパスで渡す（spec_card.py の既定は統括機視点のマウント先で、計算ノードには無い。1708182 が FileNotFoundError で FAIL した原因）
  SPEC_CARD_DEPRECATIONS="$NFS/docs/deprecations.yaml" /usr/bin/python3 ${PROJECT_ROOT}/bin/spec_card.py gate "$SPEC_CARD" --phase gen --train-config "$CK/config.yaml" | tee "$EV/logs/spec_card_gate_$1.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] && tail -n 1 "$EV/logs/spec_card_gate_$1.log" | grep -q '^SPEC_CARD: PASS$'
}

gen_stage() {  # $1=段名（e1|e1b） $2=腕 $3=目標 $4=件数 $5=gs $6=ckpt dir $7=expect step $8=出力 root
  local STAGE="$1" ARM="$2" TARGET="$3" NS="$4" GS="$5" CKPT="$6" EXP="$7" OUTROOT="$8"
  local DONE="$EV/logs/${STAGE}_${ARM}_DONE"
  if [ -e "$DONE" ] && [ "${#DRY[@]}" -eq 0 ]; then echo "FATAL: $DONE が既にある（再投入禁止）" >&2; return 2; fi
  echo "=== stage=$STAGE arm=$ARM target=$TARGET n=$NS gs=$GS ckpt=$CKPT expect_step=$EXP $(date)"
  "$PY" "$V3/scripts/gen_v3.py" --ckpt "$CKPT" --target-gamma-abs "$TARGET" --n-samples "$NS" --seed 42 --gs "$GS" --batch-size 64 \
    --out "$OUTROOT/$ARM" --expect-step "$EXP" --run "$V3" --src "$SRC" --wt "$WT" --log-prior-sha ${DRY[@]+"${DRY[@]}"}
  local rc=$?
  if [ "$rc" -eq 0 ] && [ "${#DRY[@]}" -eq 0 ]; then
    # AC-E1: この腕の N 列が n_seq.csv の先頭 NS 件と一致
    if ! "$PY" - "$OUTROOT/$ARM/samples.csv" "$EV/results/n_seq.csv" "$NS" <<'PYEOF'
import csv, sys
a = [int(r["N"]) for r in csv.DictReader(open(sys.argv[1]))]
b = [int(r["N"]) for r in csv.DictReader(open(sys.argv[2]))][: int(sys.argv[3])]
ok = (a == b)
print(f"N 列の一致 (samples.csv vs n_seq.csv 先頭 {sys.argv[3]}): {ok}")
sys.exit(0 if ok else 1)
PYEOF
    then rc=7; fi
  fi
  [ "${#DRY[@]}" -eq 0 ] && echo "$rc" > "$DONE"
  echo "stage=$STAGE arm=$ARM rc=$rc $(date)"
  return "$rc"
}

# --- 段E1（本番 checkpoint = epoch 664） ---
spec_card_gate e1 || { echo "FATAL: spec card gate が PASS でない。生成しない" >&2; exit 3; }
for ARM in L1 L2 L3 L4 U; do
  case "$ARM" in
    L1) TARGET=$T1; NS=128; GS=2.0 ;; L2) TARGET=$T2; NS=128; GS=2.0 ;; L3) TARGET=$T3; NS=128; GS=2.0 ;; L4) TARGET=$T4; NS=128; GS=2.0 ;;
    U)  TARGET=$T2; NS=64;  GS=0.0 ;;   # U: γ 条件を外し role は保つ（gs 0.0。target は条件として使われない）
  esac
  gen_stage e1 "$ARM" "$TARGET" "$NS" "$GS" "$CKPT_E664" "$EXP664" "$EV/gen" || { rc=$?; echo "FATAL: arm=$ARM が rc=$rc。後続には進まない" >&2; exit "$rc"; }
done
[ "${#DRY[@]}" -eq 0 ] && echo 0 > "$EV/logs/e1_all_DONE"

# --- 段E1b（参考: 最終 epoch 749。L1・L4 各 64 件。記述のみ） ---
if [ "${E1B-1}" = "1" ]; then
  spec_card_gate e1b || { echo "FATAL: spec card gate が PASS でない。E1b を生成しない" >&2; exit 3; }
  gen_stage e1b L1 "$T1" 64 2.0 "$CKPT_E749" "$EXP749" "$EV/gen_e749" || { rc=$?; echo "FATAL: E1b L1 が rc=$rc" >&2; exit "$rc"; }
  gen_stage e1b L4 "$T4" 64 2.0 "$CKPT_E749" "$EXP749" "$EV/gen_e749" || { rc=$?; echo "FATAL: E1b L4 が rc=$rc" >&2; exit "$rc"; }
fi
echo "E1_GEN_5ARMS_DONE rc=0 $(date)"
