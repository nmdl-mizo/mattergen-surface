#!/bin/bash
# submit_d105.sh — 設計図105 §3-2・§4 の投入スクリプト（統括機で実行。計算はしない。sbatch は ssh 経由）。R99/scripts/submit_chain.sh の submit() を転用。
# 連鎖（seed 45〜54 の 10 本 × 腕 L3・L4・U、各 128 件）:
#   gen(30 ジョブ) → [gpuxx の gen だけ: 待ち合わせ w_wait_gen(ix14-23)] → relax(腕ごと array 0-3, 30 本) / sp(seed ごと 10 本) → agg(array 0-9) → gate
#   生成: L3=G_TKEY 3・gs 2.0、L4=G_TKEY 4・gs 2.0、U=G_TKEY 2・gs 0.0（条件に使われない）。G_NS=128・G_NSEQ=gen_s<seed>/n_seq.csv（U も先頭 128 行。C29 R4）・G_SPEC_MODE=strict。
#         ckpt は R99 の s43・s44 と同じ v3 epoch 664（EV/ckpt_models/e664、global_step 8645、接頭辞 …_seed42/）。
#   gpuix の gen: -p gpuix --gres=shard:30 --time 04:30:00（nfsix0-in）。gpuxx の gen: -p gpuxx --gres=gpu:1、--time なし（nfsxx-in。クラスタ間の afterok は張れないので待ち合わせ経由）。
#   relax(shard:23, 00:30:00, array 0-3)・sp(shard:10, 00:30:00)・agg/gate(ix14-23 の CPU) は nfsix0-in。gpuix への sbatch には --exclude=gpu6,gpu10（nvidia-smi rc=18）を preflight の EXCLUDE と和集合で付ける。
# 使い方:
#   DRY_RUN=1 submit_d105.sh [--gpuxx-seeds none|all|50,51,...] [--allow-flag]     sbatch を echo するだけ（ssh しない。preflight もしない。D105_PREFLIGHT_IN_DRY=1 で preflight だけ実行）
#   submit_d105.sh --gpuxx-seeds 50,51,52,53,54 [--allow-flag]                       本投入（ジョブ 1 本ごとに preflight 必須。PASS 以外は停止）
#   --gpuxx-seeds   その seed の 3 腕の gen を gpuxx へ（既定 none＝全部 gpuix）。--exclude 追加のノード（gpuix のみ）。--allow-flag: R99 submit_chain.sh と同じ許可 FLAG（空きなし・card_not_found）のみ通す。
# 本投入の前提（機構で検査）: logs/d105_freeze.txt（AC-8）、d105_seed_check.py PASS、カード validate と content_sha256 接頭辞、gen_s<seed>/n_seq.csv、既存の gen/ ・DONE が無いこと。
# 出力: 標準出力と logs/submit_d105_<日時>[_dry].tsv。
set -uo pipefail
RUN=${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm      # 統括機視点
RUNC=${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm         # 計算ノード視点
E_C=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval              # 評価 run（読み取りのみ）
WTC=${PROJECT_ROOT}/mattergen/.claude/worktrees/bulkfix-cell23
PF=${PROJECT_ROOT}/bin/job_preflight.sh
DRY="${DRY_RUN:-0}"
GPUXX_SEEDS="none" ALLOW_FLAG=0 EXTRA_EXCL="gpu6,gpu10"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --gpuxx-seeds) GPUXX_SEEDS="${2:?}"; shift 2 ;;
    --allow-flag) ALLOW_FLAG=1; shift ;;
    --exclude) EXTRA_EXCL="${EXTRA_EXCL},${2:?}"; shift 2 ;;
    --dry) DRY=1; shift ;;
    *) echo "FATAL: 未知の引数 $1" >&2; exit 2 ;;
  esac
done
case "$DRY" in 0|1) : ;; *) echo "FATAL: DRY_RUN は 0|1: $DRY" >&2; exit 2 ;; esac
SEEDS=(45 46 47 48 49 50 51 52 53 54)
ARMS=(L3 L4 U)
declare -A ONXX
case "$GPUXX_SEEDS" in
  none) : ;;
  all) for s in "${SEEDS[@]}"; do ONXX[$s]=1; done ;;
  *) IFS=, read -ra _xs <<< "$GPUXX_SEEDS"; for s in "${_xs[@]}"; do
       [[ " ${SEEDS[*]} " == *" $s "* ]] || { echo "FATAL: --gpuxx-seeds に 45〜54 以外: $s" >&2; exit 2; }; ONXX[$s]=1; done ;;
esac

# ---- 前提の検査（本投入のみ FATAL。dry は警告）----
pre_fail() { if [ "$DRY" = 1 ]; then echo "(dry) 警告: $1" >&2; else echo "FATAL: $1" >&2; exit 2; fi; }
CARD=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml
/usr/bin/python3 -I ${PROJECT_ROOT}/bin/spec_card.py validate "$CARD" > /dev/null || pre_fail "spec_card validate が失敗"
grep -q 'content_sha256: d282a08f20bd' "$CARD" || pre_fail "カードの content_sha256 が d282a08f20bd で始まらない（R99 の s43・s44・m44 と同じカードでない）"
FRZ="$RUN/logs/d105_freeze.txt"
{ [ -s "$FRZ" ] && grep -q '^design_sha256=' "$FRZ" && grep -q '^v105_gate_sha256=' "$FRZ" && grep -q '^witness_result=PASS' "$FRZ"; } || pre_fail "freeze 記録 $FRZ が無い／不完全（AC-8: design_sha256・v105_gate_sha256・witness_result=PASS が要る）"
if [ -s "$FRZ" ]; then
  want=$(awk -F= '/^v105_gate_sha256=/{print $2}' "$FRZ"); have=$(sha256sum "$RUN/scripts/v105_gate.py" | cut -d' ' -f1)
  [ "$want" = "$have" ] || pre_fail "v105_gate.py の sha256 が freeze 記録と違う（凍結後に変更された）: 記録 $want / 実体 $have"
fi
/usr/bin/python3 -I "$RUN/scripts/d105_seed_check.py" > /dev/null || pre_fail "d105_seed_check.py（AC-2・AC-7）が FAIL"
for s in "${SEEDS[@]}"; do
  [ -s "$RUN/gen_s$s/n_seq.csv" ] || pre_fail "gen_s$s/n_seq.csv が無い"
  [ -e "$RUN/gen_s$s/gen" ] && pre_fail "$RUN/gen_s$s/gen が既にある（再投入禁止）"
  for a in "${ARMS[@]}"; do [ -e "$RUN/logs/gen_s${s}_${a}_DONE" ] && pre_fail "gen_s${s}_${a}_DONE が既にある（再投入禁止）"; done
done

TS=$(date +%Y%m%d_%H%M%S)
TSV="$RUN/logs/submit_d105_${TS}$([ "$DRY" = 1 ] && echo _dry).tsv"
mkdir -p "$RUN/logs"
printf 'stage\tjobname\tjobid\tdependency\thost\tpartition\tgres\ttime\tarray\tpreflight\texclude\n' > "$TSV"
DRYN=0
declare -A JID
declare -a ALLDEPS=()

# submit STAGE JOBNAME SCRIPT HOST PARTITION GRES TIME DEP ARRAY VRAM [VAR=VAL ...]   （CPU ジョブは GRES=- TIME=- VRAM=-）
submit() {
  local stage="$1" name="$2" script="$3" host="$4" part="$5" gres="$6" tm="$7" dep="$8" arr="$9" vram="${10}"; shift 10
  local pfa=(-s "$RUN/scripts/$script" -H "$host" -p "$part" "--job-name=$name")
  [ "$tm" != "-" ] && pfa+=("--time=$tm")
  [ "$arr" != "-" ] && pfa+=(-a "$arr")
  if [ "$vram" = "-" ]; then pfa+=(--no-vacancy); else pfa+=(-r "$vram" --pending-ok); fi
  [ "$gres" = "gpu:1" ] && pfa+=(-g 1)
  local pflog="$RUN/logs/preflight_${name}.txt" prc=0 last="(dry: preflight 省略)" attempt excl=""
  if [ "$DRY" != 1 ] || [ "${D105_PREFLIGHT_IN_DRY:-0}" = 1 ]; then
    for attempt in 1 2 3; do
      "$PF" "${pfa[@]}" > "$pflog" 2>&1
      prc=$?; last=$(tail -n 1 "$pflog")
      grep -q '照会不能' "$pflog" || break
      echo "  (preflight 照会不能 -> 再実行 $attempt/3)"; sleep 5
    done
    excl=$(grep -m1 '^EXCLUDE=' "$pflog" | sed 's/^EXCLUDE=//' || true)
  fi
  # gpuxx には preflight の EXCLUDE を渡さない（preflight は gpuxx パーティションのノード名 gpuxx を VRAM 空きで除外候補に挙げうるが、1 ノード構成なので除外すると走れなくなる。D22）
  [ "$part" = "gpuxx" ] && excl=""
  if [ "$part" = "gpuix" ] && [ -n "$EXTRA_EXCL" ]; then
    local merged; merged=$( { printf '%s\n' "${excl#--exclude=}" | tr ',' '\n'; printf '%s\n' "$EXTRA_EXCL" | tr ',' '\n'; } | grep . | sort -u | paste -sd, )
    excl="--exclude=$merged"
  fi
  echo "[$stage] $name preflight rc=$prc: $last  exclude=${excl:--}"
  if [ "$prc" -ne 0 ]; then
    if [ "$prc" -eq 4 ] && [ "$ALLOW_FLAG" = 1 ]; then
      local nonok bad
      nonok=$(grep '^CHECK ' "$pflog" | grep -v ': OK' | grep -v ': SKIP' || true)
      bad=$(printf '%s\n' "$nonok" | grep -v '^CHECK vacancy: FLAG(空きなし' | grep -v '^CHECK spec-card: FLAG(CARD_FAIL:card=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml card_not_found)$' | grep . || true)
      if [ -z "$bad" ]; then echo "  (許可された FLAG のみ: $(printf '%s' "$nonok" | tr '\n' '|'))"
      else echo "FATAL: FLAG の内訳が許可範囲外:"; printf '%s\n' "$bad"; return 4; fi
    else
      echo "FATAL: preflight が PASS でない。停止（$pflog）"; grep -v ': OK' "$pflog" | head -20; return 4
    fi
  fi
  local cmd="env" kv jid
  for kv in "$@"; do cmd+=" $(printf '%q' "$kv")"; done
  cmd+=" sbatch --parsable --export=ALL --partition=$part --job-name=$name"
  [ "$gres" != "-" ] && cmd+=" --gres=$gres"
  [ -n "$excl" ] && cmd+=" $excl"
  [ "$tm" != "-" ] && cmd+=" --time=$tm"
  [ "$dep" != "-" ] && cmd+=" --dependency=$dep"
  [ "$arr" != "-" ] && cmd+=" --array=$arr"
  local ofmt="%j"; [ "$arr" != "-" ] && ofmt="%A_%a"
  cmd+=" --output=$RUNC/logs/${name}_${ofmt}.out --error=$RUNC/logs/${name}_${ofmt}.err $RUNC/scripts/$script"
  if [ "$DRY" = 1 ]; then
    DRYN=$((DRYN + 1)); jid="DRY$DRYN"
    echo "  [sbatch@$host] $cmd"
  else
    jid=$(ssh "$host" "$cmd") || { echo "FATAL: sbatch 失敗: $name" >&2; return 5; }
    jid="${jid%%;*}"
  fi
  JID[$name]="$jid"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$stage" "$name" "$jid" "$dep" "$host" "$part" "$gres" "$tm" "$arr" "$last" "${excl:--}" >> "$TSV"
  echo "  -> jobid=$jid dep=$dep"
}

# 共通の定数（EV の ckpt_meta.json に書かれた値。R99 の s43・s44 と同じ）
E664_VIEW="$E_C/ckpt_models/e664"
E664_STEP=$(/usr/bin/python3 -I -c "import json; print(int(json.load(open('${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/ckpt_meta.json'))['e664']['global_step']))") || exit 2
CK42="$WTC/outputs/Pt_110_gammatop_cell24_v3reflect_seed42"
[ "$E664_STEP" = "8645" ] || { echo "FATAL: e664 の global_step=$E664_STEP が 8645 でない" >&2; exit 2; }
arm_tkey() { case "$1" in L3) echo 3 ;; L4) echo 4 ;; U) echo 2 ;; *) echo "FATAL: arm $1" >&2; return 1 ;; esac; }
arm_gs() { case "$1" in U) echo 0.0 ;; *) echo 2.0 ;; esac; }

for s in "${SEEDS[@]}"; do
  TAG="s$s"; ROOT="$RUNC/gen_s$s"
  gendeps=()
  for a in "${ARMS[@]}"; do
    GENV=("G_ROOT=$ROOT" "G_ARM=$a" "G_TKEY=$(arm_tkey "$a")" "G_NS=128" "G_GS=$(arm_gs "$a")" "G_SEED=$s" "G_CKPT=$E664_VIEW" "G_EXPECT_STEP=$E664_STEP"
          "G_EXPECT_CKPT_PREFIX=$CK42/" "G_NSEQ=$ROOT/n_seq.csv" "G_TRAIN_CONFIG=$CK42/config.yaml" "G_SPEC_MODE=strict" "G_TAG=$TAG")
    if [ -n "${ONXX[$s]:-}" ]; then
      submit "gen" "d105-gen-${TAG}-${a}" g_gen.sbatch nfsxx-in gpuxx gpu:1 - - - 30 "${GENV[@]}" || exit $?
      # クラスタ間の afterok は張れない: nfsix0-in の CPU に待ち合わせジョブ（NFS 上の gen_<TAG>_<ARM>_DONE=0 と ALL_DONE を見る）。上限 24 h
      submit "wait" "d105-wait-${TAG}-${a}" w_wait_gen.sbatch nfsix0-in ix14-23 - - - - - "W_TAG=$TAG" "W_ARM=$a" "W_MAX_SEC=86400" "W_POLL=300" || exit $?
      gendeps+=("${JID[d105-wait-${TAG}-${a}]}"); JID[genready-${TAG}-${a}]="${JID[d105-wait-${TAG}-${a}]}"
    else
      submit "gen" "d105-gen-${TAG}-${a}" g_gen.sbatch nfsix0-in gpuix shard:30 04:30:00 - - 30 "${GENV[@]}" || exit $?
      gendeps+=("${JID[d105-gen-${TAG}-${a}]}"); JID[genready-${TAG}-${a}]="${JID[d105-gen-${TAG}-${a}]}"
    fi
  done
  alldeps=$(IFS=:; echo "${gendeps[*]}")
  submit "sp" "d105-sp-${TAG}" g_sp.sbatch nfsix0-in gpuix shard:10 00:30:00 "afterok:$alldeps" - 10 "G_ROOT=$ROOT" "G_ARMS=L3:128 L4:128 U:128" "G_TAG=$TAG" || exit $?
  ALLDEPS+=("${JID[d105-sp-${TAG}]}")
  for a in "${ARMS[@]}"; do
    [ -e "$RUN/gen_s$s/relax/$a" ] && { echo "FATAL: relax/$a が既にある（再投入禁止）" >&2; exit 2; }
    submit "relax" "d105-relax-${TAG}-${a}" r_relax_run.sbatch nfsix0-in gpuix shard:23 00:30:00 "afterok:${JID[genready-${TAG}-${a}]}" 0-3 23 \
      "R_FILELIST=$ROOT/gen/$a/filelist.txt" "R_EXPECT=128" "R_CIF_DIR=$ROOT/gen/$a" "R_ALLDONE=$ROOT/gen/$a/ALL_DONE" \
      "RELAX_CONFIG=${PROJECT_ROOT}/fcc-surface/pipeline/configs/Pt110_cell24.json" "RELAX_FILELIST=$ROOT/gen/$a/filelist.txt" "RELAX_OUT=$ROOT/relax/$a" "RELAX_FMAX=0.01" "RELAX_STEPS=1000" || exit $?
    ALLDEPS+=("${JID[d105-relax-${TAG}-${a}]}")
  done
done
aggdep="afterok:$(IFS=:; echo "${ALLDEPS[*]}")"
submit "agg" "d105-agg" d105_aggregate.sbatch nfsix0-in ix14-23 - - "$aggdep" 0-9 - || exit $?
submit "gate" "d105-gate" d105_gate.sbatch nfsix0-in ix14-23 - - "afterok:${JID[d105-agg]}" - - || exit $?
n_gen=$(grep -c '^gen' "$TSV" || true); n_wait=$(grep -c '^wait' "$TSV" || true); n_relax=$(grep -c '^relax' "$TSV" || true); n_sp=$(grep -c '^sp' "$TSV" || true)
echo "=== 完了（dry=$DRY）。gen=$n_gen wait=$n_wait relax=$n_relax sp=$n_sp agg=1 gate=1  gpuxx に出した seed: ${!ONXX[*]}"
echo "=== 記録: $TSV"
