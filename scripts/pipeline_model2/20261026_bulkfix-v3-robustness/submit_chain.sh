#!/bin/bash
# submit_chain.sh — 設計図99 §3-F の投入スクリプト（統括機で実行。計算はしない。sbatch は ssh nfsix0-in 経由）。
# 各 sbatch の直前に ${PROJECT_ROOT}/bin/job_preflight.sh を通し、出力を logs/preflight_<job名>.txt に保存、最終行 `PREFLIGHT: PASS` 以外（FAIL・FLAG）は停止する。
#   ただし --allow-flag を付けたときに限り、FLAG の理由が (1) vacancy の「空きなし・PENDING 前提」 (2) spec-card の card_not_found（統括機に ${NFS_MOUNT_SERVER} が無いための環境要因）だけなら進む。
# 使い方:
#   submit_chain.sh --kind A --seed 43|44   [--dry] [--allow-flag]   A-nseq → A-gen(5 腕) → A-sp / A-relax(5 腕 array) → A-judge
#   submit_chain.sh --kind B [--train-seed N] [--dry] [--allow-flag]   B-nseq(seed 42) → B-gen → B-sp / B-relax → B-judge（B-sel の後に親が実行。ckpt_models/m<N> と ckpt_meta.json が前提）
#                                        --train-seed N（既定 43＝m43。設計図101: m44 は 44）。tag=m<N>、root=gen_m<N>、ckpt=…_seed<N>。投入する各ジョブに G_TRAIN_SEED=N を渡す。gen_m<N>/ が既にあれば止める。
#   submit_chain.sh --kind C                [--dry] ...                       C-gen(4 腕・seed 42・gs 1.0/4.0) → C-sp / C-relax
#   submit_chain.sh --kind AC6              [--dry] ...                       AC-6 の witness: seed 42 の N 列が E_ の n_seq.csv と一致するかを tmp 配下で再現（a_nseq.sbatch 1 本）
#   submit_chain.sh --kind CTRL             [--dry] ...                       ctrl_relax（E_ の L3・L4・U の緩和前 CIF 320 件を gpuix で再緩和）
# --dry: preflight は実行し、sbatch はしない（ジョブ ID は DRY<n> で代用）。
# 再投入用（2026-10-26 追加）:
#   --exclude gpu1,gpu9   gpuix 向けの sbatch に、preflight の EXCLUDE へ加えてこのノード群を --exclude する（和集合）。
#   --have ARM=done       その腕の gen は検証済みで有効（ジョブは FAILED rc=8 などで afterok に使えない）。依存を付けず、sp には腕として含める。gen/<ARM>/ALL_DONE の実在を要求する。
#                         --kind CTRL では、--have に挙がった腕を飛ばす。--kind C では --skip-nseq のとき、既存 n_seq.csv が E_ のものと一致していれば複写を飛ばす。
# 出力: 標準出力と logs/submit_<kind>[_s<seed>]_<日時>.tsv（段・ジョブ名・ID・依存・partition・gres・time・preflight 最終行）。
set -uo pipefail
RUN=${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness      # 統括機視点
RUNC=${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness         # 計算ノード視点
E_C=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval                 # 評価 run（読み取りのみ）
WTC=${PROJECT_ROOT}/mattergen/.claude/worktrees/bulkfix-cell23
PF=${PROJECT_ROOT}/bin/job_preflight.sh
HEADN=nfsix0-in

KIND="" SEED="" DRY=0 ALLOW_FLAG=0 SKIP_NSEQ=0 HAVE="" EXTRA_EXCL="" TRAIN_SEED="" EXTRA_ENV=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --kind) KIND="${2:?}"; shift 2 ;;
    --seed) SEED="${2:?}"; shift 2 ;;
    --train-seed) TRAIN_SEED="${2:?}"; shift 2 ;;   # 設計図101: --kind B の学習 seed（既定 43）
    --dry) DRY=1; shift ;;
    --allow-flag) ALLOW_FLAG=1; shift ;;
    --skip-nseq) SKIP_NSEQ=1; shift ;;      # 再開用: A-nseq が rc=0 で完了済み（logs/nseq_<tag>_DONE=0 と n_seq.csv が揃っている）ときだけ使える
    --exclude) EXTRA_EXCL="${2:?}"; shift 2 ;;   # 例 gpu1,gpu9。gpuix の sbatch にだけ、preflight の EXCLUDE との和集合で渡す
    --have) HAVE="${2:?}"; shift 2 ;;       # 再開用: 投入済みの gen ジョブ ID（例 L1=734038,L2=734060）。その腕は再投入せず、依存にその ID を使う
    *) echo "FATAL: 未知の引数 $1" >&2; exit 2 ;;
  esac
done
case "$KIND" in A) case "$SEED" in 43|44) : ;; *) echo "FATAL: --kind A は --seed 43|44" >&2; exit 2 ;; esac ;; B|C|CTRL|AC6|J43) [ -z "$SEED" ] || { echo "FATAL: --seed は A だけ" >&2; exit 2; } ;; *) echo "FATAL: --kind は A|B|C|CTRL|AC6|J43" >&2; exit 2 ;; esac
[ -z "$TRAIN_SEED" ] || [ "$KIND" = B ] || { echo "FATAL: --train-seed は --kind B だけ" >&2; exit 2; }
if [ -n "$TRAIN_SEED" ]; then
  case "$TRAIN_SEED" in ''|*[!0-9]*) echo "FATAL: --train-seed は整数: '$TRAIN_SEED'" >&2; exit 2 ;; esac
  [ "$TRAIN_SEED" != "42" ] || { echo "FATAL: --train-seed 42 は v3 本番の系統（B は複製モデル用）" >&2; exit 2; }
fi
# 仕様カードの検証（統括機の /mnt 側から。preflight の spec-card 検査は統括機で ${NFS_MOUNT_SERVER} を読めず card_not_found の FLAG になるため、ここで実体を確認する）
CARD=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml
/usr/bin/python3 ${PROJECT_ROOT}/bin/spec_card.py validate "$CARD" > /dev/null || { echo "FATAL: spec_card validate が失敗" >&2; exit 2; }
# 旧（m43 の投入時の値。設計図99 のカード）: grep -q 'content_sha256: 3a036075a2bc' "$CARD"
# 設計図101（2026-10-28）のカード改訂（m44 追加・(ii') 事前登録）後の値 4bf5d60b5a74…（content_sha256 全体 4bf5d60b5a746b92b88cc1b77bb312ed3ff626f06c2d5b33f2621fe8c0961c00）:
# 設計図101 r1 のカード（gpu3 指定）の値: grep -q 'content_sha256: 4bf5d60b5a74' "$CARD"
# 設計図101 r2（2026-10-28、学習先を gpuix,a100 に拡大）後の値 d282a08f20bd…（全体 d282a08f20bdda62e442ab9effcccd15d37c80252e0ad3fbf7e1ebb8ba5e2896）:
grep -q 'content_sha256: d282a08f20bd' "$CARD" || { echo "FATAL: カードの content_sha256 が d282a08f20bd で始まらない" >&2; exit 2; }
TS=$(date +%Y%m%d_%H%M%S)
TSV="$RUN/logs/submit_${KIND}${SEED:+_s$SEED}${TRAIN_SEED:+_m$TRAIN_SEED}_${TS}$([ "$DRY" = 1 ] && echo _dry).tsv"
mkdir -p "$RUN/logs"
printf 'stage\tjobname\tjobid\tdependency\tpartition\tgres\ttime\tarray\tpreflight\texclude\n' > "$TSV"
DRYN=0
declare -A JID HAVEJ
if [ -n "$HAVE" ]; then IFS=, read -ra _hv <<< "$HAVE"; for _kv in "${_hv[@]}"; do HAVEJ[${_kv%%=*}]="${_kv##*=}"; done; fi

# submit STAGE JOBNAME SCRIPT PARTITION GRES TIME DEP ARRAY VRAM [VAR=VAL ...]
#   PARTITION=ix14-23 の CPU ジョブは GRES=- TIME=- VRAM=- にする（preflight は --no-vacancy）
submit() {
  local stage="$1" name="$2" script="$3" part="$4" gres="$5" tm="$6" dep="$7" arr="$8" vram="$9"; shift 9
  local pfa=(-s "$RUN/scripts/$script" -H "$HEADN" -p "$part" "--job-name=$name")
  [ "$tm" != "-" ] && pfa+=("--time=$tm")
  [ "$arr" != "-" ] && pfa+=(-a "$arr")
  if [ "$vram" = "-" ]; then pfa+=(--no-vacancy); else pfa+=(-r "$vram" --pending-ok); fi
  local pflog="$RUN/logs/preflight_${name}.txt"
  local prc last attempt
  for attempt in 1 2 3; do   # dup-jobname の照会が ssh 時間切れで「照会不能」になることがあるので、その場合だけ最大 3 回まで再実行する
    "$PF" "${pfa[@]}" > "$pflog" 2>&1
    prc=$?; last=$(tail -n 1 "$pflog")
    grep -q '照会不能' "$pflog" || break
    echo "  (preflight 照会不能 -> 再実行 $attempt/3)"; sleep 5
  done
  local excl; excl=$(grep -m1 '^EXCLUDE=' "$pflog" | sed 's/^EXCLUDE=//' || true)
  if [ -n "$EXTRA_EXCL" ] && [ "$part" = "gpuix" ]; then
    local merged; merged=$( { printf '%s\n' "${excl#--exclude=}" | tr ',' '\n'; printf '%s\n' "$EXTRA_EXCL" | tr ',' '\n'; } | grep . | sort -u | paste -sd, )
    excl="--exclude=$merged"
  fi
  echo "[$stage] $name preflight rc=$prc: $last  exclude=${excl:--}"
  if [ "$prc" -ne 0 ]; then
    if [ "$prc" -eq 4 ] && [ "$ALLOW_FLAG" = 1 ]; then
      # 許可する FLAG: (1) vacancy の「空きなし・PENDING 前提」  (2) spec-card の card_not_found（統括機に ${NFS_MOUNT_SERVER} が無く、静的走査がカードを読めない環境要因。
      # カード自体はこのスクリプトの冒頭で /mnt 側から validate と content_sha256 の接頭辞を確認済み）。これ以外の非 OK があれば停止。
      local nonok; nonok=$(grep '^CHECK ' "$pflog" | grep -v ': OK' | grep -v ': SKIP' || true)
      local bad; bad=$(printf '%s\n' "$nonok" | grep -v '^CHECK vacancy: FLAG(空きなし' | grep -v '^CHECK spec-card: FLAG(CARD_FAIL:card=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml card_not_found)$' | grep . || true)
      if [ -z "$bad" ]; then echo "  (許可された FLAG のみ: $(printf '%s' "$nonok" | tr '\n' '|'))"
      else echo "FATAL: FLAG の内訳が許可範囲外:"; printf '%s\n' "$bad"; return 4; fi
    else
      echo "FATAL: preflight が PASS でない。停止（$pflog）"; grep -v ': OK' "$pflog" | head -20; return 4
    fi
  fi
  local jid
  # 設計図101: --kind B は G_TRAIN_SEED を全ジョブに渡す（EXTRA_ENV。他の kind では空）
  local envs=("$@"); [ "${#EXTRA_ENV[@]}" -gt 0 ] && envs+=("${EXTRA_ENV[@]}")
  local cmd="env"; local kv
  for kv in "${envs[@]}"; do cmd+=" $(printf '%q' "$kv")"; done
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
    [ "${#EXTRA_ENV[@]}" -gt 0 ] && echo "  (dry) $cmd"
  else
    jid=$(ssh "$HEADN" "$cmd") || { echo "FATAL: sbatch 失敗: $name" >&2; return 5; }
    jid="${jid%%;*}"
  fi
  JID[$name]="$jid"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$stage" "$name" "$jid" "$dep" "$part" "$gres" "$tm" "$arr" "$last" "${excl:--}" >> "$TSV"
  echo "  -> jobid=$jid dep=$dep"
}

# 共通の定数（E_ の ckpt_meta.json に書かれた値）
E664_VIEW="$E_C/ckpt_models/e664"
E664_STEP=$(/usr/bin/python3 -c "import json; print(int(json.load(open('${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/ckpt_meta.json'))['e664']['global_step']))") || exit 2
CK42="$WTC/outputs/Pt_110_gammatop_cell24_v3reflect_seed42"
CK43="$WTC/outputs/Pt_110_gammatop_cell24_v3reflect_seed43"
[ "$E664_STEP" = "8645" ] || { echo "FATAL: e664 の global_step=$E664_STEP が 8645 でない" >&2; exit 2; }

arm_tkey() { case "$1" in L1) echo 1 ;; L2|U) echo 2 ;; L3|L3_gs1|L3_gs4) echo 3 ;; L4|L4_gs1|L4_gs4) echo 4 ;; *) echo "FATAL: arm $1" >&2; return 1 ;; esac; }
arm_ns() { case "$1" in U) echo 64 ;; *) echo 128 ;; esac; }
arm_gs() { case "$1" in U) echo 0.0 ;; L3_gs1|L4_gs1) echo 1.0 ;; L3_gs4|L4_gs4) echo 4.0 ;; *) echo 2.0 ;; esac; }
arm_gentime() { case "$(arm_ns "$1")" in 128) echo 04:30:00 ;; 64) echo 02:15:00 ;; esac; }   # 設計図99 §2-1・§3-A 2.

# chain ROOTREL TAG SEED CKPT STEP PREFIX NSEQ TRAINCFG SPECMODE ARMS... : gen（afterok:NSDEP）→ sp / relax。NSDEP は "-" なら依存なし
chain_gen_sp_relax() {
  local rootrel="$1" tag="$2" seed="$3" ckpt="$4" step="$5" prefix="$6" nseq="$7" traincfg="$8" specmode="$9" nsdep="${10}" judge="${11}"; shift 11
  local arms=("$@") root="$RUNC/$rootrel" a
  local gendeps=() sp_arms=""
  for a in "${arms[@]}"; do
    if [ "${HAVEJ[$a]:-}" = "done" ]; then
      [ -e "${root/#$RUNC/$RUN}/gen/$a/ALL_DONE" ] || { echo "FATAL: --have $a=done だが ${root/#$RUNC/$RUN}/gen/$a/ALL_DONE が無い" >&2; return 2; }
      JID[g99-gen-${tag}-${a}]="done"; sp_arms+="${a}:$(arm_ns "$a") "; echo "[gen] g99-gen-${tag}-${a} は検証済みの完了出力（依存なし）"; continue
    fi
    if [ -n "${HAVEJ[$a]:-}" ]; then
      JID[g99-gen-${tag}-${a}]="${HAVEJ[$a]}"; sp_arms+="${a}:$(arm_ns "$a") "; gendeps+=("${HAVEJ[$a]}"); echo "[gen] g99-gen-${tag}-${a} は投入済み: ${HAVEJ[$a]}"; continue
    fi
    local dep="-"
    if [ "$nsdep" != "-" ]; then
      if [ -s "$RUN/logs/nseq_${tag}_DONE" ]; then
        [ "$(cat "$RUN/logs/nseq_${tag}_DONE")" = "0" ] || { echo "FATAL: nseq が rc≠0 で終わっている: $RUN/logs/nseq_${tag}_DONE" >&2; return 2; }
        dep="-"   # 完了済み（n_seq.csv あり。g_gen.sbatch が n_seq.csv の存在を検査する）
      else dep="afterok:$nsdep"; fi
    fi
    submit "gen" "g99-gen-${tag}-${a}" g_gen.sbatch gpuix shard:30 "$(arm_gentime "$a")" "$dep" - 30 \
      "G_ROOT=$root" "G_ARM=$a" "G_TKEY=$(arm_tkey "$a")" "G_NS=$(arm_ns "$a")" "G_GS=$(arm_gs "$a")" "G_SEED=$seed" "G_CKPT=$ckpt" "G_EXPECT_STEP=$step" \
      "G_EXPECT_CKPT_PREFIX=$prefix" "G_NSEQ=$nseq" "G_TRAIN_CONFIG=$traincfg" "G_SPEC_MODE=$specmode" "G_TAG=$tag" || return $?
    gendeps+=("${JID[g99-gen-${tag}-${a}]}")
    sp_arms+="${a}:$(arm_ns "$a") "
  done
  local alldeps spdep; alldeps=$(IFS=:; echo "${gendeps[*]}"); spdep="afterok:$alldeps"; [ "${#gendeps[@]}" -eq 0 ] && spdep="-"
  submit "sp" "g99-sp-${tag}" g_sp.sbatch gpuix shard:10 00:30:00 "$spdep" - 10 "G_ROOT=$root" "G_ARMS=${sp_arms% }" "G_TAG=$tag" || return $?
  local relaxids=()
  for a in "${arms[@]}"; do
    local rdep="afterok:${JID[g99-gen-${tag}-${a}]}"; [ "${JID[g99-gen-${tag}-${a}]}" = "done" ] && rdep="-"
    submit_relax "$tag" "$a" "$root/gen/$a/filelist.txt" "$root/gen/$a" "$root/gen/$a/ALL_DONE" "$root/relax/$a" "$(arm_ns "$a")" "$rdep" || return $?
    relaxids+=("${JID[g99-relax-${tag}-${a}]}")
  done
  [ "$judge" = 1 ] || return 0
  local jdeps; jdeps="afterok:${JID[g99-sp-${tag}]}:$(IFS=:; echo "${relaxids[*]}")"
  local jenv=("G_ROOT=$root" "G_TAG=$tag")
  # s43 の判定は D-sel（dft/selection_list.json）が先にできていることを機構で保証する（AC-7）。待つ上限は 48 h
  [ "$tag" = "s43" ] && jenv+=("G_WAIT_FILE=$RUNC/dft/results/selection_list.json" "G_WAIT_MAX_SEC=172800")
  submit "judge" "g99-judge-${tag}" a_judge.sbatch ix14-23 - - "$jdeps" - - "${jenv[@]}" || return $?
}

# submit_relax TAG ARM FILELIST CIFDIR ALLDONE OUT EXPECT DEP
submit_relax() {
  local tag="$1" a="$2" fl="$3" cd_="$4" ad="$5" out="$6" ex="$7" dep="$8"
  [ -e "${out/#$RUNC/$RUN}" ] && { echo "FATAL: RELAX_OUT が既にある（再投入禁止）: $out" >&2; return 2; }
  submit "relax" "g99-relax-${tag}-${a}" r_relax_run.sbatch gpuix shard:23 00:30:00 "$dep" 0-3 23 \
    "R_FILELIST=$fl" "R_EXPECT=$ex" "R_CIF_DIR=$cd_" "R_ALLDONE=$ad" \
    "RELAX_CONFIG=${PROJECT_ROOT}/fcc-surface/pipeline/configs/Pt110_cell24.json" "RELAX_FILELIST=$fl" "RELAX_OUT=$out" "RELAX_FMAX=0.01" "RELAX_STEPS=1000" || return $?
}

case "$KIND" in
  A)
    TAG="s$SEED"; ROOTREL="gen_s$SEED"
    if [ "$SKIP_NSEQ" = 1 ]; then
      [ "$(cat "$RUN/logs/nseq_${TAG}_DONE" 2>/dev/null)" = "0" ] && [ -s "$RUN/$ROOTREL/n_seq.csv" ] || { echo "FATAL: --skip-nseq だが nseq が rc=0 で完了していない" >&2; exit 2; }
      NS="done"
    else
      [ -e "$RUN/$ROOTREL/n_seq.csv" ] && { echo "FATAL: $RUN/$ROOTREL/n_seq.csv が既にある（A-nseq は再投入禁止）" >&2; exit 2; }
      submit "nseq" "g99-nseq-${TAG}" a_nseq.sbatch gpuix shard:1 00:20:00 - - 1 \
        "G_ROOT=$RUNC/$ROOTREL" "G_SEED=$SEED" "G_CKPT=$E664_VIEW" "G_EXPECT_STEP=$E664_STEP" "G_TAG=$TAG" "G_TRAIN_CONFIG=$CK42/config.yaml" "G_SPEC_MODE=strict" || exit $?
      NS="${JID[g99-nseq-${TAG}]}"
    fi
    chain_gen_sp_relax "$ROOTREL" "$TAG" "$SEED" "$E664_VIEW" "$E664_STEP" "$CK42/" "$RUNC/$ROOTREL/n_seq.csv" "$CK42/config.yaml" strict "$NS" 1 L1 L2 L3 L4 U || exit $?
    ;;
  B)
    N="${TRAIN_SEED:-43}"     # 設計図101: 学習 seed（既定 43＝m43）
    TAG=m$N; ROOTREL=gen_m$N
    CKN="$WTC/outputs/Pt_110_gammatop_cell24_v3reflect_seed$N"
    EXTRA_ENV=("G_TRAIN_SEED=$N")
    # 完了済みの出力の再投入を防ぐ（N=43 で旧 m43 を再投入しない）。dry でも検査する
    [ -e "$RUN/$ROOTREL" ] && { echo "FATAL: $RUN/$ROOTREL が既にある（再投入禁止）" >&2; exit 2; }
    META="$RUN/ckpt_models/m$N/ckpt_meta.json"
    if [ -s "$META" ] && [ -e "$RUN/ckpt_models/m$N/last.ckpt" ] && [ -s "$RUN/ckpt_models/m$N/config.yaml" ]; then
      MN_STEP=$(/usr/bin/python3 -c "import json,sys; print(int(json.load(open(sys.argv[1]))['expect_global_step']))" "$META") || exit 2
    elif [ "$DRY" = 1 ]; then
      MN_STEP="DRY_B-SEL_UNDONE"    # dry だけ: B-sel が未実施でも連鎖の組み立てを表示できるようにする（実投入では下の FATAL）
      echo "(dry) B-sel 未実施: ckpt_models/m$N/{last.ckpt,config.yaml,ckpt_meta.json} が無い。G_EXPECT_STEP は $MN_STEP で表示する"
    else
      echo "FATAL: B-sel が未実施（ckpt_models/m$N/{last.ckpt,config.yaml,ckpt_meta.json} が無い）" >&2; exit 2
    fi
    [ -e "$RUN/$ROOTREL/n_seq.csv" ] && { echo "FATAL: $RUN/$ROOTREL/n_seq.csv が既にある" >&2; exit 2; }
    submit "nseq" "g99-nseq-${TAG}" a_nseq.sbatch gpuix shard:1 00:20:00 - - 1 \
      "G_ROOT=$RUNC/$ROOTREL" "G_SEED=42" "G_CKPT=$RUNC/ckpt_models/m$N" "G_EXPECT_STEP=$MN_STEP" "G_TAG=$TAG" "G_REF_NSEQ=$E_C/results/n_seq.csv" "G_TRAIN_CONFIG=$RUNC/ckpt_models/m$N/config.yaml" "G_SPEC_MODE=seedonly" || exit $?
    NS="${JID[g99-nseq-${TAG}]}"
    chain_gen_sp_relax "$ROOTREL" "$TAG" 42 "$RUNC/ckpt_models/m$N" "$MN_STEP" "$CKN/" "$RUNC/$ROOTREL/n_seq.csv" "$RUNC/ckpt_models/m$N/config.yaml" seedonly "$NS" 1 L1 L2 L3 L4 U || exit $?
    ;;
  C)
    TAG=gs; ROOTREL=gen_gs
    if [ -e "$RUN/$ROOTREL/n_seq.csv" ]; then
      if [ "$SKIP_NSEQ" = 1 ] && cmp -s "$RUN/$ROOTREL/n_seq.csv" ${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/n_seq.csv; then echo "(skip-nseq) $ROOTREL/n_seq.csv は E_ のものと一致。複写しない"
      else echo "FATAL: $RUN/$ROOTREL/n_seq.csv が既にある（--skip-nseq で E_ と一致する場合だけ続行できる）" >&2; exit 2; fi
    elif [ "$DRY" = 1 ]; then echo "(dry) cp E_/results/n_seq.csv -> $ROOTREL/n_seq.csv"; else
      cp --update=none ${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/n_seq.csv "$RUN/$ROOTREL/n_seq.csv" && cmp "$RUN/$ROOTREL/n_seq.csv" ${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/n_seq.csv || { echo "FATAL: n_seq.csv の複写／一致検査に失敗" >&2; exit 2; }
    fi
    chain_gen_sp_relax "$ROOTREL" "$TAG" 42 "$E664_VIEW" "$E664_STEP" "$CK42/" "$RUNC/$ROOTREL/n_seq.csv" "$CK42/config.yaml" strict - 0 L3_gs1 L3_gs4 L4_gs1 L4_gs4 || exit $?
    ;;
  J43)   # s43 の判定ジョブだけを出し直す（待機ファイルのパスを dft 担当の実際の出力先 dft/results/selection_list.json に合わせる。依存は旧 judge 行のものをそのまま使う）
    TSV43=$(ls "$RUN"/logs/submit_A_s43_*.tsv | grep -v _dry | head -n 1)
    DEP43=$(awk -F'\t' '$2=="g99-judge-s43"{print $4}' "$TSV43")
    [ -n "$DEP43" ] || { echo "FATAL: 旧 judge 行の依存が読めない" >&2; exit 2; }
    submit "judge" "g99-judge-s43" a_judge.sbatch ix14-23 - - "$DEP43" - - "G_ROOT=$RUNC/gen_s43" "G_TAG=s43" "G_WAIT_FILE=$RUNC/dft/results/selection_list.json" "G_WAIT_MAX_SEC=172800" || exit $?
    ;;
  AC6)
    submit "ac6" "g99-nseq-ac6s42" a_nseq.sbatch gpuix shard:1 00:20:00 - - 1 \
      "G_ROOT=$RUNC/tmp/ac6_seed42" "G_SEED=42" "G_CKPT=$E664_VIEW" "G_EXPECT_STEP=$E664_STEP" "G_TAG=ac6s42" "G_REF_NSEQ=$E_C/results/n_seq.csv" "G_TRAIN_CONFIG=$CK42/config.yaml" "G_SPEC_MODE=strict" || exit $?
    ;;
  CTRL)
    for a in L3 L4 U; do
      [ -n "${HAVEJ[$a]:-}" ] && { echo "[ctrl] $a は --have により飛ばす（${HAVEJ[$a]}）"; continue; }
      submit_relax ctrl "$a" "$E_C/gen/$a/filelist.txt" "$E_C/gen/$a" "$E_C/gen/$a/ALL_DONE" "$RUNC/ctrl_relax/relax/$a" "$(arm_ns "$a")" - || exit $?
    done
    ;;
esac
echo "=== 完了。記録: $TSV"
cat "$TSV"
