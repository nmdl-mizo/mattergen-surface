#!/bin/bash
# submit_chain.sh - submission script of the robustness evaluation (run on the login host; no computation; sbatch goes through ssh to the gpuix submit host).
# Before each sbatch, run ${PROJECT_ROOT}/bin/job_preflight.sh, save the output to logs/preflight_<job name>.txt, and stop unless the last line is `PREFLIGHT: PASS` (FAIL or FLAG).
#   However, only when --allow-flag is given, proceed if the only FLAG reasons are (1) vacancy "no free slot, assuming PENDING" and (2) card_not_found of spec-card (an environmental cause: ${NFS_MOUNT_SERVER} does not exist on the login host).
# Usage:
#   submit_chain.sh --kind A --seed 43|44   [--dry] [--allow-flag]   A-nseq -> A-gen (5 arms) -> A-sp / A-relax (array of 5 arms) -> A-judge
#   submit_chain.sh --kind B [--train-seed N] [--dry] [--allow-flag]   B-nseq (seed 42) -> B-gen -> B-sp / B-relax -> B-judge (run after B-sel; ckpt_models/m<N> and ckpt_meta.json are prerequisites)
#                                        --train-seed N (default 43 = m43; m44 uses 44). tag=m<N>, root=gen_m<N>, ckpt=..._seed<N>. G_TRAIN_SEED=N is passed to every submitted job. Stop if gen_m<N>/ already exists.
#   submit_chain.sh --kind C                [--dry] ...                       C-gen (4 arms, seed 42, gs 1.0/4.0) -> C-sp / C-relax
#   submit_chain.sh --kind AC6              [--dry] ...                       witness: reproduce under tmp whether the N column of seed 42 equals n_seq.csv of E_ (one a_nseq.sbatch)
#   submit_chain.sh --kind CTRL             [--dry] ...                       ctrl_relax (re-relax the 320 pre-relaxation CIFs of L3, L4 and U of E_ on gpuix)
# --dry: run preflight but do not run sbatch (job IDs are replaced by DRY<n>).
# For resubmission:
#   --exclude gpu1,gpu9   for the sbatch of gpuix, add --exclude of these nodes to the EXCLUDE of preflight (union).
#   --have ARM=done       the gen of that arm has been verified and is valid (the job cannot be used for afterok because it is FAILED with rc=8 etc.). No dependency is added, and the arm is included in sp. Requires gen/<ARM>/ALL_DONE to exist.
#                         With --kind CTRL, the arms listed in --have are skipped. With --kind C and --skip-nseq, copying is skipped if the existing n_seq.csv equals that of E_.
# Output: stdout and logs/submit_<kind>[_s<seed>]_<date time>.tsv (stage, job name, ID, dependency, partition, gres, time, last line of preflight).
set -uo pipefail
RUN=${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness      # login-host view
RUNC=${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness         # compute-node view
E_C=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval                 # evaluation run (read-only)
WTC=${MATTERGEN_MODEL2}
PF=${PROJECT_ROOT}/bin/job_preflight.sh
HEADN=nfsix0-in

KIND="" SEED="" DRY=0 ALLOW_FLAG=0 SKIP_NSEQ=0 HAVE="" EXTRA_EXCL="" TRAIN_SEED="" EXTRA_ENV=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --kind) KIND="${2:?}"; shift 2 ;;
    --seed) SEED="${2:?}"; shift 2 ;;
    --train-seed) TRAIN_SEED="${2:?}"; shift 2 ;;   # training seed of --kind B (default 43)
    --dry) DRY=1; shift ;;
    --allow-flag) ALLOW_FLAG=1; shift ;;
    --skip-nseq) SKIP_NSEQ=1; shift ;;      # for resuming: usable only when A-nseq has finished with rc=0 (logs/nseq_<tag>_DONE=0 and n_seq.csv both exist)
    --exclude) EXTRA_EXCL="${2:?}"; shift 2 ;;   # e.g. gpu1,gpu9. Passed only to the sbatch of gpuix, as a union with the EXCLUDE of preflight
    --have) HAVE="${2:?}"; shift 2 ;;       # for resuming: IDs of gen jobs already submitted (e.g. L1=734038,L2=734060). Those arms are not resubmitted, and the ID is used for the dependency
    *) echo "FATAL: unknown argument $1" >&2; exit 2 ;;
  esac
done
case "$KIND" in A) case "$SEED" in 43|44) : ;; *) echo "FATAL: --kind A needs --seed 43|44" >&2; exit 2 ;; esac ;; B|C|CTRL|AC6|J43) [ -z "$SEED" ] || { echo "FATAL: --seed is only for A" >&2; exit 2; } ;; *) echo "FATAL: --kind must be A|B|C|CTRL|AC6|J43" >&2; exit 2 ;; esac
[ -z "$TRAIN_SEED" ] || [ "$KIND" = B ] || { echo "FATAL: --train-seed is only for --kind B" >&2; exit 2; }
if [ -n "$TRAIN_SEED" ]; then
  case "$TRAIN_SEED" in ''|*[!0-9]*) echo "FATAL: --train-seed must be an integer: '$TRAIN_SEED'" >&2; exit 2 ;; esac
  [ "$TRAIN_SEED" != "42" ] || { echo "FATAL: --train-seed 42 is the line of the v3 production run (B is for the replicated models)" >&2; exit 2; }
fi
# Validation of the model-spec card (from the /mnt side of the login host. The spec-card check of preflight cannot read ${NFS_MOUNT_SERVER} on the login host and gives a card_not_found FLAG, so the card itself is confirmed here)
CARD=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml
/usr/bin/python3 ${PROJECT_ROOT}/bin/spec_card.py validate "$CARD" > /dev/null || { echo "FATAL: spec_card validate failed" >&2; exit 2; }
# Old (value at the time of submitting m43; the card of the first design): grep -q 'content_sha256: 3a036075a2bc' "$CARD"
# Value after the card revision (m44 added, preregistration of (ii')) 4bf5d60b5a74... (whole content_sha256 4bf5d60b5a746b92b88cc1b77bb312ed3ff626f06c2d5b33f2621fe8c0961c00):
# Value of the first revision of the card (specific GPU node): grep -q 'content_sha256: 4bf5d60b5a74' "$CARD"
# Value after the second revision (training target extended to gpuix,a100) d282a08f20bd... (whole d282a08f20bdda62e442ab9effcccd15d37c80252e0ad3fbf7e1ebb8ba5e2896):
grep -q 'content_sha256: d282a08f20bd' "$CARD" || { echo "FATAL: content_sha256 of the card does not start with d282a08f20bd" >&2; exit 2; }
TS=$(date +%Y%m%d_%H%M%S)
TSV="$RUN/logs/submit_${KIND}${SEED:+_s$SEED}${TRAIN_SEED:+_m$TRAIN_SEED}_${TS}$([ "$DRY" = 1 ] && echo _dry).tsv"
mkdir -p "$RUN/logs"
printf 'stage\tjobname\tjobid\tdependency\tpartition\tgres\ttime\tarray\tpreflight\texclude\n' > "$TSV"
DRYN=0
declare -A JID HAVEJ
if [ -n "$HAVE" ]; then IFS=, read -ra _hv <<< "$HAVE"; for _kv in "${_hv[@]}"; do HAVEJ[${_kv%%=*}]="${_kv##*=}"; done; fi

# submit STAGE JOBNAME SCRIPT PARTITION GRES TIME DEP ARRAY VRAM [VAR=VAL ...]
#   a CPU job with PARTITION=ix14-23 uses GRES=- TIME=- VRAM=- (preflight runs with --no-vacancy)
submit() {
  local stage="$1" name="$2" script="$3" part="$4" gres="$5" tm="$6" dep="$7" arr="$8" vram="$9"; shift 9
  local pfa=(-s "$RUN/scripts/$script" -H "$HEADN" -p "$part" "--job-name=$name")
  [ "$tm" != "-" ] && pfa+=("--time=$tm")
  [ "$arr" != "-" ] && pfa+=(-a "$arr")
  if [ "$vram" = "-" ]; then pfa+=(--no-vacancy); else pfa+=(-r "$vram" --pending-ok); fi
  local pflog="$RUN/logs/preflight_${name}.txt"
  local prc last attempt
  for attempt in 1 2 3; do   # the dup-jobname query can become "query impossible" because of an ssh timeout, so re-run at most 3 times only in that case
    "$PF" "${pfa[@]}" > "$pflog" 2>&1
    prc=$?; last=$(tail -n 1 "$pflog")
    grep -q $'\xe7\x85\xa7\xe4\xbc\x9a\xe4\xb8\x8d\xe8\x83\xbd' "$pflog" || break   # the byte string is the Japanese phrase for "query impossible" that job_preflight.sh prints
    echo "  (preflight query impossible -> re-run $attempt/3)"; sleep 5
  done
  local excl; excl=$(grep -m1 '^EXCLUDE=' "$pflog" | sed 's/^EXCLUDE=//' || true)
  if [ -n "$EXTRA_EXCL" ] && [ "$part" = "gpuix" ]; then
    local merged; merged=$( { printf '%s\n' "${excl#--exclude=}" | tr ',' '\n'; printf '%s\n' "$EXTRA_EXCL" | tr ',' '\n'; } | grep . | sort -u | paste -sd, )
    excl="--exclude=$merged"
  fi
  echo "[$stage] $name preflight rc=$prc: $last  exclude=${excl:--}"
  if [ "$prc" -ne 0 ]; then
    if [ "$prc" -eq 4 ] && [ "$ALLOW_FLAG" = 1 ]; then
      # Allowed FLAGs: (1) vacancy "no free slot, assuming PENDING"  (2) card_not_found of spec-card (an environmental cause: ${NFS_MOUNT_SERVER} does not exist on the login host, so the static scan cannot read the card.
      # The card itself was validated at the start of this script from the /mnt side, together with the prefix of content_sha256). Stop if there is any other non-OK line.
      local nonok; nonok=$(grep '^CHECK ' "$pflog" | grep -v ': OK' | grep -v ': SKIP' || true)
      local vac_none=$'\xe7\xa9\xba\xe3\x81\x8d\xe3\x81\xaa\xe3\x81\x97'; local bad; bad=$(printf '%s\n' "$nonok" | grep -v "^CHECK vacancy: FLAG(${vac_none}" | grep -v '^CHECK spec-card: FLAG(CARD_FAIL:card=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml card_not_found)$' | grep . || true)   # vac_none is the Japanese phrase "no free slot" printed by job_preflight.sh, written as bytes
      if [ -z "$bad" ]; then echo "  (only allowed FLAGs: $(printf '%s' "$nonok" | tr '\n' '|'))"
      else echo "FATAL: the FLAG breakdown is outside the allowed range:"; printf '%s\n' "$bad"; return 4; fi
    else
      echo "FATAL: preflight is not PASS. Stopping ($pflog)"; grep -v ': OK' "$pflog" | head -20; return 4
    fi
  fi
  local jid
  # --kind B passes G_TRAIN_SEED to all jobs (EXTRA_ENV; empty for other kinds)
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
    jid=$(ssh "$HEADN" "$cmd") || { echo "FATAL: sbatch failed: $name" >&2; return 5; }
    jid="${jid%%;*}"
  fi
  JID[$name]="$jid"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$stage" "$name" "$jid" "$dep" "$part" "$gres" "$tm" "$arr" "$last" "${excl:--}" >> "$TSV"
  echo "  -> jobid=$jid dep=$dep"
}

# common constants (values written in ckpt_meta.json of E_)
E664_VIEW="$E_C/ckpt_models/e664"
E664_STEP=$(/usr/bin/python3 -c "import json; print(int(json.load(open('${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/ckpt_meta.json'))['e664']['global_step']))") || exit 2
CK42="$WTC/outputs/Pt_110_gammatop_cell24_v3reflect_seed42"
CK43="$WTC/outputs/Pt_110_gammatop_cell24_v3reflect_seed43"
[ "$E664_STEP" = "8645" ] || { echo "FATAL: global_step=$E664_STEP of e664 is not 8645" >&2; exit 2; }

arm_tkey() { case "$1" in L1) echo 1 ;; L2|U) echo 2 ;; L3|L3_gs1|L3_gs4) echo 3 ;; L4|L4_gs1|L4_gs4) echo 4 ;; *) echo "FATAL: arm $1" >&2; return 1 ;; esac; }
arm_ns() { case "$1" in U) echo 64 ;; *) echo 128 ;; esac; }
arm_gs() { case "$1" in U) echo 0.0 ;; L3_gs1|L4_gs1) echo 1.0 ;; L3_gs4|L4_gs4) echo 4.0 ;; *) echo 2.0 ;; esac; }
arm_gentime() { case "$(arm_ns "$1")" in 128) echo 04:30:00 ;; 64) echo 02:15:00 ;; esac; }   # generation time per arm

# chain ROOTREL TAG SEED CKPT STEP PREFIX NSEQ TRAINCFG SPECMODE ARMS... : gen (afterok:NSDEP) -> sp / relax. If NSDEP is "-", there is no dependency
chain_gen_sp_relax() {
  local rootrel="$1" tag="$2" seed="$3" ckpt="$4" step="$5" prefix="$6" nseq="$7" traincfg="$8" specmode="$9" nsdep="${10}" judge="${11}"; shift 11
  local arms=("$@") root="$RUNC/$rootrel" a
  local gendeps=() sp_arms=""
  for a in "${arms[@]}"; do
    if [ "${HAVEJ[$a]:-}" = "done" ]; then
      [ -e "${root/#$RUNC/$RUN}/gen/$a/ALL_DONE" ] || { echo "FATAL: --have $a=done but ${root/#$RUNC/$RUN}/gen/$a/ALL_DONE is missing" >&2; return 2; }
      JID[g99-gen-${tag}-${a}]="done"; sp_arms+="${a}:$(arm_ns "$a") "; echo "[gen] g99-gen-${tag}-${a} is a verified finished output (no dependency)"; continue
    fi
    if [ -n "${HAVEJ[$a]:-}" ]; then
      JID[g99-gen-${tag}-${a}]="${HAVEJ[$a]}"; sp_arms+="${a}:$(arm_ns "$a") "; gendeps+=("${HAVEJ[$a]}"); echo "[gen] g99-gen-${tag}-${a} already submitted: ${HAVEJ[$a]}"; continue
    fi
    local dep="-"
    if [ "$nsdep" != "-" ]; then
      if [ -s "$RUN/logs/nseq_${tag}_DONE" ]; then
        [ "$(cat "$RUN/logs/nseq_${tag}_DONE")" = "0" ] || { echo "FATAL: nseq ended with rc!=0: $RUN/logs/nseq_${tag}_DONE" >&2; return 2; }
        dep="-"   # already finished (n_seq.csv exists; g_gen.sbatch checks that n_seq.csv exists)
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
  # the judgement of s43 is guaranteed by mechanism to come after the selection input (dft/selection_list.json) exists. The upper limit of the wait is 48 h
  [ "$tag" = "s43" ] && jenv+=("G_WAIT_FILE=$RUNC/dft/results/selection_list.json" "G_WAIT_MAX_SEC=172800")
  submit "judge" "g99-judge-${tag}" a_judge.sbatch ix14-23 - - "$jdeps" - - "${jenv[@]}" || return $?
}

# submit_relax TAG ARM FILELIST CIFDIR ALLDONE OUT EXPECT DEP
submit_relax() {
  local tag="$1" a="$2" fl="$3" cd_="$4" ad="$5" out="$6" ex="$7" dep="$8"
  [ -e "${out/#$RUNC/$RUN}" ] && { echo "FATAL: RELAX_OUT already exists (resubmission is forbidden): $out" >&2; return 2; }
  submit "relax" "g99-relax-${tag}-${a}" r_relax_run.sbatch gpuix shard:23 00:30:00 "$dep" 0-3 23 \
    "R_FILELIST=$fl" "R_EXPECT=$ex" "R_CIF_DIR=$cd_" "R_ALLDONE=$ad" \
    "RELAX_CONFIG=${PROJECT_ROOT}/fcc-surface/pipeline/configs/Pt110_cell24.json" "RELAX_FILELIST=$fl" "RELAX_OUT=$out" "RELAX_FMAX=0.01" "RELAX_STEPS=1000" || return $?
}

case "$KIND" in
  A)
    TAG="s$SEED"; ROOTREL="gen_s$SEED"
    if [ "$SKIP_NSEQ" = 1 ]; then
      [ "$(cat "$RUN/logs/nseq_${TAG}_DONE" 2>/dev/null)" = "0" ] && [ -s "$RUN/$ROOTREL/n_seq.csv" ] || { echo "FATAL: --skip-nseq but nseq has not finished with rc=0" >&2; exit 2; }
      NS="done"
    else
      [ -e "$RUN/$ROOTREL/n_seq.csv" ] && { echo "FATAL: $RUN/$ROOTREL/n_seq.csv already exists (A-nseq must not be resubmitted)" >&2; exit 2; }
      submit "nseq" "g99-nseq-${TAG}" a_nseq.sbatch gpuix shard:1 00:20:00 - - 1 \
        "G_ROOT=$RUNC/$ROOTREL" "G_SEED=$SEED" "G_CKPT=$E664_VIEW" "G_EXPECT_STEP=$E664_STEP" "G_TAG=$TAG" "G_TRAIN_CONFIG=$CK42/config.yaml" "G_SPEC_MODE=strict" || exit $?
      NS="${JID[g99-nseq-${TAG}]}"
    fi
    chain_gen_sp_relax "$ROOTREL" "$TAG" "$SEED" "$E664_VIEW" "$E664_STEP" "$CK42/" "$RUNC/$ROOTREL/n_seq.csv" "$CK42/config.yaml" strict "$NS" 1 L1 L2 L3 L4 U || exit $?
    ;;
  B)
    N="${TRAIN_SEED:-43}"     # training seed (default 43 = m43)
    TAG=m$N; ROOTREL=gen_m$N
    CKN="$WTC/outputs/Pt_110_gammatop_cell24_v3reflect_seed$N"
    EXTRA_ENV=("G_TRAIN_SEED=$N")
    # prevent resubmitting a finished output (do not resubmit the old m43 with N=43). Also checked in dry runs
    [ -e "$RUN/$ROOTREL" ] && { echo "FATAL: $RUN/$ROOTREL already exists (resubmission is forbidden)" >&2; exit 2; }
    META="$RUN/ckpt_models/m$N/ckpt_meta.json"
    if [ -s "$META" ] && [ -e "$RUN/ckpt_models/m$N/last.ckpt" ] && [ -s "$RUN/ckpt_models/m$N/config.yaml" ]; then
      MN_STEP=$(/usr/bin/python3 -c "import json,sys; print(int(json.load(open(sys.argv[1]))['expect_global_step']))" "$META") || exit 2
    elif [ "$DRY" = 1 ]; then
      MN_STEP="DRY_B-SEL_UNDONE"    # dry runs only: so that the assembly of the chain can be shown even if B-sel has not been done (a FATAL for real submission below)
      echo "(dry) B-sel not done: ckpt_models/m$N/{last.ckpt,config.yaml,ckpt_meta.json} are missing. G_EXPECT_STEP is shown as $MN_STEP"
    else
      echo "FATAL: B-sel has not been done (ckpt_models/m$N/{last.ckpt,config.yaml,ckpt_meta.json} are missing)" >&2; exit 2
    fi
    [ -e "$RUN/$ROOTREL/n_seq.csv" ] && { echo "FATAL: $RUN/$ROOTREL/n_seq.csv already exists" >&2; exit 2; }
    submit "nseq" "g99-nseq-${TAG}" a_nseq.sbatch gpuix shard:1 00:20:00 - - 1 \
      "G_ROOT=$RUNC/$ROOTREL" "G_SEED=42" "G_CKPT=$RUNC/ckpt_models/m$N" "G_EXPECT_STEP=$MN_STEP" "G_TAG=$TAG" "G_REF_NSEQ=$E_C/results/n_seq.csv" "G_TRAIN_CONFIG=$RUNC/ckpt_models/m$N/config.yaml" "G_SPEC_MODE=seedonly" || exit $?
    NS="${JID[g99-nseq-${TAG}]}"
    chain_gen_sp_relax "$ROOTREL" "$TAG" 42 "$RUNC/ckpt_models/m$N" "$MN_STEP" "$CKN/" "$RUNC/$ROOTREL/n_seq.csv" "$RUNC/ckpt_models/m$N/config.yaml" seedonly "$NS" 1 L1 L2 L3 L4 U || exit $?
    ;;
  C)
    TAG=gs; ROOTREL=gen_gs
    if [ -e "$RUN/$ROOTREL/n_seq.csv" ]; then
      if [ "$SKIP_NSEQ" = 1 ] && cmp -s "$RUN/$ROOTREL/n_seq.csv" ${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/n_seq.csv; then echo "(skip-nseq) $ROOTREL/n_seq.csv equals that of E_. Not copying"
      else echo "FATAL: $RUN/$ROOTREL/n_seq.csv already exists (continue only when it equals that of E_ with --skip-nseq)" >&2; exit 2; fi
    elif [ "$DRY" = 1 ]; then echo "(dry) cp E_/results/n_seq.csv -> $ROOTREL/n_seq.csv"; else
      cp --update=none ${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/n_seq.csv "$RUN/$ROOTREL/n_seq.csv" && cmp "$RUN/$ROOTREL/n_seq.csv" ${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/n_seq.csv || { echo "FATAL: copying or the match check of n_seq.csv failed" >&2; exit 2; }
    fi
    chain_gen_sp_relax "$ROOTREL" "$TAG" 42 "$E664_VIEW" "$E664_STEP" "$CK42/" "$RUNC/$ROOTREL/n_seq.csv" "$CK42/config.yaml" strict - 0 L3_gs1 L3_gs4 L4_gs1 L4_gs4 || exit $?
    ;;
  J43)   # re-submit only the judge job of s43 (point the wait file to dft/results/selection_list.json, the actual output location of the DFT owner. The dependency is the one of the old judge line as it is)
    TSV43=$(ls "$RUN"/logs/submit_A_s43_*.tsv | grep -v _dry | head -n 1)
    DEP43=$(awk -F'\t' '$2=="g99-judge-s43"{print $4}' "$TSV43")
    [ -n "$DEP43" ] || { echo "FATAL: cannot read the dependency of the old judge line" >&2; exit 2; }
    submit "judge" "g99-judge-s43" a_judge.sbatch ix14-23 - - "$DEP43" - - "G_ROOT=$RUNC/gen_s43" "G_TAG=s43" "G_WAIT_FILE=$RUNC/dft/results/selection_list.json" "G_WAIT_MAX_SEC=172800" || exit $?
    ;;
  AC6)
    submit "ac6" "g99-nseq-ac6s42" a_nseq.sbatch gpuix shard:1 00:20:00 - - 1 \
      "G_ROOT=$RUNC/tmp/ac6_seed42" "G_SEED=42" "G_CKPT=$E664_VIEW" "G_EXPECT_STEP=$E664_STEP" "G_TAG=ac6s42" "G_REF_NSEQ=$E_C/results/n_seq.csv" "G_TRAIN_CONFIG=$CK42/config.yaml" "G_SPEC_MODE=strict" || exit $?
    ;;
  CTRL)
    for a in L3 L4 U; do
      [ -n "${HAVEJ[$a]:-}" ] && { echo "[ctrl] $a is skipped because of --have (${HAVEJ[$a]})"; continue; }
      submit_relax ctrl "$a" "$E_C/gen/$a/filelist.txt" "$E_C/gen/$a" "$E_C/gen/$a/ALL_DONE" "$RUNC/ctrl_relax/relax/$a" "$(arm_ns "$a")" - || exit $?
    done
    ;;
esac
echo "=== done. Record: $TSV"
cat "$TSV"
