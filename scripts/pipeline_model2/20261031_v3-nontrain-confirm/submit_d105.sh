#!/bin/bash
# submit_d105.sh - submission script of the confirmation (run on the login host; no computation; sbatch goes through ssh). Adapted from submit() of the robustness evaluation's submit_chain.sh.
# Chain (10 seeds 45-54 x arms L3, L4, U, 128 samples each):
#   gen (30 jobs) -> [only for gen on gpuxx: wait job w_wait_gen (ix14-23)] -> relax (array 0-3 per arm, 30 of them) / sp (one per seed, 10 of them) -> agg (array 0-9) -> gate
#   Generation: L3 = G_TKEY 3, gs 2.0; L4 = G_TKEY 4, gs 2.0; U = G_TKEY 2, gs 0.0 (not used as a condition). G_NS=128, G_NSEQ=gen_s<seed>/n_seq.csv (U also uses the first 128 rows), G_SPEC_MODE=strict.
#         The ckpt is the same v3 epoch 664 as in s43 and s44 of the robustness evaluation (EV/ckpt_models/e664, global_step 8645, prefix ..._seed42/).
#   gen on gpuix: -p gpuix --gres=shard:30 --time 04:30:00 (gpuix submit host). gen on gpuxx: -p gpuxx --gres=gpu:1, no --time (CPU-cluster submit host. afterok cannot be set across clusters, so it goes through the wait job).
#   relax (shard:23, 00:30:00, array 0-3), sp (shard:10, 00:30:00), agg/gate (CPU of ix14-23) go to the gpuix submit host. sbatch to gpuix gets --exclude=gpu6,gpu10 (nvidia-smi rc=18) as a union with the EXCLUDE of preflight.
# Usage:
#   DRY_RUN=1 submit_d105.sh [--gpuxx-seeds none|all|50,51,...] [--allow-flag]     only echoes sbatch (no ssh. No preflight either. D105_PREFLIGHT_IN_DRY=1 runs only preflight)
#   submit_d105.sh --gpuxx-seeds 50,51,52,53,54 [--allow-flag]                       real submission (preflight is required for every job. Stop unless PASS)
#   --gpuxx-seeds   send the gen of the 3 arms of those seeds to gpuxx (default none = all on gpuix). Nodes added by --exclude (gpuix only). --allow-flag: pass only the same allowed FLAGs as submit_chain.sh of the robustness evaluation (no free slot, card_not_found).
# Preconditions of real submission (checked by mechanism): logs/d105_freeze.txt, d105_seed_check.py PASS, card validate and the prefix of content_sha256, gen_s<seed>/n_seq.csv, and no existing gen/ or DONE.
# Output: stdout and logs/submit_d105_<date time>[_dry].tsv.
set -uo pipefail
RUN=${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm      # login-host view
RUNC=${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm         # compute-node view
E_C=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval              # evaluation run (read-only)
WTC=${MATTERGEN_MODEL2}
PF=${PROJECT_ROOT}/bin/job_preflight.sh
DRY="${DRY_RUN:-0}"
GPUXX_SEEDS="none" ALLOW_FLAG=0 EXTRA_EXCL="gpu6,gpu10"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --gpuxx-seeds) GPUXX_SEEDS="${2:?}"; shift 2 ;;
    --allow-flag) ALLOW_FLAG=1; shift ;;
    --exclude) EXTRA_EXCL="${EXTRA_EXCL},${2:?}"; shift 2 ;;
    --dry) DRY=1; shift ;;
    *) echo "FATAL: unknown argument $1" >&2; exit 2 ;;
  esac
done
case "$DRY" in 0|1) : ;; *) echo "FATAL: DRY_RUN must be 0|1: $DRY" >&2; exit 2 ;; esac
SEEDS=(45 46 47 48 49 50 51 52 53 54)
ARMS=(L3 L4 U)
declare -A ONXX
case "$GPUXX_SEEDS" in
  none) : ;;
  all) for s in "${SEEDS[@]}"; do ONXX[$s]=1; done ;;
  *) IFS=, read -ra _xs <<< "$GPUXX_SEEDS"; for s in "${_xs[@]}"; do
       [[ " ${SEEDS[*]} " == *" $s "* ]] || { echo "FATAL: --gpuxx-seeds contains a seed outside 45-54: $s" >&2; exit 2; }; ONXX[$s]=1; done ;;
esac

# ---- precondition checks (FATAL only for real submission; warnings in dry runs) ----
pre_fail() { if [ "$DRY" = 1 ]; then echo "(dry) warning: $1" >&2; else echo "FATAL: $1" >&2; exit 2; fi; }
CARD=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml
/usr/bin/python3 -I ${PROJECT_ROOT}/bin/spec_card.py validate "$CARD" > /dev/null || pre_fail "spec_card validate failed"
grep -q 'content_sha256: d282a08f20bd' "$CARD" || pre_fail "content_sha256 of the card does not start with d282a08f20bd (not the same card as s43, s44 and m44 of the robustness evaluation)"
FRZ="$RUN/logs/d105_freeze.txt"
{ [ -s "$FRZ" ] && grep -q '^design_sha256=' "$FRZ" && grep -q '^v105_gate_sha256=' "$FRZ" && grep -q '^witness_result=PASS' "$FRZ"; } || pre_fail "the freeze record $FRZ is missing or incomplete (design_sha256, v105_gate_sha256 and witness_result=PASS are required)"
if [ -s "$FRZ" ]; then
  want=$(awk -F= '/^v105_gate_sha256=/{print $2}' "$FRZ"); have=$(sha256sum "$RUN/scripts/v105_gate.py" | cut -d' ' -f1)
  [ "$want" = "$have" ] || pre_fail "sha256 of v105_gate.py differs from the freeze record (changed after the freeze): record $want / actual $have"
fi
/usr/bin/python3 -I "$RUN/scripts/d105_seed_check.py" > /dev/null || pre_fail "d105_seed_check.py failed"
for s in "${SEEDS[@]}"; do
  [ -s "$RUN/gen_s$s/n_seq.csv" ] || pre_fail "gen_s$s/n_seq.csv is missing"
  [ -e "$RUN/gen_s$s/gen" ] && pre_fail "$RUN/gen_s$s/gen already exists (resubmission is forbidden)"
  for a in "${ARMS[@]}"; do [ -e "$RUN/logs/gen_s${s}_${a}_DONE" ] && pre_fail "gen_s${s}_${a}_DONE already exists (resubmission is forbidden)"; done
done

TS=$(date +%Y%m%d_%H%M%S)
TSV="$RUN/logs/submit_d105_${TS}$([ "$DRY" = 1 ] && echo _dry).tsv"
mkdir -p "$RUN/logs"
printf 'stage\tjobname\tjobid\tdependency\thost\tpartition\tgres\ttime\tarray\tpreflight\texclude\n' > "$TSV"
DRYN=0
declare -A JID
declare -a ALLDEPS=()

# submit STAGE JOBNAME SCRIPT HOST PARTITION GRES TIME DEP ARRAY VRAM [VAR=VAL ...]   (CPU jobs use GRES=- TIME=- VRAM=-)
submit() {
  local stage="$1" name="$2" script="$3" host="$4" part="$5" gres="$6" tm="$7" dep="$8" arr="$9" vram="${10}"; shift 10
  local pfa=(-s "$RUN/scripts/$script" -H "$host" -p "$part" "--job-name=$name")
  [ "$tm" != "-" ] && pfa+=("--time=$tm")
  [ "$arr" != "-" ] && pfa+=(-a "$arr")
  if [ "$vram" = "-" ]; then pfa+=(--no-vacancy); else pfa+=(-r "$vram" --pending-ok); fi
  [ "$gres" = "gpu:1" ] && pfa+=(-g 1)
  local pflog="$RUN/logs/preflight_${name}.txt" prc=0 last="(dry: preflight omitted)" attempt excl=""
  if [ "$DRY" != 1 ] || [ "${D105_PREFLIGHT_IN_DRY:-0}" = 1 ]; then
    for attempt in 1 2 3; do
      "$PF" "${pfa[@]}" > "$pflog" 2>&1
      prc=$?; last=$(tail -n 1 "$pflog")
      grep -q $'\xe7\x85\xa7\xe4\xbc\x9a\xe4\xb8\x8d\xe8\x83\xbd' "$pflog" || break   # the byte string is the Japanese phrase for "query impossible" that job_preflight.sh prints
      echo "  (preflight query impossible -> re-run $attempt/3)"; sleep 5
    done
    excl=$(grep -m1 '^EXCLUDE=' "$pflog" | sed 's/^EXCLUDE=//' || true)
  fi
  # Do not pass the EXCLUDE of preflight to gpuxx (preflight may list the node name gpuxx of the gpuxx partition as an exclusion candidate because of free VRAM, but it is a single-node partition, so excluding it would make the job unable to run).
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
      vac_none=$'\xe7\xa9\xba\xe3\x81\x8d\xe3\x81\xaa\xe3\x81\x97'; bad=$(printf '%s\n' "$nonok" | grep -v "^CHECK vacancy: FLAG(${vac_none}" | grep -v '^CHECK spec-card: FLAG(CARD_FAIL:card=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml card_not_found)$' | grep . || true)   # vac_none is the Japanese phrase "no free slot" printed by job_preflight.sh, written as bytes
      if [ -z "$bad" ]; then echo "  (only allowed FLAGs: $(printf '%s' "$nonok" | tr '\n' '|'))"
      else echo "FATAL: the FLAG breakdown is outside the allowed range:"; printf '%s\n' "$bad"; return 4; fi
    else
      echo "FATAL: preflight is not PASS. Stopping ($pflog)"; grep -v ': OK' "$pflog" | head -20; return 4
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
    jid=$(ssh "$host" "$cmd") || { echo "FATAL: sbatch failed: $name" >&2; return 5; }
    jid="${jid%%;*}"
  fi
  JID[$name]="$jid"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$stage" "$name" "$jid" "$dep" "$host" "$part" "$gres" "$tm" "$arr" "$last" "${excl:--}" >> "$TSV"
  echo "  -> jobid=$jid dep=$dep"
}

# common constants (values written in ckpt_meta.json of EV; the same as s43 and s44 of the robustness evaluation)
E664_VIEW="$E_C/ckpt_models/e664"
E664_STEP=$(/usr/bin/python3 -I -c "import json; print(int(json.load(open('${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/ckpt_meta.json'))['e664']['global_step']))") || exit 2
CK42="$WTC/outputs/Pt_110_gammatop_cell24_v3reflect_seed42"
[ "$E664_STEP" = "8645" ] || { echo "FATAL: global_step=$E664_STEP of e664 is not 8645" >&2; exit 2; }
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
      # afterok cannot be set across clusters: a wait job on a CPU node of the gpuix cluster (it watches gen_<TAG>_<ARM>_DONE=0 and ALL_DONE on NFS). Upper limit 24 h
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
    [ -e "$RUN/gen_s$s/relax/$a" ] && { echo "FATAL: relax/$a already exists (resubmission is forbidden)" >&2; exit 2; }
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
echo "=== done (dry=$DRY). gen=$n_gen wait=$n_wait relax=$n_relax sp=$n_sp agg=1 gate=1  seeds sent to gpuxx: ${!ONXX[*]}"
echo "=== record: $TSV"
