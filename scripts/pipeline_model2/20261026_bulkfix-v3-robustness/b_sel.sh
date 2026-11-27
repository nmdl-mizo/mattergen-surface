#!/bin/bash
# b_sel.sh - ckpt selection and its checks. Run manually after confirming the DONE of prod (afterok cannot be used because direct-SSH training is outside SLURM). Run on the login host (not a computation; /usr/bin/python3 and the standard library only).
# What it does: (1) confirm that prod has rc=0, the completion marker, and periodic-epoch=749-step=9750.ckpt (expected global_step 9750 = 750 x ceil(810/64) = 750 x 13)
#          (2) confirm with spec_card check-config that the only mismatch is the one for the seed (42 -> B_SEED) (FATAL if there is even one other)
#          (3) select the ckpt with b_sel_ckpt.py and create ckpt_models/m${B_SEED}/{last.ckpt,config.yaml,ckpt_meta.json} and results/ckpt_select_m${B_SEED}.json (FATAL if the ckpt of v3 seed42 is selected)
# The seed is parameterized with the environment variable B_SEED (default 43; the behaviour when it is not given is the same as before).
#   B_SEED=43 (default): DONE is logs/b_ft_prod_DONE, the raw logs are logs/ac4.txt and logs/b_sel.txt, and tmp is tmp/b_sel_check_config.txt (as before).
#   B_SEED=44 etc.: DONE is logs/b_ft_prod_seed${B_SEED}_DONE. So as not to overwrite the record of m43, the raw logs are also split into logs/ac4_m${B_SEED}.txt and logs/b_sel_m${B_SEED}.txt,
#                   and tmp into tmp/b_sel_check_config_m${B_SEED}.txt (implementer's choice; to avoid overwriting the existing raw logs).
#   B_SEL_DRY=1: print the resolved paths and the arguments to run and finish with rc=0 (reads, writes and runs nothing).
# Output (raw logs): logs/ac4*.txt ((1) and (2)), logs/b_sel*.txt ((3)). Usage: [B_SEED=N] bash b_sel.sh
set -uo pipefail
RUN=${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness
B_SEED="${B_SEED:-43}"
case "$B_SEED" in ''|*[!0-9]*) echo "FATAL: B_SEED must be an integer: '$B_SEED'" >&2; exit 2 ;; esac
[ "$B_SEED" != "42" ] || { echo "FATAL: B_SEED=42 is the line of the v3 production run. Not selecting" >&2; exit 2; }
OUT=${MATTERGEN_MODEL2}/outputs/Pt_110_gammatop_cell24_v3reflect_seed${B_SEED}
CARD=${PROJECT_ROOT}/fcc-surface/docs/model-specs/bulkfix-v3-pt110.yaml
if [ "$B_SEED" = "43" ]; then
  DONE_NAME=b_ft_prod_DONE; AC4_LOG="$RUN/logs/ac4.txt"; SEL_LOG="$RUN/logs/b_sel.txt"; CHK_TXT="$RUN/tmp/b_sel_check_config.txt"
else
  DONE_NAME=b_ft_prod_seed${B_SEED}_DONE; AC4_LOG="$RUN/logs/ac4_m${B_SEED}.txt"; SEL_LOG="$RUN/logs/b_sel_m${B_SEED}.txt"; CHK_TXT="$RUN/tmp/b_sel_check_config_m${B_SEED}.txt"
fi
DONE_FILE="$RUN/logs/$DONE_NAME"
EXPECT_NG="binding_mismatch=seed expected=42 actual=${B_SEED}"
SEL_ARGS=(--out-dir "$OUT" --json "$RUN/results/ckpt_select_m${B_SEED}.json" --view-dir "$RUN/ckpt_models/m${B_SEED}" --meta "$RUN/ckpt_models/m${B_SEED}/ckpt_meta.json" --expect-root "$OUT")
if [ "${B_SEL_DRY-0}" = "1" ]; then
  echo "[dry] B_SEED=$B_SEED"
  echo "[dry] OUT=$OUT"
  echo "[dry] DONE_FILE=$DONE_FILE"
  echo "[dry] marker=$OUT/B_FT_prod_ALL_DONE"
  echo "[dry] periodic=find $OUT -name periodic-epoch=749-step=9750.ckpt"
  echo "[dry] check-config: --config $OUT/config.yaml > $CHK_TXT ; expected NG line = '$EXPECT_NG'"
  echo "[dry] logs: AC4_LOG=$AC4_LOG SEL_LOG=$SEL_LOG"
  echo "[dry] b_sel_ckpt.py ${SEL_ARGS[*]}"
  exit 0
fi
{
  echo "# check $(date -Iseconds)"
  [ -s "$DONE_FILE" ] && [ "$(cat "$DONE_FILE")" = "0" ] || { echo "FATAL: DONE of prod is not rc=0 ($(cat "$DONE_FILE" 2>/dev/null))"; exit 2; }
  echo "prod DONE rc=0"
  [ -e "$OUT/B_FT_prod_ALL_DONE" ] || { echo "FATAL: $OUT/B_FT_prod_ALL_DONE is missing"; exit 2; }
  echo "completion marker: $(cat "$OUT/B_FT_prod_ALL_DONE")"
  PER=$(find "$OUT" -name 'periodic-epoch=749-step=9750.ckpt' | head -n 1)
  [ -n "$PER" ] || { echo "FATAL: periodic-epoch=749-step=9750.ckpt is missing (the expected global_step 9750 was not reached)"; exit 2; }
  echo "final ckpt: $PER (global_step 9750 = 750 x 13)"
  /usr/bin/python3 ${PROJECT_ROOT}/bin/spec_card.py check-config "$CARD" --config "$OUT/config.yaml" > "$CHK_TXT" 2>&1
  grep -v ': OK' "$CHK_TXT"
  n_ng=$(grep -c ': NG(' "$CHK_TXT" || true)
  [ "$n_ng" -eq 1 ] && grep -qF "${EXPECT_NG})" "$CHK_TXT" || { echo "FATAL: the mismatch is not exactly the one for the seed (42 -> ${B_SEED}) (NG lines=$n_ng)"; exit 2; }
  echo "check OK: the only mismatch of check-config is the one for the seed (42 -> ${B_SEED})"
} 2>&1 | tee "$AC4_LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || exit 2
/usr/bin/python3 -I "$RUN/scripts/b_sel_ckpt.py" "${SEL_ARGS[@]}" 2>&1 | tee "$SEL_LOG"
exit "${PIPESTATUS[0]}"
