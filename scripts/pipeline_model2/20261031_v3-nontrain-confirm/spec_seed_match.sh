#!/bin/bash
# spec_seed_match.sh - the seedonly check of the spec_card gate collected into one function (sourced by g_gen.sbatch and a_nseq.sbatch).
# Originally both files had the same lines: the last line is "SPEC_CARD: FAIL binding_mismatch=seed expected=42 actual=43" and there is exactly one line containing ': NG('.
# Usage: . spec_seed_match.sh ; spec_seed_match <log of spec_card gate>   (sourcing alone executes nothing)
#   The training seed is the environment variable G_TRAIN_SEED (default 43, the behaviour of m43). The last line to match = "SPEC_CARD: FAIL binding_mismatch=seed expected=42 actual=${G_TRAIN_SEED:-43}".
# Return value: 0 = match (exactly one NG line and the last line equals the string above exactly) / 1 = mismatch / 2 = G_TRAIN_SEED is not an integer.
# Side effects: sets SPEC_SEED_LAST (last line), SPEC_SEED_NG (number of NG lines) and SPEC_SEED_EXPECT (the expected last line) for the error messages of the caller.
spec_seed_match() {
  local log="${1:?spec_seed_match: the path of the log is required}" seed="${G_TRAIN_SEED:-43}"
  case "$seed" in ''|*[!0-9]*) echo "FATAL: G_TRAIN_SEED must be an integer: '$seed'" >&2; return 2 ;; esac
  SPEC_SEED_LAST=$(tail -n 1 "$log")
  SPEC_SEED_NG=$(grep -c ': NG(' "$log" || true)
  SPEC_SEED_EXPECT="SPEC_CARD: FAIL binding_mismatch=seed expected=42 actual=${seed}"
  [ "$SPEC_SEED_LAST" = "$SPEC_SEED_EXPECT" ] && [ "$SPEC_SEED_NG" -eq 1 ]
}
