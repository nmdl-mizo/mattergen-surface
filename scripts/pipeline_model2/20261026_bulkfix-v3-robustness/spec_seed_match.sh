#!/bin/bash
# spec_seed_match.sh — 設計図101 §3-C（R8・C17）: spec_card gate の seedonly 照合を1本の関数にまとめた（g_gen.sbatch と a_nseq.sbatch が source する）。
# 元は両ファイルに同じ行があった: 最終行が "SPEC_CARD: FAIL binding_mismatch=seed expected=42 actual=43" で、': NG(' の行がちょうど 1 本。
# 使い方: . spec_seed_match.sh ; spec_seed_match <spec_card gate のログ>   （source するだけでは何も実行しない）
#   学習 seed は環境変数 G_TRAIN_SEED（既定 43。m43 の動作のまま）。照合する最終行 = "SPEC_CARD: FAIL binding_mismatch=seed expected=42 actual=${G_TRAIN_SEED:-43}"。
# 戻り値: 0=一致（NG 行がちょうど 1 本で、最終行が上の文字列と完全一致） / 1=不一致 / 2=G_TRAIN_SEED が整数でない。
# 副作用: 呼び出し側のエラーメッセージ用に SPEC_SEED_LAST（最終行）・SPEC_SEED_NG（NG 行数）・SPEC_SEED_EXPECT（期待した最終行）を設定する。
spec_seed_match() {
  local log="${1:?spec_seed_match: ログのパスが必要}" seed="${G_TRAIN_SEED:-43}"
  case "$seed" in ''|*[!0-9]*) echo "FATAL: G_TRAIN_SEED は整数: '$seed'" >&2; return 2 ;; esac
  SPEC_SEED_LAST=$(tail -n 1 "$log")
  SPEC_SEED_NG=$(grep -c ': NG(' "$log" || true)
  SPEC_SEED_EXPECT="SPEC_CARD: FAIL binding_mismatch=seed expected=42 actual=${seed}"
  [ "$SPEC_SEED_LAST" = "$SPEC_SEED_EXPECT" ] && [ "$SPEC_SEED_NG" -eq 1 ]
}
