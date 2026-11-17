#!/bin/bash
# b_sel.sh — 設計図99 §3-B 3.（B-sel）+ AC-4 の検査。prod の DONE を確認してから手動で実行する（直 SSH の学習は SLURM の外なので afterok が使えない）。統括機で実行（計算ではない。/usr/bin/python3・標準ライブラリのみ）。
# やること: (1) prod が rc=0・完了マーカあり・periodic-epoch=749-step=9750.ckpt（期待 global_step 9750 = 750 × ceil(810/64) = 750 × 13）があることを確認
#          (2) spec_card check-config で不一致が seed(42→B_SEED) の 1 件だけであることを確認（AC-4。それ以外が 1 件でもあれば FATAL）
#          (3) b_sel_ckpt.py で ckpt を選び、ckpt_models/m${B_SEED}/{last.ckpt,config.yaml,ckpt_meta.json} と results/ckpt_select_m${B_SEED}.json を作る（AC-5。v3 seed42 の ckpt が選ばれたら FATAL）
# 設計図101 §3-B: 環境変数 B_SEED（既定 43。未指定のときの動作は従来と同じ）で seed を引数化した。
#   B_SEED=43（既定）: DONE は logs/b_ft_prod_DONE、生ログは logs/ac4.txt・logs/b_sel.txt、tmp は tmp/b_sel_check_config.txt（従来どおり）。
#   B_SEED=44 など: DONE は logs/b_ft_prod_seed${B_SEED}_DONE。m43 の記録を上書きしないよう、生ログも logs/ac4_m${B_SEED}.txt・logs/b_sel_m${B_SEED}.txt、
#                   tmp は tmp/b_sel_check_config_m${B_SEED}.txt に分ける（実装者判断。設計図101 §3-B の列挙に無いが、既存の生ログの上書きを避けるため）。
#   B_SEL_DRY=1: 解決したパスと実行する引数を表示して rc=0 で終わる（何も読まず・書かず・実行しない。設計図101 AC-2 の witness 用）。
# 出力（生ログ）: logs/ac4*.txt（(1)(2)）、logs/b_sel*.txt（(3)）。使い方: [B_SEED=N] bash b_sel.sh
set -uo pipefail
RUN=${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness
B_SEED="${B_SEED:-43}"
case "$B_SEED" in ''|*[!0-9]*) echo "FATAL: B_SEED は整数: '$B_SEED'" >&2; exit 2 ;; esac
[ "$B_SEED" != "42" ] || { echo "FATAL: B_SEED=42 は v3 本番の系統。選定しない" >&2; exit 2; }
OUT=${PROJECT_ROOT}/mattergen/.claude/worktrees/bulkfix-cell23/outputs/Pt_110_gammatop_cell24_v3reflect_seed${B_SEED}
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
  echo "[dry] check-config: --config $OUT/config.yaml > $CHK_TXT ; 期待する NG 行 = '$EXPECT_NG'"
  echo "[dry] logs: AC4_LOG=$AC4_LOG SEL_LOG=$SEL_LOG"
  echo "[dry] b_sel_ckpt.py ${SEL_ARGS[*]}"
  exit 0
fi
{
  echo "# AC-4 検査 $(date -Iseconds)"
  [ -s "$DONE_FILE" ] && [ "$(cat "$DONE_FILE")" = "0" ] || { echo "FATAL: prod の DONE が rc=0 でない（$(cat "$DONE_FILE" 2>/dev/null)）"; exit 2; }
  echo "prod DONE rc=0"
  [ -e "$OUT/B_FT_prod_ALL_DONE" ] || { echo "FATAL: $OUT/B_FT_prod_ALL_DONE が無い"; exit 2; }
  echo "完了マーカ: $(cat "$OUT/B_FT_prod_ALL_DONE")"
  PER=$(find "$OUT" -name 'periodic-epoch=749-step=9750.ckpt' | head -n 1)
  [ -n "$PER" ] || { echo "FATAL: periodic-epoch=749-step=9750.ckpt が無い（期待 global_step 9750 に届いていない）"; exit 2; }
  echo "最終 ckpt: $PER（global_step 9750 = 750 × 13）"
  /usr/bin/python3 ${PROJECT_ROOT}/bin/spec_card.py check-config "$CARD" --config "$OUT/config.yaml" > "$CHK_TXT" 2>&1
  grep -v ': OK' "$CHK_TXT"
  n_ng=$(grep -c ': NG(' "$CHK_TXT" || true)
  [ "$n_ng" -eq 1 ] && grep -qF "${EXPECT_NG})" "$CHK_TXT" || { echo "FATAL: 不一致が seed(42→${B_SEED}) の 1 件だけでない（NG 行数=$n_ng）"; exit 2; }
  echo "AC-4 OK: check-config の不一致は seed(42→${B_SEED}) の 1 件だけ"
} 2>&1 | tee "$AC4_LOG"
[ "${PIPESTATUS[0]}" -eq 0 ] || exit 2
/usr/bin/python3 -I "$RUN/scripts/b_sel_ckpt.py" "${SEL_ARGS[@]}" 2>&1 | tee "$SEL_LOG"
exit "${PIPESTATUS[0]}"
