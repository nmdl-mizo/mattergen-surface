# 20261112_jjap-audit-reanalysis

設計図 `${PROJECT_ROOT}/fcc-surface/docs/design/129_jjap_audit_reanalysis_and_dipole_sensitivity.md` の Part A（既存 CSV/JSON の記述的再解析 R1〜R6）。Part B（DFT）は別 run。

- 実行: `cd scripts && for s in r*.py; do ulimit -v 4000000; timeout 600 /usr/bin/python3 $s || exit 1; done`（/usr/bin/python3・標準ライブラリのみ）
- 共通部: `scripts/common.py`（hit・TIER・bootstrap。hit の正本は runs/20261031_v3-nontrain-confirm/scripts/v105_gate.py）
- 結果: `results/`（r1〜r6 と、AC 照合の生出力 `witness_A.txt`）
- N9 の再計算: `${PROJECT_ROOT}/fcc-surface/paper/jjap-pt-surface/scratch/n09_fisher_recompute.py`
