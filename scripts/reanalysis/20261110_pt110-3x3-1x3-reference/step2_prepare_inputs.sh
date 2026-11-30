#!/bin/bash
# spec126 Step 2-1: Put in inputs/one_by_three/ the same KPOINTS and POTCAR as clean_110 and an INCAR with only the SYSTEM line added.
# POSCAR is made by step0_make_structure.py. The input source directory is read only.
set -euo pipefail
SRC=${PROJECT_ROOT}/pt-surface-model-for-paper/11_dft/output/gen-epasurf-s42-20260808/relax_trackg/clean_110
DST=${PROJECT_ROOT}/fcc-surface/runs/20261110_pt110-3x3-1x3-reference/inputs/one_by_three
RES=${PROJECT_ROOT}/fcc-surface/runs/20261110_pt110-3x3-1x3-reference/results
test -s "$DST/POSCAR"
cp "$SRC/KPOINTS" "$DST/KPOINTS"
cp "$SRC/POTCAR" "$DST/POTCAR"
{ echo "SYSTEM = pt110_3x3_ideal_1x3_missing_row"; cat "$SRC/INCAR"; } > "$DST/INCAR"
# ASCII check (D23)
if LC_ALL=C grep -nP '[^\x00-\x7F]' "$DST/INCAR" "$DST/KPOINTS" >/dev/null; then echo "ERROR: non-ASCII in INCAR/KPOINTS" >&2; exit 1; fi
{
  echo "# diff -u clean_110/INCAR inputs/one_by_three/INCAR  ($(date +%F))"
  diff -u "$SRC/INCAR" "$DST/INCAR" || true
  echo
  echo "# diff clean_110/KPOINTS vs one_by_three/KPOINTS: $(diff -q "$SRC/KPOINTS" "$DST/KPOINTS" >/dev/null && echo identical || echo DIFFERENT)"
  echo "# cmp clean_110/POTCAR vs one_by_three/POTCAR: $(cmp -s "$SRC/POTCAR" "$DST/POTCAR" && echo identical || echo DIFFERENT)"
  echo "# sha256 POTCAR: $(sha256sum "$DST/POTCAR" | cut -d' ' -f1)"
  echo "# INCAR changed lines other than the added SYSTEM line: $(diff "$SRC/INCAR" "$DST/INCAR" | grep -E '^[<>]' | grep -vc '^> SYSTEM = ')"
} > "$RES/step2_input_diff.txt"
cat "$RES/step2_input_diff.txt"
