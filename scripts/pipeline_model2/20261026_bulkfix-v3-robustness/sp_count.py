#!/usr/bin/env python
"""sp_count.py — p1_s4_sp.py が書く単点 CSV（file,energy_eV,n_atoms）の件数を **整数 1 つだけ**標準出力へ出す（設計図72 §5b(ii) E_sp の有限性）。
使い方: sp_count.py <csv> rows|nerr
  rows : データ行数（csv モジュールで数える。ERR メッセージ中の改行・カンマで行数がずれない）
  nerr : energy_eV 列が「有限の実数に読めない」行の数（`ERR:...`・nan・inf・空）。防ぎたい危険は「失敗・非有限のエネルギーが黙って集計に入ること」なので、
         文字列 "ERR" の出現ではなく値の読み取り結果で判定する（LESSONS C19）。
読めない（ファイル無し・列 energy_eV 無し）ときは何も出さず rc=2（呼び出し側は fail-closed にする）。
"""
import csv
import math
import sys


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[2] not in ("rows", "nerr"):
        print("usage: sp_count.py <csv> rows|nerr", file=sys.stderr)
        return 2
    try:
        with open(sys.argv[1], newline="") as fp:
            rd = csv.DictReader(fp)
            if rd.fieldnames is None or "energy_eV" not in rd.fieldnames:
                print(f"energy_eV 列が無い: {rd.fieldnames}", file=sys.stderr)
                return 2
            rows = [r for r in rd if any((v or "").strip() for v in r.values())]
    except OSError as ex:
        print(f"読めない: {ex}", file=sys.stderr)
        return 2

    def finite(s):
        try:
            return math.isfinite(float(s))
        except (TypeError, ValueError):
            return False

    print(len(rows) if sys.argv[2] == "rows" else sum(0 if finite(r["energy_eV"]) else 1 for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
