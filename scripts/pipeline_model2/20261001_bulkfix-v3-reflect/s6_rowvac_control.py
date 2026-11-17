#!/usr/bin/env python
"""設計図71 §5 AC-S6-3: 行の空孔数の陽性対照（SRC/scripts/rowvac.py の定義）。

清浄スラブ SRC/templates/N56.cif の最上層の理想 8 サイトを基準に、N56.cif・N52_MR.cif・N52_nonMR.cif の行ごとの空孔数を数える。
期待（D65 AC-A15。緩和前の値で、テンプレートは緩和後なので、ずれたら値を報告して止まる）: N56=(0,0)、N52_MR=(4,0)、N52_nonMR=(2,2)。
行の並び（行 id は x 昇順）が違うだけで多重集合が同じ場合は、並びの違いとして別に表示する（一致の判定は厳密なタプルで行い、
多重集合の一致は参考値）。CPU で実行する（ase・numpy のみ）。
使い方（mace-mh の python）: python s6_rowvac_control.py --src <SRC> --out <V3>/results/aux_rowvac_control.json
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src = Path(args.src)
    sys.path.insert(0, str(src / "scripts"))
    import rowvac  # noqa: E402
    from ase.io import read  # noqa: E402

    clean = read(src / "templates" / "N56.cif")
    sites, rid = rowvac.top_layer_sites(clean, 2, 4)
    print(f"clean=N56.cif n_sites={len(sites)} n_rows={int(rid.max()) + 1} row_sizes={[int((rid == r).sum()) for r in range(int(rid.max()) + 1)]} "
          f"EMPTY_DIST={rowvac.EMPTY_DIST} COL_TOL={rowvac.COL_TOL}")
    exp = {"N56.cif": (0, 0), "N52_MR.cif": (4, 0), "N52_nonMR.cif": (2, 2)}
    res, ok_all, report_stop = {}, True, False
    for name, e in exp.items():
        a = read(src / "templates" / name)
        counts = tuple(rowvac.row_vac_counts(a, sites, rid))
        exact = counts == e
        multiset = sorted(counts) == sorted(e)
        res[name] = dict(N=len(a), counts=list(counts), expected=list(e), exact=exact, multiset_equal=multiset)
        print(f"{name:16s} N={len(a)} row_vac_counts={counts} expected={e} -> {'OK' if exact else ('NG（並びのみ違う）' if multiset else 'NG')}")
        ok_all &= exact
        report_stop |= not multiset
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"AC-S6-3 {'PASS' if ok_all else 'FAIL（ずれ。値を報告して止まる）'} -> {args.out}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(2)
