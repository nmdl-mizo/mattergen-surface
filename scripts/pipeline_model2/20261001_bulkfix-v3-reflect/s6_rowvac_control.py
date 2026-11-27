#!/usr/bin/env python
"""Positive control for the row vacancy count (definition of SRC/scripts/rowvac.py).

Using the ideal 8 sites of the top layer of the clean slab SRC/templates/N56.cif as the reference, count the vacancies per row of N56.cif, N52_MR.cif and N52_nonMR.cif.
Expected (values before relaxation; the templates are relaxed, so if they deviate, report the values and stop): N56=(0,0), N52_MR=(4,0), N52_nonMR=(2,2).
If only the order of the rows (row id in ascending x) differs and the multisets agree, this is shown separately as an ordering difference (the match is judged with exact tuples;
agreement of the multisets is for reference). Runs on CPU (only ase and numpy).
Usage (python of mace-mh): python s6_rowvac_control.py --src <SRC> --out <V3>/results/aux_rowvac_control.json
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
        print(f"{name:16s} N={len(a)} row_vac_counts={counts} expected={e} -> {'OK' if exact else ('NG (order differs only)' if multiset else 'NG')}")
        ok_all &= exact
        report_stop |= not multiset
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"control {'PASS' if ok_all else 'FAIL (mismatch; report the values and stop)'} -> {args.out}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(2)
