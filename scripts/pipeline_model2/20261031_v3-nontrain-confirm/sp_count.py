#!/usr/bin/env python
"""sp_count.py - print the number of rows of the single-point CSV (file,energy_eV,n_atoms) written by the single-point script as **exactly one integer** to stdout (finiteness of E_sp).
Usage: sp_count.py <csv> rows|nerr
  rows : number of data rows (counted with the csv module, so newlines and commas inside ERR messages do not shift the count)
  nerr : number of rows whose energy_eV column "cannot be read as a finite real number" (`ERR:...`, nan, inf, empty). The danger to prevent is that "a failed or non-finite energy silently enters the aggregation",
         so the decision is made on the result of reading the value, not on the appearance of the string "ERR".
If the file cannot be read (no file, or no energy_eV column), print nothing and return rc=2 (the caller makes it fail-closed).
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
                print(f"no energy_eV column: {rd.fieldnames}", file=sys.stderr)
                return 2
            rows = [r for r in rd if any((v or "").strip() for v in r.values())]
    except OSError as ex:
        print(f"cannot read: {ex}", file=sys.stderr)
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
