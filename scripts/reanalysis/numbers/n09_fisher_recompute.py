#!/usr/bin/python3 -I
"""n09_fisher_recompute.py -- independent recomputation of N9 (one-sided Fisher test p) of numbers.yaml (standard library only; sum of the hypergeometric distribution via math.comb).

Spec: Part A-6(4) of the audit reanalysis (reanalysis of the audit numbers)
N9: numbers.yaml:78-86. 26/1920 (conditional) vs 26/1024 (unconditional); alternative hypothesis = the rate with condition is higher than without (description of the population).
  -> one-sided = right tail P(X_cond >= 26). X_cond follows a hypergeometric distribution with fixed margins (drawing 1920 out of a total of 2944 with 52 successes).
Original value: ${PROJECT_ROOT}/pt-surface-model-for-paper/12_paper/output/delta_gamma_mace_gen-epasurf-s42-20260808.json:177 fisher_one_sided_p = 0.9922581348234951
Run: ulimit -v 4000000; timeout 600 /usr/bin/python3 n09_fisher_recompute.py
"""
import math
from fractions import Fraction

SRC_JSON = "${PROJECT_ROOT}/pt-surface-model-for-paper/12_paper/output/delta_gamma_mace_gen-epasurf-s42-20260808.json"


def fisher_tails(x1, n1, x2, n2):
    """2x2 table [[x1, n1-x1], [x2, n2-x2]]. Returns (right tail P(X>=x1), left tail P(X<=x1)). X = number of successes in group 1 (hypergeometric with fixed margins)."""
    n = n1 + n2
    k = x1 + x2
    den = math.comb(n, n1)
    lo, hi = max(0, n1 - (n - k)), min(n1, k)
    pmf = {x: Fraction(math.comb(k, x) * math.comb(n - k, n1 - x), den) for x in range(lo, hi + 1)}
    assert sum(pmf.values()) == 1
    right = sum(v for x, v in pmf.items() if x >= x1)
    left = sum(v for x, v in pmf.items() if x <= x1)
    return float(right), float(left)


def main():
    right, left = fisher_tails(26, 1920, 26, 1024)
    ref = None
    try:
        # The source of N9 in numbers.yaml is line 177 of the json (read only). The same key occurs several times, so line 177 is read directly
        line = open(SRC_JSON).read().split("\n")[176]
        if '"fisher_one_sided_p"' not in line:
            raise ValueError("fisher_one_sided_p is not on json:177: " + line)
        ref = float(line.split(":")[1].strip().rstrip(","))
    except OSError as e:
        print("cannot open the reference json:", e)
    print("2x2: conditional 26/1920, unconditional 26/1024 (total successes 52, total 2944)")
    print("right tail P(X_cond >= 26)  = %.10f  (alternative hypothesis = the rate with condition is higher. Direction of the one-sided test of N9)" % right)
    print("left tail P(X_cond <= 26)  = %.10f  (reference; opposite direction)" % left)
    print("4 digits: %.4f" % right)
    if ref is not None:
        print("reference json fisher_one_sided_p = %.16f  |difference| = %.3e" % (ref, abs(ref - right)))
    print("agrees with the expected value 0.99226 rounded to 4 digits, 0.9923: %s" % (("%.4f" % right) == "0.9923"))
    return right, left, ref


if __name__ == "__main__":
    main()
