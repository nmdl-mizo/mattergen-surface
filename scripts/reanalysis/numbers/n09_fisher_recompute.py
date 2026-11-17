#!/usr/bin/python3 -I
"""n09_fisher_recompute.py — numbers.yaml の N9（片側 Fisher 検定 p）の独立再計算（標準ライブラリのみ。math.comb による超幾何分布の和）。

設計図: ${PROJECT_ROOT}/fcc-surface/docs/design/129_jjap_audit_reanalysis_and_dipole_sensitivity.md §3 A-6(4)
N9: numbers.yaml:78-86。26/1920（条件あり）対 26/1024（無条件）、対立仮説 = 条件ありの率が無条件より高い（population の記述）。
  → 片側 = 右裾 P(X_cond ≥ 26)。X_cond は周辺和を固定した超幾何分布（合計 2944 中、成功 52、条件あり 1920 件を抽出）。
元の値: ${PROJECT_ROOT}/pt-surface-model-for-paper/12_paper/output/delta_gamma_mace_gen-epasurf-s42-20260808.json:177 fisher_one_sided_p = 0.9922581348234951
実行: ulimit -v 4000000; timeout 600 /usr/bin/python3 n09_fisher_recompute.py
"""
import math
from fractions import Fraction

SRC_JSON = "${PROJECT_ROOT}/pt-surface-model-for-paper/12_paper/output/delta_gamma_mace_gen-epasurf-s42-20260808.json"


def fisher_tails(x1, n1, x2, n2):
    """2x2 表 [[x1, n1-x1], [x2, n2-x2]]。返り値 (右裾 P(X>=x1), 左裾 P(X<=x1))。X = 群1 の成功数（周辺和固定の超幾何）。"""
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
        # numbers.yaml N9 の出典は json の :177（読むだけ）。同名キーが複数あるので 177 行目を直接読む
        line = open(SRC_JSON).read().split("\n")[176]
        if '"fisher_one_sided_p"' not in line:
            raise ValueError("json:177 に fisher_one_sided_p が無い: " + line)
        ref = float(line.split(":")[1].strip().rstrip(","))
    except OSError as e:
        print("参照 json を開けない:", e)
    print("2x2: 条件あり 26/1920, 無条件 26/1024（成功合計 52、全体 2944）")
    print("右裾 P(X_cond >= 26)  = %.10f  （対立仮説 = 条件ありの率が高い。N9 の片側の向き）" % right)
    print("左裾 P(X_cond <= 26)  = %.10f  （参考。逆向き）" % left)
    print("4 桁: %.4f" % right)
    if ref is not None:
        print("参照 json fisher_one_sided_p = %.16f  |差| = %.3e" % (ref, abs(ref - right)))
    print("期待 0.99226 を 4 桁に丸めた値 0.9923 と一致: %s" % (("%.4f" % right) == "0.9923"))
    return right, left, ref


if __name__ == "__main__":
    main()
