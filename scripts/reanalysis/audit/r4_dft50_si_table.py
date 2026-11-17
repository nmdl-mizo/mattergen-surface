"""r4_dft50_si_table.py — 設計図129 §3 A-4（R4: DFT 50 件の SI 表）。
実行: ulimit -v 4000000; timeout 600 /usr/bin/python3 r4_dft50_si_table.py
出力: results/r4_dft50_si_table.csv, .md

実装者判断（設計図からの逸脱）: 設計図は POSCAR/CONTCAR の読み取りに
  ${PROJECT_ROOT}/fcc-surface/runs/20261110_pt110-3x3-1x3-reference/scripts/poscar_io.py を import せよとするが、
  poscar_io.py は冒頭（:4）で numpy を import する。/usr/bin/python3 に numpy が無い（ModuleNotFoundError を実測）ため import できない。
  よって poscar_io.read_vasp と同じ読み方（:13-38。行 1 倍率・2-4 格子・5 元素・6 原子数・Selective dynamics・Direct）を標準ライブラリで再実装した。
"""
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

DFT = c.RB + "/dft"
GAMMA_OFFSET = 1.8949          # d_aggregate.py:28
HIT_A = 0.10
ARMS = ("L1", "L2", "L3", "L4", "U")


def read_vasp(path):
    """poscar_io.read_vasp (:13-38) の標準ライブラリ版。返り値: lattice(3x3 list), frac(list of 3), n。"""
    lines = open(path).read().split("\n")
    scale = float(lines[1].split()[0])
    lat = [[float(x) * scale for x in lines[i].split()[:3]] for i in (2, 3, 4)]
    sym = lines[5].split()
    cnt = [int(x) for x in lines[6].split()]
    if sym != ["Pt"] or len(cnt) != 1:
        raise ValueError("Pt 単一元素でない: %s %s %s" % (path, sym, cnt))
    n = cnt[0]
    i = 7
    if lines[i].strip().lower().startswith("s"):
        i += 1
    if not lines[i].strip().lower().startswith("d"):
        raise ValueError("Direct のみ対応: " + path)
    i += 1
    frac = [[float(x) for x in lines[i + k].split()[:3]] for k in range(n)]
    return lat, frac, n


def disp_frac(la, fa, fb):
    """原子ごとの変位（最小像、27 近傍探索）の最大値（Å）。格子は la。"""
    best = 0.0
    shifts = [(a, b, cc) for a in (-1, 0, 1) for b in (-1, 0, 1) for cc in (-1, 0, 1)]
    for p, q in zip(fa, fb):
        df = [q[t] - p[t] for t in range(3)]
        df = [x - round(x) for x in df]            # 最小像の第一近似
        m = 1e9
        for s in shifts:                           # 非直交格子でも最小像になるよう 27 近傍を探索
            v = [df[t] + s[t] for t in range(3)]
            cart = [sum(v[t] * la[t][u] for t in range(3)) for u in range(3)]
            r = math.sqrt(sum(x * x for x in cart))
            if r < m:
                m = r
        best = max(best, m)
    return best


def max_disp(sid):
    d = "%s/calc/%s" % (DFT, sid)
    la, fa, na = read_vasp(d + "/POSCAR")
    lb, fb, nb = read_vasp(d + "/CONTCAR")
    if na != nb:
        raise ValueError("原子数が違う: %s POSCAR %d CONTCAR %d" % (sid, na, nb))
    for i in range(3):
        for j in range(3):
            if abs(la[i][j] - lb[i][j]) > 1e-6:
                raise ValueError("格子が POSCAR と CONTCAR で違う: " + sid)
    return disp_frac(la, fa, fb)


def main():
    t = c.TARGETS
    rows = list(csv.DictReader(open(DFT + "/results/dft_table.csv")))
    samp = [r for r in rows if r["role"] == "sample"]
    if len(samp) != 50:
        raise ValueError("role=sample が 50 行でない: %d" % len(samp))
    out = []
    summ = {}
    for r in samp:
        arm = r["arm"]
        ks = [3, 4] if arm == "U" else [int(r["k"])]
        if arm != "U" and int(r["k"]) != int(arm[1]):
            raise ValueError("腕と k が合わない: " + r["struct_id"])
        conv = r["converged"] == "True"
        if r["converged"] not in ("True", "False"):
            raise ValueError("converged が True/False でない: " + r["struct_id"])
        gm = float(r["gamma_mace_post"])
        ddft = float(r["delta_gamma_dft"]) if r["delta_gamma_dft"] != "" else None
        md = max_disp(r["struct_id"])
        for k in ks:
            delta_k = t[k] - GAMMA_OFFSET
            hit_m = abs(gm - t[k]) <= HIT_A
            hit_d = (abs(ddft - delta_k) <= HIT_A) if ddft is not None else None
            out.append([r["struct_id"], arm, k, r["i"], r["N"], r["converged"], "%.6f" % gm, "%.6f" % (gm - GAMMA_OFFSET),
                        "%.6f" % ddft if ddft is not None else "", "%.6f" % delta_k, hit_m, hit_d, "%.4f" % md])
            key = (arm, k)
            s = summ.setdefault(key, dict(n=0, n_conv=0, n_unconv=0, hit_mlip=0, hit_dft=0))
            s["n"] += 1
            if conv:
                s["n_conv"] += 1
                s["hit_mlip"] += int(hit_m)
                s["hit_dft"] += int(bool(hit_d))
            else:
                s["n_unconv"] += 1
    c.write_csv(c.RES + "/r4_dft50_si_table.csv",
                ["struct_id", "arm", "k", "i", "N", "converged", "gamma_mace_post", "dgamma_mlip", "delta_gamma_dft", "delta_k",
                 "hit_mlip", "hit_dft_aligned", "max_disp_dft_A"], out)
    L = ["# R4 DFT 50 件の SI 表（設計図129 A-4）", "",
         "- 入力: `%s/results/dft_table.csv`（role=sample の 50 行）、計算ディレクトリ `%s/calc/<struct_id>/` の POSCAR・CONTCAR" % (DFT, DFT),
         "- dgamma_mlip = gamma_mace_post − %.4f、δ_k = t_k − %.4f（t_k: %s。t_3=%.6f, t_4=%.6f）" % (GAMMA_OFFSET, GAMMA_OFFSET, c.TARGETS_JSON, t[3], t[4]),
         "- hit_mlip = |gamma_mace_post − t_k| ≤ 0.10、hit_dft_aligned = |delta_gamma_dft − δ_k| ≤ 0.10。U の 10 件は k=3 と k=4 の 2 行に展開（CSV は 60 行）",
         "- max_disp_dft_A = POSCAR と CONTCAR の原子ごとの変位（最小像、27 近傍探索）の最大値（Å）",
         "- 選定規則（d_select.py:5-6,63-68 の要約）: gen_s43 の緩和後 eval_samples.csv から、L1〜L4 の 4 腕すべてで broken_post が偽である共通の i を昇順に先頭 10 件、U は i<64 で broken_post が偽の i を昇順に先頭 10 件とした（計 50 件、γ・hit の列は読まない）",
         "- 実装注記: poscar_io.py は numpy を import するため /usr/bin/python3 から import できず、同じ読み方を標準ライブラリで再実装した（r4_dft50_si_table.py 冒頭）", "",
         "## 腕ごとの要約（未収束は窓外に数えず別列。x は収束分の中の件数、n_conv は収束した件数）", "",
         "| 腕 | k | 行数 | 収束 n_conv | 未収束 | hit_mlip x/n_conv | hit_dft_aligned x/n_conv |", "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for k in ([3, 4] if arm == "U" else [int(arm[1])]):
            s = summ[(arm, k)]
            L.append("| %s | %d | %d | %d | %d | %d/%d | %d/%d |" % (arm, k, s["n"], s["n_conv"], s["n_unconv"], s["hit_mlip"], s["n_conv"], s["hit_dft"], s["n_conv"]))
    mx = [float(r[-1]) for r in out]
    L += ["", "- max_disp_dft_A: 最小 %.4f、最大 %.4f（%d 行）" % (min(mx), max(mx), len(mx))]
    L += ["", "## 50 件（U は 2 行に展開）", "",
          "| struct_id | 腕 | k | i | N | 収束 | gamma_mace_post | dgamma_mlip | delta_gamma_dft | δ_k | hit_mlip | hit_dft_aligned | max_disp_dft_A |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        L.append("| " + " | ".join(str(x) for x in r) + " |")
    open(c.RES + "/r4_dft50_si_table.md", "w").write("\n".join(L) + "\n")
    print("r4 done: rows=%d" % len(out))


if __name__ == "__main__":
    main()
