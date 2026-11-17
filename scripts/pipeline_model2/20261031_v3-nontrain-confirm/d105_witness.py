#!/usr/bin/python3 -I
"""d105_witness.py — 設計図105 §5-1 の verdict witness（標準ライブラリのみ。統括機で /usr/bin/python3 -I）。
合成 CSV（seed 45〜54 × 腕 L3・L4・U × 128 行＝3,840 行。本番の形）を作り、v105_gate.py を --witness で実行して期待と突き合わせる（C12・C28）。
8 行目は seed 42 の実データ（EV）。追加: W9=(s1) 頭打ち、P1=本番モードの行数検査（576 行・3,839 行は FATAL）、P2=合成表は本番の構成検査を通る。
使い方: /usr/bin/python3 -I d105_witness.py <作業ディレクトリ>   出力は標準出力（R105/logs/d105_witness.txt に保存する）。rc 0=全行一致。
"""
import csv, importlib.util, json, math, os, subprocess, sys

R105 = "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm"
GATE = f"{R105}/scripts/v105_gate.py"
EV = "${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval"
T = json.load(open(f"{R105}/results/targets.json"))
T3, T4 = float(T["t_3"]), float(T["t_4"])
COLS = ["seed", "arm", "i", "gamma_post", "broken_post", "n_unmatched_post", "match_split"]


def cat_row(cat):
    """cat -> (gamma, broken, n_unmatched, match_split)"""
    k = cat.split(":")
    kind = k[0]
    if kind == "nt":       # nt:3 or nt:4（学習外の窓内。val/test/novel を巡回）
        return ((T3 if k[1] == "3" else T4), False, 0, "novel")
    if kind == "tr":       # tr:3 学習配置の窓内
        return ((T3 if k[1] == "3" else T4), False, 0, "train")
    if kind == "ua":       # ua:3 unassignable の窓内
        return ((T3 if k[1] == "3" else T4), False, 3, "unassignable")
    if kind == "un":       # unassignable・窓外
        return (1.0, False, 3, "unassignable")
    if kind == "br":
        return (float("nan"), True, "", "")
    if kind == "fi":       # 窓外・train
        return (1.0, False, 0, "train")
    raise ValueError(cat)


def build(path, spec):
    """spec: {arm: [(cat, count), ...]}（合計 1280、残りは filler）。j 番目の行を seed=45+j%10・i=j//10 に置く。"""
    rows = []
    for arm in ("L3", "L4", "U"):
        cats = []
        for c, n in spec.get(arm, []):
            cats += [c] * n
        assert len(cats) <= 1280, (arm, len(cats))
        cats += ["fi"] * (1280 - len(cats))
        for j, c in enumerate(cats):
            g, b, nu, ms = cat_row(c)
            rows.append([45 + j % 10, arm, j // 10, "" if (isinstance(g, float) and math.isnan(g)) else repr(g), "True" if b else "False", nu, ms])
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(COLS); w.writerows(rows)
    return len(rows)


def run_gate(csv_path, prefix, extra=()):
    p = subprocess.run(["/usr/bin/python3", "-I", GATE, "--witness", "--input", csv_path, "--targets", f"{R105}/results/targets.json", "--out-prefix", prefix, *extra],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return None, p.stderr.strip()
    return json.load(open(prefix + ".json")), p.stdout.strip()


def main():
    wd = sys.argv[1]
    os.makedirs(wd, exist_ok=True)
    L = lambda k, nt, tr: {"L3": [("nt:3", nt), ("tr:3", tr)], "L4": [("nt:4", nt), ("tr:4", tr)]}
    cases = []
    def W(name, desc, spec, expect):
        cases.append((name, desc, spec, expect))
    base = lambda nt, tr: {"L3": [("nt:3", nt), ("tr:3", tr)], "L4": [("nt:4", nt), ("tr:4", tr)]}
    s = base(64, 100); s["U"] = []
    W("W1", "L の NT∧hit 64/1280・U 0", s, dict(G0="PASS", Hs="PASS", NTs="PASS", NT="PASS", branch="H_gen"))
    s = base(0, 200); s["U"] = [("nt:3", 64), ("nt:4", 64)]
    W("W2", "L 0・U 64（L の train 窓内 200 で H は PASS）", s, dict(G0="PASS", Hs="PASS", NTs="FAIL", NT="FAIL", branch="NT_FAIL"))
    s = base(16, 100); s["U"] = [("nt:3", 16), ("nt:4", 16)]
    W("W3", "L・U とも 16", s, dict(G0="PASS", Hs="PASS", NTs="FLAG", NT="FLAG", branch="NT_FLAG"))
    s = base(64, 100); s["U"] = [("br", 768)]
    W("W4", "U の broken 率 0.6", s, dict(G0="FAIL", Hs=None, NTs=None, NT="判定不能", branch="判定不能"))
    s = {"L3": [("nt:3", 64), ("tr:3", 100)], "L4": [("nt:4", 16), ("tr:4", 100)], "U": [("nt:4", 16)]}
    W("W5", "k=3 PASS・k=4 FLAG", s, dict(G0="PASS", Hs="PASS", NTs="FLAG", NT="FLAG", branch="NT_FLAG"))
    s = base(64, 100); s["U"] = [("un", 320)]
    W("W6", "U の unassignable 率 0.25（G-105-0 FLAG）で NT 単独は PASS", s, dict(G0="FLAG", Hs="PASS", NTs="PASS", NT="FLAG", branch="NT_FLAG"))
    s = base(64, 0); s["U"] = [("tr:3", 64), ("tr:4", 64)]
    W("W7", "窓内全体の L と U を等しく（G-105-H FLAG）で NT 単独は PASS", s, dict(G0="PASS", Hs="FLAG", NTs="PASS", NT="記述のみ", branch="H_pipeline"))
    s = base(64, 100); s["U"] = [("ua:3", 55), ("ua:4", 55)]
    W("W9", "(s1) 頭打ち: U の unassignable 窓内 55 を NT に数えると PASS から外れる", s, dict(G0="PASS", Hs="PASS", NTs="PASS", NT="FLAG", branch="NT_FLAG"))
    ok_all = True
    print(f"# d105 witness  ({len(cases)} 合成表 + seed 42 実データ + 本番モード検査)")
    print("| # | 入力 | 期待（G0/H単独/NT単独/NT最終/分岐） | 実測 | 判定 |"); print("|---|---|---|---|---|")
    spec_mod = importlib.util.spec_from_file_location("v105_gate", GATE); gm = importlib.util.module_from_spec(spec_mod); spec_mod.loader.exec_module(gm)
    for name, desc, spec, ex in cases:
        p = f"{wd}/{name}.csv"
        n = build(p, spec)
        o, msg = run_gate(p, f"{wd}/{name}")
        if o is None:
            print(f"| {name} | {desc} | {ex} | 実行失敗: {msg} | FAIL |"); ok_all = False; continue
        got = dict(G0=o["final"]["G0"], Hs=o["G-105-H"]["standalone"] if o["final"]["G0"] != "FAIL" else None,
                   NTs=o["G-105-NT"]["standalone"] if o["final"]["G0"] != "FAIL" else None, NT=o["final"]["NT"], branch=o["branch"]["name"])
        ok = all(got[k] == ex[k] for k in ex)
        ok_all &= ok
        d3, d4 = o["G-105-NT"]["delta"]["3"], o["G-105-NT"]["delta"]["4"]
        print(f"| {name} | {desc}（{n} 行） | {ex['G0']}/{ex['Hs']}/{ex['NTs']}/{ex['NT']}/{ex['branch']} | {got['G0']}/{got['Hs']}/{got['NTs']}/{got['NT']}/{got['branch']}（Δ_3 {d3['xL']} vs {d3['xU']} L95 {d3['lo']:+.4f} U95 {d3['hi']:+.4f}、Δ_4 {d4['xL']} vs {d4['xU']} L95 {d4['lo']:+.4f} U95 {d4['hi']:+.4f}） | {'PASS' if ok else 'FAIL'} |")
        # 本番の構成検査を合成表が通ること（P2）
        rows = gm.load_rows(p, False); gm.check_production(rows)
    # W8: seed 42 実データ
    pr = subprocess.run(["/usr/bin/python3", "-I", GATE, "--witness", "--input", f"{EV}/results/eval_samples.csv", "--targets", f"{EV}/results/targets.json", "--out-prefix", f"{wd}/W8_seed42"], capture_output=True, text=True)
    if pr.returncode != 0:
        print(f"| W8 | seed 42 実データ | Δ_3=+0.023 Δ_4=+0.031 RR_4≈0.63 | 実行失敗 {pr.stderr.strip()} | FAIL |"); ok_all = False
    else:
        o = json.load(open(f"{wd}/W8_seed42.json"))
        d3, d4, r4 = o["G-105-NT"]["delta"]["3"], o["G-105-NT"]["delta"]["4"], o["RR"]["4"]
        ok = round(d3["d"], 3) == 0.023 and round(d4["d"], 3) == 0.031 and abs(r4["rr"] - 0.63) < 0.005 and (round(d3["lo"], 3), round(d3["hi"], 3), round(d4["lo"], 3), round(d4["hi"], 3)) == (-0.057, 0.082, -0.028, 0.078)
        ok_all &= ok
        print(f"| W8 | seed 42 実データ（EV/results/eval_samples.csv、576 行、--witness） | Δ_3=+0.023 [-0.057,+0.082] Δ_4=+0.031 [-0.028,+0.078] RR_4≈0.63 | Δ_3={d3['d']:+.4f} [{d3['lo']:+.3f},{d3['hi']:+.3f}] Δ_4={d4['d']:+.4f} [{d4['lo']:+.3f},{d4['hi']:+.3f}] RR_4={r4['rr']:.4f} ({r4['x1']}/{r4['n1']} ÷ {r4['x0']}/{r4['n0']}) RR_3={o['RR']['3']['rr']:.3f} | {'PASS' if ok else 'FAIL'} |")
    # P1: 本番モードは 3,840 行でなければ FATAL
    print("\n## 本番モード（--witness なし）の行数検査（AC-5）")
    out = f"{wd}/P1_should_not_exist"
    for label, path in (("576 行（EV seed 42）", f"{EV}/results/eval_samples.csv"),):
        pr = subprocess.run(["/usr/bin/python3", "-I", GATE, "--input", path, "--targets", f"{R105}/results/targets.json"], capture_output=True, text=True)
        ok = pr.returncode == 2 and ("3840" in pr.stderr or "seed 列が無い" in pr.stderr)
        ok_all &= ok
        print(f"- {label}: rc={pr.returncode} stderr={pr.stderr.strip()[:160]} -> {'PASS' if ok else 'FAIL'}")
    full = f"{wd}/W1.csv"; trunc = f"{wd}/P1_trunc.csv"
    lines = open(full).read().splitlines(keepends=True)
    open(trunc, "w").write("".join(lines[:-1]))   # 3,839 行
    pr = subprocess.run(["/usr/bin/python3", "-I", GATE, "--input", trunc, "--targets", f"{R105}/results/targets.json"], capture_output=True, text=True)
    ok = pr.returncode == 2 and "3839" in pr.stderr
    ok_all &= ok
    print(f"- 3,839 行（W1 から 1 行除去）: rc={pr.returncode} stderr={pr.stderr.strip()[:160]} -> {'PASS' if ok else 'FAIL'}")
    pr = subprocess.run(["/usr/bin/python3", "-I", GATE, "--witness", "--input", trunc, "--targets", f"{R105}/results/targets.json", "--out-prefix", f"{wd}/P1_trunc_w"], capture_output=True, text=True)
    ok = pr.returncode == 0
    ok_all &= ok
    print(f"- 同じ 3,839 行を --witness で: rc={pr.returncode}（行数検査が外れて通る） -> {'PASS' if ok else 'FAIL'}")
    print(f"- 合成表 W1〜W9 が本番の構成検査（3,840 行・seed 45〜54 × L3/L4/U × i 0..127）を通る: 上の各行で実行済み（通らなければ例外）")
    # 本番の既定出力先に勝手に書かない
    print(f"- --witness を --out-prefix なしで: ", end="")
    pr = subprocess.run(["/usr/bin/python3", "-I", GATE, "--witness", "--input", full], capture_output=True, text=True)
    ok = pr.returncode == 2
    ok_all &= ok
    print(f"rc={pr.returncode} {pr.stderr.strip()[:100]} -> {'PASS' if ok else 'FAIL'}")
    print(f"\nWITNESS_ALL: {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
