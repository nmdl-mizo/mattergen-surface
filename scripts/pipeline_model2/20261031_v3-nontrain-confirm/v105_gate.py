#!/usr/bin/python3 -I
"""v105_gate.py — 設計図105 §3-3・§9 の判定（標準ライブラリのみ。統括機は /usr/bin/python3 -I、計算ノードは mace-mh の python でも動く）。

設計図: ${PROJECT_ROOT}/fcc-surface/docs/design/105_v3_nontrain_hit_confirmation.md（r1。審査書 docs/reviews/2026-10-30_c29_review_design105.md）
入力: eval_samples.csv（本番は d105_merge.py が作る R105/results/eval_samples.csv。列 seed,arm,i,gamma_post,broken_post,n_unmatched_post,match_split ほか）。
  本番は **3,840 行でなければ FATAL**（途中集計の禁止。AC-5）。seed 45〜54 × 腕 L3・L4・U × 128 件のセルが全部そろうこと。
  `--witness` のときだけ行数・セル構成の検査を外す（seed 列が無ければ seed=42 とみなす。設計図 §5-1 の 8 行目）。値域の検査（match_split の 7 値、空は broken_post 真の行だけ）は常に行う。
量の定義（§3-3）:
  hit_k(x) = [broken_post が偽] ∧ |gamma_post − t_k| ≤ 0.10。NT(x) = match_split ∈ {val, test, enum_other, novel}。分母は要求数（腕の行数。除外は miss）。
  Δ_k = p_NT(L_k) − p_NT(U)（Newcombe 95%）。Δ^all_k は hit_k だけ（split を問わない）。RR_k = P(hit|NT, L_k)/P(hit|train, L_k)（Katz 95%）。
  S_k = Δ_k/Δ^all_k（seed を単位に復元抽出、1 万回、random.Random(1)。Δ^all ≤ 0 の複製は定義できないので除いて件数を併記）。
ゲート（§9-1）: G-105-0（合算腕の broken 率・unassignable 率）、G-105-H（Δ^all_k）、G-105-NT（Δ_k）。判定順 FAIL → PASS → FLAG。合成規則・(s1)〜(s4)・§9-3 の分岐と文言・§9-4 の記述。
出力: --out-prefix.json / .md（本番の既定は R105/results/v105_gate.{json,md}。既存なら FATAL＝上書き禁止）。
実装者判断（設計図に数式の明記がない点）: (1) unassignable 率の分母は腕の要求数、分子は match_split=="unassignable" の行。(2) RR の x が 0 のとき: 分母 x0=0 かつ x1>0 は +inf（≥1 扱い）、x1=0 かつ x0>0 は 0、
  両方 0 または母集団 0 は未定義（分岐は RR_undefined）。Katz 区間は x1>0 かつ x0>0 のときだけ。(3) (s1) の下側（unassignable を train に数える）は Δ_k の分子を変えないので主判定と同値。上側（NT に数える）のみ実質の感度。
"""
import argparse, csv, hashlib, json, math, os, random, sys

HIT_A = 0.10
NT_SET = ("val", "test", "enum_other", "novel")
SPLIT7 = ("unassignable", "multi_split", "train", "val", "test", "enum_other", "novel")
KS = (3, 4)
ARM_OF = {3: "L3", 4: "L4"}
U = "U"
SEEDS_PROD = tuple(range(45, 55))
N_CELL = 128
N_TOTAL = 3840
R105 = next((c for c in ("${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm", "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm") if os.path.isdir(c)),
            "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm")   # 計算ノードは ${NFS_MOUNT_SERVER}、統括機は ${NFS_MOUNT_LOCAL}
Z95 = 1.959963984540054
G0_BROKEN_FAIL, G0_ABS = 0.50, 0.20
BOOT_N, BOOT_SEED = 10000, 1


def fatal(msg, rc=2):
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(rc)


# ---------------------------------------------------------------- 統計（e4_lib.py:236-254 と同じ式）
def wilson(x, n, z=Z95):
    if n == 0:
        return (float("nan"),) * 3
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (p, c - h, c + h)


def newcombe_diff(x1, n1, x2, n2):
    p1, l1, u1 = wilson(x1, n1)
    p2, l2, u2 = wilson(x2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (d, lo, hi)


def katz_rr(x1, n1, x0, n0):
    """RR = (x1/n1)/(x0/n0)。区間は対数法（Katz）95%。返り値 dict(rr, lo, hi, status)。"""
    if n1 == 0 or n0 == 0 or (x1 == 0 and x0 == 0):
        return dict(rr=None, lo=None, hi=None, status="undefined", x1=x1, n1=n1, x0=x0, n0=n0)
    if x0 == 0:
        return dict(rr=float("inf"), lo=None, hi=None, status="inf", x1=x1, n1=n1, x0=x0, n0=n0)
    if x1 == 0:
        return dict(rr=0.0, lo=None, hi=None, status="zero", x1=x1, n1=n1, x0=x0, n0=n0)
    rr = (x1 / n1) / (x0 / n0)
    se = math.sqrt(1 / x1 - 1 / n1 + 1 / x0 - 1 / n0)
    return dict(rr=rr, lo=math.exp(math.log(rr) - Z95 * se), hi=math.exp(math.log(rr) + Z95 * se), status="ok", x1=x1, n1=n1, x0=x0, n0=n0)


def quantile(sorted_v, q):
    """線形補間（numpy.quantile 既定と同じ）。"""
    m = len(sorted_v)
    pos = q * (m - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, m - 1)
    return sorted_v[lo] + (sorted_v[hi] - sorted_v[lo]) * (pos - lo)


# ---------------------------------------------------------------- 入力
def load_rows(path, witness):
    rows = []
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        need = ["arm", "i", "gamma_post", "broken_post", "n_unmatched_post", "match_split"]
        miss = [c for c in need if c not in (rd.fieldnames or [])]
        if miss:
            fatal(f"入力に列が無い: {miss}（{path}）")
        has_seed = "seed" in rd.fieldnames
        if not has_seed and not witness:
            fatal("seed 列が無い（本番は必須）")
        for r in rd:
            bp = r["broken_post"]
            if bp not in ("True", "False"):
                fatal(f"broken_post が True/False でない: {bp!r}")
            broken = bp == "True"
            ms = r["match_split"]
            if broken and ms != "":
                fatal(f"broken_post 真の行に match_split={ms!r}（空であるべき。AC-4）: arm={r['arm']} i={r['i']}")
            if (not broken) and ms not in SPLIT7:
                fatal(f"broken_post 偽の行の match_split={ms!r} が 7 値のいずれでもない（空を含む。AC-4）: arm={r['arm']} i={r['i']}")
            g = r["gamma_post"]
            try:
                gv = float(g) if g != "" else float("nan")
            except ValueError:
                fatal(f"gamma_post が数値でない: {g!r}")
            if (not broken) and not math.isfinite(gv):
                fatal(f"broken_post 偽の行で gamma_post が有限でない: arm={r['arm']} i={r['i']}")
            rows.append(dict(seed=int(r["seed"]) if has_seed else 42, arm=r["arm"], i=int(r["i"]), gamma=gv, broken=broken, ms=ms))
    return rows


def check_production(rows):
    if len(rows) != N_TOTAL:
        fatal(f"入力が {len(rows)} 行（本番は {N_TOTAL} 行でなければならない。途中集計の禁止。AC-5）")
    cell = {}
    for r in rows:
        cell.setdefault((r["seed"], r["arm"]), []).append(r["i"])
    want = {(s, a) for s in SEEDS_PROD for a in ("L3", "L4", U)}
    if set(cell) != want:
        fatal(f"(seed, arm) のセル構成が seed 45〜54 × L3・L4・U でない: 余り={sorted(set(cell) - want)[:5]} 不足={sorted(want - set(cell))[:5]}")
    for k, v in cell.items():
        if sorted(v) != list(range(N_CELL)):
            fatal(f"セル {k} の i が 0..{N_CELL - 1} でない（重複・欠落）: n={len(v)}")


# ---------------------------------------------------------------- 集計
def is_hit(r, t):
    return (not r["broken"]) and abs(r["gamma"] - t) <= HIT_A


def cnt(rows, pred):
    return sum(1 for r in rows if pred(r))


def arm_rows(rows, arm):
    return [r for r in rows if r["arm"] == arm]


def nt_pred(extra=()):
    s = set(NT_SET) | set(extra)
    return lambda r: r["ms"] in s


def delta_block(rows, t, k, pred_cls):
    """pred_cls(r): 'NT' に数える行。None なら split を問わない（Δ^all）。"""
    L, Uu = arm_rows(rows, ARM_OF[k]), arm_rows(rows, U)
    f = (lambda r: is_hit(r, t[k])) if pred_cls is None else (lambda r: is_hit(r, t[k]) and pred_cls(r))
    xL, xU = cnt(L, f), cnt(Uu, f)
    d, lo, hi = newcombe_diff(xL, len(L), xU, len(Uu))
    return dict(xL=xL, nL=len(L), xU=xU, nU=len(Uu), pL=xL / len(L), pU=xU / len(Uu), d=d, lo=lo, hi=hi)


def verdict(blocks):
    """判定順 FAIL → PASS → FLAG（C35）。blocks: {k: block}。"""
    if any(b["hi"] < 0 for b in blocks.values()):
        return "FAIL"
    if all(b["lo"] > 0 for b in blocks.values()):
        return "PASS"
    return "FLAG"


def gate0(rows):
    per = {}
    for a in ("L3", "L4", U):
        R = arm_rows(rows, a)
        n = len(R)
        per[a] = dict(n=n, broken=cnt(R, lambda r: r["broken"]), unassignable=cnt(R, lambda r: r["ms"] == "unassignable"))
        per[a]["broken_rate"] = per[a]["broken"] / n
        per[a]["unassignable_rate"] = per[a]["unassignable"] / n
    if any(v["broken_rate"] > G0_BROKEN_FAIL for v in per.values()):
        v = "FAIL"
    elif all(v["broken_rate"] <= G0_ABS and v["unassignable_rate"] <= G0_ABS for v in per.values()):
        v = "PASS"
    else:
        v = "FLAG"
    return dict(verdict=v, per_arm=per)


def seed_counts(rows, t, k, seeds):
    out = {}
    for s in seeds:
        Rs = [r for r in rows if r["seed"] == s]
        L, Uu = arm_rows(Rs, ARM_OF[k]), arm_rows(Rs, U)
        f_nt = lambda r: is_hit(r, t[k]) and r["ms"] in NT_SET
        f_all = lambda r: is_hit(r, t[k])
        out[s] = dict(nL=len(L), nU=len(Uu), xL_nt=cnt(L, f_nt), xU_nt=cnt(Uu, f_nt), xL_all=cnt(L, f_all), xU_all=cnt(Uu, f_all))
    return out


def bootstrap_S(sc, rng):
    seeds = sorted(sc)
    if len(seeds) < 2:
        return dict(lo=None, hi=None, n_valid=0, n_excluded=0, note="seed が 1 本だけなのでブートストラップなし")
    vals, excl = [], 0
    for _ in range(BOOT_N):
        pick = [rng.choice(seeds) for _ in seeds]
        s = {key: sum(sc[p][key] for p in pick) for key in ("nL", "nU", "xL_nt", "xU_nt", "xL_all", "xU_all")}
        d_nt = s["xL_nt"] / s["nL"] - s["xU_nt"] / s["nU"]
        d_all = s["xL_all"] / s["nL"] - s["xU_all"] / s["nU"]
        if d_all > 0:
            vals.append(d_nt / d_all)
        else:
            excl += 1
    if not vals:
        return dict(lo=None, hi=None, n_valid=0, n_excluded=excl, note="Δ^all>0 の複製が無い")
    vals.sort()
    return dict(lo=quantile(vals, 0.025), hi=quantile(vals, 0.975), n_valid=len(vals), n_excluded=excl,
                note="seed 単位の復元抽出 1 万回（random.Random(1)）、Δ^all>0 の複製のみ。95% は 2.5/97.5 パーセンタイル")


def analyze(rows, t, witness):
    seeds = sorted({r["seed"] for r in rows})
    out = dict(n_rows=len(rows), seeds=seeds, targets={f"t_{k}": t[k] for k in KS}, witness_mode=witness)
    g0 = gate0(rows)
    out["G-105-0"] = g0
    nt = nt_pred()
    nt_up = nt_pred(("unassignable",))
    main = {k: delta_block(rows, t, k, nt) for k in KS}
    allb = {k: delta_block(rows, t, k, None) for k in KS}
    upper = {k: delta_block(rows, t, k, nt_up) for k in KS}
    lower = {k: delta_block(rows, t, k, nt) for k in KS}   # unassignable を train に数える＝NT の分子は不変
    novel = {k: delta_block(rows, t, k, lambda r: r["ms"] == "novel") for k in KS}
    v_nt, v_h = verdict(main), verdict(allb)
    v_up, v_lo = verdict(upper), verdict(lower)
    s1_cap = (v_nt == "PASS") and (v_up != "PASS" or v_lo != "PASS")
    out["G-105-NT"] = dict(standalone=v_nt, delta={str(k): main[k] for k in KS})
    out["G-105-H"] = dict(standalone=v_h, delta_all={str(k): allb[k] for k in KS})
    # 合成規則（§9-1）
    reasons = []
    if g0["verdict"] == "FAIL":
        h_final, nt_final = "判定不能", "判定不能"
        reasons.append("G-105-0 が FAIL → G-105-H・G-105-NT は判定不能")
    else:
        h_final = v_h
        if v_h != "PASS":
            nt_final = "記述のみ"
            reasons.append(f"G-105-H が {v_h} → NT の結果は記述にとどめる")
        else:
            nt_final = v_nt
            if v_nt == "PASS" and g0["verdict"] == "FLAG":
                nt_final = "FLAG"
                reasons.append("G-105-0 が FLAG → NT の PASS を FLAG に頭打ち")
            if v_nt == "PASS" and s1_cap:
                nt_final = "FLAG"
                reasons.append(f"(s1) 感度（上側 {v_up}・下側 {v_lo}）で PASS から外れる → FLAG に頭打ち")
    out["final"] = dict(G0=g0["verdict"], H=h_final, NT=nt_final, reasons=reasons)
    out["s1"] = dict(main=v_nt, upper=dict(verdict=v_up, delta={str(k): upper[k] for k in KS}), lower=dict(verdict=v_lo, delta={str(k): lower[k] for k in KS}),
                     cap=s1_cap, note="下側（unassignable を train に数える）は NT の分子を変えないので主判定と同値。上側は unassignable を NT に数える")
    out["s2_novel_only"] = dict(verdict=verdict(novel), delta={str(k): novel[k] for k in KS})
    # (s3) seed ごと
    s3 = {}
    for k in KS:
        rowsk = []
        for s in seeds:
            Rs = [r for r in rows if r["seed"] == s]
            b = delta_block(Rs, t, k, nt)
            rowsk.append(dict(seed=s, **b))
        ds = [x["d"] for x in rowsk]
        s3[str(k)] = dict(per_seed=rowsk, d_min=min(ds), d_max=max(ds), n_seed_positive_L95=sum(1 for x in rowsk if x["lo"] > 0),
                          n_seed_positive_point=sum(1 for x in rowsk if x["d"] > 0), n_seeds=len(rowsk))
    out["s3_per_seed"] = s3
    # (s4) NT 内訳ごとの窓内件数、§9-4 記述
    s4, desc = {}, {}
    for k in KS:
        s4[str(k)] = {}
        for a in (ARM_OF[k], U):
            R = arm_rows(rows, a)
            s4[str(k)][a] = {m: cnt(R, lambda r, m=m: is_hit(r, t[k]) and r["ms"] == m) for m in SPLIT7}
    for a in ("L3", "L4", U):
        R = arm_rows(rows, a)
        desc[a] = dict(n=len(R), match_split={m: cnt(R, lambda r, m=m: r["ms"] == m) for m in SPLIT7}, broken_post=cnt(R, lambda r: r["broken"]))
    share = {}
    for k in KS:
        for a in (ARM_OF[k], U):
            R = arm_rows(rows, a)
            h = cnt(R, lambda r: is_hit(r, t[k]))
            hn = cnt(R, lambda r: is_hit(r, t[k]) and r["ms"] in NT_SET)
            p, lo, hi = wilson(hn, h) if h else (None, None, None)
            share[f"{a}@t{k}"] = dict(hit_all=h, hit_nt=hn, share=p, wilson_lo=lo, wilson_hi=hi)
    out["s4_nt_breakdown_hits"] = s4
    out["descriptive"] = dict(arm_match_split=desc, nt_share_of_window_hits=share)
    # RR・S
    rr, S = {}, {}
    rng = random.Random(BOOT_SEED)
    for k in KS:
        L = arm_rows(rows, ARM_OF[k])
        f = lambda r: is_hit(r, t[k])
        nNT, nTr = cnt(L, lambda r: r["ms"] in NT_SET), cnt(L, lambda r: r["ms"] == "train")
        xNT, xTr = cnt(L, lambda r: f(r) and r["ms"] in NT_SET), cnt(L, lambda r: f(r) and r["ms"] == "train")
        rr[str(k)] = katz_rr(xNT, nNT, xTr, nTr)
        sc = seed_counts(rows, t, k, seeds)
        d_all = allb[k]["d"]
        bs = bootstrap_S(sc, rng)
        S[str(k)] = dict(point=(main[k]["d"] / d_all) if d_all > 0 else None, delta=main[k]["d"], delta_all=d_all, **bs)
    out["RR"], out["S"] = rr, S
    # §9-3 の分岐
    def rr_cls(k):
        r = rr[str(k)]
        if r["status"] == "undefined": return "undefined"
        return "ge1" if (r["rr"] >= 1) else "lt1"
    cls = {k: rr_cls(k) for k in KS}
    if g0["verdict"] == "FAIL":
        branch = "判定不能"
    elif h_final != "PASS":
        branch = "H_pipeline"
    elif nt_final == "PASS":
        if "undefined" in cls.values(): branch = "RR_undefined"
        elif all(c == "ge1" for c in cls.values()): branch = "H_gen"
        else: branch = "H_partial"
    elif nt_final == "FLAG":
        branch = "NT_FLAG"
    elif nt_final == "FAIL":
        branch = "NT_FAIL"
    else:
        branch = "未定義"
    out["branch"] = dict(name=branch, rr_class=cls)
    out["text"] = branch_text(out, branch)
    return out


def f3(x, sign=True):
    return "n/a" if x is None else (f"{x:+.3f}" if sign else f"{x:.3f}")


def ci(b):
    return f"{b['d']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}]"


def rr_str(r):
    if r["rr"] is None: return "未定義"
    if r["status"] == "inf": return "∞（学習配置の窓内 0 件）"
    if r["status"] == "zero": return "0（学習外の窓内 0 件）"
    return f"{r['rr']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"


def s_str(s):
    if s["point"] is None: return "n/a"
    if s["lo"] is None: return f"{s['point']:.2f}（区間なし）"
    return f"{s['point']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]"


def branch_text(o, branch):
    d3, d4 = o["G-105-NT"]["delta"]["3"], o["G-105-NT"]["delta"]["4"]
    r3, r4 = o["RR"]["3"], o["RR"]["4"]
    s3, s4 = o["S"]["3"], o["S"]["4"]
    pre = "v3（学習 seed 42 のモデル）では、"
    smp = "（seed 42 を発見標本、seed 45〜54 を確認標本とする。確認標本は各腕 n = 1280）"
    if branch == "判定不能":
        return "G-105-0（健全性）が FAIL のため、G-105-H・G-105-NT は判定不能。標本・経路の問題を調べる（腕の broken 率が 0.50 を超えた）。"
    if branch == "H_pipeline":
        return "G-105-H（陽性対照）が PASS でない。標本・経路の問題を疑う（v3 の既存 5 本は全部 A_hit PASS）。NT の結果は記述にとどめる。"
    if branch == "H_gen":
        return (f"{pre}学習データに無い配置（サイトキーで train に一致しない構造）に限っても、L3・L4 の窓内率は無条件より高い（Δ_3 = {ci(d3)}、Δ_4 = {ci(d4)}）。"
                f"学習外の構造は、学習配置の構造と同等以上の率で窓に入る（RR_3 = {rr_str(r3)}、RR_4 = {rr_str(r4)}）。条件付けの効果は、学習配置の取り出しだけでは説明できない。{smp}")
    if branch == "H_partial":
        return (f"{pre}学習データに無い配置に限っても、L3・L4 の窓内率は無条件より高い（Δ_3 = {ci(d3)}、Δ_4 = {ci(d4)}）。"
                f"ただし窓内の増分の大半は学習配置の構造で（S_3 = {s_str(s3)}、S_4 = {s_str(s4)}）、学習外の構造が窓に入る率は学習配置の構造より低い（RR_3 = {rr_str(r3)}、RR_4 = {rr_str(r4)}）。"
                f"主張は「取り出しを主とし、学習外の配置にも及ぶ」。{smp}")
    if branch == "RR_undefined":
        return f"{pre}NT は PASS（Δ_3 = {ci(d3)}、Δ_4 = {ci(d4)}）だが、RR が未定義（RR_3 = {rr_str(r3)}、RR_4 = {rr_str(r4)}）のため H_gen/H_partial を分けられない。親が判断する。"
    if branch == "NT_FLAG":
        extra = "（G-105-0 または (s1) による頭打ちを含む: " + "；".join(o["final"]["reasons"]) + "）" if o["final"]["reasons"] else ""
        sh = o["descriptive"]["nt_share_of_window_hits"]
        shs = "（実測: 窓内に占める学習外の割合 L3 " + f"{sh['L3@t3']['hit_nt']}/{sh['L3@t3']['hit_all']}、L4 {sh['L4@t4']['hit_nt']}/{sh['L4@t4']['hit_all']}。設計図の文言「2〜3 割」は実測に置き換えて書く）"
        return (f"{pre}窓内の構造の 2〜3 割は学習データに無い配置だった{shs}。学習外の配置に限った窓内率の差は、n = 1280 では確定しない（Δ_3 = {ci(d3)}、Δ_4 = {ci(d4)}）。"
                f"主張は「取り出し」の水準にとどめる。{extra}{smp}")
    if branch == "NT_FAIL":
        return f"{pre}学習データに無い配置に限ると、条件付けは窓内率を上げない（Δ_3 = {ci(d3)}、Δ_4 = {ci(d4)}）。条件付けの効果は、学習配置の取り出しによる。適用範囲として書く。{smp}"
    return "分岐未定義"


def render_md(o):
    L = []
    w = L.append
    w("# v105_gate 判定（設計図105 §9）")
    w("")
    w(f"- モード: {'witness（行数検査なし）' if o['witness_mode'] else '本番（3,840 行）'} / 行数 {o['n_rows']} / seed {o['seeds']}")
    w(f"- 目標: t_3 = {o['targets']['t_3']!r}、t_4 = {o['targets']['t_4']!r}")
    fi = o["final"]
    w(f"- **最終**: G-105-0 = {fi['G0']} / G-105-H = {fi['H']}（単独 {o['G-105-H']['standalone']}）/ G-105-NT = {fi['NT']}（単独 {o['G-105-NT']['standalone']}）")
    for r in fi["reasons"]:
        w(f"  - {r}")
    w(f"- **分岐**: {o['branch']['name']}（RR 区分 {o['branch']['rr_class']}）")
    w("")
    w("## G-105-0（合算腕）")
    w("| 腕 | n | broken_post | unassignable |"); w("|---|---|---|---|")
    for a, v in o["G-105-0"]["per_arm"].items():
        w(f"| {a} | {v['n']} | {v['broken']} ({v['broken_rate']:.3f}) | {v['unassignable']} ({v['unassignable_rate']:.3f}) |")
    w(f"- verdict: {o['G-105-0']['verdict']}")
    w("")
    for name, key, field in (("G-105-NT（Δ_k: NT∧hit）", "G-105-NT", "delta"), ("G-105-H（Δ^all_k: 窓内全体）", "G-105-H", "delta_all")):
        w(f"## {name}")
        w("| k | L 件数/n | U 件数/n | Δ [Newcombe 95%] |"); w("|---|---|---|---|")
        for k in ("3", "4"):
            b = o[key][field][k]
            w(f"| {k} | {b['xL']}/{b['nL']} | {b['xU']}/{b['nU']} | {ci(b)} |")
        w(f"- 単独 verdict: {o[key]['standalone']}")
        w("")
    w("## 大きさ（RR_k・S_k）")
    for k in ("3", "4"):
        r, s = o["RR"][k], o["S"][k]
        w(f"- k={k}: RR = {rr_str(r)}（NT∧hit {r['x1']}/{r['n1']} ÷ train∧hit {r['x0']}/{r['n0']}）。S = {s_str(s)}（Δ={s['delta']:+.4f}, Δ^all={s['delta_all']:+.4f}; {s.get('note','')} 有効 {s.get('n_valid')} 除外 {s.get('n_excluded')}）")
    w("")
    w("## 感度（判定に使わない。ただし (s1) は PASS の頭打ちに使う）")
    s1 = o["s1"]
    w(f"- (s1) 主 {s1['main']} / 上側（unassignable を NT）{s1['upper']['verdict']}: " + "、".join(f"Δ_{k}={ci(s1['upper']['delta'][k])}" for k in ("3", "4")) + f" / 下側 {s1['lower']['verdict']} / 頭打ち={s1['cap']}")
    s2 = o["s2_novel_only"]
    w(f"- (s2) novel だけ {s2['verdict']}: " + "、".join(f"Δ_{k}={ci(s2['delta'][k])}（{s2['delta'][k]['xL']} vs {s2['delta'][k]['xU']}）" for k in ("3", "4")))
    for k in ("3", "4"):
        s3 = o["s3_per_seed"][k]
        w(f"- (s3) k={k}: seed 別 Δ の最小 {s3['d_min']:+.3f}・最大 {s3['d_max']:+.3f}、点推定 >0 の seed {s3['n_seed_positive_point']}/{s3['n_seeds']}、per-seed L95>0 の seed {s3['n_seed_positive_L95']}/{s3['n_seeds']}")
        w("  - " + "、".join(f"s{x['seed']}: {x['xL']}/{x['nL']} vs {x['xU']}/{x['nU']} ({x['d']:+.3f})" for x in s3["per_seed"]))
    w("- (s4) NT 内訳ごとの窓内件数")
    for k in ("3", "4"):
        for a, v in o["s4_nt_breakdown_hits"][k].items():
            w(f"  - t{k} {a}: " + " ".join(f"{m}={v[m]}" for m in SPLIT7))
    w("")
    w("## 記述のみ（§9-4）")
    for a, v in o["descriptive"]["arm_match_split"].items():
        w(f"- {a}: n={v['n']} broken_post={v['broken_post']} " + " ".join(f"{m}={v['match_split'][m]}" for m in SPLIT7))
    for k, v in o["descriptive"]["nt_share_of_window_hits"].items():
        w(f"- 窓内に占める NT {k}: {v['hit_nt']}/{v['hit_all']}" + ("" if v["share"] is None else f" = {v['share']:.3f} (Wilson 95% [{v['wilson_lo']:.3f}, {v['wilson_hi']:.3f}])"))
    w("")
    w("## 本文の文言（§9-3）")
    w(o["text"])
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=f"{R105}/results/eval_samples.csv")
    ap.add_argument("--targets", default=f"{R105}/results/targets.json")
    ap.add_argument("--witness", action="store_true", help="行数・セル構成の検査を外す（seed 列が無ければ 42）。--out-prefix 必須")
    ap.add_argument("--out-prefix", default=None)
    a = ap.parse_args()
    if a.witness and not a.out_prefix:
        fatal("--witness には --out-prefix が必要（本番の出力先に書かない）")
    prefix = a.out_prefix or f"{R105}/results/v105_gate"
    if not a.witness and os.path.abspath(prefix) != f"{R105}/results/v105_gate":
        fatal("本番は --out-prefix を指定できない（出力は R105/results/v105_gate.{json,md} 固定）")
    for ext in (".json", ".md"):
        if os.path.exists(prefix + ext):
            fatal(f"{prefix + ext} が既に存在（上書き禁止）")
    tj = json.load(open(a.targets))
    t = {k: float(tj[f"t_{k}"]) for k in KS}
    rows = load_rows(a.input, a.witness)
    if not a.witness:
        check_production(rows)
    else:
        for arm in ("L3", "L4", U):
            if not arm_rows(rows, arm):
                fatal(f"入力に腕 {arm} が無い")
    o = analyze(rows, t, a.witness)
    o["input"] = dict(path=a.input, sha256=hashlib.sha256(open(a.input, "rb").read()).hexdigest(), targets_path=a.targets)
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    json.dump(o, open(prefix + ".json", "w"), ensure_ascii=False, indent=1, allow_nan=True)
    open(prefix + ".md", "w").write(render_md(o))
    fi = o["final"]
    print(f"V105_GATE G0={fi['G0']} H={fi['H']} NT={fi['NT']} (standalone H={o['G-105-H']['standalone']} NT={o['G-105-NT']['standalone']}) branch={o['branch']['name']} -> {prefix}.{{json,md}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
