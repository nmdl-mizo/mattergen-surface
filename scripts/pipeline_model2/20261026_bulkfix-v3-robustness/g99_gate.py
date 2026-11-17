#!/usr/bin/env python
"""g99_gate.py — 設計図99 §9（ゲート事前登録表）・§9-1（witness）・§9-2（読み方）の判定スクリプト。

使い方（mace-mh env・SLURM の CPU ジョブで。統括機では実行しない）:
  python g99_gate.py --run <run root> gate    [--out <g99_gate.json>] [--md <g99_gate.md>]   実データを読んで全ゲートを判定し、合成規則と §9-2 の読み方を出力する
  python g99_gate.py --run <run root> witness [--out-dir <tmp/g99_witness>]                      §9-1 の witness を全部実測して保存する（AC-9）。e4_judge.py judge を子プロセスで走らせる

入力（run root からの相対。無いゲートは「未入力」と出す。FLAG にも PASS にも数えない）:
  gen_s43/results/{eval_samples.csv,judge.json}   A(43)          gen_s44/results/…  A(44)          gen_m43/results/…  B（学習 seed 43 のモデル、生成 seed 42）
  gen_m44/results/…  B（学習 seed 44 のモデル、生成 seed 42。設計図101。eval_samples.csv が無ければ『未入力』、あって n_rows が 576 でなければ FATAL）
  dft/results/dft_table.csv   列: struct_id, arm, k, i, N, gamma_mace_post, E_dft, delta_gamma_dft, gamma_dft_abs, converged, role（sample|clean）   D1・D2
  r1rep/results/facet_counts.json   {"rep1": {"-5.2": {"target": "111", "match": int, "requested": 128}, "-5.0": {…}, "-4.9": {…}}, "rep2": {…}}   E(1)・E(2)
  seed 42（既存・読み取りのみ）: E_/results/eval_samples.csv と judge.json（§9-2 (i) の「42（既存）」の A_hit に使う）
定義（設計図99 §9・§3-D）:
  G-99-0(s)  e4_lib.health（緩和後の broken_post。A_T の正本 decide が使う G_72_2 の健全性と同じ集計）。PASS=flag が false、FAIL=ある腕で broken 率 > 0.50、それ以外 FLAG。
  A_hit(s)   緩和後の L3・L4 の hit 差（Newcombe 95%、条件付き − U。分母は腕の非 broken 件数、hit は |γ_post − t_k| ≤ 0.10）。PASS=L3 と L4 の両方で L95 > 0、FAIL=一方でも U95 < 0、他は FLAG。
  A_T(s)     judge.json の G_72_2.verdict をそのまま読む（正本 e4_lib.decide の出力）。
  D1  ρ_DM = Spearman(γ_DFT_abs, γ_MACE_post)（sample 行、converged、最大 50 件）。PASS=L95 ≥ 0.60 かつ n_valid ≥ 30、FAIL=U95 < 0.30、他は FLAG（n_valid < 30 は PASS にしない＝FLAG。FAIL は n に依らず U95 < 0.30 で成立）。
  D2  ρ_kD = Spearman(k, γ_DFT_abs)（L 腕の sample 行）。PASS=L95 > 0、FAIL=U95 < 0、他は FLAG。D1 が FAIL のときは判定しない。
  E(r) 3 目標の面一致率 match/requested（Wilson 95%）。PASS=3 目標すべて L95 ≥ 0.70、FAIL=どれか 1 つでも U95 < 0.50、他は FLAG。分母は要求数 128 に固定（C45）。
  CI（D1・D2）は構造を単位にしたブートストラップ 10000 回（seed 1）の percentile（設計図99 §3-D 5.）。判定順は全ゲート FAIL → PASS → FLAG（C35）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

THR_IN = 0.2941424852371579            # 設計図99 §3-0（E_/results/calibration.json の paired.thr_in。全桁で固定。再較正しない）
HIT_A = 0.10
BROKEN_FAIL = 0.50
N_BOOT = 10000
BOOT_SEED = 1
D1_PASS_L95, D1_FAIL_U95, D1_MIN_N = 0.60, 0.30, 30
E_PASS_L95, E_FAIL_U95, E_REQUESTED = 0.70, 0.50, 128
E_TARGETS = {"-5.2": "111", "-5.0": "100", "-4.9": "110"}   # 設計図99 §2-0（R1 の資産の行）: −5.2→(111)、−5.0→(100)、−4.9→(110)
ER1_ORIG = {"-5.2": 111, "-5.0": 121, "-4.9": 112}           # 元の R1（F1B.json:46-77。分母 128）
GAMMA_OFFSET = 1.8949                                          # 設計図99 §3-D 5.: γ_DFT_abs = 1.8949 + Δγ_DFT
NFS_E = "${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval"      # 計算ノード視点。統括機視点（${NFS_MOUNT_LOCAL}）との切替は rs() で行う
SEED42_EVAL = f"{NFS_E}/results/eval_samples.csv"
SEED42_JUDGE = f"{NFS_E}/results/judge.json"
ARMS_L = ("L1", "L2", "L3", "L4")
M44_ROWS = 128 * 4 + 64   # 設計図101 §3-D: m44 の eval_samples.csv の期待行数（L1〜L4 各 128 件＋U 64 件）。あるのに行数が違えば FATAL（腕が欠けたまま判定しない）
M44_NOTE = "m44 は、m43 が FLAG だったために足した（逐次追加）。"   # 設計図101 §9: どの分岐でも文頭の同じ位置に置く
K_OF = {"L1": 1, "L2": 2, "L3": 3, "L4": 4}

_L = {}   # 遅延ロードしたライブラリ（V3R_EVAL_ROOT を設定した後で import する）


def libs(run: str):
    if _L:
        return _L
    os.environ["V3R_EVAL_ROOT"] = run     # --run は必須引数。ここで明示的に設定する（既定値には落とさない）
    sys.path.insert(0, str(Path(run) / "scripts"))
    import numpy as np
    import pandas as pd
    from scipy.stats import rankdata

    import e4_judge as e4j
    import e4_lib as lib
    import e_common as ec

    _L.update(np=np, pd=pd, rankdata=rankdata, e4j=e4j, lib=lib, ec=ec, run=run)
    return _L


def rs(p: str) -> str:
    """${NFS_MOUNT_SERVER} ⇔ ${NFS_MOUNT_LOCAL} の実在する方を返す（e_common.resolve と同じ）。"""
    return libs(_L["run"])["ec"].resolve(p)


def _json_default(o):
    import numpy as np
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(f"JSON 化できない型: {type(o)}")


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------
# 個別ゲート（入力は DataFrame・数値。witness もこれらを直接呼ぶ）
# ----------------------------------------------------------------------------------------------
def gate_g990(df) -> dict:
    """G-99-0: e4_lib.health（緩和後）。FAIL → PASS → FLAG の順。"""
    h = libs(_L["run"])["e4j"].health_from(df, "post")
    rates = h["rates"]
    if any(r > BROKEN_FAIL for r in rates.values()):
        v = "FAIL"
    elif not h["flag"]:
        v = "PASS"
    else:
        v = "FLAG"
    return dict(verdict=v, rates=rates, spread_L=h["spread_L"], flag_abs=h["flag_abs"], flag_spread=h["flag_spread"], flag=h["flag"])


def hit_table(df, t) -> dict:
    """緩和後の水準別の hit（分母は腕の非 broken_post 件数）と U との差（Newcombe 95%）。k=1..4 すべて出す（判定は 3・4 だけ）。"""
    L = libs(_L["run"])
    np, lib = L["np"], L["lib"]
    out = {}
    um = (df["arm"] == "U") & ~df["broken_post"]
    gu = df.loc[um, "gamma_post"].to_numpy(float)
    for k in (1, 2, 3, 4):
        m = (df["arm"] == f"L{k}") & ~df["broken_post"]
        gl = df.loc[m, "gamma_post"].to_numpy(float)
        xl, nl = int((np.abs(gl - t[k]) <= HIT_A).sum()), int(len(gl))
        xu, nu = int((np.abs(gu - t[k]) <= HIT_A).sum()), int(len(gu))
        d, lo, hi = lib.newcombe_diff(xl, nl, xu, nu)
        out[k] = dict(x=xl, n=nl, xu=xu, nu=nu, diff=d, lo=lo, hi=hi)
    return out


def gate_ahit(df, t, g990_verdict: str | None = None) -> dict:
    """A_hit / B_hit。raw は G-99-0 を見ない判定。final は合成規則（G-99-0 FAIL→判定不能、FLAG→PASS を FLAG に頭打ち）を適用した値。"""
    ht = hit_table(df, t)
    neg = [k for k in (3, 4) if ht[k]["hi"] < 0]
    pos = [k for k in (3, 4) if ht[k]["lo"] > 0]
    raw = "FAIL" if neg else ("PASS" if len(pos) == 2 else "FLAG")
    final = raw
    note = ""
    if g990_verdict == "FAIL":
        final, note = "判定不能", "G-99-0 が FAIL（合成規則）"
    elif g990_verdict == "FLAG" and raw == "PASS":
        final, note = "FLAG", "G-99-0 が FLAG のため PASS を FLAG に頭打ち（合成規則）"
    return dict(raw=raw, verdict=final, note=note, L3=ht[3], L4=ht[4], levels=ht)


def gate_at(judge: dict, g990: dict | None = None) -> dict:
    """A_T / B_T: judge.json の G_72_2.verdict をそのまま使う（正本 e4_lib.decide）。thr_in が THR_IN と全桁で違えば例外（再較正の混入）。"""
    g = judge.get("G_72_2")
    thr = judge.get("G_72_K", {}).get("thr_in")
    if thr is None or float(thr) != THR_IN:
        raise SystemExit(f"FATAL: judge.json の thr_in={thr!r} が {THR_IN!r} と全桁で一致しない（再較正の混入）")
    if g is None:
        return dict(verdict="FLAG", reasons=["G-72-K discriminable=false（G_72_2 なし）"], mode=judge.get("analysis_mode"))
    out = dict(verdict=g["verdict"], reasons=list(g["reasons"]), mode=judge.get("analysis_mode"), T=g["T"], nq=g["nq"], T_worst=g["T_worst"],
               T_best=g["T_best"], T_34=g.get("T_34"), nq_34=g.get("nq_34"), tied_rate=g.get("tied_rate"), health_flag=g.get("health_flag"))
    if g990 is not None:
        if g990["verdict"] == "FAIL":
            out["final"] = "判定不能"
            out["note"] = "G-99-0 が FAIL（合成規則）"
        else:
            out["final"] = g["verdict"]
        if bool(g.get("health_flag")) != bool(g990["flag"]):
            raise SystemExit("FATAL: G-99-0 の flag と judge.json G_72_2.health_flag が食い違う（同じ集計のはず）")
    if judge.get("analysis_mode") != "paired":
        out["warn"] = f"analysis_mode={judge.get('analysis_mode')!r}（paired でない。thr_in は paired の値を検査済みだが対の成立を確認すること）"
    return out


def boot_spearman(x, y, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    """構造を単位にしたブートストラップ（復元抽出）の percentile 95% 区間。戻り値 (rho, lo, hi, n_boot_valid)。"""
    L = libs(_L["run"])
    np, rankdata, lib = L["np"], L["rankdata"], L["lib"]
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = lib.spearman_fast(x, y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    rx, ry = rankdata(x[idx], axis=1), rankdata(y[idx], axis=1)
    rxc, ryc = rx - rx.mean(1, keepdims=True), ry - ry.mean(1, keepdims=True)
    den = np.sqrt((rxc ** 2).sum(1) * (ryc ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (rxc * ryc).sum(1) / den
    r = r[np.isfinite(r)]
    lo, hi = (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))) if len(r) else (float("nan"), float("nan"))
    return float(rho), lo, hi, int(len(r))


def _valid_rows(tab):
    L = libs(_L["run"])
    np = L["np"]
    conv = tab["converged"].astype(str).str.strip().str.lower().isin(("true", "1", "yes"))
    ok = (tab["role"].astype(str).str.strip() == "sample") & conv & np.isfinite(tab["gamma_dft_abs"].astype(float)) & np.isfinite(tab["gamma_mace_post"].astype(float))
    return tab[ok]


def gate_d1(tab) -> dict:
    v = _valid_rows(tab)
    n = len(v)
    if n < 3:
        return dict(verdict="FLAG", n_valid=n, reason="n_valid < 3（ρ を定義できない）")
    rho, lo, hi, nb = boot_spearman(v["gamma_dft_abs"].astype(float), v["gamma_mace_post"].astype(float))
    if hi < D1_FAIL_U95:
        verdict = "FAIL"
    elif lo >= D1_PASS_L95 and n >= D1_MIN_N:
        verdict = "PASS"
    else:
        verdict = "FLAG"
    d = dict(verdict=verdict, rho=rho, L95=lo, U95=hi, n_valid=n, n_boot_valid=nb)
    if n < D1_MIN_N:
        d["reason"] = f"n_valid={n} < {D1_MIN_N}（PASS にしない）"
    return d


def gate_d2(tab, d1: dict | None) -> dict:
    if d1 is not None and d1.get("verdict") == "FAIL":
        return dict(verdict="判定せず", reason="D1 が FAIL（MACE と DFT が別の尺度。合成規則）")
    L = libs(_L["run"])
    v = _valid_rows(tab)
    v = v[v["arm"].isin(ARMS_L)]
    n = len(v)
    if n < 3:
        return dict(verdict="FLAG", n_valid=n, reason="L 腕の有効行 < 3")
    k = v["arm"].map(K_OF).to_numpy(float)
    g = v["gamma_dft_abs"].astype(float).to_numpy()
    rho, lo, hi, nb = boot_spearman(k, g)
    verdict = "FAIL" if hi < 0 else ("PASS" if lo > 0 else "FLAG")
    # 記述（判定に使わない）: ρ(k, N)、ρ(k, 吸着原子数)、DFT の hit
    t = L["ec"].load_targets()
    Nn = v["N"].astype(float).to_numpy()
    desc = dict(rho_k_N=L["lib"].spearman_fast(k, Nn), rho_k_nads=L["lib"].spearman_fast(k, Nn - 56.0),
                dft_hit=int((L["np"].abs(g - L["np"].array([t[int(kk)] for kk in k])) <= HIT_A).sum()), n=n)
    return dict(verdict=verdict, rho=rho, L95=lo, U95=hi, n_valid=n, n_boot_valid=nb, description=desc)


def gate_e(counts_r: dict) -> dict:
    """E(r): counts_r = {"-5.2": {"target": "111", "match": int, "requested": 128}, …}。キーと target は設計図99 §2-0 の 3 目標に固定。分母は要求数 128。"""
    L = libs(_L["run"])
    lib = L["lib"]
    if set(counts_r) != set(E_TARGETS):
        raise SystemExit(f"FATAL: facet_counts の目標キー {sorted(counts_r)} が {sorted(E_TARGETS)} でない")
    per = {}
    for key, tf in E_TARGETS.items():
        c = counts_r[key]
        if str(c["target"]) != tf:
            raise SystemExit(f"FATAL: 目標 {key} の面が {c['target']!r}（期待 {tf!r}）")
        if int(c["requested"]) != E_REQUESTED:
            raise SystemExit(f"FATAL: 目標 {key} の requested={c['requested']} が {E_REQUESTED} でない（分母は要求数に固定・C45）")
        m = int(c["match"])
        if not 0 <= m <= E_REQUESTED:
            raise SystemExit(f"FATAL: 目標 {key} の match={m} が範囲外")
        p, lo, hi = lib.wilson(m, E_REQUESTED)
        per[key] = dict(target=tf, match=m, requested=E_REQUESTED, rate=p, L95=lo, U95=hi)
    if any(v["U95"] < E_FAIL_U95 for v in per.values()):
        verdict = "FAIL"
    elif all(v["L95"] >= E_PASS_L95 for v in per.values()):
        verdict = "PASS"
    else:
        verdict = "FLAG"
    return dict(verdict=verdict, per_target=per)


# ----------------------------------------------------------------------------------------------
# 実データの読み込みと合成規則・読み方
# ----------------------------------------------------------------------------------------------
READING_TEXT = {
    "2c": "2c は記述のみ（ゲートなし）。読み方（§3-C 5.）: 『gs とともに単調に増える』と書いてよいのは両水準（L3・L4）で Theil–Sen の傾きの L95 > 0 のときだけ。"
          "gs 4 の broken 率が gs 2 より 0.10 以上高ければ『強度を上げると崩れが増える』と併記する。e4_lib.health の基準（腕の broken 率 > 0.20）に当たる腕は傾きから外して書く。"
          "腕が外れて gs の点が 3 点になったときは傾きを出すが『3 点』と明記する。再緩和（ctrl_relax）と E_ の γ_post の差は記述（中央値と最大値）のみで判定に使わない。",
}


def _seed_block(run: Path, rel: str, t, expect_rows: int | None = None) -> dict:
    d = run / rel / "results"
    ev, jd = d / "eval_samples.csv", d / "judge.json"
    out = dict(inputs=dict(eval_samples=str(ev), judge=str(jd), eval_present=ev.exists(), judge_present=jd.exists()),
               G990=dict(verdict="未入力"), A_hit=dict(verdict="未入力"), A_T=dict(verdict="未入力"))
    L = libs(_L["run"])
    if ev.exists():
        df = L["e4j"].read_eval(str(ev))
        out["n_rows"] = int(len(df))
        if expect_rows is not None and out["n_rows"] != expect_rows:
            raise SystemExit(f"FATAL: {ev} の n_rows={out['n_rows']} が {expect_rows} でない（腕が欠けたまま判定しない。設計図101 §3-D）")
        out["G990"] = gate_g990(df)
        out["A_hit"] = gate_ahit(df, t, out["G990"]["verdict"])
        out["inputs"]["eval_sha256"] = sha256(ev)
    if jd.exists():
        out["A_T"] = gate_at(json.loads(jd.read_text()), out["G990"] if "flag" in out["G990"] else None)
        out["inputs"]["judge_sha256"] = sha256(jd)
    return out


def _num(x, sign: bool = False) -> str:
    """設計図101 §9 の表記: 負は U+2212（−）、sign=True なら正に + を付ける（例 +0.142、−0.070）。"""
    return ("−" if x < 0 else ("+" if sign else "")) + f"{abs(x):.3f}"


def _diff_ci(d: dict) -> str:
    return f"{_num(d['diff'], True)} [{_num(d['lo'])}, {_num(d['hi'])}]"


def _sign_word(d: dict, first: bool) -> str:
    """差の信頼区間が 0 に対してどこにあるか。first=True は文の前半（読点で続く形）。"""
    if d["lo"] > 0:
        return "正で、" if first else "正"
    if d["hi"] < 0:
        return "負で、" if first else "負"
    return "信頼区間が 0 をまたぎ、" if first else "信頼区間が 0 をまたぐ"


def reading_ii(res: dict) -> dict:
    """設計図101 §9 (ii') 学習 seed に対する頑健性。seed 42（発見標本）・m43・m44 を合算せずに読む。どの分岐も M44_NOTE（逐次追加の開示）を文頭に置く。
    m44 の B_hit（合成規則適用後）に応じた5分岐: PASS / FLAG / FAIL / 判定不能（G-99-0(m44) が FAIL）/ 未入力（凍結時）。"""
    m43, m44 = res["m43"], res["m44"]
    b43, b44 = m43["A_hit"].get("verdict"), m44["A_hit"].get("verdict")
    out = dict(B_hit=b43, B_hit_m43=b43, B_hit_m44=b44)
    if b43 != "FLAG":
        out["text"] = f"(ii') は m43 の B_hit が FLAG であることが前提（設計図101 §9）。B_hit(m43)={b43} なので設計図99 §9-2(ii) に戻って読む（B_hit(m44)={b44}）"
        return out
    if b44 == "PASS":
        a43 = m43["A_hit"]
        out["text"] = (M44_NOTE + "学習 seed 42（発見標本）で見た L3・L4 の取り出しは、独立な学習 seed 2 本のうち 1 本（44）で再現した。"
                       f"もう 1 本（43）では、L4 の差 {_diff_ci(a43['L4'])} は{_sign_word(a43['L4'], True)}L3 の差 {_diff_ci(a43['L3'])} は{_sign_word(a43['L3'], False)}"
                       f"（m44: L3 の差 {_diff_ci(m44['A_hit']['L3'])}、L4 の差 {_diff_ci(m44['A_hit']['L4'])}。3 モデルの値は記述の表）")
    elif b44 == "FLAG":
        a = m44["A_hit"]
        txt = (M44_NOTE + "独立な学習 seed 2 本（43・44）のどちらでも、L3・L4 の両方で差は確定しない。"
               f"各本の L3・L4・U の値は記述の表のとおり（m43: L3 の差 {_diff_ci(m43['A_hit']['L3'])}、L4 の差 {_diff_ci(m43['A_hit']['L4'])}。"
               f"m44: L3 の差 {_diff_ci(a['L3'])}、L4 の差 {_diff_ci(a['L4'])}）。主張は学習 seed 42 のモデルに限る")
        if a.get("raw") == "PASS":   # G-99-0(m44) が FLAG による頭打ち。理由を併記する
            g = m44["G990"]
            txt += ("。この FLAG は頭打ち（raw は PASS）: G-99-0(m44) が FLAG のため PASS を FLAG に頭打ち。G-99-0 の理由: "
                    f"broken 率 {', '.join(f'{k}={v:.3f}' for k, v in g['rates'].items())}、flag_abs={g.get('flag_abs')}、flag_spread={g.get('flag_spread')}（spread_L={g.get('spread_L')}）")
        out["text"] = txt
    elif b44 == "FAIL":
        out["text"] = M44_NOTE + "m44 では、L3 か L4 で条件付きが無条件を下回る（U95 < 0）。L3・L4 の取り出しは学習 seed に依存する"
    elif b44 == "判定不能":
        rates = m44["G990"]["rates"]
        over = ", ".join(f"{k}={v:.3f}" for k, v in rates.items() if v > BROKEN_FAIL)
        out["text"] = M44_NOTE + f"学習 seed の頑健性は未確定（m44 は有効性検査で不成立。broken 率が {BROKEN_FAIL:.2f} を超えた腕: {over}）"
    elif b44 == "未入力":
        out["text"] = (M44_NOTE + "凍結時の未入力: 学習 seed 42 以外の 1 本（43）では確定しない。m44 は学習（投入 ID）中で未完。"
                       "投稿前に B_hit(m44) が出れば (ii') で差し替える（m44 の結果を待つために凍結を遅らせない）")
    else:
        out["text"] = f"想定外の B_hit(m44)={b44!r}"
    return out


def hit_rate_table(res: dict) -> dict:
    """設計図101 §3-D（R2）の記述: 3 モデル（seed 42・m43・m44）× {L3, L4, U} の緩和後 hit 率（Wilson 95%）。判定に使わない。
    U は目標ごとに hit の判定が変わるので U@t3（L3 の目標で数えた U）と U@t4 の2列に分ける。分母は腕の非 broken_post 件数（gate_ahit の hit_table と同じ）。"""
    lib = libs(_L["run"])["lib"]
    out = {}
    for key in ("seed42", "m43", "m44"):
        a = res[key]["A_hit"]
        if "levels" not in a:
            out[key] = dict(verdict="未入力")
            continue
        row = {}
        for k in (3, 4):
            lv = a["levels"][k]
            for nm, x, n in ((f"L{k}", lv["x"], lv["n"]), (f"U@t{k}", lv["xu"], lv["nu"])):
                p, lo, hi = lib.wilson(int(x), int(n))
                row[nm] = dict(x=int(x), n=int(n), rate=p, L95=lo, U95=hi)
        out[key] = row
    return out


def reading(res: dict) -> dict:
    """§9-2 の読み方（規則型）。入力が欠けていれば『未確定』にする。"""
    r = {}
    # (i) 生成 seed
    ah = {"42": res["seed42"]["A_hit"]["verdict"], "43": res["s43"]["A_hit"].get("verdict"), "44": res["s44"]["A_hit"].get("verdict")}
    missing = [s for s, v in ah.items() if v == "未入力"]
    n_pass = sum(1 for v in ah.values() if v == "PASS")
    if missing:
        txt = f"未確定（入力待ち: seed {','.join(missing)}）。現時点で PASS は {n_pass} 本"
    elif n_pass == 3:
        txt = "生成 seed 3 本で、L3・L4 の取り出しが再現する（seed 42 は発見標本、43・44 は確認標本）"
    elif n_pass == 2:
        txt = "3 本中 2 本で再現と書き、3 本の値を全部表に出す"
    else:
        txt = "seed 42 に依存した結果とみなし、R2 の主張を弱めて書き直す"
    r["i_generation_seed"] = dict(A_hit=ah, n_pass=n_pass, text=txt)
    # (ii') 学習 seed（設計図101 §9。設計図99 §9-2(ii) を置き換える）
    r["ii_ckpt"] = reading_ii(res)
    # (iii) 順序の限定句
    lim = {}
    for lbl, key in (("A(43)", "s43"), ("A(44)", "s44"), ("B(m43)", "m43"), ("B(m44)", "m44")):
        h, tv = res[key]["A_hit"].get("verdict"), res[key]["A_T"].get("final", res[key]["A_T"].get("verdict"))
        reasons = res[key]["A_T"].get("reasons") or []
        if h != "PASS":
            s = "限定句は付けない（hit が PASS でない）"
        elif tv == "PASS":
            s = "『順序も保たれる』と添えてよい"
        elif tv == "FLAG" and any(x.startswith("片側") for x in reasons):
            s = "hit の差は再現する。隣接水準の順序は未解決"
        elif tv in ("未入力",):
            s = "未確定（T の入力待ち）"
        else:
            s = f"順序の判定は {tv}（理由 {reasons}）。限定句に使うが主張の本体には使わない"
        lim[lbl] = dict(A_hit=h, T=tv, text=s)
    r["iii_order_qualifier"] = lim
    # (iv) MLIP
    d1, d2 = res["D1"], res["D2"]
    if d1["verdict"] == "未入力":
        t4 = "未確定（DFT の入力待ち）"
    elif d2["verdict"] == "PASS":
        t4 = "DFT でも水準の順序が一致する（n=40）"
    elif d2["verdict"] == "FLAG":
        t4 = "n=40 では DFT の順序を確定できない（ρ と CI をそのまま書き、主張は MACE の上に限定する）"
    elif d2["verdict"] == "FAIL":
        t4 = "主張を MACE の上に限定し、DFT で順序が消えることを明記する"
    else:
        t4 = "D1 が FAIL のため D2 は判定しない。MACE と DFT が別の尺度なので、主張を MACE の上に限定する"
    r["iv_mlip"] = dict(D1=d1["verdict"], D2=d2["verdict"], text=t4)
    # (v) R1
    e1, e2 = res["E"]["rep1"]["verdict"], res["E"]["rep2"]["verdict"]
    if "未入力" in (e1, e2):
        t5 = "未確定（R1 再生成の入力待ち）"
    elif e1 == e2 == "PASS":
        t5 = "独立な再生成 2 回でも面選択が再現する（Wilson 95%）。学習 seed は 1 本"
    else:
        t5 = "どちらかが FLAG・FAIL。両方の値を併記する"
    r["v_r1"] = dict(E1=e1, E2=e2, text=t5)
    r["2c"] = READING_TEXT["2c"]
    return r


def evaluate(run: str, m44_root: str | None = None) -> dict:
    """m44_root: witness 用。m44 の入力（gen_m44/results/…）だけをこの root から読む（既定は run。本番では使わない）。"""
    L = libs(run)
    ec, pd = L["ec"], L["pd"]
    t = ec.load_targets()
    runp = Path(run)
    res = {"created": time.strftime("%FT%T"), "run": run, "thr_in": THR_IN, "targets": {str(k): v for k, v in t.items()}}
    # seed 42（既存）
    e42 = L["e4j"].read_eval(rs(SEED42_EVAL))
    g42 = gate_g990(e42)
    res["seed42"] = dict(G990=g42, A_hit=gate_ahit(e42, t, g42["verdict"]), A_T=gate_at(json.loads(Path(rs(SEED42_JUDGE)).read_text()), g42),
                         inputs=dict(eval_samples=rs(SEED42_EVAL), eval_sha256=sha256(rs(SEED42_EVAL)), judge=rs(SEED42_JUDGE), judge_sha256=sha256(rs(SEED42_JUDGE))))
    for key, rel in (("s43", "gen_s43"), ("s44", "gen_s44"), ("m43", "gen_m43"), ("m44", "gen_m44")):
        res[key] = _seed_block(Path(m44_root) if (key == "m44" and m44_root) else runp, rel, t, M44_ROWS if key == "m44" else None)
    # D1・D2
    dft = runp / "dft" / "results" / "dft_table.csv"
    if dft.exists():
        tab = pd.read_csv(dft, keep_default_na=False, na_values=[""])
        need = {"struct_id", "arm", "k", "i", "N", "gamma_mace_post", "E_dft", "delta_gamma_dft", "gamma_dft_abs", "converged", "role"}
        if not need <= set(tab.columns):
            raise SystemExit(f"FATAL: dft_table.csv の列が足りない: {sorted(need - set(tab.columns))}")
        res["D1"] = gate_d1(tab)
        res["D2"] = gate_d2(tab, res["D1"])
        res["D_inputs"] = dict(path=str(dft), sha256=sha256(dft), n_rows=int(len(tab)), n_sample=int((tab["role"] == "sample").sum()), n_clean=int((tab["role"] == "clean").sum()))
    else:
        res["D1"] = dict(verdict="未入力", path=str(dft))
        res["D2"] = dict(verdict="未入力", path=str(dft))
    # E
    fc = runp / "r1rep" / "results" / "facet_counts.json"
    res["E"] = {}
    if fc.exists():
        j = json.loads(fc.read_text())
        for rep in ("rep1", "rep2"):
            res["E"][rep] = gate_e(j[rep]) if rep in j else dict(verdict="未入力", reason=f"{rep} が facet_counts.json に無い")
        res["E_inputs"] = dict(path=str(fc), sha256=sha256(fc))
    else:
        for rep in ("rep1", "rep2"):
            res["E"][rep] = dict(verdict="未入力", path=str(fc))
    res["2c"] = dict(verdict="記述のみ", reading=READING_TEXT["2c"])
    res["composite_rules"] = [
        "G-99-0(s) が FAIL の seed: A_hit(s)・A_T(s) は判定しない（判定不能と記録）",
        "G-99-0(s) が FLAG の seed: A_hit(s) は計算するが PASS でも上限を FLAG にする。A_T(s) は正本 decide が『健全性』で FLAG にする",
        "D1 が FAIL のときは D2 を判定しない",
        "seed を合算した値は判定に使わない。入力が無いゲートは『未入力』（FLAG にも PASS にも数えない）",
    ]
    res["description_hit_rates"] = hit_rate_table(res)
    res["reading"] = reading(res)
    return res


def render_text(res: dict) -> str:
    def f(x, nd=3):
        return "NA" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))

    lines = ["# g99_gate（設計図99 §9）", f"- 作成: {res['created']}  run: {res['run']}  thr_in={res['thr_in']!r}", ""]
    lines += ["## ゲート判定", "| ゲート | 対象 | verdict | 数値 |", "|---|---|---|---|"]
    for key, lbl in (("seed42", "42（既存）"), ("s43", "43"), ("s44", "44"), ("m43", "m43(生成 seed 42)"), ("m44", "m44(生成 seed 42)")):
        b = res[key]
        g = b["G990"]
        lines.append(f"| G-99-0 | {lbl} | {g['verdict']} | broken 率 " + (", ".join(f"{a}={f(v)}" for a, v in g["rates"].items()) if "rates" in g else "") + " |")
        a = b["A_hit"]
        if "L3" in a:
            lines.append(f"| A_hit(B_hit) | {lbl} | {a['verdict']}（raw {a['raw']}） | L3 {f(a['L3']['diff'])} [{f(a['L3']['lo'])}, {f(a['L3']['hi'])}] ({a['L3']['x']}/{a['L3']['n']} vs {a['L3']['xu']}/{a['L3']['nu']}); "
                         f"L4 {f(a['L4']['diff'])} [{f(a['L4']['lo'])}, {f(a['L4']['hi'])}] ({a['L4']['x']}/{a['L4']['n']} vs {a['L4']['xu']}/{a['L4']['nu']}) {a['note']} |")
        else:
            lines.append(f"| A_hit(B_hit) | {lbl} | {a['verdict']} | |")
        t = b["A_T"]
        lines.append(f"| A_T(B_T) | {lbl} | {t.get('final', t['verdict'])}（正本 {t['verdict']}） | " + (f"T={f(t.get('T'))} nq={f(t.get('nq'))} T_34={f(t.get('T_34'))} nq_34={f(t.get('nq_34'))} 理由={t.get('reasons')} {t.get('warn', '')}" if 'T' in t else "") + " |")
    d1, d2 = res["D1"], res["D2"]
    lines.append(f"| D1 | ρ_DM | {d1['verdict']} | " + (f"ρ={f(d1.get('rho'))} [{f(d1.get('L95'))}, {f(d1.get('U95'))}] n_valid={d1.get('n_valid')} {d1.get('reason', '')}" if 'rho' in d1 or 'n_valid' in d1 else "") + " |")
    lines.append(f"| D2 | ρ_kD | {d2['verdict']} | " + (f"ρ={f(d2.get('rho'))} [{f(d2.get('L95'))}, {f(d2.get('U95'))}] n_valid={d2.get('n_valid')} {d2.get('reason', '')}" if 'rho' in d2 else d2.get('reason', '')) + " |")
    for rep in ("rep1", "rep2"):
        e = res["E"][rep]
        lines.append(f"| E({rep[-1]}) | 面一致率 | {e['verdict']} | " + (", ".join(f"{k}→{v['target']}: {v['match']}/{v['requested']} [{f(v['L95'])}, {f(v['U95'])}]" for k, v in e["per_target"].items()) if "per_target" in e else e.get("reason", "")) + " |")
    lines.append("| 2c | gs 掃引 | 記述のみ | |")
    lines += ["", "## 合成規則"] + [f"- {x}" for x in res["composite_rules"]]

    def cell(d):
        return f"{d['x']}/{d['n']} = {f(d['rate'])} [{f(d['L95'])}, {f(d['U95'])}]"

    lines += ["", "## 記述: 3 モデル × {L3, L4, U} の緩和後 hit 率（Wilson 95%。判定に使わない。設計図101 §3-D）",
              "| モデル（学習 seed） | L3 | U（目標 t3） | L4 | U（目標 t4） |", "|---|---|---|---|---|"]
    for key, lbl in (("seed42", "42（発見標本・GPU14）"), ("m43", "m43（GPU14）"), ("m44", "m44（gpuix RTX6000PRO）")):
        d = res["description_hit_rates"][key]
        lines.append(f"| {lbl} | " + (" | ".join(cell(d[c]) for c in ("L3", "U@t3", "L4", "U@t4")) if "L3" in d else " | ".join(["未入力"] * 4)) + " |")
    r = res["reading"]
    lines += ["", "## §9-2 の読み方（適用結果）",
              f"- (i) 生成 seed: A_hit = {r['i_generation_seed']['A_hit']}、PASS {r['i_generation_seed']['n_pass']} 本 → {r['i_generation_seed']['text']}",
              f"- (ii') 学習 seed: B_hit(m43) = {r['ii_ckpt']['B_hit_m43']}、B_hit(m44) = {r['ii_ckpt']['B_hit_m44']} → {r['ii_ckpt']['text']}"]
    for lbl, v in r["iii_order_qualifier"].items():
        lines.append(f"- (iii) 順序の限定句 {lbl}: hit={v['A_hit']} T={v['T']} → {v['text']}")
    lines += [f"- (iv) MLIP: D1={r['iv_mlip']['D1']} D2={r['iv_mlip']['D2']} → {r['iv_mlip']['text']}",
              f"- (v) R1: E(1)={r['v_r1']['E1']} E(2)={r['v_r1']['E2']} → {r['v_r1']['text']}",
              f"- 2c: {r['2c']}", "",
              "完璧なモデルの検算（C18）: hit の差が大きく DFT とも一致するモデルなら A_hit・B_hit・D2・E はすべて PASS。A_T は T_34 の余裕が小さく FLAG になりうるが、(iii) により主張の本体は弱まらない。"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------
# witness（§9-1。AC-9）
# ----------------------------------------------------------------------------------------------
def _payload_cols(df):
    keep = {"arm", "i", "N", "target", "in_range", "tied_group"}
    return [c for c in df.columns if c not in keep]


def _apply_src(df, src_idx):
    """out の第 j 行の『ラベル以外の中身』を df の第 src_idx[j] 行から取る（列ごとに dtype を保つ）。"""
    out = df.copy()
    for c in _payload_cols(df):
        out[c] = df[c].to_numpy()[src_idx]
    return out


def permute_pairs(df, seed: int):
    """対 i ごとに、L1〜L4 の 4 行の『ラベル以外の中身』（γ・broken・構造キーなど）を並べ替える（k ラベルを対の中で置換）。"""
    L = libs(_L["run"])
    np = L["np"]
    rng = np.random.default_rng(seed)
    src = np.arange(len(df))
    pos = {(a, int(i)): j for j, (a, i) in enumerate(zip(df["arm"], df["i"]))}
    for i in sorted(int(x) for x in df.loc[df["arm"].isin(ARMS_L), "i"].unique()):
        idx = [pos[(a, i)] for a in ARMS_L]
        perm = rng.permutation(4)
        for j, p in enumerate(perm):
            src[idx[j]] = idx[p]
    return _apply_src(df, src)


def swap_l3_l4(df):
    """対 i ごとに L3 と L4 の中身（γ・broken など）を入れ替える。"""
    L = libs(_L["run"])
    np = L["np"]
    src = np.arange(len(df))
    pos = {(a, int(i)): j for j, (a, i) in enumerate(zip(df["arm"], df["i"]))}
    for i in sorted(int(x) for x in df.loc[df["arm"].isin(("L3", "L4")), "i"].unique()):
        j3, j4 = pos[("L3", i)], pos[("L4", i)]
        src[j3], src[j4] = j4, j3
    return _apply_src(df, src)


def post_from_pre(df):
    out = df.copy()
    out["gamma_post"] = out["gamma_pre"]
    out["broken_post"] = out["broken_pre"]
    return out


def synth_hits(df, t, x3, x4, xu3, xu4):
    """合成の hit 数: L3 を x3 件・L4 を x4 件（先頭行から）、U を t3 で xu3 件・t4 で xu4 件にする。ほかは hit にならない値（t_k+0.5、U は 1.0）。broken_post は全 False。"""
    out = df.copy()
    out["broken_post"] = False
    for k, x in ((3, x3), (4, x4)):
        m = out.index[out["arm"] == f"L{k}"]
        g = [t[k]] * x + [t[k] + 0.5] * (len(m) - x)
        out.loc[m, "gamma_post"] = g
    mu = out.index[out["arm"] == "U"]
    g = [t[3]] * xu3 + [t[4]] * xu4 + [1.0] * (len(mu) - xu3 - xu4)
    out.loc[mu, "gamma_post"] = g
    return out


def set_broken(df, arm_rates: dict):
    """broken_post を、腕ごとに先頭（i 昇順）の n 行だけ True にする（arm_rates: arm -> 件数）。"""
    out = df.copy()
    out["broken_post"] = False
    for a, n in arm_rates.items():
        m = out.index[out["arm"] == a][:n]
        out.loc[m, "broken_post"] = True
    return out


def make_dft_table(e42, n_u=10, per_arm=10):
    """§3-D 1. の規則で 50 件を選び（L1〜L4 の 4 腕すべてで非 broken_post の共通 i を昇順に per_arm 件、U は i<64 の非 broken を昇順に n_u 件。γ は見ない）、
    dft_table.csv と同じ列の DataFrame を作る。gamma_mace_post は E_ seed 42 の値。DFT 側の値は呼び出し側が入れる。"""
    L = libs(_L["run"])
    np, pd = L["np"], L["pd"]
    ok = e42[~e42["broken_post"]]
    common = None
    for a in ARMS_L:
        s = set(ok.loc[ok["arm"] == a, "i"])
        common = s if common is None else common & s
    ci = sorted(common)[:per_arm]
    rows = []
    for a in ARMS_L:
        for i in ci:
            r = e42[(e42["arm"] == a) & (e42["i"] == i)].iloc[0]
            rows.append(dict(struct_id=f"{a}_{i}", arm=a, k=K_OF[a], i=int(i), N=int(r["N"]), gamma_mace_post=float(r["gamma_post"])))
    ui = sorted(ok.loc[(ok["arm"] == "U") & (ok["i"] < 64), "i"])[:n_u]
    for i in ui:
        r = e42[(e42["arm"] == "U") & (e42["i"] == i)].iloc[0]
        rows.append(dict(struct_id=f"U_{i}", arm="U", k=0, i=int(i), N=int(r["N"]), gamma_mace_post=float(r["gamma_post"])))
    t = pd.DataFrame(rows)
    t["E_dft"] = np.nan
    t["delta_gamma_dft"] = np.nan
    t["gamma_dft_abs"] = np.nan
    t["converged"] = True
    t["role"] = "sample"
    return t


def _fill(t, gdft):
    t = t.copy()
    t["gamma_dft_abs"] = gdft
    t["delta_gamma_dft"] = t["gamma_dft_abs"] - GAMMA_OFFSET
    clean = dict(struct_id="clean", arm="clean", k=0, i=-1, N=56, gamma_mace_post=float("nan"), E_dft=float("nan"), delta_gamma_dft=0.0,
                 gamma_dft_abs=GAMMA_OFFSET, converged=True, role="clean")
    L = libs(_L["run"])
    return L["pd"].concat([t, L["pd"].DataFrame([clean])], ignore_index=True)


def run_witness(run: str, outdir: Path) -> int:
    L = libs(run)
    np, pd, ec, e4j, lib = L["np"], L["pd"], L["ec"], L["e4j"], L["lib"]
    outdir.mkdir(parents=True, exist_ok=True)
    t = ec.load_targets()
    e42 = e4j.read_eval(rs(SEED42_EVAL))
    rows = []   # (gate, case, expected, actual, detail)

    def rec(gate, case, expected, actual, detail):
        ok = (expected == actual)
        rows.append(dict(gate=gate, case=case, expected=expected, actual=actual, ok=ok, detail=detail))
        print(f"[{gate}/{case}] expected={expected} actual={actual} -> {'OK' if ok else 'NG'}  {detail}", flush=True)

    # ---- G-99-0 ----
    g = gate_g990(e42)
    rec("G-99-0", "PASS: E_ seed 42 そのまま", "PASS", g["verdict"], f"rates={g['rates']} flag={g['flag']}")
    d = set_broken(e42, {"L2": 71})
    g = gate_g990(d)
    rec("G-99-0", "FAIL: L2 の broken を 71/128=55.5% にする", "FAIL", g["verdict"], f"rates={ {a: round(v, 4) for a, v in g['rates'].items()} }")
    d = set_broken(e42, {"L1": 32, "L2": 13, "L3": 13, "L4": 13, "U": 6})
    g = gate_g990(d)
    rec("G-99-0", "FLAG: L1 の broken を 32/128=25%、他は 13/128≈10%（U 6/64）", "FLAG", g["verdict"], f"rates={ {a: round(v, 4) for a, v in g['rates'].items()} } spread_L={g['spread_L']:.4f}")
    g990_fail_data, g990_flag_data = set_broken(e42, {"L2": 71}), set_broken(e42, {"L1": 32, "L2": 13, "L3": 13, "L4": 13, "U": 6})

    # ---- A_hit ----
    a = gate_ahit(e42, t, "PASS")
    ok_nums = (abs(a["L3"]["diff"] - 0.180) < 5e-4 and abs(a["L3"]["lo"] - 0.082) < 5e-4 and abs(a["L3"]["hi"] - 0.261) < 5e-4
               and abs(a["L4"]["diff"] - 0.164) < 5e-4 and abs(a["L4"]["lo"] - 0.086) < 5e-4 and abs(a["L4"]["hi"] - 0.238) < 5e-4)
    rec("A_hit", "PASS: E_ seed 42（審査者の値 L3 +0.180 [0.082, 0.261]、L4 +0.164 [0.086, 0.238] と一致）", "PASS", a["verdict"] if ok_nums else "数値不一致",
        f"L3 {a['L3']['diff']:.4f} [{a['L3']['lo']:.4f}, {a['L3']['hi']:.4f}] ({a['L3']['x']}/{a['L3']['n']} vs {a['L3']['xu']}/{a['L3']['nu']}); L4 {a['L4']['diff']:.4f} [{a['L4']['lo']:.4f}, {a['L4']['hi']:.4f}] ({a['L4']['x']}/{a['L4']['n']} vs {a['L4']['xu']}/{a['L4']['nu']})")
    d = synth_hits(e42, t, 0, 0, 10, 10)
    a = gate_ahit(d, t, "PASS")
    rec("A_hit", "FAIL: L3・L4 の hit を 0 件、U を 10/64（t3 で 10・t4 で 10）にする", "FAIL", a["verdict"],
        f"L3 {a['L3']['diff']:.4f} [{a['L3']['lo']:.4f}, {a['L3']['hi']:.4f}]; L4 {a['L4']['diff']:.4f} [{a['L4']['lo']:.4f}, {a['L4']['hi']:.4f}]")
    d = synth_hits(e42, t, int(e42.loc[(e42['arm'] == 'L3') & (abs(e42['gamma_post'] - t[3]) <= HIT_A)].shape[0]), 6, 0, 0)
    # L3 は E_ の実際の hit 数（27/128）に合わせ、L4 を 6/128、U を 0/64 にする
    a = gate_ahit(d, t, "PASS")
    ok_nums = abs(a["L4"]["diff"] - 0.047) < 5e-4 and abs(a["L4"]["lo"] + 0.015) < 5e-4 and abs(a["L4"]["hi"] - 0.098) < 5e-4
    rec("A_hit", "FLAG: L4 を 6/128、U を 0/64 にする（審査者の値 +0.047 [−0.015, 0.098]）", "FLAG", a["verdict"] if ok_nums else "数値不一致",
        f"L3 {a['L3']['diff']:.4f} [{a['L3']['lo']:.4f}, {a['L3']['hi']:.4f}] ({a['L3']['x']}/{a['L3']['n']}); L4 {a['L4']['diff']:.4f} [{a['L4']['lo']:.4f}, {a['L4']['hi']:.4f}] ({a['L4']['x']}/{a['L4']['n']} vs {a['L4']['xu']}/{a['L4']['nu']})")
    # 合成規則
    a = gate_ahit(g990_fail_data, t, "FAIL")
    rec("合成規則", "G-99-0 FAIL の seed は A_hit を判定不能にする", "判定不能", a["verdict"], a["note"])
    a = gate_ahit(g990_flag_data, t, "FLAG")
    rec("合成規則", "G-99-0 FLAG の seed は A_hit の PASS を FLAG に頭打ちにする（raw が PASS のデータ）", "FLAG", a["verdict"], f"raw={a['raw']} {a['note']}")
    rec("合成規則", "（上の頭打ちの前提: raw が PASS）", "PASS", a["raw"], "G-99-0 FLAG 合成データの A_hit raw")

    # ---- A_T（子プロセスで e4_judge.py judge を走らせる。判定の正本は e4_lib.decide）----
    def judge_case(name, df):
        d = outdir / "judge" / name
        d.mkdir(parents=True, exist_ok=True)
        df.to_csv(d / "eval_samples.csv", index=False)
        env = dict(os.environ, V3R_EVAL_ROOT=run)
        cmd = [sys.executable, str(Path(run) / "scripts" / "e4_judge.py"), "judge", "--results-dir", str(d), "--ev-root", rs(NFS_E), "--cal", str(Path(run) / "results" / "calibration.json")]
        (d / "cmd.txt").write_text(" ".join(cmd) + "\n")
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        (d / "stdout.txt").write_text(p.stdout)
        (d / "stderr.txt").write_text(p.stderr)
        if p.returncode != 0 or not (d / "judge.json").exists():
            raise SystemExit(f"FATAL: e4_judge judge が失敗 rc={p.returncode} ({name}): {p.stderr[-500:]}")
        return json.loads((d / "judge.json").read_text()), e4j.read_eval(str(d / "eval_samples.csv"))

    ej = json.loads(Path(rs(SEED42_JUDGE)).read_text())
    r = gate_at(ej, gate_g990(e42))
    rec("A_T", "PASS: E_ seed 42（緩和後。正本 G_72_2=PASS）をそのまま", "PASS", r["verdict"], f"T={r['T']:.4f} nq={r['nq']:.4f} T_34={r['T_34']:.4f} nq_34={r['nq_34']:.4f}")
    j, dfr = judge_case("pass_pre_as_post", post_from_pre(e42))
    r = gate_at(j, gate_g990(dfr))
    same = abs(r["T"] - ej["G_72_1"]["T"]) < 1e-12 and abs(r["nq"] - ej["G_72_1"]["nq"]) < 1e-12
    rec("A_T", "PASS: E_ seed 42 の緩和前（γ_post:=γ_pre、broken_post:=broken_pre。設計図99 §9-1 の字義どおり）", "PASS", r["verdict"] if same else "E_ G_72_1 と不一致",
        f"T={r['T']:.4f} nq={r['nq']:.4f}（E_ の G_72_1: T={ej['G_72_1']['T']:.4f} nq={ej['G_72_1']['nq']:.4f}）")
    fail_seed = None
    for seed in range(0, 6):
        dfp = permute_pairs(e42, seed)
        j, dfr = judge_case(f"fail_perm_seed{seed}", dfp)
        r = gate_at(j, gate_g990(dfr))
        print(f"   (k ラベル置換 seed={seed}: verdict={r['verdict']} T={r['T']:.4f} nq={r['nq']:.4f} T_best={r['T_best']:.4f})", flush=True)
        if r["verdict"] == "FAIL":
            fail_seed = seed
            break
    rec("A_T", f"FAIL: k ラベルを対の中で置換（permutation seed={fail_seed}。seed 0 から順に最初に T<nq となったもの）", "FAIL", r["verdict"], f"T={r['T']:.4f} nq={r['nq']:.4f} T_best={r['T_best']:.4f} thr_in={THR_IN}")
    dfs = swap_l3_l4(e42)
    j, dfr = judge_case("flag_swap34", dfs)
    r = gate_at(j, gate_g990(dfr))
    has34 = any(x == "片側(T_34)" for x in r["reasons"])
    rec("A_T", "FLAG: E_ の L3 と L4 の γ を対の中で入れ替える（片側 T_34 < nq_34）", "FLAG", r["verdict"] if has34 else f"FLAG だが理由に 片側(T_34) なし: {r['reasons']}" if r["verdict"] == "FLAG" else r["verdict"],
        f"T={r['T']:.4f} nq={r['nq']:.4f} T_34={r['T_34']:.4f} nq_34={r['nq_34']:.4f} reasons={r['reasons']}")
    j2, dfr2 = judge_case("g990_fail_l2_broken55", g990_fail_data)
    r2 = gate_at(j2, gate_g990(dfr2))
    rec("合成規則", "G-99-0 FAIL の seed（L2 の broken 55%）は A_T を判定不能にする（final。正本の verdict は別に記録）", "判定不能", r2["final"], f"正本 verdict={r2['verdict']} reasons={r2['reasons']} {r2.get('note', '')}")
    j3, dfr3 = judge_case("g990_flag_l1_broken25", g990_flag_data)
    r3 = gate_at(j3, gate_g990(dfr3))
    rec("合成規則", "G-99-0 FLAG の seed（L1 の broken 25%）は A_T を正本 decide が『健全性』で FLAG にする", "FLAG", r3["verdict"] if "健全性" in r3["reasons"] else f"{r3['verdict']}（理由に健全性なし: {r3['reasons']}）",
        f"T={r3['T']:.4f} nq={r3['nq']:.4f} T_worst={r3['T_worst']:.4f} reasons={r3['reasons']}")

    # ---- D1・D2 ----
    base = make_dft_table(e42)
    n_sel = len(base)
    rec("D1/D2 入力", "選定は 4 腕×10 + U 10 = 50 件（§3-D 1.）", "50", str(n_sel), f"arm 別: {base['arm'].value_counts().to_dict()}")
    gm = base["gamma_mace_post"].to_numpy(float)
    z = np.random.default_rng(0).normal(0.0, 1.0, size=n_sel)
    d1 = gate_d1(_fill(base, gm + 0.01 * z))
    rec("D1", "PASS: γ_DFT := γ_MACE + N(0, 0.01)、seed 0", "PASS", d1["verdict"], f"ρ={d1['rho']:.4f} [{d1['L95']:.4f}, {d1['U95']:.4f}] n_valid={d1['n_valid']}")
    d1f = gate_d1(_fill(base, -gm))
    rec("D1", "FAIL: γ_DFT := −γ_MACE（ρ=−1）", "FAIL", d1f["verdict"], f"ρ={d1f['rho']:.4f} [{d1f['L95']:.4f}, {d1f['U95']:.4f}]")
    grid = []
    for s100 in range(1, 121):
        sg = s100 / 200.0
        dd = gate_d1(_fill(base, gm + sg * z))
        grid.append((sg, dd["rho"], dd["L95"], dd["U95"], dd["verdict"]))
    cand = [x for x in grid if 0.30 <= x[2] <= 0.60]
    if not cand:
        raise SystemExit("FATAL: D1 FLAG witness: σ の走査範囲に L95 が 0.30〜0.60 に入るものが無い（d1_flag_sigma_scan.txt を確認）")
    pick = min(cand, key=lambda x: abs(x[2] - 0.45))
    (outdir / "d1_flag_sigma_scan.txt").write_text("sigma rho L95 U95 verdict  (seed 0, N(0,sigma))\n" + "\n".join(f"{a:.3f} {b:.4f} {c:.4f} {d_:.4f} {e}" for a, b, c, d_, e in grid) + "\n")
    d1l = gate_d1(_fill(base, gm + pick[0] * z))
    rec("D1", f"FLAG: γ_DFT := γ_MACE + N(0, σ={pick[0]:.3f})、seed 0。L95 が 0.30〜0.60（σ 走査は d1_flag_sigma_scan.txt）", "FLAG", d1l["verdict"],
        f"σ={pick[0]:.3f} ρ={d1l['rho']:.4f} [{d1l['L95']:.4f}, {d1l['U95']:.4f}] n_valid={d1l['n_valid']}")
    # n_valid < 30 → PASS にしない（FLAG）
    small = _fill(base, gm + 0.01 * z)
    small.loc[small.index[:25], "converged"] = False      # 50 件中 25 件を未収束にして有効 25 件
    d1s = gate_d1(small)
    rec("D1", "FLAG: n_valid=25 < 30（データ自体は PASS 相当）", "FLAG", d1s["verdict"], f"ρ={d1s['rho']:.4f} [{d1s['L95']:.4f}, {d1s['U95']:.4f}] n_valid={d1s['n_valid']} {d1s.get('reason', '')}")
    rec("D1", "（上の前提: n≥30 で同じデータは PASS）", "PASS", d1["verdict"], "")
    Lm = base["arm"].isin(ARMS_L).to_numpy()
    kk = base["k"].to_numpy()
    order = np.argsort(kk[Lm], kind="stable")
    gl = np.sort(gm[Lm])
    asc = np.full(n_sel, np.nan)
    asc_L = np.empty(Lm.sum())
    asc_L[order] = gl                       # k 昇順の並びに γ を昇順で割り当てる
    asc[Lm] = asc_L
    asc[~Lm] = gm[~Lm]
    desc_ = np.full(n_sel, np.nan)
    desc_L = np.empty(Lm.sum())
    desc_L[order] = gl[::-1]
    desc_[Lm] = desc_L
    desc_[~Lm] = gm[~Lm]
    r = gate_d2(_fill(base, asc), None)
    rec("D2", "PASS: γ を k の昇順に並べたもの", "PASS", r["verdict"], f"ρ={r['rho']:.4f} [{r['L95']:.4f}, {r['U95']:.4f}] n={r['n_valid']}")
    r = gate_d2(_fill(base, desc_), None)
    rec("D2", "FAIL: γ を k の降順に並べたもの", "FAIL", r["verdict"], f"ρ={r['rho']:.4f} [{r['L95']:.4f}, {r['U95']:.4f}] n={r['n_valid']}")
    pick2 = None
    scan2 = []
    for s in range(0, 200):
        perm = np.random.default_rng(s).permutation(Lm.sum())
        pl = np.empty(Lm.sum())
        pl[:] = gl[perm]
        g_ = np.array(gm)
        g_[Lm] = pl
        rr = gate_d2(_fill(base, g_), None)
        scan2.append((s, rr["rho"], rr["L95"], rr["U95"], rr["verdict"]))
        if pick2 is None and abs(rr["rho"]) < 0.3 and rr["verdict"] == "FLAG":
            pick2 = (s, g_, rr)
    (outdir / "d2_flag_seed_scan.txt").write_text("seed rho L95 U95 verdict  (default_rng(seed).permutation で L 腕の γ を並べ替え)\n" + "\n".join(f"{a} {b:.4f} {c:.4f} {d_:.4f} {e}" for a, b, c, d_, e in scan2) + "\n")
    if pick2 is None:
        raise SystemExit("FATAL: D2 FLAG witness: |ρ|<0.3 かつ FLAG になる seed が 0〜199 に無い")
    rec("D2", f"FLAG: γ を置換して |ρ|<0.3 になる seed={pick2[0]}（seed 0 から走査して最初の FLAG。d2_flag_seed_scan.txt）", "FLAG", pick2[2]["verdict"],
        f"seed={pick2[0]} ρ={pick2[2]['rho']:.4f} [{pick2[2]['L95']:.4f}, {pick2[2]['U95']:.4f}] n={pick2[2]['n_valid']}")
    r = gate_d2(_fill(base, desc_), d1f)
    rec("合成規則", "D1 が FAIL のとき D2 は判定しない", "判定せず", r["verdict"], r.get("reason", ""))

    # ---- E ----
    cnt = lambda a, b, c: {"-5.2": dict(target="111", match=a, requested=128), "-5.0": dict(target="100", match=b, requested=128), "-4.9": dict(target="110", match=c, requested=128)}
    e = gate_e(cnt(111, 121, 112))
    rec("E", "PASS: 元の R1（111・121・112 / 128）", "PASS", e["verdict"], ", ".join(f"{k}: {v['match']}/128 [{v['L95']:.3f}, {v['U95']:.3f}]" for k, v in e["per_target"].items()))
    e = gate_e(cnt(111, 121, 50))
    rec("E", "FAIL: 1 目標を 50/128 にする", "FAIL", e["verdict"], ", ".join(f"{k}: {v['match']}/128 [{v['L95']:.3f}, {v['U95']:.3f}]" for k, v in e["per_target"].items()))
    e = gate_e(cnt(111, 121, 96))
    rec("E", "FLAG: 1 目標を 96/128 にする", "FLAG", e["verdict"], ", ".join(f"{k}: {v['match']}/128 [{v['L95']:.3f}, {v['U95']:.3f}]" for k, v in e["per_target"].items()))
    try:
        gate_e({"-5.2": dict(target="111", match=111, requested=127), "-5.0": dict(target="100", match=121, requested=128), "-4.9": dict(target="110", match=112, requested=128)})
        rec("E", "分母が 128 でない入力は例外にする（C45）", "FATAL", "通ってしまった", "")
    except SystemExit as ex:
        rec("E", "分母が 128 でない入力は例外にする（C45）", "FATAL", "FATAL", str(ex))

    # ---- 未入力（FLAG にも PASS にも数えない）----
    emp = outdir / "empty_run"
    (emp / "results").mkdir(parents=True, exist_ok=True)
    for f in ("targets.json", "calibration.json"):
        if not (emp / "results" / f).exists():
            (emp / "results" / f).write_bytes((Path(run) / "results" / f).read_bytes())
    res = evaluate_with_empty(run, emp)
    unent = [k for k in ("D1", "D2") if res[k]["verdict"] == "未入力"] + [f"E.{k}" for k, v in res["E"].items() if v["verdict"] == "未入力"] + [k for k in ("s43", "s44", "m43", "m44") if res[k]["A_hit"]["verdict"] == "未入力"]
    rec("未入力", "入力が無いゲートは『未入力』と出し、PASS にも FLAG にも数えない", "D1,D2,E.rep1,E.rep2,s43,s44,m43,m44", ",".join(unent), f"reading(i)={res['reading']['i_generation_seed']['text']}")
    rec("未入力", "読み方 (i): 未入力 seed があれば結論を出さない", "True", str("未確定" in res["reading"]["i_generation_seed"]["text"]), "")

    allok = all(r_["ok"] for r_ in rows)
    (outdir / "witness_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    md = ["# g99_gate witness（設計図99 §9-1。AC-9）", f"- 実測: {time.strftime('%FT%T')}  run: {run}", "", "| ゲート | ケース | 期待 | 実測 | OK | 数値 |", "|---|---|---|---|---|---|"]
    md += [f"| {r_['gate']} | {r_['case']} | {r_['expected']} | {r_['actual']} | {'OK' if r_['ok'] else 'NG'} | {r_['detail']} |" for r_ in rows]
    md += ["", f"- FLAG witness の確定値: D1 σ={pick[0]:.3f}（seed 0）／D2 permutation seed={pick2[0]}／A_T の k ラベル置換 seed={fail_seed}"]
    (outdir / "witness_table.md").write_text("\n".join(md) + "\n")
    print(("G99_WITNESS_ALL_OK" if allok else "G99_WITNESS_HAS_NG"), f"n={len(rows)} ng={sum(1 for r_ in rows if not r_['ok'])}")
    return 0 if allok else 1


def evaluate_with_empty(run: str, empty_run: Path) -> dict:
    """入力が何も無い run root に対する evaluate（『未入力』の witness 用）。scripts は本物を使う（libs は run で初期化済み）。"""
    L = libs(run)
    ec = L["ec"]
    t = ec.load_targets()
    res = {"seed42": None}
    e42 = L["e4j"].read_eval(rs(SEED42_EVAL))
    g42 = gate_g990(e42)
    res["seed42"] = dict(G990=g42, A_hit=gate_ahit(e42, t, g42["verdict"]), A_T=gate_at(json.loads(Path(rs(SEED42_JUDGE)).read_text()), g42))
    for key, rel in (("s43", "gen_s43"), ("s44", "gen_s44"), ("m43", "gen_m43"), ("m44", "gen_m44")):
        res[key] = _seed_block(empty_run, rel, t)
    res["D1"] = dict(verdict="未入力")
    res["D2"] = dict(verdict="未入力")
    res["E"] = {"rep1": dict(verdict="未入力"), "rep2": dict(verdict="未入力")}
    res["reading"] = reading(res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run root（V3R_EVAL_ROOT に設定される。scripts/・results/ がある場所）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--out", default=None)
    g.add_argument("--md", default=None)
    w = sub.add_parser("witness")
    w.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    run = str(Path(a.run).resolve())
    libs(run)
    if a.cmd == "gate":
        res = evaluate(run)
        txt = render_text(res)
        print(txt)
        if a.out:
            if Path(a.out).exists():
                raise SystemExit(f"FATAL: {a.out} が既に存在（上書き禁止）")
            Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_json_default) + "\n")
        if a.md:
            if Path(a.md).exists():
                raise SystemExit(f"FATAL: {a.md} が既に存在（上書き禁止）")
            Path(a.md).write_text(txt)
        return 0
    od = Path(a.out_dir) if a.out_dir else Path(run) / "tmp" / "g99_witness"
    return run_witness(run, od)


if __name__ == "__main__":
    sys.exit(main())
