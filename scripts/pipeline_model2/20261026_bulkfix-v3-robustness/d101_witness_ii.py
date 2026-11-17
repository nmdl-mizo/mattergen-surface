#!/usr/bin/env python
"""d101_witness_ii.py — 設計図101 AC-5: (ii') 学習 seed に対する頑健性の witness（6 行＋n_rows 検査）。

合成入力（--out-dir 配下）で g99_gate.evaluate(run, m44_root=…) を走らせ、各ケースで (ii') の文言が設計図101 §9 のとおりに出ることを機械照合する。
期待文言は §9 から**引き写した固定文字列**（g99_gate.py のテンプレートからは取らない）。判定側の文言を変えたら落ちる（C12）。
  1. PASS                 : E_ seed 42 の eval をそのまま m44 とする（A_hit raw PASS・G-99-0 PASS）
  2. FLAG（raw FLAG）     : L3 を E_ の実 hit 数、L4 を 6/128、U を 0/64 にする（raw FLAG・G-99-0 PASS）
  3. FLAG（頭打ち）       : 腕ごとに broken を入れて G-99-0 を FLAG にしたデータ（raw は PASS のもの）。note に理由が出る
  4. FAIL                 : L3・L4 の hit を 0 件、U を 10/64 にする（raw FAIL・G-99-0 PASS）
  5. 判定不能             : L2 の broken を 71/128 にして G-99-0 を FAIL にする
  6. 未入力               : gen_m44/results/eval_samples.csv が無い
  7. （C12・落ちる側）    : eval_samples.csv の行数が 576 でない（575 行）→ FATAL で止まる
使い方（mace-mh env。統括機では実行しない）: python d101_witness_ii.py --run <run root> --out-dir <R99/tmp/d101_witness>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

COMMON = "m44 は、m43 が FLAG だったために足した（逐次追加）"     # §9: どの分岐でも文中の同じ位置に書く
EXPECT = {
    "PASS": ["学習 seed 42（発見標本）で見た L3・L4 の取り出しは、独立な学習 seed 2 本のうち 1 本（44）で再現した。"
             "もう 1 本（43）では、L4 の差 +0.142 [0.066, 0.213] は正で、L3 の差 +0.047 [−0.070, 0.143] は信頼区間が 0 をまたぐ"],
    "FLAG": ["独立な学習 seed 2 本（43・44）のどちらでも、L3・L4 の両方で差は確定しない", "主張は学習 seed 42 のモデルに限る"],
    "FLAG_CAP": ["独立な学習 seed 2 本（43・44）のどちらでも、L3・L4 の両方で差は確定しない", "主張は学習 seed 42 のモデルに限る",
                 "頭打ち", "G-99-0 の理由", "broken 率"],
    "FAIL": ["m44 では、L3 か L4 で条件付きが無条件を下回る（U95 < 0）。L3・L4 の取り出しは学習 seed に依存する"],
    "UNJUDGEABLE": ["学習 seed の頑健性は未確定（m44 は有効性検査で不成立。broken 率が 0.50 を超えた腕: L2=0.555）"],
    "MISSING": ["学習 seed 42 以外の 1 本（43）では確定しない", "m44 は学習（投入 ID）中で未完"],
}
# 他の分岐の主文言は出てはいけない（取り違えの検出）
PRIMARY = {"PASS": "再現した。もう 1 本（43）", "FLAG": "どちらでも、L3・L4 の両方で差は確定しない", "FAIL": "条件付きが無条件を下回る（U95 < 0）",
           "UNJUDGEABLE": "有効性検査で不成立", "MISSING": "m44 は学習（投入 ID）中で未完"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    run = str(Path(a.run).resolve())
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(run) / "scripts"))
    import g99_gate as G

    G.libs(run)
    L = G._L
    ec, e4j = L["ec"], L["e4j"]
    t = ec.load_targets()
    e42 = e4j.read_eval(G.rs(G.SEED42_EVAL))
    n_l3_hit = int(e42.loc[(e42["arm"] == "L3") & ((e42["gamma_post"] - t[3]).abs() <= G.HIT_A)].shape[0])
    cases = [
        ("PASS", "PASS", e42, dict(verdict="PASS", raw="PASS", g990="PASS")),
        ("FLAG", "FLAG（raw FLAG）", G.synth_hits(e42, t, n_l3_hit, 6, 0, 0), dict(verdict="FLAG", raw="FLAG", g990="PASS")),
        ("FLAG_CAP", "FLAG（G-99-0 FLAG による頭打ち）", G.set_broken(e42, {"L1": 32, "L2": 13, "L3": 13, "L4": 13, "U": 6}), dict(verdict="FLAG", raw="PASS", g990="FLAG")),
        ("FAIL", "FAIL", G.synth_hits(e42, t, 0, 0, 10, 10), dict(verdict="FAIL", raw="FAIL", g990="PASS")),
        ("UNJUDGEABLE", "判定不能（G-99-0 FAIL）", G.set_broken(e42, {"L2": 71}), dict(verdict="判定不能", raw=None, g990="FAIL")),
        ("MISSING", "未入力（eval_samples.csv 無し）", None, dict(verdict="未入力", raw=None, g990="未入力")),
    ]
    rows = []

    def rec(gate, case, expected, actual, detail=""):
        ok = expected == actual
        rows.append(dict(gate=gate, case=case, expected=expected, actual=actual, ok=ok, detail=detail))
        print(f"[{gate}/{case}] expected={expected} actual={actual} -> {'OK' if ok else 'NG'}  {detail}", flush=True)

    note_pos = {}
    for key, label, df, exp in cases:
        d = out / key
        (d / "gen_m44" / "results").mkdir(parents=True, exist_ok=True)
        ev = d / "gen_m44" / "results" / "eval_samples.csv"
        if df is not None:
            df.to_csv(ev, index=False)
            n_rows = len(df)
            assert ev.exists()
        else:
            assert not ev.exists(), f"未入力のケースなのに {ev} がある"
            n_rows = 0
        res = G.evaluate(run, m44_root=str(d))
        a_hit, g990 = res["m44"]["A_hit"], res["m44"]["G990"]
        ii = res["reading"]["ii_ckpt"]
        text = ii["text"]
        md = G.render_text(res)
        rec(f"(ii')/{key}", f"{label}: B_hit(m44) の verdict（合成規則適用後）", exp["verdict"], a_hit["verdict"], f"n_rows={n_rows} raw={a_hit.get('raw')} G-99-0={g990['verdict']} note={a_hit.get('note', '')}")
        rec(f"(ii')/{key}", f"{label}: G-99-0(m44)", exp["g990"], g990["verdict"], "")
        if exp["raw"] is not None:
            rec(f"(ii')/{key}", f"{label}: B_hit(m44) の raw（頭打ち前）", exp["raw"], a_hit.get("raw"), "")
        for ph in EXPECT[key]:
            rec(f"(ii')/{key}", f"{label}: §9 の文言を含む「{ph[:40]}…」", "True", str(ph in text), f"text={text}")
        for other, ph in PRIMARY.items():
            if other == key or (key == "FLAG_CAP" and other == "FLAG"):
                continue
            rec(f"(ii')/{key}", f"{label}: 他分岐の主文言「{ph[:20]}…」を含まない", "False", str(ph in text), "")
        rec(f"(ii')/{key}", f"{label}: 逐次追加の開示が文頭にある", "0", str(text.find(COMMON)), "")
        note_pos[key] = text.find(COMMON)
        rec(f"(ii')/{key}", f"{label}: md に (ii') の行と 3 モデルの hit 率表がある", "True",
            str("(ii') 学習 seed" in md and "3 モデル × {L3, L4, U}" in md), "")
        if key == "MISSING":
            rec(f"(ii')/{key}", f"{label}: 記述の表の m44 行が『未入力』", "True", str("| m44（gpuix RTX6000PRO） | 未入力 | 未入力 | 未入力 | 未入力 |" in md), "")
        else:
            rec(f"(ii')/{key}", f"{label}: 記述の表の m44 行に hit 率（Wilson）がある", "True", str(any(ln.startswith("| m44（gpuix RTX6000PRO） | ") and "未入力" not in ln and "[" in ln for ln in md.splitlines())), "")
        (d / "reading_ii.txt").write_text(text + "\n")
        (d / "render.md").write_text(md)
    rec("(ii')/位置", "逐次追加の開示の位置が 6 分岐で同じ", "1", str(len(set(note_pos.values()))), f"positions={note_pos}")

    # C12 の落ちる側: 行数が 576 でない eval_samples.csv は FATAL
    d = out / "ROWS575"
    (d / "gen_m44" / "results").mkdir(parents=True, exist_ok=True)
    e42.iloc[:-1].to_csv(d / "gen_m44" / "results" / "eval_samples.csv", index=False)
    try:
        G.evaluate(run, m44_root=str(d))
        rec("n_rows", "575 行の eval_samples.csv は FATAL（腕が欠けたまま判定しない）", "FATAL", "通ってしまった", "")
    except SystemExit as ex:
        rec("n_rows", "575 行の eval_samples.csv は FATAL（腕が欠けたまま判定しない）", "FATAL", "FATAL" if "n_rows=575" in str(ex) and "576" in str(ex) else f"別の理由で停止: {ex}", str(ex))
    # 通る側: 576 行ちょうど（PASS ケースの n_rows）は上の PASS ケースで通っている
    rec("n_rows", "576 行（PASS ケースの eval_samples.csv）は通る", "576", str(len(e42)), "")

    allok = all(r["ok"] for r in rows)
    (out / "witness_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    md = ["# d101 (ii') witness（設計図101 AC-5）", f"- 実測: {time.strftime('%FT%T')}  run: {run}", "", "| ゲート | ケース | 期待 | 実測 | OK |", "|---|---|---|---|---|"]
    md += [f"| {r['gate']} | {r['case']} | {r['expected']} | {r['actual']} | {'OK' if r['ok'] else 'NG'} |" for r in rows]
    (out / "witness_table.md").write_text("\n".join(md) + "\n")
    print(("D101_WITNESS_II_ALL_OK" if allok else "D101_WITNESS_II_HAS_NG"), f"n={len(rows)} ng={sum(1 for r in rows if not r['ok'])}")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
