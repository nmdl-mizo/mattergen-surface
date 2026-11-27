#!/usr/bin/env python
"""d101_witness_ii.py - witness of robustness to the training seed (6 rows + n_rows check).

Run g99_gate.evaluate(run, m44_root=...) on synthetic input (under --out-dir) and mechanically check that the wording of the (ii') text comes out as in the preregistration.
The expected wording is a **fixed string copied from the preregistration** (not taken from the templates of g99_gate.py). It fails if the wording on the judging side is changed.
  1. PASS                 : use the eval of E_ seed 42 as m44 as it is (A_hit raw PASS, G-99-0 PASS)
  2. FLAG (raw FLAG)     : L3 gets the real hit count of E_, L4 6/128, U 0/64 (raw FLAG, G-99-0 PASS)
  3. FLAG (capped)       : data with broken per arm that makes G-99-0 FLAG (raw is PASS). The reason appears in note
  4. FAIL                 : 0 hits for L3 and L4, U 10/64 (raw FAIL, G-99-0 PASS)
  5. not judgeable        : set broken of L2 to 71/128 so that G-99-0 is FAIL
  6. no input             : gen_m44/results/eval_samples.csv is missing
  7. (failing side)       : eval_samples.csv whose row count is not 576 (575 rows) -> stops with FATAL
Usage (mace-mh env; not run on the login host): python d101_witness_ii.py --run <run root> --out-dir <R99/tmp/d101_witness>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

COMMON = "m44 was added because m43 was FLAG (sequential addition)"     # written at the same position in the sentence in every branch
EXPECT = {
    "PASS": ["The retrieval at L3 and L4 seen for training seed 42 (discovery sample) reproduced for one (44) of the two independent training seeds. "
             "For the other (43), the L4 difference +0.142 [0.066, 0.213] is positive, and the L3 difference +0.047 [−0.070, 0.143] is uncertain because the confidence interval spans 0"],
    "FLAG": ["Neither of the two independent training seeds (43, 44) settles the difference at both L3 and L4", "The claim is limited to the model of training seed 42"],
    "FLAG_CAP": ["Neither of the two independent training seeds (43, 44) settles the difference at both L3 and L4", "The claim is limited to the model of training seed 42",
                 "capped", "Reason for G-99-0", "broken rate"],
    "FAIL": ["In m44, the conditioned arm falls below the unconditioned arm (U95 < 0) at L3 or L4. The retrieval at L3 and L4 depends on the training seed"],
    "UNJUDGEABLE": ["Robustness to the training seed is not settled (m44 fails the validity check; arms with a broken rate above 0.50: L2=0.555)"],
    "MISSING": ["the one training seed other than 42 (43) does not settle it", "m44 is still training and incomplete"],
}
# the main wording of the other branches must not appear (detects mix-ups)
PRIMARY = {"PASS": "reproduced for one (44) of the two independent training seeds. For the other (43)", "FLAG": "settles the difference at both L3 and L4", "FAIL": "falls below the unconditioned arm (U95 < 0)",
           "UNJUDGEABLE": "fails the validity check", "MISSING": "m44 is still training and incomplete"}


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
        ("FLAG", "FLAG (raw FLAG)", G.synth_hits(e42, t, n_l3_hit, 6, 0, 0), dict(verdict="FLAG", raw="FLAG", g990="PASS")),
        ("FLAG_CAP", "FLAG (capped because G-99-0 is FLAG)", G.set_broken(e42, {"L1": 32, "L2": 13, "L3": 13, "L4": 13, "U": 6}), dict(verdict="FLAG", raw="PASS", g990="FLAG")),
        ("FAIL", "FAIL", G.synth_hits(e42, t, 0, 0, 10, 10), dict(verdict="FAIL", raw="FAIL", g990="PASS")),
        ("UNJUDGEABLE", "not judgeable (G-99-0 FAIL)", G.set_broken(e42, {"L2": 71}), dict(verdict="not judgeable", raw=None, g990="FAIL")),
        ("MISSING", "no input (no eval_samples.csv)", None, dict(verdict="no input", raw=None, g990="no input")),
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
            assert not ev.exists(), f"this is the no-input case but {ev} exists"
            n_rows = 0
        res = G.evaluate(run, m44_root=str(d))
        a_hit, g990 = res["m44"]["A_hit"], res["m44"]["G990"]
        ii = res["reading"]["ii_ckpt"]
        text = ii["text"]
        md = G.render_text(res)
        rec(f"(ii')/{key}", f"{label}: verdict of B_hit(m44) (after the composition rule)", exp["verdict"], a_hit["verdict"], f"n_rows={n_rows} raw={a_hit.get('raw')} G-99-0={g990['verdict']} note={a_hit.get('note', '')}")
        rec(f"(ii')/{key}", f"{label}: G-99-0(m44)", exp["g990"], g990["verdict"], "")
        if exp["raw"] is not None:
            rec(f"(ii')/{key}", f"{label}: raw of B_hit(m44) (before the cap)", exp["raw"], a_hit.get("raw"), "")
        for ph in EXPECT[key]:
            rec(f"(ii')/{key}", f"{label}: contains the preregistered wording '{ph[:40]}…'", "True", str(ph in text), f"text={text}")
        for other, ph in PRIMARY.items():
            if other == key or (key == "FLAG_CAP" and other == "FLAG"):
                continue
            rec(f"(ii')/{key}", f"{label}: does not contain the main wording of another branch '{ph[:20]}…'", "False", str(ph in text), "")
        rec(f"(ii')/{key}", f"{label}: the disclosure of the sequential addition is at the start of the text", "0", str(text.find(COMMON)), "")
        note_pos[key] = text.find(COMMON)
        rec(f"(ii')/{key}", f"{label}: md has the (ii') line and the hit-rate table of the 3 models", "True",
            str("(ii') Training seeds" in md and "3 models × {L3, L4, U}" in md), "")
        if key == "MISSING":
            rec(f"(ii')/{key}", f"{label}: the m44 row of the descriptive table is 'no input'", "True", str("| m44 | no input | no input | no input | no input |" in md), "")
        else:
            rec(f"(ii')/{key}", f"{label}: the m44 row of the descriptive table has hit rates (Wilson)", "True", str(any(ln.startswith("| m44 | ") and "no input" not in ln and "[" in ln for ln in md.splitlines())), "")
        (d / "reading_ii.txt").write_text(text + "\n")
        (d / "render.md").write_text(md)
    rec("(ii')/position", "the disclosure of the sequential addition is at the same position in the 6 branches", "1", str(len(set(note_pos.values()))), f"positions={note_pos}")

    # failing side: eval_samples.csv whose row count is not 576 is FATAL
    d = out / "ROWS575"
    (d / "gen_m44" / "results").mkdir(parents=True, exist_ok=True)
    e42.iloc[:-1].to_csv(d / "gen_m44" / "results" / "eval_samples.csv", index=False)
    try:
        G.evaluate(run, m44_root=str(d))
        rec("n_rows", "eval_samples.csv with 575 rows is FATAL (no judgement with a missing arm)", "FATAL", "passed through", "")
    except SystemExit as ex:
        rec("n_rows", "eval_samples.csv with 575 rows is FATAL (no judgement with a missing arm)", "FATAL", "FATAL" if "n_rows=575" in str(ex) and "576" in str(ex) else f"stopped for another reason: {ex}", str(ex))
    # passing side: exactly 576 rows (n_rows of the PASS case) already passes in the PASS case above
    rec("n_rows", "576 rows (eval_samples.csv of the PASS case) passes", "576", str(len(e42)), "")

    allok = all(r["ok"] for r in rows)
    (out / "witness_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    md = ["# d101 (ii') witness", f"- Measured: {time.strftime('%FT%T')}  run: {run}", "", "| gate | case | expected | measured | OK |", "|---|---|---|---|---|"]
    md += [f"| {r['gate']} | {r['case']} | {r['expected']} | {r['actual']} | {'OK' if r['ok'] else 'NG'} |" for r in rows]
    (out / "witness_table.md").write_text("\n".join(md) + "\n")
    print(("D101_WITNESS_II_ALL_OK" if allok else "D101_WITNESS_II_HAS_NG"), f"n={len(rows)} ng={sum(1 for r in rows if not r['ok'])}")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
