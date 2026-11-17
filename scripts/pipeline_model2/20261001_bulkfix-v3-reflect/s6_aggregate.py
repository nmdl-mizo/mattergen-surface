#!/usr/bin/env python
"""設計図71 §3-7 5.・6. 段S6（補助の腕 N52aux。判定なし）の集計: V3/results/aux_n52_summary.csv（1 行 1 構造・256 行）と aux_n52_summary.txt。

入力: V3/gen/aux_{t1,q01}/（gen_v3.py の出力: gen_<i>.cif・samples.csv・gen_check.csv）、V3/relax_gen/aux_{t1,q01}/shard_*/summary.csv と緩和済み CIF、
      V3/results/constants.json（MU・A・E_ASYM_CLEAN・label_offset）、SRC/templates/N56.cif（行の空孔数の基準サイト）。
列: arm, idx, N, min_dist_pre, broken_pre（min_dist_pre < 2.0 Å）, converged, gamma_abs_post,
    row_vac_pre, row_vac_post, is_MR_pre, is_MR_post。
  gamma_abs_post = ((E - N*MU) - (E_clean - 56*MU)) / A * 16.02176634 + label_offset（r3: gamma_top_asym。E は緩和済み構造のエネルギー。収束したものだけ。E_clean = -319.66805）。
  行の空孔数 = SRC/scripts/rowvac.py の定義（D65 §3-0: 清浄スラブ N56.cif の最表層の理想 8 サイトのうち、3D 最小映像距離 0.6 Å 以内に原子が無いものを空とし、
  行ごとに数える）。is_MR = どれかの行の空孔数が 4。
aux_n52_summary.txt: 腕×N の件数、近接件数、is_MR の件数（前・後）、N=52 の gamma_abs_post の分布、N=52 で MR になった構造の gamma_abs_post、収束件数。判定はしない。
使い方（mace-mh の python・CPU）: python s6_aggregate.py --run <V3> --src <SRC> [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
csv.field_size_limit(sys.maxsize)
import numpy as np  # noqa: E402

ARMS = ("aux_t1", "aux_q01")
EXPECT_PER_ARM = 128
MIN_DIST_A = 2.0


def read_rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def min_dist_mic(atoms):
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def key_of(path: str) -> str:
    p = Path(path)
    return f"{p.parent.name}/{p.name}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run, src = Path(args.run), Path(args.src)
    out_csv, out_txt = run / "results" / "aux_n52_summary.csv", run / "results" / "aux_n52_summary.txt"
    print(f"run={run} arms={ARMS} out={out_csv},{out_txt}")
    for a in ARMS:
        print(f"  {a}: gen exists={(run / 'gen' / a).exists()} relax_gen exists={(run / 'relax_gen' / a).exists()}")
    print(f"  constants={run / 'results' / 'constants.json'} clean_template={src / 'templates' / 'N56.cif'}")
    if args.dry_run:
        print("S6_AGGREGATE_DRYRUN_OK")
        return 0
    for p in (out_csv, out_txt):
        if p.exists():
            print(f"FATAL: {p} が既に存在（上書き禁止）", file=sys.stderr)
            return 2
    sys.path.insert(0, str(src / "scripts"))
    import p2_common as pc  # noqa: E402
    import rowvac as rv  # noqa: E402
    from ase.io import read  # noqa: E402

    consts = json.loads((run / "results" / "constants.json").read_text())
    MU, A, K, E_clean = (float(consts[k]) for k in ("MU", "A", "K_EV2J", "E_ASYM_CLEAN"))
    if consts["label_offset_key"] != "gamma_top_asym":  # r3（キーが無ければ KeyError。C1）
        raise SystemExit(f"FATAL: label_offset_key={consts['label_offset_key']!r}")
    gcs = float(consts["label_offset"])  # gamma_abs_post の定数（r3: gamma_top_asym）
    clean = read(src / "templates" / "N56.cif")
    sites, rid = rv.top_layer_sites(clean, pc.NX, pc.NY)

    recs = []
    for arm in ARMS:
        samples = read_rows(run / "gen" / arm / "samples.csv")
        relax = {}
        for r in pc.read_all_summary_rows(str(run / "relax_gen" / arm)):
            if r.get("src"):
                k = key_of(r["src"])
                if k in relax:
                    print(f"FATAL: 緩和の summary に同じ src が複数: {k}", file=sys.stderr)
                    return 2
                relax[k] = r
        for s in samples:
            i, N = int(s["idx"]), int(s["N"])
            gen = run / "gen" / arm / f"gen_{i}.cif"
            a0 = read(gen)
            md = min_dist_mic(a0)
            rv_pre = rv.row_vac_counts(a0, sites, rid)
            rr = relax.get(f"{arm}/gen_{i}.cif")
            conv = rr.get("converged", "") if rr else "no_summary_row"
            g_post, rv_post = float("nan"), None
            if rr and conv == "True":
                a1 = read(pc.resolve(rr["relaxed_cif"]))
                E = float(rr["energy_eV"])
                g_post = ((E - len(a1) * MU) - (E_clean - 56 * MU)) / A * K + gcs
                rv_post = rv.row_vac_counts(a1, sites, rid)
            recs.append(dict(
                arm=arm, idx=i, N=N, min_dist_pre=md, broken_pre=bool(md < MIN_DIST_A), converged=conv, gamma_abs_post=g_post,
                row_vac_pre=",".join(map(str, rv_pre)), row_vac_post=(",".join(map(str, rv_post)) if rv_post is not None else ""),
                is_MR_pre=bool(max(rv_pre) == 4), is_MR_post=(bool(max(rv_post) == 4) if rv_post is not None else ""),
            ))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(recs[0]))
        wr.writeheader()
        wr.writerows(recs)

    lines = []

    def w(s=""):
        print(s)
        lines.append(s)

    w(f"aux_n52_summary.csv {len(recs)} 行（期待 {EXPECT_PER_ARM * len(ARMS)}）")
    w("\n== 腕×N の件数・近接・収束・is_MR（前・後）==")
    for arm in ARMS:
        sel_a = [r for r in recs if r["arm"] == arm]
        w(f"{arm}: n={len(sel_a)} N=52 の件数={sum(r['N'] == 52 for r in sel_a)} 収束={sum(r['converged'] == 'True' for r in sel_a)}")
        for N in sorted({r["N"] for r in sel_a}):
            sel = [r for r in sel_a if r["N"] == N]
            post = [r for r in sel if r["is_MR_post"] != ""]
            w(f"   N={N}: n={len(sel)} 近接(<2.0 Å)={sum(r['broken_pre'] for r in sel)} 収束={sum(r['converged'] == 'True' for r in sel)} "
              f"is_MR_pre={sum(r['is_MR_pre'] for r in sel)} is_MR_post={sum(bool(r['is_MR_post']) for r in post)}（緩和済み {len(post)} 件中）")
    w("\n== N=52 の gamma_abs_post の分布（収束したものだけ）==")
    for arm in ARMS:
        g = np.array([r["gamma_abs_post"] for r in recs if r["arm"] == arm and r["N"] == 52 and np.isfinite(r["gamma_abs_post"])])
        if len(g):
            q = np.quantile(g, [0, 0.25, 0.5, 0.75, 1])
            w(f"{arm}: n={len(g)} min={q[0]:.4f} q25={q[1]:.4f} median={q[2]:.4f} q75={q[3]:.4f} max={q[4]:.4f}")
        else:
            w(f"{arm}: N=52 で緩和済みの構造なし")
    w("\n== N=52 で MR になった構造の gamma_abs_post ==")
    for arm in ARMS:
        mr = [r for r in recs if r["arm"] == arm and r["N"] == 52 and (r["is_MR_pre"] or r["is_MR_post"] is True)]
        w(f"{arm}: 件数={len(mr)}")
        for r in mr:
            w(f"   idx={r['idx']} is_MR_pre={r['is_MR_pre']} is_MR_post={r['is_MR_post']} row_vac_pre={r['row_vac_pre']} "
              f"row_vac_post={r['row_vac_post']} gamma_abs_post={r['gamma_abs_post']!r} converged={r['converged']}")
    w("\n（判定はしない。記述のみ。MR の出現は学習外の N への外挿であり、主張の範囲外。）")
    out_txt.write_text("\n".join(lines) + "\n")
    w(f"S6_AGGREGATE_DONE rows={len(recs)} -> {out_csv}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(2)
