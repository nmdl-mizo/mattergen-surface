#!/usr/bin/env python
"""d105_nseq.py — 設計図105 §3-2・AC-2: 生成 seed 45〜54 の n_seq.csv を作る（CPU・numpy だけ。mattergen を import しない）。

a_nseq.sbatch（gen_v3.py --dry-run --n-seq-out）は mattergen を import するため GPU ノード（gpuix）を要する。N の抽選そのものは
gen_v3.py:draw_num_atoms = `np.random.seed(seed)` → NumAtomsCrystalDataset.from_num_atoms_distribution
（mattergen/common/data/dataset.py:370-373: p = normalize([v["p"]]); np.random.choice(range(len(dist)), size=n, p=p) → dist[i]["n"]）で、
numpy だけで再現できる。そこで抽選を同じ式で再実装し、**先に seed 42・43・44 の既存 n_seq.csv とバイト単位で一致すること（witness）を確かめてから** 45〜54 を書く。
witness が 1 つでも不一致なら何も書かず rc=7。書式は gen_v3.py:176-185 と同じ（csv.writer 既定。ヘッダ idx,N）。既存ファイルは上書きしない。
使い方（mace-mh env・CPU）: python d105_nseq.py --root <R105> --seeds 45-54
"""
import argparse, ast, csv, hashlib, io, sys
from pathlib import Path
import numpy as np

KEY = "MIYAMOTO_SF_PT110_CELL24_V3"
DIST_PY = "mattergen/common/data/num_atoms_distribution.py"
WT = "${PROJECT_ROOT}/mattergen/.claude/worktrees/bulkfix-cell23"
WIT = {  # seed -> 既存の n_seq.csv（128 行）
    42: "${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results/n_seq.csv",
    43: "${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/gen_s43/n_seq.csv",
    44: "${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/gen_s44/n_seq.csv",
}


def load_dist():
    src = Path(f"{WT}/{DIST_PY}").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == KEY:
                    return ast.literal_eval(v), hashlib.sha256(src.encode()).hexdigest()
    raise SystemExit(f"FATAL: {KEY} が {DIST_PY} に無い")


def draw(dist, n, seed):
    np.random.seed(seed)
    p = np.array([v["p"] for v in dist]); p = p / np.sum(p)
    idx = np.random.choice(range(len(dist)), size=n, p=p)
    return [int(dist[i]["n"]) for i in idx]


def render(Ns):
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(["idx", "N"])
    w.writerows((i, n) for i, n in enumerate(Ns))
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seeds", default="45-54")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    dist, sha = load_dist()
    print(f"dist {KEY}: {len(dist)} 件  file_sha256={sha}")
    ok = True
    for s, p in WIT.items():
        want = Path(p).read_bytes()
        got = render(draw(dist, 128, s)).encode()
        m = want == got
        print(f"witness seed {s}: 既存 {p} とバイト一致 = {m}  (既存 {len(want)} B / 再現 {len(got)} B)")
        ok &= m
    if not ok:
        print("FATAL: witness 不一致。n_seq を書かない", file=sys.stderr); return 7
    seen = {}
    for s in range(lo, hi + 1):
        d = Path(a.root) / f"gen_s{s}"
        out = d / "n_seq.csv"
        if out.exists():
            print(f"FATAL: {out} が既に存在（上書き禁止）", file=sys.stderr); return 2
        txt = render(draw(dist, 128, s))
        d.mkdir(parents=True, exist_ok=True)
        out.write_bytes(txt.encode())
        h = hashlib.sha256(txt.encode()).hexdigest()
        if h in seen:
            print(f"FATAL: seed {s} の N 列が seed {seen[h]} と同一", file=sys.stderr); return 3
        seen[h] = s
        rows = len(txt.splitlines()) - 1
        print(f"seed {s}: {out} rows={rows} sha256={h[:16]} N 先頭 10={[int(x.split(',')[1]) for x in txt.splitlines()[1:11]]}")
    print("D105_NSEQ_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
