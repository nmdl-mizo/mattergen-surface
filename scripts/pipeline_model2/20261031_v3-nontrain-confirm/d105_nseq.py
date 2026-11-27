#!/usr/bin/env python
"""d105_nseq.py - make n_seq.csv for the generation seeds 45-54 (CPU, numpy only; mattergen is not imported).

a_nseq.sbatch (gen_v3.py --dry-run --n-seq-out) imports mattergen and so needs a GPU node (gpuix). The draw of N itself is
gen_v3.py:draw_num_atoms = `np.random.seed(seed)` -> NumAtomsCrystalDataset.from_num_atoms_distribution
(mattergen/common/data/dataset.py:370-373: p = normalize([v["p"]]); np.random.choice(range(len(dist)), size=n, p=p) -> dist[i]["n"]) and
can be reproduced with numpy alone. So the draw is reimplemented with the same formula, and **first it is checked (witness) that it matches the existing n_seq.csv of seeds 42, 43 and 44 byte for byte**, and only then 45-54 are written.
If even one witness does not match, nothing is written and rc=7. The format is the same as gen_v3.py:176-185 (csv.writer default; header idx,N). Existing files are not overwritten.
Usage (mace-mh env, CPU): python d105_nseq.py --root <R105> --seeds 45-54
"""
import argparse, ast, csv, hashlib, io, sys
from pathlib import Path
import numpy as np

KEY = "SURF_PT110_CELL24_V3"
DIST_PY = "mattergen/common/data/num_atoms_distribution.py"
WT = "${MATTERGEN_MODEL2}"
WIT = {  # seed -> existing n_seq.csv (128 rows)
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
    raise SystemExit(f"FATAL: {KEY} is not found in {DIST_PY} (missing key)")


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
    print(f"dist {KEY}: {len(dist)} entries  file_sha256={sha}")
    ok = True
    for s, p in WIT.items():
        want = Path(p).read_bytes()
        got = render(draw(dist, 128, s)).encode()
        m = want == got
        print(f"witness seed {s}: existing {p} byte-identical = {m}  (existing {len(want)} B / reproduced {len(got)} B)")
        ok &= m
    if not ok:
        print("FATAL: witness mismatch. Not writing n_seq", file=sys.stderr); return 7
    seen = {}
    for s in range(lo, hi + 1):
        d = Path(a.root) / f"gen_s{s}"
        out = d / "n_seq.csv"
        if out.exists():
            print(f"FATAL: {out} already exists (overwriting is forbidden)", file=sys.stderr); return 2
        txt = render(draw(dist, 128, s))
        d.mkdir(parents=True, exist_ok=True)
        out.write_bytes(txt.encode())
        h = hashlib.sha256(txt.encode()).hexdigest()
        if h in seen:
            print(f"FATAL: seed {s} has the same N column as seed {seen[h]} (identical)", file=sys.stderr); return 3
        seen[h] = s
        rows = len(txt.splitlines()) - 1
        print(f"seed {s}: {out} rows={rows} sha256={h[:16]} N first 10={[int(x.split(',')[1]) for x in txt.splitlines()[1:11]]}")
    print("D105_NSEQ_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
