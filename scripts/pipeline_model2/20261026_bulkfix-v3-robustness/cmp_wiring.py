"""AC-E2 後段の補足: wiring-test の CIF 同士の MASTER 座標の最大差（Å）。plain1/plain2/sha1/sha2 の全対。実装者の追加の確認で、成果物ではない。"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import itertools
import numpy as np
from ase.io import read
import e_common as ec
base = Path(ec.EV) / "tmp" / "wiring_test"
labs = ["plain1", "sha1", "plain2", "sha2"]
S = {l: [read(base / l / f"gen_{i}.cif") for i in range(8)] for l in labs}
for a, b in itertools.combinations(labs, 2):
    ds = []
    for i in range(8):
        fa, cd = ec.master_frac_and_cell(S[a][i], np.arange(32, len(S[a][i])))
        fb, _ = ec.master_frac_and_cell(S[b][i], np.arange(32, len(S[b][i])))
        ds.append(ec.max_master_diff(fa, fb, cd))
    print(f"{a} vs {b}: MASTER 最大差 [Å] 構造ごと = {[f'{x:.3e}' for x in ds]}  最小={min(ds):.3e} 最大={max(ds):.3e}")
print("CMP_WIRING_DONE")
