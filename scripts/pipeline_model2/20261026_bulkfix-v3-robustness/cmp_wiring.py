"""Supplement to the wiring check: maximum difference in MASTER coordinates (A) between the CIFs of the wiring tests, for all pairs of plain1/plain2/sha1/sha2. An extra check by the implementer, not a deliverable."""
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
    print(f"{a} vs {b}: MASTER max difference [A] per structure = {[f'{x:.3e}' for x in ds]}  min={min(ds):.3e} max={max(ds):.3e}")
print("CMP_WIRING_DONE")
