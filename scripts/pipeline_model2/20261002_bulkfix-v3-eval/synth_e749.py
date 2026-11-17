"""合成の E1b 入力（EV/tmp/synth/gen_e749・sp_e749。e1b_collect.py と F10 のドライラン用。成果物ではない）: synth の L1・L4 の i<64 を複写し、単点エネルギーに N(0, 0.05²) eV を足す。"""
import shutil, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import e_common as ec
S = Path(ec.EV) / "tmp" / "synth"
rng = np.random.default_rng(9)
for arm in ("L1", "L4"):
    gd = S / "gen_e749" / arm
    gd.mkdir(parents=True)
    sm = pd.read_csv(S / "gen" / arm / "samples.csv").iloc[:64]
    sm.to_csv(gd / "samples.csv", index=False)
    for i in range(64):
        shutil.copy(S / "gen" / arm / f"gen_{i}.cif", gd / f"gen_{i}.cif")
    sp = pd.read_csv(S / "sp" / f"{arm}.csv").iloc[:64].copy()
    sp["file"] = sp["file"].str.replace("/gen/", "/gen_e749/")
    e = pd.to_numeric(sp["energy_eV"], errors="coerce")
    sp["energy_eV"] = [f"{x + rng.normal(0, 0.05):.6f}" if np.isfinite(x) else v for x, v in zip(e, sp["energy_eV"])]
    (S / "sp_e749").mkdir(exist_ok=True)
    sp["n_atoms"] = sp["n_atoms"].astype("Int64")
    sp.to_csv(S / "sp_e749" / f"{arm}.csv", index=False)
print("SYNTH_E749_DONE")
