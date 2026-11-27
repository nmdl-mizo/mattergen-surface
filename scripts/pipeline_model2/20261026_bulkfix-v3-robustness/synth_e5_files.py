"""Synthetic split_loss.csv and val_curve.csv (for the dry run of F8 of e7; under EV/tmp/synth/results; not a deliverable). The format is the same as the output of e5_split_loss.py."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import e_common as ec
out = Path(ec.EV) / "tmp" / "synth" / "results"
rng = np.random.default_rng(3)
rows = []
for s, mu in (("train", 0.50), ("val", 0.56), ("test", 0.57)):
    v = mu + rng.normal(0, 0.01, 5)
    for r, x in enumerate(v):
        rows.append(dict(split=s, rep=r, seed=r, n_points=1000, loss=float(x)))
    rows.append(dict(split=s, rep="mean", seed="", n_points=1000, loss=float(v.mean())))
    rows.append(dict(split=s, rep="sd", seed="", n_points=1000, loss=float(v.std(ddof=1))))
pd.DataFrame(rows).to_csv(out / "split_loss.csv", index=False)
ep = np.arange(5, 751, 5)
pd.DataFrame(dict(epoch=ep, step=ep * 13, val_loss=0.9 * np.exp(-ep / 150) + 0.55 + rng.normal(0, 0.005, len(ep)))).to_csv(out / "val_curve.csv", index=False)
print("SYNTH_E5_FILES_DONE")
