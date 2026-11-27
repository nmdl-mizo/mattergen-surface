#!/usr/bin/env python
"""ckpt_probe.py - read and confirm global_step and epoch of the production ckpt (epoch=664-loss_val=1.92.ckpt) and the reference ckpt (periodic-epoch=749-step=9750.ckpt) (read-only).
The result goes to EV/results/ckpt_meta.json (the sbatch scripts of E1 and E1b read --expect-step from here at run time). rc=3 (stop and report) if it differs from the hand-calculated values.
Run with the python of the WT venv (torch and lightning available) on a CPU node via run_wtpy.sbatch.
"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
import torch

CK = "${MATTERGEN_MODEL2}/outputs/Pt_110_gammatop_cell24_v3reflect_seed42"
CD = f"{CK}/mattergen-surface/ergfngvn/checkpoints"
EV = "${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval"
want = {"e664": (f"{CD}/epoch=664-loss_val=1.92.ckpt", 13 * 665, 664), "e749": (f"{CD}/periodic-epoch=749-step=9750.ckpt", 9750, 749)}
out = Path(EV) / "results" / "ckpt_meta.json"
if out.exists():
    sys.exit(f"FATAL: {out} already exists (overwriting is forbidden)")
meta, bad = {}, []
for k, (p, desk_step, desk_epoch) in want.items():
    d = torch.load(p, map_location="cpu", weights_only=False)
    step, epoch = int(d["global_step"]), int(d["epoch"])
    meta[k] = dict(path=p, global_step=step, epoch=epoch, desk_step=desk_step, desk_epoch=desk_epoch, step_matches_desk=(step == desk_step), epoch_matches_desk=(epoch == desk_epoch),
                   callbacks_keys=[str(x) for x in (d.get("callbacks") or {}).keys()][:4])
    print(f"{k}: {p}\n   global_step={step} (expected {desk_step}) epoch={epoch} (expected {desk_epoch})")
    if step != desk_step or epoch != desk_epoch:
        bad.append(k)
out.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
print("CKPT_PROBE_DONE", "MISMATCH:" + ",".join(bad) if bad else "all match")
sys.exit(3 if bad else 0)
