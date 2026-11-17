#!/usr/bin/env python
"""ckpt_probe.py — 設計図72 r2 §2-2: 本番 ckpt（epoch=664-loss_val=1.92.ckpt）と参考 ckpt（periodic-epoch=749-step=9750.ckpt）の global_step・epoch を読んで確かめる（読み取りのみ）。
結果は EV/results/ckpt_meta.json（E1・E1b の sbatch が --expect-step をここから実行時に読む。D21(b)）。机上値と違えば rc=3（停止して報告）。
WT の venv の python（torch・lightning あり）を CPU ノードで: run_wtpy.sbatch 経由。
"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
import torch

CK = "${PROJECT_ROOT}/mattergen/.claude/worktrees/bulkfix-cell23/outputs/Pt_110_gammatop_cell24_v3reflect_seed42"
CD = f"{CK}/mattergen-surface/ergfngvn/checkpoints"
EV = "${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval"
want = {"e664": (f"{CD}/epoch=664-loss_val=1.92.ckpt", 13 * 665, 664), "e749": (f"{CD}/periodic-epoch=749-step=9750.ckpt", 9750, 749)}
out = Path(EV) / "results" / "ckpt_meta.json"
if out.exists():
    sys.exit(f"FATAL: {out} が既に存在（上書き禁止）")
meta, bad = {}, []
for k, (p, desk_step, desk_epoch) in want.items():
    d = torch.load(p, map_location="cpu", weights_only=False)
    step, epoch = int(d["global_step"]), int(d["epoch"])
    meta[k] = dict(path=p, global_step=step, epoch=epoch, desk_step=desk_step, desk_epoch=desk_epoch, step_matches_desk=(step == desk_step), epoch_matches_desk=(epoch == desk_epoch),
                   callbacks_keys=[str(x) for x in (d.get("callbacks") or {}).keys()][:4])
    print(f"{k}: {p}\n   global_step={step} (机上 {desk_step}) epoch={epoch} (机上 {desk_epoch})")
    if step != desk_step or epoch != desk_epoch:
        bad.append(k)
out.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
print("CKPT_PROBE_DONE", "MISMATCH:" + ",".join(bad) if bad else "all match")
sys.exit(3 if bad else 0)
