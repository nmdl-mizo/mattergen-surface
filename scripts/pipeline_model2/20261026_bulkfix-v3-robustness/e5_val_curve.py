#!/usr/bin/env python
"""e5_val_curve.py - extract the trend of the val loss in the training log into EV/results/val_curve.csv (epoch, step, val_loss).

The val loss of training is recorded only in run-<id>.wandb of W&B (offline) (it does not appear in finetune.log or stdout; confirmed with the output of the existing model).
This script reads the wandb datastore directly (no W&B server or login needed; nothing is written). Run it with the python of the WT venv (wandb is available; torch is not needed, so it runs on a CPU node):
  ${PROJECT_ROOT}/mattergen/.venv/bin/python e5_val_curve.py --wandb-file <.../wandb/offline-run-*/run-*.wandb> --out <csv>
**The .wandb of a CK being trained is not read** (training is writing to it; submit this after training has finished). The dry run used the .wandb of the existing model (OLDCKPT) (EV/logs/dryrun_e5_val_curve.txt).
Key: Lightning records the val loss as `loss_val` (on_epoch). Among the keys containing `loss_val`, take the value at the end of each epoch. Stop if none is found (no silent fallback).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wandb-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default=None, help="key of the val loss (default: auto-detect the key containing 'loss_val'; stop if it is not unique)")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        print(f"FATAL: {out} already exists (overwriting is forbidden)", file=sys.stderr)
        return 2
    from wandb.proto import wandb_internal_pb2
    from wandb.sdk.internal import datastore

    ds = datastore.DataStore()
    ds.open_for_scan(args.wandb_file)
    recs, keys = [], set()
    while True:
        data = ds.scan_data()
        if data is None:
            break
        pb = wandb_internal_pb2.Record()
        pb.ParseFromString(data)
        if pb.WhichOneof("record_type") != "history":
            continue
        d = {}
        for it in pb.history.item:
            k = it.key or "/".join(it.nested_key)
            try:
                d[k] = json.loads(it.value_json)
            except Exception:
                pass
        keys |= set(d)
        recs.append(d)
    cand = sorted(k for k in keys if "loss_val" in k)
    key = args.key
    if key is None:
        pref = [k for k in cand if k in ("loss_val", "loss_val_epoch")]
        if len(pref) == 1:
            key = pref[0]
        elif len(cand) == 1:
            key = cand[0]
        else:
            print(f"FATAL: the key of the val loss is not unique: {cand} (specify with --key)", file=sys.stderr)
            return 3
    rows = [(d.get("epoch"), d.get("trainer/global_step", d.get("_step")), d[key]) for d in recs if key in d and isinstance(d[key], (int, float))]
    if not rows:
        print(f"FATAL: key {key} has 0 records", file=sys.stderr)
        return 3
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "step", "val_loss"])
        w.writerows(rows)
    print(f"history records {len(recs)}, candidate keys={cand}, key used={key}, val records {len(rows)} (epoch {rows[0][0]} to {rows[-1][0]}) -> {out}")
    print("E5_VAL_CURVE_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
