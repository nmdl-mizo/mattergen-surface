#!/usr/bin/env python
"""e5_val_curve.py — 設計図72 §3-5: 学習ログの val 損失の推移を EV/results/val_curve.csv（epoch, step, val_loss）に抜き出す。

学習の val 損失は W&B（offline）の run-<id>.wandb にだけ記録される（finetune.log・標準出力には出ない。2026-10-02 に現行モデルの出力で確認）。
このスクリプトは wandb の datastore を直接読む（W&B のサーバー・ログイン不要・書き込みなし）。WT の venv の python で実行する（wandb がある。torch は要らないので CPU ノードで動く）:
  ${PROJECT_ROOT}/mattergen/.venv/bin/python e5_val_curve.py --wandb-file <.../wandb/offline-run-*/run-*.wandb> --out <csv>
**学習中の CK の .wandb は読まない**（学習が書き込み中。学習の完了後に親が投入する）。ドライランは現行モデル（OLDCKPT）の .wandb で行った（EV/logs/dryrun_e5_val_curve.txt）。
キー: Lightning が val 損失を `loss_val`（on_epoch）で記録する。`loss_val` を含むキーのうち、epoch 末の値を取る。見つからなければ停止（C1・黙ってフォールバックしない）。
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
    ap.add_argument("--key", default=None, help="val 損失のキー（既定: 'loss_val' を含むキーを自動検出し 1 つに決まらなければ停止）")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        print(f"FATAL: {out} が既に存在（上書き禁止）", file=sys.stderr)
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
            print(f"FATAL: val 損失のキーが 1 つに決まらない: {cand}（--key で指定）", file=sys.stderr)
            return 3
    rows = [(d.get("epoch"), d.get("trainer/global_step", d.get("_step")), d[key]) for d in recs if key in d and isinstance(d[key], (int, float))]
    if not rows:
        print(f"FATAL: キー {key} の記録が 0 件", file=sys.stderr)
        return 3
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "step", "val_loss"])
        w.writerows(rows)
    print(f"history 記録 {len(recs)} 件、キー候補={cand}、使用キー={key}、val 記録 {len(rows)} 件（epoch {rows[0][0]}〜{rows[-1][0]}）-> {out}")
    print("E5_VAL_CURVE_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
