#!/usr/bin/python3 -I
"""設計図99 §3-B 3.（B-sel）: 学習 seed 43 の出力先から評価用 ckpt を選び、ckpt_models/m43 の view dir と ckpt_meta.json を作る。

複写元: ${PROJECT_ROOT}/fcc-surface/runs/20261025_v3a-self-training-r1/scripts/st1_select_ckpt.py（設計図97 §3-B S1b）。
差分（設計図99 §3-B 3.）: 定数を v3a 用（V3A_CKPT_NAME・V3A_DIR・_v3a_seed42）から v3 用（epoch=664-loss_val=1.92.ckpt・_v3reflect_seed42）に差し替えた。
追加（設計図99 §3-B 3. と AC-5）: (1) 選んだ ckpt の実体パスが `--expect-root`（既定 = …/Pt_110_gammatop_cell24_v3reflect_seed43）の配下（接頭辞 `…_seed43/`）でなければ FATAL。
  (2) 選んだ ckpt を `<view-dir>/last.ckpt` へ相対 symlink し、`<view-dir>/config.yaml` を out-dir の config.yaml への相対 symlink にする（E_/ckpt_models/e664 と同じ作り）。
  (3) ckpt_meta.json に epoch・loss_val・期待 global_step を記録する。期待 global_step = (epoch+1) × steps_per_epoch。steps_per_epoch は periodic-epoch=E-step=S.ckpt の名前から S/(E+1) で求め、
      periodic が 1 件も無い、または複数の periodic で整数・一致しなければ FATAL（式を机上で決めない）。実際の ckpt の global_step は gen_v3.py の --expect-step 検査（resolve_ckpt）が最終確認する。

選択規則（v3 の epoch 664 を選んだのと同じ規則。カード training.seed_replicate）:
  ファイル名 epoch=E-loss_val=L.ckpt の L（2 桁丸め値）が最小のものを best とする。L が同値なら E が大きい方。periodic-* と last.ckpt は best の候補に入れない。
標準ライブラリのみ。非ゼロ終了: out-dir が v3 seed42（_v3reflect_seed42 を含む）、checkpoints/ 無し・複数、候補 0 件、選んだ ckpt が v3 seed42 の epoch=664 ckpt と同一または v3 seed42 配下、
  選んだ ckpt が expect-root の配下でない、json／meta／view-dir が既存（上書き禁止）、steps_per_epoch が決まらない。
"""
import argparse
import json
import os
import re
import sys

V3_CKPT_NAME = "epoch=664-loss_val=1.92.ckpt"
V3_DIR = "${PROJECT_ROOT}/mattergen/.claude/worktrees/bulkfix-cell23/outputs/Pt_110_gammatop_cell24_v3reflect_seed42"
SEED43_DIR = "${PROJECT_ROOT}/mattergen/.claude/worktrees/bulkfix-cell23/outputs/Pt_110_gammatop_cell24_v3reflect_seed43"
RULE = ("検証ロス最良を本番(best)とする。best = ファイル名 epoch=E-loss_val=L.ckpt の L（2 桁丸め値）が最小のもの。"
        "L が同値なら E が大きい方。periodic-* と last.ckpt は best の候補に入れない。"
        "（v3 で epoch=664-loss_val=1.92.ckpt を選んだのと同じ規則。カード training.seed_replicate）")
PAT = re.compile(r"epoch=(\d+)-loss_val=(\d+(?:\.\d+)?)\.ckpt")
PAT_PERIODIC = re.compile(r"periodic-epoch=(\d+)-step=(\d+)\.ckpt")


def fatal(msg):
    print("FATAL: " + msg, file=sys.stderr)
    sys.exit(2)


def under(path, root):
    """path の実体が root の実体の配下か（接頭辞は `root/` で比較する。`…_seed43_smoke` は配下でない）。"""
    return os.path.realpath(path).startswith(os.path.realpath(root) + os.sep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, help="学習の出力先（…_v3reflect_seed43）")
    ap.add_argument("--json", required=True, help="選定結果の json（新規。既存なら FATAL）")
    ap.add_argument("--view-dir", required=True, help="作る view dir（ckpt_models/m43。新規。既存なら FATAL）")
    ap.add_argument("--meta", required=True, help="ckpt_meta.json（新規。既存なら FATAL）")
    ap.add_argument("--expect-root", default=SEED43_DIR, help="選んだ ckpt はこの dir の配下であること（既定は seed43 の出力先。witness 専用に差し替え可）")
    a = ap.parse_args()
    out_dir = os.path.abspath(a.out_dir)
    jpath, mpath, vdir = (os.path.abspath(x) for x in (a.json, a.meta, a.view_dir))

    for p, nm in ((jpath, "json"), (mpath, "meta"), (vdir, "view-dir")):
        if os.path.lexists(p):
            fatal("%s が既に存在する（上書き禁止）: %s" % (nm, p))
    if "_v3reflect_seed42" in out_dir or "_v3reflect_seed42" in os.path.realpath(out_dir):
        fatal("出力先が v3 seed42 自身（_v3reflect_seed42 を含む）: " + out_dir)
    if not os.path.isdir(out_dir):
        fatal("出力先が無い: " + out_dir)
    if not os.path.isdir(os.path.dirname(jpath)):
        fatal("親ディレクトリが無い: " + os.path.dirname(jpath))
    if os.path.dirname(mpath) != vdir and not os.path.isdir(os.path.dirname(mpath)):    # meta は view-dir の中（view-dir はこの後で作る）に置ける
        fatal("親ディレクトリが無い: " + os.path.dirname(mpath))

    cdirs = []
    for root, _dirs, _files in os.walk(out_dir):
        if os.path.basename(root) == "checkpoints":
            cdirs.append(root)
    if not cdirs:
        fatal("checkpoints/ が無い: " + out_dir)
    if len(cdirs) > 1:
        fatal("checkpoints/ が複数ある（どれか曖昧）: " + ", ".join(sorted(cdirs)))
    cdir = cdirs[0]

    cands, periodic = [], []
    for fn in sorted(os.listdir(cdir)):
        m = PAT.fullmatch(fn)
        if m:
            cands.append({"path": os.path.join(cdir, fn), "epoch": int(m.group(1)), "loss_val": float(m.group(2)), "loss_val_str": m.group(2)})
        m = PAT_PERIODIC.fullmatch(fn)
        if m:
            periodic.append({"epoch": int(m.group(1)), "step": int(m.group(2))})
    if not cands:
        fatal("epoch=*-loss_val=*.ckpt が 0 件: " + cdir)

    best = min(cands, key=lambda c: (c["loss_val"], -c["epoch"]))
    best_real = os.path.realpath(best["path"])
    v3_real = os.path.realpath(os.path.join(V3_DIR, "mattergen-surface", "ergfngvn", "checkpoints", V3_CKPT_NAME))
    if best_real == v3_real:
        fatal("選んだ ckpt が v3 seed42 の " + V3_CKPT_NAME + " と同一: " + best["path"] + " -> " + best_real)
    if best_real.startswith(os.path.realpath(V3_DIR) + os.sep):
        fatal("選んだ ckpt が v3 seed42 の出力先の配下: " + best_real)
    if not under(best["path"], a.expect_root):
        fatal("選んだ ckpt の実体が %s/ の配下でない（AC-5）: %s" % (a.expect_root, best_real))

    if not periodic:
        fatal("periodic-epoch=E-step=S.ckpt が 1 件も無く、steps_per_epoch が決められない: " + cdir)
    spe = set()
    for p in periodic:
        if p["step"] % (p["epoch"] + 1) != 0:
            fatal("periodic の step=%d が (epoch+1)=%d で割り切れない" % (p["step"], p["epoch"] + 1))
        spe.add(p["step"] // (p["epoch"] + 1))
    if len(spe) != 1:
        fatal("periodic ごとの steps_per_epoch が一致しない: %s" % sorted(spe))
    steps_per_epoch = spe.pop()
    expect_step = (best["epoch"] + 1) * steps_per_epoch

    doc = {
        "out_dir": out_dir, "checkpoints_dir": cdir, "selection_rule": RULE,
        "best": {"path": best["path"], "real_path": best_real, "epoch": best["epoch"], "loss_val": best["loss_val"]},
        "candidates": [{"path": c["path"], "epoch": c["epoch"], "loss_val": c["loss_val"]} for c in cands],
        "v3_excluded_ckpt": os.path.join(V3_DIR, "mattergen-surface", "ergfngvn", "checkpoints", V3_CKPT_NAME),
        "expect_root": a.expect_root,
    }
    meta = {"epoch": best["epoch"], "loss_val": best["loss_val"], "loss_val_str": best["loss_val_str"], "ckpt_real_path": best_real,
            "steps_per_epoch": steps_per_epoch, "expect_global_step": expect_step, "view_dir": vdir, "out_dir": out_dir,
            "expect_root": a.expect_root, "selection_rule": RULE}
    cfg = os.path.join(out_dir, "config.yaml")
    if not os.path.isfile(cfg):
        fatal("out-dir に config.yaml が無い: " + cfg)
    os.makedirs(vdir)
    os.symlink(os.path.relpath(best_real, vdir), os.path.join(vdir, "last.ckpt"))
    os.symlink(os.path.relpath(os.path.realpath(cfg), vdir), os.path.join(vdir, "config.yaml"))
    for p, d in ((jpath, doc), (mpath, meta)):
        try:
            with open(p, "x") as f:
                json.dump(d, f, ensure_ascii=False, indent=2)
                f.write("\n")
        except FileExistsError:
            fatal("既に存在する（上書き禁止）: " + p)
    print("OK best=%s epoch=%d loss_val=%s expect_global_step=%d (steps_per_epoch=%d)" % (best["path"], best["epoch"], best["loss_val_str"], expect_step, steps_per_epoch))
    print("OK view=%s/last.ckpt -> %s" % (vdir, best_real))
    print("OK json=%s meta=%s" % (jpath, mpath))


main()
