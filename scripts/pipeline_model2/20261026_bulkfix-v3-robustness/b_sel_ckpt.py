#!/usr/bin/python3 -I
"""Selection of the ckpt for evaluation from the output dir of training seed 43; makes the view dir of ckpt_models/m43 and ckpt_meta.json.

Adapted from: ${PROJECT_ROOT}/fcc-surface/runs/20261025_v3a-self-training-r1/scripts/st1_select_ckpt.py.
Difference: the constants were replaced from the v3a ones (V3A_CKPT_NAME, V3A_DIR, _v3a_seed42) with the v3 ones (epoch=664-loss_val=1.92.ckpt, _v3reflect_seed42).
Additions: (1) FATAL unless the real path of the selected ckpt is under `--expect-root` (default = .../Pt_110_gammatop_cell24_v3reflect_seed43) (prefix `..._seed43/`).
  (2) Make a relative symlink `<view-dir>/last.ckpt` to the selected ckpt, and `<view-dir>/config.yaml` a relative symlink to config.yaml of out-dir (same construction as E_/ckpt_models/e664).
  (3) Record the epoch, loss_val and expected global_step in ckpt_meta.json. Expected global_step = (epoch+1) x steps_per_epoch. steps_per_epoch is obtained as S/(E+1) from the name periodic-epoch=E-step=S.ckpt,
      and it is FATAL if there is no periodic file, or if several periodic files do not give an integer or agree (the formula is not fixed by hand). The global_step of the actual ckpt is finally confirmed by the --expect-step check of gen_v3.py (resolve_ckpt).

Selection rule (the same rule that selected epoch 664 for v3. Card training.seed_replicate):
  The one with the smallest L (value rounded to 2 digits) in the file name epoch=E-loss_val=L.ckpt is best. If L ties, the larger E. periodic-* and last.ckpt are not candidates for best.
Standard library only. Nonzero exit: out-dir is v3 seed42 (contains _v3reflect_seed42), checkpoints/ is missing or multiple, zero candidates, the selected ckpt is identical to the epoch=664 ckpt of v3 seed42 or under the v3 seed42 dir,
  the selected ckpt is not under expect-root, json/meta/view-dir already exists (no overwriting), or steps_per_epoch cannot be determined.
"""
import argparse
import json
import os
import re
import sys

V3_CKPT_NAME = "epoch=664-loss_val=1.92.ckpt"
V3_DIR = "${MATTERGEN_MODEL2}/outputs/Pt_110_gammatop_cell24_v3reflect_seed42"
SEED43_DIR = "${MATTERGEN_MODEL2}/outputs/Pt_110_gammatop_cell24_v3reflect_seed43"
RULE = ("The best validation loss is taken as production (best). best = the smallest L (value rounded to 2 digits) in the file name epoch=E-loss_val=L.ckpt. "
        "If L ties, the larger E. periodic-* and last.ckpt are not candidates for best. "
        "(The same rule that selected epoch=664-loss_val=1.92.ckpt for v3. Card training.seed_replicate)")
PAT = re.compile(r"epoch=(\d+)-loss_val=(\d+(?:\.\d+)?)\.ckpt")
PAT_PERIODIC = re.compile(r"periodic-epoch=(\d+)-step=(\d+)\.ckpt")


def fatal(msg):
    print("FATAL: " + msg, file=sys.stderr)
    sys.exit(2)


def under(path, root):
    """Whether the real path of path is under the real path of root (the prefix is compared as `root/`; `..._seed43_smoke` is not under it)."""
    return os.path.realpath(path).startswith(os.path.realpath(root) + os.sep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, help="output dir of training (..._v3reflect_seed43)")
    ap.add_argument("--json", required=True, help="json of the selection result (new; FATAL if it exists)")
    ap.add_argument("--view-dir", required=True, help="view dir to create (ckpt_models/m43; new; FATAL if it exists)")
    ap.add_argument("--meta", required=True, help="ckpt_meta.json (new; FATAL if it exists)")
    ap.add_argument("--expect-root", default=SEED43_DIR, help="the selected ckpt must be under this dir (default is the output dir of seed43; can be replaced for the witness only)")
    a = ap.parse_args()
    out_dir = os.path.abspath(a.out_dir)
    jpath, mpath, vdir = (os.path.abspath(x) for x in (a.json, a.meta, a.view_dir))

    for p, nm in ((jpath, "json"), (mpath, "meta"), (vdir, "view-dir")):
        if os.path.lexists(p):
            fatal("%s already exists (overwriting is forbidden): %s" % (nm, p))
    if "_v3reflect_seed42" in out_dir or "_v3reflect_seed42" in os.path.realpath(out_dir):
        fatal("the output dir is v3 seed42 itself (contains _v3reflect_seed42): " + out_dir)
    if not os.path.isdir(out_dir):
        fatal("the output dir does not exist: " + out_dir)
    if not os.path.isdir(os.path.dirname(jpath)):
        fatal("the parent directory does not exist: " + os.path.dirname(jpath))
    if os.path.dirname(mpath) != vdir and not os.path.isdir(os.path.dirname(mpath)):    # meta can be placed inside view-dir (view-dir is created afterwards)
        fatal("the parent directory does not exist: " + os.path.dirname(mpath))

    cdirs = []
    for root, _dirs, _files in os.walk(out_dir):
        if os.path.basename(root) == "checkpoints":
            cdirs.append(root)
    if not cdirs:
        fatal("checkpoints/ does not exist: " + out_dir)
    if len(cdirs) > 1:
        fatal("there are several checkpoints/ (ambiguous which one): " + ", ".join(sorted(cdirs)))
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
        fatal("zero epoch=*-loss_val=*.ckpt files: " + cdir)

    best = min(cands, key=lambda c: (c["loss_val"], -c["epoch"]))
    best_real = os.path.realpath(best["path"])
    v3_real = os.path.realpath(os.path.join(V3_DIR, "mattergen-surface", "ergfngvn", "checkpoints", V3_CKPT_NAME))
    if best_real == v3_real:
        fatal("the selected ckpt is identical to v3 seed42's " + V3_CKPT_NAME + " (same file): " + best["path"] + " -> " + best_real)
    if best_real.startswith(os.path.realpath(V3_DIR) + os.sep):
        fatal("the selected ckpt is under the output dir of v3 seed42: " + best_real)
    if not under(best["path"], a.expect_root):
        fatal("the real path of the selected ckpt is not under %s/: %s" % (a.expect_root, best_real))

    if not periodic:
        fatal("there is no periodic-epoch=E-step=S.ckpt, so steps_per_epoch cannot be determined: " + cdir)
    spe = set()
    for p in periodic:
        if p["step"] % (p["epoch"] + 1) != 0:
            fatal("step=%d of periodic is not divisible by (epoch+1)=%d" % (p["step"], p["epoch"] + 1))
        spe.add(p["step"] // (p["epoch"] + 1))
    if len(spe) != 1:
        fatal("steps_per_epoch does not agree among the periodic files: %s" % sorted(spe))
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
        fatal("config.yaml is missing in out-dir: " + cfg)
    os.makedirs(vdir)
    os.symlink(os.path.relpath(best_real, vdir), os.path.join(vdir, "last.ckpt"))
    os.symlink(os.path.relpath(os.path.realpath(cfg), vdir), os.path.join(vdir, "config.yaml"))
    for p, d in ((jpath, doc), (mpath, meta)):
        try:
            with open(p, "x") as f:
                json.dump(d, f, ensure_ascii=False, indent=2)
                f.write("\n")
        except FileExistsError:
            fatal("already exists (overwriting is forbidden): " + p)
    print("OK best=%s epoch=%d loss_val=%s expect_global_step=%d (steps_per_epoch=%d)" % (best["path"], best["epoch"], best["loss_val_str"], expect_step, steps_per_epoch))
    print("OK view=%s/last.ckpt -> %s" % (vdir, best_real))
    print("OK json=%s meta=%s" % (jpath, mpath))


main()
