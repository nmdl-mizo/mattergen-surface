#!/usr/bin/python3 -I
"""Witness for b_sel_ckpt.py: it (1) selects the ckpt under the correct seed43 output (passing input), and (2) stops with FATAL when given the ckpt of v3 seed42 (failing input). Measured.
Synthetic output dirs are made under tmp/g99_witness/ac5/ (the real ..._seed43 is not touched). --expect-root is a replacement only for the witness (not given in production).
Usage: /usr/bin/python3 -I ac5_witness.py   -> the raw output goes to stdout (redirect to logs/ac5.txt to save it)
"""
import os
import shutil
import subprocess
import sys

RUN = "${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness"
SEL = RUN + "/scripts/b_sel_ckpt.py"
W = RUN + "/tmp/g99_witness/ac5"
V3_REAL = "${MATTERGEN_MODEL2}/outputs/Pt_110_gammatop_cell24_v3reflect_seed42"
V3_CKPT = V3_REAL + "/mattergen-surface/ergfngvn/checkpoints/epoch=664-loss_val=1.92.ckpt"
WT_OUT = "${MATTERGEN_MODEL2}/outputs"
os.makedirs(W, exist_ok=True)


def mk(root, files, links=None):
    """Synthetic output dir: root/config.yaml and root/mattergen-surface/xx/checkpoints/<files> (empty files). links is {name: real path}."""
    c = os.path.join(root, "mattergen-surface", "xx", "checkpoints")
    os.makedirs(c)
    open(os.path.join(root, "config.yaml"), "w").write("seed: 43\n")
    for f in files:
        open(os.path.join(c, f), "w").close()
    for n, t in (links or {}).items():
        os.symlink(t, os.path.join(c, n))
    return c


def run(name, out_dir, expect_root, want_rc):
    d = os.path.join(W, name)
    args = [sys.executable, "-I", SEL, "--out-dir", out_dir, "--json", d + "_sel.json", "--view-dir", d + "_view", "--meta", d + "_view/ckpt_meta.json"]       # as in production, meta is inside view-dir
    if expect_root:
        args += ["--expect-root", expect_root]
    p = subprocess.run(args, capture_output=True, text=True)
    ok = (p.returncode == 0) if want_rc == 0 else (p.returncode != 0)
    print("[%s] want=%s rc=%d -> %s" % (name, "rc=0" if want_rc == 0 else "rc!=0", p.returncode, "OK" if ok else "NG"))
    print("    stdout: " + p.stdout.strip().replace("\n", "\n            "))
    print("    stderr: " + p.stderr.strip().replace("\n", "\n            "))
    return ok, p


results = []
# (1) passing input: synthetic output of seed43. best is epoch=700 (the larger one, tied at loss_val 1.90); steps_per_epoch=13 from periodic=749-step=9750
root1 = os.path.join(W, "pass", "Pt_110_gammatop_cell24_v3reflect_seed43")
mk(root1, ["epoch=600-loss_val=1.95.ckpt", "epoch=650-loss_val=1.90.ckpt", "epoch=700-loss_val=1.90.ckpt", "periodic-epoch=249-step=3250.ckpt",
           "periodic-epoch=749-step=9750.ckpt", "last.ckpt"])
ok, p = run("pass", root1, root1, 0)
import json
m = json.load(open(os.path.join(W, "pass_view", "ckpt_meta.json")))
print("    meta:", {k: m[k] for k in ("epoch", "loss_val", "steps_per_epoch", "expect_global_step")})
# best=epoch 700 (of 650 and 700 tied at loss_val 1.90, the larger epoch), steps_per_epoch=13, expect_global_step=(700+1)*13=9113
good = ok and m["epoch"] == 700 and m["steps_per_epoch"] == 13 and m["expect_global_step"] == 701 * 13 \
    and os.path.realpath(os.path.join(W, "pass_view", "last.ckpt")).startswith(os.path.realpath(root1) + os.sep)
print("    -> passing input %s" % ("OK" if good else "NG"))
results.append(good)

# (2) failing input A: pass the real output dir of v3 seed42 as it is (it contains _v3reflect_seed42)
ok, p = run("fail_v3_outdir", V3_REAL, None, 1)
results.append(ok and "_v3reflect_seed42" in p.stderr)

# (3) failing input B: put a symlink to the epoch=664 ckpt of v3 seed42 into checkpoints of a synthetic dir named like seed43 (not distinguishable by name; it must be stopped by the real file)
root3 = os.path.join(W, "fail_v3_ckpt", "Pt_110_gammatop_cell24_v3reflect_seed43")
mk(root3, ["periodic-epoch=749-step=9750.ckpt"], {"epoch=664-loss_val=1.92.ckpt": V3_CKPT})
ok, p = run("fail_v3_ckpt", root3, root3, 1)
results.append(ok and "identical to v3 seed42's epoch=664-loss_val=1.92.ckpt" in p.stderr)

# (4) failing input C: check of the prefix `..._seed43/` (`..._seed43_smoke` is not under it)
root4 = os.path.join(W, "fail_prefix", "Pt_110_gammatop_cell24_v3reflect_seed43_smoke")
mk(root4, ["epoch=10-loss_val=2.50.ckpt", "periodic-epoch=249-step=3250.ckpt"])
ok, p = run("fail_prefix", root4, os.path.join(W, "fail_prefix", "Pt_110_gammatop_cell24_v3reflect_seed43"), 1)
results.append(ok and "is not under" in p.stderr)

# (5) failing input D: against the default expect-root (the real ..._seed43), pass a synthetic dir in another place
root5 = os.path.join(W, "fail_default_root", "Pt_110_gammatop_cell24_v3reflect_seed43")
mk(root5, ["epoch=10-loss_val=2.50.ckpt", "periodic-epoch=249-step=3250.ckpt"])
ok, p = run("fail_default_root", root5, None, 1)
results.append(ok and "is not under" in p.stderr)

print("AC5_WITNESS %s (%d/%d)" % ("PASS" if all(results) else "FAIL", sum(results), len(results)))
sys.exit(0 if all(results) else 1)
