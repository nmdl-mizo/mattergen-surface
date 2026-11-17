#!/usr/bin/python3 -I
"""AC-5 witness（設計図99 §5）: b_sel_ckpt.py が (1) 正しい seed43 配下の ckpt を選ぶ（通る入力）、(2) v3 seed42 の ckpt を入れると FATAL（落ちる入力）になることを実測する（C12）。
合成の出力 dir は tmp/g99_witness/ac5/ 以下に作る（本物の …_seed43 には触れない）。--expect-root は witness 専用の差し替え（本番では指定しない）。
使い方: /usr/bin/python3 -I ac5_witness.py   → 生出力は標準出力（logs/ac5.txt へリダイレクトして保存）
"""
import os
import shutil
import subprocess
import sys

RUN = "${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness"
SEL = RUN + "/scripts/b_sel_ckpt.py"
W = RUN + "/tmp/g99_witness/ac5"
V3_REAL = "${PROJECT_ROOT}/mattergen/.claude/worktrees/bulkfix-cell23/outputs/Pt_110_gammatop_cell24_v3reflect_seed42"
V3_CKPT = V3_REAL + "/mattergen-surface/ergfngvn/checkpoints/epoch=664-loss_val=1.92.ckpt"
WT_OUT = "${PROJECT_ROOT}/mattergen/.claude/worktrees/bulkfix-cell23/outputs"
os.makedirs(W, exist_ok=True)


def mk(root, files, links=None):
    """合成の出力 dir: root/config.yaml と root/mattergen-surface/xx/checkpoints/<files>（空ファイル）。links は {名前: 実体パス}。"""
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
    args = [sys.executable, "-I", SEL, "--out-dir", out_dir, "--json", d + "_sel.json", "--view-dir", d + "_view", "--meta", d + "_view/ckpt_meta.json"]       # 本番と同じく meta は view-dir の中
    if expect_root:
        args += ["--expect-root", expect_root]
    p = subprocess.run(args, capture_output=True, text=True)
    ok = (p.returncode == 0) if want_rc == 0 else (p.returncode != 0)
    print("[%s] want=%s rc=%d -> %s" % (name, "rc=0" if want_rc == 0 else "rc!=0", p.returncode, "OK" if ok else "NG"))
    print("    stdout: " + p.stdout.strip().replace("\n", "\n            "))
    print("    stderr: " + p.stderr.strip().replace("\n", "\n            "))
    return ok, p


results = []
# (1) 通る入力: seed43 の合成出力。best は loss_val 同値 1.90 の epoch=700（大きい方）、periodic=749-step=9750 から steps_per_epoch=13
root1 = os.path.join(W, "pass", "Pt_110_gammatop_cell24_v3reflect_seed43")
mk(root1, ["epoch=600-loss_val=1.95.ckpt", "epoch=650-loss_val=1.90.ckpt", "epoch=700-loss_val=1.90.ckpt", "periodic-epoch=249-step=3250.ckpt",
           "periodic-epoch=749-step=9750.ckpt", "last.ckpt"])
ok, p = run("pass", root1, root1, 0)
import json
m = json.load(open(os.path.join(W, "pass_view", "ckpt_meta.json")))
print("    meta:", {k: m[k] for k in ("epoch", "loss_val", "steps_per_epoch", "expect_global_step")})
# best=epoch 700（loss_val 同値 1.90 の 650 と 700 では epoch の大きい方）、steps_per_epoch=13、expect_global_step=(700+1)*13=9113
good = ok and m["epoch"] == 700 and m["steps_per_epoch"] == 13 and m["expect_global_step"] == 701 * 13 \
    and os.path.realpath(os.path.join(W, "pass_view", "last.ckpt")).startswith(os.path.realpath(root1) + os.sep)
print("    -> 通る入力 %s" % ("OK" if good else "NG"))
results.append(good)

# (2) 落ちる入力 A: 本物の v3 seed42 の出力 dir をそのまま渡す（_v3reflect_seed42 を含む）
ok, p = run("fail_v3_outdir", V3_REAL, None, 1)
results.append(ok and "_v3reflect_seed42" in p.stderr)

# (3) 落ちる入力 B: seed43 の名前の合成 dir の checkpoints に、v3 seed42 の epoch=664 ckpt への symlink を入れる（名前では見分けられない・実体で止まること）
root3 = os.path.join(W, "fail_v3_ckpt", "Pt_110_gammatop_cell24_v3reflect_seed43")
mk(root3, ["periodic-epoch=749-step=9750.ckpt"], {"epoch=664-loss_val=1.92.ckpt": V3_CKPT})
ok, p = run("fail_v3_ckpt", root3, root3, 1)
results.append(ok and "v3 seed42 の epoch=664-loss_val=1.92.ckpt と同一" in p.stderr)

# (4) 落ちる入力 C: 接頭辞 `…_seed43/` の検査（`…_seed43_smoke` は配下でない）
root4 = os.path.join(W, "fail_prefix", "Pt_110_gammatop_cell24_v3reflect_seed43_smoke")
mk(root4, ["epoch=10-loss_val=2.50.ckpt", "periodic-epoch=249-step=3250.ckpt"])
ok, p = run("fail_prefix", root4, os.path.join(W, "fail_prefix", "Pt_110_gammatop_cell24_v3reflect_seed43"), 1)
results.append(ok and "配下でない" in p.stderr)

# (5) 落ちる入力 D: 既定の expect-root（本物の …_seed43）に対し、別の場所の合成 dir を渡す
root5 = os.path.join(W, "fail_default_root", "Pt_110_gammatop_cell24_v3reflect_seed43")
mk(root5, ["epoch=10-loss_val=2.50.ckpt", "periodic-epoch=249-step=3250.ckpt"])
ok, p = run("fail_default_root", root5, None, 1)
results.append(ok and "配下でない" in p.stderr)

print("AC5_WITNESS %s (%d/%d)" % ("PASS" if all(results) else "FAIL", sum(results), len(results)))
sys.exit(0 if all(results) else 1)
