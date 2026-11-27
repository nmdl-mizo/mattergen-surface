"""Witness for the V3R_EVAL_ROOT check: when V3R_EVAL_ROOT is unset, empty or non-existent, importing e_common raises an exception (rc!=0),
and when it is set the import works and EV equals the given value. Both a failing input and a passing input are measured in the same env (mace-mh).
Check from the wording of stderr that the cause of the exception is not another one such as "numpy is missing".
Usage (mace-mh env, as a CPU job of SLURM): python ac3_witness.py <run root>
"""
import os
import subprocess
import sys

root = sys.argv[1]
scripts = os.path.join(root, "scripts")
code = f"import sys; sys.path.insert(0, {scripts!r}); import e_common as e; print('EV=' + e.EV)"
cases = [
    ("a_unset", None, "fail"),
    ("b_empty", "", "fail"),
    ("c_nonexistent", "/nonexistent/v3r", "fail"),
    ("d_set", root, "pass"),
]
bad = 0
for name, val, expect in cases:
    env = {k: v for k, v in os.environ.items() if k != "V3R_EVAL_ROOT"}
    if val is not None:
        env["V3R_EVAL_ROOT"] = val
    p = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True)
    err_last = (p.stderr.strip().splitlines() or [""])[-1]
    if expect == "fail":
        ok = p.returncode != 0 and "V3R_EVAL_ROOT" in err_last and "RuntimeError" in err_last
    else:
        ok = p.returncode == 0 and p.stdout.strip() == f"EV={root}"
    bad += 0 if ok else 1
    print(f"[{name}] V3R_EVAL_ROOT={val!r} rc={p.returncode} expect={expect} -> {'OK' if ok else 'NG'}")
    print(f"    stdout={p.stdout.strip()!r}")
    print(f"    stderr_last={err_last!r}")
print(f"AC3_WITNESS {'PASS' if bad == 0 else 'FAIL'} (n_ng={bad})")
sys.exit(1 if bad else 0)
