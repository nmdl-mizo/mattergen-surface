"""N179-N199: 緩和前後 γ の arm 別平均・中央値と、目標に対する傾き（設計図136 §3-0）。
標準ライブラリのみ。実行: /usr/bin/python3 -I scratch/n179_pre_post_stats.py
入力: runs/20261002_bulkfix-v3-eval/results/eval_samples.csv（576 行）, targets.json
傾き: arm in L1..L4 かつ broken_<stage>==False の構造で x=arm の目標値, y=gamma_<stage> の OLS。
CI: 構造単位の復元抽出 bootstrap。random.seed(0) の後 2000 回、各回 [random.randrange(n) for _ in range(n)]、
    傾きを昇順に並べ [49] と [1949] を採る。
"""
import csv, json, os, random, statistics

R = "${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/results"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "n179_pre_post_stats.json")
ARMS = ["U", "L1", "L2", "L3", "L4"]

targets = json.load(open(os.path.join(R, "targets.json")))["arms"]
rows = list(csv.DictReader(open(os.path.join(R, "eval_samples.csv"))))


def isfalse(s):
    assert s in ("True", "False"), s
    return s == "False"


def arm_vals(arm, stage):
    return [float(r["gamma_" + stage]) for r in rows
            if r["arm"] == arm and isfalse(r["broken_" + stage])]


def ols(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    return b, my - b * mx


def slope_ci(stage):
    xs, ys = [], []
    for r in rows:
        if r["arm"] in ("L1", "L2", "L3", "L4") and isfalse(r["broken_" + stage]):
            # target 列が targets.json と一致することを確認してから targets.json の値を使う
            t = targets[r["arm"]]
            assert abs(float(r["target"]) - t) < 1e-9
            xs.append(t)
            ys.append(float(r["gamma_" + stage]))
    n = len(xs)
    b, a = ols(xs, ys)
    random.seed(0)
    bs = []
    for _ in range(2000):
        idx = [random.randrange(n) for _ in range(n)]
        bs.append(ols([xs[i] for i in idx], [ys[i] for i in idx])[0])
    bs.sort()
    return {"n": n, "slope": b, "intercept": a, "ci_lo": bs[49], "ci_hi": bs[1949]}


res = {"n_rows": len(rows), "n_broken_pre": sum(1 for r in rows if r["broken_pre"] != "False"),
       "n_broken_post": sum(1 for r in rows if r["broken_post"] != "False")}
for stage in ("pre", "post"):
    for arm in ARMS:
        v = arm_vals(arm, stage)
        res[f"{stage}_{arm}"] = {"n": len(v), "mean": statistics.fmean(v), "median": statistics.median(v)}
res["slope_pre"] = slope_ci("pre")
res["slope_post"] = slope_ci("post")
json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
