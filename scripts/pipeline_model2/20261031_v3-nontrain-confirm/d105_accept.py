#!/usr/bin/python3 -I
"""d105_accept.py — 設計図105 AC-3・AC-4 の機械検査（標準ライブラリのみ。統括機で /usr/bin/python3 -I。読み取り専用）。
  ac3: 生成 30 ジョブ（seed 45〜54 × L3・L4・U）の samples.csv が 128 行・N 列が n_seq.csv の先頭 128 行と一致・gen_meta の ckpt.path が v3 学習 seed 42 の出力下で epoch 664 / global_step 8645・
       seed/gs/target/n_samples が腕の設定どおり・ALL_DONE と gen_*_DONE=0・spec_card_gate ログの最終行が `SPEC_CARD: PASS`。
  ac4: R105/results/eval_samples.csv が 3,840 行、broken_post 偽の行は match_split が 7 値のいずれか（空なし）、真の行は空。
rc 0=PASS / 1=FAIL。使い方: d105_accept.py ac3|ac4
"""
import csv, json, os, sys
R = next((c for c in ("${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm", "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm") if os.path.isdir(c)), "${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm")
CK = "${PROJECT_ROOT}/mattergen/.claude/worktrees/bulkfix-cell23/outputs/Pt_110_gammatop_cell24_v3reflect_seed42/"
T = json.load(open(f"{R}/results/targets.json"))
SPLIT7 = ("unassignable", "multi_split", "train", "val", "test", "enum_other", "novel")
CFG = {"L3": (2.0, T["t_3"]), "L4": (2.0, T["t_4"]), "U": (0.0, T["t_2"])}
def norm(p):
    p = os.path.realpath(p)
    return "${NFS_MOUNT_SERVER}/" + p[len("${NFS_MOUNT_LOCAL}/"):] if p.startswith("${NFS_MOUNT_LOCAL}/") else p
def ac3():
    fail = []
    for s in range(45, 55):
        nseq = [int(r["N"]) for r in csv.DictReader(open(f"{R}/gen_s{s}/n_seq.csv"))][:128]
        for a, (gs, tgt) in CFG.items():
            d = f"{R}/gen_s{s}/gen/{a}"; tag = f"s{s}/{a}"
            try:
                rows = list(csv.DictReader(open(f"{d}/samples.csv")))
                m = json.load(open(f"{d}/gen_meta.json"))
                ok = [len(rows) == 128, [int(r["N"]) for r in rows] == nseq, norm(m["ckpt"]["path"]).startswith(CK),
                      int(m["ckpt"]["global_step"]) == 8645, int(m["ckpt"]["epoch"]) == 664, int(m["seed"]) == s, float(m["gs"]) == gs,
                      abs(float(m["target_gamma_abs"]) - float(tgt)) < 1e-9, int(m["n_samples"]) == 128,
                      os.path.exists(f"{d}/ALL_DONE"), open(f"{R}/logs/gen_s{s}_{a}_DONE").read().strip() == "0",
                      open(f"{R}/logs/spec_card_gate_s{s}_{a}.log").read().strip().splitlines()[-1] == "SPEC_CARD: PASS"]
            except Exception as e:
                ok = [False]; print(f"{tag}: 例外 {e}")
            print(f"{tag}: {'PASS' if all(ok) else 'FAIL'} {ok}")
            if not all(ok): fail.append(tag)
    print("AC-3:", "PASS" if not fail else f"FAIL {fail}"); return 1 if fail else 0
def ac4():
    p = f"{R}/results/eval_samples.csv"; rows = list(csv.DictReader(open(p)))
    bad = [r for r in rows if (r["broken_post"] == "True") != (r["match_split"] == "") or (r["match_split"] != "" and r["match_split"] not in SPLIT7)]
    ok = len(rows) == 3840 and not bad
    print(f"AC-4: rows={len(rows)} 違反={len(bad)} -> {'PASS' if ok else 'FAIL'}"); return 0 if ok else 1
sys.exit({"ac3": ac3, "ac4": ac4}[sys.argv[1]]())
