#!/usr/bin/env python3
"""Stage 2 dedup: SM(StructureMatcher) 単価ベンチ・C4 GO/NO-GO主指標計測スクリプト。

背景: 新指紋(per-atom 距離プロファイル, dedup.py fp_one)導入後のバケットサイズ
分布から、C4本実行(全facet exact SM)のSM呼び出し数は
  best-case (1バケット=1 SMクラスタ) = 40,799 calls (32並列で21-85分、4h以内)
  worst-case (バケット内全対比較)    = 702,170 calls (32並列で6.1-24.4h、4h超過)
と幅があり、「4h以内に収まるか」はバケット内の実クラスタ数に依存する。
既存の実測(docs/reviews/2026-08-07_stage2-dedup-strategist-round2.md、
02_dedup/scripts/probe_peratom_fingerprint.py)は「274件バケット→6サブバケット」
という1件のみで、サブバケット内が単一クラスタである保証はまだ無い。
本スクリプトはこれを埋めるための実測(モードB)と、過去の実測値との比較で
実行ノードの健全性を較正する実測(モードA)の2種類を提供する。

モードA (--mode node-calib): ノード健全性の較正。
  旧rough(置換前dist_hash単独)の111 facet group 207(274件、
  02_dedup/output/111_groups.csv から取得。新指紋では割れているが、過去の
  実測値と直接比較するために旧バケットのまま測る)に対し、greedy leader
  clustering(dedup.py _sm_cluster_one_bucket と同一ロジック。dedup.py は
  無変更のためここに複製し、SM.fit呼び出し数・進捗ログを追加する)を先頭20件
  で打ち切って実行し、所要秒・SM call数・その時点のクラスタ数を出力する。
  比較基準(事前登録値、docs/reviews/2026-08-07_stage2-dedup-strategist-round2.md
  §0。変更するな): 統括機実測 76.0s/67calls、nfsix0-in汚染時
  220.0s/67calls。call数が67から外れたら実装差異を疑う。

モードB (--mode bucket-full): C4のGO/NO-GO主指標。
  新指紋(dedup.py fp_one をimportして使用、コピペ再実装はしない)で
  100 facetの最大バケット(72件)・111 facetの最大バケット(54件)を1つずつ
  構築し、それぞれgreedy leader clusteringを完走させ、バケットサイズ m・
  SM call数・クラスタ数 k・所要秒・1コールあたり平均秒を計測する。
  倍率(call数/m)が確定すれば、C4全体のSM呼び出し数見積もりが定まる。

共通仕様:
  - 単一プロセス実行(Poolは使わない。単価計測が目的のため並列化しない)。
  - SM設定は config/pipeline.yaml の sm_presets.dedup_prerelax から読む
    (ハードコード禁止・silent fallback禁止。キー欠落は KeyError で即例外)。
  - 結果を JSON (02_dedup/output/bench_sm_peratom.json) と stdout(人間可読)
    の両方に出力する。JSON には SM プリセット値・ホスト名・pymatgen
    バージョン・実行時刻を含める。
  - 経過を stdout に逐次 flush し、SLURM ログから途中経過が読めるようにする。

実行環境: yx (jobrunner が sbatch で投入)。
  conda activate: source ${PROJECT_ROOT}/miniconda3/etc/profile.d/conda.sh
                  && conda activate mace-mh
  本スクリプトの作成時点(implementer)では SM を実際に回す実行はしていない
  (統括機での構文・import・--help 疎通確認のみ。SM 実測はノード依存で
  意味が変わるため、C3汚染の再発防止上ノードを分離する)。

使い方:
  python 02_dedup/scripts/bench_sm_peratom.py --config config/pipeline.yaml --mode node-calib
  python 02_dedup/scripts/bench_sm_peratom.py --config config/pipeline.yaml --mode bucket-full
"""
import sys
import csv
import json
import time
import socket
import argparse
import importlib.metadata
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

from ase.io import read as ase_read

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dedup import PROJECT_ROOT, load_config, list_cifs, load_ledger, join_ledger, fp_one

OUT_JSON = PROJECT_ROOT / "02_dedup" / "output" / "bench_sm_peratom.json"


def build_sm(config):
    """config/pipeline.yaml の sm_presets.dedup_prerelax から StructureMatcher を
    構築する(probe_peratom_fingerprint.py check_oversplit / dedup.py
    run_calibration と同一設定・同一ロジック)。キー欠落は KeyError で
    即例外(silent fallback禁止)。"""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm_cfg = config["sm_presets"]["dedup_prerelax"]
    SM = StructureMatcher(
        ltol=sm_cfg["ltol"], stol=sm_cfg["stol"], angle_tol=sm_cfg["angle_tol"],
        primitive_cell=False, scale=sm_cfg["scale"], attempt_supercell=False,
    )
    return SM, sm_cfg


def greedy_leader_clustering(members, SM, limit=None, log_every=20, label=""):
    """greedy leader clustering (dedup.py _sm_cluster_one_bucket と同一ロジック)。

    dedup.py は本依頼で無変更のためここに複製し、SM.fit 呼び出し数の
    カウントと進捗ログ(stdout逐次flush)を追加する。limit を指定すると
    先頭 limit 件で打ち切る(モードA用)。

    Returns: dict(n_processed, n_sm_calls, n_clusters, elapsed_sec, sec_per_call)
    """
    from pymatgen.io.ase import AseAtomsAdaptor
    clusters = []  # list[pmg_structure] (leader構造のみ保持、rowsは不要)
    n_calls = 0
    t0 = time.time()
    total = len(members) if limit is None else min(limit, len(members))
    n_processed = 0
    for idx, p in enumerate(members):
        if limit is not None and idx >= limit:
            break
        s = AseAtomsAdaptor.get_structure(ase_read(p))
        placed = False
        for rs in clusters:
            n_calls += 1
            if SM.fit(rs, s):
                placed = True
                break
        if not placed:
            clusters.append(s)
        n_processed = idx + 1
        if n_processed % log_every == 0 or n_processed == total:
            elapsed = time.time() - t0
            print(f"  [{label}] processed {n_processed}/{total}  "
                  f"n_clusters_so_far={len(clusters)}  n_sm_calls_so_far={n_calls}  "
                  f"elapsed={elapsed:.1f}s", flush=True)
    elapsed = time.time() - t0
    return {
        "n_processed": n_processed,
        "n_sm_calls": n_calls,
        "n_clusters": len(clusters),
        "elapsed_sec": elapsed,
        "sec_per_call": (elapsed / n_calls) if n_calls else None,
    }


def load_old_rough_bucket_members(facet, group_id):
    """旧rough(置換前dist_hash単独)の {facet}_groups.csv から group_id の
    メンバー(member列)を取得する。CSV記載順(=当時のバケット構築順)をそのまま
    保つ(greedy leader clustering の順序依存性のため)。"""
    path = PROJECT_ROOT / "02_dedup" / "output" / f"{facet}_groups.csv"
    if not path.exists():
        sys.exit(f"ERROR: old rough groups csv not found: {path}")
    members = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["group_id"]) == group_id:
                members.append(row["member"])
    if not members:
        sys.exit(f"ERROR: group_id={group_id} not found in {path}")
    return members


def find_max_bucket_new_fingerprint(facet, ledger, log_every=2000):
    """新指紋(dedup.py fp_one)で facet のバケットを単一プロセスで再構築し
    (Poolは使わない)、最大サイズのバケットのメンバーを返す。"""
    cifs = list_cifs(facet)
    joined = join_ledger(cifs, ledger, facet)
    buckets = defaultdict(list)
    errs = 0
    for idx, args in enumerate(joined):
        p, key, n = fp_one(args)
        if isinstance(key, str) and key.startswith("ERR:"):
            errs += 1
            continue
        buckets[key].append(p)
        if (idx + 1) % log_every == 0 or (idx + 1) == len(joined):
            print(f"  [{facet}] fp_one(単一プロセス) progress: {idx + 1}/{len(joined)}",
                  flush=True)
    if errs:
        print(f"  [{facet}] fp_one err={errs}", flush=True)
    max_key = max(buckets, key=lambda k: len(buckets[k]))
    return buckets[max_key]


def env_meta():
    try:
        pmg_version = importlib.metadata.version("pymatgen")
    except importlib.metadata.PackageNotFoundError:
        pmg_version = None
    return {
        "hostname": socket.gethostname(),
        "pymatgen_version": pmg_version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def run_node_calib(config):
    SM, sm_cfg = build_sm(config)
    members = load_old_rough_bucket_members("111", 207)
    print(f"[node-calib] 111 facet group 207: {len(members)} members "
          f"(旧rough, 02_dedup/output/111_groups.csv)", flush=True)
    result = greedy_leader_clustering(
        members, SM, limit=20, log_every=20, label="node-calib/111-g207"
    )
    result["target"] = {
        "facet": "111", "source": "old_rough_groups_csv", "group_id": 207,
        "bucket_total_size": len(members), "limit": 20,
    }
    result["reference"] = {
        "note": ("事前登録比較基準"
                 "(docs/reviews/2026-08-07_stage2-dedup-strategist-round2.md §0)。"
                 "call数が67から外れたら実装差異を疑う。"),
        "author_workstation_sec": 76.0, "author_workstation_calls": 67,
        "nfsix0_in_contaminated_sec": 220.0, "nfsix0_in_contaminated_calls": 67,
    }
    return {"mode": "node-calib", "sm_preset": sm_cfg, "result": result}


def run_bucket_full(config, ledger):
    SM, sm_cfg = build_sm(config)
    out = {"mode": "bucket-full", "sm_preset": sm_cfg, "buckets": []}
    for facet in ("100", "111"):
        print(f"[bucket-full] {facet} facet: 新指紋で最大バケットを構築中(単一プロセス)...",
              flush=True)
        members = find_max_bucket_new_fingerprint(facet, ledger)
        print(f"[bucket-full] {facet} facet: 最大バケット size={len(members)} を選択、"
              f"greedy leader clustering 完走開始", flush=True)
        result = greedy_leader_clustering(
            members, SM, limit=None, log_every=10, label=f"bucket-full/{facet}"
        )
        result["target"] = {
            "facet": facet, "source": "new_fingerprint", "bucket_size": len(members),
        }
        out["buckets"].append(result)
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Stage 2 dedup SM単価ベンチ (node-calib / bucket-full)",
    )
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument("--mode", required=True, choices=["node-calib", "bucket-full"],
                     help="node-calib: 旧274件バケット先頭20件でノード較正 / "
                          "bucket-full: 新指紋最大バケット(100=72件,111=54件)を完走計測")
    args = ap.parse_args()

    config = load_config(args.config)

    if args.mode == "node-calib":
        payload = run_node_calib(config)
    else:
        dedup_cfg = config.get("dedup", {})
        ledger_path = dedup_cfg.get(
            "join_ledger_path", "01_enumerate/output/enumerate_ledger.csv"
        )
        ledger = load_ledger(ledger_path)
        payload = run_bucket_full(config, ledger)

    payload["env"] = env_meta()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n[{args.mode}] JSON保存: {OUT_JSON}")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
