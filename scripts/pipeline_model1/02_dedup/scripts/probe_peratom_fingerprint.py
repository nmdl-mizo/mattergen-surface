#!/usr/bin/env python3
"""Stage 2 dedup: per-atom 距離プロファイル fingerprint 置換の検算スクリプト。

docs/reviews/2026-08-07_stage2-dedup-strategist-round2.md 論点3 に基づく
dedup.py fp_one() のdist_hash置換(全対距離の平坦ソートベクトル → per-atom
距離プロファイル行列)後、以下を検証する
(実装依頼「Stage 2 dedup の fingerprint を per-atom 距離プロファイル hash に
置換」完遂条件2/3/5):

1. 新指紋(dedup.py fp_one, per-atom版)で全facetのバケットを再構築し、
   サイズ上位10バケットの一覧を出力する。
   (--fingerprint-only のヒストグラム出力は {サイズ: 個数} の集計のみで、
   個々のバケットの実サイズ降順リストが読み取りにくいため、ここで明示する)
2. 校正equivalentペア(02_dedup/calibration/equivalent_translated_{A,B}.cif)が
   新指紋で同一バケットに入る(dist_hash・n_atoms・site_typesが一致)ことを
   確認する。校正ペアCIFは enumerate_ledger.csv に存在しない(新規生成物)
   ため、fp_one()のkey全体ではなく、そのうちdist_hash/site_types/n_atoms
   の3成分(ledger非依存)を直接比較する。
3. 旧方式(置換前のdist_hash: 全対距離を1本に平坦化してソートしたmd5)の
   大バケット(>100構造)のうち、111 facetの274件バケット(旧rough group 207)
   を除いて最大のものを1つ選び、新指紋でどう分割されるかを確認したうえで、
   異なるサブバケット間の代表ペアを5組 sm_presets.dedup_prerelax 設定で
   SM.fit 検算する(過分割検査。1組でもTrueが出たら真の等価ペアを誤って
   分離した=過分割の兆候)。

実行環境: ssh nfsxx-in, conda activate mace-mh
  (source ${PROJECT_ROOT}/miniconda3/etc/profile.d/conda.sh && conda activate mace-mh)
  dedup.py / run.py と同一の本番env。統括機では実行しないこと(LESSONS D1、
  重い計算はnfsxx-inで)。

使い方: python 02_dedup/scripts/probe_peratom_fingerprint.py --config config/pipeline.yaml
"""
import sys
import random
import hashlib
import argparse
from pathlib import Path
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from ase.io import read as ase_read

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dedup import PROJECT_ROOT, load_config, list_cifs, load_ledger, join_ledger, fp_one
from site_type_recovery import recover_site_types


def old_dist_hash_one(path):
    """旧方式(置換前の dedup.py fp_one 相当): 全対距離を1本に平坦化してソートした
    ベクトルの md5。置換の前後比較のためにここで再現する(dedup.py 本体は変更後の
    per-atom 版のみを持つ)。"""
    a = ase_read(path)
    d = a.get_all_distances(mic=True)
    iu = np.triu_indices(len(a), 1)
    v = np.sort(np.round(d[iu], 2))
    return path, hashlib.md5(v.tobytes()).hexdigest()


def new_dist_hash_one(path):
    """新方式: dedup.py 現行 fp_one() の dist_hash 計算部分と同一ロジック
    (per-atom 距離プロファイル行列の md5)。"""
    a = ase_read(path)
    d = a.get_all_distances(mic=True)
    n = d.shape[0]
    m = np.sort(np.round(d + np.eye(n) * 1e9, 2), axis=1)[:, :-1]
    m = m[np.lexsort(m.T[::-1])]
    return path, hashlib.md5(np.ascontiguousarray(m).tobytes()).hexdigest()


def top10_buckets(ledger, nproc):
    """完遂条件2: 全facetの新指紋(dedup.py fp_one, multi-key込み)バケットを
    再構築し、サイズ降順で上位10個を抽出・表示する。"""
    all_sizes = []
    for facet in ["111", "100", "110"]:
        cifs = list_cifs(facet)
        joined = join_ledger(cifs, ledger, facet)
        with Pool(nproc) as pool:
            results = pool.map(fp_one, joined, chunksize=20)
        buckets = defaultdict(list)
        for p, key, n in results:
            if isinstance(key, str) and key.startswith("ERR:"):
                continue
            buckets[key].append(p)
        for members in buckets.values():
            all_sizes.append((len(members), facet))
    all_sizes.sort(key=lambda x: -x[0])
    print("=== サイズ上位10バケット(新指紋, multi-key込み, 全facet統合) ===")
    for size, facet in all_sizes[:10]:
        print(f"  size={size} facet={facet}")
    return all_sizes


def check_calibration_bucket(config):
    """完遂条件3: 校正equivalentペアが新指紋で同一バケットに入るか確認
    (dist_hash / site_types / n_atoms の3成分一致で判定、ledger非依存)。"""
    print("\n=== 校正equivalentペアの新指紋バケット一致確認 ===")
    pairs_cfg = config["sm_presets"]["calibration_pairs"]
    all_ok = True
    for path_a, path_b in pairs_cfg.get("equivalent", []):
        pa = PROJECT_ROOT / path_a
        pb = PROJECT_ROOT / path_b
        _, ha = new_dist_hash_one(pa)
        _, hb = new_dist_hash_one(pb)
        sa = recover_site_types(str(pa))
        sb = recover_site_types(str(pb))
        na = len(ase_read(pa))
        nb = len(ase_read(pb))
        same_bucket = (ha == hb) and (sa == sb) and (na == nb)
        status = "同一バケット" if same_bucket else "別バケット(異常、過分割の疑い)"
        print(f"  {path_a} vs {path_b}: dist_hash {'一致' if ha == hb else '不一致'}, "
              f"site_types {'一致' if sa == sb else '不一致'}({sa} vs {sb}), "
              f"n_atoms {'一致' if na == nb else '不一致'}({na} vs {nb}) -> {status}")
        if not same_bucket:
            all_ok = False
    return all_ok


def check_oversplit(config, ledger, nproc, target_facet="111", exclude_size=274):
    """完遂条件5: 旧distハッシュ(置換前)の大バケット(>100構造、274件を除く)の
    うち target_facet で最大のものを1つ選び、新指紋での分割を確認したうえで、
    異なるサブバケット間の代表ペアを5組 SM(dedup_prerelax設定)で検算する。"""
    print(f"\n=== 過分割検査: 旧distハッシュ大バケット({target_facet} facet, "
          f"{exclude_size}件を除く)を新指紋で検算 ===")
    cifs = list_cifs(target_facet)
    joined = join_ledger(cifs, ledger, target_facet)
    paths = [p for p, _row in joined]

    with Pool(nproc) as pool:
        old_results = pool.map(old_dist_hash_one, paths, chunksize=20)
    old_buckets = defaultdict(list)
    for p, h in old_results:
        old_buckets[h].append(p)

    candidates = [(len(m), h, m) for h, m in old_buckets.items() if len(m) != exclude_size]
    candidates.sort(key=lambda x: -x[0])
    if not candidates:
        print("  該当なし(指定サイズ以外の大バケットが存在しない)")
        return None
    size, old_hash, members = candidates[0]
    print(f"  選択: 旧バケット size={size} (旧dist_hash={old_hash[:12]}...)")

    with Pool(nproc) as pool:
        new_results = pool.map(new_dist_hash_one, members, chunksize=5)
    new_buckets = defaultdict(list)
    for p, h in new_results:
        new_buckets[h].append(p)
    print(f"  新指紋での分割: {len(new_buckets)} サブバケット, "
          f"サイズ分布(降順)={sorted([len(m) for m in new_buckets.values()], reverse=True)}")

    sub_keys = list(new_buckets.keys())
    reps = [new_buckets[k][0] for k in sub_keys]
    if len(reps) < 2:
        print("  サブバケットが1個のみのため過分割検査不可(そもそも分割されていない)")
        return None
    all_pairs = [(i, j) for i in range(len(reps)) for j in range(i + 1, len(reps))]
    random.seed(42)
    random.shuffle(all_pairs)
    sample_pairs = all_pairs[:5]
    print(f"  サブバケット間ペア候補={len(all_pairs)}組から5組を seed=42 で抽出")

    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm_cfg = config["sm_presets"]["dedup_prerelax"]
    SM = StructureMatcher(
        ltol=sm_cfg["ltol"], stol=sm_cfg["stol"], angle_tol=sm_cfg["angle_tol"],
        primitive_cell=False, scale=sm_cfg["scale"], attempt_supercell=False,
    )
    all_false = True
    for i, j in sample_pairs:
        pa, pb = reps[i], reps[j]
        sa = AseAtomsAdaptor.get_structure(ase_read(pa))
        sb = AseAtomsAdaptor.get_structure(ase_read(pb))
        fit = SM.fit(sa, sb)
        status = "PASS(非等価)" if not fit else "FAIL(過分割の疑い: SM.fit=True)"
        print(f"  sub[{i}]={pa}\n    vs sub[{j}]={pb}\n    SM.fit={fit} -> {status}")
        if fit:
            all_false = False
    return all_false


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument("--nproc", type=int, default=8)
    args = ap.parse_args()
    config = load_config(args.config)
    dedup_cfg = config.get("dedup", {})
    ledger_path = dedup_cfg.get("join_ledger_path", "01_enumerate/output/enumerate_ledger.csv")
    ledger = load_ledger(ledger_path)

    top10_buckets(ledger, args.nproc)
    calib_ok = check_calibration_bucket(config)
    oversplit_ok = check_oversplit(config, ledger, args.nproc, target_facet="111", exclude_size=274)

    print("\n=== まとめ ===")
    print(f"  校正equivalentペア同一バケット: {'OK' if calib_ok else 'NG(停止対象)'}")
    print(f"  過分割検査(5組すべてFalse期待): "
          f"{'OK' if oversplit_ok else 'NG(停止対象、過分割の疑い)' if oversplit_ok is False else '未実施'}")


if __name__ == "__main__":
    main()
