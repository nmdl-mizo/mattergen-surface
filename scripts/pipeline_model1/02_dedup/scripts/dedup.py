"""緩和前の対称等価重複を除く（型(a)幾何重複のみ、multi-key fingerprint + exact SM）。

G2 FAIL (Job 1691238, 2026-08-07): rough mode の距離集合ハッシュ単独では
vac2_ad2 内のホモメトリック衝突を分離できず、50サンプル中13件 false merge。
対応: Multi-key fingerprint (n_atoms, n_vac, n_ad, site_types, dist_hash) で
バケット化した上で、バケット内は常に pymatgen StructureMatcher による exact
判定を行う（rough単独運用は廃止）。

最終的な厳密 dedup（型(b)=緩和後に同一極小へ収束する重複）は post-relax stage で別途行う。

移植元: ${PROJECT_ROOT}/MatterGen_Pt_v2/01_make_structures/scripts/dedup_pre_relax.py
移植先: pt-surface-model-for-paper 02_dedup（Stage 2）
移植時の変更（docs/design/13_stage1_enumerate_stage2_dedup.md 準拠）:
- SM設定（--exact時に使用）を config["sm_presets"]["dedup_prerelax"] からyaml注入
- 入力ディレクトリを 01_enumerate/output/{facet}_sym, {facet}_asym の両方（sym+asym混合）に変更
- 入力CIFのソート順を決定論的に固定（sorted(glob(...)) で名前順、旧実装から継承しつつ facet 別に統合）
- 出力ディレクトリを 02_dedup/output/ に変更
- asym版（01b_make_structures_asym/scripts/dedup_pre_relax_asym.py）にあった num_atoms 列の
  明示記録を、sym/asym統合版のこのスクリプトにも追加

G2 FAIL対応時の変更（docs/design/04_stage2_dedup_multikey_v2.md 準拠）:
- fingerprint を multi-key 化: (n_atoms, n_vac, n_ad, site_types, dist_hash)
  - n_vac/n_ad は 01_enumerate/output/enumerate_ledger.csv から join
  - site_types は site_type_recovery.py で CIF 内の adatom コメントから復元
- --exact を削除（常に exact = SM 検算、rough単独運用を封じる）
- --fingerprint-only を追加（デバッグ・実測用、SMを通さずバケット結果のみ出力）
- --calibration を追加（既知等価/非等価ペアの SM 検算、yamlの sm_presets.calibration_pairs）
- バケット単位で Pool に SM 検算を投げる（バケット並列化）

使い方: python dedup.py --config <pipeline.yaml> <111|100|110|all> [--nproc N]
        [--fingerprint-only] [--calibration]
出力:   02_dedup/output/<facet>_groups.csv (facet,group_id,representative,member,num_atoms)
"""
import sys
import glob
import csv
import hashlib
import time
import argparse
from collections import defaultdict, Counter
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import yaml
from ase.io import read as ase_read

sys.path.insert(0, str(Path(__file__).resolve().parent))
from site_type_recovery import recover_site_types

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path):
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        sys.exit(f"ERROR: config not found: {path}")
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        sys.exit(f"ERROR: {path} did not parse to a mapping.")
    return config


def list_cifs(facet):
    """01_enumerate/output/{facet}_sym と {facet}_asym の両方(sym+asym混合)から
    CIFを集める。ソート順を決定論的に固定する（D3実装要件: 代表選択の順序依存を排除）。
    """
    base_sym = PROJECT_ROOT / "01_enumerate" / "output" / f"{facet}_sym"
    base_asym = PROJECT_ROOT / "01_enumerate" / "output" / f"{facet}_asym"
    cifs = []
    for base in (base_sym, base_asym):
        cifs.extend(glob.glob(f"{base}/**/cif/*.cif", recursive=True))
    return sorted(cifs)


def load_ledger(ledger_path):
    """01_enumerate/output/enumerate_ledger.csv を filename -> row dict にする。

    filename列 (basename) は40799行全体でユニーク(facet接頭辞込みのため)。
    """
    path = Path(ledger_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        sys.exit(f"ERROR: ledger not found: {path}")
    ledger = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ledger[row["filename"]] = row
    return ledger


def join_ledger(cifs, ledger, facet):
    """CIFパスのbasenameで台帳をjoinする。失敗許容0（サイレント欠落禁止）。

    Returns:
        list[(path, ledger_row)]
    """
    joined = []
    missing = []
    for p in cifs:
        name = Path(p).name
        row = ledger.get(name)
        if row is None:
            missing.append(p)
            continue
        joined.append((p, row))
    if missing:
        sys.exit(
            f"ERROR: ledger join failed for {len(missing)} CIFs in facet={facet} "
            f"(e.g. {missing[:5]})"
        )
    if len(joined) != len(cifs):
        sys.exit(
            f"ERROR: join count mismatch for facet={facet}: "
            f"list_cifs={len(cifs)} joined={len(joined)}"
        )
    return joined


def fp_one(args):
    """Multi-key fingerprint: (n_atoms, n_vac, n_ad, site_types, dist_hash)."""
    path, row = args
    try:
        a = ase_read(path)
        d = a.get_all_distances(mic=True)
        n = d.shape[0]
        # per-atom 距離プロファイル: 各原子の他原子への距離をソートして1行とし、
        # 行を辞書順ソートして正準化(原子ラベル順序に非依存)する。
        # 全対距離を1本のベクトルに平坦化する旧方式(dist_hash分離力不足)からの置換
        # (docs/reviews/2026-08-07_stage2-dedup-strategist-round2.md 論点3)。
        m = np.sort(np.round(d + np.eye(n) * 1e9, 2), axis=1)[:, :-1]
        m = m[np.lexsort(m.T[::-1])]
        dist_hash = hashlib.md5(np.ascontiguousarray(m).tobytes()).hexdigest()
        site_types = recover_site_types(path)
        n_atoms = len(a)
        key = (n_atoms, int(row["n_vac"]), int(row["n_ad"]), site_types, dist_hash)
        return path, key, n_atoms
    except Exception as e:
        return path, f"ERR:{e}", -1


def _sm_cluster_one_bucket(args):
    """1バケット分の greedy leader clustering (逐次、SM.fit)。

    バケット並列化の単位。単一構造バケットは呼び出し元で SM を通さず処理する
    (設計図1.5)。ここに渡されるのは members>=2 のバケットのみ。

    Args:
        args: (bucket_key, members, sm_cfg)

    Returns:
        (bucket_key, [(local_gid, rep, member), ...], n_clusters)
        local_gid は 0-origin、呼び出し元でオフセットを加算する。
    """
    bucket_key, members, sm_cfg = args
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.analysis.structure_matcher import StructureMatcher

    SM = StructureMatcher(
        ltol=sm_cfg["ltol"], stol=sm_cfg["stol"], angle_tol=sm_cfg["angle_tol"],
        primitive_cell=False, scale=sm_cfg["scale"], attempt_supercell=False,
    )
    clusters = []  # (pmg_structure, local_gid, rep_path)
    rows = []
    local_gid = 0
    for p in members:
        s = AseAtomsAdaptor.get_structure(ase_read(p))
        placed = False
        for rs, rgid, rpath in clusters:
            if SM.fit(rs, s):
                rows.append((rgid, rpath, p))
                placed = True
                break
        if not placed:
            clusters.append((s, local_gid, p))
            rows.append((local_gid, p, p))
            local_gid += 1
    return bucket_key, rows, local_gid


def dedup_facet(facet, nproc, sm_cfg, out_dir, ledger, fingerprint_only=False, bucket_parallel=True):
    cifs = list_cifs(facet)
    joined = join_ledger(cifs, ledger, facet)

    t0 = time.time()
    with Pool(nproc) as pool:
        results = pool.map(fp_one, joined, chunksize=20)
    t_fp = time.time() - t0

    buckets = defaultdict(list)
    natoms_of = {}
    errs = 0
    for p, key, n in results:
        if isinstance(key, str) and key.startswith("ERR:"):
            errs += 1
            continue
        buckets[key].append(p)
        natoms_of[p] = n

    if fingerprint_only:
        hist = Counter(len(m) for m in buckets.values())
        print(f"[{facet}] fingerprint-only: 元={len(cifs)} バケット数={len(buckets)}  "
              f"バケットサイズ分布={dict(sorted(hist.items()))}  err={errs}  "
              f"所要={t_fp:.1f}s(nproc={nproc})")
        return len(cifs), len(buckets)

    rows = []   # (group_id, rep, member)
    reps = []
    gid = 0

    singleton_keys = [k for k, m in buckets.items() if len(m) == 1]
    multi_keys = [k for k, m in buckets.items() if len(m) > 1]

    # 単一構造バケットは SM を通さず即返し（現行と同じ、設計図1.5）
    for k in singleton_keys:
        p = buckets[k][0]
        reps.append(p)
        rows.append((gid, p, p))
        gid += 1

    # 複数構造バケットはバケット単位で SM 検算（バケット並列化、設計図1.5）
    if multi_keys:
        tasks = [(k, buckets[k], sm_cfg) for k in multi_keys]
        if bucket_parallel and len(tasks) > 1:
            with Pool(nproc) as pool:
                bucket_results = pool.map(_sm_cluster_one_bucket, tasks, chunksize=1)
        else:
            bucket_results = [_sm_cluster_one_bucket(t) for t in tasks]
        for _bucket_key, local_rows, n_clusters in bucket_results:
            offset = gid
            for local_gid, rep_path, mem_path in local_rows:
                rows.append((local_gid + offset, rep_path, mem_path))
            reps.extend(sorted({r for _lg, r, _m in local_rows}))
            gid += n_clusters

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{facet}_groups.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["facet", "group_id", "representative", "member", "num_atoms"])
        for gid_, rep_, mem_ in rows:
            w.writerow([facet, gid_, rep_, mem_, natoms_of.get(rep_, -1)])
    t_total = time.time() - t0
    print(f"[{facet}] 元={len(cifs)} → ユニーク代表={len(reps)}  "
          f"削減={100*(1-len(reps)/max(1,len(cifs))):.1f}%  err={errs}  "
          f"所要={t_total:.1f}s(fp={t_fp:.1f}s, nproc={nproc}, mode=exact multi-key)")
    return len(cifs), len(reps)


def run_calibration(config):
    """既知等価/非等価ペアを SM で検算する（--calibration、設計図1.6）。

    Returns:
        True if all pairs behaved as expected, False otherwise.
    """
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.analysis.structure_matcher import StructureMatcher

    sm_cfg = config["sm_presets"]["dedup_prerelax"]
    SM = StructureMatcher(
        ltol=sm_cfg["ltol"], stol=sm_cfg["stol"], angle_tol=sm_cfg["angle_tol"],
        primitive_cell=False, scale=sm_cfg["scale"], attempt_supercell=False,
    )
    pairs_cfg = config["sm_presets"]["calibration_pairs"]
    ok = True

    for path_a, path_b in pairs_cfg.get("equivalent", []):
        pa = PROJECT_ROOT / path_a
        pb = PROJECT_ROOT / path_b
        sa = AseAtomsAdaptor.get_structure(ase_read(pa))
        sb = AseAtomsAdaptor.get_structure(ase_read(pb))
        fit = SM.fit(sa, sb)
        status = "PASS" if fit else "FAIL(expected equivalent, got SM.fit=False)"
        if not fit:
            ok = False
        print(f"[calibration][equivalent] {path_a} vs {path_b}: {status}", file=sys.stderr)

    for path_a, path_b in pairs_cfg.get("non_equivalent", []):
        pa = PROJECT_ROOT / path_a
        pb = PROJECT_ROOT / path_b
        sa = AseAtomsAdaptor.get_structure(ase_read(pa))
        sb = AseAtomsAdaptor.get_structure(ase_read(pb))
        fit = SM.fit(sa, sb)
        status = "PASS" if not fit else "FAIL(expected non-equivalent, got SM.fit=True; consider stol=0.05)"
        if fit:
            ok = False
        print(f"[calibration][non_equivalent] {path_a} vs {path_b}: {status}", file=sys.stderr)

    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="pipeline.yaml path")
    ap.add_argument("facet", choices=["111", "100", "110", "all"])
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--fingerprint-only", action="store_true",
                     help="SMを通さずfingerprintバケット結果のみ出力(デバッグ・実測用)")
    ap.add_argument("--calibration", action="store_true",
                     help="yamlの校正ペアをSMで検算して終了(本実行はしない)")
    args = ap.parse_args()

    config = load_config(args.config)

    if args.calibration:
        ok = run_calibration(config)
        sys.exit(0 if ok else 1)

    sm_cfg = config["sm_presets"]["dedup_prerelax"]
    dedup_cfg = config.get("dedup", {})
    ledger_path = dedup_cfg.get("join_ledger_path", "01_enumerate/output/enumerate_ledger.csv")
    bucket_parallel = dedup_cfg.get("bucket_parallel", True)
    out_dir = PROJECT_ROOT / "02_dedup" / "output"

    ledger = load_ledger(ledger_path)

    targets = ["111", "100", "110"] if args.facet == "all" else [args.facet]
    ti = to = 0
    for fc in targets:
        a, b = dedup_facet(
            fc, args.nproc, sm_cfg, out_dir, ledger,
            fingerprint_only=args.fingerprint_only,
            bucket_parallel=bucket_parallel,
        )
        ti += a; to += b
    if len(targets) > 1:
        label = "バケット数" if args.fingerprint_only else "ユニーク代表"
        print(f"\n合計: {ti} → {to} ({label})  削減={100*(1-to/max(1,ti)):.1f}%")
