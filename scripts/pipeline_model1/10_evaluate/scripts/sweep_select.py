#!/usr/bin/env python3
"""Stage 10d: 閾値掃引と DFT 候補選別（sweep_select.py）。

正本: docs/design/01_pipeline_redesign_strategy.md:514-541（§10）。
本モジュールはその実装であり、規則の再定義・言い換えはしない。

入力: condfollow.py の点構築ロジックを再利用（raw/postrelax の
      id/cond/facet/achieved/target/delta。uncond は除外済み）
      + 10_evaluate/stats/novelty_unique_prerelax_<gen_id>.csv（novel/unique）
      + 04_dataset/output/sigma_train.json（sigma_train_eV）

出力: 10_evaluate/stats/ontarget_sweep_<gen_id>.csv
      列: evalpoint, scope, scope_value, tol_eV, n, n_ontarget, rate, ci_low, ci_high
      （掃引は r2 でも変更なし。全構造で行う。フィルタは選別のみに掛かる）
      10_evaluate/stats/dft_candidates_<gen_id>.csv
      列: id, cond, facet, epa_target, epa_raw, delta_eV, novel, unique, n_atoms,
      cif_path, n_nonPt（n_nonPt は r2 追加。DFT候補は pure_pt フィルタ後なので
      全行 0 になるはずだが、G10-10(b) の直接検算用に列として持たせる）
      10_evaluate/stats/dft_selection_manifest_<gen_id>.json
      （filter_counts に pure_pt キーを追加。r2、設計図13 §12 r2-2）

r2改訂（2026-08-09、設計図13 §12 r2-2、§3-4点6）: Stage 8 全量実行で 2,944 構造中
23 構造（31 原子）に非 Pt 混入が判明したため、DFT候補 = pure_pt ∩ novel ∩ unique
∩ (|Delta|<=tol_select) とした（pure_pt を必須条件に追加）。本条項は Stage 10 を
一度も実行していない時点で事前登録されている（結果を見てから追加した規則ではない）。

実装者判断（委任報告に明記）:
- dft_candidates.csv に n_nonPt 列を追加した（末尾）。設計図13 §9-1 G10-10(b) の
  測定手順が「dft_candidates_<GEN>.csv の全行が n_nonPt==0」を awk で検算すると
  明記しており、これは dft_candidates.csv 自体に n_nonPt 列がある前提の記述
  （§3-4点8 の列挙にはこの列が無いため、G10-10(b) を文字通り実装するための
  最小限の追加。pure_pt フィルタにより値は常に0になるはずの自己検証用）。
- ontarget_sweep の scope は condfollow.py と同じ4種（overall/cond/facet/
  facet_cond）にした。設計図13 §9-1 G10-4 が「scopeが4種」と明記しており、
  §3-4 の「cond別×facet別」という記述をこの4種構成で満たすと解釈した。
- dft_candidates.csv の cif_path は Stage 9 再構成後 CIF
  （09_reconstruct/output/<gen_id>/<cond>/<id>_recon7L.cif）にした。選別基準
  (novel/unique/delta) は raw（Stage 7直後構造・Stage 8 raw EPA）で計算するが、
  Stage 11 のDFT検証が使う構造は「物理的に妥当な7層スラブ」であるべきで、
  Stage 9 再構成後の構造がそれにあたるため（設計図§3-4点6には cif_path の
  由来が明記されていない）。
- ナイフエッジ発火時のプラトー中心探索は、tol_select 近傍だけでなく sweep_grid_eV
  全域(60点)で候補数曲線を評価し、候補数が一定となる最長の連続区間（tol幅で比較）
  の中心を採用した（設計図は「プラトー中心」というアルゴリズムの詳細を規定して
  いないため、実装者判断。移動の有無・測定値は manifest に必ず記録する）。
- ロバストネス判定（設計図§3-4点4、G10-9）は本モジュールでは計算しない。
  設計図13 §9-1 G10-9 の「測定手順」列が
  「ontarget_sweep_<GEN>.csv から3点を抜き...spearmanr を算出」と、
  gates.py 側での直接算出を明記しているため、dft_selection_manifest.json
  （設計図§3-4点8で列挙されたキーのみ）には含めない。
"""
from __future__ import annotations

import csv
import datetime
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import condfollow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATS_DIR = PROJECT_ROOT / "10_evaluate" / "stats"


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1 + z * z / n
    center = phat + z * z / (2 * n)
    margin = z * ((phat * (1 - phat) / n + z * z / (4 * n * n)) ** 0.5)
    return ((center - margin) / denom, (center + margin) / denom)


def load_sigma_train_eV() -> float:
    path = PROJECT_ROOT / "04_dataset" / "output" / "sigma_train.json"
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Run Stage 4 first.")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "sigma_train_eV" not in data:
        sys.exit(f"ERROR: {path} missing 'sigma_train_eV' key.")
    return float(data["sigma_train_eV"])


def sweep_grid(config: dict[str, Any]) -> list[float]:
    g = config["evaluate"]["ontarget"]["sweep_grid_eV"]
    lo, hi, step = g["min"], g["max"], g["step"]
    n_points = round((hi - lo) / step) + 1
    return [round(lo + i * step, 6) for i in range(n_points)]


def _scope_groups(points: list[dict[str, Any]]) -> dict[tuple[str, str], list[float]]:
    """points -> {(scope, scope_value): [delta, ...]}（overall/cond/facet/facet_cond）。"""
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for p in points:
        groups[("overall", "overall")].append(p["delta"])
        groups[("cond", p["cond"])].append(p["delta"])
        if p["facet"]:
            groups[("facet", p["facet"])].append(p["delta"])
            groups[("facet_cond", f"{p['facet']}_{p['cond']}")].append(p["delta"])
    return groups


def build_sweep_rows(points: list[dict[str, Any]], evalpoint: str, tols: list[float]) -> list[dict[str, Any]]:
    groups = _scope_groups(points)
    rows: list[dict[str, Any]] = []
    for (scope, scope_value), deltas in sorted(groups.items()):
        n = len(deltas)
        for tol in tols:
            k = sum(1 for d in deltas if abs(d) <= tol)
            rate = k / n if n else None
            ci_low, ci_high = _wilson_ci(k, n)
            rows.append(
                {
                    "evalpoint": evalpoint,
                    "scope": scope,
                    "scope_value": scope_value,
                    "tol_eV": tol,
                    "n": n,
                    "n_ontarget": k,
                    "rate": rate,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
    return rows


def write_sweep_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    fieldnames = ["evalpoint", "scope", "scope_value", "tol_eV", "n", "n_ontarget", "rate", "ci_low", "ci_high"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_novelty_prerelax(gen_id: str) -> dict[tuple[str, str], dict[str, Any]]:
    path = STATS_DIR / f"novelty_unique_prerelax_{gen_id}.csv"
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Run --substage 10b first.")
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lookup[(r["id"], r["cond"])] = {
                "novel": r["novel"].strip().lower() == "true",
                "unique": r["unique"].strip().lower() == "true",
                "n_atoms": int(r["n_atoms"]),
            }
    return lookup


def build_dft_candidates(
    gen_id: str, tol_select: float
) -> tuple[list[dict[str, Any]], dict[str, int], list[tuple[str, str, float]]]:
    """DFT候補（pure_pt ∩ novel ∩ unique ∩ |Delta|<=tol_select、評価点raw）を構築する。

    r2改訂（設計図13 §12 r2-2、§3-4点6）: Stage 8 全量実行で 2,944 構造中 23 構造
    （31 原子）に非 Pt 混入が判明したため、`pure_pt`（n_nonPt==0）を必須条件に
    追加した。本条項は Stage 10 を一度も実行していない時点で事前登録されている。

    Returns:
        (candidates, filter_counts, pure_pt_novel_unique_deltas)
        pure_pt_novel_unique_deltas: (id, cond, delta) の全 pure_pt & novel & unique 行
        （tol_select 以外の tol でのナイフエッジ/プラトー再計算に使う）。
    """
    epa_raw_csv = PROJECT_ROOT / "08_epa_raw" / "output" / gen_id / "epa_raw.csv"
    if not epa_raw_csv.exists():
        sys.exit(f"ERROR: {epa_raw_csv} not found. Run Stage 8 first.")

    target_lookup = condfollow.load_target_lookup(gen_id)
    facet_lookup = condfollow.load_facet_lookup_from_recon(gen_id)
    novelty_lookup = load_novelty_prerelax(gen_id)
    recon_dir = PROJECT_ROOT / "09_reconstruct" / "output" / gen_id

    total = has_target = n_pure_pt = n_novel = n_novel_unique = n_within_tol = 0
    candidates: list[dict[str, Any]] = []
    pure_pt_novel_unique_deltas: list[tuple[str, str, float]] = []

    with open(epa_raw_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            total += 1
            key = (r["id"], r["cond"])
            if key not in target_lookup:
                sys.exit(f"ERROR: id={r['id']!r} cond={r['cond']!r} missing target lookup (epa_raw.csv).")
            target = target_lookup[key]
            if target is None:
                continue
            has_target += 1
            n_nonpt = int(r["n_nonPt"])
            if n_nonpt != 0:
                continue
            n_pure_pt += 1
            if key not in novelty_lookup:
                sys.exit(
                    f"ERROR: id={r['id']!r} cond={r['cond']!r} missing novelty_unique_prerelax entry."
                )
            nv = novelty_lookup[key]
            if not nv["novel"]:
                continue
            n_novel += 1
            if not nv["unique"]:
                continue
            n_novel_unique += 1

            achieved = float(r["EPA"])
            delta = achieved - target
            pure_pt_novel_unique_deltas.append((r["id"], r["cond"], delta))

            if abs(delta) > tol_select:
                continue
            n_within_tol += 1
            if key not in facet_lookup:
                sys.exit(f"ERROR: id={r['id']!r} cond={r['cond']!r} missing facet lookup.")
            facet = facet_lookup[key]
            recon_cif = recon_dir / r["cond"] / f"{r['id']}_recon7L.cif"
            candidates.append(
                {
                    "id": r["id"],
                    "cond": r["cond"],
                    "facet": facet,
                    "epa_target": target,
                    "epa_raw": achieved,
                    "delta_eV": delta,
                    "novel": True,
                    "unique": True,
                    "n_atoms": nv["n_atoms"],
                    "cif_path": str(recon_cif),
                    "n_nonPt": n_nonpt,  # ==0 always (pure_pt filter); r2追加、G10-10(b)の直接検算用
                }
            )

    filter_counts = {
        "total": total,
        "has_target": has_target,
        "pure_pt": n_pure_pt,
        "novel": n_novel,
        "novel_and_unique": n_novel_unique,
        "within_tol_select": n_within_tol,
    }
    return candidates, filter_counts, pure_pt_novel_unique_deltas


def write_candidates_csv(candidates: list[dict[str, Any]], out_path: Path) -> None:
    fieldnames = [
        "id", "cond", "facet", "epa_target", "epa_raw", "delta_eV", "novel", "unique",
        "n_atoms", "cif_path", "n_nonPt",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in candidates:
            w.writerow(r)


def knife_edge_and_plateau(
    config: dict[str, Any],
    tol_select: float,
    baseline_n: int,
    pure_pt_novel_unique_deltas: list[tuple[str, str, float]],
    tols_full_grid: list[float],
) -> dict[str, Any]:
    o_cfg = config["evaluate"]["ontarget"]
    tol_delta = o_cfg["knife_edge_tol_delta"]
    count_delta = o_cfg["knife_edge_count_delta"]

    deltas = [d for _id, _cond, d in pure_pt_novel_unique_deltas]

    def _count_at(tol: float) -> int:
        return sum(1 for d in deltas if abs(d) <= tol)

    tol_lo = tol_select * (1 - tol_delta)
    tol_hi = tol_select * (1 + tol_delta)
    n_lo = _count_at(tol_lo)
    n_hi = _count_at(tol_hi)

    if baseline_n == 0:
        rel_change = None
        triggered = False
    else:
        rel_change = max(abs(n_lo - baseline_n), abs(n_hi - baseline_n)) / baseline_n
        triggered = rel_change > count_delta

    plateau_center_eV = None
    if triggered:
        # 候補数曲線 n_candidates(tol) を sweep_grid_eV 全域で評価し、
        # 値が一定となる最長の連続区間(tol幅で比較)の中心を採用する。
        counts = [(tol, _count_at(tol)) for tol in tols_full_grid]
        best_start = best_end = 0
        i = 0
        while i < len(counts):
            j = i
            while j + 1 < len(counts) and counts[j + 1][1] == counts[i][1]:
                j += 1
            if (counts[j][0] - counts[i][0]) > (counts[best_end][0] - counts[best_start][0]):
                best_start, best_end = i, j
            i = j + 1
        plateau_center_eV = (counts[best_start][0] + counts[best_end][0]) / 2.0

    return {
        "triggered": triggered,
        "measurements": {
            "tol_select_eV": tol_select,
            "n_at_tol_select": baseline_n,
            "tol_lo_eV": tol_lo,
            "n_at_tol_lo": n_lo,
            "tol_hi_eV": tol_hi,
            "n_at_tol_hi": n_hi,
            "rel_change": rel_change,
            "count_delta_threshold": count_delta,
            "tol_delta_fraction": tol_delta,
        },
        "plateau_center_eV": plateau_center_eV,
    }


def run(config: dict[str, Any]) -> None:
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    STATS_DIR.mkdir(parents=True, exist_ok=True)
    sigma_train_eV = load_sigma_train_eV()
    lo_epa, hi_epa = condfollow.compute_epa_range()

    tols = sweep_grid(config)

    raw_points, _n_excl_raw = condfollow.build_points_raw(gen_id, lo_epa, hi_epa)
    post_points, _n_excl_post = condfollow.build_points_postrelax(gen_id, lo_epa, hi_epa)

    sweep_rows = build_sweep_rows(raw_points, "raw", tols) + build_sweep_rows(post_points, "postrelax", tols)
    write_sweep_csv(sweep_rows, STATS_DIR / f"ontarget_sweep_{gen_id}.csv")
    print(f"[10d] sweep rows: {len(sweep_rows)} (tol points={len(tols)})")

    # ロバストネス判定(G10-9)は gates.py が ontarget_sweep_<gen_id>.csv から
    # 直接算出する（設計図13 §9-1 G10-9 の測定手順どおり）。sweep_select.py 側
    # では計算しない（dft_selection_manifest のスキーマは設計図§3-4点8の
    # 列挙を厳守し、余分なキーを追加しない）。

    o_cfg = config["evaluate"]["ontarget"]
    tol_select_sigma = o_cfg["tol_select_sigma"]
    tol_select = tol_select_sigma * sigma_train_eV

    candidates, filter_counts, pure_pt_novel_unique_deltas = build_dft_candidates(gen_id, tol_select)
    write_candidates_csv(candidates, STATS_DIR / f"dft_candidates_{gen_id}.csv")
    print(f"[10d] dft candidates: {len(candidates)} filter_counts={filter_counts}")

    knife = knife_edge_and_plateau(config, tol_select, len(candidates), pure_pt_novel_unique_deltas, tols)

    manifest = {
        "sigma_train_eV": sigma_train_eV,
        "tol_select_sigma": tol_select_sigma,
        "tol_select_eV_registered": tol_select,
        "tol_select_eV_effective": knife["plateau_center_eV"] if knife["triggered"] else tol_select,
        "knife_edge_triggered": knife["triggered"],
        "knife_edge_measurements": knife["measurements"],
        "plateau_center_eV": knife["plateau_center_eV"],
        "filter_counts": filter_counts,
        "n_candidates": len(candidates),
        "gen_id": gen_id,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    manifest_path = STATS_DIR / f"dft_selection_manifest_{gen_id}.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[10d] manifest -> {manifest_path}")
