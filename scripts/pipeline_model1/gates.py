#!/usr/bin/env python3
"""Pipeline gate checker for pt-surface-model-for-paper.

Runs the gate-check function for a given stage, writes the result JSON
under gates/<stage>/gate_<timestamp>.json, and exits 0 if all checks
PASS, or 1 if any check FAILs.

Usage:
    python gates.py --stage 00_raw

Phase 1: all gate functions are stubs that always PASS. The real gate
logic (G0-G12, per design docs/design/01_pipeline_redesign_strategy.md
§9) is implemented alongside each stage's script transplant.

Design reference: docs/design/11_pipeline_foundation_design.md §4
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent


def load_config() -> dict[str, Any]:
    """Load config/pipeline.yaml as a dict.

    Raises:
        SystemExit: if the config file is missing or cannot be parsed.
    """
    config_path = PROJECT_ROOT / "config" / "pipeline.yaml"
    if not config_path.exists():
        sys.exit(f"ERROR: config not found: {config_path}")
    try:
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        sys.exit(f"ERROR: failed to parse {config_path}: {exc}")
    if not isinstance(config, dict):
        sys.exit(f"ERROR: {config_path} did not parse to a mapping.")
    return config


class GateResult:
    """Accumulates named PASS/FAIL checks for a single stage's gate run."""

    def __init__(self, stage: str, gen_id: str | None = None) -> None:
        self.stage = stage
        self.gen_id = gen_id
        self.checks: dict[str, dict[str, Any]] = {}
        self.timestamp = datetime.datetime.now().isoformat()

    def add(
        self,
        name: str,
        status: str,
        value: Any = None,
        threshold: Any = None,
        note: str | None = None,
    ) -> None:
        """Record one check result.

        Args:
            name: unique check name within this stage's gate run.
            status: "PASS" or "FAIL".
            value: measured value (optional, for the record).
            threshold: threshold/criterion used (optional, for the record).
            note: free-text note (optional).
        """
        if status not in ("PASS", "FAIL"):
            raise ValueError(f"status must be 'PASS' or 'FAIL', got {status!r}")
        self.checks[name] = {
            "status": status,
            "value": value,
            "threshold": threshold,
            "note": note,
        }

    def save(self) -> tuple[Path, str]:
        """Write the gate result JSON.

        Path is gates/<stage>/gate_<timestamp>_<gen_id>.json when gen_id is
        set (design docs/design/16_guidance40_ablation_rerun.md §2 P0), or
        gates/<stage>/gate_<timestamp>.json when gen_id is None.

        Returns:
            (path, overall) where overall is "PASS" or "FAIL".
        """
        gate_dir = PROJECT_ROOT / "gates" / self.stage
        gate_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        if self.gen_id:
            path = gate_dir / f"gate_{ts}_{self.gen_id}.json"
        else:
            path = gate_dir / f"gate_{ts}.json"
        data = {
            "stage": self.stage,
            "gen_id": self.gen_id,
            "timestamp": self.timestamp,
            "overall": "PASS" if self.passed else "FAIL",
            "checks": self.checks,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return path, data["overall"]

    @property
    def passed(self) -> bool:
        """True if every recorded check is PASS (vacuously True if empty)."""
        return all(c["status"] == "PASS" for c in self.checks.values())


# --- Gate functions -------------------------------------------------------
# Phase 1: stubs only. Real gate logic is implemented per stage during
# script transplant (see docs/design/02_script_transplant_ledger.md).


def gate_00_raw(config: dict[str, Any], result: GateResult) -> None:
    """G0: CIF hash match, bulk E/atom within +-1e-3 eV of legacy value,
    pristine reference slabs present for every configured facet.

    Design reference: docs/design/12_stage0_raw_materials.md.
    """
    output_dir = PROJECT_ROOT / "00_raw" / "output"

    # Check 1: bulk_epa.json existence.
    epa_path = output_dir / "bulk_epa.json"
    if not epa_path.exists():
        result.add("bulk_epa_exists", "FAIL", note="bulk_epa.json not found")
        return
    result.add("bulk_epa_exists", "PASS")
    with open(epa_path, encoding="utf-8") as f:
        epa_data = json.load(f)

    # Check 2: CIF sha256 matches the hash recorded at relaxation time.
    cif_path = PROJECT_ROOT / config["paths"]["raw_cif"]
    if not cif_path.exists():
        result.add("cif_hash", "FAIL", note=f"raw CIF not found: {cif_path}")
    else:
        actual_sha = hashlib.sha256(cif_path.read_bytes()).hexdigest()
        if actual_sha == epa_data.get("cif_sha256"):
            result.add("cif_hash", "PASS", value=actual_sha)
        else:
            result.add(
                "cif_hash",
                "FAIL",
                value=actual_sha,
                note=f"expected {epa_data.get('cif_sha256')}",
            )

    # Check 3: E/atom vs legacy value (03_dataset/mu_pt.txt, MatterGen_Pt_v2), +-1e-3 eV.
    OLD_EPA = -6.097387  # legacy mu_pt.txt value
    if "epa_eV" not in epa_data:
        result.add("bulk_epa_vs_legacy", "FAIL", note="epa_eV missing from bulk_epa.json")
    else:
        diff = abs(epa_data["epa_eV"] - OLD_EPA)
        result.add(
            "bulk_epa_vs_legacy",
            "PASS" if diff < 1e-3 else "FAIL",
            value=epa_data["epa_eV"],
            threshold=f"{OLD_EPA} +- 1e-3",
            note=f"diff={diff:.6f}",
        )

    # Check 4: pristine reference slab exists for every configured facet,
    # and has exactly 63 atoms (3x3x1 supercell of the 1x1 base CIF,
    # trimmed to n_layers=7; see docs/design/02_script_transplant_ledger.md).
    EXPECTED_PRISTINE_NATOM = 63
    for facet in config["enumerate"]["facets"]:
        p = output_dir / f"pristine_{facet}.cif"
        if not p.exists():
            result.add(f"pristine_{facet}_exists", "FAIL")
            result.add(f"pristine_{facet}_natom", "FAIL", note="cif missing")
            continue
        result.add(f"pristine_{facet}_exists", "PASS")
        try:
            from pymatgen.core import Structure

            natom = len(Structure.from_file(str(p)))
        except Exception as exc:  # pragma: no cover - defensive
            result.add(f"pristine_{facet}_natom", "FAIL", note=f"failed to parse cif: {exc}")
            continue
        result.add(
            f"pristine_{facet}_natom",
            "PASS" if natom == EXPECTED_PRISTINE_NATOM else "FAIL",
            value=natom,
            threshold=EXPECTED_PRISTINE_NATOM,
        )


def gate_01_enumerate(config: dict[str, Any], result: GateResult) -> None:
    """G1: 6 facet x mode subdirs populated / N atoms in [61,65] / filename
    dedup / min pairwise distance > 1.5A (50-file sample).

    Design reference: docs/design/13_stage1_enumerate_stage2_dedup.md
    (Stage 1, ゲートG1実装).
    """
    import csv
    import random

    output_dir = PROJECT_ROOT / "01_enumerate" / "output"

    # Check 1: 6 subdirectories (facet x mode) exist and contain CIFs
    # (CIFs are written under <facet_mode>/<base_stem>/structure/**/cif/,
    # not directly under <facet_mode>/, so this recurses).
    for facet in config["enumerate"]["facets"]:
        for mode in ["sym", "asym"]:
            d = output_dir / f"{facet}_{mode}"
            n_cifs = len(list(d.glob("**/*.cif"))) if d.exists() else 0
            result.add(f"{facet}_{mode}_exists", "PASS" if n_cifs > 0 else "FAIL", value=n_cifs)

    # Checks 2-4 rely on the merged enumeration ledger CSV
    # (01_enumerate/output/enumerate_ledger.csv, written by 01_enumerate/scripts/run.py).
    ledger_path = output_dir / "enumerate_ledger.csv"
    if not ledger_path.exists():
        result.add("ledger_exists", "FAIL", note=f"{ledger_path} not found")
        return
    result.add("ledger_exists", "PASS")

    with open(ledger_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        result.add("ledger_nonempty", "FAIL", note="ledger CSV has 0 rows")
        return
    result.add("ledger_nonempty", "PASS", value=len(rows))

    # Check 2: N atoms in [61, 65] for every row.
    n_atom_fail = [r["filename"] for r in rows if not (61 <= int(r["n_atoms"]) <= 65)]
    result.add(
        "natom_in_61_65",
        "PASS" if not n_atom_fail else "FAIL",
        value=len(n_atom_fail),
        threshold="[61,65]",
        note=None if not n_atom_fail else f"e.g. {n_atom_fail[:5]}",
    )

    # Check 3: filename duplication == 0.
    filenames = [r["filename"] for r in rows]
    n_dupes = len(filenames) - len(set(filenames))
    result.add("filename_dedup", "PASS" if n_dupes == 0 else "FAIL", value=n_dupes, threshold=0)

    # Check 4: min pairwise atomic distance > 1.5A on a random 50-file sample.
    try:
        from pymatgen.core import Structure
    except ImportError:
        result.add("min_distance_sample", "FAIL", note="pymatgen not importable")
        return

    rng = random.Random(config.get("meta", {}).get("base_seed", 42))
    sample_rows = rng.sample(rows, min(50, len(rows)))

    min_dist_fail = []
    min_dist_seen = 0
    for r in sample_rows:
        matches = list(output_dir.glob(f"{r['facet']}_{r['mode']}/**/{r['filename']}"))
        if not matches:
            min_dist_fail.append(f"{r['filename']} (not found on disk)")
            continue
        try:
            struct = Structure.from_file(str(matches[0]))
            dist_matrix = struct.distance_matrix
            import numpy as np

            n = dist_matrix.shape[0]
            off_diag = dist_matrix[~np.eye(n, dtype=bool)]
            min_dist = float(off_diag.min()) if off_diag.size else float("inf")
        except Exception as exc:  # pragma: no cover - defensive
            min_dist_fail.append(f"{r['filename']} (error: {exc})")
            continue
        min_dist_seen += 1
        if min_dist <= 1.5:
            min_dist_fail.append(f"{r['filename']} ({min_dist:.3f} A)")

    result.add(
        "min_distance_sample",
        "PASS" if not min_dist_fail else "FAIL",
        value=f"{min_dist_seen}/{len(sample_rows)} checked",
        threshold="> 1.5 A",
        note=None if not min_dist_fail else f"violations: {min_dist_fail[:5]}",
    )


def gate_02_dedup(config: dict[str, Any], result: GateResult) -> None:
    """G2 (三層構成): 層1 回帰ガード(現行11 checks) + 層2 校正ペア +
    層3.1 敵対的200ペア + 層3.2 同クラス内ランダム100ペア。

    G2 FAIL (Job 1691238, 50サンプル中13件false merge) を受けて、rough
    distハッシュ単独では検知できなかったホモメトリック衝突を、校正ペア・
    敵対的サンプル・同クラスサンプルの3層で追加検証する。

    overall = PASS if all([
        層1 (回帰ガード全PASS),
        層2 (校正ペアPASS),
        層3.1 (敵対的 false split <= 2, FLAGはPASS扱い),
        層3.2 (同クラスランダム 0 false split),
    ]) else FAIL

    Design reference: docs/design/04_stage2_dedup_multikey_v2.md §2
    (旧: docs/design/13_stage1_enumerate_stage2_dedup.md のG2実装を三層化).
    """
    import csv
    import random

    output_dir = PROJECT_ROOT / "02_dedup" / "output"

    facets = [str(f) for f in config["enumerate"]["facets"]]
    all_rows: list[dict[str, Any]] = []

    # --- 層1: 回帰ガード(現行11 checks、変更なし) -------------------------
    for facet in facets:
        csv_path = output_dir / f"{facet}_groups.csv"
        if not csv_path.exists():
            result.add(f"{facet}_groups_csv_exists", "FAIL", note=f"{csv_path} not found")
            continue
        result.add(f"{facet}_groups_csv_exists", "PASS")
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        all_rows.extend(rows)

        # Check 1: representative count recorded (distinct representative
        # paths within this facet's CSV).
        reps = {r["representative"] for r in rows}
        result.add(f"{facet}_representative_count", "PASS", value=len(reps))

        # Check 2: every group_id maps to exactly one representative
        # (internal integrity of the group table).
        rep_by_gid: dict[str, set[str]] = {}
        for r in rows:
            rep_by_gid.setdefault(r["group_id"], set()).add(r["representative"])
        bad_gids = [gid for gid, reps_ in rep_by_gid.items() if len(reps_) != 1]
        result.add(
            f"{facet}_group_id_unique",
            "PASS" if not bad_gids else "FAIL",
            value=len(bad_gids),
            threshold=0,
            note=None if not bad_gids else f"e.g. {bad_gids[:5]}",
        )

    if not all_rows:
        result.add("groups_nonempty", "FAIL", note="no group CSV rows found across facets")
        return
    result.add("groups_nonempty", "PASS", value=len(all_rows))

    try:
        from pymatgen.io.ase import AseAtomsAdaptor
        from pymatgen.analysis.structure_matcher import StructureMatcher
        from ase.io import read as ase_read
    except ImportError as exc:
        result.add("sm_false_merge_sample", "FAIL", note=f"import failed: {exc}")
        return

    sm_cfg = config["sm_presets"]["dedup_prerelax"]
    SM = StructureMatcher(
        ltol=sm_cfg["ltol"], stol=sm_cfg["stol"], angle_tol=sm_cfg["angle_tol"],
        primitive_cell=False, scale=sm_cfg["scale"], attempt_supercell=False,
    )

    # Check 3 (層1の一部): random 50-pair SM spot check for false merges.
    # Sample pairs of members that were merged into the *same* group and
    # verify with a strict StructureMatcher (sm_presets.dedup_prerelax) that
    # they really are equivalent (a false merge means SM.fit() would return
    # False). Post-multikey-redesign this should self-evidently PASS; kept
    # as a regression guard against exact-mode regressions.
    merge_pairs = [
        (r["representative"], r["member"]) for r in all_rows if r["representative"] != r["member"]
    ]

    base_seed = config.get("meta", {}).get("base_seed", 42)
    rng = random.Random(base_seed)
    sample_pairs = rng.sample(merge_pairs, min(50, len(merge_pairs)))

    false_merges = []
    checked = 0
    for rep_path, mem_path in sample_pairs:
        try:
            s_rep = AseAtomsAdaptor.get_structure(ase_read(rep_path))
            s_mem = AseAtomsAdaptor.get_structure(ase_read(mem_path))
        except Exception as exc:  # pragma: no cover - defensive
            false_merges.append(f"{mem_path} (read error: {exc})")
            continue
        checked += 1
        if not SM.fit(s_rep, s_mem):
            false_merges.append(mem_path)

    result.add(
        "sm_false_merge_sample",
        "PASS" if not false_merges else "FAIL",
        value=f"{checked}/{len(sample_pairs)} pairs checked, {len(false_merges)} false merges",
        threshold="0 false merges",
        note=None if not false_merges else f"e.g. {false_merges[:5]}",
    )

    # --- 層2: 校正ペア(既知等価/非等価、yaml sm_presets.calibration_pairs) --
    _gate_02_calibration_pairs(config, result, SM, AseAtomsAdaptor, ase_read)

    # --- 層3.1 / 層3.2: 敵対的200ペア・同クラス内ランダム100ペア -----------
    _gate_02_adversarial_and_same_class(
        config, result, all_rows, SM, AseAtomsAdaptor, ase_read, base_seed
    )


def _gate_02_calibration_pairs(config, result, SM, AseAtomsAdaptor, ase_read) -> None:
    """層2: yaml sm_presets.calibration_pairs の既知等価/非等価ペアをSM検算する。"""
    pairs_cfg = (config.get("sm_presets", {}) or {}).get("calibration_pairs")
    if not pairs_cfg:
        result.add("calibration_pairs_configured", "FAIL", note="sm_presets.calibration_pairs missing")
        return
    result.add("calibration_pairs_configured", "PASS")

    equiv_pairs = pairs_cfg.get("equivalent", [])
    non_equiv_pairs = pairs_cfg.get("non_equivalent", [])

    equiv_fail = []
    for path_a, path_b in equiv_pairs:
        pa, pb = PROJECT_ROOT / path_a, PROJECT_ROOT / path_b
        try:
            sa = AseAtomsAdaptor.get_structure(ase_read(pa))
            sb = AseAtomsAdaptor.get_structure(ase_read(pb))
            fit = SM.fit(sa, sb)
        except Exception as exc:  # pragma: no cover - defensive
            equiv_fail.append(f"{path_a} vs {path_b} (error: {exc})")
            continue
        if not fit:
            equiv_fail.append(f"{path_a} vs {path_b} (SM.fit=False, expected True)")
    result.add(
        "calibration_equivalent",
        "PASS" if not equiv_fail else "FAIL",
        value=f"{len(equiv_pairs) - len(equiv_fail)}/{len(equiv_pairs)} passed",
        threshold="all equivalent pairs SM.fit=True",
        note=None if not equiv_fail else f"{equiv_fail[:5]}",
    )

    non_equiv_fail = []
    for path_a, path_b in non_equiv_pairs:
        pa, pb = PROJECT_ROOT / path_a, PROJECT_ROOT / path_b
        try:
            sa = AseAtomsAdaptor.get_structure(ase_read(pa))
            sb = AseAtomsAdaptor.get_structure(ase_read(pb))
            fit = SM.fit(sa, sb)
        except Exception as exc:  # pragma: no cover - defensive
            non_equiv_fail.append(f"{path_a} vs {path_b} (error: {exc})")
            continue
        if fit:
            non_equiv_fail.append(f"{path_a} vs {path_b} (SM.fit=True, expected False)")
    result.add(
        "calibration_non_equivalent",
        "PASS" if not non_equiv_fail else "FAIL",
        value=f"{len(non_equiv_pairs) - len(non_equiv_fail)}/{len(non_equiv_pairs)} passed",
        threshold="all non-equivalent pairs SM.fit=False",
        note=None if not non_equiv_fail
        else f"{non_equiv_fail[:5]} -- consider lowering sm_presets.dedup_prerelax.stol to 0.05",
    )


def _gate_02_adversarial_and_same_class(
    config, result, all_rows, SM, AseAtomsAdaptor, ase_read, base_seed
) -> None:
    """層3.1 (敵対的200ペア) と 層3.2 (同クラス内ランダム100ペア)。

    代表構造の multi-key fingerprint (dedup.py の fp_one 相当) を再計算し、
    (facet, n_vac, n_ad) ラベルと sorted_rounded_dist ベクトルを得る。

    実装上の判断(設計図§2.2は固定長ベクトル前提の記述だが、facet内でも
    n_vac/n_ad違いでn_atomsが異なりL∞距離が定義できないペアがあるため、
    n_atomsが一致する代表同士でのみpairwise L∞距離を計算する。n_atoms不一致は
    そもそも構造として別物であり、false split検出の対象外として扱って良い)。
    """
    import sys as _sys
    import random as _random
    from collections import defaultdict

    import numpy as np

    scripts_dir = PROJECT_ROOT / "02_dedup" / "scripts"
    if str(scripts_dir) not in _sys.path:
        _sys.path.insert(0, str(scripts_dir))
    try:
        from dedup import load_ledger, fp_one  # noqa: E402
    except ImportError as exc:
        result.add("adversarial_false_split_200", "FAIL", note=f"dedup.py import failed: {exc}")
        result.add("same_class_random_split_100", "FAIL", note=f"dedup.py import failed: {exc}")
        return

    dedup_cfg = config.get("dedup", {}) or {}
    ledger_path = dedup_cfg.get("join_ledger_path", "01_enumerate/output/enumerate_ledger.csv")
    adversarial_n = dedup_cfg.get("adversarial_sample_size", 200)
    same_class_n = dedup_cfg.get("same_class_random_sample_size", 100)
    same_class_seed = dedup_cfg.get("same_class_random_seed", 42)

    ledger = load_ledger(ledger_path)

    # Only representatives (distinct group leaders across all facets).
    rep_paths = sorted({r["representative"] for r in all_rows})
    rep_rows = []
    for p in rep_paths:
        row = ledger.get(Path(p).name)
        if row is None:
            continue
        rep_rows.append((p, row))

    fps = [fp_one(rr) for rr in rep_rows]
    rep_info = {}  # path -> (n_atoms, class_key, dist_vector)
    for p, key, n in fps:
        if isinstance(key, str):
            continue
        n_atoms, n_vac, n_ad, _site_types, _dist_hash = key
        row = ledger[Path(p).name]
        a = ase_read(p)
        d = a.get_all_distances(mic=True)
        iu = np.triu_indices(len(a), 1)
        v = np.sort(np.round(d[iu], 2))
        rep_info[p] = {
            "n_atoms": n_atoms,
            "class_key": (row["facet"], n_vac, n_ad),
            "dist_vec": v,
        }

    # --- 層3.1: 敵対的 false split (異グループ間、L∞ノルム最近傍上位200) ---
    by_natoms: dict[int, list[str]] = defaultdict(list)
    for p, info in rep_info.items():
        by_natoms[info["n_atoms"]].append(p)

    candidate_dists = []  # (linf_dist, path_a, path_b)
    for n_atoms, paths in by_natoms.items():
        if len(paths) < 2:
            continue
        paths = sorted(paths)
        vecs = np.stack([rep_info[p]["dist_vec"] for p in paths])
        # pairwise L-inf distance via broadcasting, vectorized pair
        # enumeration with triu_indices (paths count per n_atoms bucket is
        # at most a few hundred, so the O(n^2) distance matrix stays well
        # within memory; numpy handles the upper-triangle extraction).
        diff = np.abs(vecs[:, None, :] - vecs[None, :, :]).max(axis=2)
        iu_i, iu_j = np.triu_indices(len(paths), 1)
        for i, j, dist in zip(iu_i.tolist(), iu_j.tolist(), diff[iu_i, iu_j].tolist()):
            candidate_dists.append((dist, paths[i], paths[j]))

    candidate_dists.sort(key=lambda t: t[0])
    top_pairs = candidate_dists[:adversarial_n]

    adversarial_false_splits = []
    for _dist, pa, pb in top_pairs:
        sa = AseAtomsAdaptor.get_structure(ase_read(pa))
        sb = AseAtomsAdaptor.get_structure(ase_read(pb))
        if SM.fit(sa, sb):
            adversarial_false_splits.append((pa, pb))

    n_flag = len(adversarial_false_splits)
    if n_flag == 0:
        status = "PASS"
        note = None
    elif n_flag <= 2:
        status = "PASS"
        note = f"FLAG={n_flag} pairs (manual review recommended): {adversarial_false_splits[:5]}"
    else:
        status = "FAIL"
        note = f"{adversarial_false_splits[:5]}"
    result.add(
        "adversarial_false_split_200",
        status,
        value=f"{len(top_pairs)} pairs checked, {n_flag} SM.fit=True (false split)",
        threshold="0 PASS / 1-2 FLAG(PASS) / 3+ FAIL",
        note=note,
    )

    # --- 層3.2: 同クラス内ランダムサンプル -----------------------------------
    by_class: dict[tuple, list[str]] = defaultdict(list)
    for p, info in rep_info.items():
        by_class[info["class_key"]].append(p)

    same_class_pairs = []
    for class_key, paths in by_class.items():
        if len(paths) < 2:
            continue
        paths = sorted(paths)
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                same_class_pairs.append((paths[i], paths[j]))

    rng = _random.Random(same_class_seed)
    sample = rng.sample(same_class_pairs, min(same_class_n, len(same_class_pairs)))

    same_class_false_splits = []
    for pa, pb in sample:
        sa = AseAtomsAdaptor.get_structure(ase_read(pa))
        sb = AseAtomsAdaptor.get_structure(ase_read(pb))
        if SM.fit(sa, sb):
            same_class_false_splits.append((pa, pb))

    result.add(
        "same_class_random_split_100",
        "PASS" if not same_class_false_splits else "FAIL",
        value=f"{len(sample)} pairs checked, {len(same_class_false_splits)} SM.fit=True (false split)",
        threshold="0 false splits",
        note=None if not same_class_false_splits else f"{same_class_false_splits[:5]}",
    )


def gate_03_relax(config: dict[str, Any], result: GateResult) -> None:
    """G3: convergence rate >= 95% / nonconverged isolation into
    03_relax/output/nonconverged/ / cell_drift < 1e-6 for converged rows /
    converged CIF count recorded.

    Design reference: docs/design/01_pipeline_redesign_strategy.md §3 Stage 3, §9 G3.
    """
    import csv

    stage_dir = PROJECT_ROOT / "03_relax" / "output"
    summary_path = stage_dir / "relax_summary.csv"
    conv_dir = stage_dir / "converged"
    nonconv_dir = stage_dir / "nonconverged"

    if not summary_path.exists():
        result.add("summary_exists", "FAIL", note=f"{summary_path} not found")
        return
    result.add("summary_exists", "PASS")

    with open(summary_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        result.add("summary_nonempty", "FAIL", note="relax_summary.csv has 0 rows")
        return
    result.add("summary_nonempty", "PASS", value=len(rows))

    # Rows with converged in {"True","False"} are well-formed attempts;
    # error rows (converged starts with "ERR:") are counted separately.
    ok_rows = [r for r in rows if r["converged"] in ("True", "False")]
    err_rows = [r for r in rows if r["converged"] not in ("True", "False")]
    converged_rows = [r for r in ok_rows if r["converged"] == "True"]
    nonconverged_rows = [r for r in ok_rows if r["converged"] == "False"]

    # Check 1: convergence rate >= 95% (over all attempts, errors counted
    # as non-converged in the denominator).
    n_total = len(rows)
    n_conv = len(converged_rows)
    conv_rate = n_conv / n_total if n_total else 0.0
    result.add(
        "convergence_rate",
        "PASS" if conv_rate >= 0.95 else "FAIL",
        value=round(conv_rate, 4),
        threshold=">=0.95",
        note=f"{n_conv}/{n_total} converged, {len(err_rows)} errors",
    )

    # Check 2: cell_drift < 1e-6 for every converged row.
    drift_fail = []
    for r in converged_rows:
        try:
            drift = float(r["cell_drift_A"])
        except (ValueError, TypeError):
            drift_fail.append(r.get("relaxed_cif", "?"))
            continue
        if drift >= 1e-6:
            drift_fail.append(f"{r.get('relaxed_cif', '?')} (drift={drift:.2e})")
    result.add(
        "cell_drift",
        "PASS" if not drift_fail else "FAIL",
        value=len(drift_fail),
        threshold="< 1e-6 A for all converged rows",
        note=None if not drift_fail else f"e.g. {drift_fail[:5]}",
    )

    # Check 3: nonconverged structures physically isolated into
    # nonconverged/, converged structures into converged/ (W4).
    conv_cifs = set(p.name for p in conv_dir.glob("*.cif")) if conv_dir.exists() else set()
    nonconv_cifs = set(p.name for p in nonconv_dir.glob("*.cif")) if nonconv_dir.exists() else set()

    misplaced = []
    for r in converged_rows:
        name = Path(r["relaxed_cif"]).name
        if name not in conv_cifs:
            misplaced.append(f"converged-but-missing-from-converged-dir: {name}")
    for r in nonconverged_rows:
        name = Path(r["relaxed_cif"]).name
        if name not in nonconv_cifs:
            misplaced.append(f"nonconverged-but-missing-from-nonconverged-dir: {name}")
    # Cross-contamination: a converged-dir file that summary marks nonconverged, or vice versa.
    cross_contam = (conv_cifs & {Path(r["relaxed_cif"]).name for r in nonconverged_rows}) | (
        nonconv_cifs & {Path(r["relaxed_cif"]).name for r in converged_rows}
    )
    isolation_fail = misplaced + [f"cross-contamination: {n}" for n in cross_contam]
    result.add(
        "nonconverged_isolation",
        "PASS" if not isolation_fail else "FAIL",
        value=len(isolation_fail),
        threshold=0,
        note=None if not isolation_fail else f"e.g. {isolation_fail[:5]}",
    )

    # Check 4: converged/ CIF count recorded.
    result.add("converged_cif_count", "PASS", value=len(conv_cifs))
    result.add("nonconverged_cif_count", "PASS", value=len(nonconv_cifs))


def gate_04_dataset(config: dict[str, Any], result: GateResult) -> None:
    """G4: split cross-duplication (sample SM check) == 0 / facet counts > 0 /
    EPA distribution within legacy band +-0.05 eV (tripwire) / surface-label
    diff against the legacy fixed z-rank9 rule recorded / sigma_train.json exists.

    Design reference: docs/design/01_pipeline_redesign_strategy.md §3 Stage 4, §9 G4.
    """
    import csv
    import json
    import random

    out_dir = PROJECT_ROOT / "04_dataset" / "output"
    dataset_csv = out_dir / "dataset.csv"
    sigma_path = out_dir / "sigma_train.json"

    if not dataset_csv.exists():
        result.add("dataset_csv_exists", "FAIL", note=f"{dataset_csv} not found")
        return
    result.add("dataset_csv_exists", "PASS")

    with open(dataset_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        result.add("dataset_nonempty", "FAIL", note="dataset.csv has 0 rows")
        return
    result.add("dataset_nonempty", "PASS", value=len(rows))

    # Check: sigma_train.json exists.
    result.add("sigma_train_exists", "PASS" if sigma_path.exists() else "FAIL")

    # Check: facet-level counts > 0 for every configured facet.
    facets = [str(f) for f in config["enumerate"]["facets"]]
    facet_counts = {fac: sum(1 for r in rows if r["facet"] == fac) for fac in facets}
    zero_facets = [fac for fac, n in facet_counts.items() if n == 0]
    result.add(
        "facet_counts_positive",
        "PASS" if not zero_facets else "FAIL",
        value=facet_counts,
        threshold="> 0 for all facets",
        note=None if not zero_facets else f"zero-count facets: {zero_facets}",
    )

    # Check: split cross-duplication == 0. Full pairwise SM across splits is
    # expensive; sample up to 50 cross-split pairs and StructureMatcher-check
    # them with sm_presets.novelty (design §9 "サンプル検査でも可").
    by_split: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    for r in rows:
        by_split.setdefault(r["split"], []).append(r)

    try:
        from pymatgen.analysis.structure_matcher import StructureMatcher
        from pymatgen.core import Structure

        sm_cfg = config["sm_presets"]["novelty"]
        SM = StructureMatcher(
            ltol=sm_cfg["ltol"], stol=sm_cfg["stol"], angle_tol=sm_cfg["angle_tol"],
            primitive_cell=False, scale=sm_cfg["scale"], attempt_supercell=False,
        )

        split_names = list(by_split.keys())
        cross_pairs = []
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                a_rows, b_rows = by_split[split_names[i]], by_split[split_names[j]]
                for a in a_rows:
                    for b in b_rows:
                        cross_pairs.append((a, b))

        rng = random.Random(config.get("meta", {}).get("base_seed", 42))
        sample_pairs = rng.sample(cross_pairs, min(50, len(cross_pairs))) if cross_pairs else []

        dupes = []
        checked = 0
        for a, b in sample_pairs:
            try:
                sa = Structure.from_file(a["cut_cif"])
                sb = Structure.from_file(b["cut_cif"])
            except Exception as exc:  # pragma: no cover - defensive
                dupes.append(f"{a['material_id']}/{b['material_id']} (read error: {exc})")
                continue
            checked += 1
            if SM.fit(sa, sb):
                dupes.append(f"{a['material_id']} ~ {b['material_id']}")

        result.add(
            "split_cross_duplication_sample",
            "PASS" if not dupes else "FAIL",
            value=f"{checked}/{len(sample_pairs)} pairs checked, {len(dupes)} duplicates",
            threshold="0 duplicates (sampled up to 50 cross-split pairs)",
            note=None if not dupes else f"e.g. {dupes[:5]}",
        )
    except ImportError as exc:
        result.add("split_cross_duplication_sample", "FAIL", note=f"import failed: {exc}")

    # Check: EPA distribution within legacy band +-0.05 eV per facet (tripwire).
    LEGACY_EPA_BAND = {"111": -5.29, "100": -5.07, "110": -4.78}
    epa_by_facet: dict[str, list[float]] = {}
    for r in rows:
        epa_by_facet.setdefault(r["facet"], []).append(float(r["epa_eV"]))
    band_fail = {}
    for fac, legacy_val in LEGACY_EPA_BAND.items():
        vals = epa_by_facet.get(fac)
        if not vals:
            continue
        mean_epa = sum(vals) / len(vals)
        diff = abs(mean_epa - legacy_val)
        if diff > 0.05:
            band_fail[fac] = {"mean_epa": mean_epa, "legacy": legacy_val, "diff": diff}
    result.add(
        "epa_band_tripwire",
        "PASS" if not band_fail else "FAIL",
        value={fac: round(sum(v) / len(v), 4) for fac, v in epa_by_facet.items()},
        threshold="legacy +-0.05 eV",
        note=None if not band_fail else f"out-of-band: {band_fail}",
    )

    # Check: surface label geometric invariants (S1-S3). Cross-check the
    # `surface` column against the Cartesian z coordinates read from the
    # same cut_cif used to generate the label (design §2-6/§2-5).
    # Design reference: docs/design/06_g4_surface_label_gate.md §3-2.
    from collections import Counter

    from pymatgen.core import Structure

    bulk_n = config["dataset"]["surface_bulk_layer_atoms"]  # no .get(): fail loud on missing key

    per_struct = []
    for r in rows:
        surf = json.loads(r["surface"])
        st = Structure.from_file(r["cut_cif"])
        if len(st) != len(surf):
            raise ValueError(
                f"{r['material_id']}: surface list length {len(surf)} != N {len(st)}"
            )
        z = [site.coords[2] for site in st]
        per_struct.append({
            "mid": r["material_id"],
            "n": len(st),
            "n_true": sum(surf),
            "z_false_max": max([zz for zz, s in zip(z, surf) if not s], default=None),
            "z_true_min": min([zz for zz, s in zip(z, surf) if s], default=None),
        })

    # S1: bulk-layer atoms (surface=False) must all sit below every
    # surface-layer atom (surface=True) in Cartesian z.
    viol = [
        p["mid"] for p in per_struct
        if p["z_false_max"] is None or p["z_true_min"] is None
        or not (p["z_false_max"] < p["z_true_min"])
    ]
    result.add(
        "surface_label_z_separation",
        "PASS" if not viol else "FAIL",
        value={"n_structures": len(per_struct), "n_violations": len(viol)},
        threshold="max(z of surface=False) < min(z of surface=True) for every structure",
        note=None if not viol else f"violating material_ids (up to 5): {viol[:5]}",
    )

    # S2: labels must not be degenerate (all True / all False / <=1 True).
    all_true = [p["mid"] for p in per_struct if p["n_true"] == p["n"]]
    none_true = [p["mid"] for p in per_struct if p["n_true"] == 0]
    le_one = [p["mid"] for p in per_struct if p["n_true"] <= 1]
    bad = sorted(set(all_true) | set(none_true) | set(le_one))
    result.add(
        "surface_label_non_degenerate",
        "PASS" if not bad else "FAIL",
        value={"all_true": len(all_true), "no_true": len(none_true), "n_true_le_1": len(le_one)},
        threshold="0 structures with n_true==N, n_true==0, or n_true<=1",
        note=None if not bad else f"degenerate material_ids (up to 5): {bad[:5]}",
    )

    # S3: mode(N - n_true) should equal the configured atoms-per-layer count.
    # Structures deviating from the mode are FLAGged (status stays PASS) for
    # manual review, since layer-crossing atom motion during relaxation is
    # physically plausible (design §3-2).
    n_bulk = Counter(p["n"] - p["n_true"] for p in per_struct)
    mode_val, mode_cnt = n_bulk.most_common(1)[0]
    outliers = [p["mid"] for p in per_struct if (p["n"] - p["n_true"]) != bulk_n]
    s3_status = "PASS" if mode_val == bulk_n else "FAIL"
    s3_note = None if not outliers else (
        f"FLAG={len(outliers)} structure(s) with bulk-layer size != {bulk_n} "
        f"(layer-crossing atom motion; manual review): {outliers[:5]}"
    )
    result.add(
        "surface_label_bulk_layer_size",
        s3_status,
        value={"histogram": dict(sorted(n_bulk.items())), "mode": mode_val, "expected": bulk_n},
        threshold=f"mode(N - n_true) == dataset.surface_bulk_layer_atoms ({bulk_n}); "
        f"deviating structures are FLAGged (PASS) for manual review",
        note=s3_note,
    )

    # Check: surface-label diff against the legacy fixed z-rank9 rule
    # (旧: z昇順で下9=False/上9=True, N=18固定前提). Recorded, not gated
    # (design §9: 目視確認), but for N != 18 the legacy rule doesn't
    # literally apply, so we approximate it as "top half by z-rank = True"
    # for the diff count (documented below); exact legacy-rule comparison
    # is restricted to rows with n_atoms == 18.
    try:
        n_exact18 = 0
        diff_count_exact18 = 0
        diff_count_approx_all = 0
        for r in rows:
            surface = json.loads(r["surface"])
            n = int(r["n_atoms"])
            if n != len(surface):
                continue
            # Legacy rule: z-rank order within the cut structure -> lower
            # (n - 9) ranks False, upper 9 True (exact only when n==18).
            legacy_true_count = 9 if n == 18 else n // 2
            legacy = [False] * (n - legacy_true_count) + [True] * legacy_true_count
            # `surface` list is already in cut-structure atom order, but the
            # legacy rule is defined on z-rank order, not raw atom order;
            # reconstruct z-rank order from the cut CIF to compare fairly.
            from pymatgen.core import Structure as _S

            struct = _S.from_file(r["cut_cif"])
            z = [site.frac_coords[2] for site in struct]
            rank_order = sorted(range(n), key=lambda i: z[i])
            legacy_by_atom = [False] * n
            for rank_pos, atom_idx in enumerate(rank_order):
                legacy_by_atom[atom_idx] = legacy[rank_pos]
            ndiff = sum(1 for a, b in zip(surface, legacy_by_atom) if a != b)
            diff_count_approx_all += ndiff
            if n == 18:
                n_exact18 += 1
                diff_count_exact18 += ndiff
        result.add(
            "surface_label_vs_legacy_zrank9_diff",
            "PASS",
            value={
                "diff_atoms_total_all_rows_approx": diff_count_approx_all,
                "diff_atoms_total_n18_exact": diff_count_exact18,
                "n_rows_n18_exact": n_exact18,
            },
            note="recorded for visual QC (design §9 G4 目視承認), not gated. "
            "Exact legacy-rule comparison restricted to n_atoms==18 rows; "
            "other N approximate legacy as top-half-by-zrank=True.",
        )
    except Exception as exc:  # pragma: no cover - defensive, must not block the gate
        result.add("surface_label_vs_legacy_zrank9_diff", "PASS", note=f"diff computation skipped: {exc}")


def gate_05_cache(config: dict[str, Any], result: GateResult) -> None:
    """G5: cache<->CSV round trip全件一致 / flip==0 / split件数一致（CSV split列集計との比較）.

    Design reference: docs/design/03_stage5_8_9_transplant.md §2.
    """
    import csv

    dataset_id = config.get("registry", {}).get("dataset_id")
    if not dataset_id:
        result.add("cache_dir_exists", "FAIL", note="registry.dataset_id is unset (null)")
        return

    cache_dir = PROJECT_ROOT / "05_cache" / "output" / str(dataset_id)
    summary_path = cache_dir / "cache_summary.json"
    if not summary_path.exists():
        result.add("cache_dir_exists", "FAIL", note=f"{summary_path} not found")
        return
    result.add("cache_dir_exists", "PASS")

    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)

    # Check 1: cache<->CSV round trip (EPA compared during Stage 5 run; recorded per-split).
    mismatches = summary.get("roundtrip_mismatches", {})
    n_mismatch_total = sum(len(v) for v in mismatches.values())
    result.add(
        "roundtrip_all_match",
        "PASS" if n_mismatch_total == 0 else "FAIL",
        value=n_mismatch_total,
        threshold=0,
        note=None if n_mismatch_total == 0 else f"mismatches: { {k: v[:5] for k, v in mismatches.items() if v} }",
    )

    # Check 2: flip == 0.
    total_flip = summary.get("total_flip")
    result.add(
        "flip_zero",
        "PASS" if total_flip == 0 else "FAIL",
        value=total_flip,
        threshold=0,
    )

    # Check 3: split counts match CSV split-column tally.
    dataset_csv = PROJECT_ROOT / "04_dataset" / "output" / "dataset.csv"
    if not dataset_csv.exists():
        result.add("split_counts_match", "FAIL", note=f"{dataset_csv} not found")
        return
    with open(dataset_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    csv_split_counts: dict[str, int] = {}
    for r in rows:
        csv_split_counts[r["split"]] = csv_split_counts.get(r["split"], 0) + 1

    cache_splits = summary.get("splits", {})
    split_mismatch = {}
    for split, counts in cache_splits.items():
        expected = csv_split_counts.get(split, 0)
        actual = counts.get("cache_structures")
        if actual != expected:
            split_mismatch[split] = {"cache": actual, "csv": expected}
    result.add(
        "split_counts_match",
        "PASS" if not split_mismatch else "FAIL",
        value=cache_splits,
        threshold=csv_split_counts,
        note=None if not split_mismatch else f"mismatch: {split_mismatch}",
    )


def gate_06_finetune(config: dict[str, Any], result: GateResult) -> None:
    """G6: checkpoint exists & unique / site_condition_on_adapt==['surface'] /
    best epoch not terminal / val loss not diverging / checkpoint sha256
    registered.

    Design reference: docs/design/09_stage6_registration_and_g6_hardening.md
    §3-3, §9-1 (G6-1..G6-5). Supersedes docs/design/08_stage6_finetune.md
    §3-5 (see that file's §3-6 addendum).

    2026-08-08 revision (design 09 §3-3, H1-H4): the "取得不能 -> PASS"
    silent fallback previously documented here has been removed per
    LESSONS C1. When an artifact required for a check cannot be uniquely
    identified / located / parsed -- an ambiguous (!=1) checkpoint count,
    an unreadable max_epochs or non-unique best-checkpoint candidate, a
    missing or duplicate metrics.csv, or a missing/unparsable val-loss
    column -- the check is now recorded as FAIL (not PASS), so that an
    overall PASS always means every underlying artifact was actually
    inspected.
    """
    import re

    model_id = config.get("registry", {}).get("model_id")
    if not model_id:
        result.add("checkpoint_exists", "FAIL", note="registry.model_id is unset (null)")
        return

    out_dir = PROJECT_ROOT / "06_finetune" / "output" / str(model_id)
    ckpts = sorted(out_dir.glob("**/checkpoints/last.ckpt"))
    if len(ckpts) != 1:
        result.add(
            "checkpoint_exists",
            "FAIL",
            note=f"expected exactly 1 **/checkpoints/last.ckpt under {out_dir}, "
            f"found {len(ckpts)}: {[str(p) for p in ckpts]}",
        )
        return
    ckpt_path = ckpts[0]
    result.add("checkpoint_exists", "PASS", value=str(ckpt_path))

    # G6-2/G6-3 both need to load the checkpoint via torch (not required to
    # be importable outside the mattergen venv; degrade gracefully but do
    # not mask a real mismatch once loaded).
    try:
        import torch
    except ImportError as exc:
        note = f"torch unavailable, cannot inspect checkpoint: {exc}"
        result.add("site_condition_on_adapt", "FAIL", note=note)
        result.add("best_epoch_not_terminal", "FAIL", note=note)
        ckpt = None
    else:
        try:
            ckpt = torch.load(str(ckpt_path), map_location="cpu")
        except Exception as exc:  # pragma: no cover - defensive
            note = f"failed to load checkpoint: {exc}"
            result.add("site_condition_on_adapt", "FAIL", note=note)
            result.add("best_epoch_not_terminal", "FAIL", note=note)
            ckpt = None

    if ckpt is not None:
        # G6-2: surface conditioning must be wired into the loaded model
        # (design §2-5 known incident: job 698203).
        site_cond = (
            ckpt.get("config", {})
            .get("adapter", {})
            .get("adapter", {})
            .get("gemnet", {})
            .get("site_condition_on_adapt")
        )
        result.add(
            "site_condition_on_adapt",
            "PASS" if site_cond == ["surface"] else "FAIL",
            value=site_cond,
            threshold=["surface"],
        )

        # G6-3: best (not last) checkpoint epoch must not equal the terminal
        # epoch (trainer.max_epochs - 1). "Best" is identified as the sole
        # non-last.ckpt file in the same checkpoints/ directory (ModelCheckpoint
        # with save_top_k=1); if that assumption doesn't hold, or max_epochs
        # can't be read back from the checkpoint's own config, record
        # "取得不能" (see docstring).
        max_epochs = ckpt.get("config", {}).get("trainer", {}).get("max_epochs")
        candidates = [p for p in ckpt_path.parent.glob("*.ckpt") if p.name != "last.ckpt"]
        epoch_match = None
        if len(candidates) == 1:
            epoch_match = re.search(r"epoch[=_-]?(\d+)", candidates[0].name)
        if max_epochs is None or epoch_match is None:
            result.add(
                "best_epoch_not_terminal",
                "FAIL",
                note=(
                    "取得不能: "
                    + (
                        "trainer.max_epochs not found in checkpoint config; "
                        if max_epochs is None
                        else ""
                    )
                    + (
                        f"could not identify a unique best checkpoint (candidates={[p.name for p in candidates]})"
                        if epoch_match is None
                        else ""
                    )
                ),
            )
        else:
            best_epoch = int(epoch_match.group(1))
            terminal_epoch = int(max_epochs) - 1
            result.add(
                "best_epoch_not_terminal",
                "PASS" if best_epoch != terminal_epoch else "FAIL",
                value=best_epoch,
                threshold=f"!= {terminal_epoch}",
            )

    # G6-4: val loss series, final value <= min value * 1.5, generation must
    # use the raw (unsmoothed) series. Source: a lightning CSVLogger
    # metrics.csv under out_dir, if present (design §3-5 実装者判断可).
    metrics_csvs = sorted(out_dir.glob("**/metrics.csv"))
    if len(metrics_csvs) != 1:
        result.add(
            "val_loss_not_diverging",
            "FAIL",
            note=f"expected exactly 1 metrics.csv under {out_dir}, "
            f"found {len(metrics_csvs)}: {[str(p) for p in metrics_csvs]}",
        )
    else:
        import csv

        val_losses: list[float] = []
        with open(metrics_csvs[0], newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            val_col = None
            if reader.fieldnames:
                for cand in ("val_loss", "loss_val", "val/loss"):
                    if cand in reader.fieldnames:
                        val_col = cand
                        break
            if val_col is None:
                result.add(
                    "val_loss_not_diverging",
                    "FAIL",
                    note=f"no val-loss column found in {metrics_csvs[0]} "
                    f"(columns={reader.fieldnames})",
                )
            else:
                for row in reader:
                    if row.get(val_col):
                        try:
                            val_losses.append(float(row[val_col]))
                        except ValueError:
                            continue
        if val_losses:
            final_val = val_losses[-1]
            min_val = min(val_losses)
            threshold = min_val * 1.5
            result.add(
                "val_loss_not_diverging",
                "PASS" if final_val <= threshold else "FAIL",
                value={"final": final_val, "min": min_val},
                threshold=f"final <= min * 1.5 ({threshold})",
            )
        elif "val_loss_not_diverging" not in result.checks:
            result.add(
                "val_loss_not_diverging",
                "FAIL",
                note=f"no parsable val-loss values in {metrics_csvs[0]}",
            )

    # G6-5: checkpoint sha256 recorded in model_state.json (written by a
    # later, out-of-scope registration step; run.py does not create this
    # file since the checkpoint doesn't exist yet at submission time).
    model_state_path = out_dir / "model_state.json"
    if not model_state_path.exists():
        result.add(
            "checkpoint_sha256_recorded",
            "FAIL",
            note=f"{model_state_path} not found",
        )
    else:
        with open(model_state_path, encoding="utf-8") as f:
            model_state = json.load(f)
        sha = model_state.get("checkpoint_sha256") or model_state.get("sha256")
        result.add(
            "checkpoint_sha256_recorded",
            "PASS" if sha else "FAIL",
            value=sha,
            note=None if sha else f"no checkpoint sha256 key in {model_state_path}",
        )


def gate_07_generate(config: dict[str, Any], result: GateResult) -> None:
    """G7-1..G7-5r + D7-A/D7-B: condition coverage / structure counts /
    parse failures / N-atom distribution vs MIYAMOTO_SF_MERGED356 /
    orientation-independent surface-label geometric separation (sep_either)
    vs the legacy-model anchor, plus two report-only diagnostics.

    Design reference: docs/design/10_stage7_generate.md §3-5, §9-1;
    docs/design/11_g7_5r_and_diagnostics.md §3-2..§3-4 (2026-08-09: G7-5's
    orientation-dependent sep_rate_strict judgment replaced by the
    orientation-independent sep_either judgment (G7-5r, PASS/FAIL power
    retained), plus two new report-only checks: D7-A (orientation-ratio
    diagnostic) and D7-B (degeneracy/semantics diagnostic, FLAG-only).
    Both reuse the same fractional-z + minimum-image-wrap procedure,
    physically re-implemented from the established legacy script
    MatterGen_Pt_v2/06_evaluate/scripts/surface_label_check.py:31-51 via
    07_generate/scripts/collect.py's `surface_sep_metrics`, not
    reimplemented a third time here).

    Note: G7-0 (smoke acceptance: 64 structures, no AssertionError) is a
    separate, pre-sweep check per design §3-5 ("stub を G7-1〜G7-5 に置き換
    える") and is not part of this function.

    2026-08-08: "取得不能 -> PASS" silent fallback is not used anywhere
    below (LESSONS C1); every early-return path records at least one FAIL
    check first, so GateResult.passed can never be vacuously True from an
    empty checks dict.
    """
    import csv as _csv
    from collections import Counter

    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        result.add("gen_id_configured", "FAIL", note="registry.gen_id is unset (null)")
        return

    out_root = PROJECT_ROOT / "07_generate" / "output" / str(gen_id)
    if not out_root.exists():
        result.add("out_root_exists", "FAIL", note=f"{out_root} not found")
        return
    result.add("out_root_exists", "PASS")

    g = config.get("generate", {}) or {}
    epa_values = g.get("epa_values")
    if not epa_values:
        result.add("g7_1_condition_coverage", "FAIL", note="generate.epa_values missing/empty")
        return

    # --- G7-1: condition coverage (16 conditions: uncond + 15 EPA targets) ---
    expected_conditions = {"uncond"} | {f"epa_{e}" for e in epa_values}
    actual_conditions = {
        p.name for p in out_root.iterdir()
        if p.is_dir() and (p / "generated_crystals.extxyz").exists()
    }
    missing = expected_conditions - actual_conditions
    extra = actual_conditions - expected_conditions
    result.add(
        "g7_1_condition_coverage",
        "PASS" if not missing and not extra else "FAIL",
        value={"expected_n": len(expected_conditions), "actual_n": len(actual_conditions)},
        threshold=f"{len(expected_conditions)} conditions, exact set match",
        note=None if (not missing and not extra) else f"missing={sorted(missing)}, extra={sorted(extra)}",
    )

    # --- G7-2..G7-5 all read generated_index.csv (07_generate/scripts/collect.py output) ---
    index_csv = out_root / "generated_index.csv"
    if not index_csv.exists():
        note = f"{index_csv} not found (run 07_generate/scripts/collect.py first)"
        for name in ("g7_2_structure_counts", "g7_3_parse_success", "g7_4_natom_distribution", "g7_5r_surface_separation"):
            result.add(name, "FAIL", note=note)
        return

    with open(index_csv, newline="", encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    if not rows:
        for name in ("g7_2_structure_counts", "g7_3_parse_success", "g7_4_natom_distribution", "g7_5r_surface_separation"):
            result.add(name, "FAIL", note="generated_index.csv has 0 rows")
        return

    # --- G7-2: structure counts (uncond=1024, each EPA=128, total=2944 exactly) ---
    batch_size = g.get("batch_size")
    num_batches_uncond = g.get("num_batches_uncond")
    num_batches_epa = g.get("num_batches_epa")
    if not all([batch_size, num_batches_uncond, num_batches_epa]):
        result.add(
            "g7_2_structure_counts", "FAIL",
            note="generate.batch_size/num_batches_uncond/num_batches_epa missing",
        )
    else:
        expected_uncond = batch_size * num_batches_uncond
        expected_epa = batch_size * num_batches_epa
        expected_total = expected_uncond + len(epa_values) * expected_epa

        by_cond = Counter(r["condition"] for r in rows)
        count_mismatches: dict[str, Any] = {}
        if by_cond.get("uncond", 0) != expected_uncond:
            count_mismatches["uncond"] = {"actual": by_cond.get("uncond", 0), "expected": expected_uncond}
        for e in epa_values:
            cname = f"epa_{e}"
            if by_cond.get(cname, 0) != expected_epa:
                count_mismatches[cname] = {"actual": by_cond.get(cname, 0), "expected": expected_epa}
        total_actual = len(rows)
        total_ok = total_actual == expected_total
        result.add(
            "g7_2_structure_counts",
            "PASS" if not count_mismatches and total_ok else "FAIL",
            value={"total": total_actual, "by_condition": dict(sorted(by_cond.items()))},
            threshold={"uncond": expected_uncond, "each_epa": expected_epa, "total": expected_total},
            note=None if (not count_mismatches and total_ok)
            else f"mismatches={count_mismatches}, total_actual={total_actual}, total_expected={expected_total}",
        )

    # --- G7-3: parse success rate (parse_ok=False count == 0) ---
    n_parse_fail = sum(1 for r in rows if r["parse_ok"] != "True")
    result.add(
        "g7_3_parse_success",
        "PASS" if n_parse_fail == 0 else "FAIL",
        value=n_parse_fail,
        threshold=0,
    )

    # --- G7-4: N-atom distribution (range + proportions vs MIYAMOTO_SF_MERGED356) ---
    # Source: mattergen/mattergen/common/data/num_atoms_distribution.py:61-67
    # (exact values, not the 4-decimal display in design §9-1's table).
    MERGED356_P = {
        16: 0.019662921348314606,
        17: 0.13202247191011237,
        18: 0.5421348314606742,
        19: 0.20224719101123595,
        20: 0.10393258426966293,
    }
    n_values = [int(r["n_atoms"]) for r in rows if r["n_atoms"] not in (None, "", "None")]
    out_of_range = [n for n in n_values if n not in MERGED356_P]
    total_n = len(n_values)
    n_counter = Counter(n_values)
    proportions: dict[int, dict[str, Any]] = {}
    proportion_fail: dict[int, dict[str, Any]] = {}
    for n, expected_p in MERGED356_P.items():
        actual_p = (n_counter.get(n, 0) / total_n) if total_n else 0.0
        diff = abs(actual_p - expected_p)
        proportions[n] = {"actual_p": round(actual_p, 4), "expected_p": round(expected_p, 4), "diff": round(diff, 4)}
        if diff > 0.05:
            proportion_fail[n] = proportions[n]
    by_cond_n_hist: dict[str, dict[int, int]] = {}
    for cname in sorted({r["condition"] for r in rows}):
        sub_n = [int(r["n_atoms"]) for r in rows if r["condition"] == cname and r["n_atoms"] not in (None, "", "None")]
        by_cond_n_hist[cname] = dict(sorted(Counter(sub_n).items()))
    result.add(
        "g7_4_natom_distribution",
        "PASS" if not out_of_range and not proportion_fail else "FAIL",
        value={"n_out_of_range": len(out_of_range), "proportions": proportions, "by_condition_n_atoms_hist": by_cond_n_hist},
        threshold="n in {16..20}; |actual_p - MIYAMOTO_SF_MERGED356 p| <= 0.05 for each n (pooled)",
        note=None if (not out_of_range and not proportion_fail)
        else f"out_of_range_sample={out_of_range[:5]}, proportion_fail={proportion_fail}",
    )

    # --- G7-5r: surface-label geometric separation, orientation-independent ---
    # (2026-08-09 revision of G7-5: sep_rate_strict -> sep_either. Design
    # reference: docs/design/11_g7_5r_and_diagnostics.md §3-2. Check name
    # changed from g7_5_surface_separation to g7_5r_surface_separation so the
    # new judgment quantity is never confused with historical gate JSONs.)
    scripts_dir = PROJECT_ROOT / "07_generate" / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    try:
        from collect import surface_sep_metrics  # noqa: E402
    except ImportError as exc:
        result.add("g7_5r_surface_separation", "FAIL", note=f"07_generate/scripts/collect.py import failed: {exc}")
        return

    try:
        from ase.io import read as _ase_read
    except ImportError as exc:
        result.add("g7_5r_surface_separation", "FAIL", note=f"ase import failed: {exc}")
        return

    import numpy as np

    per_struct: list[dict[str, Any]] = []
    for cond_dir in sorted(p for p in out_root.iterdir() if p.is_dir()):
        xyz_path = cond_dir / "generated_crystals.extxyz"
        if not xyz_path.exists():
            continue
        try:
            frames = _ase_read(str(xyz_path), index=":")
        except Exception:  # pragma: no cover - already reflected in G7-3 via parse_ok
            continue
        for atoms in frames:
            m = surface_sep_metrics(atoms)
            if m is None:
                continue
            m = dict(m)
            m["condition"] = cond_dir.name
            per_struct.append(m)

    if not per_struct:
        result.add("g7_5r_surface_separation", "FAIL", note="no structures with valid surface labels found")
        return

    def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
        if n == 0:
            return (0.0, 0.0)
        phat = k / n
        denom = 1 + z * z / n
        center = phat + z * z / (2 * n)
        margin = z * ((phat * (1 - phat) / n + z * z / (4 * n * n)) ** 0.5)
        return ((center - margin) / denom, (center + margin) / denom)

    n_all = len(per_struct)
    k_either = sum(1 for m in per_struct if m["sep_either"])
    p_new_all = k_either / n_all
    ci_all = _wilson_ci(k_either, n_all)

    excl = [m for m in per_struct if m["condition"] != "uncond"]
    n_excl = len(excl)
    k_excl = sum(1 for m in excl if m["sep_either"])
    p_new_excl = (k_excl / n_excl) if n_excl else None
    ci_excl = _wilson_ci(k_excl, n_excl) if n_excl else None

    # 条件別（16区分）: sep_up / sep_down / sep_either / n
    by_cond: dict[str, dict[str, Any]] = {}
    for cname in sorted({m["condition"] for m in per_struct}):
        sub = [m for m in per_struct if m["condition"] == cname]
        by_cond[cname] = {
            "n": len(sub),
            "sep_up": round(sum(m["sep_up"] for m in sub) / len(sub), 4),
            "sep_down": round(sum(m["sep_down"] for m in sub) / len(sub), 4),
            "sep_either": round(sum(m["sep_either"] for m in sub) / len(sub), 4),
        }

    # ユーザー承認条件: 4値の併記 + 最小誤割当分布
    misassign_hist = {"0": 0, "1": 0, "2": 0, "3": 0, ">=4": 0}
    for m in per_struct:
        k = m["min_misassign"]
        misassign_hist[str(k) if k <= 3 else ">=4"] += 1

    value = {
        "p_new_all": round(p_new_all, 4),                       # sep_either（判定量）
        "ci_all_wilson95": [round(c, 4) for c in ci_all],
        "p_new_excl_uncond": round(p_new_excl, 4) if p_new_excl is not None else None,
        "ci_excl_uncond_wilson95": [round(c, 4) for c in ci_excl] if ci_excl else None,
        "sep_up_all": round(sum(m["sep_up"] for m in per_struct) / n_all, 4),
        "sep_down_all": round(sum(m["sep_down"] for m in per_struct) / n_all, 4),
        "nonsep_rate_all": round(1.0 - p_new_all, 4),
        "min_misassign_hist": misassign_hist,
        "n_all": n_all,
        "n_excl_uncond": n_excl,
        "n_oblique_cells": sum(1 for m in per_struct if m["cell_is_oblique"]),
        "by_condition": by_cond,
    }

    p_old = g.get("g7_5_anchor_p_old")
    margin = g.get("g7_5_margin")
    floor = g.get("g7_5_absolute_floor")
    flag_p = g.get("g7_5_flag_p_threshold")
    # LESSONS C1: 取得不能を PASS に読み替えない。1つでも null なら FAIL（既存動作を維持）
    if any(v is None for v in (p_old, margin, floor, flag_p)):
        result.add(
            "g7_5r_surface_separation",
            "FAIL",
            value=value,
            note="generate.g7_5_* が未設定（null アンカー => FAIL、設計図11 §3-2）",
        )
        return

    effective_threshold = p_old - margin          # 0.9759 - 0.05 = 0.9259
    status = "PASS" if (p_new_all >= effective_threshold and p_new_all >= floor) else "FAIL"

    notes = [f"p_old={p_old}, effective_threshold={effective_threshold:.4f}, absolute_floor={floor}"]
    if status == "PASS" and ci_all[0] < effective_threshold:
        notes.append(f"FLAG: CI下限 {ci_all[0]:.4f} < p_old-margin {effective_threshold:.4f}")
    if p_new_all < flag_p:
        notes.append(f"FLAG: p_new {p_new_all:.4f} < {flag_p}（非分離率が旧の2倍超）")

    result.add(
        "g7_5r_surface_separation",
        status,
        value=value,
        threshold=f"sep_either >= p_old-margin ({effective_threshold:.4f}) AND >= floor ({floor})",
        note="; ".join(notes),
    )

    # --- D7-A: orientation-ratio diagnostic (report-only, no PASS/FAIL power) ---
    # Design reference: docs/design/11_g7_5r_and_diagnostics.md §3-3.
    sep_ok = [m for m in per_struct if m["sep_either"]]
    n_up = sum(1 for m in sep_ok if m["sep_up"])
    n_down = sum(1 for m in sep_ok if m["sep_down"])
    r_new = n_up / (n_up + n_down) if (n_up + n_down) else None
    ci_r = _wilson_ci(n_up, n_up + n_down)

    r_old = g["d7a_r_old"]            # 0.662
    lo, hi = ci_r
    contains_half = (lo <= 0.5 <= hi)
    contains_old = (lo <= r_old <= hi)

    # 3分岐の優先順位（設計図11 §3-3で確定）: contains_old -> (c), contains_half -> (b), 他 -> (a)
    if contains_old:
        branch = "(c) 旧と整合。スモークの 0.547 は小標本ノイズ"
    elif contains_half:
        branch = "(b) 向きの好みが旧より弱い。データセット差に帰しうる分布差（劣化とは解釈しない）"
    else:
        branch = "(a) 旧とも対称とも異なる。機構未同定の限界として記録"

    def _parse_epa(cond_name: str) -> float:
        return float(cond_name[len("epa_"):])

    by_cond_r: dict[str, dict[str, Any]] = {}
    for cname in sorted({m["condition"] for m in per_struct}):
        sub_ok = [m for m in sep_ok if m["condition"] == cname]
        nu = sum(1 for m in sub_ok if m["sep_up"])
        nd = sum(1 for m in sub_ok if m["sep_down"])
        by_cond_r[cname] = {
            "n_sep_ok": nu + nd,
            "r": round(nu / (nu + nd), 4) if (nu + nd) else None,
        }

    cond_names = sorted({m["condition"] for m in per_struct})
    pairs = [
        (-_parse_epa(c), by_cond_r[c]["r"])
        for c in cond_names
        if c != "uncond" and by_cond_r[c]["r"] is not None
    ]

    def _spearman_manual(pairs_: list[tuple[float, float]]) -> float | None:
        # 順位相関の自前実装（同順位は平均順位）。design 11 §8: scipy が無い場合の代替。
        if len(pairs_) < 2:
            return None

        def _rank(vals: list[float]) -> list[float]:
            order = sorted(range(len(vals)), key=lambda i: vals[i])
            ranks = [0.0] * len(vals)
            i = 0
            while i < len(order):
                j = i
                while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                    j += 1
                avg_rank = (i + j) / 2.0 + 1.0
                for k in range(i, j + 1):
                    ranks[order[k]] = avg_rank
                i = j + 1
            return ranks

        xs = [p[0] for p in pairs_]
        ys = [p[1] for p in pairs_]
        rx = _rank(xs)
        ry = _rank(ys)
        n = len(pairs_)
        mx = sum(rx) / n
        my = sum(ry) / n
        cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        sx = sum((a - mx) ** 2 for a in rx) ** 0.5
        sy = sum((b - my) ** 2 for b in ry) ** 0.5
        if sx == 0 or sy == 0:
            return None
        return cov / (sx * sy)

    try:
        from scipy.stats import spearmanr  # noqa: E402
        rho_new = float(spearmanr([p[0] for p in pairs], [p[1] for p in pairs])[0]) if len(pairs) >= 2 else None
    except ImportError:
        rho_new = _spearman_manual(pairs)

    rho_threshold = g["d7a_rho_threshold"]
    rho_old = g["d7a_rho_old"]

    d7a_notes = ["D7-A は診断であり G7-5r の PASS/FAIL に一切影響しない", branch]
    if contains_old:
        d7a_notes.append(f"補助: (c) 成立時に 0.5 も含むか = {contains_half}")
    if rho_new is None:
        d7a_notes.append("rho_new: 算出不能（有効ペア不足）")
    elif rho_new >= rho_threshold:
        d7a_notes.append(f"条件連動の対称性破れが再現 (rho_new={rho_new:.4f} >= {rho_threshold})")
    else:
        d7a_notes.append(f"勾配は再現せず (rho_new={rho_new:.4f} < {rho_threshold})")

    result.add(
        "d7a_orientation_ratio",
        "PASS",
        value={
            "r_new": round(r_new, 4) if r_new is not None else None,
            "ci_r_wilson95": [round(c, 4) for c in ci_r],
            "n_up_sep_ok": n_up,
            "n_down_sep_ok": n_down,
            "r_old": r_old,
            "contains_half": contains_half,
            "contains_old": contains_old,
            "branch": branch,
            "by_condition_r": by_cond_r,
            "rho_new": round(rho_new, 4) if rho_new is not None else None,
            "rho_old": rho_old,
            "rho_threshold": rho_threshold,
            "n_pairs_for_rho": len(pairs),
        },
        note="; ".join(d7a_notes),
    )

    # --- D7-B: degeneracy / semantics diagnostic (FLAG-only, no FAIL power) ---
    # Design reference: docs/design/11_g7_5r_and_diagnostics.md §3-4.
    dz_min = g["d7b_delta_z_min_A"]
    span_max = g["d7b_bulk_zspan_max_A"]
    frac_flag = g["d7b_flag_fraction"]

    n_ok = len(sep_ok)
    n_small_gap = sum(1 for m in sep_ok if m["delta_z_ang"] is not None and m["delta_z_ang"] < dz_min)
    n_wide_bulk = sum(1 for m in sep_ok if m["bulk_zspan_ang"] > span_max)
    frac_small_gap = (n_small_gap / n_ok) if n_ok else None
    frac_wide_bulk = (n_wide_bulk / n_ok) if n_ok else None

    def _dist_summary(vals: list[float]) -> dict[str, float] | None:
        if not vals:
            return None
        arr = np.asarray(vals, dtype=float)
        return {
            "min": round(float(arr.min()), 4),
            "p5": round(float(np.percentile(arr, 5)), 4),
            "p25": round(float(np.percentile(arr, 25)), 4),
            "median": round(float(np.median(arr)), 4),
            "p75": round(float(np.percentile(arr, 75)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "max": round(float(arr.max()), 4),
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
        }

    def _vals(ms: list[dict[str, Any]], key: str) -> list[float]:
        return [m[key] for m in ms if m[key] is not None]

    sep_ok_excl = [m for m in sep_ok if m["condition"] != "uncond"]
    by_cond_d7b: dict[str, dict[str, Any]] = {}
    for cname in sorted({m["condition"] for m in per_struct}):
        sub = [m for m in sep_ok if m["condition"] == cname]
        by_cond_d7b[cname] = {
            "n_sep_ok": len(sub),
            "delta_z_ang": _dist_summary(_vals(sub, "delta_z_ang")),
            "bulk_zspan_ang": _dist_summary(_vals(sub, "bulk_zspan_ang")),
        }

    flags = []
    if frac_small_gap is not None and frac_small_gap >= frac_flag:
        flags.append(f"FLAG: Δz<{dz_min}Å が {frac_small_gap:.3f}（FM-1 スケール退化の疑い）")
    if frac_wide_bulk is not None and frac_wide_bulk >= frac_flag:
        flags.append(f"FLAG: bulk広がり>{span_max}Å が {frac_wide_bulk:.3f}（FM-2 意味論取り違えの疑い）")

    result.add(
        "d7b_degeneracy_semantics",
        "PASS",
        value={
            "n_sep_ok": n_ok,
            "n_small_gap": n_small_gap,
            "frac_small_gap": round(frac_small_gap, 4) if frac_small_gap is not None else None,
            "n_wide_bulk": n_wide_bulk,
            "frac_wide_bulk": round(frac_wide_bulk, 4) if frac_wide_bulk is not None else None,
            "delta_z_min_A": dz_min,
            "bulk_zspan_max_A": span_max,
            "flag_fraction_threshold": frac_flag,
            "delta_z_ang_summary_all": _dist_summary(_vals(sep_ok, "delta_z_ang")),
            "delta_z_ang_summary_excl_uncond": _dist_summary(_vals(sep_ok_excl, "delta_z_ang")),
            "bulk_zspan_ang_summary_all": _dist_summary(_vals(sep_ok, "bulk_zspan_ang")),
            "bulk_zspan_ang_summary_excl_uncond": _dist_summary(_vals(sep_ok_excl, "bulk_zspan_ang")),
            "by_condition": by_cond_d7b,
        },
        note="; ".join(flags) if flags else "no flags",
    )


def gate_08_epa_raw(config: dict[str, Any], result: GateResult) -> None:
    """G8: 件数=生成件数(SP失敗0件) / N_gen全数が想定レンジ内 / n_nonPt件数を記録.

    Design reference: docs/design/03_stage5_8_9_transplant.md §3;
    docs/design/12_stage7_to_89_bridge_and_flip_check.md §3-6 (gen_id 化).
    """
    import csv

    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        result.add("epa_raw_csv_exists", "FAIL", note="registry.gen_id is unset (null)")
        return

    out_dir = PROJECT_ROOT / "08_epa_raw" / "output" / str(gen_id)
    epa_csv = out_dir / "epa_raw.csv"
    failures_path = out_dir / "epa_raw_failures.json"

    if not epa_csv.exists():
        result.add("epa_raw_csv_exists", "FAIL", note=f"{epa_csv} not found")
        return
    result.add("epa_raw_csv_exists", "PASS")

    with open(epa_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    n_failures = None
    n_gen_out_of_range_recorded: list[str] = []
    if failures_path.exists():
        with open(failures_path, encoding="utf-8") as f:
            failures_data = json.load(f)
        n_failures = failures_data.get("n_failures")
        n_gen_out_of_range_recorded = failures_data.get("n_gen_out_of_range", [])

    # Check 1: count == generated count, i.e. zero SP failures.
    result.add(
        "count_eq_generated_zero_failures",
        "PASS" if n_failures == 0 else "FAIL",
        value=n_failures,
        threshold=0,
        note=None if failures_path.exists() else f"{failures_path} not found",
    )

    # Check 2: N_gen within the configured range for every row.
    n_gen_range = config.get("epa_raw", {}).get("n_gen_range")
    if not n_gen_range:
        result.add("n_gen_in_range", "FAIL", note="config.epa_raw.n_gen_range is not set")
    else:
        out_of_range = [r["id"] for r in rows if not (n_gen_range[0] <= int(r["N_gen"]) <= n_gen_range[1])]
        result.add(
            "n_gen_in_range",
            "PASS" if not out_of_range else "FAIL",
            value=len(out_of_range),
            threshold=f"{n_gen_range}",
            note=None if not out_of_range else f"e.g. {out_of_range[:5]} (script-recorded: {len(n_gen_out_of_range_recorded)})",
        )

    # Check 3: n_nonPt count recorded (not gated).
    n_nonpt_total = sum(int(r["n_nonPt"]) for r in rows) if rows else 0
    n_nonpt_structures = sum(1 for r in rows if int(r["n_nonPt"]) > 0)
    result.add(
        "n_nonpt_recorded",
        "PASS",
        value={"n_nonpt_total_atoms": n_nonpt_total, "n_structures_with_nonpt": n_nonpt_structures, "n_rows": len(rows)},
        note="record-only, not gated",
    )


def gate_09_reconstruct(config: dict[str, Any], result: GateResult) -> None:
    """G9: facet判定成功率記録(skip件数と理由分布) / oversized_layer件数を全数集計し
    0でなければFAIL / 入力件数と出力件数(ok+skipped)の一致 / D9-A(上下判定
    ヒューリスティックの一致率、報告のみ・ゲート力なし).

    Design reference: docs/design/03_stage5_8_9_transplant.md §4;
    docs/design/12_stage7_to_89_bridge_and_flip_check.md §3-6/§3-7 (gen_id 化・D9-A追加).
    """
    import csv

    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        result.add("recon_summary_exists", "FAIL", note="registry.gen_id is unset (null)")
        return

    output_dir = PROJECT_ROOT / "09_reconstruct" / "output" / str(gen_id)
    summary_path = output_dir / "recon_summary.csv"
    if not summary_path.exists():
        result.add("recon_summary_exists", "FAIL", note=f"{summary_path} not found")
        return
    result.add("recon_summary_exists", "PASS")

    with open(summary_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        result.add("recon_summary_nonempty", "FAIL", note="recon_summary.csv has 0 rows")
        return
    result.add("recon_summary_nonempty", "PASS", value=len(rows))

    # Check 1: facet classification success rate recorded (skip counts + reason distribution).
    n_ok = sum(1 for r in rows if r["status"] == "ok")
    n_skipped = sum(1 for r in rows if r["status"] == "skipped")
    skip_reason_dist: dict[str, int] = {}
    for r in rows:
        if r["status"] == "skipped":
            reason = r["skip_reason"] or "(empty)"
            skip_reason_dist[reason] = skip_reason_dist.get(reason, 0) + 1
    result.add(
        "facet_classification_success_rate",
        "PASS",
        value={"n_ok": n_ok, "n_skipped": n_skipped, "success_rate": round(n_ok / len(rows), 4)},
        note=f"skip_reason_distribution={skip_reason_dist}",
    )

    # --- Wilson 95% CI helper (shared by G9-B checks below and by G9-A further
    # down in this function; do not create a second implementation -- LESSONS C4). ---
    def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
        if n == 0:
            return (0.0, 0.0)
        phat = k / n
        denom = 1 + z * z / n
        center = phat + z * z / (2 * n)
        margin = z * ((phat * (1 - phat) / n + z * z / (4 * n * n)) ** 0.5)
        return ((center - margin) / denom, (center + margin) / denom)

    # generated_root/index_csv are needed by Check 2 (n_atoms cross-reference for
    # the oversized_layer breakdown), Check 3 (input/output count match), and the
    # G9-A section further below.
    generated_root = PROJECT_ROOT / "07_generate" / "output" / str(gen_id)
    index_csv = generated_root / "generated_index.csv"

    # Check 2 (G9-B, 2026-08-09 r1): oversized_layer count, full tally.
    # ユーザー裁定によりFLAG化（FAIL力なし）。旧パイプラインに oversized_layer 相当の
    # 概念が存在せず較正アンカーが無いまま絶対閾値0にFAIL力を与えていたことが判明した
    # ため（決定記録参照）。W11「分類ロジックへの反映を強制」は、下の
    # oversized_not_leaked（FAIL力あり）が守るべき性質（oversized構造を下流へ
    # 漏らさない）を直接検査することで担保する。ここでは全数集計と
    # facet別/cond別/n_atoms別の内訳を note に必ず記録する。
    def _is_true(v: str) -> bool:
        return str(v).strip().lower() in ("true", "1")

    ov_rows = [r for r in rows if _is_true(r.get("oversized_layer", ""))]
    n_oversized = len(ov_rows)

    facet_dist: dict[str, int] = {}
    cond_dist: dict[str, int] = {}
    for r in ov_rows:
        facet_key = r.get("facet") or "(empty)"
        facet_dist[facet_key] = facet_dist.get(facet_key, 0) + 1
        cond_key = r.get("cond") or "(empty)"
        cond_dist[cond_key] = cond_dist.get(cond_key, 0) + 1

    n_atoms_dist: dict[str, int] = {}
    n_atoms_match_note = None
    if ov_rows:
        try:
            if index_csv.exists():
                with open(index_csv, newline="", encoding="utf-8") as f:
                    idx_rows_for_ov = list(csv.DictReader(f))
                n_atoms_lookup: dict[tuple[str, str], str] = {}
                for r in idx_rows_for_ov:
                    cif_name = r.get("cif_name") or ""
                    if not cif_name:
                        continue
                    n_atoms_lookup[(r.get("condition", ""), cif_name)] = r.get("n_atoms")
                n_missing = 0
                for r in ov_rows:
                    key = (r.get("cond", ""), (r.get("id") or "") + ".cif")
                    n_atoms = n_atoms_lookup.get(key)
                    if n_atoms is None:
                        n_missing += 1
                        continue
                    n_atoms_dist[n_atoms] = n_atoms_dist.get(n_atoms, 0) + 1
                if n_missing:
                    n_atoms_match_note = (
                        f"{n_missing}/{n_oversized} 件が generated_index.csv と突合できず"
                    )
            else:
                n_atoms_match_note = f"{index_csv} not found -- n_atoms 内訳を算出不能"
        except Exception as exc:  # noqa: BLE001 -- 突合失敗で全体を落とさない（設計指示）
            n_atoms_match_note = f"n_atoms 突合中に例外: {exc!r} -- 内訳は出せる範囲のみ記録"

    ov_note = None
    if n_oversized > 0:
        ov_note = (
            f"FLAG: oversized_layer=True が{n_oversized}件（旧パイプラインに該当概念なし、"
            "較正アンカーなし・FAIL力なし。下流への漏洩は oversized_not_leaked で検査）; "
            f"facet別={facet_dist}; cond別={cond_dist}; n_atoms別={n_atoms_dist}"
            + (f"; {n_atoms_match_note}" if n_atoms_match_note else "")
        )

    result.add(
        "oversized_layer_zero",
        "PASS",
        value={
            "n_oversized": n_oversized,
            "by_facet": facet_dist,
            "by_cond": cond_dist,
            "by_n_atoms": n_atoms_dist,
            "n_atoms_match_note": n_atoms_match_note,
        },
        threshold="FAIL力なし（診断のみ）。下流漏洩の検査は oversized_not_leaked を参照",
        note=ov_note,
    )

    # Check 2b (G9-B): oversized_not_leaked -- oversized_layer_zero が失った FAIL 力
    # の受け皿。oversized構造が下流(status=ok)へ漏れていないことを直接検査する
    # （守るべき性質の本体）。
    n_leaked = sum(1 for r in ov_rows if r.get("status") == "ok")
    result.add(
        "oversized_not_leaked",
        "PASS" if n_leaked == 0 else "FAIL",
        value=n_leaked,
        threshold=0,
        note=None if n_leaked == 0
        else f"oversized_layer=True かつ status=ok が{n_leaked}件 -- 下流へ漏洩",
    )

    # Check 2c (G9-B): skip_rate -- oversized_layer_zero がFLAG化された代わりに、
    # 旧パイプライン実測(epa356surf, 30/2944=0.01019)をアンカーとする相対条件+
    # 支配条項でFAIL判定する（2026-08-09ユーザー裁定）。
    g9b_anchor = config.get("reconstruct", {}).get("g9b_skip_rate_anchor_old")
    g9b_ratio_max = config.get("reconstruct", {}).get("g9b_skip_rate_ratio_max")
    g9b_abs_max = config.get("reconstruct", {}).get("g9b_skip_rate_absolute_max")
    if any(v is None for v in (g9b_anchor, g9b_ratio_max, g9b_abs_max)):
        result.add(
            "skip_rate",
            "FAIL",
            note="reconstruct.g9b_skip_rate_anchor_old / g9b_skip_rate_ratio_max / "
            "g9b_skip_rate_absolute_max のいずれかが未設定（LESSONS C1: PASSへフォールバックしない）",
        )
    else:
        n_total_sr = len(rows)
        n_skipped_sr = n_skipped
        skip_rate = (n_skipped_sr / n_total_sr) if n_total_sr else 0.0
        effective_threshold = g9b_anchor * g9b_ratio_max
        ci_sr = _wilson_ci(n_skipped_sr, n_total_sr)

        value_sr = {
            "skip_rate": round(skip_rate, 5),
            "n_skipped": n_skipped_sr,
            "n_total": n_total_sr,
            "ci_wilson95": [round(c, 5) for c in ci_sr],
            "skip_reason_distribution": skip_reason_dist,
            "effective_threshold": round(effective_threshold, 5),
            "anchor_old": g9b_anchor,
            "absolute_max": g9b_abs_max,
        }
        threshold_text_sr = (
            f"skip_rate <= {effective_threshold:.5f}"
            f"(= anchor_old {g9b_anchor} x ratio_max {g9b_ratio_max}) "
            f"AND skip_rate <= absolute_max {g9b_abs_max}（支配条項）"
        )

        fail_reasons = []
        if skip_rate > effective_threshold:
            fail_reasons.append(f"skip_rate={skip_rate:.5f} > 実効閾値={effective_threshold:.5f}")
        if skip_rate > g9b_abs_max:
            fail_reasons.append(f"skip_rate={skip_rate:.5f} > 絶対上限(支配条項)={g9b_abs_max}")

        if fail_reasons:
            result.add(
                "skip_rate", "FAIL", value=value_sr, threshold=threshold_text_sr,
                note="; ".join(fail_reasons),
            )
        else:
            flags = []
            if ci_sr[1] > effective_threshold:
                flags.append(
                    f"CI上限={ci_sr[1]:.5f} が実効閾値={effective_threshold:.5f}を超える"
                )
            if skip_rate > g9b_anchor:
                flags.append(
                    f"skip_rate={skip_rate:.5f} > 旧アンカー={g9b_anchor}（点推定で旧より悪化）"
                )
            note_sr = ("FLAG: " + "; ".join(flags)) if flags else None
            result.add(
                "skip_rate", "PASS", value=value_sr, threshold=threshold_text_sr, note=note_sr
            )

    # Check 2d (G9-B): skip_rate_by_facet -- facet別の診断内訳。FAIL力なし（常にPASS）。
    # facet_unclassified（facet空欄）行は分母から除外する（旧analyst算出手順に合わせる）。
    g9b_facet_anchor = config.get("reconstruct", {}).get("g9b_skip_rate_facet_anchor_old")
    g9b_facet_ratio_max = config.get("reconstruct", {}).get("g9b_skip_rate_facet_ratio_max")
    if g9b_facet_anchor is None or g9b_facet_ratio_max is None:
        result.add(
            "skip_rate_by_facet",
            "PASS",
            note="reconstruct.g9b_skip_rate_facet_anchor_old / g9b_skip_rate_facet_ratio_max "
            "のいずれかが未設定のため算出不能（診断用・FAIL力なし）",
        )
    else:
        n_facet_unclassified = sum(1 for r in rows if not (r.get("facet") or ""))
        facet_total: dict[str, int] = {}
        facet_skip: dict[str, int] = {}
        for r in rows:
            f_ = r.get("facet") or ""
            if not f_:
                continue
            facet_total[f_] = facet_total.get(f_, 0) + 1
            if r.get("status") != "ok":
                facet_skip[f_] = facet_skip.get(f_, 0) + 1

        by_facet: dict[str, Any] = {}
        flags = []
        for f_ in ("100", "110", "111"):
            n_f = facet_total.get(f_, 0)
            k_f = facet_skip.get(f_, 0)
            rate_f = (k_f / n_f) if n_f else None
            ci_f = _wilson_ci(k_f, n_f) if n_f else (0.0, 0.0)
            anchor_f = g9b_facet_anchor.get(f_)
            threshold_f = (anchor_f * g9b_facet_ratio_max) if anchor_f is not None else None
            by_facet[f_] = {
                "skip_rate": round(rate_f, 5) if rate_f is not None else None,
                "n_skipped": k_f,
                "n_total": n_f,
                "ci_wilson95": [round(c, 5) for c in ci_f],
                "anchor_old": anchor_f,
                "flag_threshold": round(threshold_f, 5) if threshold_f is not None else None,
            }
            if rate_f is not None and threshold_f is not None and rate_f > threshold_f:
                flags.append(f"facet {f_}: skip_rate={rate_f:.5f} > {threshold_f:.5f}")

        note_facet = ("FLAG: " + "; ".join(flags)) if flags else None
        result.add(
            "skip_rate_by_facet",
            "PASS",
            value={"by_facet": by_facet, "n_facet_unclassified_excluded": n_facet_unclassified},
            threshold=f"facet別 anchor_old x ratio_max({g9b_facet_ratio_max})。診断用・FAIL力なし",
            note=note_facet,
        )

    # Check 3: input count == output count (ok + skipped).
    # 「入力CIF数」は 07_generate/scripts/collect.py の zip 展開後の
    # <gen_id>/<cond>/cif/*.cif を数えることになる（design 12 §3-6）。
    # rglob は再帰探索なので、この事情の変化によるロジック変更は不要。
    if not generated_root.exists():
        result.add("input_output_count_match", "FAIL", note=f"{generated_root} not found")
        return
    n_input = len(list(generated_root.rglob("*.cif")))
    n_output = n_ok + n_skipped
    result.add(
        "input_output_count_match",
        "PASS" if n_input == n_output else "FAIL",
        value={"n_input": n_input, "n_output": n_output},
        threshold="n_input == n_ok + n_skipped",
    )

    # --- G9-A: ラベルを使わない規則（2layer_count/3layer）の合算一致率 ---
    # Design reference: docs/design/12_stage7_to_89_bridge_and_flip_check.md
    # §10-4（r1 改訂。r0 の D9-A を事前登録ゲートとして格上げ）。
    # 判定は need_flip_geom（幾何の生値）でのみ行う。need_flip_used は
    # ラベル上書き後の値なので、2layer_label の一致率は自明に100%になり
    # 意味を失う（design 12 §10-3(c)）。status は常に PASS（FAIL 力なし）。
    if not index_csv.exists():
        result.add(
            "g9a_flip_agreement",
            "PASS",
            note=f"{index_csv} not found -- generated_index.csv 未生成のため算出不能（FLAGのみ・ゲート力なし）",
        )
        return

    with open(index_csv, newline="", encoding="utf-8") as f:
        index_rows = list(csv.DictReader(f))

    def _tri_bool(v: Any) -> Any:
        """"" -> "" (判定不能/未到達), それ以外は真偽値。None を False に潰さない。"""
        if v is None or str(v).strip() == "":
            return ""
        return str(v).strip().lower() in ("true", "1")

    label_lookup: dict[tuple[str, str], Any] = {}
    for r in index_rows:
        cif_name = r.get("cif_name") or ""
        if not cif_name:
            continue
        stem = Path(cif_name).stem
        label_lookup[(r.get("condition", ""), stem)] = _tri_bool(r.get("need_flip_label"))

    n_total_all = len(rows)  # G9-A FLAG2/FLAG3 の分母＝Stage 9 が処理した全構造数
    n_2layer_label = sum(1 for r in rows if (r.get("flip_rule") or "") == "2layer_label")
    n_2layer_width_fallback = sum(
        1 for r in rows if (r.get("flip_rule") or "") == "2layer_width_fallback"
    )

    # p_agree の分子・分母＝ラベルを使わない規則(2layer_count/3layer)のみ
    # （design 12 §10-3(c): 2layer_label は自明一致になるため除外）。
    comparable: list[dict[str, Any]] = []
    for r in rows:
        if r["status"] != "ok":
            continue
        if (r.get("flip_rule") or "") not in ("2layer_count", "3layer"):
            continue
        geom = _tri_bool(r.get("need_flip_geom"))
        if geom == "":
            continue
        label = label_lookup.get((r["cond"], r["id"]))
        if label is None or label == "":
            continue
        comparable.append({
            "cond": r["cond"],
            "flip_rule": r["flip_rule"],
            "agree": geom == label,
        })

    p_floor = config.get("reconstruct", {}).get("g9a_p_agree_floor")
    fallback_flag_frac = config.get("reconstruct", {}).get("g9a_width_fallback_flag_fraction")
    label_flag_frac = config.get("reconstruct", {}).get("g9a_label_flag_fraction")
    if any(v is None for v in (p_floor, fallback_flag_frac, label_flag_frac)):
        result.add(
            "g9a_flip_agreement",
            "PASS",
            note="reconstruct.g9a_p_agree_floor / g9a_width_fallback_flag_fraction / "
            "g9a_label_flag_fraction のいずれかが未設定のため FLAG 判定を全てスキップ"
            "（LESSONS C1: 取得不能を PASS 相当の無条件通過に読み替えない旨の明示）",
        )
        return

    frac_fallback = (n_2layer_width_fallback / n_total_all) if n_total_all else None
    frac_label = (n_2layer_label / n_total_all) if n_total_all else None

    by_rule: dict[str, dict[str, Any]] = {}
    for rule in ("2layer_count", "3layer"):
        sub = [c for c in comparable if c["flip_rule"] == rule]
        k = sum(1 for c in sub if c["agree"])
        by_rule[rule] = {
            "n": len(sub),
            "n_agree": k,
            "agreement_rate": round(k / len(sub), 4) if sub else None,
        }

    notes: list[str] = [
        f"n_2layer_label={n_2layer_label} ({frac_label:.4f})" if frac_label is not None
        else f"n_2layer_label={n_2layer_label}",
        f"n_2layer_width_fallback={n_2layer_width_fallback}"
        + (f" ({frac_fallback:.4f})" if frac_fallback is not None else ""),
    ]

    # FLAG2/FLAG3 は p_agree の算出可否（n_denominator）と独立に、常に評価する
    # （n_denominator==0 でも 2layer_label/2layer_width_fallback の比率だけは
    # 判定できるため、ここで早期 return せず両方の分岐で共有する）。
    if frac_fallback is not None and frac_fallback > fallback_flag_frac:
        notes.append(
            f"FLAG2: 2layer_width_fallback比率={frac_fallback:.4f} > {fallback_flag_frac}"
            "（ラベルが使えない構造が想定より多い）"
        )
    if frac_label is not None and frac_label > label_flag_frac:
        notes.append(
            f"FLAG3: 2layer_label比率={frac_label:.4f} > {label_flag_frac}"
            "（9:9縮退が旧モデルの構成比から大きく増えている）"
        )

    n_denominator = len(comparable)
    threshold_text = (
        f"p_agree >= {p_floor} (FLAG1); fallback比率 <= {fallback_flag_frac} (FLAG2); "
        f"label比率 <= {label_flag_frac} (FLAG3)。すべて FAIL 力なし"
    )

    if n_denominator == 0:
        notes.insert(0, "p_agree 算出不能（2layer_count/3layer の比較可能構造が0件）")
        value = {
            "p_agree": None,
            "ci_wilson95": None,
            "n_denominator": 0,
            "by_flip_rule": by_rule,
            "n_2layer_label": n_2layer_label,
            "frac_2layer_label": round(frac_label, 4) if frac_label is not None else None,
            "n_2layer_width_fallback": n_2layer_width_fallback,
            "frac_2layer_width_fallback": round(frac_fallback, 4) if frac_fallback is not None else None,
            "n_total_all": n_total_all,
        }
        result.add(
            "g9a_flip_agreement",
            "PASS",
            value=value,
            threshold=threshold_text,
            note="; ".join(notes),
        )
        return

    n_agree = sum(1 for c in comparable if c["agree"])
    p_agree = n_agree / n_denominator
    ci = _wilson_ci(n_agree, n_denominator)

    # FLAG1: 点推定が閾値未満、または CI 意味論（LESSONS C11）: 点推定は上回るが
    # CI 下限が下回る場合は FLAG(CI) として区別して記録する。
    if p_agree < p_floor:
        notes.append(f"FLAG1: p_agree={p_agree:.4f} < {p_floor}（旧アンカー Wilson CI 下限）")
    elif ci[0] < p_floor:
        notes.append(
            f"FLAG(CI): 点推定 p_agree={p_agree:.4f} は {p_floor} 以上だが "
            f"CI下限={ci[0]:.4f} が下回る"
        )

    result.add(
        "g9a_flip_agreement",
        "PASS",
        value={
            "p_agree": round(p_agree, 4),
            "ci_wilson95": [round(c, 4) for c in ci],
            "n_agree": n_agree,
            "n_denominator": n_denominator,
            "by_flip_rule": by_rule,
            "n_2layer_label": n_2layer_label,
            "frac_2layer_label": round(frac_label, 4) if frac_label is not None else None,
            "n_2layer_width_fallback": n_2layer_width_fallback,
            "frac_2layer_width_fallback": round(frac_fallback, 4) if frac_fallback is not None else None,
            "n_total_all": n_total_all,
        },
        threshold=threshold_text,
        note="; ".join(notes),
    )

def gate_10_evaluate(config: dict[str, Any], result: GateResult) -> None:
    """G10-1..G10-10 + D10-A/D10-B/D10-C: Stage 10 evaluate gates.

    Design reference: docs/design/13_stage10_evaluate.md §9-1 (正本表)。
    G10-10 は r2 追加（非Pt構造の下流整合。設計図§12 r2-5）。
    FLAG は既存ゲートの流儀（G7-5r / D7-A / D7-B）に合わせ、
    status="PASS" + note先頭"FLAG: "で表現する。閾値がyamlに無ければ
    PASSへフォールバックさせずFAILにする（LESSONS C1）。
    """
    import csv
    import subprocess

    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        result.add("g10_gen_id_set", "FAIL", note="registry.gen_id is unset (null)")
        return
    gen_id = str(gen_id)

    stats_dir = PROJECT_ROOT / "10_evaluate" / "stats"
    out_dir = PROJECT_ROOT / "10_evaluate" / "output" / gen_id
    eval_cfg = config.get("evaluate", {})

    def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
        if n == 0:
            return (0.0, 0.0)
        phat = k / n
        denom = 1 + z * z / n
        center = phat + z * z / (2 * n)
        margin = z * ((phat * (1 - phat) / n + z * z / (4 * n * n)) ** 0.5)
        return ((center - margin) / denom, (center + margin) / denom)

    def _bool(v: Any) -> bool:
        return str(v).strip().lower() in ("true", "1")

    def _read_csv(path: Path) -> list[dict[str, str]] | None:
        if not path.exists():
            return None
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    # --- G10-1: 集合整合（両 phase）---
    detail: dict[str, Any] = {}
    ok = True
    for phase in ("prerelax", "postrelax"):
        rows = _read_csv(stats_dir / f"novelty_unique_{phase}_{gen_id}.csv")
        if rows is None:
            ok = False
            detail[phase] = "file not found"
            continue
        n_total = len(rows)
        n_novel = sum(1 for r in rows if _bool(r["novel"]))
        n_novel_unique = sum(1 for r in rows if _bool(r["novel"]) and _bool(r["unique"]))
        phase_ok = n_novel_unique <= n_novel <= n_total
        detail[phase] = {"n_total": n_total, "n_novel": n_novel, "n_novel_and_unique": n_novel_unique, "ok": phase_ok}
        ok = ok and phase_ok
    result.add(
        "g10_1_set_consistency",
        "PASS" if ok else "FAIL",
        value=detail,
        threshold="count(novel&unique) <= count(novel) <= count(total), both phases",
    )

    # --- G10-2: unwrap_z 合成テスト ---
    novelty_cfg = eval_cfg.get("novelty", {})
    min_cases = novelty_cfg.get("synthetic_test_cases")
    synth_rows = _read_csv(stats_dir / f"unwrap_synthetic_test_{gen_id}.csv")
    if synth_rows is None:
        result.add("g10_2_unwrap_synthetic_test", "FAIL", note="unwrap_synthetic_test_<gen_id>.csv not found")
    elif min_cases is None:
        result.add("g10_2_unwrap_synthetic_test", "FAIL", note="evaluate.novelty.synthetic_test_cases is unset")
    else:
        n_cases = len(synth_rows)
        all_after_true = bool(synth_rows) and all(_bool(r["matched_after_unwrap"]) for r in synth_rows)
        any_before_false = any(not _bool(r["matched_before_unwrap"]) for r in synth_rows)
        ok2 = n_cases >= min_cases and all_after_true and any_before_false
        result.add(
            "g10_2_unwrap_synthetic_test",
            "PASS" if ok2 else "FAIL",
            value={"n_cases": n_cases, "all_matched_after_unwrap": all_after_true, "any_matched_before_unwrap_false": any_before_false},
            threshold=f"n_cases >= {min_cases}; matched_after_unwrap all True; matched_before_unwrap has >=1 False",
        )

    # --- G10-3: 件数整合 (a)(b)(c) ---
    g10_3_detail: dict[str, Any] = {}
    g10_3_ok = True

    relax_summary_rows = _read_csv(out_dir / "relax_generated_summary.csv")
    recon_summary_rows = _read_csv(PROJECT_ROOT / "09_reconstruct" / "output" / gen_id / "recon_summary.csv")
    if relax_summary_rows is None or recon_summary_rows is None:
        g10_3_ok = False
        g10_3_detail["a"] = "relax_generated_summary.csv or recon_summary.csv not found"
    else:
        n_relax = len(relax_summary_rows)
        n_recon_ok = sum(1 for r in recon_summary_rows if r["status"] == "ok")
        a_ok = n_relax == n_recon_ok
        g10_3_detail["a"] = {"relax_generated_summary_rows": n_relax, "recon_summary_ok_rows": n_recon_ok, "ok": a_ok}
        g10_3_ok = g10_3_ok and a_ok

    post_relax_rows = _read_csv(out_dir / "post_relax_epa.csv")
    conv_dir = out_dir / "relax" / "converged"
    if post_relax_rows is None or not conv_dir.exists():
        g10_3_ok = False
        g10_3_detail["b"] = "post_relax_epa.csv or relax/converged/ not found"
    else:
        n_post = len(post_relax_rows)
        n_conv_cif = len(list(conv_dir.rglob("*.cif")))
        b_ok = n_post == n_conv_cif
        g10_3_detail["b"] = {"post_relax_epa_rows": n_post, "converged_cif_count": n_conv_cif, "ok": b_ok}
        g10_3_ok = g10_3_ok and b_ok

    condfollow_raw_rows = _read_csv(stats_dir / f"condfollow_raw_{gen_id}.csv")
    epa_raw_rows = _read_csv(PROJECT_ROOT / "08_epa_raw" / "output" / gen_id / "epa_raw.csv")
    if condfollow_raw_rows is None or epa_raw_rows is None:
        g10_3_ok = False
        g10_3_detail["c"] = "condfollow_raw_<gen_id>.csv or epa_raw.csv not found"
    else:
        # r2改訂: condfollow_raw に composition (pure_pt/has_nonpt/all) 列が
        # 追加されたため、G10-3(c) の「全構造」に対応する composition="all" の
        # 行だけを拾う（絞らないと _COMPOSITIONS の反復順で先に出る pure_pt 行を
        # 誤って拾い、件数が一致しなくなる）。
        overall_row = next(
            (
                r for r in condfollow_raw_rows
                if r["scope"] == "overall" and r["region"] == "all" and r.get("composition") == "all"
            ),
            None,
        )
        excl_row = next(
            (r for r in condfollow_raw_rows if r["scope"] == "excluded_uncond" and r.get("composition") == "all"),
            None,
        )
        if overall_row is None or excl_row is None:
            g10_3_ok = False
            g10_3_detail["c"] = (
                "condfollow_raw_<gen_id>.csv missing scope=overall/region=all/composition=all or "
                "scope=excluded_uncond/composition=all row"
            )
        else:
            n_condfollow_input = int(overall_row["n"])
            n_excluded_uncond = int(excl_row["n"])
            n_epa_raw = len(epa_raw_rows)
            c_ok = n_condfollow_input == (n_epa_raw - n_excluded_uncond)
            g10_3_detail["c"] = {
                "condfollow_raw_overall_n": n_condfollow_input,
                "epa_raw_rows": n_epa_raw,
                "n_excluded_uncond": n_excluded_uncond,
                "ok": c_ok,
            }
            g10_3_ok = g10_3_ok and c_ok

    result.add(
        "g10_3_count_consistency",
        "PASS" if g10_3_ok else "FAIL",
        value=g10_3_detail,
        threshold="(a) relax_generated_summary rows == recon_summary status=ok rows; "
        "(b) post_relax_epa rows == relax/converged/ CIF count; "
        "(c) condfollow_raw overall n == epa_raw rows - excluded_uncond n",
    )

    # --- G10-4: 掃引アーティファクトの存在 ---
    sweep_rows = _read_csv(stats_dir / f"ontarget_sweep_{gen_id}.csv")
    if sweep_rows is None:
        result.add("g10_4_sweep_artifacts_exist", "FAIL", note="ontarget_sweep_<gen_id>.csv not found")
    else:
        n_tol = len({r["tol_eV"] for r in sweep_rows})
        n_evalpoint = len({r["evalpoint"] for r in sweep_rows})
        n_scope = len({r["scope"] for r in sweep_rows})
        ok4 = n_tol == 60 and n_evalpoint == 2 and n_scope == 4
        result.add(
            "g10_4_sweep_artifacts_exist",
            "PASS" if ok4 else "FAIL",
            value={"n_tol_unique": n_tol, "n_evalpoint_unique": n_evalpoint, "n_scope_unique": n_scope},
            threshold="tol_eV unique count == 60; evalpoint unique count == 2; scope unique count == 4",
        )

    # --- G10-5: セル固定の自己検証 ---
    cell_drift_max = eval_cfg.get("relax_generated", {}).get("cell_drift_max_A")
    if relax_summary_rows is None:
        result.add("g10_5_cell_fixed", "FAIL", note="relax_generated_summary.csv not found")
    elif cell_drift_max is None:
        result.add("g10_5_cell_fixed", "FAIL", note="evaluate.relax_generated.cell_drift_max_A is unset")
    else:
        drifts = [float(r["cell_drift_A"]) for r in relax_summary_rows if r.get("cell_drift_A")]
        max_drift = max(drifts) if drifts else None
        ok5 = max_drift is not None and max_drift < cell_drift_max
        result.add(
            "g10_5_cell_fixed",
            "PASS" if ok5 else "FAIL",
            value=max_drift,
            threshold=f"< {cell_drift_max}",
        )

    # --- G10-6: 切り出し原子数 ---
    n_top_range = eval_cfg.get("relax_generated", {}).get("n_top_range")
    topn_dir = out_dir / "topn"
    if n_top_range is None:
        result.add("g10_6_topn_atom_count", "FAIL", note="evaluate.relax_generated.n_top_range is unset")
    elif not topn_dir.exists():
        result.add("g10_6_topn_atom_count", "FAIL", note=f"{topn_dir} not found")
    else:
        from ase.io import read as ase_read

        cifs = sorted(topn_dir.rglob("*.cif"))
        counts = [len(ase_read(str(p))) for p in cifs]
        out_of_range = [n for n in counts if not (n_top_range[0] <= n <= n_top_range[1])]
        ok6 = bool(cifs) and not out_of_range
        result.add(
            "g10_6_topn_atom_count",
            "PASS" if ok6 else "FAIL",
            value={"n_cifs": len(cifs), "n_out_of_range": len(out_of_range), "distribution_min_max": [min(counts), max(counts)] if counts else None},
            threshold=f"all in {n_top_range}",
        )

    # --- G10-7: 緩和収束率（FLAG のみ。FAIL 力なし）---
    flag_floor = eval_cfg.get("gates", {}).get("g10_relax_converged_flag_floor")
    if relax_summary_rows is None:
        result.add("g10_7_relax_converged_rate", "FAIL", note="relax_generated_summary.csv not found")
    elif flag_floor is None:
        # silent fallback 禁止（LESSONS C1）: 閾値未設定は PASS へ逃がさず FAIL。
        result.add("g10_7_relax_converged_rate", "FAIL", note="evaluate.gates.g10_relax_converged_flag_floor is unset")
    else:
        conv_rows = [r for r in relax_summary_rows if r.get("converged") in ("True", "False")]
        n_all = len(conv_rows)
        k_all = sum(1 for r in conv_rows if _bool(r["converged"]))
        mean_all = (k_all / n_all) if n_all else None
        ci_all = _wilson_ci(k_all, n_all)

        by_cond: dict[str, list[dict[str, str]]] = {}
        by_facet: dict[str, list[dict[str, str]]] = {}
        for r in conv_rows:
            by_cond.setdefault(r["cond"], []).append(r)
            by_facet.setdefault(r["facet"], []).append(r)
        cond_rates = {c: round(sum(1 for r in rs if _bool(r["converged"])) / len(rs), 4) for c, rs in by_cond.items()}
        facet_rates = {fa: round(sum(1 for r in rs if _bool(r["converged"])) / len(rs), 4) for fa, rs in by_facet.items()}

        excl_uncond_rows = [r for r in conv_rows if r["cond"] != "uncond"]
        n_excl = len(excl_uncond_rows)
        k_excl = sum(1 for r in excl_uncond_rows if _bool(r["converged"]))
        mean_excl = (k_excl / n_excl) if n_excl else None

        notes = []
        if mean_all is not None and mean_all < flag_floor:
            if ci_all[1] < flag_floor:
                notes.append(f"FLAG: mean(converged)={mean_all:.4f} < {flag_floor}（CI上限もfloor未満、確定）")
            else:
                notes.append(f"FLAG: mean(converged)={mean_all:.4f} < {flag_floor}（CIがfloorをまたぐ、境界）")
        result.add(
            "g10_7_relax_converged_rate",
            "PASS",
            value={
                "mean_all": round(mean_all, 4) if mean_all is not None else None,
                "ci_wilson95_all": [round(c, 4) for c in ci_all],
                "n_all": n_all,
                "by_cond": cond_rates,
                "by_facet": facet_rates,
                "mean_excl_uncond": round(mean_excl, 4) if mean_excl is not None else None,
                "n_excl_uncond": n_excl,
            },
            threshold=f"FLAG if mean(converged) < {flag_floor} (no FAIL power)",
            note="; ".join(notes) if notes else "no flags",
        )

    # --- G10-8: 閾値の出所 ---
    sigma_train_path = PROJECT_ROOT / "04_dataset" / "output" / "sigma_train.json"
    manifest_path = stats_dir / f"dft_selection_manifest_{gen_id}.json"
    ontarget_cfg = eval_cfg.get("ontarget", {})
    tol_select_sigma = ontarget_cfg.get("tol_select_sigma")
    grep_result = subprocess.run(
        ["grep", "-rnE", r"0\.2212|0\.0496|0\.0221|0\.0223",
         str(PROJECT_ROOT / "10_evaluate" / "scripts"), str(PROJECT_ROOT / "gates.py")],
        capture_output=True, text=True,
    )
    hardcode_hits = [line for line in grep_result.stdout.splitlines() if line.strip()]
    if not sigma_train_path.exists() or not manifest_path.exists() or tol_select_sigma is None:
        result.add(
            "g10_8_threshold_provenance",
            "FAIL",
            note="sigma_train.json / dft_selection_manifest / evaluate.ontarget.tol_select_sigma missing",
        )
    else:
        with open(sigma_train_path, encoding="utf-8") as f:
            sigma_data = json.load(f)
        with open(manifest_path, encoding="utf-8") as f:
            manifest_data = json.load(f)
        sigma_train_eV = sigma_data.get("sigma_train_eV")
        manifest_sigma = manifest_data.get("sigma_train_eV")
        manifest_tol_select = manifest_data.get("tol_select_eV_registered")
        expected_tol_select = tol_select_sigma * sigma_train_eV if sigma_train_eV is not None else None
        sigma_match = sigma_train_eV is not None and manifest_sigma == sigma_train_eV
        tol_match = (
            expected_tol_select is not None
            and manifest_tol_select is not None
            and abs(manifest_tol_select - expected_tol_select) <= 1e-12 * max(abs(expected_tol_select), 1e-30)
        )
        ok8 = sigma_match and tol_match and not hardcode_hits
        result.add(
            "g10_8_threshold_provenance",
            "PASS" if ok8 else "FAIL",
            value={
                "sigma_train_json_value": sigma_train_eV,
                "manifest_sigma_train_eV": manifest_sigma,
                "sigma_match": sigma_match,
                "manifest_tol_select_eV_registered": manifest_tol_select,
                "expected_tol_select_eV": expected_tol_select,
                "tol_select_match": tol_match,
                "hardcode_grep_hits": len(hardcode_hits),
            },
            threshold="manifest sigma_train_eV == sigma_train.json value; "
            "tol_select_eV_registered == tol_select_sigma*sigma_train_eV (rel err<=1e-12); "
            "0 hardcode grep hits",
            note=None if not hardcode_hits else f"hardcode hits: {hardcode_hits[:5]}",
        )

    # --- G10-9: ロバストネス（FLAG のみ。FAIL 力なし）---
    rho_floor = ontarget_cfg.get("robustness_rho_floor")
    tol_report_sigma = ontarget_cfg.get("tol_report_sigma")
    robustness_factors = ontarget_cfg.get("robustness_factors")
    if sweep_rows is None or rho_floor is None or tol_report_sigma is None or not robustness_factors:
        result.add(
            "g10_9_robustness",
            "PASS",
            note="FLAG: cannot compute (missing ontarget_sweep_<gen_id>.csv or evaluate.ontarget.{robustness_rho_floor,tol_report_sigma,robustness_factors})",
        )
    elif not sigma_train_path.exists():
        result.add("g10_9_robustness", "PASS", note="FLAG: sigma_train.json not found")
    else:
        with open(sigma_train_path, encoding="utf-8") as f:
            sigma_train_eV = json.load(f).get("sigma_train_eV")
        tol_report = tol_report_sigma * sigma_train_eV

        def _cond_rates(evalpoint: str, tol_target: float) -> dict[str, float]:
            series: dict[str, list[tuple[float, float]]] = {}
            for r in sweep_rows:
                if r["evalpoint"] != evalpoint or r["scope"] != "cond":
                    continue
                series.setdefault(r["scope_value"], []).append((float(r["tol_eV"]), float(r["rate"]) if r["rate"] not in (None, "", "None") else None))
            out: dict[str, float] = {}
            for cond, pts in series.items():
                closest = min(pts, key=lambda t: abs(t[0] - tol_target))
                if closest[1] is not None:
                    out[cond] = closest[1]
            return out

        try:
            from scipy.stats import spearmanr

            def _spearman(xs: list[float], ys: list[float]) -> float | None:
                if len(xs) < 2:
                    return None
                return float(spearmanr(xs, ys)[0])
        except ImportError:  # pragma: no cover - scipy expected present
            def _spearman(xs: list[float], ys: list[float]) -> float | None:
                return None

        g10_9_detail: dict[str, Any] = {"tol_report_eV": tol_report}
        flagged_any = False
        for evalpoint in sorted({r["evalpoint"] for r in sweep_rows}):
            rates_report = _cond_rates(evalpoint, tol_report)
            conds = sorted(rates_report)
            per_factor: dict[str, Any] = {}
            for factor in robustness_factors:
                rates_f = _cond_rates(evalpoint, tol_report * factor)
                xs = [rates_report[c] for c in conds if c in rates_f]
                ys = [rates_f[c] for c in conds if c in rates_f]
                rho = _spearman(xs, ys) if len(xs) == len(conds) and len(xs) >= 2 else None
                flagged = rho is None or rho < rho_floor
                flagged_any = flagged_any or flagged
                per_factor[str(factor)] = {"tol_eV": tol_report * factor, "rho": round(rho, 4) if rho is not None else None, "n_conds": len(xs), "flagged": flagged}
            g10_9_detail[evalpoint] = per_factor
        note9 = f"FLAG: rho < {rho_floor} for at least one (evalpoint, factor)" if flagged_any else "no flags"
        result.add(
            "g10_9_robustness",
            "PASS",
            value=g10_9_detail,
            threshold=f"FLAG if rho < {rho_floor} at tol_report x {{0.5,1.5}} (no FAIL power)",
            note=note9,
        )

    # --- G10-10: 非Pt構造の下流整合（r2追加。設計図13 §12 r2-5、§9-1）---
    epa_raw_rows_full = _read_csv(PROJECT_ROOT / "08_epa_raw" / "output" / gen_id / "epa_raw.csv")
    nonpt_lookup: dict[tuple[str, str], int] = {}
    if epa_raw_rows_full is not None:
        for r in epa_raw_rows_full:
            nonpt_lookup[(r["id"], r["cond"])] = int(r["n_nonPt"])

    g10_10_detail: dict[str, Any] = {}
    g10_10_ok = True

    # (a): novelty_unique_<phase>_<gen_id>.csv の n_nonPt>0 件数が、epa_raw.csv を
    # そのCSV自身の (id, cond) 集合に制限した n_nonPt>0 件数と一致するか。
    # 23 という実測値はコードにハードコードせず、epa_raw.csv から都度算出する。
    if epa_raw_rows_full is None:
        g10_10_ok = False
        g10_10_detail["a"] = "epa_raw.csv not found"
    else:
        for phase in ("prerelax", "postrelax"):
            rows = _read_csv(stats_dir / f"novelty_unique_{phase}_{gen_id}.csv")
            if rows is None:
                g10_10_ok = False
                g10_10_detail[f"a_{phase}"] = "file not found"
                continue
            if rows and "n_nonPt" not in rows[0]:
                g10_10_ok = False
                g10_10_detail[f"a_{phase}"] = "n_nonPt column missing"
                continue
            n_nonpt_pos_in_csv = sum(1 for r in rows if int(r["n_nonPt"]) > 0)
            phase_keys = {(r["id"], r["cond"]) for r in rows}
            missing_keys = [key for key in phase_keys if key not in nonpt_lookup]
            n_nonpt_pos_expected = sum(1 for key in phase_keys if nonpt_lookup.get(key, 0) > 0)
            a_ok = (not missing_keys) and (n_nonpt_pos_in_csv == n_nonpt_pos_expected)
            g10_10_detail[f"a_{phase}"] = {
                "n_nonpt_gt0_in_csv": n_nonpt_pos_in_csv,
                "n_nonpt_gt0_expected_from_epa_raw": n_nonpt_pos_expected,
                "n_missing_keys_in_epa_raw": len(missing_keys),
                "ok": a_ok,
            }
            g10_10_ok = g10_10_ok and a_ok

    # (b): dft_candidates_<gen_id>.csv の全行が n_nonPt == 0。
    dft_candidates_rows = _read_csv(stats_dir / f"dft_candidates_{gen_id}.csv")
    if dft_candidates_rows is None:
        g10_10_ok = False
        g10_10_detail["b"] = "dft_candidates_<gen_id>.csv not found"
    elif dft_candidates_rows and "n_nonPt" not in dft_candidates_rows[0]:
        g10_10_ok = False
        g10_10_detail["b"] = "n_nonPt column missing in dft_candidates.csv"
    else:
        n_nonzero = sum(1 for r in dft_candidates_rows if int(r["n_nonPt"]) != 0)
        b_ok = n_nonzero == 0
        g10_10_detail["b"] = {"n_rows": len(dft_candidates_rows), "n_nonzero_n_nonPt": n_nonzero, "ok": b_ok}
        g10_10_ok = g10_10_ok and b_ok

    # (c): condfollow_{raw,postrelax}_<gen_id>.csv に composition の3値がそろう。
    for evalpoint_name in ("raw", "postrelax"):
        rows = _read_csv(stats_dir / f"condfollow_{evalpoint_name}_{gen_id}.csv")
        if rows is None:
            g10_10_ok = False
            g10_10_detail[f"c_{evalpoint_name}"] = "file not found"
            continue
        if rows and "composition" not in rows[0]:
            g10_10_ok = False
            g10_10_detail[f"c_{evalpoint_name}"] = "composition column missing"
            continue
        comps = {r["composition"] for r in rows}
        expected = {"pure_pt", "has_nonpt", "all"}
        c_ok = expected.issubset(comps)
        g10_10_detail[f"c_{evalpoint_name}"] = {"composition_values": sorted(comps), "ok": c_ok}
        g10_10_ok = g10_10_ok and c_ok

    result.add(
        "g10_10_nonpt_downstream_consistency",
        "PASS" if g10_10_ok else "FAIL",
        value=g10_10_detail,
        threshold="(a) novelty_unique n_nonPt>0 count == epa_raw.csv restricted to same (id,cond) "
        "universe; (b) dft_candidates all n_nonPt==0; (c) condfollow composition has "
        "pure_pt/has_nonpt/all",
    )

    # --- D10-A: ナイフエッジ診断（判定なし。報告のみ）---
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            manifest_data = json.load(f)
        result.add(
            "d10a_knife_edge_diagnostic",
            "PASS",
            value={
                "knife_edge_triggered": manifest_data.get("knife_edge_triggered"),
                "knife_edge_measurements": manifest_data.get("knife_edge_measurements"),
                "plateau_center_eV": manifest_data.get("plateau_center_eV"),
            },
            note="diagnostic only, no PASS/FAIL power",
        )
    else:
        result.add("d10a_knife_edge_diagnostic", "PASS", note="dft_selection_manifest not found; nothing to report")

    # --- D10-B: novelty/unique 率の分布（判定なし。報告のみ）---
    d10b_detail: dict[str, Any] = {}
    for phase in ("prerelax", "postrelax"):
        rows = _read_csv(stats_dir / f"novelty_unique_{phase}_{gen_id}.csv")
        if rows is None:
            d10b_detail[phase] = "file not found"
            continue
        n_all = len(rows)
        k_novel = sum(1 for r in rows if _bool(r["novel"]))
        k_unique = sum(1 for r in rows if _bool(r["novel"]) and _bool(r["unique"]))
        excl = [r for r in rows if r["cond"] != "uncond"]
        n_excl = len(excl)
        k_novel_excl = sum(1 for r in excl if _bool(r["novel"]))
        d10b_detail[phase] = {
            "n_all": n_all,
            "novel_rate_all": round(k_novel / n_all, 4) if n_all else None,
            "novel_rate_ci95_all": [round(c, 4) for c in _wilson_ci(k_novel, n_all)],
            "unique_rate_all": round(k_unique / n_all, 4) if n_all else None,
            "n_excl_uncond": n_excl,
            "novel_rate_excl_uncond": round(k_novel_excl / n_excl, 4) if n_excl else None,
        }
    result.add("d10b_novelty_unique_distribution", "PASS", value=d10b_detail, note="diagnostic only, no PASS/FAIL power")

    # --- D10-C: RMSD 2群比較（報告完全性のみ判定。統計結果自体は判定しない）---
    test_json_path = stats_dir / f"rmsd_test_{gen_id}.json"
    if not test_json_path.exists():
        result.add("d10c_rmsd_two_tests", "PASS", note="FLAG: rmsd_test_<gen_id>.json not found")
    else:
        with open(test_json_path, encoding="utf-8") as f:
            rmsd_test = json.load(f)
        comparisons = rmsd_test.get("comparisons", [])
        ids_present = {c.get("id") for c in comparisons}
        has_c1 = "C1_uncond_vs_cond" in ids_present
        has_c2 = "C2_novel_vs_nonnovel" in ids_present
        n_comparisons = rmsd_test.get("n_comparisons")
        report_ok = has_c1 and has_c2 and n_comparisons == 2
        result.add(
            "d10c_rmsd_two_tests",
            "PASS",
            value={"has_C1": has_c1, "has_C2": has_c2, "n_comparisons": n_comparisons, "comparisons": comparisons},
            threshold="both C1_uncond_vs_cond and C2_novel_vs_nonnovel present; n_comparisons==2",
            note="no flags" if report_ok else "FLAG: incomplete reporting (missing C1/C2 or n_comparisons != 2)",
        )


# 設計図26 §3-2 J-6-1: G11-5（パイロット×本投入の突合）のパイロット台帳。
# 本設計図に凍結する固定値であり、stage11_selection_manifest.json の
# pilot_id/pilot_cond（prepのたびに直近trackで上書きされる可変値。J-5-1と
# 同型の病理）は使わない。ref_tracks は参照先 dft_epa_{t}.csv の合算対象
# （D は gen_37 の行が healed 側の帳簿にあるため D∪healed の合算参照。
# healed は healed 単独）。V はパイロット運用なし（None＝N/A）。
# モジュールレベル定数にしているのは、G11-5 の受け入れ条件 A-J6-2(b)
# （台帳が存在しない id を指すケースの反証）が、実データを一切改変せず
# この定数のみを一時的に差し替えて検証できるようにするため。
_G11_5_PILOT_LEDGER: dict[str, dict[str, Any] | None] = {
    "D": {"id": "gen_37", "cond": "epa_-4.8", "ref_tracks": ("D", "healed")},
    "healed": {"id": "gen_125", "cond": "epa_-4.8", "ref_tracks": ("healed",)},
    "V": None,
}


def _gate_11_dft_track_g(
    config: dict[str, Any], result: GateResult, project_root: Path | None = None
) -> None:
    """設計図38 §3-4 手順6: Track G の gate（4 検査。D/healed/V の検査とは独立）。

    G11-G1 Track G の全計算が収束 / G11-G2 件数（ref 10・ksp 1・cand = dft_candidates_G.csv の
    dft_existing=False の件数）/ G11-G3 clean_110 の固定原子 45 個が POSCAR で F F F /
    G11-G4 入力根（relax_trackg/）の入力ディレクトリ数が dft_trackg_energies.csv の Track G 行数と一致。
    読む正本は collect が書く `dft_trackg_energies.csv`（接尾辞なしの既存ファイルは読まない）。
    """
    import csv
    import re

    root = project_root or PROJECT_ROOT
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        result.add("g11_gen_id_set_G", "FAIL", note="registry.gen_id is unset (null)")
        return
    out_dir = root / "11_dft" / "output" / str(gen_id)
    run_root = out_dir / "relax_trackg"
    csv_path = out_dir / "dft_trackg_energies.csv"
    if not csv_path.exists():
        for n in ("g11_G1_all_converged_G", "g11_G2_counts_G", "g11_G3_clean110_fixed_G", "g11_G4_inputs_root_G"):
            result.add(n, "FAIL", note=f"{csv_path.name} not found (run collect --track G first)")
        return
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    g_rows = [r for r in rows if r["kind"].startswith("G_")]

    # G1: 全計算が収束
    not_conv = [r["name"] for r in g_rows if r["converged"] != "True"]
    result.add(
        "g11_G1_all_converged_G", "PASS" if (g_rows and not not_conv) else "FAIL",
        value={"n_track_g": len(g_rows), "n_not_converged": len(not_conv), "not_converged": not_conv[:10]},
        threshold="Track G の全行（G_ref/G_ksp/G_cand）が converged（relax: reached required accuracy、sp: 電子ループ<NELM）",
    )

    # G2: 件数
    sys.path.insert(0, str(root / "11_dft" / "scripts"))
    import make_inputs

    exp_ref = [s["name"] for s in make_inputs.build_track_g_calc_specs(config, "ref")]
    exp_ksp = [s["name"] for s in make_inputs.build_track_g_calc_specs(config, "ksp")]
    cand_csv = root / "10_evaluate" / "output" / str(gen_id) / "delta_gamma" / "dft_candidates_G.csv"
    n_cand_expected = None
    if cand_csv.exists():
        with open(cand_csv, newline="", encoding="utf-8") as f:
            n_cand_expected = sum(1 for r in csv.DictReader(f) if r["dft_existing"] in ("False", "false", "0"))
    got = {k: sorted(r["name"] for r in g_rows if r["kind"] == k) for k in ("G_ref", "G_ksp", "G_cand")}
    ok2 = (
        got["G_ref"] == sorted(exp_ref) and got["G_ksp"] == sorted(exp_ksp)
        and n_cand_expected is not None and len(got["G_cand"]) == n_cand_expected
    )
    result.add(
        "g11_G2_counts_G", "PASS" if ok2 else "FAIL",
        value={"n_ref": len(got["G_ref"]), "n_ref_expected": len(exp_ref), "n_ksp": len(got["G_ksp"]),
               "n_ksp_expected": len(exp_ksp), "n_cand": len(got["G_cand"]), "n_cand_expected": n_cand_expected},
        threshold="ref 10（clean_110・バルク 16^3 の 8 点・bulk_k20）・ksp 1 の名前が揃い、cand 件数 == "
                  "dft_candidates_G.csv の dft_existing=False の件数",
    )

    # G3: clean_110 の固定原子 45 個が F F F
    nfix = config.get("evaluate", {}).get("relax_generated", {}).get("nfix")
    poscar = run_root / "clean_110" / "POSCAR"
    n_fff = None
    if poscar.exists():
        n_fff = sum(1 for ln in poscar.read_text().splitlines() if re.search(r"\sF\s+F\s+F\s*$", ln))
    result.add(
        "g11_G3_clean110_fixed_G", "PASS" if (n_fff is not None and n_fff == nfix) else "FAIL",
        value={"n_FFF": n_fff, "nfix": nfix}, threshold="POSCAR の F F F 行数 == evaluate.relax_generated.nfix",
    )

    # G4: 入力根の分岐（inputs 根 = relax_trackg/）
    n_dirs = sum(1 for r in g_rows if (run_root / r["name"] / "POSCAR").exists())
    result.add(
        "g11_G4_inputs_root_G", "PASS" if (g_rows and n_dirs == len(g_rows)) else "FAIL",
        value={"n_track_g_rows": len(g_rows), "n_dirs_with_POSCAR": n_dirs},
        threshold="Track G の各行に対応する relax_trackg/<name>/POSCAR が存在する",
    )


def gate_11_dft(config: dict[str, Any], result: GateResult, track: str | None = None) -> None:
    """G11-1..G11-5 + D11-A/D11-B: Stage 11 DFT gates.

    Design reference: docs/design/14_stage11_dft.md §9-1 (正本表)、
    設計図26 §3-2（J-1〜J-5。track対応・G11-1母集団再定義）。

    `track`（"D"/"healed"/"V"）は必須。呼び出し側（`main()`）が
    `--stage 11_dft` のとき `--track` 省略を sys.exit するが、本関数を直接
    呼ぶ経路のためにここでも二重に弾く（LESSONS C1）。読み込むファイルは
    `dft_epa_{track}.csv` / `mace_vs_dft_stats_{track}.json`（接尾辞なし
    ファイルへのフォールバックは行わない・設計図26 J-2）。全チェック名に
    `_{track}` 接尾辞を付ける（設計図26 J-3。`runner.py:160-163` が gate
    JSON の最新1件しか見ないため、複数トラックのチェックを同一 JSON 内で
    共存させる必要がある。トラック間の引き継ぎは `main()` 側の
    `_merge_inherited_track_checks()` が行う・J-4）。

    G11-1（件数整合）の母集団定義は設計図26 J-5（2026-08-15 D4 ユーザー裁定
    ＝案C「トラック別＋合算恒等」）で確定した。台帳は
    `track_assignment.csv`（D/healed。track列でフィルタ）/
    `track_v_assignment.csv`（V。`selected=="True"` 行）とし、
    `stage11_selection_manifest.json` の `n_selected` は使わない（J-5-1。
    prep のたびに直近トラックで上書きされる可変値のため）。per-track
    三者一致に加え、D+healed の合算恒等 `g11_1_union_identity`（track接尾辞
    なし・毎回ディスクから再計算・非inherited）を新設する（J-5-3）。

    FLAG は既存ゲートの流儀（G7-5r / D7-A / D7-B / G10-*）に合わせ、
    status="PASS" + note先頭"FLAG: "で表現する。閾値がyamlに無ければ
    PASSへフォールバックさせずFAILにする（LESSONS C1）。
    """
    import csv

    if not track:
        sys.exit(
            "ERROR: gate_11_dft: track is required "
            "(design 26 §3-2 J-1; no default, no config.dft.track fallback)."
        )

    if track == "G":
        # 設計図38 §3-4 手順6: Track G は専用の検査（D/healed/V のコード経路には触れない）。
        _gate_11_dft_track_g(config, result)
        return

    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        result.add(f"g11_gen_id_set_{track}", "FAIL", note="registry.gen_id is unset (null)")
        return
    gen_id = str(gen_id)

    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    dft_cfg = config.get("dft", {})

    def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
        if n == 0:
            return (0.0, 0.0)
        phat = k / n
        denom = 1 + z * z / n
        center = phat + z * z / (2 * n)
        margin = z * ((phat * (1 - phat) / n + z * z / (4 * n * n)) ** 0.5)
        return ((center - margin) / denom, (center + margin) / denom)

    def _bootstrap_mae_ci(deltas: list[float], seed: int, n_boot: int = 10000) -> tuple[float, float]:
        if len(deltas) < 2:
            return (float("nan"), float("nan"))
        import numpy as np

        rng = np.random.default_rng(seed)
        arr = np.asarray(deltas, dtype=float)
        n = len(arr)
        stats = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            stats[b] = np.mean(np.abs(arr[idx]))
        lo, hi = np.percentile(stats, [2.5, 97.5])
        return float(lo), float(hi)

    def _read_csv(path: Path) -> list[dict[str, str]] | None:
        if not path.exists():
            return None
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    # 設計図26 §3-2 J-2: track接尾辞付きファイルを読む(接尾辞なしdft_epa.csv
    # へのフォールバックは行わない)。G11-1のn_epa_rows(J-5-2)にも用いる。
    # (旧 stage11_selection_manifest.json の読み込みはG11-5専用の前処理
    # だったが、J-6でmanifest.pilot_id/pilot_condを使わなくなったため削除。
    # 他ゲートでは使用されていないことを実装前にgrepで確認済み。)
    epa_rows = _read_csv(out_dir / f"dft_epa_{track}.csv")

    # --- G11-1: 件数三者一致（設計図26 J-5。D4裁定=案C「トラック別＋合算
    # 恒等」で確定。台帳はtrack_assignment.csv(D/healed)/
    # track_v_assignment.csv(V)。manifest.n_selectedはJ-5-1により不使用
    # =prepのたびに直近trackで上書きされる可変値のため） ---
    def _ledger_pairs_for_track(t: str) -> list[tuple[str, str]] | None:
        """台帳の (cond, id) 一覧。D/healed は track_assignment.csv の
        track列一致行、V は track_v_assignment.csv の selected=="True" 行
        （J-5-1）。台帳ファイルが無ければ None。"""
        if t in ("D", "healed"):
            rows = _read_csv(out_dir / "track_assignment.csv")
            if rows is None:
                return None
            return [(r["cond"], r["id"]) for r in rows if r.get("track") == t]
        rows = _read_csv(out_dir / "track_v_assignment.csv")
        if rows is None:
            return None
        return [(r["cond"], r["id"]) for r in rows if r.get("selected") == "True"]

    ledger_file = "track_assignment.csv" if track in ("D", "healed") else "track_v_assignment.csv"
    ledger_pairs = _ledger_pairs_for_track(track)
    if ledger_pairs is None or epa_rows is None:
        result.add(
            f"g11_1_count_consistency_{track}", "FAIL",
            note=f"{ledger_file} or dft_epa_{track}.csv not found",
        )
    else:
        n_ledger = len(ledger_pairs)
        # J-5-2: 入力根のうち台帳(cond,id)に一致するディレクトリ数
        # (根の全ディレクトリ数ではない。inputs/はD+healedの37件同居のため)。
        inputs_root = out_dir / ("inputs" if track in ("D", "healed") else "inputs_trackv")
        n_input_dirs = sum(
            1 for cond, cand_id in ledger_pairs
            if (inputs_root / cond / cand_id / "POSCAR").exists()
        )
        n_epa_rows = len(epa_rows)
        ok = n_ledger == n_input_dirs == n_epa_rows
        result.add(
            f"g11_1_count_consistency_{track}",
            "PASS" if ok else "FAIL",
            value={"n_ledger": n_ledger, "n_input_dirs": n_input_dirs, "n_epa_rows": n_epa_rows},
            threshold=(
                f"{ledger_file} 台帳の (cond,id) 該当行数 == 台帳(cond,id)に一致する"
                f"{inputs_root.name}/ 配下ディレクトリ数 == dft_epa_{track}.csv 行数"
                "（設計図26 J-5-1/J-5-2）"
            ),
        )

    # --- 補助: 合算恒等 g11_1_union_identity（設計図26 J-5-3・新設）。
    # trackに依らず毎回ディスクからD+healedを再計算する(非inherited)。
    # Vは目的が異なる(MLIP精度検証)ため合算に含めない。
    ledger_all = _read_csv(out_dir / "track_assignment.csv")
    epa_d_union = _read_csv(out_dir / "dft_epa_D.csv")
    epa_healed_union = _read_csv(out_dir / "dft_epa_healed.csv")
    if ledger_all is None or epa_d_union is None or epa_healed_union is None:
        missing = [
            name for name, rows in (
                ("track_assignment.csv", ledger_all),
                ("dft_epa_D.csv", epa_d_union),
                ("dft_epa_healed.csv", epa_healed_union),
            ) if rows is None
        ]
        result.add(
            "g11_1_union_identity", "PASS",
            note=f"FLAG: 判定不能（未検出: {', '.join(missing)}）。両CSVが揃うまでsilent skipしない（設計図26 J-5-3・C1/C20）",
        )
    else:
        n_ledger_total = len(ledger_all)
        n_epa_rows_d = len(epa_d_union)
        n_epa_rows_healed = len(epa_healed_union)
        ids_d = {(r["cond"], r["id"]) for r in epa_d_union}
        ids_healed = {(r["cond"], r["id"]) for r in epa_healed_union}
        overlap = ids_d & ids_healed
        sum_ok = (n_epa_rows_d + n_epa_rows_healed) == n_ledger_total
        disjoint_ok = not overlap
        ok = sum_ok and disjoint_ok
        result.add(
            "g11_1_union_identity",
            "PASS" if ok else "FAIL",
            value={
                "n_epa_rows_D": n_epa_rows_d,
                "n_epa_rows_healed": n_epa_rows_healed,
                "sum": n_epa_rows_d + n_epa_rows_healed,
                "n_ledger_total": n_ledger_total,
                "n_overlap": len(overlap),
                "overlap_sample": sorted(overlap)[:10],
            },
            threshold=(
                "n_epa_rows_D + n_epa_rows_healed == track_assignment.csv 全行数（=候補全数37）"
                " かつ D/healed の (cond,id) 集合が互いに素（設計図26 J-5-3。V は対象外）"
            ),
        )

    # --- G11-2: DFT収束 ---
    if epa_rows is None:
        result.add(f"g11_2_dft_converged_{track}", "FAIL", note=f"dft_epa_{track}.csv not found")
    else:
        n_sel = len(epa_rows)
        n_conv = sum(1 for r in epa_rows if r.get("status") == "converged")
        rate = (n_conv / n_sel) if n_sel else None
        ci = _wilson_ci(n_conv, n_sel)
        if n_sel == 0:
            status, note = "FAIL", "n_selected == 0"
        elif rate == 1.0:
            status, note = "PASS", "no flags"
        elif rate is not None and rate >= 0.90 and n_conv >= 15:
            status, note = "PASS", f"FLAG: rate={rate:.4f} in [0.90,1.0) with n_converged={n_conv}>=15 (除外開示のうえ続行可)"
        else:
            status, note = "FAIL", f"rate={rate} n_converged={n_conv} below FLAG floor (0.90, n>=15)"
        result.add(
            f"g11_2_dft_converged_{track}",
            status,
            value={"n_converged": n_conv, "n_selected": n_sel, "rate": rate, "ci_wilson95": list(ci)},
            threshold="rate==1.0 PASS; rate>=0.90 and n_converged>=15 FLAG; else FAIL",
            note=note,
        )

    # --- G11-3: MACE-DFT EPA MAE ---
    if epa_rows is None:
        result.add(f"g11_3_mae_{track}", "FAIL", note=f"dft_epa_{track}.csv not found")
    else:
        conv_rows = [r for r in epa_rows if r.get("status") == "converged" and r.get("delta_eV") not in (None, "")]
        deltas = [float(r["delta_eV"]) for r in conv_rows]
        if not deltas:
            result.add(f"g11_3_mae_{track}", "FAIL", note="no converged rows with delta_eV")
        else:
            mae = sum(abs(d) for d in deltas) / len(deltas)
            bootstrap_seed = config.get("evaluate", {}).get("stats", {}).get("bootstrap_seed", 42)
            ci = _bootstrap_mae_ci(deltas, bootstrap_seed)
            facet_mae: dict[str, float | None] = {}
            for facet in sorted({r["facet"] for r in conv_rows}):
                ds = [float(r["delta_eV"]) for r in conv_rows if r["facet"] == facet]
                facet_mae[facet] = (sum(abs(d) for d in ds) / len(ds)) if ds else None

            if mae <= 0.050:
                if ci[1] > 0.050:
                    status, note = "PASS", f"FLAG: MAE点推定{mae:.4f}<=0.050だがbootstrap95%CI上限{ci[1]:.4f}が閾値を跨ぐ(§9-2)"
                else:
                    status, note = "PASS", "no flags"
            elif mae <= 0.100:
                status, note = "PASS", f"FLAG: MAE={mae:.4f} in (0.050,0.100] (定義齟齬を調査、ユーザー判断)"
            else:
                status, note = "FAIL", f"MAE={mae:.4f} > 0.100"
            result.add(
                f"g11_3_mae_{track}",
                status,
                value={
                    "mae_eV": mae, "n_converged": len(deltas),
                    "bootstrap_ci95": list(ci), "facet_mae_eV": facet_mae,
                },
                threshold="<=0.050 PASS; (0.050,0.100] FLAG; >0.100 FAIL; "
                "bootstrap95%CI上限>0.050ならPASSをFLAGへ降格(§9-2 CI意味論)",
                note=note,
            )

    # --- G11-4: 切り出し恒等 ---
    n_top_range = config.get("evaluate", {}).get("relax_generated", {}).get("n_top_range")
    post_relax_rows = _read_csv(PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "post_relax_epa.csv")
    if epa_rows is None or post_relax_rows is None or n_top_range is None:
        result.add(
            f"g11_4_cutout_identity_{track}", "FAIL",
            note=f"dft_epa_{track}.csv / post_relax_epa.csv not found, or evaluate.relax_generated.n_top_range unset",
        )
    else:
        post_relax_lookup = {(r["id"], r["cond"]): int(r["N_top"]) for r in post_relax_rows}
        conv_rows = [r for r in epa_rows if r.get("status") == "converged"]
        bad = []
        for r in conv_rows:
            n_top_dft = r.get("N_top")
            if n_top_dft in (None, ""):
                bad.append({"id": r["id"], "cond": r["cond"], "reason": "N_top missing"})
                continue
            n_top_dft_i = int(n_top_dft)
            n_top_mace = post_relax_lookup.get((r["id"], r["cond"]))
            if n_top_mace is None:
                bad.append({"id": r["id"], "cond": r["cond"], "reason": "no post_relax_epa.csv match"})
            elif n_top_dft_i != n_top_mace:
                bad.append({"id": r["id"], "cond": r["cond"], "reason": f"N_top_dft={n_top_dft_i} != N_top_mace={n_top_mace}"})
            elif not (n_top_range[0] <= n_top_dft_i <= n_top_range[1]):
                bad.append({"id": r["id"], "cond": r["cond"], "reason": f"N_top={n_top_dft_i} out of range {n_top_range}"})
        ok = bool(conv_rows) and not bad
        result.add(
            f"g11_4_cutout_identity_{track}",
            "PASS" if ok else "FAIL",
            value={"n_converged": len(conv_rows), "n_bad": len(bad), "bad": bad[:10]},
            threshold=f"all converged rows: N_top_dft == N_top_mace and N_top in {n_top_range}",
        )

    # --- G11-5: パイロット×本投入の突合（C8）【設計図26 J-6 で確定】。
    # 台帳は _G11_5_PILOT_LEDGER に凍結（J-6-1）。manifest.pilot_id/
    # pilot_cond は使わない。V はパイロット運用なし（None）。 ---
    pilot = _G11_5_PILOT_LEDGER.get(track)
    if pilot is None:
        result.add(
            f"g11_5_pilot_check_{track}", "PASS",
            note="N/A: no pilot operation for track V (bulk submission)",
        )
    else:
        pilot_id = pilot["id"]
        pilot_cond = pilot["cond"]
        ref_tracks = pilot["ref_tracks"]
        ref_desc = " ∪ ".join(f"dft_epa_{t}.csv" for t in ref_tracks)
        # 自トラック分は既に読み込み済みの epa_rows を再利用し、二重読みしない。
        ref_rows_by_track = {
            t: (epa_rows if t == track else _read_csv(out_dir / f"dft_epa_{t}.csv"))
            for t in ref_tracks
        }
        missing = [t for t, rows in ref_rows_by_track.items() if rows is None]
        if missing:
            result.add(
                f"g11_5_pilot_check_{track}", "FAIL",
                note=(
                    f"{', '.join(f'dft_epa_{t}.csv' for t in missing)} not found "
                    f"(pilot ref={ref_desc}, 設計図26 J-6-1 台帳)"
                ),
            )
        else:
            search_rows = [r for t in ref_tracks for r in ref_rows_by_track[t]]
            pilot_row = next(
                (r for r in search_rows if r["id"] == pilot_id and r["cond"] == pilot_cond), None
            )
            if pilot_row is None:
                result.add(
                    f"g11_5_pilot_check_{track}", "FAIL",
                    note=(
                        f"pilot id={pilot_id} cond={pilot_cond} not found in {ref_desc} "
                        f"(設計図26 J-6-1 台帳; pilot not collected)"
                    ),
                )
            elif pilot_row.get("status") != "converged" or pilot_row.get("delta_eV") in (None, ""):
                result.add(
                    f"g11_5_pilot_check_{track}", "FAIL",
                    value={"pilot_id": pilot_id, "pilot_cond": pilot_cond, "status": pilot_row.get("status")},
                    note=f"pilot status={pilot_row.get('status')!r} (not converged / no delta_eV)",
                )
            else:
                d = abs(float(pilot_row["delta_eV"]))
                if d <= 0.050:
                    status, note = "PASS", "no flags (本投入可)"
                elif d <= 0.100:
                    status, note = "PASS", f"FLAG: |delta_eV|={d:.4f} in (0.050,0.100] (投入前にユーザー報告)"
                else:
                    status, note = "FAIL", f"|delta_eV|={d:.4f} > 0.100 (本投入を保留しユーザー判断)"
                result.add(
                    f"g11_5_pilot_check_{track}", status,
                    value={"pilot_id": pilot_id, "pilot_cond": pilot_cond, "abs_delta_eV": d, "ref": ref_desc},
                    threshold="<=0.050 PASS(本投入可); (0.050,0.100] FLAG; >0.100 FAIL(停止)",
                    note=note,
                )

    # --- D11-A: MACE vs DFT 相関（診断のみ。FAIL力なし） ---
    # 設計図26 J-2: track接尾辞付きファイルを読む(接尾辞なしフォールバック無し)
    stats_path = out_dir / f"mace_vs_dft_stats_{track}.json"
    if stats_path.exists():
        with open(stats_path, encoding="utf-8") as f:
            stats = json.load(f)
        result.add(
            f"d11a_mace_vs_dft_correlation_{track}", "PASS",
            value={
                "pearson_r": stats.get("pearson_r"), "pearson_r_ci95": stats.get("pearson_r_ci95"),
                "spearman_rho": stats.get("spearman_rho"), "spearman_rho_ci95": stats.get("spearman_rho_ci95"),
                "n_converged": stats.get("n_converged"),
            },
            note="diagnostic only, no PASS/FAIL power",
        )
    else:
        result.add(
            f"d11a_mace_vs_dft_correlation_{track}", "PASS",
            note=f"mace_vs_dft_stats_{track}.json not found; nothing to report",
        )

    # --- D11-B: EPA_dft vs Stage 8 raw EPA（診断のみ） ---
    if stats_path.exists():
        with open(stats_path, encoding="utf-8") as f:
            stats = json.load(f)
        result.add(
            f"d11b_epa_dft_vs_stage8_raw_{track}", "PASS",
            value={"mae_epa_dft_vs_stage8_raw_eV": stats.get("mae_epa_dft_vs_stage8_raw_eV")},
            note="diagnostic only, no PASS/FAIL power",
        )
    else:
        result.add(
            f"d11b_epa_dft_vs_stage8_raw_{track}", "PASS",
            note=f"mace_vs_dft_stats_{track}.json not found; nothing to report",
        )


def gate_12_paper(config: dict[str, Any], result: GateResult) -> None:
    """G12: zero unresolved-flag grep hits / manifest ID on every reported number."""
    result.add("stub", "PASS", note="G12 stub")


GATE_FUNCTIONS: dict[str, Callable[[dict[str, Any], GateResult], None]] = {
    "00_raw": gate_00_raw,
    "01_enumerate": gate_01_enumerate,
    "02_dedup": gate_02_dedup,
    "03_relax": gate_03_relax,
    "04_dataset": gate_04_dataset,
    "05_cache": gate_05_cache,
    "06_finetune": gate_06_finetune,
    "07_generate": gate_07_generate,
    "08_epa_raw": gate_08_epa_raw,
    "09_reconstruct": gate_09_reconstruct,
    "10_evaluate": gate_10_evaluate,
    "11_dft": gate_11_dft,
    "12_paper": gate_12_paper,
}


def _merge_inherited_track_checks(result: GateResult, gen_id: str | None) -> None:
    """設計図26 §3-2 J-4。Stage 11 専用。`--track` は「今回追加/更新する
    トラック」を指す。同一 `gen_id` の直近（ファイル名のタイムスタンプ順で
    最新） gate JSON に載っていたチェックのうち、今回すでに書かれた名前
    （=今回のトラックのチェック、J-3 の `_{track}` 接尾辞で別名なので通常は
    重複しない）と重複しないものを `result.checks` へ引き継ぐ。

    `runner.py:160-163` は gates ディレクトリの最新1件のみを採用するため、
    本関数を通さないと過去に評価した他トラックのチェックが上流ゲート検査
    から消える（J-3 の理由）。

    引き継いだチェックには `inherited_from: <元の gate ファイル名>` を追加
    する（元の `status`/`value`/`threshold`/`note` は一切改変しない・
    A-G12）。引き継ぎ元が存在しなければ何もしない（今回のトラックのみを
    書く）。
    """
    if not gen_id:
        return
    gate_dir = PROJECT_ROOT / "gates" / "11_dft"
    if not gate_dir.exists():
        return
    candidates: list[tuple[str, dict[str, Any]]] = []
    for path in gate_dir.glob("gate_*.json"):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        if data.get("gen_id") != gen_id:
            continue
        candidates.append((path.name, data))
    if not candidates:
        return
    # ファイル名 `gate_<YYYYmmdd-HHMMSS>_<gen_id>.json` は文字列ソート=
    # 時系列ソートに一致する（`GateResult.save()` のtimestamp書式）。
    candidates.sort(key=lambda c: c[0])
    prev_name, prev_data = candidates[-1]
    prev_checks = prev_data.get("checks", {})
    for name, check in prev_checks.items():
        if name in result.checks:
            continue  # 今回のトラックのチェックが同名で存在する場合は引き継がない(今回優先)
        inherited = dict(check)
        inherited["inherited_from"] = prev_name
        result.checks[name] = inherited


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline gate checker")
    parser.add_argument("--stage", required=True, choices=list(GATE_FUNCTIONS.keys()))
    parser.add_argument(
        "--track", default=None, choices=["D", "healed", "V", "G"],
        help=(
            "--stage 11_dft のみ必須（design 26 §3-2 J-1）: dft_epa_{track}.csv / "
            "mace_vs_dft_stats_{track}.json を読む。省略時のフォールバックは無い"
            "（config.dft.track へも降りない）。11_dft 以外のステージでは無視される。"
        ),
    )
    args = parser.parse_args()

    config = load_config()
    gen_id = config.get("registry", {}).get("gen_id")
    result = GateResult(args.stage, gen_id=gen_id)

    if args.stage == "11_dft":
        # 設計図26 §3-2 J-1: --track 省略時のフォールバックは無い。
        if not args.track:
            sys.exit(
                "ERROR: --stage 11_dft requires --track {D,healed,V,G} "
                "(design 26 §3-2 J-1; no default, no config.dft.track fallback)."
            )
        gate_11_dft(config, result, track=args.track)
        _merge_inherited_track_checks(result, gen_id)  # 設計図26 J-4
    else:
        GATE_FUNCTIONS[args.stage](config, result)

    path, overall = result.save()
    print(f"Gate {args.stage}: {overall} -> {path}")
    sys.exit(0 if result.passed else 1)


if __name__ == "__main__":
    main()
