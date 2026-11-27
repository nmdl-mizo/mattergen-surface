#!/usr/bin/env python3
"""Stage 12 (12_paper) substage s5: generation of the 8 contents of the paper graph figures.

It is called from `runner.py --stage 12_paper -- --substage s5` (direct execution prohibited;
project execution rules). The contents generated:
  first 6 contents: epa_dist_train_vs_uncond / facet_composition_by_target / ridgeline_alltgt /
  ridgeline_transition / novelty_rates / rmsd_dist(+rmsd_dist_cdf)
  2 contents added later: dft_parity / dft_novel_validation
  (DFT validation series. The inputs are 11_dft/output/<gen_id>/dft_epa_{D,healed,V}.csv and
  12_paper/output/dft_validation_<gen_id>.json)

All consistency checks F1-F6 are run, and if even one FAILs no output is written and the exit code is non-zero.
In addition, the instrument calibration of C12 (does it fail on an input that must fail?) / C13 (does it pass on an input that must pass,
and the degenerate check with all facet rows set to "111") is measured with temporary destroyed copies under tmp/ and
recorded as `tmp/verify_s5_figs_probe.json`.

Design reference: docs/design/29_paper_figures_graphs.md §3, §3.2b, §5, §6
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGS_SCRIPT_DIR = Path(__file__).resolve().parent / "figs"
sys.path.insert(0, str(FIGS_SCRIPT_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common  # noqa: E402
import fig_dft_novel_validation  # noqa: E402
import fig_dft_parity  # noqa: E402
import fig_epa_dist_train_vs_uncond  # noqa: E402
import fig_facet_composition_by_target  # noqa: E402
import fig_novelty_rates  # noqa: E402
import fig_ridgeline_alltgt  # noqa: E402
import fig_ridgeline_transition  # noqa: E402
import fig_rmsd_dist  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "12_paper" / "output" / "figs"
TMP_PROBE_DIR = PROJECT_ROOT / "tmp" / "s5_figs_probe"
PROBE_JSON_PATH = PROJECT_ROOT / "tmp" / "verify_s5_figs_probe.json"


# ---------------------------------------------------------------------------
# retrieval of the yaml-injected parameters and a mutual consistency check
# ---------------------------------------------------------------------------


def _load_figs_config(config: dict[str, Any]) -> dict[str, Any]:
    cfg = config["paper"]["figs"]
    canonical_gen_id = config["paper"]["canonical_gen_id"]
    if cfg["gen_id"] != canonical_gen_id:
        sys.exit(
            f"ERROR: paper.figs.gen_id({cfg['gen_id']}) != paper.canonical_gen_id({canonical_gen_id})"
        )
    batch2_targets = config["paper"]["batch2"]["transition_targets_ev"]
    if list(cfg["transition_targets"]) != list(batch2_targets):
        sys.exit(
            f"ERROR: paper.figs.transition_targets({cfg['transition_targets']}) != "
            f"paper.batch2.transition_targets_ev({batch2_targets})"
        )
    return cfg


# ---------------------------------------------------------------------------
# F5: independent recomputation (recompute the sums of n etc. in the numbers.json of each figure from the source CSVs and cross-check)
# ---------------------------------------------------------------------------


def run_f5_independent_recompute(gen_id: str, all_numbers: dict[str, Any]) -> dict[str, Any]:
    paths = common.data_paths(gen_id)
    mismatches: dict[str, Any] = {}

    # 1) TRAIN per-facet counts
    train_fresh = pd.read_csv(paths["TRAIN"])
    train_fresh["facet"] = train_fresh["facet"].astype(int).astype(str)
    recompute_train = {fc: int((train_fresh["facet"] == fc).sum()) for fc in common.FACETS}
    original_train = all_numbers["epa_dist_train_vs_uncond"]["train"]["by_facet_n"]
    if recompute_train != original_train:
        mismatches["train_facet_counts"] = {"recomputed": recompute_train, "original": original_train}

    # 2) POST per-target row counts
    post_fresh = pd.read_csv(paths["POST"])
    targets = all_numbers["facet_composition_by_target"]["targets_ev"]
    recompute_post_n = {
        common.target_to_cond(t): int((post_fresh["cond"] == common.target_to_cond(t)).sum()) for t in targets
    }
    original_post_n = all_numbers["facet_composition_by_target"]["n_by_target"]
    if recompute_post_n != original_post_n:
        mismatches["post_n_by_target"] = {"recomputed": recompute_post_n, "original": original_post_n}

    # 3) number of novel at cond=uncond of NOV_PRE/NOV_POST
    nov_pre_fresh = pd.read_csv(paths["NOV_PRE"])
    nov_post_fresh = pd.read_csv(paths["NOV_POST"])

    def _rate_fresh(df: pd.DataFrame, cond: str) -> dict[str, int]:
        sub = df[df["cond"] == cond]
        novel = sub["novel"].astype(str).map({"True": True, "False": False})
        uniq = sub["unique"].astype(str).map({"True": True, "False": False})
        return {"n": int(len(sub)), "novel_count": int(novel.sum()), "novel_unique_count": int((novel & uniq).sum())}

    recompute_f3a_pre = _rate_fresh(nov_pre_fresh, "uncond")
    recompute_f3a_post = _rate_fresh(nov_post_fresh, "uncond")
    original_f3a = all_numbers["novelty_rates"]["f3a_uncond_pre_vs_post"]
    orig_pre = {k: original_f3a["prerelax"][k] for k in ("n", "novel_count", "novel_unique_count")}
    orig_post = {k: original_f3a["postrelax"][k] for k in ("n", "novel_count", "novel_unique_count")}
    if recompute_f3a_pre != orig_pre:
        mismatches["f3a_pre_uncond"] = {"recomputed": recompute_f3a_pre, "original": orig_pre}
    if recompute_f3a_post != orig_post:
        mismatches["f3a_post_uncond"] = {"recomputed": recompute_f3a_post, "original": orig_post}

    # 4) n of the two groups RMSD novel/non-novel
    rmsd_fresh = pd.read_csv(paths["RMSD_RAW"])
    nov_post_sub = nov_post_fresh[["id", "cond", "novel"]].copy()
    nov_post_sub["novel"] = nov_post_sub["novel"].astype(str).map({"True": True, "False": False})
    merged_fresh = rmsd_fresh.merge(nov_post_sub, on=["id", "cond"], how="inner")
    recompute_group_novel_n = int((merged_fresh["novel"] == True).sum())  # noqa: E712
    recompute_group_nonnovel_n = int((merged_fresh["novel"] == False).sum())  # noqa: E712
    original_group_novel_n = all_numbers["rmsd_dist"]["group_novel"]["n"]
    original_group_nonnovel_n = all_numbers["rmsd_dist"]["group_non_novel"]["n"]
    if recompute_group_novel_n != original_group_novel_n or recompute_group_nonnovel_n != original_group_nonnovel_n:
        mismatches["rmsd_groups"] = {
            "recomputed": {"novel": recompute_group_novel_n, "non_novel": recompute_group_nonnovel_n},
            "original": {"novel": original_group_novel_n, "non_novel": original_group_nonnovel_n},
        }

    return {"ok": not mismatches, "mismatches": mismatches}


# ---------------------------------------------------------------------------
# F6: consistency check of the DFT validation figures.
# (a) number of points of each track (the number of rows with status==converged in dft_epa_<track>.csv)
#     == n_converged of the stats JSON (dft_validation_<gen_id>.json) == yaml (paper.dft_validation.expected_n)
# (b) number of rows of structures_D == yaml (paper.dft_validation.novelty_expected_n)
# (c) the annotation (MAE/CI/n) of dft_parity is byte-equal to the transcription values of the dft_validation JSON
#     (no recomputation or re-rounding)
# ---------------------------------------------------------------------------


def run_f6_dft_consistency(
    dft_dfs: dict[str, Any], cfg_dft: dict[str, Any], parity_per_track: dict[str, Any]
) -> dict[str, Any]:
    validation = dft_dfs["VALIDATION_JSON"]
    tracks = list(cfg_dft["tracks"])
    mismatches: dict[str, Any] = {}

    per_track_point_count: dict[str, Any] = {}
    for t in tracks:
        n_csv = int((dft_dfs[t]["status"] == "converged").sum())
        n_json = int(validation["tracks"][t]["transcription"]["n_converged"])
        n_yaml = int(cfg_dft["expected_n"][t])
        per_track_point_count[t] = {
            "n_csv_converged": n_csv, "n_json_n_converged": n_json, "n_yaml_expected": n_yaml,
        }
        if not (n_csv == n_json == n_yaml):
            mismatches[f"track_{t}_point_count"] = per_track_point_count[t]

    n_structures_d = len(validation["structures_D"])
    expected_structures_d = int(cfg_dft["novelty_expected_n"])
    structures_d_check = {"n_structures_D": n_structures_d, "expected": expected_structures_d}
    if n_structures_d != expected_structures_d:
        mismatches["structures_D_row_count"] = structures_d_check

    annotation_byte_identical: dict[str, bool] = {}
    for t in tracks:
        ann = parity_per_track[t]["annotation"]
        json_t = validation["tracks"][t]["transcription"]
        for key in ("n_converged", "mae_eV", "mae_eV_ci95", "mae_meV"):
            a_val = ann[key]
            j_val = json_t[key]
            same = a_val == j_val
            annotation_byte_identical[f"{t}.{key}"] = bool(same)
            if not same:
                mismatches[f"annotation_{t}_{key}"] = {"annotation": a_val, "json": j_val}

    ok = not mismatches
    return {
        "ok": bool(ok),
        "per_track_point_count": per_track_point_count,
        "structures_D_row_count": structures_d_check,
        "annotation_byte_identical": annotation_byte_identical,
        "mismatches": mismatches,
    }


# ---------------------------------------------------------------------------
# main computation path (compute all figures in memory, confirm that all checks PASS, then write out)
# ---------------------------------------------------------------------------


def _compute_all(
    dfs: dict[str, Any], dft_dfs: dict[str, Any], cfg: dict[str, Any], cfg_dft: dict[str, Any]
) -> dict[str, Any]:
    f1 = common.check_f1_row_counts(dfs)

    r1 = fig_epa_dist_train_vs_uncond.run(dfs)
    r2 = fig_facet_composition_by_target.run(dfs)
    r3 = fig_ridgeline_alltgt.run(dfs)
    r4 = fig_ridgeline_transition.run(dfs, list(cfg["transition_targets"]))
    r5 = fig_novelty_rates.run(dfs)
    r6 = fig_rmsd_dist.run(dfs)
    r7 = fig_dft_parity.run(dft_dfs, cfg_dft)
    r8 = fig_dft_novel_validation.run(dft_dfs, cfg_dft)

    all_numbers: dict[str, Any] = {}
    all_figures: dict[str, Any] = {}
    module_checks: dict[str, Any] = {}
    for tag, r in (
        ("epa_dist_train_vs_uncond", r1), ("facet_composition_by_target", r2),
        ("ridgeline_alltgt", r3), ("ridgeline_transition", r4),
        ("novelty_rates", r5), ("rmsd_dist", r6),
        ("dft_parity", r7), ("dft_novel_validation", r8),
    ):
        all_numbers.update(r["numbers"])
        all_figures.update(r["figures"])
        module_checks[tag] = r["checks"]

    f5 = run_f5_independent_recompute(cfg["gen_id"], all_numbers)
    f6 = run_f6_dft_consistency(dft_dfs, cfg_dft, all_numbers["dft_parity"]["per_track"])

    # content_name -> the "checks" dict to be embedded in the numbers.json of this content
    checks_by_content: dict[str, dict[str, Any]] = {
        "epa_dist_train_vs_uncond": {
            "F1_row_counts": f1, "F5_independent_recompute": f5, "F6_dft_consistency": f6,
            **module_checks["epa_dist_train_vs_uncond"],
        },
        "facet_composition_by_target": {
            "F1_row_counts": f1, "F5_independent_recompute": f5, "F6_dft_consistency": f6,
            **module_checks["facet_composition_by_target"],
        },
        "ridgeline_alltgt": {
            "F1_row_counts": f1, "F5_independent_recompute": f5, "F6_dft_consistency": f6,
            **module_checks["ridgeline_alltgt"],
        },
        "ridgeline_transition": {
            "F1_row_counts": f1, "F5_independent_recompute": f5, "F6_dft_consistency": f6,
            **module_checks["ridgeline_transition"],
        },
        "novelty_rates": {
            "F1_row_counts": f1, "F5_independent_recompute": f5, "F6_dft_consistency": f6,
            **module_checks["novelty_rates"],
        },
        "rmsd_dist": {
            "F1_row_counts": f1, "F5_independent_recompute": f5, "F6_dft_consistency": f6,
            **module_checks["rmsd_dist"],
        },
        "rmsd_dist_cdf": {
            "F1_row_counts": f1, "F5_independent_recompute": f5, "F6_dft_consistency": f6,
            **module_checks["rmsd_dist"],
        },
        "dft_parity": {
            "F1_row_counts": f1, "F5_independent_recompute": f5, "F6_dft_consistency": f6,
            **module_checks["dft_parity"],
        },
        "dft_novel_validation": {
            "F1_row_counts": f1, "F5_independent_recompute": f5, "F6_dft_consistency": f6,
            **module_checks["dft_novel_validation"],
        },
    }

    all_ok = f1["ok"] and f5["ok"] and f6["ok"] and all(
        c["ok"] for module in module_checks.values() for c in module.values()
    )

    return {
        "all_numbers": all_numbers,
        "all_figures": all_figures,
        "checks_by_content": checks_by_content,
        "f1": f1,
        "f5": f5,
        "f6": f6,
        "module_checks": module_checks,
        "all_ok": bool(all_ok),
    }


def _substitute_gen_id(obj: Any, gen_id: str) -> Any:
    if isinstance(obj, dict):
        return {k: _substitute_gen_id(v, gen_id) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute_gen_id(v, gen_id) for v in obj]
    if isinstance(obj, str):
        return obj.replace("<gen_id>", gen_id)
    return obj


def _write_outputs(computed: dict[str, Any], gen_id: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    common.setup_style()

    for content_name, fig in computed["all_figures"].items():
        base = f"{content_name}_{gen_id}"
        common.save_fig(fig, base, str(OUTPUT_DIR))
        print(f"Wrote {OUTPUT_DIR / (base + '.png')} / .pdf")

    for content_name, numbers in computed["all_numbers"].items():
        payload = dict(numbers)
        payload["gen_id"] = gen_id
        payload["checks"] = computed["checks_by_content"][content_name]
        payload = _substitute_gen_id(payload, gen_id)
        json_path = OUTPUT_DIR / f"{content_name}_{gen_id}_numbers.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"Wrote {json_path}")


# ---------------------------------------------------------------------------
# C12 (input that must fail) / C13 (input that must pass + degenerate check) probe
# ---------------------------------------------------------------------------


def _corrupt_row_deleted(src: Path, dst: Path, cond_filter: str | None = None) -> None:
    df = pd.read_csv(src)
    if cond_filter is not None:
        idx = df.index[df["cond"] == cond_filter][0]
    else:
        idx = df.index[0]
    df = df.drop(idx).reset_index(drop=True)
    df.to_csv(dst, index=False)


def _corrupt_facet_invalid(src: Path, dst: Path) -> None:
    df = pd.read_csv(src)
    df.loc[df.index[0], "facet"] = 112
    df.to_csv(dst, index=False)


def _corrupt_facet_all_111(src: Path, dst: Path) -> None:
    df = pd.read_csv(src)
    df["facet"] = 111
    df.to_csv(dst, index=False)


def run_probes(
    dfs: dict[str, Any],
    cfg: dict[str, Any],
    computed: dict[str, Any],
    dft_dfs: dict[str, Any],
    cfg_dft: dict[str, Any],
) -> dict[str, Any]:
    TMP_PROBE_DIR.mkdir(parents=True, exist_ok=True)
    paths = common.data_paths(cfg["gen_id"])
    dft_paths = common.dft_data_paths(cfg["gen_id"], list(cfg_dft["tracks"]))
    c12: list[dict[str, Any]] = []

    # --- probe 1: delete one row of TRAIN -> F1 + F5 (train facet counts) ---
    p1 = TMP_PROBE_DIR / "dataset_row_deleted.csv"
    _corrupt_row_deleted(paths["TRAIN"], p1)
    try:
        train_corrupted = common.load_train(p1)
        dfs_c1 = dict(dfs)
        dfs_c1["TRAIN"] = train_corrupted
        f1_c = common.check_f1_row_counts(dfs_c1)
        c12.append({
            "check_id": "F1", "corruption": "one row of TRAIN (dataset.csv) deleted",
            "expected": "FAIL", "observed": ("PASS" if f1_c["ok"] else "FAIL"), "detail": f1_c,
        })
        train_fresh = pd.read_csv(p1)
        train_fresh["facet"] = train_fresh["facet"].astype(int).astype(str)
        recompute_train = {fc: int((train_fresh["facet"] == fc).sum()) for fc in common.FACETS}
        original_train = computed["all_numbers"]["epa_dist_train_vs_uncond"]["train"]["by_facet_n"]
        f5_c_ok = recompute_train == original_train
        c12.append({
            "check_id": "F5", "corruption": "per-facet counts after deleting one row of TRAIN (dataset.csv) were cross-checked with numbers.json",
            "expected": "FAIL", "observed": ("PASS" if f5_c_ok else "FAIL"),
            "detail": {"recomputed": recompute_train, "original": original_train},
        })
    except common.InputIntegrityError as e:
        c12.append({
            "check_id": "F1", "corruption": "one row of TRAIN (dataset.csv) deleted",
            "expected": "FAIL", "observed": "FAIL", "detail": {"raised": True, "error": str(e)},
        })

    # --- probe 2: rewrite one POST facet row to 112 -> facet allowed-value check of the loader ---
    p2 = TMP_PROBE_DIR / "post_relax_epa_facet112.csv"
    _corrupt_facet_invalid(paths["POST"], p2)
    try:
        common.load_post(p2)
        observed2, detail2 = "PASS", {"raised": False}
    except common.InputIntegrityError as e:
        observed2, detail2 = "FAIL", {"raised": True, "error": str(e)}
    c12.append({
        "check_id": "load_post_facet_allowlist", "corruption": "one POST facet row rewritten to 112",
        "expected": "FAIL", "observed": observed2, "detail": detail2,
    })

    # --- probe 3: delete one row of NOV_PRE (cond=uncond) -> F3 (novelty_rates cross-ref) ---
    p3 = TMP_PROBE_DIR / "novelty_unique_prerelax_row_deleted.csv"
    _corrupt_row_deleted(paths["NOV_PRE"], p3, cond_filter="uncond")
    nov_pre_corrupted = common.load_novelty(p3, allow_null_facet=True)
    dfs_c3 = dict(dfs)
    dfs_c3["NOV_PRE"] = nov_pre_corrupted
    r5_c = fig_novelty_rates.compute(dfs_c3)
    f3_c = r5_c["checks"]["F3_novelty_rate_bounds"]
    c12.append({
        "check_id": "F3", "corruption": "one row of NOV_PRE (cond=uncond) deleted",
        "expected": "FAIL", "observed": ("PASS" if f3_c["ok"] else "FAIL"), "detail": f3_c,
    })

    # --- probe 4: delete one row of NOV_POST (cond=epa_-4.9) -> F2 (facet_composition cross-ref) + F4 (rmsd merge) ---
    p4 = TMP_PROBE_DIR / "novelty_unique_postrelax_row_deleted.csv"
    _corrupt_row_deleted(paths["NOV_POST"], p4, cond_filter="epa_-4.9")
    nov_post_corrupted = common.load_novelty(p4, allow_null_facet=False)
    dfs_c4 = dict(dfs)
    dfs_c4["NOV_POST"] = nov_post_corrupted
    r2_c = fig_facet_composition_by_target.compute(dfs_c4)
    f2_c = r2_c["checks"]["F2_facet_conservation"]
    c12.append({
        "check_id": "F2", "corruption": "one row of NOV_POST (cond=epa_-4.9) deleted",
        "expected": "FAIL", "observed": ("PASS" if f2_c["ok"] else "FAIL"), "detail": f2_c,
    })
    r6_c = fig_rmsd_dist.compute(dfs_c4)
    f4_c = r6_c["checks"]["F4_rmsd_merge_conservation"]
    c12.append({
        "check_id": "F4", "corruption": "one row of NOV_POST (cond=epa_-4.9) deleted",
        "expected": "FAIL", "observed": ("PASS" if f4_c["ok"] else "FAIL"), "detail": f4_c,
    })

    # --- probe 5: delete one row of dft_epa_D.csv -> F6 (cross-ref of the per-track point counts) ---
    p6 = TMP_PROBE_DIR / "dft_epa_D_row_deleted.csv"
    _corrupt_row_deleted(dft_paths["DFT_EPA_D"], p6)
    dft_d_corrupted = common.load_dft_epa(p6)
    dft_dfs_c6 = dict(dft_dfs)
    dft_dfs_c6["D"] = dft_d_corrupted
    f6_c = run_f6_dft_consistency(dft_dfs_c6, cfg_dft, computed["all_numbers"]["dft_parity"]["per_track"])
    c12.append({
        "check_id": "F6", "corruption": "one row of dft_epa_D.csv deleted",
        "expected": "FAIL", "observed": ("PASS" if f6_c["ok"] else "FAIL"), "detail": f6_c,
    })

    # --- C13: all PASS on the real input (unmodified) ---
    c13_real_pass = {
        "expected": "PASS",
        "observed": "PASS" if computed["all_ok"] else "FAIL",
        "f1_ok": computed["f1"]["ok"],
        "f5_ok": computed["f5"]["ok"],
        "f6_ok": computed["f6"]["ok"],
        "module_checks_ok": {
            tag: {k: v["ok"] for k, v in checks.items()} for tag, checks in computed["module_checks"].items()
        },
    }

    # --- C13: degenerate check (all POST facet rows set to "111") -> F2 holds and all targets are 100% "111" ---
    p5 = TMP_PROBE_DIR / "post_relax_epa_facet_all_111.csv"
    _corrupt_facet_all_111(paths["POST"], p5)
    post_all111 = common.load_post(p5)
    dfs_c5 = dict(dfs)
    dfs_c5["POST"] = post_all111
    r2_deg = fig_facet_composition_by_target.compute(dfs_c5)
    f2_deg = r2_deg["checks"]["F2_facet_conservation"]
    fractions = r2_deg["numbers"]["fractions_pct_by_target"]
    all_100pct_111 = all(
        abs(frac["111"] - 100.0) < 1e-9 and abs(frac["100"]) < 1e-9 and abs(frac["110"]) < 1e-9
        for frac in fractions.values()
    )
    degenerate_ok = f2_deg["ok"] and all_100pct_111
    c13_degenerate = {
        "expected": "PASS",
        "observed": "PASS" if degenerate_ok else "FAIL",
        "f2_ok": f2_deg["ok"],
        "all_targets_100pct_111": all_100pct_111,
        "sample_fractions": {k: fractions[k] for k in list(fractions)[:3]},
    }

    return {
        "c12": c12,
        "c13": {"real_input_all_pass": c13_real_pass, "degenerate_facet_all_111": c13_degenerate},
        "meta": {"gen_id": cfg["gen_id"], "design_ref": "docs/design/29_paper_figures_graphs.md §5 (C12/C13)"},
    }


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def run(config: dict[str, Any]) -> None:
    cfg = _load_figs_config(config)
    gen_id = cfg["gen_id"]

    dft_cfg_raw = config["paper"]["dft_validation"]
    if dft_cfg_raw["gen_id"] != gen_id:
        sys.exit(
            f"ERROR: paper.dft_validation.gen_id({dft_cfg_raw['gen_id']}) != paper.figs.gen_id({gen_id})"
        )
    cfg_dft = dict(dft_cfg_raw)
    cfg_dft["parity_band_ev"] = cfg["dft_parity_band_ev"]

    try:
        dfs = common.load_all(gen_id)
        dft_dfs = common.load_all_dft(gen_id, list(cfg_dft["tracks"]))
    except common.InputIntegrityError as e:
        sys.exit(f"ERROR (no silent fallback): {e}")

    computed = _compute_all(dfs, dft_dfs, cfg, cfg_dft)

    print("=== F1 (measured confirmation of row counts) ===")
    print(json.dumps(computed["f1"], ensure_ascii=False))
    print("=== module checks ===")
    for tag, checks in computed["module_checks"].items():
        for name, v in checks.items():
            print(f"  {tag}.{name}: ok={v['ok']}")
    print(f"=== F5 (independent recomputation): ok={computed['f5']['ok']} ===")
    print(f"=== F6 (consistency check of the DFT validation figures): ok={computed['f6']['ok']} ===")

    if not computed["all_ok"]:
        sys.exit("ERROR (G-29-1 FAIL): F1-F6 checks not all PASS. Writing of outputs is stopped.")

    _write_outputs(computed, gen_id)

    probe = run_probes(dfs, cfg, computed, dft_dfs, cfg_dft)
    TMP_PROBE_DIR.parent.mkdir(parents=True, exist_ok=True)
    with open(PROBE_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(probe, f, indent=2, ensure_ascii=False)
    print(f"Wrote {PROBE_JSON_PATH}")

    n_c12_fail_as_expected = sum(1 for r in probe["c12"] if r["observed"] == "FAIL")
    print(
        f"=== C12/C13 probe: {n_c12_fail_as_expected}/{len(probe['c12'])} destroyed inputs FAIL (as expected), "
        f"C13 real_input_all_pass={probe['c13']['real_input_all_pass']['observed']}, "
        f"C13 degenerate={probe['c13']['degenerate_facet_all_111']['observed']} ==="
    )
