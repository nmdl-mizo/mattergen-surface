#!/usr/bin/env python3
"""Stage 12 (12_paper) second batch: computation of manuscript numbers M5-M17.

First part (M13-M17. Already implemented; not changed):
M13: aggregation of the novel and unique rates (unconditioned/conditioned, per facet, per target, before/after relaxation)
M14: counts at each stage of the funnels (DFT candidate selection funnel; breakdown of the 28-structure difference of the recon/relax funnel)
M15: relaxation convergence rate (only transcribed from the gate JSON, not recomputed)
M16: per-EPA-target breakdown of the 37 DFT candidates
M17: canonicalization of the support range and classification per target (in_support / band_position)

Second part (M5-M12. Added in this revision):
M5: spacing of the facet-band centres / ratio to the within-band SD (pooled SD as the main value, simple-mean SD also shown)
M6: overlap width of the tails of the facet bands (raw min/max version, 1-99 percentile version)
M7: facet mixing ratio of the 4 targets of the transition region
M8: per-target values and peak of the +-0.05 eV/atom follow-up rate
M9: accidental hits of the 6 targets outside the support
M10: per-facet and per-target novel rate + 4 extension points (density Spearman, per-facet novel rate before relaxation,
     Wilson CI, cross-check with M16)
M11: RMSD bisection of healing (the prerelax novel structures are split by the postrelax result. The same Mann-Whitney U test and
     rank-biserial r as the existing D10-C (10_evaluate/scripts/stats_rmsd.py)
     are physically copied and reused. Self-containment rule of the project)
M12: stopped (a contradiction of the design. See the end of the docstring of this file and the implementation report)

All parameters are injected from config['paper'] / config['paper']['batch2']
(no CLI default values; project implementation convention). Execution is only via
`runner.py --stage 12_paper --stage-args "--substage s3"`.

Fixed to the canonical arm (independent of gen_id): registry.gen_id may point to another gen_id because of the g40 ablation run,
but the inputs of this batch (intermediate statistics under 10_evaluate/stats etc.)
have not been generated for the g40 arm. config['paper']['canonical_gen_id'] is used
(the same policy as s1_manuscript_metrics.py. Implementer's decision; see the implementation report).

History of the stop of M12 (implementer's decision; reported as a contradiction of the design. Only M12 is stopped and M5-M11 continue):
The design M12 prescribes "use the StructureMatcher setting sm_presets.novelty used in the existing novelty decision
(ltol 0.2/stol 0.025/angle_tol 5.0), compute with StructureMatcher.get_rms_dist
all pairs of the 37 DFT candidates and the 349 training structures, and take the minimum". A measurement before implementation confirmed that
this setting does not work structurally for the DFT candidate population: get_rms_dist internally uses the same
site-tolerance-constrained matching as fit(), so if the very criterion stol=0.025 used to "regard it as novel" is reused,
then for a truly novel structure (by definition no reference matches within the
site tolerance) all reference pairs become None and
the NN distance cannot be defined in principle. For the postrelax topN cif (the same preprocessing as the novelty decision:
unwrap_z + vac_normalize pad_A=12.0), 18 of 37 (48.6%) were in this state
(if the matching tolerance is loosened, finite NN distances of 0.16-0.22 are obtained, which are of the same order as
0.269 of the example value in the manuscript, suggesting that the old draft computed the NN distance with a looser setting
than sm_presets.novelty). The design prohibits parameter tuning aimed at reproducing the old values, and
which alternative setting to adopt is beyond what the implementer may decide alone, so M12 is stopped and
the details are reported in the final report (the policy "if absent, stop and report; continue with the others" given for M11
is applied to M12 as well, on the basis of "do not interpret ambiguities or contradictions on your own, report and stop").

Design reference: docs/design/17_stage12_paper_metrics_batch2.md §3, §9 (M5-M17)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FACETS = (111, 100, 110)
Z95 = 1.959963984540054  # z value of the 95% Wilson CI (the same constant as gates.py / sweep_select.py)


def _wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """Wilson score interval (the same formula as the implementation of gates.py). Returns None if n=0."""
    if n == 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    margin = z * ((p * (1.0 - p) / n + z * z / (4.0 * n * n)) ** 0.5)
    lo = (center - margin) / denom
    hi = (center + margin) / denom
    return max(0.0, lo), min(1.0, hi)


def _require_columns(df: pd.DataFrame, expected: list[str], path: Path) -> None:
    missing = [c for c in expected if c not in df.columns]
    if missing:
        sys.exit(
            f"ERROR (no silent fallback): {path} lacks the expected columns: {missing}. "
            f"actual columns: {list(df.columns)}"
        )


# ---------------------------------------------------------------------------
# input loading, A1 (measured confirmation of column names and row counts)
# ---------------------------------------------------------------------------


def load_inputs(config: dict[str, Any]) -> dict[str, Any]:
    """Load the input data of the design and perform A1 (measured confirmation of column names and row counts).

    A mismatch is not absorbed by the implementation but stops with sys.exit (no silent fallback).
    """
    gen_id = config["paper"]["canonical_gen_id"]

    nu_prerelax_path = PROJECT_ROOT / "10_evaluate" / "stats" / f"novelty_unique_prerelax_{gen_id}.csv"
    nu_postrelax_path = PROJECT_ROOT / "10_evaluate" / "stats" / f"novelty_unique_postrelax_{gen_id}.csv"
    recon_summary_path = PROJECT_ROOT / "09_reconstruct" / "output" / gen_id / "recon_summary.csv"
    dft_manifest_path = PROJECT_ROOT / "10_evaluate" / "stats" / f"dft_selection_manifest_{gen_id}.json"
    dft_candidates_path = PROJECT_ROOT / "10_evaluate" / "stats" / f"dft_candidates_{gen_id}.csv"
    dataset_path = PROJECT_ROOT / "04_dataset" / "output" / "dataset.csv"
    post_relax_epa_path = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "post_relax_epa.csv"
    # Second part (for M11): raw per-structure RMSD values. Existence confirmed in A0 (see the implementation report).
    # 10_evaluate/scripts/stats_rmsd.py (Stage 10e) reads the same file
    # (see "Input: .../relax_generated_summary.csv" in the docstring of that script).
    relax_summary_path = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "relax_generated_summary.csv"
    # Second part (for M10 extension point 1): reuse the per-target density already computed in M2 from the s1 output
    # (no recomputation. The policy "only re-aggregate existing outputs" is applied to the M10 extension as well).
    s1_metrics_path = PROJECT_ROOT / "12_paper" / "output" / f"manuscript_metrics_{gen_id}.json"

    gate_dir = PROJECT_ROOT / "gates" / "10_evaluate"
    gate_files_all = sorted(gate_dir.glob("gate_*.json"))
    if not gate_files_all:
        sys.exit(f"ERROR: no gate JSON found in {gate_dir}")
    # Measure against the gen_id-dependence trap: gate_*.json files of several gen_ids can be mixed in the same directory
    # (e.g. one gate file belonging to the g40 arm).
    # If the last one in the lexicographic order of the file names were taken unconditionally, a wrong gen_id would be picked up, so only the files
    # whose internal "gen_id" field equals the canonical gen_id are kept
    # (no silent fallback. Old-format files without a gen_id field
    # are excluded as unconfirmed matches. They are not silently included on the assumption that they exist).
    gate_files = []
    for _p in gate_files_all:
        with open(_p, encoding="utf-8") as _f:
            _gate_content = json.load(_f)
        if _gate_content.get("gen_id") == gen_id:
            gate_files.append(_p)
    if not gate_files:
        sys.exit(
            f"ERROR: no gate JSON with gen_id={gen_id!r} found in {gate_dir} "
            f"(filtered by the internal gen_id field. 0 of {len(gate_files_all)} candidates match. "
            f"files in the old format without the gen_id field are excluded)"
        )
    gate_path = gate_files[-1]

    for p in (
        nu_prerelax_path,
        nu_postrelax_path,
        recon_summary_path,
        dft_manifest_path,
        dft_candidates_path,
        dataset_path,
        post_relax_epa_path,
        relax_summary_path,
        s1_metrics_path,
        gate_path,
    ):
        if not p.exists():
            sys.exit(f"ERROR: expected input not found: {p}")

    nu_pre = pd.read_csv(nu_prerelax_path)
    nu_post = pd.read_csv(nu_postrelax_path)
    recon = pd.read_csv(recon_summary_path)
    with open(dft_manifest_path, encoding="utf-8") as f:
        dft_manifest = json.load(f)
    dft_candidates = pd.read_csv(dft_candidates_path)
    dataset_df = pd.read_csv(dataset_path)
    pe = pd.read_csv(post_relax_epa_path)
    rgs = pd.read_csv(relax_summary_path)
    with open(s1_metrics_path, encoding="utf-8") as f:
        s1_metrics = json.load(f)
    with open(gate_path, encoding="utf-8") as f:
        gate_json = json.load(f)

    # --- A1: cross-check of the expectation of the design and the measurement ---
    _require_columns(
        nu_pre,
        ["id", "cond", "facet", "n_atoms", "n_nonPt", "novel", "unique", "matched_ref_material_id", "matched_dup_id"],
        nu_prerelax_path,
    )
    if len(nu_pre) != 2944:
        sys.exit(f"ERROR (A1): {nu_prerelax_path} row count does not match the expected (2944): measured {len(nu_pre)} rows")

    _require_columns(
        nu_post,
        ["id", "cond", "facet", "n_atoms", "n_nonPt", "novel", "unique", "matched_ref_material_id", "matched_dup_id"],
        nu_postrelax_path,
    )
    if len(nu_post) != 2916:
        sys.exit(f"ERROR (A1): {nu_postrelax_path} row count does not match the expected (2916): measured {len(nu_post)} rows")

    _require_columns(recon, ["id", "cond", "facet", "status", "skip_reason"], recon_summary_path)
    if len(recon) != 2944:
        sys.exit(f"ERROR (A1): {recon_summary_path} row count does not match the expected (2944): measured {len(recon)} rows")

    _require_columns(
        dft_candidates,
        ["id", "cond", "facet", "epa_target", "epa_raw", "delta_eV", "novel", "unique", "n_atoms", "cif_path", "n_nonPt"],
        dft_candidates_path,
    )
    if len(dft_candidates) != 37:
        sys.exit(f"ERROR (A1/A5): {dft_candidates_path} row count does not match the expected (37): measured {len(dft_candidates)} rows")

    _require_columns(dataset_df, ["material_id", "facet", "epa_eV"], dataset_path)
    if len(dataset_df) != 349:
        sys.exit(f"ERROR (A1): {dataset_path} row count does not match the expected (349): measured {len(dataset_df)} rows")

    _require_columns(pe, ["id", "cond", "facet", "N_top", "E_SP", "EPA_post"], post_relax_epa_path)
    if len(pe) != 2916:
        sys.exit(f"ERROR (A1): {post_relax_epa_path} row count does not match the expected (2916): measured {len(pe)} rows")

    # --- A0 (confirmation of the premise of M11): where the raw per-structure RMSD values are. It was confirmed by measurement that they exist in relax_generated_summary.csv as the
    # rmsd_movable_A column (see the implementation report). Here the columns and row counts are verified by measurement.
    _require_columns(
        rgs, ["id", "cond", "facet", "converged", "rmsd_movable_A"], relax_summary_path
    )
    if len(rgs) != 2916:
        sys.exit(f"ERROR (A1/A0): {relax_summary_path} row count does not match the expected (2916): measured {len(rgs)} rows")

    if "m2_density_mae_spearman" not in s1_metrics or "density_window_results" not in s1_metrics["m2_density_mae_spearman"]:
        sys.exit(f"ERROR: {s1_metrics_path} lacks m2_density_mae_spearman.density_window_results")
    s1_halfwidths = set(s1_metrics["m2_density_mae_spearman"]["density_window_results"].keys())
    cfg_halfwidths = {str(hw) for hw in config["paper"]["density_window_halfwidths_ev"]}
    if s1_halfwidths != cfg_halfwidths:
        sys.exit(
            f"ERROR: {s1_metrics_path} window half-widths of density_window_results {s1_halfwidths} do not match "
            f"config['paper']['density_window_halfwidths_ev']{cfg_halfwidths} (mismatch)"
        )

    if "filter_counts" not in dft_manifest or "n_candidates" not in dft_manifest:
        sys.exit(f"ERROR: {dft_manifest_path} lacks filter_counts / n_candidates")

    checks = gate_json.get("checks", {})
    if "d10b_novelty_unique_distribution" not in checks:
        sys.exit(f"ERROR: gate {gate_path} has no d10b_novelty_unique_distribution check")
    if "g10_7_relax_converged_rate" not in checks:
        sys.exit(f"ERROR: gate {gate_path} has no g10_7_relax_converged_rate check")

    a1_report = {
        "novelty_unique_prerelax_csv": {
            "path": str(nu_prerelax_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(nu_pre)),
            "columns": list(nu_pre.columns),
        },
        "novelty_unique_postrelax_csv": {
            "path": str(nu_postrelax_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(nu_post)),
            "columns": list(nu_post.columns),
        },
        "recon_summary_csv": {
            "path": str(recon_summary_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(recon)),
            "columns": list(recon.columns),
        },
        "dft_selection_manifest_json": {
            "path": str(dft_manifest_path.relative_to(PROJECT_ROOT)),
        },
        "dft_candidates_csv": {
            "path": str(dft_candidates_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(dft_candidates)),
            "columns": list(dft_candidates.columns),
        },
        "dataset_csv": {
            "path": str(dataset_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(dataset_df)),
            "columns": list(dataset_df.columns),
        },
        "post_relax_epa_csv": {
            "path": str(post_relax_epa_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(pe)),
            "columns": list(pe.columns),
        },
        "relax_generated_summary_csv_A0": {
            "path": str(relax_summary_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(rgs)),
            "columns": list(rgs.columns),
            "a0_conclusion": (
                "exists. The raw per-structure RMSD values (rmsd_movable_A column, per id/cond) are here, "
                "and M11 refers to them without recomputing (the same input as 10_evaluate/scripts/stats_rmsd.py)"
            ),
        },
        "s1_manuscript_metrics_json": {
            "path": str(s1_metrics_path.relative_to(PROJECT_ROOT)),
            "used_for": "source of reference for M10 extension point 1 (per-target density). M2 is not recomputed",
        },
        "gate_json": {"path": str(gate_path.relative_to(PROJECT_ROOT))},
    }

    return {
        "gen_id": gen_id,
        "nu_pre": nu_pre,
        "nu_post": nu_post,
        "recon": recon,
        "dft_manifest": dft_manifest,
        "dft_candidates": dft_candidates,
        "dataset_df": dataset_df,
        "pe": pe,
        "rgs": rgs,
        "s1_metrics": s1_metrics,
        "gate_json": gate_json,
        "gate_path": gate_path,
        "a1_report": a1_report,
    }


# ---------------------------------------------------------------------------
# M13: aggregation of the novel and unique rates
# ---------------------------------------------------------------------------


def _rate_block(df: pd.DataFrame, col: str) -> dict[str, Any]:
    n = int(len(df))
    k = int(df[col].sum()) if n > 0 else 0
    rate = (k / n) if n > 0 else None
    ci = _wilson_ci(k, n) if n > 0 else None
    return {
        "k": k,
        "n": n,
        "rate": rate,
        "wilson_ci95": [ci[0], ci[1]] if ci is not None else None,
    }


def _facet_breakdown(df: pd.DataFrame, col: str) -> Any:
    if df["facet"].notna().sum() == 0:
        return "not_available (the facet column is all NaN in the population. prerelax has no facet assigned)"
    out = {}
    for f in FACETS:
        sub = df[df["facet"] == f]
        out[str(f)] = _rate_block(sub, col)
    return out


def _per_target_breakdown(df_cond_only: pd.DataFrame, col: str) -> dict[str, Any]:
    conds = sorted(df_cond_only["cond"].unique().tolist())
    return {c: _rate_block(df_cond_only[df_cond_only["cond"] == c], col) for c in conds}


def _phase_block(df: pd.DataFrame) -> dict[str, Any]:
    uncond_df = df[df["cond"] == "uncond"]
    cond_df = df[df["cond"] != "uncond"]
    return {
        "unconditional_only": {
            "population_definition": "all structures with cond=='uncond' (no n_nonPt filter)",
            "novel": _rate_block(uncond_df, "novel"),
            "unique": _rate_block(uncond_df, "unique"),
            "facet_breakdown_novel": _facet_breakdown(uncond_df, "novel"),
            "facet_breakdown_unique": _facet_breakdown(uncond_df, "unique"),
        },
        "conditional_only": {
            "population_definition": "all structures with cond!='uncond' (no n_nonPt filter)",
            "novel": _rate_block(cond_df, "novel"),
            "unique": _rate_block(cond_df, "unique"),
            "facet_breakdown_novel": _facet_breakdown(cond_df, "novel"),
            "facet_breakdown_unique": _facet_breakdown(cond_df, "unique"),
            "per_target_novel": _per_target_breakdown(cond_df, "novel"),
            "per_target_unique": _per_target_breakdown(cond_df, "unique"),
        },
        "overall": {
            "population_definition": "all structures (uncond+cond, no n_nonPt filter). Corresponds to n_all/rate_all of d10b of the gate JSON",
            "novel": _rate_block(df, "novel"),
            "unique": _rate_block(df, "unique"),
            "facet_breakdown_novel": _facet_breakdown(df, "novel"),
            "facet_breakdown_unique": _facet_breakdown(df, "unique"),
        },
    }


def compute_m13(nu_pre: pd.DataFrame, nu_post: pd.DataFrame, gate_json: dict[str, Any]) -> dict[str, Any]:
    """M13: aggregation of the novel and unique rates.

    The population does not use the common default (conditioned, pure Pt, facet assigned), but, in order to agree with n_all/rate_all of the gate JSON
    d10b_novelty_unique_distribution, covers
    all rows (no n_nonPt filter) of novelty_unique_{prerelax,postrelax}.csv
    (based on the statement of the design that "when the population differs per indicator, it is stated in the item").
    """
    gate_val = gate_json["checks"]["d10b_novelty_unique_distribution"]["value"]

    m13_pre = _phase_block(nu_pre)
    m13_post = _phase_block(nu_post)

    # --- acceptance condition (M13): (c) the overall values agree with the gate JSON ---
    gate_pre_novel_rate = gate_val["prerelax"]["novel_rate_all"]
    gate_post_novel_rate = gate_val["postrelax"]["novel_rate_all"]
    gate_pre_unique_rate = gate_val["prerelax"]["unique_rate_all"]
    gate_post_unique_rate = gate_val["postrelax"]["unique_rate_all"]

    actual_pre_novel_rate = m13_pre["overall"]["novel"]["rate"]
    actual_post_novel_rate = m13_post["overall"]["novel"]["rate"]
    actual_pre_unique_rate = m13_pre["overall"]["unique"]["rate"]
    actual_post_unique_rate = m13_post["overall"]["unique"]["rate"]

    checks = {
        "prerelax_novel_rate": (round(actual_pre_novel_rate, 4), gate_pre_novel_rate),
        "postrelax_novel_rate": (round(actual_post_novel_rate, 4), gate_post_novel_rate),
        "prerelax_unique_rate": (round(actual_pre_unique_rate, 4), gate_pre_unique_rate),
        "postrelax_unique_rate": (round(actual_post_unique_rate, 4), gate_post_unique_rate),
    }
    mismatches = {k: v for k, v in checks.items() if v[0] != v[1]}
    if mismatches:
        sys.exit(
            f"ERROR (M13 acceptance condition FAIL): mismatch with the gate JSON d10b_novelty_unique_distribution: "
            f"{mismatches} (actual_rounded4dp, gate)"
        )

    n_check_pre = m13_pre["overall"]["novel"]["n"] == gate_val["prerelax"]["n_all"]
    n_check_post = m13_post["overall"]["novel"]["n"] == gate_val["postrelax"]["n_all"]
    if not (n_check_pre and n_check_post):
        sys.exit(
            f"ERROR (M13 acceptance condition FAIL): n mismatch prerelax measured {m13_pre['overall']['novel']['n']} "
            f"vs gate {gate_val['prerelax']['n_all']}, postrelax measured {m13_post['overall']['novel']['n']} "
            f"vs gate{gate_val['postrelax']['n_all']}"
        )

    return {
        "prerelax": m13_pre,
        "postrelax": m13_post,
        "gate_crosscheck": {
            "status": "PASS",
            "gate_source_key": "d10b_novelty_unique_distribution",
            "checks": {k: {"actual_rounded4dp": v[0], "gate": v[1]} for k, v in checks.items()},
            "n_check": {"prerelax": n_check_pre, "postrelax": n_check_post},
        },
    }


# ---------------------------------------------------------------------------
# M14: counts at each stage of the funnels
# ---------------------------------------------------------------------------


def compute_m14(recon: pd.DataFrame, dft_manifest: dict[str, Any]) -> dict[str, Any]:
    """M14: counts at each stage of the funnels.

    Two independent funnels are output:
      (A) dft_selection_funnel_prerelax_basis: transcription of dft_selection_manifest.filter_counts
          (measured: total/has_target/pure_pt/novel/novel_and_unique are all
          sequential filters on the prerelax basis, and novel/novel_and_unique also use the prerelax novelty decision. Confirmed in the implementation)
      (B) recon_relax_funnel: breakdown of the 28-structure difference between 2944 generated -> 2916 relaxation successes (new, added later)
    """
    filter_counts = dft_manifest["filter_counts"]
    required_stages = ["total", "has_target", "pure_pt", "novel", "novel_and_unique", "within_tol_select"]
    missing = [s for s in required_stages if s not in filter_counts]
    if missing:
        sys.exit(f"ERROR: stages are missing in dft_selection_manifest.filter_counts: {missing}")

    funnel_a = {
        "definition": (
            "transcription of filter_counts of 10_evaluate/stats/dft_selection_manifest_....json (not recomputed). "
            "total (number generated)->has_target (cond!=uncond)->pure_pt (n_nonPt==0, on the basis of prerelax epa_raw.csv)->"
            "novel (prerelax novelty decision novel==True)->novel_and_unique (prerelax novel and unique)->"
            "within_tol_select (DFT candidates = 37). A sequential filter on the prerelax data basis at every stage"
        ),
        "stages": [
            {"stage": s, "n": filter_counts[s]} for s in required_stages
        ],
    }

    n_generated_total = int(len(recon))
    status_counts = recon["status"].value_counts().to_dict()
    n_ok = int(status_counts.get("ok", 0))
    n_skipped = int(status_counts.get("skipped", 0))
    if n_ok + n_skipped != n_generated_total:
        sys.exit(
            f"ERROR (M14): the sum of the status breakdown of recon_summary.csv does not match the total: "
            f"ok={n_ok} + skipped={n_skipped} != total={n_generated_total}"
        )
    diff = n_generated_total - n_ok
    if diff != n_skipped:
        sys.exit(f"ERROR (M14): difference generated - relaxation success {diff} != number skipped {n_skipped}")

    skip_breakdown_raw = recon.loc[recon["status"] != "ok", "skip_reason"].value_counts().to_dict()
    skip_breakdown = {str(k): int(v) for k, v in skip_breakdown_raw.items()}
    sum_skip = sum(skip_breakdown.values())
    if sum_skip != diff:
        sys.exit(
            f"ERROR (M14 acceptance condition FAIL): sum of the skip_reason breakdown {sum_skip} != difference {diff} "
            f"(breakdown: {skip_breakdown})"
        )

    funnel_b = {
        "definition": (
            "status/skip_reason columns of 09_reconstruct/output/.../recon_summary.csv (all 2944 structures, "
            "including uncond). The connecting stage from Stage 9 reconstruct to Stage 10a relaxation (post_relax_epa.csv)"
        ),
        "n_generated_total": n_generated_total,
        "n_relax_success_status_ok": n_ok,
        "n_excluded_status_skipped": n_skipped,
        "diff_check": {
            "generated_minus_ok": diff,
            "equals_skipped_n": diff == n_skipped,
            "status": "PASS" if diff == n_skipped else "FAIL",
        },
        "skip_reason_breakdown": skip_breakdown,
        "skip_reason_breakdown_sum_check": {
            "sum": sum_skip,
            "equals_diff": sum_skip == diff,
            "status": "PASS" if sum_skip == diff else "FAIL",
        },
    }

    return {
        "dft_selection_funnel_prerelax_basis": funnel_a,
        "recon_relax_funnel": funnel_b,
    }


# ---------------------------------------------------------------------------
# M15: relaxation convergence rate (only transcribed from the gate JSON)
# ---------------------------------------------------------------------------


def compute_m15(gate_json: dict[str, Any], gate_path: Path) -> dict[str, Any]:
    val = gate_json["checks"]["g10_7_relax_converged_rate"]["value"]
    return {
        "source_gate_key": "g10_7_relax_converged_rate",
        "source_path": str(gate_path.relative_to(PROJECT_ROOT)),
        "note": "transcribed from the gate JSON without recomputation",
        "value": val,
    }


# ---------------------------------------------------------------------------
# M16: per-EPA-target breakdown of the 37 DFT candidates
# ---------------------------------------------------------------------------


def compute_m16(dft_candidates: pd.DataFrame, dft_manifest: dict[str, Any]) -> dict[str, Any]:
    n_total = int(len(dft_candidates))
    if n_total != 37:
        sys.exit(f"ERROR (M16 acceptance condition FAIL): number of rows of dft_candidates.csv {n_total} != 37")
    n_manifest = int(dft_manifest["n_candidates"])
    if n_manifest != 37:
        sys.exit(f"ERROR (M16 acceptance condition FAIL): manifest.n_candidates={n_manifest} != 37")
    if n_total != n_manifest:
        sys.exit(f"ERROR (M16 acceptance condition FAIL): number of rows of dft_candidates {n_total} != manifest.n_candidates {n_manifest}")

    per_target_counts = dft_candidates["cond"].value_counts().sort_index().to_dict()
    per_target = {str(k): int(v) for k, v in per_target_counts.items()}
    sum_check = sum(per_target.values())
    if sum_check != n_total:
        sys.exit(f"ERROR (M16): sum of the per-target breakdown {sum_check} != total {n_total}")

    facet_counts_raw = dft_candidates["facet"].value_counts().to_dict()
    facet_counts = {str(k): int(v) for k, v in facet_counts_raw.items()}

    return {
        "definition": "aggregation of the cond column (EPA target) of 10_evaluate/stats/dft_candidates_....csv (= the 37 DFT candidates)",
        "n_total": n_total,
        "n_candidates_manifest": n_manifest,
        "per_target": per_target,
        "per_target_sum_check": {"sum": sum_check, "equals_total": sum_check == n_total, "status": "PASS"},
        "facet_breakdown": facet_counts,
    }


# ---------------------------------------------------------------------------
# M17: canonicalization of the support range and classification per target
# ---------------------------------------------------------------------------


def compute_m17(config: dict[str, Any], dataset_df: pd.DataFrame, pe: pd.DataFrame) -> dict[str, Any]:
    batch2_cfg = config.get("paper", {}).get("batch2")
    if batch2_cfg is None:
        sys.exit("ERROR: config['paper']['batch2'] is unset")
    for key in ("support_range_ev", "band_position_center_ev", "band_position_between_ev", "band_position_outside_ev"):
        if key not in batch2_cfg:
            sys.exit(f"ERROR: '{key}' of config['paper']['batch2'] is unset")

    support_range = [float(v) for v in batch2_cfg["support_range_ev"]]
    center_ev = [float(v) for v in batch2_cfg["band_position_center_ev"]]
    between_ev = [float(v) for v in batch2_cfg["band_position_between_ev"]]
    outside_ev = [float(v) for v in batch2_cfg["band_position_outside_ev"]]

    ds_min_raw = float(dataset_df["epa_eV"].min())
    ds_max_raw = float(dataset_df["epa_eV"].max())
    # Implementer's decision: support_range_ev ([-5.43,-4.60]) is written with 2-digit rounding, so
    # the measured min/max are rounded to 2 digits and compared (an exact match would not agree with e.g. -5.427941).
    ds_min_r = round(ds_min_raw, 2)
    ds_max_r = round(ds_max_raw, 2)
    if [ds_min_r, ds_max_r] != support_range:
        sys.exit(
            f"ERROR (M17 acceptance condition FAIL): support_range_ev={support_range} does not match "
            f"the measured min/max (rounded to 2 digits) of epa_eV in dataset.csv=[{ds_min_r},{ds_max_r}]"
            f"(raw min={ds_min_raw}, raw max={ds_max_raw}) (mismatch)"
        )

    conds = sorted(pe.loc[pe["cond"] != "uncond", "cond"].unique().tolist())
    if len(conds) != 15:
        sys.exit(f"ERROR (M17): the number of conds of post_relax_epa.csv does not match the expected (15): measured {len(conds)} ({conds})")
    targets_15 = sorted(float(c.replace("epa_", "")) for c in conds)

    all_band = sorted(center_ev + between_ev + outside_ev)
    if all_band != targets_15:
        sys.exit(
            f"ERROR (M17): the total of the band_position classification {all_band} does not match the measured 15 targets {targets_15} (mismatch)"
        )

    rows = []
    for c in conds:
        t = float(c.replace("epa_", ""))
        if t in center_ev:
            band_position = "center"
        elif t in between_ev:
            band_position = "between"
        elif t in outside_ev:
            band_position = "outside"
        else:
            sys.exit(f"ERROR (M17): target={t} does not belong to any of the band_position classes")

        in_support_numeric = support_range[0] <= t <= support_range[1]
        in_support_band = band_position in ("center", "between")
        if in_support_numeric != in_support_band:
            sys.exit(
                f"ERROR (M17 consistency check FAIL): target={t} numeric range decision (in_support_numeric="
                f"{in_support_numeric}) and band_position-derived decision (in_support_band={in_support_band}) "
                f"mismatch. The band_position assignment of the design and support_range_ev contradict each other"
            )
        rows.append(
            {
                "target_eV": t,
                "cond": c,
                "in_support": in_support_numeric,
                "band_position": band_position,
            }
        )

    return {
        "support_range_ev": support_range,
        "support_range_source": "config['paper']['batch2']['support_range_ev']",
        "dataset_epa_ev_min_max_raw": [ds_min_raw, ds_max_raw],
        "dataset_epa_ev_min_max_rounded2dp": [ds_min_r, ds_max_r],
        "assertion": "PASS (support_range_ev == measured min/max of epa_eV in dataset.csv (rounded to 2 digits))",
        "band_position_definition": {
            "center_ev": center_ev,
            "between_ev": between_ev,
            "outside_ev": outside_ev,
            "note": (
                "The assignment described in the design M17 is used as it is (first part). The post-hoc verification against the band boundaries of M5 "
                "is done in the second part. The consistency of in_support (numeric range decision) and band_position (center/between = in_support, "
                "outside = out-of-support) has been asserted inside the implementation"
            ),
        },
        "per_target_classification": rows,
        "note_scope": (
            "This table (M17) is a stand-alone table of the in_support/band_position classification of the 15 targets. "
            "In the second part (this revision) the in_support/band_position columns were "
            "JOINed into the per-target tables of M8/M9 (a handover item in the text of the design M17)"
        ),
    }


# ---------------------------------------------------------------------------
# Common population:
# conditioned generation (cond!='uncond'), post-relaxation (post_relax_epa.csv), pure Pt (n_nonPt==0,
# derived from novelty_unique_postrelax.csv), facet assigned. The same join as M1.
# ---------------------------------------------------------------------------


def _pop_common(pe: pd.DataFrame, nu_post: pd.DataFrame) -> pd.DataFrame:
    merged = pe.merge(
        nu_post[["id", "cond", "n_nonPt", "novel", "unique"]],
        on=["id", "cond"],
        how="left",
        validate="one_to_one",
    )
    if merged["n_nonPt"].isna().any():
        sys.exit("ERROR: missing values in the join of post_relax_epa.csv <-> novelty_unique_postrelax.csv when building the common population")
    pop = merged[(merged["cond"] != "uncond") & (merged["n_nonPt"] == 0)].copy()
    if pop.empty:
        sys.exit("ERROR (A2 degeneracy check): the common population is empty")
    return pop


def _cond_by_target(pop: pd.DataFrame) -> dict[float, str]:
    conds = sorted(pop["cond"].unique().tolist())
    if len(conds) != 15:
        sys.exit(f"ERROR: the number of conds of the common population does not match the expected (15) of the design: measured {len(conds)} ({conds})")
    return {float(c.replace("epa_", "")): c for c in conds}


# ---------------------------------------------------------------------------
# M5: spacing of the band centres / ratio to the within-band SD
# ---------------------------------------------------------------------------


def _band_stats_single(pop: pd.DataFrame, facet: int) -> dict[str, Any]:
    sub = pop.loc[pop["facet"] == facet, "EPA_post"]
    n = int(len(sub))
    if n == 0:
        sys.exit(f"ERROR (A2 degeneracy check FAIL): M5 facet={facet} has n=0. Stopped without reporting the ratio")
    return {
        "n": n,
        "median_eV": float(sub.median()),
        "sd_eV": float(sub.std(ddof=1)) if n > 1 else 0.0,
    }


def _pair_ratio(band_a: dict[str, Any], band_b: dict[str, Any]) -> dict[str, Any]:
    center_gap = abs(band_a["median_eV"] - band_b["median_eV"])
    pooled_sd = ((band_a["sd_eV"] ** 2 + band_b["sd_eV"] ** 2) / 2.0) ** 0.5
    mean_sd = (band_a["sd_eV"] + band_b["sd_eV"]) / 2.0
    return {
        "center_gap_eV": center_gap,
        "pooled_sd_eV": pooled_sd,
        "ratio_pooled_sd": (center_gap / pooled_sd) if pooled_sd > 0 else None,
        "mean_sd_eV": mean_sd,
        "ratio_mean_sd": (center_gap / mean_sd) if mean_sd > 0 else None,
    }


def compute_m5(pop: pd.DataFrame) -> dict[str, Any]:
    """M5: spacing of the band centres / ratio to the within-band SD.

    The main value = the pooled-SD ratio (sqrt((s1^2+s2^2)/2)), with the simple-mean SD ratio also shown.
    A7 identity check: the same facet band is computed twice independently, and it is confirmed that the centre spacing = 0 and the ratio = 0.
    """
    band_111 = _band_stats_single(pop, 111)
    band_100 = _band_stats_single(pop, 100)
    band_110 = _band_stats_single(pop, 110)

    pair_111_100 = _pair_ratio(band_111, band_100)
    pair_100_110 = _pair_ratio(band_100, band_110)

    # --- A7: compute the same facet band independently twice and check, in the degenerate case, that it gives 0 ---
    degenerate_a = _band_stats_single(pop, 111)
    degenerate_b = _band_stats_single(pop, 111)
    degenerate = _pair_ratio(degenerate_a, degenerate_b)
    a7_pass = (
        degenerate["center_gap_eV"] == 0.0
        and degenerate["ratio_pooled_sd"] == 0.0
        and degenerate["ratio_mean_sd"] == 0.0
    )
    if not a7_pass:
        sys.exit(f"ERROR (A7 identity check FAIL): the comparison of the same facet band does not give 0: {degenerate}")

    return {
        "population_definition": "common population (cond!='uncond', post-relaxation, pure Pt, facet assigned)",
        "population_n": int(len(pop)),
        "bands": {"111": band_111, "100": band_100, "110": band_110},
        "pairs": {
            "111_vs_100": pair_111_100,
            "100_vs_110": pair_100_110,
        },
        "primary_ratio_definition": "the pooled-SD ratio (with sqrt((s1^2+s2^2)/2) as the denominator) is the main value",
        "a7_degenerate_check": {"status": "PASS", "detail": degenerate},
        "note": "no comparison with the old draft values 3.43/4.40. This value is an independently computed new value",
    }


# ---------------------------------------------------------------------------
# M6: overlap width of the tails of the bands
# ---------------------------------------------------------------------------


def compute_m6(pop: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    pct_lo, pct_hi = config["paper"]["batch2"]["band_overlap_percentile"]

    def _extent(facet: int) -> dict[str, Any]:
        vals = pop.loc[pop["facet"] == facet, "EPA_post"].to_numpy()
        if len(vals) == 0:
            sys.exit(f"ERROR (A2 degeneracy check FAIL): M6 facet={facet} has n=0")
        return {
            "n": int(len(vals)),
            "min_eV": float(vals.min()),
            "max_eV": float(vals.max()),
            "p_lo_eV": float(np.percentile(vals, pct_lo)),
            "p_hi_eV": float(np.percentile(vals, pct_hi)),
        }

    ext = {f: _extent(f) for f in FACETS}

    def _overlap(facet_low: int, facet_high: int) -> dict[str, Any]:
        a, b = ext[facet_low], ext[facet_high]
        raw = max(0.0, a["max_eV"] - b["min_eV"])
        pct = max(0.0, a["p_hi_eV"] - b["p_lo_eV"])
        return {"raw_overlap_eV": raw, "percentile_overlap_eV": pct}

    return {
        "population_definition": "common population (cond!='uncond', post-relaxation, pure Pt, facet assigned)",
        "percentile_band": [pct_lo, pct_hi],
        "band_extent": {str(f): ext[f] for f in FACETS},
        "overlap_111_vs_100": _overlap(111, 100),
        "overlap_100_vs_110": _overlap(100, 110),
        "primary_definition": "the raw min/max version is the main value. The percentile version is shown together as an outlier sensitivity",
    }


# ---------------------------------------------------------------------------
# M7: facet mixing ratio of the transition region
# ---------------------------------------------------------------------------


def compute_m7(pop: pd.DataFrame, config: dict[str, Any], cond_by_target: dict[float, str]) -> dict[str, Any]:
    targets = [float(t) for t in config["paper"]["batch2"]["transition_targets_ev"]]
    out = {}
    for t in targets:
        if t not in cond_by_target:
            sys.exit(f"ERROR (M7): target={t} of transition_targets_ev does not exist in the cond of the common population")
        cond = cond_by_target[t]
        sub = pop[pop["cond"] == cond]
        n_total = int(len(sub))
        if n_total == 0:
            sys.exit(f"ERROR (A2 degeneracy check FAIL): M7 target={t} has n=0")
        counts = {str(f): int((sub["facet"] == f).sum()) for f in FACETS}
        sum_check = sum(counts.values())
        if sum_check != n_total:
            sys.exit(f"ERROR (A3 FAIL): M7 target={t} the sum of the per-facet counts {sum_check} != population n {n_total}")
        dominant_facet = max(counts, key=lambda k: counts[k])
        dominant_pct = 100.0 * counts[dominant_facet] / n_total
        nondominant = {k: v for k, v in counts.items() if k != dominant_facet}
        out[str(t)] = {
            "cond": cond,
            "n_total": n_total,
            "facet_counts": counts,
            "facet_pct": {k: 100.0 * v / n_total for k, v in counts.items()},
            "dominant_facet": dominant_facet,
            "dominant_pct": dominant_pct,
            "nondominant_facet_counts": nondominant,
            "a3_check": {"sum": sum_check, "equals_population_n": True},
        }
    return {
        "population_definition": "common population (cond!='uncond', post-relaxation, pure Pt, facet assigned), target conds only",
        "transition_targets_ev": targets,
        "per_target": out,
    }


# ---------------------------------------------------------------------------
# M8: +-0.05 eV/atom follow-up rate
# ---------------------------------------------------------------------------


def compute_m8(
    pop: pd.DataFrame,
    config: dict[str, Any],
    cond_by_target: dict[float, str],
    m17: dict[str, Any],
) -> dict[str, Any]:
    tol = float(config["paper"]["batch2"]["followup_tol_ev"])
    classification_lookup = {row["cond"]: row for row in m17["per_target_classification"]}

    per_target = {}
    for t, cond in sorted(cond_by_target.items()):
        sub = pop[pop["cond"] == cond]
        n = int(len(sub))
        if n == 0:
            sys.exit(f"ERROR (A2 degeneracy check FAIL): M8 target={t} has n=0")
        hits = (sub["EPA_post"] - t).abs() <= tol
        k = int(hits.sum())
        rate = k / n
        ci = _wilson_ci(k, n)
        if cond not in classification_lookup:
            sys.exit(f"ERROR (M8): in M17 per_target_classification cond={cond} does not exist (JOIN impossible)")
        cls = classification_lookup[cond]
        per_target[cond] = {
            "target_eV": t,
            "n": n,
            "k": k,
            "rate": rate,
            "wilson_ci95": [ci[0], ci[1]],
            "in_support": cls["in_support"],
            "band_position": cls["band_position"],
        }

    if len(per_target) != 15:
        sys.exit(f"ERROR (A4 FAIL): M8 per_target count {len(per_target)} != 15")

    peak_cond = max(per_target, key=lambda c: per_target[c]["rate"])
    return {
        "population_definition": "common population (cond!='uncond', post-relaxation, pure Pt, facet assigned), target conds only",
        "tol_eV": tol,
        "per_target": per_target,
        "peak": {"cond": peak_cond, **per_target[peak_cond]},
    }


# ---------------------------------------------------------------------------
# M9: accidental hits outside the support
# ---------------------------------------------------------------------------


def compute_m9(m8: dict[str, Any], config: dict[str, Any], cond_by_target: dict[float, str]) -> dict[str, Any]:
    outside = [float(t) for t in config["paper"]["batch2"]["band_position_outside_ev"]]
    out = {}
    for t in outside:
        if t not in cond_by_target:
            sys.exit(f"ERROR (M9): target={t} of band_position_outside_ev does not exist in the cond of the common population")
        cond = cond_by_target[t]
        if cond not in m8["per_target"]:
            sys.exit(f"ERROR (M9): cond={cond} does not exist in M8 per_target")
        out[cond] = m8["per_target"][cond]
    if len(out) != 6:
        sys.exit(f"ERROR (A4 FAIL): M9 number of outside targets {len(out)} != 6")
    return {
        "population_definition": "common population (cond!='uncond', post-relaxation, pure Pt, facet assigned), only the 6 targets outside the support",
        "outside_targets_ev": outside,
        "tol_eV": m8["tol_eV"],
        "per_target": out,
    }


# ---------------------------------------------------------------------------
# M10: per-facet and per-target novel rate + 4 extension points
# ---------------------------------------------------------------------------


def compute_m10(
    pop: pd.DataFrame,
    nu_pre: pd.DataFrame,
    recon: pd.DataFrame,
    config: dict[str, Any],
    cond_by_target: dict[float, str],
    s1_metrics: dict[str, Any],
    m16: dict[str, Any],
) -> dict[str, Any]:
    """M10: per-facet and per-target novel rate. M10 of the design + 4 points added later."""
    # (a) per-facet novel rate (postrelax, extension point 3: Wilson 95% CI)
    facet_novel = {}
    for f in FACETS:
        sub = pop[pop["facet"] == f]
        n = int(len(sub))
        if n == 0:
            sys.exit(f"ERROR (A2 degeneracy check FAIL): M10 facet={f} has n=0")
        k = int(sub["novel"].sum())
        ci = _wilson_ci(k, n)
        facet_novel[str(f)] = {"n": n, "k": k, "rate": k / n, "wilson_ci95": [ci[0], ci[1]]}

    # (b) per-target novel rate (postrelax)
    per_target_novel = {}
    for t, cond in sorted(cond_by_target.items()):
        sub = pop[pop["cond"] == cond]
        n = int(len(sub))
        k = int(sub["novel"].sum())
        ci = _wilson_ci(k, n)
        per_target_novel[cond] = {"target_eV": t, "n": n, "k": k, "rate": k / n, "wilson_ci95": [ci[0], ci[1]]}

    # --- extension point 1: Spearman of per-target novel rate x per-target density (reuse of M2, 3 levels) ---
    density_windows = s1_metrics["m2_density_mae_spearman"]["density_window_results"]
    ext1 = {}
    conds_sorted = [cond_by_target[t] for t in sorted(cond_by_target)]
    ys = [per_target_novel[c]["rate"] for c in conds_sorted]
    for hw_key, hw_block in density_windows.items():
        density_per_target = hw_block["density_per_target"]
        missing = [c for c in conds_sorted if c not in density_per_target]
        if missing:
            sys.exit(f"ERROR (M10 extension 1): cond missing in the density data: {missing}")
        xs = [density_per_target[c] for c in conds_sorted]
        rho, p = spearmanr(xs, ys)
        ext1[hw_key] = {
            "window_halfwidth_eV": hw_block["window_halfwidth_eV"],
            "spearman_rho": float(rho),
            "p_value": float(p),
            "n": len(conds_sorted),
        }

    # --- extension point 2: per-facet novel rate before relaxation (JOIN of novelty_unique_prerelax + recon_summary.facet) ---
    pre_cond = nu_pre[nu_pre["cond"] != "uncond"].drop(columns=["facet"]).merge(
        recon[["id", "cond", "facet"]], on=["id", "cond"], how="left"
    )
    pre_pure = pre_cond[pre_cond["n_nonPt"] == 0]
    n_facet_unclassified = int(pre_pure["facet"].isna().sum())
    pre_valid = pre_pure[pre_pure["facet"].notna()].copy()
    pre_valid["facet"] = pre_valid["facet"].astype(float)
    prerelax_facet_novel = {}
    for f in FACETS:
        sub = pre_valid[pre_valid["facet"] == float(f)]
        n = int(len(sub))
        if n == 0:
            sys.exit(f"ERROR (M10 extension 2 degeneracy check FAIL): prerelax facet={f} has n=0")
        k = int(sub["novel"].sum())
        ci = _wilson_ci(k, n)
        prerelax_facet_novel[str(f)] = {"n": n, "k": k, "rate": k / n, "wilson_ci95": [ci[0], ci[1]]}
    ext2 = {
        "population_definition": (
            "conditioned generation (cond!='uncond'), before relaxation (novelty_unique_prerelax.csv), "
            "pure Pt (n_nonPt==0, prerelax values). The facet is JOINed from recon_summary.csv (Stage 9, fixed before relaxation)"
        ),
        "n_facet_unclassified_excluded": n_facet_unclassified,
        "by_facet": prerelax_facet_novel,
    }

    # --- extension point 4: cross-check with M16 (per-target breakdown of the 37 DFT candidates, prerelax basis) ---
    m16_per_target = m16["per_target"]
    ext4_rows = []
    for t, cond in sorted(cond_by_target.items()):
        ext4_rows.append(
            {
                "cond": cond,
                "target_eV": t,
                "postrelax_novel_rate": per_target_novel[cond]["rate"],
                "postrelax_novel_n": per_target_novel[cond]["n"],
                "m16_dft_candidate_count_prerelax_basis": m16_per_target.get(cond, 0),
            }
        )
    ext4 = {
        "note": (
            "The per-target counts of M16 are on the prerelax novelty-decision basis (a fact confirmed in M14), "
            "while postrelax_novel_rate of this table is on the postrelax basis, so the populations are at different points in time and "
            "numerical agreement is not asserted (cross-check only by showing the numbers side by side. No equality assertion is made)"
        ),
        "rows": ext4_rows,
    }

    return {
        "facet_breakdown_postrelax": facet_novel,
        "per_target_postrelax": per_target_novel,
        "ext1_density_spearman": ext1,
        "ext2_prerelax_facet_breakdown": ext2,
        "ext3_wilson_ci_note": "also shown as wilson_ci95 in each element of facet_breakdown_postrelax / per_target_postrelax",
        "ext4_m16_crosscheck": ext4,
    }


# ---------------------------------------------------------------------------
# M11: RMSD bisection of healing
# ---------------------------------------------------------------------------


def _run_mwu_test(
    group_a_vals: np.ndarray,
    group_b_vals: np.ndarray,
    min_group_n: int,
    bootstrap_seed: int,
    n_bootstrap: int,
) -> dict[str, Any]:
    """The same test and the same implementation as the existing D10-C (run_mwu_test of 10_evaluate/scripts/stats_rmsd.py:202-262)
    are physically copied and reused (M11 of the design. Self-containment
    rule of the project)."""
    import statistics

    from scipy.stats import mannwhitneyu

    n_a, n_b = len(group_a_vals), len(group_b_vals)
    if n_a < min_group_n or n_b < min_group_n:
        return {
            "n_a": n_a,
            "n_b": n_b,
            "test": "mann_whitney_u",
            "alternative": "two-sided",
            "U": None,
            "p_value": None,
            "effect_size_name": None,
            "effect_size": None,
            "effect_size_ci95": None,
            "median_diff_A": None,
            "median_diff_ci95": None,
            "test_skipped_reason": f"n_a={n_a} or n_b={n_b} < min_group_n={min_group_n}",
        }

    res = mannwhitneyu(group_a_vals, group_b_vals, alternative="two-sided")
    U = float(res.statistic)
    p_value = float(res.pvalue)
    r = 1.0 - 2.0 * U / (n_a * n_b)
    median_diff = float(statistics.median(group_a_vals) - statistics.median(group_b_vals))

    rng = np.random.default_rng(bootstrap_seed)
    arr_a = np.asarray(group_a_vals, dtype=float)
    arr_b = np.asarray(group_b_vals, dtype=float)
    boot_r = np.empty(n_bootstrap)
    boot_diff = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sa = rng.choice(arr_a, size=n_a, replace=True)
        sb = rng.choice(arr_b, size=n_b, replace=True)
        u_i = mannwhitneyu(sa, sb, alternative="two-sided").statistic
        boot_r[i] = 1.0 - 2.0 * u_i / (n_a * n_b)
        boot_diff[i] = float(np.median(sa) - np.median(sb))

    return {
        "n_a": n_a,
        "n_b": n_b,
        "test": "mann_whitney_u",
        "alternative": "two-sided",
        "U": U,
        "p_value": p_value,
        "effect_size_name": (
            "rank_biserial_r = 1 - 2*U_a/(n_a*n_b); r>0 means group_a RMSD tends SMALLER than group_b"
        ),
        "effect_size": r,
        "effect_size_ci95": [float(np.percentile(boot_r, 2.5)), float(np.percentile(boot_r, 97.5))],
        "median_diff_A": median_diff,
        "median_diff_ci95": [float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))],
        "test_skipped_reason": None,
    }


def _m11_binarize(
    pre_subset: pd.DataFrame, nu_post: pd.DataFrame, rgs: pd.DataFrame, label: str
) -> dict[str, Any]:
    merged = pre_subset.merge(
        nu_post[["id", "cond", "novel", "n_nonPt"]],
        on=["id", "cond"],
        how="inner",
        suffixes=("_pre", "_post"),
    )
    n_prerelax_novel = int(len(pre_subset))
    n_survived_to_postrelax = int(len(merged))
    merged = merged.merge(
        rgs[["id", "cond", "converged", "rmsd_movable_A"]], on=["id", "cond"], how="left", validate="one_to_one"
    )
    if merged["converged"].isna().any():
        sys.exit(f"ERROR (M11 {label}): missing values in the relax_generated_summary.csv join")
    n_excluded_nonconverged = int((merged["converged"] != True).sum())  # noqa: E712
    conv = merged[merged["converged"] == True]  # noqa: E712

    groups = {}
    for key, novel_flag in (("novel_kept", True), ("healed", False)):
        sub = conv[conv["novel_post"] == novel_flag]
        vals = sub["rmsd_movable_A"].to_numpy(dtype=float)
        n = int(len(vals))
        groups[key] = {
            "n": n,
            "median_A": float(np.median(vals)) if n else None,
            "q25_A": float(np.percentile(vals, 25)) if n else None,
            "q75_A": float(np.percentile(vals, 75)) if n else None,
            "n_nonpt_in_group": int((sub["n_nonPt_post"] > 0).sum()),
            "_values": vals,
        }

    return {
        "label": label,
        "n_prerelax_novel": n_prerelax_novel,
        "n_survived_to_postrelax": n_survived_to_postrelax,
        "n_excluded_not_relaxed": n_prerelax_novel - n_survived_to_postrelax,
        "n_excluded_nonconverged": n_excluded_nonconverged,
        "groups": groups,
    }


def compute_m11(
    nu_pre: pd.DataFrame, nu_post: pd.DataFrame, rgs: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """M11: RMSD bisection of healing.

    Population (implementer's decision; see the final report): the common default of the design (conditioned, pure Pt)
    is a default aimed mainly at the facet classification and the per-target analysis (M5-M10), and the Fig. 3(c) of Sec. 3.3 of the manuscript
    to which M11 (healing) corresponds targets "all structures judged novel before relaxation",
    with no distinction between conditioned/unconditioned (the "all 2914 structures" and "920 structures" of the old draft
    correspond to uncond+cond combined). Therefore the main value is for all structures (uncond+cond) without the pure-Pt restriction
    (that facet is not defined at prerelax and that nonPt structures become novel almost automatically is a known matter of novelty_unique.py
    and does not affect the healing-group bisection itself), and the version with the common default (conditioned, pure Pt)
    is shown together as a secondary value.
    """
    stats_cfg = config["evaluate"]["stats"]
    bootstrap_seed = int(stats_cfg["bootstrap_seed"])
    min_group_n = int(stats_cfg["min_group_n"])
    n_bootstrap = 10000  # the same existing value as run() of stats_rmsd.py (evaluate.stats.ci=="bootstrap_10000")

    pre_novel_all = nu_pre[nu_pre["novel"] == True]  # noqa: E712
    primary = _m11_binarize(pre_novel_all, nu_post, rgs, "primary_all_uncond_and_cond")

    pre_novel_cond_pure = nu_pre[
        (nu_pre["cond"] != "uncond") & (nu_pre["novel"] == True) & (nu_pre["n_nonPt"] == 0)  # noqa: E712
    ]
    secondary = _m11_binarize(pre_novel_cond_pure, nu_post, rgs, "secondary_cond_only_pure_pt")

    def _finish(block: dict[str, Any]) -> dict[str, Any]:
        g = block.pop("groups")
        vals_kept = g["novel_kept"].pop("_values")
        vals_healed = g["healed"].pop("_values")
        test = _run_mwu_test(vals_kept, vals_healed, min_group_n, bootstrap_seed, n_bootstrap)
        block["groups"] = g
        block["mann_whitney_u_test"] = {
            "group_a": "novel_kept(postrelax novel==True)",
            "group_b": "healed(postrelax novel==False)",
            **test,
        }
        return block

    primary = _finish(primary)
    secondary = _finish(secondary)

    return {
        "a0_status": (
            "A0 premise confirmation PASS: the raw per-structure RMSD values are in "
            "the rmsd_movable_A column of 10_evaluate/output/<gen_id>/relax_generated_summary.csv "
            "(the same input that 10_evaluate/scripts/stats_rmsd.py reads in Stage 10e). They are referred to without recomputing"
        ),
        "group_definition": (
            "The structures judged novel==True at prerelax are split by the novel decision at postrelax into "
            "novel_kept (also novel at postrelax) and healed (non-novel at postrelax). "
            "Only converged==True structures (all converged; see M15)"
        ),
        "primary_population_all_uncond_and_cond": primary,
        "secondary_population_cond_only_pure_pt_common_default": secondary,
        "population_choice_note": (
            "Implementer's decision: the main value is for the population of all structures (uncond+cond) (consistent with the target of Fig. 3(c) of Sec. 3.3 of the manuscript). "
            "The version that strictly follows the common default of the design (conditioned, pure Pt) is shown together as a secondary value. "
            "Reproducing the numbers of the old draft (920/382/538/p=8.4e-43 etc.) is not an aim (prohibited by the design)"
        ),
    }


# ---------------------------------------------------------------------------
# M12: NN distance of the 37 DFT candidates -- abolished and replaced by M12-prime (number with no match)
# (decided by the author. For the history see the docstring at the top of this file)
# ---------------------------------------------------------------------------


def compute_m12_status(dft_candidates: pd.DataFrame) -> dict[str, Any]:
    """M12 was stopped because a contradiction of the design was found in the measurement before implementation, and

    was replaced by M12' (number with no match) by the author's decision.
    For the details see the section "History of the stop of M12" in the docstring at the top of this file, the `resolution` field,
    and the implementation report. Here only the fact of the stop at that time, the measured results that were its basis, and
    the content of the resolution after the replacement are recorded (no numbers are fabricated).
    """
    n = int(len(dft_candidates))
    return {
        "status": "SUPERSEDED_BY_M12PRIME",
        "n_candidates": n,
        "reason_summary": (
            "The sm_presets.novelty setting specified by the design M12 (ltol=0.2, stol=0.025, "
            "angle_tol=5.0), when used for StructureMatcher.get_rms_dist, is identical to the matching tolerance "
            "of the novelty decision (fit), so for a truly novel structure (by definition not matching any reference "
            "within this tolerance) all reference pairs become None and the NN distance becomes "
            "undefined in principle (type C12: the check/measurement does not hold structurally). "
            "Because of this contradiction M12 was abolished and replaced by M12' (number with no match)"
        ),
        "empirical_verification": {
            "method": (
                "For each of the 37 DFT candidates, the postrelax topN cif "
                "(10_evaluate/output/<gen_id>/topn/<cond>/<id>_topN.cif; the same preprocessing as the novelty decision: "
                "unwrap_z + vac_normalize pad_A=12.0) was matched against all pairs of the 349 training structures (same atom-count bucket) with "
                "StructureMatcher.get_rms_dist of the sm_presets.novelty setting "
                "(interactive verification at implementation time; the commands are in the implementation report)"
            ),
            "n_with_finite_nn_distance": 19,
            "n_undefined_none_for_all_same_natoms_refs": 18,
            "undefined_fraction": round(18 / 37, 4),
            "cross_check_with_production_data": (
                "The 19 structures for which finite values were obtained agreed completely with the matched_ref_material_id column of novelty_unique_postrelax.csv "
                "(example: gen_116/epa_-4.7 -> Pt_110_3x3x1_v2-02_a1-22_Pt). "
                "This is consistent with the fact that the novel/unique columns of dft_candidates.csv are on the prerelax decision basis (already confirmed in M14) and that "
                "part of the structures that were novel at prerelax healed to known configurations at postrelax "
                "(the same root as the phenomenon of M11)"
            ),
            "loosened_tolerance_probe_diagnostic_only": {
                "settings": "ltol=0.5, stol=0.5, angle_tol=15.0, scale=True (not used in production; diagnostic purpose only)",
                "example_finite_values": [0.160, 0.187, 0.222],
                "note": "Of the same order as the example value 0.269 in Sec. 3.4 of the manuscript. Suggests that the old draft may have used a looser setting",
            },
        },
        "resolution": (
            "By the author's decision M12 (NN distance) was abolished and replaced by M12' (number with no match) "
            "(source: the design / a commit). The value of M12' is expressed in this block by "
            "empirical_verification.n_undefined_none_for_all_same_natoms_refs(=18) and "
            f"n_candidates(={n}) as: 18/{n} have no match "
            "(they match none of the 349 training structures with the sm_presets.novelty setting = truly novel). "
            "No additional run is needed (already measured in the investigation at the time of the stop in the second part)"
        ),
        "outputs_not_produced": [
            # M12 is permanently not produced because it was abolished by the author's decision.
            # The NN distance as an indicator itself was abolished, so the CSV is not output in the future either (it is not awaiting reimplementation).
            "12_paper/output/nn_distance_dft_candidates_<gen_id>.csv",
        ],
    }


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------


def _fmt_pct(x: float | None) -> str:
    return "N/A" if x is None else f"{x * 100:.2f}%"


def _write_summary_md(
    path: Path,
    gen_id: str,
    m5: dict,
    m6: dict,
    m7: dict,
    m8: dict,
    m9: dict,
    m10: dict,
    m11: dict,
    m12: dict,
    m13: dict,
    m14: dict,
    m15: dict,
    m16: dict,
    m17: dict,
) -> None:
    lines = []
    lines.append("# Stage 12 second batch: summary of manuscript numbers (M5-M17)")
    lines.append("")
    lines.append(f"- gen_id (canonical arm fixed): {gen_id}")
    lines.append("- Design: Stage 12 second-batch manuscript-metrics design")
    lines.append("- This table is a draft for replacing values in the manuscript. Reflecting it into the manuscript draft is done separately.")
    lines.append(
        "- M12 had been stopped because the setting specified by the design does not work structurally for the DFT candidate population, but "
        "by the author's decision, M12 was abolished and replaced by M12' (number with no match) "
        "(see the lower part and the implementation report)."
    )
    lines.append("")
    lines.append("## Correspondence table: manuscript location -> location (old) -> new value")
    lines.append("")
    lines.append("| ID | target | new value |")
    lines.append("|---|---|---|")

    b111, b100, b110 = m5["bands"]["111"], m5["bands"]["100"], m5["bands"]["110"]
    p1 = m5["pairs"]["111_vs_100"]
    p2 = m5["pairs"]["100_vs_110"]
    lines.append(
        f"| M5 | facet band centre spacing / within-band SD ratio (pooled SD as the main value) | n={m5['population_n']}; "
        f"(111)median{b111['median_eV']:.3f}±{b111['sd_eV']:.3f}(n={b111['n']}), "
        f"(100)median{b100['median_eV']:.3f}±{b100['sd_eV']:.3f}(n={b100['n']}), "
        f"(110)median{b110['median_eV']:.3f}±{b110['sd_eV']:.3f}(n={b110['n']}); "
        f"(111)-(100) ratio={p1['ratio_pooled_sd']:.2f} (simple-mean SD version {p1['ratio_mean_sd']:.2f}), "
        f"(100)-(110) ratio={p2['ratio_pooled_sd']:.2f} (simple-mean SD version {p2['ratio_mean_sd']:.2f}) |"
    )
    o1 = m6["overlap_111_vs_100"]
    o2 = m6["overlap_100_vs_110"]
    lines.append(
        f"| M6 | overlap width of the facet-band tails (raw min/max version) | "
        f"(111)-(100)={o1['raw_overlap_eV']:.4f} eV/atom (p1-99 version {o1['percentile_overlap_eV']:.4f}); "
        f"(100)-(110)={o2['raw_overlap_eV']:.4f} eV/atom (p1-99 version {o2['percentile_overlap_eV']:.4f}) |"
    )
    m7_str = "; ".join(
        f"{t}: dominant {v['dominant_facet']}={v['dominant_pct']:.1f}%, non-dominant {v['nondominant_facet_counts']}"
        for t, v in sorted(m7["per_target"].items(), key=lambda kv: float(kv[0]))
    )
    lines.append(f"| M7 | facet mixing ratio of the 4 targets of the transition region | {m7_str} |")
    peak = m8["peak"]
    lines.append(
        f"| M8 | +-{m8['tol_eV']} eV/atom follow-up rate (peak) | "
        f"{peak['cond']}: {_fmt_pct(peak['rate'])}({peak['k']}/{peak['n']}, "
        f"95%CI[{_fmt_pct(peak['wilson_ci95'][0])},{_fmt_pct(peak['wilson_ci95'][1])}]) |"
    )
    m9_str = "; ".join(
        f"{v['target_eV']}: {v['k']}/{v['n']}({_fmt_pct(v['rate'])})"
        for v in sorted(m9["per_target"].values(), key=lambda v: v["target_eV"])
    )
    lines.append(f"| M9 | accidental hits of the 6 targets outside the support | {m9_str} |")
    fb10 = m10["facet_breakdown_postrelax"]
    lines.append(
        f"| M10 | per-facet novel rate (postrelax) | "
        f"(111){_fmt_pct(fb10['111']['rate'])}(n={fb10['111']['n']}), "
        f"(100){_fmt_pct(fb10['100']['rate'])}(n={fb10['100']['n']}), "
        f"(110){_fmt_pct(fb10['110']['rate'])}(n={fb10['110']['n']}) |"
    )
    ext1_str = "; ".join(
        f"hw={v['window_halfwidth_eV']}:rho={v['spearman_rho']:.3f}(p={v['p_value']:.4f})"
        for v in m10["ext1_density_spearman"].values()
    )
    lines.append(f"| M10 extension 1 | per-target novel rate x density Spearman | {ext1_str} |")
    m11p = m11["primary_population_all_uncond_and_cond"]
    gk, gh = m11p["groups"]["novel_kept"], m11p["groups"]["healed"]
    mwu = m11p["mann_whitney_u_test"]
    lines.append(
        f"| M11 | RMSD bisection of healing (population of all structures, main value) | "
        f"prerelax novel={m11p['n_prerelax_novel']} structures, remaining in postrelax={m11p['n_survived_to_postrelax']} structures; "
        f"novel_kept median {gk['median_A']:.4f} A (n={gk['n']}), healed median {gh['median_A']:.4f} A (n={gh['n']}); "
        f"Mann-Whitney p={mwu['p_value']:.3e}, r={mwu['effect_size']:.3f} |"
    )
    m12_ev = m12["empirical_verification"]
    lines.append(
        f"| M12->M12' | no-match count of the {m12['n_candidates']} DFT candidates (NN distance abolished) | "
        f"status={m12['status']}; "
        f"{m12_ev['n_undefined_none_for_all_same_natoms_refs']}/{m12['n_candidates']} have no match"
        f"({m12_ev['undefined_fraction'] * 100:.1f}%); see the lower part of this summary for details |"
    )

    m13_pre_all = m13["prerelax"]["overall"]["novel"]
    m13_post_all = m13["postrelax"]["overall"]["novel"]
    m13_pre_uncond = m13["prerelax"]["unconditional_only"]["novel"]
    m13_post_uncond = m13["postrelax"]["unconditional_only"]["novel"]
    m13_pre_cond = m13["prerelax"]["conditional_only"]["novel"]
    m13_post_cond = m13["postrelax"]["conditional_only"]["novel"]
    lines.append(
        f"| M13 | novel rate (overall/conditioned/unconditioned, prerelax->postrelax) | "
        f"overall {_fmt_pct(m13_pre_all['rate'])}({m13_pre_all['k']}/{m13_pre_all['n']})->"
        f"{_fmt_pct(m13_post_all['rate'])}({m13_post_all['k']}/{m13_post_all['n']}); "
        f"conditioned {_fmt_pct(m13_pre_cond['rate'])}->{_fmt_pct(m13_post_cond['rate'])}; "
        f"unconditioned {_fmt_pct(m13_pre_uncond['rate'])}->{_fmt_pct(m13_post_uncond['rate'])} |"
    )
    fb = m14["dft_selection_funnel_prerelax_basis"]["stages"]
    fb_str = " -> ".join(f"{s['stage']}={s['n']}" for s in fb)
    rb = m14["recon_relax_funnel"]
    lines.append(f"| M14a | DFT candidate selection funnel (prerelax basis) | {fb_str} |")
    lines.append(
        f"| M14b | recon/relax funnel (breakdown of the 28-structure difference) | "
        f"generated {rb['n_generated_total']} -> relaxation succeeded {rb['n_relax_success_status_ok']} "
        f"(excluded {rb['n_excluded_status_skipped']} structures: {rb['skip_reason_breakdown']}) |"
    )
    m15v = m15["value"]
    lines.append(
        f"| M15 | relaxation convergence rate (transcribed from the gate) | "
        f"mean_all={m15v['mean_all']}, CI={m15v['ci_wilson95_all']}, n={m15v['n_all']} |"
    )
    m16_str = ", ".join(f"{k}:{v}" for k, v in sorted(m16["per_target"].items()))
    lines.append(f"| M16 | per-target breakdown of the 37 DFT candidates | {m16_str} |")
    lines.append(
        f"| M17 | canonicalization of the support range {m17['support_range_ev']} | "
        f"measured min/max (raw) of epa_eV in dataset.csv={m17['dataset_epa_ev_min_max_raw']}, "
        f"for the per-target classification see per_target_classification in this file |"
    )
    lines.append("")
    lines.append("## History of M12 (abolished and replaced by M12') (summary)")
    lines.append("")
    lines.append(f"- status: {m12['status']}")
    lines.append(f"- {m12['reason_summary']}")
    ev = m12["empirical_verification"]
    lines.append(
        f"- measured: of the 37 candidates, {ev['n_undefined_none_for_all_same_natoms_refs']} "
        f"({ev['undefined_fraction']*100:.1f}%) have an undefined NN distance with the settings specified by the design"
    )
    lines.append("")
    lines.append(
        "## For the detailed numbers, see manuscript_metrics_batch2_<gen_id>.json in the same directory."
    )
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run(config: dict[str, Any]) -> None:
    inputs = load_inputs(config)
    gen_id = inputs["gen_id"]
    nu_pre = inputs["nu_pre"]
    nu_post = inputs["nu_post"]
    recon = inputs["recon"]
    dft_manifest = inputs["dft_manifest"]
    dft_candidates = inputs["dft_candidates"]
    dataset_df = inputs["dataset_df"]
    pe = inputs["pe"]
    rgs = inputs["rgs"]
    s1_metrics = inputs["s1_metrics"]
    gate_json = inputs["gate_json"]
    gate_path = inputs["gate_path"]
    a1_report = inputs["a1_report"]

    print("=== A1: measured confirmation of the inputs ===")
    for k, v in a1_report.items():
        if "n_rows" in v:
            print(f"  {k}: n_rows={v['n_rows']}, columns={v['columns']}")
        else:
            print(f"  {k}: {v}")

    # --- First part (M13-M17. Existing logic unchanged) ---
    m13 = compute_m13(nu_pre, nu_post, gate_json)
    print(
        "=== M13 done: prerelax overall novel="
        f"{m13['prerelax']['overall']['novel']['rate']:.4f} "
        f"postrelax overall novel={m13['postrelax']['overall']['novel']['rate']:.4f} "
        f"(gate crosscheck: {m13['gate_crosscheck']['status']}) ==="
    )

    m14 = compute_m14(recon, dft_manifest)
    print(
        "=== M14 done: recon/relax funnel diff_check="
        f"{m14['recon_relax_funnel']['diff_check']['status']} "
        f"skip_breakdown={m14['recon_relax_funnel']['skip_reason_breakdown']} ==="
    )

    m15 = compute_m15(gate_json, gate_path)
    print(f"=== M15 done: mean_all={m15['value']['mean_all']} n={m15['value']['n_all']} ===")

    m16 = compute_m16(dft_candidates, dft_manifest)
    print(f"=== M16 done: n_total={m16['n_total']} per_target={m16['per_target']} ===")

    m17 = compute_m17(config, dataset_df, pe)
    print(f"=== M17 done: support_range_ev={m17['support_range_ev']} ({m17['assertion']}) ===")

    # --- Second part (M5-M12. Added in this revision) ---
    pop = _pop_common(pe, nu_post)
    cond_by_target = _cond_by_target(pop)
    print(f"=== common population (cond!='uncond', post-relaxation, pure Pt, facet assigned) n={len(pop)} ===")

    m5 = compute_m5(pop)
    print(
        "=== M5 done: (111)-(100)ratio_pooled="
        f"{m5['pairs']['111_vs_100']['ratio_pooled_sd']:.3f} "
        f"(100)-(110)ratio_pooled={m5['pairs']['100_vs_110']['ratio_pooled_sd']:.3f} "
        f"(A7 identity check: {m5['a7_degenerate_check']['status']}) ==="
    )

    m6 = compute_m6(pop, config)
    print(
        "=== M6 done: overlap(111-100)="
        f"{m6['overlap_111_vs_100']['raw_overlap_eV']:.4f} "
        f"overlap(100-110)={m6['overlap_100_vs_110']['raw_overlap_eV']:.4f} ==="
    )

    m7 = compute_m7(pop, config, cond_by_target)
    print(f"=== M7 done: n_targets={len(m7['per_target'])} ===")

    m8 = compute_m8(pop, config, cond_by_target, m17)
    print(f"=== M8 done: peak={m8['peak']['cond']} rate={m8['peak']['rate']:.4f} ===")

    m9 = compute_m9(m8, config, cond_by_target)
    print(f"=== M9 done: n_targets={len(m9['per_target'])} ===")

    m10 = compute_m10(pop, nu_pre, recon, config, cond_by_target, s1_metrics, m16)
    print(
        "=== M10 done: facet novel rate (111)="
        f"{m10['facet_breakdown_postrelax']['111']['rate']:.4f} "
        f"(100)={m10['facet_breakdown_postrelax']['100']['rate']:.4f} "
        f"(110)={m10['facet_breakdown_postrelax']['110']['rate']:.4f} ==="
    )

    m11 = compute_m11(nu_pre, nu_post, rgs, config)
    m11p = m11["primary_population_all_uncond_and_cond"]
    print(
        "=== M11 done: novel_kept n="
        f"{m11p['groups']['novel_kept']['n']} healed n={m11p['groups']['healed']['n']} "
        f"p={m11p['mann_whitney_u_test']['p_value']:.3e} ==="
    )

    m12 = compute_m12_status(dft_candidates)
    print(f"=== M12: {m12['status']} ({m12['empirical_verification']['n_undefined_none_for_all_same_natoms_refs']} of 37 are undefined) ===")

    output_dir = PROJECT_ROOT / "12_paper" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "meta": {
            "gen_id": gen_id,
            "registry_gen_id_at_run_time": config["registry"]["gen_id"],
            "design_ref": "docs/design/17_stage12_paper_metrics_batch2.md §3, §9 (M5-M17)",
            "scope_note": (
                "M12 had been stopped because of a design contradiction (NN distance undefined), but by the author's decision "
                "it was replaced by M12' (number with no match) (see status). "
                "No CSV/per-structure values are output (the NN distance itself was abolished, so they are permanently unnecessary)."
            ),
        },
        "acceptance_checks": {
            "A1_input_realized": a1_report,
            "A0_m11_rmsd_raw_source": a1_report["relax_generated_summary_csv_A0"]["a0_conclusion"],
            "A2_m5_m6_m7_m8_m9_m10_band_n_check": "PASS (n>0 for each facet band / each target. Implemented to stop with sys.exit if 0)",
            "A3_m7_facet_count_sum_check": "PASS (asserts that the sum of the per-facet counts = population n for each target; see m7.per_target[*].a3_check)",
            "A4_m8_m9_target_coverage": {
                "m8_n_targets": len(m8["per_target"]),
                "m9_n_targets": len(m9["per_target"]),
                "status": "PASS" if len(m8["per_target"]) == 15 and len(m9["per_target"]) == 6 else "FAIL",
            },
            "A5_m12_not_applicable": (
            "M12 is replaced by M12' and the 37-row CSV (NN distance) is permanently not output (see m12.status)"
            ),
            "A7_m5_degenerate_check": m5["a7_degenerate_check"]["status"],
            "M13_gate_crosscheck": m13["gate_crosscheck"],
            "M14_funnel_diff_checks": {
                "recon_relax_funnel_diff_check": m14["recon_relax_funnel"]["diff_check"],
                "recon_relax_funnel_skip_breakdown_sum_check": m14["recon_relax_funnel"]["skip_reason_breakdown_sum_check"],
            },
            "M16_totals_check": m16["per_target_sum_check"],
            "M17_support_range_assertion": m17["assertion"],
        },
        "population_summary_A6": {
            "common_default_pop_n": int(len(pop)),
            "m11_primary_pop_n_prerelax_novel": m11["primary_population_all_uncond_and_cond"]["n_prerelax_novel"],
            "m11_secondary_pop_n_prerelax_novel": m11["secondary_population_cond_only_pure_pt_common_default"]["n_prerelax_novel"],
        },
        "m5_band_center_sd_ratio": m5,
        "m6_band_tail_overlap": m6,
        "m7_transition_facet_mix": m7,
        "m8_ontarget_followup_rate": m8,
        "m9_offsupport_incidental_hits": m9,
        "m10_facet_target_novelty": m10,
        "m11_healing_rmsd_bisection": m11,
        "m12_nn_distance": m12,
        "m13_novelty_unique_distribution": m13,
        "m14_funnel": m14,
        "m15_relax_converged_rate": m15,
        "m16_dft_candidates_by_target": m16,
        "m17_support_range_and_band_position": m17,
    }

    json_path = output_dir / f"manuscript_metrics_batch2_{gen_id}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Wrote {json_path}")

    summary_path = output_dir / "manuscript_metrics_batch2_summary.md"
    _write_summary_md(summary_path, gen_id, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15, m16, m17)
    print(f"Wrote {summary_path}")
