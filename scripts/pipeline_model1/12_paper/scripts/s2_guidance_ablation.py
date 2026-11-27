#!/usr/bin/env python3
"""Stage 12 (12_paper) second batch: guidance 2.0 vs 4.0 ablation comparison.

The canonical arm (guidance 2.0, gen-epasurf-s42-20260808) and the second arm (guidance 4.0,
gen-epasurf-s42-g40-20260810) are compared on 4 indicators with the same 9 targets and the same definitions
(see the design). No decision gate is set (descriptive statistics; for replacing the old SI).

The 4 indicators:
  1. n-weighted mean MAE (post-relaxation, pure Pt): the n-weighted mean of the per-target MAE
  2. +-0.05 eV/atom follow-up rate: per target and the mean
  3. effective yield: the ratio of "Stage 9 recon succeeded and Stage 10a relaxation converged" to the number generated
  4. facet-unclassifiable rate: the per-target ratio of structures for which the facet assignment failed in the Stage 9 recon

All parameters are injected from config['paper']['guidance_ablation'] (no CLI
default values; project implementation convention). Execution is only via
`runner.py --stage 12_paper --stage-args "--substage s2"`.

Design reference: docs/design/16_guidance40_ablation_rerun.md §6
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# input loading (per arm)
# ---------------------------------------------------------------------------


def _require_columns(df: pd.DataFrame, expected: list[str], path: Path) -> None:
    missing = [c for c in expected if c not in df.columns]
    if missing:
        sys.exit(
            f"ERROR (no silent fallback): {path} lacks the expected columns: {missing}. "
            f"actual columns: {list(df.columns)}"
        )


def _target_cond_labels(targets_ev: list[float]) -> dict[float, str]:
    """Map the numbers of the 9 targets to the cond string representation ('epa_-5.4' etc.) of Stage 7 and later."""
    return {float(v): f"epa_{float(v):.1f}" for v in targets_ev}


def load_arm_inputs(gen_id: str) -> dict[str, Any]:
    """Load the 3 input files of the design and confirm by measurement the columns and the uniqueness of (id,cond).

    A mismatch is not absorbed by the implementation but stops with sys.exit (no silent fallback).
    """
    epa_raw_path = PROJECT_ROOT / "08_epa_raw" / "output" / gen_id / "epa_raw.csv"
    recon_path = PROJECT_ROOT / "09_reconstruct" / "output" / gen_id / "recon_summary.csv"
    post_relax_path = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "post_relax_epa.csv"

    for p in (epa_raw_path, recon_path, post_relax_path):
        if not p.exists():
            sys.exit(f"ERROR: expected input not found: {p}")

    epa_raw = pd.read_csv(epa_raw_path)
    recon = pd.read_csv(recon_path)
    pe = pd.read_csv(post_relax_path)

    _require_columns(epa_raw, ["id", "cond", "EPA", "n_nonPt"], epa_raw_path)
    _require_columns(recon, ["id", "cond", "facet", "status", "skip_reason"], recon_path)
    _require_columns(pe, ["id", "cond", "facet", "N_top", "EPA_post"], post_relax_path)

    # --- sanity: uniqueness of (id,cond) ---
    for df, path in ((epa_raw, epa_raw_path), (recon, recon_path), (pe, post_relax_path)):
        n_dup = int(df.duplicated(subset=["id", "cond"]).sum())
        if n_dup != 0:
            sys.exit(f"ERROR ((id,cond) uniqueness FAIL): {path} has {n_dup} duplicates")

    return {
        "epa_raw_path": epa_raw_path,
        "recon_path": recon_path,
        "post_relax_path": post_relax_path,
        "epa_raw": epa_raw,
        "recon": recon,
        "pe": pe,
    }


def _load_failures(epa_raw_path: Path) -> list[dict[str, Any]]:
    """Load epa_raw_failures.json.

    If the file does not exist, it is treated as equivalent to 0 failures (the normal case without disclosed exclusions.
    If there are missing rows but this file is absent, the conservation-law check of the caller FAILs).
    If the file exists but lacks the 'failures' key, it is a format anomaly and the script stops
    (no silent fallback).
    """
    failures_path = epa_raw_path.parent / "epa_raw_failures.json"
    if not failures_path.exists():
        return []
    with open(failures_path, encoding="utf-8") as f:
        fdata = json.load(f)
    if "failures" not in fdata:
        sys.exit(f"ERROR: {failures_path} has no 'failures' key: {fdata}")
    return fdata["failures"]


# ---------------------------------------------------------------------------
# computation of the 4 indicators per arm (logic common to both arms. Making the calls go through the same function
# structurally guarantees "identity of the indicator definitions of both arms").
# ---------------------------------------------------------------------------


def compute_arm_metrics(
    gen_id: str, targets_ev: list[float], tol_ev: float, expected_n_generated: int
) -> dict[str, Any]:
    data = load_arm_inputs(gen_id)
    epa_raw, recon, pe = data["epa_raw"], data["recon"], data["pe"]

    labels = _target_cond_labels(targets_ev)  # {-5.4: 'epa_-5.4', ...}
    cond_to_target = {cond: val for val, cond in labels.items()}
    target_conds = list(labels.values())

    present_conds = set(epa_raw["cond"].unique().tolist())
    missing_conds = [c for c in target_conds if c not in present_conds]
    if missing_conds:
        sys.exit(
            f"ERROR: gen_id={gen_id} epa_raw.csv lacks the 9 target conditions: {missing_conds}. "
            f"actual cond: {sorted(present_conds)}"
        )

    epa_raw_t = epa_raw[epa_raw["cond"].isin(target_conds)].copy()
    recon_t = recon[recon["cond"].isin(target_conds)].copy()
    pe_t = pe[pe["cond"].isin(target_conds)].copy()

    # --- sanity: conservation law of the number generated ---
    # For each of the 9 targets, rows(epa_raw.csv) + failures(epa_raw_failures.json) == 128.
    # Only disclosed exclusions (broken structures etc., recorded with id/cond/reason in epa_raw_failures.json)
    # are allowed. Row loss without disclosure (silent loss) is detected as before.
    n_generated_total = int(len(epa_raw_t))
    per_target_n_generated = {c: int((epa_raw_t["cond"] == c).sum()) for c in target_conds}

    n_targets = len(target_conds)
    if expected_n_generated % n_targets != 0:
        sys.exit(
            f"ERROR: expected_n_generated({expected_n_generated}) is not divisible by the number of targets({n_targets}) "
            "so the per-target expected value cannot be determined"
        )
    expected_per_target = expected_n_generated // n_targets

    failures = _load_failures(data["epa_raw_path"])
    per_target_n_failures: dict[str, int] = {c: 0 for c in target_conds}
    excluded_broken_detail: list[dict[str, str]] = []
    for i, entry in enumerate(failures):
        missing_keys = [k for k in ("id", "cond", "reason") if not entry.get(k)]
        if missing_keys:
            sys.exit(
                f"ERROR (failures not identifiable FAIL): gen_id={gen_id} epa_raw_failures.json "
                f"failures[{i}] lacks required keys: {missing_keys}. entry={entry}"
            )
        c = entry["cond"]
        if c in per_target_n_failures:
            per_target_n_failures[c] += 1
            excluded_broken_detail.append(
                {"id": entry["id"], "cond": c, "reason": entry["reason"]}
            )

    conservation_mismatches = [
        {
            "cond": c,
            "n_rows": per_target_n_generated[c],
            "n_failures": per_target_n_failures[c],
            "sum": per_target_n_generated[c] + per_target_n_failures[c],
            "expected": expected_per_target,
        }
        for c in target_conds
        if per_target_n_generated[c] + per_target_n_failures[c] != expected_per_target
    ]
    if conservation_mismatches:
        sys.exit(
            f"ERROR (conservation of the number generated FAIL): gen_id={gen_id} rows+failures != "
            f"{expected_per_target} (expected value) for these targets: {conservation_mismatches}"
        )

    n_excluded_broken = sum(per_target_n_failures.values())

    # --- post-relaxation pure-Pt population (common to indicators 1 and 2) ---
    # The relaxation (Stage 10a) does not change the atomic species (cell_filter: none, only atomic positions are optimized), so
    # n_nonPt (the number of non-Pt atoms) has the same value in prerelax (epa_raw.csv) and postrelax.
    # post_relax_epa.csv itself has no n_nonPt column, so it is joined from epa_raw.csv.
    merged = pe_t.merge(
        epa_raw_t[["id", "cond", "n_nonPt"]], on=["id", "cond"], how="left", validate="one_to_one"
    )
    if merged["n_nonPt"].isna().any():
        sys.exit(
            f"ERROR: gen_id={gen_id} missing values in the (id,cond) join of post_relax_epa.csv <-> epa_raw.csv"
        )
    population_pure_pt = merged[merged["n_nonPt"] == 0].copy()

    population_definition = (
        "post-relaxation (post_relax_epa.csv) and pure Pt (n_nonPt==0, the prerelax value of epa_raw.csv joined. "
        "relaxation does not change the atomic species, so prerelax=postrelax is reused) and the 9 targets"
    )

    # --- indicator 1: n-weighted mean MAE (post-relaxation, pure Pt) ---
    per_target_mae: dict[str, float] = {}
    per_target_n_mae: dict[str, int] = {}
    for c in target_conds:
        sub = population_pure_pt[population_pure_pt["cond"] == c]
        n = int(len(sub))
        if n == 0:
            sys.exit(
                f"ERROR: gen_id={gen_id} cond={c} the post-relaxation pure-Pt population is empty, so the MAE cannot be computed"
            )
        per_target_mae[c] = float((sub["EPA_post"] - cond_to_target[c]).abs().mean())
        per_target_n_mae[c] = n
    n_sum_mae = sum(per_target_n_mae.values())
    mae_n_weighted = sum(per_target_mae[c] * per_target_n_mae[c] for c in target_conds) / n_sum_mae
    mae_simple_mean = sum(per_target_mae.values()) / len(target_conds)

    # --- indicator 2: +-tol_ev follow-up rate (the same population as indicator 1) ---
    per_target_ontarget_rate: dict[str, float] = {}
    for c in target_conds:
        sub = population_pure_pt[population_pure_pt["cond"] == c]
        n = per_target_n_mae[c]
        n_hit = int(((sub["EPA_post"] - cond_to_target[c]).abs() <= tol_ev).sum())
        per_target_ontarget_rate[c] = n_hit / n
    ontarget_n_weighted = sum(
        per_target_ontarget_rate[c] * per_target_n_mae[c] for c in target_conds
    ) / n_sum_mae
    ontarget_simple_mean = sum(per_target_ontarget_rate.values()) / len(target_conds)

    # --- indicator 3: effective yield ---
    # Denominator: fixed at 1,152 generated as pre-registered (fixed at 128 per target; the denominator is aligned with 1137/1152 of the older draft.
    # a drafting mistake was corrected). Numerator: the intersection set of (id,cond) with Stage 9 recon success (status=='ok')
    # and Stage 10a relaxation convergence (present in post_relax_epa.csv).
    generated_ids = set(zip(epa_raw_t["id"], epa_raw_t["cond"]))
    recon_ok = recon_t[recon_t["status"] == "ok"]
    recon_ok_ids = set(zip(recon_ok["id"], recon_ok["cond"]))
    relaxed_ids = set(zip(pe_t["id"], pe_t["cond"]))
    numerator_ids = recon_ok_ids & relaxed_ids
    if not numerator_ids.issubset(generated_ids):
        sys.exit(
            f"ERROR: gen_id={gen_id} the numerator of the effective yield includes items outside the generated set (data inconsistency)"
        )

    per_target_yield: dict[str, dict[str, Any]] = {}
    for c in target_conds:
        denom = expected_per_target
        numer = sum(1 for (_id, cc) in numerator_ids if cc == c)
        per_target_yield[c] = {
            "n_generated": denom,
            "n_recon_ok_and_relaxed": numer,
            "rate": numer / denom,
        }
    yield_numerator_total = len(numerator_ids)
    yield_denominator_total = expected_n_generated
    yield_overall = yield_numerator_total / yield_denominator_total

    # --- indicator 4: facet-unclassifiable rate ---
    # Numerator: skip_reason=='facet_unclassified' in the Stage 9 recon (the only cause for which the facet column becomes NaN,
    # confirmed by measurement. alignment_failed has its facet already decided and is an alignment failure, so it is excluded)
    per_target_facet_unclass: dict[str, dict[str, Any]] = {}
    for c in target_conds:
        sub = recon_t[recon_t["cond"] == c]
        denom = int(len(sub))
        numer = int((sub["skip_reason"] == "facet_unclassified").sum())
        per_target_facet_unclass[c] = {
            "n_recon_input": denom,
            "n_facet_unclassified": numer,
            "rate": numer / denom,
        }
    facet_denominator_total = int(len(recon_t))
    facet_numerator_total = int((recon_t["skip_reason"] == "facet_unclassified").sum())
    facet_unclass_overall = facet_numerator_total / facet_denominator_total

    return {
        "gen_id": gen_id,
        "population_definition": population_definition,
        "n_generated_total": n_generated_total,
        "per_target_n_generated": per_target_n_generated,
        "n_excluded_broken": n_excluded_broken,
        "per_target_n_failures": per_target_n_failures,
        "excluded_broken_detail": excluded_broken_detail,
        "metric1_mae_postrelax_pure_pt_eV": {
            "per_target": per_target_mae,
            "per_target_n": per_target_n_mae,
            "n_weighted_mean": mae_n_weighted,
            "simple_mean": mae_simple_mean,
        },
        "metric2_ontarget_followup_rate": {
            "tol_eV": tol_ev,
            "per_target": per_target_ontarget_rate,
            "n_weighted_mean": ontarget_n_weighted,
            "simple_mean": ontarget_simple_mean,
        },
        "metric3_effective_yield": {
            "definition": (
                "denominator = the number generated for the 9 targets = fixed at 1,152 (fixed at 128 per target. As pre-registered, "
                "the denominator is aligned with 1137/1152 of the older draft. A drafting mistake was corrected). "
                "numerator = the number of (id,cond) structures with Stage 9 recon success (status=='ok') and Stage 10a relaxation convergence"
                " (present in post_relax_epa.csv)"
            ),
            "per_target": per_target_yield,
            "numerator_total": yield_numerator_total,
            "denominator_total": yield_denominator_total,
            "overall_rate": yield_overall,
        },
        "metric4_facet_unclassified_rate": {
            "definition": (
                "denominator = the number of Stage 9 recon inputs of the 9 targets (rows of recon_summary.csv). "
                "numerator = the number of skip_reason=='facet_unclassified' (facet assignment failure)"
            ),
            "per_target": per_target_facet_unclass,
            "numerator_total": facet_numerator_total,
            "denominator_total": facet_denominator_total,
            "overall_rate": facet_unclass_overall,
        },
    }


# ---------------------------------------------------------------------------
# comparison (independent of file I/O. Separated so that it can be called directly for checks and self-comparison)
# ---------------------------------------------------------------------------


def compute_comparison(config: dict[str, Any]) -> dict[str, Any]:
    ga_cfg = config.get("paper", {}).get("guidance_ablation")
    if ga_cfg is None:
        sys.exit("ERROR: config['paper']['guidance_ablation'] is unset")

    for key in (
        "arm_20_gen_id",
        "arm_40_gen_id",
        "targets_ev",
        "ontarget_tol_ev",
        "expected_n_generated_per_arm",
    ):
        if key not in ga_cfg:
            sys.exit(f"ERROR: '{key}' of config['paper']['guidance_ablation'] is unset")

    arm20_gen_id = ga_cfg["arm_20_gen_id"]
    arm40_gen_id = ga_cfg["arm_40_gen_id"]
    targets_ev = ga_cfg["targets_ev"]
    tol_ev = float(ga_cfg["ontarget_tol_ev"])
    expected_n = int(ga_cfg["expected_n_generated_per_arm"])

    if len(targets_ev) != 9:
        sys.exit(
            f"ERROR: the number of elements of targets_ev does not match the expected (9) of the design: measured {len(targets_ev)} ({targets_ev})"
        )

    # Applying the same function and the same parameters (targets_ev, tol_ev, expected_n) to both arms
    # structurally guarantees "identity of the indicator definitions of both arms".
    metrics_20 = compute_arm_metrics(arm20_gen_id, targets_ev, tol_ev, expected_n)
    metrics_40 = compute_arm_metrics(arm40_gen_id, targets_ev, tol_ev, expected_n)

    if metrics_20["population_definition"] != metrics_40["population_definition"]:
        sys.exit(
            "ERROR (indicator-definition identity FAIL): the population_definition strings of both arms do not match: "
            f"arm20={metrics_20['population_definition']!r} arm40={metrics_40['population_definition']!r}"
        )

    return {
        "meta": {
            "design_ref": "docs/design/16_guidance40_ablation_rerun.md §6",
            "arm_20": {"label": "guidance2.0 (canonical arm)", "gen_id": arm20_gen_id},
            "arm_40": {"label": "guidance4.0 (second arm)", "gen_id": arm40_gen_id},
            "targets_ev": targets_ev,
            "ontarget_tol_ev": tol_ev,
            "expected_n_generated_per_arm": expected_n,
            "note_metric2_averaging": (
                "The design only states \"per target and the mean\" and does not specify the aggregation scheme (n-weighted / simple). "
                "By the implementer's decision, the n-weighted mean was output as the main value and the simple mean as a reference value "
                "(priority given to consistency with the n-weighted mean of indicator 1)"
            ),
        },
        "sanity_checks": {
            "generation_count_conservation": {
                "status": "PASS",
                "rule": (
                    "For each of the 9 targets, the number of rows of epa_raw.csv + the number of failures of that target in epa_raw_failures.json "
                    "= 128. Only disclosed exclusions are allowed, "
                    "row loss without disclosure (silent loss) is FAIL."
                ),
                "expected_n_generated_per_arm": expected_n,
                "expected_n_generated_per_target": expected_n // len(targets_ev),
                "arm_20": {
                    "n_rows_total": metrics_20["n_generated_total"],
                    "n_excluded_broken": metrics_20["n_excluded_broken"],
                },
                "arm_40": {
                    "n_rows_total": metrics_40["n_generated_total"],
                    "n_excluded_broken": metrics_40["n_excluded_broken"],
                },
            },
            "id_cond_uniqueness": "PASS (0 duplicates were confirmed by measurement in the 3 CSVs of each arm; see load_arm_inputs)",
            "metric_definition_identity": "PASS (the population_definition strings match exactly in both arms)",
        },
        "n_excluded_broken": {
            "arm_20": metrics_20["n_excluded_broken"],
            "arm_40": metrics_40["n_excluded_broken"],
        },
        "metrics": {
            "arm_20": metrics_20,
            "arm_40": metrics_40,
        },
    }


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _write_summary_md(path: Path, result: dict[str, Any]) -> None:
    meta = result["meta"]
    m20 = result["metrics"]["arm_20"]
    m40 = result["metrics"]["arm_40"]
    targets_ev = meta["targets_ev"]
    labels = _target_cond_labels(targets_ev)
    target_conds = list(labels.values())

    lines = []
    lines.append("# Stage 12 second batch: summary of the guidance 2.0 vs 4.0 ablation comparison")
    lines.append("")
    lines.append(f"- guidance 2.0 arm (canonical): {meta['arm_20']['gen_id']}")
    lines.append(f"- guidance 4.0 arm (second): {meta['arm_40']['gen_id']}")
    lines.append("- Design: guidance 4.0 ablation re-run design")
    lines.append("- No decision gate (descriptive statistics; for replacing the SI). The detailed numbers are in the same directory:")
    lines.append(
        f"  guidance_ablation_{meta['arm_20']['gen_id']}_vs_{meta['arm_40']['gen_id']}.json (details)."
    )
    lines.append("")
    lines.append("## Correspondence table with the old SI (summary of the 4 indicators)")
    lines.append("")
    lines.append("| indicator | guidance 2.0 | guidance 4.0 |")
    lines.append("|---|---|---|")
    lines.append(
        "| n-weighted mean MAE (post-relaxation, pure Pt) [eV/atom] | "
        f"{m20['metric1_mae_postrelax_pure_pt_eV']['n_weighted_mean']:.4f} | "
        f"{m40['metric1_mae_postrelax_pure_pt_eV']['n_weighted_mean']:.4f} |"
    )
    lines.append(
        f"| +-{meta['ontarget_tol_ev']:.2f} eV/atom follow-up rate (n-weighted mean) | "
        f"{_fmt_pct(m20['metric2_ontarget_followup_rate']['n_weighted_mean'])} | "
        f"{_fmt_pct(m40['metric2_ontarget_followup_rate']['n_weighted_mean'])} |"
    )
    lines.append(
        "| effective yield | "
        f"{m20['metric3_effective_yield']['numerator_total']}/{m20['metric3_effective_yield']['denominator_total']}"
        f" ({_fmt_pct(m20['metric3_effective_yield']['overall_rate'])}) | "
        f"{m40['metric3_effective_yield']['numerator_total']}/{m40['metric3_effective_yield']['denominator_total']}"
        f" ({_fmt_pct(m40['metric3_effective_yield']['overall_rate'])}) |"
    )
    lines.append(
        "| facet-unclassifiable rate | "
        f"{_fmt_pct(m20['metric4_facet_unclassified_rate']['overall_rate'])} | "
        f"{_fmt_pct(m40['metric4_facet_unclassified_rate']['overall_rate'])} |"
    )
    lines.append("")
    lines.append("## Conservation law of the number generated (disclosed exclusions)")
    lines.append("")
    expected_per_target = meta["expected_n_generated_per_arm"] // len(targets_ev)
    lines.append(
        f"- expected value: each target {expected_per_target} structures"
        f" (total of the 9 targets {meta['expected_n_generated_per_arm']}). "
        "Checked by the conservation law rows(epa_raw.csv) + failures(epa_raw_failures.json) = expected value."
    )
    lines.append(
        f"- guidance 2.0: epa_raw.csv rows={m20['n_generated_total']} + "
        f"disclosed exclusions (broken etc.)={m20['n_excluded_broken']}"
    )
    lines.append(
        f"- guidance 4.0: epa_raw.csv rows={m40['n_generated_total']} + "
        f"disclosed exclusions (broken etc.)={m40['n_excluded_broken']}"
    )
    if m20["excluded_broken_detail"] or m40["excluded_broken_detail"]:
        lines.append("")
        lines.append("| arm | id | cond | reason |")
        lines.append("|---|---|---|---|")
        for label, m in (("guidance 2.0", m20), ("guidance 4.0", m40)):
            for e in m["excluded_broken_detail"]:
                lines.append(f"| {label} | {e['id']} | {e['cond']} | {e['reason']} |")
    lines.append("")
    lines.append("## per-target breakdown")
    lines.append("")
    lines.append(
        "| target (eV/atom) | MAE 2.0 | MAE 4.0 | follow-up rate 2.0 | follow-up rate 4.0 | "
        "yield 2.0 | yield 4.0 | facet-unclassifiable rate 2.0 | facet-unclassifiable rate 4.0 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for c in target_conds:
        y20 = m20["metric3_effective_yield"]["per_target"][c]
        y40 = m40["metric3_effective_yield"]["per_target"][c]
        f20 = m20["metric4_facet_unclassified_rate"]["per_target"][c]
        f40 = m40["metric4_facet_unclassified_rate"]["per_target"][c]
        lines.append(
            f"| {c} | "
            f"{m20['metric1_mae_postrelax_pure_pt_eV']['per_target'][c]:.4f} | "
            f"{m40['metric1_mae_postrelax_pure_pt_eV']['per_target'][c]:.4f} | "
            f"{_fmt_pct(m20['metric2_ontarget_followup_rate']['per_target'][c])} | "
            f"{_fmt_pct(m40['metric2_ontarget_followup_rate']['per_target'][c])} | "
            f"{y20['n_recon_ok_and_relaxed']}/{y20['n_generated']} ({_fmt_pct(y20['rate'])}) | "
            f"{y40['n_recon_ok_and_relaxed']}/{y40['n_generated']} ({_fmt_pct(y40['rate'])}) | "
            f"{f20['n_facet_unclassified']}/{f20['n_recon_input']} ({_fmt_pct(f20['rate'])}) | "
            f"{f40['n_facet_unclassified']}/{f40['n_recon_input']} ({_fmt_pct(f40['rate'])}) |"
        )
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run(config: dict[str, Any]) -> None:
    result = compute_comparison(config)

    arm20_gen_id = result["meta"]["arm_20"]["gen_id"]
    arm40_gen_id = result["meta"]["arm_40"]["gen_id"]

    print("=== sanity checks ===")
    for k, v in result["sanity_checks"].items():
        print(f"  {k}: {v}")

    m20 = result["metrics"]["arm_20"]
    m40 = result["metrics"]["arm_40"]
    print(
        "=== metric1 (n-weighted mean MAE, eV/atom) === "
        f"2.0={m20['metric1_mae_postrelax_pure_pt_eV']['n_weighted_mean']:.4f} "
        f"4.0={m40['metric1_mae_postrelax_pure_pt_eV']['n_weighted_mean']:.4f}"
    )
    print(
        "=== metric3 (effective yield) === "
        f"2.0={m20['metric3_effective_yield']['numerator_total']}/{m20['metric3_effective_yield']['denominator_total']} "
        f"4.0={m40['metric3_effective_yield']['numerator_total']}/{m40['metric3_effective_yield']['denominator_total']}"
    )

    output_dir = PROJECT_ROOT / "12_paper" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / f"guidance_ablation_{arm20_gen_id}_vs_{arm40_gen_id}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Wrote {json_path}")

    md_path = output_dir / f"guidance_ablation_{arm20_gen_id}_vs_{arm40_gen_id}_summary.md"
    _write_summary_md(md_path, result)
    print(f"Wrote {md_path}")
