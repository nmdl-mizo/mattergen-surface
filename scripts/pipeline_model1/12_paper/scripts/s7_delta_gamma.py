#!/usr/bin/env python3
"""Stage 12 (12_paper) substage s7a / s7b: MACE-side aggregation of Delta-gamma (s7a) and DFT-side decision (s7b).

The design document of the Delta-gamma analysis is the reference (the formulas, thresholds and wording rules are not
reworded here). Does not depend on scipy:
  - The one-sided Fisher p is the exact sum of the hypergeometric distribution (`math.comb`)
  - Birch-Murnaghan: fit a cubic polynomial in x = V^(-2/3) with `numpy.polyfit` and take the minimum from the roots of dE/dx=0
Only transcription and arithmetic are done; MACE, VASP and StructureMatcher are not called.

s7a (after the MACE-side stage): delta_gamma_mace.csv, thresholds, train -> G38-1 to G38-3, figure dgamma_mace_hist,
        12_paper/output/delta_gamma_mace_<gen_id>.json
s7b (after the DFT-side stage): dft_trackg_energies.csv etc. -> mu_DFT, eps_DFT, G38-4, G38-5, calibration set, 2 figures,
        delta_gamma_dft_<gen_id>.json, s7_summary.md

checks (in the style of s6): unless everything is ok, nothing is written and the script exits. Run it in an env such as mace-mh on a compute server, not on the login host
(the system python3 of the login host has no numpy).
Call: --substage s7a / s7b of run.py (via runner.py).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGS_SCRIPT_DIR = PROJECT_ROOT / "12_paper" / "scripts" / "figs"
DESIGN_REF = "docs/design/38_delta_gamma_and_110_dft_check.md"
ARMS = ("cond", "uncond")


# ============================================================================
# pure functions
# ============================================================================


def fisher_one_sided_p(k_c: int, n_c: int, k_u: int, n_u: int) -> float:
    """Exact one-sided Fisher p (alternative hypothesis: the yield of the conditioned group is higher).
    p = sum_{x>=k_c} C(K,x)*C(N-K, n_c-x) / C(N, n_c), N=n_c+n_u, K=k_c+k_u."""
    n_tot, k_tot = n_c + n_u, k_c + k_u
    lo = max(k_c, n_c - (n_tot - k_tot))
    hi = min(k_tot, n_c)
    num = sum(math.comb(k_tot, x) * math.comb(n_tot - k_tot, n_c - x) for x in range(lo, hi + 1))
    return num / math.comb(n_tot, n_c)


def wilson_ci(k: int, n: int, z: float) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - half) / den, (centre + half) / den)


def g38_3_verdict(p: float, alpha: float) -> str:
    return "COND_HIGHER" if p < alpha else "NO_DIFF_DETECTED"


def bm_fit(a_list: list[float], e_cell: list[float]) -> dict[str, float]:
    """Fit E(a) (per cell) of the fcc cubic cell with a cubic polynomial in x = V^(-2/3) (V = a^3) and return the minimum.
    The 3rd-order Birch-Murnaghan is a cubic polynomial in x, so the coefficients are determined linearly. Among the roots of dE/dx=0, the one within the fit range with a positive
    second derivative is the minimum (an exception if there are several or none). Returns: E_min (per cell), V0, a0."""
    a = np.asarray(a_list, dtype=float)
    e = np.asarray(e_cell, dtype=float)
    x = (a ** 3) ** (-2.0 / 3.0)
    c3, c2, c1, c0 = np.polyfit(x, e, 3)
    roots = np.roots([3 * c3, 2 * c2, c1])
    cands = []
    for r in roots:
        if abs(r.imag) > 1e-12:
            continue
        xr = float(r.real)
        if x.min() <= xr <= x.max() and (6 * c3 * xr + 2 * c2) > 0:
            cands.append(xr)
    if len(cands) != 1:
        raise ValueError(f"bm_fit: expected exactly one interior minimum, found {len(cands)} (roots={roots})")
    xm = cands[0]
    e_min = float(((c3 * xm + c2) * xm + c1) * xm + c0)
    v0 = xm ** (-1.5)
    return {"E_min_cell": e_min, "V0": float(v0), "a0": float(v0 ** (1.0 / 3.0))}


def dgamma_dft_Jm2(
    e0_slab: float, e0_ref: float, n: int, n_ref: int, mu: float, area_A2: float, conv: float
) -> float:
    """Delta-gamma_DFT = [E0_slab - E0_ref,110 - (N - N_ref)*mu_DFT] / A_110 * 16.02176634 [J/m^2]."""
    return (e0_slab - e0_ref - (n - n_ref) * mu) / area_A2 * conv


def eps_dft_Jm2(
    e0_clean_dense: float, e0_clean_base: float, mu_dense: float, mu_base: float,
    area_A2: float, conv: float, sig_cap: int,
) -> float:
    """ε_DFT = |E0_clean(7x9x1) − E0_clean(5x7x1)| / A_110 × conv
              + sig_cap*|mu_DFT(20^3) - mu_DFT(16^3)| / A_110 * conv   [J/m^2].
    sig_cap is the maximum of |N-63| (evaluate.delta_gamma.dft_sig_cap). E0 is of the whole slab [eV], mu is [eV/atom]."""
    term1 = abs(e0_clean_dense - e0_clean_base) / area_A2 * conv
    term2 = sig_cap * abs(mu_dense - mu_base) / area_A2 * conv
    return term1 + term2


def dft_band_Jm2(eps: float, floor: float, mult: float) -> float:
    """b_DFT = max(floor, mult*eps_DFT). A pre-registered formula (not moved after seeing the results)."""
    return max(floor, mult * eps)


def g38_4_verdict(dg: float, band: float) -> str:
    """Delta-gamma_DFT < -b -> STABLE, > +b -> UNSTABLE, otherwise -> INDETERMINATE."""
    if dg < -band:
        return "STABLE"
    if dg > band:
        return "UNSTABLE"
    return "INDETERMINATE"


def g38_5_verdict(cands: list[tuple[str, str]]) -> str:
    """cands = [(G38-4 verdict of the main value, G38-4 verdict of strained), ...]. The first that applies, from the top:
    (1) exists both STABLE -> CLAIM_OK (2) exists only the main value STABLE -> CLAIM_FLAG
    (3) no STABLE of the main value and at least one INDETERMINATE -> CLAIM_INDET (4) all candidates UNSTABLE -> CLAIM_NO.
    With 0 candidates it is NOT_EVALUATED (the G38-2 FLAG takes effect first)."""
    if not cands:
        return "NOT_EVALUATED"
    if any(m == "STABLE" and s == "STABLE" for m, s in cands):
        return "CLAIM_OK"
    if any(m == "STABLE" for m, _ in cands):
        return "CLAIM_FLAG"
    if any(m == "INDETERMINATE" for m, _ in cands):
        return "CLAIM_INDET"
    return "CLAIM_NO"


def _native(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return None if math.isnan(f) else f
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _dump(obj: Any, path: Path) -> None:
    def default(o: Any) -> Any:
        r = _native(o)
        if r is o:
            raise TypeError(f"not JSON serializable: {type(o)}")
        return r
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=default))


# ============================================================================
# input
# ============================================================================


def _cfg(config: dict[str, Any]) -> tuple[dict[str, Any], str]:
    cfg = config["paper"]["s7_delta_gamma"]
    canonical = config["paper"]["canonical_gen_id"]
    if cfg["gen_id"] != canonical:
        sys.exit(f"ERROR: paper.s7_delta_gamma.gen_id({cfg['gen_id']}) != paper.canonical_gen_id({canonical})")
    return cfg, cfg["gen_id"]


def _read(path: Path, **kw: Any) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"ERROR: input does not exist: {path}")
    return pd.read_csv(path, **kw)


def _fail_if_not_ok(checks: dict[str, dict[str, Any]]) -> None:
    for k, v in checks.items():
        print(f"  {k}: ok={v['ok']}")
    bad = [k for k, v in checks.items() if not v["ok"]]
    if bad:
        for k in bad:
            print(f"  {k}: {json.dumps(checks[k], ensure_ascii=False, default=str)}", file=sys.stderr)
        sys.exit(f"ERROR: checks not all PASS: {bad}")


# ============================================================================
# s7a
# ============================================================================


def run_a(config: dict[str, Any], project_root: Path = PROJECT_ROOT) -> Path:
    cfg, gen_id = _cfg(config)
    dgc = config["evaluate"]["delta_gamma"]
    facets = dgc["facets"]
    base = project_root / "10_evaluate" / "output" / gen_id / "delta_gamma"
    tbl = _read(base / "delta_gamma_mace.csv", dtype={"id": str, "cond": str, "facet": str,
                                                      "excluded": str, "topo_label": str}, keep_default_na=False)
    th = json.loads((base / "delta_gamma_thresholds.json").read_text())
    ver = json.loads((base / "delta_gamma_mace_verdict.json").read_text())
    train = _read(base / "delta_gamma_train.csv", dtype={"facet": str, "split": str})

    tbl["sub_pristine"] = tbl["sub_pristine"].astype(str).eq("True")
    tbl["dgamma_Jm2"] = pd.to_numeric(tbl["dgamma_Jm2"], errors="coerce")
    tbl["arm"] = np.where(tbl["cond"] == "uncond", "uncond", "cond")

    checks: dict[str, dict[str, Any]] = {}
    n_exp = dgc["checks"]["n_rows_expected"]
    checks["I1"] = {"ok": bool(len(tbl) == n_exp), "observed": int(len(tbl)), "expected": int(n_exp)}
    n_x1 = int((tbl["excluded"] == "X1").sum())
    n_x2 = int((tbl["excluded"] == "X2").sum())
    n_excl = int((tbl["excluded"] != "").sum())
    exp_excl = th["excluded_counts"]
    checks["I2"] = {
        "ok": bool(n_excl == n_x1 + n_x2 == exp_excl["X1"] + exp_excl["X2"]),
        "observed": {"excluded": n_excl, "X1": n_x1, "X2": n_x2},
        "expected": {"X1": exp_excl["X1"], "X2": exp_excl["X2"]},
    }
    print("=== s7a checks ===")
    _fail_if_not_ok(checks)

    n_req = cfg["n_requested"]
    z = cfg["wilson_z"]
    alpha = cfg["fisher_alpha"]
    g38_3: dict[str, Any] = {}
    for f in facets:
        arms: dict[str, Any] = {}
        for arm in ARMS:
            sub = tbl[(tbl["facet"] == f) & (tbl["arm"] == arm)]
            k = int(sub["sub_pristine"].sum())
            lo, hi = wilson_ci(k, n_req[arm], z)
            lo2, hi2 = wilson_ci(k, len(sub), z)
            arms[arm] = {
                "k": k, "n_requested": int(n_req[arm]), "rate_per_request": k / n_req[arm],
                "wilson95": [lo, hi],
                "n_generated_in_facet": int(len(sub)), "n_excluded": int((sub["excluded"] != "").sum()),
                "aux_rate_per_generated": (k / len(sub)) if len(sub) else None,
                "aux_wilson95": [lo2, hi2], "aux_label": "auxiliary (denominator = the number generated for that facet. Does not override the verdict)",
            }
        p = fisher_one_sided_p(arms["cond"]["k"], n_req["cond"], arms["uncond"]["k"], n_req["uncond"])
        g38_3[f] = {"arms": arms, "fisher_one_sided_p": p, "verdict": g38_3_verdict(p, alpha),
                    "alpha": alpha, "primary": f == cfg["primary_facet"]}

    by_target: dict[str, Any] = {}
    for f in facets:
        sub = tbl[tbl["facet"] == f]
        by_target[f] = {
            c: {"n_generated": int(len(g)), "k_sub_pristine": int(g["sub_pristine"].sum())}
            for c, g in sub.groupby("cond")
        }

    train_rates: dict[str, Any] = {}
    train["sub_pristine"] = train["sub_pristine"].astype(str).eq("True")
    for f in facets:
        train_rates[f] = {}
        for sp, g in train[train["facet"] == f].groupby("split"):
            k = int(g["sub_pristine"].sum())
            train_rates[f][sp] = {"n": int(len(g)), "k": k, "rate": k / len(g) if len(g) else None,
                                  "wilson95": list(wilson_ci(k, len(g), z))}

    result = {
        "meta": {"gen_id": gen_id, "design_ref": DESIGN_REF,
                 "scope_note": "Only transcription and arithmetic. MLIP and StructureMatcher are not called"},
        "checks": checks,
        "G38-0": ver["G38-0"],
        "G38-1": th["facets"],
        "G38-2": ver.get("G38-2"),
        "G38-3": g38_3,
        "by_target_breakdown": by_target,
        "distinct_after_dedup_110": th.get("n_distinct_sub_pristine_110"),
        "train_baseline": train_rates,
        "mu_sensitivity": th["mu_sensitivity"],
        "excluded_counts": th["excluded_counts"],
        "figures": ["figs/dgamma_mace_hist.pdf", "figs/dgamma_mace_hist.png"],
    }

    _fig_hist(tbl, th["facets"], facets, project_root / "12_paper" / "output" / "figs")
    out = project_root / "12_paper" / "output" / f"delta_gamma_mace_{gen_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    _dump(result, out)
    print(f"Wrote {out}")
    return out


def _fig_hist(tbl: pd.DataFrame, th: dict[str, Any], facets: list[str], figdir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(FIGS_SCRIPT_DIR))
    import paperfig

    paperfig.setup_style()
    fig, axes = plt.subplots(1, len(facets), figsize=(paperfig.COL_2, paperfig.COL_1 * 0.9))
    colors = {"cond": paperfig.OKABE_ITO[5], "uncond": paperfig.OKABE_ITO[1]}
    for ax, f in zip(axes, facets):
        sub = tbl[tbl["facet"] == f]
        vals = sub["dgamma_Jm2"].dropna()
        lo, hi = (float(vals.min()), float(vals.max())) if len(vals) else (-1.0, 1.0)
        bins = np.linspace(lo, hi, 41) if hi > lo else 10
        for arm in ARMS:
            v = sub[sub["arm"] == arm]["dgamma_Jm2"].dropna()
            ax.hist(v, bins=bins, alpha=0.6, color=colors[arm], label=f"{arm} (n={len(v)})")
        ax.axvline(-th[f]["delta"], color="k", lw=0.8, ls="--")
        n_x = int((sub["excluded"] != "").sum())
        ax.set_title(f"({f})  excluded={n_x}")
        ax.set_xlabel(r"$\Delta\gamma_{MACE}$ (J/m$^2$)")
        ax.set_yscale("log")
    axes[0].set_ylabel("count")
    axes[0].legend()
    fig.tight_layout()
    paperfig.save_fig(fig, "dgamma_mace_hist", str(figdir))
    plt.close(fig)


# ============================================================================
# s7b
# ============================================================================


def run_b(config: dict[str, Any], project_root: Path = PROJECT_ROOT) -> Path:
    cfg, gen_id = _cfg(config)
    dgc = config["evaluate"]["delta_gamma"]
    tg = config["dft"]["track_g"]
    conv = dgc["ev_per_a2_to_j_per_m2"]
    sig_cap = dgc["dft_sig_cap"]
    dft_out = project_root / "11_dft" / "output" / gen_id
    base = project_root / "10_evaluate" / "output" / gen_id / "delta_gamma"

    en = _read(dft_out / "dft_trackg_energies.csv",
               dtype={"name": str, "kind": str, "cond": str, "id": str, "converged": str},
               keep_default_na=False)
    tbl = _read(base / "delta_gamma_mace.csv", dtype={"id": str, "cond": str, "facet": str, "excluded": str},
                keep_default_na=False)
    tbl["dgamma_Jm2"] = pd.to_numeric(tbl["dgamma_Jm2"], errors="coerce")
    cand = _read(base / "dft_candidates_G.csv", dtype={"id": str, "cond": str, "topo_label": str,
                                                       "novel": str, "dft_existing": str}, keep_default_na=False)
    mace_json_path = project_root / "12_paper" / "output" / f"delta_gamma_mace_{gen_id}.json"
    if not mace_json_path.exists():
        sys.exit(f"ERROR: {mace_json_path} not found. Run s7a first.")
    mace_json = json.loads(mace_json_path.read_text())

    def _e0(name: str, need_n: bool = True) -> tuple[float, int | None]:
        r = en[en["name"] == name]
        if len(r) != 1 or r.iloc[0]["converged"] != "True" or r.iloc[0]["E0_eV"] == "":
            sys.exit(f"ERROR: Track G calculation {name!r} is missing or not converged in dft_trackg_energies.csv")
        if not need_n:
            return float(r.iloc[0]["E0_eV"]), None
        if r.iloc[0]["n_atoms"] == "":
            sys.exit(f"ERROR: Track G calculation {name!r} has empty n_atoms in dft_trackg_energies.csv")
        return float(r.iloc[0]["E0_eV"]), int(r.iloc[0]["n_atoms"])

    def _bulk_name(a: float, dense: bool = False) -> str:
        return f"bulk_k20_a{format(float(a), 'g')}" if dense else f"bulk_a{format(float(a), 'g')}"

    # --- mu_DFT (BM fit) ---
    pts = []
    for a in tg["bulk_a_list"]:
        e, n = _e0(_bulk_name(a))
        pts.append((float(a), e, n))
    fit = bm_fit([p[0] for p in pts], [p[1] for p in pts])
    n_bulk = pts[0][2]
    mu_dft = fit["E_min_cell"] / n_bulk
    e_slab_a, n_slab_a = _e0(_bulk_name(tg["bulk_a_slab"]))
    mu_dft_strained = e_slab_a / n_slab_a

    # --- eps_DFT, b_DFT ---
    e_clean_base, n_clean = _e0("clean_110")
    e_clean_dense, _ = _e0("clean_110_k79", need_n=False)
    e16, n16 = _e0(_bulk_name(tg["bulk_a_dense"]))
    e20, n20 = _e0(_bulk_name(tg["bulk_a_dense"], dense=True))
    areas = tbl[tbl["facet"] == dgc["dft_facet"]]["area_A2"].astype(float).unique()
    if len(areas) != 1:
        sys.exit(f"ERROR: expected a single A_110 in delta_gamma_mace.csv, got {areas}")
    area = float(areas[0])
    mu16, mu20 = e16 / n16, e20 / n20
    eps = eps_dft_Jm2(e_clean_dense, e_clean_base, mu20, mu16, area, conv, sig_cap)
    band = dft_band_Jm2(eps, cfg["dft_band_floor_Jm2"], cfg["dft_band_mult"])

    # --- Delta-gamma_DFT (clean_110 and all the (110) structures that have E0) ---
    mace_idx = {(r.id, r.cond): r.dgamma_Jm2 for r in tbl[tbl["facet"] == dgc["dft_facet"]].itertuples()}
    rows: list[dict[str, Any]] = []
    for r in en.itertuples(index=False):
        if r.name == "clean_110":
            kind, key = "clean_110", None
        elif r.kind in ("existing_D", "existing_healed", "G_cand"):
            kind, key = r.kind, (r.id, r.cond)
        else:
            continue
        if r.converged != "True" or r.E0_eV == "":
            if kind == "clean_110":
                sys.exit("ERROR: clean_110 is not converged")
            continue
        if r.n_atoms == "":
            sys.exit(f"ERROR: n_atoms is blank for {r.name} in dft_trackg_energies.csv (inputs meta.json missing?)")
        n = int(r.n_atoms)
        e0 = float(r.E0_eV)
        d_main = dgamma_dft_Jm2(e0, e_clean_base, n, n_clean, mu_dft, area, conv)
        d_str = dgamma_dft_Jm2(e0, e_clean_base, n, n_clean, mu_dft_strained, area, conv)
        rows.append({
            "name": r.name, "kind": kind, "id": r.id, "cond": r.cond, "n_atoms": n, "E0_eV": e0,
            "dgamma_dft_Jm2": d_main, "dgamma_dft_strained_Jm2": d_str,
            "dgamma_mace_Jm2": (None if key is None else _native(mace_idx.get(key, float("nan")))),
        })
    dft_idx = {(r["id"], r["cond"]): r for r in rows if r["kind"] != "clean_110"}

    # --- calibration set: systematic MACE->DFT difference (not used for the gates) ---
    calib = [r for r in rows if r["kind"] in ("existing_D", "existing_healed") and r["dgamma_mace_Jm2"] is not None]
    diffs = np.array([r["dgamma_dft_Jm2"] - r["dgamma_mace_Jm2"] for r in calib], dtype=float)
    if len(diffs):
        b_sys = float(np.median(diffs))
        mad = float(np.median(np.abs(diffs - b_sys)))
    else:
        b_sys = mad = None

    # --- decision per candidate ---
    cand_out: list[dict[str, Any]] = []
    missing: list[str] = []
    for r in cand.itertuples(index=False):
        d = dft_idx.get((r.id, r.cond))
        if d is None:
            missing.append(f"{r.id}/{r.cond}")
            continue
        vm = g38_4_verdict(d["dgamma_dft_Jm2"], band)
        vs = g38_4_verdict(d["dgamma_dft_strained_Jm2"], band)
        cand_out.append({
            "rank": int(r.rank), "id": r.id, "cond": r.cond, "topo_label": r.topo_label, "novel": r.novel,
            "dgamma_mace_Jm2": d["dgamma_mace_Jm2"], "dgamma_dft_Jm2": d["dgamma_dft_Jm2"],
            "dgamma_dft_strained_Jm2": d["dgamma_dft_strained_Jm2"],
            "verdict_G38_4": vm, "verdict_G38_4_strained": vs, "dft_source": d["kind"],
        })
    g38_5 = g38_5_verdict([(c["verdict_G38_4"], c["verdict_G38_4_strained"]) for c in cand_out])

    clean_row = next(r for r in rows if r["kind"] == "clean_110")
    lo_a, hi_a = cfg["a0_dft_range_A"]
    checks = {
        "I3": {"ok": bool(not missing), "n_candidates": int(len(cand)), "missing_E0": missing},
        "I4": {"ok": bool(lo_a <= fit["a0"] <= hi_a), "a0_DFT_A": fit["a0"], "range_A": [lo_a, hi_a]},
        "I5": {"ok": bool(clean_row["dgamma_dft_Jm2"] == 0.0), "dgamma_clean_110": clean_row["dgamma_dft_Jm2"]},
        "I6": {"ok": bool(eps is not None and band is not None and math.isfinite(eps) and math.isfinite(band)),
               "eps_DFT_Jm2": eps, "b_DFT_Jm2": band},
    }
    print("=== s7b checks ===")
    _fail_if_not_ok(checks)

    result = {
        "meta": {"gen_id": gen_id, "design_ref": DESIGN_REF},
        "checks": checks,
        "mu_DFT": {"E_min_cell_eV": fit["E_min_cell"], "n_atoms_cell": n_bulk, "mu_eV": mu_dft,
                   "a0_DFT_A": fit["a0"], "V0_A3": fit["V0"], "mu_strained_eV": mu_dft_strained,
                   "strained_a_A": tg["bulk_a_slab"],
                   "fit_points": [{"a": p[0], "E0_cell_eV": p[1]} for p in pts]},
        "eps_DFT": {"eps_Jm2": eps, "band_Jm2": band, "E0_clean_k57_eV": e_clean_base,
                    "E0_clean_k79_eV": e_clean_dense, "mu_16_eV": mu16, "mu_20_eV": mu20,
                    "area_A2": area, "sig_cap": sig_cap,
                    "term1_Jm2": abs(e_clean_dense - e_clean_base) / area * conv,
                    "term2_Jm2": sig_cap * abs(mu20 - mu16) / area * conv},
        "G38-4": {"band_Jm2": band, "candidates": cand_out},
        "G38-5": g38_5,
        "calibration": {"n": int(len(calib)), "b_sys_Jm2": b_sys, "mad_Jm2": mad,
                        "note": "The existing (110) DFT was chosen by a criterion unrelated to Delta-gamma. Not used for the gates"},
        "dgamma_dft_table": rows,
        "g38_3_from_s7a": mace_json["G38-3"].get(cfg["primary_facet"]),
    }

    out_dir = project_root / "12_paper" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    figdir = out_dir / "figs"
    _fig_parity(rows, band, {(c["id"], c["cond"]) for c in cand_out}, figdir)
    _fig_candidates(cand_out, project_root, gen_id, config, figdir)
    out = out_dir / f"delta_gamma_dft_{gen_id}.json"
    _dump(result, out)
    print(f"Wrote {out}")
    summary = out_dir / "s7_summary.md"
    summary.write_text(_summary_md(mace_json, result, cfg))
    print(f"Wrote {summary}")
    return out


def _fig_parity(
    rows: list[dict[str, Any]], band: float, cand_keys: set[tuple[str, str]], figdir: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(FIGS_SCRIPT_DIR))
    import paperfig

    paperfig.setup_style()
    fig, ax = plt.subplots(figsize=(paperfig.COL_1, paperfig.COL_1))
    pts = [r for r in rows if r["kind"] != "clean_110" and r["dgamma_mace_Jm2"] is not None]
    cnd = [r for r in pts if (r["id"], r["cond"]) in cand_keys]
    cal = [r for r in pts if r["kind"] in ("existing_D", "existing_healed") and (r["id"], r["cond"]) not in cand_keys]
    ax.scatter([r["dgamma_mace_Jm2"] for r in cal], [r["dgamma_dft_Jm2"] for r in cal],
               marker="o", s=12, color=paperfig.OKABE_ITO[2], label="calibration (existing D/healed)")
    ax.scatter([r["dgamma_mace_Jm2"] for r in cnd], [r["dgamma_dft_Jm2"] for r in cnd],
               marker="*", s=40, color=paperfig.OKABE_ITO[6], label="candidates")
    allv = [r["dgamma_mace_Jm2"] for r in pts] + [r["dgamma_dft_Jm2"] for r in pts] + [0.0]
    lo, hi = min(allv), max(allv)
    pad = 0.05 * (hi - lo if hi > lo else 1.0)
    xs = np.array([lo - pad, hi + pad])
    ax.plot(xs, xs, "k-", lw=0.6)
    ax.fill_between(xs, xs - band, xs + band, color="0.85", zorder=0, label=r"$\pm b_{DFT}$")
    ax.set_xlabel(r"$\Delta\gamma_{MACE}$ (J/m$^2$)")
    ax.set_ylabel(r"$\Delta\gamma_{DFT}$ (J/m$^2$)")
    ax.set_title("(110), 3x3 cell")
    ax.legend()
    fig.tight_layout()
    paperfig.save_fig(fig, "dgamma_mace_vs_dft", str(figdir))
    plt.close(fig)


def _fig_candidates(
    cands: list[dict[str, Any]], root: Path, gen_id: str, config: dict[str, Any], figdir: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ase.io import read
    from ase.visualize.plot import plot_atoms

    sys.path.insert(0, str(FIGS_SCRIPT_DIR))
    import paperfig

    paperfig.setup_style()
    nfix = config["evaluate"]["relax_generated"]["nfix"]
    n = max(len(cands), 1)
    fig, axes = plt.subplots(2, n, figsize=(paperfig.COL_2, 3.6), squeeze=False)
    for j, c in enumerate(cands):
        contcar = root / "11_dft" / "output" / gen_id / "relax" / c["cond"] / c["id"] / "CONTCAR"
        alt = root / "11_dft" / "output" / gen_id / "relax_trackg" / f"cand_{c['cond']}_{c['id']}" / "CONTCAR"
        maces = root / "10_evaluate" / "output" / gen_id / "relax" / "converged" / c["cond"] / f"{c['id']}_relaxed.cif"
        src = next((p for p in (contcar, alt, maces) if p.exists()), None)
        if src is None:
            for i in (0, 1):
                axes[i][j].text(0.5, 0.5, "structure file not found", ha="center")
                axes[i][j].axis("off")
            continue
        at = read(str(src))
        order = np.argsort(at.get_positions()[:, 2])
        at = at[order[nfix:]]  # movable atoms (excluding the nfix lowest atoms in z, which form the fixed layers)
        plot_atoms(at, axes[0][j], rotation="0x,0y,0z", radii=0.6)
        plot_atoms(at, axes[1][j], rotation="-90x,0y,0z", radii=0.6)
        axes[0][j].set_title(
            f"#{c['rank']} {c['id']} ({c['cond']}), 3x3 cell\n"
            f"MACE {c['dgamma_mace_Jm2']:.3f} / DFT {c['dgamma_dft_Jm2']:.3f} J/m2\n"
            f"{c['verdict_G38_4']}; {c['topo_label']}; novel={c['novel']}",
            fontsize=5,
        )
        axes[1][j].set_xlabel(f"geometry: {src.parent.name}", fontsize=5)
        for i in (0, 1):
            axes[i][j].set_xticks([]); axes[i][j].set_yticks([])
    fig.tight_layout()
    paperfig.save_fig(fig, "dgamma_110_candidates", str(figdir))
    plt.close(fig)


# ============================================================================
# summary md (the claim rules of the design. The numbers are generated from the 2 JSONs)
# ============================================================================


def _summary_md(mace: dict[str, Any], dft: dict[str, Any], cfg: dict[str, Any]) -> str:
    pf = cfg["primary_facet"]
    g3 = mace["G38-3"][pf]
    lines = [
        "# s7 summary: Delta-gamma of the generated structures",
        "",
        f"- gen_id: {dft['meta']['gen_id']}. The numbers were generated from `delta_gamma_mace_*.json` and `delta_gamma_dft_*.json`.",
        "- \"Stable\" is used in the sense of Delta-gamma<0 relative to the clean surface (the unreconstructed (1x1) of the 3x3 cell). It is distinct from \"relaxation convergence\" in the manuscript.",
        "",
        "## MACE side (s7a)",
        f"- G38-0: {mace['G38-0']}. G38-1 (delta_f per facet): "
        + ", ".join(f"({f}) delta={v['delta']:.4f} J/m^2 (n_match={v['n_match']}, {v['verdict']})"
                    for f, v in mace["G38-1"].items()),
        f"- G38-3 ({pf}, sub-pristine yield per request): conditioned {g3['arms']['cond']['k']}/"
        f"{g3['arms']['cond']['n_requested']}, unconditioned {g3['arms']['uncond']['k']}/"
        f"{g3['arms']['uncond']['n_requested']}, one-sided Fisher p={g3['fisher_one_sided_p']:.3g} -> {g3['verdict']}.",
    ]
    if g3["verdict"] == "NO_DIFF_DETECTED":
        lines.append("  - `NO_DIFF_DETECTED` means not \"there is no difference\" but \"a difference smaller than this size cannot be detected\". "
                     "Do not write that the conditioning increased stable structures.")
    else:
        lines.append("  - Read it as \"the yield per request was higher\". Do not write that the energy target produced the stable structures "
                     "(the target EPA and the facet index are linked, and the (110) of the conditioned group comes from the targets of 8 levels).")
    lines += [
        "",
        "## DFT side (s7b)",
        f"- mu_DFT = {dft['mu_DFT']['mu_eV']:.6f} eV/atom, a0_DFT = {dft['mu_DFT']['a0_DFT_A']:.4f} A"
        f" (mu_DFT,strained = {dft['mu_DFT']['mu_strained_eV']:.6f} eV/atom).",
        f"- eps_DFT = {dft['eps_DFT']['eps_Jm2']:.4f} J/m^2, b_DFT = {dft['eps_DFT']['band_Jm2']:.4f} J/m^2"
        " (pre-registered formula; not moved after seeing the results).",
        f"- Calibration set (existing (110) DFT, n={dft['calibration']['n']}) systematic MACE->DFT difference b_sys = "
        f"{dft['calibration']['b_sys_Jm2']}, MAD = {dft['calibration']['mad_Jm2']} (not used for the gates).",
        "",
        "| rank | id (cond) | Delta-gamma_MACE | Delta-gamma_DFT | decision (main value/strained) | topo_label | novel |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in dft["G38-4"]["candidates"]:
        lines.append(
            f"| {c['rank']} | {c['id']} ({c['cond']}) | {c['dgamma_mace_Jm2']:.4f} | {c['dgamma_dft_Jm2']:.4f} | "
            f"{c['verdict_G38_4']}/{c['verdict_G38_4_strained']} | {c['topo_label']} | {c['novel']} |"
        )
    v = dft["G38-5"]
    claims = {
        "CLAIM_OK": "There are (110) generated structures that are more stable than the clean surface even in DFT (3x3 cell; outside the decision band for both the main value and the strained-lattice mu).",
        "CLAIM_FLAG": "There are (110) generated structures that are more stable than the clean surface even in DFT (3x3 cell), but this depends on the choice of mu (strained lattice).",
        "CLAIM_INDET": "In DFT the difference from the clean surface is inside the decision band (+-b_DFT). It is not to be written as a refutation.",
        "CLAIM_NO": "More stable than the clean surface in MACE, less stable than the clean surface in DFT.",
        "NOT_EVALUATED": "There are no candidates, so G38-5 is not evaluated (G38-2 FLAG).",
    }
    lines += [
        "",
        f"## G38-5: {v}",
        f"- Claim wording (the final wording is decided by the author): {claims[v]}",
        "- \"Reconstruction-like\" is not the reconstructed surface itself. State the periodicity (3x3 cell; (1x2) does not fit). "
        "It may be attached to the claim sentence only when the candidate itself is `CLAIM_OK`/`CLAIM_FLAG`, its topo_label is not `other`, "
        "and the author has visually inspected the figure and accepted it.",
        "- DFT confirmation is used only for the claim of existence. Do not write a rate such as \"most of those stable in MACE are also stable in DFT\" "
        "(the candidates are selected from the top of MACE and are biased).",
        "",
        "figs: `figs/dgamma_mace_hist`, `figs/dgamma_mace_vs_dft`, `figs/dgamma_110_candidates` (pdf/png).",
        "",
    ]
    return "\n".join(lines)
