#!/usr/bin/env python3
"""Stage 11 `--substage collect`.

Design reference: docs/design/14_stage11_dft.md §3-3.

About the check of the actual convergence criteria:
`converged` is decided from the actual contents, not from a marker string:
  relax: "ionic steps < NSW (after continuation) AND max|F| <= |EDIFFG| AND
          electronic loop < NELM (last ionic step)"
  SP:    "electronic loop < NELM"
Track V (`_SP_ONLY_TRACKS`) does not go through a relax, so
the "convergence" decision is made only by the SP electronic loop < NELM (the relax-derived conditions are not
evaluated. If the absence of relax_dir were treated as the relax condition "not satisfied", all entries would
turn non-converged; this is checked by a dedicated test).
`run_verify_job_sh()` (via dft_utils, reuses `${PROJECT_ROOT}/bin/verify_job.sh
-t vasp -d <dir>` as the first choice) independently confirms the same contents (existence of OSZICAR, the number of
SCF iterations of the last step < NELM, the trace of a completed OUTCAR, the absence of OOM/Traceback), and is
kept in the `verify_job_verdict` column (relax/sp) as a reference record, but the
final decision of the `status` column is made by this file's own numerical parsing (dft_utils.count_ionic_steps /
last_step_scf_count / parse_last_total_force / parse_last_toten)
(verify_job.sh does not return the numerical residual force, so "only the missing part is parsed independently"
= the maximum residual force, the number of ionic steps and the energy values are implementations specific to this file).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

import dft_utils

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DFT_EPA_FIELDNAMES = [
    "id", "cond", "facet", "status", "n_ionic", "n_continuation",
    "max_force_eVA", "N_top", "E_SP_dft_toten", "E_SP_dft",
    "entropy_term_eV_per_atom", "EPA_dft", "EPA_mace_post",
    "delta_eV", "epa_raw_stage8", "relax_dir", "sp_dir",
]

# --- energy convention ---------------------------------
#
# Read `config.dft.energy_convention` and choose the parser that extracts the numerator of EPA_dft
# (E_SP_dft) from the SP OUTCAR. The default is "sigma0" on the yaml side
# (dft_utils.parse_last_energy_sigma0, E0 matching the MACE training-label convention).
# "toten" is kept as a backward-compatible option for comparison (dft_utils.parse_last_toten).
# Unknown values and missing keys both cause sys.exit (no default value is held on the code side;
# no silent fallback).

_ENERGY_CONVENTION_PARSERS = {
    "sigma0": dft_utils.parse_last_energy_sigma0,
    "toten": dft_utils.parse_last_toten,
}


def _resolve_energy_parser(dft_cfg: dict[str, Any]):
    """Read `dft_cfg["energy_convention"]` and return the corresponding
    OUTCAR parser function. A missing key or an unknown value causes sys.exit."""
    if "energy_convention" not in dft_cfg:
        sys.exit(
            "ERROR: config.dft.energy_convention is unset "
            "(design 25 §3-1 D-3; no code-side default is allowed)."
        )
    convention = dft_cfg["energy_convention"]
    parser = _ENERGY_CONVENTION_PARSERS.get(convention)
    if parser is None:
        sys.exit(
            f"ERROR: config.dft.energy_convention={convention!r} is unknown "
            f"(expected one of {sorted(_ENERGY_CONVENTION_PARSERS)}; design 25 §3-1 D-3)."
        )
    return parser


# --- track selection ------------------------------------------------
#
# Defect of the initial version (found by the implementer after starting the work): `selected` was taken from
# `stage11_selection_manifest.json`, so running `prep --track healed`
# first left the manifest pointing at healed and made the collect of Track D
# impossible to run. In the revised version, `selected` is built by filtering directly from
# `track_assignment.csv` (the reference written by `prep` with the same content regardless of the value of track)
# by the value of `--track`. `stage11_selection_manifest.json` is not
# read at all (no reference from collect.py, for either reading or writing).
#
# Tracks with a relax (reading relax/ + sp/) and SP-only
# tracks (reading only sp_trackv/; there is no relax) are defined in one place
# (the same concept is not defined in two places).

_RELAX_BASED_TRACKS = ("D", "healed")
_SP_ONLY_TRACKS = ("V",)
_COLLECT_SUPPORTED_TRACKS = _RELAX_BASED_TRACKS + _SP_ONLY_TRACKS

# Backward-compatible alias: `make_inputs.py:30` imports
# `from collect import _TRACK_ASSIGNMENT_SUPPORTED_TRACKS` directly
# (added in an earlier commit), and its use
# (the allowed-track check of `run_sp_prep_from_relax()`) is meaningful only for relax-based tracks
# (D/healed). Neither the name nor the value is changed, and it is kept as an alias of
# `_RELAX_BASED_TRACKS` (this satisfies "merge into one"
# without breaking the import on the make_inputs.py side).
_TRACK_ASSIGNMENT_SUPPORTED_TRACKS = _RELAX_BASED_TRACKS


def _load_track_assignment_rows(out_dir: Path) -> list[dict[str, Any]]:
    """Return all rows of the reference file `track_assignment.csv`
    (`id,cond,facet,epa_target,epa_raw,...,track`)."""
    path = out_dir / "track_assignment.csv"
    if not path.exists():
        sys.exit(
            f"ERROR: {path} not found (run --substage prep first; design 25 r1 §3-2 E-3)."
        )
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_track_v_assignment_rows(out_dir: Path) -> list[dict[str, Any]]:
    """Return all rows of `track_v_assignment.csv` (the reference; the actual file is written by
    `make_inputs._write_track_v_assignment_csv():791-836`).

    Measured header: `cell_facet,cell_band,cell_novelty,
    cell_n_total,rank_index,id,cond,facet,epa_target,EPA_post,novel,unique,
    selected`. `id`/`cond`/`facet` have the same column names and meanings as in `track_assignment.csv`
    and can be read as they are (no renaming needed). `epa_target`/`EPA_post`/
    `novel`/`unique`/`selected` are additional columns specific to this file, and collect.py uses
    only `selected` (see `_build_selected_for_track_v` below).
    The `epa_raw`/`track` columns of `track_assignment.csv` are not present here.
    """
    path = out_dir / "track_v_assignment.csv"
    if not path.exists():
        sys.exit(
            f"ERROR: {path} not found (run --substage prep --track V first; "
            "design 26 §3-1 I-2)."
        )
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _build_selected_for_track_v(extra_ids: list[str], out_dir: Path) -> list[dict[str, Any]]:
    """The roster is `track_v_assignment.csv`
    (`track_assignment.csv` has no rows for V).

    [Discrepancy between the design and the real data, found at implementation time] The pseudocode note of the design
    "`selected = rows` # all rows are targets (V is a confirmed sample already stratified-sampled)" assumes
    the measured description "`track_v_assignment.csv` (20 rows)" of the design.
    However, the actual file has data rows for 18 cells (facet 3 x band 3 x novelty 2)
    (28 rows): a non-empty cell has `n_per_cell` rows with `selected=True`, and
    an empty cell has exactly one row with `selected=False` and empty-string `id`/`cond`/`facet`
    (`make_inputs._write_track_v_assignment_csv():796-836`). Taking all 28 rows
    unconditionally would mix 8 rows with empty ids into the candidates, which is inconsistent with the design
    (the acceptance conditions all state "20 structures").
    The `selected` column was written by the builder of this file (`make_inputs.py`) to indicate the
    "actually selected candidates" of the stratified sampling, and the rows with `selected=="True"` number
    exactly 20 in the measurement (generated and unchanged). This implementation adopts this
    (see also the record of discrepancies in the implementation report).

    `extra_ids` is not supported for V (the design is a confirmed sample that was already stratified-sampled, and
    no operation of adding candidates outside the track is defined).
    If specified, sys.exit (not silently ignored).
    """
    if extra_ids:
        sys.exit(
            "ERROR: --extra-ids is not supported for --track V "
            "(design 26 §3-1 I-2: track_v_assignment.csv is a fixed "
            "stratified sample; no extension mechanism is defined)."
        )
    rows = _load_track_v_assignment_rows(out_dir)
    if not rows:
        sys.exit(
            f"ERROR: {out_dir / 'track_v_assignment.csv'} not found or empty "
            "(design 26 §3-1 I-2)."
        )
    selected = [r for r in rows if r.get("selected") == "True"]
    if not selected:
        sys.exit(
            f"ERROR: no selected=='True' rows found in "
            f"{out_dir / 'track_v_assignment.csv'} (expected 20; design 26 §3-1 I-2)."
        )
    return selected


def _build_selected_for_track(
    track: str, extra_ids: list[str], out_dir: Path,
) -> list[dict[str, Any]]:
    """Build `selected` directly from the reference CSV that corresponds to the
    track kind.

    - `_RELAX_BASED_TRACKS` ("D"/"healed"): take the rows of `track_assignment.csv` whose
      `track` column matches, by the pair `(id,cond)` (existing behaviour, unchanged).
    - `_SP_ONLY_TRACKS` ("V"): delegated to `_build_selected_for_track_v()`
      (take the rows with `selected=="True"` of `track_v_assignment.csv`).

    If `track` is neither (e.g. "all"), sys.exit
    (no construction method is defined for either track_assignment.csv or track_v_assignment.csv.
    Do not silently fall back to an undefined value).


    `extra_ids` are specified by id only (the same convention as `make_inputs.run_sp_prep_from_relax()`,
    supported only for `_RELAX_BASED_TRACKS`). If the id is ambiguous across conds, is not found,
    or overlaps with the selection on the `--track` side,
    sys.exit in every case.
    """
    if track in _SP_ONLY_TRACKS:
        return _build_selected_for_track_v(extra_ids, out_dir)
    if track not in _RELAX_BASED_TRACKS:
        sys.exit(
            f"ERROR: collect --track {track!r} has no selection defined "
            f"(design 26 §3-1 only defines {_COLLECT_SUPPORTED_TRACKS}; "
            "'all' is prep-only)."
        )
    all_rows = _load_track_assignment_rows(out_dir)
    selected = [r for r in all_rows if r["track"] == track]
    selected_keys = {(r["id"], r["cond"]) for r in selected}

    for extra_id in extra_ids:
        matches = [r for r in all_rows if r["id"] == extra_id]
        if not matches:
            sys.exit(f"ERROR: --extra-ids id {extra_id!r} not found in track_assignment.csv")
        if len(matches) > 1:
            sys.exit(
                f"ERROR: --extra-ids id {extra_id!r} is ambiguous in track_assignment.csv "
                f"({len(matches)} rows share this id across different cond); "
                "cannot disambiguate automatically."
            )
        r = matches[0]
        key = (r["id"], r["cond"])
        if key in selected_keys:
            sys.exit(
                f"ERROR: --extra-ids id {extra_id!r} (cond={r['cond']}) duplicates "
                "a row already selected by --track."
            )
        selected.append(r)
        selected_keys.add(key)

    return selected


def _load_post_relax_lookup(gen_id: str) -> dict[tuple[str, str], dict[str, Any]]:
    path = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "post_relax_epa.csv"
    if not path.exists():
        sys.exit(f"ERROR: {path} not found (Stage 10a must have completed).")
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lookup[(r["id"], r["cond"])] = {"N_top": int(r["N_top"]), "EPA_post": float(r["EPA_post"])}
    return lookup


def collect_one(
    row: dict[str, Any], config: dict[str, Any], out_dir: Path,
    post_relax_lookup: dict[tuple[str, str], dict[str, Any]], track: str,
) -> dict[str, Any]:
    """Branch the path root and the convergence decision by `track`.

    | track kind | path root | condition of `status == "converged"` |
    |---|---|---|
    | `_RELAX_BASED_TRACKS` (D/healed) | `relax/` + `sp/` | as before
      (`n_ionic < NSW` of the relax AND `max_force <= |EDIFFG|` AND
      SP electronic loop < NELM) |
    | `_SP_ONLY_TRACKS` (V) | `sp_trackv/` (no relax) | **only the SP electronic loop
      < NELM**. The relax-derived conditions are not evaluated |

    For SP-only tracks, `relax_converged` is fixed to `True`, so that the formula at the end,
    `relax_converged and sp_electronic_converged`, is unchanged and still
    realizes "the relax condition is not evaluated" (treating relax_dir is None as the relax condition
    "not satisfied" would make all entries non-converged).
    """
    cand_id, cond, facet = row["id"], row["cond"], row["facet"]
    sp_only = track in _SP_ONLY_TRACKS

    if sp_only:
        relax_dir = None
        sp_dir = out_dir / "sp_trackv" / cond / cand_id
        inputs_root = out_dir / "inputs_trackv"
    else:
        relax_dir = out_dir / "relax" / cond / cand_id
        sp_dir = out_dir / "sp" / cond / cand_id
        inputs_root = out_dir / "inputs"

    result: dict[str, Any] = {
        "id": cand_id, "cond": cond, "facet": facet, "status": "",
        "n_ionic": "", "n_continuation": "", "max_force_eVA": "",
        "N_top": "", "E_SP_dft_toten": "", "E_SP_dft": "",
        "entropy_term_eV_per_atom": "", "EPA_dft": "", "EPA_mace_post": "",
        "delta_eV": "", "epa_raw_stage8": "",
        "relax_dir": "" if sp_only else str(relax_dir), "sp_dir": str(sp_dir),
    }

    if not sp_only:
        # Tracks D/healed: epa_raw_stage8 comes directly from the `epa_raw` column of the rows of track_assignment.csv
        # (the existing meaning and computation are fully kept; non-regression).
        result["epa_raw_stage8"] = repr(float(row["epa_raw"]))

    # [Discrepancy between the design and the real data, found at implementation time] The pseudocode of the design
    # shows only the branch of `relax_dir`/`sp_dir`, but the root of `meta_path`
    # (`inputs/`) also depends on the track. In the real data, the meta.json of track V
    # exists only in `inputs_trackv/{cond}/{id}/meta.json`
    # (written by `make_inputs.run_prep_track_v()` / `_build_track_v_sp_input()`
    # :1026) and not under `inputs/`
    # (3 ids overlap with `inputs/` of trackD/healed, and without the branch
    # 3 of the 20 rows would silently read an unrelated meta.json of Track D,
    # a dangerous discrepancy).
    meta_path = inputs_root / cond / cand_id / "meta.json"
    if not meta_path.exists():
        result["status"] = "ERR:missing_inputs_meta"
        return result
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    if sp_only:
        # [Discrepancy between the design and the real data, found at implementation time] track_v_assignment.csv
        # has no `epa_raw` column (`make_inputs._TRACK_V_ASSIGNMENT_COLUMNS`
        # drops it intentionally). On the other hand, `epa_raw_stage8` of `inputs_trackv/.../meta.json` was
        # already written at prep time as `float(row["epa_raw"])`
        # (`make_inputs.py:1062`; `row["epa_raw"]` is a value joined by
        # `dft_utils._load_track_v_raw_population():695-713` from
        # `08_epa_raw/output/{gen_id}/epa_raw.csv`), and here it is read as it is
        # (the joined value is reused),
        # no new join is invented.
        result["epa_raw_stage8"] = repr(float(meta["epa_raw_stage8"]))
        fixed_idx = None
        n_atoms_relax = None
    else:
        fixed_idx = np.array(meta["fixed_atom_indices"], dtype=int)
        n_atoms_relax = meta["n_atoms"]

    dft_cfg = config["dft"]
    nsw = dft_cfg["nsw_relax"]
    nelm = dft_cfg["nelm"]
    ediffg_abs = abs(dft_cfg["ediffg"])

    if sp_only:
        # SP-only tracks have no relax-derived convergence condition.
        # Evaluating relax_dir is None as "relax condition not satisfied" would make all entries
        # non-converged, so relax_converged is set to True unconditionally here.
        relax_converged = True
    else:
        relax_outcar = relax_dir / "OUTCAR"
        relax_oszicar = relax_dir / "OSZICAR"
        if not relax_outcar.exists() or not relax_oszicar.exists():
            result["status"] = "missing_relax"
            return result

        n_continuation = 0
        cont_marker = relax_dir / "CONTINUATION_USED"
        if cont_marker.exists():
            try:
                n_continuation = int(cont_marker.read_text().strip())
            except ValueError:
                n_continuation = 0
        result["n_continuation"] = n_continuation

        n_ionic = dft_utils.count_ionic_steps(relax_oszicar)
        scf_relax = dft_utils.last_step_scf_count(relax_oszicar)
        forces = dft_utils.parse_last_total_force(relax_outcar)
        result["n_ionic"] = n_ionic

        max_force = None
        if forces is not None and forces.shape[0] == n_atoms_relax:
            max_force = dft_utils.max_force_free(forces, fixed_idx, n_atoms_relax)
            result["max_force_eVA"] = repr(max_force)

        relax_converged = (
            n_ionic > 0 and n_ionic < nsw
            and max_force is not None and max_force <= ediffg_abs
            and scf_relax is not None and scf_relax < nelm
        )

    sp_outcar = sp_dir / "OUTCAR"
    sp_oszicar = sp_dir / "OSZICAR"
    if not sp_outcar.exists() or not sp_oszicar.exists():
        result["status"] = "nonconverged" if not relax_converged else "missing_sp"
        return result

    scf_sp = dft_utils.last_step_scf_count(sp_oszicar)
    sp_electronic_converged = scf_sp is not None and scf_sp < nelm

    # E_SP_dft follows the convention chosen by config.dft.energy_convention
    # (default sigma0=E0). E_SP_dft_toten/entropy_term_eV_per_atom are always computed regardless of the convention, as
    # diagnostic and supplementary columns (for comparison; parse_last_toten() itself is unchanged).
    energy_parser = _resolve_energy_parser(dft_cfg)
    e_sp = energy_parser(sp_outcar)
    e_sp_toten = dft_utils.parse_last_toten(sp_outcar)
    if e_sp_toten is not None:
        result["E_SP_dft_toten"] = repr(e_sp_toten)

    sp_meta_path = sp_dir / "meta.json"
    n_top_dft = None
    if sp_meta_path.exists():
        with open(sp_meta_path, encoding="utf-8") as f:
            n_top_dft = json.load(f).get("n_top")
    elif sp_only:
        # [Discrepancy between the design and the real data, found at implementation time] `sp_trackv/.../` has no
        # meta.json (what is written at SP prep time is only the `inputs_trackv/`
        # side). Track V uses the post-relax structure (topn CIF) as the SP input as it is,
        # and `n_atoms` of `inputs_trackv/.../meta.json`
        # equals N_top (at prep time
        # `make_inputs.py:1016-1019` already asserted that the measured number of atoms of the topn CIF
        # equals N_top of post_relax_epa.csv).
        n_top_dft = meta.get("n_atoms")

    if e_sp_toten is not None and n_top_dft:
        e_sp_without_entropy = dft_utils.parse_last_energy_without_entropy(sp_outcar)
        entropy_term = (e_sp_toten - e_sp_without_entropy) / n_top_dft
        result["entropy_term_eV_per_atom"] = repr(entropy_term)

    if e_sp is not None and n_top_dft:
        epa_dft = e_sp / n_top_dft
        result["N_top"] = n_top_dft
        result["E_SP_dft"] = repr(e_sp)
        result["EPA_dft"] = repr(epa_dft)

        # Check N_top_dft against N_top of post_relax_epa.csv.
        # A mismatch raises an exception immediately (no silent fallback).
        key = (cand_id, cond)
        mace_row = post_relax_lookup.get(key)
        if mace_row is None:
            sys.exit(
                f"ERROR: (id={cand_id}, cond={cond}) not found in post_relax_epa.csv "
                "for N_top/EPA_post cross-check (design 14 §3-3 point 3)."
            )
        if int(mace_row["N_top"]) != int(n_top_dft):
            sys.exit(
                f"ERROR: N_top mismatch for id={cand_id} cond={cond}: "
                f"N_top_dft={n_top_dft} != N_top_mace={mace_row['N_top']} (design 14 §3-3 point 3)."
            )
        epa_mace_post = mace_row["EPA_post"]
        result["EPA_mace_post"] = repr(epa_mace_post)
        result["delta_eV"] = repr(epa_dft - epa_mace_post)

    result["status"] = "converged" if (relax_converged and sp_electronic_converged) else "nonconverged"
    return result


def _bootstrap_ci_1d(values: list[float], seed: int, n_boot: int, statistic) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return (float("nan"), float("nan"))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats[b] = statistic(arr[idx])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def _bootstrap_ci_corr(x: list[float], y: list[float], seed: int, n_boot: int, corr_fn) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(xa)
    if n < 3:
        return (float("nan"), float("nan"))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats[b] = corr_fn(xa[idx], ya[idx])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def _write_stats(rows: list[dict[str, Any]], out_path: Path, bootstrap_seed: int) -> None:
    """§3-3 point5: MAE / Pearson r / Spearman rho + bootstrap 95%CI
    (B=10000, seed=42, percentile), n_converged, and the D11-B secondary
    (EPA_dft vs Stage 8 raw EPA MAE)."""
    from scipy.stats import pearsonr, spearmanr

    conv = [r for r in rows if r["status"] == "converged" and r["delta_eV"] != ""]
    n_converged = len(conv)
    deltas = [float(r["delta_eV"]) for r in conv]
    epa_dft_vals = [float(r["EPA_dft"]) for r in conv]
    epa_mace_vals = [float(r["EPA_mace_post"]) for r in conv]
    epa_raw8_vals = [float(r["epa_raw_stage8"]) for r in conv]

    n_boot = 10000
    if n_converged >= 2:
        mae = float(np.mean(np.abs(deltas)))
        mae_ci = _bootstrap_ci_1d(deltas, bootstrap_seed, n_boot, lambda a: float(np.mean(np.abs(a))))
        pearson_r = float(pearsonr(epa_mace_vals, epa_dft_vals)[0])
        spearman_rho = float(spearmanr(epa_mace_vals, epa_dft_vals)[0])
        pearson_ci = _bootstrap_ci_corr(
            epa_mace_vals, epa_dft_vals, bootstrap_seed, n_boot,
            lambda a, b: float(pearsonr(a, b)[0]) if len(set(a)) > 1 and len(set(b)) > 1 else float("nan"),
        )
        spearman_ci = _bootstrap_ci_corr(
            epa_mace_vals, epa_dft_vals, bootstrap_seed, n_boot,
            lambda a, b: float(spearmanr(a, b)[0]) if len(set(a)) > 1 and len(set(b)) > 1 else float("nan"),
        )
        raw8_deltas = [d - r for d, r in zip(epa_dft_vals, epa_raw8_vals)]
        mae_vs_raw8 = float(np.mean(np.abs(raw8_deltas)))
    else:
        mae = float(np.mean(np.abs(deltas))) if deltas else None
        mae_ci = (float("nan"), float("nan"))
        pearson_r = spearman_rho = None
        pearson_ci = spearman_ci = (float("nan"), float("nan"))
        mae_vs_raw8 = None

    stats = {
        "n_converged": n_converged,
        "mae_eV": mae,
        "mae_eV_ci95": list(mae_ci),
        "pearson_r": pearson_r,
        "pearson_r_ci95": list(pearson_ci),
        "spearman_rho": spearman_rho,
        "spearman_rho_ci95": list(spearman_ci),
        "bootstrap_seed": bootstrap_seed,
        "n_bootstrap": n_boot,
        "mae_epa_dft_vs_stage8_raw_eV": mae_vs_raw8,
    }
    out_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"[collect] wrote {out_path} (n_converged={n_converged}, MAE={mae})")


# --- track G ------------------------------------------------
#
# A completely independent path (the collect_one and outputs of the existing D/healed/V are not touched). All Track G calculations
# (ref / ksp / cand) and the E0 of the (110) relax OUTCARs of the existing Track D and healed (only read, not recomputed) are gathered into
# `dft_trackg_energies.csv`.

TRACK_G_FIELDNAMES = [
    "name", "kind", "cond", "id", "n_atoms", "E0_eV", "TOTEN_eV", "converged", "n_ionic", "source_dir",
]
_RELAX_OK_TEXT = "reached required accuracy"


def _track_g_row(
    name: str, kind: str, cond: str, cand_id: str, n_atoms: Any, run_dir: Path, mode: str,
    nelm: int, project_root: Path,
) -> dict[str, Any]:
    """E0/TOTEN/convergence of one calculation. For relax, "reached required accuracy" of the OUTCAR; for sp, the electronic loop
    (number of SCF iterations of the last ionic step) < NELM (reuses the decision of the existing parser `last_step_scf_count`).
    If there is no OUTCAR or no energy line, an empty row with converged=False (not silently dropped)."""
    row: dict[str, Any] = {
        "name": name, "kind": kind, "cond": cond, "id": cand_id, "n_atoms": n_atoms,
        "E0_eV": "", "TOTEN_eV": "", "converged": False, "n_ionic": "",
        "source_dir": str(run_dir.relative_to(project_root)),
    }
    outcar, oszicar = run_dir / "OUTCAR", run_dir / "OSZICAR"
    if not outcar.exists():
        return row
    try:
        _ewo, e0 = dft_utils.parse_last_energy_summary(outcar)
    except SystemExit:
        return row
    toten = dft_utils.parse_last_toten(outcar)
    row["E0_eV"] = repr(e0)
    row["TOTEN_eV"] = "" if toten is None else repr(toten)
    if oszicar.exists():
        row["n_ionic"] = dft_utils.count_ionic_steps(oszicar)
    if mode == "relax":
        row["converged"] = _RELAX_OK_TEXT in outcar.read_text(errors="replace")
    else:
        scf = dft_utils.last_step_scf_count(oszicar)
        row["converged"] = bool(scf is not None and scf < nelm)
    return row


def run_collect_track_g(config: dict[str, Any], project_root: Path | None = None) -> Path:
    root = project_root or PROJECT_ROOT
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")
    out_dir = root / "11_dft" / "output" / gen_id
    run_root = out_dir / "relax_trackg"
    nelm = config["dft"]["nelm"]

    rows: list[dict[str, Any]] = []
    found_manifest = False
    for part in ("ref", "ksp", "cand"):
        mpath = out_dir / f"trackg_{part}_manifest.json"
        if not mpath.exists():
            continue
        found_manifest = True
        manifest = json.loads(mpath.read_text())
        for c in manifest["calcs"]:
            rows.append(_track_g_row(
                c["name"], f"G_{part}", c.get("cond", ""), c.get("id", ""), c.get("n_atoms", ""),
                run_root / c["name"], c["mode"], nelm, root,
            ))
    if not found_manifest:
        sys.exit(f"ERROR: no trackg_*_manifest.json under {out_dir} (run --substage prep --track G first).")

    # (110) relax OUTCARs of the existing Track D / healed (read only)
    for r in _load_track_assignment_rows(out_dir):
        if r.get("facet") != "110" or r.get("track") not in ("D", "healed"):
            continue
        cond, cid = r["cond"], r["id"]
        meta_path = out_dir / "inputs" / cond / cid / "meta.json"
        n_atoms = json.loads(meta_path.read_text())["n_atoms"] if meta_path.exists() else ""
        kind = "existing_D" if r["track"] == "D" else "existing_healed"
        rows.append(_track_g_row(
            f"existing_{cond}_{cid}", kind, cond, cid, n_atoms,
            out_dir / "relax" / cond / cid, "relax", nelm, root,
        ))

    path = out_dir / "dft_trackg_energies.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TRACK_G_FIELDNAMES, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    n_g = sum(1 for r in rows if r["kind"].startswith("G_"))
    n_conv_g = sum(1 for r in rows if r["kind"].startswith("G_") and r["converged"])
    print(f"[collect-G] wrote {path} ({len(rows)} rows; Track G {n_g}, converged {n_conv_g}; "
          f"existing D/healed (110) {len(rows) - n_g})")
    return path


def run_collect(config: dict[str, Any], track: str, extra_ids: list[str] | None = None) -> None:
    """`track` is required (the caller = run.py exits with sys.exit if it is omitted. Empty strings and other invalid values are also rejected here, doubly).
    `selected` is built directly from the reference CSV of each track kind
    (`_RELAX_BASED_TRACKS`: `track_assignment.csv`, `_SP_ONLY_TRACKS`:
    `track_v_assignment.csv`), and `stage11_selection_manifest.json` is not
    read at all (the dependency on the variable manifest of the initial version
    is resolved)."""
    if not track:
        sys.exit(
            "ERROR: run_collect: track is required "
            "(design 25 r1 §3-2 E-3; no manifest/yaml fallback)."
        )
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    if track == "G":
        if extra_ids:
            sys.exit("ERROR: --extra-ids is not supported for --track G (design 38 §3-4).")
        run_collect_track_g(config)
        return

    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    selected = _build_selected_for_track(track, extra_ids or [], out_dir)

    post_relax_lookup = _load_post_relax_lookup(gen_id)

    rows = [collect_one(r, config, out_dir, post_relax_lookup, track) for r in selected]

    # Name the outputs with a track suffix
    # (dft_epa_{track}.csv / mace_vs_dft_stats_{track}.json). The old
    # dft_epa.csv / mace_vs_dft_stats.json without a suffix are never written
    # (they are kept as the Track D version).
    epa_csv_path = out_dir / f"dft_epa_{track}.csv"
    with open(epa_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DFT_EPA_FIELDNAMES)
        w.writeheader()
        w.writerows(rows)
    n_converged = sum(1 for r in rows if r["status"] == "converged")
    print(f"[collect] wrote {epa_csv_path} ({len(rows)} rows, {n_converged} converged)")

    bootstrap_seed = config.get("evaluate", {}).get("stats", {}).get("bootstrap_seed", 42)
    _write_stats(rows, out_dir / f"mace_vs_dft_stats_{track}.json", bootstrap_seed)
