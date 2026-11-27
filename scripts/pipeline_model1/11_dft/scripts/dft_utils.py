#!/usr/bin/env python3
"""Stage 11 (DFT) shared utilities.

Used by make_inputs.py (prep) and collect.py (collect), and invoked as a
CLI from the array task script (11_dft/jobs/task_relax_sp.sh) for the two
operations that must run on the compute node during the SLURM job itself:
counting ionic steps (NSW-exhaustion check) and writing
the per-task completion marker.

Design reference: docs/design/14_stage11_dft.md.

Definition of the fixed atom set:
`fixed_atom_indices()` copies exactly the same definition as `10_evaluate/scripts/relax_generated.py:157`
(`fix_idx = np.argsort(z)[:nfix]`)
(the design allows copying a definition if the source line number is written in a comment,
and that is adopted. Importing relax_generated.py would chain heavy dependencies such as
struct_utils, so a direct copy of the one-line numpy expression was chosen).

About the parsing of the actual convergence criteria:
`verify_job.sh -t vasp -d <dir>` judges the existence of OSZICAR, the number of
SCF iterations of the last ionic step (<NELM), the trace of a completed OUTCAR, and the absence of OOM/Traceback
(${PROJECT_ROOT}/bin/verify_job.sh, reused from collect.py via
subprocess as the first choice). This module parses by itself, from the text of
OSZICAR/OUTCAR, the numbers that cannot be obtained that way
(the number of ionic steps, the maximum residual force of the last step, the final energy). The line formats to parse are
the standard VASP output formats (the `<N> F= ... E0= ...` lines of OSZICAR, the
`TOTAL-FORCE (eV/Angst)` block of OUTCAR and the `free  energy   TOTEN  =` line), and
the idea of the same regular expressions as the V2 check of verify_job.sh (around lines 80-104 of that file)
is ported to Python as it is, to keep them consistent.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VERIFY_JOB_SH = Path("${PROJECT_ROOT}/bin/verify_job.sh")

# --- config / io -----------------------------------------------------------


def load_config(config_path: str) -> dict[str, Any]:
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


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- fixed-atom definition (shared with 10a) --------------------------------


def fixed_atom_indices(atoms: Any, nfix: int) -> np.ndarray:
    """Bottom-`nfix` atoms by z (immobile set). See module docstring.

    Source: 10_evaluate/scripts/relax_generated.py:157
    `z = atoms.get_positions()[:, 2]; fix_idx = np.argsort(z)[:nfix]`
    exactly the same expression (a copy).
    """
    z = atoms.get_positions()[:, 2]
    return np.argsort(z)[:nfix]


def write_selective_dynamics_poscar(atoms: Any, fixed_idx: np.ndarray, dest_path: Path) -> None:
    """Write a VASP POSCAR (Direct coords) with Selective dynamics F/F/F for
    `fixed_idx` and T/T/T for the rest.

    Atom order in the POSCAR is exactly `atoms`' order (ase.io.vasp.write_vasp
    default `sort=False`); since all Stage 11 candidates are pure-Pt
    (asserted: n_nonPt==0), there is no species-grouping
    reorder risk either. `fixed_idx` therefore indexes the *same* atom order
    as the source CIF and as `meta.json`'s `fixed_atom_indices`.
    """
    from ase.constraints import FixAtoms
    from ase.io import write

    a = atoms.copy()
    a.set_constraint(FixAtoms(indices=np.asarray(fixed_idx, dtype=int)))
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    write(str(dest_path), a, format="vasp", direct=True, sort=False)


# --- INCAR / KPOINTS / POTCAR rendering -------------------------------------

_INCAR_KEY_ORDER = [
    "ENCUT", "ISMEAR", "SIGMA", "EDIFF", "EDIFFG", "IBRION", "NSW", "ISIF",
    "PREC", "ALGO", "LREAL", "ISPIN", "NELM", "LWAVE", "LCHARG", "NCORE",
]


def _format_incar_value(v: Any) -> str:
    if isinstance(v, bool):
        return ".TRUE." if v else ".FALSE."
    if isinstance(v, float):
        return repr(v)
    return str(v)


def build_incar_params(dft_cfg: dict[str, Any], mode: str) -> dict[str, Any]:
    """Build the INCAR key->value mapping straight from yaml `dft:` values.

    `mode` is "relax" or "sp". SP overrides NSW=0, IBRION=-1;
    everything else is shared. No CLI/default values
    are introduced here -- every value comes
    from `dft_cfg` and a missing key is a hard error.
    """
    required = [
        "encut", "ismear", "sigma", "ediff", "ediffg", "ibrion", "nsw_relax",
        "isif", "prec", "algo", "lreal", "ispin", "nelm", "lwave", "lcharg", "ncore",
    ]
    missing = [k for k in required if k not in dft_cfg]
    if missing:
        sys.exit(f"ERROR: config.dft missing key(s) required for INCAR: {missing}")
    if mode not in ("relax", "sp"):
        sys.exit(f"ERROR: build_incar_params: unknown mode {mode!r}")

    params = {
        "ENCUT": dft_cfg["encut"],
        "ISMEAR": dft_cfg["ismear"],
        "SIGMA": dft_cfg["sigma"],
        "EDIFF": dft_cfg["ediff"],
        "EDIFFG": dft_cfg["ediffg"],
        "IBRION": -1 if mode == "sp" else dft_cfg["ibrion"],
        "NSW": 0 if mode == "sp" else dft_cfg["nsw_relax"],
        "ISIF": dft_cfg["isif"],
        "PREC": dft_cfg["prec"],
        "ALGO": dft_cfg["algo"],
        "LREAL": dft_cfg["lreal"],
        "ISPIN": dft_cfg["ispin"],
        "NELM": dft_cfg["nelm"],
        "LWAVE": dft_cfg["lwave"],
        "LCHARG": dft_cfg["lcharg"],
        "NCORE": dft_cfg["ncore"],
    }
    return params


# --- sigma-probe INCAR (smearing probe) -------------------------------

_SIGMA_PROBE_ARM_OVERRIDES = {
    "sigma005": {"ISMEAR": 1, "SIGMA": 0.05},
    "tetra": {"ISMEAR": -5},  # the SIGMA line is not written (VASP ignores it)
}
SIGMA_PROBE_ARMS = tuple(_SIGMA_PROBE_ARM_OVERRIDES)


def build_sigma_probe_incar_params(dft_cfg: dict[str, Any], arm: str) -> dict[str, Any]:
    """Override only ISMEAR/SIGMA of the existing SP INCAR parameters (`build_incar_params(...,
    mode="sp")`) per arm. Everything else
    (ENCUT etc.) uses the same yaml values (`dft_cfg`) as the existing SP. POSCAR/geometry are
    not changed at all (the caller copies the existing sp/ inputs).

    - `sigma005`: ISMEAR=1, SIGMA=0.05 (only sigma is lowered; sigma sensitivity)
    - `tetra`:    ISMEAR=-5 (tetrahedron method; exactly the generation condition of OMat24).
      The SIGMA key is not written (render_incar does not render keys absent from params).
    """
    if arm not in _SIGMA_PROBE_ARM_OVERRIDES:
        sys.exit(
            f"ERROR: build_sigma_probe_incar_params: unknown arm {arm!r} "
            f"(expected one of {sorted(_SIGMA_PROBE_ARM_OVERRIDES)})"
        )
    params = build_incar_params(dft_cfg, mode="sp")
    overrides = _SIGMA_PROBE_ARM_OVERRIDES[arm]
    params["ISMEAR"] = overrides["ISMEAR"]
    if "SIGMA" in overrides:
        params["SIGMA"] = overrides["SIGMA"]
    else:
        params.pop("SIGMA", None)
    return params


def render_incar(params: dict[str, Any]) -> str:
    """Deterministic INCAR text. Key order = `_INCAR_KEY_ORDER`, any keys not
    in that list are appended sorted (defensive; not expected to trigger)."""
    lines = []
    seen = set()
    for k in _INCAR_KEY_ORDER:
        if k in params:
            lines.append(f"{k} = {_format_incar_value(params[k])}")
            seen.add(k)
    for k in sorted(set(params) - seen):
        lines.append(f"{k} = {_format_incar_value(params[k])}")
    return "\n".join(lines) + "\n"


def render_kpoints_gamma(mesh: list[int]) -> str:
    """Explicit Gamma-centered Monkhorst-Pack-style KPOINTS
    (per-facet dft.kmesh, Gamma-centered)."""
    if len(mesh) != 3:
        sys.exit(f"ERROR: render_kpoints_gamma: mesh must have 3 entries, got {mesh!r}")
    return (
        "Automatic mesh\n"
        "0\n"
        "Gamma\n"
        f"{int(mesh[0]):3d}{int(mesh[1]):3d}{int(mesh[2]):3d}\n"
        "  0  0  0\n"
    )


_TITEL_RE = re.compile(r"TITEL\s*=\s*PAW_PBE\s+(\S+)")


def assert_potcar_titel(potcar_path: Path, expected_element: str = "Pt") -> str:
    """Assert POTCAR's first TITEL line is `PAW_PBE <expected_element>`
    (the POTCAR must be the PBE one for Pt).

    Returns the matched element token. Raises SystemExit on mismatch/absence
    (no silent fallback).
    """
    text = Path(potcar_path).read_text(errors="replace")
    m = _TITEL_RE.search(text)
    if m is None:
        sys.exit(f"ERROR: no TITEL line found in {potcar_path}")
    element = m.group(1)
    if element != expected_element:
        sys.exit(
            f"ERROR: POTCAR TITEL element mismatch: expected {expected_element!r}, "
            f"got {element!r} ({potcar_path})"
        )
    return element


def resolve_potcar_src(dft_cfg: dict[str, Any], element: str = "Pt") -> Path:
    potcar_dir = dft_cfg.get("potcar_dir")
    if not potcar_dir or potcar_dir == "<FILL>":
        sys.exit(
            "ERROR: config.dft.potcar_dir is unset (\"<FILL>\"). "
            "A readable PBE POTCAR library must be registered before prep can run "
            "(design 14 §3-0-2; see implementation report for the resolution status)."
        )
    src = Path(potcar_dir) / element / "POTCAR"
    if not src.exists():
        sys.exit(f"ERROR: POTCAR not found at {src} (config.dft.potcar_dir={potcar_dir!r})")
    return src


# --- OSZICAR / OUTCAR parsing (mirrors verify_job.sh's V2/V3 regex logic) --

_OSZICAR_ION_LINE_RE = re.compile(r"^\s*(\d+)\s+F=")
_OSZICAR_SCF_LINE_RE = re.compile(r"^\s*(DAV|RMM|CG):")
_TOTEN_RE = re.compile(r"free\s+energy\s+TOTEN\s*=\s*([-+0-9.Ee]+)\s*eV")


def count_ionic_steps(oszicar_path: Path) -> int:
    """Number of ionic steps recorded in OSZICAR (count of `<N> F=` lines).

    Mirrors verify_job.sh's ionic-step-boundary detection
    (${PROJECT_ROOT}/bin/verify_job.sh:92-104, `grep -nE '^\\s*[0-9]+\\s+F='`).
    """
    if not Path(oszicar_path).exists():
        return 0
    n = 0
    for line in Path(oszicar_path).read_text(errors="replace").splitlines():
        if _OSZICAR_ION_LINE_RE.match(line):
            n += 1
    return n


def last_step_scf_count(oszicar_path: Path) -> int | None:
    """SCF (electronic) iteration count of the *last* ionic step in OSZICAR.

    Exact port of verify_job.sh's V2 check (bin/verify_job.sh:92-104): find
    the last `<N> F=` line, then count the contiguous run of DAV:/RMM:/CG:
    lines immediately preceding it. Returns None if OSZICAR has no ionic
    step line at all.
    """
    if not Path(oszicar_path).exists():
        return None
    lines = Path(oszicar_path).read_text(errors="replace").splitlines()
    last_ion_idx = None
    for i, line in enumerate(lines):
        if _OSZICAR_ION_LINE_RE.match(line):
            last_ion_idx = i
    if last_ion_idx is None:
        # fallback: whole-file SCF line count (verify_job.sh's own fallback path)
        return sum(1 for line in lines if _OSZICAR_SCF_LINE_RE.match(line))
    count = 0
    i = last_ion_idx - 1
    while i >= 0 and _OSZICAR_SCF_LINE_RE.match(lines[i]):
        count += 1
        i -= 1
    return count


def parse_last_toten(outcar_path: Path) -> float | None:
    """Final `free  energy   TOTEN  = ... eV` value in OUTCAR (last ionic
    step's converged free energy). None if absent/unparsable."""
    if not Path(outcar_path).exists():
        return None
    text = Path(outcar_path).read_text(errors="replace")
    matches = _TOTEN_RE.findall(text)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


# --- E0 (sigma->0) / entropy-term parsing -------------
#
# `energy without entropy` and `energy(sigma->0)` are on the same line of the OUTCAR
# (e.g. "  energy  without entropy=  -78.60547679  energy(sigma->0) =
# -78.69412676"). Both are taken at once as two capture groups of one regular expression,
# and both `parse_last_energy_sigma0()`/`parse_last_energy_without_entropy()`
# go through this shared helper, which avoids the risk of combining values of
# different ionic steps when the last match is taken with separate regexes
# (an explicit requirement).

_ENERGY_SUMMARY_LINE_RE = re.compile(
    r"energy\s+without\s+entropy\s*=\s*(-?\d+\.\d+)\s+energy\(sigma->0\)\s*=\s*(-?\d+\.\d+)"
)


def parse_last_energy_summary(outcar: Path) -> tuple[float, float]:
    """Return `(energy_without_entropy, energy(sigma->0))` from the OUTCAR's
    *last* matching summary line (both values read from the same physical
    line; see module note above). sys.exit if the OUTCAR is missing or the
    pattern is not found (no fallback to 0/None; no silent fallback)."""

    path = Path(outcar)
    if not path.exists():
        sys.exit(f"ERROR: OUTCAR not found: {path} (parse_last_energy_summary, design 25 §3-1 D-1).")
    text = path.read_text(errors="replace")
    matches = _ENERGY_SUMMARY_LINE_RE.findall(text)
    if not matches:
        sys.exit(
            f"ERROR: no 'energy without entropy = ... energy(sigma->0) = ...' line "
            f"found in {path} (no silent fallback)."
        )
    ewo_str, e0_str = matches[-1]
    return float(ewo_str), float(e0_str)


def parse_last_energy_sigma0(outcar: Path) -> float:
    """Return the last `energy(sigma->0)` of the OUTCAR.
    The E0 that matches the training-label convention of MACE (omat_pbe) (OMat24 is generated with ISMEAR=-5/SIGMA=0.05, so
    F=E0). If not found, sys.exit (no silent fallback;
    no fallback to 0 or None)."""
    _, e0 = parse_last_energy_summary(outcar)
    return e0


def parse_last_energy_without_entropy(outcar: Path) -> float:
    """Return the last `energy without entropy` of the OUTCAR.
    Used to compute `entropy_term_eV_per_atom = (TOTEN - this value) / N_top`.
    If not found, sys.exit (no silent fallback)."""
    ewo, _ = parse_last_energy_summary(outcar)
    return ewo


def assert_tetrahedron_degenerate_entropy(outcar_path: Path, tol_eV: float = 1e-6) -> dict[str, float]:
    """Check of the degenerate case.

    With ISMEAR=-5 (tetrahedron method, arm G-b of the smearing probe = exactly the generation condition of OMat24),
    the electronic entropy term does not exist by definition, so the following two difference indicators
    must both be exactly 0:
      - entropy_term_raw_eV  = TOTEN - energy_without_entropy
      - toten_minus_e0_raw_eV = TOTEN - energy(sigma->0)
    If they are not 0, the definition of the indicator or the parsing is wrong.

    This function is meant to be called on the measurement of the smearing probe (after the OUTCAR of G-b is obtained).
    In the implementation scope, it is enough to just write it as code
    (it is not called yet; there is no data to call it on).

    Raises:
        AssertionError: if either difference exceeds `tol_eV`.
    """
    ewo, e0 = parse_last_energy_summary(outcar_path)
    toten = parse_last_toten(outcar_path)
    if toten is None:
        sys.exit(
            f"ERROR: TOTEN unparsable in {outcar_path} (assert_tetrahedron_degenerate_entropy)."
        )
    result = {
        "entropy_term_raw_eV": toten - ewo,
        "toten_minus_e0_raw_eV": toten - e0,
    }
    bad = {k: v for k, v in result.items() if abs(v) > tol_eV}
    if bad:
        raise AssertionError(
            f"tetrahedron (ISMEAR=-5) degenerate-case check failed for {outcar_path}: "
            f"expected ~0 (tol={tol_eV:.1e} eV), got {bad} (design 25 §5b(iii), LESSONS C3)."
        )
    return result


def parse_last_total_force(outcar_path: Path) -> np.ndarray | None:
    """Force array (N,3) from the *last* 'TOTAL-FORCE (eV/Angst)' block in
    OUTCAR (one such block per ionic step; the last one is the final
    configuration). None if absent/unparsable."""
    if not Path(outcar_path).exists():
        return None
    text = Path(outcar_path).read_text(errors="replace")
    idx = text.rfind("TOTAL-FORCE (eV/Angst)")
    if idx == -1:
        return None
    lines = text[idx:].splitlines()
    forces: list[tuple[float, float, float]] = []
    started = False
    for line in lines[1:]:
        stripped = line.strip()
        if stripped.startswith("---"):
            if started:
                break
            started = True
            continue
        if not started:
            continue
        parts = stripped.split()
        if len(parts) != 6:
            break
        try:
            fx, fy, fz = float(parts[3]), float(parts[4]), float(parts[5])
        except ValueError:
            break
        forces.append((fx, fy, fz))
    return np.array(forces) if forces else None


def max_force_free(forces: np.ndarray, fixed_idx: np.ndarray, n_atoms: int) -> float:
    """Max per-atom force norm over the *free* (non-fixed) atoms, matching
    10_evaluate/scripts/relax_generated.py's `_fmax_free()` convention."""
    free_mask = np.ones(n_atoms, dtype=bool)
    free_mask[np.asarray(fixed_idx, dtype=int)] = False
    if not free_mask.any():
        return 0.0
    sub = forces[free_mask]
    return float(np.sqrt((sub**2).sum(axis=1)).max())


def run_verify_job_sh(dft_dir: Path) -> tuple[bool | None, str]:
    """Invoke ${PROJECT_ROOT}/bin/verify_job.sh -t vasp -d <dft_dir>
    (reused as the first choice). Returns (verdict_pass, raw_output).
    verdict_pass is None if the script itself could not be found/run.
    """
    if not VERIFY_JOB_SH.exists():
        return None, f"verify_job.sh not found at {VERIFY_JOB_SH}"
    proc = subprocess.run(
        ["bash", str(VERIFY_JOB_SH), "-t", "vasp", "-d", str(dft_dir)],
        capture_output=True, text=True,
    )
    out = proc.stdout + proc.stderr
    verdict_line = [ln for ln in out.splitlines() if ln.startswith("VERDICT:")]
    if not verdict_line:
        return None, out
    return ("PASS" in verdict_line[-1]), out


# --- selection rule --------------------------------------


def stratified_rank_spacing_select(
    rows: list[dict[str, Any]], n_max: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """§3-0-3 candidate cap rule (only exercised when len(rows) > n_max):

    Layer by (cond, facet). Largest-remainder proportional allocation of
    `n_max` seats across layers. Within each layer, sort by epa_raw
    ascending and pick m_s indices at
    `round(k * (n_s - 1) / (m_s - 1))` for k=0..m_s-1 (m_s>1), or the
    median-position index `round((n_s-1)/2)` when m_s==1. Deterministic,
    no RNG.

    Returns (selected_rows, dropped_rows) in original relative order within
    the input list (not layer order), for stable, boring output.
    """
    n_total = len(rows)
    if n_total <= n_max:
        return list(rows), []

    layers: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        layers.setdefault((r["cond"], r["facet"]), []).append(r)

    # largest remainder method
    layer_keys = sorted(layers.keys())
    quotas = {k: n_max * len(layers[k]) / n_total for k in layer_keys}
    floors = {k: int(quotas[k]) for k in layer_keys}
    remainders = {k: quotas[k] - floors[k] for k in layer_keys}
    seats_left = n_max - sum(floors.values())
    # deterministic tie-break: sort by (-remainder, layer_key)
    order = sorted(layer_keys, key=lambda k: (-remainders[k], k))
    m = dict(floors)
    for k in order[:seats_left]:
        m[k] += 1
    for k in layer_keys:
        m[k] = min(m[k], len(layers[k]))  # can't select more than available

    selected_keys: set[int] = set()
    for k in layer_keys:
        layer_rows = sorted(layers[k], key=lambda r: float(r["epa_raw"]))
        n_s = len(layer_rows)
        m_s = m[k]
        if m_s <= 0:
            continue
        if m_s == 1:
            idxs = [round((n_s - 1) / 2)]
        else:
            idxs = [round(kk * (n_s - 1) / (m_s - 1)) for kk in range(m_s)]
        for i in sorted(set(idxs)):
            selected_keys.add(id(layer_rows[i]))

    selected = [r for r in rows if id(r) in selected_keys]
    dropped = [r for r in rows if id(r) not in selected_keys]
    return selected, dropped


def select_pilot(selected_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """§3-0-5: pilot = candidate whose epa_raw is closest to the median of
    the selected set's epa_raw; ties -> smallest (id, cond) lexicographic.

    (including cond in the tie-break is the implementer's decision: the id is not unique
    across conds.)
    """
    values = sorted(float(r["epa_raw"]) for r in selected_rows)
    n = len(values)
    median = values[n // 2] if n % 2 == 1 else (values[n // 2 - 1] + values[n // 2]) / 2.0
    return min(
        selected_rows,
        key=lambda r: (abs(float(r["epa_raw"]) - median), r["id"], r["cond"]),
    )


# --- track D / healed novelty split -----------------------

_TO_BOOL_TRUE = {"true", "True", "1"}
_TO_BOOL_FALSE = {"false", "False", "0"}


def to_bool(value: Any) -> bool:
    """Strict CSV boolean parser. Unknown strings raise
    ValueError instead of being silently coerced (no silent fallback)."""

    if isinstance(value, bool):
        return value
    s = str(value)
    if s in _TO_BOOL_TRUE:
        return True
    if s in _TO_BOOL_FALSE:
        return False
    raise ValueError(f"to_bool: unknown boolean string {s!r}")


def load_postrelax_novelty(gen_id: str, config: dict[str, Any]) -> dict[tuple[str, str], dict[str, str]]:
    """Return novelty_unique_postrelax_{gen_id}.csv as a dict (id, cond) -> row.


    `config` is accepted for interface symmetry with the rest of Stage 11's
    loader functions but is not consulted for
    path resolution here: the stats directory is a hardcoded
    `10_evaluate/stats` path, mirroring the existing convention in
    `make_inputs.py:_load_10d_outputs()` (also not config-driven).

    If the file does not exist, stop with FileNotFoundError (no silent fallback).

    """
    del config  # unused (see the docstring above). Ignored explicitly; not a silent fallback.
    path = PROJECT_ROOT / "10_evaluate" / "stats" / f"novelty_unique_postrelax_{gen_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"postrelax novelty csv not found: {path}")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    idx: dict[tuple[str, str], dict[str, str]] = {}
    for r in rows:
        k = (str(r["id"]), str(r["cond"]))
        if k in idx:
            raise ValueError(f"duplicate key in postrelax novelty csv: {k}")
        idx[k] = r
    return idx


def split_candidates_by_postrelax_novelty(
    candidates: list[dict[str, Any]],
    postrelax_idx: dict[tuple[str, str], dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split the 37 candidates into Track D (novel and unique after relaxation) and the healed group.


    Returns:
        (track_d, healed): both are lists sorted in ascending (cond, id)

    If there is no postrelax row for a candidate, stop with a KeyError
    (a missing entry is not silently dropped into the healed side as "not novel".
    No silent fallback).
    """
    track_d: list[dict[str, Any]] = []
    healed: list[dict[str, Any]] = []
    for r in candidates:
        k = (str(r["id"]), str(r["cond"]))
        if k not in postrelax_idx:
            raise KeyError(f"candidate not found in postrelax novelty csv: {k}")
        p = postrelax_idx[k]
        row = dict(r)
        row["novel_postrelax"] = to_bool(p["novel"])
        row["unique_postrelax"] = to_bool(p["unique"])
        row["matched_ref_material_id"] = p.get("matched_ref_material_id", "")
        if row["novel_postrelax"] and row["unique_postrelax"]:
            row["track"] = "D"
            track_d.append(row)
        else:
            row["track"] = "healed"
            healed.append(row)
    key = lambda x: (str(x["cond"]), str(x["id"]))
    return sorted(track_d, key=key), sorted(healed, key=key)


def split_candidates_by_postrelax_novelty_inverted_selfcheck(
    candidates: list[dict[str, Any]],
    postrelax_idx: dict[tuple[str, str], dict[str, str]],
) -> list[dict[str, Any]]:
    """Throw-away check function only for the check of the side that must fail.

    Returns the Track-D-equivalent list obtained by inverting the D decision condition of `split_candidates_by_postrelax_novelty`
    (taking `not novel_postrelax or not unique_postrelax` as the D side).
    The result is for discarding (do not overwrite `track_assignment.csv`).
    If the count stays at 18, the decision is uncorrelated with the input,
    i.e. the check is broken.
    """
    track_d_inverted: list[dict[str, Any]] = []
    for r in candidates:
        k = (str(r["id"]), str(r["cond"]))
        if k not in postrelax_idx:
            raise KeyError(f"candidate not found in postrelax novelty csv: {k}")
        p = postrelax_idx[k]
        novel = to_bool(p["novel"])
        unique = to_bool(p["unique"])
        if (not novel) or (not unique):
            track_d_inverted.append(r)
    return track_d_inverted


# --- track V population / stratified sampling -------

EPA_BANDS = {
    "deep": {"-5.4", "-5.3"},
    "trans": {"-5.2", "-5.1", "-5.0", "-4.9"},
    "edge": {"-4.8", "-4.7", "-4.6"},
}

TRACK_V_FACETS = ("100", "110", "111")
TRACK_V_BANDS = ("deep", "trans", "edge")
TRACK_V_NOVELTIES = ("novel", "healed")


def epa_band(cond: str) -> str | None:
    """Return the EPA band from cond ('epa_-5.3' form). None if outside the supported range (see the design
    on the supported range).

    None means "remove from the population". The caller must not silently drop to
    a default band (no silent fallback).
    """
    t = cond.replace("epa_", "")
    for band, targets in EPA_BANDS.items():
        if t in targets:
            return band
    return None


def _load_track_v_raw_population(
    gen_id: str, config: dict[str, Any]
) -> tuple[list[dict[str, Any]], int]:
    """Internal helper that builds the population of Track V before the band filter (cond != uncond AND epa_raw.n_nonPt==0).
    It is called both by `build_track_v_population()` and by the
    measured-value checks, to avoid duplicating (drifting) the join logic.


    Returns:
        (raw_population, n_epa_raw_missing): raw_population is a list of about 1,883
        rows (each row has id/cond/facet/epa_target/EPA_post/epa_raw/novel/unique).
        n_epa_raw_missing is the number of cond!=uncond rows of `post_relax_epa.csv`
        that have no corresponding row in `epa_raw.csv` (measured 0).
    """
    del config  # the path is hard-coded (same convention as the existing load_postrelax_novelty)
    post_path = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "post_relax_epa.csv"
    epa_raw_path = PROJECT_ROOT / "08_epa_raw" / "output" / gen_id / "epa_raw.csv"
    novelty_path = PROJECT_ROOT / "10_evaluate" / "stats" / f"novelty_unique_postrelax_{gen_id}.csv"
    for p in (post_path, epa_raw_path, novelty_path):
        if not p.exists():
            raise FileNotFoundError(f"track V input not found: {p}")

    with open(post_path, newline="", encoding="utf-8") as f:
        post_rows = list(csv.DictReader(f))
    with open(epa_raw_path, newline="", encoding="utf-8") as f:
        epa_raw_rows = list(csv.DictReader(f))
    with open(novelty_path, newline="", encoding="utf-8") as f:
        novelty_rows = list(csv.DictReader(f))

    epa_raw_idx: dict[tuple[str, str], dict[str, str]] = {}
    for r in epa_raw_rows:
        k = (str(r["id"]), str(r["cond"]))
        if k in epa_raw_idx:
            raise ValueError(f"duplicate key in epa_raw csv: {k}")
        epa_raw_idx[k] = r

    novelty_idx: dict[tuple[str, str], dict[str, str]] = {}
    for r in novelty_rows:
        k = (str(r["id"]), str(r["cond"]))
        if k in novelty_idx:
            raise ValueError(f"duplicate key in postrelax novelty csv: {k}")
        novelty_idx[k] = r

    candidates = [r for r in post_rows if r["cond"] != "uncond"]
    n_epa_raw_missing = sum(1 for r in candidates if (str(r["id"]), str(r["cond"])) not in epa_raw_idx)

    raw_population: list[dict[str, Any]] = []
    for r in candidates:
        k = (str(r["id"]), str(r["cond"]))
        if k not in epa_raw_idx:
            continue  # a missing epa_raw row cannot satisfy the population predicate (n_nonPt==0), so it is excluded (the count is reported)
        er = epa_raw_idx[k]
        if int(er["n_nonPt"]) != 0:
            continue
        if k not in novelty_idx:
            raise KeyError(f"track V population row missing postrelax novelty entry: {k}")
        nr = novelty_idx[k]
        facet = r["facet"]
        if facet not in TRACK_V_FACETS:
            raise ValueError(
                f"unexpected facet {facet!r} for id={r['id']} cond={r['cond']} "
                f"(expected one of {TRACK_V_FACETS})"
            )
        raw_population.append({
            "id": str(r["id"]),
            "cond": str(r["cond"]),
            "facet": facet,
            "epa_target": float(str(r["cond"]).replace("epa_", "")),
            "EPA_post": float(r["EPA_post"]),
            "epa_raw": float(er["EPA"]),
            "N_top": int(r["N_top"]),  # used for the consistency check of the number of atoms when the topn CIFs were generated
            "novel": to_bool(nr["novel"]),
            "unique": to_bool(nr["unique"]),
        })
    return raw_population, n_epa_raw_missing


def build_track_v_population(
    gen_id: str, config: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], list[dict[str, Any]]]]:
    """Return the population of Track V and the list of rows per cell.

    Returns:
        (population, cells): population is the list of rows limited to the supported range
        (rows whose EPA band is None are removed; measured 1,133),
        cells is a dict {(facet, band, novelty): [rows...]} (all 18 keys are
        present; an empty cell has an empty list). novelty is "novel" | "healed"
        (`to_bool(novel) and to_bool(unique)`).

    Stop conditions:
      - a row of post_relax without a corresponding epa_raw row does not appear here (within the
        range satisfying the population condition). The overall number of missing rows is reported by the
        second return value of `_load_track_v_raw_population()`
      - KeyError if there is no novelty_unique_postrelax row
      - ValueError if facet is not one of {"100","110","111"}
    """
    raw_population, _n_epa_raw_missing = _load_track_v_raw_population(gen_id, config)

    cells: dict[tuple[str, str, str], list[dict[str, Any]]] = {
        (facet, band, novelty): []
        for facet in TRACK_V_FACETS
        for band in TRACK_V_BANDS
        for novelty in TRACK_V_NOVELTIES
    }
    population: list[dict[str, Any]] = []
    for row in raw_population:
        band = epa_band(row["cond"])
        if band is None:
            continue  # outside the supported range -> removed from the population (not rounded to a default band; no silent fallback)
        novelty = "novel" if (row["novel"] and row["unique"]) else "healed"
        out_row = dict(row)
        out_row["band"] = band
        out_row["novelty"] = novelty
        population.append(out_row)
        cells[(row["facet"], band, novelty)].append(out_row)
    return population, cells


def rank_spacing_pick(rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Pick n rows from a cell at equally spaced ranks.

    Procedure:
      1. sort rows by (id, cond) in **string ascending order** (not numeric order; string comparison as specified)
      2. with N = len(rows), for i=0..n-1 take the row of rank floor((i + 0.5) * N / n)
      3. if N < n, return all of them (degenerate; not an error)
      4. if N == 0, return an empty list (disclosure of an empty cell; nothing is borrowed from other cells)
    """
    n_total = len(rows)
    if n_total == 0:
        return []
    sorted_rows = sorted(rows, key=lambda r: (str(r["id"]), str(r["cond"])))
    if n_total < n:
        return sorted_rows
    picks = []
    for i in range(n):
        idx = math.floor((i + 0.5) * n_total / n)
        picks.append(sorted_rows[idx])
    return picks


def rank_spacing_pick_descending_selfcheck(rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Throw-away check function only for the check of the side that must fail.

    Returns the extraction result when the in-cell sort of `rank_spacing_pick()` is **reversed to descending**.
    The result is for discarding (do not overwrite `track_v_assignment.csv`).
    If the selected set is identical to that of `rank_spacing_pick()` (stays at 20), the rank
    extraction is uncorrelated with the input = the check is broken.
    """
    n_total = len(rows)
    if n_total == 0:
        return []
    sorted_rows = sorted(rows, key=lambda r: (str(r["id"]), str(r["cond"])), reverse=True)
    if n_total < n:
        return sorted_rows
    picks = []
    for i in range(n):
        idx = math.floor((i + 0.5) * n_total / n)
        picks.append(sorted_rows[idx])
    return picks


# --- CLI (used by the array task script on the compute node) ---------------


def _cmd_count_ionic_steps(args: argparse.Namespace) -> int:
    print(count_ionic_steps(Path(args.oszicar)))
    return 0


def _cmd_write_task_done_marker(args: argparse.Namespace) -> int:
    relax_dir = Path(args.relax_dir)
    sp_dir = Path(args.sp_dir)
    relax_outcar = relax_dir / "OUTCAR"
    sp_outcar = sp_dir / "OUTCAR"
    reasons = []
    if not relax_outcar.exists():
        reasons.append("relax OUTCAR missing")
    elif parse_last_toten(relax_outcar) is None:
        reasons.append("relax OUTCAR TOTEN unparsable")
    if not sp_outcar.exists():
        reasons.append("sp OUTCAR missing")
    elif parse_last_toten(sp_outcar) is None:
        reasons.append("sp OUTCAR TOTEN unparsable")
    if reasons:
        print(f"[FAIL] task not ready for done marker: {'; '.join(reasons)}", file=sys.stderr)
        return 2

    sys.path.insert(0, str(PROJECT_ROOT / "10_evaluate" / "scripts"))
    import runner_guards_local as guards  # noqa: E402

    guards.write_done_marker(dir=str(sp_dir), glob="OUTCAR", min_count=1, marker="DFT_TASK_DONE")
    print("[PASS] DFT_TASK_DONE written")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dft_utils.py")
    sub = p.add_subparsers(dest="command", required=True)

    p_ci = sub.add_parser("count-ionic-steps", help="print ionic step count from OSZICAR")
    p_ci.add_argument("--oszicar", required=True)
    p_ci.set_defaults(func=_cmd_count_ionic_steps)

    p_wd = sub.add_parser("write-task-done-marker", help="write DFT_TASK_DONE if relax+sp OUTCAR are readable")
    p_wd.add_argument("--relax-dir", required=True)
    p_wd.add_argument("--sp-dir", required=True)
    p_wd.set_defaults(func=_cmd_write_task_done_marker)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
