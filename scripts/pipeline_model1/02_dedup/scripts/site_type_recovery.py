"""Adatom site type recovery for Multi-key fingerprint (Stage 2 dedup).

Stage 1 (`01_enumerate/scripts/enumerate_defects.py::write_cif_with_adsorbate`)
annotates each adatom line in the per-structure CIF with an inline comment
recording its adsorption site type, e.g.:

    Pt  Pt_ads_1  1  0.555556  0.777778  0.719936  1.0  # HOLLOW SITE
    Pt  Pt_ads_2  1  0.000000  0.833333  0.723798  1.0  # BRIDGE SITE

This is a *direct* readout of the ground-truth site type assigned at
enumeration time (not a geometric re-derivation from
`Pt_{facet}_3x3x1_adsorption_sites.txt`, which the design doc's "main
approach" proposed as a fallback path via nearest-site PBC distance).
Reading the inline comment is exact (no distance-threshold ambiguity) and
needs no facet/mode-keyed cache, so this module implements only that path.

Ported from: none (new; relies on the output format of 01_enumerate/scripts/enumerate_defects.py)
Ported to: the fragment-cell model pipeline, stage 02_dedup

Design decision (changed from the main plan of the design document):
  The main plan was PBC nearest-site matching against adsorption_sites.txt,
  but the CIF itself carries the site type assigned at generation time as a
  comment, so the comment is read directly (the 100-line limit is still met;
  no distance, cache or fractional/PBC conversion is needed, so it is more reliable).
"""
from __future__ import annotations

import re
from pathlib import Path

_ADATOM_LINE_RE = re.compile(
    r"^\s*\S+\s+Pt_ads_\d+\s+\d+\s+\S+\s+\S+\s+\S+\s+\S+\s*#\s*(\w+)\s+SITE\s*$"
)


def recover_site_types(cif_path: str | Path) -> tuple[str, ...]:
    """Return the sorted tuple of adatom site types found in a CIF file.

    Reads the raw CIF text (not via ase/pymatgen, which drop trailing
    comments) and extracts the `# <TYPE> SITE` annotation on every
    `Pt_ads_N` atom line. Structures with no adatoms (n_ad=0) yield an
    empty tuple.

    Args:
        cif_path: path to a Stage 1 per-structure CIF.

    Returns:
        Sorted tuple of lowercase site type strings, e.g. ("bridge", "hollow").

    Raises:
        ValueError: if a `Pt_ads_N` line is present but has no parseable
            `# <TYPE> SITE` comment (should never happen for Stage 1
            output; treated as a hard failure per join-failure-intolerance
            policy, design document).
    """
    path = Path(cif_path)
    types: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "Pt_ads_" not in line:
                continue
            m = _ADATOM_LINE_RE.match(line)
            if not m:
                raise ValueError(
                    f"Pt_ads_ line without parseable site-type comment in {path}: {line!r}"
                )
            types.append(m.group(1).lower())
    return tuple(sorted(types))
