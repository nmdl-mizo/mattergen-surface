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

移植元: なし（新規、01_enumerate/scripts/enumerate_defects.py の出力仕様に依拠）
移植先: pt-surface-model-for-paper 02_dedup（Stage 2）

設計判断（implementer裁量、docs/design/04_stage2_dedup_multikey_v2.md §1.3の主案から変更）:
  設計図の主案は adsorption_sites.txt との PBC 最近接マッチングだったが、
  CIF自体に生成時のsite typeがコメントとして埋め込まれていることを確認したため、
  そちらを直接読む方式に変更した（100行以内の制約は変わらず満たすが、
  距離計算・キャッシュ・fractional/PBC変換が不要になり、より確実）。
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
            policy, design doc §1.2).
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
