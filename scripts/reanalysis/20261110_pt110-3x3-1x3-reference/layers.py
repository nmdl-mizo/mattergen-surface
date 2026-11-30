"""Decomposition into layers and rows (spec126 Step 0-1 / Step 1-1). Used in common by the check of Step 0 and the occupancy table of Step 1.

Rules:
  - layers: Cut z (Cartesian; the cell has its z axis orthogonal) by single linkage (a new layer starts where the neighbour difference > boundary).
  - adsorbate layers: Atoms with z >= z_top_nominal + ad_gap(=1.0 Å). z_top_nominal is the mean z of the top layer of the clean_110 CONTCAR.
            Adsorbed atoms are also divided into layers with the same boundary (from the bottom ad1, ad2, ...).
  - top 2 layers: Among the atoms without the adsorbate layers, the 2 uppermost layers in z are, in order, top, second.
  - rows: Fractional coordinate x along the a direction [001]. Of the reference positions of each layer (top layer of clean_110 = even parity, second layer = odd parity),
        the closest in periodic distance is assigned. Adsorbate layers continue the stacking (ABAB): ad1 has odd and ad2 has even parity.
        Rows 0,1,2 are the reference positions x in the order of [0,1) in ascending order.
"""
from __future__ import annotations

import numpy as np

AD_GAP = 1.0  # Å
BOUNDARY_DEFAULT = 0.7  # Å (half of the interlayer distance of clean_110, ≈1.4 Å)


def _cluster(zs: np.ndarray, boundary: float) -> list[np.ndarray]:
    """Return the indices of zs for each layer obtained by sorting and cutting where the neighbour difference > boundary (bottom to top)."""
    if len(zs) == 0:
        return []
    o = np.argsort(zs)
    groups, cur = [], [o[0]]
    for a, b in zip(o[:-1], o[1:]):
        if zs[b] - zs[a] > boundary:
            groups.append(np.array(cur))
            cur = [b]
        else:
            cur.append(b)
    groups.append(np.array(cur))
    return groups


def _zcart(s: dict) -> np.ndarray:
    lat = s["lattice"]
    assert abs(lat[2, 0]) < 1e-9 and abs(lat[2, 1]) < 1e-9 and abs(lat[0, 2]) < 1e-9 and abs(lat[1, 2]) < 1e-9, \
        "the z axis of the cell is not orthogonal"
    return s["frac"][:, 2] * lat[2, 2]


def _wrap_x(x):
    return np.asarray(x) % 1.0


def clean_reference(clean: dict, boundary: float = BOUNDARY_DEFAULT) -> dict:
    """reference of clean_110: Nominal z of the top layer and the row reference positions x of even/odd parity."""
    z = _zcart(clean)
    groups = _cluster(z, boundary)
    top, second = groups[-1], groups[-2]
    def refs(idx):
        xs = np.round(_wrap_x(clean["frac"][idx, 0]), 3) % 1.0  # 1.0 -> 0.0
        u = sorted(set(float(v) for v in xs))
        return u
    return {
        "z_top_nominal": float(z[top].mean()),
        "z_second_nominal": float(z[second].mean()),
        "refs": {0: refs(top), 1: refs(second)},  # parity -> reference x in ascending order
    }


def decompose(s: dict, ref: dict, boundary: float = BOUNDARY_DEFAULT, ad_gap: float = AD_GAP) -> dict:
    """Occupancy of the top 2 layers + adsorbate layers of s. Return value {'layers': [{name, parity, idx, z_mean, occ[3], max_dx}], 'ad_threshold': ...}"""
    z = _zcart(s)
    thr = ref["z_top_nominal"] + ad_gap
    ad_mask = z >= thr
    ad_idx = np.where(ad_mask)[0]
    body_idx = np.where(~ad_mask)[0]
    body_groups = [body_idx[g] for g in _cluster(z[body_idx], boundary)]
    if len(body_groups) < 2:
        raise ValueError("fewer than 2 layers without the adsorbate layers")
    layers_def = []  # (name, parity, idx)
    layers_def.append(("top", 0, body_groups[-1]))
    layers_def.append(("second", 1, body_groups[-2]))
    ad_groups = [ad_idx[g] for g in _cluster(z[ad_idx], boundary)]
    for k, g in enumerate(ad_groups, start=1):
        layers_def.append((f"ad{k}", k % 2, g))
    out = []
    for name, par, idx in layers_def:
        refx = np.array(ref["refs"][par])
        x = s["frac"][idx, 0]
        d = ((x[:, None] - refx[None, :] + 0.5) % 1.0) - 0.5  # periodic distance
        col = np.abs(d).argmin(axis=1)
        maxdx = float(np.abs(d)[np.arange(len(idx)), col].max())
        occ = [int((col == c).sum()) for c in range(3)]
        out.append({"name": name, "parity": par, "n": int(len(idx)), "z_mean": float(z[idx].mean()),
                    "occ": occ, "max_dx": maxdx, "idx": [int(i) for i in idx]})
    # the display order is from the top: adN ... ad1, top, second
    order = sorted(out, key=lambda r: -r["z_mean"])
    return {"layers": order, "ad_threshold_A": float(thr), "boundary_A": boundary,
            "n_body_layers_found": len(body_groups)}


def table_of(dec: dict) -> list[tuple[str, tuple[int, int, int]]]:
    return [(L["name"], tuple(L["occ"])) for L in dec["layers"]]
