"""POSCAR/CONTCAR (Direct, single element Pt, Selective dynamics): minimal reading and writing."""
from __future__ import annotations
import os
import numpy as np

# The management node uses ${NFS_MOUNT_LOCAL} and the nfsxx compute and login nodes use ${NFS_MOUNT_SERVER}; both see the same NFS
NFS = "${NFS_MOUNT_LOCAL}" if os.path.isdir("${NFS_MOUNT_LOCAL}") else "${NFS_MOUNT_SERVER}"
PAPER = NFS + "/${PROJECT_DIR}/pt-surface-model-for-paper"
RUN = NFS + "/${PROJECT_DIR}/fcc-surface/runs/20261110_pt110-3x3-1x3-reference"
SRC_DIR = PAPER + "/11_dft/output/gen-epasurf-s42-20260808/relax_trackg"


def read_vasp(path):
    lines = open(path).read().split("\n")
    scale = float(lines[1].split()[0])
    lat = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)]) * scale
    sym = lines[5].split()
    cnt = [int(x) for x in lines[6].split()]
    assert sym == ["Pt"] and len(cnt) == 1, (sym, cnt)
    n = cnt[0]
    i = 7
    sel = lines[i].strip().lower().startswith("s")
    if sel:
        i += 1
    assert lines[i].strip().lower().startswith("d"), "only Direct is supported"
    i += 1
    frac = np.zeros((n, 3))
    free = np.ones(n, dtype=bool)
    flags = []
    for k in range(n):
        t = lines[i + k].split()
        frac[k] = [float(x) for x in t[:3]]
        if sel:
            flags.append(t[3:6])
            free[k] = (t[3:6] != ["F", "F", "F"])
    if sel:  # anything other than F F F and T T T is unexpected
        assert all(f in (["F", "F", "F"], ["T", "T", "T"]) for f in flags)
    return {"lattice": lat, "frac": frac, "free": free, "n": n, "selective": sel}


def write_vasp(path, lattice, frac, free, comment="Pt"):
    out = [comment, "1.0"]
    for v in lattice:
        out.append("  %.16f  %.16f  %.16f" % tuple(v))
    out += ["Pt", str(len(frac)), "Selective dynamics", "Direct"]
    for f, fr in zip(frac, free):
        out.append("  %.16f  %.16f  %.16f   %s" % (f[0], f[1], f[2], "T   T   T" if fr else "F   F   F"))
    open(path, "w").write("\n".join(out) + "\n")


def min_dist(lattice, frac):
    """Nearest-neighbour interatomic distance including the periodic boundary (Å). It does not assume an orthogonal cell and is evaluated with the 27 neighbouring images (minimum image)."""
    frac = np.asarray(frac)
    best = 1e9
    sh = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    for s in sh:
        d = frac[:, None, :] - frac[None, :, :] + np.array(s)
        c = d @ lattice
        r = np.linalg.norm(c, axis=2)
        if s == (0, 0, 0):
            np.fill_diagonal(r, 1e9)
        best = min(best, r.min())
    return float(best)
