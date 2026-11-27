"""e_common.py - shared components of the v3 evaluation. E3-E7 and the calibration/witness import the same implementation.

Contents: paths, constants, the formula of gamma, reading of the split CSVs, targets t_k, structure judgements (minimum distance, MASTER coordinate difference, tied groups) and the rule of match_split.
Adapted from (unchanged, import only): SRC/scripts/{p2_common,topology_key24}.py (placement signature), and the earlier recipe's {p1_gates,p1_s0b_calib}.py (reference statistics; used by e4_lib).
Works from either the compute-node view (${NFS_MOUNT_SERVER}) or the login-host view (${NFS_MOUNT_LOCAL}) (the one that exists is chosen). A bare python is not started on the login host (run the mace-mh env through SLURM).
"""
from __future__ import annotations

import ast
import csv
import io
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
csv.field_size_limit(sys.maxsize)

import numpy as np  # noqa: E402


def _nfs_root() -> str:
    for c in ("${PROJECT_ROOT}", "${PROJECT_ROOT}", "${PROJECT_ROOT}"):
        if os.path.isdir(c):
            return c
    raise SystemExit("FATAL: NFS root not found")


NFS = _nfs_root()
FS = f"{NFS}/fcc-surface"
V3 = f"{FS}/runs/20261001_bulkfix-v3-reflect"
SRC = f"{FS}/runs/20260929_bulkfix-p2-cell24"
def _ev_root() -> str:
    """EV is read from the environment variable V3R_EVAL_ROOT. Unset, empty or non-existent directory raises an exception (no fallback to a default)."""
    v = os.environ.get("V3R_EVAL_ROOT", "")
    if not v:
        raise RuntimeError("V3R_EVAL_ROOT is not set (no fallback to a default)")
    if not os.path.isdir(v):
        raise RuntimeError(f"V3R_EVAL_ROOT={v!r} is not an existing directory")
    return v


EV = _ev_root()
R1 = f"{FS}/runs/20260927_bulkfix-p1-pt"
P4 = f"{FS}/runs/20261001_bulkfix-p2-midhigh-traj"
WT = f"{NFS}/${MATTERGEN_MODEL2}"
for _p in (f"{SRC}/scripts", f"{R1}/scripts"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ARMS_L = ("L3", "L4")   # only L3 and L4 (the robustness evaluation uses L1-L4)
ARM_U = "U"
ARMS = ARMS_L + (ARM_U,)
K_OF = {"L3": 3, "L4": 4}
N_FIX = 32
N_PAIRS = 128          # number of L samples. U also has 128 here (the first 128 rows of n_seq.csv)
N_U = 128
HIT_A = 0.10           # §3-0 hit: |γ − t_k| ≤ 0.10
MIN_DIST_A = 2.0       # broken_pre (a) and broken_post
FIXED_DEV_TOL = 1e-3   # broken_pre (b) (A)
Z_TOL_A = 1e-5         # tolerance of broken_pre (c) (same as Z_TOL_A of gen_v3.py)
TIED_TOL_A = 1e-4      # tied: maximum difference of MASTER coordinates
AREA_TOL = 1e-4        # agreement of A (same as AREA_TOL of c3_aggregate)


def resolve(p: str) -> str:
    for c in (p, p.replace("${NFS_MOUNT_SERVER}", "${NFS_MOUNT_LOCAL}", 1), p.replace("${NFS_MOUNT_SERVER}", "${NFS_MOUNT_HOME}", 1)):
        if Path(c).exists():
            return c
    return p


def fatal(msg: str, rc: int = 2):
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(rc)


# ----------------------------------------------------------------------------------------------
# constants and the formula of gamma
# ----------------------------------------------------------------------------------------------
def load_consts() -> dict:
    c = json.loads(Path(f"{V3}/results/constants.json").read_text())
    if c.get("label_offset_key") != "gamma_top_asym":
        fatal(f"label_offset_key={c.get('label_offset_key')!r} is not gamma_top_asym")
    for k in ("MU", "A", "K_EV2J", "E_ASYM_CLEAN", "label_offset", "Z_LO_FRAC", "Z_HI_FRAC"):
        if k not in c:
            fatal(f"constants.json: key {k} is missing")
    return c


def gamma_abs(E: float, N: int, c: dict) -> float:
    """gamma = (E - N*MU)/A*K - (E_ASYM_CLEAN - 56*MU)/A*K + label_offset (float64)."""
    MU, A, K = float(c["MU"]), float(c["A"]), float(c["K_EV2J"])
    return (E - N * MU) / A * K - (float(c["E_ASYM_CLEAN"]) - 56 * MU) / A * K + float(c["label_offset"])


def energy_from_gamma(g: float, N: int, c: dict) -> float:
    """Inverse of gamma_abs (only for creating synthetic input)."""
    MU, A, K = float(c["MU"]), float(c["A"]), float(c["K_EV2J"])
    return (g - float(c["label_offset"])) * A / K + (float(c["E_ASYM_CLEAN"]) - 56 * MU) + N * MU


# ----------------------------------------------------------------------------------------------
# split CSV (new train/val/test; V3/data/csv_top)
# ----------------------------------------------------------------------------------------------
def read_split(split: str) -> list[dict]:
    """Rows: material_id, gamma, N, roles (np.int), cif (CIF text of the relaxed structure)."""
    out = []
    with open(resolve(f"{V3}/data/csv_top/{split}.csv"), newline="") as f:
        for r in csv.DictReader(f):
            roles = np.asarray(ast.literal_eval(r["surface_role"]), dtype=int)
            out.append(dict(material_id=r["material_id"], gamma=float(r["surface_energy_J_m2"]), N=len(roles), roles=roles,
                            cif=r["cif"], split=split))
    return out


def compute_targets(train_gamma) -> dict:
    """t_1=q10, t_2=q50, t_4=q90, t_3=(t_2+t_4)/2 (numpy.quantile default)."""
    g = np.asarray(train_gamma, dtype=float)
    t1, t2, t4 = (float(x) for x in np.quantile(g, [0.10, 0.50, 0.90]))
    return {1: t1, 2: t2, 3: (t2 + t4) / 2.0, 4: t4}


def load_targets() -> dict:
    j = json.loads(Path(f"{EV}/results/targets.json").read_text())
    return {k: float(j[f"t_{k}"]) for k in (1, 2, 3, 4)}


def in_range_table(by_n: dict, t: dict) -> dict:
    """(N, k) -> whether t_k falls within [min, max] of the same N in the new train set (same rule as in_range_mask of the earlier recipe)."""
    return {(int(n), k): bool(np.min(v) <= t[k] <= np.max(v)) for n, v in by_n.items() for k in (1, 2, 3, 4)}


# ----------------------------------------------------------------------------------------------
# structure judgements
# ----------------------------------------------------------------------------------------------
def min_dist_mic(atoms) -> float:
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def master_frac_and_cell(atoms, master_idx):
    """Fractional coordinates of the MASTER atoms (not wrapped) and the diagonal of the cell (an orthogonal cell is required)."""
    cell = np.asarray(atoms.cell.array, dtype=float)
    if np.abs(cell - np.diag(np.diag(cell))).max() > 1e-6:
        raise ValueError("only orthogonal cells are supported")
    return np.asarray(atoms.get_scaled_positions(wrap=False), dtype=float)[master_idx], np.diag(cell).copy()


def max_master_diff(fa: np.ndarray, fb: np.ndarray, cell_diag: np.ndarray) -> float:
    """tied: maximum difference (A) of the MASTER coordinates of two structures (same atom order). xy uses the minimum image, z is non-periodic. Maximum of the 3D distance over atoms."""
    if fa.shape != fb.shape:
        return float("inf")
    d = fa - fb
    d[:, :2] -= np.round(d[:, :2])
    return float(np.linalg.norm(d * cell_diag[None, :], axis=1).max())


def assign_tied_groups(master_list: list, cell_diag, tol: float = TIED_TOL_A) -> list[int]:
    """Samples within one pair (master_list: MASTER fractional coordinates of each sample; None is missing) -> group ids (list).
    The group id of each sample = the index of "the first earlier sample that agrees with it within tol" (its own index if none). Missing = -1.
    Identity of structures is judged by coordinates (not by gamma)."""
    gid: list[int] = []
    for j, mj in enumerate(master_list):
        if mj is None:
            gid.append(-1)
            continue
        rep = j
        for i in range(j):
            if gid[i] == i and master_list[i] is not None and max_master_diff(mj, master_list[i], cell_diag) < tol:
                rep = i
                break
        gid.append(rep)
    return gid


# ----------------------------------------------------------------------------------------------
# match_split (classified by the rule; no hand-kept table)
# ----------------------------------------------------------------------------------------------
def classify_match(n_unmatched, key: str, key_sets: dict, enum_set: set) -> str:
    """Rows with broken_post are set to an empty string by the caller. Priority: unassignable -> multi_split -> train -> val -> test -> enum_other -> novel."""
    if n_unmatched is None or int(n_unmatched) > 0:
        return "unassignable"
    mem = [s for s in ("train", "val", "test") if key in key_sets[s]]
    if len(mem) >= 2:
        return "multi_split"
    if len(mem) == 1:
        return mem[0]
    if key in enum_set:
        return "enum_other"
    return "novel"


def load_ref_tables():
    """Reference tables of EV/results -> (key_sets{split: set}, enum_set, attractor_keys:set, split_keys DataFrame). The sets are built only from rows with n_unmatched=0."""
    import pandas as pd

    sk = pd.read_csv(f"{EV}/results/split_keys.csv", keep_default_na=False)
    key_sets = {s: set(sk.loc[(sk["split"] == s) & (sk["n_unmatched"] == 0), "key_post"]) for s in ("train", "val", "test")}
    ek = pd.read_csv(f"{EV}/results/enum_keys_post.csv", keep_default_na=False)
    enum_set = set(ek.loc[ek["n_unmatched"] == 0, "key_post"])
    at = pd.read_csv(f"{EV}/results/attractors_v3.csv", keep_default_na=False)
    att_keys = set(at.loc[at["n_unmatched"] == 0, "key_post"])
    return key_sets, enum_set, att_keys, sk


def make_site_model():
    """Same procedure as SRC/scripts/a4_build.py:219-225 (relaxed clean-slab structure + ad_z of topology_meta.json)."""
    from ase.io import read

    import p2_common as pc
    import topology_key24 as tk

    rows_all = pc.read_all_summary_rows(f"{SRC}/relax/out_asym")
    E_clean, A_ref, crow = tk.load_clean(rows_all)
    clean_atoms = read(pc.resolve(crow["relaxed_cif"]))
    meta = json.loads(Path(resolve(f"{SRC}/results/topology_meta.json")).read_text())
    model = tk.SiteModel(clean_atoms, pc.NX, pc.NY, ad_z=meta["ad_z"])
    return model, rows_all, crow


def read_cif_text(text: str):
    from ase.io import read

    return read(io.StringIO(text), format="cif")
