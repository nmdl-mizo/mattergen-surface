#!/usr/bin/env python
"""Generalization of the configuration signature (topology key) to (nx, ny). spec65 §3-3 A-3.

Generalized from a copy of DG/scripts/topology_key.py (only for 2x3. The DG side is not changed).
Signature = (set of vacant ideal sites, set of occupied adsorption sites), made canonical under the symmetry group of the surface (order 4·nx·ny).
  ideal sites  : MASTER of the template (the upper 3 layers excluding the lowest nfix atoms in z = 3·nx·ny atoms). xy is snapped to the integer lattice
                (xi/NXU, yi/NYU) (NXU=2nx, NYU=2ny).
  adsorption sites  : nx·ny each of hol/xbr/ybr/top above the top layer. The position is (xi parity, yi parity)
                hol=(odd,odd) xbr=(odd,even) ybr=(even,odd) top=(even,even). The height is z_rel relative to the top surface of the FIXED part.
  assignment        : Each MASTER atom is assigned to the site with the smallest 3D distance (xy minimum image + z_rel) among all sites.
                A distance > tol (default 0.6 Å) cannot be assigned (counted in n_unmatched).
  symmetry group      : In-plane translation (x: in steps of 1/nx, y: in steps of 1/ny) x mirror (x->-x, y->-y) = 4·nx·ny. All operations as site permutations
                are generated, and the closure, the order and the agreement with direct enumeration are checked.
(nx, ny) = (2, 3) reproduces the behavior of the DG version (NFIX=24, AD z_rel=5.30/5.50/6.08/6.45) (AC-A10).
For any other (nx, ny), ad_z must be given explicitly (silent fallback is prohibited, C1).

Subcommands:
  selftest   AC-A10 (2x3 regression) and AC-A11 (2x4 self-check). The log goes to --log.
  meta       find the z_rel of AD from the relaxed enumerated structures -> topology_meta.json
  key2gamma  table of the key of the enumerated CIFs and γ_rel after relaxation -> key2gamma.csv
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.io import read  # noqa: E402

import p2_common as pc  # noqa: E402

TOL = 0.6
KINDS = ("hol", "xbr", "ybr", "top")
PARITY = {"hol": (1, 1), "xbr": (1, 0), "ybr": (0, 1), "top": (0, 0)}  # (xi%2, yi%2)
KIND_OF_PARITY = {v: k for k, v in PARITY.items()}
DG_AD_Z_23 = {"hol": 5.30, "xbr": 5.50, "ybr": 6.08, "top": 6.45}  # DG/scripts/topology_key.py:24-29


class SiteModel:
    def __init__(self, template, nx, ny, ad_z=None, tol=TOL, nfix=None, gens=None):
        self.nx, self.ny = int(nx), int(ny)
        self.NXU, self.NYU = 2 * self.nx, 2 * self.ny
        self.nfix = 4 * self.nx * self.ny if nfix is None else int(nfix)
        self.tol = tol
        if ad_z is None:
            if (self.nx, self.ny) == (2, 3):
                ad_z = dict(DG_AD_Z_23)
            else:
                raise ValueError(f"ad_z is required ((nx,ny)=({nx},{ny}). The default exists only for (2,3) (the DG values). C1)")
        if set(ad_z) != set(KINDS):
            raise ValueError(f"the keys of ad_z are not {KINDS}: {sorted(ad_z)}")
        self.ad_z = {k: float(ad_z[k]) for k in KINDS}
        a = read(template) if isinstance(template, (str, Path)) else template
        n_ideal = 3 * self.nx * self.ny
        o = np.argsort(a.positions[:, 2], kind="stable")
        zf = a.positions[o[: self.nfix], 2].max()
        m = o[self.nfix:]
        assert len(m) == n_ideal, (len(m), n_ideal)
        sp = a.get_scaled_positions(wrap=True)[m]
        zr = a.positions[m, 2] - zf
        idx_sorted = np.argsort(zr)
        layer_of = np.zeros(len(zr), int)
        li = 0
        for n_, i_ in enumerate(idx_sorted):
            if n_ > 0 and zr[i_] - zr[idx_sorted[n_ - 1]] > 0.5:
                li += 1
            layer_of[i_] = li
        centers = [float(zr[layer_of == k].mean()) for k in range(li + 1)]
        assert len(centers) == 3, centers
        self.layer_z = centers
        self.template_cell = np.array(a.cell)
        ideal = {}
        for i in range(n_ideal):
            xi_f, yi_f = sp[i, 0] * self.NXU, sp[i, 1] * self.NYU
            xi, yi = int(round(xi_f)) % self.NXU, int(round(yi_f)) % self.NYU
            assert abs(xi_f - round(xi_f)) < 0.05 and abs(yi_f - round(yi_f)) < 0.05
            ideal[(f"L{layer_of[i] + 1}", xi, yi)] = 1
        assert len(ideal) == n_ideal, (len(ideal), n_ideal)
        self.sites = []  # (label, xi, yi, z)
        for name in ("L1", "L2", "L3"):
            zc = centers[int(name[1]) - 1]
            for (nm, xi, yi) in sorted(k for k in ideal if k[0] == name):
                self.sites.append((nm, xi, yi, zc))
        self.n_ideal = len(self.sites)
        assert self.n_ideal == n_ideal
        for kind in KINDS:
            px, py = PARITY[kind]
            xs = [x for x in range(self.NXU) if x % 2 == px]
            ys = [y for y in range(self.NYU) if y % 2 == py]
            for xi in xs:
                for yi in ys:
                    self.sites.append((kind, xi, yi, self.ad_z[kind]))
        assert len(self.sites) == n_ideal + 4 * self.nx * self.ny
        self.index = {(s[0], s[1], s[2]): i for i, s in enumerate(self.sites)}
        self.site_xy = np.array([[s[1] / self.NXU, s[2] / self.NYU] for s in self.sites])
        self.site_z = np.array([s[3] for s in self.sites])
        self.names = [f"{s[0]}x{s[1]}y{s[2]}" for s in self.sites]
        self.kind_of = [s[0] for s in self.sites]
        self._build_group(gens)

    def _perm_of(self, mx, my, tx, ty):
        p = []
        for (nm, xi, yi, _z) in self.sites:
            key = (nm, (mx * xi + tx) % self.NXU, (my * yi + ty) % self.NYU)
            if key not in self.index:
                raise AssertionError(f"operation {(mx, my, tx, ty)} maps {nm}{xi},{yi} to outside the site set")
            p.append(self.index[key])
        return tuple(p)

    def op_specs(self):
        """All operations of the group enumerated directly (mx, my, tx, ty) (tx, ty are in units of 1/NXU and 1/NYU)."""
        return [(mx, my, tx, ty) for mx in (1, -1) for my in (1, -1)
                for tx in range(0, self.NXU, 2) for ty in range(0, self.NYU, 2)]

    def _build_group(self, gens=None):
        if gens is None:
            gens = [(1, 1, 2, 0), (1, 1, 0, 2), (-1, 1, 0, 0), (1, -1, 0, 0)]
        gens = [self._perm_of(*g) for g in gens]
        ident = tuple(range(len(self.sites)))
        group = {ident}
        frontier = [ident]
        while frontier:
            new = []
            for g in frontier:
                for h in gens:
                    c = tuple(h[g[i]] for i in range(len(g)))  # h∘g
                    if c not in group:
                        group.add(c)
                        new.append(c)
            frontier = new
        direct = {self._perm_of(*s) for s in self.op_specs()}
        self.group_order = len(group)
        self.expected_order = 4 * self.nx * self.ny
        self.group_closed_matches_direct = (group == direct)
        self.perms = np.array(sorted(group))
        self.vac_perms = self.perms[:, : self.n_ideal]

    # ---------------- assignment ----------------
    def assign(self, atoms, tol=None):
        tol = self.tol if tol is None else tol
        z = atoms.positions[:, 2]
        order = np.argsort(z, kind="stable")
        zref = z[order[: self.nfix]].max()
        m = order[self.nfix:]
        sp = atoms.get_scaled_positions(wrap=True)[m, :2]
        zr = z[m] - zref
        cell = np.array(atoms.cell)
        d = sp[:, None, :] - self.site_xy[None, :, :]
        d -= np.round(d)
        cart = d @ cell[:2, :2]
        dz = zr[:, None] - self.site_z[None, :]
        dist = np.sqrt((cart ** 2).sum(-1) + dz ** 2)
        j = dist.argmin(1)
        dmin = dist[np.arange(len(m)), j]
        ok = dmin <= tol
        occ = np.bincount(j[ok], minlength=len(self.sites))
        vac = np.where(occ[: self.n_ideal] == 0)[0]
        ad = self.n_ideal + np.where(occ[self.n_ideal:] > 0)[0]
        key = self.canonical(vac, ad)
        nl = [int(sum(1 for v in vac if self.sites[v][0] == f"L{k}")) for k in (1, 2, 3)]
        ak = {kd: int(sum(1 for a_ in ad if self.kind_of[a_] == kd)) for kd in KINDS}
        coarse = "v%d%d%d|h%dx%dy%dt%d" % (nl[0], nl[1], nl[2], ak["hol"], ak["xbr"], ak["ybr"], ak["top"])
        return dict(key=key, coarse=coarse, n_atoms_master=len(m), n_unmatched=int((~ok).sum()),
                    n_multi=int(np.maximum(occ - 1, 0).sum()), n_vac=int(len(vac)), n_ad=int(len(ad)),
                    site=j, dist=dmin, ok=ok, zr=zr, occ=occ)

    def canonical(self, vac, ad):
        vac = list(vac)
        ad = list(ad)
        best = None
        for p in self.perms:
            img = (tuple(sorted(int(p[i]) for i in vac)), tuple(sorted(int(p[i]) for i in ad)))
            if best is None or img < best:
                best = img
        return self.render(best)

    def render(self, img):
        v = ",".join(self.names[i] for i in img[0]) or "-"
        a = ",".join(self.names[i] for i in img[1]) or "-"
        return f"V[{v}]|A[{a}]"

    # ---------------- physical symmetry operations ----------------
    def physical_ops(self):
        return [(mx, my, tx, ty) for mx in (1, -1) for my in (1, -1)
                for tx in [i / self.nx for i in range(self.nx)]
                for ty in [j / self.ny for j in range(self.ny)]]

    @staticmethod
    def apply_op(atoms, op):
        mx, my, tx, ty = op
        sp = atoms.get_scaled_positions(wrap=False)
        new = sp.copy()
        new[:, 0] = mx * sp[:, 0] + tx
        new[:, 1] = my * sp[:, 1] + ty
        b = atoms.copy()
        b.set_scaled_positions(new)
        return b

    def kind_at(self, fx, fy):
        """Fractional coordinates (fx, fy) of a lattice point -> kind of adsorption. None if it is off the lattice point."""
        xi_f, yi_f = fx * self.NXU, fy * self.NYU
        if abs(xi_f - round(xi_f)) > 0.05 or abs(yi_f - round(yi_f)) > 0.05:
            return None
        return KIND_OF_PARITY[(int(round(xi_f)) % 2, int(round(yi_f)) % 2)]


# =====================================================================================
# z_rel of AD (from the enumerated structures)
# =====================================================================================
def adatom_indices(model: SiteModel, atoms):
    """MASTER atoms higher than the ideal top layer (layer_z[2]) by 0.5 Å or more = adsorbed atoms (for structures right after enumeration)."""
    z = atoms.positions[:, 2]
    o = np.argsort(z, kind="stable")
    zf = z[o[: model.nfix]].max()
    return [int(i) for i in o[model.nfix:] if z[i] - zf > model.layer_z[2] + 0.5], zf


def enum_ad_z(enum_list_csv: str, model_template_cif: str, nx: int, ny: int) -> dict:
    """From the single-adsorbate-atom structures right after enumeration (unrelaxed) (k_vac=0, k_ad=1), find z_rel for each kind.

    For the site model of AC-A11 (the enumerated CIFs place atoms only on ideal sites). It is different from the height after relaxation.
    """
    rows = pc.read_csv_rows(enum_list_csv)
    tmp = SiteModel(model_template_cif, nx, ny, ad_z={k: 5.0 for k in KINDS})
    zs = {k: [] for k in KINDS}
    for r in rows:
        if int(r["k_vac"]) != 0 or int(r["k_ad"]) != 1:
            continue
        a = read(pc.resolve(r["file"]))
        idx, zf = adatom_indices(tmp, a)
        assert len(idx) == 1, (r["file"], idx)
        i = idx[0]
        fx, fy = a.get_scaled_positions(wrap=True)[i, :2]
        kd = tmp.kind_at(fx, fy)
        assert kd is not None, (r["file"], fx, fy)
        zs[kd].append(float(a.positions[i, 2] - zf))
    out = {}
    for k in KINDS:
        assert len(zs[k]) >= 1, f"the enumeration with k_ad=1 has no type {k}"
        assert max(zs[k]) - min(zs[k]) < 1e-3, (k, zs[k])
        out[k] = round(float(np.median(zs[k])), 4)
    return out


# =====================================================================================
# meta: z_rel of AD from the relaxed enumerated structures (the design document §3-3 A-3)
# =====================================================================================
def cmd_meta(args):
    rows = pc.read_all_summary_rows(args.relax_root)
    clean = pc.find_clean_rows(rows)
    if len(clean) != 1:
        sys.exit(f"FATAL: the number of converged clean slabs is not 1: {len(clean)}")
    clean_atoms = read(pc.resolve(clean[0]["relaxed_cif"]))
    model = SiteModel(clean_atoms, args.nx, args.ny, ad_z={k: 5.0 for k in KINDS})  # not used for the assignment
    zs = {k: [] for k in KINDS}
    n_struct = n_conv = n_skip_moved = n_bad_count = 0
    for r in rows:
        if not pc.is_converged(r):
            continue
        n_conv += 1
        src = pc.resolve(r["src"])
        kv, ka = pc.parse_kvac_kad(Path(src).name)
        if ka < 1:
            continue
        n_struct += 1
        a0 = read(src)
        idx, _zf0 = adatom_indices(model, a0)
        if len(idx) != ka:
            n_bad_count += 1
            continue
        a1 = read(pc.resolve(r["relaxed_cif"]))
        assert len(a0) == len(a1), (src, len(a0), len(a1))
        z1 = a1.positions[:, 2]
        zf1 = z1[np.argsort(z1, kind="stable")[: model.nfix]].max()
        sp0 = a0.get_scaled_positions(wrap=True)[:, :2]
        for i in idx:
            kd = model.kind_at(*sp0[i])
            assert kd is not None
            # Is it the same atom before and after relaxation? (minimum-image distance in xy < 1.0 Å)
            d = a1.get_scaled_positions(wrap=True)[i, :2] - sp0[i]
            d -= np.round(d)
            dxy = float(np.linalg.norm(d @ np.array(a1.cell)[:2, :2]))
            if dxy > 1.0:
                n_skip_moved += 1
                continue
            zs[kd].append(float(z1[i] - zf1))
    ad_z, stats = {}, {}
    for k in KINDS:
        v = np.asarray(zs[k])
        if len(v) == 0:
            sys.exit(f"FATAL: 0 adsorbed atoms of type {k} (z_rel cannot be found)")
        ad_z[k] = round(float(np.median(v)), 2)
        stats[k] = dict(n=int(len(v)), median=float(np.median(v)), min=float(v.min()), max=float(v.max()),
                        q10=float(np.quantile(v, 0.1)), q90=float(np.quantile(v, 0.9)))
    meta = dict(nx=args.nx, ny=args.ny, tol=TOL, nfix=model.nfix, ad_z=ad_z, stats=stats,
                layer_z_clean_relaxed=model.layer_z, n_converged_rows=n_conv, n_structs_with_adatoms=n_struct,
                n_skip_adatom_count_mismatch=n_bad_count, n_skip_adatom_moved_gt_1A=n_skip_moved,
                method="In the structure right after enumeration, adsorbed atoms (MASTER atoms higher than the top layer layer_z[2] by 0.5 Å or more) are identified, and from the xy lattice point's"
                       "parity the kind is decided; the median of z_rel of the same atom after relaxation (relative to the FIXED top surface after relaxation) is rounded to 0.01 Å",
                clean_template=clean[0]["relaxed_cif"], relax_root=args.relax_root)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(meta, indent=1, ensure_ascii=False))
    print("META_DONE")


# =====================================================================================
# key2gamma
# =====================================================================================
def load_clean(rows):
    clean = pc.find_clean_rows(rows)
    if len(clean) != 1:
        sys.exit(f"FATAL: the number of converged clean slabs is not 1: {len(clean)}")
    ca = read(pc.resolve(clean[0]["relaxed_cif"]))
    return float(clean[0]["energy_eV"]), pc.compute_area(ca), clean[0]


def cmd_key2gamma(args):
    rows = pc.read_all_summary_rows(args.relax_root)
    E_clean, A_ref, crow = load_clean(rows)
    by_src = {}
    for r in rows:
        k = pc.norm_path(r["src"])
        if k in by_src:
            sys.exit(f"FATAL: the summary has several entries with the same src (name collision): {k}")
        by_src[k] = r
    enum_rows = pc.read_csv_rows(args.enum_list)
    clean_enum = [r for r in enum_rows if pc.CLEAN_TAG in Path(r["file"]).name]
    assert len(clean_enum) == 1
    m_enum = SiteModel(pc.resolve(clean_enum[0]["file"]), args.nx, args.ny,
                       ad_z=enum_ad_z(args.enum_list, pc.resolve(clean_enum[0]["file"]), args.nx, args.ny))
    meta = json.load(open(args.meta))
    m_prod = SiteModel(pc.resolve(crow["relaxed_cif"]), args.nx, args.ny, ad_z=meta["ad_z"])
    assert m_enum.names == m_prod.names, "the site labels of the enumeration model and the production model do not agree"
    out, n_missing, n_unm = [], 0, 0
    for r in enum_rows:
        f = pc.norm_path(r["file"])
        a = read(pc.resolve(r["file"]))
        res = m_enum.assign(a)
        n_unm += int(res["n_unmatched"] > 0)
        s = by_src.get(f)
        g, conv = "", "missing"
        if s is not None:
            conv = s["converged"]
            if pc.is_converged(s):
                if abs(pc.compute_area(a) - A_ref) > 1e-4:
                    sys.exit(f"FATAL: the area differs from that of the clean slab by more than 1e-4 Å^2: {f}")
                g = f"{pc.gamma_rel(float(s['energy_eV']), len(a), E_clean, A_ref):.10f}"
        else:
            n_missing += 1
        out.append(dict(key=res["key"], material_id=pc.material_id_from_src(f), k_vac=int(r["k_vac"]),
                        k_ad=int(r["k_ad"]), N=int(r["N"]), gamma_rel_post=g, converged=conv))
    if n_missing and not args.allow_missing:
        sys.exit(f"FATAL: {n_missing} enumerated structures are not in the relaxation summary (--allow-missing is only for dry runs)")
    df = pd.DataFrame(out, columns=["key", "material_id", "k_vac", "k_ad", "N", "gamma_rel_post", "converged"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"key2gamma: rows={len(df)} distinct_key={df['key'].nunique()} n_unmatched>0={n_unm} missing={n_missing} "
          f"converged_True={int((df['converged'] == 'True').sum())} E_clean={E_clean} A_ref={A_ref}")
    print("KEY2GAMMA_DONE")


# =====================================================================================
# selftest (AC-A10 / AC-A11)
# =====================================================================================
class Log:
    def __init__(self):
        self.lines = []

    def __call__(self, s=""):
        print(s, flush=True)
        self.lines.append(s)


def _cmp_keys(model, atoms_list, ref_rows, fields):
    """ref_rows: list of dict (key/coarse/n_unmatched/n_multi/n_vac/n_ad). Returns the number of mismatches."""
    bad = 0
    for a, ref in zip(atoms_list, ref_rows):
        r = model.assign(a)
        for f in fields:
            if str(r[f]) != str(ref[f]):
                bad += 1
                break
    return bad


def ac_a10(w) -> bool:
    w("=" * 70)
    w("AC-A10: Regression of the signature (nx=2, ny=3). All entries are compared with the output of DG/scripts/topology_key.py (DG/results/topology_*.csv)")
    sm = SiteModel(f"{pc.R1}/templates/N42.cif", 2, 3)
    w(f"model: nfix={sm.nfix} sites={len(sm.sites)} (ideal {sm.n_ideal}) group order={sm.group_order} (expected {sm.expected_order})"
      f" closure = agrees with direct enumeration: {sm.group_closed_matches_direct}  ad_z={sm.ad_z}")
    w(f"layer z_rel = {[round(x, 3) for x in sm.layer_z]}")
    ok = (sm.group_order == 24 and sm.group_closed_matches_direct)
    # --- train/val (rows of DG/results/topology_ref.csv with source=train/val. A CSV with a key column) ---
    ref = pd.read_csv(f"{pc.DG}/results/topology_ref.csv")
    ref = ref[ref["source"].isin(["train", "val"])].set_index(["source", "id"])
    atoms_tv, refs_tv = [], []
    for split in ("train", "val"):
        df = pd.read_csv(f"{pc.R1}/data/csv/{split}.csv")
        for _, r in df.iterrows():
            atoms_tv.append(read(io.StringIO(r["cif"]), format="cif"))
            refs_tv.append(ref.loc[(split, r["material_id"])].to_dict())
    fields_tv = ["key", "coarse", "n_unmatched", "n_multi"]
    bad_tv = _cmp_keys(sm, atoms_tv, refs_tv, fields_tv)
    w(f"[train+val] compared {len(atoms_tv)} (key of DG/results/topology_ref.csv,coarse,n_unmatched,n_multi): mismatches {bad_tv}")
    # --- generated structures pre/post (DG/results/topology_samples.csv) ---
    s = pd.read_csv(f"{pc.R1}/results/p1_samples.csv")
    s = s[s["cond"].isin(["k1", "k2", "k3", "unc"])].copy().reset_index(drop=True)
    ts = pd.read_csv(f"{pc.DG}/results/topology_samples.csv")
    assert len(ts) == len(s)
    for c in ("seed", "cond", "idx", "gen_stem"):
        assert (ts[c].astype(str).values == s[c].astype(str).values).all(), f"the row correspondence is broken: {c}"
    relaxed = {}
    for p in glob.glob(f"{pc.R1}/relax/s*/shard_*/*_relaxed.cif"):
        relaxed.setdefault(os.path.basename(p), []).append(p)
    pre_atoms, post_atoms = [], []
    for _, r in s.iterrows():
        gp = pc.resolve(r["gen_cif"].replace("${PROJECT_ROOT}", "${PROJECT_ROOT}", 1))
        pre_atoms.append(read(gp))
        cand = relaxed.get(f"{r['output_dir']}__{r['gen_stem']}_relaxed.cif", [])
        cand = [c for c in cand if f"/s{r['seed']}/" in c]
        assert len(cand) == 1, f"mismatch of the relaxed structures: {r['output_dir']} {r['gen_stem']} {len(cand)}"
        post_atoms.append(read(cand[0]))
    tot_bad = {}
    for st, at in (("pre", pre_atoms), ("post", post_atoms)):
        refs = [{f: ts.loc[i, f"{st}_{f}"] for f in ("key", "coarse", "n_unmatched", "n_multi", "n_vac", "n_ad")}
                for i in range(len(ts))]
        bad = _cmp_keys(sm, at, refs, ["key", "coarse", "n_unmatched", "n_multi", "n_vac", "n_ad"])
        tot_bad[st] = bad
        w(f"[P1 generated {st}] compared {len(at)} (the {st}_key of DG/results/topology_samples.csv,_coarse,_n_unmatched,_n_multi,_n_vac,_n_ad): mismatches {bad}")
    n_cmp = len(atoms_tv) + 2 * len(ts)
    n_bad = bad_tv + tot_bad["pre"] + tot_bad["post"]
    a10 = ok and n_bad == 0
    w(f"AC-A10 verdict: compared {n_cmp}, mismatches {n_bad} (expected 0)  group order 24, closure agrees {ok}  -> {'PASS' if a10 else 'FAIL'}")
    # --- negative control: A model with the adsorption height shifted by +1.0 Å fails the same comparison (a check that the comparison can break) ---
    bad_z = {k: v + 1.0 for k, v in DG_AD_Z_23.items()}
    sm_bad = SiteModel(f"{pc.R1}/templates/N42.cif", 2, 3, ad_z=bad_z)
    nb = _cmp_keys(sm_bad, atoms_tv, refs_tv, fields_tv)
    neg = nb > 0
    w(f"  negative control (z_rel of AD +1.0 Å): train+val mismatches {nb} (> 0 confirms that the comparison can fail) -> {'OK' if neg else 'NG (the comparison does not fail)'}")
    return a10 and neg


def ac_a11(w, args) -> bool:
    w("=" * 70)
    w("AC-A11: Self-check of the signature (nx=2, ny=4). The enumerated CIFs (unrelaxed) are the input")
    rows = pc.read_csv_rows(args.enum_list)
    clean_rows = [r for r in rows if pc.CLEAN_TAG in Path(r["file"]).name]
    assert len(clean_rows) == 1
    clean_cif = pc.resolve(clean_rows[0]["file"])
    ad_z_enum = enum_ad_z(args.enum_list, clean_cif, 2, 4)
    w(f"template = clean slab of the enumeration {clean_cif}")
    w(f"z_rel of AD (from the k_ad=1 structures right after enumeration. Not the value after relaxation) = {ad_z_enum}")
    sm = SiteModel(clean_cif, 2, 4, ad_z=ad_z_enum)
    w(f"model: nfix={sm.nfix} sites={len(sm.sites)} (ideal {sm.n_ideal} + adsorption {len(sm.sites) - sm.n_ideal})"
      f" group order={sm.group_order} (expected {sm.expected_order}) closure = agrees with direct enumeration: {sm.group_closed_matches_direct}")
    w(f"layer z_rel = {[round(x, 3) for x in sm.layer_z]}")
    grp_ok = (sm.group_order == 32 and sm.group_closed_matches_direct)
    # --- is it the same group as make_surface.build_orbit_group? ---
    sys.path.insert(0, pc.PL)
    import make_surface as ms  # noqa: E402
    ca = read(clean_cif)
    spc = ca.get_scaled_positions(wrap=True)
    all_atoms = [dict(x=float(spc[i, 0]), y=float(spc[i, 1]), z=float(ca.positions[i, 2])) for i in range(len(ca))]
    valid, n_removed = ms.build_orbit_group(2, 4, all_atoms)
    ms_set = {(int(sx), int(sy), round(float(ox) % 1.0, 6) % 1.0, round(float(oy) % 1.0, 6) % 1.0) for sx, sy, ox, oy in valid}
    my_set = {(mx, my, round((tx / sm.NXU) % 1.0, 6) % 1.0, round((ty / sm.NYU) % 1.0, 6) % 1.0)
              for (mx, my, tx, ty) in sm.op_specs()}
    same_group = (ms_set == my_set)
    w(f"make_surface.build_orbit_group(2,4): valid {len(valid)} elements (excluded {n_removed}). The set agrees with the {len(my_set)} operations of this model: {same_group}")
    # --- all enumerated CIFs ---
    keys, n_unm, n_multi, coarse = [], [], [], []
    for r in rows:
        a = read(pc.resolve(r["file"]))
        res = sm.assign(a)
        keys.append(res["key"])
        n_unm.append(res["n_unmatched"])
        n_multi.append(res["n_multi"])
        coarse.append(res["coarse"])
        if len(a) != int(r["N"]):
            raise AssertionError(f"N mismatch {r['file']}")
    n_distinct = len(set(keys))
    w(f"enumerated CIFs {len(rows)}: distinct key = {n_distinct} (expected {len(rows)})  maximum of n_unmatched = {max(n_unm)} (expected 0)"
      f"  maximum of n_multi = {max(n_multi)}")
    cnt_ok = (n_distinct == len(rows) == 3857) and max(n_unm) == 0
    # --- invariance under the physical operations (equally spaced subset x 32 operations) ---
    step = max(1, len(rows) // args.n_sub)
    sub = list(range(0, len(rows), step))
    f_bad = f_tot = 0
    for i in sub:
        a = read(pc.resolve(rows[i]["file"]))
        for op in sm.physical_ops():
            r2 = sm.assign(sm.apply_op(a, op))
            f_tot += 1
            if r2["key"] != keys[i] or r2["n_unmatched"] != n_unm[i]:
                f_bad += 1
    f_ok = f_bad == 0 and len(sm.physical_ops()) == 32
    w(f"signature invariant under the physical operations ({len(sm.physical_ops())} operations): enumerated {len(sub)} x 32 = {f_tot} times, mismatches {f_bad} (expected 0) -> {'PASS' if f_ok else 'FAIL'}")
    # --- negative control ---
    sm_sub = SiteModel(clean_cif, 2, 4, ad_z=ad_z_enum, gens=[(1, 1, 2, 0), (1, 1, 0, 2), (-1, 1, 0, 0)])
    nb = 0
    for i in sub[:60]:
        a = read(pc.resolve(rows[i]["file"]))
        k0 = sm_sub.assign(a)["key"]
        for op in sm.physical_ops():
            if sm_sub.assign(sm.apply_op(a, op))["key"] != k0:
                nb += 1
    neg1 = nb > 0
    w(f"  negative control 1 (group without the y mirror order={sm_sub.group_order}): mismatches {nb} in the same invariance check (> 0 confirms that the check can fail) -> {'OK' if neg1 else 'NG'}")
    n_coarse = len(set(coarse))
    neg2 = n_coarse < len(rows)
    w(f"  negative control 2 (count the coarse signature coarse instead of key): distinct = {n_coarse} < {len(rows)} (confirms that the count check can fail) -> {'OK' if neg2 else 'NG'}")
    # --- clean, 1 atom removed, 1 adsorbate (the 2x4 version of (a)(b)(c)(e) of DG) ---
    zc = ca.positions[:, 2]
    oc = np.argsort(zc, kind="stable")
    ra = sm.assign(ca)
    a_ok = ra["key"] == "V[-]|A[-]" and ra["n_unmatched"] == 0 and ra["n_multi"] == 0
    w(f"(a) signature of the clean slab = {ra['key']} n_unmatched={ra['n_unmatched']} -> {'PASS' if a_ok else 'FAIL'}")
    master = oc[sm.nfix:]
    layer_keys, b_ok = {}, True
    for li in range(3):
        sel = [int(i) for i in master if abs((zc[i] - zc[oc[sm.nfix - 1]]) - sm.layer_z[li]) < 0.3]
        assert len(sel) == sm.nx * sm.ny, (li, len(sel))
        ks = []
        for i in sel:
            at = ca.copy()
            del at[i]
            r_ = sm.assign(at)
            assert r_["n_unmatched"] == 0
            ks.append(r_["key"])
        b_ok &= len(set(ks)) == 1
        layer_keys[li] = ks[0]
        w(f"(b) L{li + 1} 1 atom removed x{len(sel)}: number of signature kinds={len(set(ks))} signature={ks[0]}")
    c_ok = len(set(layer_keys.values())) == 3
    w(f"(b)(c) identical within a layer and different between layers: {b_ok and c_ok}")
    zf = zc[oc[sm.nfix - 1]]
    classes, self_ok = set(), True
    for si in range(sm.n_ideal, len(sm.sites)):
        at = ca.copy()
        xy = sm.site_xy[si] @ np.array(ca.cell)[:2, :2]
        at += Atoms("Pt", positions=[[xy[0], xy[1], zf + sm.site_z[si]]])
        r_ = sm.assign(at)
        classes.add(r_["key"])
        self_ok &= (r_["n_unmatched"] == 0 and r_["occ"][si] == 1)
    e_ok = self_ok and len(classes) == 4
    w(f"(e) clean + 1 adsorbate ({len(sm.sites) - sm.n_ideal} sites each): assigned to own site {self_ok} number of signature classes {len(classes)} (expected 4) -> {'PASS' if e_ok else 'FAIL'}")
    a11 = grp_ok and same_group and cnt_ok and f_ok and neg1 and neg2 and a_ok and b_ok and c_ok and e_ok
    w(f"AC-A11 verdict: group order 32, closure agrees {grp_ok} / same group as make_surface {same_group} / distinct=3857 and maximum n_unmatched 0 {cnt_ok}"
      f" / invariance {f_ok} / negative control {neg1 and neg2} / (a)(b)(c)(e) {a_ok and b_ok and c_ok and e_ok} -> {'PASS' if a11 else 'FAIL'}")
    return a11


def cmd_selftest(args):
    w = Log()
    w("# topology_key24 selftest (tol=%.2f Å)" % TOL)
    r10 = ac_a10(w)
    r11 = ac_a11(w, args)
    w("=" * 70)
    w(f"GATE: AC-A10 {'PASS' if r10 else 'FAIL'}  AC-A11 {'PASS' if r11 else 'FAIL'}")
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log).write_text("\n".join(w.lines) + "\n")
    sys.exit(0 if (r10 and r11) else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("selftest")
    p.add_argument("--enum-list", required=True)
    p.add_argument("--log", default=None)
    p.add_argument("--n-sub", type=int, default=300, help="number of enumerated CIFs for which the invariance under the physical operations is checked (equally spaced sampling)")
    p.set_defaults(fn=cmd_selftest)
    p = sub.add_parser("meta")
    p.add_argument("--relax-root", required=True)
    p.add_argument("--nx", type=int, required=True)
    p.add_argument("--ny", type=int, required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_meta)
    p = sub.add_parser("key2gamma")
    p.add_argument("--relax-root", required=True)
    p.add_argument("--enum-list", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--nx", type=int, required=True)
    p.add_argument("--ny", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--allow-missing", action="store_true", help="dry run only: allow enumerated structures that are not in the summary")
    p.set_defaults(fn=cmd_key2gamma)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
