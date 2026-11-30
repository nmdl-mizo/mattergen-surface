"""All-pairs StructureMatcher matching across cond of the 15 lowgamma structures (novel=True) (105 pairs).
Existing implementation pt-surface-model-for-paper/10_evaluate/scripts/novelty_unique.py:235-243: same structure representation
(topn/<cond>/<id>_topN.cif -> unwrap_z -> vac_normalize(pad 12.0) -> AseAtomsAdaptor),
uses struct_utils.build_matcher(pipeline.yaml evaluate.novelty) by importing it.
Run: python of the mace-mh env (pymatgen, ase and yaml are required)."""
import sys, csv, json, itertools, collections, platform
from pathlib import Path
import yaml, ase
from importlib.metadata import version as _v
from ase.io import read
from pymatgen.io.ase import AseAtomsAdaptor

import os
M = "${NFS_MOUNT_LOCAL}" if os.path.isdir("${PROJECT_ROOT}") else "${NFS_MOUNT_SERVER}"   # the prefix differs between the management node and nfsxx-in
P = Path(M + "/${PROJECT_DIR}/pt-surface-model-for-paper")
sys.path.insert(0, str(P / "10_evaluate/scripts"))
import struct_utils
import novelty_unique as nu   # take NOVELTY_VAC_PAD_A from the existing constants
G = "gen-epasurf-s42-20260808"
OUT = Path(M + "/${PROJECT_DIR}/fcc-surface/paper/jjap-pt-surface/scratch/2026-11-26_lowgamma15_cross_match")
SRC = M + "/${PROJECT_DIR}/fcc-surface/paper/jjap-pt-surface/scratch/2026-11-26_lowgamma26_novelty/lowgamma26_novelty.csv"

cfg = yaml.safe_load(open(P / "config/pipeline.yaml"))
ncfg = dict(cfg["evaluate"]["novelty"])
print("evaluate.novelty =", ncfg)
print("pad_A =", nu.NOVELTY_VAC_PAD_A, "pymatgen", _v('pymatgen-core') if False else _v('pymatgen'), "ase", ase.__version__, "py", platform.python_version())

rows = [r for r in csv.DictReader(open(SRC)) if r["novel"] == "True"]
assert len(rows) == 15, len(rows)
rows.sort(key=lambda r: (r["cond"], r["id"]))      # same processing order as the existing implementation (cond, id)
keys = [(r["cond"], r["id"]) for r in rows]
assert len(set(keys)) == 15
S = {}
for r in rows:
    cif = P / f"10_evaluate/output/{G}/topn/{r['cond']}/{r['id']}_topN.cif"
    assert cif.exists(), cif
    at = read(str(cif))
    S[(r["cond"], r["id"])] = AseAtomsAdaptor.get_structure(
        struct_utils.vac_normalize(struct_utils.unwrap_z(at), pad_A=nu.NOVELTY_VAC_PAD_A))
info = {(r["cond"], r["id"]): r for r in rows}
natoms = {k: len(S[k]) for k in keys}
print("n_atoms:", collections.Counter(natoms.values()))

def components(nodes, edges):
    par = {n: n for n in nodes}
    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in edges:
        par[f(a)] = f(b)
    cl = collections.defaultdict(list)
    for n in nodes: cl[f(n)].append(n)
    return sorted(cl.values(), key=lambda c: (-len(c), c[0]))

def run(stol):
    c = dict(ncfg); c["stol"] = stol
    m = struct_utils.build_matcher(c)
    pairs = []
    for i, j in itertools.combinations(range(15), 2):   # j is the later one and i is the earlier one. The existing implementation uses fit(later, earlier)
        a, b = keys[i], keys[j]
        fwd = m.fit(S[b], S[a]) if natoms[a] == natoms[b] else False   # same direction as the existing implementation
        rev = m.fit(S[a], S[b]) if natoms[a] == natoms[b] else False
        rms = m.get_rms_dist(S[b], S[a]) if fwd else None
        pairs.append({"a": list(a), "b": list(b), "n_atoms_a": natoms[a], "n_atoms_b": natoms[b],
                      "fit_existing_dir": bool(fwd), "fit_reverse_dir": bool(rev),
                      "rms_dist": rms[0] if rms else None, "max_dist": rms[1] if rms else None})
    return pairs

def summarize(pairs, nodes, use):
    edges = [(tuple(p["a"]), tuple(p["b"])) for p in pairs if use(p) and tuple(p["a"]) in nodes and tuple(p["b"]) in nodes]
    cl = components(nodes, edges)
    out = []
    for c in cl:
        dg = [float(info[k]["dgamma_mlip_Jm2"]) for k in c]
        out.append({"members": [list(k) for k in sorted(c)], "n": len(c), "dgamma_min": min(dg), "dgamma_max": max(dg),
                    "topo_labels": sorted(set(info[k]["topo_label"] for k in c))})
    return out

dup_ids = {(r["cond"], r["id"]): r["matched_dup_id"] for r in rows if r["unique"] == "False"}
reps10 = [k for k in keys if info[k]["unique"] == "True"]
assert len(dup_ids) == 5 and len(reps10) == 10
res = {"env": {"pymatgen": _v('pymatgen-core') if False else _v('pymatgen'), "ase": ase.__version__, "python": platform.python_version()},
       "matcher_cfg_existing": ncfg, "n_atoms": {f"{k[0]}|{k[1]}": v for k, v in natoms.items()}, "sens": {}}
for stol in (0.025, 0.0125, 0.05, 0.1):
    pr = run(stol)
    fwd = lambda p: p["fit_existing_dir"]
    eith = lambda p: p["fit_existing_dir"] or p["fit_reverse_dir"]
    d = {"n_pairs": len(pr), "n_fit_existing_dir": sum(p["fit_existing_dir"] for p in pr),
         "n_fit_reverse_dir": sum(p["fit_reverse_dir"] for p in pr),
         "n_asym": sum(p["fit_existing_dir"] != p["fit_reverse_dir"] for p in pr),
         "clusters15": summarize(pr, set(keys), fwd), "clusters15_either_dir": summarize(pr, set(keys), eith),
         "clusters10": summarize(pr, set(reps10), fwd), "clusters10_either_dir": summarize(pr, set(reps10), eith),
         "pairs": pr}
    d["k15"] = len(d["clusters15"]); d["k10"] = len(d["clusters10"])
    d["k15_either"] = len(d["clusters15_either_dir"]); d["k10_either"] = len(d["clusters10_either_dir"])
    # Positive control: Do the 5 duplicates also fit the representatives of the existing implementation this time (direction of the existing implementation: fit(later, representative))
    pc = []
    for k, dupid in dup_ids.items():
        rep = (k[0], dupid)
        m = struct_utils.build_matcher({**ncfg, "stol": stol})
        f = m.fit(S[k], S[rep]); rr = m.get_rms_dist(S[k], S[rep]) if f else None
        pc.append({"dup": list(k), "rep": list(rep), "fit": bool(f), "rms_dist": rr[0] if rr else None})
    d["pos_control"] = pc
    res["sens"][str(stol)] = d
    print(f"stol={stol}: fit_fwd={d['n_fit_existing_dir']} fit_rev={d['n_fit_reverse_dir']} asym={d['n_asym']} k15={d['k15']} k10={d['k10']} k15_either={d['k15_either']} k10_either={d['k10_either']}")
    print("  posctrl:", [(c['dup'][1], c['rep'][1], c['fit']) for c in pc])
json.dump(res, open(OUT / "lowgamma15_cross_match.json", "w"), indent=1, ensure_ascii=False)
with open(OUT / "lowgamma15_pairs_stol0.025.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["a_cond","a_id","b_cond","b_id","n_atoms_a","n_atoms_b","fit_existing_dir","fit_reverse_dir","rms_dist","max_dist"])
    for p in res["sens"]["0.025"]["pairs"]:
        w.writerow([*p["a"], *p["b"], p["n_atoms_a"], p["n_atoms_b"], p["fit_existing_dir"], p["fit_reverse_dir"], p["rms_dist"], p["max_dist"]])
print("done")
