#!/usr/bin/env python3
"""[Copy (run 20261204_w0-arm-a-gen23-match)] The differences from the original runs/20261127_acsurf-s42-resample/scripts/gen23_match.py are only 3 points:
  (1) PM_COPY_SCRIPTS points to the pm_copy of the original run (byte-identical to PM; the import source of the representation functions is the same as in the original)
  (2) --uncond-as-cond added: in an unconditional-generation arm (all rows cond=uncond), the uncond rows are counted as the population of S_k2 and S_110 (the conditions of is110 and S_k2 are the same as in the original)
  (3) The output JSON records "uncond_as_cond" as a field
The following is the docstring of the original.

spec166 section 3 0-7: Matching of the gen_23 type. The relaxed structure of each gen (topN CIF) is matched against the production gen_23 (the most stable structure of Fig. 3(b)) with StructureMatcher, and the matches are counted.

The matcher is the same as LG15 (paper/jjap-pt-surface/scratch/2026-11-26_lowgamma15_cross_match/lowgamma15_cross_match.py):
  representation      : topn/<cond>/<id>_topN.cif -> struct_utils.unwrap_z -> struct_utils.vac_normalize(pad_A=novelty_unique.NOVELTY_VAC_PAD_A=12.0) -> AseAtomsAdaptor.get_structure
              (The same formula as that line of LG15. The representation functions cannot be imported from the LG15 file [the body of the script runs on import], so the original struct_utils and novelty_unique that LG15 imports are
                imported from RUN/pm_copy/10_evaluate/scripts. pm_copy is byte-identical to PM [provenance/pm_copy_sha256.txt, AC1]. The path and the sha256 of the import source are recorded in the key "representation_source" .)
  matcher   : --novelty-config (pipeline.yaml): evaluate.novelty is read and passed to struct_utils.build_matcher (not hard-coded). The direction is the same as fit_existing_dir of LG15, fit(candidate, reference).
              Different numbers of atoms mean no match (the same precondition as LG15).
Scope (spec166 section 2-5):
  S_k2  : Conditional rows (cond != uncond) with facet=110, empty excluded, sub_pristine=True and novel=True (the same as gate127x k2. gate127x.py:316). Used for the decision
  S_110 : All conditional rows with facet=110 and empty excluded (whether or not sub_pristine and novel). For description
        (delta_gamma_mace.csv of the production gen also has uncond rows, but the question is about the conditional generation with n_req=1,920 and so they are not put in S_110. The number of uncond rows with (110) and no exclusion that were not put in, and the number of matches among them, are listed separately under
          "S_110_uncond_not_counted" .)
The matching key is (cond, id) (to avoid collisions of numbers across waves). The result is deterministic (no time or random number in the output. Rows are sorted by (cond, id)).

Usage:
  gen23_match.py --gen G1 --root R1 [--gen G2 --root R2 ...] [--ref REF.cif] [--ref-extra X.cif ...] --novelty-config PIPELINE.yaml --out OUT.json [--n-req 1920]
  Run: python of the mace-mh env (pymatgen, ase and yaml are required). On a login node, add ulimit -v, OMP_NUM_THREADS=1 and timeout (internal rule).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from importlib.metadata import version as _v
from pathlib import Path

import yaml
import ase
from ase.io import read
from pymatgen.io.ase import AseAtomsAdaptor

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
M = "${NFS_MOUNT_LOCAL}" if os.path.isdir("${PROJECT_ROOT}") else "${NFS_MOUNT_SERVER}"   # the prefix differs between the control node and the compute nodes
M_ORIG = M
PM_COPY_SCRIPTS = Path(M_ORIG + "/${PROJECT_DIR}/fcc-surface/runs/20261127_acsurf-s42-resample/pm_copy/10_evaluate/scripts")   # copy: reads the pm_copy of the original run
PM = Path(M + "/${PROJECT_DIR}/pt-surface-model-for-paper")
PROD_GEN = "gen-epasurf-s42-20260808"
DEFAULT_REF = PM / f"10_evaluate/output/{PROD_GEN}/topn/epa_-4.8/gen_23_topN.cif"
DEFAULT_EXTRA = [PM / f"10_evaluate/output/{PROD_GEN}/topn/epa_-4.5/gen_40_topN.cif",
                 PM / f"10_evaluate/output/{PROD_GEN}/topn/epa_-4.7/gen_100_topN.cif"]

sys.path.insert(0, str(PM_COPY_SCRIPTS))
import struct_utils  # noqa: E402
import novelty_unique as nu  # noqa: E402   NOVELTY_VAC_PAD_A is taken from the existing constant (the same as LG15)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_struct(cif: Path):
    at = read(str(cif))
    return AseAtomsAdaptor.get_structure(struct_utils.vac_normalize(struct_utils.unwrap_z(at), pad_A=nu.NOVELTY_VAC_PAD_A))


def read_rows(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="append", required=True)
    ap.add_argument("--root", action="append", required=True, help="the same order and number as --gen. The root that has <root>/10_evaluate/output/<gen>/")
    ap.add_argument("--ref", default=str(DEFAULT_REF))
    ap.add_argument("--ref-extra", action="append", default=None, help="other structures of the production group (default: epa_-4.5/gen_40 and epa_-4.7/gen_100). The number of matches with either is reported as a supplement")
    ap.add_argument("--novelty-config", required=True)
    ap.add_argument("--n-req", type=int, default=1920, help="number of requests (conditional, 15 targets × 128)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--uncond-as-cond", action="store_true", help="arm of unconditional generation with all rows cond=uncond: the uncond rows are the population of S_k2 and S_110")
    a = ap.parse_args()
    if len(a.gen) != len(a.root):
        sys.exit("ERROR: the numbers of --gen and --root differ")
    if Path(a.out).exists():
        sys.exit(f"ERROR: {a.out} already exists (not overwritten)")
    extra_paths = [Path(x) for x in (a.ref_extra if a.ref_extra is not None else DEFAULT_EXTRA)]

    ncfg = dict(yaml.safe_load(open(a.novelty_config, encoding="utf-8"))["evaluate"]["novelty"])
    matcher = struct_utils.build_matcher(ncfg)
    ref_path = Path(a.ref)
    ref = load_struct(ref_path)
    extras = [(p, load_struct(p)) for p in extra_paths]
    refs = [("ref", ref_path, ref)] + [("extra%d" % i, p, s) for i, (p, s) in enumerate(extras)]
    out: dict = {
        "design": "166",
        "env": {"pymatgen": _v("pymatgen"), "ase": ase.__version__, "python": platform.python_version()},
        "uncond_as_cond": a.uncond_as_cond, "matcher_cfg": ncfg, "novelty_config": a.novelty_config, "novelty_config_sha256": sha256(Path(a.novelty_config)),
        "pad_A": nu.NOVELTY_VAC_PAD_A,
        "representation_source": {
            "how": "import (struct_utils and novelty_unique, which LG15 imports, are imported from RUN/pm_copy. The same formula as the corresponding line of LG15)",
            "struct_utils": {"path": struct_utils.__file__, "sha256": sha256(Path(struct_utils.__file__))},
            "novelty_unique": {"path": nu.__file__, "sha256": sha256(Path(nu.__file__))},
            "lg15_script_for_comparison": "paper/jjap-pt-surface/scratch/2026-11-26_lowgamma15_cross_match/lowgamma15_cross_match.py (read only. Formula: AseAtomsAdaptor.get_structure(struct_utils.vac_normalize(struct_utils.unwrap_z(at), pad_A=nu.NOVELTY_VAC_PAD_A)))",
        },
        "ref": {"path": str(ref_path), "sha256": sha256(ref_path), "n_atoms": len(ref)},
        "ref_extra": [{"path": str(p), "sha256": sha256(p), "n_atoms": len(s)} for p, s in extras],
        "n_req_per_gen": a.n_req, "direction": "fit(candidate, ref) (the same as fit_existing_dir of LG15. Different numbers of atoms mean no match)", "gens": [],
    }

    def match_row(st):
        """Match of the candidate st with each reference. Returns: {ref name: (fit_fwd, fit_rev, rms)}"""
        res = {}
        for name, _p, rs in refs:
            if len(st) != len(rs):
                res[name] = (False, False, None)
                continue
            fwd = bool(matcher.fit(st, rs))
            rev = bool(matcher.fit(rs, st))
            rms = matcher.get_rms_dist(st, rs) if fwd else None
            res[name] = (fwd, rev, rms[0] if rms else None)
        return res

    for gen, root in zip(a.gen, a.root):
        R = Path(root)
        dgp = R / "10_evaluate" / "output" / gen / "delta_gamma" / "delta_gamma_mace.csv"
        if not dgp.exists():
            sys.exit(f"ERROR: {dgp} does not exist")
        rows = read_rows(dgp)
        keys = [(r["cond"], r["id"]) for r in rows]
        if len(set(keys)) != len(keys):
            sys.exit(f"ERROR: {dgp}: (cond,id) is duplicated")
        cond = [r for r in rows if r["cond"] != "uncond"]
        unc = [r for r in rows if r["cond"] == "uncond"]
        if a.uncond_as_cond:
            if cond:
                sys.exit("ERROR: there are rows with cond!=uncond although --uncond-as-cond is given")
            cond, unc = unc, []
        is110 = lambda r: r["facet"] == "110" and r["excluded"] == ""
        s_k2 = sorted((r for r in cond if is110(r) and r["sub_pristine"] == "True" and r["novel"] == "True"), key=lambda r: (r["cond"], r["id"]))
        s_110 = sorted((r for r in cond if is110(r)), key=lambda r: (r["cond"], r["id"]))
        s_110_unc = sorted((r for r in unc if is110(r)), key=lambda r: (r["cond"], r["id"]))
        k2_keys = {(r["cond"], r["id"]) for r in s_k2}
        cache: dict = {}

        def classify(rs_list):
            hits = []
            n_ref = n_other = 0
            for r in rs_list:
                k = (r["cond"], r["id"])
                cif = R / "10_evaluate" / "output" / gen / "topn" / r["cond"] / f"{r['id']}_topN.cif"
                if not cif.exists():
                    sys.exit(f"ERROR: topN CIF does not exist: {cif}")
                if k not in cache:
                    st = load_struct(cif)
                    cache[k] = (len(st), match_row(st))
                natoms, mr = cache[k]
                m_ref = mr["ref"][0]
                m_other = any(mr[n][0] for n in mr if n != "ref")
                if m_ref:
                    n_ref += 1
                if m_other:
                    n_other += 1
                if m_ref or m_other:
                    hits.append({
                        "cond": r["cond"], "id": r["id"], "dgamma_mlip_Jm2": float(r["dgamma_Jm2"]),
                        "N_top": int(r["N_top"]), "n_atoms_topN": natoms, "sub_pristine": r["sub_pristine"], "novel": r["novel"], "topo_label": r["topo_label"],
                        "in_S_k2": k in k2_keys,
                        "match": {n: {"fit": mr[n][0], "fit_reverse": mr[n][1], "rms_dist": mr[n][2]} for n in mr},
                    })
            return hits, n_ref, n_other

        h_k2, n_ref_k2, n_oth_k2 = classify(s_k2)
        h_110, n_ref_110, n_oth_110 = classify(s_110)
        h_unc, n_ref_unc, n_oth_unc = classify(s_110_unc)
        out["gens"].append({
            "gen_id": gen, "root": str(R), "delta_gamma_csv": str(dgp), "delta_gamma_csv_sha256": sha256(dgp),
            "n_req": a.n_req, "n_dg_rows_cond": len(cond), "n_dg_rows_uncond": len(unc),
            "n_S_k2": len(s_k2), "n_S_110": len(s_110),
            "n_match_gen23_S_k2": n_ref_k2, "n_match_gen23_S_110": n_ref_110,
            "n_match_gen40_or_gen100_S_k2": n_oth_k2, "n_match_gen40_or_gen100_S_110": n_oth_110,
            "S_k2_matches": [h for h in h_k2], "S_110_matches": [h for h in h_110],
            "S_110_uncond_not_counted": {"n": len(s_110_unc), "n_match_gen23": n_ref_unc, "n_match_gen40_or_gen100": n_oth_unc, "matches": h_unc},
        })
        print(f"[gen23_match] gen={gen} n_dg_cond={len(cond)} S_k2={len(s_k2)} S_110={len(s_110)} match_gen23(S_k2/S_110)={n_ref_k2}/{n_ref_110} "
              f"match_gen40|gen100(S_k2/S_110)={n_oth_k2}/{n_oth_110}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[gen23_match] wrote {a.out}")


if __name__ == "__main__":
    main()
