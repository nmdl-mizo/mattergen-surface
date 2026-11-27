#!/usr/bin/env python3
"""Stage 11 (DFT) substage: post-novelty (re-decision of novelty after DFT and
calibration of the two novelty checks F-N1/F-N2).

A pipeline that verifies the pre-registered question "does a structure remain novel even after relaxation with DFT".
It imports and reuses the decision functions of `10_evaluate/scripts/novelty_unique.py`
(`load_reference_buckets` / `build_matcher` / `evaluate_phase`)
(no physical copy; self-containment rule). This module
itself does not re-implement the decision logic at all.

Three `--mode` values:
  calibrate : calibration of F-N1 (the side that must pass) / F-N2 (the side that must fail). No DFT needed.
              The input is the topn CIF after MACE relaxation (`10_evaluate/output/<gen_id>/
              topn/<cond>/<id>_topN.cif`). Decides A-N1/A-N2/A-N3.
              -> `11_dft/output/<gen_id>/post_dft_novelty_calibration.csv`
              (2 rows). If A-N3 (A-N1 and A-N2) is FAIL, exit non-zero
              (the actual application is not done unless both pass).
  regress   : pass all of topn/ through the new pipeline and check that
              `novel`/`unique`/`matched_ref_material_id` agree on all rows with the existing
              `10_evaluate/stats/novelty_unique_postrelax_<gen_id>.csv`
              (A-N4). No DFT needed. No file is written; the numbers of agreeing/mismatching
              rows are reported to stdout. If even one row mismatches, exit non-zero.
  apply     : the actual decision on the CONTCARs after DFT relaxation (Track D, 18 structures)
              (section 3.2). It is not run unless it has been confirmed from
              `post_dft_novelty_calibration.csv` that calibrate passed both
              (do not run otherwise).
              -> `11_dft/output/<gen_id>/post_dft_novelty.csv` (18 rows).
              Decides A-N5 to A-N9.
  c13-probe : negative-control probe.
              (review of the missing negative control)
              Decide the CONTCAR after DFT relaxation of gen_37 of the healed group (the same structure as F-N2)
              by the same path as apply (`_rejudge_dft_relaxed_structure` is shared,
              not duplicated) and report it side by side with the value of F-N2 (MACE geometry).
              `post_dft_novelty.csv`/`post_dft_novelty_calibration.csv` are
              only read and not rewritten.
              -> `11_dft/output/<gen_id>/post_dft_novelty_c13_probe.csv` (1 row).
              The decision population of A-N9 (Track D, 18 structures) is not changed by this measurement.

[Most important] The CONTCAR after DFT must always be decided after applying cut_topn.
If the full structure (62-65 atoms) is put to the decision without cut_topn, the atom-count bucket of the 349 references
(16-20 atoms) is always empty, and every structure is
automatically judged "novel" (only because there is nothing to compare with, not because it is a new structure).

Writing is limited to `11_dft/output/<gen_id>/post_dft_novelty*.csv`.
`relax/`, `sp/` and `sp_trackv/` are only read.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

from ase.io import read
from pymatgen.io.ase import AseAtomsAdaptor

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# "Row-identification labels" of F-N2 (the side that must fail). Unlike the values read from config.dft.post_novelty
# (f_n1_id etc.), these are fixed labels that point at the rows of the calibration CSV and are
# not parameters, so they are module constants (the same strings as the
# table headings of the design).
_CHECK_F_N1 = "F-N1"
_CHECK_F_N2 = "F-N2"


def _import_novelty_pipeline():
    """Add `10_evaluate/scripts` to sys.path and import the existing modules
    (no physical copy is made.
    The same form as the cut_topn import of `11_dft/scripts/make_inputs.py:224-225`).
    """
    sys.path.insert(0, str(PROJECT_ROOT / "10_evaluate" / "scripts"))
    import cut_topn  # noqa: E402
    import novelty_unique  # noqa: E402
    import struct_utils  # noqa: E402

    return novelty_unique, struct_utils, cut_topn


def _post_novelty_cfg(config: dict[str, Any]) -> dict[str, Any]:
    dft_cfg = config.get("dft", {})
    pn_cfg = dft_cfg.get("post_novelty")
    if pn_cfg is None:
        sys.exit("ERROR: config missing 'dft.post_novelty' section (design 22 §3.1).")
    required = ["f_n1_id", "f_n1_cond", "f_n2_id", "f_n2_cond", "f_n2_expected_matched_ref"]
    missing = [k for k in required if k not in pn_cfg]
    if missing:
        sys.exit(f"ERROR: config.dft.post_novelty missing key(s): {missing}")
    return pn_cfg


def _require_gen_id(config: dict[str, Any]) -> str:
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")
    return gen_id


def _require_novelty_cfg(config: dict[str, Any]) -> dict[str, Any]:
    novelty_cfg = config.get("evaluate", {}).get("novelty")
    if novelty_cfg is None:
        sys.exit("ERROR: config missing 'evaluate.novelty' section")
    return novelty_cfg


def _dft_output_dir(gen_id: str) -> Path:
    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    if not out_dir.exists():
        sys.exit(f"ERROR: {out_dir} not found.")
    return out_dir


# --- mode: calibrate (F-N1 / F-N2) ---------------------------


def run_calibrate(config: dict[str, Any]) -> None:
    gen_id = _require_gen_id(config)
    novelty_cfg = _require_novelty_cfg(config)
    pn_cfg = _post_novelty_cfg(config)
    out_dir = _dft_output_dir(gen_id)

    novelty_unique, struct_utils, _cut_topn = _import_novelty_pipeline()

    matcher = struct_utils.build_matcher(novelty_cfg)
    ref_buckets = novelty_unique.load_reference_buckets(config)
    nonpt_lookup = novelty_unique.load_nonpt_lookup(gen_id)
    all_targets = novelty_unique.load_postrelax_targets(gen_id, nonpt_lookup)
    targets_by_key = {(t["id"], t["cond"]): t for t in all_targets}

    f_n1_key = (pn_cfg["f_n1_id"], pn_cfg["f_n1_cond"])
    f_n2_key = (pn_cfg["f_n2_id"], pn_cfg["f_n2_cond"])
    missing_keys = [k for k in (f_n1_key, f_n2_key) if k not in targets_by_key]
    if missing_keys:
        sys.exit(
            f"ERROR: calibration target(s) not found under topn/: {missing_keys} "
            "(design 22 §3.3 F-N1/F-N2)."
        )

    calib_targets = [targets_by_key[f_n1_key], targets_by_key[f_n2_key]]
    rows = novelty_unique.evaluate_phase(calib_targets, ref_buckets, matcher, novelty_cfg["unique_scope"])
    fn1_row, fn2_row = rows[0], rows[1]

    a_n1_pass = fn1_row["novel"] is True
    a_n2_pass = (
        fn2_row["novel"] is False
        and fn2_row["matched_ref_material_id"] == pn_cfg["f_n2_expected_matched_ref"]
    )
    a_n3_pass = a_n1_pass and a_n2_pass

    out_csv = out_dir / "post_dft_novelty_calibration.csv"
    fieldnames = [
        "check", "id", "cond", "cif_path", "novel", "matched_ref_material_id",
        "expected_novel", "expected_matched_ref", "pass",
    ]
    calib_rows = [
        {
            "check": _CHECK_F_N1,
            "id": fn1_row["id"],
            "cond": fn1_row["cond"],
            "cif_path": calib_targets[0]["cif_path"],
            "novel": fn1_row["novel"],
            "matched_ref_material_id": fn1_row["matched_ref_material_id"],
            "expected_novel": True,
            "expected_matched_ref": "",
            "pass": a_n1_pass,
        },
        {
            "check": _CHECK_F_N2,
            "id": fn2_row["id"],
            "cond": fn2_row["cond"],
            "cif_path": calib_targets[1]["cif_path"],
            "novel": fn2_row["novel"],
            "matched_ref_material_id": fn2_row["matched_ref_material_id"],
            "expected_novel": False,
            "expected_matched_ref": pn_cfg["f_n2_expected_matched_ref"],
            "pass": a_n2_pass,
        },
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(calib_rows)

    print(
        f"[post-novelty][calibrate] A-N1 (F-N1 {pn_cfg['f_n1_id']}/{pn_cfg['f_n1_cond']} "
        f"novel==True): {'PASS' if a_n1_pass else 'FAIL'} (novel={fn1_row['novel']})"
    )
    print(
        f"[post-novelty][calibrate] A-N2 (F-N2 {pn_cfg['f_n2_id']}/{pn_cfg['f_n2_cond']} "
        f"novel==False & matched_ref=={pn_cfg['f_n2_expected_matched_ref']!r}): "
        f"{'PASS' if a_n2_pass else 'FAIL'} "
        f"(novel={fn2_row['novel']}, matched_ref_material_id={fn2_row['matched_ref_material_id']!r})"
    )
    print(f"[post-novelty][calibrate] A-N3 (A-N1 and A-N2): {'PASS' if a_n3_pass else 'FAIL'}")
    print(f"[post-novelty][calibrate] wrote {out_csv}")

    if not a_n3_pass:
        sys.exit(
            "ERROR: A-N3 FAIL (F-N1/F-N2 calibration did not both PASS). "
            "The actual application of section 3.2 (--mode apply) must not be run (see the design)."
        )


# --- mode: regress (A-N4) --------------------------------


def run_regress(config: dict[str, Any]) -> None:
    gen_id = _require_gen_id(config)
    novelty_cfg = _require_novelty_cfg(config)
    _dft_output_dir(gen_id)  # existence check only (this mode writes no files)

    novelty_unique, struct_utils, _cut_topn = _import_novelty_pipeline()

    matcher = struct_utils.build_matcher(novelty_cfg)
    ref_buckets = novelty_unique.load_reference_buckets(config)
    nonpt_lookup = novelty_unique.load_nonpt_lookup(gen_id)
    targets = novelty_unique.load_postrelax_targets(gen_id, nonpt_lookup)
    if not targets:
        sys.exit("ERROR: 0 postrelax targets (topn/ is empty).")

    rows = novelty_unique.evaluate_phase(targets, ref_buckets, matcher, novelty_cfg["unique_scope"])

    existing_csv = PROJECT_ROOT / "10_evaluate" / "stats" / f"novelty_unique_postrelax_{gen_id}.csv"
    if not existing_csv.exists():
        sys.exit(f"ERROR: {existing_csv} not found (needed for A-N4 regression check).")
    with open(existing_csv, newline="", encoding="utf-8") as f:
        existing_rows = list(csv.DictReader(f))
    existing_idx: dict[tuple[str, str], dict[str, str]] = {}
    for r in existing_rows:
        k = (r["id"], r["cond"])
        if k in existing_idx:
            sys.exit(f"ERROR: duplicate (id,cond) key in {existing_csv}: {k}")
        existing_idx[k] = r

    compare_fields = ("novel", "unique", "matched_ref_material_id")
    new_idx: dict[tuple[str, str], dict[str, Any]] = {(r["id"], r["cond"]): r for r in rows}

    new_keys = set(new_idx)
    existing_keys = set(existing_idx)
    only_in_new = sorted(new_keys - existing_keys)
    only_in_existing = sorted(existing_keys - new_keys)

    n_match = 0
    mismatches: list[dict[str, Any]] = []
    for key in sorted(new_keys & existing_keys):
        r = new_idx[key]
        er = existing_idx[key]
        new_vals = {
            "novel": str(r["novel"]),
            "unique": str(r["unique"]),
            "matched_ref_material_id": r["matched_ref_material_id"],
        }
        old_vals = {k: er[k] for k in compare_fields}
        if new_vals == old_vals:
            n_match += 1
        else:
            mismatches.append({"key": key, "new": new_vals, "old": old_vals})

    n_mismatch = len(mismatches) + len(only_in_new) + len(only_in_existing)
    n_total_new = len(rows)
    n_total_existing = len(existing_rows)

    print(f"[post-novelty][regress] new targets n={n_total_new}, existing rows n={n_total_existing}")
    print(f"[post-novelty][regress] A-N4: match={n_match} mismatch={n_mismatch}")
    print(f"[post-novelty][regress]   only_in_new (id,cond) count={len(only_in_new)}: {only_in_new[:10]}")
    print(
        f"[post-novelty][regress]   only_in_existing (id,cond) count={len(only_in_existing)}: "
        f"{only_in_existing[:10]}"
    )
    if mismatches:
        print(f"[post-novelty][regress]   field mismatches count={len(mismatches)}, first 10 shown:")
        for m in mismatches[:10]:
            print(f"[post-novelty][regress]     {m}")

    if n_mismatch > 0:
        sys.exit(
            f"ERROR: A-N4 FAIL: {n_mismatch} mismatch(es) vs {existing_csv} "
            "(suspect the code before suspecting the existing CSV)."
        )
    print("[post-novelty][regress] A-N4: PASS (all rows agree)")


# --- mode: apply (section 3.2 actual application. A-N5 to A-N9) -----------------------------------


def _relax_converged(outcar_path: Path) -> bool:
    """Decide by the standard convergence message of the VASP OUTCAR (check of the actual contents).
    Measured: it was confirmed that it appears exactly once in all 19 relax OUTCARs
    (the facts fixed by measurement)."""
    if not outcar_path.exists():
        return False
    text = outcar_path.read_text(errors="replace")
    return "reached required accuracy" in text


def _rejudge_dft_relaxed_structure(
    relax_dir: Path,
    nfix: int,
    ref_buckets: dict[int, list[tuple[str, Any]]],
    matcher,
    novelty_unique,
    struct_utils,
    cut_topn,
) -> dict[str, Any]:
    """Decide one CONTCAR after DFT relaxation by the same path of cut_topn -> unwrap_z -> vac_normalize ->
    AseAtomsAdaptor -> matcher.fit; shared logic
    (exactly the procedure of the actual decision).

    The only implementation called by both `run_apply` (the actual decision of the 18 Track D structures) and the negative-control probe
    (`run_c13_probe`), from the review of the missing negative control.
    
    The decision logic is not duplicated.

    A-N5 (assert that the number of atoms after cut equals N_top of post_relax_epa.csv)
    is not done here (because the caller holds the N_top to compare with).
    The caller compares the `N_top_dft` returned here.

    Returns:
        status: "missing_contcar" | "not_converged" | "judged"
        N_top_dft: int | None (int only when judged)
        novel_postdft: bool | None (bool only when judged)
        matched_ref_material_id_dft: str ("" unless judged)
        bucket_size: int | None (only when judged, the number of elements of the reference bucket used)
    """
    contcar = relax_dir / "CONTCAR"
    outcar = relax_dir / "OUTCAR"

    if not contcar.exists():
        return {
            "status": "missing_contcar", "N_top_dft": None,
            "novel_postdft": None, "matched_ref_material_id_dft": "", "bucket_size": None,
        }
    if not _relax_converged(outcar):
        return {
            "status": "not_converged", "N_top_dft": None,
            "novel_postdft": None, "matched_ref_material_id_dft": "", "bucket_size": None,
        }

    atoms = read(str(contcar), format="vasp")
    n = len(atoms) - nfix
    top = cut_topn.cut_topn_atoms(atoms, n)
    processed = struct_utils.vac_normalize(
        struct_utils.unwrap_z(top), pad_A=novelty_unique.NOVELTY_VAC_PAD_A
    )
    struct = AseAtomsAdaptor.get_structure(processed)
    n_top_dft = len(struct)

    bucket = ref_buckets.get(n_top_dft, [])
    matched_ref = None
    for material_id, ref_struct in bucket:
        if matcher.fit(struct, ref_struct):
            matched_ref = material_id
            break

    return {
        "status": "judged",
        "N_top_dft": n_top_dft,
        "novel_postdft": matched_ref is None,
        "matched_ref_material_id_dft": matched_ref or "",
        "bucket_size": len(bucket),
    }


def _a_n7_selfcheck(
    track_rows: list[dict[str, str]], out_dir: Path, ref_buckets: dict[int, list[tuple[str, Any]]]
) -> bool:
    """A-N7 (check of the side that must fail): put one deliberately nonexistent atom count
    (the full-structure CONTCAR without cut_topn) to the decision, and measure that the bucket-empty
    check of A-N6 really FAILs.
    The result is a diagnostic to be discarded and does not overwrite post_dft_novelty.csv.
    """
    if not track_rows:
        sys.exit("ERROR: A-N7 selfcheck: track_rows is empty.")
    probe = track_rows[0]
    contcar = out_dir / "relax" / probe["cond"] / probe["id"] / "CONTCAR"
    if not contcar.exists():
        sys.exit(f"ERROR: A-N7 selfcheck: {contcar} not found.")
    atoms = read(str(contcar), format="vasp")
    struct = AseAtomsAdaptor.get_structure(atoms)  # the full structure, to which cut_topn is intentionally not applied
    n_atoms_full = len(struct)
    bucket = ref_buckets.get(n_atoms_full, [])
    a_n6_would_fail = len(bucket) == 0
    print(
        f"[post-novelty][apply] A-N7 selfcheck: probe id={probe['id']} cond={probe['cond']} "
        f"n_atoms_full(uncut)={n_atoms_full} bucket_size={len(bucket)} "
        f"-> A-N6 would {'FAIL' if a_n6_would_fail else 'PASS (selfcheck broken)'}"
    )
    if not a_n6_would_fail:
        sys.exit(
            "ERROR: A-N7 FAIL: the full-structure CONTCAR (cut_topn not applied) matched a non-empty reference bucket"
            f" (n_atoms={n_atoms_full}, bucket_size={len(bucket)})."
            "A-N6 cannot detect this degenerate input = it is not working."
        )
    print("[post-novelty][apply] A-N7 selfcheck: PASS (A-N6 correctly detects the degenerate input)")
    return a_n6_would_fail


def run_apply(config: dict[str, Any]) -> None:
    gen_id = _require_gen_id(config)
    novelty_cfg = _require_novelty_cfg(config)
    out_dir = _dft_output_dir(gen_id)

    # Confirm from post_dft_novelty_calibration.csv that calibrate
    # passed both before applying (do not apply otherwise).
    calib_csv = out_dir / "post_dft_novelty_calibration.csv"
    if not calib_csv.exists():
        sys.exit(
            f"ERROR: {calib_csv} not found. Run --mode calibrate first "
            "(design 22 §3.3: F-N1/F-N2 must both PASS before apply)."
        )
    with open(calib_csv, newline="", encoding="utf-8") as f:
        calib_by_check = {r["check"]: r for r in csv.DictReader(f)}
    for check in (_CHECK_F_N1, _CHECK_F_N2):
        if check not in calib_by_check:
            sys.exit(f"ERROR: {calib_csv} missing row for {check!r}. Re-run --mode calibrate.")
        if calib_by_check[check]["pass"] != "True":
            sys.exit(
                f"ERROR: calibration check {check} did not PASS in {calib_csv}. "
                "The actual application is not run because A-N3 does not hold."
            )

    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None or "nfix" not in rg_cfg:
        sys.exit("ERROR: config missing 'evaluate.relax_generated.nfix'")
    nfix = rg_cfg["nfix"]

    track_csv = out_dir / "track_assignment.csv"
    if not track_csv.exists():
        sys.exit(f"ERROR: {track_csv} not found.")
    with open(track_csv, newline="", encoding="utf-8") as f:
        track_rows = [r for r in csv.DictReader(f) if r["track"] == "D"]
    if not track_rows:
        sys.exit(f"ERROR: 0 track==D rows in {track_csv}.")
    track_rows.sort(key=lambda r: (r["cond"], r["id"]))

    post_relax_epa_csv = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "post_relax_epa.csv"
    if not post_relax_epa_csv.exists():
        sys.exit(f"ERROR: {post_relax_epa_csv} not found.")
    with open(post_relax_epa_csv, newline="", encoding="utf-8") as f:
        n_top_idx = {(r["id"], r["cond"]): int(r["N_top"]) for r in csv.DictReader(f)}

    novelty_unique, struct_utils, cut_topn = _import_novelty_pipeline()
    matcher = struct_utils.build_matcher(novelty_cfg)
    ref_buckets = novelty_unique.load_reference_buckets(config)

    # A-N7: verify at every actual application that A-N6 is not broken
    _a_n7_selfcheck(track_rows, out_dir, ref_buckets)

    rows_out: list[dict[str, Any]] = []
    n_status = {"judged": 0, "not_converged": 0, "missing_contcar": 0}
    bucket_sizes: dict[int, int] = {}

    for tr in track_rows:
        cand_id, cond, facet = tr["id"], tr["cond"], tr["facet"]
        key = (cand_id, cond)
        n_top_mace = n_top_idx.get(key)
        mace_novel = tr.get("novel_postrelax", "")
        mace_matched = tr.get("matched_ref_material_id", "")

        relax_dir = out_dir / "relax" / cond / cand_id

        base_row = {
            "id": cand_id, "cond": cond, "facet": facet,
            "N_top_mace": n_top_mace if n_top_mace is not None else "",
            "novel_postrelax_mace": mace_novel,
            "matched_ref_material_id_mace": mace_matched,
        }

        # Shared logic (used by apply/probe; the decision logic is not duplicated).
        judged = _rejudge_dft_relaxed_structure(
            relax_dir, nfix, ref_buckets, matcher, novelty_unique, struct_utils, cut_topn
        )
        n_status[judged["status"]] += 1

        if judged["status"] != "judged":
            rows_out.append({
                **base_row,
                "N_top_dft": "", "novel_postdft": "", "matched_ref_material_id_dft": "",
                "status": judged["status"],
            })
            continue

        # A-N5: no silent fallback. A mismatch raises an exception immediately.
        if n_top_mace is None:
            sys.exit(
                f"ERROR: id={cand_id} cond={cond} not found in {post_relax_epa_csv} "
                "(N_top lookup for A-N5)."
            )
        if judged["N_top_dft"] != n_top_mace:
            sys.exit(
                f"ERROR: A-N5 FAIL: id={cand_id} cond={cond} N_top_dft={judged['N_top_dft']} != "
                f"N_top(mace, {post_relax_epa_csv})={n_top_mace}."
            )

        bucket_sizes[judged["N_top_dft"]] = judged["bucket_size"]

        rows_out.append({
            **base_row,
            "N_top_dft": judged["N_top_dft"],
            "novel_postdft": judged["novel_postdft"],
            "matched_ref_material_id_dft": judged["matched_ref_material_id_dft"],
            "status": "judged",
        })

    out_csv = out_dir / "post_dft_novelty.csv"
    fieldnames = [
        "id", "cond", "facet", "N_top_mace", "N_top_dft",
        "novel_postrelax_mace", "novel_postdft",
        "matched_ref_material_id_mace", "matched_ref_material_id_dft", "status",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)
    print(f"[post-novelty][apply] wrote {len(rows_out)} row(s) -> {out_csv}")
    print(f"[post-novelty][apply] status counts: {n_status}")

    # A-N6: decide all, then aggregate and check
    # (do not stop sequentially. If even one bucket is 0, output all diagnostics before failing).
    print(f"[post-novelty][apply] reference bucket sizes by n_atoms (judged targets only): {bucket_sizes}")
    zero_buckets = sorted(n for n, sz in bucket_sizes.items() if sz == 0)
    if zero_buckets:
        sys.exit(
            f"ERROR: A-N6 FAIL: reference bucket empty for n_atoms in {zero_buckets} "
            "(automatically novel because there is nothing to compare with. A-N6)."
        )
    print("[post-novelty][apply] A-N6: PASS (no empty bucket among the judged targets)")

    n_not_judged = n_status["not_converged"] + n_status["missing_contcar"]
    print(f"[post-novelty][apply] A-N8: status != 'judged' count = {n_not_judged}")

    n_novel_postdft = sum(1 for r in rows_out if r["status"] == "judged" and r["novel_postdft"] is True)
    print(
        f"[post-novelty][apply] A-N9: number with novel==True even after DFT = {n_novel_postdft} / "
        f"{n_status['judged']} judged (track D total={len(track_rows)})"
    )
    for r in rows_out:
        if r["status"] == "judged" and r["novel_postdft"] is False:
            print(
                f"[post-novelty][apply]   healed-after-DFT: id={r['id']} cond={r['cond']} "
                f"matched_ref={r['matched_ref_material_id_dft']}"
            )


# --- mode: c13-probe (negative-control probe) --------------------


def run_c13_probe(config: dict[str, Any]) -> None:
    """Negative-control probe, from the review
    `docs/reviews/2026-08-13_post-dft-novelty-negative-control-gap.md` §3/§4
    of the missing negative control.

    Decide the **CONTCAR after DFT relaxation** of gen_37 of the healed group (the same structure as F-N2) by
    the same decision path as `run_apply` (`_rejudge_dft_relaxed_structure`; the logic
    is not duplicated and the shared function is reused), and measure `novel` /
    `matched_ref_material_id` / `N_top_dft` / the size of the reference bucket used.
    The value of F-N2 (MACE geometry, `post_dft_novelty_calibration.csv`) is
    read out as it is and shown side by side (not recomputed; reuse of an already fixed value).

    `post_dft_novelty.csv` and `post_dft_novelty_calibration.csv` are only read
    and never rewritten. The output is only `post_dft_novelty_c13_probe.csv` (1 row).
    The decision population of A-N9 (Track D, 18 structures) is not changed by this measurement
    (see the review).

    The interpretation (which of H1/H2 is supported) is not decided here (the interpretation based on the
    pre-registration of the review is the matter of the parent/user).
    """
    gen_id = _require_gen_id(config)
    out_dir = _dft_output_dir(gen_id)

    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None or "nfix" not in rg_cfg:
        sys.exit("ERROR: config missing 'evaluate.relax_generated.nfix'")
    nfix = rg_cfg["nfix"]

    pn_cfg = _post_novelty_cfg(config)
    probe_id = pn_cfg["f_n2_id"]
    probe_cond = pn_cfg["f_n2_cond"]

    # The fixed value of F-N2 (MACE geometry) is only read out from post_dft_novelty_calibration.csv
    # and not recomputed (read-only, not rewritten).
    calib_csv = out_dir / "post_dft_novelty_calibration.csv"
    if not calib_csv.exists():
        sys.exit(f"ERROR: {calib_csv} not found. Run --mode calibrate first.")
    with open(calib_csv, newline="", encoding="utf-8") as f:
        calib_by_check = {r["check"]: r for r in csv.DictReader(f)}
    if _CHECK_F_N2 not in calib_by_check:
        sys.exit(f"ERROR: {calib_csv} missing row for {_CHECK_F_N2!r}.")
    fn2_calib = calib_by_check[_CHECK_F_N2]
    if fn2_calib["id"] != probe_id or fn2_calib["cond"] != probe_cond:
        sys.exit(
            f"ERROR: {calib_csv}: the F-N2 row (id={fn2_calib['id']}, cond={fn2_calib['cond']}) "
            f"does not match config.dft.post_novelty (f_n2_id={probe_id}, f_n2_cond={probe_cond})."
        )

    post_relax_epa_csv = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "post_relax_epa.csv"
    if not post_relax_epa_csv.exists():
        sys.exit(f"ERROR: {post_relax_epa_csv} not found.")
    with open(post_relax_epa_csv, newline="", encoding="utf-8") as f:
        post_relax_idx = {(r["id"], r["cond"]): r for r in csv.DictReader(f)}
    key = (probe_id, probe_cond)
    if key not in post_relax_idx:
        sys.exit(f"ERROR: {key} not found in {post_relax_epa_csv}.")
    facet = post_relax_idx[key]["facet"]
    n_top_mace = int(post_relax_idx[key]["N_top"])

    novelty_unique, struct_utils, cut_topn = _import_novelty_pipeline()
    novelty_cfg = _require_novelty_cfg(config)
    matcher = struct_utils.build_matcher(novelty_cfg)
    ref_buckets = novelty_unique.load_reference_buckets(config)

    relax_dir = out_dir / "relax" / probe_cond / probe_id
    judged = _rejudge_dft_relaxed_structure(
        relax_dir, nfix, ref_buckets, matcher, novelty_unique, struct_utils, cut_topn
    )

    out_row = {
        "id": probe_id, "cond": probe_cond, "facet": facet,
        "N_top_mace": n_top_mace,
        "N_top_dft": judged["N_top_dft"] if judged["N_top_dft"] is not None else "",
        "novel_postrelax_mace": fn2_calib["novel"],
        "novel_postdft": judged["novel_postdft"] if judged["novel_postdft"] is not None else "",
        "matched_ref_material_id_mace": fn2_calib["matched_ref_material_id"],
        "matched_ref_material_id_dft": judged["matched_ref_material_id_dft"],
        "status": judged["status"],
        "ref_bucket_size": judged["bucket_size"] if judged["bucket_size"] is not None else "",
    }

    out_csv = out_dir / "post_dft_novelty_c13_probe.csv"
    fieldnames = [
        "id", "cond", "facet", "N_top_mace", "N_top_dft",
        "novel_postrelax_mace", "novel_postdft",
        "matched_ref_material_id_mace", "matched_ref_material_id_dft",
        "status", "ref_bucket_size",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerow(out_row)

    print(f"[post-novelty][c13-probe] wrote 1 row -> {out_csv}")
    print(f"[post-novelty][c13-probe] id={probe_id} cond={probe_cond} status={judged['status']}")
    print(f"[post-novelty][c13-probe] N_top_dft={out_row['N_top_dft']} N_top_mace={n_top_mace}")
    print(
        f"[post-novelty][c13-probe] novel_postdft={out_row['novel_postdft']} "
        f"matched_ref_material_id_dft={out_row['matched_ref_material_id_dft']!r} "
        f"ref_bucket_size={out_row['ref_bucket_size']}"
    )
    print(
        f"[post-novelty][c13-probe] F-N2(MACE geometry, from {calib_csv.name}): "
        f"novel={fn2_calib['novel']} matched_ref_material_id={fn2_calib['matched_ref_material_id']!r}"
    )


# --- dispatcher --------------------------------------------------------------


def run(config: dict[str, Any], mode: str) -> None:
    if mode == "calibrate":
        run_calibrate(config)
    elif mode == "regress":
        run_regress(config)
    elif mode == "apply":
        run_apply(config)
    elif mode == "c13-probe":
        run_c13_probe(config)
    else:
        sys.exit(
            f"ERROR: post_dft_novelty: unknown mode {mode!r} "
            "(must be calibrate|regress|apply|c13-probe)"
        )
