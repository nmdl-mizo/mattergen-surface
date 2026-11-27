#!/usr/bin/env python3
"""Stage 11 (DFT) entrypoint. Dispatches on --substage.

Invoked by `python runner.py --stage 11_dft --stage-args "--substage <X>"`
Direct execution is against project
convention (execution rules) but this script itself has no manifest-recording side effects of
its own -- that is runner.py's job.

--substage prep     : candidate selection + VASP input generation + job
                       script generation (statically, no submission).
                       `--track {D,healed,all}` selects which subset of the
                       10d candidates prep operates on.
                       CLI default follows project convention (no bare CLI
                       default value; project execution rule): if `--track` is
                       omitted, the value comes from `config.dft.track`.
--substage collect --track {D,healed} [--extra-ids id1,id2,...]
                     : parse SLURM-completed OUTCARs ->
                       dft_epa_{track}.csv + mace_vs_dft_stats_{track}.json.
                       `--track` is required (an exception if omitted; no
                       fallback to yaml/manifest). `selected` is
                       built directly from the rows of
                       `track_assignment.csv` whose `track`
                       column matches, by the pair `(id,cond)`
                       (`stage11_selection_manifest.json` is not read.
                       The initial version depended on a variable manifest, which made collect for Track D
                       impossible to run). The choices are aligned with prep and allow
                       `{D,healed,all,V}`, but selection based on track_assignment.csv
                       supports only `D`/`healed`
                       (`all`/`V` are undefined in collect and raise an exception).
                       `--extra-ids` has the same meaning as in `sp-prep-from-relax`
                       (explicitly adds a candidate outside the track by id; this time
                       `gen_37`).
                     : runtime helper invoked *by the array task script*
                       from inside a running SLURM job, after the relax
                       CONTCAR exists. Not part of the statge's own
                       prep/collect two-substage design (§3-1) but must be
                       reachable via this same entrypoint pattern so the
                       task script can call
                       `run.py --config ... --substage sp-from-relax ...`
                       consistently with the rest of the pipeline's
                       "no direct script execution" discipline is *not*
                       enforced for the array task (it runs on a compute
                       node outside runner.py's reach by design; see design
                       14 §3-1: job submission and monitoring are operated outside the stage).
--substage sp-prep-from-relax [--track {D,healed}] [--extra-ids id1,id2,...]
                               [--exclude-ids id1,id2,...]
                     : Recovery path (fix A / fix D). Recovery
                       path for the compute-node ase-missing failure
                       (see above): batch-generates SP inputs for all
                       relax-completed candidates of the given `--track`
                       (+ --extra-ids, - --exclude-ids) on the orchestrator
                       host (where ase resolves via PATH), instead of on the
                       compute node. `--track` defaults to 'D' if omitted
                       (backward-compatible with the r0/r1 call convention).
                       Only values in `collect._TRACK_ASSIGNMENT_SUPPORTED_
                       TRACKS` ('D'/'healed') are accepted; 'all'/'V' (valid
                       for `prep`) exit non-zero here (no
                       independent allow-list).
                       `--exclude-ids` removes ids from the confirmed target
                       set (e.g. 'gen_37' whose SP already exists); unknown/
                       ambiguous exclude ids exit non-zero.
                       Runs via `python runner.py --stage 11_dft` like
                       `prep`/`collect` (statically, no SLURM submission of
                       its own).
--substage post-novelty --mode {calibrate,regress,apply,c13-probe}
                     : Re-decision of novelty after DFT and calibration of the two novelty
                       thresholds. `--mode` is required
                       (no yaml counterpart. The same convention of a required
                       sub-selector as `--substage` itself. The prohibition of CLI defaults in the project execution rule
                       applies to tunable parameters,
                       and this argument is not one of them).
                       calibrate: calibration of the two thresholds (no DFT needed; run first).
                       regress:   check regression agreement with the existing novelty_unique_postrelax
                                  on all of topn/ (no DFT needed).
                       apply:     the actual decision on the CONTCARs after DFT relaxation (Track D, 18 structures)
                                  (assumes that calibrate has passed both).
--substage sigma-probe-prep
                     : Input preparation only (job submission is
                       out of scope). Re-scan the `sp/*/*/OUTCAR` of the existing Track D,
                       re-identify the candidate with the largest absolute -TS/atom
                       and copy its existing SP inputs (POSCAR/POTCAR/
                       KPOINTS), rewrite only the INCAR per arm
                       (sigma005/tetra),
                       and write to `sp_sigma_probe/{arm}/{cond}/{id}/`.
                       Nothing is written under `sp/`/`relax/`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import dft_utils
import make_inputs
import collect as collect_mod
import post_dft_novelty

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 11 (11_dft) entrypoint")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--substage", required=True,
        choices=[
            "prep", "collect", "sp-from-relax", "sp-prep-from-relax",
            "post-novelty", "sigma-probe-prep",
        ],
    )
    parser.add_argument("--id", default=None, help="candidate id (sp-from-relax only)")
    parser.add_argument("--cond", default=None, help="candidate cond (sp-from-relax only)")
    parser.add_argument(
        "--extra-ids", default=None,
        help=(
            "sp-prep-from-relax / collect: comma-separated candidate ids to add "
            "to the --track set (design 24 §3-1 for sp-prep-from-relax; design "
            "25 r1 §3-2 E-3 for collect, e.g. 'gen_37'). Omit for none."
        ),
    )
    parser.add_argument(
        "--exclude-ids", default=None,
        help=(
            "sp-prep-from-relax only (design 24 §3-5 D-1, r2): comma-separated "
            "candidate ids to remove from the --track (+ --extra-ids) target "
            "set after targets are confirmed, e.g. 'gen_37' when its SP is "
            "already generated from an earlier recovery run. Omit for none. "
            "Each id must exist among the confirmed targets and match exactly "
            "one (cond,id) pair; unknown/ambiguous ids exit non-zero (no "
            "silent skip, LESSONS C1)."
        ),
    )
    parser.add_argument(
        "--mode", default=None, choices=["calibrate", "regress", "apply", "c13-probe"],
        help=(
            "post-novelty only, required (design 22 §5): calibrate/regress/apply. "
            "'c13-probe' is the negative-control probe added 2026-08-13 (review "
            "docs/reviews/2026-08-13_post-dft-novelty-negative-control-gap.md), "
            "not part of design 22's original 3 modes. "
            "No yaml fallback (required sub-selector, same convention as --substage)."
        ),
    )
    parser.add_argument(
        "--track", default=None, choices=["D", "healed", "all", "V", "G"],
        help=(
            "prep: 'D' (default, via config.dft.track)/'healed'/'all' "
            "(design 20 §3.4), or 'V' (design 21 §3: stratified sampling + "
            "SP-only submission, a fully separate code path from D/healed/all). "
            "No bare CLI default; D/healed/all fall back to config.dft.track. "
            "'V' has no yaml default (must be given explicitly on the CLI). "
            "collect: required, no fallback of any kind (design 25 r1 E-3). "
            "Only 'D'/'healed' have defined collect semantics; 'all'/'V' exit "
            "with an error inside collect.py. "
            "'G' (design 38 §3-4: clean (110) / bulk E-V scan / dense-k single "
            "points / (110) candidates): prep requires --part; collect writes "
            "dft_trackg_energies.csv (no --part)."
        ),
    )
    parser.add_argument(
        "--part", default=None, choices=["ref", "ksp", "cand"],
        help=(
            "prep --track G only, required there (design 38 §3-4): 'ref' = "
            "clean_110 relax + bulk SP scan (16^3 x8) + bulk 20^3 SP; 'ksp' = "
            "clean_110 dense-k (7x9x1) SP from the clean_110 CONTCAR; 'cand' = "
            "(110) candidate relaxations (needs the 10g verdict; LESSONS C25). No yaml "
            "fallback. Giving --part with any other --track is an error."
        ),
    )
    args = parser.parse_args()

    config = dft_utils.load_config(args.config)

    if args.part is not None and not (args.substage == "prep" and args.track == "G"):
        sys.exit(
            "ERROR: --part is only valid with --substage prep --track G "
            "(design 38 §3-4)."
        )

    if args.substage == "prep":
        track = args.track
        if track == "G":
            if args.part is None:
                sys.exit(
                    "ERROR: --track G requires --part {ref,ksp,cand} "
                    "(design 38 §3-4; no yaml fallback)."
                )
            make_inputs.run_prep_track_g(config, args.part)
            return
        if track == "V":
            make_inputs.run_prep_track_v(config)
            return
        if track is None:
            track = config.get("dft", {}).get("track")
            if track is None:
                sys.exit(
                    "ERROR: --track not given and config.dft.track is unset "
                    "(design 20 §3.4; CLI default values are not allowed by "
                    "project convention, only yaml injection)."
                )
        make_inputs.run_prep(config, track=track)
    elif args.substage == "collect":
        if not args.track:
            sys.exit(
                "ERROR: --substage collect requires --track "
                "(design 25 r1 §3-2 E-3; no manifest/yaml fallback)."
            )
        extra_ids = [x for x in (args.extra_ids or "").split(",") if x]
        collect_mod.run_collect(config, track=args.track, extra_ids=extra_ids)
    elif args.substage == "sp-from-relax":
        if not args.id or not args.cond:
            sys.exit("ERROR: --substage sp-from-relax requires --id and --cond")
        make_inputs.build_sp_inputs_from_relax(config, args.id, args.cond)
    elif args.substage == "sp-prep-from-relax":
        extra_ids = [x for x in (args.extra_ids or "").split(",") if x]
        exclude_ids = [x for x in (args.exclude_ids or "").split(",") if x]
        # The default is --track D (backward compatible: the behaviour of existing calls
        # (calls without --track) must not change). The argparse default (None) of the shared
        # --track argument itself is used by the yaml fallback
        # branch of prep, so it is not changed.
        track = args.track if args.track is not None else "D"
        make_inputs.run_sp_prep_from_relax(
            config, extra_ids, track=track, exclude_ids=exclude_ids
        )
    elif args.substage == "post-novelty":
        if not args.mode:
            sys.exit("ERROR: --substage post-novelty requires --mode {calibrate,regress,apply}")
        post_dft_novelty.run(config, args.mode)
    elif args.substage == "sigma-probe-prep":
        make_inputs.run_prep_sigma_probe(config)
    else:  # pragma: no cover - argparse choices already restrict this
        sys.exit(f"ERROR: unknown --substage {args.substage!r}")


if __name__ == "__main__":
    main()
