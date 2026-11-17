#!/usr/bin/env python3
"""Stage 11 (DFT) entrypoint. Dispatches on --substage.

Invoked by `python runner.py --stage 11_dft --stage-args "--substage <X>"`
(design 14 §3-1). Direct execution is against project convention (CLAUDE.md
実行規律) but this script itself has no manifest-recording side effects of
its own -- that is runner.py's job.

--substage prep     : candidate selection + VASP input generation + job
                       script generation (statically, no submission).
                       `--track {D,healed,all}` selects which subset of the
                       10d candidates prep operates on (design 20 §3.4).
                       CLI default follows project convention (no bare CLI
                       default value; CLAUDE.md 実行規律): if `--track` is
                       omitted, the value comes from `config.dft.track`.
--substage collect --track {D,healed} [--extra-ids id1,id2,...]
                     : 設計図25 r1 §3-2 E-3。parse SLURM-completed OUTCARs ->
                       dft_epa_{track}.csv + mace_vs_dft_stats_{track}.json.
                       `--track` は必須（省略時は例外。yaml/manifestへの
                       フォールバックなし）。`selected` は
                       `track_assignment.csv` の `(id,cond)` の組で `track`
                       列が一致する行から直接構成する
                       （`stage11_selection_manifest.json` は読まない。
                       r0では可変manifestに依存しトラックDのcollectが
                       実行不能になる欠陥があった）。choicesはprepと揃えて
                       `{D,healed,all,V}` を許容するが、track_assignment.csv
                       ベースの選択は `D`/`healed` のみ対応
                       （`all`/`V`はcollectでは未定義・例外）。
                       `--extra-ids` は `sp-prep-from-relax` と同じ意味
                       （id指定でトラック外の候補を明示的に追加。今回は
                       `gen_37`）。
--substage sp-from-relax --id <id> --cond <cond>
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
                       14 §3-1 "SLURM への投入・監視はステージ外のジョブ運用").
--substage sp-prep-from-relax [--track {D,healed}] [--extra-ids id1,id2,...]
                               [--exclude-ids id1,id2,...]
                     : design 24 §3-1 (fix A) / §3-5 D-1 (fix D, r2). Recovery
                       path for the compute-node ase-missing failure (design
                       24 §2-1): batch-generates SP inputs for all
                       relax-completed candidates of the given `--track`
                       (+ --extra-ids, - --exclude-ids) on the orchestrator
                       host (where ase resolves via PATH), instead of on the
                       compute node. `--track` defaults to 'D' if omitted
                       (backward-compatible with the r0/r1 call convention).
                       Only values in `collect._TRACK_ASSIGNMENT_SUPPORTED_
                       TRACKS` ('D'/'healed') are accepted; 'all'/'V' (valid
                       for `prep`) exit non-zero here (design 24 §3-5 D-1
                       point 2, no independent allow-list, LESSONS C7).
                       `--exclude-ids` removes ids from the confirmed target
                       set (e.g. 'gen_37' whose SP already exists); unknown/
                       ambiguous exclude ids exit non-zero (LESSONS C1).
                       Runs via `python runner.py --stage 11_dft` like
                       `prep`/`collect` (statically, no SLURM submission of
                       its own).
--substage post-novelty --mode {calibrate,regress,apply,c13-probe}
                     : design 22 §3-1/§5. DFT 後 novelty 再判定と F-N1/F-N2
                       較正（設計図18 §5 のフェーズ4）。`--mode` は必須
                       （yaml 対応なし。`--substage` 自体と同じ「必須の
                       サブセレクタ」規約。CLAUDE.md 実行規律のCLIデフォルト
                       禁止はチューニング可能なパラメータに対するものであり、
                       本引数はそれに当たらない）。
                       calibrate: F-N1/F-N2 較正（DFT不要、先に実行）。
                       regress:   topn/ 全件で既存 novelty_unique_postrelax
                                  との回帰一致を確認（DFT不要）。
                       apply:     DFT 緩和後 CONTCAR（トラックD 18件）の
                                  本判定（calibrate が両方 PASS 済みが前提）。
--substage sigma-probe-prep
                     : 設計図25 §3-3 修正G（入力準備のみ。ジョブ投入は
                       スコープ外）。既存 Track D の `sp/*/*/OUTCAR` を
                       再走査して -TS/atom 絶対値最大の候補を再特定し
                       (A-E11)、その候補の既存SP入力(POSCAR/POTCAR/
                       KPOINTS)をコピー・INCARのみアーム別
                       (sigma005/tetra)に書き換えて
                       `sp_sigma_probe/{arm}/{cond}/{id}/` へ書く。
                       `sp/`/`relax/` 配下には一切書き込まない。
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
        # 設計図24 §3-5 D-2: 既定値は --track D（後方互換。既存の呼び出し方
        # （--track を与えない r0/r1 の呼び出し）が挙動を変えないこと）。共有
        # --track 引数自体の argparse 既定値（None）は prep の yaml フォール
        # バック分岐に使われているため変更しない。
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
