#!/usr/bin/env python3
"""Stage 11 `--substage prep` (and the runtime `sp-from-relax` helper called
by the array task script from inside a SLURM job).

Design reference: docs/design/14_stage11_dft.md §3-2.

設計図の欠陥について（実装者判断で対処。最終報告に明記）:
§3-2 点4f・§4 は per-structure 出力先を `inputs/<id>/` と書くが、
`id`（= `gen_<struct_idx>`）は Stage 7 の struct_idx が cond ごとに0始まりで
振られるため cond をまたいで一意ではない（10_evaluate/scripts/relax_generated.py
の docstring 内コメント、および本タスクの実測で確認: 37候補中5件が
別condで同一idを共有）。`<id>` のみをディレクトリ名にすると異なる2構造の
POSCAR/INCAR/... が同一ディレクトリに衝突し得る（サイレントなデータ破損）。
本実装は同一文書 §3-2 点4a が読み込みパスに使っている
`relax/converged/<cond>/<id>_relaxed.cif` と同じ `<cond>/<id>/` 階層を
書き込み側にも適用する（Stage 10 の全ステージが一貫して使う規約と同一）。
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from ase.io import read

import dft_utils
from collect import _TRACK_ASSIGNMENT_SUPPORTED_TRACKS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FACETS = ("111", "100", "110")


def _require_dft_cfg(config: dict[str, Any]) -> dict[str, Any]:
    dft_cfg = config.get("dft")
    if dft_cfg is None:
        sys.exit("ERROR: config missing 'dft' section")
    return dft_cfg


def _load_10d_outputs(gen_id: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    stats_dir = PROJECT_ROOT / "10_evaluate" / "stats"
    candidates_csv = stats_dir / f"dft_candidates_{gen_id}.csv"
    manifest_json = stats_dir / f"dft_selection_manifest_{gen_id}.json"
    if not candidates_csv.exists():
        sys.exit(f"ERROR: {candidates_csv} not found. Run Stage 10 (10d) first.")
    if not manifest_json.exists():
        sys.exit(f"ERROR: {manifest_json} not found. Run Stage 10 (10d) first.")

    with open(candidates_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(manifest_json, encoding="utf-8") as f:
        manifest10d = json.load(f)

    n_candidates = manifest10d.get("n_candidates")
    if n_candidates is None:
        sys.exit(f"ERROR: {manifest_json} missing 'n_candidates'")
    if len(rows) != n_candidates:
        sys.exit(
            f"ERROR: candidate CSV row count ({len(rows)}) != "
            f"dft_selection_manifest n_candidates ({n_candidates}) "
            f"(design 14 §3-2 point 1, W1 re-guard)."
        )

    bad_nonpt = [r["id"] for r in rows if int(r["n_nonPt"]) != 0]
    if bad_nonpt:
        sys.exit(
            f"ERROR: {len(bad_nonpt)} candidate row(s) have n_nonPt != 0 "
            f"(pure_pt violation, design 14 §3-2 point 2): {bad_nonpt[:5]}..."
        )
    return rows, manifest10d


_TRACK_ASSIGNMENT_COLUMNS = [
    "id", "cond", "facet", "epa_target", "epa_raw",
    "novel_prerelax", "unique_prerelax",
    "novel_postrelax", "unique_postrelax",
    "matched_ref_material_id", "track",
]


def _write_track_assignment_csv(
    out_dir: Path, track_d: list[dict[str, Any]], healed: list[dict[str, Any]]
) -> Path:
    """設計図20 §3.3: `track_assignment.csv`（トラックD 18件＋healed 19件＝37行、
    (cond, id) 昇順）を書く。トラックD/healed の正本リスト。"""
    combined = sorted(track_d + healed, key=lambda r: (str(r["cond"]), str(r["id"])))
    path = out_dir / "track_assignment.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_TRACK_ASSIGNMENT_COLUMNS)
        w.writeheader()
        for r in combined:
            w.writerow({
                "id": r["id"],
                "cond": r["cond"],
                "facet": r["facet"],
                "epa_target": r["epa_target"],
                "epa_raw": r["epa_raw"],
                "novel_prerelax": dft_utils.to_bool(r["novel"]),
                "unique_prerelax": dft_utils.to_bool(r["unique"]),
                "novel_postrelax": r["novel_postrelax"],
                "unique_postrelax": r["unique_postrelax"],
                "matched_ref_material_id": r["matched_ref_material_id"],
                "track": r["track"],
            })
    return path


def build_inputs_for_candidate(
    row: dict[str, str],
    config: dict[str, Any],
    out_dir: Path,
    inputs_dirname: str = "inputs",
    mode: str = "relax",
) -> None:
    """§3-2 point 4: build POSCAR/INCAR/KPOINTS/POTCAR/meta.json for one
    selected candidate's *relax* inputs (mode="relax", default).

    `inputs_dirname`/`mode` は設計図21 §3.5（トラックV 単点独立投入経路）
    のために追加した任意引数（既定値はトラックD/healed/all の既存呼び出しと
    完全に同じ挙動を保つ）。`inputs_dirname="inputs_trackv"` かつ
    `mode="sp"` で呼ぶと、MACE 緩和後 CIF から直接 SP 用 INCAR
    (`NSW=0, IBRION=-1`) の入力一式を `inputs_trackv/<cond>/<id>/` へ書く
    （`relax/` ディレクトリを参照しない。設計図21 §3.5 の明示指示: 「トラックD
    の inputs と同じ生成経路 = build_inputs_for_candidate()」を再利用）。
    """
    gen_id = config["registry"]["gen_id"]
    dft_cfg = _require_dft_cfg(config)
    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None or "nfix" not in rg_cfg:
        sys.exit("ERROR: config missing 'evaluate.relax_generated.nfix'")
    nfix = rg_cfg["nfix"]

    cand_id, cond, facet = row["id"], row["cond"], row["facet"]
    if facet not in FACETS:
        sys.exit(f"ERROR: unexpected facet {facet!r} for id={cand_id} cond={cond} (expected one of {FACETS})")

    src_cif = (
        PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "relax" / "converged" / cond / f"{cand_id}_relaxed.cif"
    )
    if not src_cif.exists():
        sys.exit(f"ERROR: {src_cif} not found (design 14 §3-0-1: must exist; silent fallback banned).")

    atoms = read(str(src_cif))
    n_atoms = len(atoms)
    fix_idx = dft_utils.fixed_atom_indices(atoms, nfix)

    dest_dir = out_dir / inputs_dirname / cond / cand_id
    dest_dir.mkdir(parents=True, exist_ok=True)

    dft_utils.write_selective_dynamics_poscar(atoms, fix_idx, dest_dir / "POSCAR")

    incar_params = dft_utils.build_incar_params(dft_cfg, mode=mode)
    (dest_dir / "INCAR").write_text(dft_utils.render_incar(incar_params))

    kmesh_cfg = dft_cfg.get("kmesh")
    centering = dft_cfg.get("kmesh_centering")
    if kmesh_cfg is None or centering is None:
        sys.exit("ERROR: config.dft missing 'kmesh'/'kmesh_centering'")
    if centering != "gamma":
        sys.exit(f"ERROR: config.dft.kmesh_centering={centering!r} != 'gamma' (design 14 §3-2 point 4d, D6)")
    mesh = kmesh_cfg.get(facet)
    if mesh is None:
        sys.exit(f"ERROR: config.dft.kmesh has no entry for facet {facet!r}")
    (dest_dir / "KPOINTS").write_text(dft_utils.render_kpoints_gamma(mesh))

    potcar_src = dft_utils.resolve_potcar_src(dft_cfg, element="Pt")
    dft_utils.assert_potcar_titel(potcar_src, expected_element="Pt")
    potcar_dst = dest_dir / "POTCAR"
    # 配布元 POTCAR は read-only モードで、shutil.copy はモードごと複製するため
    # prep 再実行時に自分の複製へ上書きできない。unlink してから内容のみコピーする（冪等化）
    if potcar_dst.exists():
        potcar_dst.unlink()
    shutil.copyfile(potcar_src, potcar_dst)
    potcar_dst.chmod(0o644)

    meta = {
        "id": cand_id,
        "cond": cond,
        "facet": facet,
        "src_cif": str(src_cif),
        "src_cif_sha256": dft_utils.sha256_file(src_cif),
        "n_atoms": n_atoms,
        "nfix": nfix,
        "n_movable": n_atoms - nfix,
        "fixed_atom_indices": sorted(int(i) for i in fix_idx.tolist()),
        "epa_raw_stage8": float(row["epa_raw"]),
        "epa_target": float(row["epa_target"]) if row.get("epa_target") not in (None, "") else None,
    }
    (dest_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def build_sp_inputs_from_relax(config: dict[str, Any], cand_id: str, cond: str) -> None:
    """Runtime helper invoked by the array task script (`--substage
    sp-from-relax`) after the relax OUTCAR/CONTCAR exist: cut the relaxed
    CONTCAR down to the top-N surface unit (same function as 10a, imported
    -- design 14 §3-2 point 5, C7) and write SP inputs into sp/<cond>/<id>/.
    """
    gen_id = config["registry"]["gen_id"]
    dft_cfg = _require_dft_cfg(config)
    rg_cfg = config.get("evaluate", {}).get("relax_generated")
    if rg_cfg is None or "nfix" not in rg_cfg or "n_top_range" not in rg_cfg:
        sys.exit("ERROR: config missing 'evaluate.relax_generated.nfix'/'n_top_range'")
    nfix = rg_cfg["nfix"]
    n_top_range = rg_cfg["n_top_range"]

    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    relax_dir = out_dir / "relax" / cond / cand_id
    contcar = relax_dir / "CONTCAR"
    if not contcar.exists():
        sys.exit(f"ERROR: {contcar} not found (relax must complete before sp-from-relax).")

    meta_path = out_dir / "inputs" / cond / cand_id / "meta.json"
    if not meta_path.exists():
        sys.exit(f"ERROR: {meta_path} not found (run prep first).")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    facet = meta["facet"]

    # design 14 §3-2 point 5: "cut_topn.py の同一切り出し関数（import。物理
    # コピー不可＝定義漂移防止、C7）"。10_evaluate/scripts を sys.path に足して
    # 正本モジュールをそのまま import する（コピー実装は作らない）。
    sys.path.insert(0, str(PROJECT_ROOT / "10_evaluate" / "scripts"))
    import cut_topn  # noqa: E402

    atoms = read(str(contcar), format="vasp")
    n = len(atoms) - nfix
    assert n_top_range[0] <= n <= n_top_range[1], (
        f"sp-from-relax: N_top={n} out of range {n_top_range} for id={cand_id} cond={cond} "
        f"(len(atoms)={len(atoms)}, nfix={nfix})"
    )
    top = cut_topn.cut_topn_atoms(atoms, n)

    sp_dir = out_dir / "sp" / cond / cand_id
    sp_dir.mkdir(parents=True, exist_ok=True)
    from ase.io import write

    write(str(sp_dir / "POSCAR"), top, format="vasp", direct=True, sort=False)

    incar_params = dft_utils.build_incar_params(dft_cfg, mode="sp")
    (sp_dir / "INCAR").write_text(dft_utils.render_incar(incar_params))

    kmesh_cfg = dft_cfg["kmesh"]
    mesh = kmesh_cfg.get(facet)
    if mesh is None:
        sys.exit(f"ERROR: config.dft.kmesh has no entry for facet {facet!r}")
    (sp_dir / "KPOINTS").write_text(dft_utils.render_kpoints_gamma(mesh))

    potcar_src = dft_utils.resolve_potcar_src(dft_cfg, element="Pt")
    shutil.copy(potcar_src, sp_dir / "POTCAR")

    sp_meta = {
        "id": cand_id, "cond": cond, "facet": facet,
        "n_top": len(top), "src_contcar": str(contcar),
    }
    (sp_dir / "meta.json").write_text(json.dumps(sp_meta, indent=2, ensure_ascii=False))
    print(f"[sp-from-relax] wrote {len(top)}-atom SP input -> {sp_dir}")


def run_sp_prep_from_relax(
    config: dict[str, Any],
    extra_ids: list[str],
    track: str = "D",
    exclude_ids: list[str] | None = None,
) -> None:
    """設計図24 §3-1（修正A）/ §3-5 D-1（修正D・r2）: 計算ノードの ase 不在障害
    からの回収経路。relax 完了済みの `track`（既定 "D"）に属する行 + `extra_ids`
    について、ase 依存の SP 入力生成（`build_sp_inputs_from_relax()`）を計算
    ノードではなく統括機でバッチ実行する。`run_prep_track_v()`（本ファイル
    :865 付近）と同じ「統括機バッチ化」パターン。既存の
    `build_sp_inputs_from_relax()` を import して呼ぶのみで、コピー実装は
    作らない（C7・定義漂移防止）。

    `exclude_ids`（r2 追加）: `track`+`extra_ids` で確定した targets から
    明示的に除外する id のリスト。除外id が targets に存在しない/曖昧な
    場合は sys.exit（silent skip 禁止・C1）。
    """
    exclude_ids = exclude_ids or []

    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")
    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id

    # 設計図24 §3-5 D-1 点2: 許容 track 値は collect.py の
    # _TRACK_ASSIGNMENT_SUPPORTED_TRACKS（現状 ("D", "healed")）を import して
    # 共有する（定義漂移防止・C7）。make_inputs.py 側に独自の許容リストは
    # 定義しない。未知の値は sys.exit（silent fallback禁止・C1）。
    if track not in _TRACK_ASSIGNMENT_SUPPORTED_TRACKS:
        sys.exit(
            f"ERROR: sp-prep-from-relax --track {track!r} is not supported "
            f"(expected one of {_TRACK_ASSIGNMENT_SUPPORTED_TRACKS}; "
            "design 24 §3-5 D-1)."
        )

    # 1a. track_assignment.csv から track == <track> の行を読む（ファイル順=既存
    #     stage11_id_list.csv の行順と一致することを実測確認済み。設計図24 A-3）。
    track_csv = out_dir / "track_assignment.csv"
    if not track_csv.exists():
        sys.exit(f"ERROR: {track_csv} not found.")
    with open(track_csv, newline="", encoding="utf-8") as f:
        track_rows = list(csv.DictReader(f))

    targets: list[tuple[str, str]] = []  # (cond, id), track_assignment.csv 順
    for r in track_rows:
        if r.get("track") == track:
            targets.append((r["cond"], r["id"]))

    # 1b. extra_ids を追加（CLI で与えられた順）。track_assignment.csv に
    #     存在しなければ ERROR 終了（silent skip 禁止・C1）。
    for extra_id in extra_ids:
        matches = [r for r in track_rows if r["id"] == extra_id]
        if not matches:
            sys.exit(
                f"ERROR: --extra-ids id {extra_id!r} not found in {track_csv}"
            )
        if len(matches) > 1:
            # track_assignment.csv は id が cond をまたいで重複しうる（本ファイル
            # 冒頭のモジュール docstring 参照）。extra_ids は id のみの指定なので、
            # 一意に定まらない場合は誤った cond を選びうる。silent fallback せず停止する。
            sys.exit(
                f"ERROR: --extra-ids id {extra_id!r} is ambiguous in {track_csv} "
                f"({len(matches)} rows share this id across different cond); "
                "cannot disambiguate automatically."
            )
        r = matches[0]
        targets.append((r["cond"], r["id"]))

    # 1c. 重複は ERROR 終了（silent dedup 禁止・C1）。
    seen: set[tuple[str, str]] = set()
    dupes: list[tuple[str, str]] = []
    for t in targets:
        if t in seen:
            dupes.append(t)
        seen.add(t)
    if dupes:
        sys.exit(f"ERROR: duplicate target(s) in sp-prep-from-relax: {dupes}")

    # 1d.【r2 追加】exclude_ids を targets 確定後に除外する（設計図24 §3-5 D-1
    #     点3）。除外id が targets に存在しない/曖昧な場合は sys.exit
    #     （silent skip 禁止・C1）。書き込みはまだ一切行っていない段階
    #     （手順1・§5 段階5-1 の切り分け表どおり）。
    excluded_records: list[dict[str, str]] = []
    for ex_id in exclude_ids:
        ex_matches = [t for t in targets if t[1] == ex_id]
        if not ex_matches:
            sys.exit(
                f"ERROR: --exclude-ids id {ex_id!r} not found among targets "
                f"for track={track!r} (extra_ids={extra_ids})"
            )
        if len(ex_matches) > 1:
            sys.exit(
                f"ERROR: --exclude-ids id {ex_id!r} matches multiple targets "
                f"{ex_matches}; cannot disambiguate automatically."
            )
        ex_cond, ex_cid = ex_matches[0]
        excluded_records.append({"id": ex_cid, "cond": ex_cond})
        targets.remove(ex_matches[0])
    if excluded_records:
        print(
            "[sp-prep-from-relax] excluded "
            f"{len(excluded_records)} id(s) via --exclude-ids: "
            f"{[r['id'] for r in excluded_records]}"
        )

    # 2. 実在ガード + 収束の実体検査（表層マーカでなく OUTCAR 本文。C2）。
    #    1件でも欠ければ即 sys.exit（スキップ禁止・C1）。書き込みは一切行わない
    #    ので、この段階で全件検査を先に済ませてから 3./4. へ進む。
    for cond, cid in targets:
        relax_dir = out_dir / "relax" / cond / cid
        contcar = relax_dir / "CONTCAR"
        outcar = relax_dir / "OUTCAR"
        if not contcar.exists() or not outcar.exists():
            sys.exit(f"ERROR: relax artifacts missing for {cond}/{cid} (expected {contcar} and {outcar})")
        outcar_text = outcar.read_text(errors="ignore")
        if "reached required accuracy" not in outcar_text:
            sys.exit(
                f"ERROR: relax not converged for {cond}/{cid} "
                f"('reached required accuracy' not found in {outcar})"
            )

    # 3. sp/ の非空チェック（既存生成物の黙示上書き禁止）。1ファイルでもあれば
    #    ERROR 終了する。これも全件を書き込み開始前に検査する。
    for cond, cid in targets:
        sp_dir = out_dir / "sp" / cond / cid
        if sp_dir.exists() and any(p.is_file() for p in sp_dir.rglob("*")):
            sys.exit(
                f"ERROR: {sp_dir} already contains file(s); refusing to silently "
                "overwrite existing SP inputs. Remove them explicitly (with user "
                "approval) before re-running sp-prep-from-relax."
            )

    # 4. 既存の build_sp_inputs_from_relax() をそのまま呼ぶ（コピー禁止・C7）。
    summary_records: list[dict[str, Any]] = []
    for cond, cid in targets:
        build_sp_inputs_from_relax(config, cid, cond)
        sp_dir = out_dir / "sp" / cond / cid
        with open(sp_dir / "meta.json", encoding="utf-8") as f:
            sp_meta = json.load(f)
        contcar = out_dir / "relax" / cond / cid / "CONTCAR"
        summary_records.append({
            "id": cid,
            "cond": cond,
            "facet": sp_meta["facet"],
            "n_top": sp_meta["n_top"],
            "contcar_sha256": dft_utils.sha256_file(contcar),
        })

    # 5. array 用 id リスト CSV（既存 stage11_id_list.csv と同一カラムレイアウト。
    #    行順 = targets の順（= array index と 1:1 対応する正本）。
    #    【r2】track=D は既存ファイル名を維持（後方互換）。track!=D（healed 等）
    #    は設計図24 §4-2 が列挙する track サフィックス付きファイル名を使う
    #    （healed: stage11_sp_recovery_healed_id_list.csv /
    #    sp_prep_recovery_healed_summary.json）。この命名規則自体は §3-5/§3-6
    #    の疑似コードに明記が無く §4-2 の成果物表から逆算した（実装者判断）。
    name_suffix = "" if track == "D" else f"_{track}"
    id_list_path = out_dir / f"stage11_sp_recovery{name_suffix}_id_list.csv"
    with open(id_list_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["array_index", "id", "cond", "facet"])
        for i, rec in enumerate(summary_records):
            w.writerow([i, rec["id"], rec["cond"], rec["facet"]])
    print(f"[sp-prep-from-relax] wrote {id_list_path} ({len(summary_records)} rows)")

    # 6. 生成サマリ(provenance)を JSON へ。id/cond/facet/n_top/CONTCAR sha256、
    #    および除外した id の列挙（設計図24 §3-5 D-1 点3）を記録する。
    summary_path = out_dir / f"sp_prep_recovery{name_suffix}_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "gen_id": gen_id,
                "track": track,
                "n": len(summary_records),
                "targets": summary_records,
                "excluded_ids": excluded_records,
            },
            indent=2, ensure_ascii=False,
        )
    )
    print(f"[sp-prep-from-relax] wrote {summary_path}")
    print(
        f"[sp-prep-from-relax] {len(summary_records)} SP input set(s) generated "
        f"under {out_dir / 'sp'}"
    )


def _write_job_scripts(
    config: dict[str, Any], gen_id: str, selected: list[dict[str, str]],
    pilot: dict[str, str], out_dir: Path,
) -> None:
    """§3-2 point 5-6: array task script + sbatch header + id-list + README."""
    jobs_dir = PROJECT_ROOT / "11_dft" / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "logs").mkdir(parents=True, exist_ok=True)

    dft_cfg = _require_dft_cfg(config)
    slurm_cfg = dft_cfg.get("slurm")
    if slurm_cfg is None:
        sys.exit("ERROR: config.dft.slurm is unset")
    required_slurm_keys = [
        "partition", "nodes", "ntasks", "array_throttle",
        "remote_project_root", "remote_verify_job",
    ]
    missing = [k for k in required_slurm_keys if k not in slurm_cfg]
    if missing:
        sys.exit(f"ERROR: config.dft.slurm missing key(s): {missing}")

    vasp_bin = config.get("external", {}).get("vasp", {}).get("bin")
    if not vasp_bin:
        sys.exit("ERROR: config.external.vasp.bin is unset")

    # 設計図24 §3-4 C-2: 計算ノード上で ase を要する sp-from-relax 呼び出し用の
    # conda 環境（外部依存。silent fallback禁止・C1）。
    compute_python_cfg = config.get("external", {}).get("compute_python", {})
    compute_python_conda_sh = compute_python_cfg.get("conda_sh")
    compute_python_env_name = compute_python_cfg.get("env_name")
    if not compute_python_conda_sh or not compute_python_env_name:
        sys.exit(
            "ERROR: config.external.compute_python.{conda_sh,env_name} is unset"
        )

    # バグ修正（2026-08-09、job 1691579 RaisedSignal:53 の実測障害への対処）:
    # jobs/ 配下の sbatch・タスクスクリプトは SLURM 計算ノード（nfsxx-in 配下）上で
    # 実行されるが、そのノードには統括機ローカルの `${PROJECT_ROOT}/...`
    # (=PROJECT_ROOT) は存在しない（実在するのは `${PROJECT_ROOT}/...`）。
    # PROJECT_ROOT 由来の全パスをリモート実体パスへ描画時に置換する。
    # VASP バイナリ（external.vasp.bin）は元々 nfsxx-in ネイティブなパスのため対象外。
    remote_root = slurm_cfg["remote_project_root"]
    remote_verify_job_sh = slurm_cfg["remote_verify_job"]

    def _remotify(local_path: Path) -> str:
        s = str(local_path)
        prefix = str(PROJECT_ROOT)
        if not s.startswith(prefix):
            sys.exit(
                f"ERROR: _remotify: path {s!r} does not start with local PROJECT_ROOT "
                f"{prefix!r}; cannot rewrite to remote_project_root (silent fallback禁止)."
            )
        return remote_root + s[len(prefix):]

    # id-list: 1 line per selected candidate, in stable (dropped-preserving)
    # order = the `selected` list order (already the manifest order). This
    # is the array-index <-> (id,cond) mapping (design 14 §3-2 point 6:
    # "--array=0-(n_selected-1)").
    id_list_path = out_dir / "stage11_id_list.csv"
    with open(id_list_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["array_index", "id", "cond", "facet"])
        for i, r in enumerate(selected):
            w.writerow([i, r["id"], r["cond"], r["facet"]])

    pilot_idx = next(i for i, r in enumerate(selected) if r["id"] == pilot["id"] and r["cond"] == pilot["cond"])

    config_path = PROJECT_ROOT / "config" / "pipeline.yaml"
    scripts_dir = PROJECT_ROOT / "11_dft" / "scripts"

    task_script = jobs_dir / "task_relax_sp.sh"
    task_script.write_text(f"""#!/bin/bash
# Stage 11 array task: VASP relax -> [NSW消尽なら1回だけ継続] -> 収束検査(実体)
# -> cut+SP入力生成 -> VASP SP -> 完了マーカ。
# design 14 §3-2 point 5, §3-0-4, §5b(i)(ii)/A5・A21・A25。
# 本スクリプトは SLURM 計算ノード（nfsxx-in 配下）上で実行されるため、
# 全パスは remote_project_root/remote_verify_job（config.dft.slurm）由来の
# リモート実体パスで描画する（統括機ローカルの PROJECT_ROOT は使わない）。
#
# 使い方: sbatch relax_sp_array.sbatch が --array=0-{len(selected) - 1} で
# 起動し、SLURM_ARRAY_TASK_ID を本スクリプトの $1 に渡す。
set -euo pipefail

module load intel/2023.2.0
module load intelmpi/2021.10.0
export LD_LIBRARY_PATH=/opt/intel/oneapi/mkl/2021.3.0/lib/intel64:${{LD_LIBRARY_PATH:-}}
export SBATCH_CPU_BIND=socket

TASK_IDX="$1"
ROOT="{_remotify(PROJECT_ROOT)}"
GEN_ID="{gen_id}"
CONFIG="{_remotify(config_path)}"
VASP_BIN="{vasp_bin}"
ID_LIST="$ROOT/11_dft/output/$GEN_ID/stage11_id_list.csv"
SCRIPTS_DIR="{_remotify(scripts_dir)}"
VERIFY_JOB_SH="{remote_verify_job_sh}"
NTASKS="${{SLURM_NTASKS:?}}"

LINE_NO=$((TASK_IDX + 2))  # +1 for header, +1 for 1-index
LINE=$(sed -n "${{LINE_NO}}p" "$ID_LIST")
if [ -z "$LINE" ]; then
    echo "ERROR: no id-list row for array_index=$TASK_IDX in $ID_LIST" >&2
    exit 1
fi
ID=$(echo "$LINE" | cut -d, -f2)
COND=$(echo "$LINE" | cut -d, -f3)

INPUTS_DIR="$ROOT/11_dft/output/$GEN_ID/inputs/$COND/$ID"
RELAX_DIR="$ROOT/11_dft/output/$GEN_ID/relax/$COND/$ID"
SP_DIR="$ROOT/11_dft/output/$GEN_ID/sp/$COND/$ID"
mkdir -p "$RELAX_DIR" "$SP_DIR"

# --- relax ---
cp "$INPUTS_DIR"/POSCAR "$INPUTS_DIR"/INCAR "$INPUTS_DIR"/KPOINTS "$INPUTS_DIR"/POTCAR "$RELAX_DIR"/
cd "$RELAX_DIR"
mpirun -np "$NTASKS" "$VASP_BIN" > vasp_relax.log 2>&1

# --- NSW消尽時、1回だけCONTCAR->POSCARで継続緩和（design 14 §3-0-4） ---
NSW=$(python3 -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['dft']['nsw_relax'])")
N_IONIC=$(python3 "$SCRIPTS_DIR/dft_utils.py" count-ionic-steps --oszicar "$RELAX_DIR/OSZICAR")
CONTINUATION_USED=0
if [ "$N_IONIC" -ge "$NSW" ]; then
    echo "[task $TASK_IDX] NSW exhausted (n_ionic=$N_IONIC >= NSW=$NSW); continuing once from CONTCAR"
    cp OUTCAR OUTCAR.attempt1
    cp OSZICAR OSZICAR.attempt1
    cp CONTCAR POSCAR
    mpirun -np "$NTASKS" "$VASP_BIN" > vasp_relax_continue.log 2>&1
    CONTINUATION_USED=1
fi
echo "$CONTINUATION_USED" > "$RELAX_DIR/CONTINUATION_USED"

# --- 実体検査(verify_job.sh を第一候補として流用。ログに残す。判定はcollect.pyが行う) ---
bash "$VERIFY_JOB_SH" -t vasp -d "$RELAX_DIR" || true

# --- SP入力生成(cut_topn.pyの同一切り出し関数をimport) ---
# 設計図24 §3-3: 計算ノードの PATH 上の python3(miniconda3 base) には ase が無いため、
# ase を持つ自分の conda 環境を subshell 内でのみ activate して呼ぶ。
# subshell に閉じることで、後続 :69 の mpirun/VASP 実行環境を汚染しない。
(
  source {compute_python_conda_sh}
  conda activate {compute_python_env_name}
  python3 "$SCRIPTS_DIR/run.py" --config "$CONFIG" --substage sp-from-relax --id "$ID" --cond "$COND"
)

# --- sp ---
cd "$SP_DIR"
mpirun -np "$NTASKS" "$VASP_BIN" > vasp_sp.log 2>&1
bash "$VERIFY_JOB_SH" -t vasp -d "$SP_DIR" || true

# --- 完了マーカ(成果物>0ガード付き。OUTCAR実在+エネルギー行パース成功を条件。B3/A21相当) ---
python3 "$SCRIPTS_DIR/dft_utils.py" write-task-done-marker --relax-dir "$RELAX_DIR" --sp-dir "$SP_DIR"
""")
    task_script.chmod(0o755)

    remote_jobs_dir = _remotify(jobs_dir)
    remote_project_root_str = _remotify(PROJECT_ROOT)
    remote_out_dir = _remotify(out_dir)

    sbatch_path = jobs_dir / "relax_sp_array.sbatch"
    sbatch_path.write_text(f"""#!/bin/bash
#SBATCH --job-name=stage11_dft_{gen_id}
#SBATCH --partition={slurm_cfg['partition']}
#SBATCH --nodes={slurm_cfg['nodes']}
#SBATCH --ntasks={slurm_cfg['ntasks']}
#SBATCH --array=0-{len(selected) - 1}%{slurm_cfg['array_throttle']}
#SBATCH --output={remote_jobs_dir}/logs/%x_%A_%a.out
#SBATCH --error={remote_jobs_dir}/logs/%x_%A_%a.err
# NOTE: --time is intentionally omitted (LESSONS D3: xx is a non-GPU/nfsxx
# partition; --time is not attached there).
# NOTE: 本ファイルは SLURM 計算ノード上で実行されるため、パスはすべて
# dft.slurm.remote_project_root 由来（統括機ローカルのマウントパスとは異なる）。

set -euo pipefail
cd "{remote_project_root_str}"
bash "{remote_jobs_dir}/task_relax_sp.sh" "$SLURM_ARRAY_TASK_ID"
""")
    sbatch_path.chmod(0o755)

    readme_path = jobs_dir / "README.md"
    readme_path.write_text(f"""# Stage 11 DFT ジョブ運用（gen_id={gen_id}）

生成元: `11_dft/scripts/make_inputs.py`（`--substage prep`）。投入・監視は
本ステージのスコープ外（jobrunner が別途行う。design 14 §3-1・本タスクの
実装指示スコープ外）。

**パス注意**: 本ファイルの手順は `ssh nfsxx-in` 経由（`dft.slurm.remote_project_root`=
`{remote_root}` 基準）で統一している。統括機ローカルのマウントパスとは別パスであり、
SLURM 計算ノードからは統括機ローカルパスは見えない
（job 1691579 RaisedSignal:53 の原因）。`runner.py`/`gates.py` は設計上
統括機で実行する軽処理のため、リポジトリルートで実行するコマンドのみ相対パス。

## パイロット投入（設計図14 §3-0-5・§9-1 G11-5。array_index={pilot_idx}, id={pilot['id']}, cond={pilot['cond']}）

```bash
ssh nfsxx-in "cd {remote_project_root_str}/11_dft/jobs && sbatch --array={pilot_idx} relax_sp_array.sbatch"
```

完了後、検収:

```bash
ssh nfsxx-in "bash {remote_verify_job_sh} -t vasp -d {remote_out_dir}/relax/{pilot['cond']}/{pilot['id']}"
ssh nfsxx-in "bash {remote_verify_job_sh} -t vasp -d {remote_out_dir}/sp/{pilot['cond']}/{pilot['id']}"
python3 runner.py --stage 11_dft --stage-args "--substage collect"   # 統括機で実行（design 14 §3-1）
python3 gates.py --stage 11_dft   # G11-5 が PASS(<=0.050) / FLAG(0.050-0.100) / FAIL(>0.100) を判定
```

G11-5 が FAIL なら本投入せず停止しユーザー判断を仰ぐ（design 14 §9-3）。
FLAG ならユーザー報告のうえ投入判断。PASS なら下記の本投入へ進んでよい。

## 本投入（全 {len(selected)} 件、array_index=0-{len(selected) - 1}）

```bash
ssh nfsxx-in "cd {remote_project_root_str}/11_dft/jobs && sbatch relax_sp_array.sbatch"
```

同時実行数は `dft.slurm.array_throttle`={slurm_cfg['array_throttle']}（partition `{slurm_cfg['partition']}` の
物理ノード数に合わせた実装者判断）。

## 収束失敗時（design 14 §3-0-4）

NSW 消尽時はタスクスクリプトが CONTCAR→POSCAR で自動的に1回だけ継続する。
2回目も未収束なら `status=nonconverged` として collect.py が除外する
（実装者による追加リトライ・閾値変更は禁止）。

## 監視上の注意（LESSONS B4(2), D4）

- プロセス生存監視に `ssh <node> "pgrep -f ..."` を使わない。squeue/sacct と
  ログ末尾マーカ（`{{cond}}/{{id}}/CONTINUATION_USED`, `sp/{{cond}}/{{id}}/DFT_TASK_DONE`）で判定する。
- array の scancel は個別タスク指定（`<jobid>_<task>`）のみ。親ID指定で
  RUNNING中の他タスクを巻き込まない。

## 各 id の割当（array_index -> id,cond,facet）

`{remote_out_dir}/stage11_id_list.csv`（nfsxx-in側）/ 統括機では
リポジトリルート相対で `11_dft/output/{gen_id}/stage11_id_list.csv`
（NFS共有につき内容は同一）を参照。
""")

    for f in (task_script, sbatch_path, readme_path):
        text = f.read_text(encoding="utf-8")
        if "${NFS_MOUNT_LOCAL}/" in text:
            sys.exit(
                f"ERROR: {f} still contains a local '${NFS_MOUNT_LOCAL}/' path after remote-path "
                "rewriting (self-check failed; silent fallback禁止). Fix _write_job_scripts()."
            )

    print(f"[prep] wrote job scripts -> {jobs_dir} (task_relax_sp.sh, relax_sp_array.sbatch, README.md)")


def run_prep(config: dict[str, Any], track: str) -> None:
    """設計図20 §3.4: `track` は 'D' (既定) / 'healed' / 'all'。

    'D'/'healed' は緩和後 novelty（`dft_utils.split_candidates_by_postrelax_novelty`）
    で確定した部分集合を**間引かずに全数**使う
    （`stratified_rank_spacing_select()` はトラックD には適用しない。18件
    全数・不可侵）。'all' の場合のみ従来どおり `stratified_rank_spacing_select()`
    を 37 件へ適用する経路を保つ。
    """
    if track not in ("D", "healed", "all"):
        sys.exit(f"ERROR: run_prep: unknown track {track!r} (expected 'D'/'healed'/'all')")

    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    rows, manifest10d = _load_10d_outputs(gen_id)
    n_from_10d = manifest10d["n_candidates"]

    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # 設計図20 §3.2/§3.3: 緩和後 novelty によるトラックD/healed の id 確定
    # + 正本 track_assignment.csv の出力（--track の値に関わらず常に書く）。
    postrelax_idx = dft_utils.load_postrelax_novelty(gen_id, config)
    track_d, healed = dft_utils.split_candidates_by_postrelax_novelty(rows, postrelax_idx)
    track_assignment_path = _write_track_assignment_csv(out_dir, track_d, healed)
    print(
        f"[prep] wrote {track_assignment_path} "
        f"(track_d={len(track_d)}, healed={len(healed)})"
    )

    dft_cfg = _require_dft_cfg(config)
    n_max = dft_cfg.get("n_max_candidates")
    if n_max is None:
        sys.exit("ERROR: config.dft.n_max_candidates is unset")

    if track == "D":
        selected, dropped = list(track_d), []
        rule = "track_d_full_no_trim_v1"
    elif track == "healed":
        selected, dropped = list(healed), []
        rule = "track_healed_full_no_trim_v1"
    else:  # "all"
        selected, dropped = dft_utils.stratified_rank_spacing_select(rows, n_max)
        rule = "stratified_rank_spacing_v1"
    pilot = dft_utils.select_pilot(selected)

    manifest = {
        "gen_id": gen_id,
        "track": track,
        "n_from_10d": n_from_10d,
        "n_track_d": len(track_d),
        "n_healed": len(healed),
        "n_selected": len(selected),
        "n_max": n_max,
        "rule": rule,
        "pilot_id": pilot["id"],
        "pilot_cond": pilot["cond"],  # 実装者判断追加(id が cond をまたいで一意でないため。最終報告参照)
        "selected_ids": [r["id"] for r in selected],
        "dropped_ids": [r["id"] for r in dropped],
        "selected": [
            {"id": r["id"], "cond": r["cond"], "facet": r["facet"], "epa_raw": float(r["epa_raw"])}
            for r in selected
        ],
        "dropped": [
            {"id": r["id"], "cond": r["cond"], "facet": r["facet"], "epa_raw": float(r["epa_raw"])}
            for r in dropped
        ],
    }
    manifest_path = out_dir / "stage11_selection_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[prep] wrote {manifest_path} (n_from_10d={n_from_10d}, n_selected={len(selected)}, n_max={n_max})")

    for row in selected:
        build_inputs_for_candidate(row, config, out_dir)
    print(f"[prep] wrote inputs/ for {len(selected)} candidate(s) -> {out_dir / 'inputs'}")

    _write_job_scripts(config, gen_id, selected, pilot, out_dir)


# --- track V: stratified sampling + SP-only submission (design 21) ---------
#
# 完全に独立した経路（母集団・出力ファイル・ジョブスクリプトのいずれもトラック
# D/healed/all とは別物）。run_prep() 本体には一切手を入れない（走行中の
# トラックD ジョブへの影響を避けるため。設計図21 §6 禁止事項）。

_TRACK_V_ASSIGNMENT_COLUMNS = [
    "cell_facet", "cell_band", "cell_novelty", "cell_n_total", "rank_index",
    "id", "cond", "facet", "epa_target", "EPA_post", "novel", "unique", "selected",
]


def _write_track_v_assignment_csv(
    out_dir: Path,
    cells: dict[tuple[str, str, str], list[dict[str, Any]]],
    n_per_cell: int,
) -> tuple[Path, list[dict[str, Any]]]:
    """設計図21 §3.4: `track_v_assignment.csv` を書く。18セル全部の行を出す
    （非空セルは各 `n_per_cell` 行、空セルは `cell_n_total=0`/`id=""` の1行、
    `selected=False`）。

    Returns:
        (path, selected_rows): `selected_rows` は
        `[{"cell": "<facet>_<band>_<novelty>", "id", "cond", "facet"}, ...]`
        （`stage11_track_v_id_list.csv` 生成用。走査順 = array_index 順）。
    """
    path = out_dir / "track_v_assignment.csv"
    selected_rows: list[dict[str, Any]] = []
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_TRACK_V_ASSIGNMENT_COLUMNS)
        w.writeheader()
        for facet in dft_utils.TRACK_V_FACETS:
            for band in dft_utils.TRACK_V_BANDS:
                for novelty in dft_utils.TRACK_V_NOVELTIES:
                    rows = cells[(facet, band, novelty)]
                    cell_n_total = len(rows)
                    if cell_n_total == 0:
                        w.writerow({
                            "cell_facet": facet, "cell_band": band, "cell_novelty": novelty,
                            "cell_n_total": 0, "rank_index": "", "id": "", "cond": "",
                            "facet": "", "epa_target": "", "EPA_post": "", "novel": "",
                            "unique": "", "selected": False,
                        })
                        continue
                    picks = dft_utils.rank_spacing_pick(rows, n_per_cell)
                    for rank_index, r in enumerate(picks):
                        w.writerow({
                            "cell_facet": facet, "cell_band": band, "cell_novelty": novelty,
                            "cell_n_total": cell_n_total, "rank_index": rank_index,
                            "id": r["id"], "cond": r["cond"], "facet": r["facet"],
                            "epa_target": r["epa_target"], "EPA_post": r["EPA_post"],
                            "novel": r["novel"], "unique": r["unique"], "selected": True,
                        })
                        selected_rows.append({
                            "cell": f"{facet}_{band}_{novelty}",
                            "id": r["id"], "cond": r["cond"], "facet": r["facet"],
                        })
    return path, selected_rows


def _write_track_v_id_list_csv(out_dir: Path, selected_rows: list[dict[str, Any]]) -> Path:
    """設計図21 §3.5: `stage11_track_v_id_list.csv`
    (`array_index,id,cond,facet,cell`)。array_index は `selected_rows` の
    走査順（= `_write_track_v_assignment_csv()` の cell 走査順）。設計図20と
    同じ `LINE_NO=TASK_IDX+2` 索引形式で読めるように、通常の1ヘッダCSVで書く
    （独自形式を発明しない。LESSONS C16）。
    """
    path = out_dir / "stage11_track_v_id_list.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["array_index", "id", "cond", "facet", "cell"])
        for i, r in enumerate(selected_rows):
            w.writerow([i, r["id"], r["cond"], r["facet"], r["cell"]])
    return path


def _remotify_path(local_path: Path, remote_root: str) -> str:
    """PROJECT_ROOT 配下のローカル絶対パスを `remote_root` 基準のリモート
    実体パスへ書き換える（`_write_job_scripts()` 内の同名ロジックの独立コピー。
    トラックD の生成経路には一切触れない。job 1691579 RaisedSignal:53 の
    原因と同じ問題[SLURM計算ノードから統括機ローカルパスが見えない]を防ぐ）。
    """
    s = str(local_path)
    prefix = str(PROJECT_ROOT)
    if not s.startswith(prefix):
        sys.exit(
            f"ERROR: _remotify_path: path {s!r} does not start with local "
            f"PROJECT_ROOT {prefix!r}; cannot rewrite to remote_project_root "
            "(silent fallback禁止)."
        )
    return remote_root + s[len(prefix):]


def _write_track_v_job_scripts(
    config: dict[str, Any], gen_id: str, selected_rows: list[dict[str, Any]], out_dir: Path,
) -> None:
    """設計図21 §3.5: `task_sp_only.sh` + `sp_only_array.sbatch` を書く。
    `task_relax_sp.sh`/`relax_sp_array.sbatch`（トラックD/healed/all）とは
    別ファイルであり、それらには一切触れない。"""
    jobs_dir = PROJECT_ROOT / "11_dft" / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "logs").mkdir(parents=True, exist_ok=True)

    dft_cfg = _require_dft_cfg(config)
    slurm_cfg = dft_cfg.get("slurm")
    if slurm_cfg is None:
        sys.exit("ERROR: config.dft.slurm is unset")
    required_slurm_keys = [
        "partition", "nodes", "ntasks", "array_throttle",
        "remote_project_root", "remote_verify_job",
    ]
    missing = [k for k in required_slurm_keys if k not in slurm_cfg]
    if missing:
        sys.exit(f"ERROR: config.dft.slurm missing key(s): {missing}")

    vasp_bin = config.get("external", {}).get("vasp", {}).get("bin")
    if not vasp_bin:
        sys.exit("ERROR: config.external.vasp.bin is unset")

    remote_root = slurm_cfg["remote_project_root"]
    remote_verify_job_sh = slurm_cfg["remote_verify_job"]

    n_selected = len(selected_rows)
    remote_root_str = _remotify_path(PROJECT_ROOT, remote_root)
    remote_jobs_dir = _remotify_path(jobs_dir, remote_root)

    task_script = jobs_dir / "task_sp_only.sh"
    task_script.write_text(f"""#!/bin/bash
# Stage 11 array task (track V): VASP 単点(SP)独立投入。relax を経ない
# (MACE 緩和後幾何のまま NSW=0)。設計図21 §3.5。トラックD の
# task_relax_sp.sh とは別物であり、そちらには触れない。
# 本スクリプトは SLURM 計算ノード（nfsxx-in 配下）上で実行されるため、
# 全パスは remote_project_root/remote_verify_job（config.dft.slurm）由来の
# リモート実体パスで描画する（統括機ローカルの PROJECT_ROOT は使わない）。
#
# 使い方: sbatch sp_only_array.sbatch が --array=0-{n_selected - 1} で
# 起動し、SLURM_ARRAY_TASK_ID を本スクリプトの $1 に渡す。
set -euo pipefail

module load intel/2023.2.0
module load intelmpi/2021.10.0
export LD_LIBRARY_PATH=/opt/intel/oneapi/mkl/2021.3.0/lib/intel64:${{LD_LIBRARY_PATH:-}}
export SBATCH_CPU_BIND=socket

TASK_IDX="$1"
ROOT="{remote_root_str}"
GEN_ID="{gen_id}"
VASP_BIN="{vasp_bin}"
ID_LIST="$ROOT/11_dft/output/$GEN_ID/stage11_track_v_id_list.csv"
VERIFY_JOB_SH="{remote_verify_job_sh}"
NTASKS="${{SLURM_NTASKS:?}}"

LINE_NO=$((TASK_IDX + 2))  # +1 for header, +1 for 1-index
LINE=$(sed -n "${{LINE_NO}}p" "$ID_LIST")
if [ -z "$LINE" ]; then
    echo "ERROR: no id-list row for array_index=$TASK_IDX in $ID_LIST" >&2
    exit 1
fi
ID=$(echo "$LINE" | cut -d, -f2)
COND=$(echo "$LINE" | cut -d, -f3)

INPUTS_DIR="$ROOT/11_dft/output/$GEN_ID/inputs_trackv/$COND/$ID"
SP_DIR="$ROOT/11_dft/output/$GEN_ID/sp_trackv/$COND/$ID"
mkdir -p "$SP_DIR"

# --- sp (relax を経ない。MACE 緩和後幾何のまま単点) ---
cp "$INPUTS_DIR"/POSCAR "$INPUTS_DIR"/INCAR "$INPUTS_DIR"/KPOINTS "$INPUTS_DIR"/POTCAR "$SP_DIR"/
cd "$SP_DIR"
mpirun -np "$NTASKS" "$VASP_BIN" > vasp_sp.log 2>&1
bash "$VERIFY_JOB_SH" -t vasp -d "$SP_DIR" || true
""")
    task_script.chmod(0o755)

    sbatch_path = jobs_dir / "sp_only_array.sbatch"
    sbatch_path.write_text(f"""#!/bin/bash
#SBATCH --job-name=stage11_dft_trackv_{gen_id}
#SBATCH --partition={slurm_cfg['partition']}
#SBATCH --nodes={slurm_cfg['nodes']}
#SBATCH --ntasks={slurm_cfg['ntasks']}
#SBATCH --array=0-{n_selected - 1}%{slurm_cfg['array_throttle']}
#SBATCH --output={remote_jobs_dir}/logs/%x_%A_%a.out
#SBATCH --error={remote_jobs_dir}/logs/%x_%A_%a.err
# NOTE: --time is intentionally omitted (LESSONS D3: 現在の partition は
# non-GPU/nfsxx 側であり --time は付けない。投入時に partition を CLI で
# 上書きする場合はその時点で D3 のGPU/非GPU判定を再確認すること)。
# NOTE: 本ファイルは SLURM 計算ノード上で実行されるため、パスはすべて
# dft.slurm.remote_project_root 由来（統括機ローカルのマウントパスとは異なる）。

set -euo pipefail
cd "{remote_root_str}"
bash "{remote_jobs_dir}/task_sp_only.sh" "$SLURM_ARRAY_TASK_ID"
""")
    sbatch_path.chmod(0o755)

    for f in (task_script, sbatch_path):
        text = f.read_text(encoding="utf-8")
        if "${NFS_MOUNT_LOCAL}/" in text:
            sys.exit(
                f"ERROR: {f} still contains a local '${NFS_MOUNT_LOCAL}/' path after remote-path "
                "rewriting (self-check failed; silent fallback禁止). Fix _write_track_v_job_scripts()."
            )

    print(f"[prep-V] wrote job scripts -> {jobs_dir} (task_sp_only.sh, sp_only_array.sbatch)")


def build_track_v_sp_inputs_from_topn(row: dict[str, Any], config: dict[str, Any], out_dir: Path) -> None:
    """設計図21 r1 §3.5【r1 改訂】: トラックV の SP 入力を
    `10_evaluate/output/{gen_id}/topn/{cond}/{id}_topN.cif`（`cut_topn.py:127`
    が書き `sp_epa.py:78` が読んで `EPA_post` を算出した構造そのもの）から
    直接生成する。**cut_topn を再適用しない**（二重切り出し防止）。

    r0（`build_inputs_for_candidate()` の再利用＝MACE緩和後フル構造）は誤りだった
    （r1 改訂記録参照: フル構造 62〜64原子 vs `N_top` 16〜20原子で定義上別の量に
    なり parity 測定が成立しなかった）。本関数はそれとは独立の新規関数であり、
    `build_inputs_for_candidate()`（トラックD/healed/all 用）には一切触れない。

    - 該当 CIF が無ければ `FileNotFoundError`（フル構造での代替は禁止。silent
      fallback 禁止・LESSONS C1）
    - selective dynamics は使わない（固定インデックス空。SP は nsw=0 で構造を
      動かさないため不要）
    - KPOINTS は facet 別の登録値のまま（`cut_topn_atoms` は真空層再構築のみで
      面内格子 a,b を変えない）
    """
    gen_id = config["registry"]["gen_id"]
    dft_cfg = _require_dft_cfg(config)

    cand_id, cond, facet = row["id"], row["cond"], row["facet"]
    if facet not in FACETS:
        sys.exit(f"ERROR: unexpected facet {facet!r} for id={cand_id} cond={cond} (expected one of {FACETS})")

    topn_cif = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "topn" / cond / f"{cand_id}_topN.cif"
    if not topn_cif.exists():
        raise FileNotFoundError(
            f"track V topn CIF not found: {topn_cif} (design 21 r1 §3.5: input must be the "
            "cut_topn-ed structure MACE used for EPA_post; full-structure fallback is banned)."
        )

    atoms = read(str(topn_cif))
    n_atoms = len(atoms)
    n_top_expected = row.get("N_top")
    if n_top_expected is not None and n_atoms != int(n_top_expected):
        sys.exit(
            f"ERROR: track V topn CIF atom count mismatch for id={cand_id} cond={cond}: "
            f"{topn_cif} has {n_atoms} atoms, post_relax_epa.csv N_top={n_top_expected} "
            "(silent fallback禁止; possible data update -- see design 21 §4-2 discipline)."
        )

    dest_dir = out_dir / "inputs_trackv" / cond / cand_id
    dest_dir.mkdir(parents=True, exist_ok=True)

    # selective dynamics 不要(SP, nsw=0)。固定インデックスは空にする(設計図21 r1 §3.5)。
    dft_utils.write_selective_dynamics_poscar(atoms, [], dest_dir / "POSCAR")

    incar_params = dft_utils.build_incar_params(dft_cfg, mode="sp")
    (dest_dir / "INCAR").write_text(dft_utils.render_incar(incar_params))

    kmesh_cfg = dft_cfg.get("kmesh")
    centering = dft_cfg.get("kmesh_centering")
    if kmesh_cfg is None or centering is None:
        sys.exit("ERROR: config.dft missing 'kmesh'/'kmesh_centering'")
    if centering != "gamma":
        sys.exit(f"ERROR: config.dft.kmesh_centering={centering!r} != 'gamma' (design 14 §3-2 point 4d, D6)")
    mesh = kmesh_cfg.get(facet)
    if mesh is None:
        sys.exit(f"ERROR: config.dft.kmesh has no entry for facet {facet!r}")
    (dest_dir / "KPOINTS").write_text(dft_utils.render_kpoints_gamma(mesh))

    potcar_src = dft_utils.resolve_potcar_src(dft_cfg, element="Pt")
    dft_utils.assert_potcar_titel(potcar_src, expected_element="Pt")
    potcar_dst = dest_dir / "POTCAR"
    # prep 再実行時の冪等化(既存ファイルへの上書きコピー)。build_inputs_for_candidate()
    # と同じパターン(§7.7 参照)。
    if potcar_dst.exists():
        potcar_dst.unlink()
    shutil.copyfile(potcar_src, potcar_dst)
    potcar_dst.chmod(0o644)

    meta = {
        "id": cand_id,
        "cond": cond,
        "facet": facet,
        "src_topn_cif": str(topn_cif),
        "src_topn_cif_sha256": dft_utils.sha256_file(topn_cif),
        "n_atoms": n_atoms,
        "n_top_expected": n_top_expected,
        "epa_raw_stage8": float(row["epa_raw"]),
        "epa_target": float(row["epa_target"]) if row.get("epa_target") not in (None, "") else None,
    }
    (dest_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def run_prep_track_v(config: dict[str, Any]) -> None:
    """設計図21 §3: トラックV（層化標本・単点parity）の抽出とSP専用ジョブ
    生成。母集団・成果物・ジョブスクリプトのいずれもトラックD/healed/all とは
    別経路であり、`run_prep()` 本体には一切手を入れない。
    """
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    track_v_cfg = config.get("dft", {}).get("track_v")
    if track_v_cfg is None or "n_per_cell" not in track_v_cfg:
        sys.exit("ERROR: config.dft.track_v.n_per_cell is unset (design 21 §3.4)")
    n_per_cell = track_v_cfg["n_per_cell"]

    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    out_dir.mkdir(parents=True, exist_ok=True)

    population, cells = dft_utils.build_track_v_population(gen_id, config)
    print(f"[prep-V] population (on-target support range) = {len(population)}")

    assignment_path, selected_rows = _write_track_v_assignment_csv(out_dir, cells, n_per_cell)
    print(f"[prep-V] wrote {assignment_path} (selected={len(selected_rows)})")

    id_list_path = _write_track_v_id_list_csv(out_dir, selected_rows)
    print(f"[prep-V] wrote {id_list_path} ({len(selected_rows)} rows)")

    # SP専用入力を topn CIF（MACE が EPA_post を計算した cut_topn 済み構造その
    # もの）から直接生成する（設計図21 r1 §3.5【r1改訂】。relax ディレクトリも
    # build_inputs_for_candidate() のフル構造も使わない。二重 cut_topn 禁止）。
    population_idx = {(r["id"], r["cond"]): r for r in population}
    for r in selected_rows:
        pop_row = population_idx[(r["id"], r["cond"])]
        build_track_v_sp_inputs_from_topn(pop_row, config, out_dir)
    print(
        f"[prep-V] wrote inputs_trackv/ for {len(selected_rows)} candidate(s) "
        f"-> {out_dir / 'inputs_trackv'}"
    )

    _write_track_v_job_scripts(config, gen_id, selected_rows, out_dir)


# --- track G: clean (110) / bulk E-V scan / dense-k single points (design 38) ---
#
# 設計図38 §3-4。Track V の複製を先例とする完全に独立した経路。`run_prep()`
# （Track D/healed/all）・Track V・sigma-probe には一切触れない。
# 計算ディレクトリは `11_dft/output/<gen>/relax_trackg/<name>/`（既存の
# `relax/`・`sp/` には書かない）。入力一式（POSCAR/INCAR/KPOINTS/POTCAR/meta.json）は
# prep が直接そこへ書き、VASP は同じディレクトリで走る。
# `relax_trackg/` は .gitignore 済み（OUTCAR 等の大容量・走行中書き込みで git dirty に
# ならないよう Track D の `relax/`・`sp/` と同じ扱い）。再現性の記録は
# `trackg_<part>_manifest.json`（追跡）に入力ファイルの sha256 を残す。

TRACK_G_PARTS = ("ref", "ksp", "cand")
TRACK_G_RUN_SUBDIR = "relax_trackg"
TRACK_G_CLEAN_NAME = "clean_110"
TRACK_G_KSP_NAME = "clean_110_k79"


def _require_track_g_cfg(config: dict[str, Any]) -> dict[str, Any]:
    cfg = _require_dft_cfg(config).get("track_g")
    required = [
        "clean_110_src", "bulk_a_list", "bulk_kmesh", "bulk_a_slab",
        "bulk_kmesh_dense", "bulk_a_dense", "clean_kmesh_dense",
    ]
    if cfg is None:
        sys.exit("ERROR: config.dft.track_g is unset (design 38 §3-4)")
    missing = [k for k in required if k not in cfg]
    if missing:
        sys.exit(f"ERROR: config.dft.track_g missing key(s): {missing}")
    return cfg


def _fmt_a(a: float) -> str:
    """ディレクトリ名用の格子定数表記（3.93 -> '3.93'、3.9774 -> '3.9774'）。"""
    return format(float(a), "g")


def _load_track_g_candidates_needing_dft(gen_id: str) -> list[dict[str, str]]:
    """設計図38 §3-4 手順2・LESSONS C25: `part=cand` の前段確認。
    `delta_gamma_mace_verdict.json` の自己検査 W が全て PASS か FLAG でなければ例外にし
    （verdict が無い・FAIL を含むなら止まる）、`dft_candidates_G.csv` の `dft_existing=False` の
    行だけを返す（既存 DFT がある候補は再計算しない）。"""
    d = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "delta_gamma"
    verdict_path = d / "delta_gamma_mace_verdict.json"
    if not verdict_path.exists():
        sys.exit(f"ERROR: {verdict_path} not found. Run Stage 10 substage 10g first (LESSONS C25).")
    verdict = json.loads(verdict_path.read_text())
    checks = verdict.get("checks")
    if not checks:
        sys.exit(f"ERROR: {verdict_path} has no 'checks' (LESSONS C25).")
    bad = {k: v.get("verdict") for k, v in checks.items() if v.get("verdict") not in ("PASS", "FLAG")}
    if bad:
        sys.exit(f"ERROR: 10g self-check(s) not PASS/FLAG: {bad} (LESSONS C25; design 38 §3-4 step 2).")
    cand_path = d / "dft_candidates_G.csv"
    if not cand_path.exists():
        sys.exit(f"ERROR: {cand_path} not found.")
    with open(cand_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if not dft_utils.to_bool(r["dft_existing"])]


def build_track_g_calc_specs(config: dict[str, Any], part: str) -> list[dict[str, Any]]:
    """`part` ごとの計算リスト（実行順＝array index 順）を返す。

    kind: 'relax'（NSW=200 の緩和）／'sp'（NSW=0, IBRION=-1）／
          'sp_from_contcar'（実行時に別計算の CONTCAR を POSCAR にして SP）。
    """
    tg = _require_track_g_cfg(config)
    dft_cfg = _require_dft_cfg(config)
    mesh110 = dft_cfg.get("kmesh", {}).get("110")
    if mesh110 is None:
        sys.exit("ERROR: config.dft.kmesh has no entry for facet '110'")

    if part == "ref":
        specs: list[dict[str, Any]] = [{
            "name": TRACK_G_CLEAN_NAME, "kind": "relax", "mode": "relax",
            "kmesh": list(mesh110), "source": "clean_slab", "a": None,
            "src_name": "",
        }]
        for a in tg["bulk_a_list"] + [tg["bulk_a_slab"]]:
            specs.append({
                "name": f"bulk_a{_fmt_a(a)}", "kind": "sp", "mode": "sp",
                "kmesh": list(tg["bulk_kmesh"]), "source": "bulk_fcc4", "a": float(a),
                "src_name": "",
            })
        specs.append({
            "name": f"bulk_k20_a{_fmt_a(tg['bulk_a_dense'])}", "kind": "sp", "mode": "sp",
            "kmesh": list(tg["bulk_kmesh_dense"]), "source": "bulk_fcc4",
            "a": float(tg["bulk_a_dense"]), "src_name": "",
        })
        return specs
    if part == "ksp":
        return [{
            "name": TRACK_G_KSP_NAME, "kind": "sp_from_contcar", "mode": "sp",
            "kmesh": list(tg["clean_kmesh_dense"]), "source": "contcar_at_runtime",
            "a": None, "src_name": TRACK_G_CLEAN_NAME,
        }]
    if part == "cand":
        gen_id = config["registry"]["gen_id"]
        rows = _load_track_g_candidates_needing_dft(gen_id)
        return [{
            "name": f"cand_{r['cond']}_{r['id']}", "kind": "relax", "mode": "relax",
            "kmesh": list(mesh110), "source": "candidate_cif", "a": None, "src_name": "",
            "id": r["id"], "cond": r["cond"],
            "src_cif": str(PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "relax" / "converged"
                           / r["cond"] / f"{r['id']}_relaxed.cif"),
        } for r in rows]
    raise ValueError(f"build_track_g_calc_specs: unsupported part {part!r}")


def _write_potcar(dft_cfg: dict[str, Any], dest_dir: Path) -> Path:
    potcar_src = dft_utils.resolve_potcar_src(dft_cfg, element="Pt")
    dft_utils.assert_potcar_titel(potcar_src, expected_element="Pt")
    potcar_dst = dest_dir / "POTCAR"
    # 配布元 POTCAR は read-only。prep 再実行時に上書きできるよう unlink してから
    # 内容のみコピーする（build_inputs_for_candidate と同じ冪等化）。
    if potcar_dst.exists():
        potcar_dst.unlink()
    shutil.copyfile(potcar_src, potcar_dst)
    potcar_dst.chmod(0o644)
    return potcar_dst


def _write_plain_poscar(atoms: Any, dest_path: Path) -> None:
    """Selective dynamics 無しの POSCAR（バルク用。FixAtoms を付けない）。"""
    from ase.io import write

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    write(str(dest_path), atoms, format="vasp", direct=True, sort=False)


def _bulk_fcc4_atoms(a: float) -> Any:
    from ase.build import bulk

    return bulk("Pt", "fcc", a=float(a), cubic=True)


def build_track_g_inputs(
    config: dict[str, Any], part: str, run_root: Path, write_potcar: bool = True,
) -> list[dict[str, Any]]:
    """`run_root/<name>/` へ `part` の全計算の入力一式を書き、各計算の記録
    （manifest 用 dict）のリストを返す。

    - clean_110: `track_g.clean_110_src` の CIF から。z 下位 `evaluate.relax_generated.nfix`
      原子を F F F（Track D と同じ `fixed_atom_indices`＋`write_selective_dynamics_poscar`）、
      INCAR は Track D の relax モード、KPOINTS は dft.kmesh.110。
    - バルク: fcc Pt 4原子立方セル、Selective dynamics 無し、INCAR は SP モード。
    - clean_110_k79（ksp）: POSCAR は書かない（実行時に clean_110/CONTCAR をコピーする）。
    既に OUTCAR があるディレクトリへは書かない（走行中・完了済み計算の入力を壊さない）。
    """
    if part not in ("ref", "ksp", "cand"):
        raise ValueError(f"build_track_g_inputs: unsupported part {part!r}")
    dft_cfg = _require_dft_cfg(config)
    tg = _require_track_g_cfg(config)
    centering = dft_cfg.get("kmesh_centering")
    if centering != "gamma":
        sys.exit(f"ERROR: config.dft.kmesh_centering={centering!r} != 'gamma' (design 14 §3-2 point 4d, D6)")
    nfix = config.get("evaluate", {}).get("relax_generated", {}).get("nfix")
    if nfix is None:
        sys.exit("ERROR: config missing 'evaluate.relax_generated.nfix'")

    records: list[dict[str, Any]] = []
    for spec in build_track_g_calc_specs(config, part):
        dest = run_root / spec["name"]
        if (dest / "OUTCAR").exists():
            sys.exit(
                f"ERROR: {dest / 'OUTCAR'} already exists; refusing to overwrite inputs of a "
                "running/finished Track G calculation (design 38 §7)."
            )
        dest.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "name": spec["name"], "kind": spec["kind"], "mode": spec["mode"],
            "kmesh": spec["kmesh"], "source": spec["source"],
        }

        if spec["source"] == "clean_slab":
            src = PROJECT_ROOT / tg["clean_110_src"]
            if not src.exists():
                sys.exit(f"ERROR: {src} not found (design 38 §3-4 [ref] clean_110).")
            atoms = read(str(src))
            fix_idx = dft_utils.fixed_atom_indices(atoms, nfix)
            z = atoms.get_positions()[:, 2]
            fixed_set = {int(k) for k in fix_idx}
            z_fixed_max = max(z[i] for i in range(len(atoms)) if i in fixed_set)
            z_free_min = min(z[i] for i in range(len(atoms)) if i not in fixed_set)
            if not z_free_min - z_fixed_max > 0.1:
                sys.exit(
                    f"ERROR: fixed/free split at nfix={nfix} cuts through a layer "
                    f"(max z fixed={z_fixed_max:.4f}, min z free={z_free_min:.4f})."
                )
            dft_utils.write_selective_dynamics_poscar(atoms, fix_idx, dest / "POSCAR")
            meta.update({
                "src_cif": str(src), "src_cif_sha256": dft_utils.sha256_file(src),
                "n_atoms": len(atoms), "nfix": nfix,
                "fixed_atom_indices": sorted(int(i) for i in fix_idx.tolist()),
            })
        elif spec["source"] == "candidate_cif":
            # Track D と同じ作り方（build_inputs_for_candidate: relax/converged の MACE 緩和後 CIF、
            # z 下位 nfix 原子を F F F）。Pt のみ・(110) の候補だけが来る前提を検査する。
            src = Path(spec["src_cif"])
            if not src.exists():
                sys.exit(f"ERROR: {src} not found (design 14 §3-0-1: must exist; silent fallback banned).")
            atoms = read(str(src))
            if set(atoms.get_chemical_symbols()) != {"Pt"}:
                sys.exit(f"ERROR: {src}: non-Pt atoms in a Track G candidate (POTCAR is Pt only).")
            fix_idx = dft_utils.fixed_atom_indices(atoms, nfix)
            z = atoms.get_positions()[:, 2]
            fixed_set = {int(k) for k in fix_idx}
            gap = float(min(z[i] for i in range(len(atoms)) if i not in fixed_set)
                        - max(z[i] for i in range(len(atoms)) if i in fixed_set))
            dft_utils.write_selective_dynamics_poscar(atoms, fix_idx, dest / "POSCAR")
            meta.update({
                "id": spec["id"], "cond": spec["cond"],
                "src_cif": str(src), "src_cif_sha256": dft_utils.sha256_file(src),
                "n_atoms": len(atoms), "nfix": nfix,
                "fixed_atom_indices": sorted(int(i) for i in fix_idx.tolist()),
                "fixed_free_z_gap_A": gap,
            })
        elif spec["source"] == "bulk_fcc4":
            atoms = _bulk_fcc4_atoms(spec["a"])
            _write_plain_poscar(atoms, dest / "POSCAR")
            meta.update({"n_atoms": len(atoms), "a_ang": spec["a"]})
        elif spec["source"] == "contcar_at_runtime":
            meta.update({"n_atoms": None, "poscar_from": f"{spec['src_name']}/CONTCAR (copied at run time)"})
        else:  # pragma: no cover
            sys.exit(f"ERROR: unknown source {spec['source']!r}")

        (dest / "INCAR").write_text(
            dft_utils.render_incar(dft_utils.build_incar_params(dft_cfg, mode=spec["mode"]))
        )
        (dest / "KPOINTS").write_text(dft_utils.render_kpoints_gamma(spec["kmesh"]))
        if write_potcar:
            _write_potcar(dft_cfg, dest)
        (dest / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

        files = {}
        for fname in ("POSCAR", "INCAR", "KPOINTS", "POTCAR"):
            fp = dest / fname
            if fp.exists():
                files[fname] = dft_utils.sha256_file(fp)
        records.append({**meta, "src_name": spec["src_name"], "input_sha256": files})
    return records


def _write_track_g_job_scripts(
    config: dict[str, Any], gen_id: str, part: str, records: list[dict[str, Any]], out_dir: Path,
) -> None:
    """設計図38 §3-4 手順4: `task_trackg_<part>.sh` + `trackg_<part>_array.sbatch` +
    `stage11_trackg_<part>_id_list.csv`。ヘッダ・VASP 起動行は `_write_job_scripts`
    （:519-625）・`_write_track_v_job_scripts` の複製（intel/intelmpi の module load と
    `mpirun -np "$NTASKS"`。設計図19 の MPI 修正。`srun` 単体は使わない）。
    `--time` は付けない（nfsxx 側 partition・LESSONS D3）。"""
    jobs_dir = PROJECT_ROOT / "11_dft" / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "logs").mkdir(parents=True, exist_ok=True)

    dft_cfg = _require_dft_cfg(config)
    slurm_cfg = dft_cfg.get("slurm")
    if slurm_cfg is None:
        sys.exit("ERROR: config.dft.slurm is unset")
    required_slurm_keys = [
        "partition", "nodes", "ntasks", "array_throttle",
        "remote_project_root", "remote_verify_job",
    ]
    missing = [k for k in required_slurm_keys if k not in slurm_cfg]
    if missing:
        sys.exit(f"ERROR: config.dft.slurm missing key(s): {missing}")
    vasp_bin = config.get("external", {}).get("vasp", {}).get("bin")
    if not vasp_bin:
        sys.exit("ERROR: config.external.vasp.bin is unset")

    remote_root = slurm_cfg["remote_project_root"]
    remote_verify_job_sh = slurm_cfg["remote_verify_job"]
    n = len(records)
    remote_root_str = _remotify_path(PROJECT_ROOT, remote_root)
    remote_jobs_dir = _remotify_path(jobs_dir, remote_root)

    id_list_path = out_dir / f"stage11_trackg_{part}_id_list.csv"
    with open(id_list_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["array_index", "name", "kind", "src_name"])
        for i, r in enumerate(records):
            w.writerow([i, r["name"], r["kind"], r["src_name"]])

    if part == "ksp":
        contcar_block = f"""
# --- ksp: clean_110 緩和の CONTCAR を POSCAR にして単点（Selective dynamics はそのまま） ---
# CONTCAR が無ければ非ゼロ終了する（silent fallback 禁止・LESSONS C1。設計図38 §3-4 手順2）。
if [ "$KIND" != "sp_from_contcar" ]; then
    echo "ERROR: ksp task expects kind=sp_from_contcar, got '$KIND'" >&2
    exit 1
fi
SRC_CONTCAR="$ROOT/11_dft/output/$GEN_ID/{TRACK_G_RUN_SUBDIR}/$SRC_NAME/CONTCAR"
if [ ! -s "$SRC_CONTCAR" ]; then
    echo "ERROR: $SRC_CONTCAR not found (clean_110 relax has not produced a CONTCAR yet)" >&2
    exit 1
fi
cp "$SRC_CONTCAR" "$RUN_DIR/POSCAR"
"""
    else:
        contcar_block = """
if [ "$KIND" = "sp_from_contcar" ]; then
    echo "ERROR: kind=sp_from_contcar is only valid in the ksp part" >&2
    exit 1
fi
"""

    task_script = jobs_dir / f"task_trackg_{part}.sh"
    task_script.write_text(f"""#!/bin/bash
# Stage 11 array task (track G, part={part}): 設計図38 §3-4。入力一式は prep が
# {TRACK_G_RUN_SUBDIR}/<name>/ に書き済みで、VASP はそのディレクトリで走る（コピーしない）。
# task_relax_sp.sh / task_sp_only.sh（Track D/healed/V）には触れない。
# 本スクリプトは SLURM 計算ノード（nfsxx-in 配下）上で実行されるため、全パスは
# remote_project_root/remote_verify_job（config.dft.slurm）由来のリモート実体パスで描画する。
#
# 使い方: sbatch trackg_{part}_array.sbatch が --array=0-{n - 1} で起動し、
# SLURM_ARRAY_TASK_ID を本スクリプトの $1 に渡す。
set -euo pipefail

module load intel/2023.2.0
module load intelmpi/2021.10.0
export LD_LIBRARY_PATH=/opt/intel/oneapi/mkl/2021.3.0/lib/intel64:${{LD_LIBRARY_PATH:-}}
export SBATCH_CPU_BIND=socket

TASK_IDX="$1"
ROOT="{remote_root_str}"
GEN_ID="{gen_id}"
VASP_BIN="{vasp_bin}"
ID_LIST="$ROOT/11_dft/output/$GEN_ID/stage11_trackg_{part}_id_list.csv"
VERIFY_JOB_SH="{remote_verify_job_sh}"
NTASKS="${{SLURM_NTASKS:?}}"

LINE_NO=$((TASK_IDX + 2))  # +1 for header, +1 for 1-index
LINE=$(sed -n "${{LINE_NO}}p" "$ID_LIST")
if [ -z "$LINE" ]; then
    echo "ERROR: no id-list row for array_index=$TASK_IDX in $ID_LIST" >&2
    exit 1
fi
NAME=$(echo "$LINE" | cut -d, -f2)
KIND=$(echo "$LINE" | cut -d, -f3)
SRC_NAME=$(echo "$LINE" | cut -d, -f4)

RUN_DIR="$ROOT/11_dft/output/$GEN_ID/{TRACK_G_RUN_SUBDIR}/$NAME"
{contcar_block}
for f in POSCAR INCAR KPOINTS POTCAR; do
    if [ ! -s "$RUN_DIR/$f" ]; then
        echo "ERROR: $RUN_DIR/$f missing (run prep first)" >&2
        exit 1
    fi
done
cd "$RUN_DIR"
mpirun -np "$NTASKS" "$VASP_BIN" > vasp_$KIND.log 2>&1
bash "$VERIFY_JOB_SH" -t vasp -d "$RUN_DIR" || true
""")
    task_script.chmod(0o755)

    sbatch_path = jobs_dir / f"trackg_{part}_array.sbatch"
    sbatch_path.write_text(f"""#!/bin/bash
#SBATCH --job-name=stage11_dft_trackg_{part}_{gen_id}
#SBATCH --partition={slurm_cfg['partition']}
#SBATCH --nodes={slurm_cfg['nodes']}
#SBATCH --ntasks={slurm_cfg['ntasks']}
#SBATCH --array=0-{n - 1}%{slurm_cfg['array_throttle']}
#SBATCH --output={remote_jobs_dir}/logs/%x_%A_%a.out
#SBATCH --error={remote_jobs_dir}/logs/%x_%A_%a.err
# NOTE: --time is intentionally omitted (LESSONS D3: 現在の partition は
# non-GPU/nfsxx 側であり --time は付けない。投入時に partition を CLI で
# 上書きする場合はその時点で D3 のGPU/非GPU判定を再確認すること)。
# NOTE: 本ファイルは SLURM 計算ノード上で実行されるため、パスはすべて
# dft.slurm.remote_project_root 由来（統括機ローカルのマウントパスとは異なる）。

set -euo pipefail
cd "{remote_root_str}"
bash "{remote_jobs_dir}/task_trackg_{part}.sh" "$SLURM_ARRAY_TASK_ID"
""")
    sbatch_path.chmod(0o755)

    for f in (task_script, sbatch_path):
        if "${NFS_MOUNT_LOCAL}/" in f.read_text(encoding="utf-8"):
            sys.exit(
                f"ERROR: {f} still contains a local '${NFS_MOUNT_LOCAL}/' path after remote-path "
                "rewriting (self-check failed; silent fallback禁止). Fix _write_track_g_job_scripts()."
            )
    print(f"[prep-G] wrote job scripts -> {jobs_dir} ({task_script.name}, {sbatch_path.name}); id list -> {id_list_path}")


def run_prep_track_g(config: dict[str, Any], part: str) -> None:
    """設計図38 §3-4: Track G の prep。`part` は 'ref' / 'ksp' / 'cand'。

    - 'ref' と 'ksp' は 10g（Δγ_MACE）に依存しない。
    - 'cand' は 10g の自己検査 verdict（全 W が PASS か FLAG）を確認し（LESSONS C25）、
      `dft_candidates_G.csv` の `dft_existing=False` の行だけ入力を作る。
    `run_prep()`（Track D/healed/all）・Track V の経路には触れない。
    """
    if part not in TRACK_G_PARTS:
        sys.exit(f"ERROR: run_prep_track_g: unknown part {part!r} (expected one of {TRACK_G_PARTS})")
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    out_dir.mkdir(parents=True, exist_ok=True)
    run_root = out_dir / TRACK_G_RUN_SUBDIR

    records = build_track_g_inputs(config, part, run_root)
    if part == "cand" and not records:
        print("[prep-G] no candidate needs a new DFT calculation (all dft_existing=True or no candidates); "
              "no inputs / sbatch written (design 38 §3-4).")
        (out_dir / "trackg_cand_manifest.json").write_text(json.dumps(
            {"gen_id": gen_id, "track": "G", "part": part, "n_calcs": 0, "calcs": []}, indent=2))
        return
    manifest_path = out_dir / f"trackg_{part}_manifest.json"
    manifest_path.write_text(json.dumps(
        {"gen_id": gen_id, "track": "G", "part": part, "n_calcs": len(records), "calcs": records},
        indent=2, ensure_ascii=False,
    ))
    print(f"[prep-G] wrote {len(records)} calc input dir(s) -> {run_root} ; manifest -> {manifest_path}")

    _write_track_g_job_scripts(config, gen_id, part, records, out_dir)


# --- sigma-probe: smearing sensitivity input prep (design 25 §3-3 修正G) ----
#
# 完全に独立した経路。母集団は既存 Track D の `sp/*/*/OUTCAR`（本体の
# トラックD/healed/all/V のいずれの選定ロジックにも触れない）。本委任の
# スコープは「入力準備まで」（sbatch投入はしない。設計図25の委任範囲）。


def find_max_entropy_sp_candidate(gen_id: str) -> dict[str, Any]:
    """設計図25 §3-3・A-E11: 既存 Track D の `sp/*/*/OUTCAR` を毎回再走査し、
    -TS/atom（設計図25 §2-2 の定義: `(TOTEN - energy_without_entropy) /
    N_top`）の絶対値が最大の候補を返す。親の実測（gen_28想定）を鵜呑みに
    せず、このスキャンで再特定する（設計図25 §3-3 の明示指示）。

    Returns:
        {"worst": <record>, "all": [<record>, ...]}
        record = {"id", "cond", "n_top", "toten_eV",
                   "energy_without_entropy_eV", "energy_sigma0_eV",
                   "entropy_term_eV_per_atom"}
    """
    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    sp_root = out_dir / "sp"
    outcars = sorted(sp_root.glob("*/*/OUTCAR"))
    if not outcars:
        sys.exit(f"ERROR: no OUTCAR found under {sp_root} (find_max_entropy_sp_candidate).")

    records: list[dict[str, Any]] = []
    for outcar in outcars:
        cand_id = outcar.parent.name
        cond = outcar.parent.parent.name
        meta_path = outcar.parent / "meta.json"
        if not meta_path.exists():
            sys.exit(f"ERROR: {meta_path} not found (find_max_entropy_sp_candidate).")
        with open(meta_path, encoding="utf-8") as f:
            n_top = json.load(f)["n_top"]
        ewo, e0 = dft_utils.parse_last_energy_summary(outcar)
        toten = dft_utils.parse_last_toten(outcar)
        if toten is None:
            sys.exit(f"ERROR: TOTEN unparsable in {outcar} (find_max_entropy_sp_candidate).")
        entropy_term_eV_per_atom = (toten - ewo) / n_top
        records.append({
            "id": cand_id, "cond": cond, "n_top": n_top,
            "toten_eV": toten, "energy_without_entropy_eV": ewo, "energy_sigma0_eV": e0,
            "entropy_term_eV_per_atom": entropy_term_eV_per_atom,
        })
    worst = max(records, key=lambda r: abs(r["entropy_term_eV_per_atom"]))
    return {"worst": worst, "all": records}


def build_sigma_probe_inputs(
    cand_id: str, cond: str, config: dict[str, Any], out_dir: Path,
) -> dict[str, Path]:
    """設計図25 §3-3 修正G（入力準備）。既存SP入力
    (`sp/{cond}/{id}/{POSCAR,POTCAR,KPOINTS}`) を**コピー**し
    (幾何は一切再生成しない。A-E12でsha256一致を検証)、INCARのみアーム別
    (`dft_utils.SIGMA_PROBE_ARMS` = sigma005/tetra) に書き換えて
    `sp_sigma_probe/{arm}/{cond}/{id}/` へ書く。`sp/{cond}/{id}/` へは一切
    書き込まない（読むだけ）。

    Returns:
        {arm: dest_dir, ...}
    """
    dft_cfg = _require_dft_cfg(config)
    src_dir = out_dir / "sp" / cond / cand_id
    for fname in ("POSCAR", "POTCAR", "KPOINTS"):
        src = src_dir / fname
        if not src.exists():
            sys.exit(f"ERROR: {src} not found (build_sigma_probe_inputs: existing SP input missing).")

    written: dict[str, Path] = {}
    for arm in dft_utils.SIGMA_PROBE_ARMS:
        dest_dir = out_dir / "sp_sigma_probe" / arm / cond / cand_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("POSCAR", "POTCAR", "KPOINTS"):
            shutil.copyfile(src_dir / fname, dest_dir / fname)

        incar_params = dft_utils.build_sigma_probe_incar_params(dft_cfg, arm)
        (dest_dir / "INCAR").write_text(dft_utils.render_incar(incar_params))

        meta = {
            "id": cand_id, "cond": cond, "arm": arm,
            "src_sp_dir": str(src_dir),
            "src_poscar_sha256": dft_utils.sha256_file(src_dir / "POSCAR"),
            "note": (
                "POSCAR/POTCAR/KPOINTS copied verbatim from the existing sp/ "
                "input; only INCAR (ISMEAR/SIGMA) differs by arm (design 25 §3-3)."
            ),
        }
        (dest_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        written[arm] = dest_dir
    return written


def _write_sigma_probe_job_scripts(
    config: dict[str, Any], gen_id: str, cand_id: str, cond: str, out_dir: Path,
) -> None:
    """設計図25 §3-3: `task_sp_only.sh` を手本にしたSP専用スクリプト2本
    (`task_sp_sigma_probe.sh` + `sp_sigma_probe_array.sbatch`)。既存の
    `task_relax_sp.sh`/`relax_sp_array.sbatch`・`task_sp_trackd.sh`/
    `sp_recovery_array.sbatch`・`task_sp_only.sh`/`sp_only_array.sbatch`
    には一切触れない（別ファイル）。**投入はしない**（本委任のスコープ外。
    設計図25の委任範囲: 「修正Gの投入は親が別途jobrunnerへ委任する」）。
    """
    jobs_dir = PROJECT_ROOT / "11_dft" / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / "logs").mkdir(parents=True, exist_ok=True)

    dft_cfg = _require_dft_cfg(config)
    slurm_cfg = dft_cfg.get("slurm")
    if slurm_cfg is None:
        sys.exit("ERROR: config.dft.slurm is unset")
    required_slurm_keys = [
        "partition", "nodes", "ntasks", "array_throttle",
        "remote_project_root", "remote_verify_job",
    ]
    missing = [k for k in required_slurm_keys if k not in slurm_cfg]
    if missing:
        sys.exit(f"ERROR: config.dft.slurm missing key(s): {missing}")

    vasp_bin = config.get("external", {}).get("vasp", {}).get("bin")
    if not vasp_bin:
        sys.exit("ERROR: config.external.vasp.bin is unset")

    remote_root = slurm_cfg["remote_project_root"]
    remote_verify_job_sh = slurm_cfg["remote_verify_job"]
    remote_root_str = _remotify_path(PROJECT_ROOT, remote_root)
    remote_jobs_dir = _remotify_path(jobs_dir, remote_root)

    # id-list: array_index 0="sigma005", 1="tetra"（dft_utils.SIGMA_PROBE_ARMS
    # の順。2行のみ）。
    id_list_path = out_dir / "sigma_probe_id_list.csv"
    with open(id_list_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["array_index", "arm", "id", "cond"])
        for i, arm in enumerate(dft_utils.SIGMA_PROBE_ARMS):
            w.writerow([i, arm, cand_id, cond])

    task_script = jobs_dir / "task_sp_sigma_probe.sh"
    task_script.write_text(f"""#!/bin/bash
# Stage 11 スメアリング感度プローブ（設計図25 §3-3 修正G）。task_sp_only.sh
# を手本にした SP 専用スクリプト。`sp/{{cond}}/{{id}}/` には一切書き込まない
# （入力は sp_sigma_probe/ 配下に統括機側で生成済み）。relax は経ない。
# 既存の SP ジョブ用スクリプト（task_relax_sp.sh 等）には一切触れない。
# 本スクリプトは SLURM 計算ノード（nfsxx-in 配下）上で実行されるため、
# 全パスは remote_project_root/remote_verify_job（config.dft.slurm）由来の
# リモート実体パスで描画する（統括機ローカルの PROJECT_ROOT は使わない）。
#
# 使い方: sbatch sp_sigma_probe_array.sbatch が --array=0-1 で起動し、
# SLURM_ARRAY_TASK_ID を本スクリプトの $1 に渡す。
set -euo pipefail

module load intel/2023.2.0
module load intelmpi/2021.10.0
export LD_LIBRARY_PATH=/opt/intel/oneapi/mkl/2021.3.0/lib/intel64:${{LD_LIBRARY_PATH:-}}
export SBATCH_CPU_BIND=socket

TASK_IDX="$1"
ROOT="{remote_root_str}"
GEN_ID="{gen_id}"
VASP_BIN="{vasp_bin}"
ID_LIST="$ROOT/11_dft/output/$GEN_ID/sigma_probe_id_list.csv"
VERIFY_JOB_SH="{remote_verify_job_sh}"
NTASKS="${{SLURM_NTASKS:?}}"

LINE_NO=$((TASK_IDX + 2))  # +1 for header, +1 for 1-index
LINE=$(sed -n "${{LINE_NO}}p" "$ID_LIST")
if [ -z "$LINE" ]; then
    echo "ERROR: no id-list row for array_index=$TASK_IDX in $ID_LIST" >&2
    exit 1
fi
ARM=$(echo "$LINE" | cut -d, -f2)
ID=$(echo "$LINE" | cut -d, -f3)
COND=$(echo "$LINE" | cut -d, -f4)

SP_DIR="$ROOT/11_dft/output/$GEN_ID/sp_sigma_probe/$ARM/$COND/$ID"
for f in POSCAR INCAR KPOINTS POTCAR; do
    if [ ! -s "$SP_DIR/$f" ]; then
        echo "ERROR: $SP_DIR/$f missing or empty (run --substage sigma-probe-prep first)" >&2
        exit 1
    fi
done

cd "$SP_DIR"
mpirun -np "$NTASKS" "$VASP_BIN" > vasp_sp.log 2>&1
bash "$VERIFY_JOB_SH" -t vasp -d "$SP_DIR" || true
""")
    task_script.chmod(0o755)

    sbatch_path = jobs_dir / "sp_sigma_probe_array.sbatch"
    sbatch_path.write_text(f"""#!/bin/bash
#SBATCH --job-name=stage11_dft_sigmaprobe_{gen_id}
#SBATCH --partition={slurm_cfg['partition']}
#SBATCH --nodes={slurm_cfg['nodes']}
#SBATCH --ntasks={slurm_cfg['ntasks']}
#SBATCH --array=0-1
#SBATCH --output={remote_jobs_dir}/logs/%x_%A_%a.out
#SBATCH --error={remote_jobs_dir}/logs/%x_%A_%a.err
# NOTE: --time is intentionally omitted (LESSONS D3: 現在の partition は
# non-GPU/nfsxx 側であり --time は付けない)。
# NOTE: 本ファイルは SLURM 計算ノード上で実行されるため、パスはすべて
# dft.slurm.remote_project_root 由来（統括機ローカルのマウントパスとは異なる）。
# NOTE: 本ファイルは今回のセッションでは投入しない（設計図25の委任スコープ
# 外。修正Gの投入は親が別途jobrunnerへ委任する）。

set -euo pipefail
cd "{remote_root_str}"
bash "{remote_jobs_dir}/task_sp_sigma_probe.sh" "$SLURM_ARRAY_TASK_ID"
""")
    sbatch_path.chmod(0o755)

    for f in (task_script, sbatch_path):
        text = f.read_text(encoding="utf-8")
        if "${NFS_MOUNT_LOCAL}/" in text:
            sys.exit(
                f"ERROR: {f} still contains a local '${NFS_MOUNT_LOCAL}/' path after remote-path "
                "rewriting (self-check failed; silent fallback禁止). Fix _write_sigma_probe_job_scripts()."
            )

    print(
        f"[prep-sigma-probe] wrote job scripts -> {jobs_dir} "
        "(task_sp_sigma_probe.sh, sp_sigma_probe_array.sbatch) -- NOT submitted (out of scope)"
    )


def run_prep_sigma_probe(config: dict[str, Any]) -> None:
    """設計図25 §3-3 修正G（本委任は「入力準備まで」）。既存
    `sp/*/*/OUTCAR` を再走査して -TS 最大の候補を再特定し(A-E11)、その
    候補の既存SP入力を2アーム(sigma005/tetra)分コピー+INCAR書き換えで
    `sp_sigma_probe/` へ書く。ジョブ投入はしない（スコープ外）。
    """
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")
    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id

    scan = find_max_entropy_sp_candidate(gen_id)
    worst = scan["worst"]
    meV = worst["entropy_term_eV_per_atom"] * 1000.0
    print(
        f"[prep-sigma-probe] A-E11 rescan (n_scanned={len(scan['all'])}): "
        f"worst -TS candidate = id={worst['id']} cond={worst['cond']} "
        f"n_top={worst['n_top']} entropy_term={meV:.3f} meV/atom"
    )

    written = build_sigma_probe_inputs(worst["id"], worst["cond"], config, out_dir)
    for arm in dft_utils.SIGMA_PROBE_ARMS:
        print(f"[prep-sigma-probe] wrote {written[arm]} (arm={arm})")

    _write_sigma_probe_job_scripts(config, gen_id, worst["id"], worst["cond"], out_dir)

    summary_path = out_dir / "sigma_probe_prep_summary.json"
    summary_path.write_text(json.dumps({
        "gen_id": gen_id,
        "target": {
            "id": worst["id"], "cond": worst["cond"], "n_top": worst["n_top"],
            "entropy_term_eV_per_atom": worst["entropy_term_eV_per_atom"],
        },
        "n_scanned": len(scan["all"]),
        "all_scanned": scan["all"],
        "arms": list(dft_utils.SIGMA_PROBE_ARMS),
    }, indent=2, ensure_ascii=False))
    print(f"[prep-sigma-probe] wrote {summary_path}")
