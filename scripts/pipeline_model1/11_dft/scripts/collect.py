#!/usr/bin/env python3
"""Stage 11 `--substage collect`.

Design reference: docs/design/14_stage11_dft.md §3-3.

収束判定の実体検査について（LESSONS C2, 設計図§5b(ii)）:
`converged` はマーカ文字列ではなく実体で判定する:
  relax: 「ionic steps < NSW（継続後）かつ max|F| <= |EDIFFG| かつ
          電子ループ < NELM（最終イオンステップ）」
  SP:    「電子ループ < NELM」
トラックV（`_SP_ONLY_TRACKS`、設計図26 §3-1 I-3）は relax を経ないため、
「収束」判定は SP の電子ループ < NELM のみで行う（relax由来の条件は評価
しない。relax_dir が無いことを relax条件「不成立」と扱うと全件非収束に
化ける ── I-3 の警告どおりで、A-G4 で検算する）。
`run_verify_job_sh()`（dft_utils 経由で `${PROJECT_ROOT}/bin/verify_job.sh
-t vasp -d <dir>` を第一候補として流用）は同じ実体（OSZICAR存在・最終ステップ
SCF反復数<NELM・OUTCAR完走痕跡・OOM/Traceback不在）を独立に確認するための
参考記録として `verify_job_verdict` 列（relax/sp）に残すが、`status` 列の
確定判定自体は本ファイル独自の数値パース（dft_utils.count_ionic_steps /
last_step_scf_count / parse_last_total_force / parse_last_toten）で行う
（verify_job.sh は残留力の数値を返さないため「不足分のみ独自パース」
= 最大残留力・イオンステップ数・エネルギー値は本ファイル固有の実装）。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

import dft_utils

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DFT_EPA_FIELDNAMES = [
    "id", "cond", "facet", "status", "n_ionic", "n_continuation",
    "max_force_eVA", "N_top", "E_SP_dft_toten", "E_SP_dft",
    "entropy_term_eV_per_atom", "EPA_dft", "EPA_mace_post",
    "delta_eV", "epa_raw_stage8", "relax_dir", "sp_dir",
]

# --- energy convention (design 25 §3-1 D-3) ---------------------------------
#
# `config.dft.energy_convention` を読んで、SP OUTCAR から EPA_dft の分子
# (E_SP_dft) を取り出すパーサを選ぶ。既定はyaml側で "sigma0"
# (dft_utils.parse_last_energy_sigma0, MACE学習ラベル規約に合わせたE0)。
# "toten" は比較用に残す後方互換オプション(dft_utils.parse_last_toten)。
# 未知の値・キー欠落はいずれも sys.exit（既定値をコード側に持たない・
# silent fallback禁止, LESSONS C1）。

_ENERGY_CONVENTION_PARSERS = {
    "sigma0": dft_utils.parse_last_energy_sigma0,
    "toten": dft_utils.parse_last_toten,
}


def _resolve_energy_parser(dft_cfg: dict[str, Any]):
    """設計図25 §3-1 D-3。`dft_cfg["energy_convention"]` を読んで対応する
    OUTCARパーサ関数を返す。キー欠落・未知の値は sys.exit。"""
    if "energy_convention" not in dft_cfg:
        sys.exit(
            "ERROR: config.dft.energy_convention is unset "
            "(design 25 §3-1 D-3; no code-side default is allowed)."
        )
    convention = dft_cfg["energy_convention"]
    parser = _ENERGY_CONVENTION_PARSERS.get(convention)
    if parser is None:
        sys.exit(
            f"ERROR: config.dft.energy_convention={convention!r} is unknown "
            f"(expected one of {sorted(_ENERGY_CONVENTION_PARSERS)}; design 25 §3-1 D-3)."
        )
    return parser


# --- track selection (design 25 r1 §3-2 E-3 / 設計図26 §3-1 I-1) ------------
#
# r0 の欠陥（実装者が着手後に発見。設計図25 r1 改訂記録参照）: `selected` を
# `stage11_selection_manifest.json` から取っていたため、`prep --track healed`
# を先に実行すると manifest が healed を指したままになり、トラックDの
# collect が実行不能になった。r1 では `selected` を `track_assignment.csv`
# （`prep` が track の値に関わらず毎回同じ内容を書く正本）から `--track` の
# 値で直接フィルタして構成する。`stage11_selection_manifest.json` は一切
# 読まない（read/write ともに、collect.py からの参照はゼロになった）。
#
# 設計図26 I-1: relax を伴うトラック（relax/ + sp/ を読む）と、SP のみの
# トラック（sp_trackv/ のみを読む。relax は存在しない）を1箇所で定義する
# （同一概念を2箇所で定義しない・LESSONS C17）。

_RELAX_BASED_TRACKS = ("D", "healed")
_SP_ONLY_TRACKS = ("V",)
_COLLECT_SUPPORTED_TRACKS = _RELAX_BASED_TRACKS + _SP_ONLY_TRACKS

# 後方互換エイリアス: `make_inputs.py:30` が
# `from collect import _TRACK_ASSIGNMENT_SUPPORTED_TRACKS` で直接 import して
# おり（2026-08-14 コミット f82c802 で追加）、その用途
# （`run_sp_prep_from_relax()` の許容 track 検査）は relax ベースのトラック
# （D/healed）にしか意味を持たない。名前・値ともに変えず
# `_RELAX_BASED_TRACKS` のエイリアスとして残す（設計図26 I-1「1つに統合
# する」を、make_inputs.py 側の import を壊さずに満たす）。
_TRACK_ASSIGNMENT_SUPPORTED_TRACKS = _RELAX_BASED_TRACKS


def _load_track_assignment_rows(out_dir: Path) -> list[dict[str, Any]]:
    """`track_assignment.csv`（`id,cond,facet,epa_target,epa_raw,...,track`。
    設計図20 §3.3 正本）の全行を返す。"""
    path = out_dir / "track_assignment.csv"
    if not path.exists():
        sys.exit(
            f"ERROR: {path} not found (run --substage prep first; design 25 r1 §3-2 E-3)."
        )
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_track_v_assignment_rows(out_dir: Path) -> list[dict[str, Any]]:
    """`track_v_assignment.csv`（設計図21 §3.4 正本、実体は
    `make_inputs._write_track_v_assignment_csv():791-836`）の全行を返す。

    実測ヘッダ（2026-08-14/15 確認）: `cell_facet,cell_band,cell_novelty,
    cell_n_total,rank_index,id,cond,facet,epa_target,EPA_post,novel,unique,
    selected`。`id`/`cond`/`facet` は `track_assignment.csv` と同じ列名・
    同じ意味でそのまま読める（読み替え不要）。`epa_target`/`EPA_post`/
    `novel`/`unique`/`selected` は本ファイル固有の追加列で、collect.py では
    `selected` のみを使う（下記 `_build_selected_for_track_v` 参照）。
    `track_assignment.csv` にある `epa_raw`/`track` 列はここには無い。
    """
    path = out_dir / "track_v_assignment.csv"
    if not path.exists():
        sys.exit(
            f"ERROR: {path} not found (run --substage prep --track V first; "
            "design 26 §3-1 I-2)."
        )
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _build_selected_for_track_v(extra_ids: list[str], out_dir: Path) -> list[dict[str, Any]]:
    """設計図26 §3-1 I-2。名簿は `track_v_assignment.csv`
    （`track_assignment.csv` には V の行が無い）。

    【設計図と実データの食い違い・実装時に発見】設計図26 I-2 の pseudocode
    注記「`selected = rows` # 全行が対象（V は層化抽出済みの確定標本）」は、
    設計図26 §2-1 の実測記載「`track_v_assignment.csv`（20行）」を前提に
    書かれている。しかし実ファイルは18セル（facet3×band3×novelty2）分の
    データ行を持ち（28行）、非空セルは `selected=True` で `n_per_cell` 行、
    空セルは `id`/`cond`/`facet` が空文字列の `selected=False` 行を1行だけ
    書く（`make_inputs._write_track_v_assignment_csv():796-836`）。全28行を
    無条件に採ると id 空欄の8行が候補として混入し、設計図26 §2-1/§5
    （A-G1/A-G6/A-G7/A-G8 がいずれも「20件」と明記）と整合しない。
    `selected` 列は本ファイルの構築元 (`make_inputs.py`) が層化抽出で
    「実際に選ばれた候補」を示すために書いた列であり、`selected=="True"` の
    行は実測で厳密に20件（2026-08-11生成・不変）。本実装はこちらを採用する
    （実装報告の食い違い記録も参照）。

    `extra_ids` は V では未対応（層化抽出済みの確定標本という設計であり、
    track外候補を追加する運用が定義されていない。設計図26 I-2）。
    指定されたら sys.exit（黙って無視しない・LESSONS C1）。
    """
    if extra_ids:
        sys.exit(
            "ERROR: --extra-ids is not supported for --track V "
            "(design 26 §3-1 I-2: track_v_assignment.csv is a fixed "
            "stratified sample; no extension mechanism is defined)."
        )
    rows = _load_track_v_assignment_rows(out_dir)
    if not rows:
        sys.exit(
            f"ERROR: {out_dir / 'track_v_assignment.csv'} not found or empty "
            "(design 26 §3-1 I-2)."
        )
    selected = [r for r in rows if r.get("selected") == "True"]
    if not selected:
        sys.exit(
            f"ERROR: no selected=='True' rows found in "
            f"{out_dir / 'track_v_assignment.csv'} (expected 20; design 26 §3-1 I-2)."
        )
    return selected


def _build_selected_for_track(
    track: str, extra_ids: list[str], out_dir: Path,
) -> list[dict[str, Any]]:
    """設計図25 r1 §3-2 E-3 / 設計図26 §3-1 I-1・I-2。`selected` を
    トラック種別に応じた正本CSVから直接構成する。

    - `_RELAX_BASED_TRACKS`（"D"/"healed"）: `track_assignment.csv` から
      `(id,cond)` の組で `track` 列が一致する行を採る（既存挙動、無変更）。
    - `_SP_ONLY_TRACKS`（"V"）: `_build_selected_for_track_v()` に委譲
      （`track_v_assignment.csv` から `selected=="True"` の行を採る）。

    `track` がいずれでもない場合（例 "all"）は sys.exit
    （track_assignment.csv/track_v_assignment.csv のいずれにも対応する
    構成方法が定義されていないため。未定義の値へ黙ってフォールバックしない・
    LESSONS C1）。

    `extra_ids` は id のみでの指定（`make_inputs.run_sp_prep_from_relax()`
    と同じ規約、`_RELAX_BASED_TRACKS` のみ対応）。id が cond をまたいで
    曖昧な場合・見つからない場合・`--track` 側の選択と重複する場合は
    いずれも sys.exit。
    """
    if track in _SP_ONLY_TRACKS:
        return _build_selected_for_track_v(extra_ids, out_dir)
    if track not in _RELAX_BASED_TRACKS:
        sys.exit(
            f"ERROR: collect --track {track!r} has no selection defined "
            f"(design 26 §3-1 only defines {_COLLECT_SUPPORTED_TRACKS}; "
            "'all' is prep-only)."
        )
    all_rows = _load_track_assignment_rows(out_dir)
    selected = [r for r in all_rows if r["track"] == track]
    selected_keys = {(r["id"], r["cond"]) for r in selected}

    for extra_id in extra_ids:
        matches = [r for r in all_rows if r["id"] == extra_id]
        if not matches:
            sys.exit(f"ERROR: --extra-ids id {extra_id!r} not found in track_assignment.csv")
        if len(matches) > 1:
            sys.exit(
                f"ERROR: --extra-ids id {extra_id!r} is ambiguous in track_assignment.csv "
                f"({len(matches)} rows share this id across different cond); "
                "cannot disambiguate automatically."
            )
        r = matches[0]
        key = (r["id"], r["cond"])
        if key in selected_keys:
            sys.exit(
                f"ERROR: --extra-ids id {extra_id!r} (cond={r['cond']}) duplicates "
                "a row already selected by --track."
            )
        selected.append(r)
        selected_keys.add(key)

    return selected


def _load_post_relax_lookup(gen_id: str) -> dict[tuple[str, str], dict[str, Any]]:
    path = PROJECT_ROOT / "10_evaluate" / "output" / gen_id / "post_relax_epa.csv"
    if not path.exists():
        sys.exit(f"ERROR: {path} not found (Stage 10a must have completed).")
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lookup[(r["id"], r["cond"])] = {"N_top": int(r["N_top"]), "EPA_post": float(r["EPA_post"])}
    return lookup


def collect_one(
    row: dict[str, Any], config: dict[str, Any], out_dir: Path,
    post_relax_lookup: dict[tuple[str, str], dict[str, Any]], track: str,
) -> dict[str, Any]:
    """設計図26 §3-1 I-3。`track` によってパス根と収束判定を分岐する。

    | トラック種別 | パス根 | `status == "converged"` の条件 |
    |---|---|---|
    | `_RELAX_BASED_TRACKS`（D/healed） | `relax/` + `sp/` | 既存のまま
      （relax の `n_ionic < NSW` かつ `max_force <= |EDIFFG|` かつ
      SP の電子ループ < NELM） |
    | `_SP_ONLY_TRACKS`（V） | `sp_trackv/`（relax無し） | **SP の電子ループ
      < NELM のみ**。relax 由来の条件は評価しない |

    SP-only トラックは `relax_converged` を `True` に固定することで、末尾の
    `relax_converged and sp_electronic_converged` の式自体は変更せずに
    「relax条件を評価しない」を実現する（relax_dir is None を relax条件
    「不成立」として扱うと全件非収束に化ける・設計図26 §3-1 I-3 の警告）。
    """
    cand_id, cond, facet = row["id"], row["cond"], row["facet"]
    sp_only = track in _SP_ONLY_TRACKS

    if sp_only:
        relax_dir = None
        sp_dir = out_dir / "sp_trackv" / cond / cand_id
        inputs_root = out_dir / "inputs_trackv"
    else:
        relax_dir = out_dir / "relax" / cond / cand_id
        sp_dir = out_dir / "sp" / cond / cand_id
        inputs_root = out_dir / "inputs"

    result: dict[str, Any] = {
        "id": cand_id, "cond": cond, "facet": facet, "status": "",
        "n_ionic": "", "n_continuation": "", "max_force_eVA": "",
        "N_top": "", "E_SP_dft_toten": "", "E_SP_dft": "",
        "entropy_term_eV_per_atom": "", "EPA_dft": "", "EPA_mace_post": "",
        "delta_eV": "", "epa_raw_stage8": "",
        "relax_dir": "" if sp_only else str(relax_dir), "sp_dir": str(sp_dir),
    }

    if not sp_only:
        # トラックD/healed: epa_raw_stage8 は track_assignment.csv の行の
        # `epa_raw` 列から直接（既存の意味・算出を完全に維持。A-G3非退行）。
        result["epa_raw_stage8"] = repr(float(row["epa_raw"]))

    # 【設計図と実データの食い違い・実装時に発見】設計図26 §3-1 I-3 の
    # pseudocode は `relax_dir`/`sp_dir` の分岐のみを示すが、`meta_path` の
    # 根（`inputs/`）も同様にtrack依存である。実データでは track V の
    # meta.json は `inputs_trackv/{cond}/{id}/meta.json`
    # （`make_inputs.run_prep_track_v()` / `_build_track_v_sp_input()`
    # :1026 が書く）にのみ存在し、`inputs/` 配下には存在しない
    # （trackD/healedの`inputs/`とはidの重なりが3件あり、分岐なしだと
    # そのうち3/20行がトラックDの無関係なmeta.jsonを黙って読んでしまう
    # 危険な食い違いだった。詳細は実装報告参照）。
    meta_path = inputs_root / cond / cand_id / "meta.json"
    if not meta_path.exists():
        result["status"] = "ERR:missing_inputs_meta"
        return result
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    if sp_only:
        # 【設計図と実データの食い違い・実装時に発見】track_v_assignment.csv
        # には `epa_raw` 列が無い（`make_inputs._TRACK_V_ASSIGNMENT_COLUMNS`
        # が意図的に落としている）。一方 `inputs_trackv/.../meta.json` の
        # `epa_raw_stage8` は prep時に `float(row["epa_raw"])`
        # （`make_inputs.py:1062`、`row["epa_raw"]` は
        # `dft_utils._load_track_v_raw_population():695-713` が
        # `08_epa_raw/output/{gen_id}/epa_raw.csv` から結合した値）として
        # 既に書き込み済みであり、ここではそれをそのまま読む
        # （新たな結合を発明しない・LESSONS C7）。
        result["epa_raw_stage8"] = repr(float(meta["epa_raw_stage8"]))
        fixed_idx = None
        n_atoms_relax = None
    else:
        fixed_idx = np.array(meta["fixed_atom_indices"], dtype=int)
        n_atoms_relax = meta["n_atoms"]

    dft_cfg = config["dft"]
    nsw = dft_cfg["nsw_relax"]
    nelm = dft_cfg["nelm"]
    ediffg_abs = abs(dft_cfg["ediffg"])

    if sp_only:
        # SP-onlyトラックにrelax由来の収束条件は存在しない（設計図26 I-3）。
        # relax_dir is None を「relax条件不成立」として評価すると全件が
        # 非収束になるため、ここで relax_converged を無条件 True にする。
        relax_converged = True
    else:
        relax_outcar = relax_dir / "OUTCAR"
        relax_oszicar = relax_dir / "OSZICAR"
        if not relax_outcar.exists() or not relax_oszicar.exists():
            result["status"] = "missing_relax"
            return result

        n_continuation = 0
        cont_marker = relax_dir / "CONTINUATION_USED"
        if cont_marker.exists():
            try:
                n_continuation = int(cont_marker.read_text().strip())
            except ValueError:
                n_continuation = 0
        result["n_continuation"] = n_continuation

        n_ionic = dft_utils.count_ionic_steps(relax_oszicar)
        scf_relax = dft_utils.last_step_scf_count(relax_oszicar)
        forces = dft_utils.parse_last_total_force(relax_outcar)
        result["n_ionic"] = n_ionic

        max_force = None
        if forces is not None and forces.shape[0] == n_atoms_relax:
            max_force = dft_utils.max_force_free(forces, fixed_idx, n_atoms_relax)
            result["max_force_eVA"] = repr(max_force)

        relax_converged = (
            n_ionic > 0 and n_ionic < nsw
            and max_force is not None and max_force <= ediffg_abs
            and scf_relax is not None and scf_relax < nelm
        )

    sp_outcar = sp_dir / "OUTCAR"
    sp_oszicar = sp_dir / "OSZICAR"
    if not sp_outcar.exists() or not sp_oszicar.exists():
        result["status"] = "nonconverged" if not relax_converged else "missing_sp"
        return result

    scf_sp = dft_utils.last_step_scf_count(sp_oszicar)
    sp_electronic_converged = scf_sp is not None and scf_sp < nelm

    # 設計図25 §3-1 D-2/D-3: E_SP_dft は config.dft.energy_convention が選ぶ
    # 規約（既定sigma0=E0）。E_SP_dft_toten/entropy_term_eV_per_atomは規約に
    # 関わらず常に算出する診断・SI列（比較目的。parse_last_toten()自体は不変）。
    energy_parser = _resolve_energy_parser(dft_cfg)
    e_sp = energy_parser(sp_outcar)
    e_sp_toten = dft_utils.parse_last_toten(sp_outcar)
    if e_sp_toten is not None:
        result["E_SP_dft_toten"] = repr(e_sp_toten)

    sp_meta_path = sp_dir / "meta.json"
    n_top_dft = None
    if sp_meta_path.exists():
        with open(sp_meta_path, encoding="utf-8") as f:
            n_top_dft = json.load(f).get("n_top")
    elif sp_only:
        # 【設計図と実データの食い違い・実装時に発見】`sp_trackv/.../` には
        # meta.json が存在しない（SP prep時に書かれるのは`inputs_trackv/`
        # 側のみ）。track V は post-relax構造（topn CIF）をそのままSP入力に
        # 使っており（設計図21 r1 §3.5）、`inputs_trackv/.../meta.json` の
        # `n_atoms` が N_top に等しい（prep時に
        # `make_inputs.py:1016-1019` が topn CIF の実測原子数と
        # post_relax_epa.csv の N_top の一致を既に assert 済み）。
        n_top_dft = meta.get("n_atoms")

    if e_sp_toten is not None and n_top_dft:
        e_sp_without_entropy = dft_utils.parse_last_energy_without_entropy(sp_outcar)
        entropy_term = (e_sp_toten - e_sp_without_entropy) / n_top_dft
        result["entropy_term_eV_per_atom"] = repr(entropy_term)

    if e_sp is not None and n_top_dft:
        epa_dft = e_sp / n_top_dft
        result["N_top"] = n_top_dft
        result["E_SP_dft"] = repr(e_sp)
        result["EPA_dft"] = repr(epa_dft)

        # 設計図14 §3-3 点3: N_top_dft を post_relax_epa.csv の N_top と突合。
        # 不一致は即例外（silent fallback禁止, LESSONS C1）。
        key = (cand_id, cond)
        mace_row = post_relax_lookup.get(key)
        if mace_row is None:
            sys.exit(
                f"ERROR: (id={cand_id}, cond={cond}) not found in post_relax_epa.csv "
                "for N_top/EPA_post cross-check (design 14 §3-3 point 3)."
            )
        if int(mace_row["N_top"]) != int(n_top_dft):
            sys.exit(
                f"ERROR: N_top mismatch for id={cand_id} cond={cond}: "
                f"N_top_dft={n_top_dft} != N_top_mace={mace_row['N_top']} (design 14 §3-3 point 3)."
            )
        epa_mace_post = mace_row["EPA_post"]
        result["EPA_mace_post"] = repr(epa_mace_post)
        result["delta_eV"] = repr(epa_dft - epa_mace_post)

    result["status"] = "converged" if (relax_converged and sp_electronic_converged) else "nonconverged"
    return result


def _bootstrap_ci_1d(values: list[float], seed: int, n_boot: int, statistic) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return (float("nan"), float("nan"))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats[b] = statistic(arr[idx])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def _bootstrap_ci_corr(x: list[float], y: list[float], seed: int, n_boot: int, corr_fn) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(xa)
    if n < 3:
        return (float("nan"), float("nan"))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats[b] = corr_fn(xa[idx], ya[idx])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def _write_stats(rows: list[dict[str, Any]], out_path: Path, bootstrap_seed: int) -> None:
    """§3-3 point5: MAE / Pearson r / Spearman rho + bootstrap 95%CI
    (B=10000, seed=42, percentile), n_converged, and the D11-B secondary
    (EPA_dft vs Stage 8 raw EPA MAE)."""
    from scipy.stats import pearsonr, spearmanr

    conv = [r for r in rows if r["status"] == "converged" and r["delta_eV"] != ""]
    n_converged = len(conv)
    deltas = [float(r["delta_eV"]) for r in conv]
    epa_dft_vals = [float(r["EPA_dft"]) for r in conv]
    epa_mace_vals = [float(r["EPA_mace_post"]) for r in conv]
    epa_raw8_vals = [float(r["epa_raw_stage8"]) for r in conv]

    n_boot = 10000
    if n_converged >= 2:
        mae = float(np.mean(np.abs(deltas)))
        mae_ci = _bootstrap_ci_1d(deltas, bootstrap_seed, n_boot, lambda a: float(np.mean(np.abs(a))))
        pearson_r = float(pearsonr(epa_mace_vals, epa_dft_vals)[0])
        spearman_rho = float(spearmanr(epa_mace_vals, epa_dft_vals)[0])
        pearson_ci = _bootstrap_ci_corr(
            epa_mace_vals, epa_dft_vals, bootstrap_seed, n_boot,
            lambda a, b: float(pearsonr(a, b)[0]) if len(set(a)) > 1 and len(set(b)) > 1 else float("nan"),
        )
        spearman_ci = _bootstrap_ci_corr(
            epa_mace_vals, epa_dft_vals, bootstrap_seed, n_boot,
            lambda a, b: float(spearmanr(a, b)[0]) if len(set(a)) > 1 and len(set(b)) > 1 else float("nan"),
        )
        raw8_deltas = [d - r for d, r in zip(epa_dft_vals, epa_raw8_vals)]
        mae_vs_raw8 = float(np.mean(np.abs(raw8_deltas)))
    else:
        mae = float(np.mean(np.abs(deltas))) if deltas else None
        mae_ci = (float("nan"), float("nan"))
        pearson_r = spearman_rho = None
        pearson_ci = spearman_ci = (float("nan"), float("nan"))
        mae_vs_raw8 = None

    stats = {
        "n_converged": n_converged,
        "mae_eV": mae,
        "mae_eV_ci95": list(mae_ci),
        "pearson_r": pearson_r,
        "pearson_r_ci95": list(pearson_ci),
        "spearman_rho": spearman_rho,
        "spearman_rho_ci95": list(spearman_ci),
        "bootstrap_seed": bootstrap_seed,
        "n_bootstrap": n_boot,
        "mae_epa_dft_vs_stage8_raw_eV": mae_vs_raw8,
    }
    out_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"[collect] wrote {out_path} (n_converged={n_converged}, MAE={mae})")


# --- track G（設計図38 §3-4 手順5）------------------------------------------------
#
# 完全に独立した経路（既存 D/healed/V の collect_one・出力には触れない）。Track G の全計算
# （ref / ksp / cand）と、既存の Track D・healed の (110) 緩和 OUTCAR の E0（読むだけで再計算しない）を
# `dft_trackg_energies.csv` へまとめる。

TRACK_G_FIELDNAMES = [
    "name", "kind", "cond", "id", "n_atoms", "E0_eV", "TOTEN_eV", "converged", "n_ionic", "source_dir",
]
_RELAX_OK_TEXT = "reached required accuracy"


def _track_g_row(
    name: str, kind: str, cond: str, cand_id: str, n_atoms: Any, run_dir: Path, mode: str,
    nelm: int, project_root: Path,
) -> dict[str, Any]:
    """1 計算の E0/TOTEN/収束。relax は OUTCAR の "reached required accuracy"、sp は電子ループ
    （最終イオンステップの SCF 反復数）< NELM（既存パーサ `last_step_scf_count` の判定を流用）。
    OUTCAR・エネルギー行が無ければ converged=False の空行（黙って落とさない・LESSONS C1）。"""
    row: dict[str, Any] = {
        "name": name, "kind": kind, "cond": cond, "id": cand_id, "n_atoms": n_atoms,
        "E0_eV": "", "TOTEN_eV": "", "converged": False, "n_ionic": "",
        "source_dir": str(run_dir.relative_to(project_root)),
    }
    outcar, oszicar = run_dir / "OUTCAR", run_dir / "OSZICAR"
    if not outcar.exists():
        return row
    try:
        _ewo, e0 = dft_utils.parse_last_energy_summary(outcar)
    except SystemExit:
        return row
    toten = dft_utils.parse_last_toten(outcar)
    row["E0_eV"] = repr(e0)
    row["TOTEN_eV"] = "" if toten is None else repr(toten)
    if oszicar.exists():
        row["n_ionic"] = dft_utils.count_ionic_steps(oszicar)
    if mode == "relax":
        row["converged"] = _RELAX_OK_TEXT in outcar.read_text(errors="replace")
    else:
        scf = dft_utils.last_step_scf_count(oszicar)
        row["converged"] = bool(scf is not None and scf < nelm)
    return row


def run_collect_track_g(config: dict[str, Any], project_root: Path | None = None) -> Path:
    root = project_root or PROJECT_ROOT
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")
    out_dir = root / "11_dft" / "output" / gen_id
    run_root = out_dir / "relax_trackg"
    nelm = config["dft"]["nelm"]

    rows: list[dict[str, Any]] = []
    found_manifest = False
    for part in ("ref", "ksp", "cand"):
        mpath = out_dir / f"trackg_{part}_manifest.json"
        if not mpath.exists():
            continue
        found_manifest = True
        manifest = json.loads(mpath.read_text())
        for c in manifest["calcs"]:
            rows.append(_track_g_row(
                c["name"], f"G_{part}", c.get("cond", ""), c.get("id", ""), c.get("n_atoms", ""),
                run_root / c["name"], c["mode"], nelm, root,
            ))
    if not found_manifest:
        sys.exit(f"ERROR: no trackg_*_manifest.json under {out_dir} (run --substage prep --track G first).")

    # 既存 Track D / healed の (110) 緩和 OUTCAR（読むだけ）
    for r in _load_track_assignment_rows(out_dir):
        if r.get("facet") != "110" or r.get("track") not in ("D", "healed"):
            continue
        cond, cid = r["cond"], r["id"]
        meta_path = out_dir / "inputs" / cond / cid / "meta.json"
        n_atoms = json.loads(meta_path.read_text())["n_atoms"] if meta_path.exists() else ""
        kind = "existing_D" if r["track"] == "D" else "existing_healed"
        rows.append(_track_g_row(
            f"existing_{cond}_{cid}", kind, cond, cid, n_atoms,
            out_dir / "relax" / cond / cid, "relax", nelm, root,
        ))

    path = out_dir / "dft_trackg_energies.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TRACK_G_FIELDNAMES, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    n_g = sum(1 for r in rows if r["kind"].startswith("G_"))
    n_conv_g = sum(1 for r in rows if r["kind"].startswith("G_") and r["converged"])
    print(f"[collect-G] wrote {path} ({len(rows)} rows; Track G {n_g}, converged {n_conv_g}; "
          f"existing D/healed (110) {len(rows) - n_g})")
    return path


def run_collect(config: dict[str, Any], track: str, extra_ids: list[str] | None = None) -> None:
    """設計図25 r1 §3-2 E-3 / 設計図26 §3-1。`track` は必須（呼び出し側=
    run.pyが省略時にsys.exitする。ここでも空文字列等の不正値を二重に弾く）。
    `selected` はトラック種別ごとの正本CSVから直接構成し
    （`_RELAX_BASED_TRACKS`: `track_assignment.csv`、`_SP_ONLY_TRACKS`:
    `track_v_assignment.csv`）、`stage11_selection_manifest.json` は一切
    読まない（r0の可変manifest依存を解消。改訂記録参照）。"""
    if not track:
        sys.exit(
            "ERROR: run_collect: track is required "
            "(design 25 r1 §3-2 E-3; no manifest/yaml fallback)."
        )
    gen_id = config.get("registry", {}).get("gen_id")
    if not gen_id:
        sys.exit("ERROR: registry.gen_id is unset (null).")

    if track == "G":
        if extra_ids:
            sys.exit("ERROR: --extra-ids is not supported for --track G (design 38 §3-4).")
        run_collect_track_g(config)
        return

    out_dir = PROJECT_ROOT / "11_dft" / "output" / gen_id
    selected = _build_selected_for_track(track, extra_ids or [], out_dir)

    post_relax_lookup = _load_post_relax_lookup(gen_id)

    rows = [collect_one(r, config, out_dir, post_relax_lookup, track) for r in selected]

    # 設計図25 §3-2 E-1: 出力名にtrack接尾辞を付ける
    # (dft_epa_{track}.csv / mace_vs_dft_stats_{track}.json)。接尾辞なしの
    # 旧 dft_epa.csv / mace_vs_dft_stats.json は一切書き込まない
    # (2026-08-13確定のトラックD版として残す。設計図25 §7禁止事項)。
    epa_csv_path = out_dir / f"dft_epa_{track}.csv"
    with open(epa_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DFT_EPA_FIELDNAMES)
        w.writeheader()
        w.writerows(rows)
    n_converged = sum(1 for r in rows if r["status"] == "converged")
    print(f"[collect] wrote {epa_csv_path} ({len(rows)} rows, {n_converged} converged)")

    bootstrap_seed = config.get("evaluate", {}).get("stats", {}).get("bootstrap_seed", 42)
    _write_stats(rows, out_dir / f"mace_vs_dft_stats_{track}.json", bootstrap_seed)
