#!/usr/bin/env python3
"""Stage 11 (DFT) substage: post-novelty（設計図22: DFT後 novelty 再判定と
F-N1/F-N2 較正）。

設計図18 §5 で事前登録された「DFT で緩和した後も novel であり続けるか」を
検証するパイプライン。`10_evaluate/scripts/novelty_unique.py` の判定関数
（`load_reference_buckets` / `build_matcher` / `evaluate_phase`）を import し
て再利用する（物理コピー禁止・自己完結の原則#2・LESSONS C7）。本モジュール
自体は判定ロジックを一切再実装しない。

`--mode` 3種（設計図22 §5）:
  calibrate : F-N1（必ず通る側）/ F-N2（必ず落ちる側）の較正。DFT 不要。
              入力は MACE緩和後 topn CIF（`10_evaluate/output/<gen_id>/
              topn/<cond>/<id>_topN.cif`）。A-N1/A-N2/A-N3 を判定する。
              -> `11_dft/output/<gen_id>/post_dft_novelty_calibration.csv`
              （2行）。A-N3 (A-N1 かつ A-N2) が FAIL なら非ゼロ終了する
              （設計図18 `:101`「両方が通らない限り本適用しない」）。
  regress   : 新パイプラインに topn/ 全件を通し、既存
              `10_evaluate/stats/novelty_unique_postrelax_<gen_id>.csv` と
              `novel`/`unique`/`matched_ref_material_id` が全件一致するか
              確認する（A-N4）。DFT 不要。ファイル出力は行わず、一致/不一致
              件数を標準出力へ報告する。1件でも不一致なら非ゼロ終了する。
  apply     : DFT 緩和後の CONTCAR（トラックD 18件）に対する本判定
              （§3.2）。事前に calibrate が両方 PASS していることを
              `post_dft_novelty_calibration.csv` から確認してからでないと
              実行しない（設計図18 `:101`）。
              -> `11_dft/output/<gen_id>/post_dft_novelty.csv`（18行）。
              A-N5〜A-N9 を判定する。
  c13-probe : 2026-08-13 レビュー（陰性対照プローブ、LESSONS C13/C15。
              `docs/reviews/2026-08-13_post-dft-novelty-negative-control-gap.md`）。
              healed 群 gen_37（F-N2 と同一構造）の DFT緩和後 CONTCAR を
              apply と同一経路（`_rejudge_dft_relaxed_structure` を共有・
              複製しない）で判定し、F-N2（MACE幾何）の値と並記する。
              `post_dft_novelty.csv`/`post_dft_novelty_calibration.csv` は
              読むだけで書き換えない。
              -> `11_dft/output/<gen_id>/post_dft_novelty_c13_probe.csv`（1行）。
              A-N9 の判定母集団（トラックD 18件）はこの測定で変更しない。

【最重要・設計図22 §2-1】DFT後 CONTCAR は必ず cut_topn を適用してから判定
する。cut_topn せずフル構造（62〜65原子）のまま判定にかけると、参照349件
（16〜20原子）の原子数バケットが必ず空になり、全件が自動的に "novel" と
判定される（比較相手がいないだけで「新規構造だから novel」ではない）。

書き込みは `11_dft/output/<gen_id>/post_dft_novelty*.csv` のみ（設計図22
§6）。`relax/`・`sp/`・`sp_trackv/` は読むだけ。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

from ase.io import read
from pymatgen.io.ase import AseAtomsAdaptor

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# F-N2（必ず落ちる側）の「行識別ラベル」。config.dft.post_novelty から読む
# 値（f_n1_id 等）と違い、これは較正CSVの行を指す固定ラベルであり
# パラメータではないためモジュール定数とする（設計図22 §3.3 の表見出しと
# 同一文字列）。
_CHECK_F_N1 = "F-N1"
_CHECK_F_N2 = "F-N2"


def _import_novelty_pipeline():
    """`10_evaluate/scripts` を sys.path に足して既存モジュールを import する
    （設計図22 §3.1・§6・LESSONS C7。物理コピーを作らない。
    `11_dft/scripts/make_inputs.py:224-225` の cut_topn import と同じ形）。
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


# --- mode: calibrate (F-N1 / F-N2, 設計図22 §3.3) ---------------------------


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
    print(f"[post-novelty][calibrate] A-N3 (A-N1 かつ A-N2): {'PASS' if a_n3_pass else 'FAIL'}")
    print(f"[post-novelty][calibrate] wrote {out_csv}")

    if not a_n3_pass:
        sys.exit(
            "ERROR: A-N3 FAIL (F-N1/F-N2 calibration did not both PASS). "
            "§3.2 の本適用 (--mode apply) を実行してはならない（設計図18 `:101`／設計図22 §4/§8）。"
        )


# --- mode: regress (A-N4, 設計図22 §3.1・§4) --------------------------------


def run_regress(config: dict[str, Any]) -> None:
    gen_id = _require_gen_id(config)
    novelty_cfg = _require_novelty_cfg(config)
    _dft_output_dir(gen_id)  # 存在確認のみ（本モードはファイルを書かない）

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
            "(既存CSV側を疑う前にコードを疑うこと。設計図22 §4-2)。"
        )
    print("[post-novelty][regress] A-N4: PASS (全件一致)")


# --- mode: apply (§3.2 本適用. A-N5〜A-N9) -----------------------------------


def _relax_converged(outcar_path: Path) -> bool:
    """VASP OUTCAR の標準収束メッセージで判定する（実体検査・LESSONS C2）。
    2026-08-13 実測: 19件全 relax OUTCAR に1回出現することを確認済み
    （親の delegation prompt「親が実測で確定させた事実」節参照）。"""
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
    """DFT緩和後 CONTCAR 1件を cut_topn -> unwrap_z -> vac_normalize ->
    AseAtomsAdaptor -> matcher.fit の同一経路で判定する共有ロジック
    （設計図22 §3.2 手順そのもの）。

    `run_apply`（トラックD 18件の本判定）と、陰性対照プローブ
    （`run_c13_probe`、2026-08-13 レビュー
    `docs/reviews/2026-08-13_post-dft-novelty-negative-control-gap.md`）の
    両方から呼ばれる唯一の実体。判定ロジックを複製しない（LESSONS C7）。

    A-N5（cut後原子数が post_relax_epa.csv の N_top と一致するかの assert）
    はここでは行わない（呼び出し側が比較対象の N_top を持っているため）。
    ここで返す `N_top_dft` を呼び出し側が比較する。

    Returns:
        status: "missing_contcar" | "not_converged" | "judged"
        N_top_dft: int | None（judged のときのみ int）
        novel_postdft: bool | None（judged のときのみ bool）
        matched_ref_material_id_dft: str（judged 以外は ""）
        bucket_size: int | None（judged のときのみ、使用した参照バケットの要素数）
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
    """A-N7（LESSONS C12・「必ず落ちる側」の検算）: 意図的に存在しない原子数
    （cut_topn を適用しないフル構造 CONTCAR）を1件判定にかけ、A-N6のバケット
    空検査が実際に FAIL することを実測する（設計図22 §4 A-N7）。
    結果は破棄用の診断であり post_dft_novelty.csv を上書きしない。
    """
    if not track_rows:
        sys.exit("ERROR: A-N7 selfcheck: track_rows is empty.")
    probe = track_rows[0]
    contcar = out_dir / "relax" / probe["cond"] / probe["id"] / "CONTCAR"
    if not contcar.exists():
        sys.exit(f"ERROR: A-N7 selfcheck: {contcar} not found.")
    atoms = read(str(contcar), format="vasp")
    struct = AseAtomsAdaptor.get_structure(atoms)  # cut_topn を意図的に適用しないフル構造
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
            "ERROR: A-N7 FAIL: フル構造（cut_topn未適用）CONTCARが非空の参照バケットに一致した"
            f"（n_atoms={n_atoms_full}, bucket_size={len(bucket)}）。"
            "A-N6 がこの退化入力を検出できない＝機能していない（設計図22 §4 A-N7・LESSONS C12）。"
        )
    print("[post-novelty][apply] A-N7 selfcheck: PASS (A-N6 は退化入力を正しく検出できる)")
    return a_n6_would_fail


def run_apply(config: dict[str, Any]) -> None:
    gen_id = _require_gen_id(config)
    novelty_cfg = _require_novelty_cfg(config)
    out_dir = _dft_output_dir(gen_id)

    # 設計図18 `:101`／設計図22 §3.3: calibrate が両方 PASS していることを
    # post_dft_novelty_calibration.csv から確認してからでないと apply しない。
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
                "A-N3 が不成立のため本適用を実行しない（設計図18 `:101`／設計図22 §4/§8）。"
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

    # A-N7: A-N6 が壊れていないことを本適用のたびに検算する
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

        # 共有ロジック（apply/probe 共用。LESSONS C7・判定ロジックを複製しない）。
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

        # A-N5: silent fallback 禁止（LESSONS C1）。不一致は即例外。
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

    # A-N6（親指定・設計図22 §2-1/§4）: 全件判定してから集計してチェックする
    # （逐次停止しない。0のバケットが1件でもあれば診断を全部出してから落とす）。
    print(f"[post-novelty][apply] reference bucket sizes by n_atoms (judged targets only): {bucket_sizes}")
    zero_buckets = sorted(n for n, sz in bucket_sizes.items() if sz == 0)
    if zero_buckets:
        sys.exit(
            f"ERROR: A-N6 FAIL: reference bucket empty for n_atoms in {zero_buckets} "
            "(比較相手ゼロで自動 novel。設計図22 §2-1/A-N6)."
        )
    print("[post-novelty][apply] A-N6: PASS (judged 対象に空バケットなし)")

    n_not_judged = n_status["not_converged"] + n_status["missing_contcar"]
    print(f"[post-novelty][apply] A-N8: status != 'judged' count = {n_not_judged}")

    n_novel_postdft = sum(1 for r in rows_out if r["status"] == "judged" and r["novel_postdft"] is True)
    print(
        f"[post-novelty][apply] A-N9: DFT後も novel==True の件数 = {n_novel_postdft} / "
        f"{n_status['judged']} judged (track D total={len(track_rows)})"
    )
    for r in rows_out:
        if r["status"] == "judged" and r["novel_postdft"] is False:
            print(
                f"[post-novelty][apply]   healed-after-DFT: id={r['id']} cond={r['cond']} "
                f"matched_ref={r['matched_ref_material_id_dft']}"
            )


# --- mode: c13-probe（陰性対照プローブ・LESSONS C13/C15） --------------------


def run_c13_probe(config: dict[str, Any]) -> None:
    """2026-08-13 レビュー
    `docs/reviews/2026-08-13_post-dft-novelty-negative-control-gap.md` §3/§4
    に基づく陰性対照プローブ。

    healed 群 `gen_37`（F-N2 と同一構造）の **DFT緩和後 CONTCAR** を、
    `run_apply` と同一の判定経路（`_rejudge_dft_relaxed_structure`。ロジック
    は複製せず共有関数を再利用する・LESSONS C7）に通し、`novel` /
    `matched_ref_material_id` / `N_top_dft` / 使用した参照バケットサイズを
    実測する。F-N2（MACE 幾何、`post_dft_novelty_calibration.csv`）の値を
    そのまま読み出し並記する（再計算しない。既に確定した値の再利用）。

    `post_dft_novelty.csv`・`post_dft_novelty_calibration.csv` は一切読むだけ
    で書き換えない。出力は `post_dft_novelty_c13_probe.csv`（1行）のみ。
    A-N9 の判定母集団（トラックD 18件）はこの測定によって変更されない
    （レビュー §4 補足）。

    解釈（H1/H2 のいずれが支持されるか）はここでは判定しない（レビュー §4
    の事前登録に基づく解釈は親／ユーザーの領分）。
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

    # F-N2（MACE幾何）の確定値は post_dft_novelty_calibration.csv から読み出す
    # だけで再計算しない（読み取り専用・書き換えない）。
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
            f"ERROR: {calib_csv} の F-N2 行 (id={fn2_calib['id']}, cond={fn2_calib['cond']}) が "
            f"config.dft.post_novelty (f_n2_id={probe_id}, f_n2_cond={probe_cond}) と一致しない。"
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
