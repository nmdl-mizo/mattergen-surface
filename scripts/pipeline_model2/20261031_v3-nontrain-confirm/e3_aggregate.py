#!/usr/bin/env python
"""e3_aggregate.py — 設計図72 §3-3 集計: 5 腕（L1〜L4 各 128・U 64）の生成物・単点・緩和を標本ごとに結合して EV/results/eval_samples.csv を作る（判定はしない）。

入力（既定は EV 直下。合成入力のドライランは --ev で差し替える）:
  gen/<arm>/{gen_<i>.cif, samples.csv, gen_check.csv, prior_sha.csv}   gen_v3.py の出力（FIXED 32 原子が先頭、MASTER が続く）
  sp/<arm>.csv                                                         file,energy_eV,n_atoms（p1_s4_sp.py。生成直後構造の MACE 単点）
  relax/<arm>/shard_*/summary.csv と緩和済み CIF                       pipeline/relax_slabs.py の出力（src,relaxed_cif,energy_eV,converged,...）
  results/{split_keys,enum_keys_post,attractors_v3,targets,n_seq}.csv/json（参照表。--ref-dir で差し替え）
転用元: SRC/scripts/c3_aggregate.py（process_sample・min_dist・max_disp・件数の自己整合）。γ の式は e_common.gamma_abs（定数は V3/results/constants.json）。

broken_pre: (a) 最小原子間距離（最小映像）< 2.0 Å (b) FIXED のずれ ≥ 1e-3 Å (c) MASTER の z が [Z_LO_FRAC, Z_HI_FRAC] の外（反射で構成上 0。0 でなければ実装の欠陥として停止）
            (d) 単点の失敗・CIF 欠落・原子数不一致・非 Pt。
broken_post: broken_pre、または緩和の非収束、緩和後の最小距離 < 2.0 Å、緩和後に MASTER の最小 z が FIXED の最大 z を下回る。
tied_group: 対 i の中で MASTER 座標の最大差 < 1e-4 Å の標本は同じ群（"i:<代表の腕の添字>"）。γ ではなく座標で判定（§3-4）。U は空。
match_split: broken_post の行は空文字。それ以外は unassignable → multi_split → train → val → test → enum_other → novel（e_common.classify_match）。
使い方（mace-mh env・CPU）: python e3_aggregate.py [--ev <root>] [--ref-dir <dir>] [--out-dir <dir>] [--expect-l 128 --expect-u 64]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e_common as ec  # noqa: E402

COLS = ["arm", "i", "N", "target", "in_range", "gamma_pre", "gamma_post", "d_gamma_relax", "min_dist_pre", "min_dist_post", "broken_pre",
        "broken_pre_reason", "broken_post", "converged", "max_disp_relax", "key_pre", "n_unmatched_pre", "key_post", "n_unmatched_post",
        "attr_match_post", "match_split", "tied_group"]


def sample_key(p: str) -> str:
    pp = Path(p)
    return f"{pp.parent.name}/{pp.name}"


def read_csv_rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def min_image_fixed_dev(frac: np.ndarray, ref_frac: np.ndarray, cell: np.ndarray) -> float:
    """gen_v3.py の min_image_fixed_dev と同じ式（xy は最小像、z はそのまま、デカルト距離の最大）。"""
    d = frac - ref_frac
    d[:, :2] = (d[:, :2] + 0.5) % 1.0 - 0.5
    return float(np.linalg.norm(d @ cell, axis=1).max())


def load_scaffold():
    from ase.io import read

    a = read(ec.resolve(f"{ec.SRC}/templates/N56.cif"), index=0)
    frac = np.asarray(a.get_scaled_positions(wrap=True), float)
    cell = np.asarray(a.cell.array, float)
    z = (frac @ cell)[:, 2]
    return frac[np.argsort(z, kind="stable")[: ec.N_FIX]], cell


def pairing_status(ev_root: str, n_l: int = ec.N_PAIRS, n_u: int = ec.N_U) -> dict:
    """§3-4 対の成立: prior sha が L1〜L4 の全対で一致（U は i<64 で L1 と一致）なら paired、1 つでも違えば stratified。"""
    sha = {}
    for a in ec.ARMS:
        p = Path(ev_root) / "gen" / a / "prior_sha.csv"
        if not p.exists():
            return dict(status="unknown", reason=f"{p} が無い（--log-prior-sha 付きで生成していない）")
        d = pd.read_csv(p)
        sha[a] = dict(zip(d["idx"].astype(int), d["prior_sha256_master_f32"]))
    base = ec.ARMS_L[0]   # 設計図105: 基準は L3（R99 は L1）
    n_chk = n_eq = 0
    per_arm = {}
    for a in ec.ARMS_L[1:]:
        e = sum(1 for i in range(n_l) if sha[base].get(i) is not None and sha[a].get(i) == sha[base][i])
        per_arm[a] = e
        n_chk += n_l
        n_eq += e
    eu = sum(1 for i in range(n_u) if sha[base].get(i) is not None and sha["U"].get(i) == sha[base][i])
    per_arm[f"U(i<{n_u})"] = eu
    n_chk += n_u
    n_eq += eu
    st = "paired" if n_eq == n_chk else "stratified"
    return dict(status=st, n_checked=n_chk, n_equal=n_eq, equal_rate=n_eq / n_chk, per_arm_equal_vs_base=per_arm,
                note=f"{base} を基準に L4（128 対）と U（先頭 {n_u} 対）の MASTER 行の prior sha256 を比べた")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ev", default=ec.EV, help="gen/sp/relax/n_seq の置き場（既定 EV）")
    ap.add_argument("--ref-dir", default=f"{ec.EV}/results", help="split_keys/enum_keys_post/attractors_v3/targets（既定 EV/results）")
    ap.add_argument("--out-dir", default=f"{ec.EV}/results")
    ap.add_argument("--expect-l", type=int, default=ec.N_PAIRS)
    ap.add_argument("--expect-u", type=int, default=ec.N_U)
    ap.add_argument("--allow-z-outside", action="store_true", help="合成入力のドライラン専用（broken (c) を停止にしない）")
    args = ap.parse_args()
    t0 = time.time()
    ev, ref, out = Path(args.ev), Path(args.ref_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("eval_samples.csv", "eval_extra.csv", "pairing.json"):
        if (out / f).exists():
            ec.fatal(f"{out / f} が既に存在（上書き禁止）")

    from ase.io import read
    from ase.geometry import find_mic

    import p2_common as pc

    C = ec.load_consts()
    z_lo, z_hi = float(C["Z_LO_FRAC"]), float(C["Z_HI_FRAC"])
    t = {k: float(json.loads((ref / "targets.json").read_text())[f"t_{k}"]) for k in (1, 2, 3, 4)}
    # 参照表（ref-dir から。ec.load_ref_tables は EV/results 固定なのでここで読む）
    sk = pd.read_csv(ref / "split_keys.csv", keep_default_na=False)
    key_sets = {s: set(sk.loc[(sk["split"] == s) & (sk["n_unmatched"] == 0), "key_post"]) for s in ("train", "val", "test")}
    ek = pd.read_csv(ref / "enum_keys_post.csv", keep_default_na=False)
    enum_set = set(ek.loc[ek["n_unmatched"] == 0, "key_post"])
    at = pd.read_csv(ref / "attractors_v3.csv", keep_default_na=False)
    att_keys = set(at.loc[at["n_unmatched"] == 0, "key_post"])
    by_n = {}
    for r in ec.read_split("train"):
        by_n.setdefault(r["N"], []).append(r["gamma"])
    inr_tab = ec.in_range_table(by_n, t)
    model, _rows, _crow = ec.make_site_model()
    fixed_ref, cell_ref = load_scaffold()
    nseq = pd.read_csv(ev / "results" / "n_seq.csv")["N"].to_numpy() if (ev / "results" / "n_seq.csv").exists() else \
        pd.read_csv(ref / "n_seq.csv")["N"].to_numpy()
    print(f"targets={t}  A={C['A']}  z band=[{z_lo:.6f},{z_hi:.6f}]  n_seq 先頭={nseq[:8].tolist()}  ev={ev}")

    rows, extra = [], []
    stop_c = []
    n_expect = {a: args.expect_l for a in ec.ARMS_L}
    n_expect[ec.ARM_U] = args.expect_u
    pre_master = {}   # (arm, i) -> (MASTER 分数座標, セル対角)
    for arm in ec.ARMS:
        gdir = ev / "gen" / arm
        samples = read_csv_rows(gdir / "samples.csv")
        if len(samples) != n_expect[arm]:
            ec.fatal(f"{arm}: samples.csv の行数 {len(samples)} != 期待 {n_expect[arm]}")
        sp = {}
        for r in read_csv_rows(ev / "sp" / f"{arm}.csv"):
            k = sample_key(r["file"])
            if k in sp:
                ec.fatal(f"{arm}: 単点の file が重複: {k}")
            e = r["energy_eV"]
            try:
                ev_ = float(e) if e and not str(e).startswith("ERR") else None
            except ValueError:
                ev_ = None
            sp[k] = dict(E=ev_, raw=e, n=int(r["n_atoms"]) if r.get("n_atoms") else None)
        relax = {}
        for r in pc.read_all_summary_rows(str(ev / "relax" / arm)):
            if not r.get("src"):
                continue
            k = sample_key(r["src"])
            if k in relax:
                ec.fatal(f"{arm}: 緩和の summary に同じ src が複数: {k}")
            relax[k] = r
        for s in samples:
            i, N = int(s["idx"]), int(s["N"])
            if N != int(nseq[i]):
                ec.fatal(f"{arm} i={i}: N={N} が n_seq.csv の {int(nseq[i])} と不一致（AC-E1）")
            key = f"{arm}/gen_{i}.cif"
            k_lv = ec.K_OF.get(arm)
            target = t[k_lv] if k_lv else None
            in_range = bool(inr_tab[(N, k_lv)]) if k_lv else None
            rs = []
            atoms_pre = None
            gen = Path(ec.resolve(str(gdir / f"gen_{i}.cif")))
            if not gen.exists():
                rs.append("gen_cif_missing")
            else:
                atoms_pre = read(str(gen))
                if len(atoms_pre) != N:
                    rs.append(f"n_atoms={len(atoms_pre)}!={N}")
                    atoms_pre = None
            min_pre = fixed_dev = z_out = np.nan
            if atoms_pre is not None:
                if not all(z == 78 for z in atoms_pre.get_atomic_numbers()):
                    rs.append("non_Pt")
                min_pre = ec.min_dist_mic(atoms_pre)
                if min_pre < ec.MIN_DIST_A:
                    rs.append("min_dist_pre")
                frac = np.asarray(atoms_pre.get_scaled_positions(wrap=False), float)
                cellm = np.asarray(atoms_pre.cell.array, float)
                fixed_dev = min_image_fixed_dev(frac[: ec.N_FIX], fixed_ref, cellm)
                if fixed_dev >= ec.FIXED_DEV_TOL:
                    rs.append("fixed_dev")
                mz = frac[ec.N_FIX:, 2]
                z_out = float(max((z_lo - mz.min()) * cellm[2, 2], (mz.max() - z_hi) * cellm[2, 2], 0.0))
                if z_out > ec.Z_TOL_A:
                    rs.append("master_z_out")
                    stop_c.append((arm, i, z_out))
                if abs(pc.compute_area(atoms_pre) - float(C["A"])) > ec.AREA_TOL:
                    ec.fatal(f"{key}: 面積が constants.json の A と 1e-4 Å^2 を超えて違う")
                fm, cd = ec.master_frac_and_cell(atoms_pre, np.arange(ec.N_FIX, N))
                pre_master[(arm, i)] = (fm, cd)
            spr = sp.get(key)
            E_sp = None
            if spr is None:
                rs.append("sp_missing")
            elif spr["E"] is None or not np.isfinite(spr["E"]):
                rs.append("sp_fail")
            elif spr["n"] is not None and spr["n"] != N:
                rs.append("sp_n_atoms")
            else:
                E_sp = spr["E"]
            broken_pre = bool(rs)
            gamma_pre = ec.gamma_abs(E_sp, N, C) if E_sp is not None else np.nan
            # --- 緩和後 ---
            rp = []
            atoms_post = None
            E_rx = None
            conv = ""
            rrow = relax.get(key)
            if rrow is None:
                rp.append("no_summary_row")
            else:
                conv = rrow.get("converged", "")
                if conv.startswith("ERR"):
                    rp.append("err")
                elif conv != "True":
                    rp.append("not_converged")
                else:
                    rc = Path(pc.resolve(rrow.get("relaxed_cif", "")))
                    if not rrow.get("relaxed_cif") or not rc.exists():
                        rp.append("relaxed_cif_missing")
                    else:
                        a = read(str(rc))
                        if len(a) != N:
                            rp.append("post_n_atoms")
                        else:
                            atoms_post = a
                            try:
                                E_rx = float(rrow["energy_eV"])
                            except (ValueError, KeyError, TypeError):
                                rp.append("post_energy_missing")
            min_post = np.nan
            if atoms_post is not None:
                min_post = ec.min_dist_mic(atoms_post)
                if min_post < ec.MIN_DIST_A:
                    rp.append("min_dist_post")
                zp = atoms_post.positions[:, 2]
                if zp[ec.N_FIX:].min() < zp[: ec.N_FIX].max():
                    rp.append("master_below_fixed_post")
            broken_post = bool(broken_pre or rp)
            gamma_post = ec.gamma_abs(E_rx, N, C) if E_rx is not None else np.nan
            max_disp = np.nan
            if atoms_pre is not None and atoms_post is not None:
                _, dl = find_mic(atoms_post.positions - atoms_pre.positions, atoms_pre.cell, pbc=True)
                max_disp = float(np.max(dl))
            key_pre = key_post = ""
            nun_pre = nun_post = ""
            if atoms_pre is not None:
                res = model.assign(atoms_pre)
                key_pre, nun_pre = res["key"], int(res["n_unmatched"])
            if atoms_post is not None:
                res = model.assign(atoms_post)
                key_post, nun_post = res["key"], int(res["n_unmatched"])
            attr = bool(atoms_post is not None and nun_post == 0 and key_post in att_keys)
            if broken_post:
                ms = ""
            else:
                ms = ec.classify_match(nun_post, key_post, key_sets, enum_set)
            rows.append(dict(arm=arm, i=i, N=N, target=target, in_range=in_range, gamma_pre=gamma_pre, gamma_post=gamma_post,
                             d_gamma_relax=(gamma_post - gamma_pre) if (np.isfinite(gamma_pre) and np.isfinite(gamma_post)) else np.nan,
                             min_dist_pre=min_pre, min_dist_post=min_post, broken_pre=broken_pre, broken_pre_reason=";".join(rs),
                             broken_post=broken_post, converged=conv, max_disp_relax=max_disp, key_pre=key_pre, n_unmatched_pre=nun_pre,
                             key_post=key_post, n_unmatched_post=nun_post, attr_match_post=attr, match_split=ms, tied_group=""))
            extra.append(dict(arm=arm, i=i, fixed_dev_A=fixed_dev, master_z_out_A=z_out, broken_post_reason=";".join(rp)))
    if stop_c and not args.allow_z_outside:
        print(f"STOP: broken_pre (c)（MASTER の z が反射の帯の外）が {len(stop_c)} 件。反射で構成上 0 のはずなので実装の欠陥として停止する: {stop_c[:5]}", file=sys.stderr)
        return 3

    # --- tied_group（対 i の中で MASTER 座標が 1e-4 Å 以内の標本）---
    df = pd.DataFrame(rows)
    for i in sorted(df.loc[df["arm"].isin(ec.ARMS_L), "i"].unique()):
        ms_list = [pre_master.get((a, int(i)), (None, None))[0] for a in ec.ARMS_L]
        cd = next((pre_master[(a, int(i))][1] for a in ec.ARMS_L if (a, int(i)) in pre_master), None)
        if cd is None:
            continue
        gids = ec.assign_tied_groups(ms_list, cd)
        for a, gg in zip(ec.ARMS_L, gids):
            if gg >= 0:
                df.loc[(df["arm"] == a) & (df["i"] == int(i)), "tied_group"] = f"{int(i)}:{gg}"

    # --- 件数の自己整合（AC-E3・B3）---
    n_tot = len(df)
    exp_tot = sum(n_expect.values())
    if n_tot != exp_tot:
        ec.fatal(f"eval_samples の行数 {n_tot} != 期待 {exp_tot}")
    n_nb_post = int((~df["broken_post"]).sum())
    n_ms = int((df["match_split"] != "").sum())
    if n_ms != n_nb_post:
        ec.fatal(f"match_split が空でない行 {n_ms} != 非 broken_post の件数 {n_nb_post}")
    pairing = pairing_status(str(ev))
    df[COLS].to_csv(out / "eval_samples.csv", index=False)
    pd.DataFrame(extra).to_csv(out / "eval_extra.csv", index=False)
    (out / "pairing.json").write_text(json.dumps(pairing, indent=1, ensure_ascii=False) + "\n")
    ex = pd.DataFrame(extra)
    print(f"eval_samples.csv: {n_tot} 行（期待 {exp_tot}）  broken_pre={int(df['broken_pre'].sum())}  broken_post={int(df['broken_post'].sum())}  "
          f"match_split が空でない行={n_ms}（非 broken_post={n_nb_post}）")
    print(f"AC-E2 関連: broken_pre (c)=0 件（{len(stop_c)} 件）  FIXED のずれ最大={np.nanmax(ex['fixed_dev_A']):.3e} Å（< 1e-6 が AC-E2）  MASTER z の外れ最大={np.nanmax(ex['master_z_out_A']):.3e} Å")
    print(f"match_split 内訳: {df.loc[df['match_split'] != '', 'match_split'].value_counts().to_dict()}")
    print(f"pairing: {pairing}")
    print(f"E3_AGGREGATE_DONE elapsed={time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
