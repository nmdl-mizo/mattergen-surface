#!/usr/bin/env python
"""synth_inputs.py — 設計図72 のドライラン用の合成入力（成果物ではない。出力は EV/tmp/synth/ 以下）。

新 train の構造から E1・E2 の出力と同じ形（gen/<arm>/gen_<i>.cif・samples.csv・prior_sha.csv、sp/<arm>.csv、relax/<arm>/shard_0/summary.csv と緩和済み CIF）を作る。
  - 生成直後の構造: FIXED 32 原子を足場（SRC/templates/N56.cif）に置き、MASTER は train の緩和済み構造の MASTER の z を反射の帯に収めたもの（broken (c)=0 になる）。
  - 単点エネルギー: train のラベル γ から e_common.energy_from_gamma で逆算（→ e3_aggregate の γ_pre は train のラベルに戻る。式の往復の検査になる）。
  - 緩和後: train の緩和済み CIF（FIXED 先頭に並べ替え）。エネルギーはラベルに N(0, 0.01²) を足した値。
  - 標本の選び方: L の各 (i,k) は 85% を ±0.10 以内の train 構造（oracle 的）、15% を無条件の抽出。U は無条件の抽出。
  - 注入する欠陥（経路の確認用）: 単点 ERR 3%、最小距離違反 3%、緩和の非収束 3%。
  - prior_sha: 既定は全対で一致（対解析）。--sha-mismatch で L3 の 5 対を不一致にした prior_sha.csv だけの木 EV/tmp/synth_strat/ を別に作る（N 層別への切替の確認用）。
使い方（mace-mh env・CPU）: python synth_inputs.py [--out <dir>]
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from ase import Atoms  # noqa: E402

import e_common as ec  # noqa: E402
import e3_aggregate as e3  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ec.EV}/tmp/synth")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    import p2_common as pc

    out = Path(args.out)
    if out.exists():
        ec.fatal(f"{out} が既に存在（上書き禁止）")
    rng = np.random.default_rng(args.seed)
    C = ec.load_consts()
    z_lo, z_hi = float(C["Z_LO_FRAC"]), float(C["Z_HI_FRAC"])
    t = ec.load_targets()
    nseq = pd.read_csv(f"{ec.EV}/results/n_seq.csv")["N"].to_numpy()
    train = ec.read_split("train")
    by_n = {}
    for j, r in enumerate(train):
        by_n.setdefault(r["N"], []).append(j)
    fixed_ref, cell_ref = e3.load_scaffold()
    n_expect = dict(L1=128, L2=128, L3=128, L4=128, U=64)
    sha_of = {}
    stats = {}
    for arm in ec.ARMS:
        gdir, rdir = out / "gen" / arm, out / "relax" / arm / "shard_0"
        gdir.mkdir(parents=True), rdir.mkdir(parents=True)
        (out / "sp").mkdir(exist_ok=True)
        k = ec.K_OF.get(arm)
        samples, sp_rows, rx_rows, shas = [], [], [], []
        n_inj = dict(sp_err=0, min_dist=0, not_conv=0)
        for i in range(n_expect[arm]):
            N = int(nseq[i])
            idx = np.array(by_n[N])
            gg = np.array([train[j]["gamma"] for j in idx])
            if k and rng.random() < 0.85:
                m = np.abs(gg - t[k]) <= ec.HIT_A
                s = int(rng.choice(idx[m])) if m.any() else int(idx[np.argmin(np.abs(gg - t[k]))])
            else:
                s = int(rng.choice(idx))
            row = train[s]
            a = ec.read_cif_text(row["cif"])
            roles = row["roles"]
            assert (roles[: ec.N_FIX] == 0).all() and (roles[ec.N_FIX:] == 1).all(), "train の surface_role が FIXED 先頭でない"
            frac = np.asarray(a.get_scaled_positions(wrap=False), float)
            mf = frac[ec.N_FIX:].copy()
            mf[:, 2] = np.clip(mf[:, 2], z_lo + 1e-6, z_hi - 1e-6)
            if rng.random() < 0.03:           # 最小距離違反を注入（MASTER の 1 原子を隣へ 0.1 Å まで寄せる）
                mf[0] = mf[1] + np.array([0.01, 0.0, 0.0])
                n_inj["min_dist"] += 1
            atoms_g = Atoms("Pt" * N, scaled_positions=np.vstack([fixed_ref, mf]), cell=cell_ref, pbc=True)
            (gdir / f"gen_{i}.cif").write_text(pc.cif_text(atoms_g))
            samples.append(dict(idx=i, N=N, seed=42, target_gamma_abs=(t[k] if k else 0.0)))
            shas.append(hashlib.sha256(f"prior-{i}-{N}".encode()).hexdigest())
            gpath = f"{ec.NFS}/fcc-surface/runs/20261002_bulkfix-v3-eval/tmp/synth/gen/{arm}/gen_{i}.cif"
            if rng.random() < 0.03:
                sp_rows.append(dict(file=gpath, energy_eV="ERR:synthetic", n_atoms=""))
                n_inj["sp_err"] += 1
            else:
                sp_rows.append(dict(file=gpath, energy_eV=f"{ec.energy_from_gamma(row['gamma'], N, C):.6f}", n_atoms=N))
            # 緩和後（FIXED 先頭の train 構造そのもの）
            a_post = Atoms("Pt" * N, scaled_positions=frac, cell=np.asarray(a.cell.array, float), pbc=True)
            rname = f"{arm}__gen_{i}_relaxed.cif"
            (rdir / rname).write_text(pc.cif_text(a_post))
            conv = "True"
            if rng.random() < 0.03:
                conv = "False"
                n_inj["not_conv"] += 1
            g_post = row["gamma"] + rng.normal(0, 0.01)
            rx_rows.append(dict(src=gpath, relaxed_cif=f"{ec.NFS}/fcc-surface/runs/20261002_bulkfix-v3-eval/tmp/synth/relax/{arm}/shard_0/{rname}",
                                energy_eV=f"{ec.energy_from_gamma(g_post, N, C):.6f}", fmax_final=0.005, steps=10, converged=conv,
                                cell_drift_A=0.0, opt="synthetic", sec=0.0))
        pd.DataFrame(samples).to_csv(gdir / "samples.csv", index=False)
        pd.DataFrame(dict(idx=range(len(shas)), N=[s_["N"] for s_ in samples], prior_sha256_master_f32=shas)).to_csv(gdir / "prior_sha.csv", index=False)
        pd.DataFrame(sp_rows).to_csv(out / "sp" / f"{arm}.csv", index=False)
        pd.DataFrame(rx_rows).to_csv(rdir / "summary.csv", index=False)
        sha_of[arm] = shas
        stats[arm] = n_inj
    print(f"synthetic tree -> {out}  injected={stats}")
    # N 層別への切替の確認用: prior_sha.csv だけの木
    strat = Path(str(out) + "_strat")
    for arm in ec.ARMS:
        (strat / "gen" / arm).mkdir(parents=True)
        shutil.copy(out / "gen" / arm / "prior_sha.csv", strat / "gen" / arm / "prior_sha.csv")
    d = pd.read_csv(strat / "gen" / "L3" / "prior_sha.csv")
    d.loc[[3, 17, 40, 77, 100], "prior_sha256_master_f32"] = "0" * 64
    d.to_csv(strat / "gen" / "L3" / "prior_sha.csv", index=False)
    print(f"mismatch tree (L3 の 5 対の prior sha を書き換え) -> {strat}")
    print("SYNTH_INPUTS_DONE")


if __name__ == "__main__":
    main()
