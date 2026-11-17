#!/usr/bin/env python
"""e4_calib.py — 設計図72 §3-0 目標・§3-4 較正・§9-1 verdict witness（AC-E0・AC-E4）。GPU 不要（CPU）。アンカーは新 train（810・未拡張）。test は使わない。

サブコマンド:
  targets    EV/results/targets.json（t_1=q10, t_2=q50, t_4=q90, t_3=(t_2+t_4)/2。新 train の γ）。
  calibrate  EV/results/calibration.json: 対解析（事前登録の主）と N 層別解析（対が成立しない場合の事前登録の代替）の両方の thr_in を、
             生成前の N 列（EV/results/n_seq.csv の先頭 128 件）で較正する。どちらを使うかは生成後の prior sha で決まる（e4_judge.py。両方を出して選ぶことはしない）。
  witness    §9-1 の verdict witness 8 行（AC-E4）＋自己検査＋補足の witness。生出力 EV/logs/e4_witness.txt、要約 EV/results/e4_witness.json。
             停止基準（oracle PASS < 0.9、片側・アトラクタ・本番型ヌルの PASS > 0.05）に当たれば exit 5。

null_in: 対 i・水準 k ごとに N_i をもつ新 train 構造を水準と無関係に引いた標本で T（1,000 回）→ q97.5。
oracle_in: 対 i・水準 k ごとに N_i をもち |γ − t_k| ≤ 0.10 の新 train 構造から 1 つ引く（範囲外の (i,k) は除く。範囲内で該当なしなら N_i で γ が t_k に最も近い構造）→ T の中央値。
thr_in = max(null_in の q97.5, 0.3 × oracle_in の中央値)（係数 0.3 は設計図65 §3-6 の裁定を継承）。discriminable = oracle_in 中央値 > 2 × null_in q97.5。
乱数: numpy.random.SeedSequence(entropy=20261002, spawn_key=(tid,))（タスクごとに独立・ワーカー数によらず再現）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e4_lib as lib  # noqa: E402
import e_common as ec  # noqa: E402

SEED = 20261002
LEVELS = (1, 2, 3, 4)
COEF = 0.3


def _rng(tid: int):
    return np.random.default_rng(np.random.SeedSequence(entropy=SEED, spawn_key=(tid,)))


# ----------------------------------------------------------------------------------------------
# 新 train の参照（γ・N・配置の署名・MASTER 座標）
# ----------------------------------------------------------------------------------------------
class TrainPool:
    def __init__(self, with_coords: bool = True):
        rows = ec.read_split("train")
        key_sets, enum_set, att_keys, sk = ec.load_ref_tables()
        skt = sk[sk["split"] == "train"].set_index("material_id")
        self.mid = [r["material_id"] for r in rows]
        self.N = np.array([r["N"] for r in rows], dtype=int)
        self.g = np.array([r["gamma"] for r in rows], dtype=float)
        self.attr = np.array([bool(skt.loc[m, "n_unmatched"] == 0 and skt.loc[m, "key_post"] in att_keys) for m in self.mid])
        self.by_n = {int(n): np.where(self.N == n)[0] for n in np.unique(self.N)}
        self.by_n_gamma = {n: self.g[idx] for n, idx in self.by_n.items()}
        at = pd.read_csv(f"{ec.EV}/results/attractors_v3.csv", keep_default_na=False)
        pos = {m: j for j, m in enumerate(self.mid)}
        self.att_idx = {int(r.N_slab): pos[r.material_id] for r in at[at["role"] == "min_gamma"].itertuples()}
        self.master, self.cell_diag = None, None
        self.dup = np.arange(len(rows))
        if with_coords:
            self.master = []
            for r in rows:
                a = ec.read_cif_text(r["cif"])
                fr, cd = ec.master_frac_and_cell(a, np.where(r["roles"] == 1)[0])
                if self.cell_diag is None:
                    self.cell_diag = cd
                elif np.abs(cd - self.cell_diag).max() > 1e-6:
                    ec.fatal(f"{r['material_id']}: セルが他の構造と違う")
                self.master.append(fr)
            for n, idx in self.by_n.items():
                gids = ec.assign_tied_groups([self.master[j] for j in idx], self.cell_diag)
                for p_, j in enumerate(idx):
                    self.dup[j] = idx[gids[p_]]

    def n_dup_structs(self) -> int:
        return int((self.dup != np.arange(len(self.dup))).sum())


def load_nseq(n: int = ec.N_PAIRS) -> np.ndarray:
    d = pd.read_csv(f"{ec.EV}/results/n_seq.csv")
    if len(d) < n or list(d["idx"][:n]) != list(range(n)):
        ec.fatal(f"n_seq.csv が不正（{len(d)} 行）")
    return d["N"].to_numpy()[:n].astype(int)


def make_slots(nseq):
    i_arr = np.repeat(np.arange(len(nseq)), 4)
    k_arr = np.tile(np.array(LEVELS), len(nseq))
    return i_arr, k_arr, nseq[i_arr]


def inrange_arr(pool, t, N_arr, k_arr):
    tab = ec.in_range_table(pool.by_n_gamma, t)
    return np.array([tab[(int(n), int(k))] for n, k in zip(N_arr, k_arr)])


def oracle_cands(pool, t):
    cand = {}
    for n, idx in pool.by_n.items():
        gg = pool.g[idx]
        for k in LEVELS:
            m = np.abs(gg - t[k]) <= ec.HIT_A
            cand[(n, k)] = idx[m] if m.any() else idx[[int(np.argmin(np.abs(gg - t[k])))]]
    return cand


def draw_structs(pool, N_arr, k_arr, rng, oracle_levels=(), cand=None):
    """標本ごとの train 構造の添字。既定は水準と無関係（ヌル）。oracle_levels の水準だけ ±0.10 以内の構造から引く。"""
    s = np.empty(len(N_arr), dtype=int)
    for n in np.unique(N_arr):
        sel = N_arr == n
        s[sel] = rng.choice(pool.by_n[int(n)], size=int(sel.sum()))
    for (n, k), c in (cand or {}).items():
        if k in oracle_levels:
            sel = (N_arr == n) & (k_arr == k)
            if sel.any():
                s[sel] = rng.choice(c, size=int(sel.sum()))
    return s


def build_table(pool, nseq, s, k_arr, i_arr, inr_arr, rng, broken=None):
    """L（512 行）+ U（64 行。健全性の率の分母のためだけ。非 broken）の合成標本。"""
    nL = len(s)
    nU = ec.N_U
    return dict(
        arm=np.r_[k_arr, np.zeros(nU, int)], i=np.r_[i_arr, np.arange(nU)], N=np.r_[nseq[i_arr], nseq[:nU]],
        g=np.r_[pool.g[s], np.zeros(nU)], broken=np.r_[np.zeros(nL, bool) if broken is None else broken, np.zeros(nU, bool)],
        inr=np.r_[inr_arr, np.ones(nU, bool)], attr=np.r_[pool.attr[s], np.zeros(nU, bool)],
        tg=np.r_[pool.dup[s], -1 - np.arange(nU)])


def table_health(tab) -> dict:
    d = {}
    for name, a in (("L1", 1), ("L2", 2), ("L3", 3), ("L4", 4), ("U", 0)):
        m = tab["arm"] == a
        d[name] = (int(tab["broken"][m].sum()), int(m.sum()))
    return lib.health(d)


# ----------------------------------------------------------------------------------------------
# 較正
# ----------------------------------------------------------------------------------------------
def T_paired_arrays(k, i, g, inr, tg):
    """対解析の T（較正用。broken なし）。tied の対と範囲外を除く。"""
    tied, _ = lib.tied_info(i, inr, tg)
    uni = inr & ~np.isin(i, list(tied)) if tied else inr
    return lib.T_of(k[uni], i[uni], g[uni])


def calibrate_core(pool, t, nseq, n_reps: int, tid_base: int):
    i_arr, k_arr, N_arr = make_slots(nseq)
    inr = inrange_arr(pool, t, N_arr, k_arr)
    cand = oracle_cands(pool, t)
    res = {}
    for name, olv, tid in (("null_in", (), tid_base), ("oracle_in", LEVELS, tid_base + 10)):
        rng = _rng(tid)
        Tp, Ts, tied_frac = [], [], []
        for _ in range(n_reps):
            s = draw_structs(pool, N_arr, k_arr, rng, oracle_levels=olv, cand=cand)
            g, tg = pool.g[s], pool.dup[s]
            Tp.append(T_paired_arrays(k_arr, i_arr, g, inr, tg))
            Ts.append(lib.T_of(k_arr[inr], N_arr[inr], g[inr]))
            tied, n_el = lib.tied_info(i_arr, inr, tg)
            tied_frac.append(len(tied) / n_el if n_el else float("nan"))
        res[name] = dict(paired=np.array(Tp), strat=np.array(Ts), tied_pair_frac=np.array(tied_frac))
    out = dict(n_pairs=int(len(nseq)), n_ik=int(len(k_arr)), n_ik_out_of_range=int((~inr).sum()),
               out_of_range_by_N_k={f"N{n}_L{k}": int(((N_arr == n) & (k_arr == k) & ~inr).sum())
                                    for n in sorted(set(N_arr.tolist())) for k in LEVELS if ((N_arr == n) & (k_arr == k) & ~inr).any()},
               n_oracle_nearest_fallback=int(sum(1 for (n, k), c in cand.items() if len(c) == 1 and abs(pool.g[c[0]] - t[k]) > ec.HIT_A
                                                  and ec.in_range_table(pool.by_n_gamma, t)[(n, k)])))
    for mode in ("paired", "strat"):
        nul, orc = res["null_in"][mode], res["oracle_in"][mode]
        nq = float(np.nanquantile(nul, 0.975))
        om = float(np.nanmedian(orc))
        thr = max(nq, COEF * om)
        out[mode] = dict(
            null_in=dict(q97_5=nq, median=float(np.nanmedian(nul)), sd=float(np.nanstd(nul)), n_nan=int(np.isnan(nul).sum()), reps=int(n_reps)),
            oracle_in=dict(median=om, q2_5=float(np.nanquantile(orc, 0.025)), q97_5=float(np.nanquantile(orc, 0.975)), sd=float(np.nanstd(orc)),
                           n_nan=int(np.isnan(orc).sum()), reps=int(n_reps)),
            thr_in=float(thr), thr_components=dict(null_q97_5=nq, coef=COEF, coef_x_oracle_median=COEF * om),
            discriminable=bool(om > 2 * nq),
            decision_margin=dict(null_sd=float(np.nanstd(nul)), oracle_sd=float(np.nanstd(orc)), thr_in_minus_null_q97_5=float(thr - nq)))
    out["paired"]["tied_pair_frac_mean"] = dict(null=float(np.nanmean(res["null_in"]["tied_pair_frac"])),
                                                oracle=float(np.nanmean(res["oracle_in"]["tied_pair_frac"])))
    return out


def cmd_targets(args):
    p = Path(ec.EV) / "results" / "targets.json"
    if p.exists():
        ec.fatal(f"{p} が既に存在（上書き禁止）")
    rows = ec.read_split("train")
    g = np.array([r["gamma"] for r in rows])
    t = ec.compute_targets(g)
    by_n = {}
    for r in rows:
        by_n.setdefault(r["N"], []).append(r["gamma"])
    inr = ec.in_range_table(by_n, t)
    j = dict(t_1=t[1], t_2=t[2], t_3=t[3], t_4=t[4], n_train=len(rows), min=float(g.min()), max=float(g.max()),
             quantile_method="numpy.quantile 既定（linear）。t_1=q10, t_2=q50, t_4=q90, t_3=(t_2+t_4)/2",
             arms={"L1": t[1], "L2": t[2], "L3": t[3], "L4": t[4], "U": None},
             n_by_N={str(n): len(v) for n, v in sorted(by_n.items())},
             min_by_N={str(n): float(min(v)) for n, v in sorted(by_n.items())}, max_by_N={str(n): float(max(v)) for n, v in sorted(by_n.items())},
             out_of_range_N_k={f"N{n}_L{k}": True for (n, k), v in sorted(inr.items()) if not v},
             reviewer_hand_calc=[2.0854, 2.3047, 2.5517, 2.7987],
             source="V3/data/csv_top/train.csv の surface_energy_J_m2（γ_上面の絶対値）")
    p.write_text(json.dumps(j, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(j, indent=1, ensure_ascii=False))
    print("E4_TARGETS_DONE")


def cmd_calibrate(args):
    out_p = Path(ec.EV) / "results" / "calibration.json"
    if out_p.exists():
        ec.fatal(f"{out_p} が既に存在（上書き禁止）")
    t0 = time.time()
    t = ec.load_targets()
    pool = TrainPool()
    nseq = load_nseq()
    print(f"targets={t}  train={len(pool.g)}  N 別件数={ {n: len(v) for n, v in sorted(pool.by_n.items())} }  構造の座標が重複する train 構造={pool.n_dup_structs()}")
    print(f"N 列(先頭 16)={nseq[:16].tolist()} N 別件数={ {int(n): int((nseq == n).sum()) for n in np.unique(nseq)} }")
    cal = calibrate_core(pool, t, nseq, args.reps, tid_base=900)
    cal.update(seed=SEED, targets={str(k): v for k, v in t.items()}, n_seq_first16=nseq[:16].tolist(),
               N_counts={str(int(n)): int((nseq == n).sum()) for n in np.unique(nseq)},
               coef_note="係数 0.3 は設計図65 §3-6 の裁定を継承（設計図72 §3-4）",
               note_pairing="paired が事前登録の主。stratified は prior sha が全対で一致しない場合の事前登録の代替（§3-4）。どちらを使うかは e4_judge.py が prior sha で決める",
               created=time.strftime("%FT%T"))
    # AC-E0 の要約キー（主＝paired）
    P = cal["paired"]
    cal["ac_e0"] = dict(null_in_q97_5=P["null_in"]["q97_5"], oracle_in_median=P["oracle_in"]["median"], thr_in=P["thr_in"],
                        discriminable=P["discriminable"], n_ik_out_of_range=cal["n_ik_out_of_range"], n_ik=cal["n_ik"])
    out_p.write_text(json.dumps(cal, indent=1, ensure_ascii=False) + "\n")
    for mode in ("paired", "strat"):
        m = cal[mode]
        print(f"[{mode}] null_in q97.5={m['null_in']['q97_5']:.4f} (median {m['null_in']['median']:.4f} sd {m['null_in']['sd']:.4f} n_nan {m['null_in']['n_nan']})  "
              f"oracle_in median={m['oracle_in']['median']:.4f} (q2.5 {m['oracle_in']['q2_5']:.4f} q97.5 {m['oracle_in']['q97_5']:.4f} sd {m['oracle_in']['sd']:.4f} n_nan {m['oracle_in']['n_nan']})  "
              f"thr_in={m['thr_in']:.4f} (0.3×oracle={m['thr_components']['coef_x_oracle_median']:.4f})  discriminable={m['discriminable']}")
    print(f"範囲外の (i,k) = {cal['n_ik_out_of_range']}/{cal['n_ik']}  内訳={cal['out_of_range_by_N_k']}  oracle の最近接フォールバック (N,k) 数={cal['n_oracle_nearest_fallback']}")
    print(f"対解析の tied 対の平均割合: {P['tied_pair_frac_mean']}")
    print(f"E4_CALIBRATE_DONE discriminable(paired)={P['discriminable']} elapsed={time.time() - t0:.0f}s")
    sys.exit(0 if P["discriminable"] else 4)


# ----------------------------------------------------------------------------------------------
# witness（§9-1）
# ----------------------------------------------------------------------------------------------
_W = {}


def _init_worker():
    pool = TrainPool()
    cal = json.loads((Path(ec.EV) / "results" / "calibration.json").read_text())
    t = ec.load_targets()
    nseq = load_nseq()
    i_arr, k_arr, N_arr = make_slots(nseq)
    _W.update(pool=pool, cal=cal, t=t, nseq=nseq, i_arr=i_arr, k_arr=k_arr, N_arr=N_arr,
              inr=inrange_arr(pool, t, N_arr, k_arr), cand=oracle_cands(pool, t))


def make_witness_table(kind: str, rng):
    W = _W
    pool, nseq, i_arr, k_arr, N_arr, inr, cand = W["pool"], W["nseq"], W["i_arr"], W["k_arr"], W["N_arr"], W["inr"], W["cand"]
    nL = len(k_arr)
    broken = np.zeros(nL, bool)
    if kind in ("oracle", "health", "attractor", "strat_oracle"):
        s = draw_structs(pool, N_arr, k_arr, rng, oracle_levels=LEVELS, cand=cand)
    elif kind in ("null", "strat_null", "attractor_X1"):
        s = draw_structs(pool, N_arr, k_arr, rng)
    elif kind == "oneside":
        s = draw_structs(pool, N_arr, k_arr, rng, oracle_levels=(4,), cand=cand)
    elif kind in ("dup", "prodnull"):
        s_pair = np.empty(len(nseq), int)
        for n in np.unique(nseq):
            sel = nseq == n
            s_pair[sel] = rng.choice(pool.by_n[int(n)], size=int(sel.sum()))
        s = s_pair[i_arr]
    else:
        raise ValueError(kind)
    tab = build_table(pool, nseq, s, k_arr, i_arr, inr, rng, broken=broken)
    tg = tab["tg"].copy()
    if kind in ("dup", "prodnull"):
        g = pool.g[s].copy()
        cd = pool.cell_diag
        for i in range(len(nseq)):
            sl = np.where(i_arr == i)[0]
            coords = []
            for j in sl:
                m = pool.master[s[j]]
                if kind == "prodnull":
                    m = m + rng.normal(0.0, 1e-3, size=m.shape) / cd[None, :]   # 各腕独立の 1e-3 Å の摂動（tied にしない）
                coords.append(m)
            gids = ec.assign_tied_groups(coords, cd)       # tied は座標で判定（本番と同じ関数）
            for j, gg in zip(sl, gids):
                tg[j] = i * 10 + gg
        if kind == "prodnull":
            g = g + rng.normal(0.0, 0.02, size=len(g))     # 各腕独立の N(0, 0.02²) J/m²
        tab["g"][:nL] = g
    tab["tg"] = tg
    if kind == "health":
        sel = np.where(k_arr == 4)[0]
        m = rng.permutation(len(sel))[: int(np.floor(0.3 * len(sel)))]
        tab["broken"][sel[m]] = True
    if kind in ("attractor", "attractor_X1"):
        for lv, frac in ((1, 0.6), (2, 0.3)):
            sel = np.where(k_arr == lv)[0]
            m = sel[rng.permutation(len(sel))[: int(np.floor(frac * len(sel)))]]
            for j in m:
                a = pool.att_idx[int(N_arr[j])]
                tab["g"][j] = pool.g[a]
                tab["attr"][j] = True
                tab["tg"][j] = pool.dup[a]
    return tab


def run_witness(kind: str, n_iter: int, inner_perm: int, tid: int):
    t0 = time.time()
    rng = _rng(tid)
    cal = _W["cal"]
    mode = "strat" if kind.startswith("strat_") else "paired"
    thr = cal[mode]["thr_in"]
    ver, rs, Ts, trs, h0, pre = [], [], [], [], [], []
    for _ in range(n_iter):
        tab = make_witness_table(kind, rng)
        hi = table_health(tab)
        r = lib.judge_table(tab, thr, rng, inner_perm, mode=mode, health_info=hi)
        ver.append(r["verdict"])
        rs.append(r["reasons"])
        Ts.append(r["T"])
        trs.append(r.get("tied_rate", float("nan")))
        h0.append(hi["flag"])
    n = float(len(ver))
    pr = {v: ver.count(v) / n for v in ("PASS", "FAIL", "FLAG")}

    def frac_reason(prefix):
        return float(np.mean([any(x.startswith(prefix) for x in r) for r in rs]))

    return dict(kind=kind, mode=mode, n_iter=n_iter, inner_perm=inner_perm, thr_in=thr, probs=pr,
                reason_rates={p: frac_reason(p) for p in ("片側", "アトラクタ", "健全性", "条件無視", "弱い追従", "未評価", "T未定義")},
                T_median=float(np.nanmedian(Ts)), T_q10=float(np.nanquantile(Ts, 0.1)), T_q90=float(np.nanquantile(Ts, 0.9)),
                tied_rate_min=float(np.nanmin(trs)) if not np.all(np.isnan(trs)) else None,
                tied_rate_median=float(np.nanmedian(trs)) if not np.all(np.isnan(trs)) else None,
                health_flag_rate=float(np.mean(h0)), elapsed_s=time.time() - t0)


def run_k_false(tid: int):
    t = dict(_W["t"])
    t_flat = {k: t[2] for k in LEVELS}
    pool, nseq = _W["pool"], _W["nseq"]
    c = calibrate_core(pool, t_flat, nseq, 1000, tid_base=tid)
    P = c["paired"]
    return dict(kind="K_false", null_q97_5=P["null_in"]["q97_5"], oracle_median=P["oracle_in"]["median"], thr_in=P["thr_in"],
                discriminable=P["discriminable"], n_ik_out_of_range=c["n_ik_out_of_range"])


def self_checks(w):
    """統計の正本との一致・fast 置換ヌル・tied の同値を実測する（C12: 検査自体が落ちる側と通る側で働くことの確認）。"""
    from p1_s0b_calib import compute_T, compute_u  # R1 の正本（変更しない）
    rng = _rng(777)
    pool, i_arr, k_arr, N_arr, inr, cand, nseq = (_W[x] for x in ("pool", "i_arr", "k_arr", "N_arr", "inr", "cand", "nseq"))
    w("=== 自己検査")
    # (a) u_within・T_of が p1_s0b_calib.compute_u・compute_T（群＝対 i）と一致（残存 2 件未満の群は T_of が落とすので、比較側も先に落とす）
    mu = mt = 0.0
    for _ in range(20):
        s = draw_structs(pool, N_arr, k_arr, rng, oracle_levels=LEVELS if rng.random() < 0.5 else (), cand=cand)
        g = pool.g[s]
        gid2, k2, g2 = lib._drop_small(i_arr[inr], k_arr[inr], g[inr])
        mu = max(mu, float(np.abs(lib.u_within(gid2, g2) - compute_u(gid2, g2)).max()))
        mt = max(mt, abs(lib.T_of(k2, gid2, g2) - compute_T(k2, gid2, g2)))
    w(f"(a) u_within vs p1_s0b_calib.compute_u（群＝対 i）: 最大差 {mu:.2e}  T_of vs compute_T: 最大差 {mt:.2e}（20 標本。期待 < 1e-12）")
    # (b) fast 置換ヌルと素朴な置換（compute_T を並べ替えごとに呼ぶ）の q97.5 の一致
    s = draw_structs(pool, N_arr, k_arr, rng)
    i2, k2, g2 = lib._drop_small(i_arr[inr], k_arr[inr], pool.g[s][inr])
    fast = lib.perm_null(k2, i2, g2, rng, n_perm=4000)
    ks = pd.Series(k2)
    Ts = []
    for _ in range(1000):
        kp = ks.groupby(i2).transform(lambda x: rng.permutation(x.to_numpy())).to_numpy()
        Ts.append(compute_T(kp, i2, g2))
    slow = float(np.quantile(Ts, 0.975))
    w(f"(b) 置換ヌル q97.5: fast(4000 回)={fast:.4f}  素朴(compute_T を並べ替えごとに呼ぶ・1000 回)={slow:.4f}  差={abs(fast - slow):.4f}（許容 0.03）")
    # (c) tied の判定は座標で行う: 同一構造×4 は tied、同じ N の別構造×4 は tied でない
    bad = 0
    for _ in range(100):
        n = int(rng.choice([m for m, v in pool.by_n.items() if len(v) >= 4]))
        idx = pool.by_n[n]
        s0 = int(rng.choice(idx))
        same = ec.assign_tied_groups([pool.master[s0]] * 4, pool.cell_diag)
        diff4 = rng.choice(idx, size=4, replace=False)
        diff = ec.assign_tied_groups([pool.master[int(x)] for x in diff4], pool.cell_diag)
        bad += int(len(set(same)) != 1) + int(len(set(diff)) != 4)
    w(f"(c) tied（座標で判定）: 同一構造×4 は 1 群、同じ N の別構造×4 は 4 群: 不一致 {bad}/200（期待 0）")
    # (d) 退化: 定数入力で T が NaN（0 に丸めない）・全標本同一で tied_rate=1
    nanT = lib.T_of(np.array([1, 2, 3, 4] * 3), np.repeat(np.arange(3), 4), np.full(12, 0.5))
    w(f"(d) 退化: γ が定数の 3 対 → T = {nanT}（期待 nan）")
    return dict(u_diff=mu, T_diff=mt, null_fast=fast, null_slow=slow, null_diff=abs(fast - slow), tied_mismatch=bad, nan_T=bool(np.isnan(nanT)))


def cmd_witness(args):
    t0 = time.time()
    sfx = "_r3" if args.r3 else ""   # r3（設計図72 §9-1 のアトラクタ行）は別名で出す。r1 の出力は上書きしない
    out_log, out_json = Path(ec.EV) / "logs" / f"e4_witness{sfx}.txt", Path(ec.EV) / "results" / f"e4_witness{sfx}.json"
    for p in (out_log, out_json):
        if p.exists():
            ec.fatal(f"{p} が既に存在（上書き禁止）")
    lines = []

    def w(s=""):
        print(s, flush=True)
        lines.append(s)

    cal = json.loads((Path(ec.EV) / "results" / "calibration.json").read_text())
    w(f"# AC-E4 verdict witness{' (r3: アトラクタ行のみ null 標本の置換)' if args.r3 else ''}  {time.strftime('%F %T')}  seed={SEED}  反復 {args.n_iter} 回/行  置換ヌルの内側の並べ替え {args.inner_perm} 回（本番の e4_judge は 10,000 回）")
    w(f"thr_in(paired)={cal['paired']['thr_in']:.4f}  thr_in(strat)={cal['strat']['thr_in']:.4f}  null_in q97.5={cal['paired']['null_in']['q97_5']:.4f}  oracle_in median={cal['paired']['oracle_in']['median']:.4f}")
    _init_worker()
    sc = self_checks(w)

    registered = ["oracle", "null", "dup", "prodnull", "health", "oneside", "attractor"]
    supp = ["attractor_X1", "strat_oracle", "strat_null"]
    tasks = [(k, 100 + j) for j, k in enumerate(registered + supp)]
    if args.r3:
        # r3: 「アトラクタ」行は null 標本（attractor_X1）の置換。他の行の kind・乱数 tid は r1 と同一（アトラクタ行だけが r1 と異なる）。
        # 補足の attractor_X1 は登録行に昇格したので重複させない（tid 107 は欠番のまま）。
        supp = ["strat_oracle", "strat_null"]
        tasks = [(("attractor_X1" if k == "attractor" else k), tid) for k, tid in tasks if k != "attractor_X1"]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futs = {k: ex.submit(run_witness, k, args.n_iter, args.inner_perm, tid) for k, tid in tasks}
        fk = ex.submit(run_k_false, 200)
        for k in registered + supp:
            results[k] = futs["attractor_X1" if (args.r3 and k == "attractor") else k].result()
        results["K_false"] = fk.result()

    def pr(r):
        p = r["probs"]
        return f"PASS={p['PASS']:.3f} FAIL={p['FAIL']:.3f} FLAG={p['FLAG']:.3f}"

    w("")
    w("=== §9-1 verdict witness（事前登録の 8 行。新 train の構造から合成）")
    rows = []
    r = results["oracle"]
    ok = r["probs"]["PASS"] >= 0.9
    rows.append(("PASS（oracle 標本・broken 0）", f"PASS≥0.9", f"{pr(r)}  T 中央値={r['T_median']:.3f} (q10 {r['T_q10']:.3f})", ok))
    r = results["null"]
    ok = r["probs"]["FAIL"] >= 0.9
    rows.append(("FAIL（独立抽出）", "FAIL≥0.9", f"{pr(r)}  T 中央値={r['T_median']:.3f}", ok))
    r = results["dup"]
    ok = (r["tied_rate_min"] == 1.0) and r["probs"]["FAIL"] == 1.0
    rows.append(("FAIL（条件無視・複製）", "tied_rate=1.0 → FAIL", f"{pr(r)}  tied_rate min={r['tied_rate_min']} median={r['tied_rate_median']}  理由「条件無視」率={r['reason_rates']['条件無視']:.3f}", ok))
    r = results["prodnull"]
    ok = r["probs"]["FAIL"] >= 0.9 and abs(r["T_median"]) < 0.05
    rows.append(("FAIL（本番型ヌル・複製+独立 N(0,0.02²)+座標 1e-3 Å 摂動）", "T の中央値≈0・FAIL≥0.9",
                 f"{pr(r)}  T 中央値={r['T_median']:.4f}  tied_rate max/median={r['tied_rate_median']}", ok))
    r = results["health"]
    ok = r["probs"]["FLAG"] == 1.0 and r["health_flag_rate"] == 1.0
    rows.append(("FLAG（健全性・L4 の 30% broken）", "G-72-0 FLAG → G-72-1 FLAG", f"{pr(r)}  G-72-0 FLAG 率={r['health_flag_rate']:.3f}  理由「健全性」率={r['reason_rates']['健全性']:.3f}", ok))
    r = results["oneside"]
    ok = r["probs"]["PASS"] <= 0.05 and r["reason_rates"]["片側"] >= 0.9
    rows.append(("FLAG（片側・L4 だけ oracle）", "PASS≤0.05・理由「片側」≥0.9", f"{pr(r)}  理由「片側」率={r['reason_rates']['片側']:.3f}  T 中央値={r['T_median']:.3f}", ok))
    r = results["attractor"]
    ok = r["probs"]["PASS"] <= 0.05 and r["reason_rates"]["アトラクタ"] >= 0.9
    att_lab = ("r3: null 標本の L1 の 60%・L2 の 30% を min_gamma へ置換（X1 と同じ構成）" if args.r3 else "oracle の L1 の 60%・L2 の 30% を min_gamma へ置換")
    rows.append((f"FLAG（アトラクタ・{att_lab}）", "PASS≤0.05・理由「アトラクタ」≥0.9",
                 f"{pr(r)}  理由「アトラクタ」率={r['reason_rates']['アトラクタ']:.3f}  T 中央値={r['T_median']:.3f}", ok))
    r = results["K_false"]
    ok = (r["discriminable"] is False)
    rows.append(("G-72-K false（t_1〜t_4 を t_2 に置いて較正）", "discriminable=false",
                 f"discriminable={r['discriminable']}  oracle_in 中央値={r['oracle_median']:.4f}  null_in q97.5={r['null_q97_5']:.4f}  thr_in={r['thr_in']:.4f}", ok))
    for name, exp, got, ok in rows:
        w(f"[{'OK' if ok else 'NG'}] {name}\n      期待: {exp}\n      実測: {got}")

    w("")
    w("=== 補足（事前登録外。設計図の表の witness が通らない／落ちない可能性の確認用。判定には使わない）")
    if not args.r3:
      r = results["attractor_X1"]
      w(f"[補足 S1] アトラクタ X1 型（SRC/a5_calib.py:330-336 の X1 と同じ構成: **null 標本**の L1 の 60%・L2 の 30% を min_gamma へ置換）: {pr(r)}  理由「アトラクタ」率={r['reason_rates']['アトラクタ']:.3f}  T 中央値={r['T_median']:.3f}")
      r = results["attractor"]
      w(f"[補足 S1'] 登録どおり（oracle 標本の置換）の理由の内訳: 片側率={r['reason_rates']['片側']:.3f} アトラクタ率={r['reason_rates']['アトラクタ']:.3f} 弱い追従率={r['reason_rates']['弱い追従']:.3f} 健全性率={r['reason_rates']['健全性']:.3f}")
    r = results["oracle"]
    w(f"[補足 S2] oracle の理由の内訳（PASS でない場合）: 片側率={r['reason_rates']['片側']:.3f} アトラクタ率={r['reason_rates']['アトラクタ']:.3f} 健全性率={r['reason_rates']['健全性']:.3f}")
    for k, lab in (("strat_oracle", "S3 N 層別 oracle（thr_in は stratified の較正）"), ("strat_null", "S4 N 層別 独立抽出")):
        r = results[k]
        w(f"[補足 {lab}] {pr(r)}  T 中央値={r['T_median']:.3f}  thr_in={r['thr_in']:.4f}")

    # --- 停止基準（§3-4） ---
    stop = []
    if results["oracle"]["probs"]["PASS"] < 0.9:
        stop.append(f"oracle の PASS 率 {results['oracle']['probs']['PASS']:.3f} < 0.9")
    for k, lab in (("oneside", "片側"), ("attractor", "アトラクタ"), ("prodnull", "本番型ヌル")):
        if results[k]["probs"]["PASS"] > 0.05:
            stop.append(f"{lab} の PASS 率 {results[k]['probs']['PASS']:.3f} > 0.05")
    w("")
    w(f"停止基準（oracle の PASS 率<0.9、片側・アトラクタ・本番型ヌルの PASS 率>0.05）に当たるもの: {len(stop)} 件")
    for s_ in stop:
        w(f"  - {s_}")
    n_ng = sum(1 for _, _, _, ok in rows if not ok)
    w(f"witness 8 行のうち期待を満たさない行: {n_ng}")
    w(f"E4_WITNESS_DONE elapsed={time.time() - t0:.0f}s stop_triggered={bool(stop)}")
    out_log.write_text("\n".join(lines) + "\n")
    out_json.write_text(json.dumps(dict(self_checks=sc, results=results, stop=stop, rows=[dict(name=a, expect=b, got=c, ok=bool(d)) for a, b, c, d in rows],
                                        params=dict(seed=SEED, n_iter=args.n_iter, inner_perm=args.inner_perm)), indent=1, ensure_ascii=False, default=float) + "\n")
    sys.exit(5 if stop else 0)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("targets").set_defaults(fn=cmd_targets)
    p = sub.add_parser("calibrate")
    p.add_argument("--reps", type=int, default=1000)
    p.set_defaults(fn=cmd_calibrate)
    p = sub.add_parser("witness")
    p.add_argument("--n-iter", type=int, default=1000)
    p.add_argument("--inner-perm", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--r3", action="store_true", help="設計図72 r3 の構成（アトラクタ行＝null 標本の置換）。出力は e4_witness_r3.{txt,json}")
    p.set_defaults(fn=cmd_witness)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
