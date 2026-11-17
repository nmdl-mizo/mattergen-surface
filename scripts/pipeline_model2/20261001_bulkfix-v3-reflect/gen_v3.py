#!/usr/bin/env python
"""設計図71 §3-2(e) 生成スクリプト（v3: 反射 z・共通足場・原子数の確率サンプル）。S5（smoke）と S6（補助の腕）で使う。

手順:
  1. 引数と定数（V3/results/constants.json の Z_LO_FRAC/Z_HI_FRAC）、足場（SRC/templates/N56.cif の FIXED 32 原子とセル）を解決。
  2. checkpoint（model dir）: last.ckpt がちょうど1件・global_step == --expect-step（不一致は例外。C1）。model dir の config.yaml の
     SurfaceReflectedVESDE の z_lo_frac/z_hi_frac が constants.json と一致することを検査（C23。不一致は例外）。
  3. numpy.random.seed(seed) の後、NumAtomsCrystalDataset.from_num_atoms_distribution（元の MatterGen と同じ関数）で
     --num-atoms-key の分布から N を n_samples 個引く（目標値は N の抽選に一切入らない）。
  4. 各 N について足場グラフ（FIXED 32 足場座標 + MASTER N-32、surface_role=0x32+1x(N-32)、surface_energy_J_m2=目標の絶対値）を作り、
     --batch-size ごとに collate して pc_sampler（SRC/configs/sampling/surface_inpainting_rolekept.yaml と同じ設定の複写）で生成。
     projector は SurfaceScaffoldProjector（混在 N 対応）、FIXED は mask で保持。
  5. CIF（gen_<i>.cif。分数座標は17桁）と samples.csv（idx,N,seed,target_gamma_abs）、gen_check.csv、ALL_DONE を書く
     （runner_guards.write_done_marker の n_cif>0 ガード）。FIXED のずれ（デカルト・最小映像）< 1e-6 Å、MASTER z ∈ [lo,hi]（許容 1e-5 Å）、
     N が分布の範囲、全 Pt を検査し、違反があれば rc=1。
--dry-run: 引数解決・パス解決・定数・足場・N の抽選（先頭と件数）・seed の表示までで終了する（モデルは読まない・生成しない）。
--wiring-test-only: 配線確認専用（実装者の追加。学習済みの v3 モデルが無い段階で、現行モデル OLDCKPT を使って混在 N の生成経路
  [collate・GuidedPredictorCorrector・SurfaceScaffoldProjector・CIF 書き出し・検査] が最後まで走ることだけを確かめる）。
  global_step と config の z_lo/z_hi の検査を飛ばし（大きな WARNING を出す）、出力先のパスに "wiring_test" を含むことを要求し、
  ALL_DONE・filelist を書かない。本番の生成では使わない。

--n-seq-out <path>（設計図72 §3-1。追加出力のみ）: N の全列（idx,N の csv）を <path> に書く。--dry-run でも通常実行でも書く（既存ファイルは上書きしない）。
--log-prior-sha（設計図72 §3-1。追加出力のみ・RNG を消費しない）: sampler の pos corruption の prior_sampling をラップし、戻り値のうち MASTER 行
  （surface_role==1）を float32 にして対ごとに sha256 を取り、<out>/prior_sha.csv（idx,N,prior_sha256_master_f32）に書く。別に prior を引かない。
  ラップは戻り値を読むだけで返す（生成物は --log-prior-sha の有無で変わらない。設計図72 AC-E2 の後段で実測）。

使い方（WT の venv の python・計算ノードで。PYTHONPATH=WT）:
  python gen_v3.py --ckpt <model dir> --target-gamma-abs 2.08 --n-samples 64 --seed 42 --batch-size 64 \
      --out <V3>/gen/smoke_t1 --expect-step 9750 [--num-atoms-key MIYAMOTO_SF_PT110_CELL24_V3_N52AUX] [--gs 2.0] [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

DEFAULT_KEY = "MIYAMOTO_SF_PT110_CELL24_V3"
N_FIXED = 32
FIXED_DEV_TOL_A = 1e-6
Z_TOL_A = 1e-5
CFG_NAME = "surface_inpainting_rolekept"
NFS = "${PROJECT_ROOT}"
V3_DEFAULT = f"{NFS}/fcc-surface/runs/20261001_bulkfix-v3-reflect"
SRC_DEFAULT = f"{NFS}/fcc-surface/runs/20260929_bulkfix-p2-cell24"
WT_DEFAULT = f"{NFS}/mattergen/.claude/worktrees/bulkfix-cell23"


def resolve(p: str) -> str:
    for c in (p, p.replace("${NFS_MOUNT_SERVER}", "${NFS_MOUNT_LOCAL}", 1), p.replace("${NFS_MOUNT_SERVER}", "${NFS_MOUNT_HOME}", 1)):
        if Path(c).exists():
            return c
    return p


def resolve_ckpt(model_path: Path, expect_step: int) -> dict:
    """C23: last.ckpt がちょうど1件、global_step が期待値と一致（SRC/scripts/c1_generate.py の resolve_ckpt と同じ検査）。"""
    if not model_path.is_dir():
        raise SystemExit(f"FATAL: model_path が存在しない: {model_path}")
    found = sorted(model_path.rglob("*last.ckpt"))
    if len(found) != 1:
        raise SystemExit(f"FATAL: last.ckpt が {len(found)} 件（ちょうど1件が必要）: {model_path} {found}")
    import torch

    d = torch.load(str(found[0]), map_location="cpu", weights_only=False)
    step, epoch = int(d["global_step"]), int(d["epoch"])
    if step != expect_step:
        raise SystemExit(f"FATAL: global_step={step} が --expect-step={expect_step} と不一致（ckpt={found[0]}, epoch={epoch}）")
    return dict(path=str(found[0].resolve()), global_step=step, epoch=epoch)


def check_ckpt_config_z(model_path: Path, z_lo: float, z_hi: float) -> dict:
    """C23: 学習側の config.yaml の z_lo/z_hi が constants.json と一致すること（§5b(v)）。"""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(model_path / "config.yaml")
    pos = cfg.lightning_module.diffusion_module.corruption.sdes.pos
    tgt = str(pos["_target_"])
    if not tgt.endswith("SurfaceReflectedVESDE"):
        raise SystemExit(f"FATAL: checkpoint の pos corruption が SurfaceReflectedVESDE でない: {tgt}")
    lo, hi = float(pos.z_lo_frac), float(pos.z_hi_frac)
    if not (lo == z_lo and hi == z_hi):
        raise SystemExit(f"FATAL: ckpt config の z_lo/z_hi=({lo!r},{hi!r}) が constants.json ({z_lo!r},{z_hi!r}) と不一致")
    return dict(target=tgt, z_lo_frac=lo, z_hi_frac=hi)


def draw_num_atoms(key: str, n_samples: int, seed: int) -> list[int]:
    """numpy.random.seed(seed) の後、元の MatterGen と同じ関数で N を引く（目標値は参照しない）。"""
    from mattergen.common.data.dataset import NumAtomsCrystalDataset
    from mattergen.common.data.num_atoms_distribution import NUM_ATOMS_DISTRIBUTIONS

    if key not in NUM_ATOMS_DISTRIBUTIONS:
        raise SystemExit(f"FATAL: --num-atoms-key {key} が NUM_ATOMS_DISTRIBUTIONS に無い")
    np.random.seed(seed)
    ds = NumAtomsCrystalDataset.from_num_atoms_distribution(NUM_ATOMS_DISTRIBUTIONS[key], n_samples)
    return [int(n) for n in ds.num_atoms]


def min_image_fixed_dev(pos_frac: np.ndarray, ref_frac: np.ndarray, cell: np.ndarray) -> float:
    d = pos_frac - ref_frac
    d[:, :2] = (d[:, :2] + 0.5) % 1.0 - 0.5
    return float(np.linalg.norm(d @ cell, axis=1).max())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="学習出力ディレクトリ（config.yaml と checkpoints/ を持つ。last.ckpt がちょうど1件）")
    ap.add_argument("--target-gamma-abs", type=float, required=True,
                    help="条件（欠陥側上面の表面エネルギーの絶対値 J/m^2。r3 の新定義 = γ_rel + label_offset(gamma_top_asym)）")
    ap.add_argument("--n-samples", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--gs", type=float, default=2.0, help="classifier-free guidance scale（既定 2.0）")
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-step", type=int, required=True)
    ap.add_argument("--num-atoms-key", default=DEFAULT_KEY)
    ap.add_argument("--run", default=V3_DEFAULT)
    ap.add_argument("--src", default=SRC_DEFAULT)
    ap.add_argument("--wt", default=WT_DEFAULT)
    ap.add_argument("--vram-min-gib", type=float, default=30.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wiring-test-only", action="store_true", help="配線確認専用（本番では使わない。上の docstring 参照）")
    ap.add_argument("--n-seq-out", default=None, help="N の全列（idx,N）を書く csv のパス（設計図72 §3-1。既存ファイルは上書きしない）")
    ap.add_argument("--log-prior-sha", action="store_true",
                    help="pos の prior_sampling をラップして MASTER 行の sha256 を <out>/prior_sha.csv に書く（設計図72 §3-1）")
    args = ap.parse_args()
    if args.wiring_test_only and "wiring_test" not in str(args.out):
        raise SystemExit("FATAL: --wiring-test-only は出力先のパスに 'wiring_test' を含むときだけ使える")

    run, src, wt = Path(resolve(args.run)), Path(resolve(args.src)), Path(resolve(args.wt))
    out = Path(args.out)
    model_path = Path(resolve(args.ckpt))
    consts = json.loads((run / "results" / "constants.json").read_text())
    z_lo, z_hi = float(consts["Z_LO_FRAC"]), float(consts["Z_HI_FRAC"])
    # r3: ラベル定数。--target-gamma-abs は「新定義の絶対値」（γ_rel + label_offset）。キーが無ければ KeyError で停止（C1）
    if consts["label_offset_key"] != "gamma_top_asym":
        raise SystemExit(f"FATAL: label_offset_key={consts['label_offset_key']!r} は gamma_top_asym でない")
    label_offset = float(consts["label_offset"])
    scaffold_cif = src / "templates" / "N56.cif"
    sampling_dir = run / "configs" / "sampling"
    for p in (scaffold_cif, sampling_dir / f"{CFG_NAME}.yaml"):
        if not p.exists():
            raise SystemExit(f"FATAL: {p} が存在しない")
    if args.n_samples < 1 or args.batch_size < 1:
        raise SystemExit("FATAL: --n-samples/--batch-size は正")

    # mattergen が WT 配下から import されることを確認（C24）
    import mattergen  # noqa: E402

    if wt.resolve() not in Path(mattergen.__file__).resolve().parents:
        raise SystemExit(f"FATAL: mattergen.__file__={mattergen.__file__} は WT={wt} 配下でない")
    sys.path.insert(0, str(src / "scripts"))
    import p2_common as pc  # noqa: E402  （cif_text を再利用。読み取り専用 import）
    from mattergen.surface.reflect import SurfaceScaffoldProjector  # noqa: E402

    proj = SurfaceScaffoldProjector.from_template_file(scaffold_cif, z_lo, z_hi, n_fixed=N_FIXED)
    Ns = draw_num_atoms(args.num_atoms_key, args.n_samples, args.seed)
    from collections import Counter

    print(f"mattergen.__file__={mattergen.__file__}")
    print(f"args: ckpt={model_path} target_gamma_abs={args.target_gamma_abs!r} n_samples={args.n_samples} seed={args.seed} "
          f"gs={args.gs} batch_size={args.batch_size} out={out} expect_step={args.expect_step} key={args.num_atoms_key}")
    print(f"paths: run={run} scaffold={scaffold_cif} sampling_config={sampling_dir / (CFG_NAME + '.yaml')} "
          f"constants={run / 'results' / 'constants.json'}")
    print(f"constants: Z_LO_FRAC={z_lo!r} Z_HI_FRAC={z_hi!r} label_offset({consts['label_offset_key']})={label_offset!r}")
    print(f"scaffold: n_fixed={proj.n_fixed} cell_diag={np.diag(proj.cell).tolist()} fixed_z_max={float(proj.fixed_frac[:, 2].max())!r}")
    print(f"seed: numpy.random.seed({args.seed}) -> N draw from {args.num_atoms_key}; torch.manual_seed({args.seed})")
    print(f"N draw (first 16): {Ns[:16]}  counts={dict(sorted(Counter(Ns).items()))}")
    if args.n_seq_out:
        nso = Path(args.n_seq_out)
        if nso.exists():
            raise SystemExit(f"FATAL: --n-seq-out が既に存在（上書き禁止）: {nso}")
        nso.parent.mkdir(parents=True, exist_ok=True)
        with open(nso, "w", newline="") as f:
            w_ = csv.writer(f)
            w_.writerow(["idx", "N"])
            w_.writerows((i_, n_) for i_, n_ in enumerate(Ns))
        print(f"n_seq_out: {len(Ns)} 行 -> {nso}")
    if args.dry_run:
        print(f"GEN_V3_DRYRUN_OK n_samples={args.n_samples} out={out} (existing out dir: {out.exists()})")
        return 0

    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"FATAL: 出力先が既に存在し空でない（残置混入防止・再実行禁止）: {out}")
    if args.wiring_test_only:
        print("WARNING: --wiring-test-only: global_step と config の z_lo/z_hi の検査を飛ばす（配線確認専用。この出力を成果物として使わない）")
        ck = dict(path=str(sorted(model_path.rglob("*last.ckpt"))[0]), global_step=-1, epoch=-1)
        zc = dict(target="WIRING_TEST_ONLY", z_lo_frac=None, z_hi_frac=None)
    else:
        ck = resolve_ckpt(model_path, args.expect_step)
        zc = check_ckpt_config_z(model_path, z_lo, z_hi)
    print(f"CKPT path={ck['path']} global_step={ck['global_step']} epoch={ck['epoch']} config={zc}")

    sys.path.insert(0, f"{NFS}/bin" if Path(f"{NFS}/bin").exists() else "${PROJECT_ROOT}/bin")
    import runner_guards  # noqa: E402

    free = runner_guards.vram_precheck(args.vram_min_gib)
    print(f"VRAM precheck OK: free={free:.1f} GiB >= {args.vram_min_gib}")

    import torch  # noqa: E402
    from ase import Atoms  # noqa: E402
    from hydra.utils import instantiate  # noqa: E402

    from mattergen.common.data.collate import collate  # noqa: E402
    from mattergen.common.utils.data_classes import MatterGenCheckpointInfo  # noqa: E402
    from mattergen.generator import CrystalGenerator  # noqa: E402

    checkpoint_info = MatterGenCheckpointInfo(model_path=model_path.resolve(), load_epoch="last", strict_checkpoint_loading=True)
    denoises_atom_types = "atomic_numbers" in checkpoint_info.config.lightning_module.diffusion_module.corruption.get(
        "discrete_corruptions", {}
    )
    target_compositions = None if denoises_atom_types else [{"H": 1}]
    generator = CrystalGenerator(
        checkpoint_info=checkpoint_info,
        batch_size=min(args.batch_size, args.n_samples),
        num_batches=1,
        target_compositions_dict=target_compositions,
        sampling_config_name=CFG_NAME,
        sampling_config_path=sampling_dir,
        diffusion_guidance_factor=args.gs,
        sampling_config_overrides=[f"sampler_partial.guidance_scale={args.gs}"],
        num_atoms_distribution=args.num_atoms_key,
    )
    generator.prepare()
    config = generator.load_sampling_config(
        batch_size=min(args.batch_size, args.n_samples), num_batches=1, target_compositions_dict=target_compositions
    )
    sampler = instantiate(config.sampler_partial)(pl_module=generator.model)
    sampler.state_projector = proj
    device = generator.model.device

    prior_sha_rows: list[str] = []
    if args.log_prior_sha:
        # 設計図72 §3-1: pos の prior_sampling の戻り値のうち MASTER 行を float32 で sha256（対ごと）。戻り値は変えず、別に prior も引かない。
        corr_pos = sampler._multi_corruption.corruptions["pos"]
        orig_prior = corr_pos.prior_sampling

        def logged_prior(*a, **kw):
            out_ = orig_prior(*a, **kw)
            cd, bidx = kw["conditioning_data"], kw["batch_idx"]
            if bidx is None:
                raise RuntimeError("--log-prior-sha: batch_idx が None（密なバッチは未対応）")
            role = cd["surface_role"].reshape(-1)
            bidx_c = bidx.to("cpu")
            master = (role == 1).to("cpu")
            arr = out_.detach().to("cpu", torch.float32)
            if arr.shape[0] != bidx_c.shape[0]:
                raise RuntimeError(f"--log-prior-sha: prior の行数 {arr.shape[0]} != batch_idx {bidx_c.shape[0]}")
            for g_ in range(int(bidx_c.max().item()) + 1):
                rows_ = arr[(bidx_c == g_) & master].contiguous().numpy()
                prior_sha_rows.append(hashlib.sha256(rows_.tobytes()).hexdigest())
            return out_

        corr_pos.prior_sampling = logged_prior
        print("log-prior-sha: pos の prior_sampling をラップした（戻り値は不変）")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    rows, checks, t0 = [], [], time.time()
    props = {"surface_energy_J_m2": args.target_gamma_abs}
    idx = 0
    for b0 in range(0, args.n_samples, args.batch_size):
        Nb = Ns[b0:b0 + args.batch_size]
        batch = collate([proj.make_graph(n, props) for n in Nb]).to(device)
        mask = {k: v for k, v in proj.masks(batch).items()
                if k in sampler.diffusion_module.corruption.corrupted_fields and k != "atomic_numbers"}
        _, mean = sampler.sample(batch, mask)
        proj.assert_invariants(mean)
        mean = mean.to("cpu")
        pos_all = mean.pos.double().numpy()
        cell_all = mean.cell.double().numpy()
        off = 0
        for g, n in enumerate(Nb):
            pos = pos_all[off:off + n]
            off += n
            cell = cell_all[g]
            atoms = Atoms("Pt" * n, scaled_positions=pos, cell=cell, pbc=True)
            (out / f"gen_{idx}.cif").write_text(pc.cif_text(atoms))
            fdev = min_image_fixed_dev(pos[:N_FIXED], proj.fixed_frac, cell)
            mz = pos[N_FIXED:, 2]
            z_out_a = float(max((z_lo - mz.min()) * cell[2, 2], (mz.max() - z_hi) * cell[2, 2], 0.0))
            ok = bool(fdev < FIXED_DEV_TOL_A and z_out_a <= Z_TOL_A)
            rows.append(dict(idx=idx, N=n, seed=args.seed, target_gamma_abs=args.target_gamma_abs))
            checks.append(dict(idx=idx, N=n, fixed_dev_A=fdev, master_z_min_frac=float(mz.min()), master_z_max_frac=float(mz.max()),
                               z_outside_A=z_out_a, ok=int(ok)))
            idx += 1
        print(f"  batch {b0 // args.batch_size}: {len(Nb)} 件 N={dict(sorted(Counter(Nb).items()))} elapsed={time.time() - t0:.0f}s")

    with open(out / "samples.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "N", "seed", "target_gamma_abs"])
        w.writeheader()
        w.writerows(rows)
    with open(out / "gen_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(checks[0]))
        w.writeheader()
        w.writerows(checks)
    if args.log_prior_sha:
        if len(prior_sha_rows) != len(rows):
            raise SystemExit(f"FATAL: prior sha の件数 {len(prior_sha_rows)} != 生成件数 {len(rows)}")
        with open(out / "prior_sha.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "N", "prior_sha256_master_f32"])
            w.writerows((r_["idx"], r_["N"], h_) for r_, h_ in zip(rows, prior_sha_rows))
        print(f"prior_sha.csv: {len(prior_sha_rows)} 行 -> {out / 'prior_sha.csv'}")
    if args.wiring_test_only:
        print(f"GEN_V3_WIRING_TEST n_cif={len(rows)} n_bad={sum(1 for c in checks if not c['ok'])} "
              f"max_fixed_dev={max(c['fixed_dev_A'] for c in checks):.3e} A "
              f"master_z=[{min(c['master_z_min_frac'] for c in checks):.6f},{max(c['master_z_max_frac'] for c in checks):.6f}] "
              f"band=[{z_lo:.6f},{z_hi:.6f}] N={dict(sorted(Counter(Ns).items()))}")
        print("GEN_V3_WIRING_TEST_DONE（ALL_DONE・filelist は書かない）")
        return 0
    (out / "filelist.txt").write_text("".join(str(out / ("gen_%d.cif" % r["idx"])) + "\n" for r in rows))
    (out / "gen_meta.json").write_text(json.dumps(dict(
        ckpt=ck, config_z=zc, seed=args.seed, gs=args.gs, target_gamma_abs=args.target_gamma_abs, num_atoms_key=args.num_atoms_key,
        n_samples=args.n_samples, batch_size=args.batch_size, z_lo_frac=z_lo, z_hi_frac=z_hi, date=time.strftime("%Y-%m-%dT%H:%M:%S")),
        indent=1, ensure_ascii=False))
    n_bad = sum(1 for c in checks if not c["ok"])
    print(f"GEN_V3 n_cif={len(rows)} n_bad={n_bad} max_fixed_dev={max(c['fixed_dev_A'] for c in checks):.3e} A "
          f"master_z=[{min(c['master_z_min_frac'] for c in checks):.6f},{max(c['master_z_max_frac'] for c in checks):.6f}] "
          f"N={dict(sorted(Counter(Ns).items()))}")
    if n_bad:
        print(f"FATAL: 検査違反 {n_bad} 件（gen_check.csv）", file=sys.stderr)
        return 1
    marker = runner_guards.write_done_marker(str(out), "gen_*.cif", args.n_samples)  # B3: n_cif>0 ガード
    print(f"done marker: {marker}")
    print("GEN_V3_DONE rc=0")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(2)
