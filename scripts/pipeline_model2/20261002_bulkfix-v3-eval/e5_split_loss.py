#!/usr/bin/env python
"""e5_split_loss.py — 設計図72 §3-5 段E5（GPU 短時間）: 過学習の確認（記述のみ。判定しない）。

CK の最終 checkpoint で train/val/test の各 split の denoising 損失（SurfaceReflectMaterialsLoss の pos 成分＝MASTER のみ。
SurfaceInpaintingDiffusionModule.calc_loss が MASTER マスクを渡す）を、**3 split で同じ t と同じノイズ seed** で評価し、5 反復の平均と sd を EV/results/split_loss.csv に書く。

評価の定義（設計図72 の文面「同じ t（一様に 1,000 点）と同じノイズ seed」を次のように具体化した。実装者判断。親は本番投入の前に確認すること）:
  - 反復 r（0〜4）ごとに、t_j（j=0..999）を torch.Generator(seed=1000+r) の一様乱数で [min_t, max_t]（= 学習の UniformTimestepSampler と同じ範囲）から 1,000 点引く。**t_j は 3 split で同じ**。
  - 各 split は 1,000 個の評価点を持ち、評価点 j は split の構造 (j mod n_split) 番目（データセットの順）に t_j を当てる（val/test は 102 構造を約 10 周）。
  - 評価点 j のノイズは、損失を計算する直前に torch.manual_seed(10000×(r+1)+j)（CUDA も）で固定する。**seed は 3 split で同じ**（構造が違えば引かれるノイズの形も違うが、乱数の列は同じ）。
  - 1 点ずつ（batch=1）評価し、損失の値をそのまま使う。反復の損失 = 1,000 点の平均。モデルは eval モード・勾配なし。pre_corruption_fn（γ の条件ドロップアウト p=0.2）は学習時と同じ関数なので、上の seed で固定された同じ抽選になる。
split_loss.csv: split, rep（0〜4）, seed, n_points, loss の 15 行 + 各 split の rep=mean・rep=sd（ddof=1）。test/train 比は標準出力に出す。
学習ログの val 損失の推移は e5_val_curve.py。

--wiring-test-only: 配線確認専用（モデルの global_step・z の検査を飛ばす。出力先のパスに 'wiring_test' が必要）。現行モデル OLDCKPT と現行の dataset cache で、評価の機構が最後まで走ることだけを確かめる。
--dry-run: 引数・パス・dataset の件数だけ表示して終了（モデルを読まない）。
使い方（WT の venv の python・GPU ノード。PYTHONPATH=WT）:
  python e5_split_loss.py --ckpt <学習出力 dir> --expect-step 9750 --out EV/results/split_loss.csv [--dataset-cache WT/datasets/cache/Pt_110_gammatop_cell24_v3]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
import traceback
from functools import partial
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

NFS = "${PROJECT_ROOT}"
V3 = f"{NFS}/fcc-surface/runs/20261001_bulkfix-v3-reflect"
WT_DEFAULT = f"{NFS}/mattergen/.claude/worktrees/bulkfix-cell23"
DS_DEFAULT = f"{WT_DEFAULT}/datasets/cache/Pt_110_gammatop_cell24_v3"
SPLITS = ("train", "val", "test")


class FixedT:
    """1 点ぶんの t を返すサンプラ（DiffusionModule.sample_timesteps の差し替え）。"""

    def __init__(self, min_t, max_t):
        self.min_t, self.max_t, self.t = min_t, max_t, None

    def __call__(self, batch_size, device):
        import torch

        assert self.t is not None and batch_size == 1
        return torch.full((1,), float(self.t), device=device)


def load_gen_v3():
    spec = importlib.util.spec_from_file_location("gen_v3", f"{V3}/scripts/gen_v3.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)   # main() は __main__ ガードの中なので走らない。resolve_ckpt・check_ckpt_config_z を再利用する（C22）
    return m


def build_dataset(cache: str):
    from mattergen.common.data.dataset import CrystalDataset
    from mattergen.common.data.dataset_transform import filter_sparse_properties
    from mattergen.common.data.transform import set_chemical_system_string, symmetrize_lattice

    return CrystalDataset.from_cache_path(
        cache_path=cache, properties=["surface_energy_J_m2"], site_properties=["surface_role"],
        transforms=[partial(symmetrize_lattice), partial(set_chemical_system_string)],
        dataset_transforms=[partial(filter_sparse_properties)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--expect-step", type=int, required=True)
    ap.add_argument("--dataset-cache", default=DS_DEFAULT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-points", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--wt", default=WT_DEFAULT)
    ap.add_argument("--vram-min-gib", type=float, default=10.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wiring-test-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    if args.wiring_test_only and "wiring_test" not in str(out):
        raise SystemExit("FATAL: --wiring-test-only は出力先のパスに 'wiring_test' を含むときだけ使える")
    if out.exists():
        raise SystemExit(f"FATAL: {out} が既に存在（上書き禁止）")
    gv = load_gen_v3()
    wt = Path(gv.resolve(args.wt))
    model_path = Path(gv.resolve(args.ckpt))
    import mattergen  # noqa: E402

    if wt.resolve() not in Path(mattergen.__file__).resolve().parents:
        raise SystemExit(f"FATAL: mattergen.__file__={mattergen.__file__} は WT 配下でない")
    print(f"args: ckpt={model_path} expect_step={args.expect_step} dataset={args.dataset_cache} out={out} n_points={args.n_points} reps={args.reps} wiring={args.wiring_test_only}")
    dsets = {s: build_dataset(f"{args.dataset_cache}/{s}") for s in SPLITS}
    sizes = {s: len(d) for s, d in dsets.items()}
    print(f"dataset sizes: {sizes}（新 train/val/test の期待は 810/102/102。wiring-test は現行の dataset）")
    if args.dry_run:
        print("E5_SPLIT_LOSS_DRYRUN_OK")
        return 0
    import torch

    if args.wiring_test_only:
        print("WARNING: --wiring-test-only: global_step と config の z_lo/z_hi の検査を飛ばす（配線確認専用。この出力を成果物として使わない）")
    else:
        ck = gv.resolve_ckpt(model_path, args.expect_step)
        consts = gv.json.loads(Path(f"{V3}/results/constants.json").read_text())
        zc = gv.check_ckpt_config_z(model_path, float(consts["Z_LO_FRAC"]), float(consts["Z_HI_FRAC"]))
        print(f"CKPT {ck} config={zc}")
    sys.path.insert(0, f"{NFS}/bin")
    import runner_guards

    print(f"VRAM precheck OK: free={runner_guards.vram_precheck(args.vram_min_gib):.1f} GiB >= {args.vram_min_gib}")
    from mattergen.common.data.collate import collate
    from mattergen.common.utils.data_classes import MatterGenCheckpointInfo
    from mattergen.common.utils.eval_utils import load_model_diffusion

    info = MatterGenCheckpointInfo(model_path=model_path.resolve(), load_epoch="last", strict_checkpoint_loading=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_diffusion(info).to(device).eval()
    dm = model.diffusion_module
    sampler = FixedT(getattr(dm.timestep_sampler, "min_t", 1e-5), getattr(dm.timestep_sampler, "max_t", float(dm.corruption.T)))
    dm.timestep_sampler = sampler
    print(f"t range=[{sampler.min_t}, {sampler.max_t}]  loss_fn={type(dm.loss_fn).__name__}")
    rows, t0 = [], time.time()
    per = {s: [] for s in SPLITS}
    for r in range(args.reps):
        g = torch.Generator().manual_seed(1000 + r)
        t_all = sampler.min_t + (sampler.max_t - sampler.min_t) * torch.rand(args.n_points, generator=g)
        for s in SPLITS:
            ds, n = dsets[s], sizes[s]
            vals = []
            for j in range(args.n_points):
                batch = collate([ds[j % n]]).to(device)
                sampler.t = float(t_all[j])
                seed = 10000 * (r + 1) + j
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                with torch.no_grad():
                    loss, _ = dm.calc_loss(batch)
                if not torch.isfinite(loss):
                    raise SystemExit(f"FATAL: 損失が有限でない: split={s} rep={r} j={j}")
                vals.append(float(loss))
            m = float(np.mean(vals))
            per[s].append(m)
            rows.append(dict(split=s, rep=r, seed=1000 + r, n_points=args.n_points, loss=m))
            print(f"  rep {r} {s}: loss={m:.6f} ({time.time() - t0:.0f}s)")
    for s in SPLITS:
        v = np.array(per[s])
        rows.append(dict(split=s, rep="mean", seed="", n_points=args.n_points, loss=float(v.mean())))
        rows.append(dict(split=s, rep="sd", seed="", n_points=args.n_points, loss=float(v.std(ddof=1)) if len(v) > 1 else float("nan")))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "rep", "seed", "n_points", "loss"])
        w.writeheader()
        w.writerows(rows)
    mt, mtr = np.mean(per["test"]), np.mean(per["train"])
    print(f"split_loss.csv: {len(rows)} 行 -> {out}")
    print("平均 " + "  ".join(f"{s}={np.mean(per[s]):.6f}(sd {np.std(per[s], ddof=1):.6f})" for s in SPLITS) + f"  test/train={mt / mtr:.4f}  val/train={np.mean(per['val']) / mtr:.4f}")
    print("E5_SPLIT_LOSS_DONE")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(2)
