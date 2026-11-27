#!/usr/bin/env python
"""e5_split_loss.py - stage E5 (short GPU job): check for overfitting (description only; no verdict).

With the final checkpoint of CK, evaluate the denoising loss of each of train/val/test (the pos component of SurfaceReflectMaterialsLoss = MASTER only;
SurfaceInpaintingDiffusionModule.calc_loss passes the MASTER mask) **with the same t and the same noise seed for the 3 splits**, and write the mean and sd over 5 repetitions to EV/results/split_loss.csv.

Definition of the evaluation (a concrete reading of "the same t (uniformly 1,000 points) and the same noise seed"; implementer's choice; confirm before production submission):
  - For each repetition r (0-4), draw 1,000 points t_j (j=0..999) from [min_t, max_t] (the same range as the UniformTimestepSampler of training) with uniform random numbers of torch.Generator(seed=1000+r). **t_j is the same for the 3 splits**.
  - Each split has 1,000 evaluation points; evaluation point j assigns t_j to the (j mod n_split)-th structure of the split (in dataset order) (val/test with 102 structures go around about 10 times).
  - The noise of evaluation point j is fixed with torch.manual_seed(10000*(r+1)+j) (CUDA too) right before the loss is computed. **The seed is the same for the 3 splits** (different structures get differently shaped noise, but the random sequence is the same).
  - Evaluate one point at a time (batch=1) and use the loss value as is. Loss of a repetition = mean over the 1,000 points. The model is in eval mode with no gradients. pre_corruption_fn (conditioning dropout of gamma with p=0.2) is the same function as in training, so it gives the same draw fixed by the seed above.
split_loss.csv: 15 rows of split, rep (0-4), seed, n_points, loss + rep=mean and rep=sd (ddof=1) for each split. The test/train ratio is printed to stdout.
The trend of the val loss in the training log is in e5_val_curve.py.

--wiring-test-only: for wiring checks only (skips the checks of global_step and z of the model; 'wiring_test' is required in the output path). With the existing model OLDCKPT and the existing dataset cache, only checks that the evaluation machinery runs to the end.
--dry-run: print only the arguments, paths and dataset counts and exit (the model is not loaded).
Usage (python of the WT venv, on a GPU node. PYTHONPATH=WT):
  python e5_split_loss.py --ckpt <training output dir> --expect-step 9750 --out EV/results/split_loss.csv [--dataset-cache WT/datasets/cache/Pt_110_gammatop_cell24_v3]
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
WT_DEFAULT = f"{NFS}/${MATTERGEN_MODEL2}"
DS_DEFAULT = f"{WT_DEFAULT}/datasets/cache/Pt_110_gammatop_cell24_v3"
SPLITS = ("train", "val", "test")


class FixedT:
    """Sampler that returns t for one point (a replacement of DiffusionModule.sample_timesteps)."""

    def __init__(self, min_t, max_t):
        self.min_t, self.max_t, self.t = min_t, max_t, None

    def __call__(self, batch_size, device):
        import torch

        assert self.t is not None and batch_size == 1
        return torch.full((1,), float(self.t), device=device)


def load_gen_v3():
    spec = importlib.util.spec_from_file_location("gen_v3", f"{V3}/scripts/gen_v3.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)   # main() is inside the __main__ guard so it does not run. Reuses resolve_ckpt and check_ckpt_config_z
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
        raise SystemExit("FATAL: --wiring-test-only can be used only when the output path contains 'wiring_test'")
    if out.exists():
        raise SystemExit(f"FATAL: {out} already exists (overwriting is forbidden)")
    gv = load_gen_v3()
    wt = Path(gv.resolve(args.wt))
    model_path = Path(gv.resolve(args.ckpt))
    import mattergen  # noqa: E402

    if wt.resolve() not in Path(mattergen.__file__).resolve().parents:
        raise SystemExit(f"FATAL: mattergen.__file__={mattergen.__file__} is not under WT")
    print(f"args: ckpt={model_path} expect_step={args.expect_step} dataset={args.dataset_cache} out={out} n_points={args.n_points} reps={args.reps} wiring={args.wiring_test_only}")
    dsets = {s: build_dataset(f"{args.dataset_cache}/{s}") for s in SPLITS}
    sizes = {s: len(d) for s, d in dsets.items()}
    print(f"dataset sizes: {sizes} (expected for the new train/val/test: 810/102/102; the wiring test uses the existing dataset)")
    if args.dry_run:
        print("E5_SPLIT_LOSS_DRYRUN_OK")
        return 0
    import torch

    if args.wiring_test_only:
        print("WARNING: --wiring-test-only: skipping the global_step and config z_lo/z_hi checks (for wiring checks only; do not use this output as a result)")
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
                    raise SystemExit(f"FATAL: loss is not finite: split={s} rep={r} j={j}")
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
    print(f"split_loss.csv: {len(rows)} rows -> {out}")
    print("mean " + "  ".join(f"{s}={np.mean(per[s]):.6f}(sd {np.std(per[s], ddof=1):.6f})" for s in SPLITS) + f"  test/train={mt / mtr:.4f}  val/train={np.mean(per['val']) / mtr:.4f}")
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
