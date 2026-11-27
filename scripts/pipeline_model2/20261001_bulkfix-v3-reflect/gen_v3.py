#!/usr/bin/env python
"""Generation script for the bulk-fixed v3 model (reflected z, common scaffold, stochastic sampling of the number of atoms). Used for the smoke run and the auxiliary arms.

Procedure:
  1. Resolve the arguments and constants (Z_LO_FRAC/Z_HI_FRAC in V3/results/constants.json) and the scaffold (the 32 FIXED atoms and the cell of SRC/templates/N56.cif).
  2. Checkpoint (model dir): exactly one last.ckpt and global_step == --expect-step (a mismatch raises an exception). Check that z_lo_frac/z_hi_frac of
     SurfaceReflectedVESDE in the config.yaml of the model dir match constants.json (a mismatch raises an exception).
  3. After numpy.random.seed(seed), draw n_samples values of N from the distribution given by --num-atoms-key with
     NumAtomsCrystalDataset.from_num_atoms_distribution (the same function as the original MatterGen); the target value never enters the draw of N.
  4. For each N build a scaffold graph (32 FIXED scaffold coordinates + MASTER N-32, surface_role=0x32+1x(N-32), surface_energy_J_m2 = absolute target value),
     collate every --batch-size graphs, and generate with pc_sampler (a copy of the settings of SRC/configs/sampling/surface_inpainting_rolekept.yaml).
     The projector is SurfaceScaffoldProjector (supports mixed N); FIXED atoms are kept by the mask.
  5. Write the CIFs (gen_<i>.cif; fractional coordinates with 17 digits), samples.csv (idx,N,seed,target_gamma_abs), gen_check.csv and ALL_DONE
     (runner_guards.write_done_marker with the n_cif>0 guard). Check the FIXED displacement (Cartesian, minimum image) < 1e-6 A, MASTER z in [lo,hi] (tolerance 1e-5 A),
     N within the distribution range, and all-Pt; any violation gives rc=1.
--dry-run: stop after resolving the arguments, paths, constants, scaffold, the draw of N (head and count) and the seed (the model is not loaded and nothing is generated).
--wiring-test-only: for wiring checks only (added by the implementer. With no trained v3 model available, use the existing model OLDCKPT to check that the mixed-N generation path
  [collate, GuidedPredictorCorrector, SurfaceScaffoldProjector, CIF writing, checks] runs to the end).
  Skips the global_step and config z_lo/z_hi checks (with a loud WARNING), requires "wiring_test" in the output path,
  and writes neither ALL_DONE nor the filelist. Not used for production generation.

--n-seq-out <path> (additional output only): write the full sequence of N (a csv of idx,N) to <path>. Written in --dry-run and in normal runs (an existing file is not overwritten).
--log-prior-sha (additional output only; does not consume the RNG): wrap prior_sampling of the sampler's pos corruption, convert the MASTER rows of the return value
  (surface_role==1) to float32, take a sha256 per pair, and write <out>/prior_sha.csv (idx,N,prior_sha256_master_f32). No separate prior is drawn.
  The wrapper only reads the return value and returns it (the generated output does not depend on whether --log-prior-sha is given).

Usage (python of the WT venv, on a compute node; PYTHONPATH=WT):
  python gen_v3.py --ckpt <model dir> --target-gamma-abs 2.08 --n-samples 64 --seed 42 --batch-size 64 \
      --out <V3>/gen/smoke_t1 --expect-step 9750 [--num-atoms-key SURF_PT110_CELL24_V3_N52AUX] [--gs 2.0] [--dry-run]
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

DEFAULT_KEY = "SURF_PT110_CELL24_V3"
N_FIXED = 32
FIXED_DEV_TOL_A = 1e-6
Z_TOL_A = 1e-5
CFG_NAME = "surface_inpainting_rolekept"
NFS = "${PROJECT_ROOT}"
V3_DEFAULT = f"{NFS}/fcc-surface/runs/20261001_bulkfix-v3-reflect"
SRC_DEFAULT = f"{NFS}/fcc-surface/runs/20260929_bulkfix-p2-cell24"
WT_DEFAULT = f"{NFS}/${MATTERGEN_MODEL2}"


def resolve(p: str) -> str:
    for c in (p, p.replace("${NFS_MOUNT_SERVER}", "${NFS_MOUNT_LOCAL}", 1), p.replace("${NFS_MOUNT_SERVER}", "${NFS_MOUNT_HOME}", 1)):
        if Path(c).exists():
            return c
    return p


def resolve_ckpt(model_path: Path, expect_step: int) -> dict:
    """Check that there is exactly one last.ckpt and that global_step matches the expected value (same check as resolve_ckpt in SRC/scripts/c1_generate.py)."""
    if not model_path.is_dir():
        raise SystemExit(f"FATAL: model_path does not exist: {model_path}")
    found = sorted(model_path.rglob("*last.ckpt"))
    if len(found) != 1:
        raise SystemExit(f"FATAL: found {len(found)} last.ckpt files (exactly one is required): {model_path} {found}")
    import torch

    d = torch.load(str(found[0]), map_location="cpu", weights_only=False)
    step, epoch = int(d["global_step"]), int(d["epoch"])
    if step != expect_step:
        raise SystemExit(f"FATAL: global_step={step} does not match --expect-step={expect_step} (ckpt={found[0]}, epoch={epoch})")
    return dict(path=str(found[0].resolve()), global_step=step, epoch=epoch)


def check_ckpt_config_z(model_path: Path, z_lo: float, z_hi: float) -> dict:
    """Check that z_lo/z_hi in the training config.yaml match constants.json."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(model_path / "config.yaml")
    pos = cfg.lightning_module.diffusion_module.corruption.sdes.pos
    tgt = str(pos["_target_"])
    if not tgt.endswith("SurfaceReflectedVESDE"):
        raise SystemExit(f"FATAL: the pos corruption of the checkpoint is not SurfaceReflectedVESDE: {tgt}")
    lo, hi = float(pos.z_lo_frac), float(pos.z_hi_frac)
    if not (lo == z_lo and hi == z_hi):
        raise SystemExit(f"FATAL: z_lo/z_hi=({lo!r},{hi!r}) in the ckpt config do not match constants.json ({z_lo!r},{z_hi!r})")
    return dict(target=tgt, z_lo_frac=lo, z_hi_frac=hi)


def draw_num_atoms(key: str, n_samples: int, seed: int) -> list[int]:
    """After numpy.random.seed(seed), draw N with the same function as the original MatterGen (the target value is not consulted)."""
    from mattergen.common.data.dataset import NumAtomsCrystalDataset
    from mattergen.common.data.num_atoms_distribution import NUM_ATOMS_DISTRIBUTIONS

    if key not in NUM_ATOMS_DISTRIBUTIONS:
        raise SystemExit(f"FATAL: --num-atoms-key {key} is not in NUM_ATOMS_DISTRIBUTIONS")
    np.random.seed(seed)
    ds = NumAtomsCrystalDataset.from_num_atoms_distribution(NUM_ATOMS_DISTRIBUTIONS[key], n_samples)
    return [int(n) for n in ds.num_atoms]


def min_image_fixed_dev(pos_frac: np.ndarray, ref_frac: np.ndarray, cell: np.ndarray) -> float:
    d = pos_frac - ref_frac
    d[:, :2] = (d[:, :2] + 0.5) % 1.0 - 0.5
    return float(np.linalg.norm(d @ cell, axis=1).max())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="training output directory (contains config.yaml and checkpoints/; exactly one last.ckpt)")
    ap.add_argument("--target-gamma-abs", type=float, required=True,
                    help="condition (absolute surface energy of the defect-side top surface in J/m^2; new definition = gamma_rel + label_offset(gamma_top_asym))")
    ap.add_argument("--n-samples", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--gs", type=float, default=2.0, help="classifier-free guidance scale (default 2.0)")
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-step", type=int, required=True)
    ap.add_argument("--num-atoms-key", default=DEFAULT_KEY)
    ap.add_argument("--run", default=V3_DEFAULT)
    ap.add_argument("--src", default=SRC_DEFAULT)
    ap.add_argument("--wt", default=WT_DEFAULT)
    ap.add_argument("--vram-min-gib", type=float, default=30.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wiring-test-only", action="store_true", help="for wiring checks only (not used in production; see the docstring above)")
    ap.add_argument("--n-seq-out", default=None, help="path of the csv that receives the full sequence of N (idx,N); an existing file is not overwritten")
    ap.add_argument("--log-prior-sha", action="store_true",
                    help="wrap prior_sampling of pos and write the sha256 of the MASTER rows to <out>/prior_sha.csv")
    args = ap.parse_args()
    if args.wiring_test_only and "wiring_test" not in str(args.out):
        raise SystemExit("FATAL: --wiring-test-only can be used only when the output path contains 'wiring_test'")

    run, src, wt = Path(resolve(args.run)), Path(resolve(args.src)), Path(resolve(args.wt))
    out = Path(args.out)
    model_path = Path(resolve(args.ckpt))
    consts = json.loads((run / "results" / "constants.json").read_text())
    z_lo, z_hi = float(consts["Z_LO_FRAC"]), float(consts["Z_HI_FRAC"])
    # Label constants. --target-gamma-abs is the absolute value under the new definition (gamma_rel + label_offset). A missing key stops with KeyError.
    if consts["label_offset_key"] != "gamma_top_asym":
        raise SystemExit(f"FATAL: label_offset_key={consts['label_offset_key']!r} is not gamma_top_asym")
    label_offset = float(consts["label_offset"])
    scaffold_cif = src / "templates" / "N56.cif"
    sampling_dir = run / "configs" / "sampling"
    for p in (scaffold_cif, sampling_dir / f"{CFG_NAME}.yaml"):
        if not p.exists():
            raise SystemExit(f"FATAL: {p} does not exist")
    if args.n_samples < 1 or args.batch_size < 1:
        raise SystemExit("FATAL: --n-samples/--batch-size must be positive")

    # Check that mattergen is imported from under WT
    import mattergen  # noqa: E402

    if wt.resolve() not in Path(mattergen.__file__).resolve().parents:
        raise SystemExit(f"FATAL: mattergen.__file__={mattergen.__file__} is outside WT={wt} (wrong PYTHONPATH?)")
    sys.path.insert(0, str(src / "scripts"))
    import p2_common as pc  # noqa: E402  (reuses cif_text; read-only import)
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
            raise SystemExit(f"FATAL: --n-seq-out already exists (overwriting is forbidden): {nso}")
        nso.parent.mkdir(parents=True, exist_ok=True)
        with open(nso, "w", newline="") as f:
            w_ = csv.writer(f)
            w_.writerow(["idx", "N"])
            w_.writerows((i_, n_) for i_, n_ in enumerate(Ns))
        print(f"n_seq_out: {len(Ns)} rows -> {nso}")
    if args.dry_run:
        print(f"GEN_V3_DRYRUN_OK n_samples={args.n_samples} out={out} (existing out dir: {out.exists()})")
        return 0

    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"FATAL: output dir already exists and is not empty (prevents stale files from mixing in; no re-run): {out}")
    if args.wiring_test_only:
        print("WARNING: --wiring-test-only: skipping the global_step and config z_lo/z_hi checks (for wiring checks only; do not use this output as a result)")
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
        # sha256 of the MASTER rows of the return value of prior_sampling for pos, as float32, per pair. The return value is unchanged and no separate prior is drawn.
        corr_pos = sampler._multi_corruption.corruptions["pos"]
        orig_prior = corr_pos.prior_sampling

        def logged_prior(*a, **kw):
            out_ = orig_prior(*a, **kw)
            cd, bidx = kw["conditioning_data"], kw["batch_idx"]
            if bidx is None:
                raise RuntimeError("--log-prior-sha: batch_idx is None (dense batches are not supported)")
            role = cd["surface_role"].reshape(-1)
            bidx_c = bidx.to("cpu")
            master = (role == 1).to("cpu")
            arr = out_.detach().to("cpu", torch.float32)
            if arr.shape[0] != bidx_c.shape[0]:
                raise RuntimeError(f"--log-prior-sha: prior row count {arr.shape[0]} != batch_idx {bidx_c.shape[0]}")
            for g_ in range(int(bidx_c.max().item()) + 1):
                rows_ = arr[(bidx_c == g_) & master].contiguous().numpy()
                prior_sha_rows.append(hashlib.sha256(rows_.tobytes()).hexdigest())
            return out_

        corr_pos.prior_sampling = logged_prior
        print("log-prior-sha: wrapped prior_sampling of pos (the return value is unchanged)")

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
        print(f"  batch {b0 // args.batch_size}: {len(Nb)} items N={dict(sorted(Counter(Nb).items()))} elapsed={time.time() - t0:.0f}s")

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
            raise SystemExit(f"FATAL: prior sha count {len(prior_sha_rows)} != generated count {len(rows)}")
        with open(out / "prior_sha.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "N", "prior_sha256_master_f32"])
            w.writerows((r_["idx"], r_["N"], h_) for r_, h_ in zip(rows, prior_sha_rows))
        print(f"prior_sha.csv: {len(prior_sha_rows)} rows -> {out / 'prior_sha.csv'}")
    if args.wiring_test_only:
        print(f"GEN_V3_WIRING_TEST n_cif={len(rows)} n_bad={sum(1 for c in checks if not c['ok'])} "
              f"max_fixed_dev={max(c['fixed_dev_A'] for c in checks):.3e} A "
              f"master_z=[{min(c['master_z_min_frac'] for c in checks):.6f},{max(c['master_z_max_frac'] for c in checks):.6f}] "
              f"band=[{z_lo:.6f},{z_hi:.6f}] N={dict(sorted(Counter(Ns).items()))}")
        print("GEN_V3_WIRING_TEST_DONE (ALL_DONE and the filelist are not written)")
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
        print(f"FATAL: {n_bad} check violations (gen_check.csv)", file=sys.stderr)
        return 1
    marker = runner_guards.write_done_marker(str(out), "gen_*.cif", args.n_samples)  # B3: guard n_cif>0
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
