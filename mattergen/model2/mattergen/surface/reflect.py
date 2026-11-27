"""Reflected-z diffusion for bulk-fixed Pt-surface inpainting (v3).

MASTER (surface) atoms' fractional z is confined to a band [z_lo, z_hi] by *reflection*
(fold at the band edges) in training and in generation, instead of the hard clamp used by
``SurfaceProjector``:

  * ``fold_z``                              z -> triangle-wave fold into [lo, hi]
  * ``SurfaceReflectedVESDE``               wrap(): xy by remainder, z by fold_z (all atoms)
  * ``masked_reflected_wrapped_normal_loss``  score target = reflected-normal score in z (image sum),
                                            wrapped-normal score in xy; MASTER-only mean
  * ``SurfaceReflectMaterialsLoss``         MaterialsLoss with the pos loss swapped
  * ``SurfaceScaffoldProjector``            generation projector for mixed-N batches sharing one scaffold
                                            (FIXED 32 atoms first, then MASTER N-32)

Nothing in the existing modules is modified: this file only adds new classes (docs/design/71).
"""

from __future__ import annotations

from functools import partial
from typing import Literal

import ase.io
import numpy as np
import torch

from mattergen.common.data.chemgraph import ChemGraph
from mattergen.common.diffusion.corruption import NumAtomsVarianceAdjustedWrappedVESDE
from mattergen.common.loss import MaterialsLoss
from mattergen.diffusion.corruption.sde_lib import SDE
from mattergen.diffusion.data.batched_data import BatchedData
from mattergen.diffusion.model_target import ModelTarget
from mattergen.diffusion.wrapped.wrapped_normal_loss import wrapped_normal_score

PT_ATOMIC_NUMBER = 78
N_IMAGES_DEFAULT = 20  # k = -20..20 images (|shift| up to 40 L ~ 10 fractional units >> 7 sigma at sigma_max)


def fold_z(z: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Fold ``z`` into [lo, hi] by reflection at both edges (triangle wave of period 2L, L = hi - lo)."""
    L = hi - lo
    y = torch.remainder(z - lo, 2.0 * L)
    y = torch.where(y > L, 2.0 * L - y, y)
    return lo + y


class SurfaceReflectedVESDE(NumAtomsVarianceAdjustedWrappedVESDE):
    """NumAtomsVarianceAdjustedWrappedVESDE whose ``wrap`` is periodic in xy and *reflecting* in z.

    ``sample_marginal`` and ``prior_sampling`` (and the wrapped predictor / corrector) all end in
    ``self.wrap``, so the z coordinate is folded into [z_lo_frac, z_hi_frac] everywhere.
    ``wrap`` is applied to all atoms; FIXED atoms are put back to their clean coordinates by
    ``SurfaceInpaintingDiffusionModule._corrupt_batch`` (training) and by the projector / mask (generation).
    """

    def __init__(
        self,
        wrapping_boundary: float | torch.Tensor = 1.0,
        sigma_min: float = 0.01,
        sigma_max: float = 5.0,
        limit_info_key: str = "num_atoms",
        *,
        z_lo_frac: float,
        z_hi_frac: float,
    ):
        super().__init__(
            wrapping_boundary=wrapping_boundary,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            limit_info_key=limit_info_key,
        )
        z_lo_frac, z_hi_frac = float(z_lo_frac), float(z_hi_frac)
        if not (0.0 <= z_lo_frac < z_hi_frac <= 1.0):
            raise ValueError(f"need 0 <= z_lo_frac < z_hi_frac <= 1: {z_lo_frac}, {z_hi_frac}")
        self.z_lo_frac = z_lo_frac
        self.z_hi_frac = z_hi_frac
        self.periodic_dims = (True, True, False)

    def wrap(self, x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[..., 0:2] = torch.remainder(out[..., 0:2], self.wrapping_boundary)
        out[..., 2] = fold_z(out[..., 2], self.z_lo_frac, self.z_hi_frac)
        return out


def _image_means(x0: torch.Tensor, lo: float, hi: float, n_images: int) -> torch.Tensor:
    """Image positions of x0 under the reflection group: x0 + 2kL and 2 lo - x0 + 2kL. Shape (n, 2K+1 twice)."""
    L = hi - lo
    k = torch.arange(-n_images, n_images + 1, dtype=x0.dtype, device=x0.device)
    plus = x0[:, None] + 2.0 * L * k[None]
    minus = 2.0 * lo - x0[:, None] + 2.0 * L * k[None]
    return torch.cat([plus, minus], dim=1)


def reflected_normal_log_density_z(
    z: torch.Tensor, x0: torch.Tensor, sigma: torch.Tensor, lo: float, hi: float, n_images: int = N_IMAGES_DEFAULT
) -> torch.Tensor:
    """log p(z | x0, sigma) of fold(x0 + sigma * eps) on [lo, hi] (image sum, up to nothing: the normalisation is exact)."""
    z, x0, sigma = z.double(), x0.double(), sigma.double()
    m = _image_means(x0, lo, hi, n_images)
    logw = -((z[:, None] - m) ** 2) / (2.0 * sigma[:, None] ** 2) - torch.log(sigma[:, None] * np.sqrt(2.0 * np.pi))
    return torch.logsumexp(logw, dim=1)


def reflected_normal_score_z(
    z: torch.Tensor, x0: torch.Tensor, sigma: torch.Tensor, lo: float, hi: float, n_images: int = N_IMAGES_DEFAULT
) -> torch.Tensor:
    """d/dz log p(z | x0, sigma) of the reflected normal. float64 internally; returned in z's dtype."""
    dtype = z.dtype
    z, x0, sigma = z.double(), x0.double(), sigma.double()
    m = _image_means(x0, lo, hi, n_images)
    d = z[:, None] - m
    w = torch.softmax(-(d**2) / (2.0 * sigma[:, None] ** 2), dim=1)
    score = -(w * d).sum(dim=1) / sigma**2
    return score.to(dtype)


def masked_reflected_wrapped_normal_loss(
    *,
    corruption: SDE,
    score_model_output: torch.Tensor,
    t: torch.Tensor,
    batch_idx: torch.LongTensor | None,
    batch_size: int,
    x: torch.Tensor,
    noisy_x: torch.Tensor,
    reduce: Literal["sum", "mean"],
    batch: BatchedData,
    model_target: ModelTarget | str = ModelTarget.score_times_std,
    node_is_unmasked: torch.Tensor | None = None,
    **_,
) -> torch.Tensor:
    """Position loss for ``SurfaceReflectedVESDE``: MASTER-only, reflected-normal score in z.

    target = score * std (``ModelTarget.score_times_std``); xy score = wrapped-normal score (periodic_dims
    (True, True, False) path of ``wrapped_normal_loss``), z score = reflected-normal score (image sum, float64).
    ``node_is_unmasked`` (MASTER = 1) is mandatory (no silent fallback): masked rows are set to 0 with
    ``torch.where`` (no NaN leak) and the per-sample mean divides by the number of MASTER atoms.
    """
    if node_is_unmasked is None:
        raise ValueError("masked_reflected_wrapped_normal_loss requires node_is_unmasked (MASTER mask)")
    if ModelTarget(model_target) != ModelTarget.score_times_std:
        raise ValueError(f"unsupported model_target {model_target}")
    if not isinstance(corruption, SurfaceReflectedVESDE):
        raise TypeError(f"corruption must be SurfaceReflectedVESDE, got {type(corruption).__name__}")
    assert len(t) == batch_size
    pred = score_model_output
    if pred.ndim != 2:
        raise NotImplementedError

    _, std = corruption.marginal_prob(
        x=torch.zeros((x.shape[0], 1), device=t.device), t=t, batch_idx=batch_idx, batch=batch
    )  # (n_atoms, 1); N-scaled; does not depend on x
    sigma = std.reshape(-1)

    mask = node_is_unmasked.to(torch.bool)
    lo, hi = corruption.z_lo_frac, corruption.z_hi_frac
    tol = 1e-6
    x0_z = x[:, 2]
    if bool(((x0_z < lo - tol) | (x0_z > hi + tol))[mask].any()):
        raise ValueError(
            f"clean MASTER z outside [{lo:.6f}, {hi:.6f}]: min={float(x0_z[mask].min()):.6f} max={float(x0_z[mask].max()):.6f}"
        )

    # xy: wrapped normal score with the z boundary zeroed (same path as wrapped_normal_loss with periodic_dims).
    pmask = torch.tensor(corruption.periodic_dims, device=t.device, dtype=x.dtype)
    wrapping_boundary = corruption.wrapping_boundary * torch.diag(pmask)[None].expand(batch_size, -1, -1)
    score_xy = wrapped_normal_score(
        x=noisy_x, mean=x, wrapping_boundary=wrapping_boundary, variance_diag=sigma**2, batch=batch_idx
    )[:, :2]
    score_z = reflected_normal_score_z(noisy_x[:, 2], x0_z, sigma, lo, hi).to(score_xy.dtype)
    score = torch.cat([score_xy, score_z[:, None]], dim=1)

    target = score * std
    losses = (target - pred).square()
    losses = torch.where(mask[:, None], losses, torch.zeros_like(losses))
    per_row = losses.mean(dim=1)  # mean over the 3 coordinates (as aggregate_per_sample)
    out = torch.zeros(batch_size, dtype=per_row.dtype, device=per_row.device).index_add(0, batch_idx, per_row)
    if reduce == "mean":
        n_master = torch.zeros(batch_size, dtype=per_row.dtype, device=per_row.device).index_add(
            0, batch_idx, mask.to(per_row.dtype)
        )
        if bool((n_master == 0).any()):
            raise ValueError("a sample has no MASTER atom (mean over MASTER atoms undefined)")
        out = out / n_master
    return out


class SurfaceReflectMaterialsLoss(MaterialsLoss):
    """MaterialsLoss whose pos loss is ``masked_reflected_wrapped_normal_loss`` (everything else unchanged)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if "pos" not in self.loss_fns:
            raise ValueError("SurfaceReflectMaterialsLoss requires include_pos=True")
        self.loss_fns["pos"] = partial(
            masked_reflected_wrapped_normal_loss,
            reduce=self.reduce,
            model_target=self.model_targets["pos"],
        )


class SurfaceScaffoldProjector:
    """Generation projector for mixed-N batches that share one scaffold (FIXED 32 atoms + cell).

    Atom order inside each graph is fixed: FIXED (scaffold order, ``n_fixed`` atoms) then MASTER (N - n_fixed),
    so ``surface_role`` = 0 x n_fixed followed by 1 x (N - n_fixed). ``__call__`` puts FIXED back to the scaffold
    coordinates, wraps xy into [0,1), folds MASTER z into [z_lo, z_hi] (reflection, no clamp), restores the cell and
    forces Pt. No uniform-size requirement.
    """

    def __init__(
        self,
        fixed_frac: np.ndarray,
        cell: np.ndarray,
        z_lo_frac: float,
        z_hi_frac: float,
        tolerance_angstrom: float = 1e-6,
        force_atomic_number: int = PT_ATOMIC_NUMBER,
        z_tol_frac: float = 1e-6,
    ):
        fixed_frac = np.asarray(fixed_frac, dtype=np.float64)
        cell = np.asarray(cell, dtype=np.float64)
        if fixed_frac.ndim != 2 or fixed_frac.shape[1] != 3:
            raise ValueError(f"fixed_frac must be (n_fixed, 3): {fixed_frac.shape}")
        if cell.shape != (3, 3):
            raise ValueError(f"cell must be (3, 3): {cell.shape}")
        if abs(cell[0, 2]) > 1e-6 or abs(cell[1, 2]) > 1e-6:
            raise ValueError("reflected z band in fractional z requires an untilted cell (a_z = b_z = 0)")
        if not (0.0 <= z_lo_frac < z_hi_frac <= 1.0):
            raise ValueError(f"need 0 <= z_lo < z_hi <= 1: {z_lo_frac}, {z_hi_frac}")
        self.fixed_frac = fixed_frac
        self.cell = cell
        self.n_fixed = fixed_frac.shape[0]
        self.z_lo = float(z_lo_frac)
        self.z_hi = float(z_hi_frac)
        self.tolerance_angstrom = tolerance_angstrom
        self.force_atomic_number = force_atomic_number
        self.z_tol_frac = z_tol_frac

    @classmethod
    def from_template_file(cls, path, z_lo_frac: float, z_hi_frac: float, n_fixed: int = 32, **kw):
        """Scaffold = lowest ``n_fixed`` atoms (z ascending, stable) of a clean slab CIF (cell included)."""
        atoms = ase.io.read(path, index=0)
        frac = np.asarray(atoms.get_scaled_positions(wrap=True), dtype=np.float64)
        cell = np.asarray(atoms.cell.array, dtype=np.float64)
        z = (frac @ cell)[:, 2]
        idx = np.argsort(z, kind="stable")[:n_fixed]
        return cls(frac[idx], cell, z_lo_frac, z_hi_frac, **kw)

    def roles(self, n_atoms: int) -> np.ndarray:
        if n_atoms <= self.n_fixed:
            raise ValueError(f"N={n_atoms} must exceed n_fixed={self.n_fixed}")
        r = np.ones(n_atoms, dtype=np.int64)
        r[: self.n_fixed] = 0
        return r

    def make_graph(self, n_atoms: int, properties: dict[str, float] | None = None) -> ChemGraph:
        """Scaffold graph for N atoms: FIXED at the scaffold, MASTER at (0.5, 0.5, z_mid) (overwritten by the prior)."""
        n_master = n_atoms - self.n_fixed
        roles = self.roles(n_atoms)
        master = np.tile(np.array([[0.5, 0.5, 0.5 * (self.z_lo + self.z_hi)]]), (n_master, 1))
        pos = np.vstack([self.fixed_frac, master])
        graph = ChemGraph(
            pos=torch.as_tensor(pos, dtype=torch.float32),
            cell=torch.as_tensor(self.cell, dtype=torch.float32).unsqueeze(0),
            atomic_numbers=torch.full((n_atoms,), int(self.force_atomic_number), dtype=torch.long),
            num_atoms=torch.tensor(n_atoms),
            num_nodes=n_atoms,
            surface_role=torch.as_tensor(roles, dtype=torch.long),
        )
        if properties:
            graph = graph.replace(
                **{k: torch.tensor([float(v)], dtype=torch.float32) for k, v in properties.items()}
            )
        return graph

    # --- batch helpers -------------------------------------------------------------------
    @staticmethod
    def _graph_index(batch: ChemGraph) -> tuple[torch.Tensor, torch.Tensor]:
        """(graph index per atom, local atom index within its graph)."""
        num_atoms = batch.num_atoms.to(torch.long)
        gidx = torch.repeat_interleave(torch.arange(num_atoms.shape[0], device=num_atoms.device), num_atoms)
        starts = torch.cumsum(num_atoms, 0) - num_atoms
        local = torch.arange(int(num_atoms.sum()), device=num_atoms.device) - starts[gidx]
        return gidx, local

    def fixed_mask(self, batch: ChemGraph) -> torch.Tensor:
        _, local = self._graph_index(batch)
        return local < self.n_fixed

    def masks(self, batch: ChemGraph) -> dict[str, torch.Tensor]:
        keep = self.fixed_mask(batch).to(batch.pos.dtype)
        return {
            "pos": keep.unsqueeze(-1),
            "cell": torch.ones_like(batch.cell),
            "atomic_numbers": torch.zeros_like(batch.atomic_numbers, dtype=torch.float32),
        }

    def __call__(self, batch: ChemGraph) -> ChemGraph:
        _, local = self._graph_index(batch)
        if int(batch.pos.shape[0]) != int(local.shape[0]):
            raise ValueError("batch.pos rows != sum(num_atoms)")
        fixed = local < self.n_fixed
        pos = batch.pos.clone()
        ref = torch.as_tensor(self.fixed_frac, dtype=pos.dtype, device=pos.device)
        pos[fixed] = ref[local[fixed]]
        pos[:, :2] = torch.remainder(pos[:, :2], 1.0)
        master = ~fixed
        zd = pos[master, 2].double()
        pos[master, 2] = fold_z(zd, self.z_lo, self.z_hi).to(pos.dtype)
        n_graphs = batch.cell.shape[0]
        cell = (
            torch.as_tensor(self.cell, dtype=batch.cell.dtype, device=batch.cell.device)
            .unsqueeze(0)
            .repeat(n_graphs, 1, 1)
        )
        numbers = torch.full_like(batch.atomic_numbers, int(self.force_atomic_number))
        return batch.replace(pos=pos, cell=cell, atomic_numbers=numbers)

    def assert_invariants(self, batch: ChemGraph) -> None:
        """FIXED coordinates equal the scaffold (cart, min-image in xy), cell and Pt held, MASTER z in [lo, hi]."""
        gidx, local = self._graph_index(batch)
        fixed = local < self.n_fixed
        pos = batch.pos
        ref = torch.as_tensor(self.fixed_frac, dtype=pos.dtype, device=pos.device)
        delta = pos[fixed] - ref[local[fixed]]
        delta[:, :2] = (delta[:, :2] + 0.5) % 1.0 - 0.5
        cell = batch.cell[gidx[fixed]]
        cart = torch.einsum("ni,nij->nj", delta, cell)
        cart_error = float(torch.linalg.norm(cart, dim=-1).max()) if cart.numel() else 0.0
        cell_error = float(
            (batch.cell - torch.as_tensor(self.cell, dtype=batch.cell.dtype, device=batch.cell.device)).abs().max()
        )
        if cart_error > self.tolerance_angstrom or cell_error > self.tolerance_angstrom:
            raise AssertionError(
                f"scaffold constraint violation: FIXED coord={cart_error:.3g} A, cell={cell_error:.3g} A"
            )
        if not bool((batch.atomic_numbers == int(self.force_atomic_number)).all()):
            raise AssertionError("atomic numbers are not all Pt")
        mz = pos[~fixed, 2]
        if mz.numel() and (float(mz.min()) < self.z_lo - self.z_tol_frac or float(mz.max()) > self.z_hi + self.z_tol_frac):
            raise AssertionError(
                f"MASTER z out of [{self.z_lo:.6f}, {self.z_hi:.6f}]: min={float(mz.min()):.6f} max={float(mz.max()):.6f}"
            )
