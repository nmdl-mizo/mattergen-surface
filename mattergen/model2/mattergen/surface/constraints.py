"""Hard constraints for bulk-fixed Pt-surface inpainting.

Simplified from ``mattergen/gb/constraints.py`` for single-sided Pt surface slabs:
bulk atoms (role FIXED) are held at their clean template coordinates throughout the
reverse diffusion; only surface atoms (role MASTER) are freely generated. No SLAVE
symmetry (single-sided defect), no rigid-t / stage-2 reconstruction, no cell diffusion
(the cell is held to the template). All atoms are unified to a single element (Pt;
v2 generations were ~100% all-Pt). Variable atom counts (FIXED 45 + MASTER 16-20 =
61-65) are supported: the generation projector runs on uniform-size batches (one
template collated into ``num_samples`` copies); the training-time fix lives in
``surface/diffusion.py`` and uses per-node role masks.

Coordinates use MatterGen's fractional, row-vector convention.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import ase.io
import numpy as np
import torch

from mattergen.common.data.chemgraph import ChemGraph

PT_ATOMIC_NUMBER = 78


class SurfaceRole(IntEnum):
    FIXED = 0   # bulk atoms (lower layers): held at the clean template coordinates
    MASTER = 1  # surface atoms (upper layers): freely generated (defect region)


def _normalise_roles(raw: np.ndarray, n_atoms: int) -> np.ndarray:
    """Coerce a roles array (int / bool / str) to int64 in {FIXED=0, MASTER=1}.

    bool: False=bulk=FIXED, True=surface=MASTER (matches the existing full-slab
    ``surface`` column). Strings accept fixed/bulk/false and master/surface/true.
    """
    if raw.shape != (n_atoms,):
        raise ValueError(f"surface_role must have shape ({n_atoms},), got {raw.shape}")
    if raw.dtype.kind == "b":
        roles = raw.astype(np.int64)
    elif raw.dtype.kind in "OUS":
        names = {"fixed": 0, "bulk": 0, "false": 0, "master": 1, "surface": 1, "true": 1}
        try:
            roles = np.asarray([names[str(v).strip().lower()] for v in raw], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"unknown surface_role {exc.args[0]!r}") from exc
    else:
        roles = raw.astype(np.int64)
    if not np.isin(roles, [int(r) for r in SurfaceRole]).all():
        raise ValueError("surface_role values must be fixed/bulk=0 or master/surface=1")
    return roles


def _roles_from_z(frac_coords: np.ndarray, cell: np.ndarray, n_fixed: int) -> np.ndarray:
    """Assign the ``n_fixed`` lowest atoms (cartesian z) to FIXED, the rest to MASTER."""
    cart_z = (frac_coords @ cell)[:, 2]
    roles = np.full(len(frac_coords), int(SurfaceRole.MASTER), dtype=np.int64)
    roles[np.argsort(cart_z)[:n_fixed]] = int(SurfaceRole.FIXED)
    return roles


@dataclass(frozen=True)
class SurfaceTemplate:
    """A clean Pt slab template: bulk (FIXED) coords + cell, plus per-atom roles.

    For generation the FIXED atoms supply the held bulk; the MASTER atoms are
    placeholders whose coordinates are diffused. ``from_file`` reads roles from a
    ``.surface.json`` sidecar, an ase ``surface_role``/``surface`` array, or (fallback)
    by z-ordering the lowest ``n_fixed`` atoms.
    """

    atomic_numbers: np.ndarray
    frac_coords: np.ndarray
    cell: np.ndarray
    roles: np.ndarray
    source: Path | None = None

    def __post_init__(self) -> None:
        n = len(self.atomic_numbers)
        if self.frac_coords.shape != (n, 3) or self.cell.shape != (3, 3):
            raise ValueError("invalid coordinate or cell shape")
        if self.roles.shape != (n,):
            raise ValueError("roles must contain one value per atom")
        if not (self.roles == int(SurfaceRole.FIXED)).any():
            raise ValueError("template has no FIXED (bulk) atoms")

    @property
    def fixed_indices(self) -> np.ndarray:
        return np.flatnonzero(self.roles == int(SurfaceRole.FIXED))

    @property
    def master_indices(self) -> np.ndarray:
        return np.flatnonzero(self.roles == int(SurfaceRole.MASTER))

    @classmethod
    def from_file(cls, path, metadata_path=None, n_fixed: int = 45) -> "SurfaceTemplate":
        path = Path(path)
        atoms = ase.io.read(path, index=0)
        n = len(atoms)
        metadata: dict = {}
        candidates = []
        if metadata_path is not None:
            candidates.append(Path(metadata_path))
        candidates += [Path(f"{path}.surface.json"), path.with_suffix(".surface.json")]
        for candidate in candidates:
            if candidate.exists():
                metadata = json.loads(candidate.read_text())
                break
        frac = np.asarray(atoms.get_scaled_positions(wrap=True), dtype=np.float64)
        cell = np.asarray(atoms.cell.array, dtype=np.float64)
        if "roles" in metadata:
            roles = _normalise_roles(np.asarray(metadata["roles"]), n)
        elif "surface_role" in atoms.arrays:
            roles = _normalise_roles(np.asarray(atoms.arrays["surface_role"]), n)
        elif "surface" in atoms.arrays:
            roles = _normalise_roles(np.asarray(atoms.arrays["surface"]), n)
        else:
            roles = _roles_from_z(frac, cell, n_fixed)
        return cls(
            atomic_numbers=np.asarray(atoms.numbers, dtype=np.int64),
            frac_coords=frac,
            cell=cell,
            roles=roles,
            source=path,
        )

    def to_chemgraph(self) -> ChemGraph:
        n = len(self.atomic_numbers)
        return ChemGraph(
            pos=torch.as_tensor(self.frac_coords, dtype=torch.float32),
            cell=torch.as_tensor(self.cell, dtype=torch.float32).unsqueeze(0),
            atomic_numbers=torch.as_tensor(self.atomic_numbers, dtype=torch.long),
            num_atoms=torch.tensor(n),
            num_nodes=n,
            surface_role=torch.as_tensor(self.roles, dtype=torch.long),
        )

    def metadata(self) -> dict:
        return {"roles": self.roles.tolist()}


class SurfaceProjector:
    """Project a uniform-size batch onto the bulk-fixed surface manifold each step.

    FIXED (bulk) atoms -> template coords; cell -> template cell; all atoms -> one
    element. MASTER (surface) atoms are left untouched (freely diffused). Used as the
    sampler's ``state_projector`` during generation; every graph in the batch shares
    this single template (same atom count), as generation collates one template into
    ``num_samples`` copies.
    """

    def __init__(
        self,
        template: SurfaceTemplate,
        tolerance_angstrom: float = 1e-4,
        force_atomic_number: int = PT_ATOMIC_NUMBER,
        clamp_master: bool = True,
        master_band: tuple[float, float] | None = None,
        surface_margin_angstrom: float = 1.5,
    ):
        self.template = template
        self.tolerance_angstrom = tolerance_angstrom
        self.force_atomic_number = force_atomic_number
        # Confine the freely generated MASTER (surface) atoms' fractional z to an upper-surface band so
        # they cannot settle on the held bulk's periodic *lower* face (up/down degeneracy: the retained
        # FIXED bulk exposes both faces to one connected vacuum, and local GemNet scores a bottom-face
        # master as a valid surface). Generation-only; training data is single-sided and 100/110/111
        # have different c, so a single frac band would distort training. None => disabled (debug/legacy).
        self.master_band: tuple[float, float] | None = None
        if clamp_master:
            # frac-z clamp == cart-z clamp only for an untilted cell (need a_z=b_z=0). All Pt slab
            # templates are untilted; guard defensively whenever the band is used.
            if abs(float(template.cell[0, 2])) > 1e-6 or abs(float(template.cell[1, 2])) > 1e-6:
                raise ValueError(
                    "master z-clamp requires an untilted cell (cell[0,2]==cell[1,2]==0); got "
                    f"a_z={float(template.cell[0, 2]):.3g}, b_z={float(template.cell[1, 2]):.3g}"
                )
            if master_band is not None:
                lo, hi = float(master_band[0]), float(master_band[1])
            else:
                c22 = float(template.cell[2, 2])
                lo = float(template.frac_coords[template.fixed_indices, 2].max())  # held-bulk top
                hi = (
                    float(template.frac_coords[template.master_indices, 2].max())
                    + surface_margin_angstrom / c22  # clean surface top + cartesian margin
                )
            if not (0.0 <= lo < hi <= 1.0):
                raise ValueError(f"invalid master band (need 0<=lo<hi<=1): lo={lo:.4f}, hi={hi:.4f}")
            self.master_band = (lo, hi)

    def masks(self, batch: ChemGraph) -> dict[str, torch.Tensor]:
        repeats = batch.get_batch_size()
        device = batch.pos.device
        roles = torch.as_tensor(self.template.roles, device=device)
        keep = (roles == int(SurfaceRole.FIXED)).to(batch.pos.dtype)
        return {
            "pos": keep.repeat(repeats).unsqueeze(-1),
            "cell": torch.ones_like(batch.cell),
            # atomic_numbers stay fully diffused (long dtype); __call__ re-forces the element
            # every step, so nothing is inpaint-fixed here. generate_surface drops this key from
            # the mask (a long tensor would break _sample_prior's lerp_). It is all-zeros anyway.
            "atomic_numbers": torch.zeros_like(batch.atomic_numbers, dtype=torch.float32),
        }

    def __call__(self, batch: ChemGraph) -> ChemGraph:
        n = len(self.template.atomic_numbers)
        if batch.pos.shape[0] % n:
            raise ValueError("batch atom count is not a multiple of template atom count")
        repeats = batch.pos.shape[0] // n
        pos = batch.pos.reshape(repeats, n, 3).clone()
        ref = torch.as_tensor(self.template.frac_coords, dtype=pos.dtype, device=pos.device)
        fixed = torch.as_tensor(self.template.fixed_indices, device=pos.device)
        pos[:, fixed] = ref[fixed]  # hold bulk at the clean template coordinates
        pos[..., :2] %= 1.0
        # Confine MASTER surface atoms to the upper-surface band (kill bottom-face attachment).
        # z is already wrapped into [0,1) and the band is interior, so clamp is idempotent (no re-wrap).
        if self.master_band is not None:
            master_atoms = torch.as_tensor(self.template.master_indices, device=pos.device)
            lo, hi = self.master_band
            pos[:, master_atoms, 2] = pos[:, master_atoms, 2].clamp(lo, hi)
        cell = (
            torch.as_tensor(self.template.cell, dtype=batch.cell.dtype, device=batch.cell.device)
            .unsqueeze(0)
            .repeat(repeats, 1, 1)
        )
        numbers = torch.full_like(batch.atomic_numbers, int(self.force_atomic_number))
        return batch.replace(pos=pos.reshape(-1, 3), cell=cell, atomic_numbers=numbers)

    def assert_invariants(self, batch: ChemGraph) -> None:
        projected = self(batch)
        n = len(self.template.atomic_numbers)
        repeats = batch.pos.shape[0] // n
        cell = batch.cell.reshape(repeats, 3, 3)
        pos = batch.pos.reshape(repeats, n, 3)
        expected = projected.pos.reshape(repeats, n, 3)
        # minimum-image fractional difference (a site at 0.999 vs 0.000 is the same point).
        frac_delta = pos - expected
        frac_delta[..., :2] = (frac_delta[..., :2] + 0.5) % 1.0 - 0.5
        cart_delta = torch.einsum("bni,bij->bnj", frac_delta, cell)
        cart_error = torch.linalg.norm(cart_delta, dim=-1).max().item()
        cell_error = (batch.cell - projected.cell).abs().max().item()
        if cart_error > self.tolerance_angstrom or cell_error > self.tolerance_angstrom:
            raise AssertionError(
                f"surface constraint violation: coord={cart_error:.3g} A, cell={cell_error:.3g} A"
            )
        if not torch.equal(batch.atomic_numbers, projected.atomic_numbers):
            raise AssertionError("atomic numbers changed during surface sampling")
        if self.master_band is not None:
            lo, hi = self.master_band
            master = torch.as_tensor(self.template.master_indices, device=projected.pos.device)
            mz = projected.pos.reshape(repeats, n, 3)[:, master, 2]
            if mz.min().item() < lo - 1e-6 or mz.max().item() > hi + 1e-6:
                raise AssertionError(f"master z out of band [{lo:.4f},{hi:.4f}]")
