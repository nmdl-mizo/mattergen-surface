"""Training module for bulk-fixed Pt-surface inpainting.

Mirrors ``mattergen/gb/diffusion.py`` but for single-sided surfaces and far simpler:
the position loss is applied only to MASTER (surface) atoms, and the forward corruption
re-pins the FIXED (bulk) atoms to their clean coordinates so the score net trains on the
same bulk-fixed manifold the generation projector enforces. There is no SLAVE
reconstruction, no rigid-t, and no cell / atom-type corruption -- so the GB per-graph
loop collapses to a single per-node ``torch.where``, which is also variable-atom-count
safe (FIXED 45 + MASTER 16-20 = 61-65, mixed within a batch).
"""

from __future__ import annotations

import torch

from mattergen.diffusion.diffusion_module import DiffusionModule
from mattergen.surface.constraints import SurfaceRole


class SurfaceInpaintingDiffusionModule(DiffusionModule):
    """Pos-only diffusion with the loss restricted to MASTER sites and FIXED bulk re-pinned.

    Stage-1 surface checkpoints corrupt/score ``pos`` only; the cell and atom types are held
    by the generation projector (``SurfaceProjector``) and are not corrupted here. After the
    base corruption the FIXED (bulk) atoms are reset to the clean ``batch.pos``, so the model
    only ever sees / predicts the freely diffused surface region.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        corrupted = set(self.corruption.corrupted_fields)
        # MaterialsLoss.model_targets always declares {pos, cell}; the actually-scored fields
        # (respecting include_cell / include_atomic_numbers) live in fields_to_score.
        scored = set(getattr(self.loss_fn, "fields_to_score", self.loss_fn.model_targets))
        allowed = {"pos"}
        if corrupted != allowed or not scored <= allowed:
            raise ValueError(
                "surface inpainting requires pos-only corruption/scoring; got "
                f"corruptions={sorted(corrupted)}, scored_fields={sorted(scored)}"
            )

    def calc_loss(self, batch, node_is_unmasked=None):
        if "surface_role" not in batch:
            raise ValueError("surface training batches must contain the surface_role site property")
        master_mask = (batch.surface_role == int(SurfaceRole.MASTER)).long()
        return super().calc_loss(batch, node_is_unmasked=master_mask)

    def _corrupt_batch(self, batch):
        if "surface_role" not in batch:
            raise ValueError("surface training batches must contain the surface_role site property")
        noisy, t = super()._corrupt_batch(batch)
        # Re-pin FIXED (bulk) atoms to their clean coordinates. Per-node mask -> no fixed-size
        # reshape, so a batch may mix 61..65-atom graphs. The clean target is ``batch.pos``:
        # in the nfix45 dataset every structure's bulk bottom-45 already sits at the clean
        # reference, exactly the held bulk the generation projector enforces.
        fixed = (batch.surface_role == int(SurfaceRole.FIXED)).unsqueeze(-1)
        noisy_pos = torch.where(fixed, batch.pos, noisy.pos)
        return noisy.replace(pos=noisy_pos), t
