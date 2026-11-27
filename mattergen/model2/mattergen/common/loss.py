# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from functools import partial
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn.functional as F
from torch_scatter import scatter_mean

from mattergen.diffusion.corruption.multi_corruption import MultiCorruption
from mattergen.diffusion.losses import SummedFieldLoss, denoising_score_matching
from mattergen.diffusion.model_target import ModelTarget
from mattergen.diffusion.training.field_loss import FieldLoss, d3pm_loss
from mattergen.diffusion.wrapped.wrapped_normal_loss import wrapped_normal_loss


class MaterialsLoss(SummedFieldLoss):
    def __init__(
        self,
        reduce: Literal["sum", "mean"] = "mean",
        d3pm_hybrid_lambda: float = 0.0,
        include_pos: bool = True,
        include_cell: bool = True,
        include_atomic_numbers: bool = True,
        weights: Optional[Dict[str, float]] = None,
        pooled_ce_weight: float = 0.0,
        pooled_ce_t_frac: float = 0.05,
    ):
        model_targets = {"pos": ModelTarget.score_times_std, "cell": ModelTarget.score_times_std}
        self.fields_to_score = []
        self.categorical_fields = []
        loss_fns: Dict[str, FieldLoss] = {}
        if include_pos:
            self.fields_to_score.append("pos")
            loss_fns["pos"] = partial(
                wrapped_normal_loss,
                reduce=reduce,
                model_target=model_targets["pos"],
            )
        if include_cell:
            self.fields_to_score.append("cell")
            loss_fns["cell"] = partial(
                denoising_score_matching,
                reduce=reduce,
                model_target=model_targets["cell"],
            )
        if include_atomic_numbers:
            model_targets["atomic_numbers"] = ModelTarget.logits
            self.fields_to_score.append("atomic_numbers")
            self.categorical_fields.append("atomic_numbers")
            loss_fns["atomic_numbers"] = partial(
                d3pm_loss,
                reduce=reduce,
                d3pm_hybrid_lambda=d3pm_hybrid_lambda,
            )
        self.reduce = reduce
        self.d3pm_hybrid_lambda = d3pm_hybrid_lambda
        self.pooled_ce_weight = pooled_ce_weight
        self.pooled_ce_t_frac = pooled_ce_t_frac
        super().__init__(
            loss_fns=loss_fns,
            weights=weights,
            model_targets=model_targets,
        )

    def __call__(
        self,
        *,
        multi_corruption: MultiCorruption,
        batch,
        noisy_batch,
        score_model_output,
        t: torch.Tensor,
        node_is_unmasked=None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss, metrics = super().__call__(
            multi_corruption=multi_corruption,
            batch=batch,
            noisy_batch=noisy_batch,
            score_model_output=score_model_output,
            t=t,
            node_is_unmasked=node_is_unmasked,
        )

        if self.pooled_ce_weight > 0 and "atomic_numbers" in self.loss_fns:
            pooled_ce = self._compute_pooled_ce(batch, score_model_output, t)
            loss = loss + self.pooled_ce_weight * pooled_ce
            metrics["pooled_ce"] = pooled_ce.detach()

        return loss, metrics

    def _compute_pooled_ce(self, batch, score_model_output, t: torch.Tensor) -> torch.Tensor:
        logits = score_model_output["atomic_numbers"]
        batch_idx = batch.get_batch_idx("atomic_numbers")
        n_graphs = batch.get_batch_size()

        pooled_logits = scatter_mean(logits, batch_idx, dim=0, dim_size=n_graphs)
        log_probs = F.log_softmax(pooled_logits, dim=-1)

        gt_z = batch["atomic_numbers"]  # (n_atoms_total,) 1-based Z
        # Vectorized first-atom-per-graph: batch_idx is sorted, so diff detects boundaries
        boundaries = torch.cat([
            batch_idx.new_zeros(1),
            (batch_idx[1:] != batch_idx[:-1]).nonzero(as_tuple=True)[0] + 1,
        ])
        z_true_0based = gt_z[boundaries[:n_graphs]].long() - 1

        ce = -log_probs[torch.arange(n_graphs, device=log_probs.device), z_true_0based]

        t_mask = (t >= 1.0 - self.pooled_ce_t_frac).float()
        n_active = t_mask.sum().clamp(min=1.0)
        return (ce * t_mask).sum() / n_active
