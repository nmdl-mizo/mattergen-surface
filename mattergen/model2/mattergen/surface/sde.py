"""Position SDE for surface inpainting with z non-periodic.

x,y (in-plane) use the standard wrapped-VE behaviour (remainder mod wrapping_boundary);
z (surface normal, vacuum) is left unwrapped so the score net learns a standard Gaussian
denoising target in z rather than a wrapped-normal one.
"""

from __future__ import annotations

import torch

from mattergen.common.diffusion.corruption import NumAtomsVarianceAdjustedWrappedVESDE


class SurfaceWrappedVESDE(NumAtomsVarianceAdjustedWrappedVESDE):
    """NumAtomsVarianceAdjustedWrappedVESDE with selective per-dimension wrapping.

    Overrides ``wrap()`` so that only dimensions marked as periodic in
    ``periodic_dims`` are wrapped via ``remainder``.  All other call sites
    (``sample_marginal``, ``prior_sampling``, predictors, correctors) delegate
    to ``wrap()`` and therefore inherit the selective behaviour automatically.

    The ``periodic_dims`` attribute is also read by ``wrapped_normal_loss`` to
    build the appropriate wrapping-boundary matrix (zero rows for non-periodic
    dimensions), ensuring the loss target degenerates to the standard Gaussian
    score along those axes.
    """

    def __init__(
        self,
        wrapping_boundary: float | torch.Tensor = 1.0,
        sigma_min: float = 0.01,
        sigma_max: float = 5.0,
        limit_info_key: str = "num_atoms",
        periodic_dims: tuple[bool, ...] = (True, True, False),
    ):
        super().__init__(
            wrapping_boundary=wrapping_boundary,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            limit_info_key=limit_info_key,
        )
        self.periodic_dims = tuple(periodic_dims)

    def wrap(self, x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        for dim, is_periodic in enumerate(self.periodic_dims):
            if is_periodic and dim < x.shape[-1]:
                out[..., dim] = torch.remainder(out[..., dim], self.wrapping_boundary)
        return out
