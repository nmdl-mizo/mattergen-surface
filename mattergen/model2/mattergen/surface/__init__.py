"""Bulk-fixed Pt-surface inpainting (simplified from ``mattergen.gb``).

Bulk atoms (role FIXED) are held at their clean template coordinates throughout
diffusion; only surface atoms (role MASTER) are freely generated. No SLAVE symmetry
(single-sided defect surface), no rigid-t / stage-2 reconstruction, no cell diffusion.
"""

from mattergen.surface.constraints import (
    PT_ATOMIC_NUMBER,
    SurfaceProjector,
    SurfaceRole,
    SurfaceTemplate,
)
from mattergen.surface.sde import SurfaceWrappedVESDE

__all__ = [
    "PT_ATOMIC_NUMBER",
    "SurfaceProjector",
    "SurfaceRole",
    "SurfaceTemplate",
    "SurfaceWrappedVESDE",
]
