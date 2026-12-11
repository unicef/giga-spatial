from typing import TYPE_CHECKING

from gigaspatial._lazy import attach

__getattr__, __dir__, __all__ = attach(
    __name__,
    {
        "gigaspatial.processing.rf.free_space": ["free_space_path_loss"],
        "gigaspatial.processing.rf.diffraction": [
            "knife_edge_loss",
            "single_knife_edge_diffraction",
            "delta_bullington_diffraction",
        ],
    },
)

if TYPE_CHECKING:
    from gigaspatial.processing.rf.free_space import free_space_path_loss
    from gigaspatial.processing.rf.diffraction import (
        knife_edge_loss,
        single_knife_edge_diffraction,
        delta_bullington_diffraction,
    )
