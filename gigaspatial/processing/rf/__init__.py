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
        "gigaspatial.processing.rf.rain": [
            "rain_specific_attenuation_coefficients",
            "rain_specific_attenuation",
            "rain_attenuation_001",
            "rain_outage_probability",
        ],
        "gigaspatial.processing.rf.multipath": [
            "multipath_outage_probability",
        ],
        "gigaspatial.processing.rf.atmosphere": [
            "GasAttenuationResult",
            "RainOutageResult",
            "gaseous_attenuation",
            "rainfall_rate_001",
            "refractivity_gradient_1pct",
            "resolve_gaseous_attenuation",
            "resolve_rain_outage",
        ],
        "gigaspatial.processing.rf.link_budget": [
            "RadioConfig",
            "LinkBudgetConfig",
            "LinkBudgetResult",
            "LinkBudgetAnalyzer",
        ],
        "gigaspatial.processing.rf.p1812": [
            "P1812Result",
            "p1812_path_loss",
        ],
        "gigaspatial.processing.rf.clutter": [
            "ClutterSample",
            "ClutterSource",
            "GlobalStackClutterSource",
            "RasterClutterSource",
            "CallableClutterSource",
        ],
        "gigaspatial.processing.rf.profile": [
            "PathProfileBuilder",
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
    from gigaspatial.processing.rf.rain import (
        rain_specific_attenuation_coefficients,
        rain_specific_attenuation,
        rain_attenuation_001,
        rain_outage_probability,
    )
    from gigaspatial.processing.rf.multipath import (
        multipath_outage_probability,
    )
    from gigaspatial.processing.rf.atmosphere import (
        GasAttenuationResult,
        RainOutageResult,
        gaseous_attenuation,
        rainfall_rate_001,
        refractivity_gradient_1pct,
        resolve_gaseous_attenuation,
        resolve_rain_outage,
    )
    from gigaspatial.processing.rf.link_budget import (
        RadioConfig,
        LinkBudgetConfig,
        LinkBudgetResult,
        LinkBudgetAnalyzer,
    )
    from gigaspatial.processing.rf.p1812 import (
        P1812Result,
        p1812_path_loss,
    )
    from gigaspatial.processing.rf.clutter import (
        ClutterSample,
        ClutterSource,
        GlobalStackClutterSource,
        RasterClutterSource,
        CallableClutterSource,
    )
    from gigaspatial.processing.rf.profile import PathProfileBuilder
