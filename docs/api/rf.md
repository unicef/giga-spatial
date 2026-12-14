# RF link analysis

`gigaspatial.processing.rf` provides point-to-point radio propagation models and link-budget analysis. Pure-NumPy ITU-R P.525, P.526-15, P.838, and P.530 models run offline with no extra dependencies. Optional ITU-R P.676 gaseous attenuation, P.837 rainfall rate, and P.453 1% refractivity gradient lookups use `itur` via `pip install "giga-spatial[rf]"`.

All public functions, configs, and results standardize on `frequency_mhz`. The subpackage loads lazily and is not re-exported from top-level `gigaspatial`. See [RF link analysis concepts](../concepts/rf-link-analysis.md) for how the models work and how they were validated, [ADR 0015](../adr/0015-rf-link-analysis-architecture.md) for the architecture, and [Processing](processing.md#elevation-and-line-of-sight-analysis) for `LOSAnalyzer` and `SRTMManager`.

```python
from gigaspatial.processing.rf import (
    LinkBudgetAnalyzer,
    LinkBudgetConfig,
    LinkBudgetResult,
    RadioConfig,
    delta_bullington_diffraction,
    free_space_path_loss,
)
```

## Link budget analyzer

`LinkBudgetAnalyzer` composes `LOSAnalyzer` to evaluate single point-to-point links (`analyze`, `analyze_profile`), tables of origin-to-target pairs (`analyze_pairs`), point sets (`analyze_point_sets`), and candidate microwave bridges in [`ConnectionPlanner`](network.md#connection-planning) (`as_bridge_filter`).

::: gigaspatial.processing.rf.link_budget.LinkBudgetAnalyzer
    options:
      show_source: false
      members:
        - from_los_analyzer
        - from_manager
        - analyze
        - analyze_profile
        - analyze_pairs
        - analyze_point_sets
        - as_bridge_filter

::: gigaspatial.processing.rf.link_budget.RadioConfig
    options:
      show_source: false
      members: false

::: gigaspatial.processing.rf.link_budget.LinkBudgetConfig
    options:
      show_source: false
      members: false

::: gigaspatial.processing.rf.link_budget.LinkBudgetResult
    options:
      show_source: false
      members:
        - summary

## Propagation primitives

Pure-NumPy ITU-R P.525 free-space path loss, P.526-15 diffraction, P.838 specific rain attenuation, and P.530 rain and multipath outage functions.

::: gigaspatial.processing.rf.free_space.free_space_path_loss
    options:
      show_source: false

::: gigaspatial.processing.rf.diffraction.knife_edge_loss
    options:
      show_source: false

::: gigaspatial.processing.rf.diffraction.single_knife_edge_diffraction
    options:
      show_source: false

::: gigaspatial.processing.rf.diffraction.delta_bullington_diffraction
    options:
      show_source: false

::: gigaspatial.processing.rf.rain.rain_specific_attenuation_coefficients
    options:
      show_source: false

::: gigaspatial.processing.rf.rain.rain_specific_attenuation
    options:
      show_source: false

::: gigaspatial.processing.rf.rain.rain_attenuation_001
    options:
      show_source: false

::: gigaspatial.processing.rf.rain.rain_outage_probability
    options:
      show_source: false

::: gigaspatial.processing.rf.multipath.multipath_outage_probability
    options:
      show_source: false

## Atmospheric lookups

Optional `itur` wrappers and tri-state resolvers (`include_gas` and `include_rain` accept `None`, `True`, or `False`).

::: gigaspatial.processing.rf.atmosphere.gaseous_attenuation
    options:
      show_source: false

::: gigaspatial.processing.rf.atmosphere.rainfall_rate_001
    options:
      show_source: false

::: gigaspatial.processing.rf.atmosphere.refractivity_gradient_1pct
    options:
      show_source: false

::: gigaspatial.processing.rf.atmosphere.resolve_gaseous_attenuation
    options:
      show_source: false

::: gigaspatial.processing.rf.atmosphere.resolve_rain_outage
    options:
      show_source: false

::: gigaspatial.processing.rf.atmosphere.GasAttenuationResult
    options:
      show_source: false
      members: false

::: gigaspatial.processing.rf.atmosphere.RainOutageResult
    options:
      show_source: false
      members: false
