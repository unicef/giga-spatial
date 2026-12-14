# RF link analysis

`gigaspatial.processing.rf` provides point-to-point radio propagation models and link-budget analysis. Pure-NumPy ITU-R P.525, P.526-15, P.838, P.530, and P.1812-8 models run offline with no extra dependencies. Optional ITU-R P.676 gaseous attenuation, P.837 rainfall rate, and P.453 refractivity gradient lookups use `itur` via `pip install "giga-spatial[rf]"`.

All public functions, configs, and results standardize on `frequency_mhz`. The subpackage loads lazily and is not re-exported from top-level `gigaspatial`. See [RF link analysis concepts](../concepts/rf-link-analysis.md) for how the models work and how they were validated, [ADR 0015](../adr/0015-rf-link-analysis-architecture.md) and [ADR 0016](../adr/0016-rf-p1812-clutter-and-viewshed.md) for the architecture, and [Processing](processing.md#elevation-and-line-of-sight-analysis) for `LOSAnalyzer` and `SRTMManager`.

```python
from gigaspatial.processing.rf import (
    CallableClutterSource,
    ClutterSample,
    ClutterSource,
    LinkBudgetAnalyzer,
    LinkBudgetConfig,
    LinkBudgetResult,
    P1812Result,
    PathProfileBuilder,
    RadioConfig,
    RasterClutterSource,
    delta_bullington_diffraction,
    free_space_path_loss,
    p1812_path_loss,
)
```

## Link budget analyzer

`LinkBudgetAnalyzer` composes `LOSAnalyzer` to evaluate single point-to-point links (`analyze`, `analyze_profile`), tables of origin-to-target pairs (`analyze_pairs`), point sets (`analyze_point_sets`), and candidate microwave bridges in [`ConnectionPlanner`](network.md#connection-planning) (`as_bridge_filter`).

`LinkBudgetConfig` defaults to `propagation_model="itu_p526"` and accepts `propagation_model="p1812"` with `p1812_time_pct` (`[1.0, 50.0]`, default `50.0`), `p1812_location_pct` (`(0.0, 100.0)`, default `50.0`), and `p1812_sigma_location_db` (`>= 0.0`, default `0.0`). Under `"p1812"`:

- Clear-air `path_loss_db` equals `p1812_result.basic_transmission_loss_db + (gas_loss_db or 0.0)`. Because P.1812 combines diffraction, ducting, troposcatter, focusing, and location variability nonlinearly, `fspl_db + diffraction_loss_db + (gas_loss_db or 0.0) != path_loss_db`.
- `LinkBudgetResult.p1812_result` holds the frozen `P1812Result` (`None` under `"itu_p526"`), P.530 multipath and rain outage accounting stay unchanged, and a `"clear"` verdict requires median diffraction `p1812_result.ld50_db <= 0.5` dB regardless of `p1812_time_pct`.
- `analyze`, `analyze_pairs`, `analyze_point_sets`, and `as_bridge_filter` default to `spacing_m=30.0` under `"p1812"` when `num_points` is omitted (matching ITU-R P.1812-8 Section 3.2.1), while `"itu_p526"` keeps its `num_points=200` default.
- Pass custom clutter via `clutter` on `LinkBudgetAnalyzer` or `PathProfileBuilder` using a `ClutterSource`, a `TifProcessor` or GeoTIFF path (continuous meters, or categorical codes with `class_heights`), or a callable `(lats, lons) -> clutter_heights_m`. Omitting clutter at `>= 3000.0` MHz emits one `UserWarning` per link evaluation (a GigaSpatial heuristic, not an ITU-R P.1812-8 rule) and sets `clutter_source="none"` and `clutter_skipped=True` in `metadata` alongside `ignored_endpoint_clutter_m`, `zone_source`, `dct_km`, `dcr_km`, and `dn_source`.
- `analyze_pairs` and `analyze_point_sets` accept `on_error="raise"` (default, keeping the existing schema and `"clear"`, `"marginal"`, `"blocked"` statuses) or `on_error="row"` (recording per-profile `ValueError`s as `status="error"` rows with an `error` column and `NaN` numeric metrics). `as_bridge_filter` raises `ValueError` if any candidate link fails or produces an error row.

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

## ITU-R P.1812-8 path loss

`p1812_path_loss` evaluates Recommendation ITU-R P.1812-8 path-specific basic transmission loss and field strength on 1D NumPy arrays and returns a frozen `P1812Result` (including median diffraction loss `ld50_db`).

### Parameter bounds

- `distances_km`: strictly increasing 1D array starting at `0.0` with at least 5 points.
- `frequency_mhz`: `[30.0, 6000.0]` MHz.
- `tx_height_m`, `rx_height_m`: `[1.0, 3000.0]` m AGL.
- `tx_lat`, `rx_lat`: `[-80.0, 80.0]` degrees; `tx_lon`, `rx_lon`: `[-180.0, 180.0]` degrees.
- `time_pct`: `[1.0, 50.0]` %.
- `location_pct`: `(0.0, 100.0)` % open interval. This extends Recommendation ITU-R P.1812-8 Table 1's 1% to 99% range to match upstream `Py1812`.
- `sigma_location_db`: `>= 0.0` dB.
- `polarization`: `"H"` or `"V"`.
- `dn`: `(0.0, 157.0)` N-units/km when given explicitly.

### Defaults and caveats

- `zone=None` treats every sample as inland (`4`) with `dct_km = 500.0` km and `dcr_km = 500.0` km. Under ITU-R P.1812-8 Section 3.3, that inland default does not capture coastal or over-sea ducting; pass explicit `zone` (`1` sea, `3` coastal land, `4` inland), `dct_km`, and `dcr_km` for coastal or maritime links. Any endpoint with `zone == 1` sets its coastal distance to `0.0` km automatically.
- `clutter_heights_m=None` adds no clutter. When supplied, representative clutter heights apply to interior samples `1` through `n - 2` only; endpoints `0` and `-1` remain at surface height `h` per ITU-R P.1812-8 Section 3.2.1.
- `dn=None` resolves at the great-circle path midpoint via optional `itur` ITU-R P.453 `DN1(mid_lat, mid_lon, 50)` (negated) or a climate-zone median fallback (`27` to `55` N-units/km). `n0=None` defaults to `325.0` N-units. No ITU digital map files are bundled.

### Warnings

- Calling `p1812_path_loss` with `frequency_mhz >= 3000.0` and `clutter_heights_m=None` emits a `UserWarning`. This 3 GHz threshold is a GigaSpatial heuristic based on Step 2a UK Ofcom uncluttered-SRTM validation, not an ITU-R P.1812-8 rule. Calls below `3000.0` MHz and calls passing any explicit `clutter_heights_m` array (including zeros) stay silent.
- Calling `p1812_path_loss` with `distances_km[-1] < 0.25` km emits a `UserWarning` because Recommendation ITU-R P.1812-8 Table 1 sets 0.25 km as the lower path-length bound.

::: gigaspatial.processing.rf.p1812.p1812_path_loss
    options:
      show_source: false

::: gigaspatial.processing.rf.p1812.P1812Result
    options:
      show_source: false
      members: false

## Path profile builder and custom clutter

`PathProfileBuilder` composes `SRTMManager` with an optional `ClutterSource` inside `gigaspatial.processing.rf`, keeping `gigaspatial.processing.elevation` free of clutter handlers. SRTM 30 m is a C-band radar surface model (not bare-earth terrain); `PathProfileBuilder` keeps sampled SRTM surface-model elevation untouched in `elevation` (used as `h` in P.1812), defaults to `spacing_m=30.0` and `interpolate_voids=True` (`max_void_gap=10`), warns if `spacing_m < 30.0` is requested with clutter (citing ITU-R P.1812-8 Section 3.2.1), sets `clutter_height_m` to `0.0` at endpoints `0` and `-1`, attaches nullable `Int64` `land_cover_class` at every sample when a categorical raster is sampled, and records `ignored_endpoint_clutter_m`, `zone_source`, `dct_km`, and `dcr_km` in `profile.attrs`.

::: gigaspatial.processing.rf.profile.PathProfileBuilder
    options:
      show_source: false
      members:
        - from_manager
        - build

::: gigaspatial.processing.rf.clutter.ClutterSource
    options:
      show_source: false
      members:
        - source_name
        - sample

::: gigaspatial.processing.rf.clutter.RasterClutterSource
    options:
      show_source: false
      members:
        - source_name
        - sample

::: gigaspatial.processing.rf.clutter.CallableClutterSource
    options:
      show_source: false
      members:
        - source_name
        - sample

::: gigaspatial.processing.rf.clutter.ClutterSample
    options:
      show_source: false
      members: false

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
