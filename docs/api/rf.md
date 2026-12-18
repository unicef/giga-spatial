# RF link analysis

`gigaspatial.processing.rf` provides point-to-point radio propagation models and link-budget analysis. Pure-NumPy ITU-R P.525, P.526-15, P.838, P.530, and P.1812-8 models run offline with no extra dependencies. Optional ITU-R P.676 gaseous attenuation, P.837 rainfall rate, and P.453 refractivity gradient lookups use `itur` via `pip install "giga-spatial[rf]"`.

All public functions, configs, and results standardize on `frequency_mhz`. The subpackage loads lazily and is not re-exported from top-level `gigaspatial`. See [Terrain and RF concepts](../concepts/terrain-and-rf/index.md) for how the models work and how they were validated, [ADR 0015](../adr/0015-rf-link-analysis-architecture.md) and [ADR 0016](../adr/0016-rf-p1812-clutter-and-viewshed.md) for the architecture, and [Processing](processing.md#elevation-and-line-of-sight-analysis) for `LOSAnalyzer` and `SRTMManager`.

```python
from gigaspatial.processing.rf import (
    CallableClutterSource,
    ClutterSample,
    ClutterSource,
    GlobalStackClutterSource,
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
- With SRTM (a surface model), the recommended setup is `clutter=None` (`R = 0`). Supply clutter only when `h` is bare-earth terrain (for example via an offline profile with a `clutter_height_m` column, a custom `ClutterSource`, a `TifProcessor` or GeoTIFF path with optional `class_heights`, a callable `(lats, lons) -> clutter_heights_m`, or the experimental `clutter="global_stack"` / `GlobalStackClutterSource`). Passing `clutter="default"` raises `ValueError`. Omitting clutter at `>= 3000.0` MHz emits one `UserWarning` per link evaluation (a GigaSpatial heuristic, not an ITU-R P.1812-8 rule) noting that clutter applies only to bare-earth `h` and that `R = 0` is recommended with SRTM, and sets `clutter_source="none"` and `clutter_skipped=True`. Passing an explicit zero `clutter_height_m` column silences that warning. When clutter is supplied, `metadata` records `clutter_skipped=False`, `clutter_source`, `ignored_endpoint_clutter_m`, `zone_source`, `dct_km`, `dcr_km`, `dn_source`, and (for `GlobalStackClutterSource`) `clutter_stack`.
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

- Calling `p1812_path_loss` with `frequency_mhz >= 3000.0` and `clutter_heights_m=None` emits a `UserWarning` (a GigaSpatial heuristic, not an ITU-R P.1812-8 rule) noting that clutter should be supplied only when `h` is bare-earth terrain and that `R = 0` is recommended with SRTM. Calls below `3000.0` MHz and calls passing any explicit `clutter_heights_m` array (including zeros) stay silent.
- Calling `p1812_path_loss` with `distances_km[-1] < 0.25` km emits a `UserWarning` because Recommendation ITU-R P.1812-8 Table 1 sets 0.25 km as the lower path-length bound.

::: gigaspatial.processing.rf.p1812.p1812_path_loss
    options:
      show_source: false

::: gigaspatial.processing.rf.p1812.P1812Result
    options:
      show_source: false
      members: false

## Path profile builder and clutter sources

`PathProfileBuilder` composes `SRTMManager` with an optional `ClutterSource` inside `gigaspatial.processing.rf`, keeping `gigaspatial.processing.elevation` free of clutter handlers. SRTM 30 m is a C-band radar surface model, not bare-earth terrain; `PathProfileBuilder` leaves sampled SRTM surface-model elevation untouched in `elevation` (used as `h` in P.1812). With SRTM, use `clutter=None` (`R = 0`). Profiles default to `spacing_m=30.0` and `interpolate_voids=True` (`max_void_gap=10`), and warn if `spacing_m < 30.0` is requested with clutter (citing ITU-R P.1812-8 Section 3.2.1). `clutter_height_m` is set to `0.0` at endpoints `0` and `-1`, nullable `Int64` `land_cover_class` is attached at every sample for categorical sources, and `profile.attrs` records `ignored_endpoint_clutter_m`, `zone_source`, `dct_km`, `dcr_km`, and (for `GlobalStackClutterSource`) `clutter_stack`.

### Experimental global clutter stack

With SRTM, use `clutter=None` (`R = 0`), which is the recommended setup. Recommendation ITU-R P.1812-8 states: *"It is important to note that diffraction loss may be over-estimated if the terrain heights $h_i$ include natural or man-made structures on top of the terrain."* Following that guidance and [Py1812 #12](https://github.com/eeveetza/Py1812/issues/12), supply clutter only when `h` is bare-earth terrain (for example FABDEM), or use SRTM as terrain plus clutter with `R = 0`. GigaSpatial currently ships no permissively licensed bare-earth DEM.

Passing `clutter="global_stack"` to `PathProfileBuilder` or `LinkBudgetAnalyzer` (or instantiating `GlobalStackClutterSource` directly) builds an experimental three-layer stack intended only for bare-earth `h`. Constructing `GlobalStackClutterSource` emits a `UserWarning` once per process noting that it is experimental, requires bare-earth `h`, and biased loss by about +13 dB on SRTM in the UK Ofcom benchmark. Passing `clutter="default"` raises `ValueError`.

`GlobalStackClutterSource` combines three global, no-login, CC BY 4.0 handlers already in GigaSpatial:

1. `ESAWorldCoverHandler(year=2020)` (10 m land cover, pinned to 2020 so it matches ETH Global Canopy Height's WorldCover 2020 mask).
2. `ETHCanopyHeightHandler()` (10 m, 2020, `layer="height"`, `uint8` whole meters, `255` = nodata).
3. `GHSLDataHandler(product="GHS_BUILT_H_ANBH", year=2018, resolution=100)` (100 m / 3 arc-second WGS84 average net building height in meters).

```python
from gigaspatial.processing.rf import LinkBudgetAnalyzer, RadioConfig

# Recommended setup with SRTM (a surface model): clutter=None (R = 0)
radio = RadioConfig(
    frequency_mhz=5800.0,
    tx_power_dbm=23.0,
    tx_gain_dbi=23.0,
    rx_gain_dbi=23.0,
    tx_loss_db=1.5,
    rx_loss_db=1.5,
    rx_sensitivity_dbm=-82.0,
)
analyzer = LinkBudgetAnalyzer(
    propagation_model="p1812",
    clutter=None,
)
result = analyzer.analyze(
    51.75, -3.38, 51.78, -3.32, radio=radio, tx_height_m=20.0, rx_height_m=15.0
)
print(result.status, result.path_loss_db)
```

For an offline bare-earth terrain profile `bare_earth_profile`, you can sample clutter with `GlobalStackClutterSource().sample(lats, lons)` or construct `LinkBudgetAnalyzer(propagation_model="p1812", clutter="global_stack")` and call `analyze_profile(bare_earth_profile, radio=radio, ...)`.

#### Combination rule and ITU-R P.1812 Table 2 fallbacks

- Permanent water (`80`) and snow/ice (`70`): always `0.0` m.
- Built-up (`50`): GHSL `GHS_BUILT_H_ANBH` when enabled and valid `> 0.0` m; falls back to `10.0` m (Table 2 suburban) when GHSL is absent, nodata, or `0`.
- All other WorldCover 2020 classes: ETH canopy height when enabled and valid (`!= 255`); otherwise Table 2 fallback heights:
  - Tree cover (`10`) and mangroves (`95`): `15.0` m.
  - Shrubland (`20`), grassland (`30`), cropland (`40`), bare/sparse vegetation (`60`), herbaceous wetland (`90`), moss and lichen (`100`), and nodata (`0`): `0.0` m.
- Terminal endpoints `0` and `-1` keep `clutter_height_m == 0.0` (with ignored raw endpoint heights saved in `metadata["ignored_endpoint_clutter_m"]`) while `land_cover_class` retains the sampled WorldCover 2020 code at every point.

#### Caveats

- Do not pair `GlobalStackClutterSource` with SRTM. SRTM 30 m is a C-band radar surface model that already retains partial canopy and building height in both interior elevations `h[1:-1]` and terminal heights (`hts`/`hrs`). In the UK Ofcom benchmark on SRTM 30 m, adding `GlobalStackClutterSource` biased path loss by `+13.02` dB pooled at 915.95 MHz and `+13.61` dB pooled at 5850.00 MHz.
- Profile sampling sensitivity (known limitation): in the UK Ofcom diagnostics with clutter enabled, shifting interior sample positions by `+15` m along the path while holding endpoints fixed moved pooled bias by about 3 dB (`+2.93` dB at 915.95 MHz and `+3.19` dB at 5850.00 MHz).
- When `zone=None`, `PathProfileBuilder` and `LinkBudgetAnalyzer` assume all-inland terrain (`zone=4`, `dct_km = dcr_km = 500.0` km, `zone_source="default_inland"`). Under ITU-R P.1812-8 Section 3.3, that default omits coastal and over-sea ducting on coastal or maritime paths (such as Boston, UK); pass explicit `zone`, `dct_km`, and `dcr_km` where coastal effects matter.
- The `>= 3000.0` MHz no-clutter warning threshold is a GigaSpatial heuristic, not an ITU-R P.1812-8 rule. Passing an explicit zero clutter array or `clutter_height_m` column silences it.

#### Dataset attributions and DOIs

- ESA WorldCover 2020 (v100, 10 m, CC BY 4.0): © ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium. DOI: [10.5281/zenodo.5571936](https://doi.org/10.5281/zenodo.5571936).
- ETH Global Canopy Height 2020 (v1, 10 m, CC BY 4.0): Lang, N., Jetz, W., Schindler, K. & Wegner, J. D. (2023). A high-resolution canopy height model of the Earth. *Nature Ecology & Evolution* 7, 1778-1789, DOI: [10.1038/s41559-023-02206-6](https://doi.org/10.1038/s41559-023-02206-6). Dataset DOI: [10.3929/ethz-b-000609802](https://doi.org/10.3929/ethz-b-000609802).
- GHSL `GHS-BUILT-H` R2023A (`GHS_BUILT_H_ANBH`, 2018, 100 m, CC BY 4.0): Pesaresi, M. & Politis, P. (2023). *GHS-BUILT-H R2023A - GHS building height, derived from AW3D30, SRTM30, and Sentinel2 composite (2018)*. European Commission, Joint Research Centre (JRC). DOI: [10.2905/85005901-3A49-48DD-9D19-6261354F56FE](https://doi.org/10.2905/85005901-3A49-48DD-9D19-6261354F56FE).

::: gigaspatial.processing.rf.profile.PathProfileBuilder
    options:
      show_source: false
      members:
        - from_manager
        - build

::: gigaspatial.processing.rf.clutter.GlobalStackClutterSource
    options:
      show_source: false
      members:
        - clutter_stack
        - source_name
        - sample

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
