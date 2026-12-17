# RF link analysis

`gigaspatial.processing.rf` evaluates whether a point-to-point radio link can close over real terrain and under local weather. It builds on `LOSAnalyzer` in `gigaspatial.processing.elevation` by turning an **elevation profile** and hardware settings into path loss, received signal level, fade margin, annual availability, and a three-tier verdict (`"clear"`, `"marginal"`, or `"blocked"`).

This page explains how those models go beyond plain geometric line-of-sight, how a **link budget** is calculated and interpreted, and how the library's internal ITU-R P.1812-8 module compares with field measurements. It is written for geospatial analysts, data scientists, and infrastructure planners using Python, pandas, and geopandas, with no radio-engineering background assumed. After reading it, you can:

- Choose between geometric **line-of-sight analysis** (`LOSAnalyzer`), point-to-point link budgets (`LinkBudgetAnalyzer`), and filtered microwave **bridges** in `ConnectionPlanner`.
- Read a `LinkBudgetResult`, keep clear-air loss and rain outage distinct, and handle `None` or `NaN` values when `itur` is not installed.
- Judge where SRTM surface-model terrain profiles hold up and where missing buildings, trees, or atmospheric data introduce bias.

See the [RF link analysis API](../api/rf.md) for signatures and [ADR 0015](../adr/0015-rf-link-analysis-architecture.md) for module boundaries.

## Beyond geometric line-of-sight

A straight line drawn on a flat elevation profile misses two physical effects that govern radio links between towers, clinics, substations, or remote monitoring sites:

1. **Earth curvature and atmospheric refraction.** Earth curves away between two antennas, and air density changes with altitude bend radio waves slightly downward. Instead of tracing a curved ray, propagation models scale Earth's radius by a factor $k$ and add the resulting bulge to the terrain height. Standard conditions use $k = 4/3$, while sub-refractive conditions (`k_factor_min` = 0.6 by default) make Earth bulge upward more sharply.
2. **Fresnel zone clearance.** Radio energy travels in a cigar-shaped volume around the direct ray, widest at mid-span. Even when terrain sits below the direct optical line, an obstacle intruding into the first Fresnel zone scatters energy and weakens the signal.

`LOSAnalyzer` checks geometry alone: whether the path clears 100% of the first Fresnel zone under median refraction ($k = 4/3$) and 60% of the first Fresnel zone under worst-case sub-refraction ($k = 0.6$). `LinkBudgetAnalyzer` goes further and checks whether the radio still has enough power to close the link after terrain diffraction and atmospheric losses.

```mermaid
flowchart LR
    P["SRTMManager / Elevation profile"] --> L["LOSAnalyzer (dual-state Fresnel clearance)"]
    L --> B["LinkBudgetAnalyzer (path loss, fade margin, availability)"]
    B -->|"as_bridge_filter()"| C["ConnectionPlanner (feasible microwave bridges)"]
    L -->|"as_bridge_filter()"| C
```

Use `LOSAnalyzer` for fast geometric screening, `LinkBudgetAnalyzer` when antenna gains, transmit power, frequency, or rain fade determine whether a link works, and `as_bridge_filter` on either analyzer when `ConnectionPlanner` evaluates microwave bridges across disconnected road components.

### Scenario explorer

The four tabs below are illustrative synthetic scenarios evaluated with `LinkBudgetAnalyzer.analyze_profile` (with `include_gas` and `include_rain` enabled). Together they show how geometric line-of-sight and the full link budget diverge across frequency, distance, climate, and terrain.

=== "A: 5.8 GHz, 12 km"

    ![Illustrative synthetic 5.8 GHz 12 km clear path profile and link budget waterfall](../assets/rf-link-analysis/scenario-a-light.svg#only-light)
    ![Illustrative synthetic 5.8 GHz 12 km clear path profile and link budget waterfall](../assets/rf-link-analysis/scenario-a-dark.svg#only-dark)

    Illustrative 5.8 GHz link between a 20 m tower and a 15 m clinic mast across smooth 12 km terrain (23.0 dBm TX, 23.0 dBi antennas, 1.5 dB feeder loss per end, -82.0 dBm sensitivity). Worst-case clearance stays positive by +4.94 m at 7.2 km, diffraction loss is 0.0 dB, clear-air path loss is 129.41 dB, fade margin is +18.59 dB, and availability is 99.99876%, so `status` is `"clear"`.

=== "B: 18 GHz rain, 18 km"

    ![Illustrative synthetic 18 GHz 18 km rain-limited path profile and link budget waterfall](../assets/rf-link-analysis/scenario-b-light.svg#only-light)
    ![Illustrative synthetic 18 GHz 18 km rain-limited path profile and link budget waterfall](../assets/rf-link-analysis/scenario-b-dark.svg#only-dark)

    Illustrative 18 GHz link across an open 18 km tropical path between two 25 m masts (20.0 dBm TX, 34.0 dBi dishes, 1.5 dB feeder loss per end, -75.0 dBm sensitivity). Geometric clearance passes by +5.21 m at 9.0 km and clear-air fade margin is +16.31 dB, yet 62.84 dB of 0.01% rain attenuation pulls annual availability down to 99.77192% (below the 99.9% target), leaving `status` at `"marginal"`.

=== "C: 5.8 GHz, 35 km"

    ![Illustrative synthetic 5.8 GHz 35 km power-blocked path profile and link budget waterfall](../assets/rf-link-analysis/scenario-c-light.svg#only-light)
    ![Illustrative synthetic 5.8 GHz 35 km power-blocked path profile and link budget waterfall](../assets/rf-link-analysis/scenario-c-dark.svg#only-dark)

    Illustrative 5.8 GHz link across a 35 km valley between 25 m masts at two remote substations (20.0 dBm TX, 17.0 dBi antennas, 1.5 dB feeder loss per end, -82.0 dBm sensitivity). Even though terrain clears the worst-case Fresnel boundary by +17.21 m at 17.5 km, 138.60 dB of free-space loss and 0.33 dB of gas loss leave received power at -87.92 dBm (-5.92 dB fade margin), so `status` is `"blocked"`.

=== "D: 900 MHz ridge, 15 km"

    ![Illustrative synthetic 900 MHz 15 km ridge-diffracted path profile and link budget waterfall](../assets/rf-link-analysis/scenario-d-light.svg#only-light)
    ![Illustrative synthetic 900 MHz 15 km ridge-diffracted path profile and link budget waterfall](../assets/rf-link-analysis/scenario-d-dark.svg#only-dark)

    Illustrative 900 MHz link across a 15 km path between 30 m masts where a ridge crest at 6.8 km rises above the direct line of sight (33.0 dBm TX, 12.0 dBi antennas, 2.0 dB feeder loss per end, -95.0 dBm sensitivity). `LOSAnalyzer` fails the path (-38.41 m worst-case margin), yet at 900 MHz delta-Bullington diffraction loss is 19.10 dB, received power reaches -81.23 dBm (+13.77 dB fade margin, 99.99932% availability), and the link closes as `"marginal"`.

## How a link budget works

`LinkBudgetAnalyzer` composes `LOSAnalyzer` to evaluate one link (`analyze`, `analyze_profile`), a table of **origin**-to-**target** pairs (`analyze_pairs`), or two point sets (`analyze_point_sets`).

### Dual-state refraction

By default (`k_factors="fixed"`), `LOSAnalyzerConfig` checks median conditions at `k_factor_median` (4/3) with 100% first Fresnel clearance and worst-case sub-refractive conditions at `k_factor_min` (0.6) with 60% clearance. Setting `k_factors="itu-r-p453"` derives both values from the path midpoint and length: `k_factor_median` comes from `itur` ITU-R P.453 1 km refractivity data when installed (falling back to a four-zone latitude/longitude table otherwise), and `k_factor_min` steps by path length (0.8 up to 15 km, 0.7 up to 50 km, 0.6 beyond 50 km). Resolved k-factors are recorded on `LOSResult`.

### Earth radii and k-factor lookups

GigaSpatial uses two Earth radii on purpose, as [ADR 0017](../adr/0017-shared-geodesy-and-earth-radii.md) explains. Great-circle distances and road lengths use 6,371,009 m, the radius osmnx uses, so the two agree within one spatial network. Code that implements ITU-R recommendations (P.1812, P.526 diffraction, P.453 refractivity, `LOSAnalyzer`, and the viewshed) uses the 6,371 km radius of those recommendations. So do SRTM elevation profile distances, which become P.1812's `d`, and candidate-pair screening in `analyze_point_sets`. The two radii differ by 9 m, about 0.14 m per 100 km.

Under `k_factors="itu-r-p453"`, `LOSAnalyzer` and the viewshed look up k-factors differently. `LOSAnalyzer` takes a median k at the path midpoint plus a worst-case k by path length, as described above. The viewshed takes one median k at the observer, because a viewshed has no single midpoint or path length. For a worst-case viewshed, set `ViewshedConfig(k_factor=0.6)`.

### Clear-air loss vs. outage probability

`LinkBudgetAnalyzer` separates steady clear-air losses from statistical fade outages so rain is never double-counted:

- `path_loss_db` is clear-air path loss: ITU-R P.525 free-space path loss (`fspl_db`), ITU-R P.526-15 terrain diffraction (`diffraction_loss_db`, defaulting to `"delta_bullington"` or selectable as `"knife_edge"`), and optional ITU-R P.676 gaseous absorption (`gas_loss_db`).
- `rx_power_dbm` adds antenna gains (`tx_gain_dbi`, `rx_gain_dbi`) to `tx_power_dbm` and subtracts feeder losses (`tx_loss_db`, `rx_loss_db`) and `path_loss_db`. Subtracting `rx_sensitivity_dbm` gives `fade_margin_db`, the headroom available to survive atmospheric fading.
- `p_rain`, `p_multipath`, and `availability_pct` come from ITU-R P.838 and P.530. The model computes rain attenuation exceeded 0.01% of the year (`rain_loss_001_db`), then checks `fade_margin_db` against that rain attenuation and P.530 multipath fading to estimate annual availability.

### Status verdicts, optional `itur`, and offline profiles

Every single-link run assigns one of three `status` values:

- `"blocked"`: `fade_margin_db` is below zero (the link cannot close even in clear air).
- `"clear"`: `fade_margin_db` meets `min_fade_margin_db` (default 10.0 dB), `availability_pct` meets `target_availability_pct` (default 99.9%), and `passes_worst_case_clearance` on `los_result` is `True`.
- `"marginal"`: `fade_margin_db` is non-negative when at least one `"clear"` condition fails. Diffracted non-line-of-sight links can be `"marginal"` if they close, never `"clear"`.

All propagation formulas (`free_space_path_loss`, `delta_bullington_diffraction`, `single_knife_edge_diffraction`, and ITU-R P.838/P.530 rain and multipath functions) run in pure NumPy with no extra dependencies. Installing `giga-spatial[rf]` adds `itur` for ITU-R P.676 gaseous attenuation, P.837 rainfall rates, and P.453 refractivity gradients. `LinkBudgetConfig` controls this with tri-state flags `include_gas` and `include_rain`: `None` (default) uses `itur` or an explicit `rain_rate_mm_hr` when present and skips otherwise, `True` raises `ImportError` if required inputs are missing, and `False` skips even when `itur` is installed. Skipped terms appear as `None` on `LinkBudgetResult` (`NaN` in batch `GeoDataFrame`s) rather than zero, set `metadata["availability_multipath_only"]` to `True` when rain is skipped, and trigger a `UserWarning` at 10 GHz (10,000 MHz) and above.

`analyze()` (along with `analyze_pairs()` and `analyze_point_sets()`) fetches NASA SRTM tiles on demand and requires NASA Earthdata credentials (`EARTHDATA_USERNAME` and `EARTHDATA_PASSWORD`), whereas `analyze_profile()` runs offline on any elevation profile `DataFrame` you supply.

```python
from gigaspatial.processing.rf import LinkBudgetAnalyzer, RadioConfig

radio = RadioConfig(
    frequency_mhz=5800.0,
    tx_power_dbm=23.0,
    tx_gain_dbi=23.0,
    rx_gain_dbi=23.0,
    tx_loss_db=1.5,
    rx_loss_db=1.5,
    rx_sensitivity_dbm=-82.0,
)
analyzer = LinkBudgetAnalyzer()
result = analyzer.analyze(52.98, -0.02, 53.08, 0.04, radio=radio, tx_height_m=20.0, rx_height_m=15.0)
print(result.summary())
```

??? example "Batch evaluation and microwave bridges"

    Use `analyze_point_sets` to screen candidate links between two point tables (such as clinics and towers within 25 km), or pass `as_bridge_filter` into `ConnectionPlanner`:

    ```python
    links_gdf = analyzer.analyze_point_sets(
        origins=clinics_gdf,
        targets=towers_gdf,
        radio=radio,
        max_distance_km=25.0,
        k=3,
        tx_height_m=15.0,
        rx_height_m=25.0,
    )

    bridge_filter = analyzer.as_bridge_filter(
        radio=radio,
        tx_height_m=20.0,
        rx_height_m=20.0,
        allow_marginal=False,
    )
    ```

    `analyze_pairs` and `analyze_point_sets` return a WGS84 (`EPSG:4326`) `GeoDataFrame` with `LineString` geometries keyed by `origin_id` and `target_id`. Pass `bridge_filter` to `ConnectionPlanner(..., bridge_filter=bridge_filter)` to filter out blocked microwave hops before network assembly.

## Validating the next layer: ITU-R P.1812-8

GigaSpatial includes a pure-NumPy implementation of Recommendation ITU-R P.1812-8 (30 MHz to 6000 MHz, 1% to 50% time percentage). You can call `p1812_path_loss` directly from `gigaspatial.processing.rf` or select `propagation_model="p1812"` in `LinkBudgetAnalyzer`.

Under `"p1812"`, `LinkBudgetAnalyzer` defaults to `spacing_m=30.0` when `num_points` is omitted (matching ITU-R P.1812-8 Section 3.2.1). With SRTM, the recommended setup is `clutter=None` (`R = 0`). When you supply a bare-earth terrain profile `h`, you can attach clutter via `PathProfileBuilder`, `RasterClutterSource`, `TifProcessor`, GeoTIFF paths, `(lats, lons) -> clutter_heights_m` callables, or the experimental `clutter="global_stack"` (`GlobalStackClutterSource`). `LinkBudgetAnalyzer` adds optional ITU-R P.676 gaseous absorption onto `p1812.basic_transmission_loss_db` (since P.1812 omits gas loss) and attaches the frozen `P1812Result` as `LinkBudgetResult.p1812_result`. SRTM 30 m is a C-band radar surface model whose elevation is left untouched as `h`, while representative clutter heights apply to interior samples only (`0.0` m at terminal endpoints `0` and `-1`, with ignored endpoint heights recorded in metadata). P.530 multipath and rain outage accounting stay unchanged, and offline profiles can supply an optional `clutter_height_m` column. A `"clear"` verdict requires median diffraction `p1812.ld50_db <= 0.5` dB regardless of `p1812_time_pct`, and values of `p1812_time_pct < 50.0` model enhanced signal levels (ducting or interference) rather than fade margin. See the [RF API reference](../api/rf.md#itu-r-p1812-8-path-loss) for signatures, parameter bounds, defaults, and warnings.

### Clutter guidance and the experimental global clutter stack

When running ITU-R P.1812-8 over NASA SRTM 30 m, use `R = 0` (`clutter=None`). SRTM is a surface model whose elevations already include partial tree canopy and building height. Recommendation ITU-R P.1812-8 states:

> "It is important to note that diffraction loss may be over-estimated if the terrain heights $h_i$ include natural or man-made structures on top of the terrain."

Following that guidance and [Py1812 #12](https://github.com/eeveetza/Py1812/issues/12), supply clutter heights `R` only when `h` is bare-earth terrain (for example FABDEM), or use SRTM as terrain plus clutter with `R = 0`. GigaSpatial does not currently ship a permissively licensed bare-earth DEM, so SRTM with `R = 0` is the recommended setup for built-in elevation profiles.

For workflows that supply a bare-earth `h` offline, GigaSpatial also provides an experimental three-layer stack via `clutter="global_stack"` (`GlobalStackClutterSource`). It is not a default or recommended path for SRTM: constructing `GlobalStackClutterSource` emits a `UserWarning` once per process noting that it is experimental, requires bare-earth `h`, and biased loss by about +13 dB on SRTM in the UK Ofcom benchmark. Passing `clutter="default"` raises `ValueError`.

`GlobalStackClutterSource` samples three global, no-login, CC BY 4.0 datasets using existing handlers:

- ESA WorldCover 2020 (v100, 10 m): pinned to `year=2020` because ETH Global Canopy Height 2020 was masked against WorldCover 2020; using 2021 would leave changed pixels inconsistent between the two datasets.
- ETH Global Canopy Height 2020 (v1, 10 m, `layer="height"`): whole-meter vegetation canopy top heights (`uint8`, `255` = nodata over built-up, water, snow/ice, and unclassed pixels).
- GHSL `GHS_BUILT_H_ANBH` R2023A (2018, 100 m / 3 arc-seconds WGS84): average net building height in meters over built-up surfaces, avoiding the volume-per-cell dilution of gross building height (`AGBH`) on sparse rural structures.

Permanent water (`80`) and snow/ice (`70`) always map to `0.0` m. Built-up pixels (`50`) use GHSL `ANBH` when valid `> 0.0` m and fall back to `10.0` m otherwise. All other WorldCover classes use ETH canopy height when valid (`!= 255`), falling back to fixed ITU-R P.1812 Table 2 heights (`15.0` m for tree cover `10` and mangroves `95`, `0.0` m for shrubland `20` and open/rural classes or nodata `0`). Endpoints `0` and `-1` always keep `clutter_height_m == 0.0` per ITU-R P.1812-8 Section 3.2.1 (with raw endpoint heights logged in metadata), while `land_cover_class` keeps the WorldCover 2020 code at every sample.

At `frequency_mhz >= 3000.0`, running `p1812_path_loss` or `LinkBudgetAnalyzer` without an explicit clutter input emits a `UserWarning` (a GigaSpatial heuristic, not an ITU-R P.1812-8 rule) reminding you to supply clutter only with bare-earth `h` and that `R = 0` is recommended with SRTM. Passing an explicit zero clutter array or `clutter_height_m` column silences that warning.

Outputs built with `GlobalStackClutterSource` should carry the dataset attributions and DOIs:

- ESA WorldCover 2020: © ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium. DOI: [10.5281/zenodo.5571936](https://doi.org/10.5281/zenodo.5571936).
- ETH Global Canopy Height 2020: Lang, N., Jetz, W., Schindler, K. & Wegner, J. D. (2023). *Nature Ecology & Evolution* 7, 1778-1789, DOI: [10.1038/s41559-023-02206-6](https://doi.org/10.1038/s41559-023-02206-6); dataset DOI: [10.3929/ethz-b-000609802](https://doi.org/10.3929/ethz-b-000609802).
- GHSL `GHS-BUILT-H` R2023A (`GHS_BUILT_H_ANBH`): Pesaresi, M. & Politis, P. (2023). *GHS-BUILT-H R2023A - GHS building height, derived from AW3D30, SRTM30, and Sentinel2 composite (2018)*. European Commission, Joint Research Centre (JRC). DOI: [10.2905/85005901-3A49-48DD-9D19-6261354F56FE](https://doi.org/10.2905/85005901-3A49-48DD-9D19-6261354F56FE).

### Numerical parity and single-core speed

Across all 63 test cases in the 19 official ITU-R Study Group 3 reference profiles, `p1812_path_loss` matches reference field strength `Ep` within 4.80e-9 dB max error (2.64e-9 dB median) and basic transmission loss `Lb` within 4.41e-8 dB max error (2.12e-9 dB median), inside the 1e-6 dB gate. Restricted ITU digital map files (`DN50`, `N050`, `P1812.npz`) are never bundled; vertical refractivity lapse rate `DN` cascades from explicit input to optional `itur` P.453 `DN1` to climate-zone fallback, and surface refractivity `N0` defaults to 325.0 N-units.

On one Apple M1 Pro CPU core, evaluating every distance ring along 360 radials out to 15 km in pure NumPy took 4.59 s to 4.80 s at 90 m spacing (58,680 calls, under the 60 s gate) and 14.94 s unscaled at 30 m spacing (176,760 calls); full percentiles and hardware details are in [benchmarks/rf_p1812/results.md](https://github.com/unicef/giga-spatial/blob/main/benchmarks/rf_p1812/results.md).

### UK Ofcom field accuracy

The benchmark evaluates P.1812-8 (`zone = 4` inland defaults, `dct = dcr = 500` km, 17 m TX, 1.5 m vehicle-roof RX, vertical polarization, `itur` `DN`) over NASA SRTM 30 m surface-model elevation used as `h` at three rural UK sites (Boston, Merthyr Tydfil, and Scar Hill) at 915.95 MHz and 5850.00 MHz, drawing deterministic 10-bin distance-stratified subsamples of 1,000 valid measurements per site (3,000 pooled per frequency, `seed = 0`).

Two configurations were evaluated on identical profiles through `PathProfileBuilder`: uncluttered SRTM (`--clutter none`, explicit `R = 0`, the recommended SRTM setup) and the experimental three-layer global clutter stack (`--clutter global_stack`: ESA WorldCover 2020 + ETH Global Canopy Height 2020 + GHSL `GHS_BUILT_H_ANBH` 2018 at 100 m, zeroed at endpoints `0` and `-1`).

![UK Ofcom uncluttered SRTM 30 m surface-model benchmark showing RMSE and mean bias by site and frequency](../assets/rf-link-analysis/ofcom-benchmark-light.svg#only-light)
![UK Ofcom uncluttered SRTM 30 m surface-model benchmark showing RMSE and mean bias by site and frequency](../assets/rf-link-analysis/ofcom-benchmark-dark.svg#only-dark)

| Location (terrain) | Frequency (MHz) | `R = 0` bias (dB) | `R = 0` RMSE (dB) | `R = 0` MAE (dB) | Global stack bias (dB) | Global stack RMSE (dB) | Global stack MAE (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Boston (flat) | 915.95 | -2.11 | 8.15 | 6.42 | +14.75 | 15.89 | 14.79 |
| Merthyr Tydfil (hilly) | 915.95 | -2.73 | 9.41 | 7.46 | +11.57 | 13.86 | 11.86 |
| Scar Hill (rural/hilly) | 915.95 | +0.26 | 7.29 | 5.70 | +12.74 | 15.48 | 12.97 |
| **Pooled (N = 3,000)** | **915.95** | **-1.53** | **8.33** | **6.52** | **+13.02** | **15.11** | **13.21** |
| Boston (flat) | 5850.00 | -12.29 | 16.97 | 13.85 | +13.66 | 15.82 | 13.87 |
| Merthyr Tydfil (hilly) | 5850.00 | -5.22 | 17.00 | 12.47 | +12.88 | 15.12 | 13.13 |
| Scar Hill (rural/hilly) | 5850.00 | -0.36 | 10.62 | 7.99 | +14.28 | 16.60 | 14.56 |
| **Pooled (N = 3,000)** | **5850.00** | **-5.96** | **15.17** | **11.43** | **+13.61** | **15.86** | **13.85** |

Under the pre-registered Phase 2b confirmatory gates for the global clutter stack (5850.00 MHz pooled RMSE `<= 13.5` dB and bias in `[-4.0, +4.0]` dB, per-site RMSE `<= 15.5` dB and bias in `[-7.5, +5.0]` dB; 915.95 MHz pooled RMSE `<= 9.5` dB, per-site RMSE `<= 11.0` dB, pooled bias in `[-4.0, +4.0]` dB), **1 of 13 checks passed** (Merthyr Tydfil 5850.00 MHz RMSE `15.12 <= 15.5` dB) and **12 failed** because adding global clutter on top of SRTM 30 m over-predicted loss by `+13.02` dB at 915.95 MHz and `+13.61` dB at 5850.00 MHz. Pre-registered reporting-only diagnostics (not used to tune the stack) explain why:

- **Near-terminal `R[n-2]` diffraction at 1.5 m RX:** 98.9% of 915.95 MHz paths (`2,966/3,000`) and 98.2% of 5850.00 MHz paths (`2,947/3,000`) had non-zero clutter at `R[n-2]` (~30 m from the 1.5 m RX), and 100% had non-zero clutter at `R[1]`. Shifting interior sample positions `+15` m toward RX (holding endpoints fixed, so `R[n-2]` sits ~15 m from the 1.5 m RX) pushed pooled bias further up to `+15.95` dB (`17.82` dB RMSE) at 915.95 MHz and `+16.80` dB (`18.78` dB RMSE) at 5850.00 MHz.
- **SRTM partial-DSM double-counting and ETH over open rural classes:** In the reporting-only WorldCover 2020 Table-2-only arm (no ETH or GHSL, so grassland `30` and cropland `40` are `0.0` m), pooled bias stayed positive (`+8.26` dB / `11.41` dB RMSE at 915.95 MHz; `+7.07` dB / `11.31` dB RMSE at 5850.00 MHz), reflecting SRTM's partial surface height plus near-terminal `R[n-2]` diffraction. Adding ETH Canopy Height over rural grassland and cropland added a further `+4.76` dB bias at 915.95 MHz and `+6.54` dB at 5850.00 MHz and placed all 3,000 sampled 5850.00 MHz paths in the `vegetated_dominant` stratum.

All SRTM 30 m rows above use `itur` `DN`. Switching from 90 m to 30 m SRTM (`R = 0`) reduces pooled RMSE by 0.38 dB at 915.95 MHz and 1.02 dB at 5850.00 MHz, while `itur` `DN` and the temperate 40.0 N-units/km fallback agree within 0.052 dB RMSE across all six 30 m `R = 0` datasets and within 0.05 dB RMSE across the global clutter stack datasets; see [benchmarks/rf_p1812/results.md](https://github.com/unicef/giga-spatial/blob/main/benchmarks/rf_p1812/results.md) for the full tables, all 13 gate verdicts, and diagnostic breakdowns.

Published P.1812 evaluations on Ofcom measurements give helpful context, though the numbers are **not directly comparable** because the P.1812 revisions, clutter inputs, elevation models, site sets, and sampling differ from GigaSpatial's SRTM P.1812-8 runs over three rural sites, and GigaSpatial does not claim to outperform them:

| Study | P.1812 version | Geospatial inputs and scope | Published RMSE (dB) |
| --- | --- | --- | --- |
| Dempsey, Ethier, and Yanikomeroglu ([arXiv:2411.17752](https://arxiv.org/abs/2411.17752), *IEEE Antennas and Wireless Propagation Letters*, 2025, Table III) | P.1812-6 | 2D obstruction maps across 6 UK Ofcom cities | 8.8 to 13.4 (11.3 mean; 11.4 Boston, 13.4 Merthyr Tydfil) |
| Florea, Chateauvert, and Ethier ([arXiv:2501.11708](https://arxiv.org/abs/2501.11708)) | P.1812-7 | Rural low-RX UK Ofcom sites across 1 m to 100 m resolutions | 11.3 to 12.2 (GFCH); 13.9 to 15.3 (HAG) |

## Known limitations

### SRTM surface-model terrain and 5.8 GHz low-antenna bias

SRTM 30 m with `R = 0` (`clutter=None`) is the recommended setup for built-in profiles because SRTM already embeds partial tree and building height. Even so, SRTM 30 m misses narrow hedgerows, individual trees, farm buildings, and embankments.

For low receiver antennas at higher frequencies, those unresolved obstacles still leave negative (optimistic) bias. In the UK Ofcom 30 m SRTM benchmark with a 1.5 m vehicle-roof receiver at 5850.00 MHz, pooled mean bias is -5.96 dB (15.17 dB RMSE), Merthyr Tydfil has -5.22 dB bias (17.00 dB RMSE), Scar Hill has -0.36 dB bias (10.62 dB RMSE), and flat Boston has -12.29 dB mean bias (16.97 dB RMSE), where 40.3% (403 of 1,000) of sampled links appear line-of-sight on SRTM. Elevated tower or clinic masts clear much of the near-ground clutter seen at 1.5 m, though you should still keep this bias in mind when screening 5 GHz links with low antennas.

### SRTM partial-DSM double-counting and near-terminal `R[n-2]` diffraction

SRTM 30 m is a C-band radar surface model, not a bare-earth digital terrain model. Its elevations already retain partial canopy and building height across interior profile points `h[1:-1]` as well as at the transmitter and receiver endpoints used to derive `hts` and `hrs`. As Recommendation ITU-R P.1812-8 notes, *"diffraction loss may be over-estimated if the terrain heights $h_i$ include natural or man-made structures on top of the terrain"*; [Py1812 #12](https://github.com/eeveetza/Py1812/issues/12) likewise advises pairing clutter only with bare-earth `h` (such as FABDEM) or using SRTM as terrain plus clutter with `R = 0`.

In the confirmatory UK Ofcom run (1.5 m RX), adding the experimental `GlobalStackClutterSource` on top of SRTM 30 m swung pooled mean bias to `+13.02` dB at 915.95 MHz (`15.11` dB RMSE) and `+13.61` dB at 5850.00 MHz (`15.86` dB RMSE), with 98.2% to 98.9% of paths carrying non-zero clutter at `R[n-2]` (~30 m from the receiver). Do not combine `GlobalStackClutterSource` with SRTM. Pair `GlobalStackClutterSource`, `RasterClutterSource`, or a custom callable with a bare-earth `h` profile supplied offline.

### Profile sampling sensitivity

With clutter enabled, P.1812-8 predictions are sensitive to where profile samples fall relative to the endpoints. In the UK Ofcom diagnostics, shifting interior sample positions by `+15` m along the path while holding TX and RX fixed (moving `R[n-2]` from ~30 m to ~15 m from the 1.5 m RX) shifted pooled mean bias by about 3 dB: `+2.93` dB at 915.95 MHz (`+13.02` to `+15.95` dB) and `+3.19` dB at 5850.00 MHz (`+13.61` to `+16.80` dB). This is logged as a known limitation and is not modified.

### Inland radio-climatic zone default (ITU-R P.1812-8 Section 3.3)

When `zone=None`, `p1812_path_loss`, `PathProfileBuilder`, and `LinkBudgetAnalyzer` treat every sample as inland (`zone=4`) with `dct_km = dcr_km = 500.0` km (`zone_source="default_inland"`). Under ITU-R P.1812-8 Section 3.3, that assumption misses coastal and over-sea ducting at coastal sites such as Boston, UK. GigaSpatial does not derive radio-climatic zones automatically from coastline datasets; supply explicit `zone`, `dct_km`, and `dcr_km` on coastal or maritime links.

### Missing atmospheric data

When `itur` is not installed (and no `rain_rate_mm_hr` is supplied), `gas_loss_db`, `rain_loss_001_db`, and `p_rain` are `None` (`NaN` in batch outputs) and `availability_pct` reflects multipath only. Install `giga-spatial[rf]` whenever you model links at 10 GHz or above or in high-rain climates.

## Where to go next

- **API signatures and configs:** [RF link analysis API](../api/rf.md) and [Elevation and line-of-sight analysis](../api/processing.md#elevation-and-line-of-sight-analysis).
- **Network integration:** [Connection planning](../api/network.md#connection-planning) for wiring `as_bridge_filter` into `ConnectionPlanner`.
- **Architecture and benchmarks:** [ADR 0015](../adr/0015-rf-link-analysis-architecture.md), [ADR 0016](../adr/0016-rf-p1812-clutter-and-viewshed.md), and [benchmarks/rf_p1812/results.md](https://github.com/unicef/giga-spatial/blob/main/benchmarks/rf_p1812/results.md).
