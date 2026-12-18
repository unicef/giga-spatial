# ITU-R P.1812-8 and clutter

ITU-R P.526-15 works well for elevated point-to-point microwave backhaul at any frequency, including 18 GHz and above. Below 6 GHz, however, long paths and low antennas are shaped by mechanisms P.526-15 does not model: tropospheric scatter, atmospheric ducting, radio-climatic coastal effects, location variability, and representative clutter heights along the profile. For those links, GigaSpatial includes a pure-NumPy implementation of Recommendation ITU-R P.1812-8 (`p1812_path_loss`, `P1812Result`), usable standalone or inside `LinkBudgetAnalyzer(propagation_model="p1812")`.

## Choosing between P.526-15 and P.1812-8

- Use the default `propagation_model="itu_p526"` for links above 6 GHz, for standard microwave backhaul where P.526 diffraction plus P.530 rain and multipath is the planning model, or when you want additive clear-air components (`fspl_db + diffraction_loss_db + gas_loss_db == path_loss_db`).
- Use `propagation_model="p1812"` (or `p1812_path_loss` directly) between 30 MHz and 6,000 MHz when you need P.1812-8 path-specific loss (1% to 50% time percentage), bare-earth clutter modeling, or interference/ducting estimates at `p1812_time_pct < 50.0`.

Three behaviors change when you select `propagation_model="p1812"` in `LinkBudgetAnalyzer` ([ADR 0016](../../adr/0016-rf-p1812-clutter-and-viewshed.md)):

1. **Profile spacing and strict validation.** When `num_points` is omitted, profiles default to `spacing_m=30.0` (matching ITU-R P.1812-8 Section 3.2.1) instead of `num_points=200`. Invalid combinations, such as frequencies outside `[30, 6000]` MHz, antenna heights outside `[1, 3000]` m, circular polarization (`"C"`), or explicit `diffraction="knife_edge"` under `"p1812"`, raise `ValueError` rather than falling back silently.
2. **Gas loss and nonlinear combination.** ITU-R P.1812-8 omits gaseous absorption, so `LinkBudgetAnalyzer` sets `path_loss_db = p1812.basic_transmission_loss_db + (gas_loss_db or 0.0)` and attaches the frozen `P1812Result` as `LinkBudgetResult.p1812_result`. Because P.1812 combines diffraction, ducting, troposcatter, focusing, and location variability nonlinearly, `fspl_db + diffraction_loss_db + gas_loss_db != path_loss_db`. P.530 multipath and rain outage accounting stay unchanged; keep in mind that `p1812_time_pct < 50.0` models enhanced signal levels (ducting or interference) rather than fade margin.
3. **Clear-verdict diffraction check.** Under `"p1812"`, a `"clear"` verdict requires median diffraction `p1812.ld50_db <= 0.5` dB regardless of `p1812_time_pct`, in addition to the standard fade-margin, availability, and worst-case clearance checks. That prevents clutter-diffracted links from being marked `"clear"` even when `p1812_time_pct` is set low.

## Why `R = 0` is recommended on SRTM

Recommendation ITU-R P.1812-8 expects terrain heights $h$ to be bare-earth ground elevation and adds representative clutter heights $R$ at interior samples only (`g[0] = h[0]`, `g[-1] = h[-1]`, `g[1:-1] = h[1:-1] + R[1:-1]`). The recommendation warns:

> "It is important to note that diffraction loss may be over-estimated if the terrain heights $h_i$ include natural or man-made structures on top of the terrain."

NASA SRTM 30 m is a C-band radar surface model whose elevations already retain partial tree canopy and building height. Following P.1812-8 and [Py1812 #12](https://github.com/eeveetza/Py1812/issues/12), supply clutter heights $R$ only when $h$ is bare-earth terrain (for example FABDEM), or use SRTM as terrain plus clutter with `R = 0` (`clutter=None`). Because GigaSpatial does not ship a permissively licensed bare-earth DEM, `clutter=None` (`R = 0`) is the recommended setup for built-in SRTM profiles.

At `frequency_mhz >= 3000.0`, running `p1812_path_loss` or `LinkBudgetAnalyzer` without an explicit clutter input emits a `UserWarning` (a GigaSpatial heuristic, not an ITU-R P.1812-8 rule) reminding you that clutter belongs on bare-earth $h$ and that `R = 0` is recommended with SRTM. Passing an explicit zero clutter array or `clutter_height_m` column silences that warning.

## Interior clutter and near-terminal diffraction

`PathProfileBuilder` in `gigaspatial.processing.rf` composes `SRTMManager` with an optional `ClutterSource` while keeping `gigaspatial.processing.elevation` free of clutter handlers. Following ITU-R P.1812-8 Section 3.2.1, `PathProfileBuilder` leaves endpoint clutter at `0.0` m (`R[0] = R[-1] = 0.0`, recording any ignored raw endpoint heights in `metadata["ignored_endpoint_clutter_m"]`) and warns if `spacing_m < 30.0` is requested with clutter.

Even when endpoints stay at `0.0` m, the penultimate sample `R[n-2]` sits just one sample step (about 30 m) from the receiver. For a low antenna (such as a 1.5 m vehicle roof), a 9 m obstacle at `R[n-2]` creates a steep diffraction angle. The figure below evaluates a synthetic 6 km bare-earth profile $h$ at 5,850 MHz (30 m spacing, 17 m TX) with `p1812_path_loss`, comparing `R = 0` against interior clutter (a 14 m wooded stand mid-path and 9 m village clutter up to `R[n-2]`):

![Synthetic 6 km bare-earth P.1812-8 profile showing interior-only clutter and loss jump for 1.5 m vs 15 m RX](../../assets/rf-link-analysis/p1812-clutter-profile-light.svg#only-light)
![Synthetic 6 km bare-earth P.1812-8 profile showing interior-only clutter and loss jump for 1.5 m vs 15 m RX](../../assets/rf-link-analysis/p1812-clutter-profile-dark.svg#only-dark)

- At a 1.5 m receiver, bare-earth loss `Lb = 132.51` dB (`ld50_db = 9.20` dB) jumps to `170.53` dB (`ld50_db = 47.45` dB), a `+38.02` dB increase driven heavily by `R[n-2]`.
- At a 15 m mast, bare-earth loss `Lb = 123.31` dB (`ld50_db = 0.00` dB, clearing the `0.5` dB `"clear"` threshold) rises to `146.81` dB (`ld50_db = 23.50` dB) from the mid-path stand alone.

For custom bare-earth workflows, you can attach clutter as a 1D NumPy array (`clutter_heights_m` in `p1812_path_loss`), a `clutter_height_m` column on an offline profile DataFrame, a GeoTIFF path or `TifProcessor` (`RasterClutterSource`, continuous meters or categorical codes with `class_heights`), or a `(lats, lons) -> clutter_heights_m` callable (`CallableClutterSource`).

```python
from gigaspatial.processing.rf import p1812_path_loss

res = p1812_path_loss(
    distances_km=d_km,
    elevations_m=bare_earth_h_m,
    clutter_heights_m=clutter_r_m,  # interior-only; endpoints kept at 0.0 m
    frequency_mhz=5850.0,
    tx_height_m=17.0,
    rx_height_m=15.0,
    tx_lat=52.98,
    tx_lon=-0.02,
    rx_lat=53.02,
    rx_lon=0.03,
)
print(res.basic_transmission_loss_db, res.ld50_db)
```

## The experimental global clutter stack

For offline workflows that supply a bare-earth terrain profile $h$, GigaSpatial provides an experimental three-layer stack via `clutter="global_stack"` (`GlobalStackClutterSource`). Do not pair it with SRTM: constructing `GlobalStackClutterSource` emits a once-per-process `UserWarning` noting that it is experimental, requires bare-earth $h$, and biased loss by about +13 dB on SRTM in the UK Ofcom benchmark (see [UK Ofcom field accuracy](accuracy-and-pitfalls.md#uk-ofcom-field-accuracy)). Passing `clutter="default"` raises `ValueError`.

`GlobalStackClutterSource` combines three global, no-login, CC BY 4.0 datasets already handled by GigaSpatial:

- **ESA WorldCover 2020** (v100, 10 m): pinned to `year=2020` because ETH Global Canopy Height 2020 was masked against WorldCover 2020; using 2021 would leave changed pixels inconsistent across the two layers.
- **ETH Global Canopy Height 2020** (v1, 10 m, `layer="height"`): whole-meter vegetation canopy top heights (`uint8`, `255` = nodata over built-up, water, snow/ice, and unclassed pixels).
- **GHSL `GHS_BUILT_H_ANBH` R2023A** (2018, 100 m / 3 arc-seconds WGS84): average net building height in meters over built-up surfaces, avoiding the volume-per-cell dilution of gross building height (`AGBH`) on sparse rural structures.

Each interior sample resolves its representative clutter height through the fixed combination rule below (endpoints `0` and `-1` always keep `clutter_height_m == 0.0`, while `land_cover_class` retains the WorldCover 2020 code at every sample):

```mermaid
flowchart TD
    WC["ESA WorldCover 2020 class"] -->|"80 water / 70 snow-ice"| Z0["0.0 m"]
    WC -->|"50 built-up"| GHSL{"GHSL ANBH > 0 m?"}
    GHSL -->|Yes| GHSL_H["GHSL ANBH height (m)"]
    GHSL -->|No / nodata| B10["10.0 m (Table 2 fallback)"]
    WC -->|"All other classes"| ETH{"ETH canopy != 255?"}
    ETH -->|Yes| ETH_H["ETH canopy height (m)"]
    ETH -->|No / nodata| T2{"Tree cover 10 or mangroves 95?"}
    T2 -->|Yes| T15["15.0 m (Table 2 fallback)"]
    T2 -->|No| T0["0.0 m (Table 2 fallback)"]
```

Outputs built with `GlobalStackClutterSource` should carry the dataset attributions and DOIs:

- ESA WorldCover 2020: © ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium. DOI: [10.5281/zenodo.5571936](https://doi.org/10.5281/zenodo.5571936).
- ETH Global Canopy Height 2020: Lang, N., Jetz, W., Schindler, K. & Wegner, J. D. (2023). *Nature Ecology & Evolution* 7, 1778-1789, DOI: [10.1038/s41559-023-02206-6](https://doi.org/10.1038/s41559-023-02206-6); dataset DOI: [10.3929/ethz-b-000609802](https://doi.org/10.3929/ethz-b-000609802).
- GHSL `GHS-BUILT-H` R2023A (`GHS_BUILT_H_ANBH`): Pesaresi, M. & Politis, P. (2023). *GHS-BUILT-H R2023A - GHS building height, derived from AW3D30, SRTM30, and Sentinel2 composite (2018)*. European Commission, Joint Research Centre (JRC). DOI: [10.2905/85005901-3A49-48DD-9D19-6261354F56FE](https://doi.org/10.2905/85005901-3A49-48DD-9D19-6261354F56FE).

See the [ITU-R P.1812-8 API](../../api/rf.md#itu-r-p1812-8-path-loss) and [Path profile builder and clutter sources](../../api/rf.md#path-profile-builder-and-clutter-sources) for full signatures and parameter bounds.
