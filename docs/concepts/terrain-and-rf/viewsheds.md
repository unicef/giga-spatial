# Viewsheds

A viewshed answers a one-to-many question: from a single proposed tower or relay mast, which surrounding areas have geometric or Fresnel-zone clearance over terrain, and how tall would a receiver mast need to be at each candidate site?

`ViewshedAnalyzer`, `ViewshedConfig`, and `ViewshedResult` live in `gigaspatial.processing.elevation` alongside `LOSAnalyzer`, keeping terrain visibility separate from RF link budgets and free of clutter handler imports ([ADR 0016](../../adr/0016-rf-p1812-clutter-and-viewshed.md)).

## Geometric vs. Fresnel viewsheds

`ViewshedAnalyzer` runs in pure NumPy over a local Azimuthal Equidistant (AEQD) metric grid centered on the observer. It supports two modes controlled by `frequency_mhz`:

- **Geometric mode (`frequency_mhz=None`):** runs an R2 radial sweep from the observer to every perimeter cell of the grid. Each cell is visible if a target at `rx_height_m` clears the highest horizon angle seen along the ray from the observer. `n_radials` defaults to the grid perimeter cell count and rejects smaller values with `ValueError` so no outer pixels are skipped.
- **Fresnel mode (`frequency_mhz` set):** runs a polar sweep that adds `fresnel_clearance` (default `0.6`, or 60%) of the first Fresnel zone radius along each ray using the public `fresnel_radius` function. A cell is visible only if the ray clears both terrain and that Fresnel boundary.

Geometric visibility is always an upper bound on radio visibility. The figure below evaluates a synthetic 10 km metric DEM (100 m resolution, 25 m observer mast, 5 m target height, $k = 4/3$) with `ViewshedAnalyzer.analyze_grid`. Geometrically, 71.4% of the disk is visible; requiring 60% first Fresnel clearance at 5.8 GHz drops visible area to 59.6%, leaving 11.8% of the area geometrically visible but Fresnel-obstructed (shown in amber).

![Synthetic 10 km viewshed comparing geometric LOS with 5.8 GHz 60% first Fresnel clearance and four candidate targets](../../assets/rf-link-analysis/viewshed-fresnel-light.svg#only-light)
![Synthetic 10 km viewshed comparing geometric LOS with 5.8 GHz 60% first Fresnel clearance and four candidate targets](../../assets/rf-link-analysis/viewshed-fresnel-dark.svg#only-dark)

Sampling four candidate sites with `result.sample_points(targets)` illustrates why Fresnel clearance matters for mast sizing:

- `T1` and `T4` clear both checks (+4.18 m and +4.06 m Fresnel clearance at a 5.0 m mast).
- `T2` sits behind a low swell that stays below the direct ray (+5.29 m geometric clearance) yet intrudes into the 5.8 GHz Fresnel zone (-3.07 m clearance, requiring an 8.07 m mast).
- `T3` sits behind a steep ridge and fails both checks (-59.89 m geometric, -71.10 m Fresnel).

## How viewshed geometry differs from `LOSAnalyzer`

Two subtle differences separate `ViewshedAnalyzer` from point-to-point `LOSAnalyzer` ([ADR 0017](../../adr/0017-shared-geodesy-and-earth-radii.md)):

1. **Tangent drop vs. chord bulge.** `LOSAnalyzer` works in the chord frame between two fixed antennas and adds $d(D - d) / (2 k R_e)$ to terrain. `ViewshedAnalyzer` works in a horizontal tangent plane at the observer and subtracts $r^2 / (2 k R_e)$ as distance $r$ from the observer grows. Both represent the same effective-Earth sphere ($R_e = 6,371$ km) in different reference frames.
2. **Single-observer k-factor.** Under `k_factors="itu-r-p453"`, `LOSAnalyzer` evaluates both a median $k$ at the path midpoint and a path-length-dependent worst-case $k$. A viewshed has no single midpoint or path length, so `ViewshedAnalyzer` looks up one median $k$ at the observer coordinates (`get_median_k_factor`). To run a worst-case sub-refractive viewshed, pass `ViewshedConfig(k_factors="fixed", k_factor=0.6)`.

## Optional clutter without coupling `processing.elevation`

Following [ADR 0016](../../adr/0016-rf-p1812-clutter-and-viewshed.md), `ViewshedAnalyzer` never imports land-cover or building handlers (`ESAWorldCoverHandler`, `ETHCanopyHeightHandler`, `GHSLDataHandler`). If you want to block rays with above-ground obstacles on top of a bare-earth DEM, pass clutter explicitly as:

- a GeoTIFF path or `TifProcessor` (continuous heights in meters, or categorical codes with a `class_heights` mapping),
- a 2D NumPy array matching the DEM shape (in `analyze_grid`), or
- a `(lats, lons) -> clutter_heights_m` callable.

Because SRTM is already a surface model, avoid adding full canopy or building rasters on top of SRTM unless you account for partial double-counting (see [Why R = 0 is recommended on SRTM](p1812-and-clutter.md#why-r-0-is-recommended-on-srtm)).

## Outputs, scale limits, and when to use another tool

`ViewshedResult` is frozen and holds `visible` (2D bool), `clearance_m` (2D float32, `NaN` outside `radius_km` or over DEM voids), `transform`, `crs`, `bounds`, and audit `metadata`. From one result you can:

- query candidate target points with `sample_points(gdf)` to get `visible`, `clearance_m`, and `required_rx_height_m`,
- export a GeoTIFF (`to_tif`) or wrap it in a `TifProcessor` (`to_tif_processor`), or
- inspect it interactively with `plot(targets=...)` (strided automatically above `max_pixels=1_000_000` without altering the underlying arrays).

```python
from gigaspatial.processing.elevation import ViewshedAnalyzer, ViewshedConfig

analyzer = ViewshedAnalyzer(config=ViewshedConfig(k_factors="fixed", k_factor=4.0 / 3.0))
viewshed = analyzer.analyze_grid(
    dem_array,
    transform=transform,
    crs=crs,
    observer_lat=45.0,
    observer_lon=10.0,
    tx_height_m=25.0,
    rx_height_m=5.0,
    radius_km=10.0,
    frequency_mhz=5800.0,
)
screened = viewshed.sample_points(targets_gdf)
```

`ViewshedConfig.max_cells` defaults to `4_500_000` cells, which covers a 30 km radius at 30 m resolution (`2001 x 2001`). Larger grids fail fast with `ValueError` before allocating arrays. If you need regional grids above `max_cells`, use a coarser `resolution_m`, a smaller `radius_km`, or an external tool such as `gdal_viewshed` (noting that `gdal_viewshed` does not compute Fresnel clearance).

A viewshed tells you where clearance exists, not whether a specific radio has enough transmit power or rain margin to close the link. Once you narrow down candidate targets, evaluate them with [Link budgets and microwave bridges](link-budgets.md). See the [Single-observer viewshed API](../../api/processing.md#single-observer-viewshed-analysis) for full signatures.
