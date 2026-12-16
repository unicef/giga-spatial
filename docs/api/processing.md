# Processing

`TifProcessor` reads, clips, and samples a GeoTIFF. The functions below work on tables and geometries. The [processing guide](../user-guide/processing.md) shows both.

```python
from gigaspatial import TifProcessor, convert_to_geodataframe, aggregate_points_to_zones
from gigaspatial.processing import get_centroids, annotate_with_admin_regions
from gigaspatial.processing.elevation import (
    LOSAnalyzer,
    LOSAnalyzerConfig,
    SRTMManager,
    ViewshedAnalyzer,
    ViewshedConfig,
    ViewshedResult,
    fresnel_radius,
)
```

::: gigaspatial.processing.tif_processor.TifProcessor
    options:
      show_source: false
      members:
        - to_dataframe
        - to_geodataframe
        - clip_to_geometry
        - clip_to_bounds
        - sample_by_coordinates
        - sample_by_polygons
        - to_crs
        - get_raster_info

::: gigaspatial.processing.geo.convert_to_geodataframe
    options:
      show_source: false

::: gigaspatial.processing.geo.buffer_geodataframe
    options:
      show_source: false

::: gigaspatial.processing.geo.aggregate_points_to_zones
    options:
      show_source: false

::: gigaspatial.processing.geo.aggregate_polygons_to_zones
    options:
      show_source: false

::: gigaspatial.processing.geo.calculate_distance
    options:
      show_source: false

::: gigaspatial.processing.geo.map_points_within_polygons
    options:
      show_source: false

## Elevation and line-of-sight analysis

`gigaspatial.processing.elevation` handles SRTM elevation profiles, dual-state geometric and Fresnel line-of-sight checks, pure-NumPy single-observer viewsheds, and ITU-R P.453 refractivity k-factors. For full point-to-point RF propagation and link budgets, see [RF link analysis](rf.md).

::: gigaspatial.processing.elevation.los_analyzer.LOSAnalyzer
    options:
      show_source: false
      members:
        - from_manager
        - analyze
        - analyze_profile
        - as_bridge_filter
        - calculate_radio_horizon_km
        - fresnel_radius

::: gigaspatial.processing.elevation.los_analyzer.fresnel_radius
    options:
      show_source: false

::: gigaspatial.processing.elevation.los_analyzer.LOSAnalyzerConfig
    options:
      show_source: false
      members: false

::: gigaspatial.processing.elevation.los_analyzer.LOSResult
    options:
      show_source: false
      members:
        - is_highly_available
        - summary
        - plot

### Single-observer viewshed analysis

`ViewshedAnalyzer` runs a pure-NumPy R2 radial sweep (geometric line of sight) or polar sweep (Fresnel-zone clearance) over a local Azimuthal Equidistant metric grid with Earth curvature (`k_factors="fixed"` at `4/3`, or `"itu-r-p453"` via `refractivity`). Clutter is optional and enters only as a GeoTIFF path, a `TifProcessor`, a 2D array (in `analyze_grid`), or a `(lats, lons) -> clutter_heights_m` callable.

Scale limits: `ViewshedConfig.max_cells` defaults to `4_500_000` cells (enough for a 30 km radius at 30 m spacing, `2001 x 2001`). Larger grids fail fast with `ValueError` before allocating arrays. Use a coarser `resolution_m`, a smaller `radius_km`, or external `gdal_viewshed` when you need grids above `max_cells`.

```python
import geopandas as gpd
from shapely.geometry import Point
from gigaspatial.processing.elevation import ViewshedAnalyzer, ViewshedConfig

analyzer = ViewshedAnalyzer(
    srtm_directory="/data/srtm",
    config=ViewshedConfig(k_factors="fixed", k_factor=4.0 / 3.0),
)

# Screen a 15 km area around a proposed tower at 5800 MHz (60% first Fresnel zone)
viewshed = analyzer.analyze(
    lat=36.5,
    lon=30.5,
    tx_height_m=30.0,
    rx_height_m=3.0,
    radius_km=15.0,
    resolution_m=30.0,
    frequency_mhz=5800.0,
)

# Query visibility and required mast height at candidate clinics
clinics = gpd.GeoDataFrame(
    {"clinic_id": ["clinic_north", "clinic_east"]},
    geometry=[Point(30.52, 36.56), Point(30.61, 36.51)],
    crs="EPSG:4326",
)
screened = viewshed.sample_points(clinics)
print(screened[["clinic_id", "visible", "clearance_m", "required_rx_height_m"]])

# Export the visibility raster in the local metric CRS
viewshed.to_tif("tower_viewshed.tif")
tif_processor = viewshed.to_tif_processor(layer="both")
```

To look at the result, call `plot()`. It returns a Plotly figure with east and north offsets in km from the tower, and draws each clinic coloured by its `sample_points` visibility. Pass `layer="clearance"` to see clearance in meters instead. Grids above `max_pixels` (default `1_000_000`) are drawn with a stride, which the title states; the result arrays are not changed.

```python
fig = viewshed.plot(targets=clinics)
fig.show()
```

::: gigaspatial.processing.elevation.viewshed.ViewshedAnalyzer
    options:
      show_source: false
      members:
        - from_manager
        - analyze
        - analyze_grid

::: gigaspatial.processing.elevation.viewshed.ViewshedConfig
    options:
      show_source: false
      members: false

::: gigaspatial.processing.elevation.viewshed.ViewshedResult
    options:
      show_source: false
      members:
        - to_tif
        - to_tif_processor
        - sample_points
        - plot

::: gigaspatial.processing.elevation.srtm_manager.SRTMManager
    options:
      show_source: false
      members:
        - get_elevation
        - get_elevation_profile

::: gigaspatial.processing.elevation.refractivity.get_clearance_k_factors
    options:
      show_source: false

::: gigaspatial.processing.elevation.refractivity.get_median_k_factor
    options:
      show_source: false

::: gigaspatial.processing.elevation.refractivity.get_worst_case_k_factor
    options:
      show_source: false
