# Processing

`TifProcessor` reads, clips, and samples a GeoTIFF. The functions below work on tables and geometries. The [processing guide](../user-guide/processing.md) shows both.

```python
from gigaspatial import TifProcessor, convert_to_geodataframe, aggregate_points_to_zones
from gigaspatial.processing import get_centroids, annotate_with_admin_regions
from gigaspatial.processing.elevation import (
    LOSAnalyzer,
    LOSAnalyzerConfig,
    SRTMManager,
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

`gigaspatial.processing.elevation` handles SRTM elevation profiles, dual-state geometric and Fresnel line-of-sight checks, and ITU-R P.453 refractivity k-factors. For full point-to-point RF propagation and link budgets, see [RF link analysis](rf.md).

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
