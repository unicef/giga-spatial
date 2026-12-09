# Zonal population mappers default to centroid_within and share raster-touch intersects

Status: Accepted. Partially supersedes the default-predicate paragraph of [ADR 0010](0010-view-generator-base-and-contract.md).

On zonal generators (`ZonalViewGenerator`, `AdminBoundariesViewGenerator`, `H3ViewGenerator`, `S2ViewGenerator`, and `MercatorViewGenerator`), `predicate=None` now resolves to `"centroid_within"` on `map_wp_pop` and `map_ghsl_pop` (uniformly across projects, including WorldPop `degree_of_urbanization`). Non-additive zonal mappers (`map_rwi`, `map_polygons`) and buffered `PoiViewGenerator` calls keep `"intersects"` as their default, while bare `PoiViewGenerator` calls (`map_radius_meters=None`) keep `"at_point"`.

Both `map_wp_pop` and `map_ghsl_pop` now share one `"intersects"` implementation via `TifProcessor.sample_by_polygons(..., all_touched=True)`, replacing the slow raster-polygonization route on `map_wp_pop` and aligning `map_ghsl_pop` (which previously used `all_touched=False` under the name `"intersects"` and lacked `"centroid_within"`). Area-weighted `"fractional"` (at 1000 m) and `"within"` stay on the `load_into_geodataframe` + `map_polygons` path; at 100 m, `"fractional"` falls back to `"centroid_within"` on zonal generators and keeps `"intersects"` on buffered `PoiViewGenerator` calls. Under `"centroid_within"`, zonal `map_wp_pop` and `map_ghsl_pop` reproject zones to the raster CRS once per call and log a `WARNING` when at least 10% of zones are smaller than one raster pixel, preserving `NaN` for zones without a pixel centroid.

## Considered options

- **Keep `"intersects"` as the zonal population default.** Rejected: pixels straddling zone boundaries are counted in every touching zone, inflating totals across non-overlapping grids (by roughly 25% in the Kigali H3 resolution 8 benchmark against WorldPop, where `centroid_within` matched the expected 1,955,731).
- **Default zonal population mappers to `"fractional"`.** Rejected: polygonizing global/country rasters and running a UTM overlay is much slower than raster masking and is unsupported at 100 m (`map_ghsl_pop`'s default resolution).
- **Emit a one-release `FutureWarning` before changing the default.** Rejected: GigaSpatial is pre-1.0 ([ADR 0003](0003-public-import-paths.md)) and v0.13 already includes breaking changes; delaying keeps the boundary overcount active by default. Callers wanting the previous inclusive behavior can pass `predicate="intersects"`.
- **Keep `map_wp_pop(..., predicate="intersects")` on `load_into_geodataframe` + `map_polygons`.** Rejected: sharing `sample_by_polygons(..., all_touched=True)` eliminates 100 m raster polygonization overhead and gives `map_wp_pop` and `map_ghsl_pop` one consistent `"intersects"` behavior.

## Consequences

- Switching `"intersects"` to raster `all_touched=True` masking differs from Shapely polygon `intersects` only when a zone boundary touches a pixel edge or corner with zero overlap area; non-boundary-aligned zones produce identical sums.
- Sub-pixel zones (such as H3 resolution 8 over 1 km GHSL) can miss pixel centroids and yield `NaN`; the 10% area warning points callers to `predicate="fractional"` at 1000 m or explains the 100 m `NaN`/overcount trade-off without coercing `NaN` to `0`.
- Bare `PoiViewGenerator` calls (`map_radius_meters=None`) with explicit `predicate="intersects"` or `predicate="fractional"` now raise `ValueError` on `map_ghsl_pop` as well as `map_wp_pop`, directing callers to `"at_point"`.
