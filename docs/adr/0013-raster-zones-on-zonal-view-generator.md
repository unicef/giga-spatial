# Raster zones live on ZonalViewGenerator.from_raster in the raster's native CRS

`ZonalViewGenerator.from_raster(raster, ...)` constructs a zonal view directly from an axis-aligned raster's pixel grid, keeping pixel polygons in the raster's native CRS and keying zones by `"r{row}_c{col}"` in the original raster's pixel coordinates even when `source` crops the grid.

## Considered options

- **A dedicated grid class and `ZonalViewGenerator` subclass (like `H3ViewGenerator`, `S2ViewGenerator`, and `MercatorViewGenerator`).** Rejected: a raster pixel grid has no global spatial index independent of a particular file's affine transform, so a standalone grid class would duplicate `TifProcessor` metadata without offering index lookups. Putting `from_raster` on `ZonalViewGenerator` preserves the public API ([ADR 0003](0003-public-import-paths.md), [ADR 0010](0010-view-generator-base-and-contract.md)).
- **Reproject pixel polygons to `EPSG:4326` on construction.** Rejected: reprojection turns axis-aligned rectangles into skewed or curved polygons, multiplies geometry memory and CPU cost at 100 m country scale (millions of cells), and introduces resampling distortion when enriching against datasets in the same projected CRS (such as GHSL in `ESRI:54009`). Callers who want an `EPSG:4326` grid can pass `tp.to_crs("EPSG:4326")` first.
- **Number rows/cols relative to the cropped window or pack IDs as integers.** Rejected: window-relative IDs would change whenever `source` changes, breaking joins between crops of the same raster, and packed integers depend on raster width. Deriving `(row_off, col_off)` from `TifProcessor.clip_to_geometry(..., crop=True, filled=False, return_clipped_processor=False)` keeps `"r{row}_c{col}"` deterministic across crops of the same raster without writing a derived GeoTIFF to disk.
- **Support rotated/sheared affine transforms with a per-pixel polygon fallback.** Rejected for now: axis-aligned rasters allow vectorised `shapely.box` construction via `TifProcessor.pixel_boxes`, and supporting rotation adds complexity without a concrete dataset need. Rotated/sheared transforms raise `ValueError`.

## Consequences

- `ZonalViewGenerator.zone_dict` is built lazily on first access for GeoDataFrame inputs so multi-million-cell views do not pay an eager dictionary allocation.
- Multi-tile grids must be merged in `TifProcessor` before calling `from_raster`; `from_raster` stays a public consumer of `TifProcessor` ([ADR 0012](0012-tif-processor-working-file-and-derivations.md)).
- Existing code that assumes `zones_gdf` is always in `EPSG:4326` (such as `GoogleMSBuildingsEngine.create_partitioned_jobs_for_zones`) must align CRSs before joining.
