---
name: gigaspatial
description: Write Python with the giga-spatial library (import gigaspatial). Use to map population, building footprints, or your own rasters and points onto H3 cells, S2 cells, map tiles, or administrative boundaries, to add population within a radius and the nearest building to points, to route along road networks and plan connections, or to run line-of-sight, viewshed, and RF link-budget analysis over terrain.
---

# GigaSpatial

`pip install giga-spatial`, then import `gigaspatial`. A handler downloads a dataset's files into a data store. A generator maps datasets onto zones or points of interest. The result is a view: a table with one row per zone or point, and no geometry.

This file ships inside the package, so it describes the installed version. The online docs describe the latest release.

## Pick a reference

Read the one that matches the task before writing code.

| Task | Read |
| --- | --- |
| Population, buildings, or a raster on H3 cells, other grids, administrative boundaries, or your own polygons | [references/grids-and-population.md](references/grids-and-population.md) |
| Population around points, or the nearest building or other place to each point | [references/points-and-buildings.md](references/points-and-buildings.md) |
| Road networks, travel times, nearest facilities by road, or fibre connection plans | [references/road-networks.md](references/road-networks.md) |
| Line of sight, elevation profiles, viewsheds, or point-to-point RF link budgets (ITU-R P.526 or P.1812) | [references/radio-links.md](references/radio-links.md) |
| Anything else | The index of classes and guides at <https://unicef.github.io/giga-spatial/latest/llms.txt> |

## Rules for every workflow

1. Import from the top level, as in `from gigaspatial import H3ViewGenerator`, except elevation and RF classes, which live in `gigaspatial.processing.elevation` and `gigaspatial.processing.rf`.
2. Configure before the import. Settings are read once, when `gigaspatial` is imported. A `.env` file is read only if `GIGASPATIAL_ENV_FILE` names it, for example `GIGASPATIAL_ENV_FILE=.env`. WorldPop, GHSL, and the Google-Microsoft buildings need no key.
3. Give the data store a folder. Pass `LocalDataStore(base_path="data")` as `data_store` to every generator, handler, and `TifProcessor`. Paths are then relative to that folder, and one that leads outside it raises `ValueError`. Downloads go to `data/bronze/`. Leave `ROOT_DATA_DIR` unset, or relative: an absolute path outside the folder makes every handler fail.
4. State the CRS. Coordinates in a plain table, a tuple, or a bare Shapely geometry are taken as EPSG:4326 without a check. For anything else, pass a `GeoDataFrame` with its CRS set. Generators reproject it, except `ZonalViewGenerator`, which needs the same CRS in `zone_data_crs`.
5. Check the order of tuples. `PoiViewGenerator` takes `(lat, lon)`, and the grid generators take `(lon, lat)`. Neither can tell when they are swapped.
6. Use metres for every radius and distance. WorldPop and GHSL population rasters hold people per pixel, so pass `stat="sum"` to `map_rasters()`, which averages by default.
7. Check coverage before trusting a 0 or a NaN. A count is 0 both where there is nothing and where the dataset has no data. A raster value is NaN on nodata and outside the raster.
8. Name the dataset by its year and resolution in code and in results, such as "WorldPop 2025, 100 m". The defaults can change between releases.
9. If GigaSpatial or one of its tools rejects a value the user chose, such as a dataset, year, resolution or model, tell them why and ask before changing it.

Each `map_*` method adds its columns to the generator's view and returns a copy of it. A column that already exists raises `ValueError`. Pass `overwrite=True` to replace it or, where the method has one, a different `output_column`.

For an AI client that calls tools instead of writing Python, `python -m gigaspatial.mcp --workspace ./my-workspace` does some of the same tasks on data files you already have. It needs `pip install "giga-spatial[mcp]"`.
