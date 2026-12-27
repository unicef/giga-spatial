# Grids and population

Every generator here has the same `map_*` methods and keys its view by `zone_id`.

| Zones | Generator |
| --- | --- |
| H3 cells | `H3ViewGenerator(source, resolution=7)` |
| S2 cells | `S2ViewGenerator(source, level=12)` |
| Mercator tiles | `MercatorViewGenerator(source, zoom_level=14)` |
| Administrative boundaries | `AdminBoundariesViewGenerator(country, admin_level=1)` |
| Your own polygons | `ZonalViewGenerator(zone_data, zone_id_column="district")` |

## Download the data for a country

```python
from gigaspatial import H3ViewGenerator, LocalDataStore

store = LocalDataStore(base_path="data")
cells = H3ViewGenerator("RWA", resolution=7, data_store=store)
cells.map_wp_pop(year=2025, resolution=100)
cells.map_buildings()
cells.save_view("views/rwanda_h3_r7.parquet")

print(cells.view[["zone_id", "population", "building_count"]].describe())
```

- The country comes from the source. If the source is a geometry or a list of cells, pass it: `map_wp_pop(country="RWA")`.
- `map_buildings()` downloads the building files of the whole country, even for a small area.
- `save_view()` writes geometry for `.geojson` and `.gpkg`. For a `GeoDataFrame`, call `to_geodataframe()`.

## Use files you already have

This needs no network. The files are in `data/`.

```python
from gigaspatial import (
    H3ViewGenerator,
    LocalDataStore,
    TifProcessor,
    ZonalViewGenerator,
    read_dataset,
)

store = LocalDataStore(base_path="data")
boundary = read_dataset("boundary.geojson", data_store=store).to_crs("EPSG:4326")
population = TifProcessor("worldpop_2025_100m.tif", data_store=store)
shape = boundary.union_all()

cells = H3ViewGenerator(shape, resolution=8, data_store=store)
cells.map_rasters(population, stat="sum", output_column="population")

area = ZonalViewGenerator({"area": shape}, data_store=store)
area.map_rasters(population, stat="sum", output_column="population")

print("In all cells:", cells.view["population"].sum())
print("In the area:", area.view["population"].sum())
```

For places in a table, `map_points(places, output_column="clinic_count")` counts them per zone.

## Match the pixels to the cells

| H3 resolution | Average cell | WorldPop `resolution` |
| --- | ---: | ---: |
| 6 | 36 km² | 1000 |
| 7 | 5.2 km² | 100 |
| 8 | 0.74 km² | 100 |
| 9 | 0.11 km² | 100 |

`map_wp_pop()` uses 1000 m pixels unless you pass `resolution=100`. A cell with no pixel centre inside it is NaN, which happens often once cells are about as small as the pixels.

Each step up in resolution gives about 7 times as many cells. Rwanda has about 30,000 at resolution 8.

## Pitfalls

- The sum over cells is more than the area's total. By default the cells are all those that overlap the area, and a cell on the border counts everyone in it. In Kigali, with WorldPop 2025 at 100 m, that adds 3% at resolution 8 and 9% at resolution 7. For the area's own total, use `ZonalViewGenerator` as above.
- Keep the default `predicate` for population. It gives each pixel to one zone. With `predicate="intersects"`, a pixel on a border is counted in every zone it touches.
- An empty cell is NaN in WorldPop's constrained data, which is the default, because land with no mapped buildings is nodata. Fill it with 0 only for cells inside the country.
- `map_buildings()` reads one country's files, so cells across the border get 0.
- `ZonalViewGenerator` raises `ValueError` if your `GeoDataFrame` is not in EPSG:4326, unless you pass its CRS as `zone_data_crs`.
- Downloaded files still need the network. The handlers look up their file lists online even with `ensure_available=False`, and a generator made from a country code fetches the boundary each time unless `ADMIN_BOUNDARIES_DIR` is set. To work offline, use your own files as above.
