# Points and buildings

`PoiViewGenerator` takes a table of points and adds columns to it. The view is keyed by `poi_id`: your ID column is renamed to that, and IDs are made up if you don't name one. Your other columns are kept.

## Download the data for a country

```python
import pandas as pd

from gigaspatial import LocalDataStore, PoiViewGenerator

clinics = pd.DataFrame(
    {
        "clinic_id": ["a", "b"],
        "latitude": [-1.9441, -1.9500],
        "longitude": [30.0619, 30.1000],
    }
)

store = LocalDataStore(base_path="data")
points = PoiViewGenerator(clinics, poi_id_column="clinic_id", data_store=store)
points.map_wp_pop(
    country="RWA",
    year=2025,
    resolution=100,
    map_radius_meters=1000,
    predicate="centroid_within",
    output_column="population_1000m",
)
points.find_nearest_buildings(country="RWA", search_radius=1000)
points.save_view("views/clinics.csv", index=False)
```

- `country` is required. Points don't tell the generator which files to load.
- `find_nearest_buildings()` downloads the building files of the whole country. It adds `nearest_building_distance_m` and `building_within_1000m`.
- For places from OpenStreetMap, start from `OSMLocationFetcher(country="RWA", location_types=["clinic"])` and pass the result of `fetch_locations()` as the points.

## Use files you already have

This needs no network. The files are in `data/`, and `buildings.parquet` has one point per building.

```python
from gigaspatial import LocalDataStore, PoiViewGenerator, TifProcessor, read_dataset

store = LocalDataStore(base_path="data")
clinics = read_dataset("clinics.csv", data_store=store)
population = TifProcessor("worldpop_2025_100m.tif", data_store=store)
buildings = read_dataset("buildings.parquet", data_store=store)

points = PoiViewGenerator(clinics, poi_id_column="clinic_id", data_store=store)
points.map_rasters(
    population,
    stat="sum",
    map_radius_meters=1000,
    output_column="population_1000m",
)
points.map_nearest_points(buildings, output_prefix="nearest_building")

print(points.view[["poi_id", "population_1000m", "nearest_building_distance"]])
```

`map_nearest_points()` works for any table of places, not only buildings. It adds `nearest_building_id` and `nearest_building_distance` here, because of `output_prefix`.

## Population in a radius: set the pixel size and the predicate

With a radius, `map_wp_pop()` uses 1000 m pixels and counts every pixel that the circle touches. For small circles that is far too many people. This is the result divided by the true value, on a test raster with the same density everywhere:

| Radius | Defaults | `resolution=100` | `resolution=100` and `predicate="centroid_within"` |
| ---: | ---: | ---: | ---: |
| 500 m | 4.5 | 1.24 | 1.00 |
| 1000 m | 2.5 | 1.12 | 1.00 |
| 5000 m | 1.24 | 1.02 | 1.00 |

`map_rasters()` already counts only pixels whose centre is in the circle.

## Pitfalls

- Pass `map_radius_meters` for population. Without it, the result is the one pixel under the point.
- `find_nearest_buildings()` can return a distance longer than `search_radius`. The radius only limits which files are read, so a building in another file may be nearer. Trust the distance where `building_within_1000m` is true.
- To compare several radii for buildings, call `find_nearest_buildings()` once with the largest and compare the distances yourself. A second call raises `ValueError`, because the distance column exists.
- To compare several radii for population, name each column, such as `output_column="population_5000m"`.
- Distances go to the building's centroid, along a great circle. The wall is nearer, and the way by road is longer.
- `map_nearest_points()` takes points, so convert building footprints to centroids first.
- Drop rows without coordinates first, and report how many there were. A plain table with a missing coordinate raises an error, but a `GeoDataFrame` with a missing geometry can give NaN without one.
- Duplicate IDs raise `ValueError`. Remove the duplicates, or leave out `poi_id_column`.
- Circles near a border are cut off, because a WorldPop file stops at its country's border. `map_wp_pop()` takes a list of countries: `country=["RWA", "UGA"]`.
- Circles are drawn in one UTM zone chosen for the whole table, so they are distorted far from it. Run points in distant countries separately.
