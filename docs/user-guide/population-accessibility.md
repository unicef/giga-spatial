# Population around points

The [tutorial](../getting-started/quickstart.md) sums WorldPop onto H3 cells. This guide sums it inside a radius around each point, such as schools or clinics in a country. The result is a view: your points, with a `population` column.

```python
from gigaspatial import PoiViewGenerator

points = [(-1.9441, 30.0619), (-1.9500, 30.1000)]
places = PoiViewGenerator(points)
view = places.map_wp_pop(country="RWA", map_radius_meters=1000)
print(view.head())
```

`map_radius_meters` is the buffer around each point in meters. The first run downloads the WorldPop raster for the country into the data store.

By default, `map_wp_pop` uses the 1000 m WorldPop raster (`resolution=1000`) and `predicate="intersects"` (`all_touched=True`), which sums every pixel the buffer touches in full. When `map_radius_meters` is at most twice the raster resolution, that overcounts population and logs a warning. For small radii such as 1000 m, pass `resolution=100` with `predicate="centroid_within"` to sum only pixels whose centers fall inside the buffer. If you stay on the 1000 m raster, pass `predicate="fractional"` for area-weighted totals.

## Estimate how many people live near each school in a country

Pass a GeoDataFrame of schools or clinics directly to `PoiViewGenerator` to estimate the population living within a catchment radius of each place.

With schools or clinics from OpenStreetMap (no API key required):

```python
from gigaspatial import OSMLocationFetcher, PoiViewGenerator

schools = OSMLocationFetcher(country="RWA", location_types=["school"]).fetch_locations()
view = PoiViewGenerator(schools).map_wp_pop(country="RWA", map_radius_meters=1000)
print(view[["population"]].head())
```

With school locations from the Giga API (requires `GIGA_SCHOOL_LOCATION_API_KEY`; see [Configuration](../getting-started/configuration.md)):

```python
from gigaspatial import GigaSchoolLocationFetcher, PoiViewGenerator

schools = GigaSchoolLocationFetcher(country="RWA").fetch_locations(process_geospatial=True)
view = PoiViewGenerator(schools, poi_id_column="giga_id_school").map_wp_pop(
    country="RWA",
    map_radius_meters=1000,
)
print(view[["poi_id", "population"]].head())
```

## Under-18 and school-age population

Under-18 population uses the default `GR2` release with `project="age_structures"` at 100 m resolution:

```python
places = PoiViewGenerator(schools)
places.map_wp_pop(
    country="RWA",
    map_radius_meters=1000,
    project="age_structures",
    under_18=True,
    resolution=100,
    output_column="under_18_population",
)
```

School-age population is published in the `GR1` release (2020, unconstrained, 1 km):

```python
places.map_wp_pop(
    country="RWA",
    map_radius_meters=1000,
    release="GR1",
    project="age_structures",
    year=2020,
    constrained=False,
    school_age=True,
    output_column="school_age_population",
)
```

See [Points and nearest buildings](points-and-buildings.md) to also attach the nearest building footprint to each school.
