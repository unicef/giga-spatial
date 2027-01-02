# Processing a raster or a table

The tutorial and the other guides stop at a view. This page uses the stored files and the vector helpers directly.

## A raster

`GHSLDataHandler` downloads the tiles that cover a country. `load_into_dataframe` turns those tiles into a table of pixel values. The first run downloads the files.

```python
from gigaspatial import GHSLDataHandler

population = GHSLDataHandler(product="GHS_POP", year=2020, resolution=1000)
frame = population.load_into_dataframe("RWA")
print(frame.head())
```

For a file you already have, `TifProcessor` reads it, clips it, and samples it.

```python
from gigaspatial import TifProcessor

raster = TifProcessor("bronze/ghsl/your-file.tif")
print(raster.get_raster_info())
pixels = raster.to_dataframe()
```

`clip_to_geometry` cuts the raster to a Shapely geometry. `to_geodataframe` returns the pixels as polygons.

`sample_by_coordinates` reads values at (x, y) points given in the raster's CRS. Pass `crs="EPSG:4326"` to give longitude and latitude instead; the points are reprojected first. By default a point on nodata returns the raw nodata value and a point outside the raster returns the nodata value, or 0 if the file declares none. Pass `masked=True` to get `float64` values with NaN in both cases. Pass `band=2` to read one band as a 1D array, whatever the mode.

```python
values = raster.sample_by_coordinates(
    [(30.06, -1.95), (29.74, -2.60)], crs="EPSG:4326", masked=True
)
```

## A table

These helpers take a DataFrame or a GeoDataFrame:

- `convert_to_geodataframe` builds a GeoDataFrame from coordinate columns
- `buffer_geodataframe` buffers geometries in meters
- `aggregate_points_to_zones` and `aggregate_polygons_to_zones` summarize features onto zones
- `calculate_distance` returns the distance between two latitude/longitude pairs
- `map_points_within_polygons` finds which polygon contains each point

```python
import pandas as pd
from gigaspatial import convert_to_geodataframe, buffer_geodataframe

points = pd.DataFrame({"latitude": [-1.9441], "longitude": [30.0619]})
places = convert_to_geodataframe(points)
buffered = buffer_geodataframe(places, buffer_distance_meters=500)
```

When you aggregate points or polygons, a zone with no matches has a count of zero and a missing sum (`NaN`). A sum of zero can therefore be distinguished from a zone with no matches, even with categorical zone IDs.

`buffer_distance_meters` is the argument name on `buffer_geodataframe`. Check the [processing reference](../api/processing.md) if you call the others.
