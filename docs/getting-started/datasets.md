# How data works

A dataset is a named geospatial product the library can acquire, such as WorldPop population or Google Open Buildings. Browse every built-in dataset in the [Datasets catalog](../datasets/index.md).

## Handler

A handler persists files in a data store and loads them for a source. A source is the place you load for (a country, a geometry, points, or a frame), or an explicit list of stored files.

```python
from gigaspatial import GHSLDataHandler

population = GHSLDataHandler(product="GHS_POP", year=2020, resolution=1000)
frame = population.load_into_dataframe("RWA", crop_to_source=True)
```

The first call downloads the tiles covering Rwanda. `crop_to_source=True` clips the loaded data to that source in memory. For the full caching and cropping model, see [Handlers](../concepts/handlers.md). For method signatures and options, see the [Handlers API](../api/handlers.md).

## Fetcher

A fetcher returns its result in memory and imposes no data-store layout. Publication as files or as a query does not decide this.

```python
from gigaspatial import OSMLocationFetcher

clinics = OSMLocationFetcher(country="RWA", location_types=["clinic"]).fetch_locations()
```

See the [Fetchers API](../api/fetchers.md) for method signatures and options.

## Data store

A data store is where a handler keeps its stored files. `LocalDataStore` is the default, and remote stores include `ADLSDataStore`, `SnowflakeDataStore`, and `DeltaSharingDataStore`. A client, such as `BigQueryClient`, queries a database and is not a data store.

Pass `data_store=` when you construct a handler or a generator to choose the store. Set paths and credentials in [Configuration](configuration.md), and browse all supported datasets in [Datasets](../datasets/index.md).
