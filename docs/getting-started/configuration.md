# Configuration

Paths and credentials come from environment variables. To keep them in a `.env` file, name the file before you import `gigaspatial`:

```bash
export GIGASPATIAL_ENV_FILE=.env
```

A relative path starts at the current directory, and `~` is expanded. A missing file raises `FileNotFoundError`. An environment variable wins over the same name in the file.

In a notebook, set it in the first cell and restart the kernel if `gigaspatial` is already imported:

```python
import os

os.environ["GIGASPATIAL_ENV_FILE"] = ".env"
```

`gigaspatial` does not read a `.env` file you have not named. If it finds one in the current directory, it warns and leaves it unread.

## Data directory

| Variable | Default | What it holds |
| --- | --- | --- |
| `ROOT_DATA_DIR` | `.` | The directory the others sit under |
| `BRONZE_DIR` | `bronze` | Files a handler has downloaded |
| `SILVER_DIR` | `silver` | Files you have processed |
| `GOLD_DIR` | `gold` | Results you keep |
| `CACHE_DIR` | `cache` | Temporary files |

A handler builds its own folder under `BRONZE_DIR`. With `ROOT_DATA_DIR=/data`, WorldPop files land in `/data/bronze/worldpop`.

## Credentials

Set these only for the datasets you use. WorldPop, GHSL, OpenStreetMap, Ookla, and PeeringDB do not need a key for ordinary access.

| Variable | Used by |
| --- | --- |
| `MAPBOX_ACCESS_TOKEN` | Mapbox images |
| `MAXAR_API_KEY` | Maxar images |
| `EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD` | NASA SRTM |
| `OPENCELLID_ACCESS_TOKEN` | OpenCellID |
| `HEALTHSITES_API_KEY` | Healthsites.io |
| `PEERINGDB_API_KEY` | PeeringDB facilities. Empty sends an anonymous request. |
| `GEOREPO_API_KEY`, `GEOREPO_USER_EMAIL` | UNICEF GeoRepo boundaries |
| `HDX_KEY` | Humanitarian Data Exchange (HDX) and Meta Relative Wealth Index (RWI) |
| `GIGA_SCHOOL_LOCATION_API_KEY` | Giga school locations |
| `GIGA_SCHOOL_PROFILE_API_KEY` | Giga school profiles |
| `GIGA_SCHOOL_MEASUREMENTS_API_KEY` | Giga school connectivity measurements |
| `GOOGLE_CLOUD_PROJECT`, `GOOGLE_SERVICE_ACCOUNT`, `GOOGLE_SERVICE_ACCOUNT_KEY_PATH` | Google Earth Engine |
| `ADLS_CONNECTION_STRING`, `ADLS_CONTAINER_NAME` | Azure Data Lake |

Printing or dumping `gigaspatial.config.config` shows a credential that is set as `***`. The same goes for `DB_CONFIG` and any setting `Config` does not declare. Reading the attribute, as in `config.HDX_KEY`, returns the value.

## Services

| Variable | Default | Used by |
| --- | --- | --- |
| `OVERPASS_URL` | `https://overpass-api.de/api/interpreter` | OpenStreetMap POIs and road networks. Set a mirror when the main server is down. |
| `HDX_USER_AGENT` | `giga-spatial/1.0` | Humanitarian Data Exchange (HDX) API requests. |

## Data stores

`LocalDataStore` is the default. `ADLSDataStore`, `SnowflakeDataStore`, and `DeltaSharingDataStore` are the remote stores. Pass one as `data_store=` to a handler or a generator. They are documented in the [API reference](../api/data-stores.md).

`LocalDataStore("/data/project")` is confined to that directory: a path that leads outside it, through `..`, an absolute path, or a symlink, raises `ValueError`. `LocalDataStore()` can open any local path. Give it a directory when paths come from a user, a model, or a web request.

A handler writes under its `base_path`, which follows `ROOT_DATA_DIR`. With a confined store, keep `ROOT_DATA_DIR` relative, or inside the store's directory.
