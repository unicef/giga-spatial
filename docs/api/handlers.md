# Handlers

A handler persists a dataset's files in a data store and loads them for a source. Construct the handler, then call `load_data`, `load_into_dataframe`, or the method named below. The shared machinery is documented in the [handler base](handler-base.md), not on these pages.

```python
from gigaspatial import GHSLDataHandler, WPPopulationHandler
from gigaspatial.handlers import GHSLDataConfig, GHSLDataDownloader, GHSLDataReader
```

Every handler is importable from `gigaspatial`. Its config, downloader, and reader are in `gigaspatial.handlers`. A handler takes its config fields as keyword arguments, so most scripts only need the handler.

## GHSL

::: gigaspatial.handlers.ghsl.GHSLDataHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info
        - load_into_dataframe
        - load_into_geodataframe

## WorldPop

::: gigaspatial.handlers.worldpop.WPPopulationHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info
        - load_into_dataframe
        - load_into_geodataframe

## Google OBT building stock

`GoogleOBTHandler` loads WorldPop's Google Open Buildings Temporal grids, release `v1_2_S`, building-presence threshold `T_0_5`. Each file is one country, one year, and one measurement: building count, total perimeter, surface, height variance, or volume, at about 100 m in EPSG:4326. `layer` is required. `year` defaults to 2023 and accepts 2016–2023. A source is a country name or code. `load_data` returns a `TifProcessor`. A country file is already that country, so it is not cropped. Licence: CC BY 4.0. DOI: [10.5258/SOTON/WP00887](https://dx.doi.org/10.5258/SOTON/WP00887).

```python
from gigaspatial import GoogleOBTHandler

buildings = GoogleOBTHandler(layer="count", year=2023).load_data("RWA")
```

::: gigaspatial.handlers.google_obt.GoogleOBTHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info

## Google Open Buildings

::: gigaspatial.handlers.google_open_buildings.GoogleOpenBuildingsHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info
        - load_points
        - load_polygons

## Microsoft buildings

::: gigaspatial.handlers.microsoft_global_buildings.MSBuildingsHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info

## Google and Microsoft buildings

::: gigaspatial.handlers.google_ms_combined_buildings.GoogleMSBuildingsHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info
        - load_centroids

## HDX

::: gigaspatial.handlers.hdx.HDXHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info
        - load_all_resources

## Relative Wealth Index

::: gigaspatial.handlers.rwi.RWIHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info
        - load_as_geodataframe

## Ookla

::: gigaspatial.handlers.ookla_speedtest.OoklaSpeedtestHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info

## OpenCellID

::: gigaspatial.handlers.opencellid.OpenCellIDHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info
        - load_as_geodataframe

## NASA SRTM

::: gigaspatial.handlers.nasa.srtm.NasaSRTMHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info

## CEMS river flood hazard

::: gigaspatial.handlers.cems.flood_hazard.CEMSFloodHazardHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info

## ESA WorldCover

`ESAWorldCoverHandler` loads ESA WorldCover land cover maps at 10 m from the public `esa-worldcover` S3 bucket (no sign-in). The map comes in 3x3 degree GeoTIFF tiles in EPSG:4326, with one `uint8` band of class codes and 0 as nodata. `year` is 2021 (algorithm v200) by default, or 2020 (v100). The two years were made with different algorithm versions, so most differences between them come from the algorithm, not from change on the ground. A geometry or a country resolves to the land tiles it intersects, and `load_data` returns a `TifProcessor` per tile, or one merged processor with `merge_rasters=True`. `ESAWorldCoverClass` maps the 11 class codes to their names.

```python
from shapely.geometry import Point
from gigaspatial import ESAWorldCoverHandler
from gigaspatial.handlers import ESAWorldCoverClass

# Land cover within about 1 km of a tower site near Merthyr Tydfil, Wales.
handler = ESAWorldCoverHandler()
tile = handler.load_data(Point(-3.38, 51.75).buffer(0.01), crop_to_source=True)
with tile.open_dataset() as dataset:
    built_up_share = (dataset.read(1) == ESAWorldCoverClass.BUILT_UP).mean()
```

Licence: CC BY 4.0. Maps that use the data must carry `handler.config.attribution`, which for 2021 reads "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium". Publications cite `handler.config.doi`: [10.5281/zenodo.7254221](https://doi.org/10.5281/zenodo.7254221) for 2021, [10.5281/zenodo.5571936](https://doi.org/10.5281/zenodo.5571936) for 2020.

The tile helpers `tile_name`, `tile_bounds`, `tiles_for_geometry` and `load_tile_names` in `gigaspatial.handlers.esa_worldcover` work for any dataset on the same 3x3 degree grid.

::: gigaspatial.handlers.esa_worldcover.ESAWorldCoverHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info

::: gigaspatial.handlers.esa_worldcover.ESAWorldCoverClass
    options:
      show_source: false

## ETH Global Canopy Height

`ETHCanopyHeightHandler` loads the ETH Global Canopy Height 2020 map at 10 m from ETH Zurich's libdrive share (no sign-in). Canopy top height was estimated from Sentinel-2 images with a model trained on GEDI lidar. The map uses the same 3x3 degree tiles as ESA WorldCover, in EPSG:4326, with one `uint8` band of whole metres. A geometry or a country resolves to the land tiles it intersects, and `load_data` returns a `TifProcessor` per tile, or one merged processor with `merge_rasters=True`. Pass `layer="sd"` for the standard deviation of each estimate, also in metres.

255 is nodata. The publisher set built-up areas, snow and ice, permanent water, and pixels without a WorldCover 2020 class to 255, so a clinic in a town centre reads as nodata. A value of 0 is an estimate of no canopy. A source over open sea has no tiles, and `load_data` logs a warning and returns `None`.

```python
from shapely.geometry import Point
from gigaspatial import ETHCanopyHeightHandler

# Canopy height within about 1 km of a tower site near Merthyr Tydfil, Wales.
handler = ETHCanopyHeightHandler()
site = Point(-3.38, 51.75).buffer(0.01)
height = handler.load_data(site, crop_to_source=True)
sd = handler.load_data(site, crop_to_source=True, layer="sd")
with height.open_dataset() as dataset:
    metres = dataset.read(1, masked=True)
```

Licence: CC BY 4.0. Publications and products cite the article, `handler.config.attribution`: Lang, N., Jetz, W., Schindler, K. & Wegner, J. D. (2023). A high-resolution canopy height model of the Earth. *Nature Ecology & Evolution* 7, 1778–1789. They also cite the dataset, `handler.config.doi`: [10.3929/ethz-b-000609802](https://doi.org/10.3929/ethz-b-000609802).

`base_url` is the folder that holds the tiles. To use a mirror, keep the share's layout, with `ETH_GlobalCanopyHeight_10m_2020_mosaic_Map.vrt` in the folder above the tiles.

::: gigaspatial.handlers.eth_canopy_height.ETHCanopyHeightHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info

## OpenStreetMap roads

`OSMRoadsHandler` returns a [`SpatialNetwork`](network.md) built from Geofabrik's extracts, the same network [`OSMRoadsFetcher`](fetchers.md) returns for the same area. It needs `pip install "giga-spatial[roads]"`; the [road networks guide](../user-guide/road-networks.md#whole-countries) explains which extracts a source uses and how they are stored.

::: gigaspatial.handlers.osm.roads.OSMRoadsHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info

::: gigaspatial.handlers.osm.roads.OSMRoadsResolveOptions
    options:
      show_source: false
      members: false

::: gigaspatial.handlers.osm.roads.OSMRoadsReadOptions
    options:
      show_source: false
      members: false

## Global Power Plant Database

::: gigaspatial.handlers.wri.global_power_plant.GlobalPowerPlantHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info

## GEM Global Seismic Hazard Map

`GSHMHandler` loads the GEM Global Seismic Hazard Map v2026.1. The map is one global point layer of peak ground acceleration (g) with a 10% probability of exceedance in 50 years, for reference rock (Vs30 800 m/s), including the oceans. Licence: CC BY-NC-SA 4.0. A source resolves to that single file. `crop_to_source=True` reads points inside the search geometry's bounds, then keeps the points that intersect the geometry. An uncropped load reads the full layer, about 1.76 GB.

```python
from shapely.geometry import box

from gigaspatial import GSHMHandler

kigali = box(29.9, -1.95, 30.2, -1.85)
frame = GSHMHandler().load_data(kigali, crop_to_source=True)
```

::: gigaspatial.handlers.gshm.GSHMHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info

## WRI Aqueduct

::: gigaspatial.handlers.wri.aqueduct_flood.AqueductFloodHandler
    options:
      show_source: false
      inherited_members: true
      members:
        - load_data
        - download_and_load
        - ensure_data_available
        - get_available_data_info
        - load_into_dataframe
        - load_into_geodataframe
