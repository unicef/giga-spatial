---
hide:
  - navigation
---

# Datasets

Built-in geospatial datasets importable directly from `gigaspatial`. See [How data works](../getting-started/datasets.md) for acquisition patterns, [Handlers](../concepts/handlers.md) for caching and cropping, and [Configuration](../getting-started/configuration.md) for paths and keys.

<p class="gs-legend">
  <span class="gs-badge gs-badge--handler">Handler</span> cached in a data store
  <span class="gs-legend-sep">·</span>
  <span class="gs-badge gs-badge--fetcher">Fetcher</span> returned in memory
  <span class="gs-legend-sep">·</span>
  <span class="gs-badge gs-badge--boundaries">Boundaries</span> administrative polygons
</p>

## Population and socioeconomic

<div class="grid cards gs-catalog" markdown>

-   [**WorldPop**](../api/handlers.md#worldpop) <span class="gs-badge gs-badge--handler">Handler</span>

    Country population counts and densities, age and sex structures, school-age and under-18 rasters, and degree of urbanisation (GR1 and GR2).

    - **Data**: Raster (GeoTIFF, 100 m or 1 km)
    - **Access**: No key
    - **Class**: `WPPopulationHandler`

    [API](../api/handlers.md#worldpop) · [Country guide](../user-guide/country-datasets.md) · [Population guide](../user-guide/population-accessibility.md)

-   [**Global Human Settlement Layer (GHSL)**](../api/handlers.md#ghsl) <span class="gs-badge gs-badge--handler">Handler</span>

    JRC population (`GHS_POP`), built-up surface (`GHS_BUILT_S`), building height (`GHS_BUILT_H`), building volume (`GHS_BUILT_V`), and settlement model (`GHS_SMOD`).

    - **Data**: Raster (GeoTIFF, 10 m, 100 m, or 1 km)
    - **Access**: No key
    - **Class**: `GHSLDataHandler`

    [API](../api/handlers.md#ghsl) · [Country guide](../user-guide/country-datasets.md) · [Settlement guide](../user-guide/settlement-characterization.md)

-   [**Meta Relative Wealth Index (RWI)**](../api/handlers.md#relative-wealth-index) <span class="gs-badge gs-badge--handler">Handler</span>

    Relative wealth estimates for low- and middle-income countries published on HDX.

    - **Data**: Points or tile polygons (Quadkey zoom 14, ~2.4 km)
    - **Access**: `HDX_KEY` (optional) · `giga-spatial[hdx]`
    - **Class**: `RWIHandler`

    [API](../api/handlers.md#relative-wealth-index)

-   [**UNICEF SDGs and indicators**](../api/fetchers.md#unicef) <span class="gs-badge gs-badge--fetcher">Fetcher</span>

    Country-level child welfare and SDG indicators from the UNICEF SDMX Data Warehouse, optionally joined to administrative boundaries.

    - **Data**: Country table or admin polygons
    - **Access**: No key · `giga-spatial[unicef]`
    - **Class**: `UnicefDataFetcher`

    [API](../api/fetchers.md#unicef)

</div>

## Buildings and land cover

<div class="grid cards gs-catalog" markdown>

-   [**Google-Microsoft combined buildings**](../api/handlers.md#google-and-microsoft-buildings) <span class="gs-badge gs-badge--handler">Handler</span>

    VIDA combined Google Open Buildings V3 and Microsoft Global Building Footprints partitioned by country or S2 grid.

    - **Data**: Polygons (GeoParquet, FlatGeobuf, or PMTiles)
    - **Access**: No key
    - **Class**: `GoogleMSBuildingsHandler`

    [API](../api/handlers.md#google-and-microsoft-buildings) · [Country guide](../user-guide/country-datasets.md) · [Buildings guide](../user-guide/points-and-buildings.md)

-   [**Google Open Buildings**](../api/handlers.md#google-open-buildings) <span class="gs-badge gs-badge--handler">Handler</span>

    Building footprint polygons and points partitioned by S2 level-4 tiles.

    - **Data**: Polygons or points (S2 level-4 CSV tiles)
    - **Access**: No key
    - **Class**: `GoogleOpenBuildingsHandler`

    [API](../api/handlers.md#google-open-buildings) · [Buildings guide](../user-guide/points-and-buildings.md)

-   [**Microsoft Global Buildings**](../api/handlers.md#microsoft-buildings) <span class="gs-badge gs-badge--handler">Handler</span>

    Global ML building footprint polygons partitioned by country and Bing Quadkey zoom 9.

    - **Data**: Polygons (Quadkey zoom 9 CSV tiles)
    - **Access**: No key
    - **Class**: `MSBuildingsHandler`

    [API](../api/handlers.md#microsoft-buildings) · [Buildings guide](../user-guide/points-and-buildings.md)

-   [**Google OBT building stock**](../api/handlers.md#google-obt-building-stock) <span class="gs-badge gs-badge--handler">Handler</span>

    WorldPop Google Open Buildings Temporal annual grids (2016 to 2023) for building count, perimeter, surface, height variance, and volume.

    - **Data**: Raster (GeoTIFF, ~100 m, EPSG:4326)
    - **Access**: No key
    - **Class**: `GoogleOBTHandler`

    [API](../api/handlers.md#google-obt-building-stock)

-   [**ESA WorldCover**](../api/handlers.md#esa-worldcover) <span class="gs-badge gs-badge--handler">Handler</span>

    Global 11-class land cover map (2020 and 2021) from Sentinel-1 and Sentinel-2 imagery.

    - **Data**: Raster (GeoTIFF, 10 m, 3°×3° tiles)
    - **Access**: No key
    - **Class**: `ESAWorldCoverHandler`

    [API](../api/handlers.md#esa-worldcover)

-   [**ETH Global Canopy Height**](../api/handlers.md#eth-global-canopy-height) <span class="gs-badge gs-badge--handler">Handler</span>

    Global vegetation canopy top height and standard deviation for 2020 estimated from Sentinel-2 and GEDI lidar.

    - **Data**: Raster (GeoTIFF, 10 m, 3°×3° tiles)
    - **Access**: No key
    - **Class**: `ETHCanopyHeightHandler`

    [API](../api/handlers.md#eth-global-canopy-height)

</div>

## Terrain, hazards, and climate

<div class="grid cards gs-catalog" markdown>

-   [**NASA SRTM elevation**](../api/handlers.md#nasa-srtm) <span class="gs-badge gs-badge--handler">Handler</span>

    Global digital elevation model tiles (SRTM v3.0).

    - **Data**: Raster (1°×1° `.hgt.zip` tiles, 30 m or 90 m)
    - **Access**: `EARTHDATA_USERNAME` and `EARTHDATA_PASSWORD`
    - **Class**: `NasaSRTMHandler`

    [API](../api/handlers.md#nasa-srtm)

-   [**Copernicus CEMS river flood hazard**](../api/handlers.md#cems-river-flood-hazard) <span class="gs-badge gs-badge--handler">Handler</span>

    Global river flood inundation depth, reclassified depth, and permanent water masks across 7 return periods (10 to 500 years).

    - **Data**: Raster (tiled GeoTIFF, v2.1.2)
    - **Access**: No key
    - **Class**: `CEMSFloodHazardHandler`

    [API](../api/handlers.md#cems-river-flood-hazard)

-   [**WRI Aqueduct flood hazard**](../api/handlers.md#wri-aqueduct) <span class="gs-badge gs-badge--handler">Handler</span>

    Coastal and riverine flood inundation depth rasters for historical and future climate scenarios (RCP4.5, RCP8.5).

    - **Data**: Raster (global GeoTIFF, ~1 km / 30 arc-sec)
    - **Access**: No key
    - **Class**: `AqueductFloodHandler`

    [API](../api/handlers.md#wri-aqueduct)

-   [**GEM Global Seismic Hazard Map**](../api/handlers.md#gem-global-seismic-hazard-map) <span class="gs-badge gs-badge--handler">Handler</span>

    Global peak ground acceleration (g) with a 10% probability of exceedance in 50 years on reference rock (v2026.1; pass `crop_to_source=True`).

    - **Data**: Points (global GeoPackage, ~1.76 GB uncropped)
    - **Access**: No key
    - **Class**: `GSHMHandler`

    [API](../api/handlers.md#gem-global-seismic-hazard-map)

-   [**STORM tropical cyclone wind speeds**](../api/fetchers.md#storm-tropical-cyclone-wind-speeds) <span class="gs-badge gs-badge--fetcher">Fetcher</span>

    Global maximum tropical cyclone wind speeds (m/s) across 28 return periods (10 to 10,000 years), present day and 2050 RCP8.5.

    - **Data**: Raster (global GeoTIFF, 10 km)
    - **Access**: No key
    - **Class**: `STORMWindSpeedFetcher`

    [API](../api/fetchers.md#storm-tropical-cyclone-wind-speeds)

</div>

## Roads, places, and infrastructure

<div class="grid cards gs-catalog" markdown>

-   [**OpenStreetMap roads**](../api/handlers.md#openstreetmap-roads) <span class="gs-badge gs-badge--both">Handler / Fetcher</span>

    Directed road networks built from Geofabrik extracts (`OSMRoadsHandler`) or queried live from Overpass for smaller areas (`OSMRoadsFetcher`).

    - **Data**: Road network (directed edges in metres)
    - **Access**: No key · `giga-spatial[roads]`
    - **Class**: `OSMRoadsHandler`, `OSMRoadsFetcher`

    [Handler API](../api/handlers.md#openstreetmap-roads) · [Fetcher API](../api/fetchers.md#openstreetmap) · [Road networks guide](../user-guide/road-networks.md)

-   [**OpenStreetMap places**](../api/fetchers.md#openstreetmap) <span class="gs-badge gs-badge--fetcher">Fetcher</span>

    Points of interest (schools, clinics, hospitals, shops, amenities) and edit history queried from the Overpass API.

    - **Data**: Points or polygons (Overpass records)
    - **Access**: No key (`OVERPASS_URL` optional)
    - **Class**: `OSMLocationFetcher`

    [API](../api/fetchers.md#openstreetmap) · [OSM places guide](../user-guide/osm-places.md)

-   [**Overture Maps places**](../api/fetchers.md#overture) <span class="gs-badge gs-badge--fetcher">Fetcher</span>

    Global points of interest from the Overture Maps Places theme, queried directly from remote GeoParquet via DuckDB.

    - **Data**: Points (remote GeoParquet via DuckDB)
    - **Access**: No key · `giga-spatial[duckdb]`
    - **Class**: `OvertureAmenityFetcher`

    [API](../api/fetchers.md#overture)

-   [**Global Power Plant Database**](../api/handlers.md#global-power-plant-database) <span class="gs-badge gs-badge--handler">Handler</span>

    Grid-scale power plants worldwide from WRI, including capacity and fuel type (releases 1.1.0 to 1.3.0).

    - **Data**: Points (global CSV table)
    - **Access**: No key
    - **Class**: `GlobalPowerPlantHandler`

    [API](../api/handlers.md#global-power-plant-database)

-   [**Healthsites.io**](../api/fetchers.md#healthsites) <span class="gs-badge gs-badge--fetcher">Fetcher</span>

    Global health facility locations, attributes, and summary statistics from the Healthsites v3 API.

    - **Data**: Points (Healthsites v3 API records)
    - **Access**: `HEALTHSITES_API_KEY`
    - **Class**: `HealthSitesFetcher`

    [API](../api/fetchers.md#healthsites)

-   [**Giga schools API**](../api/fetchers.md#giga-schools) <span class="gs-badge gs-badge--fetcher">Fetcher</span>

    School locations, profiles, daily connectivity measurements, and country metadata from the external Giga API.

    - **Data**: Points or tables (Giga API records)
    - **Access**: Giga API keys (`GIGA_SCHOOL_*`, `GIGA_COUNTRIES_API_KEY`)
    - **Class**: `GigaSchoolLocationFetcher`, `GigaSchoolProfileFetcher`, `GigaSchoolMeasurementsFetcher`, `GigaCountriesFetcher`

    [API](../api/fetchers.md#giga-schools) · [Buildings guide](../user-guide/points-and-buildings.md)

</div>

## Connectivity

<div class="grid cards gs-catalog" markdown>

-   [**Ookla Speedtest Open Data**](../api/handlers.md#ookla) <span class="gs-badge gs-badge--handler">Handler</span>

    Quarterly fixed and mobile broadband performance tiles from 2019 to the latest release.

    - **Data**: Tile polygons (Parquet, Quadkey zoom 16, ~610 m)
    - **Access**: No key
    - **Class**: `OoklaSpeedtestHandler`

    [API](../api/handlers.md#ookla)

-   [**OpenCellID**](../api/handlers.md#opencellid) <span class="gs-badge gs-badge--handler">Handler</span>

    Crowd-sourced cell tower locations grouped by country and mobile country code.

    - **Data**: Points (country CSV records)
    - **Access**: `OPENCELLID_ACCESS_TOKEN`
    - **Class**: `OpenCellIDHandler`

    [API](../api/handlers.md#opencellid)

-   [**M-Lab NDT7**](../api/fetchers.md#m-lab) <span class="gs-badge gs-badge--fetcher">Fetcher</span>

    Measurement Lab NDT7 internet speed test records (from February 2020 onward) queried from BigQuery.

    - **Data**: Points or table (BigQuery NDT7 records)
    - **Access**: `GOOGLE_CLOUD_PROJECT` + GCP auth · `giga-spatial[bq]`
    - **Class**: `MLabFetcher`

    [API](../api/fetchers.md#m-lab)

-   [**PeeringDB**](../api/fetchers.md#peeringdb) <span class="gs-badge gs-badge--fetcher">Fetcher</span>

    Internet exchange and colocation facility locations and attributes from the PeeringDB API.

    - **Data**: Points (PeeringDB API, EPSG:4326)
    - **Access**: Anonymous or `PEERINGDB_API_KEY`
    - **Class**: `PeeringDBFetcher`

    [API](../api/fetchers.md#peeringdb)

</div>

## Boundaries and data platforms

<div class="grid cards gs-catalog" markdown>

-   [**Administrative boundaries**](../api/boundaries.md) <span class="gs-badge gs-badge--boundaries">Boundaries</span>

    Country and subnational boundary polygons (levels 0 to 4) from GADM 4.1, Natural Earth, geoBoundaries (HDX), GeoRepo, or a local data store.

    - **Data**: Polygons (admin levels 0 to 4, EPSG:4326)
    - **Access**: No key (GADM, Natural Earth); keys or `giga-spatial[hdx]` (GeoRepo, geoBoundaries)
    - **Class**: `AdminBoundaries`

    [API](../api/boundaries.md)

-   [**Humanitarian Data Exchange (HDX)**](../api/handlers.md#hdx) <span class="gs-badge gs-badge--handler">Handler</span>

    Any public dataset or resource published on HDX, cached in a data store and loaded into a table or geospatial frame.

    - **Data**: Varies by dataset (CSV, GeoJSON, Excel, shapefile)
    - **Access**: `HDX_KEY` (optional) · `giga-spatial[hdx]`
    - **Class**: `HDXHandler`

    [API](../api/handlers.md#hdx)

-   [**Google Earth Engine**](../api/earth-engine.md) <span class="gs-badge gs-badge--fetcher">Fetcher</span>

    Point sampling and zonal reductions over any Earth Engine `Image` or `ImageCollection`, plus 18 built-in presets.

    - **Data**: Point samples or zonal summaries (Earth Engine)
    - **Access**: `GOOGLE_CLOUD_PROJECT` + EE auth · `giga-spatial[gee]`
    - **Class**: `GEEProfiler`

    [API](../api/earth-engine.md)

</div>

??? info "Built-in Google Earth Engine presets (`GEEProfiler`)"
    These 18 datasets are registered in `GEEProfiler` (requiring `giga-spatial[gee]` and Earth Engine credentials) rather than standalone handlers:

    | Preset ID | Earth Engine collection | Resolution |
    | --- | --- | --- |
    | `merit_hydro` | `MERIT/Hydro/v1_0_1` | 92.77 m |
    | `nightlights` | `NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG` | 463.83 m |
    | `global_human_modification` | `CSP/HM/GlobalHumanModification` | 1000 m |
    | `population` | `CIESIN/GPWv411/GPW_Population_Density` | 927.67 m |
    | `ghsl_built_up` | `JRC/GHSL/P2023A/GHS_BUILT_S` | 100 m |
    | `building_height` | `JRC/GHSL/P2023A/GHS_BUILT_H` | 100 m |
    | `building_footprints` | `GOOGLE/Research/open-buildings/V3/polygons` | 0.5 m |
    | `dynamic_world` | `GOOGLE/DYNAMICWORLD/V1` | 10 m |
    | `landcover_modis` | `MODIS/061/MCD12Q1` | 500 m |
    | `ndvi` | `MODIS/061/MOD13Q1` | 250 m |
    | `elevation` | `USGS/SRTMGL1_003` | 30 m |
    | `precipitation` | `UCSB-CHG/CHIRPS/DAILY` | 5566 m |
    | `surface_temp` | `ECMWF/ERA5_LAND/HOURLY` | 11132 m |
    | `soil_moisture` | `NASA/SMAP/SPL3SMP_E/006` | 9000 m |
    | `water_occurrence` | `JRC/GSW1_4/GlobalSurfaceWater` | 30 m |
    | `flood_history` | `GLOBAL_FLOOD_DB/MODIS_EVENTS/V1` | 250 m |
    | `flood_risk` | `JRC/CEMS/GLOFAS/FloodHazard_v2_1` | 30 m |
    | `active_fires` | `FIRMS` | 375 m |

## Satellite imagery downloaders

For saving static satellite tiles directly into a data store (with no source-loading step), GigaSpatial also provides `MapboxImageDownloader` and `MaxarImageDownloader`. See [Image downloaders](../api/image-downloaders.md).
