# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added

-   Local MCP server, installed with `pip install "giga-spatial[mcp]"`. An MCP client can count population or buildings in an area, including a single administrative boundary, enrich points, route over roads, and check radio links. It works offline on datasets downloaded with `python -m gigaspatial.mcp fetch`. When a tool rejects a value the user chose, its error hint tells the client to explain why and ask before changing it.

-   An agent skill ships inside the package at `gigaspatial/skills/gigaspatial/SKILL.md`. It helps coding agents write GigaSpatial code for grids and population, points and buildings, road networks, and radio links.

### Changed

-   **Breaking:** `aggregate_polygons_to_zones(..., predicate="fractional")` now rejects every aggregation method except `"sum"` when `value_columns` are given (including inside a dict or on empty inputs), raising `ValueError`. Because fractional aggregation scales each value by the overlap area fraction, methods such as `"mean"`, `"median"`, `"max"`, `"min"`, and `"count"` on value columns gave wrong results or failed; use `"intersects"` or `"within"` for those instead. Counting polygons with `value_columns=None` is unchanged. `BaseViewGenerator.map_polygons`, `PoiViewGenerator.map_zonal_stats`, and `map_wp_pop(..., project="degree_of_urbanization")` (which aggregates with `"median"`) raise the same `ValueError` early, and the sub-pixel warning for `degree_of_urbanization` no longer suggests `"fractional"`. Invalid source polygons are now repaired with `make_valid()` before measuring `orig_area`, keeping only polygonal parts and skipping zero-area geometries with a warning, so self-intersecting polygons no longer inflate area fractions above 1.

-   **Breaking:** `gigaspatial` no longer reads `.env` from the current directory. To keep loading it, set `GIGASPATIAL_ENV_FILE=.env` (or another path) before importing `gigaspatial`. Without it, credentials kept only in `.env` are empty and `ROOT_DATA_DIR` goes back to `.`, so handlers may download files again under the current directory. A warning appears at import when a `.env` file is there but the variable is not set. `Config(_env_file=...)` still works.

-   **Breaking:** `LocalDataStore(base_path)` raises `ValueError` for any path outside `base_path`. A handler given such a store fails if its own `base_path` or `ROOT_DATA_DIR` points elsewhere; it used to write there. `LocalDataStore()` still opens any local path, but `LocalDataStore("")` is now confined to the current directory.

-   **Breaking:** `MapboxImageDownloader`, `SnowflakeDataStore`, `ADLSDataStore`, and `DBConnection` read credentials left as `None` from `config` when they are created. Passing `None` used to mean no credential; pass `""` for that, for example `ADLSDataStore(connection_string="", ...)` to use a SAS token while `ADLS_CONNECTION_STRING` is set. The `DBConnection.DB_CONFIG` class attribute is gone; use `config.DB_CONFIG`.

-   `PoiViewGenerator.map_wp_pop` now logs a warning when `predicate="intersects"` (including the buffered-POI default) is used with `map_radius_meters <= 2 * resolution`, explaining that `all_touched=True` overcounts population at small radii and suggesting `resolution=100` with `predicate="centroid_within"`, or `predicate="fractional"` at 1000 m. Default parameter values are unchanged.

-   `aggregate_points_to_zones` now indexes the points and queries with the zone polygons for `"intersects"` and other invertible predicates, instead of calling `gpd.sjoin(points, zones)` which tested each point against unprepared polygons. On 200,000 points against a 20,000-vertex polygon with `"intersects"`, runtime drops from 11.9 s to 0.25 s; on 1,000,000 points against 27,077 H3 cells it stays around 0.62 s. Output values, dtypes, row order, and the `"within"` and unmapped predicate paths are unchanged.

-   `WorldPopRestClient` deprecates the unused `stats_url` argument (which pointed to the retired WorldPop v1 stats endpoint) and removes the `stats_url` attribute. Passing `stats_url` still works for one release and emits a `DeprecationWarning`.

### Fixed

-   `read_kmz` no longer loads every layer when the requested `layer` is missing from a KML file. It skips that file, and raises `ValueError` if no KML in the archive has the layer. ([#149](https://github.com/unicef/giga-spatial/pull/149), thanks @edengilbertus)

-   `detect_coordinate_columns` now ignores columns that match both latitude and longitude keywords, such as `lat-lon`. They used to stay in the list of longitude candidates. ([#149](https://github.com/unicef/giga-spatial/pull/149), thanks @edengilbertus)

-   `aggregate_points_to_zones` and `aggregate_polygons_to_zones` now leave sums missing for unmatched zones with categorical IDs on pandas 2, consistent with pandas 3. Counts still default to zero.

-   `GoogleMSBuildingsHandler.load_centroids` now decodes GeoArrow-encoded GeoParquet geometry columns (in addition to WKB binary), handles empty Parquet files, and falls back to returning centroids in memory with a warning when writing `*_centroids.npz` fails with `PermissionError` or `OSError` (for example in a read-only data directory). `GoogleMSBuildingsEngine.count_buildings_in_zones` and `GoogleMSBuildingsEngine.nearest_buildings_to_pois` now raise `RuntimeError` with the failing file path when `load_centroids` fails instead of silently returning zero counts or `inf` distances.

-   H3, S2 and Mercator grid filters now retain matching cells when given an iterator or generator. ([#134](https://github.com/unicef/giga-spatial/pull/134), thanks @AndreLBGit)

-   `H3Hexagons.from_geometry` now deduplicates H3 cells in order, so multi-part geometries whose parts overlap the same cells no longer make `H3ViewGenerator` fail with a duplicate zone-ID `ValueError`. Bumped the `h3` dependency floor to `>=4.5.1` for upstream `h3-py` fixes on multi-polygon duplicates, empty polygons, closed rings, and antimeridian handling.

-   `PoiViewGenerator.find_nearest_buildings` now masks `nearest_building_distance_m` to `NaN` when the nearest building in the loaded file or tile is farther than `search_radius` (with `find_nearest_globally=False`), matching `building_within_{search_radius}m == False` and the user guide. Global searches (`find_nearest_globally=True`) are unchanged.

-   Fixed the `WPPopulationConfig.release` field description, which still described GR2 as `pop only` instead of covering `pop` and `age_structures` (including `under_18`). `WPPopulationConfig._extracted_tifs` now returns sorted paths and ignores `.tif` files inside child directories on recursive data stores.

-   `BaseHandlerDownloader` now retries data units that fail in the parallel download pass with a transient error (`requests.ConnectionError`, `Timeout`, `ChunkedEncodingError`, or HTTP 429, 500, 502, 503, and 504) up to two more times sequentially with backoff, and logs a warning before each retry instead of immediately failing `ensure_data_available`. Non-transient errors (such as HTTP 404) are not retried. `extract_zip_to_store` also removes any members already written if zip extraction fails midway.

### Security

-   `LocalDataStore(base_path)` blocks `..`, absolute paths, and symlinks that lead outside `base_path`, in every method.

-   `Config` shows credentials, `DB_CONFIG`, and undeclared settings as `***` in `repr()`, `model_dump()`, and `model_dump_json()`, and its validation errors leave out the input. Attributes still return plain strings. `Config(**config.model_dump())` therefore no longer copies credentials.

-   Credentials from `Config` no longer appear in the signatures or class attributes of the handlers, fetchers, image downloaders, and data stores that use them, where `help()` and tools that inspect signatures could show them. `NasaSRTMConfig` leaves its password out of `repr()`.

-   `MaxarConfig` shows `api_key`, `bearer_token`, and tokens in `base_url` as `***` in `model_dump()` and `model_dump_json()`, as it already did in `repr()`.

### Documentation

-   New user guide page for the MCP server.

-   `docs/llms.txt` now covers everything `gigaspatial` exported in v0.15.0, the spatial network and terrain and RF pages, and the API pages, and describes handlers and fetchers as the glossary does.

## [v0.15.0] - 2026-12-24

### Added

-   Added `SpatialNetwork.add_edge_speeds()` and `SpatialNetwork.add_edge_travel_times()`, which write each edge's speed (`speed_kph`, in km/h) and travel time (`travel_time`, in seconds) without osmnx or networkx. Pass `weight="travel_time"` to a routing method to route by time; the default weight stays `length`. Speeds come from the `maxspeed` tag, or are filled in by road type. `use_maxspeed=False` uses only the speeds you give, for walking or cycling, and `connection_speed` sets the speed of the links from points to roads and between separate parts. The rules are in [Travel times](https://unicef.github.io/giga-spatial/latest/concepts/spatial-networks/algorithms/#travel-times), and the reasons in [ADR 0019](https://unicef.github.io/giga-spatial/latest/adr/0019-edge-speeds-and-travel-times/). ([#128](https://github.com/unicef/giga-spatial/pull/128))

-   `SpatialNetwork.add_edge_speeds` reads country-specific `maxspeed` values as the limit they stand for, such as 50 km/h for `DE:urban`. The 147 limits are copied from osmnx 2.2.0, whose MIT licence is now in `NOTICE`. Codes without a limit in the table, such as `RW:urban`, count as missing. ([#128](https://github.com/unicef/giga-spatial/pull/128))

-   Verified the 19 P.1812-8 SG3 validation fixtures against ITU-R WP 3M's v8.0 validation archive (recorded in `NOTICE` and `docs/concepts/terrain-and-rf/accuracy-and-pitfalls.md`), added two offline synthetic delta-Bullington regression tests covering three branch combinations from ITU's v13.2 examples, and added a Step 2a reconciliation note at the top of `benchmarks/rf_p1812/results.md`. ([#124](https://github.com/unicef/giga-spatial/issues/124)), ([#126](https://github.com/unicef/giga-spatial/pull/126))

-   Added `SpatialNetwork.nearest_targets_subnetwork(origins, targets, k=1, max_distance=None, weight=None, directed=None, simplify=True, return_pairs=False)`, the union of one shortest path from each origin to each of its `k` nearest targets, so every selected pair keeps its network distance. `k=None` selects every target within `max_distance`, `return_pairs=True` also returns an `origin`, `target`, `distance` table, and one-way roads count unless `directed=False`. Existing methods and defaults are unchanged. The contract is in ADR 0018. ([#122](https://github.com/unicef/giga-spatial/pull/122))

### Changed

-   `SpatialNetwork.simplify` now adds up an edge column named `travel_time` (seconds) without it being named in `sum_columns`; it used to take the length-weighted mean unless `travel_time` was the network's weight. A joined edge's `speed_kph` is now its length divided by its time, not the mean of the speeds. Without a `travel_time` column, the time comes from each part's length and speed. If a part has no time, the joined edge has no time or speed. `connecting_subnetwork`, `nearest_targets_subnetwork`, and connection plans contract their results the same way. The reasons are in ADR 0019. ([#128](https://github.com/unicef/giga-spatial/pull/128))

-   `SpatialNetwork.insert_points` shares a split road's `travel_time` between its pieces in proportion to length, whatever the network's weight is; each piece used to get the whole road's time unless `travel_time` was the weight. Edges added by `insert_points`, `connect_points`, and `connect_components` no longer get a `travel_time` or `speed_kph` equal to their length in meters when that column is the network's weight. They have neither, so routing by time raises until they are given a `travel_time`. ([#128](https://github.com/unicef/giga-spatial/pull/128))

-   `build_road_network(..., simplify=True)` cuts each OSM way where ways meet, end, or turn back before it builds the network, instead of building the raw network with every OSM node and simplifying that. On Rwanda's extract, `drive_service` takes 6.2 s instead of 15.3 s and `walk` 10.4 s instead of 27.0 s. The network is the same, including edge order and keys; lengths can differ in their last digits (at most 1.5e-11 m on Rwanda and Guyana), so stored networks are not rebuilt. ([#127](https://github.com/unicef/giga-spatial/pull/127))

-   `OSMRoadsHandler` no longer saves an extract's `-raw` network when it builds the `-simplified` one. The raw network is built and saved the first time a load needs it: a cropped load, one that combines several extracts, or `simplify=False`. That first load reads the extract again. A raw network that is already stored is still used to make the simplified one. ([#127](https://github.com/unicef/giga-spatial/pull/127))

### Fixed

-   `PoiViewGenerator.map_zonal_stats` accepts polygon `GeoDataFrame` inputs with `map_radius_meters=None`. `predicate` now defaults to `None` and is resolved by `map_polygons`: bare points of interest read the polygon they sit on (`"at_point"`), and a call with `map_radius_meters` still defaults to `"intersects"`. Point `GeoDataFrame` inputs still require `map_radius_meters`. ([#130](https://github.com/unicef/giga-spatial/pull/130))

-   `SpatialNetwork.shortest_paths(geometry=True)` gives `length` in meters for every weight. Before, `length` held the total of the weight, so `length` changes for routes found with a weight other than `length`. That total is now in a new `distance` column, between `length` and `nodes`. For routes found by `length`, the values stay the same and the two columns are equal. ([#128](https://github.com/unicef/giga-spatial/pull/128))

-   `SpatialNetwork.to_networkx()` now mirrors `metadata["build"]["simplified"]` to top-level `G.graph["simplified"]` when not already set, so `osmnx.simplify_graph` raises `GraphSimplificationError` on already-simplified exports instead of failing with `TypeError`. ([#125](https://github.com/unicef/giga-spatial/pull/125))

-   The GHSL tile grid loader checks that the download is a zip archive before reading it. When JRC answers with something else, such as an HTML maintenance page sent with HTTP 200, it raises `ValueError` naming the URL, the final URL and the content type, instead of failing inside pyogrio. ([#123](https://github.com/unicef/giga-spatial/pull/123))

### Documentation

-   Added a docs page, [SpatialNetwork and OSMnx](https://unicef.github.io/giga-spatial/latest/concepts/spatial-networks/osmnx/), on when to use each library, how to convert between them, and how their times and memory compare on Djibouti, Rwanda, and Senegal and Gambia. ([#129](https://github.com/unicef/giga-spatial/pull/129))

## [v0.14.0] - 2026-12-21

### Added

-   Added `crs`, `masked`, and `band` keyword arguments to `TifProcessor.sample_by_coordinates`. `crs` reprojects the points from that CRS to the raster's CRS, and raises `ValueError` on a raster without a CRS. `masked=True` returns `float64` with NaN at nodata pixels (including NaN nodata) and at points outside the raster, using the dataset mask; in `rgba` mode the red, green, and blue channels are also NaN where band 4 is 0, and colour modes return a dict of float arrays. `band` reads one band as a 1D array in every mode. The defaults keep today's results. `TifProcessor.nodata` is now typed `Optional[float]`, matching what rasterio returns (it was annotated `int`). ([#112](https://github.com/unicef/giga-spatial/pull/112))

-   Added `ViewshedResult.plot()`, an interactive Plotly figure of a viewshed (`visible` or `clearance_m`) with optional target points. ([#106](https://github.com/unicef/giga-spatial/pull/106))

-   **Pure-NumPy single-observer viewshed and 1-core timing benchmark (`gigaspatial/processing/elevation/viewshed.py`, `gigaspatial/processing/elevation/__init__.py`, `benchmarks/elevation_viewshed/speed.py`, `docs/api/processing.md`)** ([#104](https://github.com/unicef/giga-spatial/pull/104))
    -   Added `ViewshedConfig` (`extra="forbid"`, `max_cells=4_500_000`), frozen `ViewshedResult` (`visible`, `clearance_m`, `transform`, `crs`, `bounds`, `metadata`, `.to_tif()`, `.to_tif_processor()`, `.sample_points()`), and `ViewshedAnalyzer` (`__init__`, `from_manager`, `analyze`, `analyze_grid`), exported lazily from `gigaspatial.processing.elevation` with zero clutter handler imports.
    -   Implemented a pure-NumPy R2 geometric radial sweep (`n_radials >= perimeter cell count`) and Fresnel-zone polar sweep (reusing public `fresnel_radius`) over a local Azimuthal Equidistant metric grid with `k`-factor Earth curvature (`"fixed"` or `"itu-r-p453"`) and optional raster, array, or callable clutter inputs.
    -   Added `benchmarks/elevation_viewshed/speed.py` verifying the 1-core timing gates: Gate A (30 km at 30 m geometric LOS, `2001 x 2001`, `<= 5.0` s) and Gate B (15 km at 30 m Fresnel at 5800 MHz, `1001 x 1001`, `<= 15.0` s).

-   **Public `fresnel_radius` in `gigaspatial.processing.elevation` (`gigaspatial/processing/elevation/los_analyzer.py`, `gigaspatial/processing/elevation/__init__.py`, `docs/api/processing.md`)** ([#103](https://github.com/unicef/giga-spatial/pull/103))
    -   Exported `fresnel_radius(distances_km, total_distance_km, frequency_mhz, zone_number=1)` lazily from `gigaspatial.processing.elevation` (not from top-level `gigaspatial`) and added `LOSAnalyzer.fresnel_radius(...)`, keeping `wavelength_m = 300.0 / frequency_mhz` and `LOSAnalyzer._fresnel_radius` as an internal wrapper.
    -   Added strict `ValueError` validation on `frequency_mhz`, `total_distance_km`, `zone_number`, and `distances_km`, and updated `docs/scripts/rf_link_analysis_figures.py` to call `fresnel_radius`.

-   **Confirmatory UK Ofcom clutter benchmark (`benchmarks/rf_p1812/ofcom_accuracy.py`, `benchmarks/rf_p1812/results.md`, `benchmarks/rf_p1812/README.md`, `docs/concepts/terrain-and-rf/accuracy-and-pitfalls.md`)** ([#102](https://github.com/unicef/giga-spatial/pull/102))
    -   Added `--clutter none|global_stack|table2` through `PathProfileBuilder` (tiles cached under `benchmarks/rf_p1812/.cache/clutter/`), side-by-side `R = 0` vs global-stack clutter reporting, 5850.00 MHz land-cover stratification, reporting-only diagnostics (`R[1]`/`R[n-2]`, Table-2-only, 15 m grid offset), and automatic pre-registered gate checks.
    -   Recorded the measured scorecard (1 of 13 gates passed; `+13.02` dB / `+13.61` dB positive bias from SRTM partial-DSM double-counting, near-terminal `R[n-2]` diffraction at 1.5 m RX, and ETH canopy height over rural cropland/grassland) in `results.md` and `docs/concepts/terrain-and-rf/accuracy-and-pitfalls.md`.

-   **Experimental global P.1812 clutter stack (`gigaspatial/processing/rf/clutter.py`, `gigaspatial/processing/rf/link_budget.py`, `docs/api/rf.md`, `docs/concepts/terrain-and-rf/p1812-and-clutter.md`)** ([#105](https://github.com/unicef/giga-spatial/pull/105))
    -   Added `GlobalStackClutterSource` (lazily exported from `gigaspatial.processing.rf`) and wired `clutter="global_stack"` into `PathProfileBuilder` and `LinkBudgetAnalyzer`, combining `ESAWorldCoverHandler(year=2020)`, `ETHCanopyHeightHandler()` (`layer="height"`), and `GHSLDataHandler(product="GHS_BUILT_H_ANBH", year=2018, resolution=100)` with fixed ITU-R P.1812 Table 2 fallbacks (`80`/`70` -> `0.0` m; `50` -> GHSL `ANBH` when `> 0.0` m else `10.0` m; other classes -> ETH when `!= 255` else `15.0` m for `10`/`95` and `0.0` m otherwise).
    -   Passing `clutter="global_stack"` keeps endpoint clutter at `0.0` m while preserving `land_cover_class` at every sample, suppresses the `>= 3000` MHz missing-clutter warning, and records `clutter_skipped=False` and `clutter_stack` in metadata.
    -   Constructing `GlobalStackClutterSource` emits one `UserWarning` per process: the stack is experimental, must be paired with bare-earth `h`, and biased loss by about +13 dB on SRTM in the UK Ofcom benchmark. With SRTM, use `clutter=None` (`R = 0`).
    -   Documented global-stack usage, dataset attributions/DOIs, the SRTM partial-DSM double-counting caveat (including `hts`/`hrs`), the ITU-R P.1812-8 Section 3.3 coastal zone caveat, and the 3000 MHz GigaSpatial heuristic, and corrected docstrings in `p1812.py` and `ghsl.py`.

-   **Metric SRTM profile spacing, `PathProfileBuilder`, and custom clutter inputs (`gigaspatial/processing/elevation/srtm_manager.py`, `gigaspatial/processing/rf/clutter.py`, `gigaspatial/processing/rf/profile.py`, `gigaspatial/processing/rf/link_budget.py`)** ([#100](https://github.com/unicef/giga-spatial/pull/100))
    -   Extended `SRTMManager.get_elevation_profile` with `spacing_m` (mutually exclusive with explicit `num_points`, computing `max(5, round(distance_km * 1000 / spacing_m) + 1)` samples) and `interpolate_voids` with `max_void_gap=10` (raising `ValueError` on all-NaN profiles or longer void runs). Existing `SRTMManager`, `LOSAnalyzer`, and `"itu_p526"` defaults stay unchanged.
    -   Added `PathProfileBuilder`, `ClutterSource`, `RasterClutterSource` (continuous meter rasters or categorical rasters with `class_heights`), `CallableClutterSource`, and `ClutterSample` lazily in `gigaspatial.processing.rf`, keeping `gigaspatial.processing.elevation` free of clutter handlers. Profiles default to `spacing_m=30.0` (warning on `spacing_m < 30.0` with clutter per ITU-R P.1812-8 Section 3.2.1), keep SRTM surface-model elevation untouched as `h`, attach nullable `Int64` `land_cover_class` at all samples when categorical, zero `clutter_height_m` at endpoints `0` and `-1`, and record ignored endpoint clutter plus `zone_source`, `dct_km`, and `dcr_km` in metadata.
    -   Wired `clutter`, `class_heights`, and the `spacing_m=30.0` default under `propagation_model="p1812"` into `LinkBudgetAnalyzer`, propagating clutter provenance, ignored endpoint clutter, `zone_source`, `dct_km`, and `dcr_km` into `LinkBudgetResult.metadata`.

-   **ITU-R P.1812-8 integration in `LinkBudgetAnalyzer` and batch `on_error` (`gigaspatial/processing/rf/link_budget.py`, `gigaspatial/processing/rf/_batch.py`, `docs/api/rf.md`, `docs/concepts/terrain-and-rf/p1812-and-clutter.md`)** ([#99](https://github.com/unicef/giga-spatial/pull/99))
    -   Added `propagation_model` (`"itu_p526"` default, `"p1812"`), `p1812_time_pct` (default `50.0`), `p1812_location_pct` (default `50.0`), and `p1812_sigma_location_db` (default `0.0`) to `LinkBudgetConfig`, rejecting non-default `p1812_*` values under `"itu_p526"` and `diffraction="knife_edge"` under `"p1812"` with `ValueError`.
    -   Wired `"p1812"` through `analyze_profile`, `analyze`, `analyze_pairs`, `analyze_point_sets`, and `as_bridge_filter` with strict `ValueError` domain checks (`frequency_mhz` in `[30.0, 6000.0]`, linear `"H"` or `"V"` polarization, `tx_height_m` and `rx_height_m` in `[1.0, 3000.0]`) and no fallback to P.526.
    -   Under `"p1812"`, set `path_loss_db = p1812.basic_transmission_loss_db + (gas_loss_db or 0.0)`, attached `p1812_result` on `LinkBudgetResult` (`None` under `"itu_p526"`), kept P.530 multipath and rain availability accounting intact, and required `p1812.ld50_db <= 0.5` dB for `"clear"` regardless of `p1812_time_pct`.
    -   Added optional `clutter_height_m` column support in `analyze_profile`, one deduplicated `UserWarning` per link at `>= 3000.0` MHz when clutter is absent, and `zone_source`, `dct_km`, `dcr_km`, `clutter_source`, and `clutter_skipped` metadata next to `dn_source`.
    -   Added `on_error: Literal["raise", "row"] = "raise"` to `analyze_pairs` and `analyze_point_sets`, preserving the default batch schema and `"clear"`, `"marginal"`, `"blocked"` statuses under `"raise"`, converting per-profile `ValueError`s into `status="error"` rows with `error` text and `NaN` numeric metrics under `"row"`, and raising `ValueError` in `as_bridge_filter` if any error rows exist.

-   **Public ITU-R P.1812-8 API and domain warnings (`gigaspatial/processing/rf/__init__.py`, `gigaspatial/processing/rf/p1812.py`, `docs/api/rf.md`)** ([#98](https://github.com/unicef/giga-spatial/pull/98))
    -   Exported `p1812_path_loss` and `P1812Result` lazily from `gigaspatial.processing.rf` (with no top-level `gigaspatial` re-export and no eager import of `p1812`, `itur`, or `gigaspatial.processing.elevation`), and added median diffraction loss `ld50_db` to `P1812Result`.
    -   Emitted a `UserWarning` from `p1812_path_loss` when `frequency_mhz >= 3000.0` and `clutter_heights_m is None` (a GigaSpatial heuristic that recommends clutter only with bare-earth `h` and `R = 0` on SRTM, silent on any explicit `clutter_heights_m` array including zeros) and when path length is shorter than `0.25` km (ITU-R P.1812-8 Table 1 lower bound).
    -   Tightened the 63-case ITU-R SG3 validation gate to `1e-6` dB (with a `_P2001_LIGHT_FACTOR = 0.3` regression check and SG3 fixture haversine check), added 6 golden cases with intermediate checks plus unequal-zone, boundary-horizon, and polar (`|lat| > 70`) parity tests pinned to upstream `eeveetza/Py1812` (`6c9061dd`, after the Issue #9 `beta0` fix `3dd9d6f9`), and documented the public P.1812 API in `docs/api/rf.md`.

-   **ETH Global Canopy Height handler (`gigaspatial/handlers/eth_canopy_height.py`)** ([#96](https://github.com/unicef/giga-spatial/pull/96))
    -   Added `ETHCanopyHeightHandler` with its config, downloader and reader, for the ETH Global Canopy Height 2020 map at 10 m (Lang et al. 2023), downloaded anonymously from ETH's libdrive share. A geometry or a country resolves to the 3x3 degree land tiles listed in the publisher's mosaic VRT, and `load_data` returns a `TifProcessor` per tile. `layer="sd"` loads the standard deviation layer instead of canopy height.
    -   Values are whole metres in `uint8`. 255 stays raster nodata. It covers built-up areas, snow and ice, permanent water, and pixels without a WorldCover 2020 class.
    -   Added `base_url` for pointing at a mirror of the share, and `config.attribution` and `config.doi` for the article and the dataset.
    -   `load_tile_names` in `gigaspatial.handlers.esa_worldcover` takes an optional `read` callable for tile lists that are not an `ll_tile` GeoJSON grid. Existing calls are unchanged.

-   **ESA WorldCover handler (`gigaspatial/handlers/esa_worldcover.py`)** ([#94](https://github.com/unicef/giga-spatial/pull/94))
    -   Added `ESAWorldCoverHandler` with its config, downloader and reader, for the 10 m ESA WorldCover maps of 2020 (v100) and 2021 (v200) on the public `esa-worldcover` S3 bucket. `year` defaults to 2021. A geometry or a country resolves to the land tiles listed in the published grid, and `load_data` returns a `TifProcessor` per tile.
    -   Added `ESAWorldCoverClass`, an `IntEnum` of the 11 class codes with their Product User Manual names, and `config.attribution` and `config.doi` for the configured year.
    -   Added module-level 3x3 degree tile helpers (`tile_name`, `tile_bounds`, `tiles_for_geometry`, `load_tile_names`) for other datasets on the same grid.

-   **Internal ITU-R P.1812-8 path loss model and validation benchmark (`gigaspatial/processing/rf/p1812.py`, `benchmarks/rf_p1812/`)** ([#91](https://github.com/unicef/giga-spatial/pull/91))
    -   Ported ITU-R P.1812-8 from [eeveetza/Py1812](https://github.com/eeveetza/Py1812) by Ivica Stevanovic as an internal module returning `P1812Result`. It is not exported from `gigaspatial.processing.rf` yet, and its interface may change before it becomes public.
    -   Added tests against the reference implementation's validation profiles (`tests/data/p1812_validation_profiles/`), matching its basic transmission loss to within 5e-8 dB.
    -   Added `benchmarks/rf_p1812/` with speed and Ofcom drive-test accuracy scripts and their results in `results.md`. With bare-earth SRTM 30 m terrain, pooled RMSE is 8.33 dB at 915.95 MHz and 15.17 dB at 5850 MHz, so clutter inputs are needed above about 3 GHz.

-   **RF link analysis concept page (`docs/concepts/terrain-and-rf/index.md`)** ([#93](https://github.com/unicef/giga-spatial/pull/93))
    -   Added a concepts page explaining when line of sight is enough and when a link budget is needed, with four worked scenarios generated by `docs/scripts/rf_link_analysis_figures.py`, and linked it from `docs/api/rf.md`.

-   **Decoupled `ConnectionPlanner` `bridge_filter` and analyzer helpers (`gigaspatial/processing/network/planning.py`, `gigaspatial/processing/elevation/los_analyzer.py`, `gigaspatial/processing/rf/link_budget.py`)** ([#90](https://github.com/unicef/giga-spatial/pull/90))
    -   Added `bridge_filter: Optional[Callable[[pd.DataFrame], np.ndarray]] = None` to `ConnectionPlanner.__init__`, passing a candidate bridges `DataFrame` (`u`, `v`, `start_lat`, `start_lon`, `end_lat`, `end_lon`, `length`) when `bridge_cost` is set and candidates exist, strictly validating a length-matched 1D boolean array return value (`ValueError` otherwise), filtering `_bridge_candidates` before planning while keeping linear `bridge_cost * length` pricing, and keeping `gigaspatial.processing.network` free of `elevation` and `rf` imports.
    -   Recorded `candidates`, `offered`, and `used` bridge counts in `ConnectionPlan.metadata["bridges"]` (preserving existing `offered` and `used` keys and behavior when `bridge_filter` is `None`).
    -   Added `LOSAnalyzer.as_bridge_filter(tx_height_m=..., rx_height_m=..., frequency_mhz=..., require_worst_case=True, num_points=200)` and `LinkBudgetAnalyzer.as_bridge_filter(radio=..., tx_height_m=..., rx_height_m=..., allow_marginal=False, num_points=200)` (reusing `analyze_pairs`) to wire terrain and link-budget feasibility checks into `ConnectionPlanner` in one line.
    -   Updated API reference docs (`docs/api/processing.md`, `docs/api/rf.md`, `docs/api/network.md`, `docs/api/index.md`) and installation docs (`docs/getting-started/installation.md`) for Phase 1 RF link analysis, the `[rf]` extra, and `bridge_filter`.

-   **Batch point-to-point RF link analysis (`gigaspatial/processing/rf/link_budget.py`, `gigaspatial/processing/rf/_batch.py`)** ([#90](https://github.com/unicef/giga-spatial/pull/90))
    -   Added `LinkBudgetAnalyzer.analyze_pairs(pairs, radio, ...)` using the canonical `origin_id`, `target_id`, `origin_lat`, `origin_lon`, `target_lat`, `target_lon` schema (origin as TX, target as RX) with optional per-row overrides (`origin_height_m`, `target_height_m`, `frequency_mhz`, `tx_power_dbm`, `rx_sensitivity_dbm`) and validation against missing columns and degenerate zero-length pairs.
    -   Added `LinkBudgetAnalyzer.analyze_point_sets(origins, targets, radio, max_distance_km=50.0, k=None, ...)` accepting point `GeoDataFrame`s (automatically reprojected to `EPSG:4326`) or coordinate `DataFrame`s, discovering candidate pairs via a unit-sphere KD-tree without an AGL smooth-Earth radio-horizon pre-filter, and delegating to `analyze_pairs`.
    -   Both methods reuse the analyzer's `SRTMManager` tile cache and return WGS84 (`EPSG:4326`) `LineString` `GeoDataFrame`s (including an empty full-schema `GeoDataFrame` on zero matches) with RF loss breakdown, fade margin, outage probabilities, availability, status, key LOS clearance columns, and `float64` `NaN` for skipped `gas_loss_db`, `rain_loss_001_db`, and `p_rain`.

-   **Single-link point-to-point RF link-budget analysis (`gigaspatial/processing/rf/link_budget.py`, `gigaspatial/processing/rf/__init__.py`)** ([#90](https://github.com/unicef/giga-spatial/pull/90))
    -   Added Pydantic `RadioConfig` and `LinkBudgetConfig` (`extra="forbid"`), frozen `LinkBudgetResult` (with clear-air path loss excluding rain, received power, fade margin, `p_multipath`, `p_rain`, `availability_pct`, `"clear"` / `"marginal"` / `"blocked"` status, `los_result`, audit `metadata`, and `.summary()`), and `LinkBudgetAnalyzer` (`__init__`, `from_los_analyzer` with explicit `los_config` conflict validation, `from_manager`, `analyze`, and `analyze_profile`), exported lazily from `gigaspatial.processing.rf`.

-   **ITU-R P.838 and P.530 rain/multipath outage and optional `itur` atmospheric lookups (`gigaspatial/processing/rf/`)** ([#90](https://github.com/unicef/giga-spatial/pull/90))
    -   Added pure-NumPy ITU-R P.838-3 specific rain attenuation (`rain_specific_attenuation_coefficients`, `rain_specific_attenuation`) supporting `"H"`, `"V"`, and `"C"` polarizations and path elevation angle, plus pure-NumPy ITU-R P.530 0.01% rain attenuation (`rain_attenuation_001`) and closed-form rain outage probability (`rain_outage_probability`).
    -   Added pure-NumPy ITU-R P.530 average-year multipath fade outage probability (`multipath_outage_probability`, including Section 2.3.3 worst-month-to-annual conversion) supporting explicit `geoclimatic_factor` overrides, optional `itur` P.453 `DN65` 1% refractivity gradient lookups, and a conservative climate-zone refractivity fallback when `itur` is absent.
    -   Added lazy optional `itur` wrappers for ITU-R P.676 gaseous attenuation (`gaseous_attenuation`), P.837 0.01% rainfall rate (`rainfall_rate_001`), and P.453 1% refractivity gradient (`refractivity_gradient_1pct`), together with tri-state `resolve_gaseous_attenuation` / `resolve_rain_outage` (`GasAttenuationResult`, `RainOutageResult`) returning `None` (never `0.0`) for skipped terms, reporting skip and multipath-only flags, raising `ImportError` with `pip install 'giga-spatial[rf]'` when required without `itur`, and emitting a `UserWarning` at `>= 10` GHz when gas or rain attenuation is skipped.

-   **Pure-NumPy ITU-R P.525 and P.526-15 propagation primitives in lazy `gigaspatial.processing.rf` (`gigaspatial/processing/rf/`, `pyproject.toml`)** ([#90](https://github.com/unicef/giga-spatial/pull/90))
    -   Added the lazy-loaded `gigaspatial.processing.rf` subpackage using `gigaspatial._lazy.attach` with matching `TYPE_CHECKING` imports, zero top-level `gigaspatial` exports, zero eager imports of `itur` or `gigaspatial.processing.elevation`, and the optional `rf` extra (`itur>=0.4.0`, included in `all`).
    -   Added pure-NumPy ITU-R P.525 free-space path loss (`free_space_path_loss`) and ITU-R P.526-15 single knife-edge (`knife_edge_loss`, `single_knife_edge_diffraction`) and full delta-Bullington multi-obstacle diffraction (`delta_bullington_diffraction`, including smooth-Earth Bullington and spherical-Earth diffraction) standardized on `frequency_mhz`.

-   **Opt-in ITU-R P.453 k-factors on `LOSAnalyzer` (`gigaspatial/processing/elevation/los_analyzer.py`)** ([#90](https://github.com/unicef/giga-spatial/pull/90))
    -   Added `k_factors: Literal["fixed", "itu-r-p453"] = "fixed"` to `LOSAnalyzerConfig` (keeping fixed `4/3` and `0.6` as the default). Setting `k_factors="itu-r-p453"` resolves median and worst-case k-factors at the elevation profile midpoint via `get_clearance_k_factors`, applies them to Earth curvature bulge and elevation angle calculations, rejects conflicting explicit `k_factor_median` or `k_factor_min` overrides, and records the resolved `k_factor_median` and `k_factor_min` on `LOSResult` and `LOSResult.summary()`.

### Changed

-   `RasterClutterSource` treats a NaN data pixel like nodata: a continuous raster gives `default_height_m`, and a categorical raster gives `pd.NA` with `default_height_m`. Before, a NaN pixel in a raster that didn't declare NaN as nodata raised `ValueError`. A `+inf` or `-inf` pixel still raises. A clutter raster without a CRS now raises `ValueError`; before, the WGS84 points were read as if they were in the raster's own coordinates. Both clutter sources now read pixels through `TifProcessor.sample_by_coordinates`; `clutter="global_stack"` heights and classes and the Ofcom benchmark results are unchanged. ([#114](https://github.com/unicef/giga-spatial/pull/114))

-   `map_rasters` on bare points now raises `TypeError` when given keywords for rasterio's sampler, because sampling defaults to `masked=True`. Pass `masked=False` with them. ([#113](https://github.com/unicef/giga-spatial/pull/113))

-   `TifProcessor.sample_by_coordinates` returns shape `(0, count)` for an empty coordinate list in `multi` mode, where it returned shape `(0,)`. ([#112](https://github.com/unicef/giga-spatial/pull/112))

-   **`calculate_distance` Earth radius and clamp (`gigaspatial/processing/geo.py`)** ([#109](https://github.com/unicef/giga-spatial/pull/109))
    -   Changed the default `R` of `calculate_distance` to 6,371,009 m (was 6,371,000 m), the radius osmnx uses for road lengths, so great-circle distances and spatial network lengths use the same Earth. Distances grow by about 0.14 m per 100 km. Pass `R=6_371_000.0` to get the old values. The name, arguments and import paths are unchanged.
    -   Clamped the haversine term to 1 before the square root, so rounding near opposite sides of the Earth cannot produce NaN. We found no float64 input that produced NaN before; this is a guard, and those points return half the circumference as before.

-   **`ValueError` on non-finite nearest-neighbour coordinates (`gigaspatial/generators/poi.py`, `gigaspatial/core/schemas/entity.py`, `gigaspatial/processing/buildings_engine.py`)** ([#111](https://github.com/unicef/giga-spatial/pull/111))
    -   `PoiViewGenerator.map_nearest_points`, `EntityTable.get_nearest_neighbors` and `GoogleMSBuildingsEngine.nearest_buildings_to_pois` raise `ValueError` when a point of interest, a target, a building centroid or the query has a NaN, missing or infinite latitude or longitude, and the message says how many rows are affected. Before, SciPy's KD-tree raised a `ValueError` that named no rows.
    -   `nearest_buildings_to_pois` used to log that error and skip the building file, leaving its points of interest at `inf`. Only a failure to load a file's centroids is still logged and skipped; this error, and any other raised after loading, now propagates.
    -   `get_nearest_neighbors` checks the query even when the table is empty, where it used to return an empty table, and raises `ValueError` for a `k` that is a bool or below 1.

-   **Strict `LOSAnalyzerConfig` validation (`gigaspatial/processing/elevation/los_analyzer.py`)** ([#90](https://github.com/unicef/giga-spatial/pull/90))
    -   **Breaking change:** configured `LOSAnalyzerConfig` with Pydantic `extra="forbid"` so unknown keyword arguments raise a validation error instead of silently falling back to default Earth curvature settings, and explicitly rejected the erroneous legacy docstring key `effective_earth_factor` with a clear error pointing to `k_factor_median`.

### Fixed

-   `map_rasters` on bare points (a `PoiViewGenerator` without `map_radius_meters`) now returns NaN for a point on nodata or outside the raster. Before, it wrote the raw nodata value into the view, such as WorldPop's `-99999`, or `0` outside a raster without declared nodata, which corrupted sums and means. This also covers `map_wp_pop`, the GHSL mappers and `map_zonal_stats` at points. Pass `masked=False` to get the raw values back. With several single-band rasters, `merge_method="first"`, nearest resampling, and no `target_crs` or `reprojection_resolution`, the points are read from each raster in list order instead of from a merged raster written to disk, so rasters in different CRSs no longer raise. Any other settings still merge first. ([#113](https://github.com/unicef/giga-spatial/pull/113))

-   A `TifProcessor` whose construction fails after its working file is set up, for example `mode="single"` on a two-band file, now deletes its temporary directory before raising. Before, the directory stayed on disk until the processor was garbage-collected. ([#112](https://github.com/unicef/giga-spatial/pull/112))

-   **Spatial network searches beyond half the Earth's circumference (`gigaspatial/processing/geodesy.py`)** ([#108](https://github.com/unicef/giga-spatial/pull/108))
    -   Fixed `meters_to_chord` for distances of half the Earth's circumference (about 20,015 km) or more. The chord shrank back towards zero, or was NaN for `np.inf`, so `SpatialNetwork.from_points`, `SpatialNetwork.from_point_sets` and `SpatialNetwork.connect_points` with `connect="distance"` and a larger `max_distance` dropped the farthest targets. These distances, including `np.inf`, now give a chord of 2.0, so every target is found.

-   **Nearest neighbours on the sphere (`gigaspatial/processing/geodesy.py`, `gigaspatial/generators/poi.py`, `gigaspatial/core/schemas/entity.py`, `gigaspatial/processing/buildings_engine.py`)** ([#111](https://github.com/unicef/giga-spatial/pull/111))
    -   `PoiViewGenerator.map_nearest_points`, `EntityTable.get_nearest_neighbors` and `GoogleMSBuildingsEngine.nearest_buildings_to_pois` built their KD-tree on latitude and longitude in degrees, which over-weights east-west offsets away from the equator and puts 179.9° and -179.9° on opposite sides of the world. On 2,006 Namibia schools and 152 transmission nodes, `map_nearest_points` picked a farther node for 33 schools (1.65%): 480 m farther at the median and 7,860 m at most. All three now search a KD-tree on 3D unit vectors, so they return the point with the smallest great-circle distance, including near the poles and across the antimeridian. Some nearest IDs and distances change. Column names, and distances in meters at 6,371,009 m, are unchanged.
    -   Fixed `EntityTable.get_nearest_neighbors` for `k=1`, which raised `TypeError`, and for `k` larger than the table, which raised `IndexError`. It now returns the nearest entity, or every entity, nearest first. An empty table caches its empty index instead of rebuilding it on every call.

-   **GHSL `GHS_BUILT_H` download folder (`gigaspatial/handlers/ghsl.py`)** ([#102](https://github.com/unicef/giga-spatial/pull/102))
    -   Mapped `GHS_BUILT_H_ANBH` and `GHS_BUILT_H_AGBH` to JRC's shared `GHS_BUILT_H_GLOBE_<release>` parent directory instead of `<product>_GLOBE_<release>`, fixing HTTP 404 errors when fetching live building-height tiles.

-   **Cropping of separate raster tiles (`gigaspatial/handlers/base/reader.py`)** ([#95](https://github.com/unicef/giga-spatial/pull/95))
    -   Fixed `crop_to_source=True` returning uncropped tiles, with no warning, when a load produced several separate `TifProcessor`s (`merge_rasters=False`) in `GHSLDataHandler`, `GoogleOBTHandler` and `WPPopulationHandler`. Each processor in the list is now cropped to the source.

-   **ITU-R P.453 `DN1` sign in k-factor derivation (`gigaspatial/processing/elevation/refractivity.py`)** ([#92](https://github.com/unicef/giga-spatial/pull/92))
    -   Fixed the sign of the `DN1` refractivity gradient used to derive k-factors. With `itur` installed, `get_median_k_factor`, `get_clearance_k_factors` and `LOSAnalyzer(k_factors="itu-r-p453")` returned a median k of about 0.81 instead of about 1.315, which overstated Earth bulge and understated clearance. The bug was present since v0.9.7.

-   **`LOSAnalyzer._knife_edge_loss` sign and Fresnel radius deduplication (`gigaspatial/processing/elevation/los_analyzer.py`)** ([#90](https://github.com/unicef/giga-spatial/pull/90))
    -   Fixed `LOSAnalyzer._knife_edge_loss` returning negative dB values instead of positive attenuation in dB, aligning `LOSResult.knife_edge_loss_worst_case_db` with its docstring and ITU-R P.526 (`None` when worst-case clearance passes).
    -   Deduplicated `LOSAnalyzer.analyze_profile`'s inline `17.32` Fresnel radius formula onto `_fresnel_radius`, fixed the erroneous `effective_earth_factor` docstring example on `LOSAnalyzer`, and updated `LOSResult.is_highly_available` to annotate its `Optional[bool]` return type.

-   **GHSL `GHS_BUILT_H` at `resolution=10` (`gigaspatial/handlers/ghsl.py`)** ([#121](https://github.com/unicef/giga-spatial/pull/121))
    -   `GHSLDataConfig` now raises `ValueError` for `resolution=10` with `GHS_BUILT_H_AGBH` or `GHS_BUILT_H_ANBH`. JRC R2023A publishes building height only at 100 m (3 arc-seconds), so these requests used to build URLs for files that do not exist, such as `..._4326_30ss`. `GHS_BUILT_S` at `resolution=10` is unchanged.

### Documentation

-   **Terrain and RF concept section (`docs/concepts/terrain-and-rf/`)** ([#120](https://github.com/unicef/giga-spatial/pull/120))
    -   Replaced the single RF link analysis concept page with six pages: overview, terrain and line of sight, viewsheds, link budgets, P.1812-8 and clutter, and accuracy and pitfalls. Added three library-generated figure pairs for Earth curvature and Fresnel clearance, geometric vs Fresnel viewsheds, and P.1812 interior clutter.

-   **Datasets catalog (`docs/datasets/index.md`)** ([#116](https://github.com/unicef/giga-spatial/pull/116))
    -   Added a top-level Datasets tab with 28 dataset cards in 6 categories, covering all public handlers, fetchers and `AdminBoundaries`, plus the built-in `GEEProfiler` presets. Trimmed `docs/getting-started/datasets.md` to a short "How data works" primer.

-   **Docs site polish** ([#117](https://github.com/unicef/giga-spatial/pull/117)), ([#119](https://github.com/unicef/giga-spatial/pull/119))
    -   Merged About, Contributing and Project into one About tab, turned the User guide index into cards, kept the Home cards in a 2x2 grid, and collapsed the ADR list in the About sidebar. Updated `README.md` and `CONTRIBUTING.md`, removing stale boilerplate and broken links.

-   **View generators concept page (`docs/concepts/view-generators.md`)** ([#115](https://github.com/unicef/giga-spatial/pull/115))
    -   Documented `ZonalViewGenerator.from_raster`, moved parameter-level rules to the API reference, and added `from_raster` to the `ZonalViewGenerator` members in `docs/api/generators.md`.

-   **Datasets catalog guard test (`tests/test_public_api.py`)** ([#118](https://github.com/unicef/giga-spatial/pull/118))
    -   Added a test that fails when a public handler, fetcher, `AdminBoundaries` or `GEEProfiler` is missing from the Datasets catalog.

## [v0.13.0] - 2026-12-09

### Added

-   **Raster pixel zonal views (`gigaspatial/generators/zonal/base.py`, `gigaspatial/processing/tif_processor.py`)** ([#78](https://github.com/unicef/giga-spatial/pull/78))
    -   Added `ZonalViewGenerator.from_raster(raster, *, source=None, cells="all", value_column=None, band=1, source_crs=None, data_store=None, logger=None, ensure_available=True)` to build a zonal view directly from an axis-aligned raster's pixel grid (`TifProcessor`, `str`, or `Path`) in the raster's native CRS, with deterministic `"r{row}_c{col}"` zone IDs in original raster coordinates, `cells="all" | "nonzero"` filtering (always excluding nodata and non-finite float values), optional `source` geometry cropping via `TifProcessor.clip_to_geometry`, optional `value_column` retention, and `INFO`-level cell count logging prior to vectorised geometry construction.
    -   Added vectorised `TifProcessor.pixel_boxes(transform, rows, cols)` and updated `TifProcessor.to_geodataframe()` to use it instead of per-pixel Python loops.
    -   Added `filled: bool = True` to `TifProcessor.clip_to_geometry(...)` (for `return_clipped_processor=False`) so callers can obtain an unfilled `MaskedArray` distinguishing outside-geometry pixels from valid zeros on rasters without nodata, and guarded `TifProcessor._load_metadata` when `src.crs` is `None`.
    -   Made `ZonalViewGenerator.zone_dict` a lazy cached property for GeoDataFrame inputs to avoid eager dictionary allocation on multi-million-cell grids.

-   **Google OBT building stock (`gigaspatial/handlers/google_obt.py`)** ([#75](https://github.com/unicef/giga-spatial/pull/75))
    -   `GoogleOBTHandler` keeps WorldPop's Google Open Buildings Temporal grids for release `v1_2_S` at threshold `T_0_5` and loads one country GeoTIFF. `layer` is required (`count`, `perimeter`, `surface`, `varh`, or `volume`) and `year` defaults to 2023 (2016–2023). A source is a country name or code. `load_data` returns a `TifProcessor`. A country file is not cropped. Licence: CC BY 4.0. DOI: 10.5258/SOTON/WP00887.

-   **Geometry-aware default predicate and point sampling (`gigaspatial/generators/base.py`)**
    -   `map_wp_pop`, `map_ghsl_pop`, `map_rwi`, and `map_polygons` now default to `predicate=None`. On a `PoiViewGenerator` without `map_radius_meters` it resolves to the new `"at_point"` predicate, which takes the raster pixel or polygon each POI sits on; buffered POIs and zonal generators resolve to `"intersects"` as before. Explicit predicates are unchanged, and `"at_point"` on a zonal generator or with a radius raises `ValueError`. Previously, mapping bare POIs onto WorldPop with the default raised an error. ([#77](https://github.com/unicef/giga-spatial/pull/77))

### Changed

-   **Zonal population default predicate and shared `"intersects"` raster path (`gigaspatial/generators/base.py`, `gigaspatial/processing/tif_processor.py`)** ([#87](https://github.com/unicef/giga-spatial/pull/87))
    -   **Zonal `map_wp_pop` and `map_ghsl_pop` now default to `"centroid_within"`:** Previously, `predicate=None` on zonal generators resolved to `"intersects"`, counting boundary-straddling raster pixels in every touching zone (inflating Kigali H3 resolution 8 WorldPop totals by roughly 25%, whereas `"centroid_within"` gives 1,955,731; see `examples/kigali_intro.ipynb`). Zonal `map_wp_pop` and `map_ghsl_pop` now resolve `predicate=None` to `"centroid_within"` uniformly (including `degree_of_urbanization`); pass `predicate="intersects"` to restore boundary-inclusive totals. `map_rwi`, `map_polygons`, and `PoiViewGenerator` defaults (`"at_point"` when bare, `"intersects"` when buffered) are unchanged. ([ADR 0014](https://github.com/unicef/giga-spatial/blob/main/docs/adr/0014-zonal-population-default-predicate.md))
    -   **Sub-pixel zone warning:** Under `"centroid_within"`, zonal `map_wp_pop` and `map_ghsl_pop` reproject zone geometries to the raster CRS once per call and log a `WARNING` if at least 10% of zones are smaller than one raster pixel (recommending `predicate="fractional"` at 1000 m or noting that `fractional` is 1000 m-only at 100 m), keeping `NaN` for zones without a pixel centroid.
    -   **`map_ghsl_pop` predicate alignment:** Added `"centroid_within"` support to `map_ghsl_pop` and changed its `"intersects"` implementation from `all_touched=False` to `sample_by_polygons(..., all_touched=True)` to match `map_wp_pop`. As a result, (1) explicit `map_ghsl_pop(..., predicate="intersects")` now includes all touched boundary pixels instead of centroids only, (2) buffered `PoiViewGenerator.map_ghsl_pop(map_radius_meters=...)` with `predicate=None` (which still resolves to `"intersects"`) now counts all touched pixels, and (3) bare `PoiViewGenerator.map_ghsl_pop` without `map_radius_meters` now raises `ValueError` for `predicate="intersects"` and for `predicate="fractional"` at the default `resolution=100` (which previously fell back to `"intersects"` and point-sampled instead of raising; pass `"at_point"` or omit `predicate`).
    -   **`map_wp_pop(..., predicate="intersects")` speed improvement:** Switched `map_wp_pop` under `"intersects"` (zonal and buffered POI) from raster polygonization (`load_into_geodataframe` + `map_polygons`) to `sample_by_polygons(..., all_touched=True)`. Results match on interior/straddling intersections and can differ only on exact zero-area pixel-edge or corner touches; `"fractional"` and `"within"` continue to use polygonization.
    -   **Zonal 100 m `"fractional"` fallback:** Requesting `predicate="fractional"` at 100 m resolution on a zonal generator now falls back to `"centroid_within"` (with an updated warning) instead of `"intersects"`, while buffered `PoiViewGenerator` calls continue falling back to `"intersects"`.

-   **`SpatialNetwork` accessor immutability (`gigaspatial/processing/network/core.py`, `algorithms.py`)** ([#81](https://github.com/unicef/giga-spatial/pull/81))
    -   `SpatialNetwork.adjacency()` now returns a fresh `csr_matrix` wrapper backed by read-only `data`, `indices`, and `indptr` arrays; callers that need to modify the matrix in place should call `.copy()` first.
    -   `SpatialNetwork.adjacency()`, `nodes_gdf`, `edges_gdf`, and `node_index` now return a new wrapper or shallow copy on each access (`is` identity no longer holds across repeated accesses).

### Removed

-   **`PoiViewGeneratorConfig`, `ZonalViewGeneratorConfig`, `BaseViewGeneratorConfig`, `config=`, `_default_config_cls`, and generator `.config` (`gigaspatial/generators/`)** ([#84](https://github.com/unicef/giga-spatial/pull/84))
    -   Removed all three `*ViewGeneratorConfig` classes, the `config=` constructor parameter on view generators, `_default_config_cls`, and the generator `.config` attribute. Pass `ensure_available=` directly to the generator constructor and pass a target file path directly to `save_view(path)` (which replaces `base_path` and `output_format`).
-   **Legacy `save_view` bare-name and `output_format=` arguments (`gigaspatial/generators/base.py`)** ([#84](https://github.com/unicef/giga-spatial/pull/84))
    -   Removed support for bare view names, `name=`, `output_format=`, and the `self.config.base_path` fallback in `save_view`. Pass a target file path with extension to `save_view(path)` (for example, `save_view("views/out.parquet")`).
-   **`dataset_year` and `dataset_resolution` on `map_built_s` and `map_smod` (`gigaspatial/generators/base.py`)** ([#84](https://github.com/unicef/giga-spatial/pull/84))
    -   Removed the deprecated `dataset_year` and `dataset_resolution` parameters and `_resolve_deprecated_ghsl_params`; pass `year` and `resolution` instead.
-   **`GeometryBasedZonalViewGenerator` (`gigaspatial/generators/zonal/geometry.py`)** ([#84](https://github.com/unicef/giga-spatial/pull/84))
    -   Deleted `gigaspatial/generators/zonal/geometry.py` and removed `GeometryBasedZonalViewGenerator` exports from `gigaspatial`, `gigaspatial.generators`, and `gigaspatial.generators.zonal`; use `ZonalViewGenerator` instead.
-   **Deprecated `"cell_tower"` and `"cell"` directory keys (`gigaspatial/config.py`)** ([#84](https://github.com/unicef/giga-spatial/pull/84))
    -   Removed `"cell_tower"` and `"cell"` from `config.data_dirs` and updated the `EntityProcessor.assign_entity_id` docstring example to `"wireless_site"`; use `"wireless_site"` instead.
-   **`ADLSDataStore._normalize_path` (`gigaspatial/core/io/adls_data_store.py`)** ([#84](https://github.com/unicef/giga-spatial/pull/84))
    -   Removed the unused deprecated `_normalize_path` helper; use `_to_blob_key` instead.

### Fixed

-   **OpenCellID POST token discovery and error handling (`gigaspatial/handlers/opencellid.py`)** ([#86](https://github.com/unicef/giga-spatial/pull/86))
    -   `OpenCellIDConfig` now defaults `download_url` to `https://opencellid.org/downloads.php`, strips any legacy `token` query parameter at request time, and submits `api_token` as POST form data (`token`) instead of a `?token=` GET URL.
    -   Table discovery now prefers `id="regions"` with a header-matching fallback and matches `Country code` and `Files` columns case-insensitively, normalizes extracted `href`s with `urljoin`, fails fast on empty tokens, and raises clear `ValueError` messages when no download table is returned or a listed country has no files.
    -   Fixed `OpenCellIDReader.load_from_paths` swallowing `INVALID_TOKEN` and `RATE_LIMITED` `RuntimeError`s inside `except: pass`, and checked decoded single-cell error payloads as well.

-   **OSM POI Overpass URL routing (`gigaspatial/fetchers/osm/pois.py`, `gigaspatial/config.py`, `docs/getting-started/configuration.md`)** ([#85](https://github.com/unicef/giga-spatial/pull/85))
    -   `OSMLocationFetcher` (resolving `base_url=None` to `config.OVERPASS_URL` on initialization, plus `get_admin_names` and `get_osm_countries`) now routes requests through `config.OVERPASS_URL` instead of hardcoding `https://overpass-api.de/api/interpreter`.

-   **WorldPop age-cohort docs examples (`docs/user-guide/population-accessibility.md`)** ([#85](https://github.com/unicef/giga-spatial/pull/85))
    -   Updated the `under_18=True` and `school_age=True` examples to pass the `project`, `release`, `year`, `resolution`, and `constrained` arguments required by `WPPopulationHandler`.

-   **Google-Microsoft buildings docstrings and source error (`gigaspatial/handlers/google_ms_combined_buildings.py`)** ([#85](https://github.com/unicef/giga-spatial/pull/85))
    -   Updated `GoogleMSBuildingsHandler` and `load_centroids` docstrings to document country-only sources instead of geometry input (fixing the broken positional `config` and geometry example) and added the missing `. ` separator in `GoogleMSBuildingsConfig.get_search_key`'s `ValueError` message.

-   **NetworkX < 3.3 Steiner test compatibility (`tests/processing/test_spatial_network_reduction.py`, `tests/processing/test_connection_planning.py`)** ([#82](https://github.com/unicef/giga-spatial/pull/82))
    -   Skipped `test_steiner_matches_networkx` and `test_rooted_tree_matches_networkx_on_the_virtual_root_graph` when `networkx < 3.3` due to upstream custom-weight bug in `_mehlhorn_steiner_tree` (networkx PR #6681).

-   **SpatialNetwork immutability leaks (`gigaspatial/processing/network/core.py`, `algorithms.py`, `editing.py`, `kinds.py`)** ([#81](https://github.com/unicef/giga-spatial/pull/81))
    -   `_prepare_nodes` and `_prepare_edges` now copy caller coordinates, endpoints, custom weight columns, categorical kinds, indices, and all attribute columns at construction, and `_assigned` copies array-like inputs passed to `set_node_attribute` and `set_edge_attribute`, so mutating caller data after construction or attribute assignment leaves the network and its cached structures unchanged.
    -   `adjacency()` now marks the cached CSR `data`, `indices`, and `indptr` arrays (and cached transposed matrix) read-only and returns a zero-copy `csr_matrix` wrapper, so in-place writes raise `ValueError` and attribute rebinding (`adj.data = ...`) does not poison cached routing matrices.
    -   `nodes_gdf` and `edges_gdf` now cache the built GeoDataFrames internally and return shallow copies on each access (and in `to_geodataframes()`), preventing column additions and in-place drops from persisting on the cache.
    -   `SpatialNetwork.__init__`, `metadata`, and `to_networkx()` now deep-copy `metadata` at public boundaries, isolating nested edits across caller inputs, `metadata`, `info()`, `to_networkx()`, derived networks, and `concat()` (including `"parts"`).
    -   `node_index` now returns `self._nodes.index.copy(deep=False)`, preventing `.name` mutations from renaming the network's index while keeping the warm lookup hash table.
    -   Added regression tests in `tests/processing/test_spatial_network_immutability.py` covering both pandas 3 (Copy-on-Write on) and pandas 2.2.3 (Copy-on-Write off).

-   **Buildings engine CRS alignment (`gigaspatial/processing/buildings_engine.py`)** ([#80](https://github.com/unicef/giga-spatial/pull/80))
    -   `GoogleMSBuildingsEngine` (`create_partitioned_jobs_for_zones`, `count_buildings_in_zones`, `create_partitioned_jobs_for_pois`, and `nearest_buildings_to_pois`) now validates that input GeoDataFrames have a defined CRS (raising `ValueError` when `crs` is `None`, including on single-file shortcuts) and reprojects a working copy to `EPSG:4326` using semantic `pyproj.CRS` comparison when needed, leaving caller inputs, `zone_id`s, and generator CRSs unchanged. Projected zonal views (such as `ZonalViewGenerator.from_raster` on `ESRI:54009` or UTM rasters) previously produced zero or wrong tile matches and counts in `map_buildings`.
    -   `GoogleMSBuildingsEngine.nearest_buildings_to_pois` now maps per-tile distances back to `global_min_dists` using `subset_pois.poi_id` rather than `groupby` order, keeping metric distances aligned by `poi_id` across partitioned tiles.
-   **GHSL download URLs (`gigaspatial/handlers/ghsl.py`)** ([#79](https://github.com/unicef/giga-spatial/pull/79))
    -   `GHSLDataConfig.compute_dataset_url` now strips slashes from path segments and drops empty segments before joining, avoiding double slashes after the base URL and before the filename on untiled requests. Dropped the trailing slash from the default `GHSL_DB_BASE_URL`.
-   **RWI quadkeys (`gigaspatial/handlers/rwi.py`)**
    -   `RWIHandler.load_data` passed `(latitude, longitude)` to `MercatorTiles.get_quadkeys_from_points`, which expects `(lon, lat)`, so RWI files without a `quadkey` column produced tiles at swapped coordinates and empty joins. ([#77](https://github.com/unicef/giga-spatial/pull/77))
-   **S2 neighbours (`gigaspatial/grid/s2.py`)**
    -   `S2Cells.get_neighbors(direct_only=False)` now returns the 8 same-level edge and corner neighbours. It previously returned cells from mixed coarse levels and raised `AssertionError` at low levels. Thanks to @chenyangsu. ([#76](https://github.com/unicef/giga-spatial/pull/76))

## [v0.12.0] - 2026-11-30

### Added

-   **STORM tropical cyclone wind speeds (`gigaspatial/fetchers/storm.py`)**
    -   `STORMWindSpeedFetcher.fetch` returns one global STORM fixed-return-period wind-speed map as a `TifProcessor` (maximum wind speed in m/s, 10 km). `model` selects the present-day baseline (`constant`) or a 2050 RCP8.5 model, and `return_period` selects the map (default 100 years). A source clips the map to that place. One fetcher downloads the Zenodo zip once into a temporary directory and reuses it for later maps. A `with` block removes that directory when it ends. Licence: CC0. DOI: 10.5281/zenodo.10931452.
-   **GEM Global Seismic Hazard Map (`gigaspatial/handlers/gshm.py`)**
    -   `GSHMHandler` downloads the GEM GSHM v2026.1 point GeoPackage (peak ground acceleration, 10% exceedance in 50 years, reference rock) from Zenodo and loads it for a geometry. The archive is global, so every source resolves to the same file. `crop_to_source=True` reads the points in the search geometry's bounds, then keeps those that intersect the geometry. Licence: CC BY-NC-SA 4.0.
-   **MERIT Hydro in the Earth Engine registry (`gigaspatial/fetchers/gee/datasets/builtin.py`)**
    -   Added `merit_hydro` for the `MERIT/Hydro/v1_0_1` image: 3 arc-second global hydrography with elevation, flow direction, river width, permanent water, upstream drainage area, and height above nearest drainage. Licensed CC-BY-NC 4.0 or ODbL 1.0.
-   **Global Power Plant Database (`gigaspatial/handlers/wri/global_power_plant.py`)**
    -   `GlobalPowerPlantHandler` keeps one WRI release of the plant table and loads it for a source. The default release is 1.3.0; `version` also accepts 1.1.0 and 1.2.0, and that release is a directory in the stored path. Cropping uses `latitude` and `longitude`.
-   **PeeringDB facilities (`gigaspatial/fetchers/peeringdb.py`)**
    -   `PeeringDBFetcher.fetch_facilities` returns PeeringDB facilities as a GeoDataFrame in EPSG:4326. `country` and `extent` filter the call; omitting both returns the default listing. An empty `PEERINGDB_API_KEY` sends an anonymous request.
-   **Shared internal `BaseViewGenerator` and unified enrichment interface (`gigaspatial/generators/base.py`, `gigaspatial/generators/poi.py`, `gigaspatial/generators/zonal/`)**
    -   Extracted internal `BaseViewGenerator` and `BaseViewGeneratorConfig` (not exported publicly) and migrated `PoiViewGenerator` and `ZonalViewGenerator` onto it.
    -   Made `map_points`, `map_polygons`, `map_rasters`, `map_wp_pop`, `map_ghsl`, `map_built_s`, `map_smod`, `map_ghsl_pop`, `map_rwi`, `map_aqueduct_flood_hazard`, `add_variable_to_view`, `chain_operations`, and `validate_data_coverage` available uniformly on both `PoiViewGenerator` and `ZonalViewGenerator`.
    -   Added `ensure_available: bool = True` directly to generator constructors (`PoiViewGenerator`, `ZonalViewGenerator`, `AdminBoundariesViewGenerator`, `H3ViewGenerator`, `MercatorViewGenerator`, `S2ViewGenerator`) with per-call `ensure_available=` overrides on dataset `map_*` methods and `find_nearest_buildings`.
    -   Added `overwrite: bool = False` across all `map_*` methods and `add_variable_to_view`.
    -   Simplified `save_view(path, include_geometry=None, **kwargs)` to accept a destination file path directly, delegate format handling to `write_dataset`, and attach geometries automatically for `.geojson`, `.gpkg`, and `.shp` (or when `include_geometry=True`).
-   **Optional handler injection on view generators (`gigaspatial/generators/base.py`, `gigaspatial/generators/poi.py`, `gigaspatial/generators/zonal/`)**
    -   Added an optional `handler=None` parameter to dataset `map_*` methods (`map_wp_pop`, `map_built_s`, `map_smod`, `map_ghsl_pop`, `map_ghsl`, `map_buildings`, `map_rwi`, `map_aqueduct_flood_hazard`) and `PoiViewGenerator.find_nearest_buildings` without altering default behavior when `handler` is omitted.
-   **Native polygon counting in `aggregate_polygons_to_zones` (`gigaspatial/processing/geo.py`)**
    -   Added support for `value_columns=None` with `aggregation="count"` (producing `"polygon_count"`, `output_suffix`, or an explicit `output_column`) across `intersects`, `within`, and `fractional` predicates.
-   **`TifProcessor.to_crs` (`gigaspatial/processing/tif_processor.py`)**
    -   Added `to_crs(target_crs, resampling_method=None, resolution=None)`, which returns a new `TifProcessor` in `target_crs`, the way `clip_to_geometry` returns a clipped one. Unset arguments default to the processor's `resampling_method` and `reprojection_resolution`. CRSs are compared semantically, and when the CRS is already equal and no `resolution` is passed, the result reads its own copy of the raster, even if the processor has a `reprojection_resolution`. Every result is independent: cleaning up either processor leaves the other readable.

### Changed

-   **Breaking:** dropped Python 3.10 (end of life 2026-10-01). giga-spatial now requires Python 3.11 or newer; pip keeps 3.10 users on v0.11.x.
-   **Breaking change: `TifProcessor.reproject_to` removed in v0.12 (`gigaspatial/processing/tif_processor.py`)**
    -   Removed `reproject_to`, without a deprecation period, following the pre-1.0 precedent of ADR 0003. It returned a path, wrote to the local filesystem even when the processor's data store was not local, and compared CRSs as strings.
    -   **Migration:** use `to_crs(...).save_to_file(path)`, or keep the processor `to_crs(...)` returns.

-   **Breaking change — Unified `map_*` return contract, view semantics, and column rules (`gigaspatial/generators/base.py`, `gigaspatial/generators/poi.py`, `gigaspatial/generators/zonal/base.py`)**
    -   **Breaking for users relying on old return values:** all `map_*` methods on `PoiViewGenerator` and `ZonalViewGenerator` (including `map_google_buildings` and `map_ms_buildings`) now update and return `self.view` (`pd.DataFrame`); on empty spatial data they fill expected columns with `0` (counts), `False` (boolean flags), or `NaN` (continuous/categorical stats, IDs, distances, areas) instead of returning early or returning other shapes (`dict`, detached `pd.DataFrame`, `gpd.GeoDataFrame`, or `None`).
    -   **Migration:** stop passing `ZonalViewGenerator.map_points`/`map_polygons`/`map_rasters` outputs into `add_variable_to_view(...)`, read enriched columns from the returned `view` (calling `to_geodataframe()` if you need geometries), and check target columns for `0`/`False`/`NaN` instead of checking for `None` or an alternate return type:

        ```python
        # Before
        counts = zones.map_points(schools)              # returned dict
        zones.add_variable_to_view(counts, "schools")
        bldg_gdf = zones.map_ms_buildings()             # returned GeoDataFrame

        # After
        view = zones.map_points(schools, output_column="schools")  # updates & returns zones.view
        view = zones.map_ms_buildings()                            # updates & returns zones.view (0/NaN if empty)
        bldg_gdf = zones.to_geodataframe()                         # attach geometries when needed
        ```

    -   `ZonalViewGenerator.map_points`, `map_polygons`, and `map_rasters` now update `self._view` and return `self.view` (`pd.DataFrame`) instead of returning raw `dict` mappings (and `ZonalViewGenerator.map_ms_buildings` return type changed from `gpd.GeoDataFrame` to `pd.DataFrame`).
    -   `PoiViewGenerator.map_zonal_stats` and `PoiViewGenerator.map_nearest_points` now update `self._view` and return `self.view` (`pd.DataFrame`) instead of returning detached `pd.DataFrame` instances without updating `self.view`.
    -   `map_google_buildings` and `map_ms_buildings` on both `PoiViewGenerator` and `ZonalViewGenerator` now populate target columns (`0` for counts, `np.nan` for IDs, distances, and areas) and return `self.view` (`pd.DataFrame`) when loaded building data is empty, instead of returning `self.points_gdf.copy()`, `self._zone_gdf.copy()`, or an un-updated view.
    -   Empty spatial datasets on `map_points`, `map_polygons`, `map_rasters`, `map_zonal_stats`, `map_nearest_points`, `map_aqueduct_flood_hazard`, `ZonalViewGenerator.map_buildings` (empty `building_files`), and `PoiViewGenerator.find_nearest_buildings` (empty `building_files`) now add target columns filled with `0` (counts), `False` (boolean flags), or `np.nan` (continuous/categorical stats, IDs, distances) and return `self.view` instead of `None`, an unchanged view, or a `GeoDataFrame`.
    -   `map_rwi` now honors an explicit `output_column` verbatim (defaulting `output_column=None` to `f"rwi_{aggregation}"` instead of `f"{output_column}_{aggregation}"`) and raises `ValueError` instead of returning `None` when no RWI data units exist for the requested country.
    -   `PoiViewGenerator.find_nearest_buildings` now raises `RuntimeError` when `ensure_data_available` returns `False`, aligning with `ZonalViewGenerator.map_buildings` and handler availability failures.
    -   Re-using an existing output column in any `map_*` method or `add_variable_to_view` now raises `ValueError` unless `overwrite=True`.
    -   `view` and `to_dataframe()` now return defensive copies of the geometry-free `pd.DataFrame` keyed by `id_column` (`"poi_id"` or `"zone_id"`), and `to_geodataframe()` preserves the generator's CRS across both `PoiViewGenerator` and `ZonalViewGenerator`.
    -   Harmonized `map_built_s` and `map_smod` parameter names around `year` and `resolution` across both `PoiViewGenerator` and `ZonalViewGenerator`.
-   **Collapsed zonal view generator hierarchy (`gigaspatial/generators/zonal/`)**
    -   Merged the abstract `ZonalViewGenerator` base class and `GeometryBasedZonalViewGenerator` into one concrete `ZonalViewGenerator` in `gigaspatial/generators/zonal/base.py`, exported from `gigaspatial`, `gigaspatial.generators`, and `gigaspatial.generators.zonal`.
    -   Moved `self._country` default resolution in `map_wp_pop`, `map_rwi`, and `map_buildings` onto `ZonalViewGenerator` and removed the duplicated pass-through overrides from `AdminBoundariesViewGenerator`, `H3ViewGenerator`, `S2ViewGenerator`, and `MercatorViewGenerator`.
-   **`TifProcessor` downloads a non-local stored file once (`gigaspatial/processing/tif_processor.py`)**
    -   A processor over a stored file in a non-local data store, such as ADLS, now downloads it once into a local copy in its temporary directory and reads that copy until `cleanup()`. Previously every open read the whole file into memory again, including in each batched-sampling worker; workers now open the local file by path. `cleanup()` and garbage collection delete the copy, and copies of a processor never do. A processor over a stored file stays readable after `cleanup()` and makes a fresh copy on its next read.
    -   Merges of stored files read them from local disk, and copies made for a merge are deleted once the merged file is written.
    -   A relative stored path in a `LocalDataStore` with a `base_path` is now opened relative to that `base_path`, as merges already were, instead of the working directory.
-   **`map_rasters` merges of a processor list inherit the first processor's settings (`gigaspatial/generators/base.py`)**
    -   `map_rasters`'s merge of a processor list now uses the first processor's `merge_method`, `resampling_method`, `reprojection_resolution` and `mode` unless the call overrides them, instead of the defaults. `target_crs` is not inherited: processors in different CRSs still raise `ValueError` unless the call passes it.

### Deprecated

-   **`PoiViewGeneratorConfig` and `ZonalViewGeneratorConfig` (`gigaspatial/generators/base.py`, `gigaspatial/generators/poi.py`, `gigaspatial/generators/zonal/base.py`)**
    -   Deprecated both config classes (now subclasses of `BaseViewGeneratorConfig`); passing `config=` to a generator emits `DeprecationWarning`. Pass `ensure_available=` to the generator constructor and pass a file path directly to `save_view(path)` instead.
-   **`dataset_year` and `dataset_resolution` on `map_built_s` and `map_smod` (`gigaspatial/generators/base.py`)**
    -   Deprecated `dataset_year` and `dataset_resolution` aliases in favor of `year` and `resolution` (emitting `DeprecationWarning`).
-   **Legacy `save_view` bare name and `output_format=` arguments (`gigaspatial/generators/base.py`)**
    -   Passing a bare name without suffix, `name=`, or `output_format=` to `save_view` emits `DeprecationWarning`; pass a target file path with extension instead.
-   **`GeometryBasedZonalViewGenerator` (`gigaspatial/generators/zonal/geometry.py`)**
    -   Turned `GeometryBasedZonalViewGenerator` into a thin subclass of `ZonalViewGenerator` that emits `DeprecationWarning` on instantiation; it will be removed in a later minor release.

### Removed

-   **Breaking:** removed `build_distance_graph` (deprecated in v0.11.1); use `SpatialNetwork.from_points` or `SpatialNetwork.from_point_sets` instead.

### Fixed

-   **`OSMRoadsHandler` network filters aligned with osmnx 2.0.6 (`gigaspatial/handlers/osm/pbf.py`, `pyproject.toml`)**
    -   `OSMRoadsHandler` now excludes `rest_area` and `services` ways like `OSMRoadsFetcher` and osmnx >= 2.0.6; networks stored by older builds are rebuilt; the `roads` extra now needs `osmnx>=2.0.6`.
-   **`S2Cells.to_geodataframe` cell ID and geometry alignment (`gigaspatial/grid/s2.py`)**
    -   Fixed `S2Cells.to_geodataframe` building `cell_id`/`cell_token` from all `self.cells` while `to_geoms()` skipped cells that failed conversion or remained invalid after `buffer(0)`, which caused a `ValueError` length mismatch. Cell IDs, tokens, and geometries are now built together so skipped cells are dropped consistently from all columns and a warning is logged with the skipped count.
-   **Consistent UTM CRS estimation routing in `gigaspatial/processing/geo.py`**
    -   Routed `buffer_geodataframe`, `add_area_in_meters`, `_count_polygons_per_zone`, and `_fractional_aggregation` through `estimate_utm_crs_with_fallback` instead of duplicating inline `EPSG:3857` fallback blocks. Valid high-latitude inputs already used the estimated UTM zone rather than Web Mercator; routing through the shared helper preserves `estimate_utm_crs_with_fallback`'s configurable `fallback_crs` parameter and adds consistent handling for empty GeoDataFrames and `None` returns from `estimate_utm_crs()`.
    -   **Behavior change:** when `estimate_utm_crs()` returns `None` or receives an empty GeoDataFrame, `buffer_geodataframe`, `add_area_in_meters`, and fractional `aggregate_polygons_to_zones` now fall back cleanly via `estimate_utm_crs_with_fallback` instead of raising `ValueError` or `RuntimeError`.
-   **Non-mutating inputs and deterministic tie-breaking in `gigaspatial/processing/geo.py`**
    -   Fixed `annotate_with_admin_regions` mutating the caller's GeoDataFrame CRS in place when `crs` is `None`, resetting the caller's index, and failing or misaligning rows when a point intersects multiple administrative boundaries (such as on a shared border or overlapping boundary) or when pre-existing `admin1_id<suffix>`/`admin2_id<suffix>` columns collide in the spatial join. It now operates on a copy, drops pre-existing admin ID columns on the working copy with a warning, returns one row per input point in the original order with the original index, and resolves multi-boundary ties deterministically by ascending `(admin1_id<suffix>, admin2_id<suffix>)` with missing IDs sorted last.
    -   Fixed `map_points_within_polygons` mutating `base_points_gdf` in place by writing `is_within` onto a copy and returning the new GeoDataFrame.
-   **Country grid creation on multi-part boundaries (`gigaspatial/grid/h3.py`, `gigaspatial/grid/s2.py`, `gigaspatial/grid/mercator_tiles.py`)**
    -   Fixed `CountryH3Hexagons.create`, `CountryS2Cells.create`, and `CountryMercatorTiles.create` indexing `.to_geoms()[0]`, which dropped islands and secondary polygons for multi-part countries. All three now union all returned boundary geometries with `shapely.ops.unary_union` (raising `ValueError` if no boundary geometry is found) so every part is covered.
-   **`MercatorTiles` tuple coordinate order (`gigaspatial/grid/mercator_tiles.py`)**
    -   Fixed `MercatorTiles.get_quadkeys_from_points` passing `(p[1], p[0])` to `mercantile.tile(lng, lat, zoom)` for tuple inputs, which silently swapped longitude and latitude relative to `Point(lon, lat)` inputs, its own docstring, and `H3Hexagons` / `S2Cells`.
    -   **Behaviour change:** `MercatorTiles.get_quadkeys_from_points`, `MercatorTiles.from_points`, and `MercatorTiles.from_spatial` now interpret 2-tuples as `(lon, lat)` consistently with Shapely `Point`s, `H3Hexagons`, and `S2Cells`. Callers that previously passed `(lat, lon)` tuples to work around the bug must switch to `(lon, lat)`.
-   **Single-`Point` geometry handling in `H3Hexagons.from_geometry` and `S2Cells.from_geometry` (`gigaspatial/grid/h3.py`, `gigaspatial/grid/s2.py`)**
    -   Fixed `H3Hexagons.from_geometry` calling `cls.from_points([geometry])` without `resolution` or `**kwargs`, which raised `TypeError` for a single Shapely `Point`.
    -   Fixed `S2Cells.from_geometry` dropping `**kwargs` when delegating a single Shapely `Point` to `cls.from_points`.
-   **`MercatorTiles.from_spatial` unsupported source error (`gigaspatial/grid/mercator_tiles.py`)**
    -   Replaced the bare `raise` in `MercatorTiles.from_spatial`'s fallback branch (which raised `RuntimeError: No active exception to reraise`) with a `TypeError` naming the accepted input types (`BaseGeometry`, `GeoDataFrame`, or iterable of `Point`s or `(lon, lat)` tuples).
-   **`MercatorTiles.from_spatial` point dispatch (`gigaspatial/grid/mercator_tiles.py`)**
    -   Fixed `MercatorTiles.from_spatial` passing `geometry=` instead of `points=` to `from_points`, which raised `TypeError` for lists of `(lon, lat)` tuples or Shapely `Point`s, and routed point `GeoDataFrame` inputs to `from_points` to match `H3Hexagons` and `S2Cells`.
-   **Security: redact API tokens from URLs, logs, exceptions, and reprs (`gigaspatial/core/http/redaction.py`, `gigaspatial/image_downloaders/mapbox_image.py`, `gigaspatial/image_downloaders/maxar_image.py`, `gigaspatial/handlers/georepo.py`, `gigaspatial/core/http/client.py`, `gigaspatial/fetchers/healthsites.py`, `gigaspatial/handlers/opencellid.py`)**
    -   Added shared `redact_url` and `sanitize_exception` helpers in `gigaspatial.core.http.redaction` to mask token-like query parameters (`access_token`, `token`, `api_key`, `key`, `connectid`, and prefixed variants) while leaving non-secret parameters untouched.
    -   Redacted tokens from warning/error logs, raised exceptions, and `__repr__` outputs in `MapboxImageDownloader`, `MaxarConfig`, `MaxarImageDownloader`, `GeoRepoClient`, `BaseRestApiClient`, `HealthSitesFetcher`, `PeeringDBFetcher`, and the Giga API fetchers, and migrated `OpenCellIDConfig` / `OpenCellIDDownloader` onto the shared helpers. Outgoing HTTP requests continue to use the real credentials.
-   **Custom `poi_id_column` validation and collision checks (`gigaspatial/generators/poi.py`)**
    -   Fixed `PoiViewGenerator` silently auto-generating `poi_0..N` or misnaming columns when a custom `poi_id_column` is missing from input data; missing non-default `poi_id_column` values or collisions with an existing `"poi_id"` column now raise `ValueError`.
-   **Projected `GeoDataFrame` coordinate extraction (`gigaspatial/generators/poi.py`)**
    -   Fixed `PoiViewGenerator` extracting `latitude` and `longitude` from projected geometries before reprojecting to `EPSG:4326`, and now requires input `GeoDataFrame`s to have a CRS set.
-   **`save_view` GeoJSON and geospatial export (`gigaspatial/generators/base.py`)**
    -   Fixed `save_view` failing on geospatial formats (`.geojson`, `.gpkg`) by delegating to `to_geodataframe()` rather than merging a plain `pd.DataFrame`.
-   **`map_zonal_stats` default column rename (`gigaspatial/generators/poi.py`)**
    -   Fixed `PoiViewGenerator.map_zonal_stats` skipping column renaming when `output_column="zonal_stat"` on point and polygon `GeoDataFrame` inputs.
-   **Non-mutating polygon counting and empty polygon outputs (`gigaspatial/processing/geo.py`)**
    -   Fixed `map_polygons` / `aggregate_polygons_to_zones` mutating caller polygon `GeoDataFrame`s with temporary columns and failing to include expected `0`/`np.nan`-filled output columns when polygons are empty or have zero intersections.
-   **Deterministic `TifProcessor` temporary directory cleanup (`gigaspatial/generators/base.py`)**
    -   Wrapped internally constructed or handler-loaded `TifProcessor` instances in `try ... finally: cleanup()` across `map_rasters`, `map_ghsl`, `map_wp_pop`, and `map_aqueduct_flood_hazard` so temporary raster directories are removed promptly.
-   **Grid generator `GeoDataFrame` source handling and `zone_id` validation (`gigaspatial/generators/zonal/`)**
    -   Fixed `H3ViewGenerator`, `S2ViewGenerator`, and `MercatorViewGenerator` misclassifying a `GeoDataFrame` `source` as an `Iterable` of string identifiers instead of resolving geometries spatially via `from_spatial`.
    -   Added `zone_id` uniqueness and custom `zone_id_column` collision validation to `ZonalViewGenerator.__init__`, raising `ValueError` on duplicate zone IDs or when a custom `zone_id_column` collides with an existing `"zone_id"` column.
-   **Microsoft buildings handler override in zonal mapping (`gigaspatial/generators/zonal/geometry.py`)**
    -   Fixed `GeometryBasedZonalViewGenerator.map_ms_buildings` overwriting a passed `handler` argument with a newly instantiated `MSBuildingsHandler`.
-   **Overture release resolution and explicit release validation (`gigaspatial/fetchers/overture.py`)**
    -   Removed the stale `_DEFAULT_RELEASE` fallback; when `release` is `None` or `"latest"` and the Overture STAC catalog lookup fails, `OvertureAmenityFetcher` now raises a `RuntimeError` advising the caller to pass an explicit `release=` (e.g. `"2026-11-18.0"`) and linking `https://docs.overturemaps.org/release-calendar`.
    -   Added `OvertureAmenityFetcher.get_available_releases()` and switched STAC catalog lookups (`_fetch_stac_catalog`) to `requests.get(..., timeout=20)` with JSON-type validation.
    -   Explicit `release=` values are validated against the Overture STAC catalog when using the default S3 `base_url`: unlisted releases raise `ValueError` listing available releases, noting Overture's ~60-day retention policy, and linking the release calendar; STAC catalog fetch/parse failures log a `WARNING` and proceed with the explicit release (and custom `base_url` values skip STAC validation).
-   **`TifProcessor` temporary file ownership and idempotent cleanup (`gigaspatial/processing/tif_processor.py`)**
    -   Fixed `sample_by_polygons_batched` deleting the merged, reprojected, or clipped working file of the processor it was called on, under both the `spawn` and `fork` start methods, so the next call on that processor failed. Copies of a processor (pickled worker copies, `copy.copy`, and `copy.deepcopy`) no longer delete the original's temporary files when they are dropped or cleaned up; only the processor that created its temporary directory, in the process that created it, deletes it.
    -   `cleanup()` and finalization at garbage collection are now idempotent and tolerate a temporary directory that is already gone.
    -   **Change in error type:** using a merged, reprojected, or clipped processor after `cleanup()` now raises `FileNotFoundError` from `open_dataset` saying the processor was cleaned up, instead of a rasterio I/O error surfacing as a misleading "mode mismatch" `ValueError`. Methods that already wrap errors in `ValueError` (such as `to_dataframe`) still raise `ValueError`, with that cause in the message. A processor opened on an original stored file stays readable after `cleanup()`.
-   **`TifProcessor.to_dataframe_chunked` on multi-band rasters (`gigaspatial/processing/tif_processor.py`)**
    -   Fixed `to_dataframe_chunked` raising `AttributeError` on every `rgb`, `rgba`, and `multi` raster. It now returns the same columns (band names from descriptions, `band_N`, or the rgb and rgba names) and rows as `to_dataframe` with the same `drop_nodata`; like single-band chunked conversion, it still ignores `min_value` and `max_value`. Single-band chunked output is unchanged.
-   **`TifProcessor.sample_by_polygons_batched` memory guard (`gigaspatial/processing/tif_processor.py`)**
    -   Fixed `sample_by_polygons_batched` raising `UnboundLocalError` whenever the memory guard found available memory insufficient. It now emits the intended `ResourceWarning` suggesting a smaller `n_workers`, then samples and returns results. Behaviour with sufficient memory, and the macOS/Windows start-method `RuntimeWarning`, are unchanged.
-   **`TifProcessor.to_graph` sparse output without edges (`gigaspatial/processing/tif_processor.py`)**
    -   Fixed `to_graph(graph_type="sparse")` raising `IndexError` when no two valid pixels are adjacent, such as scattered flood pixels, or when no pixel is valid. It now returns an n×n CSR matrix with no stored entries, where n is the number of valid pixels (0×0 when none are valid). The `networkx` output, and sparse output for rasters with adjacent valid pixels, are unchanged.
-   **Mixed-CRS `TifProcessor` merges (`gigaspatial/processing/tif_processor.py`)**
    -   Fixed merging stored files in different CRSs without `target_crs` producing a wrong mosaic: it logged a warning, mosaicked the files as if they shared one CRS, and labelled the result with the first file's CRS, so metres could be read as degrees. Construction now raises `ValueError` naming the offending file, its CRS, and the first file's CRS. CRSs are compared semantically, so an EPSG code and the equivalent WKT still merge, and merges with `target_crs` set still reproject every file first.
    -   **Behaviour change:** the mixed-CRS warning is now a `ValueError`, also raised through `merge_rasters=True` on raster handlers and `map_rasters` with a list of processors. To migrate, pass `target_crs`.
-   **Mean `TifProcessor` merges of integer rasters (`gigaspatial/processing/tif_processor.py`)**
    -   Fixed `merge_method="mean"` casting the mean back to the source dtype, so the mean of 1 and 2 on `uint8` was 1. The merged raster is now written in the source dtype promoted with `float32`: 8- and 16-bit integers become `float32`, 32- and 64-bit integers become `float64`, and floats keep their dtype. Nodata handling and the `first`, `last`, `min` and `max` merges are unchanged.
    -   **Behaviour change:** for mean merges of integer rasters, `TifProcessor.dtype`, `get_raster_info()` and the value columns of converted tables now report the floating dtype instead of the source integer dtype.
-   **`TifProcessor.to_dataframe` with a `band_names` list in single mode (`gigaspatial/processing/tif_processor.py`)**
    -   Fixed `to_dataframe(band_names=["pop"])` on a single-band raster indexing the list with the 1-based band number, which raised `IndexError` wrapped in a misleading "mode mismatch" `ValueError`. The list is now indexed by the selected band, so the example produces a `pop` column. A list too short for the selected band raises `ValueError` naming `band_names` and the band. A string `band_names` is unchanged.
-   **`map_rasters` on clipped processors over a non-local data store (`gigaspatial/generators/base.py`, `gigaspatial/processing/tif_processor.py`)**
    -   Fixed `map_rasters` on a list of clipped processors over a non-local data store raising `FileNotFoundError`. The generator re-read each processor's `dataset_path` through its own data store, and after a clip those are derived files on local disk. It now merges the processors' own working files.
-   **Batched sampling of a clipped processor over a non-local data store (`gigaspatial/processing/tif_processor.py`)**
    -   Fixed `sample_by_polygons_batched` on a clipped processor over a non-local data store returning NaN for every polygon, because worker setup looked for the clipped file in the data store. Workers now open the processor's local working file, so results match `sample_by_polygons` under both the `spawn` and `fork` start methods.
-   **Lineage and settings of derived `TifProcessor`s (`gigaspatial/processing/tif_processor.py`)**
    -   Fixed clipped processors reporting their clipped file as their only source: a clip of a merged processor reported `is_merged=False` and `source_count=1`. Clips and `to_crs` results now report their parent's original stored files in `dataset_paths`, `is_merged` and `source_count`, and `map_rasters`'s merge of a processor list reports the inputs' stored files without duplicates.
    -   Fixed clipped processors dropping their parent's `merge_method`, `resampling_method`, `reprojection_resolution` and `target_crs`. Clips and `to_crs` results now carry the parent's `mode`, `merge_method`, `resampling_method`, `reprojection_resolution` and `data_store`. `target_crs` is the parent's for a clip and the requested CRS for `to_crs`; it describes the result and never triggers another reprojection.
    -   Fixed `clip_to_geometry` and `clip_to_bounds` raising `ValueError` on `rgb`, `rgba` and `multi` processors when returning a clipped processor.

## [v0.11.1] - 2026-11-17

### Added

-   **Connecting points directly to network nodes (`gigaspatial/processing/network/insertion.py`, `gigaspatial/processing/network/points.py`)**
    -   Added `SpatialNetwork.connect_points(points, id_column=None, connect="knn", k=1, max_distance=None, nodes=None, return_skipped=False)` to add points as `kind="point"` nodes joined directly to existing nodes by straight-line edges (`kind="point_link"` to `"point"` nodes, `kind="connection"` to other nodes) without splitting existing edges, optionally restricted to candidate target `nodes`.
    -   Supports `connect="knn"` (joining each point to its `k` nearest candidate nodes, dropping links beyond `max_distance` when set) and `connect="distance"` (joining each point to every candidate node within `max_distance` meters); points with no candidate node within `max_distance` are skipped with a warning (and returned when `return_skipped=True`).
    -   Raises `ValueError` if point IDs repeat, collide with existing node IDs, or use reserved node columns (`x`, `y`, `kind`), and shares the unit-sphere `cKDTree` link helpers (`check_connect`, `cross_set_links`, `within_set_links`) in `gigaspatial/processing/network/points.py` with `SpatialNetwork.from_points` and `SpatialNetwork.from_point_sets`.
-   **Two-set point networks and long distance tables (`gigaspatial/processing/network/core.py`, `gigaspatial/processing/network/algorithms.py`)**
    -   Added `SpatialNetwork.from_point_sets(origins, targets, ...)` to build an undirected network across two sets of points (`connect="knn"` or `"distance"`), with `within="none" | "origins" | "targets" | "both"` (and optional `within_k` and `within_max_distance` overrides) and a `bipartite` node column (`0` for `origins`, `1` for `targets`).
    -   Added `SpatialNetwork.distance_table(origins=None, targets=None, max_distance=None, ...)` returning a long `["origin", "target", "distance"]` DataFrame of finite reachable pairs (excluding self-pairs), defaulting `origins` and `targets` to `bipartite == 0` and `1` when present.
-   **Optional `excel` extra (`pyproject.toml`, `gigaspatial/core/io/readers.py`, `gigaspatial/core/io/writers.py`)**
    -   Added `giga-spatial[excel]` (`openpyxl>=3.1.0`, `xlrd>=2.0.0`, also included in `giga-spatial[all]`) for reading `.xlsx`/`.xls` files and writing `.xlsx` files.
    -   `read_dataset` and `write_dataset` now raise an `ImportError` with `pip install 'giga-spatial[excel]'` when the required Excel engine is missing.
-   **HDX configuration and authentication (`gigaspatial/config.py`, `gigaspatial/handlers/hdx.py`)**
    -   Added `HDX_KEY` and `HDX_USER_AGENT` to `Config`, loaded automatically from `.env` or system environment variables.
    -   `HDXConfig` (and `RWIConfig`) supports `hdx_key` and custom `user_agent` parameters. When an `hdx_key` is provided, requests are authenticated (`hdx_read_only=False`), bypassing anonymous rate limiting and WAF challenges. The key is masked in `__repr__`.
    -   Added `HDX_KEY` and `HDX_USER_AGENT` to `.env_sample` and configuration docs.

### Fixed

-   **EntityTable distance graph node IDs (`gigaspatial/core/schemas/entity.py`)**
    -   Rewired `EntityTable.to_distance_graph` and `EntityTable.to_distance_graph_with` to `SpatialNetwork.from_points` and `SpatialNetwork.from_point_sets` indexed by entity `e.id`, fixing the bug where `to_distance_graph_with` used default positional `RangeIndex` values and silently merged row `0` of both tables into a single graph node.
-   **Point zonal aggregation column lookup and count/collision handling (`gigaspatial/generators/poi.py`, `gigaspatial/processing/geo.py`)**
    -   Fixed `PoiViewGenerator.map_zonal_stats` looking up `{value_column}_{stat}` (e.g. `"tests_sum"`) instead of `value_column` when aggregating point GeoDataFrames with a `value_column`, and removed the duplicate selection/rename block in the point branch.
    -   Updated `aggregate_points_to_zones` so `aggregation="count"` uses the `"point_count"` output column only when `value_columns` is omitted; when `value_columns` is provided, it counts non-null values into each named column (fixing `map_zonal_stats(..., stat="count", value_column=...)` and `ZonalViewGenerator.map_points(..., value_columns=...)`).
    -   Joined only `[zone_id_column, "geometry"]` in `aggregate_points_to_zones` and passed `[["poi_id", "geometry"]]` buffers in `PoiViewGenerator.map_zonal_stats` so zone or POI attributes sharing column names with `value_columns` do not collide during spatial joins or merges.
-   **OpenCellID token redaction in logs, errors, and config `repr` (`gigaspatial/handlers/opencellid.py`)**
    -   `OpenCellIDDownloader.download_data_unit` now redacts query tokens (`token=***`) in `INFO` download logs instead of logging the authenticated URL.
    -   Sanitized exceptions (including cause/context chains and `request`/`response` URLs) in `OpenCellIDConfig.get_relevant_data_units_by_key` and `OpenCellIDDownloader.download_data_unit`, and wrapped resolved units so error logs from `BaseHandlerDownloader` do not expose the access token.
    -   Masked `api_token` and redacted any URL query tokens in `OpenCellIDConfig.__repr__`.
-   **Clean-install imports and runtime dependencies (`pyproject.toml`, `gigaspatial/core/io/readers.py`, `gigaspatial/fetchers/healthsites.py`)**
    -   Replaced `fiona.listlayers` in `read_kmz` with `pyogrio.list_layers`, removing the undeclared `fiona` dependency that broke imports of `PoiViewGenerator`, handlers, generators, and `gigaspatial.core.io` on clean installs with `geopandas>=1.0.1`.
    -   Replaced `tenacity` in `HealthSitesFetcher._fetch_osm_country_name` with a plain 3-attempt retry loop and exponential backoff (retaining escalating timeouts while failing fast on deterministic `ValueError` lookups).
    -   Declared `lxml>=5.0.0` (used by `OpenCellIDHandler` HTML parsing) and directly imported transitive dependencies (`pyogrio>=0.7.2`, `pyproj>=3.5.0`, `urllib3>=1.26,<3`) in `[project].dependencies`.
-   **SRTM tile auto-download in LOS analysis (`gigaspatial/processing/elevation/srtm_manager.py`, `gigaspatial/handlers/nasa/srtm.py`)**
    -   Fixed `TypeError: NasaSRTMDownloader.download_data_unit() missing 1 required positional argument: 'options'` when `LOSAnalyzer.analyze()` encounters missing SRTM tiles. `SRTMManager` now forwards typed `DownloadOptions(show_progress=False)` to `download_data_unit`.
    -   `NasaSRTMDownloader.download_data_unit` now treats `options` as optional (`options: Optional[DownloadOptions] = None`), defaulting to `self.options_type()`, so direct single-argument calls succeed without raising.
    -   `SRTMManager` now configures the downloader with `NasaSRTMConfig(base_path=self.srtm_directory)` when no explicit downloader is supplied, ensuring missing tiles are downloaded into the manager's configured directory.
-   **HDX downloads and WAF challenge detection (`gigaspatial/handlers/hdx.py`)**
    -   `HDXDownloader` verifies downloaded files have non-zero size before committing them to the data store, preventing 0-byte files from being cached when HDX returns an AWS WAF anti-bot challenge (HTTP 202).
    -   Failed downloads retry up to 3 times with exponential backoff (`time.sleep(2 ** attempt)`).
    -   If a download returns no data, `HDXDownloader` probes the download URL and raises a clear `RuntimeError` detailing the HTTP status, byte count, WAF challenge action, and suggested resolution (setting `hdx_key`, custom `user_agent`, or manual download to the target path).
    -   `HDXConfig.is_unit_available` requires stored files to have non-zero content before treating them as available.
-   **Geofabrik downloads (`gigaspatial/handlers/osm/roads.py`)**
    -   `OSMRoadsHandler` waits up to 3 minutes for an extract to start sending, and retries twice if the connection stalls. A stall used to fail the download after 60 seconds, while the same link succeeded in a browser.
-   **OSM road component selection (`gigaspatial/handlers/osm/roads.py`, `gigaspatial/handlers/osm/pbf.py`)**
    -   `OSMRoadsHandler` now selects the largest connected component before simplifying (and preserves the raw largest component when loading cached simplified extracts), matching `osmnx` so a long road chain with many intermediate nodes is not discarded in favor of a smaller junction network.

### Changed

-   **Refactored flood hazard handler to CEMS (`gigaspatial/handlers/cems/`)**
    -   Replaced `GlofasHandler` with `CEMSFloodHazardHandler` in `gigaspatial/handlers/cems/flood_hazard.py` to accurately reflect that the dataset provides static Copernicus Emergency Management Service / JRC global river flood hazard maps (return periods 10–500 years), rather than real-time GloFAS river discharge forecasts.
    -   Added domain aliases `JRCFloodHazardHandler` and `GlofasFloodHazardHandler`.
    -   Removed `GlofasHandler` and `gigaspatial/handlers/glofas.py`.
    -   Base storage path updated to `bronze/cems/flood_hazard`.

### Deprecated

-   **`build_distance_graph` (`gigaspatial/processing/algorithms.py`)**
    -   Deprecated `build_distance_graph` (to be removed in 0.12) in favor of `SpatialNetwork.from_points` and `SpatialNetwork.from_point_sets`; it now emits a `DeprecationWarning` and delegates to `SpatialNetwork`.

### Documentation

-   **Versioned docs publishing (`docs/scripts/publish_docs.py`, `docs/scripts/site_root.py`, `docs/hooks.py`, `mkdocs.yml`, `CONTRIBUTING.md`)**
    -   Docs now publish by minor version (`0.11.x` updates `0.11` and aliases `latest`) using `mike` with canonical URLs pointing to `/latest/`, alongside a generated `robots.txt` and root sitemap.
-   **Domain glossary page (`GLOSSARY.md`, `docs/concepts/glossary.md`, `mkdocs.yml`)**
    -   Published `GLOSSARY.md` at the repository root and added the **Concepts > Glossary** page included from it, and grouped the spatial networks concept pages under a **Concepts > Spatial networks** subsection.
-   **Pull request template (`.github/pull_request_template.md`, `CONTRIBUTING.md`)**
    -   Moved the pull request template to `.github/pull_request_template.md` and tailored it to GigaSpatial with checklists for public API exports, dependencies/extras, changelog, docs, glossary/ADRs, and new handlers.

## [v0.11.0] - 2026-11-03

### Added

-   **Road networks from OpenStreetMap (`gigaspatial/fetchers/osm/roads.py`)**
    -   `OSMRoadsFetcher` fetches the road network of a source (a country, a geometry, a frame, or points) through osmnx and the Overpass API, and returns a `SpatialNetwork`. Points become their convex hull, bounding box, or buffers, widened by `buffer` meters. List-valued OSM attributes are normalised so the network can be saved.
    -   Failed requests are retried with growing pauses, and the last error suggests an Overpass mirror. Areas above 50,000 km² log a warning.
    -   New setting `OVERPASS_URL` chooses the Overpass endpoint.

-   **Country-scale road networks from Geofabrik's extracts (`gigaspatial/handlers/osm/`)**
    -   `OSMRoadsHandler` downloads Geofabrik's OpenStreetMap extracts and builds the same `SpatialNetwork` that `OSMRoadsFetcher` returns for the same area, tested against osmnx for every network type. It reads an extract once with pyosmium, without osmnx or networkx: Rwanda's network builds in 15 s, where the route through osmnx took 300 s. Once stored, the whole country loads in under a second.
    -   A country uses its own extract whole, or its regional extracts with `regions=True`; a country that shares an extract, such as Singapore, is cut from it along its boundary. Any other source uses the smallest extracts that cover its area and is cropped to it as the fetcher would, joining extracts as if they were one file. `extracts=` names extracts directly; continents are used only when named.
    -   Extracts are stored by date in Geofabrik's own folders, checked against Geofabrik's checksums, with each network type's network saved beside its extract. The newest stored extract is used offline; `refresh`, `max_age_days`, and `date` choose another. A network's metadata records its extract's ID, date, URL, and replication timestamp.
    -   `crop_to_source` defaults to `True` for this handler.

-   **Spatial networks (`gigaspatial/processing/network/`)**
    -   `SpatialNetwork` holds nodes and edges as two tables, not as a networkx graph, with lengths in meters computed as osmnx does. Every edit returns a new network. Build one from a networkx or osmnx graph, from points joined to their nearest neighbours, or from tables.
    -   `insert_points` joins points such as schools to their nearest road in one batch, splitting each road once at all of its points. On Rwanda's roads it inserts 10,000 points in 1.8 s.
    -   Shortest path lengths and routes, nodes reachable within a distance, nearest targets by road, counts within a distance, connected components, minimum spanning trees, and links between disconnected parts, on scipy's sparse graph routines, with pandana as an optional backend.
    -   `simplify` removes nodes that only continue a road, with the same result as osmnx and 22 times faster on unsimplified Rwanda. `connecting_subnetwork` keeps only the roads that join a set of points: a Steiner tree, each point's path to its nearest root, or the paths between every pair.
    -   `ConnectionPlanner` plans how to connect points such as schools to an existing network such as fibre at the smallest shared cost. The existing network's nodes are roots, joined to one virtual root, so the plan is a Steiner tree in which a school may connect through another school: 4,037 km for 1,000 schools and 20 roots on Rwanda's roads, where each school's path to its nearest root takes 5,802 km, in 0.19 s. A `ConnectionPlan` holds the contracted network, the chosen road edges, the cost, and each terminal's status, root, and distance along the plan.
    -   `bridge_cost` lets a plan use straight-line links, such as microwave links, between parts of the network that no road joins, at a weight per metre and up to `bridge_max_distance`. A plan uses a link only where it is cheaper than the roads; bridges are edges of kind `bridge`, and each terminal's `bridged` says whether its path crosses one.
    -   `method="shortest_path"`, the default, models a phased rollout: terminals are connected one at a time, nearest first, to everything connected so far, and each gets its `order` and `marginal_cost`. 10,000 schools on Rwanda's roads take 4.4 s.
    -   `improve(plan)` shortens a plan by local search, with Uchoa and Werneck's key-path exchange and key-vertex elimination, and never makes it worse. On Rwanda's roads with 1,000 schools it saves 4.7% on the Steiner tree and 32% on the nearest-root paths, at about 5 s per pass; `time_limit` stops it early.
    -   `lower_bound(plan)` computes a lower bound on any plan's cost by Wong's dual ascent, and sets the plan's `bound` and `gap`, so every plan can say how far from the optimum it can be at most. On Rwanda's roads it takes 5 s for 1,000 schools and 41 s for 10,000, and shows the improved plans within 1.4% and 0.6% of the optimum.
    -   Validated against exact optima: on Kigali's roads, solved exactly with scipy's `milp`, improved plans were within 0.86% of the optimum and the bound within 1.1%; on SteinLib's test sets B to E, within 2.2% and 0.42% on average. `benchmarks/connection_planning/` holds the benchmarks.
    -   `save` and `load` store a network as a folder of Parquet files that GIS tools, DuckDB, and pandas read directly. `to_networkx` and `to_pandana` convert it for other libraries.

-   **GloFAS flood hazard handler (`gigaspatial/handlers/glofas.py`)**
    -   `GlofasHandler` loads Copernicus EMS flood maps for a country or a geometry. One load fetches one layer (`depth`, `depth_reclass`, `permanent_water`, or `spurious_depth`) and, for the depth layers, one return period (default 100).
    -   Tiles come from the published `tile_extents.geojson`. Stored paths include the layer and, for depth layers, the return period. Mask layers reject an explicit `return_period`.

-   **Optional extras.** `giga-spatial[roads]` installs osmnx for `OSMRoadsFetcher` and pyosmium for `OSMRoadsHandler`. `giga-spatial[pandana]` installs pandana for `SpatialNetwork.to_pandana` and `backend="pandana"`. Both are part of `giga-spatial[all]`.

### Changed

-   **Source geometry shared by handlers and fetchers (`gigaspatial/handlers/base/config.py`)**
    -   The body of `BaseHandlerConfig.extract_search_geometry` moved into the function `source_geometry`, which the method calls. Handler behaviour is unchanged.

-   **OpenStreetMap fetchers grouped in `gigaspatial/fetchers/osm/`**
    -   `OSMLocationFetcher` moved from `gigaspatial/fetchers/osm.py` to `gigaspatial/fetchers/osm/pois.py`, beside `OSMRoadsFetcher` in `roads.py`, as the OSM handler is grouped in `gigaspatial/handlers/osm/`. `from gigaspatial import OSMLocationFetcher`, `from gigaspatial.fetchers import OSMLocationFetcher`, and `from gigaspatial.fetchers.osm import OSMLocationFetcher` all still work.

-   **Download checksums (`gigaspatial/handlers/base/fetch.py`)**
    -   `stream_to_store` takes `md5=`, checked while the file streams; on a mismatch the file is removed and `ValueError` raised.

-   **`.pbf` paths (`gigaspatial/handlers/base/source.py`)**
    -   A string ending in `.pbf`, such as `"rwanda-latest.osm.pbf"`, is now a path source; before, it was taken for a country name.

### Fixed

-   **WorldPop catalog errors (`gigaspatial/handlers/worldpop.py`)**
    -   `WorldPopRestClient.get_datasets` retries connection errors, timeouts, truncated responses, responses that are not JSON, and HTTP 429, 500, 502, 503, and 504. If the catalog request still fails, that error is raised. A failed request is no longer reported as "No WorldPop datasets found".

### Documentation

-   A road networks guide, with a section on whole countries, an API page for spatial networks, `OSMRoadsFetcher` on the fetchers page, `OSMRoadsHandler` on the handlers page, and the list of optional extras on the installation page.
-   A spatial networks concept note, and a design and algorithm decisions document for the network, the OSM roads handler, and connection planning.
-   Five design decisions: ADR 0004, why a spatial network is held as tables; ADR 0005, how a saved network is laid out; ADR 0006, how OSM extracts and their networks are stored; ADR 0007, how extracts are chosen for a source; and ADR 0008, why connecting points to an existing network is a rooted Steiner tree.
-   Docs and package descriptions now cover the datasets and zone types the library ships, including road networks and GloFAS, and the docs template carries a Google Search Console verification tag.

## [v0.10.1] - 2026-10-21

### Changed

-   **Handler downloaders and readers build their own config (`gigaspatial/handlers/`)**
    -   Every downloader and reader declares its config class as `config_type`, and the base builds it: pass a config, a dict of its fields, or nothing for its defaults. Before, some components accepted only a dict and others only `None`; all now accept both. The 20 per-handler `__init__` methods that did this are gone.
    -   OpenCellID's downloader and reader, which took only a config, now accept a dict or nothing as well.

### Development

-   **Live tests are opt-in.** Tests marked `live` reach a real data source over the network and are skipped by default; run them with `pytest -m live`.
-   **Agent skills for adding a handler.** The team's coding-agent skills come from the `di-applied-science-skills` submodule under `.agents/vendor/`, and `CONTRIBUTING.md` explains how to install them. The handler contract they check against lives in `.agents/reference/handler-contract.md`.

## [v0.10.0] - 2026-10-20

### Added

-   **Streaming Field Extraction for Gzipped JSON Lines (`gigaspatial/core/io/readers.py`)**
    -   Added `iter_field_from_gzipped_jsonl` (and alias `read_field_from_gzipped_jsonl`) to enable memory-efficient, line-by-line extraction of specific fields from compressed `.jsonl.gz` datasets.
    -   Integrated `DataStore` abstraction support, allowing direct streaming from both local filesystem and cloud object stores (e.g., ADLS, S3).
    -   Implemented high-performance JSON parsing using `orjson` when installed, with automatic fallback to Python's standard `json` module.
    -   Added configurable missing-key handling via `ignore_missing` and `default` parameters, as well as automatic skipping of blank lines.

-   **Multi-layer KMZ support (`gigaspatial/core/io/readers.py`)**
    -   Enhanced `read_kmz()` to iterate over all KML files within a KMZ archive and merge them into a single GeoDataFrame.
    -   Added support for the optional `layer` parameter to filter and load specific layers from the archive.
    -   Included metadata columns `_kml_file` and `_layer_name` to identify the origin of each feature.

### Changed

-   **Documentation site and README**
    -   The README and the docs now lead with acquiring a published dataset, loading it for a source, and processing it. A generator maps a dataset onto points of interest or zones, and the result is a view.
    -   Getting started is a WorldPop-on-H3 tutorial, a datasets page (handler, fetcher, source, data store), and one configuration page.
    -   The user guide is six how-tos. The examples gallery and the separate zonal-statistics page leave the navigation.
    -   The API reference lists caller classes one at a time, then a Handler base section for adding a dataset. 
    -   The docs site title and the PyPI summary now say what the library does. `docs/llms.txt` and `docs/llms-full.txt` are the pages for language-model crawlers. PyPI keywords include `worldpop`, `h3`, and `buildings`.
    -   About is the project story, the team, and the roadmap. Changelog, design decisions, and license sit under Project.
    -   The docs are versioned with mike, starting with 0.10. A selector in the header switches versions, and older versions show a banner linking to the latest. Pages live under `https://unicef.github.io/giga-spatial/latest/`; the site root redirects there.

-   **Trino Engine Configuration (`gigaspatial/core/io/database.py`)**
    -   Made `connect_args` optional in `_create_trino_engine` by safely extracting it with `kwargs.pop()` to prevent `KeyError` exceptions when not explicitly passed.
    -   Ensured default `http_scheme` settings are preserved when merging user-supplied arguments.

-   **Bounding Box Pixel Calculation (`gigaspatial/processing/geo.py`)**
    -   Refactored `calculate_pixels_at_location` into `calculate_bbox_pixel_size`.
    -   Simplified Mercator scale distortion logic by removing redundant `pyproj` coordinate transformations and unused `crs` parameter.
    -   Added support for non-Point geometries by automatically falling back to centroid coordinates (`centroid.y`).

-   **Streaming writes across all `DataStore` backends (`gigaspatial/core/io/`)**
    -   `DataStore.write_file` now accepts a readable binary stream (any object with `.read()`) in addition to `str`/`bytes`, allowing large files (e.g. zip archive members) to be written without buffering their full contents in memory first.
    -   `ADLSDataStore.write_file` passes stream/bytes input straight through to `BlobClient.upload_blob`, which uploads in blocks (default 4 MiB) instead of loading the whole payload into memory. Added an `overwrite: bool = True` parameter.
    -   `LocalDataStore.write_file` now writes stream input via `shutil.copyfileobj`, copying in bounded chunks instead of requiring the full payload up front.
    -   `SnowflakeDataStore.write_file` gained the same `hasattr(data, "read")` branch, streaming to the local temp file via `shutil.copyfileobj` before the `PUT` upload.
    -   Added `ADLSDataStore.open_stream`, a context manager yielding a lazy, chunked read object (`StorageStreamDownloader`) for downloading blob contents without buffering the full file in memory.

-   **Explicit text encoding across all `DataStore` backends (`gigaspatial/core/io/`)**
    -   `DataStore.read_file`, `write_file`, and `open` now all accept an optional `encoding` parameter, with a new shared `DataStore.DEFAULT_ENCODING = "utf-8"` used whenever the caller doesn't specify one.
    -   `LocalDataStore.open` no longer relies on the platform's preferred encoding (`locale.getpreferredencoding`) for text mode; it now defaults explicitly to UTF-8, matching `ADLSDataStore` and `SnowflakeDataStore`. Previously, files written via `write_file` (always UTF-8) could fail to decode or decode incorrectly when read back via `open` on a non-UTF-8 locale (e.g. Windows) — most visible with non-ASCII school/site names.
    -   `ADLSDataStore.write_file` and `SnowflakeDataStore.write_file` now accept `encoding` for `str` input instead of hardcoding `"utf-8"` inline.

-   **Handler base split into a package (`gigaspatial/handlers/base/`)**
    -   `base.py` is now a `base/` package with one module per base class. `from gigaspatial.handlers.base import ...` is unchanged.

-   **Search key and search geometry (`gigaspatial/handlers/base/`)**
    -   **Breaking for custom handlers:** the abstract `get_relevant_data_units_by_geometry(geometry)` is renamed `get_relevant_data_units_by_key(search_key)`. Datasets indexed by something other than area (a country code, an HDX filter) override the new `get_search_key(source)` hook instead of `extract_search_geometry`, which no handler overrides any more.
    -   `extract_search_geometry` always returns the geometry in the config's `crs`. Input coordinates are read in the GeoDataFrame's own CRS, else in the `crs` option, else in EPSG:4326. The `crs` option now has this one meaning in every handler; it used to mean the target CRS in the base and the source CRS in GHSL.
    -   `crop_to_source=True` crops with that search geometry, so GeoDataFrames in any CRS and bare geometries passed with `crs=` are cropped correctly.
    -   `crop_to_source=True` no longer crops path sources (it used to raise), nor country sources on per-country datasets (WorldPop, OpenCellID, Google-Microsoft combined, Microsoft Buildings, HDX, RWI), where the loaded files already match the country. It raises `ValueError` for sources with no geometry, such as an HDX filter dict.
    -   A string source is treated as a file path only if it contains a path separator or ends in a known data file suffix. Country names containing a dot (e.g. `"St. Lucia"`) are no longer mistaken for paths.

-   **Private unit cache (`gigaspatial/handlers/base/resolution.py`)**
    -   The unit cache is internal to `BaseHandlerConfig`; handlers customise resolution only through `get_search_key` and `get_relevant_data_units_by_key`. The `_unit_cache` attribute is gone, and `get_cached_search_geometry` returns only a geometry (it used to return whatever search key was cached, e.g. a country code).
    -   The cache key includes the `crs` option, so the same coordinates read in two CRSs no longer share an entry. The search geometry is computed at most once per source, and only when cropping needs it.
    -   Ookla and Aqueduct are global datasets: their search key is `None`, so country sources resolve without fetching admin boundaries.
    -   `OoklaSpeedtestHandler.load_data` gained `crop_to_source` (default `True`, the previous behaviour). Quadkey filtering moved into `OoklaSpeedtestReader.crop_to_geometry`; point sources now work.

-   **Stored-file path contract (`gigaspatial/handlers/base/`)**
    -   New per-unit hooks: `get_stored_paths(unit)` returns the files a data unit is stored as (what ends up in the `DataStore` after download, not the remote archive), and `is_unit_available(unit, paths)` decides whether it needs downloading. `get_data_unit_path` is no longer abstract; it is the default single-file helper. `get_data_unit_paths(units)` is base-owned and flattens `get_stored_paths`.
    -   `ensure_data_available` downloads exactly the units that are not available, without guessing which path belongs to which unit and without re-resolving paths after download. The fallback to `downloader.download(source)` is gone.
    -   `get_available_data_info` counts data units (`total_data_units`, `available_data_units`, `missing_data_units`); `available_paths` / `missing_paths` still list stored files.
    -   GHSL: `get_data_unit_path` returns the extracted `.tif`; the `file_ext` argument and the `get_available_data_info` override are removed. With `extract=False` the zip is saved next to it.
    -   WorldPop: school-age and under-18 zip resources are stored as their extracted `.tif` files, and count as available once any is extracted, whatever the demographic filters.

-   **Typed handler options (`gigaspatial/handlers/base/options.py`)**
    -   New frozen `ResolveOptions` (`crs`), `DownloadOptions` (`show_progress`) and `ReadOptions` dataclasses. A config, downloader or reader declares the subclass it takes through `options_type`; its hooks (`get_search_key`, `get_relevant_data_units_by_key`, `get_stored_paths`, `download_data_unit`, `load_from_paths`) then receive one options object instead of `**kwargs`.
    -   Public entry points (`load_data`, `download_and_load`, `ensure_data_available`, `get_available_data_info`, `reader.load`, `reader.resolve_source_paths`, `downloader.download`, `download_data_units`, `config.get_relevant_data_units`, `get_data_unit_paths`, `get_search_geometry`) sort their keyword arguments into these objects and raise `TypeError` for a keyword no component declares. `get_available_data_info` raises it instead of returning an error dict.
    -   Resolve options are part of the unit cache key.
    -   `download_data_units` no longer reads a `desc` keyword; `show_progress=False` hides its progress bar.
    -   `ResolveOptions` also carries `country_geom_path` / `country_data_store`, the boundary used for a country source. New shared `RasterReadOptions` (`merge_rasters`).
    -   `BaseHandler.select_options(kwargs)` returns the keywords that are options of the handler, for callers that share keyword arguments between a handler and other consumers. The POI and zonal generators use it, so their extra keywords (e.g. `project`, `stat`) no longer reach `load_data`.
    -   GHSL, WorldPop, WRI Aqueduct and NASA SRTM take typed options and raise `TypeError` for unknown keywords:
        -   GHSL: download options `extract` and `file_pattern` (`GHSLDownloadOptions`), read option `merge_rasters`. The `GHSLDataDownloader.download`, `GHSLDataReader.load` and `GHSLDataHandler.load_data` overrides are removed (same defaults). `download_by_country(data_store=, country_geom_path=)` passes the boundary as resolve options.
        -   WorldPop: the demographic filters `sex`, `education_level` (alias `level`), `ages`, `min_age` and `max_age` are resolve options (`WPResolveOptions`). Age-structure `.tif` files outside the selected cohorts are no longer downloaded, only skipped at load. The `WPPopulationConfig.demographic_filter` field, `_filter_age_sex_paths` and the `WPPopulationReader.load` override are removed.
        -   NASA SRTM: read options `as_dataframe` and `dropna` (`SRTMReadOptions`).
        -   Aqueduct: `load_data` keywords are no longer forwarded to `TifProcessor`.
        -   `load_into_dataframe` / `load_into_geodataframe` (GHSL, WorldPop, Aqueduct) send handler options to `load_data` and the remaining keywords (e.g. `band_number`) to `TifProcessor.to_dataframe` / `to_geodataframe`, instead of sending every keyword to both.
    -   Google Open Buildings, Microsoft Buildings, Google-Microsoft combined buildings, Ookla and OpenCellID take typed options and raise `TypeError` for unknown keywords:
        -   Google Open Buildings: `data_type` is a resolve option (`GoogleOpenBuildingsResolveOptions`) stored on each unit, so points and polygons resolve, download and cache separately. The `GoogleOpenBuildingsReader.load` override is removed.
        -   Microsoft Buildings: a country missing from the location mapping uses `country_geom_path` / `country_data_store` for its tile lookup; `download_by_country(country_geom_path=)` was previously ignored.
        -   Google-Microsoft combined: read options `source_filter` and `min_confidence` (`GoogleMSReadOptions`) now filter the loaded buildings; before, they were passed to the file reader.
        -   OpenCellID: read options `created_newer`, `created_before`, `drop_duplicates` and `as_geodataframe` (`OpenCellIDReadOptions`).
        -   Ookla: `show_progress=False` hides the file download bar.
    -   HDX and RWI take typed options and raise `TypeError` for unknown keywords:
        -   Resolve options `key`, `exact_match` and `token_match` (`HDXResolveOptions`); they are now part of the unit cache key. RWI's `RWIResolveOptions` defaults `token_match=True` instead of injecting it.
        -   Keywords for `read_dataset` (e.g. `sep`, `sheet_name`) are passed as the read option `read_kwargs={...}` (`HDXReadOptions`) instead of as loose keywords.
    -   Every handler now declares its options; the base defaults are plain `ResolveOptions` / `DownloadOptions` / `ReadOptions`. The hooks `get_search_key`, `get_data_unit_path`, `get_stored_paths` and `extract_search_geometry` take an options object and no `**kwargs`.
    -   `BaseHandler.select_options(kwargs, *components)` can keep only some components' options (e.g. `handler.config` for resolve options).

-   **Threaded downloads and one download error contract (`gigaspatial/handlers/`)**
    -   `download_data_units` runs `download_data_unit` in `n_workers` threads instead of a `multiprocessing` pool. Downloaders no longer need to be picklable, and the HDX and Ookla `n_workers=1` pins are removed (verified live with 4 workers).
    -   `download_data_unit` returns its stored path(s) or raises. The base logs a failed unit with its traceback and carries on with the others; before, the first failure stopped the remaining units, and most downloaders returned `None` instead of raising. Programming errors (`TypeError`, `AttributeError`, `NameError`) still propagate.
    -   New `gigaspatial/handlers/base/fetch.py`: `stream_to_store` (streams a URL into the data store and removes a partial file on failure), `extract_zip_to_store` (stores the members of a downloaded zip that match a pattern; raises if none match) and `tiles_intersecting` (tile-grid lookup with reprojection). GHSL, WorldPop, Google Open Buildings, Microsoft Buildings, Google-Microsoft combined (HTTPS), Ookla, OpenCellID, WRI Aqueduct and NASA SRTM downloaders use them; HDX keeps the HDX client but now raises on failure.
    -   Download progress bars follow `show_progress` for every handler, and every request has a timeout.

-   **Handler base cleanup (`gigaspatial/handlers/base/`)**
    -   The unused `BaseHandlerReader._pre_load_hook` / `_post_load_hook` are removed; `load` passes the resolved paths to `load_from_paths` as strings, and the Google-Microsoft combined centroid methods call `resolve_source_paths` directly.
    -   HDX stores each resource under the file name of its download URL (e.g. `ken_relative_wealth_index.csv`), falling back to the resource name. Resources were stored under their title before, which often had no extension, so `read_dataset` could not infer the format. HDX files already stored under their title are downloaded again under the new name.
    -   The quickstart documents handler options, cropping and the download error contract.

-   **Public import paths and lazy loading (`gigaspatial/__init__.py`, subpackage `__init__.py` files)**
    -   `import gigaspatial` loads in milliseconds instead of several seconds. The top level, `gigaspatial.handlers`, `gigaspatial.fetchers`, and `gigaspatial.processing.elevation` import each name the first time it is used, so optional integrations such as Earth Engine, Snowflake, and BigQuery load only when used.
    -   The top level now holds every handler, fetcher, image downloader, view generator, grid, data store, and client. New there: `NasaSRTMHandler`, `AdminBoundariesViewGenerator`, `MapboxImageDownloader`, and `MaxarImageDownloader`.
    -   Fetchers moved from `gigaspatial.handlers` to the new `gigaspatial.fetchers` subpackage: `OSMLocationFetcher`, `OvertureAmenityFetcher`, `HealthSitesFetcher`, the Giga fetchers, `UnicefDataFetcher`, `MLabConfig`, and Earth Engine (`GEEProfiler`, `GEEConfig`, `GEEDatasetRegistry`, `GEEDatasetEntry`).
    -   `MLabHandler` is renamed `MLabFetcher`. It queries BigQuery and returns records, so it is a fetcher, not a handler. There is no alias for the old name.
    -   Image downloaders moved to the new `gigaspatial.image_downloaders` subpackage: `MapboxImageDownloader`, `MaxarImageDownloader`, and `MaxarConfig`.
    -   `GeoRepoClient` moved from `gigaspatial.handlers.unicef.georepo` to `gigaspatial.handlers.georepo` and is importable from `gigaspatial.handlers`.
    -   `gigaspatial.core.schemas` exports the partner tables and their processors, for example `from gigaspatial.core.schemas import TransmissionNodeTable`.
    -   Every public subpackage declares `__all__`, and the star imports in `gigaspatial.core.io` and `gigaspatial.processing` are explicit, so helper names such as `os`, `pd`, and `Path` no longer leak from them. Package code uses absolute imports.
    -   The supported paths are recorded in `docs/adr/0003-public-import-paths.md`. The API reference shows the import to use on each page.

### Removed

-   **Import aliases and old paths**
    -   The `gigaspatial.io`, `gigaspatial.elevation`, and `gigaspatial.algorithms` aliases. Use `gigaspatial.core.io`, `gigaspatial.processing.elevation`, and `gigaspatial.processing.algorithms`. `from gigaspatial import *` no longer replaces the standard library's `io`.
    -   Fetchers, Earth Engine classes, and image downloaders under `gigaspatial.handlers`, for example `gigaspatial.handlers.OSMLocationFetcher` or `gigaspatial.handlers.osm`. Import them from `gigaspatial`, `gigaspatial.fetchers`, or `gigaspatial.image_downloaders`.
    -   The re-exports in `gigaspatial.core`. Import from `gigaspatial.core.io` or `gigaspatial.core.http`.
    -   `get_country_boundaries_by_iso3` from `gigaspatial.handlers`. Use `AdminBoundaries.create(...)` or `AdminBoundaries.from_georepo(...)`.

### Fixed

-   **`LocalDataStore.write_file` crashing on stream input**
    -   Previously raised `TypeError` when passed a file-like object (e.g. from `zipfile.ZipExtFile`), since `data` was passed unread directly to a binary file's `.write()`. Now streams via `shutil.copyfileobj`.

-   **Handler contract breaks (`gigaspatial/handlers/`)**
    -   `OoklaSpeedtestHandler.load_data()` with no source, or with a file path, raised `Unsupported source type`; `ensure_available=False` was ignored.
    -   `GoogleOpenBuildingsDownloader` and `GoogleMSBuildingsDownloader` rejected the keyword arguments forwarded by the base, so `download_data_units(...)` with options and `GoogleOpenBuildingsDownloader.download_by_country()` raised `TypeError`.
    -   Passing `crs=` to Google Open Buildings or NASA SRTM, or `token_match=` to RWI, raised `TypeError` (duplicate keyword).
    -   `GHSLDataConfig` rejected `GHS_BUILT_S` at 10 m resolution.
    -   `BaseHandler.ensure_data_available` no longer turns every error into `False`. Errors while resolving the source, and programming errors raised by a downloader, propagate; other download failures are logged with their traceback and `False` is returned if files are still missing.
    -   Microsoft Buildings point sources raised `TypeError` inside `MercatorTiles.from_spatial`; they now resolve like any other source.
    -   `ensure_data_available(path, force_download=True)` returned `False` for an existing file; it now returns `True` (path sources cannot be re-downloaded).
    -   `get_data_unit_paths("unit")` split a single string unit into characters.

-   **GHSL tile grid download disabled certificate checks process-wide (`gigaspatial/handlers/ghsl.py`)**
    -   Loading the tile grid replaced Python's default HTTPS context with an unverified one, turning off certificate verification for every later `urllib` request in the process, and silenced `InsecureRequestWarning` globally. It now downloads with one verified `requests` call with a timeout, and reads and writes the tile cache through the data store.
    -   New config field `verify_tiles_ssl` (default `True`). Set it to `False` only behind a proxy that re-signs HTTPS traffic; it turns off verification for the tile-grid request alone. A certificate failure raises a `ValueError` that names it.

-   **Handler constructors dropped config fields (`gigaspatial/handlers/`)**
    -   `GHSLDataHandler`, `OoklaSpeedtestHandler`, `AqueductFloodHandler`, `WPPopulationHandler` and `GoogleMSBuildingsHandler` accepted config fields such as `base_path` or `n_workers` and silently ignored them; `HDXHandler` and `RWIHandler` raised `TypeError` for them. `BaseHandler.__init__` now passes config fields to `create_config`, so they reach the config in every handler.
    -   Passing config fields together with `config=` raises `TypeError` instead of ignoring them.
    -   Handler configs reject unknown fields (`extra="forbid"`): a misspelled field such as `base_pth=` raises `TypeError` from the handler constructor, and `ValidationError` when the config is built directly. Before, the pydantic configs silently ignored it.

-   **`GoogleMSBuildingsConfig.get_available_units()` raised `AttributeError`** without a country, since it read `self.config.data_format` on the config itself.

## [v0.9.8] - 2026-07-21

### Added

-   **Wireless site and access-service infrastructure schemas (`gigaspatial/core/schemas/`)**
    -   Added `WirelessSite`, `WirelessSiteProcessor`, and `WirelessSiteTable` to represent shared physical locations hosting wireless infrastructure, including towers, rooftops, masts, poles, relays, hubs, and customer-premises sites.
    -   Added `WirelessAccessService`, `WirelessAccessServiceProcessor`, and `WirelessAccessServiceTable` to represent wireless access capabilities delivered from a `WirelessSite`, supporting `mobile`, `fixed_wireless`, `mixed`, and `unknown` access-service roles.
    -   Added typed filtering, grouping, and retrieval helpers across both tables, including filtering by site, service type, operational status, provider, access technology, backhaul type, and capacity thresholds.
    -   Added source-column aliasing and normalization pipelines for common infrastructure dataset variations, including legacy cell/tower identifiers, operators, technologies, radio generations, frequency bands, service roles, statuses, capacity, and antenna-height fields.
    -   Added normalization for service-level technology collections, site-level radio-generation summaries, frequency-band lists, provider lists, boolean status values, backhaul aliases, and invalid negative constrained measurements.

-   **Automatic latest-release resolution for Overture Places fetcher (`gigaspatial/handlers/overture.py`)**
    -   Added `OvertureAmenityFetcher.get_latest_release()` classmethod to resolve the most recent Overture release by querying the official Overture STAC catalog (`stac.overturemaps.org`).
    -   Changed default `release` value from a hardcoded release string to `"latest"`, so new instances automatically target the current Overture release at query time unless an explicit version is pinned.
    -   Added fallback handling in `__post_init__` to gracefully degrade to a hardcoded default release with a logged warning if the STAC catalog is unreachable or returns an unexpected response, avoiding hard failures on instantiation.

### Changed

-   **Replaced legacy `CellTower` and `Cell` schemas with physical-site and access-service models (`gigaspatial/core/schemas/`)**
    -   Removed `CellTower`, `Cell`, `CellTowerProcessor`, `CellProcessor`, `CellTowerTable`, and `CellTable`.
    -   Replaced the former tower-centric model with `WirelessSite`, which represents shared physical-site infrastructure such as structure type, structure height, power, backhaul, ownership, providers, and upstream transport relationships.
    -   Replaced the former cell-level model with `WirelessAccessService`, which represents the delivered access capability and stores service-specific technology, spectrum, frequency bands, provider, capacity, sector-count, and antenna-height information.
    -   Moved frequency bands, sector counts, access capacity, and representative antenna heights from the former site/tower domain into `WirelessAccessService`, preventing shared-site records from incorrectly representing attributes that may differ across hosted services.
    -   Retained `WirelessSite` summaries for access-service roles, access technologies, radio generations, highest hosted antenna height, and aggregate site backhaul capacity, allowing direct source reporting and service-derived enrichment.

-   **Optimized `is_dir` performance (`gigaspatial/core/io/adls_data_store.py`)**
    -   Refactored `is_dir` to check for child directories/files using `list_files_iter` instead of `list_files`.
    -   Added a `results_per_page` parameter to `list_files_iter` and configured `is_dir` to query with `results_per_page=2` to ensure Azure only fetches the minimum required blobs rather than a full page (usually 5,000 items).
    
-   **DataStore optionality for writers (`gigaspatial/core/io/writers.py`)**
    -   Made `data_store` parameter optional in `write_json`, `write_dataset`, and `write_datasets` (defaulting to `None`).
    -   Configured the functions to automatically assume and fall back to `LocalDataStore` if `data_store` is not explicitly provided, aligning with the pattern used in `readers.py`.

-   **Building mapping defaults and cleanup (`gigaspatial/generators/zonal/`)**
    -   Added `map_buildings()` overrides across spatial view generators (`AdminBoundariesViewGenerator`, `H3ViewGenerator`, `MercatorViewGenerator`, and `S2ViewGenerator`) to fallback to instance `_country` when `country` is omitted.
    -   Propagated `data_store=self.data_store` into `GoogleMSBuildingsHandler` instantiation in `map_buildings()`.
    -   Removed the `source_filter` parameter from `GeometryBasedZonalViewGenerator.map_buildings()`.

-   **Overpass API Fetcher Reliability & Compliance (`gigaspatial/handlers/osm.py`)**
    -   Configured explicit default HTTP headers (`User-Agent`, `Accept`, `Accept-Encoding`) to comply with Overpass API client identification policy and resolve HTTP 406 response rejections.
    -   Updated Overpass base endpoint to HTTPS (`https://overpass-api.de/api/interpreter`).
    -   Added automatic POST switching for query bodies exceeding 4000 characters to prevent URL truncation by proxies.
    -   Added client request timeout buffers (`timeout + 30`) to avoid client-side drops before server query completion.
    -   Configured immediate failure handling for non-retryable HTTP status codes (`400`, `406`).
    -   Sequentialized node/relation and way query execution to strictly adhere to Overpass API fair-use guidelines and prevent IP blocks.

### Fixed

-   **Admin Boundary Zone ID Column (`gigaspatial/generators/zonal/admin.py`)**
    -   Fixed `zone_id_column` passed during `AdminBoundariesViewGenerator` initialization from `"id"` to `"boundary_id"`.

-   **Robust Path Handling in `ensure_data_available` (`gigaspatial/handlers/base.py`)**
    -   Fixed a `ValueError` that occurred during `load_centroids` caching in the buildings engine when specific file paths were passed as data sources.
    -   Updated `ensure_data_available` in `BaseHandler` to natively support `Path` objects, bypassing abstract unit resolution (`get_relevant_data_units`) when explicit file paths are provided.

-   Resolved a `ModuleNotFoundError` during package import caused by the missing dependency in `processing.elevation.los_analyzer`.

### Packaging & DevOps Modernization

-   **Declarative Configuration Upgrade**: Fully migrated package setup blueprints out of legacy `setup.py` scripts and into a modern, unified `pyproject.toml` file adhering strictly to PEP 517, 621, and 639 specifications. 
    -   **Eliminated Runtime Overhead**: Removed the fragile custom `requirements.txt` parsing function, allowing modern dependency resolvers (`pip`, `uv`) to parse package metadata efficiently without spinning up standalone setup subprocesses.
    -   **Clean Version Management**: Configured dynamic version tracking via `tool.setuptools.dynamic` to directly link distribution distributions to your main source code anchor (`gigaspatial.__init__.__version__`).

-   **Self-Referential Extra Targets**: Refactored the `all` optional dependency umbrella using clean, declarative PEP 508 self-references (`giga-spatial[gee]`, `giga-spatial[bq]`, etc.), removing imperative list-flattening logic entirely.

### Python 3.13 & 3.14 Runtime Support & Packaging Enhancements

-   **Python 3.13 & 3.14 Ecosystem Readiness**: Added explicit support and build classifiers for **Python 3.13** and **Python 3.14**

-   **C-Extension & Binary Wheel Flexibility**: Unpinned rigid exact-version constraints on C-bound packages (`rasterio>=1.3.10`, `pycountry>=24.6.1`, `mercantile>=1.2.1`). This allows package managers (`pip`, `uv`) to automatically pull compatible binary wheels or source builds on newer CPython runtime environments without installation collisions.

-   **Modular Infrastructure Decoupling (`hdx` & `maxar`)**:
    - **Lightweight Baseline Installation**: Decoupled specialized remote API clients from core dependencies, keeping standard spatial operations lean.
    - **New Dedicated Extra Targets**:
        - `maxar`: Isolated `OWSLib>=0.31.0` for web coverage/map service pipelines (`pip install "giga-spatial[maxar]"`).
        - `hdx`: Isolated `hdx-python-api>=6.3.8` for Humanitarian Data Exchange dataset processing (`pip install "giga-spatial[hdx]"`).
    - **PEP 508 Umbrella Alignment**: Added `giga-spatial[maxar]` and `giga-spatial[hdx]` to the `all` extra array, ensuring full-stack developer installs (`pip install "giga-spatial[all]"`) continue to bundle every supported driver seamlessly.

### Dependencies

-   Added `plotly` to the project requirements to ensure graphical rendering capabilities are available for downstream visualization workflows.

-   Replaced the legacy PyPI wrapper placeholder `bs4==0.0.2` with the official canonical specification `beautifulsoup4>=4.12.0`.

## [v0.9.7] - 2026-07-01

### Added

-   **Atmospheric Refractivity Module (`gigaspatial/processing/elevation/refractivity.py`)**
    -   Implemented a new ITU-R P.453-14 refractivity model to derive effective Earth radius ($k$) factors.
    -   **Multi-Modal Lookup**: Includes a fast climate-zone Look-Up Table (LUT) for lightweight environments and optional `itur` package delegation for high-accuracy, spatially-gridded ($p=50\%$) median refractivity mapping.
    -   **High-Availability Planning**: Added `get_worst_case_k_factor` based on ITU-R P.530 criteria, providing conservative $k$ values ($0.6$ to $0.8$) necessary to validate link clearance against sub-refractive "Earth bulging" events.

-   **Forward Azimuth & Point-to-Point Link Alignment**
    -   Added a new `_calculate_azimuth(lat1, lon1, lat2, lon2)` static helper to `LOSAnalyzer` using spherical trigonometry to compute the initial compass bearing from transmitter to receiver.
    -   Exposed the resulting `azimuth_deg` directly as a float attribute on the `LOSResult` dataclass, normalized to the range $[0, 360)^\circ$ (where $0^\circ = \text{North}$ and $180^\circ = \text{South}$).
    -   Integrated the azimuth output into the public .summary() API to provide immediate antenna alignment metrics alongside clearance data.

-   **Radio Horizon & Antenna Alignment Metrics**
    -   Added `LOSAnalyzer.calculate_radio_horizon_km` as a public $O(1)$ spatial pre-filter. Calculates the theoretical smooth-Earth radio horizon ($d = \sqrt{2 \cdot R_{eff} \cdot h}$) to efficiently cull impossible link candidates before performing expensive terrain profile processing.
    -   Added `_calculate_elevation_angle` to compute the required mechanical tilt for antenna installation. Accounts for the target receiver dropping below the local horizontal plane due to Earth curvature, returning the tilt angle in degrees.

-   **Memory-Safe Centroid Caching for Combined Buildings Dataset (`GoogleMSBuildingsHandler`)**
    -   Introduced a highly optimized pipeline to extract and cache building geometries as lightweight `.npz` coordinate arrays, explicitly designed to prevent Out-Of-Memory (OOM) crashes on massive country-level datasets.
    -   **`generate_centroid_cache(source, force, **kwargs)`**: Bypasses Pandas entirely by using direct PyArrow row-group streaming combined with Shapely's vectorized C-backend (`from_wkb`). Drastically reduces memory and disk footprint by casting coordinates to `np.float32` before saving to a compressed NumPy archive.
    -   **`load_centroids(source, force, **kwargs)`**: Provides a seamless retrieval mechanism that dynamically resolves data sources (handling both single country files and multi-file S2 grids), auto-generates missing caches, and safely concatenates results into a unified $N \times 2$ matrix via `np.vstack`.
    -   **Architectural Impact**: Unlocks lightning-fast access to pure coordinate matrices for downstream proximity and density computations (e.g., KD-Trees) while maintaining perfect API symmetry with the standard `handler.load()` workflow.

### Changed

-   **Elevation Dependency Refactor**
    -   Added the `itur` package to an optional dependency under the new `[elevation]` extra (`pip install "giga-spatial[elevation]"`), ensuring the base library remains lightweight while enabling high-accuracy refractivity mapping when needed.

-   **Elevation Caching & Concurrency Optimizations (`SRTMManager`, `SRTMParser`)**
    -   **Tier-2 Disk Cache**: Integrated a lifecycle-bound temporary directory (`tempfile.TemporaryDirectory`) in `SRTMManager` to cache raw `.hgt.zip` tile files locally, passing the cache path to `SRTMParser`. This prevents expensive network re-fetches from ADLS on memory-resident LRU cache evictions.
    -   **Double-Checked Concurrency Locking**: Added a global coordinator lock (`_global_lock`) and per-tile lock registry (`_tile_locks`) to eliminate thundering herd problems, preventing race conditions or duplicate network downloads when concurrent threads request the same missing tile.
    -   **Lifecycle Clarification**: Added clear docstring warnings inside `SRTMManager` detailing the instance-bound nature of the caching layers, advising developer reuse of instances.
    -   **Performance Gains**: Benchmarks on a 100-point batch run demonstrate a **~75% reduction in execution time**.

-   **Buildings Processing Engine Refactor (`GoogleMSBuildingsEngine`)**
    -   **Hyper-Optimized Inner Loops**: Completely removed Pandas and GeoPandas overhead from `count_buildings_in_zones` and `nearest_buildings_to_pois`. The engine now exclusively consumes the lightweight `.npz` centroid caches.
    -   **Vectorized Spatial Operations**: Replaced DataFrame-based spatial joins with pure C/Cython numerical computations, utilizing `scipy.spatial.cKDTree` for nearest-neighbor searches and vectorized `shapely.points()` for point-in-polygon evaluations.
    -   **View Mapper Simplification**: Refactored `find_nearest_buildings` and `_find_nearest_building_globally` to seamlessly interface with the new centroid-aware engine, deprecating the legacy `source_filter` to streamline the mapping pipeline.
    -   **Performance Impact**: Benchmarks for nearest-building searches show a massive **90-96% reduction in execution time** and an **80-90% reduction in peak memory** across both local and remote (ADLS) environments. For example, processing Mexico remotely (ADLS) dropped from ~32.5 minutes (7.5GB RAM) to ~1.4 minutes (1.3GB RAM).

### Fixed

-   **MSBuildingsReader**: 
    -   Resolved a `TypeError` in `MSBuildingsReader` by adjusting the `read_ms_dataset` signature to accept `file_path` positionally and `data_store` as a keyword argument, matching the invocation pattern of `_load_tabular_data`.

## [v0.9.6] - 2026-06-11

### Added

-   **Elevation Processing Module (`gigaspatial/processing/elevation/`)**
    -   Introduced a new `elevation` submodule to centralize geospatial terrain processing, explicitly decoupling terrain analytics from raw data ingestion.
    -   **`los_analyzer.py` (`LOSAnalyzer`, `LOSAnalyzerConfig`, `LOSResult`)**: 
        -   Added a comprehensive, stateless tool for dual-state Line-of-Sight (LOS) and Fresnel zone analysis.
        -   **Dual-state evaluation**: Validates links against standard median refractivity (e.g., $k = 4/3$) and worst-case sub-refractive conditions (e.g., $k = 0.6$, Earth bulging) to ensure infrastructure-grade availability.
        -   **RF Propagation Features**: Computes Earth curvature corrections, variable Fresnel zone clearance requirements, and estimates worst-case knife-edge diffraction loss via ITU-R P.526 approximation.
        -   **Stateless Architecture**: Designed `LOSAnalyzer` to retain the SRTM cache while accepting link-specific parameters (antenna heights, frequency) at call time (`analyze()` or `analyze_profile()`), enabling highly efficient batch processing.
        -   **Visualization**: Included a built-in `plot()` method in `LOSResult` that generates interactive Plotly profiles mapping effective terrain, visual LOS, and Fresnel boundaries.

-   **`DemographicPathFilter` frozen dataclass (`gigaspatial/handlers/worldpop.py`)**
    -   `from_kwargs(**kwargs)` constructor normalising `sex`, `education_level`/`level`, `ages`, `min_age`, and `max_age` from caller kwargs into typed frozensets.
    -   `has_filters` property for a cheap boolean guard before applying filtering.
    -   `filter_paths(paths, project, school_age, _logger)` method encapsulating all three demographic filename patterns: standard age-band (`ISO3_SEX_AGE_YEAR.tif`), school-age (`ISO3_F_M_LEVEL_YEAR.tif`), and under-18 (`ISO3_SEX_Under_18_YEAR.tif`).

-   **Unit tests for `resolve_dataset_category` and `DemographicPathFilter` (`tests/handlers/test_worldpop_config.py`)**
    -   Table-driven tests requiring no `WPPopulationConfig` instantiation or I/O overhead.
    -   Covers: happy-path category resolution for all release/project/resolution combinations, `normalized_fields` correctness (including a no-spurious-overrides assertion), warning emission for every auto-correction path, `ValueError` for all documented invalid combinations, `DemographicPathFilter` construction and immutability, `has_filters` property, and `filter_paths` behaviour across all three filename patterns including mixed-corpus directories.

-   **LP DAAC credential tests (`tests/handlers/srtm/test_lpdaac_credentials.py`)**
    -   Mocked regression tests for the Basic-auth GET credential fetch flow and 401 error messaging.

-   **SRTM HTTPS URL tests (`tests/handlers/srtm/test_nasa_srtm_urls.py`)**
    -   Unit tests for `get_tile_url()` across 30m/90m resolutions and public vs protected collection paths.


### Changed

-   **NASA SRTM Handler: LP DAAC HTTPS download (`gigaspatial/handlers/srtm/nasa_srtm.py`)**
    -   Replaced broken USGS HTTP tile URLs with LP DAAC Earthdata Cloud HTTPS URLs (`https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL{1,3}.003/...`).
    -   `NasaSRTMDownloader` streams tiles via authenticated `EarthdataSession` GET requests; `lp-prod-public` uses anonymous HTTP.
    -   Added `get_tile_url()` and `https_base_url` config; `LPDAAC_S3_BUCKET` selects the collection path segment in URLs.
    -   `LPDAACS3CredentialProvider` retained in `gigaspatial/handlers/srtm/utils.py` for future direct-S3 access (not used by default downloads).
    -   `SRTMManager` auto-download uses `NasaSRTMConfig.get_tile_url()`.

-   **WorldPop Configuration Refactor: Separate Category Resolution and Path Filtering (`gigaspatial/handlers/worldpop.py`)**
    -   Extracted dataset category resolution out of the `WPPopulationConfig` Pydantic validator into a standalone pure function `resolve_dataset_category(release, project, year, resolution, un_adjusted, constrained, school_age, under_18, dug_level)` that returns `(dataset_category, normalized_fields, warnings)` with no side effects, making all release/project/constraint combinations independently testable without constructing a config object.
    -   Added module-level constants `AVAILABLE_YEARS_GR1`, `AVAILABLE_YEARS_GR2`, and `AVAILABLE_RESOLUTIONS`, shared between `resolve_dataset_category` and `WPPopulationConfig` as a single source of truth.
    -   Replaced the `_temp_age_sex_filters` dict side-channel with `DemographicPathFilter`, a frozen dataclass encapsulating all demographic TIF path-filtering logic. Constructed explicitly via `DemographicPathFilter.from_kwargs(**kwargs)` at the call site and stored in the new typed `config.demographic_filter` field, replacing the hidden intermediate state.
    -   `WPPopulationConfig.validate_configuration` now delegates entirely to `resolve_dataset_category`; field normalisation overrides (e.g. `year`, `resolution`, boolean flags) and warning logging are applied from the returned values rather than encoded inline in the validator.
    -   `WPPopulationConfig.get_data_unit_paths` constructs a `DemographicPathFilter` from `kwargs` and assigns it to `self.demographic_filter`, replacing the `self._temp_age_sex_filters` assignment.
    -   `WPPopulationReader.load_from_paths` now consumes `config.demographic_filter` directly instead of checking for the removed `_temp_age_sex_filters` attribute; falls back to constructing a `DemographicPathFilter.from_kwargs(**kwargs)` on-the-fly when no pre-stored filter is present, so callers may also pass filter criteria directly to `load_from_paths`.
    -   `_filter_age_sex_paths` retained as a backward-compatible shim delegating to `DemographicPathFilter.filter_paths`.

-   **Consolidated Satellite Imagery Pixel Resolution Helper (`gigaspatial/processing/`)**
    -   Moved `calculate_pixels_at_location` from `sat_images.py` to `geo.py` to group projection/coordinate utilities logically and remove the shallow, single-function `sat_images.py` module.
    -   Removed `from gigaspatial.processing.sat_images import *` from `gigaspatial/processing/__init__.py` and deleted `sat_images.py`.

-   **`EntityTable`: Unified and delegated loading pipeline (`gigaspatial/core/schemas/entity.py`)**
    -   Centralised all cleaning and processor instantiation logic in `from_dataframe`, which now accepts a `clean: bool = True` parameter and a `processor: Optional[Union[Type[EntityProcessor], EntityProcessor]] = None` parameter.
    -   When `processor` is provided as a class (not an instance), `from_dataframe` automatically instantiates it with no arguments; passing a pre-configured instance is also supported.
    -   `from_file` and `from_files` now both accept the same `clean` and `processor` keyword arguments and delegate directly to `from_dataframe`, eliminating duplicated `if clean: processor.process(df)` branching that previously lived in each subclass.

-   **Consolidated Table Initialization API across all domain schemas**
    -   Updated all domain-specific `EntityTable` subclasses to align their `from_file`, `from_dataframe`, and `from_files` signatures with the refactored base class. Affected files:
        -   `gigaspatial/core/schemas/cell_tower.py` (`CellTowerTable`)
        -   `gigaspatial/core/schemas/transmission_node.py` (`TransmissionNodeTable`)
        -   `gigaspatial/core/schemas/mobile_coverage.py` (`MobileCoverageTable`)
        -   `gigaspatial/core/schemas/building_footprint.py` (`BuildingFootprintTable`)
        -   `gigaspatial/core/schemas/admin_boundary.py` (`AdminBoundaryTable`)
        -   `gigaspatial/core/schemas/cell.py` (`CellTable`)
    -   Each subclass now passes a **class reference** (e.g. `processor=CellTowerProcessor`) rather than a pre-built instance as its default, deferring instantiation to the base class.
    -   Removed all redundant `if clean: ...` blocks from subclass implementations; cleaning is uniformly handled by `EntityTable.from_dataframe`.

-   **`TransmissionNodeTable` filter methods: accept strings in addition to enum values (`gigaspatial/core/schemas/transmission_node.py`)**
    -   Updated `filter_by_node_type`, `filter_by_node_types`, `filter_by_status`, `filter_by_medium`, and `filter_by_backhaul_technology` to accept either the corresponding enum member *or* its plain string value (e.g. `“fiber”`, `“backbone”`, `“operational”`, `“mpls”`).
    -   String values are coerced through the enum constructor (`TransmissionMedium(medium)`) before comparison, ensuring they match the canonical stored value as set by Pydantic’s `use_enum_values=True`. Invalid strings raise a `ValueError` from the enum constructor rather than silently returning empty results.
    -   `filter_by_node_types` likewise accepts `Set[Union[NodeType, str]]`, supporting mixed sets of enum members and strings.
    -   Updated type annotations to `Union[<Enum>, str]` across all affected methods and expanded docstrings with illustrative string examples.

-   **SRTM Management Refactoring (`gigaspatial/processing/elevation/`)**
    -   Relocated `srtm_parser.py` and `srtm_manager.py` from `gigaspatial/handlers/nasa/` to the new `gigaspatial/processing/elevation/` module. 
    -   **Architectural Separation**: Isolates spatial interpolation (`RegularGridInterpolator`) and memory-efficient LRU caching from the data handler layer.

-   **Handler Namespace Reorganization (`gigaspatial/handlers/`)**
    -   Renamed the `handlers/srtm/` submodule to `handlers/nasa/`.
    -   Renamed the core handler script `nasa_srtm.py` to `srtm.py` (now located at `gigaspatial/handlers/nasa/srtm.py`). The script acts strictly as the entry point for NASA API operations and downloads.
    -   **Why:** This shifts the handler architecture to group by *provider* (NASA) rather than *data type* (SRTM), establishing a cleaner, more extensible pattern for future data integrations.

### Fixed

-   **`MSBuildingsConfig`: Correct `read_json` argument order (`gigaspatial/handlers/microsoft_global_buildings.py`)**
    -   Fixed `_setup_location_mapping` passing arguments to `read_json` in the old `(data_store, path)` order instead of the current `(path, data_store)` API introduced in v0.9.3. Loading a cached `location_mapping.json` previously raised `AttributeError: 'str' object has no attribute 'open'`.

## [v0.9.5] - 2026-05-19

### Added

-   **WRI Aqueduct Global Flood Hazard Layers v2 Handler (`gigaspatial/handlers/wri.py`)**
    -   Implemented the `AqueductFloodHandler` suite (`Config`, `Downloader`, `Reader`, `Handler`) following the GigaSpatial base architecture to access tile-level global riverine and coastal flood inundation depth rasters.
    -   Added support for 498 available raster combinations directly from the `wri-projects.s3.amazonaws.com` bucket.
    -   Coastal support: 10 return periods (`rp0001`–`rp1000`), 3 climate scenarios, 2 subsidence options (`nosub`, `wtsub`), and 6 projection percentiles.
    -   Riverine support: 9 return periods (`rp00002`–`rp01000`), 2 climate scenarios (`historical`, `rcp4p5`), and 4 GCM models.
    -   Implemented 10 strict cross-field validation rules enforcing WRI inventory constraints (e.g., year compatibility with scenarios, projection dependencies for `rp0001`, model availability).
    -   Added robust type literals differentiating coastal (4-digit) vs. riverine (5-digit) zero-padded return periods.
    -   Added a `_log_config()` method to emit human-readable parameter summaries and the target S3 URL during configuration initialization.

-   **`PoiViewGenerator.map_aqueduct_flood_hazard()` (`gigaspatial/generators/poi.py`)**
    -   Added native flood depth enrichment to POI workflows. Accepts either a pre-built `AqueductFloodHandler` or inline hazard parameters.
    -   Delegates spatial sampling to `map_zonal_stats(stat="mean")` via the `TifProcessor` with configurable metric buffer radii.

### Fixed

-   **Dynamic Class Initialization in Grid Modules**
    -   Refactored the factory method `create()` in `CountryH3Hexagons`, `CountryMercatorTiles`, and `CountryS2Cells` to use `cls` instead of hardcoded class names in the `super()` call, ensuring proper inheritance behavior.

## [v0.9.4] - 2026-04-30

### Added

-   **Giga Countries Fetcher (`gigaspatial/handlers/giga/countries.py`)**
    -   Implemented `GigaCountriesFetcher` to query the Giga Countries API (`/api/v1/countries`).
    -   Supports fetching the full list of countries (approx. 250 records) in a single request, with optional filtering by `id` and `country_iso3_code`.
    -   Integrated with `GigaApiClient` to handle standard authentication and the `data` response wrapper.
    -   Added `GIGA_COUNTRIES_API_KEY` to the global `Config` class in `gigaspatial/config.py`.

### Fixed

-   **`EntityTable.from_dataframe`: Pydantic-safe NaN-to-None conversion**
    -   Resolved a recurring validation issue where `np.nan` values in numeric columns triggered Pydantic numeric constraints (e.g., `ge=0`). Pydantic treats `NaN` as a float that must satisfy constraints, whereas `None` skips them.
    -   Implemented a terminal "bridge" step in the base `EntityTable.from_dataframe` using `df.replace({np.nan: None})` to ensure all missing values reach Pydantic as `None`.
    -   Centralized the `clean` logic into the base class, adding a `processor` parameter to `from_dataframe` to support automated cleaning of raw DataFrames.

-   **`EntityProcessor`: Final stage normalization**
    -   Updated the core `process()` pipeline in `EntityProcessor` to replace `np.nan` with `None` as its final step, ensuring that cleaned DataFrames are immediately compatible with Pydantic validation when converted to records.

-   **`DBConnection`: Fixed cross-catalog reflection and unified table parsing (`gigaspatial/core/io/database.py`)**
    -   Resolved a `NoSuchTableError` occurring during metadata reflection (e.g., `get_column_names`) when using 3-part identifiers (`catalog.schema.table`) in Trino.
    -   Implemented a robust fallback mechanism in `get_table_info`: if standard SQLAlchemy reflection fails, the class now performs a native `DESCRIBE` query and maps the results to the expected SQLAlchemy metadata format.
    -   Unified table name parsing logic into a private `_parse_schema_table` helper, ensuring consistent handling of defaults and prefixes across `get_column_names`, `get_table_info`, `get_primary_keys`, and `table_exists`.
    -   Restored several core metadata methods (`get_schema_names`, `get_table_names`, `get_view_names`) accidentally removed in a prior refactor.
    -   Updated `table_exists` to use the improved discovery logic for higher reliability with complex identifiers.

### Changed

-   **Consolidated Table Initialization API**
    -   Refactored all domain-specific tables: `CellTowerTable`, `TransmissionNodeTable`, `MobileCoverageTable`, `AdminBoundaryTable`, and `BuildingFootprintTable` to use the new consolidated base class `from_dataframe` implementation.
    -   Removed redundant `if clean: ...` logic from subclasses, significantly reducing boilerplate and improving API consistency across the library.

## [v0.9.3] - 2026-04-16

### Changed

-   **DataStore-Aware Reading API (`gigaspatial/core/io/readers.py`)**
    -   Refactored `read_json`, `read_dataset`, and `read_datasets` to prioritize the file path as the first argument, making `data_store` an optional second argument that defaults to `LocalDataStore()` if not provided. This simplifies usage for local file operations: `df = read_dataset("data.shp")`.
    -   Updated `read_gzipped_json_or_csv` to also support an optional `data_store`.
    -   Systematically updated all downstream callers in `BaseHandler`, `AdminBoundaries`, `EntityTable`, `OpenCellIDReader`, and `HDXReader` to conform to the new argument order.

-   **`map_wp_pop`: Automatic Project-Specific Statistics (`gigaspatial/generators/`)**
    -   Implemented automatic statistic selection for the WorldPop population mapping method in both `PoiViewGenerator` and `ZonalViewGenerator`:
        -   **`degree_of_urbanization`**: Automatically uses `"median"` (for categorical class mapping).
        -   **`pop` / `age_structures`**: Automatically uses `"sum"` (for population count mapping).
    -   This ensures consistent and mathematically correct aggregation defaults across different WorldPop datasets.

-   **`TransmissionNode` Schema Update (`gigaspatial/core/schemas/transmission_node.py`)**
    -   Added `is_logical_node` (Optional[bool]) field to track whether a site hosts active transmission equipment.
    -   Implemented `_normalize_transmission_medium` in `TransmissionNodeProcessor` to standardize physical medium values (e.g., mapping "fibre" to "fiber").
    -   Integrated `BACKHAUL_ALIAS_MAP` from the `CellTower` schema to ensure consistent normalization of shared media types (Fiber, Microwave, Satellite) across infrastructure entities.

### Fixed

-   **`EntityProcessor._drop_duplicates`: Robust handling of unhashable columns (`gigaspatial/processing/entity_processor.py`)**
    -   Resolved a `TypeError` that occurred when deduplicating DataFrames containing unhashable types (e.g., `set`, `list`, `dict`) in non-geometry columns.
    -   Updated the deduplication pipeline to dynamically inspect `object` dtype columns and exclude those containing unhashable values from the comparison subset.
    -   Added defensive handling to return the DataFrame unchanged if no comparable (hashable) columns are identified, preventing crashes in `pd.DataFrame.drop_duplicates`.

-   **Centralized GEE Dependency Management (`gigaspatial/handlers/gee/`)**
    -   Refactored `GEEConfig` and `GEEProfiler` to utilize a single shared Earth Engine availability check, centralizing the handling of `earthengine-api` and `geemap` optional dependencies.
    -   Implemented robust `ImportError` protection for GEE-specific methods and improved type hint safety across the module, ensuring the core library remains functional without GEE installed.

-   **HDX Resource Matching: Prevent false positives for country codes**
    -   Modified `HDXConfig._match_pattern` in `gigaspatial/handlers/hdx.py` to support regex-based token matching, ensuring that country identifiers (e.g., ISO-2/ISO-3 codes) are matched as distinct components delimited by `_`, `-`, `/`, or `.` rather than arbitrary substrings. This prevents incorrect matching where a short code exists within a longer string or dataset identifier.
    -   Added `token_match` parameter to `HDXConfig.get_dataset_resources` to toggle this behavior.
    -   Enabled `token_match=True` by default in `RWIConfig.get_relevant_data_units` (`gigaspatial/handlers/rwi.py`) to resolve ambiguous resource matching across multi-country datasets.

### Documentation

-   **README overhaul (`README.md`)**
    -   Rewrote the **Quick Start** section to use correct, runnable code. The prior example referenced a non-existent `POIViewGenerator` class (correct name is `PoiViewGenerator`), used an undefined `points` variable, and duplicated the GHSL mapping call. Updated to use `GigaSchoolLocationFetcher` → `PoiViewGenerator` → enrichment chain, matching the actual v0.9.x API. Added a second grid-based example using `H3ViewGenerator`.
    -   Added optional dependency table covering `azure-storage-blob`, `snowflake-connector-python`, and `earthengine-api`/`geemap` with links to the new Configuration Guide.
    -   Replaced the vague **Key Features** prose with a concise, class-name-anchored bullet list (`TifProcessor`, `H3ViewGenerator`, `WPPopulationHandler`, etc.).
    -   Replaced the **Core Concepts** freeform list with a structured Markdown table mapping concept names to their concrete Python classes.
    -   Added a **Supported Datasets** table covering all nine source categories (Buildings, Population & Settlements, Network & Connectivity, POI, Humanitarian, Earth Observation, Giga, Admin Boundaries, Relative Wealth).
    -   Removed the redundant **View Generators** section (content consolidated into Core Concepts table).
    -   Updated installation link to point to the new [Configuration Guide](https://unicef.github.io/giga-spatial/getting-started/configuration/).

-   **New Configuration Guide (`docs/getting-started/configuration.md`)**
    -   Created a comprehensive guide serving as the master reference for all library settings.
    -   **Path Management**: Documents the medallion architecture (`bronze` / `silver` / `gold` tiers) and how `ROOT_DATA_DIR` drives the tier hierarchy. Explains the `config.set_path()` and `config.get_path()` API and environment variable override precedence.
    -   **Storage Backends**: Dedicated setup sections for Local filesystem, Azure Data Lake Storage (ADLS, including connection string vs. SAS token authentication), and Snowflake internal stages (including SPCS mode).
    -   **API Integrations**: Covers Google Earth Engine (service account and Application Default Credentials), OpenStreetMap (Overpass endpoint config), and Ookla (tile cache configuration).
    -   **Environment Variable Master Table**: Single reference table for all 30+ supported environment variables, grouped by subsystem with descriptions and example values.
    -   Cross-referenced from the updated Installation Guide.

-   **Updated Installation Guide (`docs/getting-started/installation.md`)**
    -   Modernized "Next Steps" section to explicitly direct users to the new Configuration Guide before the Quick Start guide, reflecting the prerequisite relationship.
    -   Fixed a missing `---` separator that left the section header floating.

-   **New User Guide How-to Articles (`docs/user-guide/`)**
    -   Extracted the five core workflows from production Jupyter notebooks in the repository root and converted them into structured narrative guides. Each guide explains the architectural "Why" (handler vs. generator responsibilities) before the "How" (code).
    -   **`school-proximity.md`**: `GigaSchoolLocationFetcher` + `PoiViewGenerator.find_nearest_buildings()` — building proximity analysis at national scale. Derived from `optimize_building_mapping.ipynb`.
    -   **`infrastructure-normalization.md`**: `read_dataset` + `TransmissionNodeTable` + `EntityProcessor` — normalizing partner KMZ/GPKG fiber data into the Giga schema. Derived from `process_infra_ken.ipynb`.
    -   **`settlement-characterization.md`**: `GHSLDataHandler(product="GHS_SMOD")` + `PoiViewGenerator.map_smod()` — automated urban/rural stratification using the GHSL Settlement Model. Derived from GHSL mapping notebooks.
    -   **`population-accessibility.md`**: `WPPopulationHandler` + `PoiViewGenerator.map_wp_pop()` — population catchment estimation within a configurable buffer radius. Derived from `test_worldpop.ipynb`.
    -   **`zonal-statistics-grids.md`**: `TifProcessor` + `H3ViewGenerator.map_rasters()` — aggregating raster data (elevation, nightlights) onto H3 hexagonal grids for global comparative analysis. Corrects the non-existent `H3Hexagons.agg_raster()` pattern in favor of the actual `H3ViewGenerator.map_rasters()` API. Derived from `test_tifprocessor.ipynb`.

-   **`mkdocs.yml`: Navigation updated**
    -   Added `Configuration: getting-started/configuration.md` to the Getting Started section.
    -   Added all five new User Guide articles to the User Guide navigation section, replacing the previously commented-out placeholder entries.

### Dependencies

-   Added `pyarrow>=17.0.0` to core dependencies to support optimized tabular data processing and standard Parquet I/O.

## [v0.9.2] - 2026-03-30

### Added

-   **UNICEF SDG Data Fetcher (`gigaspatial/handlers/unicef/sdg.py`)** - New stateless fetcher for the UNICEF SDMX Data Warehouse, providing access to 700+ child welfare indicators (mortality, education, nutrition, immunisation, WASH, SDGs).
    -   `UnicefDataFetcher` - Pydantic dataclass fetcher wrapping the `unicefdata` Python package. Returns indicator data directly as a `pd.DataFrame` with no download/caching lifecycle, consistent with the GigaSpatial fetcher pattern (e.g., `GigaSchoolLocationFetcher`).
    -   Supports indicator filtering by `countries` (ISO3, validated via `pycountry`), `year` / year range, `sex` disaggregation, `latest` / `mrv` recency filters, and `circa` approximate-year matching.
    -   `fetch()` - Core method returning a flat `pd.DataFrame` of SDMX indicator observations.
    -   `fetch_as_geodataframe()` - Spatially enriches fetched indicator data by left-joining to an admin boundary `GeoDataFrame` on ISO3 country code, enabling direct integration with GigaSpatial's view generator workflows.
    -   `search_indicators()` / `list_categories()` - Static convenience wrappers exposing `unicefdata` discovery utilities without requiring fetcher instantiation.
    -   `unicefdata` added as a new optional dependency under the `[unicef]` extra (`pip install "giga-spatial[unicef]"`).

-   **`OSMLocationFetcher.fetch_by_osmid`: Fetch a single OSM element by ID**
    -   Added `fetch_by_osmid(osmid, element_type, include_metadata)` to `gigaspatial/handlers/osm.py`, enabling direct lookup of any OSM element (node, way, or relation) by its numeric OSM ID via the Overpass API `<type>(id:<osmid>)` filter.
    -   `element_type` accepts `"node"` (default), `"way"`, or `"relation"`, routing to the correct Overpass output mode (`center` for nodes/relations, `geom` for ways) and the appropriate internal processor (`_process_node_relation` or `_process_way`).
    -   Returns a processed `Dict` with the same field structure as `fetch_locations` results (`source_id`, `name`, `name_en`, `type`, `geometry`, `latitude`, `longitude`, and metadata fields when `include_metadata=True`), ensuring interoperability with downstream GigaSpatial workflows.
    -   Includes a graceful fallback for elements that do not match any configured `location_types`: returns a minimal dict with raw OSM tags and geometry instead of `None`, which is the expected behavior for direct ID-based lookups where tag filtering is not the intent.
    -   Reuses `_make_request` for retry/backoff logic and `_process_node_relation`/`_process_way` for consistent element normalization, adding no new I/O or processing surface.

### Changed

-   **Optional Dependency: `unicefdata` (UNICEF SDG Handler)** - Refactored `UnicefDataFetcher` to make the `unicefdata` library optional.
    -   Implemented defensive loading in `gigaspatial/handlers/unicef/sdg.py`: `import gigaspatial` no longer fails if `unicefdata` is missing.
    -   Detailed `ImportError` messages now guide users to install the dependency via `pip install "giga-spatial[unicef]"` only when accessing UNICEF data functionality.
    -   Added `unicef` extra to `setup.py` and updated `requirements.txt` with the appropriate git installation URL.

-   **UNICEF Handler Reorganization** - Migrated the standalone `gigaspatial/handlers/unicef_georepo.py` to `gigaspatial/handlers/unicef/georepo.py`, centralizing all UNICEF-related providers under a single module. Updated imports in `AdminBoundaries` and top-level `__init__.py` for consistency.

### Fixed

-   **`TifProcessor._create_clipped_processor`: Fixed FileNotFoundError when using non-local DataStores**
    -   Resolved a `FileNotFoundError` during `clip_to_geometry(..., return_clipped_processor=True)` that occurred when the parent processor used a cloud-based `DataStore` (e.g., `ADLSDataStore`).
    -   Fixed the initialization of the new processor instance to use `LocalDataStore()` for its local temporary path validation, even when the parent uses a non-local store.
    -   Restored the placeholder initialization pattern to ensure the clipped file is saved in the new processor's `_temp_dir`, preventing accidental deletion when the original processor is cleaned up.

### Dependencies

-   `[unicef]`: `unicefdata` (install via git URL from `unicef-drp/unicefData` or `pip install unicefdata` from source).

## [v0.9.1] - 2026-03-26

### Added

-   **`read_dataset`: New geospatial format support**
    -   Added `.fgb` (FlatGeobuf) to `GEO_READERS` via `gpd.read_file`: FlatGeobuf is one of GigaSpatial's three primary export formats and was previously unhandled, raising an unsupported format error.
    -   Added `.kml` (standalone KML) to `GEO_READERS` via `gpd.read_file`: previously only `.kmz` archives were supported; standalone KML exports were rejected.
    -   Added `.geojsonl` and `.ndjson` (newline-delimited / GeoJSON lines) to `GEO_READERS` via `gpd.read_file`: supports NDJSON outputs common in data lake and streaming export pipelines.
    -   Added `validate_crs` parameter (default `True`) to `read_dataset`: emits a `UserWarning` when a GeoDataFrame is returned with no CRS defined, surfacing silent projection issues that previously caused hard-to-debug downstream failures. Implemented via a new `_maybe_warn_crs()` internal helper applied consistently across all geo read paths.

### Changed

-   **Refactored BaseHandlerDownloader and Handler Cleanup**
    -   Promoted `download_data_units` to a concrete non-abstract method in `BaseHandlerDownloader` (`gigaspatial/handlers/base.py`).
    -   Centralized download logic including optional parallel execution (`multiprocessing.Pool`), `tqdm` progress tracking, and support for `pandas.DataFrame` units into the base class.
    -   Added automatic result filtering (removing `None`) and flattening of list-based results (e.g., from extracted archives) to the base implementation.
    -   Systematically removed redundant `download_data_units` logic from several subclasses, significantly reducing boilerplate and improving maintainability:
        -   `microsoft_global_buildings.py`
        -   `google_open_buildings.py`
        -   `google_ms_combined_buildings.py`
        -   `nasa_srtm.py`
        -   `ookla_speedtest.py`
        -   `hdx.py`
        -   `ghsl.py`
        -   `opencellid.py`
        -   `worldpop.py`
    -   Ensured proper `kwargs` propagation to `download_data_unit` in the base implementation to preserve handler-specific parameters (e.g., `extract`, `file_pattern`, `data_type`).

-   **`read_dataset`: Format registry and routing improvements**
    -   Removed `.zip` from `COMPRESSION_FORMATS`: it is a container format, not a compression wrapper like `.gz`/`.bz2`. Previously, `.zip` matched the compression branch before the geo-container branch, causing ambiguous routing and silent failures for zipped geospatial data.
    -   Moved `.json` from `PANDAS_READERS` to `GEO_READERS` (using `gpd.read_file`): plain `.json` files in GigaSpatial pipelines are predominantly GeoJSON. The previous routing to `pd.read_json` returned geometry as raw strings with no spatial awareness. A pandas fallback remains for non-spatial JSON.
    -   Removed `**kwargs` forwarding from `read_json`: `json.load` only accepts `cls` and `object_hook`; forwarding arbitrary kwargs (e.g. `compression=...`) caused `TypeError` at runtime.
    -   Renamed inner `suffixes` variable in the `.shp` sidecar branch to `SHAPEFILE_SIDECAR_EXTENSIONS` (promoted to module-level constant): the previous local redeclaration silently shadowed `path_obj.suffixes` in the outer scope.
    -   Unified bare `.gz` fallback to delegate to `read_gzipped_json_or_csv` instead of blindly assuming CSV: a `.gz` file containing JSON (without a compound `.json.gz` extension) previously returned a malformed DataFrame without error.
    -   Replaced fragile `data_store.__class__.__name__.replace('DataStore', '').lower()` string manipulation with a `_storage_display_name()` helper using `in`-based class name detection, consistent with the DataStore cross-platform improvements in v0.9.0.
    -   Added `raise ... from e` throughout all `except` blocks to preserve original tracebacks and improve debuggability.

-   **OpenCellID Handler Refactor** - Complete architectural refactor to align with the `BaseHandler` design pattern.
    -   Decomposed the legacy monolithic class into specialized `OpenCellIDConfig`, `OpenCellIDDownloader`, and `OpenCellIDReader` components, orchestrating them via a new `OpenCellIDHandler`.
    -   Updated `extract_search_geometry` to return ISO 3166-1 alpha-2 country codes, matching the OpenCellID database's primary indexing method.
    -   Implemented `get_relevant_data_units_by_geometry` to dynamically resolve download links from the OpenCellID web portal based on the resolved country code.
    -   Standardized the local storage hierarchy to utilize country-specific subdirectories (`bronze/opencellid/{alpha2}/`) for better data organization and multi-country support.
    -   Decoupled processing parameters (`created_newer`, `created_before`, and `drop_duplicates`) from the static configuration, moving them to `load_from_paths` to enable granular, call-time filtering of cell tower data.
    -   Introduced `load_as_geodataframe` as a high-level convenience method for direct loading into spatial data structures.

### Fixed

-   **Robust Quadkey Handling in MercatorTiles and RWIHandler**
    -   Fixed a potential `TypeError` in `MercatorTiles.from_quadkeys` by ensuring all input quadkeys are mapped to strings before calculating zoom levels. This protects the initialization workflow when quadkeys are passed as integers.
    -   Updated RWIHandler to explicitly cast the quadkey column to strings after loading, preventing downstream failures during tiled aggregations when source data stores quadkeys in numeric format.

-   **`TifProcessor._create_clipped_processor`: Robust temp file initialization and data store handling**
    -   Fixed a `FileNotFoundError` raised during `clip_to_geometry(..., return_clipped_processor=True)` caused by the new `TifProcessor` being initialized with `data_store=self.data_store` while the placeholder file was written to a local temp path. When `data_store` is not a `LocalDataStore`, `__post_init__` routed to `data_store.file_exists()` which could not locate the locally created placeholder, raising the error.
    -   Eliminated the unnecessary two-step placeholder pattern (create dummy `.tif` in a separate `tempfile.mkdtemp()` dir, then overwrite with clipped data). Clipped data is now written directly to a single temp file within `self._temp_dir`, matching the pattern used by `_reproject_to_temp_file`.
    -   The new `TifProcessor` is now always initialized with `LocalDataStore()` for temp-file-backed instances, regardless of the parent processor's `data_store`, ensuring `__post_init__` correctly resolves the local absolute path.
    -   Explicitly sets `clipped_file_path`, `dataset_path`, and `dataset_paths` on the returned processor so `open_dataset` correctly routes reads to the clipped file, consistent with the behavior of `clip_to_bounds`.

## [v0.9.0] - 2026-03-17

### Added

-   **Giga Spatial Entity Schemas `gigaspatial/core/schemas/`** - New core module for managing structured infrastructure and administrative entities using a Medallion Architecture (Bronze-Silver-Gold) pattern.
    -   **Base Entity Framework (`entity.py`)**: 
        -   `BaseGigaEntity`, `GigaEntity`, `GigaGeoEntity`, `GigaEntityNoLocation`: Pydantic-validated base models for all GigaSpatial entities, supporting stable UUID-based ID generation, coordinate validation (including "Null Island" checks), and geometry parsing (WKT/WKB/Shapely).
        -   `EntityTable`: Generic container class for collections of entities, providing bulk loading from files/dataframes, serialization, spatial filtering (admin, polygon, bounds), and advanced spatial analysis (KDTree-based nearest neighbors, distance graph construction).
    -   **Silver-Layer Data Processing (`gigaspatial/processing/entity_processor.py`)**:
        -   `EntityProcessor`: A robust, multi-step cleaning pipeline designed to transform raw "Bronze" data into "Silver" validated structures. Features include:
            -   Automatic coordinate column detection and repair (merged lat/lon columns, trailing commas).
            -   NFKC string normalization and whitespace stripping.
            -   Sentinel-aware null coercion (handling "n/a", "none", etc.).
            -   Geometry-safe row operations (deduplication, empty row removal).
            -   Change tracking via `track_changes` decorator for detailed pipeline logging of row/column shifts.
    -   **Domain-Specific Entity Schemas**:
        -   **Connectivity**: `CellTower`, `Cell`, `TransmissionNode`, `MobileCoverage`. Includes logic for backhaul normalization, radio technology mapping, and cross-entity enrichment (e.g., populating tower performance from child cells).
        -   **Infrastructure**: `BuildingFootprint` for managing building geometries.
        -   **Administrative**: `AdminBoundary` for structured administrative region management and parent/child relationship mapping.
    -   **Shared Infrastructure**: 
        -   Centralized enums for `DataConfidence`, `PowerSource`, `RadioType`, and `BackhaulType` ensuring cross-module consistency.
        -   **Configurable Entity ID Namespace**: Relocated `ENTITY_UUID_NAMESPACE` to `shared.py` and linked it to a new `ENTITY_ID_NAMESPACE` global configuration field, allowing the UUID namespace used for stable ID generation to be overridden via environment variables (defaults to `uuid.NAMESPACE_DNS`).

-   **BigQuery Client `gigaspatial/core/io/bigquery_client.py`** - New reusable BigQuery client layer for interacting with Google BigQuery datasets.
    -   `BigQueryClientConfig` - Pydantic-validated configuration supporting service account key file authentication and Application Default Credentials (ADC) fallback, mirroring the credential pattern used by `GEEProfiler`. Defaults for `project`, `service_account`, and `service_account_key_path` are resolved from `global_config` (`GOOGLE_CLOUD_PROJECT`, `GOOGLE_SERVICE_ACCOUNT`, `GOOGLE_SERVICE_ACCOUNT_KEY_PATH`).
    -   `BigQueryClient` - Generic, dataset-agnostic client exposing:
        -   `list_datasets(project_id)`: List available datasets within a GCP project.
        -   `list_tables(dataset_id)`: List all tables within a dataset.
        -   `get_table_schema(dataset_id, table_id)`: Retrieve field names, types, modes, and descriptions for a table.
        -   `query(sql)`: Execute SQL and return a raw `RowIterator`.
        -   `query_to_dataframe(sql)`: Execute SQL and return a `pd.DataFrame`, with optional BigQuery Storage API acceleration (`use_bq_storage`), configurable byte billing cap (`max_gb_allowed`, default 10 GB), and `tqdm` progress bar support.
        -   `get_query_cost_estimate(sql)`: Dry-run cost estimation in USD using on-demand pricing ($6.25/TiB).
    -   Designed for composition: dataset-specific handlers instantiate `BigQueryClient` internally rather than re-implementing auth or query logic.

-   **M-Lab NDT7 Handler (`gigaspatial/handlers/mlab.py`)** - New handler for querying M-Lab network measurement data from the `measurement-lab.ndt.ndt7` BigQuery public dataset.
    -   `MLabConfig` - Pydantic config holding dataset-level parameters (`project_id`, `dataset`, `default_start_date`). Auth and billing credentials are fully delegated to `BigQueryClientConfig` / `global_config`, keeping dataset config free of auth logic.
    -   `MLabHandler` - Composes `BigQueryClient` to query NDT7 upload and download measurements:
        -   `query_ndt7(country_code, start_date, end_date, measurement)`: Returns a `pd.DataFrame` of NDT7 measurements filtered by ISO alpha-2 country code and date range. Selects `id`, `date`, client geo fields (`country_code`, `city`, `lat`, `lon`, `postal_code`), `a.*` scalar metrics (`MeanThroughputMbps`, `MinRTT`, `LossRate`, `CongestionControl`), raw common fields (`ServerIP`, `ClientIP`, `StartTime`, `EndTime`), and direction-specific `ServerMeasurements` fields (AppInfo, BBRInfo, TCPInfo) based on the `measurement` parameter (`"download"`, `"upload"`, or `"both"`).
            -   **Automatic Schema Flattening**: Handles complex BigQuery ARRAY and STRUCT navigation (e.g., `ServerMeasurements[SAFE_OFFSET(0)]`) internally, exposing a flat `pd.DataFrame` to the user.
        -   `query_ndt7_gdf(country_code, start_date, end_date, measurement)`: Convenience wrapper returning a `gpd.GeoDataFrame` (EPSG:4326) from `client.Geo.Latitude` / `client.Geo.Longitude`; rows with null coordinates are dropped.
        -   `estimate_query_cost(country_code, start_date, end_date, measurement)`: Pre-execution cost estimate in USD via `BigQueryClient.get_query_cost_estimate()`, recommended before running wide date-range queries given the scale of the public dataset.
    -   Country codes validated via `pycountry` (raises `ValueError` for unknown codes).
    -   Partition filter on `date` and direct `client.Geo.CountryCode` field filter minimise bytes scanned for cost efficiency.

-   **WorldPop Handler: Degree of Urbanisation datasets (`degree_of_urbanization`)**
    -   Added `project="degree_of_urbanization"` as a new supported project type in `WPPopulationConfig` and `WPPopulationHandler`, providing access to WorldPop's Degree of Urbanisation (DUG) datasets built on the R2025A Global2 methodology.
    -   Covers years 2015–2030 via API category `dug_g2_v1` (`"Degree of Urbanisation 2015-2030 using WorldPop Global2 R2025A"`).
    -   Added `dug_level: Literal["L1", "L2"]` field (default `"L1"`) to select between:
        -   `L1`: 3-class grid classification (urban / suburban / rural) — `*_GRID_L1_R2025A_v1.tif`
        -   `L2`: 7-class detailed grid classification — `*_GRID_L2_R2025A_v1.tif`
    -   Only `.tif` grid files are fetched; accompanying `.zip` (entities, statistics) files are automatically excluded.
    -   `constrained`, `un_adjusted`, `school_age`, and `under_18` fields are not applicable for DUG and are silently normalised to `False` with a warning if set.
    -   `get_relevant_data_units_by_geometry` updated to route DUG requests to the correct API `dataset_type` (`"dug"`) and filter files by the selected `dug_level` pattern.
    -   `__repr__` updated to show `dug_level` instead of population-specific fields when `project="degree_of_urbanization"`.
    -   Fully compatible with existing download and reader pipeline — DUG `.tif` files follow the same `GIS/` path convention and require no changes to `get_data_unit_path`, `get_data_unit_paths`, or `WPPopulationReader`.

-   **HTTP Module `gigaspatial/core/http/`** - New submodule providing a reusable, composable HTTP client layer for interacting with REST APIs across all GigaSpatial handlers.
    -   `AuthConfig` and `AuthType` (`auth.py`) - Pydantic-validated authentication configuration supporting Bearer token, API key (header or query param), Basic auth, and no-auth modes. `AuthConfig.build()` resolves to `(headers, query_params, httpx_auth)` for direct use by `httpx.Client`.
    -   `BaseRestApiClient` and `RestApiClientConfig` (`client.py`) - Abstract base class for REST API clients with built-in retry logic (exponential backoff), `Retry-After`-aware rate limiting, session lifecycle management via context manager (`__enter__`/`__exit__`), and convenience `get`/`post` wrappers. Configuration is fully Pydantic-validated (`base_url`, `auth`, `timeout`, `max_retries`, `retry_backoff`, `default_headers`).
    -   `BasePaginationStrategy`, `OffsetPagination`, `CursorPagination`, `PageNumberPagination` (`pagination.py`) - Strategy-based pagination abstractions. Subclasses override `extract_records` and `next_request` to express any pagination pattern (offset/limit, cursor, page number) without modifying the client. `PageNumberPagination` added to support page/size APIs (used by Giga handlers).
    -   All classes exported from `gigaspatial/core/http/__init__.py`.

-   **Giga Handlers Submodule `gigaspatial/handlers/giga/`** - Reorganised Giga School API fetchers into a dedicated submodule with a shared internal client.
    -   `GigaApiClient` (`api_client.py`) - Internal `BaseRestApiClient` subclass shared across all Giga fetchers. Uses Bearer token auth and `PageNumberPagination` with `records_key="data"`.
    -   `GigaSchoolLocationFetcher` (`school_locations.py`) - Refactored to use `GigaApiClient`. Eliminates manual `requests` pagination loop; retry logic and rate limiting inherited from `BaseRestApiClient`.
    -   `GigaSchoolProfileFetcher` (`school_profile.py`) - Refactored to use `GigaApiClient`. Supports optional `giga_id_school` filter; single-school requests are short-circuited to one page.
    -   `GigaSchoolMeasurementsFetcher` (`school_measurements.py`) - Refactored to use `GigaApiClient`. Date range parameters (`start_date`, `end_date`) now overridable per-call in addition to instance level. `_format_date` promoted to `@staticmethod`.

### Changed

-   **`HealthSitesFetcher._convert_country`** - Added retry loop with exponential backoff and escalating timeouts (2000ms → 4000ms → 6000ms) for OSM country name resolution via `OSMLocationFetcher.get_osm_countries`, improving resilience against transient network timeouts.

-   **Optional Dependency Implementation (Core Framework)** - Refactored the library to make heavy dependencies optional, reducing the base installation size and improving import times.
    -   Implemented "Defensive Loading" pattern across all heavy modules: dependencies are only required when the specific functionality is accessed.
    -   Added clear `ImportError` messages with tailored installation instructions (e.g., `pip install "giga-spatial[gee]"`) for missing optional packages.
    -   Refactored the following modules to be optional:
        -   **Earth Engine**: `GEEProfiler` and related GEE handlers (requires `[gee]`).
        -   **BigQuery**: `BigQueryClient` and `MLabHandler` (requires `[bq]`).
        -   **Azure**: `ADLSDataStore` (requires `[azure]`).
        -   **Snowflake**: `SnowflakeDataStore` (requires `[snowflake]`).
        -   **Delta Sharing**: `DeltaSharingDataStore` (requires `[delta]`).
        -   **Database**: `DBConnection`, Trino support, and Dask integration (requires `[db]`).
        -   **DuckDB**: `OvertureAmenityFetcher` (requires `[duckdb]`).
    -   Updated `setup.py` with `extras_require` for all groups and an `[all]` extra for full installation.
    -   Reorganized `requirements.txt` to clearly distinguish between core and optional dependencies.

-   **Giga fetchers** - Removed `sleep_time` field and manual `time.sleep` calls; rate limiting is now handled transparently by `BaseRestApiClient` via `Retry-After` header respect and configurable backoff.

-   **`GigaSchoolMeasurementsFetcher.get_performance_summary`** - Consolidated repetitive boolean flag summarisation into a loop over `(flag, label)` pairs for maintainability.

-   **Healthsites Handler `gigaspatial/handlers/healthsites.py`** - Reorganised `HealthSitesFetcher` with its own internal client.
    -   `_HealthSitesPaginationStrategy`: Custom `BasePaginationStrategy` handling both GeoJSON (`features[]`) and JSON (direct list) response formats from the Healthsites API.
    -   `_HealthSitesApiClient`: Internal `BaseRestApiClient` subclass using `AuthType.API_KEY_QUERY` (`api-key` query parameter) and `_HealthSitesPaginationStrategy`.
    -   `HealthSitesFetcher`: Refactored to use `_HealthSitesApiClient`. All fetch parameters (`country`, `extent`, `output_format`, `flat_properties`, `from_date`, `to_date`) are now overridable per call. `fetch_statistics` and `fetch_facility_by_id` use the client directly for non-paginated requests.

-   **`WPPopulationConfig.validate_configuration` docstring**: Added DUG availability section:
    ```
    DUG (degree_of_urbanization):
    - Only available via GR2 release, years 2015-2030.
    - constrained, un_adjusted, school_age, under_18 are not applicable.
    - dug_level selects between L1 (3-class) and L2 (7-class) grid tifs.
    ```

-   **WorldPop Handler default configuration**: Updated the default dataset parameters in `WPPopulationHandler` to use `release="GR2"`, `year=2025`, and `constrained=True` (with `un_adjusted=False`), shifting the default data source to the more recent R2025A series.

### Fixed

-   **BaseHandler: Robust CRS handling in cropping and loading**
    -   Fixed a critical issue where `crop_to_geometry()` used a hardcoded `"EPSG:4326"` CRS when reprojecting geometries to match data projections. It now correctly uses the CRS provided in `kwargs` or falls back to the handler's default.
    -   Added a `crs` property to `BaseHandlerConfig` (defaulting to `"EPSG:4326"`) to allow handler-specific coordinate systems (e.g., GHSL's Mollweide `ESRI:54009`) to be correctly propagated during the loading pipeline.
    -   Updated `BaseHandlerReader.load()` to automatically retrieve and pass the configuration's CRS to `crop_to_geometry()`, ensuring that cached search geometries are correctly reprojected even when the handler uses a non-WGS84 coordinate system.
    -   Ensured `crs` is popped from `kwargs` in `crop_to_geometry()` to avoid downstream conflicts with processing algorithms that might receive the same keyword arguments.

### Dependencies

-   Added `httpx>=0.27` as a new dependency.
-   Refactored the library to use **Optional Dependencies** (Extras). See `setup.py` or `requirements.txt` for details.
    -   `[gee]`: `earthengine-api`, `geemap`
    -   `[bq]`: `google-cloud-bigquery`, `google-cloud-bigquery-storage`, `google-auth`, `google-auth-oauthlib`, `google-auth-httplib2`, `db-dtypes`
    -   `[azure]`: `azure-storage-blob`
    -   `[snowflake]`: `snowflake-connector-python`
    -   `[delta]`: `delta-sharing`
    -   `[db]`: `SQLAlchemy`, `sqlalchemy-trino`, `dask`
    -   `[duckdb]`: `duckdb`
    -   `[all]`: Install all optional dependencies.

## [v0.8.2] - 2026-02-19

### Changed

-   **WorldPop Population Mapping Robustness**
    -   Refactored `GeometryBasedZonalViewGenerator.map_wp_pop` and `PoiViewGenerator.map_wp_pop` to safely handle `WPPopulationHandler.load_data` returning either a single `TifProcessor` or `List[TifProcessor]`.
    -   Introduced `_ensure_tif_list` helper to normalize handler outputs into flat lists, preventing crashes when filters (e.g., `under_18=True`, `min_age`/`max_age`) yield single rasters.
    -   Non-`age_structures` raster paths now build flat `List[TifProcessor]` across countries using `extend`, avoiding nested lists.
    -   Preserved per-raster summing semantics for `age_structures` + `centroid_within` (zonal or POI), now robust to single/list outputs.

-   **PoiViewGenerator: Removed unused kwargs from aggregation calls**
    -   Cleaned up `map_points()` and `map_polygons()` methods by removing `**kwargs` arguments passed to `aggregate_points_to_zones()` and `aggregate_polygons_to_zones()`, which do not accept additional keyword arguments.

### Fixed

-   Updated `requests` dependency from 2.32.3 to 2.32.4 to address CVE-2024-47081 (URL parsing issue leaking .netrc credentials).

## [v0.8.1] - 2026-02-19

### Added

-   **GeometryBasedZonalViewGenerator: Relative Wealth Index mapping**
    -   Added `map_rwi()` helper to aggregate Relative Wealth Index values to arbitrary zones using `RWIHandler` as the data source.
    -   Supports both point-based (`predicate="centroid_within"`, using quadkey centroids) and polygon-based (`"intersects"`, `"within"`) enrichment with configurable aggregations (`mean`, `median`, `max`, `min`) into a new output column (e.g., `rwi_mean`).

### Changed

-   **WorldPop Handler (`WPPopulationConfig`): Multi-release support with GR1/GR2**
    -   Introduced a `release` field (`Literal["GR1", "GR2"]`, default `"GR2"`) to `WPPopulationConfig` and `WPPopulationHandler` to explicitly select between the two WorldPop Global dataset releases, replacing the previous implicit year-based release inference.
    -   **GR1** (legacy release): covers years 2000–2020 for both `pop` and `age_structures` projects, with constrained and unconstrained variants and full UN adjustment support. All previously supported dataset categories (`wpgp`, `wpic1km`, `cic2020_100m`, `aswpgp`, `ascic_2020`, `sapya1km`, etc.) are preserved unchanged under this release.
    -   **GR2** (WorldPop R2025A v1): covers years 2015–2030, constrained only, no UN adjustment. Supports:
        -   `pop`: 100m (`G2_CN_POP_R25A_100m`) and 1km (`G2_CN_POP_R25A_1km`) resolution.
        -   `age_structures` (full age breakdown): 100m (`G2_CN_Age_R25A_100m`) and 1km (`G2_CN_Age_R25A_1km`) resolution.
        -   `age_structures` (under-18 population, `under_18=True`): 100m only (`G2_Age_U18_R25A_100m`).
    -   Added `under_18: bool` field (default `False`) to `WPPopulationConfig` and `WPPopulationHandler` for accessing WorldPop R2025A under-18 population datasets (`project="age_structures"`, `release="GR2"` only).
    -   Removed the R2024-specific special-case branches (`year == 2024`, `G2_CN_POP_2024_100m`, `G2_UC_POP_2024_100m`, `G2_CN_Age_2024_100m`, `G2_UC_Age_2024_100m`) from `validate_configuration`; users requiring those datasets should remain on GR1 with `year=2020` or use GR2 for the overlapping year range.
    -   Updated `AVAILABLE_YEARS_GR1` (formerly `AVAILABLE_YEARS`) to `range(2000, 2021)` and added `AVAILABLE_YEARS_GR2` as `range(2015, 2031)`.
    -   Extended `_filter_age_sex_paths` to correctly handle under-18 filename patterns (`ISO3_T/F/M_Under_18_YEAR_...tif`): detects `UNDER_18` keyword to avoid misclassification as non-school-age files, supports `T` (total) sex value, and defaults to returning only the `T` aggregate file when no sex filter is provided.
    -   Extended the zip-extraction branch in `get_data_unit_paths` to cover `under_18=True` datasets (previously only `school_age=True`).
    -   Extended `get_relevant_data_units_by_geometry` zip passthrough guard to include `G2_Age_U18_R25A_100m` alongside `sapya1km`.
    -   Updated `validate_configuration` docstring to reflect GR1/GR2 availability matrix for all project and resolution combinations.

-   **Relative Wealth Index Handler (`RWIHandler`): Quadkey-enriched loading**
    -   Updated `load_data()` to automatically compute and attach a `quadkey` column (zoom level 14) for all RWI records when only `latitude`/`longitude` are present, making tiled aggregation the default behavior.
    -   Added `load_as_geodataframe()` convenience method to return RWI data as a `GeoDataFrame` with Mercator quadkey geometries joined to the underlying `rwi` and `error` attributes for direct spatial analysis.

-   **`aggregate_points_to_zones` / `aggregate_polygons_to_zones`: Semantically correct fill values for empty zones**
    -   Changed the fill behavior for zones with no overlapping point or polygon data: non-`count` aggregations (e.g., `mean`, `sum`, `min`, `max`) now correctly fill missing values with `np.nan` instead of `0`, distinguishing "no data" from a true zero measurement.
    -   `count` aggregation continues to fill with `0`, preserving the expected behavior that a zone with no matched features has a count of zero.
    -   Updated docstrings for both functions to explicitly document the `np.nan` vs. `0` fill semantics per aggregation method.
    -   Fixed a missing column rename step in `aggregate_points_to_zones` for non-MultiIndex aggregation results, ensuring `output_suffix` is consistently applied to all output columns.
    -   Fixed geometry column drop in `aggregate_points_to_zones` being incorrectly gated on aggregation type; geometry is now always dropped before non-count aggregation to avoid pandas errors.

### Fixed

-   **BaseHandler.ensure_data_available: Correct handling of post-download paths**
    -   Fixed an issue where `ensure_data_available()` could still report missing data on the first download for handlers whose `get_data_unit_paths()` mapping changes after download (e.g., WorldPop `age_structures` with `school_age=True`, where ZIP resources are extracted to `.tif` files).
    -   After downloading, the method now refreshes the resolved data paths before performing the final existence check, ensuring that ZIP → `.tif` extraction workflows correctly pass availability checks on the first run.

## [v0.8.0] - 2026-02-10

### Added

-   **Google Earth Engine Handler (`GEEProfiler`)**
    -   **Complete GEE Integration**: New `gigaspatial/handlers/gee/` module with full Google Earth Engine support via `GEEProfiler` class.
    -   **Context & Impact: Multi-Sector GEE Intelligence**
        -   **Critical Data Access**: Built-in support for global infrastructure and environmental datasets (Nightlights, Population, Land Cover) provides instant, ready-to-use insights for emergency response, climate resilience, and urban development.  
        -   **Beyond Built-ins**: While the registry comes pre-configured for high-value datasets, `GEEProfiler` is fully flexible, unlocking the entire multi-petabyte Google Earth Engine public catalog (Landsat, Sentinel, MODIS, etc.) for custom analysis.
    -   **Intelligent Asset Handling**: Robust initialization automatically distinguishes `ee.Image` vs `ee.ImageCollection`, preventing backend loading errors during band validation.
    -   **Dataset Registry**: `GEEDatasetRegistry` and `GEEDatasetEntry` for managing built-in datasets (nightlights, population, etc.) with metadata (bands, scales, temporal coverage).
    -   **Inspection Utilities**: Comprehensive collection inspection including `display_collection_info()`, `get_band_names()`, `get_date_range()`, `display_band_names()`, `display_properties()`.
    -   **`map_to_points()`**: Extracts GEE raster values at point locations with optional circular buffers (metric CRS buffering, automatic UTM reprojection).
    -   **`map_to_zones()`**: Spatial aggregation of GEE rasters within polygon boundaries (admin zones, grids) using configurable reducers.
    -   **Automatic Chunking**: Handles GEE API limits with intelligent chunking (`chunk_size=1000` default), processing large feature sets without timeouts.
    -   **Unified Processing Pipeline**: Single `_reduce_regions_with_chunking()` core handles both points and zones with robust error recovery per chunk.
    -   **Temporal Filtering**: `start_date`/`end_date` filtering with automatic temporal reduction (`mean`, `median`, etc.) for ImageCollections.
    -   **NRT-Ready Logic**: Advanced date handling for Near Real-Time datasets, automatically defaulting to most recent data windows.
    -   **Config-Driven**: `GEEConfig` supports dataset lookup, authentication (service accounts), and defaults (band, reducer, scale, chunk_size).
    -   **Production-Ready**: Full validation (bands, dates, geometries), detailed logging, error handling, and config fallbacks.

-   **GEE Built-in Datasets**
    -   Pre-configured registry entries for popular datasets: `nightlights` (VIIRS), `population` (various sources), land cover, etc.
    -   Automatic collection loading via `dataset_id`: `profiler = GEEProfiler("nightlights")`.
    -   Standardized metadata: resolution, default bands, reducers, temporal cadence.

-   **DeltaSharingDataStore (formerly GigaDataAPI)**
    -   Refactored internal `GigaDataAPI` into public `DeltaSharingDataStore` as a reusable data-access layer for Delta Sharing tables.
    -   Replaced hardcoded global config with flexible initialization supporting global config (`API_PROFILE_FILE_PATH`, `API_SHARE_NAME`, `API_SCHEMA_NAME`) + selective per-instance overrides via keyword arguments.
    -   Added `DeltaSharingConfig` (Pydantic model) for validated configuration with profile file existence checks and `enable_cache` flag for in-memory table caching.
    -   Implemented lazy `SharingClient` initialization via `client` property and comprehensive cache management (`get_table_metadata()`, `clear_cache()`, `get_cached_tables()`, `cache_size_mb`).
    -   Maintained backward-compatible API: `list_tables()` → `get_country_list()`, `load_table()` → `load_country_data()`.

### Changed

-   **OvertureAmenityFetcher: Updated to latest Overture Places release and S3 layout**
    -   Updated default Overture release to `2026-01-21.0` for Places theme queries.
    -   Switched to the current S3 URL pattern for Places GeoParquet (`release/{release}/theme=places/...`) and now build the read path via a configurable `base_url` instead of hardcoding it in the SQL query.
    -   Fixed IO errors caused by outdated bucket patterns by reading directly from the official Overture S3 bucket with DuckDB’s `read_parquet()`.
    -   Enabled S3 access in DuckDB by installing and loading the `httpfs` extension and configuring the AWS region (`s3_region='us-west-2'`) during connection setup.

-   **DeltaSharingDataStore: Robust table discovery**
    -   Enhanced `list_tables()` to handle `SharingClient.list_all_tables()` returning empty lists (common in constrained shares) by falling back to explicit `list_shares()` → `list_schemas()` → `list_tables()` enumeration on configured share/schema.
    -   Added structured logging for debugging share/schema mismatches while preserving stable public API contract.

-   **DataStore: Cross-Platform Path Handling**
    -   **`ADLSDataStore` and `LocalDataStore`: Enhanced path type support**
        -   All path-accepting methods now support both `str` and `PathLike` objects (e.g., `pathlib.Path`) for improved type flexibility and cross-platform compatibility.
        -   Introduced `Pathish = Union[str, PathLike[str]]` type alias for consistent path parameter signatures across both data store implementations.
    
    -   **`ADLSDataStore`: Centralized blob key normalization**
        -   Added `_to_blob_key()` method as the single source of truth for converting input paths to Azure-compatible blob keys.
        -   Automatically handles Windows backslashes → forward slashes conversion via `PurePosixPath` for cross-platform compatibility.
        -   Strips leading slashes (Azure convention) and optionally ensures trailing slashes for directory operations.
        -   All methods now use `_to_blob_key()` internally, eliminating inconsistent path handling across different operations.
        -   `_normalize_path()` deprecated in favor of `_to_blob_key()` but kept for backward compatibility.
    
    -   **`LocalDataStore`: Improved path resolution**
        -   Enhanced `_resolve_path()` to accept `PathLike` objects alongside strings.
        -   Properly handles both absolute and relative paths with automatic resolution relative to `base_path`.
        -   All methods updated to use `Pathish` type signature for consistency with `ADLSDataStore`.
    
    -   **Benefits:**
        -   **Cross-platform safety**: Eliminates Windows vs. Linux path separator issues when handlers build paths using `pathlib` and pass to data stores.
        -   **Type flexibility**: Handlers can now pass `Path` objects, strings, or any `PathLike` without manual `str()` conversion.
        -   **Backward compatible**: Existing handler code with `str()` wrappers continues to work unchanged.
        -   **Maintainability**: Path normalization logic centralized in data store boundary, not scattered across handlers.


### Documentation

-   **OvertureAmenityFetcher: Amenity category documentation**
    -   Expanded the class docstring to explain that `amenity_types` should correspond to `categories.primary` values in the Overture Places schema.
    -   Linked to the authoritative Overture category list CSV on GitHub so users can discover all valid amenity categories without hardcoding them in giga-spatial:  
        `https://github.com/OvertureMaps/schema/blob/main/docs/schema/concepts/by-theme/places/overture_categories.csv`.

## [v0.7.6] - 2026-01-27

### Changed

-   **Maxar Imagery Handler: API Migration to GEGD Pro Platform**
    -   Updated `MaxarConfig` to support the new Maxar GEGD Pro API infrastructure:
        -   Replaced username/password/connection string authentication with API key-based authentication.
        -   Added support for OAuth bearer tokens as an alternative authentication method.
        -   Updated base URL from `evwhs.digitalglobe.com` to `pro.gegd.com/streaming/v1/ogc/wms`.
        -   Added `auth_method` parameter supporting three authentication modes: `api_key` (query parameter), `header` (custom header), and `bearer_token`.
        -   Updated layer names from `DigitalGlobe:Imagery`/`DigitalGlobe:ImageryFootprint` to `Maxar:Imagery`/`Maxar:FinishedFeature`.
        -   Replaced deprecated `featureProfile` parameter with optional `profile` parameter for stacking profiles.
        -   Renamed `coverage_cql_filter` to `cql_filter` for consistency with updated API specification.
        -   Added `styles` parameter supporting `raster` (imagery) and `footprints` (feature visualization) rendering modes.
        -   Updated to WMS version 1.3.0 as the default and recommended version.
    
    -   **Enhanced Initialization Flexibility:**
        -   `MaxarImageDownloader` now accepts configuration as `MaxarConfig` object, dictionary, or keyword arguments.
        -   Supports mixing configuration sources with kwargs taking precedence for convenient overrides.
        -   Added validation for API key or bearer token requirement via Pydantic field validators.
    
    -   **Updated Authentication Implementation:**
        -   Replaced basic authentication with header-based and query-parameter authentication methods.
        -   Implemented `_build_auth_headers()` for dynamic header construction based on auth method.
        -   Modified `_initialize_wms()` to handle API key injection and header configuration.
        -   Updated `_download_single_image()` to use `srs` parameter (OWSLib compatibility) while supporting WMS 1.3.0 `crs` in actual requests.

-   **Maxar Imagery Handler: WFS Metadata Integration**
    -   Added Web Feature Service (WFS) support for querying imagery metadata alongside image downloads:
        -   Implemented `_initialize_wfs()` for WFS 2.0.0 service initialization with authentication.
        -   Added `get_imagery_metadata()` method supporting bbox and CQL filter queries with configurable output formats.
        -   Implemented `get_metadata_for_bbox()` convenience method providing summary statistics (feature count, sensors, date ranges, cloud cover, resolution).
        -   Added `_download_single_image_with_metadata()` for atomic image download with associated feature metadata.
    
    -   **Metadata Features:**
        -   Retrieves comprehensive imagery attributes including: acquisition dates, sensor/source information, cloud cover percentage, ground sample distance, sun angles, off-nadir angle, product names, band descriptions, NIIRS quality ratings, and processing levels.
        -   Returns metadata as `GeoDataFrame` for seamless spatial analysis and filtering.
        -   Supports CQL filtering by date ranges, sensors, product types, and custom attribute queries.
        -   Includes BBOX-in-CQL support for combined spatial and attribute filtering (WFS limitation workaround).
    
    -   **Bulk Download Metadata Support:**
        -   Added `save_metadata` parameter to all bulk download methods (`download_images_by_tiles`, `download_images_by_bounds`, `download_images_by_coordinates`).
        -   When enabled, automatically saves JSON metadata files alongside downloaded images with matching filenames.
        -   Metadata JSON includes feature properties with proper datetime serialization (ISO 8601 format).
        -   Geometry column excluded from JSON output to minimize file size while preserving spatial reference in GeoDataFrame workflows.

-   **Maxar Imagery Handler: Date Filtering Convenience**
    -   Added `build_date_filter()` helper method for constructing CQL date range filters:
        -   Accepts string dates (`YYYY-MM-DD`), `datetime`, or `date` objects.
        -   Supports start-only, end-only, or date range filtering via `acquisitionDate` field.
        -   Uses `BETWEEN` syntax for cleaner queries when both dates provided.
        -   Configurable `date_field` parameter for filtering alternative temporal fields.
    
    -   **Integrated Date Filtering in Bulk Downloads:**
        -   Added `start_date` and `end_date` parameters to all bulk download methods.
        -   Date filters automatically combined with existing `cql_filter` configuration via logical AND.
        -   Original CQL filter state preserved and restored after download completion.
        -   Includes informative logging when date filters are applied.

-   **ADLSDataStore: Performance Optimizations for File and Directory Operations**
    -   **Optimized `list_files()` Method:**
        -   Replaced `list_blobs()` with `list_blob_names()` for performance improvement.
        -   Reduced memory usage by returning blob name strings instead of full `BlobProperties` objects.
        -   Added `_normalize_path()` helper method for consistent path handling (removes leading slashes, ensures trailing slashes for directories, converts backslashes to forward slashes).
        -   Maintains backward compatibility—still returns a list of file paths.
        -   Performance: ~2MB memory usage vs ~500MB for large directories.
    
    -   **New `list_files_iter()` Method:**
        -   Memory-efficient generator-based iteration over files in large directories.
        -   Enables early exit and lazy evaluation without loading entire file lists into memory.
        -   Returns iterator of blob name strings, supporting streaming workflows.
        -   Ideal for directories with 100K+ files where full materialization is unnecessary.
    
    -   **Optimized `walk()` Method:**
        -   Replaced `list_blobs()` with `list_files_iter()` for lazy evaluation.
        -   Eliminated full materialization of blob lists into memory.
        -   Performance: 2-3x faster and 100-500x less memory usage for large directory trees.
    
    -   **Optimized `list_directories()` Method:**
        -   Replaced `list_blobs()` iteration with Azure's `walk_blobs(delimiter='/')` for hierarchical listing.
        -   Azure now returns directory prefixes directly without scanning all files.
        -   Performance: 100-1000x faster for large directories (1-5 seconds vs 30-60 seconds for 1M files).
        -   No longer requires iterating through all files to identify subdirectories.
    
    -   **New Utility Methods:**
        -   `has_files_with_extension()`: Fast early-exit check for files with specific extensions without full directory scan.
        -   `count_files()`: Memory-efficient file counting using generator iteration.
        -   `count_files_with_extension()`: Memory-efficient counting of files by extension.

-   **SnowflakeDataStore: Multiprocessing Support**
    -   Implemented lazy connection initialization enabling safe pickling and multiprocessing usage.
    -   Added thread-safe connection creation via `_get_connection()` with double-check locking pattern.
    -   Implemented custom `__getstate__()` and `__setstate__()` for proper serialization, excluding non-picklable connection and lock objects.
    -   Each worker process creates its own database connection on first access.
    -   Maintained full backward compatibility via `connection` property accessor.
    -   Improved startup performance by deferring connection creation until first use.

### Performance

-   **Significant speedups for Azure Blob Storage operations:**
    -   File listing operations now faster due to `list_blob_names()` optimization.
    -   Directory listing operations now 100-1000x faster using Azure's hierarchical `walk_blobs()` with delimiter.
    -   Memory usage reduced by 100-500x for large directory operations (2-5MB vs 500MB-1GB).
    -   Directory tree walking now 2-3x faster with lazy evaluation via `list_files_iter()`.
    -   Benefits scale with directory size—most dramatic improvements for directories with 100K+ files.

-   **Improved startup time for SnowflakeDataStore:**
    -   Lazy connection initialization eliminates unnecessary connection overhead when data store is instantiated but not immediately used.

### Developer Notes

-   **Migration from Legacy Maxar API:**
    -   Existing code using `MAXAR_USERNAME`, `MAXAR_PASSWORD`, and `MAXAR_CONNECTION_STRING` environment variables must migrate to `MAXAR_API_KEY`.
    -   Old base URL and authentication methods are no longer supported by Maxar's API infrastructure.
    -   Layer names in existing configurations must be updated to new `Maxar:` namespace.
    -   CQL filter parameter names updated throughout codebase for consistency with new API specification.

-   **ADLSDataStore Improvements:**
    -   Existing `list_files()` calls remain fully compatible—no code changes required.
    -   For large directories (100K+ files), consider using `list_files_iter()` for memory efficiency.
    -   The `_normalize_path()` helper ensures consistent path handling across all methods.
    -   All optimizations leverage Azure SDK's native capabilities for maximum performance.

### Dependencies

-   Updated `owslib` usage to support WFS 2.0.0 specification for metadata retrieval.

## [v0.7.5] - 2026-01-20

### Added

-   **Google-Microsoft Combined Buildings Handler (VIDA)**
    -   Added `GoogleMSBuildingsHandler` (`gigaspatial/handlers/google_ms_combined_buildings.py`) to access the merged Google V3 Open Buildings (1.8B footprints) and Microsoft Global Building Footprints (1.24B footprints) dataset hosted by VIDA/source.coop.
    -   Supports multiple data formats: GeoParquet (default), FlatGeobuf, and PMTiles.
    -   Flexible partition strategies: country-level (single file per country) or S2 grid partitioning (tiled by S2 cells for large countries).
    -   Download strategies: S3 (default) or HTTPS for cloud-native access.
    -   Source filtering: filter buildings by data source (`google`, `microsoft`, or both).
    -   Integrated with `BaseHandler` architecture for consistent data lifecycle management (download, cache, read).
    -   Automatic partition discovery: resolves relevant S2 tiles or country files based on query geometry.
    -   Streaming support: can stream GeoParquet row groups directly from cloud storage without full download.

-   **Shared Building-Processing Engine**
    -   Added `GoogleMSBuildingsEngine` (`gigaspatial/processing/buildings_engine.py`) as a reusable, high-performance building workflow engine.
    -   Encapsulates common building-processing logic (S2 tile job creation, per-tile processing loops, and result accumulation) previously duplicated across view generators.
    -   Provides two main entrypoints:
        -   `count_buildings_in_zones()`: Efficiently counts buildings intersecting zones using `STRtree` spatial indexing.
        -   `nearest_buildings_to_pois()`: Computes nearest-building distances for POIs using KD-tree nearest-neighbor search with haversine distance calculation.
    -   Handles both single-file countries (processes entire dataset) and partitioned countries (loads only intersecting S2 tiles).
    -   Supports source filtering (`google`, `microsoft`, or both) at the engine level.
    -   Designed for reuse: both zonal and POI view generators now delegate to this engine, reducing code duplication and ensuring consistent performance optimizations.

-   **High-Performance Buildings Mapping for View Generators**
    -   Added `GeometryBasedZonalViewGenerator.map_buildings()` to efficiently count buildings per zone using the combined dataset.
        -   Uses S2 grid partitioning to load only intersecting building tiles for partitioned countries.
        -   Leverages `STRtree` spatial indexing for fast intersection queries between buildings and zones.
        -   Supports source filtering to count buildings from specific providers.
    -   Added `PoiViewGenerator.find_nearest_buildings()` to efficiently compute nearest-building distances for POIs.
        -   Uses S2 grid partitioning with configurable search radius to limit tile processing.
        -   Implements KD-tree nearest-neighbor search for fast candidate selection.
        -   Computes final distances using haversine (great-circle) distance in meters.
        -   Supports global nearest-building search with progressive radius expansion for partitioned countries.
        -   Returns distance metrics and boolean flags indicating buildings within specified search radius.

-   **Geo Processing Utilities**
    -   Added `estimate_utm_crs_with_fallback()` (`gigaspatial/processing/geo.py`) as a robust utility for UTM CRS estimation.
        -   Wraps `GeoDataFrame.estimate_utm_crs()` with comprehensive error handling and fallback logic.
        -   Automatically falls back to a configurable CRS (default: Web Mercator EPSG:3857) when UTM estimation fails or returns `None`.
        -   Handles edge cases: empty GeoDataFrames, estimation exceptions, and `None` return values.
        -   Centralizes the common UTM estimation pattern used across the codebase, reducing duplication.
        -   Provides optional logger parameter for warning messages when fallbacks occur.

### Fixed

-   **Spatial Matching Graph Construction (`build_distance_graph`)**
    -   Fixed critical bug where `exclude_same_index=True` returned fewer matches than requested when querying same dataframe against itself.
    -   Previously, when excluding self-matches, the function would query for `max_k` neighbors and then filter out self-matches, resulting in only `max_k - 1` actual matches returned.
    -   Most critically, `max_k=1` with `exclude_same_index=True` would always return zero matches (since the only neighbor found was the point itself).
    -   Now queries for `max_k + 1` neighbors when `exclude_same_index=True`, ensuring `max_k` valid matches are returned after self-match removal.
    -   Affects `build_distance_graph()` in spatial matching workflows where the same dataframe is matched against itself.

- **S2 cell polygon generation (`to_geoms`)**
    -   Now conversion of S2 cells to Shapely polygons enforces a consistent counter‑clockwise winding order using  shapely.geometry.polygon.orient() , avoiding accidental orientation flips or hole-like polygons when rendering or exporting.
    -   Added validation and automatic repair of invalid polygons via  buffer(0)  to handle rare projection-related self-intersections, logging the number of repaired cells and skipping any that remain invalid after repair.
    -   Improved logging for debugging by including the S2 token in warnings and errors when a cell fails conversion or cannot be repaired.

### Performance

-   **Significant speedups for buildings enrichment**
    -   Zonal building counts and POI nearest-building mapping are now substantially faster than mapping Google and Microsoft buildings separately, achieving performance gains through:
        -   **Single combined dataset**: Eliminates redundant I/O and repeated processing of overlapping building footprints from separate sources.
        -   **S2 tile filtering**: For partitioned countries, loads only intersecting S2 building tiles instead of scanning entire country files, dramatically reducing memory usage and processing time.
        -   **Spatial indexing**: Uses `STRtree` for O(log k) zone intersection queries and KD-tree for fast nearest-neighbor search, replacing slower sequential scans.
        -   **Shared engine architecture**: Centralized optimizations benefit both zonal and POI workflows, ensuring consistent performance improvements across use cases.

### Dependencies

-   Added `s3fs>=2024.12.0` as a new dependency

## [v0.7.4] - 2025-11-24

### Added

-   **TifProcessor: Raster Export Methods** 
    -   **`save_to_file()` method:** Comprehensive raster export functionality with flexible compression and optimization options.
        -   Supports multiple compression algorithms: LZW (default), DEFLATE, ZSTD, JPEG, WEBP, and NONE.
        -   Configurable compression parameters: `ZLEVEL` for DEFLATE (default: 6), `ZSTD_LEVEL` for ZSTD (default: 9), `JPEG_QUALITY` (default: 85), `WEBP_LEVEL` (default: 75).
        -   Predictor support for improved compression: predictor=2 for integer data (horizontal differencing), predictor=3 for floating-point data.
        -   Tiled output enabled by default (512×512 blocksize) for optimal random access performance.
        -   Cloud-Optimized GeoTIFF (COG) support via `cog=True` parameter with automatic overview generation.
        -   Customizable overview levels and resampling methods for COG creation.
        -   BigTIFF support for files >4GB via `bigtiff` parameter.
        -   Multi-threading support for compatible compression algorithms via `num_threads` parameter.
        -   Integrates with `self.open_dataset()` context manager, automatically handling merged, reprojected, and clipped rasters.
        -   Writes through `self.data_store` abstraction layer, supporting both local and remote storage (e.g., ADLS).
        -   Preserves all bands from source rasters without skipping.
    
    -   **`save_array_to_file()` method:** Export processed numpy arrays while preserving georeferencing metadata.
        -   Accepts 2D or 3D numpy arrays (with automatic dimension handling).
        -   Inherits CRS, transform, and nodata values from source raster or accepts custom values.
        -   Supports same compression options as `save_to_file()`.
        -   Enables saving modified/processed raster data while maintaining spatial reference.
        -   Writes through `self.data_store` for consistent storage abstraction.

-   **TifProcessor: Value-Based Filtering for DataFrame and GeoDataFrame Conversion**
    -   **`min_value` and `max_value` parameters:** Added optional filtering thresholds to `to_dataframe()` and `to_geodataframe()` methods.
        -   `min_value`: Filters out pixels with values ≤ threshold (exclusive).
        -   `max_value`: Filters out pixels with values ≥ threshold (exclusive).
        -   Filtering occurs **before** geometry creation in `to_geodataframe()`, significantly improving performance for sparse datasets.
        -   Supports both single-band and multi-band rasters with consistent behavior.
    
    -   **Enhanced `_build_data_mask()` method:** Extended to incorporate value threshold filtering alongside nodata filtering.
        -   Combines multiple mask conditions using logical AND for efficient filtering.
        -   Maintains backward compatibility when no thresholds are specified.
    
    -   **Enhanced `_build_multi_band_mask()` method:** Extended for multi-band value filtering.
        -   Drops pixels where ANY band has nodata or fails value thresholds.
        -   Ensures consistent filtering behavior across RGB, RGBA, and multi-band modes.

-   **TifProcessor: Raster Statistics in `get_raster_info()`**
    -   Added `include_statistics` and `approx_ok` flags to optionally return pixel statistics alongside metadata.
    -   New `_get_basic_statistics()` helper streams through raster blocks to compute per-band and overall min, max, mean, std, sum, and count with nodata-aware masking.
    -   Results are cached for reuse within the processor lifecycle to avoid repeated scans.

-   **BaseHandler: Tabular Load Progress**
    -   `_load_tabular_data()` now supports a `tqdm` progress bar, showing file-level load progress for large tabular batches.
    -   Added `show_progress` and `progress_desc` parameters so handlers can toggle or customize the indicator while keeping existing callers backward compatible.

-   **Improved developer usability by enabling easier access to primary components without deep module references:**
    - Exposed core handlers, view generators, and processing modules at the top-level `gigaspatial` package namespace for improved user experience and simplified imports.
    - Added convenient aliases for `gigaspatial.core.io` as `io` and `gigaspatial.processing.algorithms` as `algorithms` directly accessible from `gigaspatial`.
    - Declared explicit public API in `__init__.py` to clarify stable, supported components.

### Changed

-   **GHSLDataConfig: Improved SSL Certificate Handling for Tile Downloads**
    -   Replaced `ssl._create_unverified_context` approach with a robust two-tier fallback strategy for downloading GHSL tiles shapefile.
    
    -   **Primary method:** Attempts download via `gpd.read_file()` with unverified SSL context (fast, direct access).
    
    -   **Fallback method:** Uses `requests.get()` with `verify=False` for environments where `gpd.read_file()` fails (e.g., cloud compute instances with Anaconda certificate bundles).
    -   Downloads tiles to temporary local file before reading when fallback is triggered, ensuring compatibility across different Python environments.
    
    -   **Tile caching:** Implemented GeoJSON-based caching in `base_path/cache/` directory to minimize redundant downloads.
        -   Cache checked before any download attempts.
        -   Invalid cache automatically triggers re-download.
        -   Uses `write_dataset()` for consistent storage abstraction across local and remote data stores.
    
    -   **Enhanced error handling:** 
        -   Logs specific exception types (`type(e).__name__`) for better debugging.
        -   Graceful fallback with informative warning messages.
        -   Preserves exception chain for traceback analysis.
    -   Improved compatibility with Azure ML compute instances where multiple certificate stores (system, Anaconda, certifi) coexist.
    -   Temporary file cleanup guaranteed via `finally` block, preventing orphaned downloads.

### Fixed

-   **GHSLDataConfig: SSL certificate verification failures in cloud environments**
    -   Resolved `CERTIFICATE_VERIFY_FAILED` errors when downloading GHSL tiles shapefile on cloud compute instances.
  
### Performance

-   **Reduced network overhead for GHSL tile metadata**:
    -   Tiles shapefile downloaded only once per coordinate system (WGS84/Mollweide) and cached locally.
    -   Subsequent `GHSLDataConfig` instantiations load from cache, eliminating repeated ~MB shapefile downloads.
    -   Benefits scale with number of GHSL queries across application lifecycle.


### Documentation

- Improved `README` with clearer key workflows, core concepts, and updated overview text.

## [v0.7.3] - 2025-11-11

### Added

-   **SnowflakeDataStore Support**
    -   New `SnowflakeDataStore` class implementing the `DataStore` interface for Snowflake stages.
    -   Supports file operations (read, write, list, delete) on Snowflake internal stages.
    -   Integrated with `gigaspatial/config.py` for centralized configuration via environment variables.
    -   Provides directory-like operations (`mkdir`, `rmdir`, `walk`, `is_dir`, `is_file`) for conceptual directories in Snowflake stages.
    -   Includes context manager support and connection management.
    -   Full compatibility with existing `DataStore` abstraction.

-   **BaseHandler: Config-Level Data Unit Caching**
    -   `BaseHandlerConfig` now maintains internal `_unit_cache` for data unit and geometry caching.
    -   Cache stores tuples of `(units, search_geometry)` for efficient reuse across handler, downloader, and reader operations.
    -   New methods:
        -   `get_cached_search_geometry()`: Retrieve cached geometry for a source.
        -   `clear_unit_cache()`: Clear cached data for testing or manual refreshes.
        -   `_cache_key()`: Generate canonical cache keys from various source types.
    -   Benefits all components (handler, downloader, reader) regardless of entry point.

-   **Unified Geometry Extraction in BaseHandlerConfig**
    -   New `extract_search_geometry()` method providing standardized geometry extraction from various source types:
        -   Country codes (via `AdminBoundaries`)
        -   Shapely geometries (`BaseGeometry`)
        -   GeoDataFrames with automatic CRS handling
        -   Lists of points or coordinate tuples (converted to `MultiPoint`)
    -   Centralizes geometry conversion logic, eliminating duplication across handler methods.

-   **BaseHandler: Crop-to-Source Feature for Handlers**
    -   New `crop_to_source` parameter in `BaseHandlerReader.load()` and `BaseHandler.load_data()` methods.
    -   Allows users to load data clipped to exact source boundaries rather than full data units (e.g., tiles).
    -   Particularly useful for tile-based datasets (Google Open Buildings, GHSL) where tiles extend beyond requested regions.
    -   Implemented `crop_to_geometry()` method in `BaseHandlerReader` for spatial filtering:
        -   Supports `(Geo)DataFrame` clipping using geometry intersection.
        -   Supports raster clipping using `TifProcessor`'s `clip_to_geometry` method.
        -   Extensible for future cropping implementations.
    -   Search geometries are now cached alongside data units for efficient cropping operations.

-   **S2 Zonal View Generator (`S2ViewGenerator`)**
    -   New generator for producing zonal views using Google S2 cells (levels 0–30).
    -   Supports sources:
        -   Country name (`str`) via `CountryS2Cells.create(...)`
        -   Shapely geometry or `gpd.GeoDataFrame` via `S2Cells.from_spatial(...)`
        -   Points (`List[Point | (lon, lat)]`) via `S2Cells.from_points(...)`
        -   Explicit cells (`List[int | str]`, S2 IDs or tokens) via `S2Cells.from_cells(...)`
    -   Uses `cell_token` as the zone identifier.
    -   Includes `map_wp_pop()` convenience method (auto-uses stored country when available).

-   **H3 Zonal View Generator (`H3ViewGenerator`)**
    -   New generator for producing zonal views using H3 hexagons (resolutions 0–15).
    -   Supports sources:
        -   Country name (`str`) via `CountryH3Hexagons.create(...)`
        -   Shapely geometry or `gpd.GeoDataFrame` via `H3Hexagons.from_spatial(...)`
        -   Points (`List[Point | (lon, lat)]`) via `H3Hexagons.from_spatial(...)`
        -   Explicit H3 indexes (`List[str]`) via `H3Hexagons.from_hexagons(...)`
    -   Uses `h3` as the zone identifier.
    -   Includes `map_wp_pop()` convenience method (auto-uses stored country when available).

-   **TifProcessor: MultiPoint clipping support**
    -   `_prepare_geometry_for_clipping()` now accepts `MultiPoint` inputs and uses their bounding box for raster clipping.
    -   Enables passing collections of points as a `MultiPoint` to `clip_to_geometry()` without pre-converting to a polygon.

### Changed

-   **Configuration**
    -   Added Snowflake connection parameters to `gigaspatial/config.py`:
        -   `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER`, `SNOWFLAKE_PASSWORD`
        -   `SNOWFLAKE_WAREHOUSE`, `SNOWFLAKE_DATABASE`, `SNOWFLAKE_SCHEMA`
        -   `SNOWFLAKE_STAGE_NAME`
    -   Added Snowflake configuration variables to `.env_sample`

-   **BaseHandler**
    -   **Streamlined Data Unit Resolution**
        -   Consolidated `get_relevant_data_units_by_country()`, `get_relevant_data_units_by_points()`, and `get_relevant_data_units_by_geometry()` into a unified workflow.
        -   All source types now convert to geometry via `extract_search_geometry()` before unit resolution.
        -   Subclasses now only need to implement `get_relevant_data_units_by_geometry()` for custom logic.
        -   Significantly reduces code duplication in handler subclasses.
    
    -   **Optimized Handler Workflow**
        -   Eliminated redundant `get_relevant_data_units()` calls across handler, downloader, and reader operations.
        -   `ensure_data_available()` now uses cached units and paths, preventing multiple lookups per request.
        -   Data unit resolution occurs at most once per unique source query, improving performance for:
            -   Repeated `load_data()` calls with the same source.
            -   Operations involving both download and read steps.
            -   Direct usage of downloader or reader components.

-   **Enhanced BaseHandlerReader**
    -   `resolve_source_paths()` now primarily handles explicit file paths.
    -   Geometry/country/point conversion delegated to handler and config layers.
    -   `load()` method updated to support `crop_to_source` parameter with automatic geometry retrieval from cache.
    -   Fallback geometry computation if cache miss occurs (e.g., when reader used independently).


-   **BaseHandlerConfig Caching Logic**
    -   `get_relevant_data_units()` now checks cache before computing units.
    -   Added `force_recompute` parameter to bypass cache when needed (e.g., `force_download=True`).
    -   Cache operations include debug logging for transparency during development.


-   **TifProcessor temp-file handling**
    -   Simplified `_create_clipped_processor()` to mirror `_reproject_to_temp_file`: write clipped output to the new processor’s `_temp_dir`, set `_clipped_file_path`, update `dataset_path`, and reload metadata.
    -   `open_dataset()` now prioritizes `_merged_file_path`, `_reprojected_file_path`, then `_clipped_file_path`, and opens local files directly.
    -   Clipped processors consistently use `LocalDataStore()` for local temp files to avoid data-store path resolution issues.

### Fixed

-   **TifProcessor: clip_to_geometry() open failure after merge**
    -   Fixed a bug where `open_dataset()` failed for processors returned by `clip_to_geometry()` when the source was initialized with multiple paths and loaded via handlers with `merge_rasters=True`.
    -   The clipped raster is now saved directly into the new processor’s temp directory and tracked via `_clipped_file_path`, ensuring reliable access by `open_dataset()`.
    -   Absolute path checks in `__post_init__` now use `os.path.exists()` for absolute paths with `LocalDataStore`, preventing false negatives for temp files.

### Performance

-   **Significant reduction in redundant computations in handlers**:
    -   Single geometry extraction per source query (previously up to 3 times).
    -   Single data unit resolution per source query (previously 2-3 times).
    -   Cached geometry reuse for cropping operations.
    -   Benefits scale with:
        -   Number of repeated queries.
        -   Complexity of geometry extraction (especially country boundaries).
        -   Number of data units per query.

### Developer Notes

-   Subclass implementations should now:
    -   Only override `get_relevant_data_units_by_geometry()` for custom unit resolution.
    -   Use `extract_search_geometry()` for any geometry conversion needs.
    -   Optionally override `crop_to_geometry()` for dataset-specific cropping logic.


### Dependencies

-   Added `snowflake-connector-python>=3.0.0` as a new dependency

## [v0.7.2] - 2025-10-27

### Added

-   **Ookla Speedtest Handler Integration (`OoklaSpeedtestHandler`)**
    -   New classes `OoklaSpeedtestHandler`, `OoklaSpeedtestConfig`, `OoklaSpeedtestDownloader`, and `OoklaSpeedtestReader` for managing Ookla Speedtest data.
    -   `OoklaSpeedtestHandler.load_data` method supports Mercator tile filtering by country or spatial geometry and includes an optional `process_geospatial` parameter for WKT to GeoDataFrame conversion.
    -  In `OoklaSpeedtestConfig`, `year` and `quarter` fields are optional (defaulting to `None`) and `__post_init__` logs warnings if they are not explicitly provided, using the latest available data.
    -  In `OoklaSpeedtestReader`, `resolve_source_paths` method overridden to appropriately handle `None` or non-path sources by returning the `DATASET_URL`.
    -  `OoklaSpeedtestHandler`, the `__init__` method requires `type` as a mandatory argument, with `year` and `quarter` being optional.

-   **S2 Grid Generation Support (`S2Cells`)**
    -   Introduced `S2Cells` class for managing Google S2 cell grids using the `s2sphere` library.
    -   Supports S2 levels 0-30, providing finer granularity than H3 (30 levels vs 15).
    -   Provides multiple creation methods:
        -   `from_cells()`: Create from lists of S2 cell IDs (integers or tokens).
        -   `from_bounds()`: Create from geographic bounding box coordinates.
        -   `from_spatial()`: Create from various spatial sources (geometries, GeoDataFrames, points).
        -   `from_json()`: Load S2Cells from JSON files via DataStore.
    -   Includes methods for spatial operations:
        -   `get_neighbors()`: Get edge neighbors (4 per cell) with optional corner neighbors (8 total).
        -   `get_children()`: Navigate to higher resolution child cells.
        -   `get_parents()`: Navigate to lower resolution parent cells.
        -   `filter_cells()`: Filter cells by a given set of cell IDs.
    -   Provides conversion methods:
        -   `to_dataframe()`: Convert to pandas DataFrame with cell IDs, tokens, and centroid coordinates.
        -   `to_geoms()`: Convert cells to shapely Polygon geometries (square cells).
        -   `to_geodataframe()`: Convert to GeoPandas GeoDataFrame with geometry column.
    -   Supports saving to JSON, Parquet, or GeoJSON files via `save()` method.
    -   Includes `average_cell_area` property for approximate area calculation based on S2 level.
    
-   **Country-Specific S2 Cells (`CountryS2Cells`)**
    -   Extends `S2Cells` for generating S2 grids constrained by country boundaries.
    -   Integrates with `AdminBoundaries` to fetch country geometries for precise cell generation.
    -   Factory method `create()` enforces proper instantiation with country code validation via `pycountry`.

-   Expanded `write_dataset` to support generic JSON objects.
    -   The `write_dataset` function can now write any serializable Python object (like a dict or list) directly to a `.json` file by leveraging the dedicated write_json helper.

-   **NASA SRTM Elevation Data Handler (`NasaSRTMHandler`)**
    -   New handler classes for downloading and processing NASA SRTM elevation data (30m and 90m resolution).
    -   Supports Earthdata authentication via `EARTHDATA_USERNAME` and `EARTHDATA_PASSWORD` environment variables.
    -   `NasaSRTMConfig` provides dynamic 1°x1° tile grid generation covering the global extent.
    -   `NasaSRTMDownloader` supports parallel downloads of SRTM .hgt.zip tiles using multiprocessing.
    -   `NasaSRTMReader` loads SRTM data with options to return as pandas DataFrame or list of `SRTMParser` objects.
    -   Integrated with `BaseHandler` architecture for consistent data lifecycle management.

-   **SRTM Parser (`SRTMParser`)**
    -   Efficient parser for NASA SRTM .hgt.zip files using memory mapping.
    -   Supports both SRTM-1 (3601x3601, 1 arc-second) and SRTM-3 (1201x1201, 3 arc-second) formats.
    -   Provides methods for:
        -   `get_elevation(latitude, longitude)`: Get interpolated elevation for specific coordinates.
        -   `get_elevation_batch(coordinates)`: Batch elevation queries with NumPy array support.
        -   `to_dataframe()`: Convert elevation data to pandas DataFrame with optional NaN filtering.
        -   Automatic tile coordinate extraction from filename (e.g., N37E023, S10W120).

-   **SRTM Manager (`SRTMManager`)**
    -   Manager class for accessing elevation data across multiple SRTM tiles with lazy loading.
    -   Implements LRU caching (default cache size: 10 tiles) for efficient memory usage.
    -   Methods include:
        -   `get_elevation(latitude, longitude)`: Get interpolated elevation for any coordinate.
        -   `get_elevation_batch(coordinates)`: Batch elevation queries across multiple tiles.
        -   `get_elevation_profile(latitudes, longitudes)`: Generate elevation profiles along paths.
        -   `check_coverage(latitude, longitude)`: Check if a coordinate has SRTM coverage.
        -   `get_available_tiles()`: List available SRTM tiles.
        -   `clear_cache()` and `get_cache_info()`: Cache management utilities.
    -   Automatically handles tile boundary crossings for elevation profiles.

-   **Earthdata Session (`EarthdataSession`)**
    -   Custom `requests.Session` subclass for NASA Earthdata authentication.
    -   Maintains Authorization headers through redirects to/from Earthdata hosts.
    -   Required for accessing NASA's SRTM data repository.

### Changed

-   **ADLSDataStore Enhancements**
    -   Modified `__init__` method to support initialization using either `ADLS_CONNECTION_STRING` or a combination of `ADLS_ACCOUNT_URL` and `ADLS_SAS_TOKEN`.
    -   Improved flexibility for authenticating with Azure Data Lake Storage.

-   **Configuration**
    -   Added `ADLS_ACCOUNT_URL` and `ADLS_SAS_TOKEN` to `gigaspatial/config.py` and `.env_sample` for alternative ADLS authentication.
    -   Added `EARTHDATA_USERNAME` and `EARTHDATA_PASSWORD` to `gigaspatial/config.py` and `.env_sample` for NASA Earthdata authentication.

### Fixed

-   **WorldPop: `RuntimeError` during `school_age=True` data availability check:**
    -   Resolved a `RuntimeError: Could not ensure data availability for loading` that occurred when `school_age=True` and WorldPop data was not yet present in the data store.
    -   `WPPopulationConfig.get_data_unit_paths` now correctly returns the original `.zip` URLs to trigger the download/extraction process when filtered `.tif` files are missing.
    -   After successful download and extraction, it now accurately identifies and returns the paths to the local `.tif` files, allowing `BaseHandler` to confirm availability and proceed with loading.
-   **WorldPop: `list index out of range` when no datasets found**:
    -   Added a `RuntimeError` in `WPPopulationConfig.get_relevant_data_units_by_country` when `self.client.search_datasets` returns no results, providing a clearer error message with the search parameters.

-   **WorldPop: Incomplete downloads with `min_age`/`max_age` filters for non-school-age `age_structures`**:
    -   Fixed an issue where `load_data` with `min_age` or `max_age` filters (when `school_age=False`) resulted in incomplete downloads.
    -   `WPPopulationConfig.get_data_unit_paths` now returns all potential `.tif` URLs for non-school-age `age_structures` during the initial availability check, ensuring all necessary files are downloaded.
    -   Age/sex filtering is now deferred and applied by `WPPopulationReader.load_from_paths` using `WPPopulationConfig._filter_age_sex_paths` *after* download, guaranteeing data integrity.

-   **HealthSitesFetcher**
    -   Ensured correct Coordinate Reference System (CRS) assignment (`EPSG:4326`) when returning `GeoDataFrame` from fetched health facility data.

### Dependencies

-   Added `s2sphere` as a new dependency for S2 geometry operations

## [v0.7.1] - 2025-10-15

### Added

-   **Healthsites.io API Integration (`HealthSitesFetcher`):**
    -   New class `HealthSitesFetcher` to fetch and process health facility data from the Healthsites.io API.
    -   Supports filtering by country, bounding box extent, and date ranges (`from_date`, `to_date`).
    -   Provides methods for:
        -   `fetch_facilities()`: Retrieves health facility locations, returning a `pd.DataFrame` or `gpd.GeoDataFrame` based on output format.
        -   `fetch_statistics()`: Fetches aggregated statistics for health facilities based on provided filters.
        -   `fetch_facility_by_id()`: Retrieves details for a specific facility using its OSM type and ID.
    -   Includes robust handling for API pagination, different output formats (JSON, GeoJSON), and nested data structures.
    -   Integrates with `OSMLocationFetcher` and `pycountry` to standardize country names to OSM English names for consistent querying.
    -   Configurable parameters for API URL, API key, page size, flat properties, tag format, output format, and request sleep time.

-   **OSMLocationFetcher Enhancements:**
    -   **Historical Data Fetching (`fetch_locations_changed_between`):**
        -   New method `fetch_locations_changed_between()` to retrieve OSM objects that were created or modified within a specified date range. This enables historical analysis and change tracking.
        -   Defaults `include_metadata` to `True` for this method, as it's typically used for change tracking.
    -   **Comprehensive OSM Country Information (`get_osm_countries`):**
        -   New static method `get_osm_countries()` to fetch country-level administrative boundaries directly from the OSM database.
        -   Supports fetching all countries or a specific country by ISO 3166-1 alpha-3 code.
        -   Option to include various name variants (e.g., `name:en`, `official_name`) and ISO codes.
    -   **Metadata Inclusion in Fetched Locations:**
        -   Added `include_metadata` parameter to `fetch_locations()` to optionally retrieve change tracking metadata (timestamp, version, changeset, user, uid) for each fetched OSM element.
        -   This metadata is now extracted and included in the DataFrame for nodes, relations, and ways.
    -   **Flexible Date Filtering in Overpass Queries:**
        -   Introduced `date_filter_type` (`newer`, `changed`) and `start_date`/`end_date` parameters to `_build_queries()` for more granular control over time-based filtering in Overpass QL.
    -   **Date Normalization Utility:**
        -   Added `_normalize_date()` helper method to convert various date inputs (string, datetime object) into a standardized ISO 8601 format for Overpass API queries.

-   **TifProcessor**
    -   **Comprehensive Memory Management:**
        -   Introduced `_check_available_memory()`, `_estimate_memory_usage()`, and `_memory_guard()` methods for proactive memory assessment across various operations.
        -   Added warnings (`ResourceWarning`) for potentially high memory usage in batched operations, with suggestions for optimizing `n_workers`.
    -   **Chunked DataFrame Conversion:**
        -   Implemented `to_dataframe_chunked()` for memory-efficient processing of large rasters by converting them to DataFrames in manageable chunks.
        -   Automatic calculation of optimal `chunk_size` based on target memory usage via `_calculate_optimal_chunk_size()`.
        -   New helper methods: `_get_chunk_windows()`, `_get_chunk_coordinates()`.
    -   **Raster Clipping Functionality:**
        -   `clip_to_geometry()`: New method to clip rasters to arbitrary geometries (Shapely, GeoDataFrame, GeoSeries, GeoJSON-like dicts).
        -   `clip_to_bounds()`: New method to clip rasters to rectangular bounding boxes, supporting optional CRS transformation for the bounds.
        -   New helper methods for clipping: `_prepare_geometry_for_clipping()`, `_validate_geometry_crs()`, `_create_clipped_processor()`.

-   **WorldPopDownloader Zip Handling:**
    -   Modified `download_data_unit` in `WPPopulationDownloader` to correctly handle `.zip` files (e.g., school age datasets) by downloading them to a temporary location and extracting the contained `.tif` files.
    -   Updated `download_data_units` to correctly flatten the list of paths returned by `download_data_unit` when zip extraction results in multiple files.
    -   Adjusted `WPPopulationConfig.get_data_unit_paths` to correctly identify and return paths for extracted `.tif` files from zip resources. It is now intelligently resolves paths. For school-age datasets, it returns paths to extracted `.tif` files if available; otherwise, it returns the original `.zip` path(s) to trigger download and extraction.
    -   Added filter support to `WPPopulationConfig.get_data_unit_paths` hence to the `WPPopulationHandler` for:
        -   School-age datasets: supports `sex` (e.g., "F", "M", "F_M") and `education_level` (e.g., "PRIMARY", "SECONDARY") filters on extracted `.tif` filenames.
        -   Non-school-age age_structures: supports `sex`, `ages`, `min_age`, and `max_age` filters on `.tif` filenames.
-   **WorldPop: Filtered aggregation in `GeometryBasedZonalViewGenerator.map_wp_pop`**:
    -   `map_wp_pop` now enforces a single country input when `handler.config.project` is "age_structures".
    -   When `predicate` is "centroid_within" and the project is "age_structures", individual `TifProcessor` objects (representing age/sex combinations) are loaded, sampled with `map_rasters(stat="sum")`, and their results are summed per zone, preventing unintended merging.

-   **PoiViewGenerator: Filtered aggregation in `PoiViewGenerator.map_wp_pop`**:
    -   `map_wp_pop` now enforces a single country input when `handler.config.project` is "age_structures".
    -   When `predicate` is "centroid_within" and the project is "age_structures", individual `TifProcessor` objects (representing age/sex combinations) are loaded, sampled with `map_zonal_stats(stat="sum")`, and their results are summed per POI, preventing unintended merging.

-   **TifProcessor Multi-Raster Merging in Handlers and Generators:**
    -   Extended `_load_raster_data` in `BaseHandlerReader` to support an optional `merge_rasters` argument. When `True` and multiple raster paths are provided, `TifProcessor` now merges them into a single `TifProcessor` object during loading.
    -   Integrated `merge_rasters` argument into `GHSLDataReader` and `WPPopulationReader`'s `load_from_paths` and `load` methods, enabling control over raster merging at the reader level.
    -   Propagated `merge_rasters` to `GHSLDataHandler`'s `load_into_dataframe`, and `load_into_geodataframe` methods for consistent behavior across the handler interface.

### Changed

-   **TifProcessor**
    -   **Unified DataFrame Conversion:**
        -   Refactored `to_dataframe()` to act as a universal entry point, dynamically routing to internal, more efficient methods for single and multi-band processing.
        -   Deprecated the individual `_to_band_dataframe()`, `_to_rgb_dataframe()`, `_to_rgba_dataframe()`, and `_to_multi_band_dataframe()` methods in favor of the new unified `_to_dataframe()`.
        -   `to_dataframe()` now includes a `check_memory` parameter.
    -   **Optimized `open_dataset` Context Manager:**
        -   The `open_dataset` context manager now directly opens local files when `LocalDataStore` is used, avoiding unnecessary `rasterio.MemoryFile` creation for improved performance and reduced memory overhead.
    -   **Enhanced `to_geodataframe` and `to_graph`:**
        -   Added `check_memory` parameter to `to_geodataframe()` and `to_graph()` for memory pre-checks.
    -   **Refined `sample_by_polygons_batched`:**
        -   Included `check_memory` parameter for memory checks before batch processing.
        -   Implemented platform-specific warnings for potential multiprocessing issues on Windows/macOS.
    -   **Improved Multiprocessing Initialization:**
        -   The `_initializer_worker()` method now prioritizes merged, reprojected, or original local file paths for opening, ensuring workers access the most relevant data.
    -   **Modular Masking and Coordinate Extraction:**
        -   Introduced new private helper methods: `_extract_coordinates_with_mask()`, `_build_data_mask()`, `_build_multi_band_mask()`, and `_bands_to_dict()` to centralize and improve data masking and coordinate extraction logic.
    -   **Streamlined Band-Mode Validation:**
        -   Moved the logic for validating `mode` and band count compatibility into a dedicated `_validate_mode_band_compatibility()` method for better code organization.

-   **GigaSchoolLocationFetcher**
    -   `fetch_locations()` method:
        -   Added `process_geospatial` parameter (defaults to `False`) to optionally process geospatial data and return a `gpd.GeoDataFrame`.
    -   `_process_geospatial_data()` method:
        -   Modified to return a `gpd.GeoDataFrame` by converting the `pd.DataFrame` with a `geometry` column and `EPSG:4326` CRS.

-   **OSMLocationFetcher Refactoring:**
    -   **Unified Query Execution and Processing:** Refactored the core logic for executing Overpass queries and processing their results into a new private method `_execute_and_process_queries()`. This centralizes common steps and reduces code duplication between `fetch_locations()` and the new `fetch_locations_changed_between()`.
    -   **Enhanced `_build_queries`:** Modified `_build_queries` to accept `date_filter_type`, `start_date`, `end_date`, and `include_metadata` to construct more dynamic and feature-rich Overpass QL queries.
    -   **Updated `fetch_locations` Signature:**
        -   Replaced `since_year` parameter with `since_date` (which can be a `str` or `datetime` object) for more precise time-based filtering.
        -   Added `include_metadata` parameter.
    -   **Improved Logging of Category Distribution:**
        -   Modified the logging for category distribution to correctly handle cases where categories are combined into a list (when `handle_duplicates='combine'`).
    -   **`since_year` Parameter:** Removed `since_year` from `fetch_locations()` as its functionality is now superseded by the more flexible `since_date` parameter and the `_build_queries` enhancements.

-   **`PoiViewGenerator` Mapping Methods (`map_zonal_stats`, `map_nearest_points`, `map_google_buildings`, `map_ms_buildings`, `map_built_s`, `map_smod`):**
    -   Changed `map_zonal_stats` and `map_nearest_points` to return `pd.DataFrame` results (including `'poi_id'` and new mapped columns) instead of directly updating the internal view.
    -   Updated `map_google_buildings`, `map_ms_buildings`, `map_built_s`, and `map_smod` to capture the `pd.DataFrame` returned by their respective underlying mapping calls (`map_nearest_points` or `map_zonal_stats`) and then explicitly call `self._update_view()` with these results.
    -   This enhances modularity and allows for more flexible result handling and accumulation.

-   **`ZonalViewGenerator.map_rasters` Enhancements:**
    -   Modified `map_rasters` to accept `raster_data` as either a single `TifProcessor` or a `List[TifProcessor]`.
    -   Implemented internal merging of `List[TifProcessor]` into a single `TifProcessor` before performing zonal statistics.
    -   Replaced `sample_multiple_tifs_by_polygons` with the `TifProcessor.sample_by_polygons` method.

### Fixed

-   **TifProcessor**:
    -   **`to_graph()` Sparse Matrix Creation:**
        -   Corrected the sparse matrix creation logic in `to_graph()` to ensure proper symmetric graph representation when `graph_type="sparse"`.
    -   **Coordinate System Handling in `_initializer_worker`:**
        -   Ensured that `_initializer_worker` correctly handles different data storage scenarios to provide the correct dataset handle to worker processes, preventing `RuntimeError` due to uninitialized raster datasets.

### Removed

-   **OSMLocationFetcher**
    -   **Redundant Category Distribution Logging:** Removed the explicit category distribution logging for `handle_duplicates == "separate"` since the `value_counts()` method on the 'category' column already provides this.


## [v0.7.0] - 2025-09-17

### Added

- **TifProcessor Revamp**
    - **Explicit Reprojection Method:** Introduced `reproject_to()` method, allowing on-demand reprojection of rasters to a new CRS with customizable `resampling_method` and `resolution`.
    - **Reprojection Resolution Control:** Added `reprojection_resolution` parameter to `TifProcessor` for precise control over output pixel size during reprojection.
    - **Advanced Raster Information:** Added `get_raster_info()` method to retrieve a comprehensive dictionary of raster metadata.
    - **Graph Conversion Capabilities:** Implemented `to_graph()` method to convert raster data into a graph (NetworkX or sparse matrix) based on pixel adjacency (4- or 8-connectivity).
    - **Internal Refactoring: `_reproject_to_temp_file`:** Introduced `_reproject_to_temp_file` as a helper for reprojection into temporary files.

- **H3 Grid Generation**
    - **H3 Grid Generation Module (`gigaspatial/grid/h3.py`):**
        - Introduced `H3Hexagons` class for managing H3 cell IDs.
        - Supports creation from lists of hexagons, geographic bounds, spatial geometries, or points.
        - Provides methods to convert H3 hexagons to pandas DataFrames and GeoPandas GeoDataFrames.
        - Includes functionalities for filtering, getting k-ring neighbors, compacting hexagons, and getting children/parents at different resolutions.
        - Allows saving H3Hexagons to JSON, Parquet, or GeoJSON files.
    - **Country-Specific H3 Hexagons (`CountryH3Hexagons`):**
        - Extends `H3Hexagons` for generating H3 grids constrained by country boundaries.
        - Integrates with `AdminBoundaries` to fetch country geometries for precise H3 cell generation.

- **Documentation**
    - Improved `tif.md` example to showcase multi-raster initialization, explicit reprojection, and graph conversion.

### Changed

- **TifProcessor**
  - **Improved Temporary File Management:** Refactored temporary file handling for merging and reprojection using `tempfile.mkdtemp()` and `shutil.rmtree` for more robust and reliable cleanup. Integrated with context manager (`__enter__`, `__exit__`) and added a dedicated `cleanup()` method.
  - **Reprojection during Initialization:** Implemented automatic reprojection of single rasters to a specified `target_crs` during `TifProcessor` initialization.
  - **Enhanced `open_dataset` Context Manager:** The `open_dataset` context manager now intelligently opens the most up-to-date (merged or reprojected) version of the dataset.
  - **More Flexible Multi-Dataset Validation:** Modified `_validate_multiple_datasets` to issue a warning instead of raising an error for CRS mismatches when `target_crs` is not set.
  - **Optimized `_get_reprojection_profile`:** Dynamically calculates transform and dimensions based on `reprojection_resolution` and added LZW compression to reprojected TIFF files to reduce file size.

- **ADLSDataStore Enhancements**
    - **New `copy_file` method:** Implemented a new method for copying individual files within ADLS, with an option to overwrite existing files.
    - **New `rename` method:** Added a new method to rename (move) files in ADLS, which internally uses `copy_file` and then deletes the source, with options for overwrite, waiting for copy completion, and polling.
    - **Revamped `rmdir` method:** Modified `rmdir` to perform batch deletions of blobs, addressing the Azure Blob batch delete limit (256 sub-requests) and improving efficiency for large directories.

- **LocalDataStore Enhancements**
    - **New `copy_file` method:** Implemented a new method for copying individual files.

### Removed

- Removed deprecated `tabular` property and `get_zoned_geodataframe` method from `TifProcessor`. Users should now use `to_dataframe()` and `to_geodataframe()` respectively.

### Dependencies

- Added `networkx` and `h3` as new dependencies.

### Fixed

- Several small fixes and improvements to aggregation methods.

## [v0.6.9] - 2025-07-26

### Fixed

- Resolved a bug in the handler base class where non-hashable types (dicts) were incorrectly used as dictionary keys in `unit_to_path` mapping, preventing potential runtime errors during data availability checks.

## [v0.6.8] - 2025-07-26

### Added

- **OSMLocationFetcher Enhancements**
  - Support for querying OSM locations by arbitrary administrative levels (e.g., states, provinces, cities), in addition to country-level queries.
  - New optional parameters:
    - `admin_level`: Specify OSM administrative level (e.g., 4 for states, 6 for counties).
    - `admin_value`: Name of the administrative area to query (e.g., "California").
  - New static method `get_admin_names(admin_level, country=None)`:
    - Fetch all administrative area names for a given `admin_level`, optionally filtered by country.
    - Helps users discover valid admin area names for constructing precise queries.

- **Multi-Raster Merging Support in TifProcessor**
  - Added ability to initialize `TifProcessor` with **multiple raster datasets**.
  - Merges rasters on load with configurable strategies:
    - Supported `merge_method` options: `first`, `last`, `min`, `max`, `mean`.
  - Supports **on-the-fly reprojection** for rasters with differing coordinate reference systems via `target_crs`.
  - Handles **resampling** using `resampling_method` (default: `nearest`).
  - Comprehensive validation to ensure compatibility of input rasters (e.g., resolution, nodata, dtype).
  - Temporary file management for merged output with automatic cleanup.
  - Backward compatible with single-raster use cases.

  **New TifProcessor Parameters:**
  - `merge_method` (default: `first`) – How to combine pixel values across rasters.
  - `target_crs` (optional) – CRS to reproject rasters before merging.
  - `resampling_method` – Resampling method for reprojection.

  **New Properties:**
  - `is_merged`: Indicates whether the current instance represents merged rasters.
  - `source_count`: Number of raster datasets merged.

### Changed

- **OSMLocationFetcher Overpass Query Logic**
  - Refactored Overpass QL query builder to support **subnational queries** using `admin_level` and `admin_value`.
  - Improved flexibility and precision for spatial data collection across different administrative hierarchies.

### Breaking Changes

- None. All changes are fully backward compatible.

## [v0.6.7] - 2025-07-16

### Fixed

- Fixed a bug in WorldPopHandler/ADLSDataStore integration where a `Path` object was passed instead of a string, causing a `quote_from_bytes() expected bytes` error during download.

## [v0.6.6] - 2025-07-15

### Added

- **`AdminBoundaries.from_global_country_boundaries(scale="medium")`**
  - New class method to load global admin level 0 boundaries from Natural Earth.
  - Supports `"large"` (10m), `"medium"` (50m), and `"small"` (110m) scale options.

- **WorldPop Handler Refactor (API Integration)**
  - Introduced `WPPopulationHandler`, `WPPopulationConfig`, `WPPopulationDownloader`, and `WPPopulationReader`.
  - Uses new `WorldPopRestClient` to dynamically query the WorldPop REST API.
  - Replaces static metadata files and hardcoded logic with API-based discovery and download.
  - Country code lookup and dataset filtering now handled at runtime.
  - Improved validation, extensibility, logging, and error handling.

- **POI-Based WorldPop Mapping**
  - `PoiViewGenerator.map_wp_pop()` method:
    - Maps WorldPop population data around POIs using flexible spatial predicates:
      - `"centroid_within"`, `"intersects"`, `"fractional"` (1000m only), `"within"`
    - Supports configurable radius and resolution (100m or 1000m).
    - Aggregates population data and appends it to the view.

- **Geometry-Based Zonal WorldPop Mapping**
  - `GeometryBasedZonalViewGenerator.map_wp_pop()` method:
    - Maps WorldPop population data to polygons/zones using:
      - `"intersects"` or `"fractional"` predicate
    - Returns zonal population sums as a new view column.
    - Handles predicate-dependent data loading (raster vs. GeoDataFrame).

### Changed

- **Refactored `BaseHandler.ensure_data_available`**
  - More efficient data check and download logic.
  - Downloads only missing units unless `force_download=True`.
  - Cleaner structure and better reuse of `get_relevant_data_units()`.

- **Refactored WorldPop Module**
  - Complete handler redesign using API-based architecture.
  - Dataset paths and URLs are now dynamically constructed from API metadata.
  - Resolution/year validation is more robust and descriptive.
  - Removed static constants, gender/school_age toggles, and local CSV dependency.

### Fixed
- Several small fixes and improvements to zonal aggregation methods, especially around CRS consistency, missing values, and result alignment.

## [v0.6.5] - 2025-07-01

### Added

- **`MercatorTiles.get_quadkeys_from_points()`**  
  New static method for efficient 1:1 point-to-quadkey mapping using coordinate-based logic, improving performance over spatial joins.

- **`AdminBoundariesViewGenerator`**  
  New generator class for producing zonal views based on administrative boundaries (e.g., districts, provinces) with flexible source and admin level support.

- **Zonal View Generator Enhancements**  
  - `_view`: Internal attribute for accumulating mapped statistics.  
  - `view`: Exposes current state of zonal view.  
  - `add_variable_to_view()`: Adds mapped data from `map_points`, `map_polygons`, or `map_rasters` with robust validation and zone alignment.  
  - `to_dataframe()` and `to_geodataframe()` methods added for exporting current view in tabular or spatial formats.

- **`PoiViewGenerator` Enhancements**  
  - Consistent `_view` DataFrame for storing mapped results.  
  - `_update_view()`: Central method to update POI data.  
  - `save_view()`: Improved format handling (CSV, Parquet, GeoJSON, etc.) with geometry recovery.  
  - `to_dataframe()` and `to_geodataframe()` methods added for convenient export of enriched POI view.  
  - Robust duplicate ID detection and CRS validation in `map_zonal_stats`.

- **`TifProcessor` Enhancements**  
  - `sample_by_polygons_batched()`: Parallel polygon sampling.  
  - Enhanced `sample_by_polygons()` with nodata masking and multiple stats.  
  - `warn_on_error`: Flag to suppress sampling warnings.

- **GeoTIFF Multi-Band Support**  
  - `multi` mode added for multi-band raster support.  
  - Auto-detects band names via metadata.  
  - Strict validation of band count based on mode (`single`, `rgb`, `rgba`, `multi`).

- **Spatial Distance Graph Algorithm**  
  - `build_distance_graph()` added for fast KD-tree-based spatial matching.  
  - Supports both `DataFrame` and `GeoDataFrame` inputs.  
  - Outputs a `networkx.Graph` with optional DataFrame of matches.  
  - Handles projections, self-match exclusion, and includes verbose stats/logs.

- **Database Integration (Experimental)**  
  - Added `DBConnection` class in `core/io/database.py` for unified Trino and PostgreSQL access.  
  - Supports schema/table introspection, query execution, and reading into `pandas` or `dask`.  
  - Handles connection creation, credential management, and diagnostics.  
  - Utility methods for schema/view/table/column listings and parameterized queries.

- **GHSL Population Mapping**  
  - `map_ghsl_pop()` method added to `GeometryBasedZonalViewGenerator`.  
  - Aggregates GHSL population rasters to user-defined zones.  
  - Supports `intersects` and `fractional` predicates (latter for 1000m resolution only).  
  - Returns population statistics (e.g., `sum`) with customizable column prefix.

### Changed

- **`MercatorTiles.from_points()`** now internally uses `get_quadkeys_from_points()` for better performance.

- **`map_points()` and `map_rasters()`** now return `Dict[zone_id, value]` to support direct usage with `add_variable_to_view()`.

- **Refactored `aggregate_polygons_to_zones()`**  
  - `area_weighted` deprecated in favor of `predicate`.  
  - Supports flexible predicates like `"within"`, `"fractional"` for spatial aggregation.  
  - `map_polygons()` updated to reflect this change.

- **Optional Admin Boundaries Configuration**  
  - `ADMIN_BOUNDARIES_DATA_DIR` is now optional.  
  - `AdminBoundaries.create()` only attempts to load if explicitly configured or path is provided.  
  - Improved documentation and fallback behavior for missing configs.

### Fixed

- **GHSL Downloader**  
  - ZIP files are now downloaded into a temporary cache directory using `requests.get()`.  
  - Avoids unnecessary writes and ensures cleanup.

- **`TifProcessor`**  
  - Removed polygon sampling warnings unless explicitly enabled.

### Deprecated

- `TifProcessor.tabular` → use `to_dataframe()` instead.  
- `TifProcessor.get_zoned_geodataframe()` → use `to_geodataframe()` instead.  
- `area_weighted` → use `predicate` in aggregation methods instead.

## [v0.6.4] - 2025-06-19

### Added

- **GigaSchoolProfileFetcher**  
  - New class to fetch and process school profile data from the Giga School Profile API  
  - Supports paginated fetching, filtering by country and school ID  
  - Includes methods to generate connectivity summary statistics by region, connection type, and source

- **GigaSchoolMeasurementsFetcher**  
  - New class to fetch and process daily real-time connectivity measurements from the Giga API  
  - Supports filtering by date range and school  
  - Includes performance summary generation (download/upload speeds, latency, quality flags)

- **AdminBoundaries.from_geoboundaries**  
  - New class method to download and process geoBoundaries data by country and admin level  
  - Automatically handles HDX dataset discovery, downloading, and fallback logic

- **HDXConfig.search_datasets**  
  - Static method to search HDX datasets without full handler initialization  
  - Supports query string, sort order, result count, HDX site selection, and custom user agent

### Fixed

- Typo in `MaxarImageDownloader` causing runtime error

### Documentation

- **Improved Configuration Guide** (`docs/user-guide/configuration.md`)  
  - Added comprehensive table of environment variables with defaults and descriptions  
  - Synced `.env_sample` and `config.py` with docs  
  - Example `.env` file and guidance on path overrides using `config.set_path`  
  - New section on `config.ensure_directories_exist` and troubleshooting tips  
  - Clearer handling of credentials and security notes  
  - Improved formatting and structure for clarity

## [v0.6.3] - 2025-06-16

### Added
- Major refactor of `HDX` module to align with unified `BaseHandler` architecture:
  - `HDXConfig`: fully aligned with `BaseHandlerConfig` structure.
  - Added flexible pattern matching for resource filtering.
  - Improved data unit resolution by country, geometry, and points.
  - Enhanced resource filtering with exact and regex options.
- `HDXDownloader` fully aligned with `BaseHandlerDownloader`:
  - Simplified sequential download logic.
  - Improved error handling, validation, and logging.
- `HDXReader` fully aligned with `BaseHandlerReader`:
  - Added `resolve_source_paths` and `load_all_resources` methods.
  - Simplified source handling for single and multiple files.
  - Cleaned up redundant and dataset-specific logic.
- Introduced `HDXHandler` as unified orchestration layer using factory methods.

- Refactor of `RelativeWealthIndex (RWI)` module:
  - Added new `RWIHandler` class aligned with `HDXHandler` and `BaseHandler`.
  - Simplified class names: `RWIDownloader` and `RWIReader`.
  - Enhanced configuration with `latest_only` flag to select newest resources automatically.
  - Simplified resource filtering and country resolution logic.
  - Improved code maintainability, type hints, and error handling.


- **New raster multi-band support in TifProcessor:**
  - Added new `multi` mode for handling multi-band raster datasets.
  - Automatic band name detection from raster metadata.
  - Added strict mode validation (`single`, `rgb`, `rgba`, `multi`).
  - Enhanced error handling for invalid modes and band counts.

### Fixed
- Fixed GHSL tiles loading behavior for correct coordinate system handling:
  - Moved `TILES_URL` formatting and tile loading to `validate_configuration`.
  - Ensures proper tile loading after CRS validation.

### Documentation
- Updated and standardized API references across documentation.
- Standardized handler method names and usage examples.
- Added building enrichment examples for POI processing.
- Updated installation instructions.

### Deprecated
- Deprecated direct imports from individual handler modules.

## [v0.6.2] - 2025-06-11

### Added
- New `ROOT_DATA_DIR` configuration option to set a base directory for all data tiers
  - Can be configured via environment variable `ROOT_DATA_DIR` or `.env` file
  - Defaults to current directory (`.`) if not specified
  - All tier data paths (bronze, silver, gold, views) are now constructed relative to this root directory
  - Example: Setting `ROOT_DATA_DIR=/data/gigaspatial` will store all data under `/data/gigaspatial/bronze`, `/data/gigaspatial/silver`, etc.

### Fixed
- Fixed URL formatting in GHSL tiles by using Enum value instead of Enum member
  - Ensures consistent URL formatting with numeric values (4326) instead of Enum names (WGS84)
  - Fixes URL formatting issue across different Python environments

- Refactored GHSL downloader to follow DataStore abstraction
  - Directory creation is now handled by DataStore implementation
  - Removed redundant directory creation logic from download_data_unit method
  - Improves separation of concerns and makes the code more maintainable

## [v0.6.1] - 2025-06-09

### Fixed

- Gracefully handle missing or invalid GeoRepo API key in `AdminBoundaries.create()`:
  - Wrapped `GeoRepoClient` initialization in a `try-except` block
  - Added fallback to GADM if GeoRepo client fails
  - Improved logging for better debugging and transparency

## [v0.6.0] - 2025-06-09

### Added

#### POI View Generator
- **`map_zonal_stats`**: New method for enriched spatial mapping with support for:
  - Raster point sampling (value at POI location)
  - Raster zonal statistics (with buffer zone)
  - Polygon aggregation (with optional area-weighted averaging)
- **Auto-generated POI IDs** in `_init_points_gdf` for consistent point tracking.
- **Support for area-weighted aggregation** for polygon-based statistics.

#### BaseHandler Orchestration Layer
- New abstract `BaseHandler` class providing unified lifecycle orchestration for config, downloader, and reader.
- High-level interface methods:
  - `ensure_data_available()`
  - `load_data()`
  - `download_and_load()`
  - `get_available_data_info()`
- Integrated factory pattern for safe and standardized component creation.
- Built-in context manager support for resource cleanup.
- Fully backwards compatible with existing handler architecture.

#### Handlers Updated to Use BaseHandler
- `GoogleOpenBuildingsHandler`
- `MicrosoftBuildingsHandler`
- `GHSLDataHandler`
  - All now inherit from `BaseHandler`, supporting standardized behavior and cleaner APIs.

---

### Changed

#### POI View Generator
- `map_built_s` and `map_smod` now internally use the new `map_zonal_stats` method.
- `tif_processors` renamed to `data` to support both raster and polygon inputs.
- Removed parameters:
  - `id_column` (now handled internally)
  - `area_column` (now automatically calculated)

#### Internals and Usability
- Improved error handling with clearer validation messages.
- Enhanced logging for better visibility during enrichment.
- More consistent use of coordinate column naming.
- Refined type hints and parameter documentation across key methods.

---

### Notes

- Removed legacy POI generator classes and redundant `poi.py` file.
- Simplified imports and removed unused handler dependencies.
- All POI generator methods now include updated docstrings, parameter explanations, and usage examples.
- Added docs on the new `BaseHandler` interface and handler refactors.

## [v0.5.0] - 2025-06-02

### Changed

- **Refactored data loading architecture**:
  - Introduced **dedicated reader classes** for major datasets (Microsoft Global Buildings, Google Open Buildings, GHSL), each inheriting from a new `BaseHandlerReader`.
  - Centralized **file existence checks** and **raster/tabular loading** methods in `BaseHandlerReader`.
  - Improved maintainability by encapsulating dataset-specific logic inside each reader class.

- **Modularized source resolution**:
  - Each reader now supports resolving data **by country, geometry, or individual points**, improving code reuse and flexibility.

- **Unified POI enrichment**:
  - Merged all POI generators (Google Open Buildings, Microsoft Global Buildings, GHSL Built Surface, GHSL SMOD) into a single `PoiViewGenerator` class.
  - Supports flexible inputs: list of `(lat, lon)` tuples, list of dicts, DataFrame, or GeoDataFrame.
  - Maintains consistent internal state via `points_gdf`, updated after each mapping.
  - Enables **chained enrichment** of POI data using multiple datasets.

- **Modernized internal data access**:
  - All data loading now uses dedicated **handler/reader classes**, improving consistency and long-term maintainability.

### Fixed

- **Full DataStore integration**:
  - Fixed `OpenCellID` and `HDX` handlers to fully support the `DataStore` abstraction.
  - All file reads, writes, and checks now use the configured `DataStore` (local or cloud).
  - Temporary files are only used during downloads; final data is always stored and accessed via the DataStore interface.

### Removed

- Removed deprecated POI generator classes and the now-obsolete poi submodule. All enrichment is handled through the unified `PoiViewGenerator`.

### Notes

- This release finalizes the architectural refactors started in `v0.5.0`.
- While marked stable, please report any issues or regressions from the new modular structure.

## [v0.5.0b1] - 2025-05-27

### Added
- **New Handlers**:
  - `hdx.py`: Handler for downloading and managing Humanitarian Data Exchange datasets.
  - `rwi.py`: Handler for the Relative Wealth Index dataset.
  - `opencellid.py`: Handler for OpenCellID tower locations.
  - `unicef_georepo.py`: Integration with UNICEF’s GeoRepo asset repository.
- **Zonal Generators**:
  - Introduced the `generators/zonal/` module to support spatial aggregations of various data types (points, polygons, rasters)
    to zonal geometries such as grid tiles or catchment areas.
- **New Geo-Processing Methods**:
  - Added methods to compute centroids of (Multi)Polygon geometries.
  - Added methods to calculate area of (Multi)Polygon geometries in square meters.

### Changed
- **Refactored**:
  - `config.py`: Added support for new environment variables (OpenCellID and UNICEF GeoRepo keys).
  - `geo.py`: Enhanced spatial join functions for improved performance and clarity.
  - `handlers/`: 
    - Minor robustness improvements in `google_open_buildings` and `microsoft_global_buildings`.
    - Added a new class method in `boundaries` for initializing admin boundaries from UNICEF GeoRepo.
  - `core/io/`: 
    - Added `list_directories` method to both ADLS and local storage backends.
- **Documentation & Project Structure**:
  - Updated `.env_sample` and `.gitignore` to align with new environment variables and data handling practices.

### Dependencies
- Updated `requirements.txt` and `setup.py` to reflect new dependencies and ensure compatibility.

### Notes
- This is a **pre-release** (`v0.5.0b1`) and is intended for testing and feedback.
- Some new modules, especially in `handlers` and `generators`, are experimental and may be refined in upcoming releases.

## [v0.4.1] - 2025-04-17

### Added
- **Documentation**:
	- Added **API Reference** documentation for all modules, classes, and functions.
	- Added a **Configuration Guide** to explain how to set up paths, API keys, and other.
- **TifProcessor**: added new to_dataframe method.
- **config**: added set_path method for dynamic path management.

### Changed
- **Documentation**:
	- Restructured the `docs/` directory to improve organization and navigation.
	- Updated the `index.md` for the **User Guide** to provide a clear overview of available documentation.
	- Updated **Examples** for downloading, processing, and storing geospatial data - more to come.
- **README**:
	- Updated the README with a clear description of the package’s purpose and key features.
	- Added a section on **View Generators** to explain spatial context enrichment and mapping to grid or POI locations.
	- Included a **Supported Datasets** section with an image of dataset provider logos.

### Fixed
- Handled errors when processing nodes, relations, and ways in **OSMLocationFetcher**.
- Made `admin1` and `admin1_id_giga` optional in GigaEntity instances for countries with no admin level 1 divisions.

## [v0.4.0] - 2025-04-01

### Added
- **POI View Generators**: Introduced a new module, generators, containing a base class for POI view generation.
- **Expanded POI Support**: Added new classes for generating POI views from:
	- **Google Open Buildings**
	- **Microsoft Global Buildings**
	- **GHSL Settlement Model**
	- **GHSL Built Surface**
- **New Reader**: Added read_gzipped_json_or_csv to handle compressed JSON/CSV files.

### Changed
- **ADLSDataStore Enhancements**: Updated methods to match LocalDataStore for improved consistency.
- **Geo Processing Updates**:
	- Improved convert_to_dataframe for more efficient data conversion.
	- Enhanced annotate_with_admin_regions to improve spatial joins.
- **New TifProcessor Methods**:
	- sample_by_polygons for polygon-based raster sampling.
	- sample_multiple_tifs_by_coordinates & sample_multiple_tifs_by_polygons to manage multi-raster sampling.
- **Fixed Global Config Handling**: Resolved issues with handling configurations inside classes.

## [v0.3.2] - 2025-03-21

### Added
- Added a method to efficiently assign unique IDs to features.

### Changed
- Enhanced logging for better debugging and clarity.

### Fixed
- Minor bug fix in config.py

## [0.3.1] - 2025-03-20

### Added
- Enhanced AdminBoundaries handler with improved error handling for cases where administrative level data is unavailable for a country.
- Added pyproject.toml and setup.py, enabling pip install support for the package.
- Introduced a new method annotate_with_admin_regions in geo.py to perform spatial joins between input points and administrative boundaries (levels 1 and 2), handling conflicts where points intersect multiple admin regions.

### Removed
- Removed the utils module containing logger.py and integrated LOG_FORMAT and get_logger into config.py for a more streamlined logging approach.

## [0.3.0] - 2025-03-18

### Added  
- Compression support in readers for improved efficiency  
- New GHSL data handler to manage GHSL dataset downloads  

### Fixed  
- Small fixes/improvements in Microsoft Buildings, Maxar, and Overture handlers  

## [v0.2.2] - 2025-03-12

- **Refactored Handlers**: Improved structure and performance of maxar_image.py, osm.py and overture.py to enhance geospatial data handling.

- **Documentation Improvements**:
	- Updated index.md, advanced.md, and use-cases.md for better clarity.
	- Added installation.md under docs/getting-started for setup guidance.
	- Refined API documentation in docs/api/index.md.

- **Configuration & Setup Enhancements**:
	•	Improved .gitignore to exclude unnecessary files.
	•	Updated mkdocs.yml for better documentation structuring.
- **Bug Fixes & Minor Optimizations**: Small fixes and improvements across the codebase for stability and maintainability.

## [v0.2.1] - 2025-02-28

### Added
- Introduced WorldPopDownloader feature to handlers
- Refactored TifProcessor class for better performance

### Fixed
- Minor bug fixes and performance improvements

## [v0.2.0] - 2025-02-24

### Added
- **New Handler**: MaxarImageDownloader for downloading Maxar images.

### Changed
- **Bug Fixes**: Various improvements and bug fixes.
- **Enhancements**: Minor optimizations in handlers.

## [v0.1.1] - 2025-02-24

### Added
- **Local Data Store**: Introduced a new local data store alongside ADLS to improve data storage and read/write functionality.
- **Boundaries Handler**: Added `boundaries.py`, a new handler that allows to read administrative boundaries from GADM.

### Changed
- **Handler Refactoring**: Refactored existing handlers to improve modularity and data handling.
- **Configuration Management**: Added `config.py` to manage paths, runtime settings, and environment variables.

### Removed
- **Administrative Schema**: Removed `administrative.py` since its functionality is now handled by the `boundaries` handler.
- **Globals Module**: Removed `globals.py` and replaced it with `config.py` for better configuration management.

## [v0.1.0] - 2025-02-07

### Added
- New data handlers: `google_open_buildings.py`, `microsoft_global_buildings.py`, `overture.py`, `mapbox_image.py`, `osm.py`
- Processing functions in `tif_processor.py`, `geo.py` and `transform.py`
- Grid generation modules: `h3_tiles.py`, `mercator_tiles.py`
- View managers: `grid_view.py` and `national_view.py`
- Schemas: `administrative.py`

### Changed
- Updated `requirements.txt` with new dependencies
- Improved logging and data storage mechanisms

### Removed
- Deprecated views: `h3_view.py`, `mercator_view.py`
