# MCP tools load datasets from a manifest and refuse places it does not cover

The MCP server loads public datasets by explicit path, from a manifest that lists each file with its checksum, CRS, unit, year, coverage, licence, and attribution. It never asks a handler for a country. Before computing, a tool compares the request with the dataset's coverage and returns `out_of_coverage` if it falls outside.

`ensure_available=False` stops a handler from downloading missing files, but it does not stop all network use. With DNS blocked, `map_wp_pop`, `map_google_buildings`, `map_ms_buildings`, `map_buildings`, `H3ViewGenerator("RWA")`, and `SRTMManager` with a missing tile all still tried to connect. Loading a file by path does not: H3 grids from a geometry, raster statistics, building counts, road routing, and both radio models ran with the network blocked.

The coverage check is there because missing data can look like an answer. The building mappers fill 0 when they find no file, and `map_buildings` also does when it cannot read one. Both read the same as an area with no buildings.

The server never downloads. A separate command, `python -m gigaspatial.mcp fetch`, downloads a dataset for a country and adds it to the manifest. The user runs it before starting the server.

## Considered options

- **`ensure_available=False` as the offline switch.** Rejected on the test above. Making the handlers' lookups work offline is a useful change to the library, but the server does not depend on it.
- **An `--allow-downloads` option for the server.** Rejected: `list_catalog` shows only what the manifest has, so a model could not name a dataset to download. The server would also have two modes to test, and only one of them would be offline.
- **Downloading by default.** Rejected: a question about a country could start a download of hundreds of megabytes, and the server would reveal the area of interest to the data provider.
- **Returning a partial result with a warning.** Rejected: a model may leave the warning out of its answer. Partial coverage is an error, except for the narrow case under consequences.
- **Checking coverage with a bounding box.** Rejected: Rwanda's bounding box includes parts of its four neighbours.
- **Data files inside the wheel.** Rejected: they are far larger than the package and have their own licences and release dates.
- **Building centroids as GeoParquet.** Rejected: for Rwanda's 6.3 million buildings the file was 105 MB, against 80 MB for `.npz`, and took over 2 s to load, against 0.4 s. Supporting both would mean two ways to count and two script templates.
- **Building centroids as float32, like the handler's cache.** Rejected: the Rwanda file would be 30 MB, but rounding changed the count in 83 of Kigali's 971 cells at resolution 8.

## Consequences

- A prepared data bundle is a folder with a manifest, published apart from the package with checksums and an `ATTRIBUTION` file. Boundaries come from geoBoundaries, because GADM does not allow redistribution. Buildings are centroids, because no tool uses their outlines.
- Building centroids are one `.npz` file with a float64 array `coords` of shape `(N, 2)`, in longitude, latitude order. It is the only format for `kind="buildings"`. The file has no CRS of its own, so the manifest entry must say `EPSG:4326`. The tools read it with `allow_pickle=False` and check its shape, type, and coordinate range.
- The tools pass the coordinates to `GoogleMSBuildingsEngine`, which counts a centroid on an edge that two cells share in both. The engine is not a public import path under [ADR 0003](0003-public-import-paths.md), so an exported script counts with a GeoPandas spatial index of the centroids, which gives the same numbers. It does not call `map_points()`: `within` skips centroids on an edge, and `intersects` had not finished after 9 minutes for Rwanda.
- Boundary sources disagree near borders. Only 93.5% of the geoBoundaries ADM1 area of Rwanda lies inside its ADM0 file, so a bundle's coverage is the union of the two.
- A radius around a point near the edge of the coverage can reach past it. The tool returns the count it has with the warning `buffer_crosses_coverage`.
- Offline use rests on tests that run every tool with sockets blocked. Someone who needs a guarantee should also run the server where there is no network, such as a container started with networking off.
