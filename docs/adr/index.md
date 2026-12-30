# Design decisions

These records explain decisions that are hard to reverse or surprising without context: what was decided, why, and which alternatives were rejected. Read them before proposing to change one of these areas. A new decision gets the next number.

| Record | Decision |
| --- | --- |
| [0001](0001-search-key-and-search-geometry.md) | Handlers separate the search key, which finds the files to fetch, from the search geometry, which crops the loaded data. |
| [0002](0002-handler-base-in-the-api-reference.md) | The handler base is documented in the API reference, but it is not a stable API for other packages. |
| [0003](0003-public-import-paths.md) | Users import from the top level or a public subpackage, which load lazily. Every other module path is internal. |
| [0004](0004-columnar-spatial-network.md) | A spatial network is held as node and edge tables; networkx and pandana are exports, and edits return a new network. |
| [0005](0005-spatial-network-storage.md) | A saved spatial network is a folder with a nodes Parquet file, an edges GeoParquet file, and a JSON metadata file. |
| [0006](0006-osm-extract-storage.md) | OSM extracts are stored by date, and the network built from each is saved uncropped beside it; cropping happens at load. |
| [0007](0007-osm-extract-choice.md) | OSM extracts are chosen by polygon, with ISO codes only as a fast path and a curated list of multi-country extracts. |
| [0008](0008-connection-planning.md) | Connecting points to an existing network is a rooted Steiner tree with the existing network as one virtual root, solved by `ConnectionPlanner`. |
| [0009](0009-point-sets-and-distance-table.md) | Networks between two point sets are built with `from_point_sets`, tagged with `bipartite`, and queried as long cost tables with `distance_table`; `build_distance_graph` is deprecated. |
| [0010](0010-view-generator-base-and-contract.md) | Point-of-interest and zonal view generators share an internal `BaseViewGenerator` and a uniform `self.view` return and overwrite contract. |
| [0011](0011-fetcher-and-handler-by-artifact.md) | A handler persists files and loads them for a source. A fetcher returns its result in memory and imposes no data-store layout. |
| [0012](0012-tif-processor-working-file-and-derivations.md) | A `TifProcessor` reads one working file through one owner, copies non-local stored files locally once, and derives new processors; `to_crs` replaces `reproject_to`. |
| [0013](0013-raster-zones-on-zonal-view-generator.md) | Raster pixel zones are built via `ZonalViewGenerator.from_raster` in the raster's native CRS with stable `"r{row}_c{col}"` IDs in original raster coordinates. |
| [0014](0014-zonal-population-default-predicate.md) | Zonal population mappers (`map_wp_pop`, `map_ghsl_pop`) default to `"centroid_within"` and share raster `all_touched=True` masking for `"intersects"`. |
| [0015](0015-rf-link-analysis-architecture.md) | RF link analysis lives in lazy `processing.rf` with pure-NumPy ITU-R propagation, tri-state optional `itur` atmospheric flags, strict `LOSAnalyzerConfig`, and a decoupled `ConnectionPlanner` `bridge_filter`. |
| [0016](0016-rf-p1812-clutter-and-viewshed.md) | Phase 2b promotes pure-NumPy ITU-R P.1812-8 into `processing.rf` and `LinkBudgetAnalyzer`, adds a WorldCover 2020 + ETH + GHSL `ANBH` clutter stack with `>= 3 GHz` warnings, and keeps single-observer Fresnel viewsheds in pure NumPy under `processing.elevation`. |
| [0017](0017-shared-geodesy-and-earth-radii.md) | Geodesy helpers live in internal `processing.geodesy`; distances use osmnx's 6,371,009 m radius, ITU-R code keeps 6,371 km, and nearest neighbours use a KD-tree on 3D unit vectors. |
| [0018](0018-nearest-targets-subnetwork.md) | `SpatialNetwork.nearest_targets_subnetwork` returns the union of shortest paths from each origin to its `k` nearest targets within `max_distance`, not a Steiner tree, so each selected pair keeps its network distance. |
| [0019](0019-edge-speeds-and-travel-times.md) | `SpatialNetwork` computes `speed_kph` and `travel_time` itself, following osmnx's names and imputation order. `travel_time` always adds up like `length`, and the default weight stays `length`. |
| [0020](0020-mcp-server-task-tools.md) | The optional MCP server offers six task tools with `tools/list` at 2,000 tokens or fewer. It runs no code or SQL from the model. |
| [0021](0021-mcp-workspace-and-artifacts.md) | MCP tools write results to a workspace and return a summary with a `gigaspatial://artifacts/<id>` URI. Rows of a user's file never appear in a response. |
| [0022](0022-mcp-offline-data-manifest.md) | The MCP server is always offline: tools load datasets by path from a manifest and refuse requests outside their coverage. A separate `fetch` command downloads data. |
| [0023](0023-mcp-exported-python.md) | Each MCP artifact has a Python script made by a template from the same typed step that the tool ran. |
| [0024](0024-packaged-agent-skill.md) | One agent skill ships inside the package at `gigaspatial/skills/`, so it matches the installed version. |
| [0025](0025-mcp-boundary-selection.md) | `build_h3_view` can count inside one boundary of a dataset, selected by exact name or ID. Errors may contain cleaned names and IDs of public boundaries, which amends 0021. |

For the longer spatial networks and OSM roads write-up, see [Spatial networks and OSM roads: design and algorithms](../design/spatial-networks-decisions.md).
