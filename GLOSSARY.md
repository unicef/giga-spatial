# GigaSpatial

GigaSpatial acquires published geospatial datasets, loads them for a source, and processes them. A generator maps a dataset onto points of interest or zones. That mapping is one use of the data, not the purpose of the library.

## Language

**Dataset**:
A named geospatial product the library can acquire, such as a population grid or a set of building footprints.
_Avoid_: source data, layer

**Source**:
The place a dataset is requested for, or an explicit list of its stored files. A place is a country, a geometry, points, or a frame.
_Avoid_: source data, layer, area of interest

**Data store**:
The place a handler keeps a dataset's files. It may be local or remote.
_Avoid_: database, client

**Client**:
A connection used to query a database, a warehouse, or a web API. A fetcher or a handler may use one; the client itself is not a dataset.
_Avoid_: data store, fetcher

**Handler**:
The persisted acquisition of a dataset: files kept in a data store and loaded for a source.
_Avoid_: fetcher, downloader

**Fetcher**:
The in-memory acquisition of a dataset: it returns the result and imposes no data-store layout. Publication as files or as a query does not decide this.
_Avoid_: handler

**Spatial network**:
Places as nodes with coordinates, joined by edges that carry a length or another weight. A road network is one kind; points joined to their nearest neighbours are another.
_Avoid_: graph, coordinate graph, graph engine

**Road network**:
The spatial network of a place's roads, with nodes where roads meet or end and edges along the roads between them. It is kept and processed after it is fetched; the fetcher only acquires it.
_Avoid_: road graph, street network, OSM graph

**Extract**:
An OpenStreetMap file covering one region, such as a country or one of its regions, as published by Geofabrik. A road network built from an extract covers the whole extract.
_Avoid_: dump, planet file, PBF

**Insertion**:
Adding points of interest to a spatial network as nodes, each joined to its nearest road by a connection edge, splitting the road where the connection meets it.
_Avoid_: merging, snapping, attaching, joining

**Connecting subnetwork**:
The part of a spatial network needed to join a set of points, reduced to those points and the places where the paths between them branch.
_Avoid_: cleaned graph, splitter graph

**Nearest-targets subnetwork**:
The part of a spatial network made up of a shortest path from each origin to each of its nearest targets. Each origin keeps its own paths, so the result may have separate parts. A connecting subnetwork instead joins its points at the smallest shared cost.
_Avoid_: connecting subnetwork, access network, service area

**Connection planner**:
Plans how to connect terminals, such as schools, to an existing network, such as fibre, along a spatial network at the smallest shared cost. The existing network counts as one root, so a terminal may connect directly or through other terminals.
_Avoid_: fibre planner, network optimiser, solver

**Connection plan**:
The result of a connection planner: the edges chosen, the connecting subnetwork they form, each terminal's status and the part of the existing network it reaches, and how far from the optimum the plan can be at most.
_Avoid_: solution, design, layout

**Bridge**:
A straight-line link offered by a connection planner between disconnected parts of a spatial network, such as a microwave hop across a gap with no roads.
_Avoid_: jump edge, shortcut, air link

**Root**:
A node of a spatial network that is already part of the existing network a connection planner connects terminals to, such as a fibre node. All roots count as one, already connected to each other. Not a source, which is the place a dataset is requested for.
_Avoid_: source, anchor, hub

**Origin**:
A place from which distances, routes, or links are measured in a spatial network, such as a school seeking a clinic or a fibre node. Not a source, which is the place a dataset is requested for.
_Avoid_: source, left, from-node

**Target**:
A candidate place that origins reach or link to in a spatial network, such as a clinic, a tower, or a fibre node.
_Avoid_: right, match, to-node

**Distance table**:
A long table of reachable origin-to-target pairs and the network distance between them, used as the cost input to accessibility and facility-location models.
_Avoid_: distance matrix, matches dataframe, cost matrix

**Edge speed**:
The speed assumed for travel along an edge of a spatial network, taken from a posted limit, a typical value for the type of road, or a walking or cycling pace. It is an assumption, not a measurement of traffic.
_Avoid_: speed limit (unless it is the posted one), observed speed, maxspeed (for the assumed speed)

**Travel time**:
The time to cover an edge or a route at its edge speeds, without traffic, turns, or waiting at signals.
_Avoid_: duration, drive time (for the general idea), cost

**Great-circle distance**:
The distance between two places along the Earth's surface, treating the Earth as a sphere. Contrasts with the distance along a spatial network, which follows its edges.
_Avoid_: haversine distance, straight-line distance, as the crow flies, Euclidean distance

**Elevation profile**:
A sampled sequence of terrain heights and cumulative distances along the path between two points.
_Avoid_: terrain slice, height profile, DEM transect

**Clutter**:
Above-ground land cover such as trees, hedgerows, and buildings that obstructs or scatters radio waves along a path.
_Avoid_: surface obstacles, ground cover (in RF contexts)

**Representative clutter height**:
The single effective height in meters assigned to a point on an elevation profile to represent local clutter in a propagation model.
_Avoid_: obstacle height, surface elevation, canopy height (when referring to the combined RF input)

**Global clutter stack**:
GigaSpatial's experimental three-layer clutter source (`GlobalStackClutterSource`, `clutter="global_stack"`) combining ESA WorldCover 2020, ETH Global Canopy Height 2020, and GHSL `GHS_BUILT_H_ANBH` 2018 with ITU-R P.1812 Table 2 fallbacks. Intended only for bare-earth terrain `h`, not on top of a surface model such as SRTM.
_Avoid_: default clutter stack, default clutter

**Line-of-sight analysis**:
Geometric and Fresnel-zone clearance assessment along an elevation profile between two antennas under median and sub-refractive atmospheric conditions.
_Avoid_: visibility check, viewshed

**Viewshed**:
The area around a single observer antenna with geometric or Fresnel-zone clearance over terrain, contrasting with point-to-point line-of-sight analysis.
_Avoid_: visibility map, RF coverage

**Link budget**:
End-to-end accounting of transmit power, antenna gains, feeder losses, propagation losses, and fade margin for a point-to-point radio link.
_Avoid_: RF calculation, signal check

**Image downloader**:
Saves imagery for places into a data store, from an API. The result is image files, not records, and there is no source to load.
_Avoid_: fetcher, handler

**Generator**:
An operation that maps datasets onto points of interest or zones.
_Avoid_: view

**View**:
A table of points of interest or zones keyed by their identifier column, with attributes from datasets attached and without geometry until exported as geospatial data. That attachment is enrichment.
_Avoid_: generator, a loaded dataset, a GeoDataFrame

**Enrichment**:
The attachment of dataset attributes to points of interest or zones. The result is a view.
_Avoid_: the name of the library, a dataset that has only been loaded

**`id_column`**:
The canonical identifier column that keys every row of a view (`poi_id` for points of interest, `zone_id` for zones) and aligns enriched dataset attributes back to their places.
_Avoid_: index, row number, raw source identifier column

**Point of interest**:
A location analysed in its own right, such as a school, clinic, or cell site. A view attaches dataset attributes to points of interest.
_Avoid_: site, location, feature, object

**Zone**:
A named area that dataset attributes are summarised into, such as an administrative boundary, a grid cell, or a raster pixel.
_Avoid_: area, region, polygon, layer

**Zonal aggregation**:
Summarising a dataset's values within each zone, for example a sum of population or a count of buildings. It is one kind of enrichment.
_Avoid_: zonal stats (for the general idea), spatial join

**Point sampling**:
Looking up a dataset's value directly at each point of interest (the raster pixel or polygon it sits on), without buffering it into a zone. A point on nodata or outside the dataset has no value. Contrasts with zonal aggregation.
_Avoid_: point join, pixel lookup, centroid within (for bare points)

**Nodata**:
A raster value that marks a pixel as having no data. Point sampling and zonal aggregation in a view treat it as missing, never as a value.
_Avoid_: fill value, null value, void (except for SRTM voids)

**Grid system**:
A scheme that divides geography into discrete cells used as zones, such as H3, S2, or Mercator tiles.
_Avoid_: tiling, index (on its own)

**Administrative boundary**:
A political or statistical boundary that defines a reporting unit, such as a country, region, or district. Used as a zone.
_Avoid_: admin area, shape, region

**Building footprint**:
The polygon outline of a building, as published in a dataset such as Google or Microsoft buildings.
_Avoid_: building polygon, structure


**Reader**:
A component that loads stored files of a given format from a data store into memory.
_Avoid_: loader, parser

**Processor**:
A component that transforms loaded data or performs a spatial operation on it.
_Avoid_: engine, transformer

**Data unit**:
The smallest piece of a dataset that is fetched as a whole, such as one tile, one country file, or one global file. Anything that changes which file is fetched is part of its identity.
_Avoid_: chunk, part, tile (unless it is one)

**Search key**:
What a request's area of interest resolves to when looking up data units: a country code, a resource filter, a geometry, or nothing for a dataset published as one global file. Not necessarily a geometry.
_Avoid_: search geometry, query

**Search geometry**:
The geometry of a request's area of interest, used to crop loaded data. Always a geometry, even when data units are looked up by country code or filter.
_Avoid_: search key, bounding box (unless it is one)

**Stored file**:
A file a handler has written in the data store, as opposed to the remote file it came from. One data unit may produce several stored files, for example when an archive is extracted.
_Avoid_: downloaded file, cache file

**Derived file**:
A raster file a processor wrote by merging, reprojecting, or clipping, as opposed to a stored file. It lasts until the processor that wrote it is cleaned up.
_Avoid_: temp file, intermediate file, merged file (unless it is one)

**Working file**:
The one raster file a processor reads: either a stored file or a derived file.
_Avoid_: active raster, raster source, temp file

**Workspace**:
The one folder an MCP server works in. It holds the user's input files and the artifacts made from them.
_Avoid_: project, data store (which keeps a dataset's files), session

**Artifact**:
A result an MCP tool saved in the workspace, with a summary that describes it without showing its rows. It is private when any of its inputs is the user's own file.
_Avoid_: output, handle, resource (for the result itself)

**Data manifest**:
The list of dataset files an MCP server may use, with each file's coverage, year, and licence.
_Avoid_: catalogue, index, registry

**Coverage**:
The area a dataset file has data for. Inside it, a missing value is a real gap; outside it, the file says nothing.
_Avoid_: extent, bounding box, bounds
