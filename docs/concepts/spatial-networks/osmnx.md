# SpatialNetwork and OSMnx

[OSMnx](https://osmnx.readthedocs.io/) downloads, models, analyzes, and plots street networks and other OpenStreetMap features. It returns networkx graphs. `SpatialNetwork` holds a network as two tables and is built for large networks and routing between many points.

The two work together. `OSMRoadsFetcher` downloads roads through OSMnx, `OSMRoadsHandler` follows OSMnx's network types and rules when it reads an extract, and a network converts to an OSMnx graph and back. This page helps you choose where to do each step.

## When to use SpatialNetwork

- **Whole countries and regions.** `OSMRoadsHandler` builds a road network from a Geofabrik `.osm.pbf` extract, with no Overpass queries (see [Whole countries](../../user-guide/road-networks.md#whole-countries)). OSMnx reads these files too, with `ox.graph.graph_from_pbf`; the [benchmarks](#benchmarks) compare the time and memory each needs.
- **Networks you reload often.** `save` writes Parquet files that geopandas, DuckDB, and QGIS also read, and `load` can read only the columns you need (see [Storage and interoperability](storage.md)).
- **Routing between many points.** One call gives the distances from many origins to many destinations, the nearest targets, or the counts within a distance (see [Algorithms](algorithms.md)).
- **Your own points on the roads.** `insert_points` splits each point's nearest road at the closest place and joins the point to it (see [Inserting points](inserting-points.md)).
- **Travel times on large networks.** `add_edge_speeds` and `add_edge_travel_times` work on the edge table directly (see [Travel times](algorithms.md#travel-times)).

## When to use OSMnx

- **A city or neighborhood by name.** `ox.graph_from_place("Piedmont, California, USA")` geocodes the place and fetches its current streets from Overpass. There are similar functions for an address, a point, a bounding box, and a polygon.
- **Street network measures.** OSMnx computes bearings, orientation entropy, circuity, intersection counts, and densities. `SpatialNetwork` has no methods for these.
- **Buildings, amenities, parks, and other features.** `ox.features_from_place` and its siblings return any tagged OpenStreetMap features as a GeoDataFrame.
- **Plots.** OSMnx draws street networks, routes, building footprints, figure-ground diagrams, and polar histograms of street orientation.
- **The networkx ecosystem.** An OSMnx graph is a networkx `MultiDiGraph`, so centrality, community detection, and everything else in networkx works on it without a conversion.
- **Other graph work.** OSMnx also merges the several nodes of a complex intersection into one (`ox.consolidate_intersections`), and adds node elevations and street grades.

For a study of one city's streets, OSMnx alone is often all you need. If you use it in published work, `ox.citation()` prints the paper to cite.

## Using both

`to_networkx()` gives a graph that OSMnx's functions accept, and `SpatialNetwork.from_networkx()` takes any OSMnx graph. This example builds Djibouti's roads from a 7 MB extract, measures and projects them with OSMnx, and converts the result back. It needs the `roads` extra (`pip install "giga-spatial[roads]"`), which installs OSMnx.

```python
import osmnx as ox

from gigaspatial import OSMRoadsHandler, SpatialNetwork

djibouti = OSMRoadsHandler().load_data("DJI")
G = djibouti.to_networkx()
print("Already simplified:", G.graph["simplified"])

stats = ox.stats.basic_stats(G)
print(f"{stats['intersection_count']:,} intersections, average circuity {stats['circuity_avg']:.3f}")

G_projected = ox.project_graph(G)
print("Projected to", G_projected.graph["crs"].to_string())

again = SpatialNetwork.from_networkx(G_projected)
print(again, again.crs)
```

```text
Already simplified: True
12,730 intersections, average circuity 1.110
Projected to EPSG:32638
SpatialNetwork(nodes=14,401, edges=41,302, directed=True, weight='length') EPSG:4326
```

`from_networkx` reads the graph's CRS and converts the coordinates back to EPSG:4326, which every `SpatialNetwork` uses. Edge lengths stay as they were, in meters.

To start in OSMnx instead, pass its graph straight in: `SpatialNetwork.from_networkx(ox.graph_from_place(...))`.

**Do not simplify twice.** Networks from `OSMRoadsHandler` and `OSMRoadsFetcher` are simplified by default. For these, `to_networkx()` sets `G.graph["simplified"] = True`, as OSMnx does on its own graphs, so `ox.simplify_graph(G)` raises `GraphSimplificationError`. To use OSMnx's simplification, load the network with `simplify=False` and export that. The flag records how the network was built: if you load with `simplify=False` and then call `simplify()` yourself, set `G.graph["simplified"] = True` after exporting.

**Joined text.** Where simplification joins roads with different values, OSMnx keeps a list, such as `["primary", "secondary"]`, and `SpatialNetwork` keeps the text `primary;secondary`. Code that looks for lists in an exported graph needs to split the text. [Reduction](reduction.md#simplifying-a-network) has all the rules, and the two cases where the simplified networks differ.

**Convert what you need.** The networkx graph is built on every call to `to_networkx()`, so keep it in a variable. For slow algorithms such as centrality, clip or reduce the network first.

## Benchmarks

These measurements cover the country-scale work `SpatialNetwork` was designed for. They do not cover city-scale Overpass fetches, street network measures, or plotting.

| Task | SpatialNetwork | OSMnx | Ratio of times |
|---|---|---|---|
| Build Djibouti, simplified | 0.64 s, 322 MB | 7.15 s, 1,400 MB | 11.1x |
| Build Rwanda, simplified | 8.41 s, 986 MB | 204.04 s, 9,863 MB | 24.3x |
| Build Senegal and Gambia, simplified | 16.36 s, 1,724 MB | 245.70 s, 10,733 MB | 15.0x |
| Reload Rwanda from disk | 0.66 s, from 49.2 MiB of Parquet | 14.65 s, from 211.2 MiB of GraphML | 22.3x |
| Shortest paths from 100 origins, Rwanda | 1.97 s | 58.54 s | 29.7x |
| Edge speeds, then travel times, Rwanda | 12.1 ms + 2.2 ms = 14.3 ms | 2.18 s + 3.39 s = 5.57 s | about 390x |

Memory in the build rows is resident set size (RSS).

The networks are nearly the same size, but not identical:

| Network | SpatialNetwork nodes / edges | OSMnx nodes / edges |
|---|---|---|
| Rwanda | 130,314 / 341,537 | 130,312 / 341,533 |
| Senegal and Gambia | 502,767 / 1,488,165 | 502,748 / 1,488,127 |

**Reading the results**

- **Reloading gives different objects.** OSMnx's 14.65 s ends with a networkx graph. If you need one too, `to_networkx()` adds 2.09 s, for a total of 2.75 s. The Parquet files are 4.3 times smaller than the GraphML.
- **The shortest paths agree.** Both found the same 12,620,800 finite distances, with a mean of 113,189.55 m.
- **The speeds ran on slightly different graphs.** OSMnx's Rwanda graph has 4 fewer edges, too few to matter for the time.

**Setup.** GigaSpatial at commit `ebd0f70` against OSMnx 2.2.0, on Linux 6.12 with an 8-vCPU Intel Xeon and 15.6 GiB of RAM. Python 3.13.5, networkx 3.7, pandas 3.1.2, numpy 2.5.5, geopandas 1.2.1, shapely 2.2.0, scipy 1.18.1, pyarrow 27.0.0, and osmium 4.4.0. The Geofabrik extracts are Djibouti (6.71 MiB), Rwanda (66.25 MiB), and Senegal and Gambia (100.75 MiB). Both libraries read the same `.osm.pbf` files directly, with `network_type="drive_service"` and `simplify=True`. The OSMnx call was `ox.graph.graph_from_pbf(pbf, network_type="drive_service", simplify=True, retain_all=True)`.

**Runs.** Every run used a fresh process. GigaSpatial's times are the median of 3 runs for builds, reloading, and routing, and the mean of 5 for speeds and travel times. OSMnx's are the median of 3 for the Djibouti build and a single run for everything else, so treat those as less certain.

Your times will depend on your machine and the date of the extract. [Performance and pitfalls](performance.md) lists what each `SpatialNetwork` operation costs on a laptop.
