# Road networks

`SpatialNetwork` holds nodes in EPSG:4326 and edges with lengths in metres. It is immutable: every edit returns a new network. Loading a saved network and running routing or planning needs only the core package. Building a network from OpenStreetMap needs `pip install "giga-spatial[roads]"`.

## Get a road network

| Source | Class | Suits |
| --- | --- | --- |
| Geofabrik extract (`.osm.pbf`) | `OSMRoadsHandler(data_store=store)` | Regions and whole countries; stored offline after the first run |
| Overpass API | `OSMRoadsFetcher(network_type="drive_service", buffer=2000)` | A city, district, or area around a group of points |
| Saved network folder | `SpatialNetwork.load("roads/kigali", data_store=store)` | Offline runs without `osmnx` or `osmium` |

```python
from gigaspatial import LocalDataStore, OSMRoadsHandler

store = LocalDataStore(base_path="data")
handler = OSMRoadsHandler(data_store=store)
roads = handler.load_data("RWA", network_type="drive_service")
roads.save("roads/rwanda", data_store=store)
```

For a small area without storing an extract, use `OSMRoadsFetcher(network_type="drive_service", buffer=2000).fetch(schools)`. If the main Overpass endpoint is down, set `OVERPASS_URL` before importing `gigaspatial`.

## Insert points and find nearest targets

This runs offline on a saved network folder in `data/roads/kigali`. Insert your points first, then add speeds and travel times.

```python
from gigaspatial import LocalDataStore, SpatialNetwork, read_dataset

store = LocalDataStore(base_path="data")
roads = SpatialNetwork.load("roads/kigali", data_store=store)
schools = read_dataset("schools.csv", data_store=store)
clinics = read_dataset("clinics.csv", data_store=store)

network, skipped_schools = roads.insert_points(
    schools,
    id_column="school_id",
    max_distance=2000,
    return_skipped=True,
)
network, skipped_clinics = network.insert_points(
    clinics,
    id_column="clinic_id",
    max_distance=2000,
    return_skipped=True,
)

inserted = set(network.node_index)
school_ids = [sid for sid in schools["school_id"] if sid in inserted]
clinic_ids = [cid for cid in clinics["clinic_id"] if cid in inserted]

timed = network.add_edge_speeds(fallback=30, connection_speed=5).add_edge_travel_times()
print(timed.metadata["speeds"]["counts"])

subnetwork, pairs = timed.nearest_targets_subnetwork(
    school_ids,
    clinic_ids,
    k=3,
    max_distance=900,
    weight="travel_time",
    return_pairs=True,
)
subnetwork.save("views/school_clinic_subnetwork", data_store=store)
```

- The returned pairs table has `origin`, `target`, and `distance` (in seconds here, because `weight="travel_time"`). Origins that reach no target within `max_distance` have no row in the pairs table but stay in the returned subnetwork as nodes.
- For only the nearest target table without the subnetwork, use `nearest_by_network(school_ids, clinic_ids, k=1, weight="travel_time")`.
- For route geometries and road lengths in metres along time-minimising routes, call `shortest_paths(..., pairwise=True, weight="travel_time", geometry=True)` on the returned subnetwork.

## Shared connection plans

`nearest_targets_subnetwork()` keeps each origin's own shortest paths, so every pair stays within `max_distance`. To join points at the smallest shared total length instead, such as laying fibre from existing nodes to schools, use `ConnectionPlanner` or `connecting_subnetwork()`.

```python
from gigaspatial import ConnectionPlanner, LocalDataStore, SpatialNetwork

store = LocalDataStore(base_path="data")
network = SpatialNetwork.load("roads/with_sites", data_store=store)
planner = ConnectionPlanner(network, school_ids, roots=fibre_ids, weight="length")
plan = planner.plan()
better = planner.improve(plan)
bound = planner.lower_bound(better)
print(better.cost, bound)
```

`ConnectionPlanner` ignores one-way restrictions and treats all `roots` as already connected to each other. Pass `bridge_cost` and `bridge_max_distance` to cross gaps between disconnected parts of the road network.

## Pitfalls

- Insert points before `add_edge_speeds()` and `add_edge_travel_times()`. Edges added later by `insert_points()`, `connect_points()`, or `connect_components()` have no `speed_kph` or `travel_time`, so routing by time raises `ValueError` until you run both methods again.
- Adding `travel_time` never changes the default weight (`length`). Pass `weight="travel_time"` to every routing call that should minimise time, and pass `max_distance` in seconds (15 minutes is 900).
- Travel times are free-flow and leave out traffic, turns, and signals. Most OpenStreetMap roads lack a `maxspeed` tag (87% of edges in central Kigali), so check `metadata["speeds"]["counts"]` before trusting travel times.
- Road networks are directed by default and follow one-way streets. Pass `directed=False` for walking or cables laid along roads, and pass `use_maxspeed=False` with `fallback` for a flat walking pace.
- `insert_points()` raises `ValueError` if point IDs repeat, clash with existing node IDs, or if the input table has columns named `x`, `y`, or `kind`. Drop rows with missing coordinates before inserting.
- Set `max_distance` on `nearest_targets_subnetwork()` and `reachable()` on large country networks so each origin's Dijkstra search stops early.
- `nearest_targets_subnetwork()` never picks an origin as its own target; `nearest_by_network()` does (at distance 0) if the same ID is in both sets.
- `SpatialNetwork.save()` writes `nodes.parquet`, `edges.parquet`, and `network.json` into a folder. Load only topology and lengths with `SpatialNetwork.load(path, columns=[])` when you do not need edge geometries or road tags.
