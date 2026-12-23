## Run of 23 December 2026

Apple M1 Pro, 8 CPUs, 16 GiB, macOS 15.8; Python 3.14.6, numpy 2.5.2, pandas 3.0.3, scipy 1.18.0, shapely 2.1.2, pyosmium 4.3.2. Geofabrik's Rwanda extract `rwanda-261222.osm.pbf` (67 MiB). The network keeps every connected part, so it is larger than `G_large` in the other results, which also comes from an older extract.

### Edge speeds and travel times, simplified Rwanda (130,631 nodes, 342,244 edges), mean of 10

- built by build_road_network(network_type='drive_service', simplify=True) in 6.7 s; OSM data of 2026-12-22T21:21:12Z
- 4,324 edges have a maxspeed (1.3%), with 20 distinct values; 41 distinct highway values

| operation | s |
|---|---|
| add_edge_speeds() | 0.0080 |
| add_edge_speeds(fallback=4.5, use_maxspeed=False) | 0.0066 |
| add_edge_travel_times() | 0.0023 |

- edges by rule after add_edge_speeds(): maxspeed 4,324, hwy_speeds 0, type_mean 337,657, fallback 0, overall_mean 263, connection_speed 0
