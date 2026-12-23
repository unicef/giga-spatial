# Spatial networks

A `SpatialNetwork` holds places as nodes with coordinates, joined by edges with a length in meters or another weight. A road network from [`OSMRoadsFetcher`](fetchers.md#openstreetmap) is one kind. The network is two tables, and every edit returns a new network. The [road networks guide](../user-guide/road-networks.md) shows a full workflow.

```python
from gigaspatial import SpatialNetwork, OSMRoadsFetcher
```

`to_pandana` and `backend="pandana"` need `pip install "giga-spatial[pandana]"`. Why the network is held as tables, and how a saved network is laid out, are in [ADR 0004](../adr/0004-columnar-spatial-network.md) and [ADR 0005](../adr/0005-spatial-network-storage.md).

The methods below are in this order: building, saving, and converting; reading the tables; editing; inserting points; edge speeds and travel times; algorithms; and reducing.

::: gigaspatial.processing.network.core.SpatialNetwork
    options:
      show_source: false
      inherited_members: true
      members:
        - from_networkx
        - from_points
        - from_point_sets
        - load
        - save
        - to_networkx
        - to_pandana
        - nodes
        - edges
        - nodes_gdf
        - edges_gdf
        - to_geodataframes
        - node_coordinates
        - node_index
        - degree
        - bounds
        - total_length
        - info
        - nearest_nodes
        - filter_nodes
        - remove_nodes
        - set_node_attribute
        - update_nodes
        - add_nodes
        - filter_edges
        - remove_edges
        - set_edge_attribute
        - update_edges
        - add_weighted_edges
        - clip
        - drop_geometry
        - to_undirected
        - concat
        - insert_points
        - connect_points
        - add_edge_speeds
        - add_edge_travel_times
        - adjacency
        - shortest_path_lengths
        - shortest_paths
        - reachable
        - nearest_by_network
        - count_within
        - distance_table
        - connected_components
        - largest_component
        - connect_components
        - minimum_spanning_tree
        - simplify
        - connecting_subnetwork
        - nearest_targets_subnetwork

## Connection planning

`ConnectionPlanner` plans how to connect terminals, such as schools, to roots, such as fibre nodes, along a network at the smallest shared cost, and returns a `ConnectionPlan`. Why it is a rooted Steiner tree and a separate object is in [ADR 0008](../adr/0008-connection-planning.md).

When `bridge_cost` is set, pass a `bridge_filter` callable to filter candidate straight-line bridges between disconnected components before planning while keeping `gigaspatial.processing.network` decoupled from elevation and RF packages ([ADR 0015](../adr/0015-rf-link-analysis-architecture.md)). Both [`LOSAnalyzer.as_bridge_filter`](processing.md#elevation-and-line-of-sight-analysis) and [`LinkBudgetAnalyzer.as_bridge_filter`](rf.md#link-budget-analyzer) build compatible filters.

```python
from gigaspatial import ConnectionPlanner
from gigaspatial.processing.elevation import LOSAnalyzer

los = LOSAnalyzer(srtm_directory="/data/srtm")
plan = ConnectionPlanner(
    network,
    school_ids,
    roots=fibre_ids,
    weight="cost",
    bridge_cost=10.0,
    bridge_filter=los.as_bridge_filter(tx_height_m=20.0, rx_height_m=20.0, frequency_mhz=5800.0),
).plan()
```

::: gigaspatial.processing.network.planning.ConnectionPlanner
    options:
      show_source: false
      members:
        - plan

::: gigaspatial.processing.network.planning.ConnectionPlan
    options:
      show_source: false
