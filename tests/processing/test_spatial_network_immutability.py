import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from shapely.geometry import LineString, Point

from gigaspatial.processing.network import ConnectionPlanner, SpatialNetwork


def _cow_enabled() -> bool:
    return int(pd.__version__.split(".")[0]) >= 3 or bool(pd.options.mode.copy_on_write)


def _sample_tables():
    nodes = pd.DataFrame(
        {
            "x": [30.0, 30.001, 30.002],
            "y": [-1.95, -1.95, -1.95],
            "kind": pd.Categorical(["road", "road", "road"], categories=["road", "point", "split"]),
            "pop": [10.0, 20.0, 30.0],
        },
        index=pd.Index([1, 2, 3], name="node_id"),
    )
    edges = pd.DataFrame(
        {
            "u": [1, 2],
            "v": [2, 3],
            "length": [100.0, 200.0],
            "cost": [10.0, 20.0],
            "kind": pd.Categorical(["road", "road"], categories=["road", "added"]),
            "lanes": [2, 4],
            "geometry": [
                LineString([(30.0, -1.95), (30.001, -1.95)]),
                LineString([(30.001, -1.95), (30.002, -1.95)]),
            ],
        }
    )
    return nodes, edges


def test_editing_caller_frames_after_construction_leaves_network_and_caches_unchanged():
    nodes, edges = _sample_tables()
    net = SpatialNetwork(nodes, edges, weight="cost")

    orig_nodes = net.nodes.copy(deep=True)
    orig_edges = net.edges.copy(deep=True)
    orig_lengths = net.shortest_path_lengths([1, 2], [2, 3]).copy(deep=True)
    orig_nearest = net.nearest_nodes([(-1.95, 30.0)]).copy(deep=True)
    orig_bounds = net.bounds
    orig_coords = net.node_coordinates().copy()

    nodes.loc[1, "x"] = 99.0
    nodes.loc[1, "y"] = 88.0
    nodes.loc[1, "pop"] = -999.0
    nodes.loc[1, "kind"] = "point"
    nodes.index = nodes.index.rename("mutated")

    edges.loc[0, "u"] = 3
    edges.loc[0, "v"] = 1
    edges.loc[0, "length"] = 9999.0
    edges.loc[0, "cost"] = 0.0
    edges.loc[0, "lanes"] = 99
    edges.loc[0, "kind"] = "added"

    pd.testing.assert_frame_equal(net.nodes, orig_nodes)
    pd.testing.assert_frame_equal(net.edges, orig_edges)
    np.testing.assert_array_equal(net.node_coordinates(), orig_coords)
    assert net.bounds == orig_bounds
    pd.testing.assert_frame_equal(net.shortest_path_lengths([1, 2], [2, 3]), orig_lengths)
    pd.testing.assert_series_equal(net.nearest_nodes([(-1.95, 30.0)]), orig_nearest)

    # Minimal table without extra columns (where x/y/u/v still share buffers on pandas 3)
    min_nodes = pd.DataFrame({"x": [30.0, 30.001], "y": [-1.95, -1.95]}, index=[1, 2])
    min_edges = pd.DataFrame({"u": [1], "v": [2], "length": [111.0]})
    min_net = SpatialNetwork(min_nodes, min_edges)
    min_nodes.loc[1, "x"] = 0.0
    min_edges.loc[0, "u"] = 2
    assert min_net.nodes.loc[1, "x"] == 30.0
    assert min_net.edges.loc[0, "u"] == 1

    # GeoDataFrame inputs
    nodes_gdf = gpd.GeoDataFrame(
        {"pop": [1.0, 2.0]},
        index=pd.Index([1, 2], name="node_id"),
        geometry=[Point(30.0, -1.95), Point(30.001, -1.95)],
        crs="EPSG:4326",
    )
    edges_gdf = gpd.GeoDataFrame(
        {"u": [1], "v": [2], "cost": [5.0]},
        geometry=[LineString([(30.0, -1.95), (30.001, -1.95)])],
        crs="EPSG:4326",
    )
    g_net = SpatialNetwork(nodes_gdf, edges_gdf, weight="cost")
    nodes_gdf.loc[1, "pop"] = 999.0
    edges_gdf.loc[0, "u"] = 2
    edges_gdf.loc[0, "cost"] = 0.0
    assert g_net.nodes.loc[1, "pop"] == 1.0
    assert g_net.edges.loc[0, "u"] == 1
    assert g_net.edges.loc[0, "cost"] == 5.0


def test_mutating_array_passed_to_set_attributes_leaves_network_unchanged():
    nodes, edges = _sample_tables()
    net = SpatialNetwork(nodes, edges)

    node_scores = np.array([1.0, 2.0, 3.0])
    edge_costs = np.array([5.0, 6.0])
    updated = net.set_node_attribute("score", node_scores).set_edge_attribute("cost", edge_costs)
    orig_lengths = updated.shortest_path_lengths([1], [3], weight="cost").copy(deep=True)

    node_scores[0] = -999.0
    edge_costs[0] = 0.0

    assert updated.nodes["score"].tolist() == [1.0, 2.0, 3.0]
    assert updated.edges["cost"].tolist() == [5.0, 6.0]
    pd.testing.assert_frame_equal(updated.shortest_path_lengths([1], [3], weight="cost"), orig_lengths)


def test_adjacency_is_read_only_and_rebinding_does_not_affect_cache():
    nodes, edges = _sample_tables()
    net = SpatialNetwork(nodes, edges)
    orig_lengths = net.shortest_path_lengths([1], [3]).copy(deep=True)

    for directed in (True, False):
        adj = net.adjacency(directed=directed)
        with pytest.raises(ValueError, match="read-only"):
            adj.data[:] = 0
        with pytest.raises(ValueError, match="read-only"):
            adj.indices[:] = 0
        with pytest.raises(ValueError, match="read-only"):
            adj.indptr[:] = 0

    adj = net.adjacency()
    adj.data = np.zeros_like(adj.data)
    assert net.adjacency().data.sum() > 0
    pd.testing.assert_frame_equal(net.shortest_path_lengths([1], [3]), orig_lengths)

    writable = net.adjacency().copy()
    writable.data[:] = 0
    assert writable.data.sum() == 0
    assert net.adjacency().data.sum() > 0


def test_read_only_adjacency_works_with_algorithms_and_connection_planner(kigali):
    _ = kigali.adjacency()
    _ = kigali.adjacency(directed=False)

    ids = list(kigali.node_index[:5])
    targets = list(kigali.node_index[5:10])
    assert kigali.shortest_path_lengths(ids, targets).shape == (5, 5)
    assert len(kigali.shortest_paths(ids, targets)) == 5
    assert len(kigali.reachable(ids[:2], 500.0)) > 0
    assert len(kigali.nearest_by_network(ids, targets, k=1)) == 5
    assert len(kigali.nearest_by_network(ids, targets, k=2)) > 0
    assert len(kigali.count_within(ids, targets, 500.0)) == 5
    assert len(kigali.distance_table(ids, targets)) > 0
    assert kigali.connected_components(strong=False).nunique() >= 1
    assert kigali.connected_components(strong=True).nunique() >= 1
    assert len(kigali.minimum_spanning_tree()) == len(kigali)
    _ = kigali.connect_components()

    planner = ConnectionPlanner(kigali, targets, roots=ids[:2])
    for method in ("shortest_path", "steiner", "nearest_root", "all_pairs"):
        plan = planner.plan(method)
        assert plan.cost >= 0
    improved = planner.improve(planner.plan("shortest_path"))
    assert planner.lower_bound(improved) <= improved.cost + 1e-6

    bridged = ConnectionPlanner(kigali, targets, roots=ids[:2], bridge_cost=10.0)
    assert bridged.plan("shortest_path").cost >= 0


def test_nodes_gdf_and_edges_gdf_column_edits_do_not_persist():
    nodes, edges = _sample_tables()
    net = SpatialNetwork(nodes, edges, weight="cost")

    ngdf = net.nodes_gdf
    egdf = net.edges_gdf
    ngdf["extra"] = 1
    egdf["extra"] = 1
    ngdf.drop(columns="kind", inplace=True)
    egdf.drop(columns="kind", inplace=True)

    assert "extra" not in net.nodes_gdf.columns and "kind" in net.nodes_gdf.columns
    assert "extra" not in net.edges_gdf.columns and "kind" in net.edges_gdf.columns
    to_n, to_e = net.to_geodataframes()
    assert "extra" not in to_n.columns and "kind" in to_n.columns
    assert "extra" not in to_e.columns and "kind" in to_e.columns


def test_nodes_gdf_and_edges_gdf_value_and_geometry_edits_do_not_reach_core_tables(kigali):
    nodes, edges = _sample_tables()
    edges["osmid"] = pd.Series([[10, 11], [12]], dtype=pd.ArrowDtype(pa.list_(pa.int64())))
    net = SpatialNetwork(nodes, edges, weight="cost")
    plain = net.drop_geometry()

    orig_nodes = net.nodes.copy(deep=True)
    orig_edges = net.edges.copy(deep=True)
    orig_total = net.total_length()
    orig_coords = net.node_coordinates().copy()

    ngdf = net.nodes_gdf
    egdf = net.edges_gdf
    orig_node_geom = ngdf.loc[1, "geometry"]
    orig_edge_geom = egdf.loc[0, "geometry"]

    ngdf.loc[1, "x"] = 99.0
    ngdf.loc[1, "pop"] = -999.0
    ngdf.loc[1, "kind"] = "point"
    ngdf.iloc[0, ngdf.columns.get_loc("geometry")] = Point(0.0, 0.0)

    egdf.loc[0, "length"] = 0.0
    egdf.loc[0, "cost"] = 0.0
    egdf.loc[0, "kind"] = "added"
    egdf.loc[0:0, "osmid"] = pd.Series([[999]], index=[0], dtype=egdf["osmid"].dtype)
    egdf.iloc[0, egdf.columns.get_loc("geometry")] = LineString([(0.0, 0.0), (1.0, 1.0)])

    # Core tables and derived computations are never mutated on any pandas version.
    pd.testing.assert_frame_equal(net.nodes, orig_nodes)
    pd.testing.assert_frame_equal(net.edges, orig_edges)
    np.testing.assert_array_equal(net.node_coordinates(), orig_coords)
    assert net.total_length() == orig_total

    # Edges without geometry also keep _edges untouched.
    plain_edges_orig = plain.edges.copy(deep=True)
    plain_egdf = plain.edges_gdf
    plain_egdf.loc[0, "length"] = 0.0
    plain_egdf.iloc[0, plain_egdf.columns.get_loc("geometry")] = LineString([(0.0, 0.0), (1.0, 1.0)])
    pd.testing.assert_frame_equal(plain.edges, plain_edges_orig)

    # Real-world fixture copy with categorical and Arrow list columns (osmid)
    local_kigali = SpatialNetwork(kigali.nodes, kigali.edges)
    kigali_edges_orig = local_kigali.edges.copy(deep=True)
    k_egdf = local_kigali.edges_gdf
    k_egdf.loc[0, "length"] = 0.0
    k_egdf.loc[0, "highway"] = k_egdf["highway"].cat.categories[0]
    pd.testing.assert_frame_equal(local_kigali.edges, kigali_edges_orig)

    if _cow_enabled():
        assert net.nodes_gdf.loc[1, "x"] == 30.0
        assert net.nodes_gdf.loc[1, "geometry"] == orig_node_geom
        assert net.edges_gdf.loc[0, "length"] == 100.0
        assert net.edges_gdf.loc[0, "geometry"] == orig_edge_geom
        to_n, to_e = net.to_geodataframes()
        assert to_n.loc[1, "x"] == 30.0
        assert to_e.loc[0, "length"] == 100.0


def test_metadata_nested_edits_are_isolated_across_boundaries():
    nodes, edges = _sample_tables()
    caller_meta = {"nested": {"a": [1, 2]}}
    net = SpatialNetwork(nodes, edges, metadata=caller_meta)

    caller_meta["nested"]["a"].append(3)
    assert net.metadata == {"nested": {"a": [1, 2]}}

    exposed = net.metadata
    exposed["nested"]["a"].append(4)
    assert net.metadata == {"nested": {"a": [1, 2]}}

    derived = net.set_node_attribute("tag", 1)
    derived_meta = derived.metadata
    derived_meta["nested"]["a"].append(5)
    assert net.metadata == {"nested": {"a": [1, 2]}}
    assert derived.metadata == {"nested": {"a": [1, 2]}}

    other_nodes = nodes.loc[[2, 3]]
    other_edges = edges.iloc[[1]]
    net2 = SpatialNetwork(other_nodes, other_edges, metadata={"nested": {"b": [10]}})
    combined = SpatialNetwork.concat([net, net2])
    parts_meta = combined.metadata
    parts_meta["parts"][0]["nested"]["a"].append(6)
    parts_meta["parts"][1]["nested"]["b"].append(20)
    assert net.metadata == {"nested": {"a": [1, 2]}}
    assert net2.metadata == {"nested": {"b": [10]}}
    assert combined.metadata == {"parts": [{"nested": {"a": [1, 2]}}, {"nested": {"b": [10]}}]}

    # Concat with identical metadata also stays isolated
    same = SpatialNetwork.concat([net, net])
    same_meta = same.metadata
    same_meta["nested"]["a"].append(7)
    assert net.metadata == {"nested": {"a": [1, 2]}}
    assert same.metadata == {"nested": {"a": [1, 2]}}

    G = net.to_networkx()
    G.graph["nested"]["a"].append(8)
    assert net.metadata == {"nested": {"a": [1, 2]}}

    info = net.info()
    info["metadata"]["nested"]["a"].append(9)
    assert net.metadata == {"nested": {"a": [1, 2]}}


def test_renaming_node_index_does_not_rename_network_index():
    nodes, edges = _sample_tables()
    net = SpatialNetwork(nodes, edges)

    idx = net.node_index
    idx.name = "renamed"

    assert net.node_index is not idx
    assert net.node_index.name == "node_id"
    assert net.nodes.index.name == "node_id"
    assert net.node_index.get_indexer(net.node_index[:2]).tolist() == [0, 1]


def test_nodes_and_edges_column_edits_are_isolated_from_network_and_parent():
    nodes, edges = _sample_tables()
    parent = SpatialNetwork(nodes, edges, weight="cost")
    child = parent.set_node_attribute("tag", 1)

    for net in (parent, child):
        n = net.nodes
        e = net.edges
        n["extra"] = 1
        e["extra"] = 1
        n.drop(columns="kind", inplace=True)
        e.drop(columns="kind", inplace=True)

    for net in (parent, child):
        assert "extra" not in net.nodes.columns and "kind" in net.nodes.columns
        assert "extra" not in net.edges.columns and "kind" in net.edges.columns


def test_nodes_and_edges_value_writes_respect_pandas_cow_mode():
    """Value writes through nodes/edges are isolated under pandas CoW; on pandas 2 without CoW,
    shallow sharing is documented as unsupported for in-place cell writes while column edits
    and GeoDataFrame cell writes remain isolated from core tables."""
    nodes, edges = _sample_tables()
    parent = SpatialNetwork(nodes, edges, weight="cost")
    child = parent.set_node_attribute("tag", 1)

    if _cow_enabled():
        n = child.nodes
        e = child.edges
        n.loc[1, "pop"] = -999.0
        n.iloc[0, n.columns.get_loc("x")] = 0.0
        e.loc[0, "cost"] = 0.0
        e.iloc[0, e.columns.get_loc("length")] = 0.0

        assert parent.nodes.loc[1, "pop"] == 10.0
        assert child.nodes.loc[1, "pop"] == 10.0
        assert parent.nodes.loc[1, "x"] == 30.0
        assert child.nodes.loc[1, "x"] == 30.0
        assert parent.edges.loc[0, "cost"] == 10.0
        assert child.edges.loc[0, "cost"] == 10.0
        assert parent.edges.loc[0, "length"] == 100.0
        assert child.edges.loc[0, "length"] == 100.0
    else:
        assert not pd.options.mode.copy_on_write
        ngdf = child.nodes_gdf
        egdf = child.edges_gdf
        ngdf.loc[1, "pop"] = -999.0
        egdf.loc[0, "cost"] = 0.0
        assert parent.nodes.loc[1, "pop"] == 10.0
        assert child.nodes.loc[1, "pop"] == 10.0
        assert parent.edges.loc[0, "cost"] == 10.0
        assert child.edges.loc[0, "cost"] == 10.0
