"""``SpatialNetwork.nearest_targets_subnetwork``, whose contract is ADR 0018."""

import numpy as np
import pandas as pd
import pytest

from gigaspatial.processing.network import SpatialNetwork


def network(edges, directed=False, nodes=None, **columns):
    """A network of ``(u, v, length)`` edges, with nodes in the order given or first used."""
    table = pd.DataFrame(edges, columns=["u", "v", "length"]).assign(**columns)
    ids = nodes or list(dict.fromkeys(n for u, v, _ in edges for n in (u, v)))
    places = pd.DataFrame({"x": 30.0 + 0.001 * np.arange(len(ids)), "y": [-1.95] * len(ids)}, index=ids)
    return SpatialNetwork(places, table, directed=directed)


def edge_list(net):
    return sorted(net.edges[["u", "v", "length"]].itertuples(index=False, name=None))


def pair_list(pairs):
    return list(pairs[["origin", "target", "distance"]].itertuples(index=False, name=None))


# ----- selection and paths


def test_every_selected_target_keeps_its_network_distance():
    # A Steiner tree over these would reach t2 through t1, at 110.
    net = network([("o", "t1", 100.0), ("o", "t2", 100.0), ("t1", "t2", 10.0)])
    sub = net.nearest_targets_subnetwork(["o"], ["t1", "t2"], k=2, max_distance=100)
    assert edge_list(sub) == [("o", "t1", 100.0), ("o", "t2", 100.0)]


def test_an_origin_is_not_its_own_target():
    net = network([("a", "b", 100.0), ("b", "c", 300.0)])
    _, pairs = net.nearest_targets_subnetwork(["a", "b"], ["a", "b", "c"], return_pairs=True)
    assert pair_list(pairs) == [("a", "b", 100.0), ("b", "a", 100.0)]


@pytest.mark.parametrize("given", [["t1", "t2", "t3"], ["t3", "t2", "t1"]])
def test_ties_go_to_the_first_node_whatever_k(given):
    net = network([("o", "t1", 100.0), ("o", "t2", 100.0), ("o", "t3", 100.0)])
    for k in (1, 2, 3):
        _, pairs = net.nearest_targets_subnetwork(["o"], given, k=k, return_pairs=True)
        assert pairs["target"].tolist() == ["t1", "t2", "t3"][:k]


def test_two_origins_share_a_target_and_its_edges():
    net = network([("o1", "m", 50.0), ("o2", "m", 60.0), ("m", "t", 100.0)])
    sub, pairs = net.nearest_targets_subnetwork(["o1", "o2", "o1"], ["t"], simplify=False, return_pairs=True)
    assert edge_list(sub) == [("m", "t", 100.0), ("o1", "m", 50.0), ("o2", "m", 60.0)]
    assert pair_list(pairs) == [("o1", "t", 150.0), ("o2", "t", 160.0)]


def test_max_distance_is_inclusive_and_unserved_origins_stay():
    net = network([("o1", "t1", 100.0), ("o2", "t2", 100.5)])
    sub, pairs = net.nearest_targets_subnetwork(["o1", "o2"], ["t1", "t2"], k=5, max_distance=100, return_pairs=True)
    assert pair_list(pairs) == [("o1", "t1", 100.0)]
    assert sorted(sub.node_index) == ["o1", "o2", "t1"]
    assert sub.degree()["o2"] == 0


def test_the_weight_ranks_targets_and_sets_the_limit():
    net = network([("o", "near", 10.0), ("o", "cheap", 900.0)], cost=[7.0, 2.0])
    _, pairs = net.nearest_targets_subnetwork(["o"], ["near", "cheap"], weight="cost", return_pairs=True)
    assert pair_list(pairs) == [("o", "cheap", 2.0)]
    _, pairs = net.nearest_targets_subnetwork(
        ["o"], ["near", "cheap"], k=2, max_distance=5, weight="cost", return_pairs=True
    )
    assert pair_list(pairs) == [("o", "cheap", 2.0)]


# ----- direction


def test_one_way_roads_count_unless_directed_is_false():
    # The only way from o to t against the one-way road is the 600 detour.
    net = network([("t", "o", 100.0), ("o", "m", 300.0), ("m", "t", 300.0)], directed=True)
    sub, pairs = net.nearest_targets_subnetwork(["o"], ["t"], return_pairs=True)
    assert sub.directed and pair_list(pairs) == [("o", "t", 600.0)]
    assert edge_list(sub) == [("o", "t", 600.0)]
    sub, pairs = net.nearest_targets_subnetwork(["o"], ["t"], directed=False, return_pairs=True)
    assert not sub.directed and pair_list(pairs) == [("o", "t", 100.0)]
    assert sub.nearest_by_network(["o"], ["t"])["distance"].tolist() == [100.0]


def test_a_two_way_road_is_one_edge_when_direction_is_ignored():
    net = network([("a", "b", 100.0), ("b", "a", 100.0)], directed=True)
    sub = net.nearest_targets_subnetwork(["a", "b"], ["a", "b"], directed=False)
    assert len(sub.edges) == 1
    assert len(net.nearest_targets_subnetwork(["a", "b"], ["a", "b"]).edges) == 2


# ----- contraction


def test_the_result_is_contracted_and_adds_up_the_weight():
    net = network([("o", "m", 50.0), ("m", "t", 70.0)], cost=[1.0, 2.0], surface=["paved", "gravel"])
    sub = net.nearest_targets_subnetwork(["o"], ["t"], weight="cost")
    assert sorted(sub.node_index) == ["o", "t"]
    assert sub.edges[["length", "cost"]].values.tolist() == [[120.0, 3.0]]
    whole = net.nearest_targets_subnetwork(["o"], ["t"], weight="cost", simplify=False)
    assert whole.edges["surface"].tolist() == ["paved", "gravel"]


@pytest.mark.parametrize("weight", ["length", "travel_time"])
def test_the_contracted_result_adds_up_travel_time(weight):
    net = network([("o", "m", 1000.0), ("m", "t", 1000.0)], speed_kph=[60.0, 30.0], travel_time=[60.0, 120.0])
    sub, pairs = net.nearest_targets_subnetwork(["o"], ["t"], weight=weight, return_pairs=True)
    assert sub.edges[["length", "travel_time"]].values.tolist() == [[2000.0, 180.0]]
    assert sub.edges["speed_kph"].tolist() == pytest.approx([40.0])
    assert pairs["distance"].tolist() == [{"length": 2000.0, "travel_time": 180.0}[weight]]


@pytest.mark.parametrize("kind", ["component_link", "bridge"])
def test_a_link_across_a_gap_stays_an_edge_of_its_kind(kind):
    net = network(
        [("o", "a", 100.0), ("a", "b", 500.0), ("b", "c", 10.0), ("c", "t", 100.0)],
        kind=["road", kind, "road", "road"],
    )
    sub = net.nearest_targets_subnetwork(["o"], ["t"])
    assert edge_list(sub) == [("a", "b", 500.0), ("b", "t", 110.0), ("o", "a", 100.0)]
    assert sub.edges.set_index("u")["kind"].to_dict() == {"o": "road", "a": kind, "b": "road"}
    assert len(net.simplify(keep=["o", "t"]).edges) == 1


# ----- k=None, and unusual inputs


def test_k_none_selects_every_target_within_the_limit():
    net = network([("o", "a", 100.0), ("a", "b", 100.0), ("b", "c", 100.0)])
    targets = ["a", "b", "c"]
    _, pairs = net.nearest_targets_subnetwork(["o"], targets, k=None, max_distance=200, return_pairs=True)
    assert pair_list(pairs) == [("o", "a", 100.0), ("o", "b", 200.0)]
    _, pairs = net.nearest_targets_subnetwork(["o"], targets, k=None, max_distance=np.inf, return_pairs=True)
    assert pairs["target"].tolist() == targets
    with pytest.raises(ValueError, match="k=None needs max_distance"):
        net.nearest_targets_subnetwork(["o"], targets, k=None)


@pytest.mark.parametrize(
    "options, message",
    [({"k": 0}, "k must"), ({"max_distance": -1}, "max_distance"), ({"max_distance": float("nan")}, "max_distance")],
)
def test_bad_limits_are_refused(options, message):
    net = network([("o", "t", 100.0)])
    with pytest.raises(ValueError, match=message):
        net.nearest_targets_subnetwork(["o"], ["t"], **options)


@pytest.mark.parametrize(
    "origins, targets, limit, nodes",
    [([], ["t"], None, []), (["o"], [], None, ["o"]), (["o"], ["t"], 50, ["o"]), ([], [], None, [])],
)
def test_nothing_selected(origins, targets, limit, nodes):
    net = network([("o", "t", 100.0)])
    for simplify in (True, False):
        sub, pairs = net.nearest_targets_subnetwork(
            origins, targets, max_distance=limit, simplify=simplify, return_pairs=True
        )
        assert list(sub.node_index) == nodes and len(sub.edges) == 0
        assert list(pairs.columns) == ["origin", "target", "distance"] and len(pairs) == 0


def test_unknown_ids_are_refused():
    net = network([("o", "t", 100.0)])
    for origins, targets in ((["x"], ["t"]), (["o"], ["x"])):
        with pytest.raises(KeyError):
            net.nearest_targets_subnetwork(origins, targets)


def test_parallel_roads_keep_the_key_of_the_one_used():
    net = network([("o", "t", 100.0), ("o", "t", 50.0)], key=[0, 1])
    sub = net.nearest_targets_subnetwork(["o"], ["t"], simplify=False)
    assert sub.edges[["key", "length"]].values.tolist() == [[1, 50.0]]


def test_a_zero_limit_and_an_unselected_target_on_the_way():
    # b ties with a at 0 and comes later in the nodes, but the path to a runs through it.
    net = network([("o", "b", 0.0), ("b", "a", 0.0), ("o", "c", 0.1)], nodes=["o", "a", "b", "c"])
    sub, pairs = net.nearest_targets_subnetwork(
        ["o"], ["a", "b", "c"], max_distance=0, simplify=False, return_pairs=True
    )
    assert pair_list(pairs) == [("o", "a", 0.0)]
    assert list(sub.node_index) == ["o", "a", "b"]


def test_inserted_points_and_split_nodes_stay():
    net = network([("o", "s", 1.0), ("s", "p", 1.0), ("p", "m", 1.0), ("m", "t", 1.0)])
    net = net.set_node_attribute("kind", {"s": "split", "p": "point"})
    assert set(net.nearest_targets_subnetwork(["o"], ["t"]).node_index) == {"o", "s", "p", "t"}


def test_mixed_ids_over_several_blocks_of_searches(monkeypatch):
    net = network([(1, "a", 10.0), (2, "a", 20.0), ("b", "a", 5.0), (3, "b", 1.0)])
    expected = [(1, "a", 10.0), (2, "a", 20.0), (3, "b", 1.0)]
    for chunk in (2**28, 1):
        monkeypatch.setattr("gigaspatial.processing.network.algorithms.CHUNK_BYTES", chunk)
        _, pairs = net.nearest_targets_subnetwork([1, 2, 3], ["a", "b"], max_distance=np.inf, return_pairs=True)
        assert pair_list(pairs) == expected


# ----- on real roads, against brute force


@pytest.mark.parametrize("directed", [None, False])
@pytest.mark.parametrize("k", [1, 3, None])
def test_kigali_matches_brute_force(kigali, directed, k):
    rng = np.random.default_rng(3)
    origins = list(rng.choice(kigali.node_index, 40, replace=False))
    targets = list(rng.choice(kigali.node_index, 60, replace=False)) + origins[:5]
    lengths = kigali.shortest_path_lengths(origins, list(dict.fromkeys(targets)), directed=directed)
    expected = {}
    for origin, row in lengths.iterrows():
        within = row.drop(origin, errors="ignore")
        expected[origin] = np.sort(within[within <= 1500].to_numpy())[:k].tolist()
    for simplify in (True, False):
        sub, pairs = kigali.nearest_targets_subnetwork(
            origins, targets, k, 1500, directed=directed, simplify=simplify, return_pairs=True
        )
        found = {o: d.tolist() for o, d in pairs.groupby("origin")["distance"]}
        assert found == {o: d for o, d in expected.items() if d}
        inside = sub.shortest_path_lengths(pairs["origin"], pairs["target"], pairwise=True)
        assert inside == pytest.approx(pairs["distance"].to_numpy())
        assert set(sub.node_index) >= set(origins) | set(pairs["target"])
        unselected = set(targets) - set(origins) - set(pairs["target"])
        assert not unselected & set(sub.node_index)
        SpatialNetwork(sub.nodes, sub.edges, directed=sub.directed, weight=sub.weight)
