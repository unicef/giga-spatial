import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.handlers.osm.pbf import (
    IN_MEMORY_INDEX_MAX_BYTES,
    NETWORK_FILTERS,
    build_road_network,
    node_index_for,
    simplify_road_network,
    way_filter,
)
from gigaspatial.handlers.osm.roads import OSMRoadsHandler, OSMRoadsReadOptions, _local_file
from gigaspatial.processing.network import SpatialNetwork

osmium = pytest.importorskip("osmium")

DATA = Path(__file__).resolve().parents[2] / "data" / "osm_roads"
KIGALI = DATA / "kigali.osm.pbf"
RECORDED = ["drive_service-raw", "drive_service-simplified", "drive-simplified", "walk-simplified", "all-simplified"]


# ----- the same network as osmnx


@pytest.mark.parametrize("name", RECORDED)
def test_kigali_matches_osmnx(name, same_network):
    network_type, variant = name.rsplit("-", 1)
    ours = build_road_network(KIGALI, network_type=network_type, simplify=variant == "simplified")
    theirs = SpatialNetwork.load(DATA / "kigali_osmnx" / name)
    same_network(ours, theirs, exact_lengths=variant == "raw")


def test_filters_are_osmnx_filters():
    # Drift alarm: a failure here means osmnx changed its network filters, so
    # NETWORK_FILTERS and BUILD_VERSION in pbf.py must be updated to match.
    _overpass = pytest.importorskip("osmnx._overpass")
    for network_type, excluded in NETWORK_FILTERS.items():
        text = _overpass._get_network_filter(network_type)
        assert text.startswith('["highway"]')
        assert re.findall(r'\["([^"]+)"!~"([^"]*)"\]', text) == list(excluded), network_type
        assert re.sub(r'\["[^"]+"!~"[^"]*"\]', "", text) == '["highway"]'


def test_way_filter_rules():
    def passes(network_type, **tags):
        return way_filter(network_type)[0](tags.get)

    assert passes("drive_service", highway="service", service="driveway")
    assert not passes("drive", highway="service")
    assert not passes("drive_service", highway="service", service="parking_aisle")
    assert not passes("walk", highway="motorway")  # unanchored, as in Overpass
    assert passes("walk", highway="footway") and not passes("drive", highway="footway")
    assert not passes("drive", highway="residential", access="private")
    assert passes("all", highway="residential", access="private")
    assert not passes("all", highway="pedestrian", area="yes")
    assert passes("bike", highway="cycleway") and not passes("bike", highway="cycleway", bicycle="no")
    for network_type in NETWORK_FILTERS:
        assert not passes(network_type, highway="rest_area"), network_type
        assert not passes(network_type, highway="services"), network_type
        assert passes(network_type, highway="residential"), network_type
    with pytest.raises(ValueError, match="Unknown network_type"):
        way_filter("boat")


def test_tags_filter():
    passes, keys = way_filter(tags={"highway": ["primary", "secondary"], "oneway": None})
    assert keys == ("highway", "oneway")
    assert passes({"highway": "primary", "oneway": "no"}.get)
    assert not passes({"highway": "primary"}.get) and not passes({"highway": "tertiary", "oneway": "yes"}.get)
    with pytest.raises(ValueError):
        way_filter(tags={})

    network = build_road_network(KIGALI, tags={"highway": ["primary", "secondary"]}, simplify=False)
    assert set(network.edges["highway"].astype(str)) == {"primary", "secondary"}
    assert network.metadata["build"]["tags"] == {"highway": ["primary", "secondary"]}


# ----- osmnx's rules, on a small made-up extract

NODES = {i: (30.06 + 0.001 * i, -1.95 + 0.0005 * (i % 3)) for i in range(1, 9)}
WAYS = {
    10: ([1, 2, 3], {"highway": "residential", "name": "A"}),
    11: ([3, 4], {"highway": "primary", "oneway": "yes"}),
    12: ([5, 4], {"highway": "secondary", "oneway": "-1"}),
    13: ([5, 6], {"highway": "tertiary", "oneway": "T"}),
    14: ([6, 7], {"highway": "residential", "oneway": "F"}),
    15: ([7, 8, 8, 7], {"highway": "residential", "junction": "roundabout"}),
    16: ([1, 2], {"highway": "residential", "surface": "asphalt"}),
    17: ([2, 7], {"highway": "service", "service": "parking_aisle"}),
    18: ([1, 8], {"highway": "footway"}),
}


def write_extract(path, ways=WAYS, nodes=NODES):
    with osmium.SimpleWriter(str(path)) as writer:
        for i, (lon, lat) in nodes.items():
            tags = {"highway": "traffic_signals", "crossing": "zebra"} if i == 2 else {}
            writer.add_node(osmium.osm.mutable.Node(id=i, location=(lon, lat), tags=tags))
        for way_id, (refs, tags) in ways.items():
            writer.add_way(osmium.osm.mutable.Way(id=way_id, nodes=refs, tags=tags))
    return path


def edges_of(network):
    edges = network.edges
    return {(int(u), int(v), int(k)): row for (u, v, k), row in zip(zip(edges.u, edges.v, edges.key), edges.to_dict("records"))}


def test_one_way_rules(tmp_path):
    network = build_road_network(write_extract(tmp_path / "x.osm.pbf"), network_type="all", simplify=False)
    edges = edges_of(network)
    assert edges[(4, 5, 0)]["oneway"] and not edges[(4, 5, 0)]["reversed"] and (5, 4, 0) not in edges  # -1
    assert (6, 5, 0) in edges and (5, 6, 0) not in edges  # T is reversed
    assert (6, 7, 0) in edges and (7, 6, 0) not in edges  # F is one-way
    assert edges[(3, 4, 0)]["oneway"] and (4, 3, 0) not in edges
    assert (7, 8, 0) in edges and (8, 7, 0) in edges and (8, 8, 0) not in edges  # roundabout, repeat dropped
    assert edges[(2, 1, 0)]["reversed"] and not edges[(1, 2, 0)]["reversed"] and not edges[(1, 2, 0)]["oneway"]
    assert edges[(1, 2, 1)]["osmid"] == 16 and edges[(2, 1, 1)]["osmid"] == 16  # parallel ways keyed in order
    assert "surface" not in network.edges.columns
    assert network.nodes.loc[2, "highway"] == "traffic_signals" and "crossing" not in network.nodes.columns
    assert network.nodes.loc[2, "street_count"] == 4 and network.nodes.loc[5, "street_count"] == 2

    walk = edges_of(build_road_network(tmp_path / "x.osm.pbf", network_type="walk", simplify=False))
    assert (4, 3, 0) in walk and not walk[(3, 4, 0)]["oneway"] and (5, 4, 0) in walk  # walk is two-way

    drive = build_road_network(tmp_path / "x.osm.pbf", network_type="drive_service", simplify=False)
    assert set(drive.edges["osmid"]) == {10, 11, 12, 13, 14, 15, 16}


@pytest.mark.parametrize("network_type, bidirectional", [("all", False), ("walk", True)])
def test_made_up_extract_matches_osmnx(tmp_path, network_type, bidirectional, same_network):
    ox = pytest.importorskip("osmnx")
    path = write_extract(tmp_path / "x.osm.pbf")
    xml = tmp_path / "x.osm"
    with osmium.SimpleWriter(str(xml)) as writer:
        for entity in osmium.FileProcessor(str(path)):
            writer.add(entity)
    graph = ox.graph_from_xml(xml, bidirectional=bidirectional, simplify=False, retain_all=True)
    for node, count in ox.stats.count_streets_per_node(graph).items():
        graph.nodes[node]["street_count"] = count
    theirs = SpatialNetwork.from_networkx(graph)
    theirs = SpatialNetwork(theirs.nodes, theirs.edges.drop(columns=["surface"], errors="ignore"))
    ours = build_road_network(path, network_type=network_type, simplify=False)
    same_network(ours, theirs, exact_lengths=True)


def test_ways_with_missing_nodes_are_skipped(tmp_path):
    ways = {**WAYS, 19: ([6, 99], {"highway": "residential"})}
    network = build_road_network(write_extract(tmp_path / "x.osm.pbf", ways=ways), network_type="all", simplify=False)
    assert 99 not in network.node_index and 19 not in set(network.edges["osmid"])


def test_no_matching_ways(tmp_path):
    with pytest.raises(ValueError, match="No ways"):
        build_road_network(write_extract(tmp_path / "x.osm.pbf"), tags={"railway": ["rail"]})


# ----- cutting ways at junctions while building gives what simplifying the raw network gives


def assert_cut_matches_raw(path, tmp_path, **options):
    """Both ways of building the simplified network give equal tables: rows, their order, keys, types, and categories."""
    ours = build_road_network(path, simplify=True, **options)
    theirs = simplify_road_network(build_road_network(path, simplify=False, **options))
    pd.testing.assert_frame_equal(ours.nodes, theirs.nodes)
    # Lengths of several joined ways are added in another order, which can change their last digit.
    pd.testing.assert_frame_equal(ours.edges, theirs.edges, check_exact=False, rtol=1e-12, atol=0)
    assert ours.metadata == theirs.metadata
    assert ours.nodes.index.dtype == np.int64 and ours.edges["u"].dtype == np.int64

    ours.save(tmp_path / "ours")
    loaded = SpatialNetwork.load(tmp_path / "ours")
    pd.testing.assert_index_equal(loaded.nodes.index, ours.nodes.index)
    assert loaded.edges[["u", "v", "key", "length"]].equals(ours.edges[["u", "v", "key", "length"]])
    if "geometry" in ours.edges:
        assert [g and g.wkb for g in loaded.edges["geometry"]] == [g and g.wkb for g in ours.edges["geometry"]]
    return ours


@pytest.mark.parametrize("network_type", ["drive_service", "drive", "walk", "all"])
def test_kigali_cut_matches_simplified_raw(tmp_path, network_type):
    network = assert_cut_matches_raw(KIGALI, tmp_path, network_type=network_type)
    assert isinstance(network.edges["highway"].dtype, pd.CategoricalDtype)


def ways_extract(tmp_path, *ways):
    """An extract of residential ways, each ``refs`` or ``(refs, tags)``, with way IDs from 100 and nodes off any line."""
    ways = [way if isinstance(way, tuple) else (way, {}) for way in ways]
    nodes = {r: (30.06 + 0.001 * (r % 7), -1.95 + 0.001 * (r % 5) + 0.00001 * r) for refs, _ in ways for r in refs}
    ways = {100 + i: (refs, {"highway": "residential", **tags}) for i, (refs, tags) in enumerate(ways)}
    path = tmp_path / "ways.osm.pbf"
    path.unlink(missing_ok=True)
    return write_extract(path, ways=ways, nodes=dict(sorted(nodes.items())))


def refs_of(path, edge):
    """The node IDs along an edge, read back from its coordinates in the raw network of the same file."""
    raw = build_road_network(path, simplify=False).nodes
    ids = {xy: int(node) for node, xy in zip(raw.index, zip(raw["x"], raw["y"]))}
    return [ids[xy] for xy in edge["geometry"].coords]


def test_figure_eight_way_counts_both_loops(tmp_path):
    network = assert_cut_matches_raw(ways_extract(tmp_path, [1, 2, 3, 1, 4, 5, 1]), tmp_path)
    assert network.nodes["street_count"].to_dict() == {1: 4}
    assert sorted(edges_of(network)) == [(1, 1, 0), (1, 1, 1), (1, 1, 2), (1, 1, 3)]


@pytest.mark.parametrize(
    "ways",
    [
        [[7, 3, 5, 9, 7]],
        [([7, 3, 5, 9, 7], {"oneway": "yes"})],
        [([7, 3, 5, 9, 7], {"oneway": "-1"})],
        [[7, 8, 3, 5], [5, 9, 7]],  # the lowest node is inside one of two ways
        [[3, 8, 5], [5, 9, 7], [7, 10, 3]],
        [[5, 8, 3, 9, 7], [7, 10, 11], [11, 12, 5]],  # and inside one of three
    ],
)
def test_isolated_ring_keeps_its_lowest_node(tmp_path, ways):
    path = ways_extract(tmp_path, *ways, [20, 21, 22, 23, 24, 25, 26])
    network = assert_cut_matches_raw(path, tmp_path)
    assert network.nodes["street_count"].to_dict() == {3: 2, 20: 1, 26: 1}
    rings = network.edges[network.edges["u"] == 3]
    assert (rings["v"] == 3).all()
    assert all(refs_of(path, ring)[0] == refs_of(path, ring)[-1] == 3 for ring in rings.to_dict("records"))


def test_lollipop_way_is_cut_where_it_meets_itself(tmp_path):
    network = assert_cut_matches_raw(ways_extract(tmp_path, [1, 2, 3, 4, 5, 6, 3]), tmp_path)
    assert network.nodes["street_count"].to_dict() == {1: 1, 3: 3}
    assert sorted(edges_of(network)) == [(1, 3, 0), (3, 1, 0), (3, 3, 0), (3, 3, 1)]


def test_way_that_turns_back_keeps_the_turning_node(tmp_path):
    network = assert_cut_matches_raw(ways_extract(tmp_path, [1, 2, 3, 2, 4]), tmp_path)
    assert 3 in network.node_index


def test_reversed_one_way_runs_against_its_node_order(tmp_path):
    path = ways_extract(tmp_path, ([1, 2, 3, 4], {"oneway": "-1"}), [4, 5], [4, 6])
    network = assert_cut_matches_raw(path, tmp_path)
    edge = edges_of(network)[(4, 1, 0)]
    assert refs_of(path, edge) == [4, 3, 2, 1] and edge["oneway"] and not edge["reversed"]
    assert (1, 4, 0) not in edges_of(network)


def test_two_way_road_has_a_reversed_line_each_way(tmp_path):
    path = ways_extract(tmp_path, [1, 2, 3, 4])
    edges = edges_of(assert_cut_matches_raw(path, tmp_path))
    assert refs_of(path, edges[(1, 4, 0)]) == [1, 2, 3, 4] and refs_of(path, edges[(4, 1, 0)]) == [4, 3, 2, 1]
    assert edges[(1, 4, 0)]["length"] == edges[(4, 1, 0)]["length"] > 0


def test_parallel_straight_and_bent_ways_are_keyed_alike(tmp_path):
    # The bent ways come first in the file, but simplify keys the edges it left alone first.
    path = ways_extract(tmp_path, [1, 5, 2], [1, 2], [2, 6, 7, 1], [2, 1], [1, 3], [2, 4])
    network = assert_cut_matches_raw(path, tmp_path)
    keyed = {k: (row["osmid"].tolist() if hasattr(row["osmid"], "tolist") else list(row["osmid"]), row["geometry"] is None)
             for k, row in edges_of(network).items() if k[:2] == (1, 2)}
    assert keyed == {
        (1, 2, 0): ([101], True),
        (1, 2, 1): ([103], True),
        (1, 2, 2): ([100], False),
        (1, 2, 3): ([102], False),
    }


@pytest.mark.parametrize(
    "ways, kept",
    [
        # Two ways make a loop road at junction 1: node 4 only continues it, though both ways lead to node 1.
        ([[1, 2, 3, 4], [4, 5, 6, 1], [1, 7]], {1, 7}),
        ([([1, 2, 3, 4], {"oneway": "yes"}), ([4, 5, 6, 1], {"oneway": "yes"}), [1, 7]], {1, 7}),
        # Two divided roads meet at node 3: four one-way ways, so it is a junction and stays.
        (
            [([1, 2, 3], {"oneway": "yes"}), ([3, 4, 1], {"oneway": "yes"}),
             ([5, 6, 3], {"oneway": "yes"}), ([3, 7, 5], {"oneway": "yes"}), [1, 8], [1, 9], [5, 10], [5, 11]],
            {1, 3, 5, 8, 9, 10, 11},
        ),
    ],
)
def test_neighbours_are_judged_before_cutting(tmp_path, ways, kept):
    assert set(assert_cut_matches_raw(ways_extract(tmp_path, *ways), tmp_path).node_index) == kept


def test_largest_part_is_chosen_by_raw_nodes(tmp_path):
    # A road of 6 nodes keeps 2, a star of 5 keeps all 5.
    path = ways_extract(tmp_path, [11, 12, 13, 14, 15, 16], [1, 2], [1, 3], [1, 4], [1, 5])
    network = assert_cut_matches_raw(path, tmp_path)
    assert network.metadata["build"]["largest_component_node"] == 11
    # Of two parts of the same size, the one holding the lowest node ID, even one that is not kept.
    network = assert_cut_matches_raw(ways_extract(tmp_path, [2, 3, 4], [5, 1, 6]), tmp_path)
    assert network.metadata["build"]["largest_component_node"] == 5


def test_tags_of_nodes_inside_ways_keep_their_column(tmp_path):
    network = assert_cut_matches_raw(ways_extract(tmp_path, [1, 2, 3]), tmp_path)
    assert network.nodes["highway"].isna().all()  # node 2 has the tag, and is not kept


def test_straight_ways_only(tmp_path):
    network = assert_cut_matches_raw(ways_extract(tmp_path, [1, 2], [2, 3], [2, 4], [5, 5]), tmp_path)
    assert "geometry" not in network.edges.columns and set(network.node_index) == {1, 2, 3, 4, 5}


def test_random_extracts_cut_as_simplified(tmp_path):
    rng = np.random.default_rng(7)
    tags = [{}, {}, {"oneway": "yes"}, {"oneway": "-1"}, {"name": "A"}, {"name": "B"}, {"junction": "roundabout"}]
    for _ in range(150):
        n_nodes = int(rng.integers(4, 40))
        ways = [
            (rng.integers(1, n_nodes + 1, rng.integers(2, 9)).tolist(), tags[rng.integers(len(tags))])
            for _ in range(rng.integers(1, 9))
        ]
        assert_cut_matches_raw(ways_extract(tmp_path, *ways), tmp_path)


# ----- the node index


def test_node_index_by_size():
    assert node_index_for(70 * 2**20) == "flex_mem"
    assert node_index_for(IN_MEMORY_INDEX_MAX_BYTES + 1) == "sparse_file_array"
    assert node_index_for(10, "sparse_file_array") == "sparse_file_array"
    with pytest.raises(ValueError, match="100 GB"):
        node_index_for(10, "dense_mem_array")
    with pytest.raises(ValueError, match="Unknown node_index"):
        node_index_for(10, "fast")


def test_disk_index_gives_the_same_network(same_network):
    in_memory = build_road_network(KIGALI, simplify=False)
    on_disk = build_road_network(KIGALI, simplify=False, node_index="sparse_file_array")
    assert on_disk.metadata["build"]["node_index"] == "sparse_file_array"
    same_network(on_disk, in_memory, exact_lengths=True)


# ----- metadata


def test_metadata_records_the_extract(tmp_path):
    stored = tmp_path / "osm/geofabrik/2026-10-26/africa/rwanda.osm.pbf"
    stored.parent.mkdir(parents=True)
    shutil.copy(KIGALI, stored)
    handler = OSMRoadsHandler(data_store=LocalDataStore(tmp_path), base_path=Path("osm/geofabrik"))
    network = handler.reader.build_network(Path("osm/geofabrik/2026-10-26/africa/rwanda.osm.pbf"))
    assert network.metadata["extract"] == {
        "id": "rwanda",
        "date": "2026-10-26",
        "url": "https://download.geofabrik.de/africa/rwanda-261026.osm.pbf",
        "path": "africa/rwanda",
        "replication_timestamp": "2026-10-26T21:24:46Z",
    }
    build = network.metadata["build"]
    assert build["network_type"] == "drive_service" and build["simplified"] and build["node_index"] == "flex_mem"

    network.save(tmp_path / "saved")
    assert SpatialNetwork.load(tmp_path / "saved").metadata["extract"]["date"] == "2026-10-26"
    raw = handler.reader.build_network(
        Path("osm/geofabrik/2026-10-26/africa/rwanda.osm.pbf"), OSMRoadsReadOptions(network_type="walk", simplify=False)
    )
    assert raw.metadata["build"]["network_type"] == "walk" and not raw.metadata["build"]["simplified"]


def test_metadata_of_a_file_outside_the_layout():
    extract = build_road_network(KIGALI).metadata["extract"]
    assert extract == {"id": "kigali", "date": "2026-10-26", "url": None, "replication_timestamp": "2026-10-26T21:24:46Z"}
    config = OSMRoadsHandler(base_path=Path("osm/geofabrik")).config
    assert config.extract_of_path("elsewhere/rwanda.osm.pbf") is None
    assert config.extract_of_path("osm/geofabrik/latest/africa/rwanda.osm.pbf") is None
    assert config.extract_of_path("osm/geofabrik/2026-10-26/south-america/brazil/nordeste.osm.pbf")["id"] == "nordeste"


def test_remote_stores_are_read_from_a_local_copy(tmp_path):
    class Remote:
        def __init__(self, inner):
            self.inner = inner

        def open(self, path, mode="r"):
            return self.inner.open(path, mode)

    shutil.copy(KIGALI, tmp_path / "rwanda.osm.pbf")
    with _local_file(Remote(LocalDataStore(tmp_path)), "rwanda.osm.pbf") as local:
        assert local.read_bytes() == KIGALI.read_bytes() and tmp_path not in local.parents
    assert not local.exists()
