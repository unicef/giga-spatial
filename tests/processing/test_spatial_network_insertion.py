import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, Point

from gigaspatial.processing.geodesy import haversine, line_lengths
from gigaspatial.processing.network import SpatialNetwork

M = 1 / 111_195  # one meter of latitude, in degrees


def road(directed=True, two_way=True, weight="length"):
    """A straight east-west road a-b, about 1.1 km long, two-way unless said otherwise."""
    nodes = pd.DataFrame({"x": [30.0, 30.01], "y": [-1.95, -1.95]}, index=["a", "b"])
    line = LineString([(30.0, -1.95), (30.005, -1.95), (30.01, -1.95)])
    rows = [("a", "b", line)]
    if two_way and directed:
        rows.append(("b", "a", LineString(line.coords[::-1])))
    edges = pd.DataFrame(rows, columns=["u", "v", "geometry"])
    edges["highway"] = "residential"
    if weight != "length":
        edges[weight] = [60.0] * len(edges)
    return SpatialNetwork(nodes, edges, directed=directed, weight=weight)


def points(*coords, ids=None):
    lat, lon = zip(*coords)
    return pd.DataFrame({"lat": lat, "lon": lon}, index=ids or [f"p{i}" for i in range(len(coords))])


def edge(net, u, v):
    rows = net.edges[(net.edges["u"] == u) & (net.edges["v"] == v)]
    assert len(rows) == 1, rows
    return rows.iloc[0]


def assert_valid(net):
    SpatialNetwork(net.nodes, net.edges, directed=net.directed, weight=net.weight)


def test_a_point_splits_its_road_in_both_directions():
    net = road()
    out = net.insert_points(points((-1.95 + 50 * M, 30.004)))
    assert out.nodes.loc[-1, "kind"] == "split" and out.nodes.loc["p0", "kind"] == "point"
    assert out.nodes.loc[-1, "x"] == pytest.approx(30.004) and out.nodes.loc[-1, "y"] == pytest.approx(-1.95)
    forward = edge(out, "a", -1)["length"] + edge(out, -1, "b")["length"]
    backward = edge(out, "b", -1)["length"] + edge(out, -1, "a")["length"]
    assert forward == pytest.approx(net.total_length() / 2, abs=1e-9) and backward == pytest.approx(forward, abs=1e-9)
    connection = edge(out, "p0", -1)
    assert connection["kind"] == "connection" and edge(out, -1, "p0")["kind"] == "connection"
    assert connection["length"] == pytest.approx(50.0, rel=1e-3)
    assert edge(out, "a", -1)["kind"] == "split" and edge(out, "a", -1)["highway"] == "residential"
    assert np.asarray(edge(out, "a", -1)["geometry"].coords)[-1] == pytest.approx([30.004, -1.95])
    expected = [[30.004, -1.95], [30.005, -1.95], [30.01, -1.95]]
    assert np.asarray(edge(out, -1, "b")["geometry"].coords) == pytest.approx(np.array(expected))
    assert_valid(out)


def test_split_pieces_follow_their_geometry():
    out = road().insert_points(points((-1.95 + 50 * M, 30.004)))
    pieces = out.edges[out.edges["kind"] == "split"]
    assert line_lengths(pieces["geometry"]) == pytest.approx(pieces["length"].to_numpy(), rel=1e-6)


def test_snapping_to_an_end_node():
    out = road().insert_points(points((-1.95 + 20 * M, 30.0 + 0.00002)))
    assert "split" not in set(out.nodes["kind"])
    assert edge(out, "p0", "a")["length"] == pytest.approx(haversine(-1.95 + 20 * M, 30.00002, -1.95, 30.0))
    far = road().insert_points(points((-1.95 + 20 * M, 30.00002)), snap_to_node=0)
    assert "split" in set(far.nodes["kind"])


def test_several_points_split_a_road_once():
    out = road().insert_points(points((-1.95 + 10 * M, 30.007), (-1.95 - 10 * M, 30.003)))
    assert sorted(out.nodes.index[out.nodes["kind"] == "split"]) == [-2, -1]
    assert out.nodes.loc[-1, "x"] < out.nodes.loc[-2, "x"]
    for u, v in [("a", -1), (-1, -2), (-2, "b"), ("b", -2), (-2, -1), (-1, "a")]:
        edge(out, u, v)
    assert out.total_length(by="kind")["split"] == pytest.approx(road().total_length())


def test_points_with_the_same_foot_share_a_split_node():
    out = road().insert_points(points((-1.95 + 30 * M, 30.006), (-1.95 - 30 * M, 30.006)))
    assert (out.nodes["kind"] == "split").sum() == 1
    assert edge(out, "p0", -1)["length"] == pytest.approx(edge(out, "p1", -1)["length"], rel=1e-4)


def test_max_distance_and_skipped_points():
    pts = points((-1.95 + 20 * M, 30.002), (-1.95 + 900 * M, 30.002))
    out, skipped = road().insert_points(pts, max_distance=100, return_skipped=True)
    assert "p0" in out.node_index and "p1" not in out.node_index
    assert list(skipped.index) == ["p1"]
    listed, skipped_list = road().insert_points([(-1.95 + 900 * M, 30.002)], max_distance=100, return_skipped=True)
    assert skipped_list == [(-1.95 + 900 * M, 30.002)] and len(listed) == 2


def test_insert_points_errors():
    with pytest.raises(ValueError, match="already node IDs"):
        road().insert_points(points((-1.95, 30.002), ids=["a"]))
    with pytest.raises(ValueError, match="reserved"):
        road().insert_points(points((-1.95, 30.002)).assign(kind="school"))
    with pytest.raises(ValueError, match="unique"):
        road().insert_points(points((-1.95, 30.002), (-1.95, 30.003), ids=["s", "s"]))


def stacked():
    """Three points 10, 20, and 30 m north of the road."""
    return points(*[(-1.95 + d * M, 30.005) for d in (10, 20, 30)])


def test_chain_links_points_to_nearer_points():
    out = road().insert_points(stacked(), chain=True)
    assert edge(out, "p0", -1)["kind"] == "connection"
    assert edge(out, "p1", "p0")["kind"] == "point_link" and edge(out, "p2", "p1")["kind"] == "point_link"
    assert edge(out, "p1", "p0")["length"] == pytest.approx(10.0, rel=1e-3)
    plain = road().insert_points(stacked())
    assert set(plain.edges["kind"]) == {"split", "connection"}


def test_chain_with_max_distance():
    pts = pd.concat([stacked(), points((-1.95 + 1000 * M, 30.009), ids=["far"])])
    out, skipped = road().insert_points(pts, chain=True, max_distance=15, return_skipped=True)
    assert list(skipped.index) == ["far"] and {"p0", "p1", "p2"} <= set(out.node_index)
    none, skipped = road().insert_points(stacked(), chain=True, max_distance=5, return_skipped=True)
    assert list(skipped.index) == ["p0", "p1", "p2"]


def test_one_way_and_undirected_roads():
    one_way = road(two_way=False).insert_points(points((-1.95 + 50 * M, 30.004)))
    assert len(one_way.edges[one_way.edges["kind"] == "split"]) == 2
    assert len(one_way.edges[one_way.edges["kind"] == "connection"]) == 2
    undirected = road(directed=False).insert_points(points((-1.95 + 50 * M, 30.004)))
    assert len(undirected.edges[undirected.edges["kind"] == "connection"]) == 1
    assert len(undirected.edges[undirected.edges["kind"] == "split"]) == 2
    assert_valid(undirected)


def test_points_on_separate_one_way_roads_split_their_own_roads():
    nodes = pd.DataFrame({"x": [30.0, 30.01, 30.0, 30.01], "y": [-1.95, -1.95, -1.96, -1.96]}, index=["a", "b", "c", "d"])
    edges = pd.DataFrame({"u": ["a", "c"], "v": ["b", "d"], "oneway": [True, True]})
    net = SpatialNetwork(nodes, edges, directed=True)
    out = net.insert_points(points((-1.95 + 30 * M, 30.003), (-1.96 - 30 * M, 30.007)))
    feet = out.nodes.loc[[-1, -2], ["x", "y"]].sort_values("x")
    assert feet["x"].to_numpy() == pytest.approx([30.003, 30.007])
    assert feet["y"].to_numpy() == pytest.approx([-1.95, -1.96])
    assert set(edge(out, "p0", out.edges[out.edges["u"] == "p0"]["v"].iloc[0])[["u"]]) == {"p0"}
    pieces = out.edges[out.edges["kind"] == "split"]
    assert set(zip(pieces["u"], pieces["v"])) == {("a", -1), (-1, "b"), ("c", -2), (-2, "d")}
    assert line_lengths(pieces["geometry"]) == pytest.approx(pieces["length"].to_numpy(), rel=1e-6)
    assert_valid(out)


def test_split_ids_continue_below_existing_ones():
    once = road().insert_points(points((-1.95 + 50 * M, 30.004)))
    twice = once.insert_points(points((-1.95 + 50 * M, 30.008), ids=["q"]))
    assert sorted(twice.nodes.index[twice.nodes["kind"] == "split"]) == [-2, -1]


def test_weights_are_shared_by_the_pieces():
    out = road(weight="time").insert_points(points((-1.95 + 50 * M, 30.004)))
    assert edge(out, "a", -1)["time"] + edge(out, -1, "b")["time"] == pytest.approx(60.0)
    assert edge(out, "p0", -1)["time"] == pytest.approx(edge(out, "p0", -1)["length"])


def timed_road(weight="length", directed=True):
    """The road a-b in 60 s towards b and 90 s towards a, with speeds set by hand."""
    net = road(directed=directed)
    seconds, speeds = ([60.0, 90.0], [66.0, 44.0]) if directed else ([60.0], [66.0])
    edges = net.edges.assign(travel_time=seconds, speed_kph=speeds)
    return SpatialNetwork(net.nodes, edges, directed=directed, weight=weight)


def assert_untimed(edges):
    assert len(edges) and edges["length"].gt(0).all()
    assert edges[["speed_kph", "travel_time"]].isna().all(axis=None)


@pytest.mark.parametrize("weight", ["length", "travel_time"])
def test_pieces_share_travel_time_and_keep_speed(weight):
    out = timed_road(weight).insert_points(points((-1.95 + 50 * M, 30.0025)))
    # The foot is a quarter of the way from a to b.
    assert edge(out, "a", -1)["travel_time"] == pytest.approx(15.0, rel=1e-4)
    assert edge(out, -1, "b")["travel_time"] == pytest.approx(45.0, rel=1e-4)
    assert edge(out, "b", -1)["travel_time"] == pytest.approx(67.5, rel=1e-4)
    assert edge(out, -1, "a")["travel_time"] == pytest.approx(22.5, rel=1e-4)
    assert edge(out, "a", -1)["speed_kph"] == edge(out, -1, "b")["speed_kph"] == 66.0
    assert edge(out, "b", -1)["speed_kph"] == edge(out, -1, "a")["speed_kph"] == 44.0


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("weight", ["length", "travel_time"])
def test_inserted_connections_have_no_speed_or_time(weight, directed):
    out = timed_road(weight, directed).insert_points(points((-1.95 + 50 * M, 30.004), (-1.95 + 20 * M, 30.00002)))
    assert_untimed(out.edges[out.edges["kind"] == "connection"])
    chained = timed_road(weight, directed).insert_points(stacked(), chain=True)
    assert set(chained.edges["kind"]) == {"split", "connection", "point_link"}
    assert_untimed(chained.edges[chained.edges["kind"] != "split"])


@pytest.mark.parametrize("weight", ["length", "travel_time"])
def test_kigali_insertion_keeps_total_travel_time(kigali, schools, weight):
    speeds = np.where(np.arange(len(kigali.edges)) % 2, 50.0, 30.0)
    edges = kigali.edges.assign(speed_kph=speeds, travel_time=kigali.edges["length"] / 1000 / speeds * 3600)
    net = SpatialNetwork(kigali.nodes, edges, directed=kigali.directed, weight=weight)
    out = net.insert_points(schools, id_column="school")
    assert (out.edges["kind"] == "split").any()
    assert out.edges["travel_time"].sum() == pytest.approx(net.edges["travel_time"].sum())


def test_points_join_roads_not_earlier_connections():
    first = road().insert_points(points((-1.95 + 200 * M, 30.005), ids=["p"]))
    second = first.insert_points(points((-1.95 + 100 * M, 30.005 + 5 * M), ids=["q"]))
    target = edge(second, "q", second.edges.loc[second.edges["u"] == "q", "v"].iloc[0])
    assert target["length"] == pytest.approx(100.0, rel=1e-2)
    assert second.nodes.loc[target["v"], "kind"] == "split"


def test_point_inputs_and_attributes():
    gdf = gpd.GeoDataFrame({"name": ["school"]}, geometry=[Point(30.004, -1.95 + 50 * M)], crs="EPSG:4326")
    out = road().insert_points(gdf)
    assert out.nodes.loc[0, "name"] == "school" and out.nodes.loc[0, "kind"] == "point"
    listed = road().insert_points([(-1.95 + 50 * M, 30.004)])
    assert 0 in listed.node_index
    no_geometry = road().drop_geometry().insert_points(points((-1.95 + 50 * M, 30.004)))
    assert no_geometry.total_length(by="kind")["split"] == pytest.approx(road().total_length())


# ----- on the Kigali fixture


@pytest.fixture(scope="module")
def schools(kigali):
    rng = np.random.default_rng(0)
    pick = rng.choice(len(kigali), 200, replace=False)
    return pd.DataFrame(
        {
            "school": [f"s{i}" for i in range(200)],
            "lat": kigali.nodes["y"].to_numpy()[pick] + rng.normal(0, 0.001, 200),
            "lon": kigali.nodes["x"].to_numpy()[pick] + rng.normal(0, 0.001, 200),
            "pupils": rng.integers(10, 500, 200),
        }
    )


def test_kigali_insertion(kigali, schools):
    out = kigali.insert_points(schools, id_column="school", snap_to_node=0)
    assert_valid(out)
    lengths = out.total_length(by="kind")
    assert lengths["road"] + lengths["split"] == pytest.approx(kigali.total_length())
    assert (out.degree()[schools["school"]] >= 2).all()
    assert out.nodes.loc["s0", "pupils"] == schools.loc[0, "pupils"]

    # Brute force: the foot on the nearest edge in UTM, measured by great-circle distance like the library.
    utm = "EPSG:32736"
    roads = kigali.edges_gdf.to_crs(utm).geometry.to_numpy()
    projected = gpd.GeoSeries(gpd.points_from_xy(schools["lon"], schools["lat"]), crs="EPSG:4326").to_crs(utm)
    feet = []
    for p in projected:
        line = roads[np.argmin(shapely.distance(roads, p))]
        feet.append(line.interpolate(line.project(p)))
    feet = gpd.GeoSeries(feet, crs=utm).to_crs("EPSG:4326")
    expected = haversine(schools["lat"].to_numpy(), schools["lon"].to_numpy(), feet.y.to_numpy(), feet.x.to_numpy())
    connections = out.edges[out.edges["u"].isin(schools["school"])].set_index("u")["length"]
    assert connections.loc[schools["school"]].to_numpy() == pytest.approx(expected, abs=0.01)

    # Each school's connection ends at its own foot, and every split piece runs where its length says.
    ends = out.edges[out.edges["u"].isin(schools["school"])].set_index("u")["v"].loc[schools["school"]]
    end_xy = out.nodes.loc[ends, ["y", "x"]].to_numpy()
    assert haversine(end_xy[:, 0], end_xy[:, 1], feet.y.to_numpy(), feet.x.to_numpy()) == pytest.approx(0, abs=0.05)
    pieces = out.edges[out.edges["kind"] == "split"]
    assert line_lengths(pieces["geometry"]) == pytest.approx(pieces["length"].to_numpy(), rel=1e-3)


def test_kigali_points_reach_their_road(kigali, schools):
    out = kigali.insert_points(schools, id_column="school")
    connections = out.edges[out.edges["u"].isin(schools["school"])]
    lengths = out.shortest_path_lengths(connections["u"], connections["v"], pairwise=True)
    assert lengths == pytest.approx(connections["length"].to_numpy())


# ----- connect_points


def test_connect_points_to_nearest_node():
    net = road()
    pts = points((-1.95 + 30 * M, 30.001), (-1.95 - 40 * M, 30.009))
    out = net.connect_points(pts)
    assert "split" not in set(out.nodes["kind"])
    assert "split" not in set(out.edges["kind"])
    assert out.nodes.loc["p0", "kind"] == "point" and out.nodes.loc["p1", "kind"] == "point"
    c0 = edge(out, "p0", "a")
    c1 = edge(out, "p1", "b")
    assert c0["kind"] == "connection" and edge(out, "a", "p0")["kind"] == "connection"
    assert c1["kind"] == "connection" and edge(out, "b", "p1")["kind"] == "connection"
    assert c0["length"] == pytest.approx(haversine(-1.95 + 30 * M, 30.001, -1.95, 30.0))
    assert c1["length"] == pytest.approx(haversine(-1.95 - 40 * M, 30.009, -1.95, 30.01))
    assert_valid(out)

    undirected = road(directed=False).connect_points(pts)
    assert len(undirected.edges[undirected.edges["kind"] == "connection"]) == 2
    assert_valid(undirected)


def test_connect_points_edge_kind_follows_target_node_kind():
    base_points = points((-1.95, 30.0), (-1.95, 30.01), ids=["t0", "t1"])
    point_net = SpatialNetwork.from_points(base_points, k=1)
    with pytest.raises(ValueError, match="no road edges"):
        point_net.insert_points(points((-1.95 + 20 * M, 30.001), ids=["s0"]))

    out = point_net.connect_points(points((-1.95 + 20 * M, 30.001), ids=["s0"]))
    assert out.nodes.loc["s0", "kind"] == "point"
    link = edge(out, "s0", "t0")
    assert link["kind"] == "point_link"
    assert_valid(out)

    mixed = road().insert_points(points((-1.95 + 50 * M, 30.005), ids=["existing_point"]))
    out_mixed = mixed.connect_points(
        points(
            (-1.95 + 60 * M, 30.005),  # nearest to existing_point (kind="point")
            (-1.95 + 5 * M, 30.005),   # nearest to split node -1 (kind="split")
            (-1.95, 30.0001),          # nearest to road node "a" (kind="road")
            ids=["to_point", "to_split", "to_road"],
        )
    )
    assert edge(out_mixed, "to_point", "existing_point")["kind"] == "point_link"
    assert edge(out_mixed, "to_split", -1)["kind"] == "connection"
    assert edge(out_mixed, "to_road", "a")["kind"] == "connection"
    assert_valid(out_mixed)


def test_connect_points_knn_and_distance_modes():
    net = road(directed=False)
    pt = points((-1.95, 30.002))

    both = net.connect_points(pt, connect="knn", k=2)
    assert set(both.edges[both.edges["u"] == "p0"]["v"]) == {"a", "b"}

    clamped = net.connect_points(pt, connect="knn", k=10)
    assert set(clamped.edges[clamped.edges["u"] == "p0"]["v"]) == {"a", "b"}

    filtered_knn = net.connect_points(pt, connect="knn", k=2, max_distance=500)
    assert list(filtered_knn.edges[filtered_knn.edges["u"] == "p0"]["v"]) == ["a"]

    by_dist_one = net.connect_points(pt, connect="distance", max_distance=500)
    assert list(by_dist_one.edges[by_dist_one.edges["u"] == "p0"]["v"]) == ["a"]

    by_dist_both = net.connect_points(pt, connect="distance", max_distance=2000)
    assert list(by_dist_both.edges[by_dist_both.edges["u"] == "p0"]["v"]) == ["a", "b"]


def test_connect_points_max_distance_and_skipped():
    pts = points((-1.95 + 20 * M, 30.0), (-1.95 + 500 * M, 30.005))
    out, skipped = road().connect_points(pts, max_distance=100, return_skipped=True)
    assert "p0" in out.node_index and "p1" not in out.node_index
    assert list(skipped.index) == ["p1"]

    listed, skipped_list = road().connect_points([(-1.95 + 500 * M, 30.005)], max_distance=100, return_skipped=True)
    assert skipped_list == [(-1.95 + 500 * M, 30.005)] and len(listed) == 2


def test_connect_points_nodes_filter():
    net = road().insert_points(points((-1.95 + 10 * M, 30.0), ids=["near_a"]))
    pt = points((-1.95 + 15 * M, 30.0), ids=["school"])

    # Without filter, nearest node is "near_a" (5 m away).
    unfiltered = net.connect_points(pt)
    assert edge(unfiltered, "school", "near_a")["kind"] == "point_link"

    # Filter by node IDs: restrict to ["b"].
    to_b = net.connect_points(pt, nodes=["b"])
    assert edge(to_b, "school", "b")["kind"] == "connection"

    # Filter by boolean Series: only road nodes.
    to_road = net.connect_points(pt, nodes=net.nodes["kind"] == "road")
    assert edge(to_road, "school", "a")["kind"] == "connection"

    # Filter by boolean numpy mask in node order.
    mask = (net.nodes["kind"] == "road").to_numpy()
    to_road_mask = net.connect_points(pt, nodes=mask)
    assert edge(to_road_mask, "school", "a")["kind"] == "connection"


def test_connect_points_custom_weight_and_attributes():
    gdf = gpd.GeoDataFrame({"pupils": [120]}, geometry=[Point(30.0, -1.95 + 50 * M)], crs="EPSG:4326")
    out = road(weight="time").connect_points(gdf)
    assert out.nodes.loc[0, "pupils"] == 120 and out.nodes.loc[0, "kind"] == "point"
    conn = edge(out, 0, "a")
    assert conn["time"] == pytest.approx(conn["length"])
    assert out.total_length(by="kind")["road"] == pytest.approx(road().total_length())


@pytest.mark.parametrize("weight", ["length", "travel_time"])
def test_connect_points_adds_no_speed_or_time(weight):
    out = timed_road(weight).connect_points(points((-1.95 + 50 * M, 30.0)))
    assert_untimed(out.edges[out.edges["kind"] == "connection"])
    assert out.edges.loc[out.edges["kind"] == "road", "travel_time"].tolist() == [60.0, 90.0]


def test_connect_points_errors():
    with pytest.raises(ValueError, match="already node IDs"):
        road().connect_points(points((-1.95, 30.0), ids=["a"]))
    with pytest.raises(ValueError, match="reserved"):
        road().connect_points(points((-1.95, 30.0)).assign(kind="school"))
    with pytest.raises(ValueError, match="unique"):
        road().connect_points(points((-1.95, 30.0), (-1.95, 30.01), ids=["s", "s"]))
    with pytest.raises(ValueError, match="k must be at least 1"):
        road().connect_points(points((-1.95, 30.0)), k=0)
    with pytest.raises(ValueError, match="needs max_distance"):
        road().connect_points(points((-1.95, 30.0)), connect="distance")
    with pytest.raises(ValueError, match='connect must be "knn" or "distance"'):
        road().connect_points(points((-1.95, 30.0)), connect="other")
    with pytest.raises(KeyError, match="not in the network"):
        road().connect_points(points((-1.95, 30.0)), nodes=["unknown"])
    with pytest.raises(ValueError, match="no nodes to connect points to"):
        road().connect_points(points((-1.95, 30.0)), nodes=[])


def test_kigali_connect_points(kigali, schools):
    out = kigali.connect_points(schools, id_column="school")
    assert_valid(out)
    nearest = kigali.nearest_nodes(schools, return_distance=True)
    connections = out.edges[out.edges["u"].isin(schools["school"])].set_index("u").loc[schools["school"]]
    assert list(connections["v"]) == list(nearest["node_id"])
    assert connections["length"].to_numpy() == pytest.approx(nearest["distance"].to_numpy())
    assert (connections["kind"] == "connection").all()

