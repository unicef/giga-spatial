import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gigaspatial.processing.network import SpatialNetwork

DATA = Path(__file__).resolve().parents[1] / "data" / "spatial_network"
OSMNX = DATA / "kigali_osmnx_speeds.parquet"


def road(lengths, **columns):
    """A one-way road of consecutive edges, one per length, with the given edge columns."""
    n = len(lengths)
    nodes = pd.DataFrame({"x": 30.0 + 0.01 * np.arange(n + 1), "y": [-1.95] * (n + 1)}, index=range(n + 1))
    edges = pd.DataFrame({"u": range(n), "v": range(1, n + 1), "length": lengths, **columns})
    return SpatialNetwork(nodes, edges)


@pytest.fixture
def log(caplog):
    """Messages of the network's logger, which does not propagate to the root logger."""
    logger = logging.getLogger("SpatialNetwork")
    logger.addHandler(caplog.handler)
    yield caplog
    logger.removeHandler(caplog.handler)


def speeds(network):
    return network.edges["speed_kph"].tolist()


# ----- units


def test_one_kilometre_at_60_kmh_takes_60_seconds():
    timed = road([1000.0, 500.0], highway="primary", maxspeed=["60", "30"]).add_edge_speeds().add_edge_travel_times()
    assert speeds(timed) == [60.0, 30.0]
    assert timed.edges["travel_time"].tolist() == pytest.approx([60.0, 60.0])
    assert timed.edges["speed_kph"].dtype == timed.edges["travel_time"].dtype == np.float64


# ----- reading maxspeed


def test_units_of_maxspeed():
    in_kmh = {"50": 50, "50 km/h": 50, "50km/h": 50, "50 kmh": 50, "50 kph": 50, "50 KM/H": 50, " 50 ": 50}
    others = {"7.5": 7.5, "7,5": 7.5, "30 mph": 48.2802, "30mph": 48.2802, "10 knots": 18.52}
    expected = {**in_kmh, **others}
    net = road([100.0] * len(expected), maxspeed=list(expected)).add_edge_speeds()
    assert dict(zip(expected, speeds(net))) == pytest.approx(expected)


def test_joined_maxspeed_values_are_averaged_each_with_its_own_unit():
    tags = ["50;60", "50|60", "50|60;70", "30 mph;50", "50;30 mph", "50; 60", "40;signals", "none|80", "0;30"]
    net = road([100.0] * len(tags), maxspeed=tags).add_edge_speeds()
    expected = [55, 55, 60, 49.1401, 49.1401, 55, 40, 80, 30]
    assert dict(zip(tags, speeds(net))) == pytest.approx(dict(zip(tags, expected)))


def test_country_specific_maxspeed_is_read_as_the_limit_it_stands_for(log):
    expected = {"DE:urban": 50, "DE:urban;30": 40, "DE:urban|DE:rural": 65, "UK:nsl_single": 96.56, "BE-VLG:rural": 70}
    net = road([100.0] * len(expected), maxspeed=list(expected)).add_edge_speeds()
    assert dict(zip(expected, speeds(net))) == pytest.approx(expected)
    assert net.metadata["speeds"]["counts"]["maxspeed"] == len(expected)
    assert not [m for m in log.messages if "could not be read" in m]


def test_country_codes_without_a_known_limit_count_as_missing_and_are_logged(log):
    net = road([100.0] * 4, maxspeed=["RW:urban", "RW:urban", "DE:unknown", "DE:urban"]).add_edge_speeds(fallback=20)
    assert speeds(net) == [20, 20, 20, 50]
    counts = net.metadata["speeds"]["counts"]
    assert (counts["maxspeed"], counts["fallback"]) == (1, 3)
    unread = [m for m in log.messages if "could not be read" in m]
    assert len(unread) == 1 and unread[0].startswith("3 ")


def test_unreadable_maxspeed_counts_as_missing_and_is_logged(log):
    tags = ["signals", "walk", "none", "variable", "0", "fast", "-30", "50 furlongs", "signals", None, "90"]
    net = road([100.0] * len(tags), maxspeed=tags).add_edge_speeds(fallback=20)
    assert speeds(net) == [20.0] * 10 + [90.0]
    unread = [m for m in log.messages if "could not be read" in m]
    assert len(unread) == 1 and unread[0].startswith("9 ")


def test_no_message_about_unreadable_tags_when_all_are_read(log):
    road([100.0, 100.0], maxspeed=["50", None]).add_edge_speeds(fallback=20)
    assert not [m for m in log.messages if "could not be read" in m]


# ----- filling in missing speeds


def test_missing_speeds_follow_the_order_of_the_rules():
    highway = ["primary", "primary", "primary", "secondary", "secondary", "track"]
    maxspeed = ["80", "60", None, "50", None, None]
    net = road([100.0] * 6, highway=highway, maxspeed=maxspeed)

    assert speeds(net.add_edge_speeds()) == [80, 60, 70, 50, 50, 60]  # track: mean of 70 and 50
    assert speeds(net.add_edge_speeds(fallback=10)) == [80, 60, 70, 50, 50, 10]
    assert speeds(net.add_edge_speeds(hwy_speeds={"primary": 40})) == [80, 60, 40, 50, 50, 45]
    given = net.add_edge_speeds(hwy_speeds={"primary": 40, "track": 5}, fallback=10)
    assert speeds(given) == [80, 60, 40, 50, 50, 5]


def test_road_types_the_network_lacks_are_ignored():
    net = road([100.0] * 3, highway=["primary", "primary", "track"], maxspeed=["80", None, None])
    assert speeds(net.add_edge_speeds(hwy_speeds={"motorway": 120})) == [80, 80, 80]


def test_joined_road_type_gets_the_mean_of_its_types():
    highway = ["residential", "service", "residential;service", "service;residential", "track;residential"]
    net = road([100.0] * 5, highway=highway, maxspeed=["30", "10", None, None, None])
    assert speeds(net.add_edge_speeds()) == [30, 10, 20, 20, 25]  # track: mean of 30 and 10
    assert speeds(net.add_edge_speeds(fallback=6)) == [30, 10, 20, 20, 18]


def test_both_directions_of_a_joined_road_get_the_same_speed():
    simple = SpatialNetwork.load(DATA / "kigali_raw").simplify().add_edge_speeds()
    edges = simple.edges.assign(metres=lambda e: e["length"].round(3))
    joined = edges[edges["highway"].astype(object).str.contains(";")]
    back = joined.merge(edges, left_on=["u", "v", "metres"], right_on=["v", "u", "metres"])
    assert (back["highway_x"].astype(object) != back["highway_y"].astype(object)).any()
    assert back["speed_kph_x"].to_numpy() == pytest.approx(back["speed_kph_y"].to_numpy())


def test_tagged_edge_with_a_joined_type_counts_towards_each_type():
    highway = ["residential", "residential;service", "residential", "service"]
    net = road([100.0] * 4, highway=highway, maxspeed=["30", "50", None, None])
    assert speeds(net.add_edge_speeds()) == [30, 50, 40, 50]


def test_edges_without_a_road_type():
    net = road([100.0] * 4, highway=["primary", "secondary", None, None], maxspeed=["80", "40", None, "15"])
    assert speeds(net.add_edge_speeds()) == [80, 40, 60, 15]
    assert speeds(net.add_edge_speeds(fallback=5)) == [80, 40, 5, 15]


def test_network_without_osm_tags_gets_the_fallback():
    assert speeds(road([100.0, 200.0]).add_edge_speeds(fallback=4.5)) == [4.5, 4.5]


def test_list_attributes_from_an_osmnx_graph():
    graph = road([100.0] * 3).to_networkx()
    tags = [("residential", "30"), ("service", "10"), (["residential", "service"], ["50", "60"])]
    for (_, _, data), (highway, maxspeed) in zip(graph.edges(data=True), tags):
        data.update(highway=highway, maxspeed=maxspeed)
    graph.add_edge(3, 0, length=100.0, highway=["residential", "service"])
    net = SpatialNetwork.from_networkx(graph).add_edge_speeds()
    # residential is the mean of 30 and 55, and service of 10 and 55
    assert speeds(net) == pytest.approx([30, 10, 55, 37.5])


# ----- against osmnx


@pytest.mark.parametrize(
    "run, arguments",
    [("default", {}), ("given", {"hwy_speeds": {"residential": 30, "primary": 70}, "fallback": 25})],
)
def test_speeds_and_times_match_osmnx_where_tags_are_not_joined(kigali, run, arguments):
    osmnx = pd.read_parquet(OSMNX)  # made by benchmarks/spatial_network/make_fixture.py speeds
    joined = kigali.edges["highway"].astype(object).str.contains(";")
    assert len(osmnx) == (~joined).sum() == 2795
    timed = kigali.add_edge_speeds(**arguments).add_edge_travel_times()
    both = osmnx.merge(timed.edges, on=["u", "v", "key"], validate="one_to_one")
    assert len(both) == len(osmnx)
    assert both["speed_kph"].to_numpy() == pytest.approx(both[f"speed_kph_{run}"].to_numpy(), rel=1e-12)
    assert both["travel_time"].to_numpy() == pytest.approx(both[f"travel_time_{run}"].to_numpy(), rel=1e-12)


# ----- walking and cycling


def test_flat_walking_speed_ignores_maxspeed(log):
    tagged = road([1000.0] * 4, highway=["primary", "steps", None, None], maxspeed=["80", None, "signals", "15"])
    walked = tagged.add_edge_speeds(fallback=4.5, use_maxspeed=False)
    assert speeds(walked) == [4.5] * 4
    assert not [m for m in log.messages if "could not be read" in m]


def test_cycling_speeds_per_road_type_ignore_maxspeed_and_averages():
    highway = ["primary", "primary", "steps", "track", "steps;track", None]
    net = road([100.0] * 6, highway=highway, maxspeed=["80", None, None, "30", None, None])
    cycled = net.add_edge_speeds(hwy_speeds={"primary": 18, "steps": 2}, fallback=12, use_maxspeed=False)
    assert speeds(cycled) == [18, 18, 2, 12, 7, 12]


def test_road_types_without_a_speed_raise_when_maxspeed_is_ignored():
    highway = ["primary", "steps", "track;path", None]
    net = road([100.0] * 4, highway=highway, maxspeed=["80", "5", "30", "15"], kind=["road"] * 3 + ["added"])
    with pytest.raises(ValueError, match="hwy_speeds.*fallback") as error:
        net.add_edge_speeds(hwy_speeds={"primary": 18}, use_maxspeed=False)
    for name in ("steps", "track", "path", "added"):
        assert name in str(error.value)
    assert "primary" not in str(error.value)


# ----- connections


CONNECTIONS = ["connection", "point_link", "component_link"]


@pytest.fixture
def connected():
    """A tagged and an untagged road type, one edge of each connection kind, and an added edge without a type."""
    return road(
        [100.0] * 6,
        highway=["primary", "track", None, None, None, None],
        maxspeed=["80", None, None, None, None, None],
        kind=["road", "road", *CONNECTIONS, "added"],
    )


def test_connection_speed_applies_to_connections_only(connected):
    driven = connected.add_edge_speeds(fallback=30, connection_speed=4.5)
    assert speeds(driven) == [80, 30, 4.5, 4.5, 4.5, 30]
    cycled = connected.add_edge_speeds(fallback=15, connection_speed=4.5, use_maxspeed=False)
    assert speeds(cycled) == [15, 15, 4.5, 4.5, 4.5, 15]
    # It is no road type's speed, so the overall mean leaves it out.
    assert speeds(connected.add_edge_speeds(connection_speed=4.5)) == [80, 80, 4.5, 4.5, 4.5, 80]


def test_connections_without_a_connection_speed(connected):
    assert speeds(connected.add_edge_speeds(fallback=30)) == [80, 30, 30, 30, 30, 30]
    assert speeds(connected.add_edge_speeds(hwy_speeds={"track": 20})) == [80, 20, 50, 50, 50, 50]
    assert speeds(connected.add_edge_speeds(fallback=5, use_maxspeed=False)) == [5] * 6
    with pytest.raises(ValueError, match="connection_speed") as error:
        connected.add_edge_speeds(hwy_speeds={"primary": 18, "track": 12}, use_maxspeed=False)
    for kind in [*CONNECTIONS, "added"]:
        assert kind in str(error.value)


def test_connection_speed_comes_before_a_connections_maxspeed_but_not_its_road_type():
    net = road([100.0] * 3, highway=["primary", None, "primary"], maxspeed=["80", "20", None])
    net = net.set_edge_attribute("kind", ["road", "connection", "connection"])
    assert speeds(net.add_edge_speeds(connection_speed=4.5)) == [80, 4.5, 80]
    assert speeds(net.add_edge_speeds()) == [80, 20, 80]


@pytest.mark.parametrize("use_maxspeed", [True, False])
@pytest.mark.parametrize("argument", ["fallback", "connection_speed"])
def test_network_of_points_gets_times_from_one_speed(argument, use_maxspeed):
    net = SpatialNetwork.from_points([(-1.95, 30.0), (-1.95, 30.01), (-1.94, 30.0)], k=2)
    timed = net.add_edge_speeds(**{argument: 3.6}, use_maxspeed=use_maxspeed).add_edge_travel_times()
    assert timed.edges["travel_time"].tolist() == pytest.approx(net.edges["length"].tolist())  # 3.6 km/h is 1 m/s


def test_metadata_records_walking_and_connection_arguments(connected, log):
    walked = connected.add_edge_speeds(fallback=5, use_maxspeed=False, connection_speed=np.float32(4.5))
    assert walked.metadata["speeds"] == {
        "arguments": {"hwy_speeds": None, "fallback": 5.0, "use_maxspeed": False, "connection_speed": 4.5},
        "counts": {
            "maxspeed": 0,
            "hwy_speeds": 0,
            "type_mean": 0,
            "fallback": 3,
            "overall_mean": 0,
            "connection_speed": 3,
        },
    }
    assert "connection_speed 3" in log.text


# ----- errors


def test_network_without_any_speed_raises_and_names_what_is_uncovered():
    net = road([100.0] * 3, highway=["track", "service;path", None], maxspeed=["signals", None, None])
    with pytest.raises(ValueError, match="hwy_speeds.*fallback") as error:
        net.add_edge_speeds()
    for name in ("track", "service", "path", "road"):
        assert name in str(error.value)
    with pytest.raises(ValueError, match="fallback"):
        net.add_edge_speeds(hwy_speeds={"motorway": 120})


@pytest.mark.parametrize("bad", [0, -5, np.nan, np.inf, None, "fast"])
def test_speeds_given_must_be_positive_and_finite(bad):
    net = road([100.0], highway="primary", maxspeed="50")
    with pytest.raises(ValueError, match="'motorway'.*positive"):
        net.add_edge_speeds(hwy_speeds={"motorway": bad})
    if bad is not None:
        with pytest.raises(ValueError, match="fallback.*positive"):
            net.add_edge_speeds(fallback=bad)
        with pytest.raises(ValueError, match="connection_speed.*positive"):
            net.add_edge_speeds(connection_speed=bad)


def test_travel_times_need_a_speed_on_every_edge():
    net = road([100.0, 100.0])
    with pytest.raises(ValueError, match="add_edge_speeds"):
        net.add_edge_travel_times()
    for bad in (np.nan, 0.0, -10.0):
        with pytest.raises(ValueError, match="1 edges.*speed_kph"):
            net.set_edge_attribute("speed_kph", [50.0, bad]).add_edge_travel_times()


# ----- running again, and speeds set by hand


def test_second_call_overwrites_the_first():
    net = road([1000.0, 1000.0], highway="primary", maxspeed=["50", None])
    first = net.add_edge_speeds(fallback=20, hwy_speeds={"primary": 100}).add_edge_travel_times()
    again = first.add_edge_speeds().add_edge_travel_times()
    pd.testing.assert_frame_equal(again.edges, net.add_edge_speeds().add_edge_travel_times().edges)
    assert again.metadata == net.add_edge_speeds().metadata
    assert speeds(again) == [50, 50]


def test_speeds_set_by_hand_are_used_for_travel_times():
    net = road([1000.0, 1000.0], highway="primary", maxspeed="50").add_edge_speeds()
    timed = net.set_edge_attribute("speed_kph", {(1, 2, 0): 10.0}).add_edge_travel_times()
    assert timed.edges["travel_time"].tolist() == pytest.approx([72.0, 360.0])


# ----- provenance


def test_metadata_records_the_arguments_and_the_edges_by_rule(log):
    highway = ["primary", "primary", "secondary", "track", "primary;secondary", "secondary;track", None]
    maxspeed = ["80", None, None, None, None, None, None]
    net = road([100.0] * 7, highway=highway, maxspeed=maxspeed)

    imputed = net.add_edge_speeds(hwy_speeds={"secondary": np.int64(40), "motorway": 120})
    assert imputed.metadata["speeds"] == {
        "arguments": {
            "hwy_speeds": {"secondary": 40.0, "motorway": 120.0},
            "fallback": None,
            "use_maxspeed": True,
            "connection_speed": None,
        },
        # primary;secondary needed the mean of primary, and secondary;track the overall mean.
        "counts": {
            "maxspeed": 1,
            "hwy_speeds": 1,
            "type_mean": 2,
            "fallback": 0,
            "overall_mean": 3,
            "connection_speed": 0,
        },
    }
    assert "type_mean 2" in log.text and "overall_mean 3" in log.text

    given = net.add_edge_speeds(fallback=20)
    arguments = {"hwy_speeds": None, "fallback": 20.0, "use_maxspeed": True, "connection_speed": None}
    assert given.metadata["speeds"]["arguments"] == arguments
    counts = {"maxspeed": 1, "hwy_speeds": 0, "type_mean": 1, "fallback": 5, "overall_mean": 0, "connection_speed": 0}
    assert given.metadata["speeds"]["counts"] == counts


def test_metadata_keeps_other_entries_and_counts_every_edge(kigali):
    metadata = kigali.add_edge_speeds(hwy_speeds={"service": 15}).metadata
    assert metadata["source"] == kigali.metadata["source"]
    assert sum(metadata["speeds"]["counts"].values()) == len(kigali.edges)
    assert metadata["speeds"]["counts"]["maxspeed"] == kigali.edges["maxspeed"].notna().sum()


# ----- the network around the new columns


def test_original_network_and_default_weight_do_not_change(kigali):
    edges, metadata = kigali.edges.copy(deep=True), kigali.metadata
    timed = kigali.add_edge_speeds().add_edge_travel_times()
    timed.shortest_path_lengths(timed.node_index[:2], weight="travel_time")
    pd.testing.assert_frame_equal(kigali.edges, edges)
    assert kigali.metadata == metadata
    assert timed.weight == "length"
    pd.testing.assert_frame_equal(timed.edges[edges.columns], edges)


def test_columns_survive_saving_and_networkx(kigali, tmp_path):
    timed = kigali.add_edge_speeds(hwy_speeds={"service": 15}).add_edge_travel_times()
    timed.save(tmp_path / "timed")
    for copy in (SpatialNetwork.load(tmp_path / "timed"), SpatialNetwork.from_networkx(timed.to_networkx())):
        keys = ["u", "v", "key"]
        columns = [*keys, "speed_kph", "travel_time"]
        expected = timed.edges[columns].sort_values(keys, ignore_index=True)
        pd.testing.assert_frame_equal(copy.edges[columns].sort_values(keys, ignore_index=True), expected)
        assert copy.metadata["speeds"] == timed.metadata["speeds"]


# ----- routing by time


@pytest.fixture
def two_ways_to_the_clinic():
    """A slow 1 km track from home to clinic A, a 2 km road to it over a junction, and clinic B 1.5 km away.

    The track takes 360 s, the road 120 s, and the road to clinic B 60 s.
    """
    nodes = pd.DataFrame({"x": [30.0, 30.005, 30.009, 29.99], "y": [-1.95, -1.945, -1.95, -1.95]})
    nodes.index = ["home", "junction", "clinic A", "clinic B"]
    edges = pd.DataFrame(
        {
            "u": ["home", "home", "junction", "home"],
            "v": ["clinic A", "junction", "clinic A", "clinic B"],
            "length": [1000.0, 1000.0, 1000.0, 1500.0],
            "highway": ["track", "primary", "primary", "trunk"],
        }
    )
    net = SpatialNetwork(nodes, edges, directed=False)
    return net.add_edge_speeds(hwy_speeds={"track": 10, "primary": 60, "trunk": 90}).add_edge_travel_times()


CLINICS = ["clinic A", "clinic B"]


def lengths_to_clinics(net, **weight):
    return net.shortest_path_lengths(["home"], CLINICS, **weight).loc["home"].to_dict()


def path_to_clinic_a(net, **weight):
    return net.shortest_paths(["home"], ["clinic A"], **weight)[0]


def reached_within_90(net, **weight):
    return net.reachable(["home"], 90, **weight).set_index("node_id")["distance"].to_dict()


def nearest_clinic(net, **weight):
    return net.nearest_by_network(["home"], CLINICS, **weight).set_index("target")["distance"].to_dict()


def clinics_within_90_and_150(net, **weight):
    return [net.count_within(["home"], CLINICS, limit, **weight).item() for limit in (90, 150)]


def table_within_150(net, **weight):
    return net.distance_table(["home"], CLINICS, max_distance=150, **weight).set_index("target")["distance"].to_dict()


def subnetwork_to_clinic_a(net, **weight):
    part, pairs = net.nearest_targets_subnetwork(["home"], ["clinic A"], return_pairs=True, **weight)
    return {**part.edges[["length", "travel_time"]].sum().to_dict(), "distance": pairs["distance"].item()}


@pytest.mark.parametrize(
    "answer, by_length, by_time",
    [
        pytest.param(
            lengths_to_clinics,
            {"clinic A": 1000, "clinic B": 1500},
            {"clinic A": 120, "clinic B": 60},
            id="shortest_path_lengths",
        ),
        pytest.param(path_to_clinic_a, ["home", "clinic A"], ["home", "junction", "clinic A"], id="shortest_paths"),
        pytest.param(reached_within_90, {"home": 0}, {"home": 0, "junction": 60, "clinic B": 60}, id="reachable"),
        pytest.param(nearest_clinic, {"clinic A": 1000}, {"clinic B": 60}, id="nearest_by_network"),
        pytest.param(clinics_within_90_and_150, [0, 0], [1, 2], id="count_within"),
        pytest.param(table_within_150, {}, {"clinic A": 120, "clinic B": 60}, id="distance_table"),
        pytest.param(
            subnetwork_to_clinic_a,
            {"length": 1000, "travel_time": 360, "distance": 1000},
            {"length": 2000, "travel_time": 120, "distance": 120},
            id="nearest_targets_subnetwork",
        ),
    ],
)
def test_routing_by_length_and_by_travel_time(two_ways_to_the_clinic, answer, by_length, by_time):
    assert answer(two_ways_to_the_clinic) == pytest.approx(by_length)
    assert answer(two_ways_to_the_clinic, weight="travel_time") == pytest.approx(by_time)


# ----- routing by time after inserting points


@pytest.fixture
def places(kigali):
    """Twenty places, each about 160 m north-east of a node."""
    near = kigali.nodes.iloc[:: len(kigali) // 20].head(20)
    lat, lon = near["y"].to_numpy() + 0.001, near["x"].to_numpy() + 0.001
    return pd.DataFrame({"place": [f"p{i}" for i in range(20)], "lat": lat, "lon": lon})


def test_routing_with_missing_times_names_the_methods_to_run(kigali, places):
    speeds_given = {"fallback": 30, "connection_speed": 4.5}
    inserted = kigali.add_edge_speeds(**speeds_given).add_edge_travel_times().insert_points(places, id_column="place")
    new = inserted.edges["kind"] == "connection"
    with pytest.raises(ValueError, match="add_edge_speeds.*add_edge_travel_times") as error:
        inserted.reachable(["p0"], 900, weight="travel_time")
    assert str(error.value).startswith(f"{new.sum()} edges have no 'travel_time'")

    again = inserted.add_edge_speeds(**speeds_given).add_edge_travel_times()
    assert set(again.edges.loc[new, "speed_kph"]) == {4.5}
    walked = again.edges.loc[new, "length"] / 1.25  # 4.5 km/h is 1.25 m/s
    assert again.edges.loc[new, "travel_time"].tolist() == pytest.approx(walked.tolist())
    assert len(again.reachable(["p0"], 900, weight="travel_time")) > 1


def test_routing_without_a_travel_time_column_names_the_methods_to_run():
    with pytest.raises(ValueError, match="'travel_time' is not an edge column.*add_edge_speeds.*add_edge_travel_times"):
        road([100.0]).reachable([0], 60, weight="travel_time")


def test_messages_for_other_missing_weights_do_not_name_the_speed_methods():
    net = road([100.0, 100.0]).set_edge_attribute("cost", {(0, 1, 0): 1.0})
    with pytest.raises(ValueError, match="^1 edges have no 'cost'; set it before using it as a weight$"):
        net.reachable([0], 60, weight="cost")
    with pytest.raises(ValueError, match="^The weight column 'toll' is not an edge column$"):
        net.reachable([0], 60, weight="toll")


def test_fifteen_minute_walk_from_inserted_places(kigali, places):
    net = kigali.insert_points(places, id_column="place")
    walkable = net.add_edge_speeds(fallback=4.5, use_maxspeed=False).add_edge_travel_times()
    walk = walkable.reachable(places["place"], 900, weight="travel_time", directed=False)

    metres = net.reachable(places["place"], 1125, directed=False)  # 15 minutes at 4.5 km/h, or 1.25 m/s
    assert len(walk) == len(metres) > len(places)
    both = walk.merge(metres, on=["origin", "node_id"], suffixes=("_s", "_m"), validate="one_to_one")
    assert len(both) == len(walk)
    assert both["distance_s"].to_numpy() == pytest.approx(both["distance_m"].to_numpy() / 1.25)
