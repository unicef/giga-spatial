import math
import warnings

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

from gigaspatial.processing.geodesy import (
    EARTH_RADIUS_M,
    WGS84,
    GreatCircleIndex,
    chord_to_meters,
    haversine,
    line_lengths,
    meters_to_chord,
)
from gigaspatial.processing.network.points import cross_set_links

ITU_RADIUS_M = 6_371_000.0


def test_constants():
    assert EARTH_RADIUS_M == 6_371_009.0
    assert WGS84 == "EPSG:4326"


def test_haversine_earth_radius_override():
    assert haversine(0.0, 0.0, 1.0, 0.0, earth_radius_m=ITU_RADIUS_M) == pytest.approx(
        math.pi / 180 * ITU_RADIUS_M
    )


def test_haversine_antipodes_are_half_the_circumference():
    assert haversine(10.0, 20.0, -10.0, -160.0) == pytest.approx(math.pi * EARTH_RADIUS_M)
    assert haversine(40.9, -37.4, -40.9, 142.6) == pytest.approx(math.pi * EARTH_RADIUS_M)


def test_haversine_pairs_series_by_position_not_index():
    lat1 = pd.Series([0.0, 0.0], index=[10, 20])
    lon1 = pd.Series([0.0, 0.0], index=[10, 20])
    lat2 = pd.Series([1.0, 2.0], index=[20, 30])
    lon2 = pd.Series([0.0, 0.0], index=[20, 30])
    distances = haversine(lat1, lon1, lat2, lon2)
    assert isinstance(distances, np.ndarray)
    assert distances == pytest.approx(np.array([1.0, 2.0]) * math.pi / 180 * EARTH_RADIUS_M)


def test_line_lengths_earth_radius_override():
    line = LineString([(30.0, -1.95), (30.001, -1.95), (30.001, -1.949)])
    default = line_lengths([line])[0]
    itu = line_lengths([line], earth_radius_m=ITU_RADIUS_M)[0]
    assert itu == pytest.approx(default * ITU_RADIUS_M / EARTH_RADIUS_M)


def test_chord_round_trip_with_earth_radius_override():
    meters = np.array([1.0, 1_000.0, 2_000_000.0])
    chord = meters_to_chord(meters, earth_radius_m=ITU_RADIUS_M)
    assert chord_to_meters(chord, earth_radius_m=ITU_RADIUS_M) == pytest.approx(meters)
    assert chord_to_meters(2.0, earth_radius_m=ITU_RADIUS_M) == pytest.approx(math.pi * ITU_RADIUS_M)


@pytest.mark.parametrize("earth_radius_m", [EARTH_RADIUS_M, ITU_RADIUS_M])
def test_meters_to_chord_clamps_at_half_the_circumference(earth_radius_m):
    half = math.pi * earth_radius_m
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert meters_to_chord(half, earth_radius_m=earth_radius_m) == 2.0
        assert meters_to_chord(1.5 * half, earth_radius_m=earth_radius_m) == 2.0
        assert meters_to_chord(np.inf, earth_radius_m=earth_radius_m) == 2.0
        assert 2.0 - 1e-6 < meters_to_chord(half - 1.0, earth_radius_m=earth_radius_m) < 2.0
        chords = meters_to_chord(
            np.array([half - 1.0, half, 1.5 * half, np.inf]), earth_radius_m=earth_radius_m
        )
    assert chords[0] < 2.0
    assert chords[1:].tolist() == [2.0, 2.0, 2.0]


def test_cross_set_links_beyond_half_the_circumference_finds_every_target():
    target_lat = np.array([0.0, 0.0, 45.0, -10.0])
    target_lon = np.array([0.5, 180.0, 90.0, -170.0])
    rows, targets, _ = cross_set_links(
        np.array([0.0]),
        np.array([0.0]),
        target_lat,
        target_lon,
        connect="distance",
        k=1,
        max_distance=2 * math.pi * EARTH_RADIUS_M,
    )
    assert rows.tolist() == [0, 0, 0, 0]
    assert sorted(targets.tolist()) == [0, 1, 2, 3]


def _ids(case, indices):
    return [case.target_ids[i] for i in np.atleast_1d(indices)]


def test_great_circle_index_k1_finds_the_nearest_target_on_the_sphere(great_circle_case):
    case = great_circle_case
    index = GreatCircleIndex(case.target_lat, case.target_lon)
    distances, indices = index.query(case.query_lat, case.query_lon)
    assert distances.shape == indices.shape == (2,)
    assert _ids(case, indices) == case.nearest
    expected = haversine(
        case.query_lat, case.query_lon, case.target_lat[indices], case.target_lon[indices]
    )
    np.testing.assert_allclose(distances, expected, rtol=0, atol=1e-6)


def test_great_circle_index_k_above_one_returns_rows_nearest_first(great_circle_case):
    case = great_circle_case
    index = GreatCircleIndex(case.target_lat, case.target_lon)
    distances, indices = index.query(case.query_lat, case.query_lon, k=2)
    assert distances.shape == indices.shape == (2, 2)
    assert [_ids(case, row) for row in indices] == [list(o[:2]) for o in case.nearest_first]
    assert (np.diff(distances, axis=1) > 0).all()


@pytest.mark.parametrize("k", [4, 10])
def test_great_circle_index_k_above_m_returns_every_target(great_circle_case, k):
    case = great_circle_case
    index = GreatCircleIndex(case.target_lat, case.target_lon)
    distances, indices = index.query(case.query_lat, case.query_lon, k=k)
    assert distances.shape == indices.shape == (2, 4)
    assert [_ids(case, row) for row in indices] == [list(o) for o in case.nearest_first]


def test_great_circle_index_single_target_with_k_above_one_stays_2d():
    distances, indices = GreatCircleIndex([0.0], [0.0]).query([0.0, 1.0], [0.0, 0.0], k=3)
    assert distances.shape == indices.shape == (2, 1)
    assert indices.tolist() == [[0], [0]]


def test_great_circle_index_max_distance_marks_missing_neighbours(great_circle_case):
    case = great_circle_case
    index = GreatCircleIndex(case.target_lat, case.target_lon)
    distances, indices = index.query(case.query_lat, case.query_lon, max_distance_m=40_000.0)
    assert indices.tolist() == [-1, case.target_ids.index("across")]
    assert distances[0] == np.inf
    assert np.isfinite(distances[1])

    distances, indices = index.query(case.query_lat, case.query_lon, k=3, max_distance_m=50_000.0)
    assert _ids(case, indices[0][:1]) == ["east"]
    assert indices[0][1:].tolist() == [-1, -1]
    assert _ids(case, indices[1][:2]) == ["across", "same_side"]
    assert indices[1][2] == -1
    assert (distances[indices == -1] == np.inf).all()


def test_great_circle_index_max_distance_includes_a_neighbour_at_the_limit():
    index = GreatCircleIndex([0.0], [0.0])
    _, indices = index.query([0.0], [180.0], max_distance_m=math.pi * EARTH_RADIUS_M)
    assert indices.tolist() == [0]


def test_great_circle_index_empty_index():
    index = GreatCircleIndex([], [])
    distances, indices = index.query([0.0, 1.0], [0.0, 1.0])
    assert distances.tolist() == [np.inf, np.inf]
    assert indices.tolist() == [-1, -1]

    distances, indices = index.query([0.0, 1.0], [0.0, 1.0], k=3)
    assert distances.shape == indices.shape == (2, 0)


def test_great_circle_index_empty_query():
    index = GreatCircleIndex([0.0], [0.0])
    distances, indices = index.query([], [])
    assert distances.shape == indices.shape == (0,)
    distances, indices = index.query([], [], k=2)
    assert distances.shape == indices.shape == (0, 1)


@pytest.mark.parametrize("k", [True, False, 0, -1, 1.0, 2.5, "1", None])
def test_great_circle_index_rejects_bad_k(k):
    with pytest.raises(ValueError, match="k"):
        GreatCircleIndex([0.0], [0.0]).query([0.0], [0.0], k=k)


def test_great_circle_index_accepts_numpy_integer_k():
    _, indices = GreatCircleIndex([0.0, 1.0], [0.0, 0.0]).query([0.0], [0.0], k=np.int64(2))
    assert indices.tolist() == [[0, 1]]


def test_great_circle_index_earth_radius_override():
    index = GreatCircleIndex([1.0], [0.0], earth_radius_m=ITU_RADIUS_M)
    distances, _ = index.query([0.0], [0.0])
    assert distances[0] == pytest.approx(math.pi / 180 * ITU_RADIUS_M, rel=1e-12)

    _, indices = index.query([0.0], [0.0], max_distance_m=math.pi / 180 * ITU_RADIUS_M - 1.0)
    assert indices.tolist() == [-1]


@pytest.mark.parametrize(
    "lat, lon, rows",
    [
        ([np.nan, 0.0, 1.0], [0.0, 0.0, 0.0], 1),
        ([0.0, 0.0, 1.0], [0.0, np.inf, -np.inf], 2),
        ([None, np.nan, 1.0], [0.0, np.nan, np.nan], 3),
    ],
)
def test_great_circle_index_rejects_non_finite_targets(lat, lon, rows):
    with pytest.raises(ValueError, match=f"{rows} of 3"):
        GreatCircleIndex(lat, lon)


def test_great_circle_index_rejects_non_finite_queries():
    index = GreatCircleIndex([0.0], [0.0])
    with pytest.raises(ValueError, match="2 of 3"):
        index.query([0.0, np.nan, 1.0], [0.0, 0.0, np.inf])
    with pytest.raises(ValueError, match="1 of 1"):
        GreatCircleIndex([], []).query([np.nan], [0.0])
