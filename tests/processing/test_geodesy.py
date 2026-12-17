import math
import warnings

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

from gigaspatial.processing.geodesy import (
    EARTH_RADIUS_M,
    WGS84,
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
