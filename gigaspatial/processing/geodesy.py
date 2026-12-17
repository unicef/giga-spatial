"""Great-circle distances, unit vectors and chords on a spherical Earth.

Lengths default to the 6,371,009 m radius osmnx uses for road lengths. ITU-R
code and the distances that feed it pass ``earth_radius_m=6_371_000.0``.
"""

import numpy as np
import pandas as pd
import shapely

EARTH_RADIUS_M = 6_371_009.0
WGS84 = "EPSG:4326"


def haversine(lat1, lon1, lat2, lon2, *, earth_radius_m: float = EARTH_RADIUS_M) -> np.ndarray:
    """Great-circle distance in meters between coordinates in decimal degrees.

    Inputs become float64 arrays first, so pandas Series pair up by position,
    not by index.
    """
    y1 = np.deg2rad(np.asarray(lat1, dtype=np.float64))
    y2 = np.deg2rad(np.asarray(lat2, dtype=np.float64))
    dy = y2 - y1
    dx = np.deg2rad(np.asarray(lon2, dtype=np.float64)) - np.deg2rad(np.asarray(lon1, dtype=np.float64))
    h = np.sin(dy / 2) ** 2 + np.cos(y1) * np.cos(y2) * np.sin(dx / 2) ** 2
    return 2 * np.arcsin(np.sqrt(np.minimum(1.0, h))) * earth_radius_m


def line_lengths(geometries, *, earth_radius_m: float = EARTH_RADIUS_M) -> np.ndarray:
    """Great-circle length in meters along each line in EPSG:4326; NaN where the geometry is missing."""
    geoms = np.asarray(geometries, dtype=object)
    out = np.full(len(geoms), np.nan)
    present = ~pd.isna(geoms)
    if not present.any():
        return out
    coords, index = shapely.get_coordinates(geoms[present], return_index=True)
    same_line = index[1:] == index[:-1]
    segments = haversine(
        coords[:-1, 1], coords[:-1, 0], coords[1:, 1], coords[1:, 0], earth_radius_m=earth_radius_m
    )
    out[present] = np.bincount(
        index[1:][same_line], weights=segments[same_line], minlength=int(present.sum())
    )
    return out


def unit_vectors(lat, lon) -> np.ndarray:
    """Points on the unit sphere, so a KD-tree on them orders neighbours by great-circle distance."""
    y = np.deg2rad(np.asarray(lat, dtype=np.float64))
    x = np.deg2rad(np.asarray(lon, dtype=np.float64))
    cos_y = np.cos(y)
    return np.column_stack([cos_y * np.cos(x), cos_y * np.sin(x), np.sin(y)])


def chord_to_meters(chord, *, earth_radius_m: float = EARTH_RADIUS_M) -> np.ndarray:
    """Great-circle meters for a chord length between unit vectors."""
    return 2 * earth_radius_m * np.arcsin(np.clip(np.asarray(chord) / 2, 0.0, 1.0))


def meters_to_chord(meters, *, earth_radius_m: float = EARTH_RADIUS_M) -> np.ndarray:
    """Chord length between unit vectors for a great-circle distance in meters.

    Distances of half the circumference or more, including infinity, give 2.0,
    the diameter of the unit sphere.
    """
    angle = np.asarray(meters, dtype=np.float64) / (2.0 * earth_radius_m)
    return 2.0 * np.sin(np.minimum(angle, np.pi / 2.0))
