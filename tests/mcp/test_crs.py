"""Tests for input CRS guarding and metric CRS selection without EPSG:3857 fallback."""

from __future__ import annotations

import math

import geopandas as gpd
import pandas as pd
import pyproj
import pytest
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient

from gigaspatial.mcp.crs import (
    buffer_geometries_meters,
    geodesic_area_km2,
    normalize_csv_points,
    normalize_geodataframe_crs,
    select_metric_crs,
)
from gigaspatial.mcp.errors import McpToolError


def test_csv_without_crs_assumes_epsg4326_with_warning():
    df = pd.DataFrame(
        {
            "name": ["a", "b", "c"],
            "latitude": [-1.95, -1.96, None],
            "longitude": [30.06, 30.07, 30.08],
        }
    )
    res = normalize_csv_points(df)

    assert res.crs == "EPSG:4326"
    assert res.gdf.crs == pyproj.CRS.from_epsg(4326)
    assert len(res.gdf) == 3
    assert res.rows_without_coordinates == 1
    assert res.gdf.geometry.iloc[2] is None
    assert res.coordinate_columns == ("latitude", "longitude")
    codes = {w.code for w in res.warnings}
    assert codes == {"crs_assumed", "rows_without_coordinates"}


def test_csv_without_crs_refuses_out_of_degree_coordinates_without_leaking_values():
    secret_easting = 842913.456
    secret_northing = 9784123.789
    df = pd.DataFrame(
        {
            "lat": [secret_northing],
            "lon": [secret_easting],
        }
    )
    with pytest.raises(McpToolError) as exc_info:
        normalize_csv_points(df)
    assert exc_info.value.code == "crs_missing"
    # No cell value may appear in the error message
    assert "842913" not in str(exc_info.value)
    assert "9784123" not in str(exc_info.value)


def test_csv_with_non_numeric_coordinate_does_not_leak_cell_value():
    df = pd.DataFrame(
        {
            "lat": [-1.95, "PRIVATE_COORDINATE_MARKER"],
            "lon": [30.06, 30.07],
        }
    )
    with pytest.raises(McpToolError) as exc_info:
        normalize_csv_points(df)
    assert exc_info.value.code == "invalid_file"
    assert "PRIVATE_COORDINATE_MARKER" not in str(exc_info.value)


def test_csv_with_explicit_projected_crs_reprojects_to_epsg4326_without_assumed_warning():
    # Kigali roughly at lon=30.06, lat=-1.95 in UTM zone 36S (EPSG:32736)
    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32736", always_xy=True)
    easting, northing = transformer.transform(30.06, -1.95)
    df = pd.DataFrame({"x": [easting], "y": [northing]})

    res = normalize_csv_points(df, latitude_column="y", longitude_column="x", crs="EPSG:32736")

    assert res.crs == "EPSG:4326"
    assert res.warnings == ()
    pt = res.gdf.geometry.iloc[0]
    assert math.isclose(pt.x, 30.06, abs_tol=1e-5)
    assert math.isclose(pt.y, -1.95, abs_tol=1e-5)


def test_csv_missing_coordinate_columns_returns_coordinates_not_found():
    long_secret = "SECRET_LONG_" + "x" * 70
    ctrl_secret = "SECRET_CTRL\nCOL"
    df = pd.DataFrame({"school_name": ["A"], long_secret: [120], ctrl_secret: [1]})

    with pytest.raises(McpToolError) as exc_info:
        normalize_csv_points(df)
    assert exc_info.value.code == "coordinates_not_found"
    msg = str(exc_info.value)
    assert "school_name" in msg
    assert "column_1" in msg
    assert "column_2" in msg
    assert "SECRET_LONG_" not in msg
    assert "SECRET_CTRL" not in msg


def test_non_csv_without_crs_never_guesses():
    gdf = gpd.GeoDataFrame({"name": ["a"]}, geometry=[Point(30.06, -1.95)])

    with pytest.raises(McpToolError) as exc_info:
        normalize_geodataframe_crs(gdf)
    assert exc_info.value.code == "crs_missing"


def test_non_csv_with_explicit_crs_reprojects_to_epsg4326():
    gdf_utm = gpd.GeoDataFrame(
        {"name": ["kigali"]},
        geometry=[Point(30.06, -1.95)],
        crs="EPSG:4326",
    ).to_crs("EPSG:32736")
    # Strip CRS to simulate missing .prj, then provide explicit crs
    gdf_no_crs = gdf_utm.set_crs(None, allow_override=True)

    res = normalize_geodataframe_crs(gdf_no_crs, crs="EPSG:32736")
    assert res.crs == "EPSG:4326"
    assert res.warnings == ()
    pt = res.gdf.geometry.iloc[0]
    assert math.isclose(pt.x, 30.06, abs_tol=1e-5)
    assert math.isclose(pt.y, -1.95, abs_tol=1e-5)


def test_non_csv_conflicting_explicit_crs_is_invalid_argument():
    gdf = gpd.GeoDataFrame({"name": ["a"]}, geometry=[Point(30.06, -1.95)], crs="EPSG:4326")

    with pytest.raises(McpToolError) as exc_info:
        normalize_geodataframe_crs(gdf, crs="EPSG:32736")
    assert exc_info.value.code == "invalid_argument"

    # OGC:CRS84 (RFC 7946 GeoJSON) is WGS84-equivalent and accepts crs="EPSG:4326"
    gdf_crs84 = gpd.GeoDataFrame({"name": ["a"]}, geometry=[Point(30.06, -1.95)], crs="OGC:CRS84")
    res = normalize_geodataframe_crs(gdf_crs84, crs="EPSG:4326")
    assert res.crs == "EPSG:4326"
    assert res.warnings == ()


def test_non_csv_claimed_epsg4326_with_projected_values_fails_without_leaking():
    gdf = gpd.GeoDataFrame({"name": ["a"]}, geometry=[Point(500123.0, 9784567.0)], crs="EPSG:4326")

    with pytest.raises(McpToolError) as exc_info:
        normalize_geodataframe_crs(gdf)
    assert exc_info.value.code == "crs_missing"
    assert "500123" not in str(exc_info.value)
    assert "9784567" not in str(exc_info.value)


def test_metric_crs_guard_never_falls_back_to_epsg3857():
    # Local Rwanda points -> UTM
    rwanda = gpd.GeoDataFrame(geometry=[Point(30.06, -1.95)], crs="EPSG:4326")
    crs_rwanda = select_metric_crs(rwanda)
    assert crs_rwanda != pyproj.CRS.from_epsg(3857)
    assert crs_rwanda.is_projected

    # High-latitude / polar points (where UTM fails and geo.py falls back to EPSG:3857)
    polar = gpd.GeoDataFrame(geometry=[Point(15.0, 86.0)], crs="EPSG:4326")
    crs_polar = select_metric_crs(polar)
    assert crs_polar != pyproj.CRS.from_epsg(3857)
    assert crs_polar.is_projected

    # Wide multi-zone points (spanning > 6 degrees longitude)
    wide = gpd.GeoDataFrame(geometry=[Point(10.0, 60.0), Point(30.0, 60.0)], crs="EPSG:4326")
    crs_wide = select_metric_crs(wide)
    assert crs_wide != pyproj.CRS.from_epsg(3857)
    assert crs_wide.is_projected

    # Buffering at 60 deg N must match true metric radius (~pi * r^2), NOT Web Mercator (4x distorted)
    high_lat = gpd.GeoDataFrame(geometry=[Point(10.0, 60.0)], crs="EPSG:4326")
    buffered = buffer_geometries_meters(high_lat, 1_000.0)
    area_km2 = geodesic_area_km2(buffered.geometry.iloc[0])
    expected_circle_km2 = math.pi * (1.0**2)
    assert math.isclose(area_km2, expected_circle_km2, rel_tol=0.02)

    # Duplicate DataFrame index must work cleanly in buffer_geometries_meters
    dup_idx = gpd.GeoDataFrame(
        {"v": [1, 2, 3]},
        geometry=[Point(30.06, -1.95), None, Point(30.07, -1.96)],
        index=[0, 0, 0],
        crs="EPSG:4326",
    )
    dup_buf = buffer_geometries_meters(dup_idx, 500.0)
    assert dup_buf.geometry.iloc[0] is not None
    assert dup_buf.geometry.iloc[1] is None
    assert dup_buf.geometry.iloc[2] is not None


def test_metric_crs_guard_refuses_missing_crs():
    gdf = gpd.GeoDataFrame(geometry=[Point(30.06, -1.95)])
    with pytest.raises(McpToolError) as exc_info:
        select_metric_crs(gdf)
    assert exc_info.value.code == "crs_missing"


def test_geodesic_area_km2_matches_known_equatorial_degree_square():
    # 1 deg x 1 deg square centered on equator is ~12,309 km2
    poly = Polygon([(30.0, -0.5), (31.0, -0.5), (31.0, 0.5), (30.0, 0.5), (30.0, -0.5)])
    area = geodesic_area_km2(poly)
    assert 12_250.0 < area < 12_370.0

    # Oppositely wound MultiPolygon parts must add rather than cancel
    poly2 = Polygon([(32.0, -0.5), (33.0, -0.5), (33.0, 0.5), (32.0, 0.5), (32.0, -0.5)])
    mixed_multi = MultiPolygon([orient(poly, sign=1.0), orient(poly2, sign=-1.0)])
    assert math.isclose(geodesic_area_km2(mixed_multi), 2.0 * area, rel_tol=1e-4)

    # Polygon with a hole subtracts the hole area regardless of winding
    hole = [(30.25, -0.25), (30.75, -0.25), (30.75, 0.25), (30.25, 0.25), (30.25, -0.25)]
    with_hole = Polygon(poly.exterior.coords, holes=[hole])
    assert math.isclose(geodesic_area_km2(with_hole), 0.75 * area, rel_tol=0.01)
