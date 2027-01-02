import logging
import math

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

import gigaspatial
import gigaspatial.processing
from gigaspatial.processing import geo as geo_module
from gigaspatial.processing.geo import (
    add_area_in_meters,
    aggregate_points_to_zones,
    aggregate_polygons_to_zones,
    annotate_with_admin_regions,
    buffer_geodataframe,
    calculate_distance,
    estimate_utm_crs_with_fallback,
    map_points_within_polygons,
)
from gigaspatial.processing.geodesy import EARTH_RADIUS_M, haversine


def _make_zones() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "zone_id": ["z1", "z2"],
            "zone_tag": ["alpha", "beta"],
            "geometry": [
                Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]),
                Polygon([(2, 2), (2, 3), (3, 3), (3, 2)]),
            ],
        },
        crs="EPSG:4326",
    )


@pytest.mark.parametrize("predicate", ["within", "intersects"])
def test_point_totals_with_categorical_zone_ids(predicate):
    zones = _make_zones()
    zones["zone_id"] = zones["zone_id"].astype("category")
    points = gpd.GeoDataFrame(
        {"value": [0.0], "samples": [1]}, geometry=[Point(0.5, 0.5)], crs=zones.crs
    )

    result = aggregate_points_to_zones(
        points,
        zones,
        value_columns=["value", "samples"],
        aggregation={"value": "sum", "samples": "count"},
        point_zone_predicate=predicate,
    )

    pd.testing.assert_series_equal(result["zone_id"], zones["zone_id"])
    assert result.loc[0, "value"] == 0
    assert pd.isna(result.loc[1, "value"])
    assert result["samples"].tolist() == [1, 0]

    counts = aggregate_points_to_zones(points, zones, point_zone_predicate=predicate)
    assert counts["point_count"].tolist() == [1, 0]


@pytest.mark.parametrize("predicate", ["intersects", "within", "fractional"])
def test_polygon_totals_with_categorical_zone_ids(predicate):
    zones = _make_zones()
    zones["zone_id"] = zones["zone_id"].astype("category")
    polygons = gpd.GeoDataFrame(
        {"value": [0.0]},
        geometry=[Polygon([(0.2, 0.2), (0.2, 0.4), (0.4, 0.4), (0.4, 0.2)])],
        crs=zones.crs,
    )

    result = aggregate_polygons_to_zones(
        polygons, zones, value_columns="value", aggregation="sum", predicate=predicate
    )

    pd.testing.assert_series_equal(result["zone_id"], zones["zone_id"])
    assert result.loc[0, "value"] == 0
    assert pd.isna(result.loc[1, "value"])

    counts = aggregate_polygons_to_zones(polygons, zones, predicate=predicate)
    assert counts["polygon_count"].tolist() == [1, 0]


def test_aggregate_points_to_zones_count_without_value_columns():
    zones = _make_zones()
    pts = gpd.GeoDataFrame(
        {"tests": [10.0, np.nan], "geometry": [Point(0.5, 0.5), Point(0.6, 0.6)]},
        crs="EPSG:4326",
    )

    result = aggregate_points_to_zones(
        pts, zones, aggregation="count", zone_id_column="zone_id", drop_geometry=True
    )

    assert list(result.columns) == ["zone_id", "zone_tag", "point_count"]
    by_zone = result.set_index("zone_id")["point_count"]
    assert by_zone["z1"] == 2
    assert by_zone["z2"] == 0


def test_aggregate_points_to_zones_count_with_single_value_column():
    zones = _make_zones()
    pts = gpd.GeoDataFrame(
        {
            "tests": [10.0, np.nan, 20.0],
            "geometry": [Point(0.4, 0.4), Point(0.5, 0.5), Point(0.6, 0.6)],
        },
        crs="EPSG:4326",
    )

    result = aggregate_points_to_zones(
        pts,
        zones,
        value_columns="tests",
        aggregation="count",
        zone_id_column="zone_id",
        drop_geometry=True,
    )

    assert list(result.columns) == ["zone_id", "zone_tag", "tests"]
    by_zone = result.set_index("zone_id")["tests"]
    assert by_zone["z1"] == pytest.approx(2.0)
    assert by_zone["z2"] == pytest.approx(0.0)


def test_aggregate_points_to_zones_count_with_multiple_value_columns():
    zones = _make_zones()
    pts = gpd.GeoDataFrame(
        {
            "a": [1.0, np.nan],
            "b": ["x", "y"],
            "geometry": [Point(0.4, 0.4), Point(0.6, 0.6)],
        },
        crs="EPSG:4326",
    )

    result = aggregate_points_to_zones(
        pts,
        zones,
        value_columns=["a", "b"],
        aggregation="count",
        zone_id_column="zone_id",
        drop_geometry=True,
    )

    by_zone = result.set_index("zone_id")
    assert by_zone.loc["z1", "a"] == pytest.approx(1.0)
    assert by_zone.loc["z2", "a"] == pytest.approx(0.0)
    assert by_zone.loc["z1", "b"] == pytest.approx(2.0)
    assert by_zone.loc["z2", "b"] == pytest.approx(0.0)


def test_aggregate_points_to_zones_non_aggregated_zone_column_collision_safe():
    zones = _make_zones()
    pts = gpd.GeoDataFrame(
        {
            "tests": [10.0, 20.0],
            "zone_tag": ["pt1", "pt2"],
            "geometry": [Point(0.4, 0.4), Point(0.6, 0.6)],
        },
        crs="EPSG:4326",
    )

    result = aggregate_points_to_zones(
        pts,
        zones,
        value_columns="tests",
        aggregation="sum",
        zone_id_column="zone_id",
        drop_geometry=True,
    )

    by_zone = result.set_index("zone_id")
    assert by_zone.loc["z1", "zone_tag"] == "alpha"
    assert by_zone.loc["z1", "tests"] == pytest.approx(30.0)


@pytest.mark.parametrize("predicate", ["intersects", "within", "fractional"])
def test_aggregate_polygons_to_zones_count_without_value_columns_and_non_mutation(predicate):
    zones = _make_zones()
    polys = gpd.GeoDataFrame(
        {
            "val": [5.0, 10.0],
            "geometry": [
                Polygon([(0.2, 0.2), (0.2, 0.4), (0.4, 0.4), (0.4, 0.2)]),
                Polygon([(0.5, 0.5), (0.5, 0.8), (0.8, 0.8), (0.8, 0.5)]),
            ],
        },
        crs="EPSG:4326",
    )
    original_cols = list(polys.columns)
    original_copy = polys.copy()

    result = aggregate_polygons_to_zones(
        polys,
        zones,
        value_columns=None,
        aggregation="count",
        predicate=predicate,
        zone_id_column="zone_id",
        drop_geometry=True,
    )

    assert list(polys.columns) == original_cols
    assert polys.equals(original_copy)
    assert list(result.columns) == ["zone_id", "zone_tag", "polygon_count"]
    by_zone = result.set_index("zone_id")["polygon_count"]
    assert by_zone["z1"] == 2
    assert by_zone["z2"] == 0


def test_aggregate_polygons_to_zones_count_output_column_and_suffix_and_defaults():
    zones = _make_zones()
    polys = gpd.GeoDataFrame(
        {
            "val": [5.0, 15.0],
            "geometry": [
                Polygon([(0.2, 0.2), (0.2, 0.4), (0.4, 0.4), (0.4, 0.2)]),
                Polygon([(0.5, 0.5), (0.5, 0.8), (0.8, 0.8), (0.8, 0.5)]),
            ],
        },
        crs="EPSG:4326",
    )

    # Default aggregation when omitted: "count" if value_columns is None, "sum" otherwise
    cnt_default = aggregate_polygons_to_zones(
        polys, zones, output_suffix="_n", drop_geometry=True
    )
    assert "polygon_count_n" in cnt_default.columns
    assert cnt_default.set_index("zone_id").loc["z1", "polygon_count_n"] == 2

    cnt_explicit = aggregate_polygons_to_zones(
        polys,
        zones,
        value_columns=None,
        aggregation="count",
        output_column="custom_cnt",
        drop_geometry=True,
    )
    assert "custom_cnt" in cnt_explicit.columns
    assert cnt_explicit.set_index("zone_id").loc["z1", "custom_cnt"] == 2

    sum_default = aggregate_polygons_to_zones(
        polys,
        zones,
        value_columns="val",
        output_column="total_val",
        drop_geometry=True,
    )
    by_zone = sum_default.set_index("zone_id")["total_val"]
    assert by_zone["z1"] == pytest.approx(20.0)
    assert np.isnan(by_zone["z2"])


def test_aggregate_polygons_to_zones_validation_errors():
    zones = _make_zones()
    polys = gpd.GeoDataFrame(
        {
            "a": [1.0],
            "b": [2.0],
            "geometry": [Polygon([(0.2, 0.2), (0.2, 0.4), (0.4, 0.4), (0.4, 0.2)])],
        },
        crs="EPSG:4326",
    )

    with pytest.raises(ValueError, match="value_columns"):
        aggregate_polygons_to_zones(polys, zones, value_columns=None, aggregation="sum")

    with pytest.raises(ValueError, match="output_column"):
        aggregate_polygons_to_zones(
            polys,
            zones,
            value_columns=["a", "b"],
            aggregation="sum",
            output_column="single",
        )


def test_aggregate_polygons_to_zones_empty_and_non_overlapping_preserve_columns():
    zones = _make_zones()
    empty_polys = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    far_polys = gpd.GeoDataFrame(
        {
            "val": [10.0],
            "geometry": [Polygon([(10, 10), (10, 11), (11, 11), (11, 10)])],
        },
        crs="EPSG:4326",
    )

    for polys in (empty_polys, far_polys):
        cnt = aggregate_polygons_to_zones(
            polys, zones, value_columns=None, aggregation="count", drop_geometry=True
        )
        assert list(cnt.columns) == ["zone_id", "zone_tag", "polygon_count"]
        assert "geometry" not in cnt.columns
        assert list(cnt["polygon_count"]) == [0, 0]

        val_cnt = aggregate_polygons_to_zones(
            polys,
            zones,
            value_columns="val",
            aggregation="count",
            output_suffix="_c",
            drop_geometry=True,
        )
        assert list(val_cnt.columns) == ["zone_id", "zone_tag", "val_c"]
        assert list(val_cnt["val_c"]) == [0, 0]

        for pred in ("intersects", "fractional"):
            val_sum = aggregate_polygons_to_zones(
                polys,
                zones,
                value_columns="val",
                aggregation="sum",
                predicate=pred,
                output_column="val_sum",
                drop_geometry=True,
            )
            assert list(val_sum.columns) == ["zone_id", "zone_tag", "val_sum"]
            assert val_sum["val_sum"].isna().all()


@pytest.mark.parametrize("method", ["mean", "median", "max", "min", "count"])
def test_aggregate_polygons_to_zones_fractional_rejects_non_sum_string(method):
    zones = _make_zones()
    polys = gpd.GeoDataFrame(
        {
            "val": [10.0],
            "geometry": [Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])],
        },
        crs="EPSG:4326",
    )

    with pytest.raises(ValueError) as exc_info:
        aggregate_polygons_to_zones(
            polys,
            zones,
            value_columns="val",
            aggregation=method,
            predicate="fractional",
            drop_geometry=True,
        )

    msg = str(exc_info.value)
    assert method in msg
    assert "sum" in msg
    assert "intersects" in msg
    assert "within" in msg


def test_aggregate_polygons_to_zones_fractional_rejects_non_sum_dict_and_empty_input():
    zones = _make_zones()
    polys = gpd.GeoDataFrame(
        {
            "a": [10.0],
            "b": [20.0],
            "geometry": [Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])],
        },
        crs="EPSG:4326",
    )
    empty_polys = gpd.GeoDataFrame(
        {"a": pd.Series(dtype=float), "b": pd.Series(dtype=float), "geometry": []},
        crs="EPSG:4326",
    )

    for input_polys in (polys, empty_polys):
        with pytest.raises(ValueError) as exc_info:
            aggregate_polygons_to_zones(
                input_polys,
                zones,
                value_columns=["a", "b"],
                aggregation={"a": "sum", "b": "mean"},
                predicate="fractional",
                drop_geometry=True,
            )
        msg = str(exc_info.value)
        assert "mean" in msg
        assert "sum" in msg
        assert "intersects" in msg
        assert "within" in msg

    with pytest.raises(ValueError, match="median"):
        aggregate_polygons_to_zones(
            empty_polys,
            zones,
            value_columns="a",
            aggregation="median",
            predicate="fractional",
            drop_geometry=True,
        )


def test_aggregate_polygons_to_zones_fractional_sum_and_count_unchanged():
    zones = gpd.GeoDataFrame(
        {
            "zone_id": ["left", "right"],
            "geometry": [
                Polygon([(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]),
                Polygon([(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)]),
            ],
        },
        crs="EPSG:4326",
    )
    polys = gpd.GeoDataFrame(
        {
            "a": [10.0],
            "b": [4.0],
            "geometry": [Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])],
        },
        crs="EPSG:4326",
    )

    summed = aggregate_polygons_to_zones(
        polys,
        zones,
        value_columns=["a", "b"],
        aggregation={"a": "sum", "b": "sum"},
        predicate="fractional",
        drop_geometry=True,
    ).set_index("zone_id")
    assert summed.loc["left", "a"] == pytest.approx(5.0, rel=1e-3)
    assert summed.loc["right", "a"] == pytest.approx(5.0, rel=1e-3)
    assert summed["a"].sum() == pytest.approx(10.0, rel=1e-4)
    assert summed["b"].sum() == pytest.approx(4.0, rel=1e-4)

    counted = aggregate_polygons_to_zones(
        polys,
        zones,
        value_columns=None,
        aggregation="count",
        predicate="fractional",
        drop_geometry=True,
    ).set_index("zone_id")
    assert counted.loc["left", "polygon_count"] == 1
    assert counted.loc["right", "polygon_count"] == 1


def test_aggregate_polygons_to_zones_fractional_repairs_bowtie_polygon():
    zones = gpd.GeoDataFrame(
        {
            "zone_id": ["left", "right"],
            "geometry": [
                Polygon([(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]),
                Polygon([(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)]),
            ],
        },
        crs="EPSG:4326",
    )
    bowtie = Polygon([(0.2, 0.2), (0.8, 0.8), (0.8, 0.2), (0.2, 0.8)])
    polys = gpd.GeoDataFrame({"pop": [10.0], "geometry": [bowtie]}, crs="EPSG:4326")

    result = aggregate_polygons_to_zones(
        polys,
        zones,
        value_columns="pop",
        aggregation="sum",
        predicate="fractional",
        drop_geometry=True,
    ).set_index("zone_id")

    total = result["pop"].sum()
    assert total <= 10.0 + 1e-6
    assert total == pytest.approx(10.0, rel=1e-4)
    assert result.loc["left", "pop"] == pytest.approx(5.0, rel=1e-3)
    assert result.loc["right", "pop"] == pytest.approx(5.0, rel=1e-3)


def test_aggregate_polygons_to_zones_fractional_skips_degenerate_polygons_with_warning(
    caplog,
):
    zones = _make_zones()
    degenerate = Polygon([(0.2, 0.2), (0.6, 0.2), (0.2, 0.2), (0.2, 0.2)])
    valid = Polygon([(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)])
    polys = gpd.GeoDataFrame(
        {"pop": [10.0, 25.0], "geometry": [degenerate, valid]},
        crs="EPSG:4326",
    )

    with caplog.at_level(logging.WARNING, logger=geo_module.LOGGER.name):
        result = aggregate_polygons_to_zones(
            polys,
            zones,
            value_columns="pop",
            aggregation="sum",
            predicate="fractional",
            drop_geometry=True,
        ).set_index("zone_id")

    assert result.loc["z1", "pop"] == pytest.approx(25.0, rel=1e-4)
    assert np.isnan(result.loc["z2", "pop"])
    zero_area_warnings = [
        r.message for r in caplog.records if "zero area" in r.message.lower()
    ]
    assert len(zero_area_warnings) == 1
    assert "1" in zero_area_warnings[0]

    # All-degenerate input returns NaN cleanly and logs one warning with count
    caplog.clear()
    all_degenerate = gpd.GeoDataFrame(
        {"pop": [10.0, 5.0], "geometry": [degenerate, degenerate]},
        crs="EPSG:4326",
    )
    with caplog.at_level(logging.WARNING, logger=geo_module.LOGGER.name):
        res_empty = aggregate_polygons_to_zones(
            all_degenerate,
            zones,
            value_columns="pop",
            aggregation="sum",
            predicate="fractional",
            drop_geometry=True,
        )

    assert res_empty["pop"].isna().all()
    zero_area_warnings = [
        r.message for r in caplog.records if "zero area" in r.message.lower()
    ]
    assert len(zero_area_warnings) == 1
    assert "2" in zero_area_warnings[0]


def test_aggregate_polygons_to_zones_fractional_keeps_polygonal_parts_of_repaired_geom():
    zones = _make_zones()
    # Square with a self-intersecting dangling spike: make_valid() yields GeometryCollection(Polygon, LineString)
    spiked = Polygon(
        [(0.2, 0.2), (0.6, 0.2), (0.6, 0.6), (0.9, 0.6), (0.6, 0.6), (0.2, 0.6), (0.2, 0.2)]
    )
    polys = gpd.GeoDataFrame({"pop": [12.0], "geometry": [spiked]}, crs="EPSG:4326")

    result = aggregate_polygons_to_zones(
        polys,
        zones,
        value_columns="pop",
        aggregation="sum",
        predicate="fractional",
        drop_geometry=True,
    ).set_index("zone_id")

    assert result.loc["z1", "pop"] == pytest.approx(12.0, rel=1e-4)
    assert np.isnan(result.loc["z2", "pop"])


def test_map_points_within_polygons_does_not_mutate_input():
    polygons = _make_zones()
    points = gpd.GeoDataFrame(
        {
            "pid": ["p_out", "p_in"],
            "geometry": [Point(5.0, 5.0), Point(0.5, 0.5)],
        },
        index=["row_b", "row_a"],
        crs="EPSG:4326",
    )
    original_columns = list(points.columns)
    original_index = points.index.copy()
    original_crs = points.crs
    original_snapshot = points.copy(deep=True)

    result = map_points_within_polygons(points, polygons)

    assert result is not points
    assert list(points.columns) == original_columns
    assert "is_within" not in points.columns
    assert points.index.equals(original_index)
    assert points.crs == original_crs
    assert points.equals(original_snapshot)

    assert list(result.index) == ["row_b", "row_a"]
    assert list(result["pid"]) == ["p_out", "p_in"]
    assert list(result["is_within"]) == [False, True]
    assert result.crs == original_crs


class _FakeAdminBoundaries:
    def __init__(self, gdf: gpd.GeoDataFrame):
        self._gdf = gdf

    def to_geodataframe(self) -> gpd.GeoDataFrame:
        return self._gdf.copy()


def _make_admin_fixtures(reverse_order: bool = False):
    admin1_rows = [
        {
            "boundary_id": "ADM1_B",
            "name": "Region B",
            "geometry": Polygon([(0, 0), (0, 2), (1, 2), (1, 0)]),
        },
        {
            "boundary_id": "ADM1_A",
            "name": "Region A",
            "geometry": Polygon([(1, 0), (1, 2), (2, 2), (2, 0)]),
        },
    ]
    admin2_rows = [
        {
            "boundary_id": "ADM2_B",
            "parent_id": "ADM1_B",
            "name": "District B",
            "geometry": Polygon([(0, 0), (0, 2), (1, 2), (1, 0)]),
        },
        {
            "boundary_id": "ADM2_A",
            "parent_id": "ADM1_A",
            "name": "District A",
            "geometry": Polygon([(1, 0), (1, 2), (2, 2), (2, 0)]),
        },
    ]
    if reverse_order:
        admin1_rows = list(reversed(admin1_rows))
        admin2_rows = list(reversed(admin2_rows))

    admin1_gdf = gpd.GeoDataFrame(admin1_rows, crs="EPSG:4326")
    admin2_gdf = gpd.GeoDataFrame(admin2_rows, crs="EPSG:4326")
    return admin1_gdf, admin2_gdf


@pytest.mark.parametrize("input_crs", [None, "EPSG:4326"])
def test_annotate_with_admin_regions_does_not_mutate_input_and_preserves_index(
    monkeypatch, input_crs
):
    from gigaspatial.handlers.boundaries import AdminBoundaries

    admin1_gdf, admin2_gdf = _make_admin_fixtures()

    def _fake_create(country_code, admin_level, data_store=None):
        return _FakeAdminBoundaries(admin1_gdf if admin_level == 1 else admin2_gdf)

    monkeypatch.setattr(AdminBoundaries, "create", staticmethod(_fake_create))

    points = gpd.GeoDataFrame(
        {
            "pid": ["p_second", "p_first", "p_outside"],
            "geometry": [Point(1.5, 1.0), Point(0.5, 1.0), Point(5.0, 5.0)],
        },
        index=["idx_b", "idx_a", "idx_c"],
        crs=input_crs,
    )
    original_columns = list(points.columns)
    original_index = points.index.copy()
    original_crs = points.crs
    original_snapshot = points.copy(deep=True)

    result = annotate_with_admin_regions(points, country_code="RWA")

    assert result is not points
    assert list(points.columns) == original_columns
    assert points.index.equals(original_index)
    assert points.crs == original_crs
    assert points.equals(original_snapshot)

    assert list(result.index) == ["idx_b", "idx_a", "idx_c"]
    assert list(result["pid"]) == ["p_second", "p_first", "p_outside"]
    assert list(result.columns) == [
        "pid",
        "geometry",
        "admin2_id",
        "admin2",
        "admin1_id",
        "admin1",
    ]
    assert result.loc["idx_b", "admin1_id"] == "ADM1_A"
    assert result.loc["idx_b", "admin2_id"] == "ADM2_A"
    assert result.loc["idx_a", "admin1_id"] == "ADM1_B"
    assert result.loc["idx_a", "admin2_id"] == "ADM2_B"
    assert result.loc["idx_c", "admin1_id"] is None or np.isnan(
        result.loc["idx_c", "admin1_id"]
    )
    assert result.loc["idx_c", "admin2_id"] is None or np.isnan(
        result.loc["idx_c", "admin2_id"]
    )


def test_annotate_with_admin_regions_shared_border_deterministic_and_preserves_order(
    monkeypatch,
):
    from gigaspatial.handlers.boundaries import AdminBoundaries

    points = gpd.GeoDataFrame(
        {
            "pid": ["in_b", "border", "outside", "in_a"],
            "geometry": [
                Point(0.5, 1.0),
                Point(1.0, 1.0),
                Point(10.0, 10.0),
                Point(1.5, 1.0),
            ],
        },
        index=[30, 10, 40, 20],
        crs="EPSG:4326",
    )
    original_snapshot = points.copy(deep=True)

    results = []
    for reverse_order in (False, True):
        admin1_gdf, admin2_gdf = _make_admin_fixtures(reverse_order=reverse_order)

        def _fake_create(country_code, admin_level, data_store=None, a1=admin1_gdf, a2=admin2_gdf):
            return _FakeAdminBoundaries(a1 if admin_level == 1 else a2)

        monkeypatch.setattr(AdminBoundaries, "create", staticmethod(_fake_create))
        results.append(annotate_with_admin_regions(points, country_code="RWA"))

    assert points.equals(original_snapshot)
    assert points.crs == original_snapshot.crs

    for result in results:
        assert len(result) == len(points)
        assert list(result.index) == [30, 10, 40, 20]
        assert list(result["pid"]) == ["in_b", "border", "outside", "in_a"]
        assert result.loc[30, "admin1_id"] == "ADM1_B"
        assert result.loc[30, "admin2_id"] == "ADM2_B"
        # Shared border tie-break deterministically picks smallest (admin1_id, admin2_id)
        assert result.loc[10, "admin1_id"] == "ADM1_A"
        assert result.loc[10, "admin2_id"] == "ADM2_A"
        assert result.loc[10, "admin1"] == "Region A"
        assert result.loc[10, "admin2"] == "District A"
        assert result.loc[20, "admin1_id"] == "ADM1_A"
        assert result.loc[20, "admin2_id"] == "ADM2_A"
        assert result.loc[40, "admin1_id"] is None or np.isnan(
            result.loc[40, "admin1_id"]
        )

    assert results[0].equals(results[1])


def test_annotate_with_admin_regions_preexisting_admin_id_with_tie(monkeypatch):
    from gigaspatial.handlers.boundaries import AdminBoundaries

    admin1_gdf, admin2_gdf = _make_admin_fixtures()

    def _fake_create(country_code, admin_level, data_store=None):
        return _FakeAdminBoundaries(admin1_gdf if admin_level == 1 else admin2_gdf)

    monkeypatch.setattr(AdminBoundaries, "create", staticmethod(_fake_create))

    points = gpd.GeoDataFrame(
        {
            "pid": ["border", "in_b"],
            "admin1_id": ["STALE_1", "STALE_2"],
            "geometry": [Point(1.0, 1.0), Point(0.5, 1.0)],
        },
        index=["row_1", "row_2"],
        crs="EPSG:4326",
    )
    original_snapshot = points.copy(deep=True)

    result = annotate_with_admin_regions(points, country_code="RWA")

    assert result is not points
    assert points.equals(original_snapshot)
    assert list(points["admin1_id"]) == ["STALE_1", "STALE_2"]

    assert len(result) == 2
    assert list(result.index) == ["row_1", "row_2"]
    assert list(result["pid"]) == ["border", "in_b"]
    assert result.loc["row_1", "admin1_id"] == "ADM1_A"
    assert result.loc["row_1", "admin2_id"] == "ADM2_A"
    assert result.loc["row_2", "admin1_id"] == "ADM1_B"
    assert result.loc["row_2", "admin2_id"] == "ADM2_B"


def test_buffer_geodataframe_high_latitude_matches_utm_not_web_mercator():
    oslo = gpd.GeoDataFrame(geometry=[Point(10.7522, 59.9139)], crs="EPSG:4326")
    radius_m = 1000.0

    buffered = buffer_geodataframe(oslo, radius_m)

    utm_crs = "EPSG:32632"
    actual_area = buffered.to_crs(utm_crs).geometry.area.iloc[0]
    utm_ref_area = (
        oslo.to_crs(utm_crs).geometry.buffer(radius_m).area.iloc[0]
    )
    mercator_ref_area = (
        oslo.to_crs("EPSG:3857")
        .geometry.buffer(radius_m)
        .to_crs(utm_crs)
        .area.iloc[0]
    )

    assert actual_area == pytest.approx(utm_ref_area, rel=1e-2)
    assert abs(actual_area - mercator_ref_area) / utm_ref_area > 0.5


def test_add_area_in_meters_high_latitude_matches_utm_not_web_mercator():
    oslo_poly = gpd.GeoDataFrame(
        geometry=[
            Polygon([(10.7, 59.9), (10.8, 59.9), (10.8, 59.95), (10.7, 59.95)])
        ],
        crs="EPSG:4326",
    )

    result = add_area_in_meters(oslo_poly)
    actual_area = result["area_in_meters"].iloc[0]
    utm_ref_area = oslo_poly.to_crs("EPSG:32632").geometry.area.iloc[0]
    mercator_ref_area = oslo_poly.to_crs("EPSG:3857").geometry.area.iloc[0]

    assert actual_area == pytest.approx(utm_ref_area, rel=1e-4)
    assert abs(actual_area - mercator_ref_area) / utm_ref_area > 2.0


def test_metric_operations_handle_none_utm_crs_via_helper(monkeypatch):
    oslo_poly = gpd.GeoDataFrame(
        {
            "val": [10.0],
            "geometry": [
                Polygon([(10.7, 59.9), (10.8, 59.9), (10.8, 59.95), (10.7, 59.95)])
            ],
        },
        crs="EPSG:4326",
    )
    oslo_zones = gpd.GeoDataFrame(
        {
            "zone_id": ["oslo_z1"],
            "geometry": [
                Polygon([(10.65, 59.85), (10.85, 59.85), (10.85, 60.0), (10.65, 60.0)])
            ],
        },
        crs="EPSG:4326",
    )

    monkeypatch.setattr(gpd.GeoDataFrame, "estimate_utm_crs", lambda self: None)

    buffered = buffer_geodataframe(oslo_poly, 100.0)
    assert len(buffered) == 1
    assert buffered.crs == "EPSG:4326"

    with_area = add_area_in_meters(oslo_poly)
    assert with_area["area_in_meters"].iloc[0] > 0

    counted = aggregate_polygons_to_zones(
        oslo_poly,
        oslo_zones,
        value_columns=None,
        aggregation="count",
        predicate="fractional",
        drop_geometry=True,
    )
    assert counted.set_index("zone_id").loc["oslo_z1", "polygon_count"] == 1

    aggregated = aggregate_polygons_to_zones(
        oslo_poly,
        oslo_zones,
        value_columns="val",
        aggregation="sum",
        predicate="fractional",
        drop_geometry=True,
    )
    assert aggregated.set_index("zone_id").loc["oslo_z1", "val"] == pytest.approx(10.0)


def test_metric_operations_delegate_to_estimate_utm_crs_with_fallback(monkeypatch):
    oslo_poly = gpd.GeoDataFrame(
        {
            "val": [10.0],
            "geometry": [
                Polygon([(10.7, 59.9), (10.8, 59.9), (10.8, 59.95), (10.7, 59.95)])
            ],
        },
        crs="EPSG:4326",
    )
    oslo_zones = gpd.GeoDataFrame(
        {
            "zone_id": ["oslo_z1"],
            "geometry": [
                Polygon([(10.65, 59.85), (10.85, 59.85), (10.85, 60.0), (10.65, 60.0)])
            ],
        },
        crs="EPSG:4326",
    )

    real_helper = estimate_utm_crs_with_fallback
    calls = []

    def _spy(gdf, logger=geo_module.LOGGER, fallback_crs="EPSG:3857"):
        calls.append(len(gdf))
        return real_helper(gdf, logger=logger, fallback_crs=fallback_crs)

    monkeypatch.setattr(geo_module, "estimate_utm_crs_with_fallback", _spy)

    buffer_geodataframe(oslo_poly, 100.0)
    add_area_in_meters(oslo_poly)
    aggregate_polygons_to_zones(
        oslo_poly,
        oslo_zones,
        value_columns=None,
        aggregation="count",
        predicate="fractional",
    )
    aggregate_polygons_to_zones(
        oslo_poly,
        oslo_zones,
        value_columns="val",
        aggregation="sum",
        predicate="fractional",
    )

    assert len(calls) == 4


def test_estimate_utm_crs_with_fallback_preserves_custom_fallback_crs(monkeypatch):
    oslo = gpd.GeoDataFrame(geometry=[Point(10.7522, 59.9139)], crs="EPSG:4326")
    monkeypatch.setattr(
        gpd.GeoDataFrame,
        "estimate_utm_crs",
        lambda self: (_ for _ in ()).throw(RuntimeError("utm failed")),
    )

    assert estimate_utm_crs_with_fallback(oslo, fallback_crs="EPSG:32632") == "EPSG:32632"


_LATS1 = np.array([-1.95, 59.91, 0.0, -33.9])
_LONS1 = np.array([30.06, 10.75, 0.0, 18.42])
_LATS2 = np.array([-1.94, 60.39, 0.0, 51.5])
_LONS2 = np.array([30.20, 5.32, 1.0, -0.12])


def _old_calculate_distance(lat1, lon1, lat2, lon2):
    y1, y2 = math.radians(lat1), math.radians(lat2)
    dy, dx = y2 - y1, math.radians(lon2 - lon1)
    a = math.sin(dy / 2) ** 2 + math.cos(y1) * math.cos(y2) * math.sin(dx / 2) ** 2
    return 2 * math.asin(math.sqrt(a)) * 6_371_000.0


def test_calculate_distance_is_one_function_on_every_import_path():
    assert gigaspatial.calculate_distance is calculate_distance
    assert gigaspatial.processing.calculate_distance is calculate_distance


def test_calculate_distance_default_matches_shared_haversine():
    expected = haversine(_LATS1, _LONS1, _LATS2, _LONS2)
    np.testing.assert_array_equal(calculate_distance(_LATS1, _LONS1, _LATS2, _LONS2), expected)
    assert calculate_distance(0.0, 0.0, 1.0, 0.0) == pytest.approx(math.pi / 180 * EARTH_RADIUS_M)


def test_calculate_distance_old_radius_reproduces_old_values():
    old = [_old_calculate_distance(*args) for args in zip(_LATS1, _LONS1, _LATS2, _LONS2)]
    assert calculate_distance(_LATS1, _LONS1, _LATS2, _LONS2, R=6_371_000.0) == pytest.approx(
        old, rel=1e-12
    )


@pytest.mark.parametrize(
    "points",
    [
        (10.0, 20.0, -10.0, -160.0),
        # Unclamped, the haversine term rounds to 1 + 1 ulp for this pair.
        (-11.126490091357503, -107.72179536040444, 11.126490091357503, 72.27820463959556),
    ],
)
def test_calculate_distance_near_antipodes_is_half_the_circumference(points):
    distance = calculate_distance(*points)
    assert np.isfinite(distance)
    assert distance == pytest.approx(math.pi * EARTH_RADIUS_M)


def test_calculate_distance_pairs_series_by_position_not_index():
    lat1 = pd.Series([0.0, 0.0], index=[10, 20])
    lon1 = pd.Series([0.0, 0.0], index=[10, 20])
    lat2 = pd.Series([1.0, 2.0], index=[20, 30])
    lon2 = pd.Series([0.0, 0.0], index=[20, 30])
    distances = calculate_distance(lat1, lon1, lat2, lon2)
    assert distances == pytest.approx(np.array([1.0, 2.0]) * math.pi / 180 * EARTH_RADIUS_M)







def test_detect_coordinate_columns_excludes_ambiguous_columns_from_both():
    from gigaspatial.processing.geo import detect_coordinate_columns

    df = pd.DataFrame({"lat-lon": ["1,2"], "latitude": [1.0], "longitude": [2.0]})
    lat_col, lon_col = detect_coordinate_columns(df)
    assert (lat_col, lon_col) == ("latitude", "longitude")

    ambiguous_only = pd.DataFrame({"lat-lon": ["1,2"], "id": [1]})
    with pytest.raises(ValueError, match="No latitude or longitude columns found"):
        detect_coordinate_columns(ambiguous_only)


def _assert_matches_sjoin(monkeypatch, points, zones, **kwargs):
    """Compare aggregate_points_to_zones against the original gpd.sjoin path."""
    actual = aggregate_points_to_zones(points, zones, **kwargs)
    with monkeypatch.context() as mp:
        mp.setattr(geo_module, "_REVERSED_POINT_ZONE_PREDICATES", {})
        expected = aggregate_points_to_zones(points, zones, **kwargs)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=True)
    if isinstance(actual, gpd.GeoDataFrame):
        assert actual.crs == expected.crs
    return actual


def _make_complex_zones() -> gpd.GeoDataFrame:
    """Zones covering shared edges/corners, overlap, a hole, a multipolygon, None, and empty."""
    left_box = Polygon([(0, 0), (0, 2), (2, 2), (2, 0)])
    # Shares edge x=2 and corner (2, 2) with left_box
    right_box = Polygon([(2, 0), (2, 2), (4, 2), (4, 0)])
    # Shares corner (2, 2) with left_box and right_box
    top_right_box = Polygon([(2, 2), (2, 4), (4, 4), (4, 2)])
    # Overlaps left_box and right_box across [1, 3] x [0.5, 1.5]
    overlap_box = Polygon([(1, 0.5), (1, 1.5), (3, 1.5), (3, 0.5)])
    # Polygon with a square hole at [5.4, 6.6] x [0.4, 1.6]
    holed_poly = Polygon(
        [(5, 0), (5, 2), (7, 2), (7, 0)],
        [[(5.4, 0.4), (5.4, 1.6), (6.6, 1.6), (6.6, 0.4)]],
    )
    # MultiPolygon with two disjoint parts
    multi_poly = MultiPolygon(
        [
            Polygon([(8, 0), (8, 1), (9, 1), (9, 0)]),
            Polygon([(10, 0), (10, 1), (11, 1), (11, 0)]),
        ]
    )
    # Zone with no matching points
    isolated_box = Polygon([(50, 50), (50, 51), (51, 51), (51, 50)])

    return gpd.GeoDataFrame(
        {
            "zone_id": [
                "z_none",
                "z_left",
                "z_right",
                "z_top_right",
                "z_overlap",
                "z_empty",
                "z_hole",
                "z_multi",
                "z_isolated",
            ],
            "zone_tag": ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8"],
            "geometry": [
                None,
                left_box,
                right_box,
                top_right_box,
                overlap_box,
                Polygon(),
                holed_poly,
                multi_poly,
                isolated_box,
            ],
        },
        crs="EPSG:4326",
    )


def _make_complex_points() -> gpd.GeoDataFrame:
    """Points covering interiors, shared edges/corners, holes, multipolygons, None, empty, and scrambled order."""
    rng = np.random.default_rng(7)
    geoms = [
        None,
        Point(),
        Point(2.0, 1.0),  # shared edge between z_left and z_right, inside z_overlap
        Point(2.0, 2.0),  # shared corner of z_left, z_right, z_top_right
        Point(1.5, 1.0),  # inside z_left and z_overlap
        Point(6.0, 1.0),  # inside hole of z_hole (must not match z_hole)
        Point(5.4, 1.0),  # on boundary of hole of z_hole
        Point(5.2, 0.2),  # inside exterior ring of z_hole
        Point(8.5, 0.5),  # first part of z_multi
        Point(9.5, 0.5),  # gap between parts of z_multi
        Point(10.5, 0.5),  # second part of z_multi
        Point(30.0, 30.0),  # outside all zones
    ]
    # Add 40 scattered points inside z_left so STRtree traversal order differs from row order
    xs = rng.uniform(0.1, 1.9, size=40)
    ys = rng.uniform(0.1, 1.9, size=40)
    geoms.extend(Point(float(x), float(y)) for x, y in zip(xs, ys))
    geoms.extend([None, Point()])

    n = len(geoms)
    vals = np.arange(1, n + 1, dtype=float)
    scores = np.linspace(0.5, 10.0, n)
    scores[::5] = np.nan
    labels = [f"p_{i}" for i in range(n)]
    return gpd.GeoDataFrame(
        {
            "val": vals,
            "score": scores,
            "label": labels,
            "geometry": geoms,
        },
        crs="EPSG:4326",
    )


_FAST_PATH_PREDICATES = (
    "intersects",
    "covered_by",
    "covers",
    "contains",
    "touches",
    "crosses",
    "overlaps",
)


@pytest.mark.parametrize("predicate", (*_FAST_PATH_PREDICATES, "within", "contains_properly"))
@pytest.mark.parametrize(
    "value_columns,aggregation,output_suffix,drop_geometry",
    [
        (None, "count", "", False),
        (None, "count", "_n", True),
        ("val", "count", "", True),
        ("val", "sum", "_sum", True),
        ("score", "mean", "", False),
        ("label", "first", "", True),
        ("label", "last", "", True),
        (
            ["val", "score", "label"],
            {"val": "sum", "score": "mean", "label": "first"},
            "_agg",
            True,
        ),
        (
            ["val", "score"],
            {"val": "count", "score": "mean"},
            "",
            False,
        ),
    ],
)
def test_aggregate_points_to_zones_matches_sjoin_across_predicates_and_aggs(
    monkeypatch, predicate, value_columns, aggregation, output_suffix, drop_geometry
):
    zones = _make_complex_zones()
    pts = _make_complex_points()

    _assert_matches_sjoin(
        monkeypatch,
        pts,
        zones,
        value_columns=value_columns,
        aggregation=aggregation,
        point_zone_predicate=predicate,
        zone_id_column="zone_id",
        output_suffix=output_suffix,
        drop_geometry=drop_geometry,
    )


@pytest.mark.parametrize("predicate", _FAST_PATH_PREDICATES)
def test_aggregate_points_to_zones_non_point_geometries_match_sjoin(
    monkeypatch, predicate
):
    """Exercise directional and dimensional predicates (covers, contains, crosses, overlaps) with non-empty matches."""
    zones = gpd.GeoDataFrame(
        {
            "zone_id": ["z_small", "z_large", "z_touch"],
            "geometry": [
                Polygon([(0.2, 0.2), (0.2, 0.8), (0.8, 0.8), (0.8, 0.2)]),
                Polygon([(0, 0), (0, 2), (2, 2), (2, 0)]),
                Polygon([(2, 0), (2, 2), (4, 2), (4, 0)]),
            ],
        },
        crs="EPSG:4326",
    )
    features = gpd.GeoDataFrame(
        {
            "val": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "label": ["enclosing", "inner", "overlapping", "crossing", "touching", "none"],
            "geometry": [
                Polygon([(-1, -1), (-1, 3), (3, 3), (3, -1)]),  # contains & covers z_small, z_large
                Polygon([(0.3, 0.3), (0.3, 0.7), (0.7, 0.7), (0.7, 0.3)]),  # covered_by z_small, z_large
                Polygon([(1, 0), (1, 2), (3, 2), (3, 0)]),  # overlaps z_large, z_touch
                LineString([(-0.5, 0.5), (1.5, 0.5)]),  # crosses z_small, z_large
                Point(2.0, 1.0),  # touches z_large, z_touch
                None,
            ],
        },
        crs="EPSG:4326",
    )

    for vcols, agg in [
        (None, "count"),
        (["val", "label"], {"val": "sum", "label": "first"}),
    ]:
        actual = _assert_matches_sjoin(
            monkeypatch,
            features,
            zones,
            value_columns=vcols,
            aggregation=agg,
            point_zone_predicate=predicate,
            drop_geometry=True,
        )
        # Every fast-path predicate should produce at least one match on this fixture
        if vcols is None:
            assert actual["point_count"].sum() > 0


@pytest.mark.parametrize("predicate", ("intersects", "covered_by", "touches"))
@pytest.mark.parametrize(
    "case_name",
    ("empty_points", "empty_zones", "both_empty", "no_matches", "all_none_and_empty"),
)
def test_aggregate_points_to_zones_empty_and_no_match_match_sjoin(
    monkeypatch, predicate, case_name
):
    zones_ok = _make_zones()
    zones_empty = gpd.GeoDataFrame(
        {"zone_id": pd.Series(dtype=object), "zone_tag": pd.Series(dtype=object)},
        geometry=gpd.GeoSeries([], crs="EPSG:4326"),
        crs="EPSG:4326",
    )
    pts_empty = gpd.GeoDataFrame(
        {"val": pd.Series(dtype=float), "label": pd.Series(dtype=object)},
        geometry=gpd.GeoSeries([], crs="EPSG:4326"),
        crs="EPSG:4326",
    )
    pts_far = gpd.GeoDataFrame(
        {"val": [1.0, 2.0], "label": ["a", "b"], "geometry": [Point(9.0, 9.0), Point(8.0, 8.0)]},
        crs="EPSG:4326",
    )
    pts_null = gpd.GeoDataFrame(
        {"val": [1.0, 2.0], "label": ["a", "b"], "geometry": [None, Point()]},
        crs="EPSG:4326",
    )

    cases = {
        "empty_points": (pts_empty, zones_ok),
        "empty_zones": (pts_far, zones_empty),
        "both_empty": (pts_empty, zones_empty),
        "no_matches": (pts_far, zones_ok),
        "all_none_and_empty": (pts_null, zones_ok),
    }
    pts, zones = cases[case_name]

    for vcols, agg in [
        (None, "count"),
        ("val", "count"),
        ("val", "sum"),
        ("val", "mean"),
        ("label", "first"),
        (["val", "label"], {"val": "sum", "label": "first"}),
    ]:
        _assert_matches_sjoin(
            monkeypatch,
            pts,
            zones,
            value_columns=vcols,
            aggregation=agg,
            point_zone_predicate=predicate,
        )


@pytest.mark.parametrize("predicate", ("intersects", "covered_by"))
def test_aggregate_points_to_zones_duplicate_index_labels_match_sjoin(
    monkeypatch, predicate
):
    zones = gpd.GeoDataFrame(
        {
            "zone_id": ["z1", "z2", "z3"],
            "geometry": [
                Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]),
                Polygon([(1, 0), (1, 1), (2, 1), (2, 0)]),
                Polygon([(5, 5), (5, 6), (6, 6), (6, 5)]),
            ],
        },
        index=["dup_z", "dup_z", "other_z"],
        crs="EPSG:4326",
    )
    pts = gpd.GeoDataFrame(
        {
            "val": [10.0, 20.0, 30.0, 40.0, 50.0],
            "label": ["p0", "p1", "p2", "p3", "p4"],
            "geometry": [
                Point(0.8, 0.8),
                Point(0.2, 0.2),
                Point(1.0, 0.5),  # shared edge
                Point(1.5, 0.5),
                Point(9.0, 9.0),
            ],
        },
        index=["dup_p", "dup_p", "dup_p", "x", "x"],
        crs="EPSG:4326",
    )

    for vcols, agg in [
        (None, "count"),
        ("val", "sum"),
        ("val", "mean"),
        ("label", "first"),
        ("label", "last"),
        (["val", "label"], {"val": "sum", "label": "first"}),
    ]:
        _assert_matches_sjoin(
            monkeypatch,
            pts,
            zones,
            value_columns=vcols,
            aggregation=agg,
            point_zone_predicate=predicate,
        )


@pytest.mark.parametrize("predicate", ("intersects", "covered_by"))
def test_aggregate_points_to_zones_mismatched_crs_matches_sjoin(monkeypatch, predicate):
    zones_4326 = _make_zones()
    zones_3857 = zones_4326.to_crs("EPSG:3857")
    pts_4326 = gpd.GeoDataFrame(
        {
            "val": [1.0, 2.0, 3.0],
            "label": ["a", "b", "c"],
            "geometry": [Point(0.2, 0.2), Point(0.8, 0.8), Point(2.5, 2.5)],
        },
        crs="EPSG:4326",
    )
    pts_3857 = pts_4326.to_crs("EPSG:3857")
    pts_df = pd.DataFrame(
        {"latitude": [0.2, 0.8, 2.5], "longitude": [0.2, 0.8, 2.5], "val": [1.0, 2.0, 3.0]}
    )

    for pts, zones in [
        (pts_4326, zones_3857),
        (pts_3857, zones_4326),
        (pts_df, zones_3857),
    ]:
        _assert_matches_sjoin(
            monkeypatch,
            pts,
            zones,
            value_columns="val",
            aggregation="sum",
            point_zone_predicate=predicate,
        )


def test_aggregate_points_to_zones_unmapped_and_unknown_predicates():
    zones = _make_zones()
    pts = gpd.GeoDataFrame(
        {"val": [1.0], "geometry": [Point(0.5, 0.5)]},
        crs="EPSG:4326",
    )

    with pytest.raises(ValueError, match="predicate"):
        aggregate_points_to_zones(pts, zones, point_zone_predicate="not_a_predicate")

    with pytest.raises(ValueError, match="distance"):
        aggregate_points_to_zones(pts, zones, point_zone_predicate="dwithin")
