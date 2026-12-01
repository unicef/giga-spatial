"""Tests for geometry-aware default predicate resolution and 'at_point'."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.generators import PoiViewGenerator, ZonalViewGenerator


def _make_poi_gen(tmp_path):
    # DEFAULT_BOUNDS = (0.0, 0.0, 0.04, 0.04), 4x4 raster:
    # row 0 (top, y in [0.03, 0.04]): [1, 2, 3, 4]
    # row 3 (bottom, y in [0.00, 0.01]): [13, 14, 15, 16]
    # Point (lon=0.005, lat=0.035) sits in row 0, col 0 -> pixel value 1.0
    # Point (lon=0.035, lat=0.005) sits in row 3, col 3 -> pixel value 16.0
    pois = pd.DataFrame(
        {
            "poi_id": ["p1", "p2"],
            "latitude": [0.035, 0.005],
            "longitude": [0.005, 0.035],
        }
    )
    return PoiViewGenerator(pois, data_store=LocalDataStore(base_path=tmp_path))


def _make_zonal_gen(tmp_path):
    zones = gpd.GeoDataFrame(
        {
            "zone_id": ["z1"],
            "geometry": [
                Polygon([(0.0, 0.0), (0.0, 0.04), (0.04, 0.04), (0.04, 0.0)])
            ],
        },
        crs="EPSG:4326",
    )
    return ZonalViewGenerator(zones, data_store=LocalDataStore(base_path=tmp_path))


def test_wp_pop_bare_poi_default_and_at_point_sample_pixel(
    tmp_path, make_worldpop_handler
):
    handler = make_worldpop_handler()

    gen_default = _make_poi_gen(tmp_path)
    view_default = gen_default.map_wp_pop(country="RWA", handler=handler)
    assert view_default.set_index("poi_id").loc["p1", "population"] == pytest.approx(1.0)
    assert view_default.set_index("poi_id").loc["p2", "population"] == pytest.approx(16.0)

    gen_explicit = _make_poi_gen(tmp_path)
    view_explicit = gen_explicit.map_wp_pop(
        country="RWA", predicate="at_point", handler=handler
    )
    assert view_explicit.set_index("poi_id").loc["p1", "population"] == pytest.approx(1.0)
    assert view_explicit.set_index("poi_id").loc["p2", "population"] == pytest.approx(16.0)


def test_wp_pop_explicit_intersects_without_radius_raises_with_hint(
    tmp_path, make_worldpop_handler
):
    handler = make_worldpop_handler()
    gen = _make_poi_gen(tmp_path)
    with pytest.raises(ValueError, match="at_point"):
        gen.map_wp_pop(country="RWA", predicate="intersects", handler=handler)


def test_wp_pop_at_point_rejected_with_radius_or_on_zonal_generator(
    tmp_path, make_worldpop_handler
):
    handler = make_worldpop_handler()

    poi_gen = _make_poi_gen(tmp_path)
    with pytest.raises(ValueError, match="cannot be used with map_radius_meters"):
        poi_gen.map_wp_pop(
            country="RWA",
            predicate="at_point",
            map_radius_meters=200,
            handler=handler,
        )

    zonal_gen = _make_zonal_gen(tmp_path)
    with pytest.raises(ValueError, match="only supported on PoiViewGenerator"):
        zonal_gen.map_wp_pop(country="RWA", predicate="at_point", handler=handler)


def test_wp_pop_buffered_poi_and_zonal_default_to_intersects(
    tmp_path, make_worldpop_handler
):
    handler = make_worldpop_handler()

    poi_default = _make_poi_gen(tmp_path).map_wp_pop(
        country="RWA", map_radius_meters=500, handler=handler
    )
    poi_intersects = _make_poi_gen(tmp_path).map_wp_pop(
        country="RWA", map_radius_meters=500, predicate="intersects", handler=handler
    )
    pd.testing.assert_frame_equal(poi_default, poi_intersects)

    zonal_default = _make_zonal_gen(tmp_path).map_wp_pop(country="RWA", handler=handler)
    zonal_intersects = _make_zonal_gen(tmp_path).map_wp_pop(
        country="RWA", predicate="intersects", handler=handler
    )
    pd.testing.assert_frame_equal(zonal_default, zonal_intersects)


def _make_two_tile_polygons():
    return gpd.GeoDataFrame(
        {
            "val": [10.0, 20.0],
            "rwi": [0.4, -0.2],
            "geometry": [
                Polygon([(0.0, 0.02), (0.0, 0.04), (0.02, 0.04), (0.02, 0.02)]),
                Polygon([(0.02, 0.0), (0.02, 0.02), (0.04, 0.02), (0.04, 0.0)]),
            ],
        },
        crs="EPSG:4326",
    )


def test_map_polygons_bare_poi_default_and_at_point(tmp_path):
    polys = _make_two_tile_polygons()

    v_default = _make_poi_gen(tmp_path).map_polygons(
        polys, value_columns="val", aggregation="mean", output_column="v"
    )
    v_at_point = _make_poi_gen(tmp_path).map_polygons(
        polys,
        value_columns="val",
        aggregation="mean",
        predicate="at_point",
        output_column="v",
    )
    assert v_default.set_index("poi_id").loc["p1", "v"] == pytest.approx(10.0)
    assert v_default.set_index("poi_id").loc["p2", "v"] == pytest.approx(20.0)
    pd.testing.assert_frame_equal(v_default, v_at_point)


def test_map_polygons_at_point_rejected_with_radius_or_on_zonal(tmp_path):
    polys = _make_two_tile_polygons()

    with pytest.raises(ValueError, match="cannot be used with map_radius_meters"):
        _make_poi_gen(tmp_path).map_polygons(
            polys,
            value_columns="val",
            aggregation="mean",
            predicate="at_point",
            map_radius_meters=200,
        )

    with pytest.raises(ValueError, match="only supported on PoiViewGenerator"):
        _make_zonal_gen(tmp_path).map_polygons(
            polys,
            value_columns="val",
            aggregation="mean",
            predicate="at_point",
        )


def test_map_polygons_buffered_poi_and_zonal_default_to_intersects(tmp_path):
    polys = _make_two_tile_polygons()

    poi_default = _make_poi_gen(tmp_path).map_polygons(
        polys, value_columns="val", aggregation="sum", map_radius_meters=500
    )
    poi_intersects = _make_poi_gen(tmp_path).map_polygons(
        polys,
        value_columns="val",
        aggregation="sum",
        predicate="intersects",
        map_radius_meters=500,
    )
    pd.testing.assert_frame_equal(poi_default, poi_intersects)

    zonal_default = _make_zonal_gen(tmp_path).map_polygons(
        polys, value_columns="val", aggregation="sum"
    )
    zonal_intersects = _make_zonal_gen(tmp_path).map_polygons(
        polys, value_columns="val", aggregation="sum", predicate="intersects"
    )
    pd.testing.assert_frame_equal(zonal_default, zonal_intersects)


def test_map_rwi_predicate_resolution_and_at_point(tmp_path):
    from types import SimpleNamespace

    polys = _make_two_tile_polygons()
    rwi_h = SimpleNamespace(
        config=SimpleNamespace(get_relevant_data_units=lambda c: ["u"]),
        load_as_geodataframe=lambda c, ensure_available=True: polys,
    )

    v_default = _make_poi_gen(tmp_path).map_rwi(country="RWA", handler=rwi_h)
    v_at_point = _make_poi_gen(tmp_path).map_rwi(
        country="RWA", predicate="at_point", handler=rwi_h
    )
    assert v_default.set_index("poi_id").loc["p1", "rwi_mean"] == pytest.approx(0.4)
    assert v_default.set_index("poi_id").loc["p2", "rwi_mean"] == pytest.approx(-0.2)
    pd.testing.assert_frame_equal(v_default, v_at_point)

    with pytest.raises(ValueError, match="cannot be used with map_radius_meters"):
        _make_poi_gen(tmp_path).map_rwi(
            country="RWA",
            predicate="at_point",
            map_radius_meters=200,
            handler=rwi_h,
        )

    with pytest.raises(ValueError, match="only supported on PoiViewGenerator"):
        _make_zonal_gen(tmp_path).map_rwi(
            country="RWA", predicate="at_point", handler=rwi_h
        )

    poi_default = _make_poi_gen(tmp_path).map_rwi(
        country="RWA", map_radius_meters=500, handler=rwi_h
    )
    poi_intersects = _make_poi_gen(tmp_path).map_rwi(
        country="RWA",
        map_radius_meters=500,
        predicate="intersects",
        handler=rwi_h,
    )
    pd.testing.assert_frame_equal(poi_default, poi_intersects)

    zonal_default = _make_zonal_gen(tmp_path).map_rwi(country="RWA", handler=rwi_h)
    zonal_intersects = _make_zonal_gen(tmp_path).map_rwi(
        country="RWA", predicate="intersects", handler=rwi_h
    )
    pd.testing.assert_frame_equal(zonal_default, zonal_intersects)


def test_map_ghsl_pop_predicate_resolution_and_at_point(
    tmp_path, make_ghsl_handler
):
    store = LocalDataStore(base_path=tmp_path)
    handler = make_ghsl_handler(
        product="GHS_POP",
        resolution=1000,
        coord_system=4326,
        store=store,
        subdir="gp1000",
    )

    v_default = _make_poi_gen(tmp_path).map_ghsl_pop(
        resolution=1000, handler=handler
    )
    v_at_point = _make_poi_gen(tmp_path).map_ghsl_pop(
        resolution=1000, predicate="at_point", handler=handler
    )
    assert v_default.set_index("poi_id").loc["p1", "ghsl_pop"] == pytest.approx(1.0)
    assert v_default.set_index("poi_id").loc["p2", "ghsl_pop"] == pytest.approx(16.0)
    pd.testing.assert_frame_equal(v_default, v_at_point)

    with pytest.raises(ValueError, match="cannot be used with map_radius_meters"):
        _make_poi_gen(tmp_path).map_ghsl_pop(
            resolution=1000,
            predicate="at_point",
            map_radius_meters=200,
            handler=handler,
        )

    with pytest.raises(ValueError, match="only supported on PoiViewGenerator"):
        _make_zonal_gen(tmp_path).map_ghsl_pop(
            resolution=1000, predicate="at_point", handler=handler
        )

    poi_default = _make_poi_gen(tmp_path).map_ghsl_pop(
        resolution=1000, map_radius_meters=500, handler=handler
    )
    poi_intersects = _make_poi_gen(tmp_path).map_ghsl_pop(
        resolution=1000,
        map_radius_meters=500,
        predicate="intersects",
        handler=handler,
    )
    pd.testing.assert_frame_equal(poi_default, poi_intersects)

    zonal_default = _make_zonal_gen(tmp_path).map_ghsl_pop(
        resolution=1000, handler=handler
    )
    zonal_intersects = _make_zonal_gen(tmp_path).map_ghsl_pop(
        resolution=1000, predicate="intersects", handler=handler
    )
    pd.testing.assert_frame_equal(zonal_default, zonal_intersects)
