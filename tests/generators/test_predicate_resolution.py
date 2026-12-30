"""Tests for geometry-aware default predicate resolution and 'at_point'."""

import logging
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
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
    for bad_pred in ("intersects", "fractional", "within"):
        with pytest.raises(ValueError, match="at_point"):
            gen.map_wp_pop(country="RWA", predicate=bad_pred, handler=handler)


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


def _make_straddling_zonal_gen(tmp_path):
    """Zone whose interior covers 4 pixel centers but crosses into 5 neighbor pixels."""
    zones = gpd.GeoDataFrame(
        {
            "zone_id": ["straddle"],
            "geometry": [
                Polygon([(0.002, 0.002), (0.002, 0.022), (0.022, 0.022), (0.022, 0.002)])
            ],
        },
        crs="EPSG:4326",
    )
    return ZonalViewGenerator(zones, data_store=LocalDataStore(base_path=tmp_path))


def test_wp_pop_buffered_poi_defaults_to_intersects_and_zonal_to_centroid_within(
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

    zonal_default = _make_straddling_zonal_gen(tmp_path).map_wp_pop(
        country="RWA", handler=handler
    )
    zonal_centroid = _make_straddling_zonal_gen(tmp_path).map_wp_pop(
        country="RWA", predicate="centroid_within", handler=handler
    )
    zonal_intersects = _make_straddling_zonal_gen(tmp_path).map_wp_pop(
        country="RWA", predicate="intersects", handler=handler
    )
    pd.testing.assert_frame_equal(zonal_default, zonal_centroid)
    assert zonal_default.loc[0, "population"] == pytest.approx(46.0)
    assert zonal_intersects.loc[0, "population"] == pytest.approx(90.0)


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
    tmp_path, make_ghsl_handler, caplog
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

    for bad_pred in ("intersects", "fractional"):
        with pytest.raises(ValueError, match="at_point"):
            _make_poi_gen(tmp_path).map_ghsl_pop(
                resolution=1000, predicate=bad_pred, handler=handler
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

    handler_100 = make_ghsl_handler(
        product="GHS_POP",
        resolution=100,
        coord_system=4326,
        store=store,
        subdir="gp100",
    )
    poi_100_gen = _make_poi_gen(tmp_path)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=poi_100_gen.logger.name):
        poi_100_frac = poi_100_gen.map_ghsl_pop(
            resolution=100, map_radius_meters=500, predicate="fractional", handler=handler_100
        )
    poi_100_intersects = _make_poi_gen(tmp_path).map_ghsl_pop(
        resolution=100, map_radius_meters=500, predicate="intersects", handler=handler_100
    )
    assert any("Using `intersects` as predicate" in rec.message for rec in caplog.records)
    pd.testing.assert_frame_equal(poi_100_frac, poi_100_intersects)

    zonal_default = _make_straddling_zonal_gen(tmp_path).map_ghsl_pop(
        resolution=1000, handler=handler
    )
    zonal_centroid = _make_straddling_zonal_gen(tmp_path).map_ghsl_pop(
        resolution=1000, predicate="centroid_within", handler=handler
    )
    zonal_intersects = _make_straddling_zonal_gen(tmp_path).map_ghsl_pop(
        resolution=1000, predicate="intersects", handler=handler
    )
    pd.testing.assert_frame_equal(zonal_default, zonal_centroid)
    assert zonal_default.loc[0, "ghsl_pop"] == pytest.approx(46.0)
    assert zonal_intersects.loc[0, "ghsl_pop"] == pytest.approx(90.0)


@pytest.mark.parametrize(
    ("mapper", "resolution"),
    [
        ("wp_pop", 100),
        ("wp_pop", 1000),
        ("ghsl_pop", 100),
        ("ghsl_pop", 1000),
    ],
)
def test_zonal_population_default_conserves_raster_total_while_intersects_overcounts(
    tmp_path, make_worldpop_handler, make_ghsl_handler, mapper, resolution
):
    raster = np.arange(1, 37, dtype=np.float32).reshape(6, 6)
    expected_total = float(raster.sum())
    bounds = (0.0, 0.0, 0.06, 0.06)
    # 2x2 grid splitting across pixel interiors (pixel centers at 0.005 + 0.01*k)
    zones = gpd.GeoDataFrame(
        {
            "zone_id": ["sw", "se", "nw", "ne"],
            "geometry": [
                Polygon([(0.0, 0.0), (0.0, 0.032), (0.028, 0.032), (0.028, 0.0)]),
                Polygon([(0.028, 0.0), (0.028, 0.032), (0.06, 0.032), (0.06, 0.0)]),
                Polygon([(0.0, 0.032), (0.0, 0.06), (0.028, 0.06), (0.028, 0.032)]),
                Polygon([(0.028, 0.032), (0.028, 0.06), (0.06, 0.06), (0.06, 0.032)]),
            ],
        },
        crs="EPSG:4326",
    )
    store = LocalDataStore(base_path=tmp_path)

    if mapper == "wp_pop":
        handler = make_worldpop_handler(
            project="pop",
            resolution=resolution,
            subdir=f"wp_{resolution}",
            country_rasters={
                "RWA": [("https://data.worldpop.org/GIS/Population/rwa.tif", raster, bounds)]
            },
        )
        view_default = ZonalViewGenerator(zones, data_store=store).map_wp_pop(
            country="RWA", resolution=resolution, handler=handler
        )
        view_intersects = ZonalViewGenerator(zones, data_store=store).map_wp_pop(
            country="RWA",
            resolution=resolution,
            predicate="intersects",
            handler=handler,
        )
        col = "population"
    else:
        handler = make_ghsl_handler(
            product="GHS_POP",
            resolution=resolution,
            coord_system=4326,
            data=raster,
            bounds_4326=bounds,
            subdir=f"gp_{resolution}",
        )
        view_default = ZonalViewGenerator(zones, data_store=store).map_ghsl_pop(
            resolution=resolution, handler=handler
        )
        view_intersects = ZonalViewGenerator(zones, data_store=store).map_ghsl_pop(
            resolution=resolution, predicate="intersects", handler=handler
        )
        col = "ghsl_pop"

    assert float(view_default[col].sum()) == pytest.approx(expected_total)
    assert float(view_intersects[col].sum()) > expected_total


def test_wp_pop_intersects_fast_path_parity_with_polygonize(
    tmp_path, make_worldpop_handler, monkeypatch
):
    handler = make_worldpop_handler(project="pop", resolution=1000)
    store = LocalDataStore(base_path=tmp_path)

    # Zone edges stay strictly inside pixels (never sitting on 0.00, 0.01, ..., 0.04)
    zones = gpd.GeoDataFrame(
        {
            "zone_id": ["z_sw", "z_mid", "z_out"],
            "geometry": [
                Polygon([(0.002, 0.002), (0.002, 0.018), (0.018, 0.018), (0.018, 0.002)]),
                Polygon([(0.013, 0.013), (0.013, 0.027), (0.027, 0.027), (0.027, 0.013)]),
                Polygon([(5.0, 5.0), (5.0, 5.1), (5.1, 5.1), (5.1, 5.0)]),
            ],
        },
        crs="EPSG:4326",
    )
    pop_polys = handler.load_into_geodataframe("RWA")
    expected_zonal = ZonalViewGenerator(zones, data_store=store).map_polygons(
        polygons=pop_polys,
        value_columns="pixel_value",
        aggregation="sum",
        predicate="intersects",
        output_column="population",
    )
    expected_poi = _make_poi_gen(tmp_path).map_polygons(
        polygons=pop_polys,
        value_columns="pixel_value",
        aggregation="sum",
        predicate="intersects",
        map_radius_meters=500,
        output_column="population",
    )

    def _forbid_polygonize(*args, **kwargs):
        raise AssertionError("intersects should use fast raster masking, not polygonize")

    monkeypatch.setattr(handler, "load_into_geodataframe", _forbid_polygonize)

    actual_zonal = ZonalViewGenerator(zones, data_store=store).map_wp_pop(
        country="RWA", predicate="intersects", handler=handler
    )
    actual_poi = _make_poi_gen(tmp_path).map_wp_pop(
        country="RWA", map_radius_meters=500, predicate="intersects", handler=handler
    )
    pd.testing.assert_frame_equal(actual_zonal, expected_zonal, check_dtype=False)
    pd.testing.assert_frame_equal(actual_poi, expected_poi, check_dtype=False)


def test_wp_pop_fractional_and_within_still_use_polygon_path(
    tmp_path, make_worldpop_handler
):
    handler = make_worldpop_handler(project="pop", resolution=1000)
    gen = _make_zonal_gen(tmp_path)

    view_within = gen.map_wp_pop(
        country="RWA",
        predicate="within",
        output_column="pop_within",
        handler=handler,
    )
    view_frac = gen.map_wp_pop(
        country="RWA",
        predicate="fractional",
        output_column="pop_frac",
        handler=handler,
    )
    assert view_within.loc[0, "pop_within"] == pytest.approx(136.0)
    assert view_frac.loc[0, "pop_frac"] == pytest.approx(136.0, rel=1e-2)


def test_zonal_subpixel_warning_on_centroid_within_and_crs_alignment(
    tmp_path, make_worldpop_handler, make_ghsl_handler, caplog
):
    store = LocalDataStore(base_path=tmp_path)
    # Two tiny zones smaller than one 0.01x0.01 pixel, missing all centroids
    tiny_zones_4326 = gpd.GeoDataFrame(
        {
            "zone_id": ["t1", "t2"],
            "geometry": [
                Polygon([(0.001, 0.001), (0.001, 0.003), (0.003, 0.003), (0.003, 0.001)]),
                Polygon([(0.011, 0.011), (0.011, 0.013), (0.013, 0.013), (0.013, 0.011)]),
            ],
        },
        crs="EPSG:4326",
    )

    # 1000m WorldPop with zones in EPSG:3857 (verifies CRS reprojection before area comparison)
    wp_1000 = make_worldpop_handler(project="pop", resolution=1000, subdir="wp_1000")
    gen_wp_1000 = ZonalViewGenerator(
        tiny_zones_4326.to_crs("EPSG:3857"),
        zone_data_crs="EPSG:3857",
        data_store=store,
    )
    with caplog.at_level(logging.WARNING, logger=gen_wp_1000.logger.name):
        view_wp_1000 = gen_wp_1000.map_wp_pop(country="RWA", handler=wp_1000)

    subpixel_msgs = [r.message for r in caplog.records if "smaller than one raster pixel" in r.message]
    assert len(subpixel_msgs) == 1
    assert "fractional" in subpixel_msgs[0]
    assert view_wp_1000["population"].isna().all()

    # Multi-raster age_structures logs sub-pixel warning once per call, not once per tile
    age_handler = make_worldpop_handler(
        release="GR1",
        project="age_structures",
        year=2020,
        resolution=100,
        constrained=False,
        un_adjusted=False,
        subdir="wp_age",
        country_rasters={
            "RWA": [
                ("https://data.worldpop.org/GIS/AgeSex/rwa_f_5_2020.tif", np.full((4, 4), 2.0, dtype=np.float32), (0.0, 0.0, 0.04, 0.04)),
                ("https://data.worldpop.org/GIS/AgeSex/rwa_m_5_2020.tif", np.full((4, 4), 3.0, dtype=np.float32), (0.0, 0.0, 0.04, 0.04)),
            ]
        },
    )
    caplog.clear()
    gen_age = ZonalViewGenerator(tiny_zones_4326, data_store=store)
    with caplog.at_level(logging.WARNING, logger=gen_age.logger.name):
        view_age = gen_age.map_wp_pop(country="RWA", resolution=100, handler=age_handler)

    age_msgs = [r.message for r in caplog.records if "smaller than one raster pixel" in r.message]
    assert len(age_msgs) == 1
    assert "only supported at 1000m" in age_msgs[0]
    assert view_age["population"].isna().all()

    # GHSL 1000m in ESRI:54009 with EPSG:4326 zones
    ghsl_1000_54009 = make_ghsl_handler(
        product="GHS_POP", resolution=1000, coord_system=54009, store=store, subdir="ghsl_54009"
    )
    caplog.clear()
    gen_ghsl = ZonalViewGenerator(tiny_zones_4326, data_store=store)
    with caplog.at_level(logging.WARNING, logger=gen_ghsl.logger.name):
        view_ghsl = gen_ghsl.map_ghsl_pop(resolution=1000, handler=ghsl_1000_54009)

    ghsl_msgs = [r.message for r in caplog.records if "smaller than one raster pixel" in r.message]
    assert len(ghsl_msgs) == 1
    assert "fractional" in ghsl_msgs[0]
    assert view_ghsl["ghsl_pop"].isna().all()

    # Explicit intersects or fractional does not emit centroid_within sub-pixel warning
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=gen_ghsl.logger.name):
        gen_ghsl.map_ghsl_pop(
            resolution=1000, predicate="intersects", output_column="gp_int", handler=ghsl_1000_54009
        )
    assert not [r for r in caplog.records if "smaller than one raster pixel" in r.message]

    # Below 10% threshold (1 tiny zone out of 12): no sub-pixel warning
    big_polys = [
        Polygon([(0.0, 0.0), (0.0, 0.02), (0.02, 0.02), (0.02, 0.0)])
        for _ in range(11)
    ]
    mixed_zones = gpd.GeoDataFrame(
        {
            "zone_id": [f"z{i}" for i in range(12)],
            "geometry": [
                Polygon([(0.001, 0.001), (0.001, 0.003), (0.003, 0.003), (0.003, 0.001)]),
                *big_polys,
            ],
        },
        crs="EPSG:4326",
    )
    caplog.clear()
    gen_mixed = ZonalViewGenerator(mixed_zones, data_store=store)
    with caplog.at_level(logging.WARNING, logger=gen_mixed.logger.name):
        gen_mixed.map_wp_pop(country="RWA", handler=wp_1000)
    assert not [r for r in caplog.records if "smaller than one raster pixel" in r.message]


def test_map_polygons_fractional_validation_and_empty_input_order(tmp_path):
    non_empty = gpd.GeoDataFrame(
        {
            "val": [10.0],
            "geometry": [Polygon([(0.0, 0.0), (0.04, 0.0), (0.04, 0.04), (0.0, 0.04)])],
        },
        crs="EPSG:4326",
    )
    empty = gpd.GeoDataFrame(
        {"val": pd.Series(dtype=float), "geometry": []}, crs="EPSG:4326"
    )

    # Zonal: rejects non-sum on both non-empty and empty inputs
    for polys in (non_empty, empty):
        zonal = _make_zonal_gen(tmp_path)
        with pytest.raises(ValueError) as exc_info:
            zonal.map_polygons(
                polys,
                value_columns="val",
                aggregation="mean",
                predicate="fractional",
            )
        msg = str(exc_info.value)
        assert "mean" in msg
        assert "sum" in msg
        assert "intersects" in msg
        assert "within" in msg

        with pytest.raises(ValueError, match="max"):
            zonal.map_polygons(
                polys,
                value_columns=["val"],
                aggregation={"val": "max"},
                predicate="fractional",
            )

    # POI without map_radius_meters: "map_radius_meters must be provided" comes first
    for polys in (non_empty, empty):
        poi = _make_poi_gen(tmp_path)
        with pytest.raises(ValueError, match="map_radius_meters must be provided"):
            poi.map_polygons(
                polys,
                value_columns="val",
                aggregation="mean",
                predicate="fractional",
            )

    # POI with map_radius_meters: rejects non-sum even when empty
    for polys in (non_empty, empty):
        poi = _make_poi_gen(tmp_path)
        with pytest.raises(ValueError, match="mean"):
            poi.map_polygons(
                polys,
                value_columns="val",
                aggregation="mean",
                predicate="fractional",
                map_radius_meters=500,
            )

    # Polygon counting (value_columns=None) and sum still work on empty input
    zonal_ok = _make_zonal_gen(tmp_path)
    zonal_ok.map_polygons(empty, value_columns=None, aggregation="count", predicate="fractional")
    assert list(zonal_ok.view["polygon_count"]) == [0]
    zonal_ok.map_polygons(
        empty,
        value_columns="val",
        aggregation="sum",
        predicate="fractional",
        output_column="val_sum",
    )
    assert zonal_ok.view["val_sum"].isna().all()


def test_poi_map_zonal_stats_fractional_validation_and_empty_input_order(tmp_path):
    non_empty = gpd.GeoDataFrame(
        {
            "val": [10.0],
            "geometry": [Polygon([(0.0, 0.0), (0.04, 0.0), (0.04, 0.04), (0.0, 0.04)])],
        },
        crs="EPSG:4326",
    )
    empty = gpd.GeoDataFrame(
        {"val": pd.Series(dtype=float), "geometry": []}, crs="EPSG:4326"
    )

    # Without map_radius_meters: "map_radius_meters must be provided" comes first
    for polys in (non_empty, empty):
        poi = _make_poi_gen(tmp_path)
        with pytest.raises(ValueError, match="map_radius_meters must be provided"):
            poi.map_zonal_stats(
                polys,
                value_column="val",
                predicate="fractional",
            )

    # With map_radius_meters and default stat="mean": raises ValueError even when empty
    for polys in (non_empty, empty):
        poi = _make_poi_gen(tmp_path)
        with pytest.raises(ValueError) as exc_info:
            poi.map_zonal_stats(
                polys,
                value_column="val",
                map_radius_meters=500,
                predicate="fractional",
            )
        msg = str(exc_info.value)
        assert "mean" in msg
        assert "sum" in msg
        assert "intersects" in msg
        assert "within" in msg

    # Empty input with omitted value_column and default stat="mean" also raises
    poi_empty_default = _make_poi_gen(tmp_path)
    with pytest.raises(ValueError, match="mean"):
        poi_empty_default.map_zonal_stats(
            empty,
            map_radius_meters=500,
            predicate="fractional",
        )

    # stat="sum" with value_column and stat="count" without value_column work on empty input
    poi_ok = _make_poi_gen(tmp_path)
    poi_ok.map_zonal_stats(
        empty,
        stat="sum",
        value_column="val",
        map_radius_meters=500,
        predicate="fractional",
        output_column="val_sum",
    )
    assert poi_ok.view["val_sum"].isna().all()
    poi_ok.map_zonal_stats(
        empty,
        stat="count",
        value_column=None,
        map_radius_meters=500,
        predicate="fractional",
        output_column="poly_cnt",
    )
    assert list(poi_ok.view["poly_cnt"]) == [0, 0]


def test_map_wp_pop_degree_of_urbanization_rejects_fractional_before_loading_and_subpixel_warning(
    tmp_path, make_worldpop_handler, caplog, monkeypatch
):
    store = LocalDataStore(base_path=tmp_path)
    degurba = make_worldpop_handler(
        project="degree_of_urbanization",
        resolution=1000,
        subdir="wp_degurba",
    )

    load_calls = []

    def _fail_load(*args, **kwargs):
        load_calls.append(("load", args, kwargs))
        raise AssertionError("handler should not load data when fractional is rejected")

    monkeypatch.setattr(degurba, "load_data", _fail_load)
    monkeypatch.setattr(degurba, "load_into_geodataframe", _fail_load)

    # Zonal generator: explicit fractional rejected before loading
    zonal = _make_zonal_gen(tmp_path)
    with pytest.raises(ValueError) as exc_info:
        zonal.map_wp_pop(country="RWA", predicate="fractional", handler=degurba)
    msg = str(exc_info.value)
    assert "median" in msg
    assert "degree_of_urbanization" in msg
    assert not load_calls

    # Buffered POI generator: explicit fractional rejected before loading
    poi = _make_poi_gen(tmp_path)
    with pytest.raises(ValueError, match="median"):
        poi.map_wp_pop(
            country="RWA",
            map_radius_meters=500,
            predicate="fractional",
            handler=degurba,
        )
    assert not load_calls

    # Bare POI generator without radius still raises map_radius_meters error first
    with pytest.raises(ValueError, match="map_radius_meters must be provided"):
        poi.map_wp_pop(country="RWA", predicate="fractional", handler=degurba)

    # Sub-pixel warning under centroid_within does NOT suggest "fractional" for degree_of_urbanization
    degurba_real = make_worldpop_handler(
        release="GR2",
        project="degree_of_urbanization",
        year=2020,
        resolution=1000,
        constrained=True,
        dug_level="L1",
        subdir="wp_degurba_subpixel",
        country_rasters={
            "RWA": [
                (
                    "https://data.worldpop.org/GIS/dug/rwa_GRID_L1_2020.tif",
                    np.full((4, 4), 21.0, dtype=np.float32),
                    (0.0, 0.0, 0.04, 0.04),
                )
            ]
        },
    )
    tiny_zones = gpd.GeoDataFrame(
        {
            "zone_id": ["t1", "t2"],
            "geometry": [
                Polygon([(0.001, 0.001), (0.001, 0.003), (0.003, 0.003), (0.003, 0.001)]),
                Polygon([(0.011, 0.011), (0.011, 0.013), (0.013, 0.013), (0.013, 0.011)]),
            ],
        },
        crs="EPSG:4326",
    )
    gen_tiny = ZonalViewGenerator(tiny_zones, data_store=store)
    with caplog.at_level(logging.WARNING, logger=gen_tiny.logger.name):
        gen_tiny.map_wp_pop(country="RWA", handler=degurba_real)

    subpixel_msgs = [
        r.message for r in caplog.records if "smaller than one raster pixel" in r.message
    ]
    assert len(subpixel_msgs) == 1
    assert "fractional" not in subpixel_msgs[0].lower()
