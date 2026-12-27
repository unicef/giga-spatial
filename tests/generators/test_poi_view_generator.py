from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon

from gigaspatial import PoiViewGenerator
from gigaspatial.core.io.local_data_store import LocalDataStore


def _make_pois(tmp_path, extra_cols=None) -> PoiViewGenerator:
    data = {
        "poi_id": ["poi_1", "poi_2"],
        "geometry": [Point(0.0, 0.0), Point(1.0, 0.0)],
    }
    if extra_cols:
        data.update(extra_cols)
    pois = gpd.GeoDataFrame(data, crs="EPSG:4326")
    return PoiViewGenerator(pois, data_store=LocalDataStore(base_path=tmp_path))


def _make_point_data() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "tests": [10.0, 20.0, 99.0],
            "geometry": [Point(0.001, 0.0), Point(0.002, 0.0), Point(0.1, 0.0)],
        },
        crs="EPSG:4326",
    )


def _make_polygon_data() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "tests": [10.0, 20.0, 99.0],
            "geometry": [
                Polygon([(0.001, -0.001), (0.002, -0.001), (0.002, 0.001), (0.001, 0.001)]),
                Polygon([(0.002, -0.001), (0.003, -0.001), (0.003, 0.001), (0.002, 0.001)]),
                Polygon([(0.1, -0.001), (0.101, -0.001), (0.101, 0.001), (0.1, 0.001)]),
            ],
        },
        crs="EPSG:4326",
    )


def _make_covering_polygon_data() -> gpd.GeoDataFrame:
    """Polygons for point sampling: poi_1 sits in the first, poi_2 in neither."""
    return gpd.GeoDataFrame(
        {
            "tests": [10.0, 99.0],
            "geometry": [
                Polygon([(-0.01, -0.01), (0.01, -0.01), (0.01, 0.01), (-0.01, 0.01)]),
                Polygon([(0.1, -0.01), (0.12, -0.01), (0.12, 0.01), (0.1, 0.01)]),
            ],
        },
        crs="EPSG:4326",
    )


def test_map_zonal_stats_point_data_with_value_column_and_custom_output(tmp_path):
    gen = _make_pois(tmp_path)
    result = gen.map_zonal_stats(
        _make_point_data(),
        stat="sum",
        map_radius_meters=500,
        output_column="tests_sum",
        value_column="tests",
    )

    assert list(result.columns) == ["poi_id", "latitude", "longitude", "tests_sum"]
    assert result.equals(gen.view)
    by_poi = result.set_index("poi_id")["tests_sum"]
    assert by_poi["poi_1"] == pytest.approx(30.0)
    assert pd.isna(by_poi["poi_2"])


def test_map_zonal_stats_point_data_with_value_column_default_output(tmp_path):
    gen = _make_pois(tmp_path)
    result = gen.map_zonal_stats(
        _make_point_data(),
        stat="mean",
        map_radius_meters=500,
        value_column="tests",
    )

    assert list(result.columns) == ["poi_id", "latitude", "longitude", "zonal_stat"]
    by_poi = result.set_index("poi_id")["zonal_stat"]
    assert by_poi["poi_1"] == pytest.approx(15.0)
    assert pd.isna(by_poi["poi_2"])


def test_map_zonal_stats_point_data_without_value_column_counts_points(tmp_path):
    gen = _make_pois(tmp_path)
    result = gen.map_zonal_stats(
        _make_point_data(),
        map_radius_meters=500,
        output_column="pts_count",
    )

    assert list(result.columns) == ["poi_id", "latitude", "longitude", "pts_count"]
    by_poi = result.set_index("poi_id")["pts_count"]
    assert by_poi["poi_1"] == 2
    assert by_poi["poi_2"] == 0


def test_map_zonal_stats_polygon_data_with_value_column(tmp_path):
    gen = _make_pois(tmp_path)
    result = gen.map_zonal_stats(
        _make_polygon_data(),
        stat="sum",
        map_radius_meters=500,
        output_column="poly_tests",
        value_column="tests",
    )

    assert list(result.columns) == ["poi_id", "latitude", "longitude", "poly_tests"]
    by_poi = result.set_index("poi_id")["poly_tests"]
    assert by_poi["poi_1"] == pytest.approx(30.0)
    assert pd.isna(by_poi["poi_2"])


def test_map_zonal_stats_point_data_missing_value_column_raises(tmp_path):
    gen = _make_pois(tmp_path)
    with pytest.raises(ValueError, match="Value column 'missing' not found"):
        gen.map_zonal_stats(
            _make_point_data(),
            stat="sum",
            map_radius_meters=500,
            value_column="missing",
        )


def test_map_zonal_stats_point_data_with_value_column_and_stat_count(tmp_path):
    gen = _make_pois(tmp_path)
    pts = gpd.GeoDataFrame(
        {
            "tests": [10.0, np.nan, 20.0, 99.0],
            "geometry": [
                Point(0.001, 0.0),
                Point(0.0015, 0.0),
                Point(0.002, 0.0),
                Point(0.1, 0.0),
            ],
        },
        crs="EPSG:4326",
    )

    result = gen.map_zonal_stats(
        pts,
        stat="count",
        map_radius_meters=500,
        output_column="tests_count",
        value_column="tests",
    )

    assert list(result.columns) == ["poi_id", "latitude", "longitude", "tests_count"]
    by_poi = result.set_index("poi_id")["tests_count"]
    assert by_poi["poi_1"] == pytest.approx(2.0)
    assert by_poi["poi_2"] == pytest.approx(0.0)


def test_map_zonal_stats_point_data_ignores_poi_attribute_collision(tmp_path):
    gen = _make_pois(tmp_path, extra_cols={"tests": [999.0, 888.0]})
    result = gen.map_zonal_stats(
        _make_point_data(),
        stat="sum",
        map_radius_meters=500,
        output_column="nearby_tests",
        value_column="tests",
    )

    assert list(result.columns) == [
        "poi_id",
        "tests",
        "latitude",
        "longitude",
        "nearby_tests",
    ]
    by_poi = result.set_index("poi_id")
    assert by_poi.loc["poi_1", "tests"] == pytest.approx(999.0)
    assert by_poi.loc["poi_1", "nearby_tests"] == pytest.approx(30.0)
    assert pd.isna(by_poi.loc["poi_2", "nearby_tests"])


def test_map_zonal_stats_polygon_data_ignores_poi_attribute_collision(tmp_path):
    gen = _make_pois(tmp_path, extra_cols={"tests": [999.0, 888.0]})
    result = gen.map_zonal_stats(
        _make_polygon_data(),
        stat="sum",
        map_radius_meters=500,
        output_column="nearby_poly_tests",
        value_column="tests",
    )

    assert list(result.columns) == [
        "poi_id",
        "tests",
        "latitude",
        "longitude",
        "nearby_poly_tests",
    ]
    by_poi = result.set_index("poi_id")
    assert by_poi.loc["poi_1", "tests"] == pytest.approx(999.0)
    assert by_poi.loc["poi_1", "nearby_poly_tests"] == pytest.approx(30.0)
    assert pd.isna(by_poi.loc["poi_2", "nearby_poly_tests"])


def test_map_zonal_stats_polygon_data_without_radius_samples_at_point(tmp_path):
    gen = _make_pois(tmp_path)
    result = gen.map_zonal_stats(
        _make_covering_polygon_data(),
        stat="mean",
        output_column="poly_at_point",
        value_column="tests",
    )

    by_poi = result.set_index("poi_id")["poly_at_point"]
    assert by_poi["poi_1"] == pytest.approx(10.0)
    assert pd.isna(by_poi["poi_2"])


def test_map_zonal_stats_polygon_data_without_radius_explicit_at_point(tmp_path):
    default = _make_pois(tmp_path).map_zonal_stats(
        _make_covering_polygon_data(),
        stat="mean",
        output_column="poly_at_point",
        value_column="tests",
    )
    explicit = _make_pois(tmp_path).map_zonal_stats(
        _make_covering_polygon_data(),
        stat="mean",
        predicate="at_point",
        output_column="poly_at_point",
        value_column="tests",
    )

    by_poi = explicit.set_index("poi_id")["poly_at_point"]
    assert by_poi["poi_1"] == pytest.approx(10.0)
    assert pd.isna(by_poi["poi_2"])
    pd.testing.assert_frame_equal(default, explicit)


def test_map_zonal_stats_polygon_data_invalid_predicates_raise(tmp_path):
    gen = _make_pois(tmp_path)
    polys = _make_covering_polygon_data()

    with pytest.raises(ValueError, match="Unsupported predicate"):
        gen.map_zonal_stats(
            polys,
            stat="mean",
            predicate="touches",
            value_column="tests",
        )

    for predicate in ("within", "fractional"):
        with pytest.raises(ValueError, match="map_radius_meters must be provided"):
            _make_pois(tmp_path).map_zonal_stats(
                polys,
                stat="mean",
                predicate=predicate,
                value_column="tests",
            )

    with pytest.raises(ValueError, match="cannot be used with map_radius_meters"):
        gen.map_zonal_stats(
            polys,
            stat="mean",
            predicate="at_point",
            map_radius_meters=500,
            value_column="tests",
        )


def test_map_zonal_stats_point_data_without_radius_raises(tmp_path):
    gen = _make_pois(tmp_path)
    with pytest.raises(ValueError, match="map_radius_meters must be provided"):
        gen.map_zonal_stats(
            _make_point_data(),
            stat="sum",
            value_column="tests",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Handler injection tests (TDD Slice 1)
# ─────────────────────────────────────────────────────────────────────────────


def _make_poi_gen_in_raster(tmp_path) -> PoiViewGenerator:
    pois = gpd.GeoDataFrame(
        {
            "poi_id": ["p1", "p2"],
            "geometry": [Point(0.015, 0.015), Point(0.035, 0.035)],
        },
        crs="EPSG:4326",
    )
    return PoiViewGenerator(pois, data_store=LocalDataStore(base_path=tmp_path))


def test_poi_map_wp_pop_uses_injected_handler(
    tmp_path, make_worldpop_handler, unexpected_ctor, monkeypatch
):
    import gigaspatial.generators.base as gen_base_mod

    monkeypatch.setattr(
        gen_base_mod, "WPPopulationHandler", unexpected_ctor("WPPopulationHandler")
    )
    handler = make_worldpop_handler()
    gen = _make_poi_gen_in_raster(tmp_path)

    view = gen.map_wp_pop(country="RWA", map_radius_meters=300, handler=handler)
    assert "population" in view.columns


def test_poi_map_built_s_uses_injected_handler(
    tmp_path, make_ghsl_handler, unexpected_ctor, monkeypatch
):
    import gigaspatial.generators.base as gen_base_mod

    monkeypatch.setattr(
        gen_base_mod, "GHSLDataHandler", unexpected_ctor("GHSLDataHandler")
    )
    handler = make_ghsl_handler(product="GHS_BUILT_S", coord_system=4326)
    gen = _make_poi_gen_in_raster(tmp_path)

    view = gen.map_built_s(map_radius_meters=300, handler=handler)
    assert "built_surface_m2" in view.columns


def test_poi_map_smod_uses_injected_handler(
    tmp_path, make_ghsl_handler, unexpected_ctor, monkeypatch
):
    import gigaspatial.generators.base as gen_base_mod

    monkeypatch.setattr(
        gen_base_mod, "GHSLDataHandler", unexpected_ctor("GHSLDataHandler")
    )
    handler = make_ghsl_handler(product="GHS_SMOD", resolution=1000, coord_system=54009)
    gen = _make_poi_gen_in_raster(tmp_path)

    view = gen.map_smod(handler=handler)
    assert "smod_class" in view.columns


@pytest.mark.parametrize("find_globally", [False, True])
def test_poi_find_nearest_buildings_uses_injected_handler(
    tmp_path, unexpected_ctor, monkeypatch, find_globally
):
    from types import SimpleNamespace
    import gigaspatial.handlers.google_ms_combined_buildings as gms_mod

    monkeypatch.setattr(
        gms_mod,
        "GoogleMSBuildingsHandler",
        unexpected_ctor("GoogleMSBuildingsHandler"),
    )

    building_file = tmp_path / "rwa.parquet"
    fake_handler = SimpleNamespace(
        config=SimpleNamespace(),
        reader=SimpleNamespace(resolve_source_paths=lambda country, **kw: [building_file]),
        select_options=lambda kw, cfg=None: {},
        ensure_data_available=lambda country, **kw: True,
        load_centroids=lambda fp: {"coords": np.array([[0.0, 0.0], [1.0, 0.0]])},
    )

    gen = _make_pois(tmp_path)
    view = gen.find_nearest_buildings(
        country="RWA",
        search_radius=500,
        find_nearest_globally=find_globally,
        handler=fake_handler,
    )
    assert "nearest_building_distance_m" in view.columns
    assert view.set_index("poi_id").loc["poi_1", "nearest_building_distance_m"] == pytest.approx(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# WorldPop (map_wp_pop) offline characterization tests (TDD Slice 2)
# ─────────────────────────────────────────────────────────────────────────────


def _make_raster_pois(tmp_path) -> PoiViewGenerator:
    """Create POIs at known positions relative to the (0.0, 0.0, 0.04, 0.04) 4x4 grid."""
    pois = gpd.GeoDataFrame(
        {
            "poi_id": ["center_pixel", "sw_corner", "outside"],
            "geometry": [
                Point(0.015, 0.015),  # center of row=2, col=1 (value 10)
                Point(0.01, 0.01),  # shared corner of [9, 10, 13, 14]
                Point(5.0, 5.0),  # outside raster extent
            ],
        },
        crs="EPSG:4326",
    )
    return PoiViewGenerator(pois, data_store=LocalDataStore(base_path=tmp_path))


def test_poi_map_wp_pop_intersects_sum(tmp_path, make_worldpop_handler):
    handler = make_worldpop_handler(project="pop", resolution=1000)
    gen = _make_raster_pois(tmp_path)

    view = gen.map_wp_pop(
        country="RWA",
        map_radius_meters=150,
        predicate="intersects",
        output_column="wp_pop_sum",
        handler=handler,
    )

    by_id = view.set_index("poi_id")["wp_pop_sum"]
    assert by_id["center_pixel"] == pytest.approx(10.0)
    assert by_id["sw_corner"] == pytest.approx(9.0 + 10.0 + 13.0 + 14.0)
    assert pd.isna(by_id["outside"])


def test_poi_map_wp_pop_degree_of_urbanization_forces_median(tmp_path, make_worldpop_handler):
    dug_data = np.array(
        [
            [11, 11, 12, 12],
            [11, 12, 21, 30],
            [10, 12, 21, 30],
            [13, 30, 21, 30],
        ],
        dtype=np.float32,
    )
    handler = make_worldpop_handler(
        release="GR2",
        project="degree_of_urbanization",
        year=2020,
        resolution=1000,
        constrained=True,
        dug_level="L1",
        country_rasters={
            "RWA": [
                (
                    "https://data.worldpop.org/GIS/dug/rwa_GRID_L1_2020.tif",
                    dug_data,
                    (0.0, 0.0, 0.04, 0.04),
                )
            ]
        },
    )
    gen = _make_raster_pois(tmp_path)

    view = gen.map_wp_pop(
        country="RWA",
        map_radius_meters=150,
        predicate="intersects",
        output_column="dug_class",
        handler=handler,
    )

    by_id = view.set_index("poi_id")["dug_class"]
    assert by_id["center_pixel"] == pytest.approx(12.0)
    # sw_corner intersects SW 4 cells: [10, 12, 13, 30] -> median is 12.5
    assert by_id["sw_corner"] == pytest.approx(12.5)
    assert pd.isna(by_id["outside"])


def test_poi_map_wp_pop_centroid_within_single_and_multi_country(
    tmp_path, make_worldpop_handler, default_raster_data
):
    handler = make_worldpop_handler(
        project="pop",
        resolution=1000,
        country_rasters={
            "RWA": [
                (
                    "https://data.worldpop.org/GIS/Population/rwa_2020.tif",
                    default_raster_data,
                    (0.0, 0.0, 0.04, 0.04),
                )
            ],
            "BDI": [
                (
                    "https://data.worldpop.org/GIS/Population/bdi_2020.tif",
                    np.full((4, 4), 100.0, dtype=np.float32),
                    (0.04, 0.0, 0.08, 0.04),
                )
            ],
        },
    )

    # Single country: 1200m buffer around (0.01, 0.01) contains centroids of [9, 10, 13, 14]
    gen_single = _make_raster_pois(tmp_path)
    single_view = gen_single.map_wp_pop(
        country="RWA",
        map_radius_meters=1200,
        predicate="centroid_within",
        output_column="pop_single",
        handler=handler,
    )
    by_single = single_view.set_index("poi_id")["pop_single"]
    # 1200m (~0.0108 deg) around (0.015, 0.015) includes centroids of 5 pixels: 6 + 9 + 10 + 11 + 14 = 50.0
    assert by_single["center_pixel"] == pytest.approx(50.0)
    assert by_single["sw_corner"] == pytest.approx(46.0)
    assert pd.isna(by_single["outside"])

    # Multi-country list: one POI in RWA and one POI in BDI
    pois_multi = gpd.GeoDataFrame(
        {
            "poi_id": ["in_rwa", "in_bdi"],
            "geometry": [Point(0.015, 0.015), Point(0.055, 0.015)],
        },
        crs="EPSG:4326",
    )
    gen_multi = PoiViewGenerator(pois_multi, data_store=LocalDataStore(base_path=tmp_path))
    multi_view = gen_multi.map_wp_pop(
        country=["RWA", "BDI"],
        map_radius_meters=150,
        predicate="centroid_within",
        output_column="pop_multi",
        handler=handler,
    )
    by_multi = multi_view.set_index("poi_id")["pop_multi"]
    assert by_multi["in_rwa"] == pytest.approx(10.0)
    assert by_multi["in_bdi"] == pytest.approx(100.0)


def test_poi_map_wp_pop_age_structures_sums_rasters_and_rejects_multi_country(
    tmp_path, make_worldpop_handler
):
    age_handler = make_worldpop_handler(
        release="GR1",
        project="age_structures",
        year=2020,
        resolution=100,
        constrained=False,
        un_adjusted=False,
        country_rasters={
            "RWA": [
                (
                    "https://data.worldpop.org/GIS/AgeSex/rwa_f_5_2020.tif",
                    np.full((4, 4), 2.0, dtype=np.float32),
                    (0.0, 0.0, 0.04, 0.04),
                ),
                (
                    "https://data.worldpop.org/GIS/AgeSex/rwa_m_5_2020.tif",
                    np.full((4, 4), 3.0, dtype=np.float32),
                    (0.0, 0.0, 0.04, 0.04),
                ),
            ]
        },
    )

    gen = _make_raster_pois(tmp_path)
    with pytest.raises(ValueError, match="age_structures"):
        gen.map_wp_pop(
            country=["RWA", "BDI"],
            map_radius_meters=150,
            predicate="centroid_within",
            handler=age_handler,
        )

    view = gen.map_wp_pop(
        country="RWA",
        map_radius_meters=1200,
        predicate="centroid_within",
        output_column="age_pop",
        handler=age_handler,
    )
    by_id = view.set_index("poi_id")["age_pop"]
    # 1200m around center_pixel covers 5 cell centroids (5*(2+3) = 25); sw_corner covers 4 cells (4*(2+3) = 20)
    assert by_id["center_pixel"] == pytest.approx(25.0)
    assert by_id["sw_corner"] == pytest.approx(20.0)
    assert pd.isna(by_id["outside"])


def test_poi_map_wp_pop_fractional_1000m_vs_100m_fallback_warning(
    tmp_path, make_worldpop_handler, caplog, monkeypatch
):
    import logging

    uniform_data = np.full((4, 4), 10.0, dtype=np.float32)

    handler_1000 = make_worldpop_handler(
        project="pop",
        resolution=1000,
        subdir="wp_1000",
        country_rasters={
            "RWA": [
                (
                    "https://data.worldpop.org/GIS/Population/rwa_1000.tif",
                    uniform_data,
                    (0.0, 0.0, 0.04, 0.04),
                )
            ]
        },
    )
    # POI at (0.015, 0.015) with 150m radius lies entirely within 1 pixel (~1.11km x 1.11km):
    # fractional area weight is pi * 150^2 / (pixel_area_m2) << 10.0, whereas intersects gives 10.0
    pois = gpd.GeoDataFrame(
        {"poi_id": ["p1"], "geometry": [Point(0.015, 0.015)]},
        crs="EPSG:4326",
    )
    gen_1000 = PoiViewGenerator(pois, data_store=LocalDataStore(base_path=tmp_path))
    view_1000 = gen_1000.map_wp_pop(
        country="RWA",
        map_radius_meters=150,
        resolution=1000,
        predicate="fractional",
        output_column="pop_frac",
        handler=handler_1000,
    )
    frac_val = view_1000.loc[0, "pop_frac"]
    assert 0.0 < frac_val < 2.0

    handler_100 = make_worldpop_handler(
        project="pop",
        resolution=100,
        subdir="wp_100",
        country_rasters={
            "RWA": [
                (
                    "https://data.worldpop.org/GIS/Population/rwa_100.tif",
                    uniform_data,
                    (0.0, 0.0, 0.04, 0.04),
                )
            ]
        },
    )
    gen_100 = PoiViewGenerator(pois, data_store=LocalDataStore(base_path=tmp_path))
    monkeypatch.setattr(gen_100.logger, "propagate", True)
    with caplog.at_level(logging.WARNING):
        view_100 = gen_100.map_wp_pop(
            country="RWA",
            map_radius_meters=150,
            resolution=100,
            predicate="fractional",
            output_column="pop_100",
            handler=handler_100,
        )

    assert any("intersects" in rec.message for rec in caplog.records)
    assert view_100.loc[0, "pop_100"] == pytest.approx(10.0)


# ─────────────────────────────────────────────────────────────────────────────
# GHSL (map_built_s, map_smod) offline characterization tests (TDD Slice 3)
# ─────────────────────────────────────────────────────────────────────────────


def test_poi_map_built_s_default_and_custom_stat_and_column(tmp_path, make_ghsl_handler):
    built_h = make_ghsl_handler(product="GHS_BUILT_S", year=2020, resolution=100, coord_system=4326)
    gen = _make_raster_pois(tmp_path)

    view = gen.map_built_s(map_radius_meters=1200, handler=built_h)
    by_id = view.set_index("poi_id")["built_surface_m2"]
    assert by_id["center_pixel"] == pytest.approx(50.0)
    assert by_id["sw_corner"] == pytest.approx(46.0)
    assert pd.isna(by_id["outside"])

    view = gen.map_built_s(
        map_radius_meters=1200,
        stat="mean",
        output_column="custom_built_mean",
        handler=built_h,
    )
    by_mean = view.set_index("poi_id")["custom_built_mean"]
    assert by_mean["center_pixel"] == pytest.approx(10.0)
    assert by_mean["sw_corner"] == pytest.approx(11.5)


def test_poi_map_smod_reprojects_to_mollweide_and_samples(tmp_path, make_ghsl_handler):
    smod_data = np.array(
        [
            [11, 11, 30, 30],
            [11, 11, 30, 30],
            [12, 12, 23, 23],
            [12, 12, 23, 23],
        ],
        dtype=np.float32,
    )
    smod_h = make_ghsl_handler(
        product="GHS_SMOD",
        year=2020,
        resolution=1000,
        coord_system=54009,
        data=smod_data,
    )
    assert smod_h.config.crs == "ESRI:54009"

    pois = gpd.GeoDataFrame(
        {
            "poi_id": ["sw_poi", "ne_poi"],
            "geometry": [Point(0.005, 0.005), Point(0.035, 0.035)],
        },
        crs="EPSG:4326",
    )
    gen = PoiViewGenerator(pois, data_store=LocalDataStore(base_path=tmp_path))

    # Default direct point sampling (reprojected from EPSG:4326 -> ESRI:54009)
    view = gen.map_smod(handler=smod_h)
    by_id = view.set_index("poi_id")["smod_class"]
    assert by_id["sw_poi"] == pytest.approx(12.0)
    assert by_id["ne_poi"] == pytest.approx(30.0)

    # Buffered sampling (median within buffer in ESRI:54009)
    view = gen.map_smod(map_radius_meters=300, output_column="smod_buf", handler=smod_h)
    by_buf = view.set_index("poi_id")["smod_buf"]
    assert by_buf["sw_poi"] == pytest.approx(12.0)
    assert by_buf["ne_poi"] == pytest.approx(30.0)


# ─────────────────────────────────────────────────────────────────────────────
# ID-column normalization, xfail bugs, and view lifecycle (TDD Slice 4)
# ─────────────────────────────────────────────────────────────────────────────


def test_poi_id_column_default_autogeneration_and_custom_rename_and_duplicate_raises(
    tmp_path,
):
    store = LocalDataStore(base_path=tmp_path)

    # Default poi_id_column="poi_id" absent -> auto-generated poi_0..N across input types
    df_gen = PoiViewGenerator(
        pd.DataFrame({"latitude": [0.01, 0.02], "longitude": [0.01, 0.02]}),
        data_store=store,
    )
    assert list(df_gen.view["poi_id"]) == ["poi_0", "poi_1"]

    gdf_gen = PoiViewGenerator(
        gpd.GeoDataFrame(geometry=[Point(0.01, 0.01), Point(0.02, 0.02)], crs="EPSG:4326"),
        data_store=store,
    )
    assert list(gdf_gen.view["poi_id"]) == ["poi_0", "poi_1"]

    tuple_gen = PoiViewGenerator([(0.01, 0.01), (0.02, 0.02)], data_store=store)
    assert list(tuple_gen.view["poi_id"]) == ["poi_0", "poi_1"]

    dict_gen = PoiViewGenerator(
        [{"lat": 0.01, "lon": 0.01}, {"lat": 0.02, "lon": 0.02}], data_store=store
    )
    assert list(dict_gen.view["poi_id"]) == ["poi_0", "poi_1"]

    # Custom poi_id_column present -> renamed to canonical 'poi_id'
    custom_gen = PoiViewGenerator(
        pd.DataFrame(
            {
                "school_id": ["sch_a", "sch_b"],
                "latitude": [0.01, 0.02],
                "longitude": [0.01, 0.02],
            }
        ),
        poi_id_column="school_id",
        data_store=store,
    )
    assert "poi_id" in custom_gen.view.columns
    assert "school_id" not in custom_gen.view.columns
    assert list(custom_gen.view["poi_id"]) == ["sch_a", "sch_b"]

    # Duplicate IDs -> ValueError
    dup_df = pd.DataFrame(
        {"school_id": ["dup", "dup"], "latitude": [0.01, 0.02], "longitude": [0.01, 0.02]}
    )
    with pytest.raises(ValueError, match="contains duplicate values"):
        PoiViewGenerator(dup_df, poi_id_column="school_id", data_store=store)


def test_poi_missing_custom_id_column_on_dataframe_raises(tmp_path):
    df = pd.DataFrame({"latitude": [0.01], "longitude": [0.01]})
    with pytest.raises(ValueError):
        PoiViewGenerator(
            df,
            poi_id_column="school_id",
            data_store=LocalDataStore(base_path=tmp_path),
        )


def test_poi_projected_geodataframe_extracts_wgs84_lat_lon(tmp_path):
    projected = gpd.GeoDataFrame(
        {"poi_id": ["p1"]},
        geometry=[Point(30.0, -2.0)],
        crs="EPSG:4326",
    ).to_crs("EPSG:3857")

    gen = PoiViewGenerator(projected, data_store=LocalDataStore(base_path=tmp_path))
    assert gen.view.loc[0, "longitude"] == pytest.approx(30.0)
    assert gen.view.loc[0, "latitude"] == pytest.approx(-2.0)


def test_poi_view_chaining_exports_and_save_view(
    tmp_path, make_worldpop_handler, make_ghsl_handler
):
    store = LocalDataStore(base_path=tmp_path)
    wp_h = make_worldpop_handler(project="pop", resolution=1000, store=store, subdir="wp")
    built_h = make_ghsl_handler(
        product="GHS_BUILT_S",
        year=2020,
        resolution=100,
        coord_system=4326,
        store=store,
        subdir="ghsl_b",
    )
    smod_h = make_ghsl_handler(
        product="GHS_SMOD",
        year=2020,
        resolution=1000,
        coord_system=54009,
        store=store,
        subdir="ghsl_s",
    )

    pois = gpd.GeoDataFrame(
        {
            "poi_id": ["center_pixel", "sw_corner"],
            "geometry": [Point(0.015, 0.015), Point(0.01, 0.01)],
        },
        crs="EPSG:4326",
    )
    gen = PoiViewGenerator(pois, data_store=store)

    gen.map_wp_pop(
        country="RWA",
        map_radius_meters=150,
        output_column="wp_pop",
        handler=wp_h,
    )
    gen.map_built_s(
        map_radius_meters=150,
        output_column="built_m2",
        handler=built_h,
    )
    chained = gen.map_smod(output_column="smod_val", handler=smod_h)

    expected_cols = {"poi_id", "wp_pop", "built_m2", "smod_val"}
    assert expected_cols <= set(chained.columns)

    df = gen.to_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert not isinstance(df, gpd.GeoDataFrame)
    assert "geometry" not in df.columns
    assert expected_cols <= set(df.columns)

    gdf = gen.to_geodataframe()
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert "geometry" in gdf.columns
    assert gdf.crs == "EPSG:4326"
    assert expected_cols <= set(gdf.columns)

    csv_path = gen.save_view(tmp_path / "views" / "poi_out.csv")
    parquet_path = gen.save_view(tmp_path / "views" / "poi_out.parquet")
    assert csv_path.exists()
    assert parquet_path.exists()

    df_csv = pd.read_csv(csv_path)
    df_pq = pd.read_parquet(parquet_path)
    assert expected_cols <= set(df_csv.columns)
    assert expected_cols <= set(df_pq.columns)
    assert df_pq.set_index("poi_id").loc["center_pixel", "wp_pop"] == pytest.approx(10.0)


def test_poi_save_view_geojson(tmp_path):
    store = LocalDataStore(base_path=tmp_path)
    pois = gpd.GeoDataFrame(
        {"poi_id": ["p1"], "geometry": [Point(0.015, 0.015)]},
        crs="EPSG:4326",
    )
    gen = PoiViewGenerator(pois, data_store=store)
    out_path = gen.save_view(tmp_path / "views" / "poi_out.geojson")
    loaded = gpd.read_file(out_path)
    assert list(loaded["poi_id"]) == ["p1"]


# ─────────────────────────────────────────────────────────────────────────────
# Ticket 03: BaseViewGenerator extraction and unified contracts
# ─────────────────────────────────────────────────────────────────────────────


def test_poi_inherits_internal_base_and_base_is_unexported(tmp_path):
    import gigaspatial
    import gigaspatial.generators as gens
    import gigaspatial.generators.zonal as zonal_gens
    from gigaspatial.generators.base import BaseViewGenerator

    assert issubclass(PoiViewGenerator, BaseViewGenerator)
    assert "BaseViewGenerator" not in gigaspatial.__all__
    assert "BaseViewGenerator" not in gens.__all__
    assert "BaseViewGenerator" not in zonal_gens.__all__
    assert not hasattr(gigaspatial, "BaseViewGenerator")

    gen = _make_pois(tmp_path)
    assert isinstance(gen, BaseViewGenerator)
    assert not hasattr(gen, "config")


def test_poi_view_and_to_dataframe_return_defensive_copies(tmp_path):
    gen = _make_pois(tmp_path)

    v = gen.view
    v["hacked"] = 123
    assert "hacked" not in gen.view.columns

    df = gen.to_dataframe()
    df["hacked_2"] = 456
    assert "hacked_2" not in gen.to_dataframe().columns


def test_poi_id_validation_missing_collision_and_missing_crs(tmp_path):
    store = LocalDataStore(base_path=tmp_path)

    # Missing custom poi_id_column on GeoDataFrame, dict list, tuple list
    gdf_no_col = gpd.GeoDataFrame(
        {"geometry": [Point(0.01, 0.01)]}, crs="EPSG:4326"
    )
    with pytest.raises(ValueError, match="school_id"):
        PoiViewGenerator(gdf_no_col, poi_id_column="school_id", data_store=store)

    with pytest.raises(ValueError, match="school_id"):
        PoiViewGenerator(
            [{"latitude": 0.01, "longitude": 0.01}],
            poi_id_column="school_id",
            data_store=store,
        )

    with pytest.raises(ValueError, match="school_id"):
        PoiViewGenerator(
            [(0.01, 0.01)], poi_id_column="school_id", data_store=store
        )

    # Collision with existing 'poi_id' column alongside custom poi_id_column
    colliding_df = pd.DataFrame(
        {
            "poi_id": ["p1"],
            "school_id": ["s1"],
            "latitude": [0.01],
            "longitude": [0.01],
        }
    )
    with pytest.raises(ValueError, match="poi_id"):
        PoiViewGenerator(colliding_df, poi_id_column="school_id", data_store=store)

    colliding_gdf = gpd.GeoDataFrame(
        {"poi_id": ["p1"], "school_id": ["s1"], "geometry": [Point(0.01, 0.01)]},
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="poi_id"):
        PoiViewGenerator(colliding_gdf, poi_id_column="school_id", data_store=store)

    # Naive GeoDataFrame without CRS raises ValueError
    naive_gdf = gpd.GeoDataFrame(
        {"poi_id": ["p1"], "geometry": [Point(0.01, 0.01)]}, crs=None
    )
    with pytest.raises(ValueError, match="CRS"):
        PoiViewGenerator(naive_gdf, data_store=store)


def test_poi_overwrite_contract_across_map_methods(
    tmp_path, make_worldpop_handler, make_ghsl_handler
):
    from types import SimpleNamespace

    store = LocalDataStore(base_path=tmp_path)
    gen = _make_poi_gen_in_raster(tmp_path)

    # map_points
    gen.map_points(
        _make_point_data(),
        map_radius_meters=500,
        output_column="pts_c",
    )
    with pytest.raises(ValueError, match="already exist"):
        gen.map_points(_make_point_data(), map_radius_meters=500, output_column="pts_c")
    updated = gen.map_points(
        _make_point_data(),
        map_radius_meters=500,
        output_column="pts_c",
        overwrite=True,
    )
    assert "pts_c" in updated.columns

    # map_polygons
    polys = _make_polygon_data()
    gen.map_polygons(polys, map_radius_meters=500, output_column="poly_c")
    with pytest.raises(ValueError, match="already exist"):
        gen.map_polygons(polys, map_radius_meters=500, output_column="poly_c")
    gen.map_polygons(
        polys, map_radius_meters=500, output_column="poly_c", overwrite=True
    )

    # map_zonal_stats
    gen.map_zonal_stats(
        _make_point_data(),
        stat="mean",
        map_radius_meters=500,
        value_column="tests",
    )
    with pytest.raises(ValueError, match="already exist"):
        gen.map_zonal_stats(
            _make_point_data(),
            stat="sum",
            map_radius_meters=500,
            value_column="tests",
        )
    gen.map_zonal_stats(
        _make_point_data(),
        stat="sum",
        map_radius_meters=500,
        value_column="tests",
        overwrite=True,
    )

    # map_nearest_points
    target_pts = pd.DataFrame(
        {"tid": ["t1"], "latitude": [0.015], "longitude": [0.015]}
    )
    gen.map_nearest_points(target_pts, id_column="tid", output_prefix="np")
    with pytest.raises(ValueError, match="already exist"):
        gen.map_nearest_points(target_pts, id_column="tid", output_prefix="np")
    gen.map_nearest_points(
        target_pts, id_column="tid", output_prefix="np", overwrite=True
    )

    # map_wp_pop & map_built_s & map_smod
    wp_h = make_worldpop_handler(store=store, subdir="wp_ov")
    built_h = make_ghsl_handler(product="GHS_BUILT_S", coord_system=4326, store=store, subdir="b_ov")
    smod_h = make_ghsl_handler(product="GHS_SMOD", resolution=1000, coord_system=54009, store=store, subdir="s_ov")

    gen.map_wp_pop(country="RWA", map_radius_meters=200, handler=wp_h)
    with pytest.raises(ValueError, match="already exist"):
        gen.map_wp_pop(country="RWA", map_radius_meters=200, handler=wp_h)
    gen.map_wp_pop(country="RWA", map_radius_meters=200, handler=wp_h, overwrite=True)

    gen.map_built_s(handler=built_h)
    with pytest.raises(ValueError, match="already exist"):
        gen.map_built_s(handler=built_h)
    gen.map_built_s(handler=built_h, overwrite=True)

    gen.map_smod(handler=smod_h)
    with pytest.raises(ValueError, match="already exist"):
        gen.map_smod(handler=smod_h)
    gen.map_smod(handler=smod_h, overwrite=True)

    # map_rwi
    rwi_gdf = gpd.GeoDataFrame(
        {
            "rwi": [1.2],
            "geometry": [
                Polygon([(0.0, 0.0), (0.0, 0.05), (0.05, 0.05), (0.05, 0.0)])
            ],
        },
        crs="EPSG:4326",
    )
    rwi_h = SimpleNamespace(
        config=SimpleNamespace(get_relevant_data_units=lambda c: ["u"]),
        load_as_geodataframe=lambda c, ensure_available=True: rwi_gdf,
    )
    gen.map_rwi(country="RWA", handler=rwi_h)
    with pytest.raises(ValueError, match="already exist"):
        gen.map_rwi(country="RWA", handler=rwi_h)
    gen.map_rwi(country="RWA", handler=rwi_h, overwrite=True)


def test_poi_shared_methods_ghsl_rwi_points_polygons_rasters(
    tmp_path, make_ghsl_handler
):
    from types import SimpleNamespace

    store = LocalDataStore(base_path=tmp_path)
    gen = _make_poi_gen_in_raster(tmp_path)

    # map_ghsl & map_ghsl_pop (intersects + fractional)
    pop_1000 = make_ghsl_handler(
        product="GHS_POP", resolution=1000, coord_system=4326, store=store, subdir="gp1000"
    )
    view = gen.map_ghsl(handler=pop_1000, stat="mean", output_column="ghsl_mean")
    assert "ghsl_mean" in view.columns
    view = gen.map_ghsl_pop(
        resolution=1000,
        predicate="fractional",
        map_radius_meters=200,
        output_column="gp_frac",
        handler=pop_1000,
    )
    assert view.set_index("poi_id").loc["p1", "gp_frac"] > 0.0

    # map_rwi honors explicit output_column verbatim vs None -> rwi_{aggregation}
    rwi_gdf = gpd.GeoDataFrame(
        {
            "rwi": [2.5],
            "geometry": [
                Polygon([(0.0, 0.0), (0.0, 0.05), (0.05, 0.05), (0.05, 0.0)])
            ],
        },
        crs="EPSG:4326",
    )
    rwi_h = SimpleNamespace(
        config=SimpleNamespace(get_relevant_data_units=lambda c: ["u"]),
        load_as_geodataframe=lambda c, ensure_available=True: rwi_gdf,
    )
    gen.map_rwi(
        country="RWA",
        aggregation="median",
        output_column="custom_wealth",
        handler=rwi_h,
    )
    assert "custom_wealth" in gen.view.columns
    gen.map_rwi(country="RWA", aggregation="median", handler=rwi_h)
    assert "rwi_median" in gen.view.columns

    # map_polygons with value_columns=None counts without mutating input
    polys = _make_polygon_data()
    orig_cols = list(polys.columns)
    gen2 = _make_pois(tmp_path)
    view2 = gen2.map_polygons(polys, map_radius_meters=500, output_column="poly_cnt")
    assert list(polys.columns) == orig_cols
    assert view2.set_index("poi_id").loc["poi_1", "poly_cnt"] == 2
    assert view2.set_index("poi_id").loc["poi_2", "poly_cnt"] == 0


def test_poi_empty_data_contract_including_google_and_ms_buildings(tmp_path):
    from types import SimpleNamespace

    gen = _make_pois(tmp_path)

    # Empty map_google_buildings -> self.view (DataFrame) with NaN columns
    empty_google = gpd.GeoDataFrame(
        columns=["full_plus_code", "area_in_meters", "geometry"],
        geometry="geometry",
        crs="EPSG:4326",
    )
    google_h = SimpleNamespace(
        load_points=lambda gdf, ensure_available=True, **kw: empty_google
    )
    v_g = gen.map_google_buildings(handler=google_h)
    assert isinstance(v_g, pd.DataFrame) and not isinstance(v_g, gpd.GeoDataFrame)
    assert v_g.equals(gen.view)
    assert {"nearest_google_building_id", "nearest_google_building_distance"} <= set(
        v_g.columns
    )
    assert v_g["nearest_google_building_id"].isna().all()
    assert v_g["nearest_google_building_distance"].isna().all()

    # Empty map_ms_buildings -> self.view (DataFrame) with NaN columns (no GeoDataFrame leak)
    empty_ms = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    ms_h = SimpleNamespace(load_data=lambda gdf, ensure_available=True: empty_ms)
    v_ms = gen.map_ms_buildings(handler=ms_h)
    assert isinstance(v_ms, pd.DataFrame) and not isinstance(v_ms, gpd.GeoDataFrame)
    assert v_ms.equals(gen.view)
    assert {"nearest_ms_building_id", "nearest_ms_building_distance"} <= set(
        v_ms.columns
    )
    assert v_ms["nearest_ms_building_id"].isna().all()
    assert v_ms["nearest_ms_building_distance"].isna().all()

    # Empty map_nearest_points -> self.view with NaN columns
    v_np = gen.map_nearest_points(
        pd.DataFrame(columns=["latitude", "longitude"]), output_prefix="empty_np"
    )
    assert {"empty_np_id", "empty_np_distance"} <= set(v_np.columns)
    assert v_np["empty_np_id"].isna().all()
    assert v_np["empty_np_distance"].isna().all()

    # Empty map_rasters([]) -> self.view with NaN / 0
    v_r = gen.map_rasters([], stat="mean", output_column="empty_r")
    assert v_r["empty_r"].isna().all()
    v_rc = gen.map_rasters([], stat="count", output_column="empty_rc")
    assert list(v_rc["empty_rc"]) == [0, 0]

    # Empty map_zonal_stats -> self.view
    v_zs = gen.map_zonal_stats(
        gpd.GeoDataFrame(geometry=[], crs="EPSG:4326"),
        stat="mean",
        value_column="tests",
        output_column="empty_zs",
    )
    assert v_zs["empty_zs"].isna().all()

    # Empty map_aqueduct_flood_hazard -> self.view with NaN
    aq_h = SimpleNamespace(
        config=SimpleNamespace(
            DATASET_URL="https://example.invalid/aq.tif",
            _get_filename=lambda: "inunriver_hist.tif",
        ),
        load_data=lambda gdf, ensure_available=True, **kw: [],
    )
    v_aq = gen.map_aqueduct_flood_hazard(handler=aq_h)
    assert v_aq["inunriver_hist_meters"].isna().all()

    # Empty building files in find_nearest_buildings -> NaN + False
    gms_empty_h = SimpleNamespace(
        config=SimpleNamespace(),
        reader=SimpleNamespace(resolve_source_paths=lambda c, **kw: []),
        select_options=lambda kw, cfg=None: {},
        ensure_data_available=lambda c, **kw: True,
    )
    v_b = gen.find_nearest_buildings(
        country="RWA", search_radius=500, handler=gms_empty_h
    )
    assert v_b["nearest_building_distance_m"].isna().all()
    assert list(v_b["building_within_500m"]) == [False, False]


def test_poi_availability_and_resolution_failures_propagate(tmp_path):
    from types import SimpleNamespace

    gen = _make_pois(tmp_path)

    failing_gms = SimpleNamespace(
        config=SimpleNamespace(),
        reader=SimpleNamespace(resolve_source_paths=lambda c, **kw: []),
        select_options=lambda kw, cfg=None: {},
        ensure_data_available=lambda c, **kw: False,
    )
    with pytest.raises(RuntimeError, match="availability"):
        gen.find_nearest_buildings(country="RWA", handler=failing_gms)
    with pytest.raises(RuntimeError, match="availability"):
        gen.find_nearest_buildings(
            country="RWA", find_nearest_globally=True, handler=failing_gms
        )

    failing_rwi = SimpleNamespace(
        config=SimpleNamespace(get_relevant_data_units=lambda c: []),
    )
    with pytest.raises(ValueError, match="RWI"):
        gen.map_rwi(country="RWA", handler=failing_rwi)


def test_poi_ensure_available_constructor_and_per_call_override(tmp_path):
    from types import SimpleNamespace

    observed = []
    empty_ms = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    ms_h = SimpleNamespace(
        load_data=lambda gdf, ensure_available=True: (
            observed.append(ensure_available) or empty_ms
        )
    )

    pois = gpd.GeoDataFrame(
        {"poi_id": ["p1"], "geometry": [Point(0.01, 0.01)]}, crs="EPSG:4326"
    )
    gen = PoiViewGenerator(
        pois, data_store=LocalDataStore(base_path=tmp_path), ensure_available=False
    )
    gen.map_ms_buildings(handler=ms_h)
    gen.map_ms_buildings(handler=ms_h, ensure_available=True, overwrite=True)
    assert observed == [False, True]


def test_poi_save_view_formats(tmp_path):
    import warnings

    store = LocalDataStore(base_path=tmp_path)
    pois = gpd.GeoDataFrame(
        {"poi_id": ["p1"], "geometry": [Point(0.015, 0.015)]}, crs="EPSG:4326"
    )
    gen = PoiViewGenerator(pois, data_store=store)

    # Direct save_view(path) without DeprecationWarning across CSV, Parquet, GeoJSON, GPKG
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        csv_p = gen.save_view(tmp_path / "out" / "pois.csv")
        pq_p = gen.save_view(tmp_path / "out" / "pois.parquet")
        pq_geo_p = gen.save_view(
            tmp_path / "out" / "pois_geo.parquet", include_geometry=True
        )
        geojson_p = gen.save_view(tmp_path / "out" / "pois.geojson")
        gpkg_p = gen.save_view(tmp_path / "out" / "pois.gpkg")
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]

    assert pd.read_csv(csv_p)["poi_id"].tolist() == ["p1"]
    assert "geometry" not in pd.read_parquet(pq_p).columns
    assert "geometry" in gpd.read_parquet(pq_geo_p).columns
    assert gpd.read_file(geojson_p)["poi_id"].tolist() == ["p1"]
    assert gpd.read_file(gpkg_p)["poi_id"].tolist() == ["p1"]

    with pytest.raises(ValueError, match="include_geometry=False"):
        gen.save_view(tmp_path / "out" / "bad.geojson", include_geometry=False)


def test_poi_map_rasters_cleans_up_merged_processor_without_touching_inputs(
    tmp_path, default_raster_data, write_raster, monkeypatch
):
    from pathlib import Path
    from gigaspatial.processing.tif_processor import TifProcessor

    store = LocalDataStore(base_path=tmp_path)
    p1 = write_raster(tmp_path / "t1.tif", data=default_raster_data, bounds=(0.0, 0.0, 0.02, 0.04))
    p2 = write_raster(tmp_path / "t2.tif", data=default_raster_data, bounds=(0.02, 0.0, 0.04, 0.04))
    tp1 = TifProcessor(dataset_path=p1, data_store=store)
    tp2 = TifProcessor(dataset_path=p2, data_store=store)

    created_temp_dirs = []
    orig_post_init = TifProcessor.__post_init__

    def _tracking_post_init(self):
        orig_post_init(self)
        created_temp_dirs.append(Path(self._temp_dir))

    monkeypatch.setattr(TifProcessor, "__post_init__", _tracking_post_init)
    gen = _make_poi_gen_in_raster(tmp_path)
    view = gen.map_rasters(
        [tp1, tp2], map_radius_meters=200, output_column="merged_val"
    )

    assert "merged_val" in view.columns
    assert len(created_temp_dirs) == 1
    assert not created_temp_dirs[0].exists()
    # Caller-owned TifProcessors stay alive
    assert Path(tp1._temp_dir).exists()
    assert Path(tp2._temp_dir).exists()
    tp1.cleanup()
    tp2.cleanup()


def test_poi_google_and_ms_buildings_non_empty_and_overwrite_contract(tmp_path):
    from types import SimpleNamespace

    gen = _make_pois(tmp_path)

    google_pts = gpd.GeoDataFrame(
        {
            "full_plus_code": ["G_1", "G_2"],
            "geometry": [Point(0.001, 0.0), Point(1.001, 0.0)],
        },
        crs="EPSG:4326",
    )
    google_h = SimpleNamespace(
        load_points=lambda gdf, ensure_available=True, **kw: google_pts
    )
    v_g = gen.map_google_buildings(handler=google_h)
    assert v_g.set_index("poi_id").loc["poi_1", "nearest_google_building_id"] == "G_1"
    with pytest.raises(ValueError, match="already exist"):
        gen.map_google_buildings(handler=google_h)
    gen.map_google_buildings(handler=google_h, overwrite=True)

    ms_polys = gpd.GeoDataFrame(
        {
            "geometry": [
                Polygon([(0.001, -0.001), (0.002, -0.001), (0.002, 0.001), (0.001, 0.001)]),
            ]
        },
        crs="EPSG:4326",
    )
    ms_h = SimpleNamespace(load_data=lambda gdf, ensure_available=True: ms_polys)
    v_ms = gen.map_ms_buildings(handler=ms_h)
    assert "nearest_ms_building_id" in v_ms.columns
    assert "nearest_ms_building_distance" in v_ms.columns
    with pytest.raises(ValueError, match="already exist"):
        gen.map_ms_buildings(handler=ms_h)
    gen.map_ms_buildings(handler=ms_h, overwrite=True)








def test_map_nearest_points_uses_great_circle_distance(tmp_path, great_circle_case):
    from gigaspatial.processing.geodesy import haversine

    case = great_circle_case
    gen = PoiViewGenerator(
        pd.DataFrame(
            {"poi_id": ["arctic", "fiji"], "latitude": case.query_lat, "longitude": case.query_lon}
        ),
        data_store=LocalDataStore(base_path=tmp_path),
    )
    targets = pd.DataFrame(
        {"tid": case.target_ids, "latitude": case.target_lat, "longitude": case.target_lon},
        index=[10, 20, 30, 40],
    )
    view = gen.map_nearest_points(targets, id_column="tid").set_index("poi_id")

    assert view.loc[["arctic", "fiji"], "nearest_id"].tolist() == case.nearest
    nearest = targets.set_index("tid").loc[case.nearest]
    expected = haversine(case.query_lat, case.query_lon, nearest.latitude, nearest.longitude)
    np.testing.assert_allclose(
        view.loc[["arctic", "fiji"], "nearest_distance"], expected, rtol=0, atol=1e-6
    )

    by_index = gen.map_nearest_points(targets, output_prefix="idx").set_index("poi_id")
    assert by_index.loc[["arctic", "fiji"], "idx_id"].tolist() == [20, 40]


def test_map_nearest_points_rejects_non_finite_target_coordinates(tmp_path):
    gen = _make_pois(tmp_path)
    targets = pd.DataFrame({"latitude": [0.0, np.nan, 1.0], "longitude": [0.0, 0.0, np.inf]})
    with pytest.raises(ValueError, match="2 of 3"):
        gen.map_nearest_points(targets)


# ─────────────────────────────────────────────────────────────────────────────
# Bare-point raster sampling
# ─────────────────────────────────────────────────────────────────────────────


def test_poi_map_wp_pop_at_point_gives_nan_over_nodata_and_outside(
    tmp_path, make_worldpop_handler, default_raster_data
):
    data = default_raster_data
    data[2, 1] = -99999.0
    handler = make_worldpop_handler(
        country_rasters={
            "RWA": [
                (
                    "https://data.worldpop.org/GIS/Population/rwa_nodata.tif",
                    data,
                    (0.0, 0.0, 0.04, 0.04),
                )
            ]
        },
    )
    pois = gpd.GeoDataFrame(
        {
            "poi_id": ["valid", "nodata", "outside"],
            "geometry": [Point(0.035, 0.035), Point(0.015, 0.015), Point(5.0, 5.0)],
        },
        crs="EPSG:4326",
    )
    gen = PoiViewGenerator(pois, data_store=LocalDataStore(base_path=tmp_path))

    by_id = gen.map_wp_pop(country="RWA", handler=handler).set_index("poi_id")[
        "population"
    ]

    assert by_id["valid"] == pytest.approx(4.0)
    assert pd.isna(by_id["nodata"])
    assert pd.isna(by_id["outside"])


@pytest.fixture
def created_processors(monkeypatch):
    """Every TifProcessor built during the test, such as a merge result."""
    from gigaspatial.processing.tif_processor import TifProcessor

    created = []
    orig_post_init = TifProcessor.__post_init__

    def _tracking_post_init(self):
        orig_post_init(self)
        created.append(self)

    monkeypatch.setattr(TifProcessor, "__post_init__", _tracking_post_init)
    return created


def _write_multiband(path, data, bounds, nodata=-99999.0):
    import rasterio
    from rasterio.transform import from_bounds

    count, height, width = data.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=str(data.dtype),
        crs="EPSG:4326",
        transform=from_bounds(*bounds, width=width, height=height),
        nodata=nodata,
    ) as dst:
        dst.write(data)
    return path


def _sampling_pois(tmp_path, points) -> PoiViewGenerator:
    pois = gpd.GeoDataFrame(
        {"poi_id": list(points), "geometry": [Point(*xy) for xy in points.values()]},
        crs="EPSG:4326",
    )
    return PoiViewGenerator(pois, data_store=LocalDataStore(base_path=tmp_path))


def test_poi_map_rasters_bare_points_read_first_tiles_without_merging(
    tmp_path, write_raster, default_raster_data, created_processors
):
    from gigaspatial.processing.tif_processor import TifProcessor

    store = LocalDataStore(base_path=tmp_path)
    west = default_raster_data.copy()
    west[2, 1] = -99999.0
    west[0, 3] = -99999.0
    east = np.full((4, 4), 100.0, dtype=np.float32)
    east[0, 1] = -99999.0
    # The overlap is x 0.03 to 0.04: west's column 3 and east's column 0.
    tps = [
        TifProcessor(
            dataset_path=write_raster(tmp_path / "w.tif", data=west, bounds=(0.0, 0.0, 0.04, 0.04)),
            data_store=store,
        ),
        TifProcessor(
            dataset_path=write_raster(tmp_path / "e.tif", data=east, bounds=(0.03, 0.0, 0.07, 0.04)),
            data_store=store,
        ),
    ]
    created_processors.clear()
    gen = _sampling_pois(
        tmp_path,
        {
            "west": (0.005, 0.035),
            "overlap_both_valid": (0.035, 0.015),
            "overlap_west_nodata": (0.035, 0.035),
            "east": (0.065, 0.005),
            "nodata_everywhere": (0.015, 0.015),
            "east_nodata": (0.045, 0.035),
            "outside": (5.0, 5.0),
        },
    )

    view = gen.map_rasters(tps, output_column="value").set_index("poi_id")["value"]

    assert created_processors == []
    assert view["west"] == pytest.approx(1.0)
    assert view["overlap_both_valid"] == pytest.approx(12.0)
    assert view["overlap_west_nodata"] == pytest.approx(100.0)
    assert view["east"] == pytest.approx(100.0)
    assert view[["nodata_everywhere", "east_nodata", "outside"]].isna().all()
    for tp in tps:
        assert Path(tp._temp_dir).exists()


def test_poi_map_rasters_bare_points_read_tiles_in_different_crss(
    tmp_path, write_raster, default_raster_data
):
    from rasterio.warp import transform_bounds
    from gigaspatial.processing.tif_processor import TifProcessor

    store = LocalDataStore(base_path=tmp_path)
    east_3857 = transform_bounds("EPSG:4326", "EPSG:3857", 0.04, 0.0, 0.08, 0.04)
    tps = [
        TifProcessor(
            dataset_path=write_raster(tmp_path / "w.tif", data=default_raster_data),
            data_store=store,
        ),
        TifProcessor(
            dataset_path=write_raster(
                tmp_path / "e.tif",
                data=np.full((4, 4), 100.0, dtype=np.float32),
                bounds=east_3857,
                crs="EPSG:3857",
            ),
            data_store=store,
        ),
    ]
    gen = _sampling_pois(tmp_path, {"west": (0.015, 0.015), "east": (0.065, 0.015)})

    view = gen.map_rasters(tps, output_column="value").set_index("poi_id")["value"]

    assert view["west"] == pytest.approx(10.0)
    assert view["east"] == pytest.approx(100.0)


def _overlapping_tiles(tmp_path, write_raster, **first_settings):
    """Two tiles over the same pixels: 1 to 16, then 50 except a shared nodata pixel."""
    from gigaspatial.processing.tif_processor import TifProcessor

    store = LocalDataStore(base_path=tmp_path)
    low = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    high = np.full((4, 4), 50.0, dtype=np.float32)
    low[2, 1] = high[2, 1] = -99999.0
    return [
        TifProcessor(
            dataset_path=write_raster(tmp_path / "low.tif", data=low),
            data_store=store,
            **first_settings,
        ),
        TifProcessor(
            dataset_path=write_raster(tmp_path / "high.tif", data=high),
            data_store=store,
        ),
    ]


_OVERLAP_POINTS = {"valid": (0.035, 0.035), "nodata": (0.015, 0.015), "outside": (5.0, 5.0)}


def test_poi_map_rasters_bare_points_merge_with_max_merge_method(
    tmp_path, write_raster, created_processors
):
    tps = _overlapping_tiles(tmp_path, write_raster, merge_method="max")
    created_processors.clear()
    gen = _sampling_pois(tmp_path, _OVERLAP_POINTS)

    view = gen.map_rasters(tps, output_column="value").set_index("poi_id")["value"]

    assert len(created_processors) == 1
    assert view["valid"] == pytest.approx(50.0)
    assert view[["nodata", "outside"]].isna().all()


def test_poi_map_rasters_bare_points_merge_with_non_nearest_resampling(
    tmp_path, write_raster, created_processors
):
    from rasterio.warp import Resampling

    tps = _overlapping_tiles(
        tmp_path, write_raster, resampling_method=Resampling.bilinear
    )
    created_processors.clear()
    gen = _sampling_pois(tmp_path, _OVERLAP_POINTS)

    view = gen.map_rasters(tps, output_column="value").set_index("poi_id")["value"]

    assert len(created_processors) == 1
    assert view["valid"] == pytest.approx(4.0)
    assert view[["nodata", "outside"]].isna().all()


def test_poi_map_rasters_bare_points_masked_false_merges_and_returns_raw_values(
    tmp_path, write_raster, created_processors
):
    tps = _overlapping_tiles(tmp_path, write_raster)
    created_processors.clear()
    gen = _sampling_pois(tmp_path, _OVERLAP_POINTS)

    view = gen.map_rasters(tps, output_column="value", masked=False).set_index(
        "poi_id"
    )["value"]

    assert len(created_processors) == 1
    assert view["valid"] == pytest.approx(4.0)
    assert view["nodata"] == pytest.approx(-99999.0)
    assert view["outside"] == pytest.approx(-99999.0)


def test_poi_map_rasters_bare_points_merge_multiband_tiles_and_read_band(
    tmp_path, created_processors
):
    from gigaspatial.processing.tif_processor import TifProcessor

    store = LocalDataStore(base_path=tmp_path)
    band1 = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    band1[2, 1] = -99999.0
    west = np.stack([band1, np.where(band1 == -99999.0, band1, band1 * 10)])
    east = np.stack([np.full((4, 4), 7.0), np.full((4, 4), 70.0)]).astype(np.float32)
    tps = [
        TifProcessor(
            dataset_path=_write_multiband(tmp_path / "w.tif", west, (0.0, 0.0, 0.04, 0.04)),
            data_store=store,
            mode="multi",
        ),
        TifProcessor(
            dataset_path=_write_multiband(tmp_path / "e.tif", east, (0.04, 0.0, 0.08, 0.04)),
            data_store=store,
            mode="multi",
        ),
    ]
    created_processors.clear()
    gen = _sampling_pois(
        tmp_path,
        {"west": (0.005, 0.035), "east": (0.065, 0.015), "nodata": (0.015, 0.015)},
    )

    view = gen.map_rasters(tps, output_column="b2", band=2).set_index("poi_id")["b2"]

    assert len(created_processors) == 1
    assert view["west"] == pytest.approx(10.0)
    assert view["east"] == pytest.approx(70.0)
    assert pd.isna(view["nodata"])


# ─────────────────────────────────────────────────────────────────────────────
# find_nearest_buildings radius masking
# ─────────────────────────────────────────────────────────────────────────────


def _make_fake_buildings_handler(centroids_by_file: dict[Path, np.ndarray]):
    from types import SimpleNamespace

    building_files = list(centroids_by_file)
    return SimpleNamespace(
        config=SimpleNamespace(),
        reader=SimpleNamespace(
            resolve_source_paths=lambda country, **kw: list(building_files)
        ),
        select_options=lambda kw, cfg=None: {},
        ensure_data_available=lambda country, **kw: True,
        load_centroids=lambda fp: {"coords": centroids_by_file[Path(fp)]},
    )


def test_poi_find_nearest_buildings_masks_distances_beyond_search_radius(tmp_path):
    from gigaspatial.processing.geodesy import EARTH_RADIUS_M

    building_file = tmp_path / "rwa.parquet"
    fake_handler = _make_fake_buildings_handler(
        {building_file: np.array([[0.0, 0.0]])}
    )

    pois = gpd.GeoDataFrame(
        {
            "poi_id": ["within_radius", "beyond_radius"],
            "geometry": [Point(0.005, 0.0), Point(0.02, 0.0)],
        },
        crs="EPSG:4326",
    )
    expected_within_m = EARTH_RADIUS_M * np.deg2rad(0.005)
    expected_beyond_m = EARTH_RADIUS_M * np.deg2rad(0.02)
    assert expected_within_m < 1000.0 < expected_beyond_m

    gen = PoiViewGenerator(pois, data_store=LocalDataStore(base_path=tmp_path))
    view = gen.find_nearest_buildings(
        country="RWA",
        search_radius=1000,
        handler=fake_handler,
    ).set_index("poi_id")

    assert view.loc["within_radius", "nearest_building_distance_m"] == pytest.approx(
        expected_within_m, rel=1e-5
    )
    assert bool(view.loc["within_radius", "building_within_1000m"]) is True
    assert pd.isna(view.loc["beyond_radius", "nearest_building_distance_m"])
    assert bool(view.loc["beyond_radius", "building_within_1000m"]) is False

    # Global search keeps distances beyond search_radius intact
    gen_global = PoiViewGenerator(pois, data_store=LocalDataStore(base_path=tmp_path))
    global_view = gen_global.find_nearest_buildings(
        country="RWA",
        search_radius=1000,
        find_nearest_globally=True,
        handler=fake_handler,
    ).set_index("poi_id")

    assert global_view.loc["beyond_radius", "nearest_building_distance_m"] == pytest.approx(
        expected_beyond_m, rel=1e-5
    )
    assert bool(global_view.loc["beyond_radius", "building_within_10000m"]) is True


def test_poi_find_nearest_buildings_multi_tile_masks_beyond_radius_and_inf(tmp_path):
    from gigaspatial.grid.s2 import S2Cells
    from gigaspatial.processing.geodesy import EARTH_RADIUS_M

    cell_id = S2Cells.get_cells_from_points([(0.0, 0.0)], level=11)[0]
    cell_center = (
        S2Cells(cells=[cell_id], level=11).to_geodataframe().geometry.iloc[0].centroid
    )
    c_lon, c_lat = float(cell_center.x), float(cell_center.y)

    other_cell_id = S2Cells.get_cells_from_points([(1.0, 0.0)], level=11)[0]
    assert other_cell_id != cell_id

    tile_a = tmp_path / f"{cell_id}.parquet"
    tile_b = tmp_path / f"{other_cell_id}.parquet"
    fake_handler = _make_fake_buildings_handler(
        {
            tile_a: np.array([[c_lon, c_lat]]),
            tile_b: np.array([[1.0, 0.0]]),
        }
    )

    within_pt = Point(c_lon + 0.005, c_lat)
    beyond_same_tile_pt = Point(c_lon + 0.014, c_lat)
    # Confirm beyond_same_tile_pt shares tile_a so the engine returns a finite distance > 1000 m
    assert S2Cells.get_cells_from_points([(beyond_same_tile_pt.x, beyond_same_tile_pt.y)], level=11)[0] == cell_id

    pois = gpd.GeoDataFrame(
        {
            "poi_id": ["within_radius", "beyond_in_tile", "no_tile_matched"],
            "geometry": [within_pt, beyond_same_tile_pt, Point(5.0, 5.0)],
        },
        crs="EPSG:4326",
    )
    expected_within_m = EARTH_RADIUS_M * np.cos(np.deg2rad(c_lat)) * np.deg2rad(0.005)

    gen = PoiViewGenerator(pois, data_store=LocalDataStore(base_path=tmp_path))
    view = gen.find_nearest_buildings(
        country="RWA",
        search_radius=1000,
        handler=fake_handler,
    ).set_index("poi_id")

    assert view.loc["within_radius", "nearest_building_distance_m"] == pytest.approx(
        expected_within_m, rel=1e-4
    )
    assert bool(view.loc["within_radius", "building_within_1000m"]) is True
    assert pd.isna(view.loc["beyond_in_tile", "nearest_building_distance_m"])
    assert bool(view.loc["beyond_in_tile", "building_within_1000m"]) is False
    assert pd.isna(view.loc["no_tile_matched", "nearest_building_distance_m"])
    assert bool(view.loc["no_tile_matched", "building_within_1000m"]) is False


# ─────────────────────────────────────────────────────────────────────────────
# map_wp_pop small-radius intersects warning
# ─────────────────────────────────────────────────────────────────────────────


def _capture_logger_warnings(logger, caplog, monkeypatch):
    import contextlib
    import logging

    @contextlib.contextmanager
    def _ctx():
        monkeypatch.setattr(logger, "propagate", False)
        added = caplog.handler not in logger.handlers
        if added:
            logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.WARNING, logger=logger.name):
                yield
        finally:
            if added:
                logger.removeHandler(caplog.handler)

    return _ctx()


@pytest.mark.parametrize(
    ("resolution", "map_radius_meters", "predicate"),
    [
        (1000, 1000, None),
        (1000, 1000, "intersects"),
        (1000, 2000, "intersects"),
        (100, 200, None),
    ],
)
def test_poi_map_wp_pop_warns_for_small_radius_intersects(
    tmp_path,
    make_worldpop_handler,
    caplog,
    monkeypatch,
    resolution,
    map_radius_meters,
    predicate,
):
    handler = make_worldpop_handler(
        project="pop",
        resolution=resolution,
        subdir=f"wp_warn_{resolution}_{map_radius_meters}_{predicate}",
    )
    gen = _make_raster_pois(tmp_path)

    with _capture_logger_warnings(gen.logger, caplog, monkeypatch):
        view = gen.map_wp_pop(
            country="RWA",
            map_radius_meters=map_radius_meters,
            resolution=resolution,
            predicate=predicate,
            handler=handler,
        )

    assert "population" in view.columns
    overcount_msgs = [
        rec.message for rec in caplog.records if "overcounts" in rec.message
    ]
    assert len(overcount_msgs) == 1
    msg = overcount_msgs[0]
    assert "intersects" in msg
    assert "all_touched=True" in msg
    assert "resolution=100" in msg
    assert "centroid_within" in msg
    assert "fractional" in msg


@pytest.mark.parametrize(
    ("resolution", "map_radius_meters", "predicate"),
    [
        (1000, 1000, "centroid_within"),
        (100, 1000, None),
        (100, 1000, "intersects"),
        (1000, 2500, None),
        (1000, 2500, "intersects"),
        (1000, None, None),
    ],
)
def test_poi_map_wp_pop_no_small_radius_warning_when_outside_threshold_or_other_predicate(
    tmp_path,
    make_worldpop_handler,
    caplog,
    monkeypatch,
    resolution,
    map_radius_meters,
    predicate,
):
    handler = make_worldpop_handler(
        project="pop",
        resolution=resolution,
        subdir=f"wp_nowarn_{resolution}_{map_radius_meters}_{predicate}",
    )
    gen = _make_raster_pois(tmp_path)

    with _capture_logger_warnings(gen.logger, caplog, monkeypatch):
        gen.map_wp_pop(
            country="RWA",
            map_radius_meters=map_radius_meters,
            resolution=resolution,
            predicate=predicate,
            handler=handler,
        )

    assert not [rec for rec in caplog.records if "overcounts" in rec.message]
