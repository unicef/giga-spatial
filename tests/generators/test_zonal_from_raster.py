"""Tests for ZonalViewGenerator.from_raster using synthetic GeoTIFF fixtures."""

import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from rasterio.transform import from_bounds
from shapely.geometry import Point, Polygon, box

from gigaspatial import ZonalViewGenerator
from gigaspatial.processing.tif_processor import TifProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "processing"))
from _tif_fakes import (  # noqa: E402
    DEFAULT_NODATA,
    InMemoryDataStore,
    StoredRasters,
    write_raster_tif,
)


def test_from_raster_with_tif_processor_builds_deterministic_ids_and_boxes(tmp_path):
    data = np.array(
        [
            [10.0, 0.0, DEFAULT_NODATA],
            [np.nan, 25.0, 30.0],
        ],
        dtype=np.float32,
    )
    rasters = StoredRasters(InMemoryDataStore(), tmp_path)
    path = rasters.put("grid.tif", data, bounds=(0.0, 0.0, 0.03, 0.02), crs="EPSG:4326")
    tp = TifProcessor(path, data_store=rasters.store)

    gen = ZonalViewGenerator.from_raster(tp)

    assert isinstance(gen, ZonalViewGenerator)
    assert gen.data_store is rasters.store
    assert gen.zone_data_crs == "EPSG:4326"
    assert gen.view.columns.tolist() == ["zone_id"]
    # Nodata (-99999) and NaN are excluded; zero (r0_c1) is kept when cells="all".
    assert gen.view["zone_id"].tolist() == ["r0_c0", "r0_c1", "r1_c1", "r1_c2"]

    gdf = gen.to_geodataframe().set_index("zone_id")
    assert gdf.crs == "EPSG:4326"
    assert gdf.loc["r0_c0", "geometry"].equals_exact(box(0.0, 0.01, 0.01, 0.02), 1e-12)
    assert gdf.loc["r0_c1", "geometry"].equals_exact(box(0.01, 0.01, 0.02, 0.02), 1e-12)
    assert gdf.loc["r1_c1", "geometry"].equals_exact(box(0.01, 0.0, 0.02, 0.01), 1e-12)
    assert gdf.loc["r1_c2", "geometry"].equals_exact(box(0.02, 0.0, 0.03, 0.01), 1e-12)


@pytest.mark.parametrize("use_path_obj", [False, True])
def test_from_raster_accepts_str_and_path_and_cleans_up_only_internal_processor(
    tmp_path, use_path_obj
):
    tif_path = write_raster_tif(
        tmp_path / "pop.tif",
        data=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        bounds=(1000.0, 2000.0, 1200.0, 2200.0),
        crs="EPSG:32735",
    )
    arg = tif_path if use_path_obj else str(tif_path)
    gen = ZonalViewGenerator.from_raster(arg)
    assert gen.zone_data_crs == "EPSG:32735"
    assert gen.view["zone_id"].tolist() == ["r0_c0", "r0_c1", "r1_c0", "r1_c1"]

    # Non-local store path also works when data_store is supplied.
    mem_rasters = StoredRasters(InMemoryDataStore(), tmp_path)
    mem_path = mem_rasters.put("mem.tif")
    gen_mem = ZonalViewGenerator.from_raster(mem_path, data_store=mem_rasters.store)
    assert len(gen_mem.view) == 16
    assert gen_mem.data_store is mem_rasters.store

    # Caller-provided derived TifProcessor must remain readable after from_raster.
    base_tp = TifProcessor(tif_path)
    derived_tp = base_tp.clip_to_geometry(box(1001.0, 2001.0, 1199.0, 2199.0))
    gen_derived = ZonalViewGenerator.from_raster(derived_tp)
    assert len(gen_derived.view) == 4
    with derived_tp.open_dataset() as src:
        assert src.width == 2


@pytest.mark.parametrize("crs", ["ESRI:54009", "EPSG:32735"])
def test_from_raster_preserves_native_projected_crs(tmp_path, crs):
    tif_path = write_raster_tif(
        tmp_path / "proj.tif",
        data=np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32),
        bounds=(100000.0, 200000.0, 102000.0, 202000.0),
        crs=crs,
    )
    gen = ZonalViewGenerator.from_raster(tif_path)

    gdf = gen.to_geodataframe()
    assert gen.zone_data_crs == crs
    assert gdf.crs == crs
    assert gdf.geometry.iloc[0].equals_exact(
        box(100000.0, 201000.0, 101000.0, 202000.0), 1e-9
    )


def test_from_raster_cells_nonzero_and_value_column_and_float_nonfinite(tmp_path):
    data = np.array(
        [
            [0.0, 12.5, np.nan],
            [np.inf, -3.0, 0.0],
        ],
        dtype=np.float32,
    )
    tif_path = write_raster_tif(
        tmp_path / "float_no_nodata.tif",
        data=data,
        bounds=(0.0, 0.0, 0.03, 0.02),
        crs="EPSG:4326",
        nodata=None,
    )

    gen_all = ZonalViewGenerator.from_raster(
        tif_path, cells="all", value_column="raw_val"
    )
    assert gen_all.view["zone_id"].tolist() == ["r0_c0", "r0_c1", "r1_c1", "r1_c2"]
    assert gen_all.view["raw_val"].tolist() == pytest.approx([0.0, 12.5, -3.0, 0.0])

    gen_nz = ZonalViewGenerator.from_raster(
        tif_path, cells="nonzero", value_column="population"
    )
    assert gen_nz.view["zone_id"].tolist() == ["r0_c1", "r1_c1"]
    assert gen_nz.view["population"].tolist() == pytest.approx([12.5, -3.0])


def test_from_raster_selects_band_on_multiband_processor_and_path(tmp_path):
    band1 = np.array([[1.0, 0.0], [2.0, 3.0]], dtype=np.float32)
    band2 = np.array([[0.0, 9.0], [DEFAULT_NODATA, 4.0]], dtype=np.float32)
    stack = np.stack([band1, band2]).astype(np.float32)
    tif_path = write_raster_tif(
        tmp_path / "multi.tif",
        data=stack,
        bounds=(0.0, 0.0, 0.02, 0.02),
        crs="EPSG:4326",
    )

    tp = TifProcessor(tif_path, mode="multi")
    gen_b2 = ZonalViewGenerator.from_raster(
        tp, band=2, cells="nonzero", value_column="b2"
    )
    assert gen_b2.view["zone_id"].tolist() == ["r0_c1", "r1_c1"]
    assert gen_b2.view["b2"].tolist() == pytest.approx([9.0, 4.0])

    gen_path_b2 = ZonalViewGenerator.from_raster(
        tif_path, band=2, value_column="b2"
    )
    assert gen_path_b2.view["zone_id"].tolist() == ["r0_c0", "r0_c1", "r1_c1"]
    assert gen_path_b2.view["b2"].tolist() == pytest.approx([0.0, 9.0, 4.0])


def test_from_raster_logs_cell_count_before_building_geometries(
    tmp_path, monkeypatch, caplog
):
    tif_path = write_raster_tif(
        tmp_path / "log_test.tif",
        data=np.array([[1.0, 0.0], [2.0, 3.0]], dtype=np.float32),
        bounds=(0.0, 0.0, 0.02, 0.02),
        crs="EPSG:4326",
    )
    events = []
    logger = logging.getLogger("test.from_raster.log")

    class _RecordingHandler(logging.Handler):
        def emit(self, record):
            events.append(("log", record.getMessage()))

    handler = _RecordingHandler()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    orig_pixel_boxes = TifProcessor.pixel_boxes

    def spy_pixel_boxes(transform, rows, cols):
        events.append(("pixel_boxes", len(rows)))
        return orig_pixel_boxes(transform, rows, cols)

    monkeypatch.setattr(TifProcessor, "pixel_boxes", staticmethod(spy_pixel_boxes))

    try:
        ZonalViewGenerator.from_raster(tif_path, cells="nonzero", logger=logger)
    finally:
        logger.removeHandler(handler)

    assert len(events) >= 2
    log_idx = next(i for i, (kind, _) in enumerate(events) if kind == "log")
    box_idx = next(i for i, (kind, _) in enumerate(events) if kind == "pixel_boxes")
    assert log_idx < box_idx
    assert "3" in events[log_idx][1]


def test_from_raster_cropped_zone_ids_and_geometries_match_uncropped(tmp_path):
    data = np.arange(1, 21, dtype=np.float32).reshape(4, 5)
    tif_path = write_raster_tif(
        tmp_path / "crop_match.tif",
        data=data,
        bounds=(10.0, 20.0, 15.0, 24.0),
        crs="EPSG:4326",
    )
    uncropped = ZonalViewGenerator.from_raster(tif_path, value_column="val")
    uncropped_gdf = uncropped.to_geodataframe().set_index("zone_id")

    # Crop cols 2..4, rows 1..2 (shifted away from origin 0,0).
    crop_box = box(12.2, 21.2, 14.8, 22.8)
    cropped = ZonalViewGenerator.from_raster(
        tif_path, source=crop_box, value_column="val"
    )
    cropped_gdf = cropped.to_geodataframe().set_index("zone_id")

    expected_ids = ["r1_c2", "r1_c3", "r1_c4", "r2_c2", "r2_c3", "r2_c4"]
    assert cropped.view["zone_id"].tolist() == expected_ids

    for zid in expected_ids:
        assert zid in uncropped_gdf.index
        assert cropped_gdf.loc[zid, "val"] == uncropped_gdf.loc[zid, "val"]
        assert cropped_gdf.loc[zid, "geometry"].equals_exact(
            uncropped_gdf.loc[zid, "geometry"], 1e-12
        )


def test_from_raster_source_keeps_only_intersecting_pixels_not_bounding_window(
    tmp_path,
):
    # 4x4 grid over [0, 4] x [0, 4]; L-shaped polygon omits the top-right 2x2 corner.
    data = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    tif_path = write_raster_tif(
        tmp_path / "l_shape.tif",
        data=data,
        bounds=(0.0, 0.0, 4.0, 4.0),
        crs="EPSG:4326",
    )
    l_shape = Polygon(
        [(0.1, 0.1), (3.9, 0.1), (3.9, 1.9), (1.9, 1.9), (1.9, 3.9), (0.1, 3.9)]
    )

    gen = ZonalViewGenerator.from_raster(tif_path, source=l_shape)

    # Bounding box of l_shape covers all 16 cells, but top-right 2x2 are outside l_shape.
    assert set(gen.view["zone_id"]) == {
        "r0_c0",
        "r0_c1",
        "r1_c0",
        "r1_c1",
        "r2_c0",
        "r2_c1",
        "r2_c2",
        "r2_c3",
        "r3_c0",
        "r3_c1",
        "r3_c2",
        "r3_c3",
    }
    for outside in ("r0_c2", "r0_c3", "r1_c2", "r1_c3"):
        assert outside not in set(gen.view["zone_id"])


def test_from_raster_cropped_no_nodata_preserves_real_zeros_and_drops_outside_and_nan(
    tmp_path,
):
    # uint8 with nodata=None and real zeros inside and outside a triangle.
    u8_data = np.array(
        [[0, 1, 2, 3], [4, 0, 6, 7], [8, 9, 0, 11]],
        dtype=np.uint8,
    )
    u8_path = write_raster_tif(
        tmp_path / "u8_no_nodata.tif",
        data=u8_data,
        bounds=(10.0, 17.0, 14.0, 20.0),
        crs="EPSG:4326",
        nodata=None,
    )
    triangle = Polygon([(11.1, 19.9), (13.9, 19.9), (11.1, 17.1)])

    gen_u8_all = ZonalViewGenerator.from_raster(
        u8_path, source=triangle, cells="all", value_column="v"
    )
    # Interior zero at r1_c1 is kept; outside pixels r2_c2 (also 0) and r2_c3 are excluded.
    assert gen_u8_all.view["zone_id"].tolist() == [
        "r0_c1",
        "r0_c2",
        "r0_c3",
        "r1_c1",
        "r1_c2",
        "r1_c3",
        "r2_c1",
    ]
    assert gen_u8_all.view.set_index("zone_id").loc["r1_c1", "v"] == 0

    gen_u8_nz = ZonalViewGenerator.from_raster(
        u8_path, source=triangle, cells="nonzero", value_column="v"
    )
    assert "r1_c1" not in set(gen_u8_nz.view["zone_id"])

    # float32 with nodata=None and interior NaN + real zero.
    f32_data = np.array(
        [[0.0, 1.0, np.nan, 3.0], [4.0, 0.0, 6.0, 7.0], [8.0, 9.0, 0.0, 11.0]],
        dtype=np.float32,
    )
    f32_path = write_raster_tif(
        tmp_path / "f32_no_nodata.tif",
        data=f32_data,
        bounds=(10.0, 17.0, 14.0, 20.0),
        crs="EPSG:4326",
        nodata=None,
    )
    gen_f32 = ZonalViewGenerator.from_raster(
        f32_path, source=triangle, cells="all", value_column="v"
    )
    # r0_c2 is NaN so excluded; r1_c1 is 0.0 so kept; r2_c2/r2_c3 are outside so excluded.
    assert gen_f32.view["zone_id"].tolist() == [
        "r0_c1",
        "r0_c3",
        "r1_c1",
        "r1_c2",
        "r1_c3",
        "r2_c1",
    ]


def test_from_raster_projected_raster_reprojects_source_geodataframe_and_source_crs(
    tmp_path,
):
    # UTM Zone 35S around Kigali (~30.06 E, -1.95 S -> ~172500 E, 9784200 N).
    utm_bounds = (172000.0, 9783000.0, 174000.0, 9785000.0)
    tif_path = write_raster_tif(
        tmp_path / "utm.tif",
        data=np.arange(1, 5, dtype=np.float32).reshape(2, 2),
        bounds=utm_bounds,
        crs="EPSG:32736",
    )
    center_wgs84 = (
        gpd.GeoSeries([box(172200.0, 9784200.0, 172800.0, 9784800.0)], crs="EPSG:32736")
        .to_crs("EPSG:4326")
        .iloc[0]
    )

    src_gdf = gpd.GeoDataFrame(geometry=[center_wgs84], crs="EPSG:4326")
    gen_gdf = ZonalViewGenerator.from_raster(tif_path, source=src_gdf)
    assert gen_gdf.zone_data_crs == "EPSG:32736"
    assert gen_gdf.view["zone_id"].tolist() == ["r0_c0"]

    gen_explicit_crs = ZonalViewGenerator.from_raster(
        tif_path, source=center_wgs84, source_crs="EPSG:4326"
    )
    assert gen_explicit_crs.view["zone_id"].tolist() == ["r0_c0"]


def test_from_raster_country_source_binds_country_and_uses_data_store(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    import gigaspatial.handlers.boundaries as boundaries_mod

    mem_store = InMemoryDataStore()
    rasters = StoredRasters(mem_store, tmp_path)
    tif_path = rasters.put(
        "country.tif",
        data=np.arange(1, 10, dtype=np.float32).reshape(3, 3),
        bounds=(29.0, -2.0, 32.0, 1.0),
        crs="EPSG:4326",
    )
    seen_calls = []

    def fake_create(country_code, admin_level=0, data_store=None, path=None):
        seen_calls.append((country_code, data_store))
        return SimpleNamespace(to_geoms=lambda: [box(30.1, -0.9, 31.9, 0.9)])

    monkeypatch.setattr(boundaries_mod.AdminBoundaries, "create", fake_create)

    gen = ZonalViewGenerator.from_raster(
        tif_path, source="RWA", data_store=mem_store
    )
    assert seen_calls == [("RWA", mem_store)]
    assert gen._country == "RWA"
    assert gen.view["zone_id"].tolist() == ["r0_c1", "r0_c2", "r1_c1", "r1_c2"]


def test_from_raster_non_overlapping_or_path_source_raises(tmp_path):
    tif_path = write_raster_tif(
        tmp_path / "small.tif",
        data=np.ones((2, 2), dtype=np.float32),
        bounds=(0.0, 0.0, 1.0, 1.0),
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="does not overlap"):
        ZonalViewGenerator.from_raster(tif_path, source=box(10.0, 10.0, 11.0, 11.0))

    with pytest.raises(ValueError, match="place"):
        ZonalViewGenerator.from_raster(tif_path, source="some/file.geojson")


def test_from_raster_validation_and_empty_filtering_errors(tmp_path):
    import rasterio
    from rasterio.transform import Affine

    tif_path = write_raster_tif(
        tmp_path / "valid.tif",
        data=np.zeros((2, 2), dtype=np.float32),
        bounds=(0.0, 0.0, 2.0, 2.0),
        crs="EPSG:4326",
    )

    with pytest.raises(TypeError, match="TifProcessor"):
        ZonalViewGenerator.from_raster(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="cells"):
        ZonalViewGenerator.from_raster(tif_path, cells="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="zone_id"):
        ZonalViewGenerator.from_raster(tif_path, value_column="zone_id")

    with pytest.raises(ValueError, match="geometry"):
        ZonalViewGenerator.from_raster(tif_path, value_column="geometry")

    for bad_band in (0, 2, True):
        with pytest.raises(ValueError, match="band|Band"):
            ZonalViewGenerator.from_raster(tif_path, band=bad_band)

    # All-zero raster with cells="nonzero" -> empty -> ValueError.
    with pytest.raises(ValueError, match="No valid raster cells"):
        ZonalViewGenerator.from_raster(tif_path, cells="nonzero")

    # All-nodata raster -> ValueError.
    nodata_path = write_raster_tif(
        tmp_path / "all_nodata.tif",
        data=np.full((2, 2), DEFAULT_NODATA, dtype=np.float32),
        bounds=(0.0, 0.0, 2.0, 2.0),
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="No valid raster cells"):
        ZonalViewGenerator.from_raster(nodata_path)

    # Missing CRS -> ValueError.
    no_crs_path = tmp_path / "no_crs.tif"
    with rasterio.open(
        no_crs_path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="float32",
        transform=from_bounds(0, 0, 2, 2, 2, 2),
    ) as dst:
        dst.write(np.ones((1, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="CRS"):
        ZonalViewGenerator.from_raster(no_crs_path)

    # Rotated transform -> ValueError.
    rot_path = tmp_path / "rotated.tif"
    with rasterio.open(
        rot_path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=Affine(0.01, 0.002, 0.0, 0.0, -0.01, 0.0),
    ) as dst:
        dst.write(np.ones((1, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="axis-aligned"):
        ZonalViewGenerator.from_raster(rot_path)


def test_from_raster_integrates_with_enrichment_contract_and_native_crs(tmp_path):
    # Raster in ESRI:54009 (Mollweide meters) with value_column="ghsl_pop".
    tif_path = write_raster_tif(
        tmp_path / "mollweide.tif",
        data=np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32),
        bounds=(100000.0, 200000.0, 102000.0, 202000.0),
        crs="ESRI:54009",
    )
    gen = ZonalViewGenerator.from_raster(tif_path, value_column="ghsl_pop")

    # Point enrichment in ESRI:54009 lands on r0_c0 (100000..101000, 201000..202000).
    pts = gpd.GeoDataFrame(
        {"val": [5.0], "geometry": [Point(100500.0, 201500.0)]},
        crs="ESRI:54009",
    )
    view = gen.map_points(pts, output_column="school_count")
    assert view.set_index("zone_id").loc["r0_c0", "school_count"] == 1
    assert view.set_index("zone_id").loc["r1_c1", "school_count"] == 0

    # Polygon enrichment: default predicate=None resolves to "intersects"; "at_point" raises.
    polys = gpd.GeoDataFrame(
        {"area_tag": [100.0], "geometry": [box(100200.0, 200200.0, 101800.0, 200800.0)]},
        crs="ESRI:54009",
    )
    gen.map_polygons(polys, output_column="poly_hits")
    assert gen.view.set_index("zone_id").loc["r1_c0", "poly_hits"] == 1
    with pytest.raises(ValueError, match="at_point"):
        gen.map_polygons(polys, predicate="at_point", output_column="bad")

    # Raster enrichment onto raster zones.
    other_tif = write_raster_tif(
        tmp_path / "other.tif",
        data=np.array([[100.0, 200.0], [300.0, 400.0]], dtype=np.float32),
        bounds=(100000.0, 200000.0, 102000.0, 202000.0),
        crs="ESRI:54009",
    )
    gen.map_rasters(TifProcessor(other_tif), stat="mean", output_column="other_val")
    assert gen.view.set_index("zone_id").loc["r0_c0", "other_val"] == pytest.approx(100.0)

    # Collision with existing value_column raises unless overwrite=True.
    with pytest.raises(ValueError, match="already exist"):
        gen.map_rasters(TifProcessor(other_tif), stat="mean", output_column="ghsl_pop")

    gdf = gen.to_geodataframe()
    assert gdf.crs == "ESRI:54009"
    assert set(["zone_id", "ghsl_pop", "school_count", "poly_hits", "other_val", "geometry"]).issubset(
        gdf.columns
    )
