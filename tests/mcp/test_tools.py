"""Tests for offline MCP tool domain logic (no mcp package needed)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyproj
import pytest
import rasterio
from rasterio.mask import mask as rasterio_mask
from shapely.geometry import LineString, MultiPoint, Point, Polygon

from gigaspatial.mcp.crs import buffer_geometries_meters
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.tools import (
    run_analyze_road_network,
    run_build_h3_view,
    run_enrich_points,
    run_evaluate_rf_link,
    run_inspect_dataset,
    run_list_catalog,
)
from gigaspatial.mcp.workspace import Workspace
from gigaspatial.processing.elevation import SRTMManager
from gigaspatial.processing.geodesy import haversine
from gigaspatial.processing.network import SpatialNetwork
from gigaspatial.processing.rf import LinkBudgetAnalyzer, LinkBudgetConfig, RadioConfig
from tests.mcp.conftest import (
    KIGALI_ROADS_FIXTURE,
    KIGALI_SRTM_FIXTURE,
    PRIVATE_MARKERS,
    SECTOR_BOUNDARY_POLYGON,
    SRTM_LPDAAC_ATTRIBUTION,
    block_itur_optional_dep,
    block_roads_optional_deps,
    install_fake_itur,
    read_centroids,
    readonly_tree,
    write_elevation_data_bundle,
    write_h3_data_bundle,
    write_manifest_json,
    write_private_marker_csv,
    write_roads_data_bundle,
    write_sample_data_bundle,
)


def test_list_catalog_returns_startup_snapshot_and_filters_by_kind(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_sample_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest(verify_checksums=False)

    all_res = run_list_catalog(manifest)
    assert [d.dataset_id for d in all_res.datasets] == [
        "geoboundaries-rwa-adm0",
        "worldpop-rwa-2025-100m",
    ]
    assert all_res.warnings == []

    pop_res = run_list_catalog(manifest, kind="population")
    assert [d.dataset_id for d in pop_res.datasets] == ["worldpop-rwa-2025-100m"]

    roads_res = run_list_catalog(manifest, kind="roads")
    assert roads_res.datasets == []

    # Mutating manifest.json on disk after load must not alter the snapshot
    write_manifest_json(data_dir, [])
    still_all = run_list_catalog(manifest)
    assert len(still_all.datasets) == 2


def test_inspect_dataset_csv_assumes_epsg4326_preserves_missing_rows_and_is_idempotent(
    tmp_path: Path,
):
    ws = Workspace(tmp_path / "ws")
    csv_path = tmp_path / "ws" / "inputs" / "schools.csv"
    csv_path.write_text(
        "\n".join(
            [
                "school_id,district,students,latitude,longitude",
                "S1,Gasabo,110,-1.912,30.012",
                "S2,Gasabo,220,-1.923,30.023",
                "S3,Gasabo,330,-1.934,30.034",
                "S4,Gasabo,440,-1.945,30.045",
                "S5,Gasabo,550,-1.956,30.056",
                "S6,Gasabo,660,,30.067",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    res = run_inspect_dataset(ws, file_name="schools.csv")
    art = res.artifact

    assert art.kind == "points"
    assert art.private is True
    assert art.crs == "EPSG:4326"
    assert art.geometry_type == "Point"
    assert art.row_count == 6
    aid = art.uri.rsplit("/", 1)[-1]
    assert art.script_path == f"artifacts/{aid}/script.py"
    assert (tmp_path / "ws" / art.script_path).is_file()
    assert art.derived_from == []
    assert art.bbox == (30.0, -2.0, 30.1, -1.9)

    warning_codes = {w.code for w in res.warnings}
    assert warning_codes == {"crs_assumed", "rows_without_coordinates"}

    # Stored Parquet keeps all 6 rows (including the missing-coordinate row) in EPSG:4326
    stored = ws.artifacts.read_table(art.uri)
    assert isinstance(stored, gpd.GeoDataFrame)
    assert len(stored) == 6
    assert stored.crs == pyproj.CRS.from_epsg(4326)
    assert stored.geometry.iloc[5] is None

    # Repeating the identical call returns the exact same artifact and result (cache hit)
    summary_file = tmp_path / "ws" / "artifacts" / aid / "summary.json"
    orig_inode = summary_file.stat().st_ino

    res_again = run_inspect_dataset(ws, file_name="schools.csv")
    assert res_again == res
    assert summary_file.stat().st_ino == orig_inode


def test_inspect_dataset_csv_projected_crs_and_explicit_columns(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32736", always_xy=True)
    easting, northing = transformer.transform(30.06, -1.95)
    (tmp_path / "ws" / "inputs" / "projected.csv").write_text(
        f"label,x_m,y_m\nalpha,{easting},{northing}\n",
        encoding="utf-8",
    )

    # Without CRS -> degree bounds check fails with crs_missing
    with pytest.raises(McpToolError) as exc_info:
        run_inspect_dataset(
            ws,
            file_name="projected.csv",
            latitude_column="y_m",
            longitude_column="x_m",
        )
    assert exc_info.value.code == "crs_missing"

    # With explicit CRS -> reprojected to EPSG:4326 without crs_assumed warning
    res = run_inspect_dataset(
        ws,
        file_name="projected.csv",
        latitude_column="y_m",
        longitude_column="x_m",
        crs="EPSG:32736",
    )
    assert res.artifact.kind == "points"
    assert res.artifact.crs == "EPSG:4326"
    assert res.warnings == []

    stored = ws.artifacts.read_table(res.artifact.uri)
    pt = stored.geometry.iloc[0]
    assert math.isclose(pt.x, 30.06, abs_tol=1e-5)
    assert math.isclose(pt.y, -1.95, abs_tol=1e-5)


def test_inspect_dataset_privacy_markers_and_sanitized_column_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    ws = Workspace(tmp_path / "ws")
    _, long_col = write_private_marker_csv(
        tmp_path / "ws" / "inputs" / "private.csv",
        include_long_column=True,
    )
    assert long_col is not None

    res = run_inspect_dataset(ws, file_name="private.csv")
    payload = json.dumps(res.model_dump(mode="json"))

    for marker in PRIVATE_MARKERS:
        assert marker not in payload

    # step.json preserves the real column name mapping, and re-running hits cache
    # before invoking normalize_csv_points again.
    step = ws.artifacts.read_step(res.artifact.uri)
    assert step.column_name_map == {"column_1": long_col}

    def _should_not_compute(*args, **kwargs):
        raise AssertionError("Cache hit should return result.json without recomputing CRS")

    monkeypatch.setattr("gigaspatial.mcp.tools.normalize_csv_points", _should_not_compute)
    assert run_inspect_dataset(ws, file_name="private.csv") == res


def test_inspect_dataset_projected_geojson_without_crs_member(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32736", always_xy=True)
    easting, northing = transformer.transform(30.06, -1.95)
    proj_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "site_utm"},
                "geometry": {"type": "Point", "coordinates": [easting, northing]},
            }
        ],
    }
    (tmp_path / "ws" / "inputs" / "projected.geojson").write_text(
        json.dumps(proj_geojson),
        encoding="utf-8",
    )

    # Without explicit crs -> degree bounds fail with crs_missing
    with pytest.raises(McpToolError) as exc_info:
        run_inspect_dataset(ws, file_name="projected.geojson")
    assert exc_info.value.code == "crs_missing"

    # Following the hint and passing crs="EPSG:32736" succeeds and reprojects to EPSG:4326
    res = run_inspect_dataset(ws, file_name="projected.geojson", crs="EPSG:32736")
    assert res.artifact.kind == "points"
    assert res.artifact.crs == "EPSG:4326"
    stored = ws.artifacts.read_table(res.artifact.uri)
    assert math.isclose(stored.geometry.iloc[0].x, 30.06, abs_tol=1e-5)
    assert math.isclose(stored.geometry.iloc[0].y, -1.95, abs_tol=1e-5)


def test_inspect_dataset_vector_and_tabular_formats(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    inputs_dir = tmp_path / "ws" / "inputs"

    # 1. GeoJSON polygons -> zones
    poly_gdf = gpd.GeoDataFrame(
        {"district": ["Kigali"]},
        geometry=[Polygon([(30.0, -2.0), (30.2, -2.0), (30.2, -1.8), (30.0, -1.8)])],
        crs="EPSG:4326",
    )
    poly_gdf.to_file(inputs_dir / "zones.geojson", driver="GeoJSON")
    zones_res = run_inspect_dataset(ws, file_name="zones.geojson")
    assert zones_res.artifact.kind == "zones"
    assert zones_res.artifact.geometry_type == "Polygon"
    assert zones_res.artifact.crs == "EPSG:4326"
    assert zones_res.warnings == []

    # 2. GeoPackage lines -> table with LineString geometry
    lines_gdf = gpd.GeoDataFrame(
        {"road": ["RN1"]},
        geometry=[LineString([(30.0, -1.9), (30.1, -1.9)])],
        crs="EPSG:4326",
    )
    lines_gdf.to_file(inputs_dir / "roads.gpkg", driver="GPKG")
    lines_res = run_inspect_dataset(ws, file_name="roads.gpkg")
    assert lines_res.artifact.kind == "table"
    assert lines_res.artifact.geometry_type == "LineString"
    assert lines_res.artifact.crs == "EPSG:4326"

    # 3. GeoPackage without CRS -> crs_missing unless crs is passed
    no_crs_gdf = gpd.GeoDataFrame(
        {"name": ["p1"]},
        geometry=[Point(30.05, -1.95)],
    )
    no_crs_gdf.to_file(inputs_dir / "no_crs.gpkg", driver="GPKG")
    with pytest.raises(McpToolError) as exc_info:
        run_inspect_dataset(ws, file_name="no_crs.gpkg")
    assert exc_info.value.code == "crs_missing"

    with_crs = run_inspect_dataset(ws, file_name="no_crs.gpkg", crs="EPSG:4326")
    assert with_crs.artifact.kind == "points"
    assert with_crs.artifact.crs == "EPSG:4326"

    # 4. GeoParquet in projected CRS -> reprojected to EPSG:4326
    utm_pts = gpd.GeoDataFrame(
        {"name": ["site_a"]},
        geometry=[Point(30.06, -1.95)],
        crs="EPSG:4326",
    ).to_crs("EPSG:32736")
    utm_pts.to_parquet(inputs_dir / "sites.parquet")
    pq_res = run_inspect_dataset(ws, file_name="sites.parquet")
    assert pq_res.artifact.kind == "points"
    assert pq_res.artifact.crs == "EPSG:4326"
    stored_pq = ws.artifacts.read_table(pq_res.artifact.uri)
    assert math.isclose(stored_pq.geometry.iloc[0].x, 30.06, abs_tol=1e-5)

    # 5. Non-spatial Parquet -> table with no CRS/geometry
    plain_df = pd.DataFrame({"region": ["North"] * 5, "count": [1, 2, 3, 4, 5]})
    plain_df.to_parquet(inputs_dir / "metrics.parquet")
    tbl_res = run_inspect_dataset(ws, file_name="metrics.parquet")
    assert tbl_res.artifact.kind == "table"
    assert tbl_res.artifact.geometry_type is None
    assert tbl_res.artifact.crs is None
    assert tbl_res.artifact.bbox is None

    # Passing crs to non-spatial table is invalid_argument
    with pytest.raises(McpToolError) as exc_info:
        run_inspect_dataset(ws, file_name="metrics.parquet", crs="EPSG:4326")
    assert exc_info.value.code == "invalid_argument"

    # 6. Shapefile (including uppercase extensions)
    shp_dir = inputs_dir / "upper_shp"
    shp_dir.mkdir()
    pts_gdf = gpd.GeoDataFrame(
        {"name": ["s1"]},
        geometry=[Point(30.1, -1.9)],
        crs="EPSG:4326",
    )
    pts_gdf.to_file(shp_dir / "SITES.shp")
    for ext in (".shp", ".shx", ".dbf", ".prj"):
        src = shp_dir / f"SITES{ext}"
        if src.exists():
            tmp_file = shp_dir / f"SITES_tmp{ext}"
            src.rename(tmp_file)
            tmp_file.rename(shp_dir / f"SITES{ext.upper()}")
    shp_res = run_inspect_dataset(ws, file_name="upper_shp/SITES.SHP")
    assert shp_res.artifact.kind == "points"
    assert shp_res.artifact.crs == "EPSG:4326"


def test_inspect_dataset_rejects_csv_only_args_on_non_csv_and_bad_files(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    inputs_dir = tmp_path / "ws" / "inputs"

    gdf = gpd.GeoDataFrame({"name": ["a"]}, geometry=[Point(30.1, -1.9)], crs="EPSG:4326")
    gdf.to_file(inputs_dir / "pts.geojson", driver="GeoJSON")

    with pytest.raises(McpToolError) as exc_info:
        run_inspect_dataset(ws, file_name="pts.geojson", latitude_column="lat", longitude_column="lon")
    assert exc_info.value.code == "invalid_argument"

    # Malformed CSV fails with invalid_file and does not leak absolute path
    (inputs_dir / "corrupt.csv").write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(McpToolError) as exc_info:
        run_inspect_dataset(ws, file_name="corrupt.csv")
    assert exc_info.value.code == "invalid_file"
    assert str(tmp_path) not in str(exc_info.value)

    # Path traversal and VSI paths fail with invalid_file and write no artifact
    for bad in ("../secret.csv", "/etc/passwd", "/vsicurl/https://example.org/a.csv"):
        with pytest.raises(McpToolError) as exc_info:
            run_inspect_dataset(ws, file_name=bad)
        assert exc_info.value.code == "invalid_file"
        assert str(tmp_path) not in str(exc_info.value)

    assert ws.artifacts.list_summaries() == []


def _direct_rasterio_mask_sum(tif_path: Path, geom: Polygon) -> float:
    with rasterio.open(tif_path) as src:
        out_image, _ = rasterio_mask(src, [geom], crop=True, filled=False, all_touched=False)
        return float(out_image.compressed().sum())


def test_build_h3_view_population_matches_rasterio_mask_warnings_top_cells_and_cache(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    res = run_build_h3_view(
        ws,
        manifest,
        area="geoboundaries-rwa-sector",
        h3_resolution=7,
        metrics=["population"],
    )

    assert res.h3_resolution == 7
    assert res.area_km2 > 100.0
    assert res.cell_count > 0
    assert res.artifact.kind == "h3_view"
    assert res.artifact.private is False
    assert res.artifact.geometry_type == "H3"
    assert res.artifact.crs == "EPSG:4326"
    assert res.artifact.bbox is not None
    assert res.artifact.row_count == res.cell_count

    # Independent ground truth: in_area equals direct rasterio.mask sum on 100 m GeoTIFF
    expected_in_area = _direct_rasterio_mask_sum(
        data_dir / "population" / "worldpop_2025_100m.tif",
        SECTOR_BOUNDARY_POLYGON,
    )
    assert len(res.totals) == 1
    pop_total = res.totals[0]
    assert pop_total.metric == "population"
    assert pop_total.unit == "people"
    assert pop_total.in_area == pytest.approx(expected_in_area, rel=1e-6)
    assert pop_total.in_cells > pop_total.in_area

    # Stored table has zone_id + population only (no geometry), nulls preserved (not 0)
    stored = ws.artifacts.read_table(res.artifact.uri)
    assert not isinstance(stored, gpd.GeoDataFrame)
    assert list(stored.columns) == ["zone_id", "population"]
    assert len(stored) == res.cell_count
    assert stored["population"].isna().sum() > 0
    assert pop_total.in_cells == pytest.approx(float(stored["population"].sum()), rel=1e-6)

    # Warnings: both border overhang (>1%) and nodata cells must be reported
    warning_codes = {w.code for w in res.warnings}
    assert "cells_extend_beyond_area" in warning_codes
    assert "cells_without_data" in warning_codes

    # Public area includes top_cells (up to 5, descending by value, ties by zone_id, no nulls)
    assert res.top_cells is not None
    assert len(res.top_cells) == 1
    assert res.top_cells[0].metric == "population"
    top_rows = res.top_cells[0].cells
    assert 1 <= len(top_rows) <= 5
    non_null = stored.dropna(subset=["population"]).copy()
    expected_top = sorted(
        ((str(z), float(v)) for z, v in zip(non_null["zone_id"], non_null["population"])),
        key=lambda item: (-item[1], item[0]),
    )[:5]
    assert [(c.zone_id, c.value) for c in top_rows] == expected_top

    # Datasets report the 100 m population raster and boundary dataset
    ds_ids = [d.dataset_id for d in res.datasets]
    assert "worldpop-rwa-2025-100m" in ds_ids
    assert "geoboundaries-rwa-sector" in ds_ids

    # Cache hit returns identical result without recomputing H3ViewGenerator
    def _should_not_run(*args, **kwargs):
        raise AssertionError("Cache hit must return stored result.json without recomputing")

    monkeypatch.setattr("gigaspatial.mcp.tools.H3ViewGenerator", _should_not_run)
    assert (
        run_build_h3_view(
            ws,
            manifest,
            area="geoboundaries-rwa-sector",
            h3_resolution=7,
            metrics=["population"],
        )
        == res
    )


def test_build_h3_view_auto_selects_worldpop_resolution(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    res6 = run_build_h3_view(
        ws,
        manifest,
        area="geoboundaries-rwa-sector",
        h3_resolution=6,
        metrics=["population"],
    )
    res7 = run_build_h3_view(
        ws,
        manifest,
        area="geoboundaries-rwa-sector",
        h3_resolution=7,
        metrics=["population"],
    )

    pop_ds_6 = [d for d in res6.datasets if d.dataset_id.startswith("worldpop-")]
    pop_ds_7 = [d for d in res7.datasets if d.dataset_id.startswith("worldpop-")]
    assert len(pop_ds_6) == 1 and pop_ds_6[0].dataset_id == "worldpop-rwa-2025-1km"
    assert pop_ds_6[0].resolution_m == 1000.0
    assert len(pop_ds_7) == 1 and pop_ds_7[0].dataset_id == "worldpop-rwa-2025-100m"
    assert pop_ds_7[0].resolution_m == 100.0

    # Verify the actual 1 km vs 100 m rasters were sampled (matching direct rasterio.mask)
    expected_1km = _direct_rasterio_mask_sum(
        data_dir / "population" / "worldpop_2025_1km.tif",
        SECTOR_BOUNDARY_POLYGON,
    )
    expected_100m = _direct_rasterio_mask_sum(
        data_dir / "population" / "worldpop_2025_100m.tif",
        SECTOR_BOUNDARY_POLYGON,
    )
    assert res6.totals[0].in_area == pytest.approx(expected_1km, rel=1e-6)
    assert res7.totals[0].in_area == pytest.approx(expected_100m, rel=1e-6)
    assert res6.totals[0].in_area != pytest.approx(res7.totals[0].in_area, rel=1e-2)


def test_build_h3_view_buildings_and_read_only_data_dir_parity(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)

    ws_rw = Workspace(tmp_path / "ws_rw", data_dir=data_dir)
    manifest_rw = ws_rw.load_manifest()
    rw_res = run_build_h3_view(
        ws_rw,
        manifest_rw,
        area="geoboundaries-rwa-sector",
        h3_resolution=7,
        metrics=["population", "building_count"],
    )

    with readonly_tree(data_dir):
        ws_ro = Workspace(tmp_path / "ws_ro", data_dir=data_dir)
        manifest_ro = ws_ro.load_manifest()
        ro_res = run_build_h3_view(
            ws_ro,
            manifest_ro,
            area="geoboundaries-rwa-sector",
            h3_resolution=7,
            metrics=["population", "building_count"],
        )

    assert ro_res == rw_res
    bld_total = next(t for t in rw_res.totals if t.metric == "building_count")
    assert bld_total.unit == "buildings"
    assert bld_total.in_area == 26.0
    assert bld_total.in_cells == 31.0

    rw_table = ws_rw.artifacts.read_table(rw_res.artifact.uri)
    ro_table = ws_ro.artifacts.read_table(ro_res.artifact.uri)
    assert list(rw_table.columns) == ["zone_id", "population", "building_count"]
    pd.testing.assert_frame_equal(rw_table, ro_table)


def test_build_h3_view_private_user_zones_sets_top_cells_none_and_unions_polygons(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    # Two user polygons inside coverage with private marker attributes
    poly_west = Polygon([(30.05, -1.95), (30.10, -1.95), (30.10, -1.85), (30.05, -1.85)])
    poly_east = Polygon([(30.10, -1.95), (30.15, -1.95), (30.15, -1.85), (30.10, -1.85)])
    zones_gdf = gpd.GeoDataFrame(
        {"zone_name": ["MARKER_NAME_WEST", "MARKER_NAME_EAST"]},
        geometry=[poly_west, poly_east],
        crs="EPSG:4326",
    )
    zones_gdf.to_file(tmp_path / "ws" / "inputs" / "user_zones.geojson", driver="GeoJSON")

    insp = run_inspect_dataset(ws, file_name="user_zones.geojson")
    assert insp.artifact.kind == "zones"
    assert insp.artifact.private is True

    res = run_build_h3_view(
        ws,
        manifest,
        area=insp.artifact.uri,
        h3_resolution=7,
        metrics=["population", "building_count"],
    )

    assert res.artifact.private is True
    assert res.top_cells is None
    assert insp.artifact.uri in res.artifact.derived_from

    # Bounding box must be rounded outwards to 0.1 degrees and min/max stats must be None
    assert res.artifact.bbox is not None
    for coord in res.artifact.bbox:
        assert math.isclose(round(coord * 10), coord * 10, abs_tol=1e-9)
    for col in res.artifact.columns:
        if col.stats is not None:
            assert col.stats.min is None
            assert col.stats.max is None

    # in_area equals direct rasterio.mask over the union of both polygons
    union_geom = zones_gdf.union_all()
    expected_pop = _direct_rasterio_mask_sum(
        data_dir / "population" / "worldpop_2025_100m.tif",
        union_geom,
    )
    pop_total = next(t for t in res.totals if t.metric == "population")
    assert pop_total.in_area == pytest.approx(expected_pop, rel=1e-6)

    # Zero marker strings leak into result JSON
    payload = json.dumps(res.model_dump(mode="json"))
    assert "MARKER_NAME_WEST" not in payload
    assert "MARKER_NAME_EAST" not in payload


def test_build_h3_view_refuses_over_50000_cells_before_computing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # 1 deg x 1 deg square near equator (~12,300 km2):
    # res 9 estimates ~116,800 cells (> 50,000), while res 8 estimates ~16,680 (fits!)
    large_poly = Polygon([(30.0, -2.0), (31.0, -2.0), (31.0, -1.0), (30.0, -1.0)])
    data_dir = write_h3_data_bundle(
        tmp_path / "data",
        coverage_poly=large_poly,
        boundary_poly=large_poly,
        include_1km=False,
        include_buildings=False,
    )
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    def _should_not_compute(*args, **kwargs):
        raise AssertionError("Cell cap must refuse before generating H3 cells")

    monkeypatch.setattr("gigaspatial.mcp.tools.H3Hexagons.from_geometry", _should_not_compute)
    monkeypatch.setattr("gigaspatial.mcp.tools.H3ViewGenerator", _should_not_compute)

    with pytest.raises(McpToolError) as exc_info:
        run_build_h3_view(
            ws,
            manifest,
            area="geoboundaries-rwa-sector",
            h3_resolution=9,
            metrics=["population"],
        )

    assert exc_info.value.code == "too_many_cells"
    err_text = str(exc_info.value)
    assert "50,000" in err_text
    assert "8" in err_text
    assert ws.artifacts.list_summaries() == []


def test_build_h3_view_refuses_out_of_coverage_and_invalid_inputs_without_artifacts(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    # 1. User polygon inside coverage bbox but in the L-shape cutout -> out_of_coverage
    cutout_gdf = gpd.GeoDataFrame(
        {"name": ["cutout"]},
        geometry=[Polygon([(30.25, -1.75), (30.35, -1.75), (30.35, -1.65), (30.25, -1.65)])],
        crs="EPSG:4326",
    )
    cutout_gdf.to_file(tmp_path / "ws" / "inputs" / "outside.geojson", driver="GeoJSON")
    insp_out = run_inspect_dataset(ws, file_name="outside.geojson")
    before_artifacts = {s.uri for s in ws.artifacts.list_summaries()}

    with pytest.raises(McpToolError) as exc_info:
        run_build_h3_view(
            ws,
            manifest,
            area=insp_out.artifact.uri,
            h3_resolution=7,
            metrics=["population"],
        )
    assert exc_info.value.code == "out_of_coverage"
    assert "Rwanda" in str(exc_info.value)
    assert "list_catalog" in str(exc_info.value)
    assert {s.uri for s in ws.artifacts.list_summaries()} == before_artifacts

    # 2. Passing a points artifact as area -> invalid_argument
    (tmp_path / "ws" / "inputs" / "pts.csv").write_text(
        "id,latitude,longitude\n1,-1.9,30.1\n", encoding="utf-8"
    )
    insp_pts = run_inspect_dataset(ws, file_name="pts.csv")
    with pytest.raises(McpToolError) as exc_info:
        run_build_h3_view(
            ws,
            manifest,
            area=insp_pts.artifact.uri,
            h3_resolution=7,
            metrics=["population"],
        )
    assert exc_info.value.code == "invalid_argument"

    # 3. Passing a non-boundary catalog dataset -> invalid_argument
    with pytest.raises(McpToolError) as exc_info:
        run_build_h3_view(
            ws,
            manifest,
            area="worldpop-rwa-2025-100m",
            h3_resolution=7,
            metrics=["population"],
        )
    assert exc_info.value.code == "invalid_argument"

    # 4. Unknown dataset -> unknown_dataset
    with pytest.raises(McpToolError) as exc_info:
        run_build_h3_view(
            ws,
            manifest,
            area="does-not-exist",
            h3_resolution=7,
            metrics=["population"],
        )
    assert exc_info.value.code == "unknown_dataset"

    # 5. Duplicate metrics & out-of-bounds resolution -> invalid_argument
    with pytest.raises(McpToolError) as exc_info:
        run_build_h3_view(
            ws,
            manifest,
            area="geoboundaries-rwa-sector",
            h3_resolution=7,
            metrics=["population", "population"],
        )
    assert exc_info.value.code == "invalid_argument"

    for bad_res in (3, 10):
        with pytest.raises(McpToolError) as exc_info:
            run_build_h3_view(
                ws,
                manifest,
                area="geoboundaries-rwa-sector",
                h3_resolution=bad_res,
                metrics=["population"],
            )
        assert exc_info.value.code == "invalid_argument"
        assert exc_info.value.message == "h3_resolution must be an integer between 4 and 9"
        assert exc_info.value.hint == (
            "The requested H3 resolution is not available. If the user chose it, "
            "tell them and ask instead of using the nearest one. Supported resolutions "
            "are 4 to 9 (6 is 36 km2, 7 is 5 km2, 8 is 0.7 km2, 9 is 0.1 km2)."
        )


# ----- enrich_points tests


def _write_schools_csv(path: Path, *, rows: int = 6, include_missing: bool = False) -> Path:
    coords = [
        (-1.905, 30.085),
        (-1.895, 30.095),
        (-1.885, 30.105),
        (-1.875, 30.115),
        (-1.915, 30.125),
        (-1.925, 30.135),
    ][:rows]
    data: dict[str, list] = {
        "school_id": [f"SCH_{i}" for i in range(rows)],
        "district": ["Gasabo"] * rows,
        "latitude": [lat for lat, _ in coords],
        "longitude": [lon for _, lon in coords],
    }
    if include_missing:
        data["school_id"].append("SCH_MISSING")
        data["district"].append("Gasabo")
        data["latitude"].append(None)
        data["longitude"].append(30.10)
    pd.DataFrame(data).to_csv(path, index=False)
    return path


def _direct_buffered_rasterio_mask_sums(
    tif_path: Path,
    points_gdf: gpd.GeoDataFrame,
    radius_m: float,
) -> list[float]:
    buffered = buffer_geometries_meters(points_gdf, radius_m)
    out: list[float] = []
    with rasterio.open(tif_path) as src:
        for poly in buffered.geometry:
            arr, _ = rasterio_mask(src, [poly], crop=True, filled=False, all_touched=True)
            valid = arr.compressed()
            out.append(float(valid.sum()) if len(valid) else math.nan)
    return out


def test_enrich_points_population_and_nearest_building_accuracy_privacy_and_cache(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    _write_schools_csv(ws.root / "inputs" / "schools.csv", rows=6)
    insp = run_inspect_dataset(ws, file_name="schools.csv")

    res = run_enrich_points(
        ws,
        manifest,
        points=insp.artifact.uri,
        metrics=["population_in_radius", "nearest_building"],
        radius_m=1000,
    )

    art = res.artifact
    assert art.kind == "points"
    assert art.private is True
    assert art.crs == "EPSG:4326"
    assert art.geometry_type == "Point"
    assert art.row_count == 6
    assert res.point_count == 6
    assert res.radius_m == 1000.0
    assert res.warnings == []
    assert "centroid" in art.title.lower()
    assert art.script_path is not None
    assert (ws.root / art.script_path).is_file()
    assert art.derived_from == [
        insp.artifact.uri,
        "worldpop-rwa-2025-100m",
        "vida-rwa-buildings",
    ]
    assert [d.dataset_id for d in res.datasets] == [
        "worldpop-rwa-2025-100m",
        "vida-rwa-buildings",
    ]

    # Stored table keeps all user columns (restored school_id, no poi_id, no nearest_building_id)
    stored = ws.artifacts.read_table(art.uri)
    assert isinstance(stored, gpd.GeoDataFrame)
    assert stored.crs == pyproj.CRS.from_epsg(4326)
    assert "school_id" in stored.columns
    assert "poi_id" not in stored.columns
    assert "nearest_building_id" not in stored.columns
    assert "population_1000m" in stored.columns
    assert "nearest_building_distance" in stored.columns
    assert stored["school_id"].tolist() == [f"SCH_{i}" for i in range(6)]

    # Independent ground truth for population_1000m and nearest_building_distance
    expected_pops = _direct_buffered_rasterio_mask_sums(
        data_dir / "population" / "worldpop_2025_100m.tif",
        stored,
        1000.0,
    )
    assert stored["population_1000m"].tolist() == pytest.approx(expected_pops, rel=1e-5)

    bld_gdf = read_centroids(data_dir / "buildings" / "rwa_centroids.npz")
    expected_dists = [
        float(
            haversine(
                pt.y,
                pt.x,
                bld_gdf.geometry.y.to_numpy(),
                bld_gdf.geometry.x.to_numpy(),
            ).min()
        )
        for pt in stored.geometry
    ]
    assert stored["nearest_building_distance"].tolist() == pytest.approx(expected_dists, rel=1e-6)

    # Summary stats: >= 5 points -> sum/mean/median present, min/max None, units set
    cols = {c.name: c for c in art.columns}
    pop_col = cols["population_1000m"]
    assert pop_col.unit == "people"
    assert pop_col.stats is not None
    assert pop_col.stats.median == pytest.approx(float(stored["population_1000m"].median()))
    assert pop_col.stats.min is None
    assert pop_col.stats.max is None

    dist_col = cols["nearest_building_distance"]
    assert dist_col.unit == "m"
    assert dist_col.stats is not None
    assert dist_col.stats.median == pytest.approx(
        float(stored["nearest_building_distance"].median())
    )
    assert dist_col.stats.min is None
    assert dist_col.stats.max is None

    # Cache hit: repeating with float 1000.0 hits the same artifact without recomputing
    def _should_not_run(*args, **kwargs):
        raise AssertionError("Cache hit must return stored result.json without recomputing")

    monkeypatch.setattr("gigaspatial.mcp.tools.PoiViewGenerator", _should_not_run)
    cached = run_enrich_points(
        ws,
        manifest,
        points=insp.artifact.uri,
        metrics=["population_in_radius", "nearest_building"],
        radius_m=1000.0,
    )
    assert cached == res


def test_enrich_points_fewer_than_five_points_hides_stats(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    _write_schools_csv(ws.root / "inputs" / "four_schools.csv", rows=4)
    insp = run_inspect_dataset(ws, file_name="four_schools.csv")
    res = run_enrich_points(
        ws,
        manifest,
        points=insp.artifact.uri,
        metrics=["population_in_radius", "nearest_building"],
        radius_m=500,
    )
    assert res.point_count == 4
    cols = {c.name: c for c in res.artifact.columns}
    assert cols["population_500m"].stats is None
    assert cols["nearest_building_distance"].stats is None


def test_enrich_points_chaining_table_1_input_kinds_and_unknown_uri(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    """Covers every row of the first chaining table in spec.md."""
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    # Row 1a: points artifact from inspect_dataset -> new artifact, input unchanged
    _write_schools_csv(ws.root / "inputs" / "schools.csv", rows=6)
    insp = run_inspect_dataset(ws, file_name="schools.csv")
    insp_before = ws.artifacts.read_table(insp.artifact.uri)

    step1 = run_enrich_points(
        ws,
        manifest,
        points=insp.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=1000,
    )
    assert step1.artifact.uri != insp.artifact.uri
    assert step1.artifact.kind == "points"
    insp_after = ws.artifacts.read_table(insp.artifact.uri)
    pd.testing.assert_frame_equal(insp_before, insp_after)
    assert "population_1000m" not in insp_after.columns

    # Row 1b: points artifact from enrich_points -> new artifact with both columns, input unchanged
    step1_before = ws.artifacts.read_table(step1.artifact.uri)
    step2 = run_enrich_points(
        ws,
        manifest,
        points=step1.artifact.uri,
        metrics=["nearest_building"],
    )
    assert step2.artifact.uri != step1.artifact.uri
    assert step2.artifact.kind == "points"
    assert step2.radius_m is None
    step1_after = ws.artifacts.read_table(step1.artifact.uri)
    pd.testing.assert_frame_equal(step1_before, step1_after)
    assert "nearest_building_distance" not in step1_after.columns

    step2_table = ws.artifacts.read_table(step2.artifact.uri)
    assert "population_1000m" in step2_table.columns
    assert "nearest_building_distance" in step2_table.columns
    # Units from step 1 are preserved alongside step 2 units
    step2_cols = {c.name: c for c in step2.artifact.columns}
    assert step2_cols["population_1000m"].unit == "people"
    assert step2_cols["nearest_building_distance"].unit == "m"

    # Row 2: artifacts of other kinds (zones, table, h3_view) -> invalid_argument + hint naming kind
    zones_gdf = gpd.GeoDataFrame(
        {"district": ["Kigali"]},
        geometry=[Polygon([(30.05, -1.95), (30.14, -1.95), (30.14, -1.86), (30.05, -1.86)])],
        crs="EPSG:4326",
    )
    zones_gdf.to_file(ws.root / "inputs" / "zones.geojson", driver="GeoJSON")
    zones_art = run_inspect_dataset(ws, file_name="zones.geojson").artifact

    pd.DataFrame({"a": [1, 2, 3, 4, 5]}).to_parquet(ws.root / "inputs" / "plain.parquet")
    table_art = run_inspect_dataset(ws, file_name="plain.parquet").artifact

    h3_art = run_build_h3_view(
        ws,
        manifest,
        area="geoboundaries-rwa-sector",
        h3_resolution=7,
        metrics=["population"],
    ).artifact

    for wrong_art in (zones_art, table_art, h3_art):
        with pytest.raises(McpToolError) as exc_info:
            run_enrich_points(
                ws,
                manifest,
                points=wrong_art.uri,
                metrics=["nearest_building"],
            )
        assert exc_info.value.code == "invalid_argument"
        assert exc_info.value.hint is not None
        assert wrong_art.kind in exc_info.value.hint
        assert "inspect_dataset" in exc_info.value.hint

    # Row 3: unknown artifact URI -> unknown_dataset
    for unknown_uri in (
        "gigaspatial://artifacts/0000000000000000",
        "gigaspatial://artifacts/not-valid",
        "geoboundaries-rwa-sector",
    ):
        with pytest.raises(McpToolError) as exc_info:
            run_enrich_points(
                ws,
                manifest,
                points=unknown_uri,
                metrics=["nearest_building"],
            )
        assert exc_info.value.code == "unknown_dataset"


def test_enrich_points_chaining_table_2_column_overwrite_multi_radius_and_user_collision(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    """Covers every row of the second chaining table in spec.md."""
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    _write_schools_csv(ws.root / "inputs" / "schools.csv", rows=6)
    insp = run_inspect_dataset(ws, file_name="schools.csv")

    # First enrichment: population_1000m and nearest_building_distance
    first_pop = run_enrich_points(
        ws,
        manifest,
        points=insp.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=1000,
    )

    # Row 1 (population): re-enriching same metric and radius replaces column with no second copy
    reenrich_pop = run_enrich_points(
        ws,
        manifest,
        points=first_pop.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=1000,
    )
    assert reenrich_pop.artifact.uri != first_pop.artifact.uri
    reenrich_pop_tbl = ws.artifacts.read_table(reenrich_pop.artifact.uri)
    assert list(reenrich_pop_tbl.columns).count("population_1000m") == 1
    assert reenrich_pop_tbl.columns.is_unique
    pd.testing.assert_series_equal(
        reenrich_pop_tbl["population_1000m"],
        ws.artifacts.read_table(first_pop.artifact.uri)["population_1000m"],
    )

    # Row 1 (nearest_building): re-enriching nearest_building also replaces cleanly
    first_bld = run_enrich_points(
        ws,
        manifest,
        points=first_pop.artifact.uri,
        metrics=["nearest_building"],
    )
    reenrich_bld = run_enrich_points(
        ws,
        manifest,
        points=first_bld.artifact.uri,
        metrics=["nearest_building"],
    )
    assert reenrich_bld.artifact.uri != first_bld.artifact.uri
    reenrich_bld_tbl = ws.artifacts.read_table(reenrich_bld.artifact.uri)
    assert list(reenrich_bld_tbl.columns).count("nearest_building_distance") == 1
    assert "population_1000m" in reenrich_bld_tbl.columns

    # Row 2: enriching with another radius keeps both columns
    second_radius = run_enrich_points(
        ws,
        manifest,
        points=first_pop.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=500,
    )
    second_radius_tbl = ws.artifacts.read_table(second_radius.artifact.uri)
    assert "population_1000m" in second_radius_tbl.columns
    assert "population_500m" in second_radius_tbl.columns
    assert list(second_radius_tbl.columns).count("population_1000m") == 1
    assert list(second_radius_tbl.columns).count("population_500m") == 1

    # Row 3: column belongs to the user's own file -> invalid_argument + rename hint
    user_collision_df = pd.DataFrame(
        {
            "school_id": [f"U{i}" for i in range(6)],
            "population_1000m": [10, 20, 30, 40, 50, 60],
            "nearest_building_distance": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "latitude": [-1.905, -1.895, -1.885, -1.875, -1.915, -1.925],
            "longitude": [30.085, 30.095, 30.105, 30.115, 30.125, 30.135],
        }
    )
    user_collision_df.to_csv(ws.root / "inputs" / "colliding.csv", index=False)
    insp_col = run_inspect_dataset(ws, file_name="colliding.csv")
    artifacts_before = {s.uri for s in ws.artifacts.list_summaries()}

    with pytest.raises(McpToolError) as exc_pop:
        run_enrich_points(
            ws,
            manifest,
            points=insp_col.artifact.uri,
            metrics=["population_in_radius"],
            radius_m=1000,
        )
    assert exc_pop.value.code == "invalid_argument"
    assert exc_pop.value.hint is not None and "rename" in exc_pop.value.hint.lower()

    with pytest.raises(McpToolError) as exc_bld:
        run_enrich_points(
            ws,
            manifest,
            points=insp_col.artifact.uri,
            metrics=["nearest_building"],
        )
    assert exc_bld.value.code == "invalid_argument"
    assert exc_bld.value.hint is not None and "rename" in exc_bld.value.hint.lower()
    assert {s.uri for s in ws.artifacts.list_summaries()} == artifacts_before

    # Enriching with a non-colliding radius succeeds, and downstream collision on
    # the user's original population_1000m column is STILL refused!
    safe_step = run_enrich_points(
        ws,
        manifest,
        points=insp_col.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=500,
    )
    assert "population_500m" in ws.artifacts.read_table(safe_step.artifact.uri).columns
    assert ws.artifacts.read_table(safe_step.artifact.uri)["population_1000m"].tolist() == [
        10,
        20,
        30,
        40,
        50,
        60,
    ]
    with pytest.raises(McpToolError) as exc_downstream:
        run_enrich_points(
            ws,
            manifest,
            points=safe_step.artifact.uri,
            metrics=["population_in_radius"],
            radius_m=1000,
        )
    assert exc_downstream.value.code == "invalid_argument"
    assert exc_downstream.value.hint is not None and "rename" in exc_downstream.value.hint.lower()


def test_enrich_points_refuses_out_of_coverage_before_computing_and_warns_on_buffer_crossing(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    # 1. Partial coverage (1 inside, 2 in the L-shape cutout inside bbox) -> out_of_coverage
    pd.DataFrame(
        {
            "facility_id": ["MARKER_ID_0", "MARKER_ID_1", "MARKER_ID_2"],
            "latitude": [-1.90, -1.70, -1.65],
            "longitude": [30.08, 30.30, 30.35],
        }
    ).to_csv(ws.root / "inputs" / "partial.csv", index=False)
    insp_partial = run_inspect_dataset(ws, file_name="partial.csv")
    artifacts_before = {s.uri for s in ws.artifacts.list_summaries()}

    def _should_not_compute(*args, **kwargs):
        raise AssertionError("Coverage check must refuse before creating PoiViewGenerator")

    monkeypatch.setattr("gigaspatial.mcp.tools.PoiViewGenerator", _should_not_compute)

    with pytest.raises(McpToolError) as exc_info:
        run_enrich_points(
            ws,
            manifest,
            points=insp_partial.artifact.uri,
            metrics=["population_in_radius", "nearest_building"],
            radius_m=1000,
        )
    assert exc_info.value.code == "out_of_coverage"
    err_text = str(exc_info.value)
    assert "2 points" in err_text
    assert "Rwanda" in err_text
    assert "MARKER_ID_" not in err_text
    assert "30.3" not in err_text
    assert {s.uri for s in ws.artifacts.list_summaries()} == artifacts_before

    monkeypatch.undo()

    # 2. All points inside coverage, but 1 point near west edge has 5 km buffer crossing out
    pd.DataFrame(
        {
            "facility_id": ["deep_1", "deep_2", "deep_3", "deep_4", "edge_1"],
            "latitude": [-1.90, -1.91, -1.92, -1.93, -1.90],
            "longitude": [30.10, 30.11, 30.12, 30.13, 30.001],
        }
    ).to_csv(ws.root / "inputs" / "near_edge.csv", index=False)
    insp_edge = run_inspect_dataset(ws, file_name="near_edge.csv")
    res_edge = run_enrich_points(
        ws,
        manifest,
        points=insp_edge.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=5000,
    )
    buf_warnings = [w for w in res_edge.warnings if w.code == "buffer_crosses_coverage"]
    assert len(buf_warnings) == 1
    assert "1" in buf_warnings[0].message


def test_enrich_points_privacy_markers_missing_coords_and_special_user_columns(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    # 1. Private marker CSV with >64-char column leaks zero markers in result, summary, or script
    _, long_col = write_private_marker_csv(
        ws.root / "inputs" / "private.csv",
        include_long_column=True,
    )
    assert long_col is not None
    insp_priv = run_inspect_dataset(ws, file_name="private.csv")
    res_priv = run_enrich_points(
        ws,
        manifest,
        points=insp_priv.artifact.uri,
        metrics=["population_in_radius", "nearest_building"],
        radius_m=1000,
    )
    payload = json.dumps(res_priv.model_dump(mode="json"))
    for marker in PRIVATE_MARKERS:
        assert marker not in payload
    step = ws.artifacts.read_step(res_priv.artifact.uri)
    assert step.column_name_map == {"column_1": long_col}
    assert step.added_columns == ["population_1000m", "nearest_building_distance"]

    # 2. Missing-coordinate rows are skipped during computation and preserved as NaN
    _write_schools_csv(ws.root / "inputs" / "with_missing.csv", rows=5, include_missing=True)
    insp_miss = run_inspect_dataset(ws, file_name="with_missing.csv")
    res_miss = run_enrich_points(
        ws,
        manifest,
        points=insp_miss.artifact.uri,
        metrics=["population_in_radius", "nearest_building"],
        radius_m=1000,
    )
    assert res_miss.artifact.row_count == 6
    assert res_miss.point_count == 5
    assert any(w.code == "rows_without_coordinates" for w in res_miss.warnings)
    miss_tbl = ws.artifacts.read_table(res_miss.artifact.uri)
    assert len(miss_tbl) == 6
    assert pd.isna(miss_tbl["population_1000m"].iloc[5])
    assert pd.isna(miss_tbl["nearest_building_distance"].iloc[5])
    assert miss_tbl["population_1000m"].iloc[:5].notna().all()
    assert miss_tbl["nearest_building_distance"].iloc[:5].notna().all()
    # 5 valid non-null values -> stats still computed for private artifact
    miss_cols = {c.name: c for c in res_miss.artifact.columns}
    assert miss_cols["population_1000m"].null_count == 1
    assert miss_cols["population_1000m"].stats is not None
    assert miss_cols["population_1000m"].stats.median is not None

    # 3. User columns named poi_id (even duplicated) and nearest_building_id stay untouched,
    # and GeoJSON without latitude/longitude does not gain spurious coordinate columns.
    special_gdf = gpd.GeoDataFrame(
        {
            "poi_id": ["dup", "dup"],
            "nearest_building_id": ["user_b1", "user_b2"],
        },
        geometry=[Point(30.09, -1.90), Point(30.11, -1.89)],
        crs="EPSG:4326",
    )
    special_gdf.to_file(ws.root / "inputs" / "special.geojson", driver="GeoJSON")
    insp_special = run_inspect_dataset(ws, file_name="special.geojson")
    res_special = run_enrich_points(
        ws,
        manifest,
        points=insp_special.artifact.uri,
        metrics=["nearest_building"],
    )
    special_tbl = ws.artifacts.read_table(res_special.artifact.uri)
    assert special_tbl["poi_id"].tolist() == ["dup", "dup"]
    assert special_tbl["nearest_building_id"].tolist() == ["user_b1", "user_b2"]
    assert "latitude" not in special_tbl.columns
    assert "longitude" not in special_tbl.columns
    assert "nearest_building_distance" in special_tbl.columns

    # 4. Auto-detected non-standard CSV coordinate columns (lat(s), long(e)) stay protected
    pd.DataFrame(
        {
            "school_id": [f"A{i}" for i in range(6)],
            "lat(s)": [-1.905, -1.895, -1.885, -1.875, -1.915, -1.925],
            "long(e)": [30.085, 30.095, 30.105, 30.115, 30.125, 30.135],
        }
    ).to_csv(ws.root / "inputs" / "alt_coords.csv", index=False)
    insp_alt = run_inspect_dataset(ws, file_name="alt_coords.csv")
    res_alt = run_enrich_points(
        ws,
        manifest,
        points=insp_alt.artifact.uri,
        metrics=["nearest_building"],
    )
    alt_cols = {c.name: c for c in res_alt.artifact.columns}
    assert alt_cols["lat(s)"].stats is None and alt_cols["lat(s)"].values is None
    assert alt_cols["long(e)"].stats is None and alt_cols["long(e)"].values is None

    # 5. Sub-micro fractional radius stays distinct from integer radius without truncation
    frac1 = run_enrich_points(
        ws,
        manifest,
        points=insp_alt.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=1000,
    )
    frac2 = run_enrich_points(
        ws,
        manifest,
        points=frac1.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=1000.0000004,
    )
    frac_tbl = ws.artifacts.read_table(frac2.artifact.uri)
    assert "population_1000m" in frac_tbl.columns
    assert "population_1000.0000004m" in frac_tbl.columns


def test_enrich_points_read_only_data_dir_parity(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)

    ws_rw = Workspace(tmp_path / "ws_rw", data_dir=data_dir)
    manifest_rw = ws_rw.load_manifest()
    _write_schools_csv(ws_rw.root / "inputs" / "schools.csv", rows=6)
    insp_rw = run_inspect_dataset(ws_rw, file_name="schools.csv")
    rw_res = run_enrich_points(
        ws_rw,
        manifest_rw,
        points=insp_rw.artifact.uri,
        metrics=["population_in_radius", "nearest_building"],
        radius_m=1000,
    )

    with readonly_tree(data_dir):
        ws_ro = Workspace(tmp_path / "ws_ro", data_dir=data_dir)
        manifest_ro = ws_ro.load_manifest()
        _write_schools_csv(ws_ro.root / "inputs" / "schools.csv", rows=6)
        insp_ro = run_inspect_dataset(ws_ro, file_name="schools.csv")
        ro_res = run_enrich_points(
            ws_ro,
            manifest_ro,
            points=insp_ro.artifact.uri,
            metrics=["population_in_radius", "nearest_building"],
            radius_m=1000,
        )

    assert ro_res == rw_res
    pd.testing.assert_frame_equal(
        ws_rw.artifacts.read_table(rw_res.artifact.uri),
        ws_ro.artifacts.read_table(ro_res.artifact.uri),
    )


def test_enrich_points_argument_validation(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    _write_schools_csv(ws.root / "inputs" / "schools.csv", rows=6)
    insp = run_inspect_dataset(ws, file_name="schools.csv")

    # population_in_radius requires radius_m
    with pytest.raises(McpToolError) as exc_info:
        run_enrich_points(ws, manifest, points=insp.artifact.uri, metrics=["population_in_radius"])
    assert exc_info.value.code == "invalid_argument"

    # nearest_building alone rejects radius_m
    with pytest.raises(McpToolError) as exc_info:
        run_enrich_points(
            ws,
            manifest,
            points=insp.artifact.uri,
            metrics=["nearest_building"],
            radius_m=1000,
        )
    assert exc_info.value.code == "invalid_argument"

    # Out-of-bounds radius_m
    for bad_radius in (50.0, 25_000.0, float("nan"), True):
        with pytest.raises(McpToolError) as exc_info:
            run_enrich_points(
                ws,
                manifest,
                points=insp.artifact.uri,
                metrics=["population_in_radius"],
                radius_m=bad_radius,  # type: ignore[arg-type]
            )
        assert exc_info.value.code == "invalid_argument"

    # Duplicate or empty metrics
    for bad_metrics in ([], ["nearest_building", "nearest_building"]):
        with pytest.raises(McpToolError) as exc_info:
            run_enrich_points(
                ws,
                manifest,
                points=insp.artifact.uri,
                metrics=bad_metrics,  # type: ignore[arg-type]
            )
        assert exc_info.value.code == "invalid_argument"

    # MultiPoint geometry is refused cleanly with invalid_argument
    mp_gdf = gpd.GeoDataFrame(
        {"name": ["cluster"]},
        geometry=[MultiPoint([Point(30.08, -1.90), Point(30.09, -1.90)])],
        crs="EPSG:4326",
    )
    mp_gdf.to_file(ws.root / "inputs" / "multipoint.geojson", driver="GeoJSON")
    insp_mp = run_inspect_dataset(ws, file_name="multipoint.geojson")
    with pytest.raises(McpToolError) as exc_info:
        run_enrich_points(ws, manifest, points=insp_mp.artifact.uri, metrics=["nearest_building"])
    assert exc_info.value.code == "invalid_argument"


# ----- analyze_road_network tests


def _write_kigali_origins_csv(
    path: Path,
    *,
    rows: int = 6,
    include_far_point: bool = False,
    include_missing: bool = False,
) -> Path:
    coords = [
        (-1.9445, 30.0585),
        (-1.9465, 30.0625),
        (-1.9485, 30.0665),
        (-1.9515, 30.0605),
        (-1.9535, 30.0695),
        (-1.9565, 30.0645),
    ][:rows]
    data: dict[str, list] = {
        "school_id": [f"SCH_{i}" for i in range(len(coords))],
        "latitude": [lat for lat, _ in coords],
        "longitude": [lon for _, lon in coords],
    }
    if include_far_point:
        # Inside l_shaped_coverage_polygon (x=30.15, y=-1.95) but > 8 km from the Kigali road fixture.
        data["school_id"].append("SCH_FAR")
        data["latitude"].append(-1.9500)
        data["longitude"].append(30.1500)
    if include_missing:
        data["school_id"].append("SCH_MISSING")
        data["latitude"].append(None)
        data["longitude"].append(30.0625)
    pd.DataFrame(data).to_csv(path, index=False)
    return path


def _write_kigali_targets_csv(path: Path) -> Path:
    pd.DataFrame(
        {
            "clinic_id": ["CLN_0", "CLN_1", "CLN_2"],
            "latitude": [-1.9490, -1.9450, -1.9550],
            "longitude": [30.0610, 30.0680, 30.0650],
        }
    ).to_csv(path, index=False)
    return path


def test_kigali_roads_fixture_has_extract_date_and_odbl_notice(
    monkeypatch: pytest.MonkeyPatch,
):
    block_roads_optional_deps(monkeypatch)

    attribution_path = KIGALI_ROADS_FIXTURE / "ATTRIBUTION"
    assert attribution_path.is_file()
    attribution_text = attribution_path.read_text(encoding="utf-8")
    assert "2026-10-26" in attribution_text
    assert "ODbL" in attribution_text
    assert "OpenStreetMap contributors" in attribution_text

    net = SpatialNetwork.load(KIGALI_ROADS_FIXTURE)
    assert net.metadata["extract"]["date"] == "2026-10-26"
    assert len(net.nodes) > 0 and len(net.edges) > 0


def test_analyze_road_network_distance_and_travel_time_without_roads_extra(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    block_roads_optional_deps(monkeypatch)

    data_dir = write_roads_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    _write_kigali_origins_csv(ws.root / "inputs" / "schools.csv", rows=6)
    _write_kigali_targets_csv(ws.root / "inputs" / "clinics.csv")
    orig_insp = run_inspect_dataset(ws, file_name="schools.csv")
    targ_insp = run_inspect_dataset(ws, file_name="clinics.csv")

    # 1. minimise="distance", nearest_k=2
    dist_res = run_analyze_road_network(
        ws,
        manifest,
        origins=orig_insp.artifact.uri,
        targets=targ_insp.artifact.uri,
        minimise="distance",
        nearest_k=2,
    )
    assert dist_res.minimise == "distance"
    assert dist_res.origin_count == 6
    assert dist_res.origins_without_target == 0
    assert dist_res.median_distance_m is not None and dist_res.median_distance_m > 0
    assert dist_res.median_travel_time_min is None
    assert dist_res.speed_sources is None
    assert [d.dataset_id for d in dist_res.datasets] == ["osm-rwa-kigali-roads"]
    assert dist_res.routes.kind == "table"
    assert dist_res.routes.media_type == "application/vnd.apache.parquet"
    assert dist_res.routes.private is True
    assert dist_res.routes.row_count == 12
    assert dist_res.network.kind == "network"
    assert dist_res.network.media_type == "inode/directory"
    assert dist_res.network.private is True
    assert dist_res.network.geometry_type == "LineString"
    assert dist_res.network.crs == "EPSG:4326"
    assert dist_res.routes.uri != dist_res.network.uri

    routes_df = ws.artifacts.read_table(dist_res.routes.uri)
    assert list(routes_df.columns) == [
        "origin",
        "target",
        "rank",
        "distance_m",
        "travel_time_min",
    ]
    assert routes_df["travel_time_min"].isna().all()
    nearest_only = routes_df.loc[routes_df["rank"] == 1]
    assert len(nearest_only) == 6
    assert dist_res.median_distance_m == pytest.approx(
        float(nearest_only["distance_m"].median())
    )

    # Independent ground truth via direct SpatialNetwork loading & routing
    ref_net = SpatialNetwork.load(data_dir / "roads" / "kigali")
    orig_tbl = ws.artifacts.read_table(orig_insp.artifact.uri)
    targ_tbl = ws.artifacts.read_table(targ_insp.artifact.uri)
    ref_o = gpd.GeoDataFrame(
        {"_node_id": [f"origin_{i}" for i in range(len(orig_tbl))]},
        geometry=orig_tbl.geometry.to_numpy(),
        crs="EPSG:4326",
    )
    ref_t = gpd.GeoDataFrame(
        {"_node_id": [f"target_{i}" for i in range(len(targ_tbl))]},
        geometry=targ_tbl.geometry.to_numpy(),
        crs="EPSG:4326",
    )
    ref_joined = ref_net.insert_points(ref_o, id_column="_node_id", max_distance=2000)
    ref_joined = ref_joined.insert_points(ref_t, id_column="_node_id", max_distance=2000)
    ref_sub, ref_pairs = ref_joined.nearest_targets_subnetwork(
        ref_o["_node_id"].tolist(),
        ref_t["_node_id"].tolist(),
        k=2,
        weight="length",
        return_pairs=True,
    )
    assert routes_df["distance_m"].tolist() == pytest.approx(
        ref_pairs["distance"].tolist(), rel=1e-9
    )
    saved_sub = SpatialNetwork.load(ws.root / dist_res.network.data_path)
    assert len(saved_sub.nodes) == len(ref_sub.nodes)
    assert len(saved_sub.edges) == len(ref_sub.edges)
    assert "geometry" in saved_sub.edges_gdf.columns

    # 2. minimise="travel_time" with default_speed_kph=25
    time_res = run_analyze_road_network(
        ws,
        manifest,
        origins=orig_insp.artifact.uri,
        targets=targ_insp.artifact.uri,
        minimise="travel_time",
        nearest_k=2,
        default_speed_kph=25,
    )
    assert time_res.minimise == "travel_time"
    assert time_res.origin_count == 6
    assert time_res.origins_without_target == 0
    assert time_res.median_distance_m is not None and time_res.median_distance_m > 0
    assert time_res.median_travel_time_min is not None and time_res.median_travel_time_min > 0
    assert time_res.speed_sources is not None
    assert time_res.speed_sources["connection_speed"] > 0
    assert any(w.code == "speeds_mostly_assumed" for w in time_res.warnings)

    time_routes = ws.artifacts.read_table(time_res.routes.uri)
    assert time_routes["distance_m"].notna().all()
    assert time_routes["travel_time_min"].notna().all()
    time_nearest = time_routes.loc[time_routes["rank"] == 1]
    assert time_res.median_distance_m == pytest.approx(
        float(time_nearest["distance_m"].median())
    )
    assert time_res.median_travel_time_min == pytest.approx(
        float(time_nearest["travel_time_min"].median())
    )

    # Independent ground truth for travel_time (add_edge_speeds fallback=25, connection_speed=5)
    ref_timed = ref_joined.add_edge_speeds(fallback=25, connection_speed=5).add_edge_travel_times()
    ref_tsub, ref_tpairs = ref_timed.nearest_targets_subnetwork(
        ref_o["_node_id"].tolist(),
        ref_t["_node_id"].tolist(),
        k=2,
        weight="travel_time",
        return_pairs=True,
    )
    assert time_res.speed_sources == ref_timed.metadata["speeds"]["counts"]
    assert time_routes["travel_time_min"].tolist() == pytest.approx(
        (ref_tpairs["distance"].to_numpy() / 60.0).tolist(), rel=1e-9
    )
    ref_tlengths = ref_timed.shortest_paths(
        ref_tpairs["origin"].tolist(),
        ref_tpairs["target"].tolist(),
        pairwise=True,
        weight="travel_time",
        geometry=True,
    )["length"].to_numpy(dtype=float)
    assert time_routes["distance_m"].tolist() == pytest.approx(
        ref_tlengths.tolist(), rel=1e-9
    )

    # Cache hit: repeating call returns stored result.json without reloading SpatialNetwork
    def _should_not_load(*args, **kwargs):
        raise AssertionError("Cache hit must return stored result.json without loading roads")

    monkeypatch.setattr("gigaspatial.mcp.tools.SpatialNetwork.load", _should_not_load)
    cached = run_analyze_road_network(
        ws,
        manifest,
        origins=orig_insp.artifact.uri,
        targets=targ_insp.artifact.uri,
        minimise="travel_time",
        nearest_k=2,
        default_speed_kph=25.0,
    )
    assert cached == time_res


def test_analyze_road_network_disconnected_origins_limits_and_median_floor(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    block_roads_optional_deps(monkeypatch)

    data_dir = write_roads_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    # 4 connected origins + 1 origin > 2 km from any road (inside coverage) + 1 missing-coord row
    _write_kigali_origins_csv(
        ws.root / "inputs" / "schools.csv",
        rows=4,
        include_far_point=True,
        include_missing=True,
    )
    _write_kigali_targets_csv(ws.root / "inputs" / "clinics.csv")
    orig_insp = run_inspect_dataset(ws, file_name="schools.csv")
    targ_insp = run_inspect_dataset(ws, file_name="clinics.csv")

    res = run_analyze_road_network(
        ws,
        manifest,
        origins=orig_insp.artifact.uri,
        targets=targ_insp.artifact.uri,
        minimise="distance",
        nearest_k=2,
    )
    assert res.origin_count == 5  # 4 near + 1 far; missing-coord row skipped
    assert res.origins_without_target == 1
    # Only 4 origins have a target (< 5 privacy floor) -> medians must be None
    assert res.median_distance_m is None
    assert res.median_travel_time_min is None

    warning_codes = {w.code for w in res.warnings}
    assert "rows_without_coordinates" in warning_codes
    assert "origins_not_connected" in warning_codes
    assert "origins_without_target" in warning_codes
    not_conn = next(w for w in res.warnings if w.code == "origins_not_connected")
    assert "1 of 5" in not_conn.message

    routes_df = ws.artifacts.read_table(res.routes.uri)
    # 4 connected origins * 2 targets + 1 unconnected origin with 1 null row = 9 rows
    assert len(routes_df) == 9
    far_rows = routes_df.loc[routes_df["origin"] == "origin_4"]
    assert len(far_rows) == 1
    assert pd.isna(far_rows["target"].iloc[0])
    assert pd.isna(far_rows["rank"].iloc[0])
    assert pd.isna(far_rows["distance_m"].iloc[0])
    assert pd.isna(far_rows["travel_time_min"].iloc[0])

    # Tight max_distance_km leaves additional connected origins without a target
    tight_dist = run_analyze_road_network(
        ws,
        manifest,
        origins=orig_insp.artifact.uri,
        targets=targ_insp.artifact.uri,
        minimise="distance",
        nearest_k=2,
        max_distance_km=0.05,
    )
    assert tight_dist.origins_without_target == 5
    assert tight_dist.median_distance_m is None
    tight_df = ws.artifacts.read_table(tight_dist.routes.uri)
    assert len(tight_df) == 5
    assert tight_df["target"].isna().all()
    assert tight_df["rank"].isna().all()
    assert tight_df["distance_m"].isna().all()
    # Saved subnetwork with 0 edges still loads cleanly
    empty_sub = SpatialNetwork.load(ws.root / tight_dist.network.data_path)
    assert len(empty_sub.edges) == 0

    # Tight max_travel_time_min works in minutes (converted to seconds internally)
    tight_time = run_analyze_road_network(
        ws,
        manifest,
        origins=orig_insp.artifact.uri,
        targets=targ_insp.artifact.uri,
        minimise="travel_time",
        nearest_k=1,
        max_travel_time_min=0.05,
    )
    assert tight_time.origins_without_target == 5
    assert tight_time.median_distance_m is None
    assert tight_time.median_travel_time_min is None


def test_analyze_road_network_speeds_mostly_assumed_threshold(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    block_roads_optional_deps(monkeypatch)

    # Synthetic 4-edge road network where ALL road edges have posted maxspeed="50":
    # even with 12+ connection edges (connection_speed=5), 0% of roads are assumed -> no warning.
    nodes = pd.DataFrame(
        {
            "node_id": [1, 2, 3],
            "x": [30.060, 30.065, 30.070],
            "y": [-1.950, -1.950, -1.950],
        }
    )
    edges_posted = pd.DataFrame(
        {
            "u": [1, 2, 2, 3],
            "v": [2, 1, 3, 2],
            "highway": ["primary"] * 4,
            "maxspeed": ["50", "50", "50", "50"],
        }
    )
    net_dir = tmp_path / "posted_roads"
    SpatialNetwork(nodes, edges_posted, directed=True).save(net_dir)

    data_dir = write_roads_data_bundle(
        tmp_path / "data_posted",
        l_shaped_coverage_polygon,
        roads_source=net_dir,
    )
    ws = Workspace(tmp_path / "ws_posted", data_dir=data_dir)
    manifest = ws.load_manifest()
    pd.DataFrame(
        {
            "id": [f"O{i}" for i in range(6)],
            "latitude": [-1.9501] * 6,
            "longitude": [30.0605 + i * 0.0005 for i in range(6)],
        }
    ).to_csv(ws.root / "inputs" / "o.csv", index=False)
    pd.DataFrame(
        {"id": ["T0"], "latitude": [-1.9501], "longitude": [30.0695]}
    ).to_csv(ws.root / "inputs" / "t.csv", index=False)
    o_uri = run_inspect_dataset(ws, file_name="o.csv").artifact.uri
    t_uri = run_inspect_dataset(ws, file_name="t.csv").artifact.uri

    res_posted = run_analyze_road_network(
        ws,
        manifest,
        origins=o_uri,
        targets=t_uri,
        minimise="travel_time",
    )
    assert not any(w.code == "speeds_mostly_assumed" for w in res_posted.warnings)
    assert res_posted.speed_sources is not None
    assert res_posted.speed_sources["maxspeed"] > 0
    assert res_posted.speed_sources["fallback"] == 0


def test_analyze_road_network_origin_cap_and_out_of_coverage_refusals(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    block_roads_optional_deps(monkeypatch)

    data_dir = write_roads_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    _write_kigali_targets_csv(ws.root / "inputs" / "clinics.csv")
    targ_uri = run_inspect_dataset(ws, file_name="clinics.csv").artifact.uri

    # 1. 1,001 valid origins -> too_many_origins BEFORE loading road network
    pd.DataFrame(
        {
            "school_id": [f"S{i}" for i in range(1_001)],
            "latitude": [-1.950] * 1_001,
            "longitude": [30.060 + (i % 100) * 0.0001 for i in range(1_001)],
        }
    ).to_csv(ws.root / "inputs" / "many_origins.csv", index=False)
    many_uri = run_inspect_dataset(ws, file_name="many_origins.csv").artifact.uri

    # 2. Origins inside coverage + 2 points in the L-shaped cutout (inside bbox, outside polygon)
    pd.DataFrame(
        {
            "facility_id": ["MARKER_ID_0", "MARKER_ID_1", "MARKER_ID_2"],
            "latitude": [-1.950, -1.700, -1.650],
            "longitude": [30.060, 30.300, 30.350],
        }
    ).to_csv(ws.root / "inputs" / "outside_origins.csv", index=False)
    out_orig_uri = run_inspect_dataset(ws, file_name="outside_origins.csv").artifact.uri

    pd.DataFrame(
        {
            "facility_id": ["MARKER_ID_3", "MARKER_ID_4"],
            "latitude": [-1.950, -1.720],
            "longitude": [30.065, 30.320],
        }
    ).to_csv(ws.root / "inputs" / "outside_targets.csv", index=False)
    out_targ_uri = run_inspect_dataset(ws, file_name="outside_targets.csv").artifact.uri

    artifacts_before = {s.uri for s in ws.artifacts.list_summaries()}

    def _should_not_load(*args, **kwargs):
        raise AssertionError("Refusals must trigger before loading SpatialNetwork")

    monkeypatch.setattr("gigaspatial.mcp.tools.SpatialNetwork.load", _should_not_load)

    # Cap refusal
    with pytest.raises(McpToolError) as cap_exc:
        run_analyze_road_network(
            ws,
            manifest,
            origins=many_uri,
            targets=targ_uri,
            minimise="distance",
        )
    assert cap_exc.value.code == "too_many_origins"
    assert "1,000" in str(cap_exc.value)
    assert cap_exc.value.hint is not None and "1,000" in cap_exc.value.hint

    # Out-of-coverage refusal across both origins (2 outside) and targets (1 outside) = 3 points
    with pytest.raises(McpToolError) as cov_exc:
        run_analyze_road_network(
            ws,
            manifest,
            origins=out_orig_uri,
            targets=out_targ_uri,
            minimise="distance",
        )
    assert cov_exc.value.code == "out_of_coverage"
    err_text = str(cov_exc.value)
    assert "3 points" in err_text
    assert "Rwanda" in err_text
    assert "MARKER_ID_" not in err_text
    assert "30.3" not in err_text

    # Same URI passed for origins and targets does not double-count outside points
    with pytest.raises(McpToolError) as same_cov_exc:
        run_analyze_road_network(
            ws,
            manifest,
            origins=out_orig_uri,
            targets=out_orig_uri,
            minimise="distance",
        )
    assert same_cov_exc.value.code == "out_of_coverage"
    assert "2 points" in str(same_cov_exc.value)

    # Zero new artifacts were written on any refusal
    assert {s.uri for s in ws.artifacts.list_summaries()} == artifacts_before


def test_analyze_road_network_privacy_same_uri_reserved_columns_and_readonly_parity(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    block_roads_optional_deps(monkeypatch)

    data_dir = write_roads_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)

    def _write_private_inputs(inputs_dir: Path) -> None:
        long_col = "x_" + "MARKER_LONG_" * 6
        # Even row count (6) with PRIVATE_MARKERS plus reserved SpatialNetwork columns x, y, kind
        pd.DataFrame(
            {
                "facility_id": [f"MARKER_ID_{i}" for i in range(6)],
                "facility_name": [f"MARKER_NAME_{i}" for i in range(6)],
                "tier": ["public", "public", "public", "public", "public", "MARKER_RARE"],
                "budget": [10111, 20222, 30333, 40444, 50555, 60666],
                "kind": ["school"] * 6,
                "x": [1, 2, 3, 4, 5, 6],
                "y": [6, 5, 4, 3, 2, 1],
                long_col: [1, 2, 3, 4, 5, 6],
                "latitude": [-1.9445, -1.9465, -1.9485, -1.9515, -1.9535, -1.9565],
                "longitude": [30.0585, 30.0625, 30.0665, 30.0605, 30.0695, 30.0645],
            }
        ).to_csv(inputs_dir / "private_origins.csv", index=False)
        pd.DataFrame(
            {
                "facility_id": ["MARKER_ID_0", "MARKER_ID_1", "MARKER_ID_2"],
                "kind": ["clinic"] * 3,
                "latitude": [-1.9490, -1.9450, -1.9550],
                "longitude": [30.0610, 30.0680, 30.0650],
            }
        ).to_csv(inputs_dir / "private_targets.csv", index=False)

    # 1. Read-write run
    ws_rw = Workspace(tmp_path / "ws_rw", data_dir=data_dir)
    manifest_rw = ws_rw.load_manifest()
    _write_private_inputs(ws_rw.root / "inputs")
    o_rw = run_inspect_dataset(
        ws_rw,
        file_name="private_origins.csv",
        latitude_column="latitude",
        longitude_column="longitude",
    ).artifact.uri
    t_rw = run_inspect_dataset(ws_rw, file_name="private_targets.csv").artifact.uri

    rw_res = run_analyze_road_network(
        ws_rw,
        manifest_rw,
        origins=o_rw,
        targets=t_rw,
        minimise="travel_time",
        nearest_k=2,
        default_speed_kph=30,
    )

    # Zero private markers or absolute paths leak into result, summaries, or scripts
    leaked_surface = "\n".join(
        [
            json.dumps(rw_res.model_dump(mode="json")),
            ws_rw.artifacts.read_script(rw_res.routes.uri) or "",
            ws_rw.artifacts.read_script(rw_res.network.uri) or "",
        ]
    )
    assert str(tmp_path) not in leaked_surface
    for marker in PRIVATE_MARKERS:
        if marker.isdigit():
            assert not re.search(rf"(?<![\d.]){re.escape(marker)}(?!\d)", leaked_surface)
        else:
            assert marker not in leaked_surface

    # Private routes summary hides min/max and hides values/stats on origin/target ID columns
    r_cols = {c.name: c for c in rw_res.routes.columns}
    assert r_cols["origin"].values is None and r_cols["origin"].stats is None
    assert r_cols["target"].values is None and r_cols["target"].stats is None
    assert r_cols["distance_m"].unit == "m"
    assert r_cols["distance_m"].stats is not None
    assert r_cols["distance_m"].stats.min is None and r_cols["distance_m"].stats.max is None
    assert r_cols["travel_time_min"].unit == "min"
    assert r_cols["travel_time_min"].stats is not None
    assert r_cols["travel_time_min"].stats.min is None and r_cols["travel_time_min"].stats.max is None

    # Private network summary rounds bbox outwards to 0.1 degrees and hides u/v/key/osmid
    assert rw_res.network.bbox is not None
    for coord in rw_res.network.bbox:
        assert round(coord * 10) == pytest.approx(coord * 10)
    n_cols = {c.name: c for c in rw_res.network.columns}
    for id_col in ("u", "v", "key", "osmid"):
        assert n_cols[id_col].values is None and n_cols[id_col].stats is None
    assert n_cols["length"].unit == "m"
    assert n_cols["speed_kph"].unit == "km/h"
    assert n_cols["travel_time"].unit == "s"

    # 2. Same URI for origins and targets -> each origin routes to nearest OTHER origin
    same_res = run_analyze_road_network(
        ws_rw,
        manifest_rw,
        origins=o_rw,
        targets=o_rw,
        minimise="distance",
        nearest_k=1,
    )
    same_df = ws_rw.artifacts.read_table(same_res.routes.uri)
    assert len(same_df) == 6
    assert (same_df["origin"] != same_df["target"]).all()
    assert (same_df["distance_m"] > 0).all()
    assert same_res.routes.derived_from == [o_rw, "osm-rwa-kigali-roads"]

    # 3. Read-only data_dir produces identical results, routes table, and saved subnetwork
    with readonly_tree(data_dir):
        ws_ro = Workspace(tmp_path / "ws_ro", data_dir=data_dir)
        manifest_ro = ws_ro.load_manifest()
        _write_private_inputs(ws_ro.root / "inputs")
        o_ro = run_inspect_dataset(
            ws_ro,
            file_name="private_origins.csv",
            latitude_column="latitude",
            longitude_column="longitude",
        ).artifact.uri
        t_ro = run_inspect_dataset(ws_ro, file_name="private_targets.csv").artifact.uri
        ro_res = run_analyze_road_network(
            ws_ro,
            manifest_ro,
            origins=o_ro,
            targets=t_ro,
            minimise="travel_time",
            nearest_k=2,
            default_speed_kph=30,
        )

    assert ro_res == rw_res
    pd.testing.assert_frame_equal(
        ws_rw.artifacts.read_table(rw_res.routes.uri),
        ws_ro.artifacts.read_table(ro_res.routes.uri),
    )
    net_rw = SpatialNetwork.load(ws_rw.root / rw_res.network.data_path)
    net_ro = SpatialNetwork.load(ws_ro.root / ro_res.network.data_path)
    pd.testing.assert_frame_equal(net_rw.nodes, net_ro.nodes)
    pd.testing.assert_frame_equal(
        net_rw.edges.drop(columns=["geometry"], errors="ignore"),
        net_ro.edges.drop(columns=["geometry"], errors="ignore"),
    )


def test_analyze_road_network_argument_and_artifact_validation(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    block_roads_optional_deps(monkeypatch)

    data_dir = write_roads_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    _write_kigali_origins_csv(ws.root / "inputs" / "schools.csv", rows=3)
    _write_kigali_targets_csv(ws.root / "inputs" / "clinics.csv")
    o_uri = run_inspect_dataset(ws, file_name="schools.csv").artifact.uri
    t_uri = run_inspect_dataset(ws, file_name="clinics.csv").artifact.uri

    # Mismatched limit combinations -> invalid_argument
    with pytest.raises(McpToolError) as exc1:
        run_analyze_road_network(
            ws,
            manifest,
            origins=o_uri,
            targets=t_uri,
            minimise="travel_time",
            max_distance_km=5.0,
        )
    assert exc1.value.code == "invalid_argument"
    assert exc1.value.message == "max_distance_km can only be used with minimise='distance'"
    assert exc1.value.hint == (
        "max_distance_km cannot be combined with minimise='travel_time'. "
        "Switching minimise changes the question, so tell the user and ask first. "
        "Valid combinations are max_travel_time_min with minimise='travel_time', "
        "or max_distance_km with minimise='distance'."
    )

    with pytest.raises(McpToolError) as exc2:
        run_analyze_road_network(
            ws,
            manifest,
            origins=o_uri,
            targets=t_uri,
            minimise="distance",
            max_travel_time_min=15.0,
        )
    assert exc2.value.code == "invalid_argument"
    assert exc2.value.message == "max_travel_time_min can only be used with minimise='travel_time'"
    assert exc2.value.hint == (
        "max_travel_time_min cannot be combined with minimise='distance'. "
        "Switching minimise changes the question, so tell the user and ask first. "
        "Valid combinations are max_distance_km with minimise='distance', "
        "or max_travel_time_min with minimise='travel_time'."
    )

    # Bad parameter values / bounds
    for bad_kwargs in (
        {"minimise": "cost"},
        {"minimise": "distance", "nearest_k": 0},
        {"minimise": "distance", "nearest_k": 6},
        {"minimise": "distance", "nearest_k": True},
        {"minimise": "distance", "max_distance_km": 0},
        {"minimise": "distance", "max_distance_km": 501},
        {"minimise": "distance", "max_distance_km": float("nan")},
        {"minimise": "travel_time", "max_travel_time_min": -1},
        {"minimise": "travel_time", "max_travel_time_min": 601},
        {"minimise": "travel_time", "default_speed_kph": 2},
        {"minimise": "travel_time", "default_speed_kph": 131},
        {"minimise": "travel_time", "default_speed_kph": True},
    ):
        with pytest.raises(McpToolError) as bad_exc:
            run_analyze_road_network(
                ws,
                manifest,
                origins=o_uri,
                targets=t_uri,
                **bad_kwargs,  # type: ignore[arg-type]
            )
        assert bad_exc.value.code == "invalid_argument"

    # Non-points artifact -> invalid_argument with hint naming kind
    pd.DataFrame({"a": [1, 2]}).to_parquet(ws.root / "inputs" / "plain.parquet")
    table_uri = run_inspect_dataset(ws, file_name="plain.parquet").artifact.uri
    for kwargs in (
        {"origins": table_uri, "targets": t_uri},
        {"origins": o_uri, "targets": table_uri},
    ):
        with pytest.raises(McpToolError) as kind_exc:
            run_analyze_road_network(ws, manifest, minimise="distance", **kwargs)
        assert kind_exc.value.code == "invalid_argument"
        assert kind_exc.value.hint is not None and "table" in kind_exc.value.hint

    # Unknown URI -> unknown_dataset
    with pytest.raises(McpToolError) as unk_exc:
        run_analyze_road_network(
            ws,
            manifest,
            origins="gigaspatial://artifacts/0000000000000000",
            targets=t_uri,
            minimise="distance",
        )
    assert unk_exc.value.code == "unknown_dataset"

    # Manifest without any roads dataset -> unknown_dataset
    no_roads_dir = write_sample_data_bundle(tmp_path / "data_no_roads", l_shaped_coverage_polygon)
    no_roads_manifest = Workspace(tmp_path / "ws_no_roads", data_dir=no_roads_dir).load_manifest()
    with pytest.raises(McpToolError) as no_roads_exc:
        run_analyze_road_network(
            ws,
            no_roads_manifest,
            origins=o_uri,
            targets=t_uri,
            minimise="distance",
        )
    assert no_roads_exc.value.code == "unknown_dataset"


# ----- evaluate_rf_link (L9)


# Central Kigali clear link: Mount Kigali summit (1,860 m) -> Kiyovu ridge (1,552 m), ~2.9 km
_KIGALI_CLEAR_LINK = {
    "tx_lat": -1.9658,
    "tx_lon": 30.0392,
    "rx_lat": -1.9500,
    "rx_lon": 30.0600,
    "tx_height_m": 20.0,
    "rx_height_m": 15.0,
    "tx_power_dbm": 23.0,
    "tx_gain_dbi": 25.0,
    "rx_gain_dbi": 25.0,
    "rx_sensitivity_dbm": -80.0,
}

# Central Kigali obstructed link across Mount Kigali ridge: Nyabugogo valley (1,369 m) -> south slope (1,581 m)
_KIGALI_BLOCKED_LINK = {
    "tx_lat": -1.9425,
    "tx_lon": 30.0372,
    "rx_lat": -1.9780,
    "rx_lon": 30.0450,
    "tx_height_m": 10.0,
    "rx_height_m": 10.0,
    "tx_power_dbm": 20.0,
    "tx_gain_dbi": 15.0,
    "rx_gain_dbi": 15.0,
    "rx_sensitivity_dbm": -75.0,
}


def test_kigali_srtm_fixture_attribution_has_exact_lpdaac_citation():
    attribution_path = KIGALI_SRTM_FIXTURE / "ATTRIBUTION"
    tile_path = KIGALI_SRTM_FIXTURE / "S02E030.SRTMGL1.hgt.zip"

    assert attribution_path.is_file()
    assert tile_path.is_file()
    assert tile_path.stat().st_size < 200_000

    text = attribution_path.read_text(encoding="utf-8")
    assert SRTM_LPDAAC_ATTRIBUTION in text


def test_evaluate_rf_link_without_itur_surfaces_exact_warnings_and_matches_library(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    block_itur_optional_dep(monkeypatch)

    def _no_nasa_downloader(*args, **kwargs):
        raise AssertionError("evaluate_rf_link must never instantiate NasaSRTMDownloader")

    monkeypatch.setattr(
        "gigaspatial.processing.elevation.srtm_manager.NasaSRTMDownloader",
        _no_nasa_downloader,
    )

    data_dir = write_elevation_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    # 1. Clear itu_p526 microwave link without itur
    p526_res = run_evaluate_rf_link(
        ws,
        manifest,
        **_KIGALI_CLEAR_LINK,
        frequency_mhz=5800.0,
        propagation_model="itu_p526",
        polarization="V",
    )

    assert p526_res.propagation_model == "itu_p526"
    assert p526_res.line_of_sight is True
    assert p526_res.status == "clear"
    assert p526_res.gas_loss_db is None
    assert p526_res.rain_loss_001_db is None
    assert p526_res.availability_scope == "multipath_only"
    assert p526_res.refractivity_source == "climate_zone_fallback"
    assert p526_res.distance_km == pytest.approx(2.90, abs=0.15)
    assert p526_res.fade_margin_db > 10.0

    p526_warnings = {w.code: w.message for w in p526_res.warnings}
    assert set(p526_warnings) == {
        "gas_loss_not_modelled",
        "rain_not_modelled",
        "refractivity_fallback",
    }
    assert "multipath" in p526_warnings["rain_not_modelled"].lower()
    assert "availability" in p526_warnings["refractivity_fallback"].lower()

    # Profile summary metadata and clutter disclosure
    assert p526_res.profile.kind == "profile"
    assert p526_res.profile.private is False
    assert "clutter" in p526_res.profile.title.lower()
    assert p526_res.profile.media_type == "application/vnd.apache.parquet"
    assert p526_res.profile.crs == "EPSG:4326"
    assert p526_res.profile.bbox == pytest.approx(
        (30.0392, -1.9658, 30.0600, -1.9500), abs=1e-6
    )
    assert p526_res.profile.derived_from == ["nasa-srtm-rwa-30m"]
    assert p526_res.profile.row_count == 200
    assert len(p526_res.datasets) == 1
    assert p526_res.datasets[0].dataset_id == "nasa-srtm-rwa-30m"
    assert p526_res.datasets[0].attribution == SRTM_LPDAAC_ATTRIBUTION

    cols = {c.name: c for c in p526_res.profile.columns}
    assert cols["latitude"].values is None and cols["latitude"].stats is None
    assert cols["longitude"].values is None and cols["longitude"].stats is None
    assert cols["distance_km"].unit == "km"
    assert cols["elevation"].unit == "m"
    assert cols["elevation"].stats is not None
    assert cols["elevation"].stats.max == pytest.approx(1860.0, abs=5.0)

    # Direct agreement against LinkBudgetAnalyzer on the same offline SRTM directory
    ref_manager = SRTMManager("elevation/srtm", downloader=False, data_store=manifest.data_store)
    try:
        ref_analyzer = LinkBudgetAnalyzer.from_manager(
            ref_manager,
            config=LinkBudgetConfig(propagation_model="itu_p526"),
        )
        ref = ref_analyzer.analyze(
            start_lat=_KIGALI_CLEAR_LINK["tx_lat"],
            start_lon=_KIGALI_CLEAR_LINK["tx_lon"],
            end_lat=_KIGALI_CLEAR_LINK["rx_lat"],
            end_lon=_KIGALI_CLEAR_LINK["rx_lon"],
            radio=RadioConfig(
                frequency_mhz=5800.0,
                tx_power_dbm=_KIGALI_CLEAR_LINK["tx_power_dbm"],
                tx_gain_dbi=_KIGALI_CLEAR_LINK["tx_gain_dbi"],
                rx_gain_dbi=_KIGALI_CLEAR_LINK["rx_gain_dbi"],
                rx_sensitivity_dbm=_KIGALI_CLEAR_LINK["rx_sensitivity_dbm"],
                polarization="V",
            ),
            tx_height_m=_KIGALI_CLEAR_LINK["tx_height_m"],
            rx_height_m=_KIGALI_CLEAR_LINK["rx_height_m"],
        )
    finally:
        ref_manager._temp_dir.cleanup()

    assert p526_res.fspl_db == pytest.approx(ref.fspl_db)
    assert p526_res.path_loss_db == pytest.approx(ref.path_loss_db)
    assert p526_res.rx_power_dbm == pytest.approx(ref.rx_power_dbm)
    assert p526_res.fade_margin_db == pytest.approx(ref.fade_margin_db)
    assert p526_res.availability_pct == pytest.approx(ref.availability_pct)
    pd.testing.assert_frame_equal(
        ws.artifacts.read_table(p526_res.profile.uri),
        ref.los_result.profile,
    )

    # Repeating the exact call hits cache without recomputing
    def _fail_analyze(*args, **kwargs):
        raise AssertionError("Cache hit must return stored result without recomputing")

    with monkeypatch.context() as mp:
        mp.setattr(LinkBudgetAnalyzer, "analyze", _fail_analyze)
        cached = run_evaluate_rf_link(
            ws,
            manifest,
            **_KIGALI_CLEAR_LINK,
            frequency_mhz=5800.0,
            propagation_model="itu_p526",
            polarization="V",
        )
    assert cached == p526_res

    # 2. P.1812 link without itur: 50% time / 50% location, exact warnings including P.1812 note
    p1812_res = run_evaluate_rf_link(
        ws,
        manifest,
        **_KIGALI_CLEAR_LINK,
        frequency_mhz=2400.0,
        propagation_model="p1812",
        polarization="H",
    )
    assert p1812_res.propagation_model == "p1812"
    assert p1812_res.line_of_sight is True
    assert p1812_res.gas_loss_db is None
    assert p1812_res.rain_loss_001_db is None
    assert p1812_res.availability_scope == "multipath_only"
    assert p1812_res.refractivity_source == "climate_zone_fallback"
    p1812_warnings = {w.code: w.message for w in p1812_res.warnings}
    assert set(p1812_warnings) == {
        "gas_loss_not_modelled",
        "rain_not_modelled",
        "refractivity_fallback",
    }
    assert "p.1812" in p1812_warnings["gas_loss_not_modelled"].lower()
    assert "path_loss_db" in p1812_warnings["refractivity_fallback"]

    # 3. Obstructed terrain link across Mount Kigali reports line_of_sight=False and blocked
    blocked_res = run_evaluate_rf_link(
        ws,
        manifest,
        **_KIGALI_BLOCKED_LINK,
        frequency_mhz=5800.0,
        propagation_model="itu_p526",
        polarization="V",
    )
    assert blocked_res.line_of_sight is False
    assert blocked_res.status == "blocked"
    assert blocked_res.fade_margin_db < 0.0


def test_evaluate_rf_link_with_stub_itur_always_verifies_present_path(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    """Unconditionally verifies the itur-present path even in environments without [rf]."""
    install_fake_itur(monkeypatch)

    data_dir = write_elevation_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    for model, freq in (("itu_p526", 5800.0), ("p1812", 2400.0)):
        res = run_evaluate_rf_link(
            ws,
            manifest,
            **_KIGALI_CLEAR_LINK,
            frequency_mhz=freq,
            propagation_model=model,  # type: ignore[arg-type]
            polarization="V",
        )
        assert res.warnings == []
        assert res.gas_loss_db is not None and res.gas_loss_db > 0.0
        assert res.rain_loss_001_db is not None and res.rain_loss_001_db >= 0.0
        assert res.availability_scope == "multipath_and_rain"
        assert res.refractivity_source == "itu-r-p453"


def test_evaluate_rf_link_with_itur_has_no_fallback_warnings_and_distinct_cache(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    pytest.importorskip("itur")

    data_dir = write_elevation_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    # Run both itu_p526 (including > 10 GHz microwave) and p1812 with real itur (sockets blocked!)
    p526_res = run_evaluate_rf_link(
        ws,
        manifest,
        **_KIGALI_CLEAR_LINK,
        frequency_mhz=18_000.0,
        propagation_model="itu_p526",
        polarization="V",
    )
    assert p526_res.warnings == []
    assert p526_res.gas_loss_db is not None and p526_res.gas_loss_db > 0.0
    assert p526_res.rain_loss_001_db is not None and p526_res.rain_loss_001_db > 0.0
    assert p526_res.availability_scope == "multipath_and_rain"
    assert p526_res.refractivity_source == "itu-r-p453"
    assert p526_res.line_of_sight is True

    p1812_res = run_evaluate_rf_link(
        ws,
        manifest,
        **_KIGALI_CLEAR_LINK,
        frequency_mhz=2400.0,
        propagation_model="p1812",
        polarization="V",
    )
    assert p1812_res.warnings == []
    assert p1812_res.gas_loss_db is not None and p1812_res.gas_loss_db >= 0.0
    assert p1812_res.rain_loss_001_db is not None and p1812_res.rain_loss_001_db >= 0.0
    assert p1812_res.availability_scope == "multipath_and_rain"
    assert p1812_res.refractivity_source == "itu-r-p453"

    # Running the exact same p1812 call with itur blocked in the SAME workspace does not reuse
    # the stale itur-enabled cached artifact.
    block_itur_optional_dep(monkeypatch)
    p1812_no_itur = run_evaluate_rf_link(
        ws,
        manifest,
        **_KIGALI_CLEAR_LINK,
        frequency_mhz=2400.0,
        propagation_model="p1812",
        polarization="V",
    )
    assert p1812_no_itur.profile.uri != p1812_res.profile.uri
    assert p1812_no_itur.gas_loss_db is None
    assert p1812_no_itur.rain_loss_001_db is None
    assert p1812_no_itur.availability_scope == "multipath_only"
    assert p1812_no_itur.refractivity_source == "climate_zone_fallback"
    assert {w.code for w in p1812_no_itur.warnings} == {
        "gas_loss_not_modelled",
        "rain_not_modelled",
        "refractivity_fallback",
    }


def test_evaluate_rf_link_refusals_happen_before_loading_elevation(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    data_dir = write_elevation_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    def _should_not_open_srtm(*args, **kwargs):
        raise AssertionError("Refusals must happen before constructing SRTMManager")

    monkeypatch.setattr("gigaspatial.mcp.tools.SRTMManager", _should_not_open_srtm)

    # 1. Endpoint inside bbox but outside L-shaped coverage polygon -> out_of_coverage
    with pytest.raises(McpToolError) as one_out:
        run_evaluate_rf_link(
            ws,
            manifest,
            **{**_KIGALI_CLEAR_LINK, "rx_lat": -1.70, "rx_lon": 30.30},
            frequency_mhz=5800.0,
        )
    assert one_out.value.code == "out_of_coverage"
    assert "1 endpoint" in str(one_out.value)
    assert "Rwanda" in str(one_out.value)

    # 2. Both endpoints outside coverage -> out_of_coverage naming 2 endpoints
    with pytest.raises(McpToolError) as both_out:
        run_evaluate_rf_link(
            ws,
            manifest,
            **{
                **_KIGALI_CLEAR_LINK,
                "tx_lat": -1.70,
                "tx_lon": 30.30,
                "rx_lat": -1.65,
                "rx_lon": 30.35,
            },
            frequency_mhz=5800.0,
        )
    assert both_out.value.code == "out_of_coverage"
    assert "2 endpoints" in str(both_out.value)

    # 3. P.1812 frequency > 6,000 MHz -> invalid_argument asking before switching to itu_p526
    with pytest.raises(McpToolError) as freq_exc:
        run_evaluate_rf_link(
            ws,
            manifest,
            **_KIGALI_CLEAR_LINK,
            frequency_mhz=6_500.0,
            propagation_model="p1812",
        )
    assert freq_exc.value.code == "invalid_argument"
    assert freq_exc.value.message == "propagation_model='p1812' accepts 30 to 6,000 MHz only (got 6500 MHz)"
    assert freq_exc.value.hint == (
        "P.1812 cannot be used at this frequency. If the user chose P.1812, "
        "tell them and ask before switching models. propagation_model='itu_p526' "
        "covers frequencies above 6,000 MHz."
    )

    # 4. P.1812 latitude outside [-80, 80] -> invalid_argument asking before switching to itu_p526
    with pytest.raises(McpToolError) as lat_exc:
        run_evaluate_rf_link(
            ws,
            manifest,
            **{**_KIGALI_CLEAR_LINK, "tx_lat": 85.0},
            frequency_mhz=900.0,
            propagation_model="p1812",
        )
    assert lat_exc.value.code == "invalid_argument"
    assert lat_exc.value.message == "propagation_model='p1812' requires endpoint latitudes within [-80, 80] degrees"
    assert lat_exc.value.hint == (
        "P.1812 cannot be used at latitudes beyond 80 degrees. If the user chose P.1812, "
        "tell them and ask before switching models. propagation_model='itu_p526' "
        "covers latitudes beyond 80 degrees."
    )

    # 5. Coincident endpoints -> invalid_argument
    with pytest.raises(McpToolError) as zero_exc:
        run_evaluate_rf_link(
            ws,
            manifest,
            **{
                **_KIGALI_CLEAR_LINK,
                "rx_lat": _KIGALI_CLEAR_LINK["tx_lat"],
                "rx_lon": _KIGALI_CLEAR_LINK["tx_lon"],
            },
            frequency_mhz=5800.0,
        )
    assert zero_exc.value.code == "invalid_argument"

    # 6. Out-of-bounds scalar arguments and invalid enum values
    for bad_overrides in (
        {"tx_lat": -91.0},
        {"rx_lon": 181.0},
        {"tx_height_m": 0.5},
        {"rx_height_m": 301.0},
        {"tx_height_m": True},
        {"frequency_mhz": 29.0},
        {"frequency_mhz": 100_001.0},
        {"frequency_mhz": float("nan")},
        {"tx_power_dbm": -31.0},
        {"tx_power_dbm": 81.0},
        {"tx_gain_dbi": -11.0},
        {"rx_gain_dbi": 61.0},
        {"rx_sensitivity_dbm": -151.0},
        {"rx_sensitivity_dbm": 1.0},
        {"propagation_model": "free_space"},
        {"polarization": "C"},
    ):
        kwargs = {**_KIGALI_CLEAR_LINK, "frequency_mhz": 5800.0, **bad_overrides}
        with pytest.raises(McpToolError) as bad_exc:
            run_evaluate_rf_link(ws, manifest, **kwargs)  # type: ignore[arg-type]
        assert bad_exc.value.code == "invalid_argument"

    # Missing elevation dataset in manifest -> unknown_dataset
    no_elev_dir = write_sample_data_bundle(tmp_path / "data_no_elev", l_shaped_coverage_polygon)
    no_elev_manifest = Workspace(tmp_path / "ws_no_elev", data_dir=no_elev_dir).load_manifest()
    with pytest.raises(McpToolError) as no_elev_exc:
        run_evaluate_rf_link(
            ws,
            no_elev_manifest,
            **_KIGALI_CLEAR_LINK,
            frequency_mhz=5800.0,
        )
    assert no_elev_exc.value.code == "unknown_dataset"

    # Empty elevation directory -> invalid_file
    empty_data_dir = write_elevation_data_bundle(
        tmp_path / "data_empty_elev", l_shaped_coverage_polygon
    )
    for tile in (empty_data_dir / "elevation" / "srtm").glob("*.hgt.zip"):
        tile.unlink()
    empty_manifest = Workspace(tmp_path / "ws_empty_elev", data_dir=empty_data_dir).load_manifest()
    monkeypatch.undo()
    with pytest.raises(McpToolError) as empty_exc:
        run_evaluate_rf_link(
            ws,
            empty_manifest,
            **_KIGALI_CLEAR_LINK,
            frequency_mhz=5800.0,
        )
    assert empty_exc.value.code == "invalid_file"

    # Zero artifacts written across all refusals
    assert ws.artifacts.list_summaries() == []


def test_evaluate_rf_link_missing_tile_never_contacts_nasa(
    tmp_path: Path,
):
    # Coverage polygon spans into adjacent tile S02E031 (lon 31.1), which is NOT in elevation/srtm.
    wide_poly = Polygon([(30.0, -2.0), (31.2, -2.0), (31.2, -1.6), (30.0, -1.6), (30.0, -2.0)])
    data_dir = write_elevation_data_bundle(tmp_path / "data", wide_poly)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    with pytest.raises(McpToolError) as exc_info:
        run_evaluate_rf_link(
            ws,
            manifest,
            **{**_KIGALI_CLEAR_LINK, "rx_lat": -1.95, "rx_lon": 31.10},
            frequency_mhz=5800.0,
        )
    assert exc_info.value.code == "out_of_coverage"
    assert str(tmp_path) not in str(exc_info.value)
    assert ws.artifacts.list_summaries() == []


def test_evaluate_rf_link_readonly_data_dir_parity(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    data_dir = write_elevation_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)

    for without_itur in (True, False):
        if without_itur:
            block_itur_optional_dep(monkeypatch)
        else:
            monkeypatch.undo()
            try:
                import itur  # noqa: F401
            except ImportError:
                continue

        for model, freq in (("itu_p526", 5800.0), ("p1812", 2400.0)):
            tag = f"{'noitur' if without_itur else 'itur'}_{model}"
            ws_rw = Workspace(tmp_path / f"ws_rw_{tag}", data_dir=data_dir)
            manifest_rw = ws_rw.load_manifest()
            rw_res = run_evaluate_rf_link(
                ws_rw,
                manifest_rw,
                **_KIGALI_CLEAR_LINK,
                frequency_mhz=freq,
                propagation_model=model,  # type: ignore[arg-type]
                polarization="V",
            )

            with readonly_tree(data_dir):
                ws_ro = Workspace(tmp_path / f"ws_ro_{tag}", data_dir=data_dir)
                manifest_ro = ws_ro.load_manifest()
                ro_res = run_evaluate_rf_link(
                    ws_ro,
                    manifest_ro,
                    **_KIGALI_CLEAR_LINK,
                    frequency_mhz=freq,
                    propagation_model=model,  # type: ignore[arg-type]
                    polarization="V",
                )

            assert ro_res == rw_res
            pd.testing.assert_frame_equal(
                ws_rw.artifacts.read_table(rw_res.profile.uri),
                ws_ro.artifacts.read_table(ro_res.profile.uri),
            )
            assert ws_rw.artifacts.read_script(rw_res.profile.uri) == ws_ro.artifacts.read_script(
                ro_res.profile.uri
            )
