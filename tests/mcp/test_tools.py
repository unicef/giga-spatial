"""Tests for offline list_catalog, inspect_dataset, build_h3_view, and enrich_points tool logic (no mcp package needed)."""

from __future__ import annotations

import json
import math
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
    run_build_h3_view,
    run_enrich_points,
    run_inspect_dataset,
    run_list_catalog,
)
from gigaspatial.mcp.workspace import Workspace
from gigaspatial.processing.geodesy import haversine
from tests.mcp.conftest import (
    PRIVATE_MARKERS,
    SECTOR_BOUNDARY_POLYGON,
    readonly_tree,
    write_h3_data_bundle,
    write_manifest_json,
    write_private_marker_csv,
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


@pytest.mark.parametrize("buildings_encoding", ["WKB", "geoarrow"])
def test_build_h3_view_buildings_and_read_only_data_dir_parity(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    buildings_encoding: str,
):
    data_dir = write_h3_data_bundle(
        tmp_path / "data",
        l_shaped_coverage_polygon,
        buildings_encoding=buildings_encoding,  # type: ignore[arg-type]
    )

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

    bld_gdf = gpd.read_parquet(data_dir / "buildings" / "rwa_centroids.parquet")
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


@pytest.mark.parametrize("buildings_encoding", ["WKB", "geoarrow"])
def test_enrich_points_read_only_data_dir_parity(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    buildings_encoding: str,
):
    data_dir = write_h3_data_bundle(
        tmp_path / "data",
        l_shaped_coverage_polygon,
        buildings_encoding=buildings_encoding,  # type: ignore[arg-type]
    )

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
