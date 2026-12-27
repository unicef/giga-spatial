"""Tests for offline list_catalog and inspect_dataset tool logic (no mcp package needed)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyproj
import pytest
from shapely.geometry import LineString, Point, Polygon

from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.tools import run_inspect_dataset, run_list_catalog
from gigaspatial.mcp.workspace import Workspace
from tests.mcp.conftest import (
    PRIVATE_MARKERS,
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
    assert art.script_path is None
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
    aid = art.uri.rsplit("/", 1)[-1]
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
