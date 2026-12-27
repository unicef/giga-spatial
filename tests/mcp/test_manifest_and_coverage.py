"""Tests for read-only manifest loading and polygon coverage checks."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import MultiPolygon, Point, Polygon

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.manifest import (
    DataManifestStore,
    check_area_coverage,
    check_buffer_coverage,
    check_points_coverage,
)
from gigaspatial.mcp.paths import hash_path_in_store
from tests.mcp.conftest import write_coverage_geojson, write_manifest_json


def _make_bundle(tmp_path: Path, coverage_poly: Polygon) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    pop_file = data_dir / "population" / "worldpop.tif"
    pop_file.parent.mkdir(parents=True)
    pop_file.write_bytes(b"fake-tif-bytes-for-manifest-test")

    roads_dir = data_dir / "roads" / "network"
    roads_dir.mkdir(parents=True)
    (roads_dir / "nodes.parquet").write_bytes(b"nodes")
    (roads_dir / "edges.parquet").write_bytes(b"edges")

    cov_path = data_dir / "coverage" / "rwanda.geojson"
    write_coverage_geojson(cov_path, coverage_poly)

    store = LocalDataStore(base_path=data_dir)
    pop_sha = hash_path_in_store(store, "population/worldpop.tif")
    roads_sha = hash_path_in_store(store, "roads/network")

    write_manifest_json(
        data_dir,
        [
            {
                "dataset_id": "worldpop-rwa-2025-100m",
                "kind": "population",
                "title": "WorldPop Rwanda 2025 (100 m)",
                "licence": "CC-BY-4.0",
                "attribution": "WorldPop",
                "source_url": "https://example.org/worldpop",
                "path": "population/worldpop.tif",
                "sha256": pop_sha,
                "crs": "EPSG:4326",
                "unit": "people",
                "nodata": -99999.0,
                "year": 2025,
                "resolution_m": 100.0,
                "coverage_path": "coverage/rwanda.geojson",
                "coverage_label": "Rwanda",
            },
            {
                "dataset_id": "osm-rwa-roads",
                "kind": "roads",
                "title": "OSM Roads Rwanda",
                "licence": "ODbL-1.0",
                "attribution": "OpenStreetMap contributors",
                "source_url": "https://example.org/roads",
                "path": "roads/network",
                "sha256": roads_sha,
                "crs": "EPSG:4326",
                "coverage_path": "coverage/rwanda.geojson",
                "coverage_label": "Rwanda",
            },
        ],
    )
    return data_dir


def test_manifest_loads_on_read_only_data_dir_and_builds_catalog(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = _make_bundle(tmp_path, l_shaped_coverage_polygon)

    # Make the entire data_dir read-only (0o555 for dirs, 0o444 for files)
    all_paths = sorted(data_dir.rglob("*"), reverse=True) + [data_dir]
    try:
        for p in all_paths:
            os.chmod(p, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP if p.is_dir() else stat.S_IRUSR | stat.S_IRGRP)

        manifest = DataManifestStore.from_data_dir(data_dir, verify_checksums=True)
        catalog = manifest.to_catalog_result()
        assert len(catalog.datasets) == 2

        pop_only = manifest.to_catalog_result(kind="population")
        assert [d.dataset_id for d in pop_only.datasets] == ["worldpop-rwa-2025-100m"]
        entry = pop_only.datasets[0]
        assert entry.coverage == "Rwanda"
        assert entry.coverage_bbox == pytest.approx((30.0, -2.0, 30.4, -1.6))
        assert entry.unit == "people"
        # Internal file paths must not be exposed on CatalogEntry
        assert "path" not in entry.model_dump()
        assert "coverage_path" not in entry.model_dump()
    finally:
        # Restore write permissions for tmp_path cleanup
        for p in [data_dir] + sorted(data_dir.rglob("*")):
            os.chmod(p, 0o755 if p.is_dir() else 0o644)


def test_manifest_refuses_unknown_dataset_and_escaping_manifest_paths(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = _make_bundle(tmp_path, l_shaped_coverage_polygon)
    manifest = DataManifestStore.from_data_dir(data_dir)

    with pytest.raises(McpToolError) as exc_info:
        manifest.get("does-not-exist")
    assert exc_info.value.code == "unknown_dataset"

    # Manifest with escaping path is rejected
    bad_dir = tmp_path / "bad_data"
    write_coverage_geojson(bad_dir / "cov.geojson", l_shaped_coverage_polygon)
    write_manifest_json(
        bad_dir,
        [
            {
                "dataset_id": "escape",
                "kind": "boundary",
                "title": "Escape",
                "licence": "CC0",
                "attribution": "Test",
                "source_url": "https://example.org",
                "path": "../data/population/worldpop.tif",
                "sha256": "a" * 64,
                "crs": "EPSG:4326",
                "coverage_path": "cov.geojson",
                "coverage_label": "Rwanda",
            }
        ],
    )
    with pytest.raises(McpToolError) as exc_info:
        DataManifestStore.from_data_dir(bad_dir)
    assert exc_info.value.code == "invalid_file"
    assert str(tmp_path) not in str(exc_info.value)

    # Manifest with escaping symlink in coverage_path is rejected
    sym_dir = tmp_path / "sym_data"
    sym_dir.mkdir()
    (sym_dir / "boundary.geojson").write_text("{}", encoding="utf-8")
    outside_cov = tmp_path / "outside_cov.geojson"
    write_coverage_geojson(outside_cov, l_shaped_coverage_polygon)
    (sym_dir / "cov_link.geojson").symlink_to(outside_cov)
    write_manifest_json(
        sym_dir,
        [
            {
                "dataset_id": "sym-escape",
                "kind": "boundary",
                "title": "Sym Escape",
                "licence": "CC0",
                "attribution": "Test",
                "source_url": "https://example.org",
                "path": "boundary.geojson",
                "sha256": "a" * 64,
                "crs": "EPSG:4326",
                "coverage_path": "cov_link.geojson",
                "coverage_label": "Rwanda",
            }
        ],
    )
    with pytest.raises(McpToolError) as exc_info:
        DataManifestStore.from_data_dir(sym_dir)
    assert exc_info.value.code == "invalid_file"
    assert str(tmp_path) not in str(exc_info.value)


def test_manifest_checksum_verification_detects_tampering(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = _make_bundle(tmp_path, l_shaped_coverage_polygon)
    (data_dir / "population" / "worldpop.tif").write_bytes(b"tampered")

    with pytest.raises(McpToolError) as exc_info:
        DataManifestStore.from_data_dir(data_dir, verify_checksums=True)
    assert exc_info.value.code == "invalid_file"
    assert "Checksum" in str(exc_info.value)


def test_polygon_coverage_refuses_point_and_area_inside_bbox_but_outside_polygon(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    """Coverage check must use the polygon, never the bounding box."""
    data_dir = _make_bundle(tmp_path, l_shaped_coverage_polygon)
    manifest = DataManifestStore.from_data_dir(data_dir)
    pop = manifest.get("worldpop-rwa-2025-100m")
    labels = manifest.coverage_labels_for_kind("population")

    # Point inside bbox (30.0..30.4, -2.0..-1.6) but in the missing upper-right cutout!
    cutout_point = Point(30.3, -1.7)
    inside_point = Point(30.1, -1.9)
    points_gdf = gpd.GeoDataFrame(
        {"school_name": ["SECRET_INSIDE_SCHOOL", "SECRET_OUTSIDE_SCHOOL"]},
        geometry=[inside_point, cutout_point],
        crs="EPSG:4326",
    )

    with pytest.raises(McpToolError) as exc_info:
        check_points_coverage(points_gdf, pop, available_labels=labels)
    assert exc_info.value.code == "out_of_coverage"
    msg = str(exc_info.value)
    assert "1 point" in msg
    assert "Rwanda" in msg
    # Must NEVER reveal which school or its coordinates
    assert "SECRET_OUTSIDE_SCHOOL" not in msg
    assert "SECRET_INSIDE_SCHOOL" not in msg
    assert "30.3" not in msg
    assert "-1.7" not in msg

    # Area inside bbox but overlapping the cutout is refused
    cutout_area = Polygon([(30.25, -1.75), (30.35, -1.75), (30.35, -1.65), (30.25, -1.65)])
    with pytest.raises(McpToolError) as exc_info:
        check_area_coverage(cutout_area, pop, available_labels=labels)
    assert exc_info.value.code == "out_of_coverage"
    assert "Rwanda, the only place with population data here" in str(exc_info.value)
    assert "list_catalog" in str(exc_info.value)

    # Area strictly inside polygon passes
    inside_area = Polygon([(30.05, -1.95), (30.15, -1.95), (30.15, -1.85), (30.05, -1.85)])
    check_area_coverage(inside_area, pop, available_labels=labels)

    # Partially overlapping area (straddling border) is refused
    partial_area = Polygon([(30.15, -1.9), (30.3, -1.9), (30.3, -1.7), (30.15, -1.7)])
    with pytest.raises(McpToolError) as exc_info:
        check_area_coverage(partial_area, pop, available_labels=labels)
    assert exc_info.value.code == "out_of_coverage"

    # MultiPolygon with one part inside and one part outside is refused
    mixed_multi = MultiPolygon([inside_area, cutout_area])
    with pytest.raises(McpToolError) as exc_info:
        check_area_coverage(mixed_multi, pop, available_labels=labels)
    assert exc_info.value.code == "out_of_coverage"

    # Points strictly inside polygon (with a null geometry row skipped) pass
    ok_points = gpd.GeoDataFrame(
        {"school_name": ["A", "B"]},
        geometry=[inside_point, None],
        crs="EPSG:4326",
    )
    check_points_coverage(ok_points, pop, available_labels=labels)


def test_buffer_crosses_coverage_warns_with_affected_count(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = _make_bundle(tmp_path, l_shaped_coverage_polygon)
    manifest = DataManifestStore.from_data_dir(data_dir)
    pop = manifest.get("worldpop-rwa-2025-100m")

    # Point 1: deep inside polygon (at least 10 km from edge)
    # Point 2: ~100 m inside the west border (x=30.001) -> 5 km buffer crosses out
    pts = gpd.GeoDataFrame(
        {"id": ["deep", "edge"]},
        geometry=[Point(30.1, -1.9), Point(30.001, -1.9)],
        crs="EPSG:4326",
    )
    # Both points themselves are inside coverage
    check_points_coverage(pts, pop)

    warning = check_buffer_coverage(pts, radius_m=5_000.0, dataset=pop)
    assert warning is not None
    assert warning.code == "buffer_crosses_coverage"
    assert "1" in warning.message

    # Tiny radius stays completely inside -> no warning
    assert check_buffer_coverage(pts, radius_m=50.0, dataset=pop) is None


def test_select_covering_dataset_for_points_prefers_finest_and_refuses_partial_coverage(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    from tests.mcp.conftest import write_h3_data_bundle

    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    manifest = DataManifestStore.from_data_dir(data_dir)

    inside_pts = gpd.GeoDataFrame(
        {"school_id": ["S1", "S2"]},
        geometry=[Point(30.08, -1.90), Point(30.12, -1.88)],
        crs="EPSG:4326",
    )

    # Population prefers finest covering resolution (100 m over 1 km)
    pop_ds = manifest.select_covering_dataset_for_points(
        "population",
        inside_pts,
        prefer_finest=True,
    )
    assert pop_ds.dataset_id == "worldpop-rwa-2025-100m"

    # Buildings selects the covering buildings dataset
    bld_ds = manifest.select_covering_dataset_for_points("buildings", inside_pts)
    assert bld_ds.dataset_id == "vida-rwa-buildings"

    # Missing kind raises unknown_dataset
    with pytest.raises(McpToolError) as exc_info:
        manifest.select_covering_dataset_for_points("elevation", inside_pts)
    assert exc_info.value.code == "unknown_dataset"

    # Partial coverage (1 inside, 2 in the L-shape cutout) refuses with count only
    mixed_pts = gpd.GeoDataFrame(
        {"school_id": ["MARKER_OK", "MARKER_OUT_1", "MARKER_OUT_2"]},
        geometry=[Point(30.08, -1.90), Point(30.30, -1.70), Point(30.35, -1.65)],
        crs="EPSG:4326",
    )
    with pytest.raises(McpToolError) as exc_info:
        manifest.select_covering_dataset_for_points(
            "population",
            mixed_pts,
            prefer_finest=True,
        )
    assert exc_info.value.code == "out_of_coverage"
    err_text = str(exc_info.value)
    assert "2 points" in err_text
    assert "Rwanda" in err_text
    assert "MARKER_OUT_1" not in err_text
    assert "MARKER_OUT_2" not in err_text
    assert "30.3" not in err_text
