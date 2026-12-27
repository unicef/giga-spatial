"""Tests for ``.npz`` building centroids: file checks, clipping, and agreement with map_points()."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

from gigaspatial import H3ViewGenerator, PoiViewGenerator
from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.mcp.centroids import (
    clip_to_bounds,
    count_buildings,
    load_centroid_coords,
    nearest_building_distances,
)
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.fetch import FetchError, fetch_datasets
from gigaspatial.mcp.paths import hash_path_in_store
from gigaspatial.mcp.tools import (
    run_build_h3_view,
    run_enrich_points,
    run_inspect_dataset,
)
from gigaspatial.mcp.workspace import Workspace
from gigaspatial.processing.geodesy import haversine
from tests.mcp.conftest import (
    SECTOR_BOUNDARY_POLYGON,
    read_centroids,
    run_exported_script,
    write_h3_data_bundle,
)

NPZ_REL = "buildings/rwa_centroids.npz"
VALID = np.array([[30.10, -1.90], [30.12, -1.88]])


def _zones(polygons: dict[str, Polygon]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"zone_id": list(polygons)}, geometry=list(polygons.values()), crs="EPSG:4326"
    )


def _update_buildings_entry(data_dir: Path, rel_path: str) -> None:
    """Point the buildings entry at ``rel_path`` with a fresh checksum."""
    manifest_path = data_dir / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next(e for e in payload["datasets"] if e["kind"] == "buildings")
    entry["path"] = rel_path
    entry["sha256"] = hash_path_in_store(LocalDataStore(base_path=data_dir), rel_path)
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")


def _npz_workspace(tmp_path: Path, coverage: Polygon, coords: np.ndarray) -> Workspace:
    data_dir = write_h3_data_bundle(tmp_path / "data", coverage)
    np.savez_compressed(data_dir / NPZ_REL, coords=coords)
    _update_buildings_entry(data_dir, NPZ_REL)
    return Workspace(tmp_path / "ws", data_dir=data_dir)


def _write_truncated(path: Path) -> None:
    np.savez_compressed(path, coords=np.random.default_rng(0).uniform(-1, 1, (500, 2)))
    path.write_bytes(path.read_bytes()[:2000])


def _write_plain_npy(path: Path) -> None:
    with path.open("wb") as stream:
        np.save(stream, VALID)


def _saves(**arrays: Any) -> Callable[[Path], None]:
    return lambda path: np.savez(path, **arrays)


@pytest.mark.parametrize(
    ("write_file", "problem"),
    [
        (_saves(coords=np.array([[{"a": 1}, 2]], dtype=object)), "could not be read"),
        (_write_truncated, "could not be read"),
        (lambda path: path.write_bytes(b"not a zip"), "could not be read"),
        (_write_plain_npy, "is not an .npz archive"),
        (_saves(points=VALID), "has no 'coords' array"),
        (_saves(coords=VALID[:, 0]), "do not have shape"),
        (_saves(coords=np.zeros((4, 3))), "do not have shape"),
        (_saves(coords=np.array([[30, -2]])), "are not float32 or float64"),
        (_saves(coords=np.array([["30.1", "-1.9"]])), "are not float32 or float64"),
        (_saves(coords=np.empty((0, 2))), "are empty"),
        (_saves(coords=np.array([[30.1, np.nan]])), "contain non-finite"),
        (_saves(coords=np.array([[30.1, np.inf]])), "contain non-finite"),
        (_saves(coords=np.array([[-1.9, 130.1]])), "fall outside WGS84"),
    ],
    ids=[
        "pickled_objects",
        "truncated",
        "not_a_zip",
        "npy_not_npz",
        "wrong_key",
        "one_dimension",
        "three_columns",
        "integers",
        "strings",
        "empty",
        "nan",
        "inf",
        "out_of_range",
    ],
)
def test_bad_centroid_files_raise_invalid_file_without_paths(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    write_file: Callable[[Path], None],
    problem: str,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    write_file(data_dir / NPZ_REL)
    _update_buildings_entry(data_dir, NPZ_REL)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)

    with pytest.raises(McpToolError, match=problem) as excinfo:
        run_build_h3_view(
            ws,
            ws.load_manifest(),
            area="geoboundaries-rwa-sector",
            h3_resolution=7,
            metrics=["building_count"],
        )
    assert excinfo.value.code == "invalid_file"
    assert str(tmp_path) not in str(excinfo.value)
    assert not [p for p in (ws.root / "artifacts").iterdir() if not p.name.startswith(".")]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_load_centroid_coords_accepts_both_float_types_and_returns_float64(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    dtype: type,
):
    ws = _npz_workspace(tmp_path, l_shaped_coverage_polygon, VALID.astype(dtype))
    manifest = ws.load_manifest()
    coords = load_centroid_coords(manifest, manifest.get("vida-rwa-buildings"))
    assert coords.dtype == np.float64
    np.testing.assert_array_equal(coords, VALID.astype(dtype).astype(np.float64))


def test_clip_to_bounds_keeps_centroids_on_the_edge():
    coords = np.array([[0.0, 0.0], [1.0, 1.0], [0.5, 1.0], [1.0000001, 0.5], [0.5, -0.1]])
    np.testing.assert_array_equal(clip_to_bounds(coords, (0.0, 0.0, 1.0, 1.0)), coords[:3])


def test_count_buildings_matches_unclipped_counts_and_fills_zero():
    rng = np.random.default_rng(1)
    coords = np.vstack([rng.uniform(-5, 5, (5000, 2)), [[0.0, 0.5], [2.0, 1.0]]])
    zones = _zones({"west": box(0, 0, 1, 1), "east": box(1, 0, 2, 1), "tiny": box(3, 3, 3.0001, 3.0001)})

    counts = count_buildings(coords, [zones])

    x, y = coords[:, 0], coords[:, 1]
    assert counts["west"] == ((x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)).sum()
    assert counts["east"] == ((x >= 1) & (x <= 2) & (y >= 0) & (y <= 1)).sum()
    assert counts["tiny"] == 0
    assert counts.dtype == np.int64

    # No centroid near the zones at all
    assert count_buildings(np.array([[50.0, 50.0]]), [zones]).tolist() == [0, 0, 0]


def test_nearest_building_distances_keep_point_order_and_reach_far_centroids():
    points = gpd.GeoSeries.from_xy([30.2, 30.0, 30.1], [-1.9, -1.9, -1.9], crs="EPSG:4326")
    coords = np.array([[30.0, -1.9], [35.0, 2.0]])
    expected = [haversine(-1.9, lon, -1.9, 30.0) for lon in (30.2, 30.0, 30.1)]
    assert nearest_building_distances(coords, points).tolist() == pytest.approx(expected, abs=1e-6)

    far = nearest_building_distances(np.array([[35.0, 2.0]]), points.iloc[:1])
    assert far[0] == pytest.approx(haversine(-1.9, 30.2, 2.0, 35.0))
    assert far[0] > 500_000


def test_tools_match_library_methods_exactly(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    """Column names, types, and values equal map_points() and map_nearest_points()."""
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()
    buildings = read_centroids(data_dir / NPZ_REL)

    view = run_build_h3_view(
        ws,
        manifest,
        area="geoboundaries-rwa-sector",
        h3_resolution=8,
        metrics=["building_count"],
    )
    cells = H3ViewGenerator(SECTOR_BOUNDARY_POLYGON, resolution=8)
    cells.map_points(buildings, output_column="building_count")
    table = ws.artifacts.read_table(view.artifact.uri)
    assert list(table.columns) == ["zone_id", "building_count"]
    assert table["building_count"].dtype == np.int64
    pd.testing.assert_frame_equal(
        table, cells.view[["zone_id", "building_count"]], check_exact=True
    )

    # The user's own nearest_building_id is kept, and a missing point stays missing
    pd.DataFrame(
        {
            "nearest_building_id": ["mine_0", "mine_1", "mine_2"],
            "latitude": [-1.90, None, -1.94],
            "longitude": [30.05, 30.10, 30.14],
        }
    ).to_csv(ws.root / "inputs" / "sites.csv", index=False)
    points = run_inspect_dataset(ws, file_name="sites.csv").artifact.uri
    once = run_enrich_points(ws, manifest, points=points, metrics=["nearest_building"])
    # Enriching again replaces the column
    twice = run_enrich_points(
        ws, manifest, points=once.artifact.uri, metrics=["nearest_building"]
    )
    enriched = ws.artifacts.read_table(twice.artifact.uri)
    assert list(enriched.columns) == [
        "nearest_building_id",
        "latitude",
        "longitude",
        "geometry",
        "nearest_building_distance",
    ]
    assert enriched["nearest_building_id"].tolist() == ["mine_0", "mine_1", "mine_2"]
    pois = PoiViewGenerator(enriched.iloc[[0, 2]][["geometry"]].reset_index(drop=True))
    pois.map_nearest_points(buildings, output_prefix="nearest_building")
    distances = enriched["nearest_building_distance"]
    assert np.isnan(distances[1])
    assert distances[[0, 2]].tolist() == pois.view["nearest_building_distance"].tolist()


def test_centroid_on_area_edge_is_counted_by_tool_and_script(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    """The engine counts a centroid on the boundary; the script must do the same."""
    west, south, east, north = SECTOR_BOUNDARY_POLYGON.bounds
    coords = np.array([[west, (south + north) / 2], [(west + east) / 2, (south + north) / 2]])
    ws = _npz_workspace(tmp_path, l_shaped_coverage_polygon, coords)
    res = run_build_h3_view(
        ws,
        ws.load_manifest(),
        area="geoboundaries-rwa-sector",
        h3_resolution=7,
        metrics=["building_count"],
    )
    assert res.totals[0].in_area == 2.0

    script_text = ws.artifacts.read_script(res.artifact.uri)
    assert script_text is not None
    assert "allow_pickle=False" in script_text
    assert "read_dataset(BUILDINGS_FILE" not in script_text
    proc = run_exported_script(
        ws.root / res.artifact.script_path, cwd=ws.root, site_dir=tmp_path / "site"
    )
    assert "Buildings in the area: 2" in proc.stdout
    pd.testing.assert_frame_equal(
        pd.read_parquet(ws.root / "h3_view.parquet"),
        ws.artifacts.read_table(res.artifact.uri),
    )


def test_parquet_buildings_fail_at_startup_with_npz_hint(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    old_rel = "buildings/rwa_centroids.parquet"
    read_centroids(data_dir / NPZ_REL).to_parquet(data_dir / old_rel)
    _update_buildings_entry(data_dir, old_rel)
    before = (data_dir / "manifest.json").read_bytes()

    with pytest.raises(McpToolError, match=r"buildings are an \.npz file in EPSG:4326"):
        Workspace(tmp_path / "ws", data_dir=data_dir).load_manifest()
    with pytest.raises(FetchError, match="remove its entry from manifest.json"):
        fetch_datasets("RWA", ["buildings"], data_dir)
    assert (data_dir / "manifest.json").read_bytes() == before


def test_identical_coordinates_write_identical_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The manifest checksum and artifact IDs depend on the .npz bytes, not on the clock."""
    np.savez_compressed(tmp_path / "a.npz", coords=VALID)
    monkeypatch.setattr("time.time", lambda: 2_000_000_000.0)
    np.savez_compressed(tmp_path / "b.npz", coords=VALID)
    assert (tmp_path / "a.npz").read_bytes() == (tmp_path / "b.npz").read_bytes()
