"""Shared offline fixtures for gigaspatial.mcp tests."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import stat
from collections.abc import Iterator
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.mcp.paths import hash_path_in_store

PRIVATE_MARKERS: tuple[str, ...] = (
    "MARKER_ID_",
    "MARKER_NAME_",
    "MARKER_RARE",
    "MARKER_LONG_",
    "10111",
    "20222",
    "30333",
    "40444",
    "50555",
    "60666",
)


def write_private_marker_csv(
    path: Path,
    *,
    include_long_column: bool = False,
) -> tuple[Path, str | None]:
    """Write an even-row private CSV with marker values (median does not equal any row)."""
    data: dict[str, list] = {
        "facility_id": [f"MARKER_ID_{i}" for i in range(6)],
        "facility_name": [f"MARKER_NAME_{i}" for i in range(6)],
        "tier": ["public", "public", "public", "public", "public", "MARKER_RARE"],
        "budget": [10111, 20222, 30333, 40444, 50555, 60666],
        "latitude": [-1.912, -1.923, -1.934, -1.945, -1.956, -1.967],
        "longitude": [30.012, 30.023, 30.034, 30.045, 30.056, 30.067],
    }
    long_col: str | None = None
    if include_long_column:
        long_col = "x_" + "MARKER_LONG_" * 6
        data[long_col] = [1, 2, 3, 4, 5, 6]
    pd.DataFrame(data).to_csv(path, index=False)
    return path, long_col


@contextlib.contextmanager
def readonly_tree(root: Path) -> Iterator[Path]:
    """Temporarily chmod a directory tree read-only (0o555 dirs, 0o444 files)."""
    all_paths = sorted(root.rglob("*"), reverse=True) + [root]
    try:
        for item in all_paths:
            mode = (
                stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP
                if item.is_dir()
                else stat.S_IRUSR | stat.S_IRGRP
            )
            os.chmod(item, mode)
        yield root
    finally:
        for item in [root] + sorted(root.rglob("*")):
            os.chmod(item, 0o755 if item.is_dir() else 0o644)


def install_external_socket_blocker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block external socket creation and DNS resolution while allowing asyncio self-pipes."""
    orig_socket = socket.socket

    class _LocalOnlySocket(orig_socket):
        def __init__(self, family=-1, type=-1, proto=-1, fileno=None):
            af_unix = getattr(socket, "AF_UNIX", None)
            if af_unix is not None and family == af_unix and fileno is not None:
                super().__init__(family, type, proto, fileno)
                return
            raise OSError("Network access is blocked in offline MCP tests")

        def connect(self, *args, **kwargs):
            raise OSError("Network access is blocked in offline MCP tests")

        def connect_ex(self, *args, **kwargs):
            raise OSError("Network access is blocked in offline MCP tests")

        def sendto(self, *args, **kwargs):
            raise OSError("Network access is blocked in offline MCP tests")

    def _blocked(*args, **kwargs):
        raise OSError("Network access is blocked in offline MCP tests")

    monkeypatch.setattr(socket, "socket", _LocalOnlySocket)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
    monkeypatch.setattr(socket, "gethostbyname", _blocked)
    monkeypatch.setattr(socket, "gethostbyname_ex", _blocked)
    monkeypatch.setattr(socket, "gethostbyaddr", _blocked)


@pytest.fixture(autouse=True)
def block_external_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block all external socket creation and DNS resolution across MCP tests."""
    install_external_socket_blocker(monkeypatch)


@pytest.fixture
def l_shaped_coverage_polygon() -> Polygon:
    """Non-convex L-shaped polygon in WGS84 whose bbox contains outside space.

    The bounding box is (30.0, -2.0, 30.4, -1.6), while the upper-right
    quadrant (30.2..30.4, -1.8..-1.6) lies inside the bbox but outside
    the polygon.
    """
    return Polygon(
        [
            (30.0, -2.0),
            (30.4, -2.0),
            (30.4, -1.8),
            (30.2, -1.8),
            (30.2, -1.6),
            (30.0, -1.6),
            (30.0, -2.0),
        ]
    )


def write_coverage_geojson(path: Path, polygon: Polygon) -> None:
    """Write a WGS84 GeoJSON coverage polygon."""
    gdf = gpd.GeoDataFrame({"name": ["coverage"]}, geometry=[polygon], crs="EPSG:4326")
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GeoJSON")


def write_manifest_json(data_dir: Path, datasets: list[dict]) -> Path:
    """Write a manifest.json file under data_dir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"schema_version": "1", "datasets": datasets}, indent=2),
        encoding="utf-8",
    )
    return manifest_path


def write_sample_data_bundle(data_dir: Path, coverage_poly: Polygon) -> Path:
    """Write a small offline data bundle with boundary and population entries."""
    data_dir.mkdir(parents=True, exist_ok=True)
    boundary_path = data_dir / "boundaries" / "rwanda.geojson"
    write_coverage_geojson(boundary_path, coverage_poly)

    pop_path = data_dir / "population" / "worldpop.tif"
    pop_path.parent.mkdir(parents=True, exist_ok=True)
    pop_path.write_bytes(b"offline-worldpop-fixture-bytes")

    cov_path = data_dir / "coverage" / "rwanda.geojson"
    write_coverage_geojson(cov_path, coverage_poly)

    store = LocalDataStore(base_path=data_dir)
    boundary_sha = hash_path_in_store(store, "boundaries/rwanda.geojson")
    pop_sha = hash_path_in_store(store, "population/worldpop.tif")

    write_manifest_json(
        data_dir,
        [
            {
                "dataset_id": "geoboundaries-rwa-adm0",
                "kind": "boundary",
                "title": "Rwanda administrative boundary (ADM0)",
                "licence": "CC-BY-4.0",
                "attribution": "geoBoundaries",
                "source_url": "https://www.geoboundaries.org/",
                "path": "boundaries/rwanda.geojson",
                "sha256": boundary_sha,
                "crs": "EPSG:4326",
                "year": 2024,
                "coverage_path": "coverage/rwanda.geojson",
                "coverage_label": "Rwanda",
            },
            {
                "dataset_id": "worldpop-rwa-2025-100m",
                "kind": "population",
                "title": "WorldPop Rwanda 2025 (100 m)",
                "licence": "CC-BY-4.0",
                "attribution": "WorldPop",
                "source_url": "https://www.worldpop.org/",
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
        ],
    )
    return data_dir
