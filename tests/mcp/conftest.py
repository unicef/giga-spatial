"""Shared offline fixtures for gigaspatial.mcp tests."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Polygon


@pytest.fixture(autouse=True)
def block_external_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block all socket creation and DNS resolution across MCP tests."""

    def _blocked(*args, **kwargs):
        raise OSError("Network access is blocked in offline MCP tests")

    monkeypatch.setattr(socket, "socket", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)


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
