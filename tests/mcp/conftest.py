"""Shared offline fixtures for gigaspatial.mcp tests."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import types
from collections.abc import Iterator
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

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
def block_external_sockets(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Block all external socket creation and DNS resolution across offline MCP tests."""
    if request.node.get_closest_marker("live") is not None:
        return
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


SECTOR_BOUNDARY_POLYGON = Polygon(
    [
        (30.04, -1.96),
        (30.16, -1.96),
        (30.16, -1.84),
        (30.04, -1.84),
        (30.04, -1.96),
    ]
)

SUBPROCESS_SOCKET_BLOCKER = """\
import socket as _socket

_orig_socket = _socket.socket

class _LocalOnlySocket(_orig_socket):
    def __init__(self, family=-1, type=-1, proto=-1, fileno=None):
        af_unix = getattr(_socket, "AF_UNIX", None)
        if af_unix is not None and family == af_unix and fileno is not None:
            super().__init__(family, type, proto, fileno)
            return
        raise OSError("External network access is blocked in offline MCP subprocess test")

    def connect(self, *args, **kwargs):
        raise OSError("External network access is blocked in offline MCP subprocess test")

    def connect_ex(self, *args, **kwargs):
        raise OSError("External network access is blocked in offline MCP subprocess test")

    def sendto(self, *args, **kwargs):
        raise OSError("External network access is blocked in offline MCP subprocess test")

def _blocked(*args, **kwargs):
    raise OSError("External network access is blocked in offline MCP subprocess test")

_socket.socket = _LocalOnlySocket
_socket.create_connection = _blocked
_socket.getaddrinfo = _blocked
_socket.gethostbyname = _blocked
_socket.gethostbyname_ex = _blocked
_socket.gethostbyaddr = _blocked
"""


KIGALI_ROADS_FIXTURE = Path(__file__).resolve().parents[1] / "data" / "mcp" / "kigali_roads"
KIGALI_SRTM_FIXTURE = Path(__file__).resolve().parents[1] / "data" / "mcp" / "kigali_srtm"
SRTM_LPDAAC_ATTRIBUTION = (
    "NASA JPL (2013). NASA Shuttle Radar Topography Mission Global 1 arc second "
    "[Data set]. NASA EOSDIS LP DAAC. https://doi.org/10.5067/MEaSUREs/SRTM/SRTMGL1.003"
)

SUBPROCESS_ITUR_BLOCKER = """\
import sys as _sys


class _BlockedIturFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "itur":
            raise ModuleNotFoundError(
                f"Optional RF dependency {fullname!r} is blocked in offline MCP test"
            )
        return None


for _mod_name in list(_sys.modules):
    if _mod_name.split(".")[0] == "itur":
        _sys.modules[_mod_name] = None
_sys.meta_path.insert(0, _BlockedIturFinder())
"""

SUBPROCESS_ROADS_DEPS_BLOCKER = """\
import sys as _sys


class _BlockedRoadsDepsFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("osmnx", "osmium"):
            raise ModuleNotFoundError(
                f"Optional roads dependency {fullname!r} is blocked in offline MCP test"
            )
        return None


for _mod_name in list(_sys.modules):
    if _mod_name.split(".")[0] in ("osmnx", "osmium"):
        _sys.modules[_mod_name] = None
_sys.meta_path.insert(0, _BlockedRoadsDepsFinder())
"""


def _block_optional_modules(
    monkeypatch: pytest.MonkeyPatch,
    roots: tuple[str, ...],
    label: str,
) -> None:
    """Block importing optional dependency root packages in-process."""

    class _BlockedDepsFinder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in roots:
                raise ModuleNotFoundError(
                    f"Optional {label} dependency {fullname!r} is blocked in offline MCP test"
                )
            return None

    for mod_name in list(sys.modules):
        if mod_name.split(".")[0] in roots:
            monkeypatch.setitem(sys.modules, mod_name, None)
    for root in roots:
        monkeypatch.setitem(sys.modules, root, None)
    monkeypatch.setattr(sys, "meta_path", [_BlockedDepsFinder(), *sys.meta_path])


def block_itur_optional_dep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block importing optional RF atmospheric dependency ``itur`` in-process."""
    _block_optional_modules(monkeypatch, ("itur",), "RF")


def block_roads_optional_deps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block importing optional roads dependencies (osmnx, osmium) in-process."""
    _block_optional_modules(monkeypatch, ("osmnx", "osmium"), "roads")


def install_fake_itur(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a deterministic offline ``itur`` stub so with-itur paths run without the rf extra."""
    for mod_name in list(sys.modules):
        if mod_name.split(".")[0] == "itur":
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    itu453 = types.ModuleType("itur.models.itu453")
    itu453.DN65 = lambda lat, lon, p: -200.0  # type: ignore[attr-defined]
    itu453.DN1 = lambda lat, lon, p: -40.0  # type: ignore[attr-defined]

    itu676 = types.ModuleType("itur.models.itu676")
    itu676.gaseous_attenuation_terrestrial_path = (  # type: ignore[attr-defined]
        lambda d_km, f_ghz, el, rho, press, temp, mode: 0.05 * float(d_km)
    )

    itu837 = types.ModuleType("itur.models.itu837")
    itu837.rainfall_rate = lambda lat, lon, p: 45.0  # type: ignore[attr-defined]

    models_pkg = types.ModuleType("itur.models")
    models_pkg.itu453 = itu453  # type: ignore[attr-defined]
    models_pkg.itu676 = itu676  # type: ignore[attr-defined]
    models_pkg.itu837 = itu837  # type: ignore[attr-defined]

    itur_pkg = types.ModuleType("itur")
    itur_pkg.__version__ = "0.4.0-stub"  # type: ignore[attr-defined]
    itur_pkg.models = models_pkg  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "itur", itur_pkg)
    monkeypatch.setitem(sys.modules, "itur.models", models_pkg)
    monkeypatch.setitem(sys.modules, "itur.models.itu453", itu453)
    monkeypatch.setitem(sys.modules, "itur.models.itu676", itu676)
    monkeypatch.setitem(sys.modules, "itur.models.itu837", itu837)


def _copy_roads_fixture_entry(
    data_dir: Path,
    store: LocalDataStore,
    *,
    roads_source: Path = KIGALI_ROADS_FIXTURE,
    dataset_id: str = "osm-rwa-kigali-roads",
    coverage_path: str = "coverage/rwanda.geojson",
    coverage_label: str = "Rwanda",
) -> dict:
    """Copy a saved SpatialNetwork directory into data_dir and return its manifest entry."""
    roads_dst = data_dir / "roads" / "kigali"
    roads_dst.parent.mkdir(parents=True, exist_ok=True)
    if roads_dst.exists():
        shutil.rmtree(roads_dst)
    roads_dst.mkdir(parents=True, exist_ok=True)
    for filename in ("nodes.parquet", "edges.parquet", "network.json"):
        shutil.copy2(roads_source / filename, roads_dst / filename)
    return {
        "dataset_id": dataset_id,
        "kind": "roads",
        "title": "OpenStreetMap Central Kigali Road Network (2026-10-26)",
        "licence": "ODbL-1.0",
        "attribution": "Map data (c) OpenStreetMap contributors (ODbL 1.0), extract 2026-10-26",
        "source_url": "https://download.geofabrik.de/africa/rwanda.html",
        "path": "roads/kigali",
        "sha256": hash_path_in_store(store, "roads/kigali"),
        "crs": "EPSG:4326",
        "year": 2026,
        "coverage_path": coverage_path,
        "coverage_label": coverage_label,
    }


def _copy_elevation_fixture_entry(
    data_dir: Path,
    store: LocalDataStore,
    *,
    srtm_source: Path = KIGALI_SRTM_FIXTURE,
    dataset_id: str = "nasa-srtm-rwa-30m",
    coverage_path: str = "coverage/rwanda.geojson",
    coverage_label: str = "Rwanda",
) -> dict:
    """Copy a directory of SRTM .hgt.zip tiles into data_dir and return its manifest entry."""
    elev_dst = data_dir / "elevation" / "srtm"
    elev_dst.parent.mkdir(parents=True, exist_ok=True)
    if elev_dst.exists():
        shutil.rmtree(elev_dst)
    elev_dst.mkdir(parents=True, exist_ok=True)
    for tile in sorted(srtm_source.glob("*.hgt.zip")):
        shutil.copy2(tile, elev_dst / tile.name)
    return {
        "dataset_id": dataset_id,
        "kind": "elevation",
        "title": "NASA SRTM Global 1 arc-second (30 m), Central Kigali",
        "licence": "Public Domain (NASA EOSDIS LP DAAC)",
        "attribution": SRTM_LPDAAC_ATTRIBUTION,
        "source_url": "https://doi.org/10.5067/MEaSUREs/SRTM/SRTMGL1.003",
        "path": "elevation/srtm",
        "sha256": hash_path_in_store(store, "elevation/srtm"),
        "crs": "EPSG:4326",
        "unit": "m",
        "nodata": -32768.0,
        "year": 2013,
        "resolution_m": 30.0,
        "coverage_path": coverage_path,
        "coverage_label": coverage_label,
    }


def write_elevation_data_bundle(
    data_dir: Path,
    coverage_poly: Polygon,
    *,
    srtm_source: Path = KIGALI_SRTM_FIXTURE,
) -> Path:
    """Write a small offline data bundle containing the Kigali SRTM elevation fixture."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cov_path = data_dir / "coverage" / "rwanda.geojson"
    write_coverage_geojson(cov_path, coverage_poly)
    store = LocalDataStore(base_path=data_dir)
    entry = _copy_elevation_fixture_entry(data_dir, store, srtm_source=srtm_source)
    write_manifest_json(data_dir, [entry])
    return data_dir


def write_roads_data_bundle(
    data_dir: Path,
    coverage_poly: Polygon,
    *,
    roads_source: Path = KIGALI_ROADS_FIXTURE,
) -> Path:
    """Write a small offline data bundle containing the Kigali road network."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cov_path = data_dir / "coverage" / "rwanda.geojson"
    write_coverage_geojson(cov_path, coverage_poly)
    store = LocalDataStore(base_path=data_dir)
    entry = _copy_roads_fixture_entry(data_dir, store, roads_source=roads_source)
    write_manifest_json(data_dir, [entry])
    return data_dir


def read_centroids(path: Path) -> gpd.GeoDataFrame:
    """Read an ``.npz`` centroid file as WGS84 points."""
    with np.load(path, allow_pickle=False) as archive:
        coords = archive["coords"]
    return gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(coords[:, 0], coords[:, 1]), crs="EPSG:4326"
    )


def write_h3_data_bundle(
    data_dir: Path,
    coverage_poly: Polygon,
    *,
    boundary_poly: Polygon = SECTOR_BOUNDARY_POLYGON,
    include_1km: bool = True,
    include_100m: bool = True,
    include_buildings: bool = True,
    include_roads: bool = False,
    include_elevation: bool = False,
) -> Path:
    """Write a small offline data bundle with real rasters, buildings, and boundaries."""
    data_dir.mkdir(parents=True, exist_ok=True)

    boundary_path = data_dir / "boundaries" / "sector.geojson"
    write_coverage_geojson(boundary_path, boundary_poly)

    cov_path = data_dir / "coverage" / "rwanda.geojson"
    write_coverage_geojson(cov_path, coverage_poly)

    store = LocalDataStore(base_path=data_dir)
    entries: list[dict] = [
        {
            "dataset_id": "geoboundaries-rwa-sector",
            "kind": "boundary",
            "title": "Kigali Sector",
            "licence": "CC-BY-4.0",
            "attribution": "geoBoundaries",
            "source_url": "https://www.geoboundaries.org/",
            "path": "boundaries/sector.geojson",
            "sha256": hash_path_in_store(store, "boundaries/sector.geojson"),
            "crs": "EPSG:4326",
            "year": 2024,
            "coverage_path": "coverage/rwanda.geojson",
            "coverage_label": "Rwanda",
        }
    ]

    if include_100m:
        pop_100m_path = data_dir / "population" / "worldpop_2025_100m.tif"
        pop_100m_path.parent.mkdir(parents=True, exist_ok=True)
        rows = np.arange(80, dtype=np.float32)[:, None]
        cols = np.arange(80, dtype=np.float32)[None, :]
        arr_100m = (10.0 + (cols % 17) * 5.0 + (rows % 13) * 3.0).astype(np.float32)
        # Put a nodata patch in the southwest corner inside SECTOR_BOUNDARY_POLYGON
        # (lon 30.04..30.08, lat -1.96..-1.92) so some res 7/8 H3 cells have null population.
        arr_100m[64:72, 8:16] = -99999.0
        with rasterio.open(
            pop_100m_path,
            "w",
            driver="GTiff",
            height=80,
            width=80,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=from_origin(30.0, -1.6, 0.005, 0.005),
            nodata=-99999.0,
        ) as dst:
            dst.write(arr_100m, 1)
        entries.append(
            {
                "dataset_id": "worldpop-rwa-2025-100m",
                "kind": "population",
                "title": "WorldPop Rwanda 2025 (100 m)",
                "licence": "CC-BY-4.0",
                "attribution": "WorldPop",
                "source_url": "https://www.worldpop.org/",
                "path": "population/worldpop_2025_100m.tif",
                "sha256": hash_path_in_store(store, "population/worldpop_2025_100m.tif"),
                "crs": "EPSG:4326",
                "unit": "people",
                "nodata": -99999.0,
                "year": 2025,
                "resolution_m": 100.0,
                "coverage_path": "coverage/rwanda.geojson",
                "coverage_label": "Rwanda",
            }
        )

    if include_1km:
        pop_1km_path = data_dir / "population" / "worldpop_2025_1km.tif"
        pop_1km_path.parent.mkdir(parents=True, exist_ok=True)
        cols_1k = np.arange(40, dtype=np.float32)[None, :]
        arr_1km = np.broadcast_to(250.0 + cols_1k * 2.0, (40, 40)).astype(np.float32).copy()
        with rasterio.open(
            pop_1km_path,
            "w",
            driver="GTiff",
            height=40,
            width=40,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=from_origin(30.0, -1.6, 0.01, 0.01),
            nodata=-99999.0,
        ) as dst:
            dst.write(arr_1km, 1)
        entries.append(
            {
                "dataset_id": "worldpop-rwa-2025-1km",
                "kind": "population",
                "title": "WorldPop Rwanda 2025 (1 km)",
                "licence": "CC-BY-4.0",
                "attribution": "WorldPop",
                "source_url": "https://www.worldpop.org/",
                "path": "population/worldpop_2025_1km.tif",
                "sha256": hash_path_in_store(store, "population/worldpop_2025_1km.tif"),
                "crs": "EPSG:4326",
                "unit": "people",
                "nodata": -99999.0,
                "year": 2025,
                "resolution_m": 1000.0,
                "coverage_path": "coverage/rwanda.geojson",
                "coverage_label": "Rwanda",
            }
        )

    if include_buildings:
        bld_rel = "buildings/rwa_centroids.npz"
        bld_path = data_dir / bld_rel
        bld_path.parent.mkdir(parents=True, exist_ok=True)
        coords: list[tuple[float, float]] = [
            # 12 buildings clustered in one interior area
            *[(30.100 + i * 0.0002, -1.900 + (i % 3) * 0.0002) for i in range(12)],
            # 7 buildings in a second interior cluster
            *[(30.130 + i * 0.0002, -1.880 + (i % 2) * 0.0002) for i in range(7)],
            # 4 buildings in a third interior cluster
            *[(30.080 + i * 0.0002, -1.870) for i in range(4)],
            # 2 buildings in a fourth interior cluster
            (30.140, -1.930),
            (30.141, -1.930),
            # 1 building in a fifth interior spot
            (30.060, -1.940),
            # 5 buildings just outside the east edge (inside overlapping border H3 cells)
            *[(30.163 + i * 0.0002, -1.900) for i in range(5)],
        ]
        np.savez_compressed(bld_path, coords=np.array(coords, dtype=np.float64))
        entries.append(
            {
                "dataset_id": "vida-rwa-buildings",
                "kind": "buildings",
                "title": "VIDA Rwanda Building Centroids",
                "licence": "ODbL-1.0",
                "attribution": "VIDA, Google, Microsoft",
                "source_url": "https://beta.source.coop/vida/google-microsoft-open-buildings",
                "path": bld_rel,
                "sha256": hash_path_in_store(store, bld_rel),
                "crs": "EPSG:4326",
                "year": 2024,
                "coverage_path": "coverage/rwanda.geojson",
                "coverage_label": "Rwanda",
            }
        )

    if include_roads:
        entries.append(_copy_roads_fixture_entry(data_dir, store))

    if include_elevation:
        entries.append(_copy_elevation_fixture_entry(data_dir, store))

    write_manifest_json(data_dir, entries)
    return data_dir


def add_boundary_dataset(
    data_dir: Path,
    dataset_id: str,
    gdf: gpd.GeoDataFrame,
    *,
    title: str = "Rwanda administrative boundaries (ADM1)",
) -> str:
    """Write ``gdf`` as a boundary dataset and append its entry to manifest.json."""
    rel_path = f"boundaries/{dataset_id}.geojson"
    (data_dir / rel_path).parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(data_dir / rel_path, driver="GeoJSON")
    manifest_path = data_dir / "manifest.json"
    datasets = json.loads(manifest_path.read_text(encoding="utf-8"))["datasets"]
    datasets.append(
        {
            "dataset_id": dataset_id,
            "kind": "boundary",
            "title": title,
            "licence": "CC-BY-4.0",
            "attribution": "geoBoundaries",
            "source_url": "https://www.geoboundaries.org/",
            "path": rel_path,
            "sha256": hash_path_in_store(LocalDataStore(base_path=data_dir), rel_path),
            "crs": "EPSG:4326",
            "coverage_path": "coverage/rwanda.geojson",
            "coverage_label": "Rwanda",
        }
    )
    write_manifest_json(data_dir, datasets)
    return dataset_id


def boundary_frame(
    names: list,
    *,
    ids: list | None = None,
    polygons: list | None = None,
    country_iso: str | None = "RWA",
    admin_level: int | None = 1,
) -> gpd.GeoDataFrame:
    """Boundaries in the columns that the fetch command writes, as small squares by default."""
    count = len(names)
    data: dict[str, list] = {
        "boundary_id": ids if ids is not None else [f"B{i:03d}" for i in range(count)],
        "name": names,
    }
    if country_iso is not None:
        data["country_iso"] = [country_iso] * count
    if admin_level is not None:
        data["admin_level"] = [admin_level] * count
    if polygons is None:
        polygons = [
            box(30.01 + (i % 15) * 0.01, -1.99 + (i // 15) * 0.01, 30.02 + (i % 15) * 0.01, -1.98 + (i // 15) * 0.01)
            for i in range(count)
        ]
    return gpd.GeoDataFrame(data, geometry=polygons, crs="EPSG:4326")


def run_exported_script(
    script_path: Path,
    *,
    cwd: Path,
    site_dir: Path,
    block_roads_deps: bool = True,
    block_itur: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Execute an exported script.py from ``cwd`` with external sockets blocked."""
    site_dir.mkdir(parents=True, exist_ok=True)
    hook = SUBPROCESS_SOCKET_BLOCKER
    if block_roads_deps:
        hook = hook + "\n" + SUBPROCESS_ROADS_DEPS_BLOCKER
    if block_itur:
        hook = hook + "\n" + SUBPROCESS_ITUR_BLOCKER
    (site_dir / "sitecustomize.py").write_text(hook, encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    parts = [str(site_dir), str(repo_root)]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)

    return subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
