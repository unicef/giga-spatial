"""Read ``.npz`` building centroids and pass them to ``GoogleMSBuildingsEngine``.

A centroid file holds one array, ``coords``, with shape ``(N, 2)`` in longitude,
latitude order (EPSG:4326). ``GoogleMSBuildingsHandler`` uses the same layout for
its cache. This module never imports a handler: it reads the file by its manifest
path and gives the engine an in-memory stand-in for one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd

from gigaspatial.mcp.crs import bounds_fit_wgs84
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.manifest import DataManifestStore, LoadedDataset
from gigaspatial.mcp.models import CENTROIDS_SUFFIX
from gigaspatial.processing.buildings_engine import GoogleMSBuildingsEngine

__all__ = [
    "COORDS_KEY",
    "clip_to_bounds",
    "count_buildings",
    "load_centroid_coords",
    "nearest_building_distances",
]

COORDS_KEY = "coords"
_ALLOWED_DTYPES: tuple[np.dtype, ...] = (np.dtype(np.float32), np.dtype(np.float64))
# The engine needs a path for its log messages, but reads coordinates from memory.
_ENGINE_FILES: tuple[Path, ...] = (Path(f"centroids{CENTROIDS_SUFFIX}"),)


class _InMemoryCentroids:
    """The one handler method that ``GoogleMSBuildingsEngine`` calls."""

    def __init__(self, coords: np.ndarray) -> None:
        self._coords = coords

    def load_centroids(self, source: Path) -> dict[str, np.ndarray]:
        del source
        return {COORDS_KEY: self._coords}


def _invalid_centroids(dataset_id: str, problem: str) -> McpToolError:
    return McpToolError(
        "invalid_file",
        f"Building centroids '{dataset_id}' {problem}",
        f"The file must be an .npz with a float array '{COORDS_KEY}' of shape (N, 2) "
        "in longitude, latitude order. Fetch the dataset again or fix the file.",
    )


def load_centroid_coords(
    manifest: DataManifestStore,
    dataset: LoadedDataset,
) -> np.ndarray:
    """Load and check ``coords`` from an ``.npz`` dataset, returned as float64.

    Raises:
        McpToolError: ``invalid_file`` if the file is unreadable, holds pickled
            objects, or has the wrong key, shape, dtype, or coordinate range.
    """
    dataset_id = dataset.dataset_id
    try:
        with manifest.data_store.open(dataset.path, "rb") as stream:
            archive = np.load(stream, allow_pickle=False)
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise _invalid_centroids(dataset_id, "is not an .npz archive")
            with archive:
                if COORDS_KEY not in archive.files:
                    raise _invalid_centroids(dataset_id, f"has no '{COORDS_KEY}' array")
                coords = archive[COORDS_KEY]
    except McpToolError:
        raise
    except Exception as err:
        raise _invalid_centroids(dataset_id, "could not be read") from err

    if coords.ndim != 2 or coords.shape[1] != 2:
        raise _invalid_centroids(dataset_id, "do not have shape (N, 2)")
    if coords.dtype not in _ALLOWED_DTYPES:
        raise _invalid_centroids(dataset_id, "are not float32 or float64")
    if len(coords) == 0:
        raise _invalid_centroids(dataset_id, "are empty")
    if not np.isfinite(coords).all():
        raise _invalid_centroids(dataset_id, "contain non-finite coordinates")
    minx, miny = coords.min(axis=0)
    maxx, maxy = coords.max(axis=0)
    if not bounds_fit_wgs84(minx, miny, maxx, maxy):
        raise _invalid_centroids(dataset_id, "fall outside WGS84 degree bounds")
    return coords.astype(np.float64, copy=False)


def clip_to_bounds(
    coords: np.ndarray,
    bounds: Sequence[float],
) -> np.ndarray:
    """Keep coordinates inside ``(minx, miny, maxx, maxy)``, edges included."""
    minx, miny, maxx, maxy = bounds
    lon, lat = coords[:, 0], coords[:, 1]
    return coords[(lon >= minx) & (lon <= maxx) & (lat >= miny) & (lat <= maxy)]


def count_buildings(
    coords: np.ndarray,
    zone_gdfs: Sequence[gpd.GeoDataFrame],
) -> pd.Series:
    """Count centroids per zone for WGS84 zone tables, keyed by ``zone_id``.

    The tables share one engine call, because the engine builds a spatial index
    over every centroid each time. ``zone_id`` must be unique across them. A
    centroid on an edge that two zones share is counted in both.
    """
    zones = pd.concat(
        [gdf[["zone_id", "geometry"]] for gdf in zone_gdfs],
        ignore_index=True,
    )
    # Without this, a city would index every building in the country.
    nearby = clip_to_bounds(coords, zones.total_bounds)
    return GoogleMSBuildingsEngine.count_buildings_in_zones(
        handler=_InMemoryCentroids(nearby),
        building_files=_ENGINE_FILES,
        zones_gdf=zones,
    ).counts


def nearest_building_distances(
    coords: np.ndarray,
    points: gpd.GeoSeries,
) -> np.ndarray:
    """Return metres from each WGS84 point to its nearest centroid, in point order.

    ``coords`` must not be clipped: the nearest centroid can be far from every point.
    """
    pois = gpd.GeoDataFrame(
        {"poi_id": np.arange(len(points))},
        geometry=points.to_numpy(),
        crs=points.crs,
    )
    distances = GoogleMSBuildingsEngine.nearest_buildings_to_pois(
        handler=_InMemoryCentroids(coords),
        building_files=_ENGINE_FILES,
        pois_gdf=pois,
        search_radius_m=0.0,  # Only used to choose among several files.
    ).distances_m
    return distances.loc[pois["poi_id"]].to_numpy(dtype=float)
