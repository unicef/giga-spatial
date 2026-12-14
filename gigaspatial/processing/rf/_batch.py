"""Internal batch spatial indexing, point-set extraction, and GeoDataFrame helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple, Union

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from scipy.spatial import cKDTree

from gigaspatial.processing.geo import detect_coordinate_columns
from gigaspatial.processing.rf._validation import validate_non_negative_scalar

WGS84_CRS: str = "EPSG:4326"
EARTH_RADIUS_KM: float = 6371.0

REQUIRED_PAIR_COLUMNS: Tuple[str, ...] = (
    "origin_id",
    "target_id",
    "origin_lat",
    "origin_lon",
    "target_lat",
    "target_lon",
)

RADIO_OVERRIDE_COLUMNS: Tuple[str, ...] = (
    "frequency_mhz",
    "tx_power_dbm",
    "rx_sensitivity_dbm",
)

BATCH_COLUMN_DTYPES: dict[str, str] = {
    "origin_id": "object",
    "target_id": "object",
    "distance_km": "float64",
    "fspl_db": "float64",
    "diffraction_loss_db": "float64",
    "gas_loss_db": "float64",
    "rain_loss_001_db": "float64",
    "path_loss_db": "float64",
    "rx_power_dbm": "float64",
    "fade_margin_db": "float64",
    "p_multipath": "float64",
    "p_rain": "float64",
    "availability_pct": "float64",
    "status": "object",
    "is_visual_los": "bool",
    "passes_median_clearance": "bool",
    "passes_worst_case_clearance": "bool",
    "margin_median_m": "float64",
    "margin_worst_case_m": "float64",
}

BATCH_FLOAT_COLUMNS: Tuple[str, ...] = tuple(
    col for col, dtype in BATCH_COLUMN_DTYPES.items() if dtype == "float64"
)


@dataclass(frozen=True)
class ExtractedPointSet:
    """Validated WGS84 coordinates, identifiers, and optional antenna heights."""

    ids: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    heights: Optional[np.ndarray]


def empty_batch_geodataframe(*, include_error: bool = False) -> gpd.GeoDataFrame:
    """Return an empty WGS84 GeoDataFrame with the full canonical batch schema."""
    data: dict[str, pd.Series] = {
        col: pd.Series(dtype=dtype) for col, dtype in BATCH_COLUMN_DTYPES.items()
    }
    if include_error:
        data["error"] = pd.Series(dtype="object")
    return gpd.GeoDataFrame(
        data,
        geometry=gpd.GeoSeries([], dtype="geometry", crs=WGS84_CRS),
        crs=WGS84_CRS,
    )


def error_batch_row(
    origin_id: Any,
    target_id: Any,
    error: str,
) -> dict[str, Any]:
    """Build a canonical error row for ``on_error='row'`` batch evaluation."""
    row: dict[str, Any] = {
        col: (np.nan if dtype == "float64" else None)
        for col, dtype in BATCH_COLUMN_DTYPES.items()
    }
    row["origin_id"] = origin_id
    row["target_id"] = target_id
    row["status"] = "error"
    row["error"] = error
    return row


def validate_int_min(value: Any, name: str, minimum: int) -> int:
    """Validate that ``value`` is a non-boolean integer >= ``minimum``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    int_val = int(value)
    if int_val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {int_val}.")
    return int_val


def validate_non_bool_float(value: Any, name: str) -> float:
    """Convert a non-boolean scalar to float, raising ValueError on booleans."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not bool ({value!r}).")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}.") from exc


def resolve_row_height(
    heights: Optional[np.ndarray],
    idx: int,
    default_height_m: float,
    column_name: str,
) -> float:
    """Resolve a per-row antenna height override, falling back to default on NaN."""
    if heights is None or pd.isna(heights[idx]):
        return default_height_m
    raw = validate_non_bool_float(heights[idx], column_name)
    return validate_non_negative_scalar(raw, column_name)


def to_float_array(series: pd.Series, column_name: str) -> np.ndarray:
    """Convert a pandas Series to a float64 NumPy array."""
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(f"Column {column_name!r} must contain numeric values.")
    try:
        return series.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Column {column_name!r} must contain numeric values."
        ) from exc


def validate_lat_lon_arrays(
    lat: np.ndarray,
    lon: np.ndarray,
    label: str,
) -> None:
    """Validate finite decimal-degree latitude and longitude arrays."""
    if not np.isfinite(lat).all() or (lat < -90.0).any() or (lat > 90.0).any():
        raise ValueError(f"{label} latitudes must be finite and within [-90, 90].")
    if not np.isfinite(lon).all() or (lon < -180.0).any() or (lon > 180.0).any():
        raise ValueError(f"{label} longitudes must be finite and within [-180, 180].")


def haversine_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Great-circle distance in kilometers between decimal-degree coordinate arrays."""
    y1 = np.deg2rad(lat1)
    y2 = np.deg2rad(lat2)
    dy = y2 - y1
    dx = np.deg2rad(lon2) - np.deg2rad(lon1)
    h = np.sin(dy / 2.0) ** 2 + np.cos(y1) * np.cos(y2) * np.sin(dx / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def unit_vectors(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Convert decimal-degree coordinates to unit-sphere 3D Cartesian vectors."""
    lat_rad = np.deg2rad(lat_deg)
    lon_rad = np.deg2rad(lon_deg)
    cos_lat = np.cos(lat_rad)
    return np.column_stack(
        (cos_lat * np.cos(lon_rad), cos_lat * np.sin(lon_rad), np.sin(lat_rad))
    )


def km_to_chord(distance_km: float) -> float:
    """Unit-sphere chord length corresponding to a great-circle distance in km."""
    if distance_km >= np.pi * EARTH_RADIUS_KM:
        return 2.0
    return float(2.0 * np.sin(distance_km / (2.0 * EARTH_RADIUS_KM)))


def extract_point_set(
    points: Union[gpd.GeoDataFrame, pd.DataFrame],
    *,
    label: str,
    id_column: Optional[str],
    height_column: Optional[str],
) -> ExtractedPointSet:
    """Extract validated WGS84 coordinates, IDs, and optional heights from a point table."""
    if not isinstance(points, pd.DataFrame):
        raise TypeError(
            f"{label} must be a GeoDataFrame or pandas DataFrame, "
            f"got {type(points).__name__}."
        )

    if id_column is not None:
        if id_column not in points.columns:
            raise ValueError(f"{label} ID column {id_column!r} not found.")
        ids = points[id_column].to_numpy()
    else:
        ids = points.index.to_numpy()

    heights: Optional[np.ndarray]
    if height_column is not None:
        if height_column not in points.columns:
            raise ValueError(f"{label} height column {height_column!r} not found.")
        heights = points[height_column].to_numpy()
    else:
        heights = None

    if isinstance(points, gpd.GeoDataFrame):
        gdf = points
        if gdf.crs is not None and CRS.from_user_input(gdf.crs).to_epsg() != 4326:
            gdf = gdf.to_crs(WGS84_CRS)
        if gdf.empty:
            lat = np.empty(0, dtype=np.float64)
            lon = np.empty(0, dtype=np.float64)
        else:
            if gdf.geometry.isna().any() or gdf.geometry.is_empty.any():
                raise ValueError(f"{label} contains missing or empty geometries.")
            if not (gdf.geometry.geom_type == "Point").all():
                raise ValueError(f"{label} must contain only Point geometries.")
            lon = gdf.geometry.x.to_numpy(dtype=np.float64)
            lat = gdf.geometry.y.to_numpy(dtype=np.float64)
    else:
        lat_col, lon_col = detect_coordinate_columns(points)
        lat = to_float_array(points[lat_col], lat_col)
        lon = to_float_array(points[lon_col], lon_col)

    if len(lat) > 0:
        validate_lat_lon_arrays(lat, lon, label)

    return ExtractedPointSet(ids=ids, lat=lat, lon=lon, heights=heights)


def discover_candidate_pairs(
    origins: ExtractedPointSet,
    targets: ExtractedPointSet,
    *,
    max_distance_km: float,
    k: Optional[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Find candidate ``(origin_idx, target_idx)`` pairs via a unit-sphere KD-tree."""
    n_origins = len(origins.lat)
    n_targets = len(targets.lat)
    if n_origins == 0 or n_targets == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    tree = cKDTree(unit_vectors(targets.lat, targets.lon))
    origin_xyz = unit_vectors(origins.lat, origins.lon)
    chord = km_to_chord(max_distance_km)
    full_sphere = max_distance_km >= np.pi * EARTH_RADIUS_KM
    query_radius = np.inf if full_sphere else chord * (1.0 + 1e-12) + 1e-15

    if k is not None:
        k_eff = min(k, n_targets)
        _, indices = tree.query(
            origin_xyz, k=k_eff, distance_upper_bound=query_radius
        )
        indices = np.asarray(indices, dtype=np.int64).reshape(n_origins, k_eff)
        o_idx = np.repeat(np.arange(n_origins, dtype=np.int64), k_eff)
        t_idx = indices.ravel()
        in_bounds = t_idx < n_targets
        o_idx, t_idx = o_idx[in_bounds], t_idx[in_bounds]
    else:
        ball_radius = 2.0 + 1e-9 if not np.isfinite(query_radius) else query_radius
        neighbours = tree.query_ball_point(origin_xyz, ball_radius)
        counts = np.array([len(nb) for nb in neighbours], dtype=np.int64)
        o_idx = np.repeat(np.arange(n_origins, dtype=np.int64), counts)
        t_idx = (
            np.concatenate(neighbours).astype(np.int64)
            if counts.sum()
            else np.empty(0, dtype=np.int64)
        )

    if len(o_idx) == 0:
        return o_idx, t_idx

    dist_km = haversine_km(
        origins.lat[o_idx],
        origins.lon[o_idx],
        targets.lat[t_idx],
        targets.lon[t_idx],
    )
    keep = dist_km <= max_distance_km
    o_idx, t_idx, dist_km = o_idx[keep], t_idx[keep], dist_km[keep]
    if len(o_idx):
        order = np.lexsort((t_idx, dist_km, o_idx))
        o_idx, t_idx = o_idx[order], t_idx[order]
    return o_idx, t_idx
