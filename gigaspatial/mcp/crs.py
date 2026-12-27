"""Input CRS validation, WGS84 normalization, and metric CRS guards.

Input CRS rules:
- CSV without ``crs`` is assumed to be ``EPSG:4326`` with a ``crs_assumed``
  warning if all non-null coordinates fit WGS84 degree bounds; otherwise it
  fails with ``crs_missing`` without revealing coordinate values.
- Non-CSV geospatial files without a declared CRS require explicit ``crs`` and
  never guess ``EPSG:4326``.
- Stored geometries are normalized to ``EPSG:4326``.

Metric CRS rules:
- Metric operations (buffering, area) never fall back to ``EPSG:3857``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Optional

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
from pyproj.exceptions import CRSError
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient
from shapely.ops import transform as shapely_transform

from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.models import (
    AUTHORITY_CODE_PATTERN,
    ToolWarning,
    sanitize_column_names,
)
from gigaspatial.processing.geo import detect_coordinate_columns

WGS84 = pyproj.CRS.from_epsg(4326)
OGC_CRS84 = pyproj.CRS.from_string("OGC:CRS84")
WEB_MERCATOR = pyproj.CRS.from_epsg(3857)
_WGS84_GEOD = pyproj.Geod(ellps="WGS84")
_EPSG_CODE_RE = re.compile(r"^EPSG:\d{4,6}$")
_AUTHORITY_CODE_RE = re.compile(AUTHORITY_CODE_PATTERN)
_MAX_UTM_LON_SPAN_DEG = 6.0


@dataclass(frozen=True)
class NormalizedGeoResult:
    """Result of validating and normalizing an input dataset to EPSG:4326."""

    gdf: gpd.GeoDataFrame
    crs: str
    warnings: tuple[ToolWarning, ...]
    rows_without_coordinates: int
    coordinate_columns: tuple[str, ...]


def _is_wgs84_equivalent(crs_obj: pyproj.CRS) -> bool:
    return crs_obj == WGS84 or crs_obj == OGC_CRS84


def _same_crs(a: pyproj.CRS, b: pyproj.CRS) -> bool:
    if a == b:
        return True
    return _is_wgs84_equivalent(a) and _is_wgs84_equivalent(b)


def _sanitized_columns_hint(df: pd.DataFrame) -> str:
    display_names, _ = sanitize_column_names([str(c) for c in df.columns], private=True)
    return ", ".join(display_names)


def parse_epsg_crs(crs: str) -> pyproj.CRS:
    """Parse and validate a user-supplied ``EPSG:<code>`` CRS string."""
    if not isinstance(crs, str) or not _EPSG_CODE_RE.match(crs):
        raise McpToolError(
            "invalid_argument",
            "CRS must be an EPSG authority code such as EPSG:4326",
            "Pass crs in the form EPSG:<digits>, for example EPSG:4326 or EPSG:32736.",
        )
    try:
        return pyproj.CRS.from_user_input(crs)
    except CRSError as err:
        raise McpToolError(
            "invalid_argument",
            f"Unknown EPSG coordinate reference system '{crs}'",
            "Provide a valid EPSG code such as EPSG:4326.",
        ) from err


def parse_authority_crs(crs: str) -> pyproj.CRS:
    """Parse an authority code such as ``EPSG:4326`` or ``OGC:CRS84`` from a manifest."""
    if not isinstance(crs, str) or not _AUTHORITY_CODE_RE.match(crs):
        raise McpToolError(
            "invalid_file",
            "Manifest CRS must be an authority code such as EPSG:4326",
            "Fix the crs field in manifest.json.",
        )
    try:
        return pyproj.CRS.from_user_input(crs)
    except CRSError as err:
        raise McpToolError(
            "invalid_file",
            f"Unrecognised CRS authority code '{crs}' in manifest",
            "Use a valid authority code such as EPSG:4326.",
        ) from err


def crs_authority_code(crs: Any) -> Optional[str]:
    """Return the canonical ``AUTHORITY:CODE`` string for ``crs``, or None."""
    if crs is None:
        return None
    try:
        crs_obj = pyproj.CRS.from_user_input(crs)
    except CRSError:
        return None
    auth = crs_obj.to_authority() or crs_obj.to_authority(min_confidence=70)
    if auth is not None:
        return f"{auth[0]}:{auth[1]}"
    return crs_obj.to_string()


def bounds_fit_wgs84(minx: float, miny: float, maxx: float, maxy: float) -> bool:
    """Return True if ``(minx, miny, maxx, maxy)`` are finite WGS84 degree bounds."""
    vals = np.array([minx, miny, maxx, maxy], dtype=float)
    if not np.isfinite(vals).all():
        return False
    return bool(minx >= -180.0 and maxx <= 180.0 and miny >= -90.0 and maxy <= 90.0)


def validate_wgs84_xy_arrays(x_values: np.ndarray, y_values: np.ndarray) -> None:
    """Ensure every coordinate fits finite WGS84 degree bounds without leaking values."""
    if x_values.size == 0:
        return
    if not (np.isfinite(x_values).all() and np.isfinite(y_values).all()):
        raise McpToolError(
            "crs_missing",
            "Coordinates contain non-finite values and do not fit EPSG:4326",
            "Check the coordinates or pass the dataset's CRS explicitly.",
        )
    if not bounds_fit_wgs84(
        float(np.min(x_values)),
        float(np.min(y_values)),
        float(np.max(x_values)),
        float(np.max(y_values)),
    ):
        raise McpToolError(
            "crs_missing",
            "Coordinates are outside WGS84 degree bounds (-180 to 180 longitude, -90 to 90 latitude)",
            "Pass crs (for example EPSG:32736) if the file uses a projected coordinate system.",
        )


def validate_wgs84_gdf_bounds(gdf: gpd.GeoDataFrame) -> None:
    """Validate that all non-null, non-empty geometries fit finite WGS84 bounds."""
    valid = gdf.geometry[~(gdf.geometry.isna() | gdf.geometry.is_empty)]
    if valid.empty:
        return
    minx, miny, maxx, maxy = valid.total_bounds
    if not bounds_fit_wgs84(float(minx), float(miny), float(maxx), float(maxy)):
        raise McpToolError(
            "crs_missing",
            "Geometry coordinates are outside WGS84 degree bounds (-180 to 180 longitude, -90 to 90 latitude)",
            "Pass crs (for example EPSG:32736) if the file uses a projected coordinate system.",
        )


def _coerce_numeric_coordinate_series(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return ``(numeric_series, originally_missing_mask)``, rejecting non-numeric strings."""
    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        stripped = series.map(
            lambda v: np.nan if (pd.isna(v) or (isinstance(v, str) and not v.strip())) else v
        )
    else:
        stripped = series
    missing_mask = stripped.isna()
    numeric = pd.to_numeric(stripped, errors="coerce")
    bad_mask = (~missing_mask) & numeric.isna()
    if bool(bad_mask.any()):
        raise McpToolError(
            "invalid_file",
            "Coordinate columns contain non-numeric values",
            "Ensure latitude and longitude columns hold numeric coordinates or empty cells.",
        )
    return numeric.astype(float), missing_mask


def normalize_csv_points(
    df: pd.DataFrame,
    *,
    latitude_column: Optional[str] = None,
    longitude_column: Optional[str] = None,
    crs: Optional[str] = None,
) -> NormalizedGeoResult:
    """Convert a CSV DataFrame into an EPSG:4326 GeoDataFrame under the CRS guard.

    Rows missing either coordinate are preserved with ``geometry=None`` and
    counted in ``rows_without_coordinates``.
    """
    if not df.columns.is_unique:
        raise McpToolError(
            "invalid_file",
            "CSV contains duplicate column names",
            "Rename duplicate columns so every column name is unique.",
        )

    if (latitude_column is None) != (longitude_column is None):
        raise McpToolError(
            "invalid_argument",
            "Both latitude_column and longitude_column must be provided together",
            "Pass both column names, or omit both to auto-detect them.",
        )

    if latitude_column is None or longitude_column is None:
        try:
            lat_col, lon_col = detect_coordinate_columns(df)
        except (ValueError, TypeError, RuntimeError) as err:
            cols = _sanitized_columns_hint(df)
            raise McpToolError(
                "coordinates_not_found",
                "Could not identify latitude and longitude columns in the CSV",
                f"Available columns: {cols}. Pass latitude_column and longitude_column.",
            ) from err
    else:
        lat_col, lon_col = latitude_column, longitude_column
        missing_cols = [c for c in (lat_col, lon_col) if c not in df.columns]
        if missing_cols:
            cols = _sanitized_columns_hint(df)
            raise McpToolError(
                "invalid_argument",
                "Specified coordinate column was not found in the CSV",
                f"Available columns: {cols}.",
            )

    lat_num, lat_missing = _coerce_numeric_coordinate_series(df[lat_col])
    lon_num, lon_missing = _coerce_numeric_coordinate_series(df[lon_col])
    row_missing = lat_missing | lon_missing
    valid_mask = ~row_missing
    rows_without_coordinates = int(row_missing.sum())

    warnings_list: list[ToolWarning] = []
    if rows_without_coordinates > 0:
        warnings_list.append(
            ToolWarning(
                code="rows_without_coordinates",
                message=(
                    f"{rows_without_coordinates} row(s) have missing coordinates and "
                    "will be skipped by spatial tools."
                ),
            )
        )

    valid_x = lon_num[valid_mask].to_numpy(dtype=float)
    valid_y = lat_num[valid_mask].to_numpy(dtype=float)

    if crs is None:
        validate_wgs84_xy_arrays(valid_x, valid_y)
        src_crs = WGS84
        warnings_list.append(
            ToolWarning(
                code="crs_assumed",
                message="No CRS was specified for this CSV; assumed EPSG:4326.",
            )
        )
    else:
        src_crs = parse_epsg_crs(crs)
        if src_crs.is_geographic:
            validate_wgs84_xy_arrays(valid_x, valid_y)
        elif valid_x.size > 0 and not (np.isfinite(valid_x).all() and np.isfinite(valid_y).all()):
            raise McpToolError(
                "invalid_file",
                "Coordinate columns contain non-finite values",
                "Remove infinite coordinate values from the input CSV.",
            )

    geometries = [
        Point(float(x), float(y)) if is_valid else None
        for x, y, is_valid in zip(lon_num.to_numpy(), lat_num.to_numpy(), valid_mask.to_numpy())
    ]
    gdf = gpd.GeoDataFrame(df.copy(), geometry=geometries, crs=src_crs)

    if not _is_wgs84_equivalent(src_crs):
        try:
            gdf = gdf.to_crs(WGS84)
        except Exception as err:
            raise McpToolError(
                "crs_missing",
                "Could not transform coordinates from the supplied CRS to EPSG:4326",
                "Verify that the supplied crs matches the coordinates in the file.",
            ) from err
        validate_wgs84_gdf_bounds(gdf)
    else:
        gdf = gdf.set_crs(WGS84, allow_override=True)

    return NormalizedGeoResult(
        gdf=gdf,
        crs="EPSG:4326",
        warnings=tuple(warnings_list),
        rows_without_coordinates=rows_without_coordinates,
        coordinate_columns=(str(lat_col), str(lon_col)),
    )


def normalize_geodataframe_crs(
    gdf: gpd.GeoDataFrame,
    *,
    crs: Optional[str] = None,
) -> NormalizedGeoResult:
    """Validate a non-CSV GeoDataFrame's CRS and normalize geometries to EPSG:4326.

    Never guesses a CRS when the file does not declare one.
    """
    work = gdf.copy()

    if work.crs is None:
        if crs is None:
            raise McpToolError(
                "crs_missing",
                "The file does not state its coordinate reference system",
                "Pass crs (for example EPSG:4326) when inspecting this file.",
            )
        src_crs = parse_epsg_crs(crs)
        work = work.set_crs(src_crs)
    else:
        try:
            file_crs = pyproj.CRS.from_user_input(work.crs)
        except CRSError as err:
            raise McpToolError(
                "crs_missing",
                "The file's declared CRS could not be parsed",
                "Re-export the file with a standard EPSG CRS.",
            ) from err
        if crs is not None:
            given_crs = parse_epsg_crs(crs)
            if not _same_crs(file_crs, given_crs):
                raise McpToolError(
                    "invalid_argument",
                    "The file already declares a CRS that conflicts with the supplied crs",
                    "Omit crs when the file already includes CRS metadata.",
                )
        src_crs = file_crs

    missing_mask = work.geometry.isna() | work.geometry.is_empty
    rows_without_coordinates = int(missing_mask.sum())
    warnings_list: list[ToolWarning] = []
    if rows_without_coordinates > 0:
        warnings_list.append(
            ToolWarning(
                code="rows_without_coordinates",
                message=(
                    f"{rows_without_coordinates} row(s) have missing or empty geometry "
                    "and will be skipped by spatial tools."
                ),
            )
        )

    if src_crs.is_geographic:
        validate_wgs84_gdf_bounds(work)

    if not _is_wgs84_equivalent(src_crs):
        try:
            work = work.to_crs(WGS84)
        except Exception as err:
            raise McpToolError(
                "crs_missing",
                "Could not reproject geometries to EPSG:4326",
                "Verify the file's CRS definition.",
            ) from err
        validate_wgs84_gdf_bounds(work)
    else:
        work = work.set_crs(WGS84, allow_override=True)

    return NormalizedGeoResult(
        gdf=work,
        crs="EPSG:4326",
        warnings=tuple(warnings_list),
        rows_without_coordinates=rows_without_coordinates,
        coordinate_columns=(),
    )


def _local_aeqd_crs(lon: float, lat: float) -> pyproj.CRS:
    return pyproj.CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat:.8f} +lon_0={lon:.8f} +datum=WGS84 +units=m +no_defs"
    )


def fits_utm_extent(minx: float, miny: float, maxx: float, maxy: float) -> bool:
    """Return True if WGS84 bounds fit within UTM latitude limits and a 6-degree span."""
    return -80.0 <= miny and maxy <= 84.0 and (maxx - minx) <= _MAX_UTM_LON_SPAN_DEG


def select_metric_crs(gdf: gpd.GeoDataFrame) -> pyproj.CRS:
    """Choose an accurate metric projected CRS for ``gdf``, never ``EPSG:3857``.

    Uses UTM when geometries fit within UTM latitude bounds ([-80, 84]) and a
    single-zone longitude span (<= 6 degrees); otherwise returns a local
    Azimuthal Equidistant projection centered on the geometry bounds.
    """
    if gdf.crs is None:
        raise McpToolError(
            "crs_missing",
            "Cannot choose a metric CRS for geometries without a CRS",
            "Assign or normalize the CRS before metric calculations.",
        )

    valid_mask = ~(gdf.geometry.isna() | gdf.geometry.is_empty)
    if not bool(valid_mask.any()):
        raise McpToolError(
            "invalid_argument",
            "Cannot choose a metric CRS for empty geometries",
            "Provide at least one non-empty geometry.",
        )

    gdf_wgs84 = gdf.loc[valid_mask]
    if not _is_wgs84_equivalent(pyproj.CRS.from_user_input(gdf_wgs84.crs)):
        gdf_wgs84 = gdf_wgs84.to_crs(WGS84)

    minx, miny, maxx, maxy = gdf_wgs84.total_bounds
    center_lon = float((minx + maxx) / 2.0)
    center_lat = float((miny + maxy) / 2.0)

    if fits_utm_extent(float(minx), float(miny), float(maxx), float(maxy)):
        try:
            utm = gdf_wgs84.estimate_utm_crs()
            if utm is not None and pyproj.CRS.from_user_input(utm) != WEB_MERCATOR:
                return pyproj.CRS.from_user_input(utm)
        except Exception:
            pass

    return _local_aeqd_crs(center_lon, center_lat)


def buffer_geometries_meters(
    gdf: gpd.GeoDataFrame,
    radius_m: float,
    *,
    force_local_aeqd: bool = False,
) -> gpd.GeoDataFrame:
    """Buffer geometries in metres without ever falling back to ``EPSG:3857``.

    For compact UTM extents, buffers in UTM in one vectorized step. For wide or
    polar extents, buffers each geometry in its own local Azimuthal Equidistant
    projection centered on its centroid.
    """
    if not math.isfinite(radius_m) or radius_m <= 0:
        raise McpToolError(
            "invalid_argument",
            "Buffer radius must be a positive finite number of metres",
            "Pass a positive radius_m value.",
        )
    if gdf.crs is None:
        raise McpToolError(
            "crs_missing",
            "Cannot buffer geometries without a CRS",
            "Normalize the CRS before buffering.",
        )

    orig_crs = pyproj.CRS.from_user_input(gdf.crs)
    valid_mask = ~(gdf.geometry.isna() | gdf.geometry.is_empty)
    if not bool(valid_mask.any()):
        return gdf.copy()

    work_wgs84 = gdf.to_crs(WGS84) if not _is_wgs84_equivalent(orig_crs) else gdf.copy()
    valid_positions = np.flatnonzero(valid_mask.to_numpy())
    valid_wgs84 = work_wgs84.iloc[valid_positions]
    minx, miny, maxx, maxy = valid_wgs84.total_bounds

    out_geoms: list[Optional[BaseGeometry]] = list(work_wgs84.geometry)
    if not force_local_aeqd and fits_utm_extent(float(minx), float(miny), float(maxx), float(maxy)):
        metric_crs = select_metric_crs(valid_wgs84)
        projected = valid_wgs84.to_crs(metric_crs)
        buffered_valid = gpd.GeoSeries(
            projected.geometry.buffer(radius_m).to_numpy(),
            crs=metric_crs,
        ).to_crs(WGS84)
        for pos, geom in zip(valid_positions, buffered_valid):
            out_geoms[int(pos)] = geom
    else:
        for pos in valid_positions:
            geom = out_geoms[int(pos)]
            if geom is None or geom.is_empty:
                continue
            centroid = geom.centroid
            local_crs = _local_aeqd_crs(centroid.x, centroid.y)
            to_local = pyproj.Transformer.from_crs(WGS84, local_crs, always_xy=True).transform
            to_wgs84 = pyproj.Transformer.from_crs(local_crs, WGS84, always_xy=True).transform
            local_geom = shapely_transform(to_local, geom)
            out_geoms[int(pos)] = shapely_transform(to_wgs84, local_geom.buffer(radius_m))

    result = work_wgs84.copy()
    result[result.geometry.name] = gpd.GeoSeries(out_geoms, index=work_wgs84.index, crs=WGS84)
    return result.to_crs(orig_crs) if not _is_wgs84_equivalent(orig_crs) else result


def geodesic_area_km2(geometry: BaseGeometry) -> float:
    """Compute exact WGS84 ellipsoidal area in square kilometres.

    Normalizes ring orientation on each polygon part so oppositely wound
    multipolygons or holes never cancel out.
    """
    if geometry is None or geometry.is_empty:
        return 0.0
    if geometry.geom_type == "Polygon":
        oriented = orient(geometry, sign=1.0)
        area_m2, _ = _WGS84_GEOD.geometry_area_perimeter(oriented)
        return abs(float(area_m2)) / 1_000_000.0
    if geometry.geom_type in ("MultiPolygon", "GeometryCollection"):
        return sum(geodesic_area_km2(part) for part in geometry.geoms)
    return 0.0
