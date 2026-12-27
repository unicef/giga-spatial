"""Privacy-filtered ArtifactSummary builder and public-only top_cells helper.

Privacy rules enforced here (and cross-checked by ``ArtifactSummary``):
- Private column names > 64 chars or containing control characters become
  ``column_<n>``; ``column_name_map`` records the mapping for ``step.json``.
- Coordinate and ID columns never expose ``values`` or ``stats``.
- Categorical/string/bool columns expose ``values`` only when there are at most
  20 distinct non-null values; in private artifacts every distinct value must
  appear in at least 5 rows, or ``values`` is null for the entire column.
- Numeric columns expose ``stats`` (never ``values``):
  - ``median`` requires at least 5 non-null values (public and private).
  - In private artifacts, ``sum`` and ``mean`` also require at least 5 non-null
    values, and ``min`` and ``max`` are always null.
- ``bbox`` is exact for public artifacts and rounded outwards to 0.1 degrees
  for private artifacts.
- ``top_cells`` is always null for private artifacts.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from typing import Collection, Literal, Mapping, Optional, Sequence, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj

from gigaspatial.mcp.crs import WGS84, crs_authority_code
from gigaspatial.mcp.models import (
    MAX_DISTINCT_VALUES,
    MAX_PRIVATE_COLUMN_NAME_LENGTH,
    MIN_ROWS_FOR_PRIVATE_VALUE,
    MIN_VALUES_FOR_STATS,
    TOP_CELL_COUNT,
    ArtifactKind,
    ArtifactSummary,
    ColumnInfo,
    ColumnStats,
    GridMetric,
    TopCell,
    TopCells,
    sanitize_column_names,
)

_BBOX_QUANTUM = Decimal("0.1")

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_SPLIT_RE = re.compile(r"[^a-zA-Z0-9]+")

_COORDINATE_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "lat",
        "latitude",
        "lat_y",
        "latitude_y",
        "ylat",
        "y",
        "northing",
        "coord_y",
        "y_coord",
        "point_y",
        "lon",
        "lng",
        "long",
        "longitude",
        "lon_x",
        "long_x",
        "longitude_x",
        "xlon",
        "x",
        "easting",
        "coord_x",
        "x_coord",
        "point_x",
        "geom",
        "geometry",
        "wkt",
        "wkb",
        "coordinates",
        "coords",
        "latlon",
        "lat_lon",
        "lon_lat",
    }
)
_COORDINATE_TOKENS: frozenset[str] = frozenset(
    {"lat", "latitude", "lon", "lng", "longitude", "northing", "easting", "wkt", "wkb"}
)

_ID_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "id",
        "uid",
        "uuid",
        "guid",
        "fid",
        "gid",
        "oid",
        "objectid",
        "ogc_fid",
        "globalid",
        "zone_id",
        "poi_id",
        "h3",
        "h3_id",
        "h3_index",
        "s2_id",
        "origin",
        "target",
        "index",
    }
)
_ID_SUFFIX_TOKENS: frozenset[str] = frozenset({"id", "ids", "uuid", "guid", "fid", "gid", "oid"})


@dataclass(frozen=True)
class SummaryBuildResult:
    """Built ``ArtifactSummary`` alongside any private column-name mapping."""

    summary: ArtifactSummary
    column_name_map: dict[str, str]


def _tokenize_column_name(name: str) -> tuple[str, list[str]]:
    snake = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", name).strip().lower()
    tokens = [tok for tok in _TOKEN_SPLIT_RE.split(snake) if tok]
    return snake, tokens


def is_coordinate_column(name: str) -> bool:
    """Return True if ``name`` looks like a coordinate or geometry column."""
    normalized, tokens = _tokenize_column_name(name)
    if normalized in _COORDINATE_EXACT_NAMES:
        return True
    return any(tok in _COORDINATE_TOKENS for tok in tokens)


def is_id_column(name: str) -> bool:
    """Return True if ``name`` looks like a row or spatial identifier column."""
    normalized, tokens = _tokenize_column_name(name)
    if normalized in _ID_EXACT_NAMES:
        return True
    if not tokens:
        return False
    return tokens[-1] in _ID_SUFFIX_TOKENS or tokens[0] == "id"


def round_bbox_outwards(
    bbox: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Round a WGS84 ``(west, south, east, north)`` bbox outwards to 0.1 degrees."""
    west, south, east, north = bbox
    w = max(
        -180.0,
        float(Decimal(str(float(west))).quantize(_BBOX_QUANTUM, rounding=ROUND_FLOOR)),
    )
    s = max(
        -90.0,
        float(Decimal(str(float(south))).quantize(_BBOX_QUANTUM, rounding=ROUND_FLOOR)),
    )
    e = min(
        180.0,
        float(Decimal(str(float(east))).quantize(_BBOX_QUANTUM, rounding=ROUND_CEILING)),
    )
    n = min(
        90.0,
        float(Decimal(str(float(north))).quantize(_BBOX_QUANTUM, rounding=ROUND_CEILING)),
    )
    return (w, s, e, n)


def _is_geometry_series(series: pd.Series) -> bool:
    return isinstance(series, gpd.GeoSeries) or isinstance(
        series.dtype, gpd.array.GeometryDtype
    )


def _normalize_dtype(series: pd.Series) -> str:
    if _is_geometry_series(series):
        return "geometry"
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if isinstance(series.dtype, pd.CategoricalDtype):
        return "category"
    if pd.api.types.is_integer_dtype(series):
        return str(series.dtype)
    if pd.api.types.is_float_dtype(series):
        return str(series.dtype)
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_string_dtype(series):
        return "string"
    if series.dtype == object:
        non_null = series.dropna()
        if non_null.empty or non_null.map(lambda v: isinstance(v, str)).all():
            return "string"
    return str(series.dtype)


def _summarize_numeric_stats(
    series: pd.Series,
    *,
    private: bool,
) -> Optional[ColumnStats]:
    non_null = series.dropna()
    count = len(non_null)
    if count == 0:
        return None

    arr = non_null.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        return None

    few = count < MIN_VALUES_FOR_STATS
    if private:
        if few:
            return None
        return ColumnStats(
            sum=float(np.sum(arr)),
            mean=float(np.mean(arr)),
            median=float(np.median(arr)),
            min=None,
            max=None,
        )

    return ColumnStats(
        sum=float(np.sum(arr)),
        mean=float(np.mean(arr)),
        median=None if few else float(np.median(arr)),
        min=float(np.min(arr)),
        max=float(np.max(arr)),
    )


def _summarize_categorical_values(
    series: pd.Series,
    *,
    private: bool,
) -> Optional[dict[str, int]]:
    non_null = series.dropna()
    if non_null.empty:
        return None

    # Count distinct values before stringifying so mixed raw types (e.g. int 1
    # and str "1") cannot merge past the private 5-row k-anonymity floor.
    # List-typed or unhashable columns (such as Arrow list edge attributes)
    # cannot be summarized as discrete categorical counts.
    try:
        raw_counts = non_null.value_counts()
    except TypeError:
        return None
    if len(raw_counts) > MAX_DISTINCT_VALUES:
        return None

    raw_items = [(val, int(cnt)) for val, cnt in raw_counts.items()]
    if private and any(cnt < MIN_ROWS_FOR_PRIVATE_VALUE for _, cnt in raw_items):
        return None

    merged: dict[str, int] = {}
    for val, cnt in raw_items:
        key = str(val)
        if private and key in merged:
            return None
        merged[key] = merged.get(key, 0) + cnt

    if len(merged) > MAX_DISTINCT_VALUES:
        return None
    items = sorted(merged.items(), key=lambda pair: (-pair[1], pair[0]))
    return dict(items)


def _infer_geometry_type(
    gdf: gpd.GeoDataFrame,
) -> Optional[Literal["Point", "LineString", "Polygon"]]:
    valid = gdf.geometry[~(gdf.geometry.isna() | gdf.geometry.is_empty)]
    if valid.empty:
        return None
    geom_types = set(valid.geom_type.unique())
    if geom_types <= {"Point", "MultiPoint"}:
        return "Point"
    if geom_types <= {"LineString", "MultiLineString"}:
        return "LineString"
    if geom_types <= {"Polygon", "MultiPolygon"}:
        return "Polygon"
    return None


def _extract_wgs84_bbox(
    gdf: gpd.GeoDataFrame,
) -> Optional[tuple[float, float, float, float]]:
    valid = gdf.geometry[~(gdf.geometry.isna() | gdf.geometry.is_empty)]
    if valid.empty:
        return None
    if gdf.crs is not None and pyproj.CRS.from_user_input(gdf.crs) != WGS84:
        valid = valid.to_crs(WGS84)
    minx, miny, maxx, maxy = valid.total_bounds
    vals = (float(minx), float(miny), float(maxx), float(maxy))
    if not all(math.isfinite(v) for v in vals):
        return None
    return vals


def build_artifact_summary(
    df: Union[pd.DataFrame, gpd.GeoDataFrame],
    *,
    uri: str,
    kind: ArtifactKind,
    title: str,
    private: bool,
    data_path: str,
    script_path: Optional[str] = None,
    media_type: Literal["application/vnd.apache.parquet", "inode/directory"] = (
        "application/vnd.apache.parquet"
    ),
    derived_from: Optional[Sequence[str]] = None,
    units: Optional[Mapping[str, str]] = None,
    coordinate_columns: Collection[str] = (),
    id_columns: Collection[str] = (),
    geometry_type: Optional[Literal["Point", "LineString", "Polygon", "H3"]] = None,
    crs: Optional[str] = None,
    bbox: Optional[tuple[float, float, float, float]] = None,
) -> SummaryBuildResult:
    """Build a privacy-filtered ``ArtifactSummary`` for a DataFrame or GeoDataFrame."""
    is_gdf = isinstance(df, gpd.GeoDataFrame)
    active_geom_col = df.geometry.name if is_gdf else None

    attr_entries = [
        (idx, str(col))
        for idx, col in enumerate(df.columns)
        if col != active_geom_col
    ]
    attribute_cols = [name for _, name in attr_entries]
    display_names, column_name_map = sanitize_column_names(attribute_cols, private=private)

    coord_set = {str(c) for c in coordinate_columns}
    id_set = {str(c) for c in id_columns}
    units_map = dict(units) if units is not None else {}

    column_infos: list[ColumnInfo] = []
    for (col_idx, real_name), display_name in zip(attr_entries, display_names):
        series = df.iloc[:, col_idx]
        null_count = int(series.isna().sum())
        dtype_str = _normalize_dtype(series)
        unit = units_map.get(real_name)

        protected = (
            _is_geometry_series(series)
            or real_name in coord_set
            or real_name in id_set
            or is_coordinate_column(real_name)
            or is_id_column(real_name)
        )

        values: Optional[dict[str, int]] = None
        stats: Optional[ColumnStats] = None

        if not protected:
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                stats = _summarize_numeric_stats(series, private=private)
            else:
                values = _summarize_categorical_values(series, private=private)

        column_infos.append(
            ColumnInfo(
                name=display_name,
                dtype=dtype_str,
                null_count=null_count,
                unit=unit,
                values=values,
                stats=stats,
            )
        )

    resolved_geom_type = geometry_type
    if resolved_geom_type is None:
        if kind == "h3_view":
            resolved_geom_type = "H3"
        elif is_gdf:
            resolved_geom_type = _infer_geometry_type(df)

    resolved_crs = crs
    if resolved_crs is None and is_gdf and df.crs is not None:
        resolved_crs = crs_authority_code(df.crs)

    raw_bbox = bbox
    if raw_bbox is None and is_gdf:
        raw_bbox = _extract_wgs84_bbox(df)
    resolved_bbox = (
        round_bbox_outwards(raw_bbox) if (raw_bbox is not None and private) else raw_bbox
    )

    summary = ArtifactSummary(
        uri=uri,
        kind=kind,
        title=title,
        private=private,
        data_path=data_path,
        script_path=script_path,
        media_type=media_type,
        row_count=len(df),
        geometry_type=resolved_geom_type,
        crs=resolved_crs,
        bbox=resolved_bbox,
        columns=column_infos,
        derived_from=list(derived_from) if derived_from is not None else [],
    )
    return SummaryBuildResult(summary=summary, column_name_map=column_name_map)


def compute_top_cells(
    df: pd.DataFrame,
    metrics: Sequence[GridMetric],
    *,
    private: bool,
    zone_id_column: str = "zone_id",
    limit: int = TOP_CELL_COUNT,
) -> Optional[list[TopCells]]:
    """Compute top H3 cells per metric for public artifacts; always None when private.

    Cells with null values are omitted. Ordering is highest value first, with
    ties broken ascending by ``zone_id``.
    """
    if private:
        return None

    results: list[TopCells] = []
    for metric in metrics:
        if metric not in df.columns:
            continue
        subset = df[[zone_id_column, metric]].dropna()
        rows: list[tuple[str, float]] = []
        for zone_id, val in zip(subset[zone_id_column], subset[metric]):
            fval = float(val)
            if math.isfinite(fval):
                rows.append((str(zone_id), fval))
        rows.sort(key=lambda item: (-item[1], item[0]))
        top_rows = [TopCell(zone_id=zid, value=val) for zid, val in rows[:limit]]
        results.append(TopCells(metric=metric, cells=top_rows))
    return results
