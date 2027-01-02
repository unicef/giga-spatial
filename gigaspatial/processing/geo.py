"""
Geospatial processing utilities.
Provides robust helpers for Coordinate Reference System (CRS) management,
coordinate detection, spatial joins, buffering, and geometry simplification.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import pyproj
from shapely import wkt
from shapely.geometry import MultiPolygon, Polygon, base
from typing import Any, Literal, List, Tuple, Optional, Union, Dict
import re

from gigaspatial.core.io.data_store import DataStore
from gigaspatial.config import config
from gigaspatial.processing.geodesy import EARTH_RADIUS_M, haversine

LOGGER = config.get_logger("GigaSpatialProcessing")

__all__ = [
    "estimate_utm_crs_with_fallback",
    "detect_coordinate_columns",
    "convert_to_geodataframe",
    "buffer_geodataframe",
    "add_spatial_jitter",
    "get_centroids",
    "add_area_in_meters",
    "simplify_geometries",
    "map_points_within_polygons",
    "calculate_distance",
    "aggregate_points_to_zones",
    "annotate_with_admin_regions",
    "aggregate_polygons_to_zones",
    "calculate_pixels_at_location",
    "calculate_bbox_pixel_size",
]


def estimate_utm_crs_with_fallback(
    gdf: gpd.GeoDataFrame,
    logger=LOGGER,
    fallback_crs: str = "EPSG:3857",
):
    """
    Robustly estimate an appropriate UTM CRS for a GeoDataFrame.

    This helper wraps ``GeoDataFrame.estimate_utm_crs`` and falls back to a
    configurable CRS (default: Web Mercator) when estimation fails or returns
    ``None``.

    Args:
        gdf: Input GeoDataFrame used to estimate a suitable UTM CRS.
        logger: Optional logger used to emit warnings when falling back.
        fallback_crs: CRS to use when UTM estimation fails. Defaults to "EPSG:3857".

    Returns:
        A CRS object or string suitable for ``GeoDataFrame.to_crs``.
    """
    if gdf is None or gdf.empty:
        if logger is not None:
            logger.warning(
                "UTM CRS estimation requested for an empty GeoDataFrame; "
                f"falling back to {fallback_crs}."
            )
        return fallback_crs

    try:
        utm_crs = gdf.estimate_utm_crs()
    except Exception as e:
        if logger is not None:
            logger.warning(
                f"UTM CRS estimation failed, using fallback CRS {fallback_crs}. "
                f"Error: {e}"
            )
        utm_crs = None

    if not utm_crs:
        if logger is not None:
            logger.warning(
                f"UTM CRS estimation returned None, using fallback CRS {fallback_crs}."
            )
        utm_crs = fallback_crs

    return utm_crs


def detect_coordinate_columns(
    data, lat_keywords=None, lon_keywords=None, case_sensitive=False
) -> Tuple[str, str]:
    """
    Detect latitude and longitude columns using keyword matching.

    Args:
        data: DataFrame to search for coordinate columns.
        lat_keywords: Keywords for identifying latitude columns.
        lon_keywords: Keywords for identifying longitude columns.
        case_sensitive: Whether to perform case-sensitive matching.

    Returns:
        Tuple of (latitude_column_name, longitude_column_name).

    Raises:
        ValueError: If no unique pair of latitude/longitude columns can be found.
        TypeError: If input data is not a pandas DataFrame.
    """

    # Default keywords if none provided
    default_lat = [
        "latitude",
        "lat",
        "y",
        "lat_",
        "lat(s)",
        "_lat",
        "ylat",
        "latitude_y",
    ]
    default_lon = [
        "longitude",
        "lon",
        "long",
        "x",
        "lon_",
        "lon(e)",
        "long(e)",
        "_lon",
        "xlon",
        "longitude_x",
    ]

    lat_keywords = lat_keywords or default_lat
    lon_keywords = lon_keywords or default_lon

    # Input validation
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if not data.columns.is_unique:
        raise ValueError("DataFrame contains duplicate column names")

    def create_pattern(keywords):
        """Create regex pattern from keywords."""
        return "|".join(rf"\b{re.escape(keyword)}\b" for keyword in keywords)

    def find_matching_columns(columns, pattern, case_sensitive) -> List:
        """Find columns matching the pattern."""
        flags = 0 if case_sensitive else re.IGNORECASE
        return [col for col in columns if re.search(pattern, col, flags=flags)]

    try:
        # Create patterns
        lat_pattern = create_pattern(lat_keywords)
        lon_pattern = create_pattern(lon_keywords)

        # Find matching columns
        lat_cols = find_matching_columns(data.columns, lat_pattern, case_sensitive)
        lon_cols = find_matching_columns(data.columns, lon_pattern, case_sensitive)

        # Remove any longitude matches from latitude columns and vice versa
        overlap = set(lat_cols) & set(lon_cols)
        lat_cols = [col for col in lat_cols if col not in overlap]
        lon_cols = [col for col in lon_cols if col not in overlap]

        # Detailed error messages based on what was found
        if not lat_cols and not lon_cols:
            columns_list = "\n".join(f"- {col}" for col in data.columns)
            raise ValueError(
                f"No latitude or longitude columns found. Available columns are:\n{columns_list}\n"
                f"Consider adding more keywords or checking column names."
            )

        if not lat_cols:
            found_lons = ", ".join(lon_cols)
            raise ValueError(
                f"Found longitude columns ({found_lons}) but no latitude columns. "
                "Check latitude keywords or column names."
            )

        if not lon_cols:
            found_lats = ", ".join(lat_cols)
            raise ValueError(
                f"Found latitude columns ({found_lats}) but no longitude columns. "
                "Check longitude keywords or column names."
            )

        if len(lat_cols) > 1 or len(lon_cols) > 1:
            raise ValueError(
                f"Multiple possible coordinate columns found:\n"
                f"Latitude candidates: {lat_cols}\n"
                f"Longitude candidates: {lon_cols}\n"
                "Please specify more precise keywords."
            )

        return lat_cols[0], lon_cols[0]

    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"Error detecting coordinate columns: {str(e)}")


def convert_to_geodataframe(
    data: pd.DataFrame, lat_col: str = None, lon_col: str = None, crs="EPSG:4326"
) -> gpd.GeoDataFrame:
    """
    Convert a pandas DataFrame to a GeoDataFrame.

    Supports conversion from latitude/longitude columns or WKT/geometry columns.

    Args:
        data: Input DataFrame.
        lat_col: Name of the latitude column.
        lon_col: Name of the longitude column.
        crs: Coordinate Reference System. Defaults to 'EPSG:4326'.

    Returns:
        A GeoDataFrame containing the input data with a geometry column.

    Raises:
        TypeError: If input is not a pandas DataFrame.
        ValueError: If required columns are missing or invalid.
    """

    # Input validation
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input 'data' must be a pandas DataFrame")

    # Create a copy to avoid modifying the input
    df = data.copy()

    try:
        if "geometry" not in df.columns:
            # If column names not provided, try to detect them
            if lat_col is None or lon_col is None:
                try:
                    detected_lat, detected_lon = detect_coordinate_columns(df)
                    lat_col = lat_col or detected_lat
                    lon_col = lon_col or detected_lon
                except ValueError as e:
                    raise ValueError(
                        f"Could not automatically detect coordinate columns and no "
                        f"'geometry' column found. Error: {str(e)}"
                    )

            # Validate latitude/longitude columns exist
            if lat_col not in df.columns or lon_col not in df.columns:
                raise ValueError(
                    f"Could not find columns: {lat_col} and/or {lon_col} in the DataFrame"
                )

            # Check for missing values
            if df[lat_col].isna().any() or df[lon_col].isna().any():
                raise ValueError(
                    f"Missing values found in {lat_col} and/or {lon_col} columns"
                )

            # Create geometry from lat/lon
            geometry = gpd.points_from_xy(x=df[lon_col], y=df[lat_col])

        else:
            # Check if geometry column already contains valid geometries
            if df["geometry"].apply(lambda x: isinstance(x, base.BaseGeometry)).all():
                geometry = df["geometry"]
            elif df["geometry"].apply(lambda x: isinstance(x, str)).all():
                # Convert WKT strings to geometry objects
                geometry = df["geometry"].apply(wkt.loads)
            else:
                raise ValueError(
                    "Invalid geometry format: contains mixed or unsupported types"
                )

        # drop the WKT column if conversion was done
        if (
            "geometry" in df.columns
            and not df["geometry"]
            .apply(lambda x: isinstance(x, base.BaseGeometry))
            .all()
        ):
            df = df.drop(columns=["geometry"])

        return gpd.GeoDataFrame(df, geometry=geometry, crs=crs)

    except Exception as e:
        raise RuntimeError(f"Error converting to GeoDataFrame: {str(e)}")


def buffer_geodataframe(
    gdf: gpd.GeoDataFrame,
    buffer_distance_meters: Union[float, np.array, pd.Series],
    cap_style: Literal["round", "square", "flat"] = "round",
    copy=True,
) -> gpd.GeoDataFrame:
    """
    Buffer a GeoDataFrame with a distance in meters.

    Automatically handles UTM transformation for accurate buffering.

    Args:
        gdf: The GeoDataFrame to be buffered.
        buffer_distance_meters: The buffer distance.
        cap_style: Style of caps ('round', 'square', 'flat').
        copy: Whether to create a copy of the input.

    Returns:
        The buffered GeoDataFrame in the original CRS.
    """

    # Input validation
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError("Input must be a GeoDataFrame")

    if cap_style not in ["round", "square", "flat"]:
        raise ValueError("cap_style must be round, flat or square.")

    if gdf.crs is None:
        raise ValueError("Input GeoDataFrame must have a defined CRS")

    # Create a copy if requested
    gdf_work = gdf.copy() if copy else gdf

    # Store input CRS
    input_crs = gdf_work.crs

    try:
        utm_crs = estimate_utm_crs_with_fallback(gdf_work, logger=LOGGER)

        # Transform to UTM, create buffer, and transform back
        gdf_work = gdf_work.to_crs(utm_crs)
        gdf_work["geometry"] = gdf_work["geometry"].buffer(
            distance=buffer_distance_meters, cap_style=cap_style
        )
        gdf_work = gdf_work.to_crs(input_crs)

        return gdf_work

    except Exception as e:
        raise RuntimeError(f"Error during buffering operation: {str(e)}")


def add_spatial_jitter(
    df: pd.DataFrame,
    columns: List[str] = ["latitude", "longitude"],
    amount: float = 0.0001,
    seed=None,
    copy=True,
) -> pd.DataFrame:
    """
    Add random jitter to duplicated coordinates to separate overlapping points.

    Args:
        df: DataFrame containing coordinates.
        columns: Column names to jitter.
        amount: Amount of jitter to add.
        seed: Random seed for reproducibility.
        copy: Whether to create a copy of the input DataFrame.

    Returns:
        DataFrame with jittered coordinates.

    Raises:
        ValueError: If columns don't exist or amount is invalid.
        TypeError: If input types are incorrect.
    """

    # Input validation
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if not all(col in df.columns for col in columns):
        raise ValueError(f"Not all columns {columns} found in DataFrame")

    # Handle jitter amounts
    if isinstance(amount, (int, float)):
        if amount <= 0:
            raise ValueError("Jitter amount must be positive")
        jitter_amounts = {col: amount for col in columns}
    elif isinstance(amount, dict):
        if not all(col in amount for col in columns):
            raise ValueError("Must specify jitter amount for each column")
        if not all(amt > 0 for amt in amount.values()):
            raise ValueError("All jitter amounts must be positive")
        jitter_amounts = amount
    else:
        raise TypeError("amount must be a number or dictionary")

    # Create copy if requested
    df_work = df.copy() if copy else df

    # Set random seed if provided
    if seed is not None:
        np.random.seed(seed)

    try:
        # Find duplicated coordinates
        duplicate_mask = df_work.duplicated(subset=columns, keep=False)
        n_duplicates = duplicate_mask.sum()

        if n_duplicates > 0:
            # Add jitter to each column separately
            for col in columns:
                jitter = np.random.uniform(
                    low=-jitter_amounts[col],
                    high=jitter_amounts[col],
                    size=n_duplicates,
                )
                df_work.loc[duplicate_mask, col] += jitter

            # Validate results (ensure no remaining duplicates)
            if df_work.duplicated(subset=columns, keep=False).any():
                # If duplicates remain, recursively add more jitter
                df_work = add_spatial_jitter(
                    df_work,
                    columns=columns,
                    amount={col: amt * 2 for col, amt in jitter_amounts.items()},
                    seed=seed,
                    copy=False,
                )

        return df_work

    except Exception as e:
        raise RuntimeError(f"Error during jittering operation: {str(e)}")


def get_centroids(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Calculate the centroids of a (Multi)Polygon GeoDataFrame.

    Args:
        gdf: GeoDataFrame containing (Multi)Polygon geometries.

    Returns:
        A new GeoDataFrame with Point geometries representing the centroids.

    Raises:
        ValueError: If the input GeoDataFrame contains non-polygon geometries.
    """
    # Validate input geometries
    if not all(gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])):
        raise ValueError(
            "Input GeoDataFrame must contain only Polygon or MultiPolygon geometries."
        )

    # Calculate centroids
    centroids = gdf.copy()
    centroids["geometry"] = centroids.geometry.centroid

    return centroids


def add_area_in_meters(
    gdf: gpd.GeoDataFrame, area_column_name: str = "area_in_meters"
) -> gpd.GeoDataFrame:
    """
    Calculate the area of geometries in square meters and add it as a new column.

    Automatically handles UTM transformation for accurate area calculation.

    Args:
        gdf: GeoDataFrame containing (Multi)Polygon geometries.
        area_column_name: Name of the new column.

    Returns:
        The input GeoDataFrame with an additional area column.

    Raises:
        ValueError: If the input GeoDataFrame contains non-polygon geometries.
    """
    # Validate input geometries
    if not all(gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])):
        raise ValueError(
            "Input GeoDataFrame must contain only Polygon or MultiPolygon geometries."
        )

    # Create a copy of the GeoDataFrame to avoid modifying the original
    gdf_with_area = gdf.copy()

    # Calculate the UTM CRS for accurate area calculation
    utm_crs = estimate_utm_crs_with_fallback(gdf_with_area, logger=LOGGER)

    # Transform to UTM CRS and calculate the area in square meters
    gdf_with_area[area_column_name] = gdf_with_area.to_crs(utm_crs).geometry.area

    return gdf_with_area


def simplify_geometries(
    gdf: gpd.GeoDataFrame,
    tolerance: float = 0.01,
    preserve_topology: bool = True,
    geometry_column: str = "geometry",
) -> gpd.GeoDataFrame:
    """
    Simplify geometries to reduce file size and improve performance.

    Args:
        gdf: GeoDataFrame containing geometries to simplify.
        tolerance: Tolerance for simplification.
        preserve_topology: Whether to preserve topology.
        geometry_column: Name of the geometry column.

    Returns:
        A new GeoDataFrame with simplified geometries.

    Raises:
        ValueError: If geometry column is missing or invalid.
    """

    # Check if the specified geometry column exists
    if geometry_column not in gdf.columns:
        raise ValueError(
            f"Geometry column '{geometry_column}' not found in the GeoDataFrame."
        )

    # Check if the specified column contains geometries
    if not gpd.GeoSeries(gdf[geometry_column]).is_valid.all():
        raise TypeError(
            f"Geometry column '{geometry_column}' contains invalid geometries."
        )

    # Simplify geometries (non-destructive)
    gdf_simplified = gdf.copy()
    gdf_simplified[geometry_column] = gdf_simplified[geometry_column].simplify(
        tolerance=tolerance, preserve_topology=preserve_topology
    )

    return gdf_simplified


def map_points_within_polygons(base_points_gdf, polygon_gdf):
    """
    Map whether each point is within any polygon.

    Args:
        base_points_gdf: GeoDataFrame containing points.
        polygon_gdf: GeoDataFrame containing polygons.

    Returns:
        A new GeoDataFrame copied from `base_points_gdf` with an additional
        `is_within` boolean column.

    Raises:
        ValueError: If geometries are invalid or match is impossible (CRS mismatch).
    """
    # Validate input GeoDataFrames
    if not all(base_points_gdf.geometry.geom_type == "Point"):
        raise ValueError("`base_points_gdf` must contain only Point geometries.")
    if not all(polygon_gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])):
        raise ValueError(
            "`polygon_gdf` must contain only Polygon or MultiPolygon geometries."
        )

    if not base_points_gdf.crs == polygon_gdf.crs:
        raise ValueError("CRS of `base_points_gdf` and `polygon_gdf` must match.")

    result = base_points_gdf.copy()

    # Perform spatial join to check if points fall within any polygon
    joined_gdf = gpd.sjoin(
        result, polygon_gdf[["geometry"]], how="left", predicate="within"
    )

    # Add `is_within` column to the copied GeoDataFrame
    result["is_within"] = result.index.isin(
        set(joined_gdf.index[~joined_gdf.index_right.isna()])
    )

    return result


def calculate_distance(lat1, lon1, lat2, lon2, R=EARTH_RADIUS_M):
    """
    Calculate the great-circle distance between points on a spherical Earth.

    Inputs are decimal degrees, as scalars or arrays. Pandas Series pair up by
    position, not by index. The haversine term is clamped to 1, so points on
    opposite sides of the Earth return half the circumference.

    Args:
        lat1: Latitude of point 1.
        lon1: Longitude of point 1.
        lat2: Latitude of point 2.
        lon2: Longitude of point 2.
        R: Earth radius in meters. Defaults to 6,371,009 m, the radius osmnx
            uses for road lengths, so distances match spatial network lengths.
            Pass 6_371_000.0 for the values earlier releases returned.

    Returns:
        Distance in meters.
    """
    return haversine(lat1, lon1, lat2, lon2, earth_radius_m=R)


# Map point-to-zone predicates to their zone-to-point equivalents for
# points.sindex.query(zones.geometry, predicate=...).
# "within" stays on gpd.sjoin, which already indexes the left frame (points)
# and queries with the right frame (zones) under "contains".
# Unmapped predicates ("contains_properly", "dwithin", unknown values) also
# stay on gpd.sjoin so their behaviour and errors do not change.
_REVERSED_POINT_ZONE_PREDICATES: Dict[str, str] = {
    "intersects": "intersects",
    "covered_by": "covers",
    "covers": "covered_by",
    "contains": "within",
    "touches": "touches",
    "crosses": "crosses",
    "overlaps": "overlaps",
}


def _match_points_to_zones(
    points_gdf: gpd.GeoDataFrame,
    minimal_zones: gpd.GeoDataFrame,
    zone_id_column: str,
    point_zone_predicate: str,
    value_columns: Optional[List[str]],
) -> pd.DataFrame:
    """Match points to zones, indexing points when the predicate can be inverted."""
    reversed_predicate = (
        _REVERSED_POINT_ZONE_PREDICATES.get(point_zone_predicate)
        if isinstance(point_zone_predicate, str)
        else None
    )
    if reversed_predicate is None or zone_id_column in points_gdf.columns:
        return gpd.sjoin(
            points_gdf, minimal_zones, how="inner", predicate=point_zone_predicate
        )

    if len(minimal_zones) and len(points_gdf) and points_gdf.sindex:
        zone_idx, point_idx = points_gdf.sindex.query(
            minimal_zones.geometry,
            predicate=reversed_predicate,
            sort=False,
        )
    else:
        zone_idx = np.array([], dtype=np.intp)
        point_idx = np.array([], dtype=np.intp)

    if value_columns is None:
        return pd.DataFrame(
            {
                zone_id_column: minimal_zones[zone_id_column]
                .iloc[zone_idx]
                .reset_index(drop=True)
            }
        )

    # Restore point-positional order so order-sensitive aggregations such as
    # "first" and "last" match gpd.sjoin(points, zones).
    if len(point_idx) > 1:
        order = np.argsort(point_idx, kind="stable")
        point_idx = point_idx[order]
        zone_idx = zone_idx[order]

    joined = points_gdf[value_columns].iloc[point_idx].reset_index(drop=True)
    joined[zone_id_column] = (
        minimal_zones[zone_id_column].iloc[zone_idx].reset_index(drop=True)
    )
    return joined


def aggregate_points_to_zones(
    points: Union[pd.DataFrame, gpd.GeoDataFrame],
    zones: gpd.GeoDataFrame,
    value_columns: Optional[Union[str, List[str]]] = None,
    aggregation: Union[str, Dict[str, str]] = "count",
    point_zone_predicate: str = "within",
    zone_id_column: str = "zone_id",
    output_suffix: str = "",
    drop_geometry: bool = False,
) -> gpd.GeoDataFrame:
    """
    Aggregate point data to zones with flexible aggregation methods.

    When ``aggregation="count"`` and ``value_columns`` is omitted, outputs
    ``point_count`` (with ``output_suffix`` appended). When ``value_columns``
    is provided, counts or aggregates non-null values into each column.

    For zones with no overlapping points, including categorical zone IDs:
    - ``"count"`` aggregation fills missing values with ``0``.
    - All other aggregations fill missing values with ``np.nan``.

    Args:
        points: Point data to aggregate.
        zones: Zones to aggregate points to.
        value_columns: Column(s) containing values to aggregate.
        aggregation: Aggregation method(s) to use.
        point_zone_predicate: Spatial predicate (e.g., 'within', 'intersects').
        zone_id_column: Column in zones containing zone identifiers.
        output_suffix: Suffix to add to output column names.
        drop_geometry: Whether to drop the geometry column from output.

    Returns:
        Zones with aggregated point values.

    Raises:
        TypeError: If zones is not a GeoDataFrame or aggregation is invalid.
        ValueError: If columns are missing or metadata is inconsistent.
    """
    # --- Input validation ---
    if not isinstance(zones, gpd.GeoDataFrame):
        raise TypeError("zones must be a GeoDataFrame")

    if zone_id_column not in zones.columns:
        raise ValueError(f"Zone ID column '{zone_id_column}' not found in zones")

    # --- Normalise points ---
    points_gdf = (
        convert_to_geodataframe(points)
        if not isinstance(points, gpd.GeoDataFrame)
        else points.copy()
    )

    # --- CRS alignment ---
    if points_gdf.crs != zones.crs:
        points_gdf = points_gdf.to_crs(zones.crs)

    # --- Normalise value_columns ---
    if isinstance(value_columns, str):
        value_columns = [value_columns]

    if value_columns is not None:
        missing_cols = [col for col in value_columns if col not in points_gdf.columns]
        if missing_cols:
            raise ValueError(f"Value columns not found in points data: {missing_cols}")

    # --- Build agg_funcs and per-output-column method lookup ---
    agg_funcs: Dict[str, str] = {}
    # Maps output column name → aggregation method for fill-value decisions
    agg_method_for_output_col: Dict[str, str] = {}

    if isinstance(aggregation, str):
        if aggregation == "count" and not value_columns:
            agg_funcs["__count"] = "count"
        elif value_columns is not None:
            agg_funcs = {col: aggregation for col in value_columns}
            agg_method_for_output_col = {
                f"{col}{output_suffix}": aggregation for col in value_columns
            }
        else:
            raise ValueError(
                "value_columns must be specified for aggregation methods other than 'count'"
            )
    elif isinstance(aggregation, dict):
        if value_columns is None:
            raise ValueError(
                "value_columns must be specified when using a dict of aggregation methods"
            )
        missing_aggs = [col for col in value_columns if col not in aggregation]
        extra_aggs = [col for col in aggregation if col not in value_columns]
        if missing_aggs:
            raise ValueError(f"Missing aggregation methods for columns: {missing_aggs}")
        if extra_aggs:
            raise ValueError(
                f"Aggregation methods specified for columns not in value_columns: {extra_aggs}"
            )
        agg_funcs = dict(aggregation)
        agg_method_for_output_col = {
            f"{col}{output_suffix}": method for col, method in aggregation.items()
        }
    else:
        raise TypeError("aggregation must be a str or dict")

    # --- Spatial join ---
    result = zones.copy()
    minimal_zones = zones[[zone_id_column, "geometry"]]
    joined = _match_points_to_zones(
        points_gdf,
        minimal_zones,
        zone_id_column=zone_id_column,
        point_zone_predicate=point_zone_predicate,
        value_columns=None if "__count" in agg_funcs else list(agg_funcs),
    )

    # --- Aggregation ---
    if "__count" in agg_funcs:
        counts = (
            joined.groupby(zone_id_column, observed=True)
            .size()
            .reset_index(name=f"point_count{output_suffix}")
        )
        result = result.merge(counts, on=zone_id_column, how="left")
        result[f"point_count{output_suffix}"] = (
            result[f"point_count{output_suffix}"].fillna(0).astype(int)
        )
    else:
        # Drop geometry before non-count aggregations to avoid errors
        if "geometry" in joined.columns:
            joined = joined.drop(columns=["geometry"])

        # Unobserved categories would give unmatched zones a sum of zero.
        aggregated = (
            joined.groupby(zone_id_column, observed=True).agg(agg_funcs).reset_index()
        )

        # Flatten MultiIndex columns produced by some pandas agg paths
        if isinstance(aggregated.columns, pd.MultiIndex):
            aggregated.columns = [
                (
                    f"{col[0]}_{col[1]}{output_suffix}"
                    if col[0] != zone_id_column
                    else zone_id_column
                )
                for col in aggregated.columns
            ]
        else:
            # Single-level: rename value columns to include suffix
            aggregated = aggregated.rename(
                columns={
                    col: f"{col}{output_suffix}"
                    for col in aggregated.columns
                    if col != zone_id_column
                }
            )

        result = result.merge(aggregated, on=zone_id_column, how="left")

        # -------------------------------------------------------
        # Fill with 0 only for 'count', NaN for everything
        # else so zones with no overlapping points are distinguishable
        # from zones whose true aggregated value is zero.
        # -------------------------------------------------------
        for col in result.columns:
            if col in (zone_id_column, "geometry"):
                continue
            if not pd.api.types.is_numeric_dtype(result[col]):
                continue
            method = agg_method_for_output_col.get(col, "")
            fill_value = 0 if method == "count" else np.nan
            result[col] = result[col].fillna(fill_value)

    if drop_geometry:
        result = result.drop(columns=["geometry"])

    return result


def annotate_with_admin_regions(
    gdf: gpd.GeoDataFrame,
    country_code: str,
    data_store: Optional[DataStore] = None,
    admin_id_column_suffix="",
) -> gpd.GeoDataFrame:
    """
    Annotate a GeoDataFrame with administrative region information.

    Performs a spatial join between the input points and administrative boundaries
    at levels 1 and 2, returning a new GeoDataFrame with one row per input point
    in the original row order and with the original index. The input GeoDataFrame
    is not mutated.

    When a point intersects multiple administrative boundaries (for example on a
    shared border or overlapping boundary), ties are resolved deterministically
    by sorting candidate matches ascending by
    ``(admin1_id<suffix>, admin2_id<suffix>)`` with missing IDs sorted last and
    keeping the first match. Pre-existing ``admin1_id<suffix>`` or
    ``admin2_id<suffix>`` columns on the input are dropped from the working copy
    with a warning before the spatial join.

    Args:
        gdf: GeoDataFrame containing points to annotate.
        country_code: ISO country code for administrative boundaries.
        data_store: Optional DataStore for loading boundary data.
        admin_id_column_suffix: Optional suffix for admin ID columns.

    Returns:
        A new GeoDataFrame with added administrative region columns
        (admin1, admin2, and their ID columns), preserving the input order and
        index.

    Raises:
        TypeError: If gdf is not a GeoDataFrame.
    """
    from gigaspatial.handlers.boundaries import AdminBoundaries

    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError("gdf must be a GeoDataFrame")

    if gdf.empty:
        LOGGER.warning("Empty GeoDataFrame provided, returning as-is")
        return gdf.copy()

    admin1_id_col = f"admin1_id{admin_id_column_suffix}"
    admin2_id_col = f"admin2_id{admin_id_column_suffix}"

    # read country admin data
    admin1_data = AdminBoundaries.create(
        country_code=country_code, admin_level=1, data_store=data_store
    ).to_geodataframe()

    admin1_data.rename(
        columns={"boundary_id": admin1_id_col, "name": "admin1"},
        inplace=True,
    )
    admin1_data = admin1_data[[admin1_id_col, "admin1", "geometry"]]

    admin2_data = AdminBoundaries.create(
        country_code=country_code, admin_level=2, data_store=data_store
    ).to_geodataframe()

    admin2_data.rename(
        columns={
            "boundary_id": admin2_id_col,
            "parent_id": admin1_id_col,
            "name": "admin2",
        },
        inplace=True,
    )
    admin2_data = admin2_data[
        [
            admin2_id_col,
            "admin2",
            admin1_id_col,
            "geometry",
        ]
    ]

    # Join dataframes based on admin1_id
    admin_data = admin2_data.merge(
        admin1_data,
        left_on=admin1_id_col,
        right_on=admin1_id_col,
        how="outer",
    )

    admin_data["geometry"] = admin_data.apply(
        lambda x: x.geometry_x if x.geometry_x else x.geometry_y, axis=1
    )

    admin_data = gpd.GeoDataFrame(
        admin_data.drop(columns=["geometry_x", "geometry_y"]),
        geometry="geometry",
        crs=4326,
    )

    admin_data[admin2_id_col] = admin_data[admin2_id_col].replace({np.nan: None})

    # Work on a copy so caller's GeoDataFrame (including CRS) is never mutated
    orig_index = gdf.index.copy()
    work_gdf = gdf.copy()

    if work_gdf.crs is None:
        LOGGER.warning("Input GeoDataFrame has no CRS, assuming EPSG:4326")
        work_gdf = work_gdf.set_crs(epsg=4326)
    elif work_gdf.crs != "EPSG:4326":
        LOGGER.info(f"Reprojecting from {work_gdf.crs} to EPSG:4326")
        work_gdf = work_gdf.to_crs(epsg=4326)

    # Drop pre-existing admin ID columns on the working copy so sjoin does not
    # suffix them into _left/_right and break tie-breaking.
    existing_admin_cols = [
        col for col in (admin1_id_col, admin2_id_col) if col in work_gdf.columns
    ]
    if existing_admin_cols:
        LOGGER.warning(
            f"Input GeoDataFrame already contains admin columns {existing_admin_cols}; "
            "dropping them before spatial join."
        )
        work_gdf = work_gdf.drop(columns=existing_admin_cols)

    # Use a monotonic positional index during the join so non-default or
    # duplicate caller indices remain aligned and in input order.
    work_gdf = work_gdf.reset_index(drop=True)

    # spatial join gdf to admins
    gdf_w_admins = work_gdf.sjoin(
        admin_data,
        how="left",
        predicate="intersects",
    )

    # Check for duplicates caused by points intersecting multiple polygons
    if len(gdf_w_admins) != len(work_gdf):
        LOGGER.warning(
            "Some points intersect multiple administrative boundaries. Resolving conflicts..."
        )
        sort_frame = pd.DataFrame(
            {
                "pos": gdf_w_admins.index.to_numpy(),
                "a1": gdf_w_admins[admin1_id_col].to_numpy(),
                "a2": gdf_w_admins[admin2_id_col].to_numpy(),
            }
        )
        keep_ilocs = (
            sort_frame.sort_values(
                by=["pos", "a1", "a2"],
                ascending=True,
                na_position="last",
                kind="mergesort",
            )
            .drop_duplicates(subset=["pos"], keep="first")
            .index.to_numpy()
        )
        gdf_w_admins = gdf_w_admins.iloc[keep_ilocs]

    # Drop join helper column and restore caller's index
    gdf_w_admins = gdf_w_admins.drop(columns="index_right")
    gdf_w_admins.index = orig_index

    return gdf_w_admins


def aggregate_polygons_to_zones(
    polygons: Union[pd.DataFrame, gpd.GeoDataFrame],
    zones: gpd.GeoDataFrame,
    value_columns: Optional[Union[str, List[str]]] = None,
    aggregation: Optional[Union[str, Dict[str, str]]] = None,
    predicate: Literal["intersects", "within", "fractional"] = "intersects",
    zone_id_column: str = "zone_id",
    output_suffix: str = "",
    drop_geometry: bool = False,
    output_column: Optional[str] = None,
) -> Union[gpd.GeoDataFrame, pd.DataFrame]:
    """
    Aggregates polygon data to zones based on a spatial relationship.

    When ``value_columns`` is ``None`` and ``aggregation`` is ``"count"``
    (the default when ``value_columns`` is omitted), counts polygons per zone
    into ``output_column`` or ``f"polygon_count{output_suffix}"`` without
    mutating the input ``polygons`` GeoDataFrame.

    Zones with no matching polygons have a count of zero and a missing sum,
    including when the zone IDs are categorical.

    Under ``predicate="fractional"``, each polygon's values are scaled by the
    share of its area overlapping each zone, so only ``aggregation="sum"`` is
    supported when ``value_columns`` are given (other methods raise
    ``ValueError``). Invalid polygons are repaired with ``make_valid()`` before
    measuring source area, keeping only polygonal parts; polygons left with
    zero area are skipped with a warning.

    Args:
        polygons: Polygon data to aggregate.
        zones: Target zones.
        value_columns: Column(s) in polygons with values to aggregate, or
            ``None`` to count polygons per zone.
        aggregation: Aggregation method(s) to use (str or dict). Defaults to
            ``"count"`` when ``value_columns`` is ``None`` and ``"sum"``
            otherwise. Only ``"sum"`` is allowed when ``predicate="fractional"``
            and ``value_columns`` are given.
        predicate: Spatial relationship ('intersects', 'within', 'fractional').
        zone_id_column: Unique identifier column in zones.
        output_suffix: Suffix for output columns.
        drop_geometry: Whether to drop the geometry column.
        output_column: Explicit name for a single output column (overrides
            ``value_columns`` / ``"polygon_count"`` and ``output_suffix``).

    Returns:
        The zones GeoDataFrame (or DataFrame if ``drop_geometry=True``) with
        aggregated values.

    Raises:
        TypeError: If polygons/zones are not GeoDataFrames or aggregation is invalid.
        ValueError: If columns or predicates are invalid.
    """
    # --- Input validation ---
    if not isinstance(zones, gpd.GeoDataFrame):
        raise TypeError("zones must be a GeoDataFrame")

    if zones.empty:
        raise ValueError("zones GeoDataFrame is empty")

    if zone_id_column not in zones.columns:
        raise ValueError(f"Zone ID column '{zone_id_column}' not found in zones")

    if predicate not in ["intersects", "within", "fractional"]:
        raise ValueError(
            f"Unsupported predicate: '{predicate}'. "
            "Must be one of: 'intersects', 'within', 'fractional'."
        )

    if aggregation is None:
        aggregation = "count" if value_columns is None else "sum"

    # --- Normalise value_columns and validate aggregation/output options ---
    if value_columns is None:
        if aggregation != "count":
            raise ValueError(
                "value_columns must be specified for aggregation methods other than 'count'"
            )
        count_col = (
            output_column
            if output_column is not None
            else f"polygon_count{output_suffix}"
        )
        agg_funcs = None
        agg_method_for_col: Dict[str, str] = {}
    else:
        if isinstance(value_columns, str):
            value_columns = [value_columns]
        if output_column is not None and len(value_columns) > 1:
            raise ValueError(
                "output_column cannot be used with multiple value_columns; use output_suffix instead."
            )
        agg_funcs = _process_aggregation_methods(aggregation, value_columns)
        if predicate == "fractional":
            _validate_fractional_aggregation_methods(agg_funcs)
        agg_method_for_col = dict(agg_funcs)
        count_col = ""

    # --- Normalise polygons (always copy so caller data is never mutated) ---
    if not isinstance(polygons, gpd.GeoDataFrame):
        try:
            polygons_gdf = convert_to_geodataframe(polygons)
        except Exception as e:
            raise TypeError(
                f"polygons must be a GeoDataFrame or convertible to one: {e}"
            )
    else:
        polygons_gdf = polygons.copy()

    if polygons_gdf.empty:
        LOGGER.warning("Empty polygons GeoDataFrame provided")
        result = zones.copy()
        if value_columns is None:
            result[count_col] = 0
        else:
            for col in value_columns:
                out_col = (
                    output_column
                    if output_column is not None
                    else f"{col}{output_suffix}"
                )
                result[out_col] = 0 if agg_method_for_col[col] == "count" else np.nan
        if drop_geometry:
            result = result.drop(columns=["geometry"])
        return result

    # --- Geometry type validation ---
    non_polygon_geoms = [
        geom_type
        for geom_type in polygons_gdf.geometry.geom_type.unique()
        if geom_type not in ["Polygon", "MultiPolygon"]
    ]
    if non_polygon_geoms:
        raise ValueError(
            f"Input contains non-polygon geometries: {non_polygon_geoms}. "
            "Use aggregate_points_to_zones for point data."
        )

    # --- CRS alignment ---
    if polygons_gdf.crs != zones.crs:
        polygons_gdf = polygons_gdf.to_crs(zones.crs)

    minimal_zones = zones[[zone_id_column, "geometry"]].copy()

    if value_columns is None:
        aggregated_counts = _count_polygons_per_zone(
            polygons_gdf, minimal_zones, zone_id_column, predicate, count_col
        )
        result = zones.merge(aggregated_counts, on=zone_id_column, how="left")
        result[count_col] = result[count_col].fillna(0).astype(int)
        if drop_geometry:
            result = result.drop(columns=["geometry"])
        return result

    missing_cols = [col for col in value_columns if col not in polygons_gdf.columns]
    if missing_cols:
        raise ValueError(f"Value columns not found in polygons data: {missing_cols}")

    if zone_id_column in polygons_gdf.columns:
        raise ValueError(
            f"Column name conflict: polygons DataFrame contains column '{zone_id_column}' "
            "which conflicts with the zone identifier column. "
            "Please rename this column in the polygons data."
        )

    # --- Spatial aggregation ---
    if predicate == "fractional":
        aggregated_data = _fractional_aggregation(
            polygons_gdf, minimal_zones, value_columns, agg_funcs, zone_id_column
        )
    else:
        aggregated_data = _simple_aggregation(
            polygons_gdf,
            minimal_zones,
            value_columns,
            agg_funcs,
            zone_id_column,
            predicate,
        )

    # --- Merge back to full zones ---
    result = zones.merge(
        aggregated_data[[col for col in aggregated_data.columns if col != "geometry"]],
        on=zone_id_column,
        how="left",
    )

    # --- Fill NaN values: 0 for count, np.nan for everything else ---
    # NOTE: output_suffix has NOT been applied yet, so column names here
    # still match the keys in agg_method_for_col.
    aggregated_cols = [col for col in result.columns if col not in zones.columns]
    for col in aggregated_cols:
        method = agg_method_for_col.get(col, "")
        if method == "count":
            result[col] = result[col].fillna(0)
        elif pd.api.types.is_numeric_dtype(result[col]):
            result[col] = result[col].fillna(np.nan)

    # --- Apply output suffix or explicit single output_column ---
    if output_column is not None:
        result = result.rename(columns={value_columns[0]: output_column})
    elif output_suffix:
        rename_dict = {col: f"{col}{output_suffix}" for col in aggregated_cols}
        result = result.rename(columns=rename_dict)

    if drop_geometry:
        result = result.drop(columns=["geometry"])

    return result


def _empty_count_frame(
    zones: gpd.GeoDataFrame, zone_id_column: str, count_col: str
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            zone_id_column: pd.Series(dtype=zones[zone_id_column].dtype),
            count_col: pd.Series(dtype=int),
        }
    )


def _count_polygons_per_zone(
    polygons_gdf: gpd.GeoDataFrame,
    zones: gpd.GeoDataFrame,
    zone_id_column: str,
    predicate: Literal["intersects", "within", "fractional"],
    count_col: str,
) -> pd.DataFrame:
    """Count unique polygons matching each zone without mutating caller inputs."""
    if predicate == "fractional":
        overlay_utm_crs = estimate_utm_crs_with_fallback(polygons_gdf, logger=LOGGER)

        polygons_utm = polygons_gdf[["geometry"]].to_crs(overlay_utm_crs)
        polygons_utm["__poly_idx"] = np.arange(len(polygons_utm))
        zones_utm = zones.to_crs(overlay_utm_crs)
        overlayed = gpd.overlay(polygons_utm, zones_utm, how="intersection")
        if overlayed.empty:
            LOGGER.warning("No intersections found during fractional polygon counting")
            return _empty_count_frame(zones, zone_id_column, count_col)
        return (
            overlayed.groupby(zone_id_column, observed=True)["__poly_idx"]
            .nunique()
            .reset_index(name=count_col)
        )

    joined = gpd.sjoin(
        polygons_gdf[["geometry"]], zones, how="inner", predicate=predicate
    )
    if joined.empty:
        LOGGER.warning(f"No {predicate} relationships found during polygon counting")
        return _empty_count_frame(zones, zone_id_column, count_col)
    return (
        joined.groupby(zone_id_column, observed=True).size().reset_index(name=count_col)
    )


def _process_aggregation_methods(aggregation, value_columns):
    """
    Process and validate aggregation methods.

    Args:
        aggregation: Aggregation method string or dictionary.
        value_columns: Columns to apply aggregations to.

    Returns:
        Aggregation mapping dictionary.
    """
    if isinstance(aggregation, str):
        return {col: aggregation for col in value_columns}
    elif isinstance(aggregation, dict):
        # Validate dictionary keys
        missing_aggs = [col for col in value_columns if col not in aggregation]
        extra_aggs = [col for col in aggregation if col not in value_columns]

        if missing_aggs:
            raise ValueError(f"Missing aggregation methods for columns: {missing_aggs}")
        if extra_aggs:
            raise ValueError(
                f"Aggregation methods specified for non-existent columns: {extra_aggs}"
            )

        return aggregation
    else:
        raise TypeError("aggregation must be a string or dictionary")


def _validate_fractional_aggregation_methods(
    agg_funcs: Dict[str, Any],
) -> None:
    """Validate that fractional aggregation only uses 'sum' on value columns."""
    invalid: List[Any] = []
    for method in agg_funcs.values():
        if method != "sum" and method not in invalid:
            invalid.append(method)
    if invalid:
        if len(invalid) == 1:
            bad = repr(invalid[0])
            verb = "is"
        else:
            bad = ", ".join(repr(m) for m in invalid)
            verb = "are"
        raise ValueError(
            f"predicate='fractional' only supports aggregation='sum' when "
            f"value_columns are provided; {bad} {verb} not supported because "
            f"fractional aggregation scales values by overlap area fraction. "
            f"Use aggregation='sum', or use predicate='intersects' or 'within' "
            f"for other aggregation methods."
        )


def _extract_polygonal(geom):
    """Keep only polygonal parts from a repaired geometry."""
    if geom is None or geom.is_empty:
        return Polygon()
    geom_type = geom.geom_type
    if geom_type in ("Polygon", "MultiPolygon"):
        return geom
    if geom_type == "GeometryCollection":
        polys = []
        for part in geom.geoms:
            extracted = _extract_polygonal(part)
            if not extracted.is_empty:
                if extracted.geom_type == "MultiPolygon":
                    polys.extend(extracted.geoms)
                else:
                    polys.append(extracted)
        if not polys:
            return Polygon()
        return polys[0] if len(polys) == 1 else MultiPolygon(polys)
    return Polygon()


def _empty_aggregated_frame(
    zones: gpd.GeoDataFrame, zone_id_column: str, value_columns: List[str]
) -> pd.DataFrame:
    """Return an empty aggregation frame preserving zone_id and float value columns."""
    data = {zone_id_column: pd.Series(dtype=zones[zone_id_column].dtype)}
    for col in value_columns:
        data[col] = pd.Series(dtype=float)
    return pd.DataFrame(data)


def _fractional_aggregation(
    polygons_gdf, zones, value_columns, agg_funcs, zone_id_column
):
    """
    Perform area-weighted (fractional) aggregation.

    Args:
        polygons_gdf: Polygon data.
        zones: Target zones.
        value_columns: Columns to aggregate.
        agg_funcs: Aggregation functions.
        zone_id_column: ID column.

    Returns:
        Aggregated results.
    """
    _validate_fractional_aggregation_methods(agg_funcs)

    try:
        # Compute UTM CRS for accurate area calculations
        overlay_utm_crs = estimate_utm_crs_with_fallback(polygons_gdf, logger=LOGGER)

        # Prepare polygons for overlay - only necessary columns
        polygons_utm = polygons_gdf.to_crs(overlay_utm_crs)

        # Repair invalid geometries before measuring orig_area so it matches
        # what gpd.overlay() computes after its own make_valid() step.
        geom_col = polygons_utm.geometry.name
        invalid_mask = ~polygons_utm.geometry.is_valid
        if invalid_mask.any():
            repaired = polygons_utm.loc[invalid_mask, geom_col].make_valid()
            polygons_utm.loc[invalid_mask, geom_col] = repaired.apply(
                _extract_polygonal
            )

        polygons_utm["orig_area"] = polygons_utm.area
        zero_area_mask = ~(polygons_utm["orig_area"] > 0)
        if zero_area_mask.any():
            n_skipped = int(zero_area_mask.sum())
            LOGGER.warning(
                f"Skipping {n_skipped} polygon(s) with zero area during fractional aggregation"
            )
            polygons_utm = polygons_utm.loc[~zero_area_mask]
            if polygons_utm.empty:
                return _empty_aggregated_frame(zones, zone_id_column, value_columns)

        # Keep only necessary columns
        overlay_cols = value_columns + ["geometry", "orig_area"]
        overlay_gdf = polygons_utm[overlay_cols].copy()

        # Prepare zones for overlay
        zones_utm = zones.to_crs(overlay_utm_crs)

        # Perform the spatial overlay
        gdf_overlayed = gpd.overlay(overlay_gdf, zones_utm, how="intersection")

        if gdf_overlayed.empty:
            LOGGER.warning("No intersections found during fractional aggregation")
            return _empty_aggregated_frame(zones, zone_id_column, value_columns)

        # Calculate fractional areas
        gdf_overlayed["intersection_area"] = gdf_overlayed.area
        gdf_overlayed["area_fraction"] = (
            gdf_overlayed["intersection_area"] / gdf_overlayed["orig_area"]
        )

        # Apply area weighting to value columns
        for col in value_columns:
            gdf_overlayed[col] = gdf_overlayed[col] * gdf_overlayed["area_fraction"]

        # Aggregate by zone ID
        aggregated = gdf_overlayed.groupby(zone_id_column, observed=True)[
            value_columns
        ].agg(agg_funcs)

        # Handle column naming for multi-level index
        aggregated = _handle_multiindex_columns(aggregated)

        # Reset index and merge back to zones
        aggregated = aggregated.reset_index()

        # Return only the aggregated data (will be merged with full zones later)
        return aggregated

    except Exception as e:
        raise RuntimeError(f"Error during area-weighted aggregation: {e}")


def _simple_aggregation(
    polygons_gdf, zones, value_columns, agg_funcs, zone_id_column, predicate
):
    """
    Perform simple (non-weighted) spatial aggregation.

    Args:
        polygons_gdf: Polygon data.
        zones: Target zones.
        value_columns: Columns to aggregate.
        agg_funcs: Aggregation functions.
        zone_id_column: ID column.
        predicate: Spatial predicate.

    Returns:
        Aggregated results.
    """
    # Perform spatial join
    joined = gpd.sjoin(polygons_gdf, zones, how="inner", predicate=predicate)

    if joined.empty:
        LOGGER.warning(f"No {predicate} relationships found during spatial join")
        return _empty_aggregated_frame(zones, zone_id_column, value_columns)

    # Remove geometry column for aggregation (keep only necessary columns)
    agg_cols = value_columns + [zone_id_column]
    joined_subset = joined[agg_cols].copy()

    # Group by zone ID and aggregate
    aggregated = joined_subset.groupby(zone_id_column, observed=True)[
        value_columns
    ].agg(agg_funcs)

    # Handle column naming for multi-level index
    aggregated = _handle_multiindex_columns(aggregated)

    # Reset index and merge back to zones
    aggregated = aggregated.reset_index()

    # Return only the aggregated data (will be merged with full zones later)
    return aggregated


def _handle_multiindex_columns(aggregated):
    """
    Flatten multi-level column index from groupby aggregation.

    Args:
        aggregated: Aggregated DataFrame.

    Returns:
        DataFrame with flattened columns.
    """
    if isinstance(aggregated.columns, pd.MultiIndex):
        # Flatten multi-level columns: combine column name with aggregation method
        aggregated.columns = [f"{col[0]}_{col[1]}" for col in aggregated.columns]
    return aggregated


def calculate_pixels_at_location(gdf, resolution, bbox_size=300, crs="EPSG:3857"):
    """
    Calculate the number of pixels required to cover a bounding box.

    Calculates the dimensions in pixels for a given physical size (meters)
    around a coordinate, accounting for Mercator scale distortion.

    Args:
        gdf: GeoDataFrame with Point geometries (WGS84).
        resolution: Target resolution in meters per pixel.
        bbox_size: Bounding box side length in meters.
        crs: Target projection CRS.

    Returns:
        Number of pixels per side (width and height).
    """

    # Calculate avg lat and lon
    lon = gdf.geometry.x.mean()
    lat = gdf.geometry.y.mean()

    # Define projections
    wgs84 = pyproj.CRS("EPSG:4326")  # Geographic coordinate system
    mercator = pyproj.CRS(crs)  # Target CRS (EPSG:3857)

    # Transform the center coordinate to EPSG:3857
    transformer = pyproj.Transformer.from_crs(wgs84, mercator, always_xy=True)
    x, y = transformer.transform(lon, lat)

    # Calculate scale factor (distortion) at given latitude
    scale_factor = np.cos(np.radians(lat))  # Mercator scale correction

    # Adjust the effective resolution
    effective_resolution = resolution * scale_factor

    # Compute number of pixels per side
    pixels = bbox_size / effective_resolution
    return int(round(pixels))


def calculate_bbox_pixel_size(gdf, resolution, bbox_size=300):
    """
    Calculate the number of pixels required to cover a bounding box,
    accounting for Mercator scale distortion at the geometry's latitude.

    Args:
        gdf: GeoDataFrame with Point geometries (WGS84).
        resolution: Target resolution in meters per pixel.
        bbox_size: Bounding box side length in meters.

    Returns:
        Number of pixels per side (width and height).
    """

    # Safely get the average latitude, even if geometries are polygons
    # (Assuming the gdf is in EPSG:4326 WGS84)
    if gdf.geom_type.iloc[0] == "Point":
        lat = gdf.geometry.y.mean()
    else:
        lat = gdf.geometry.centroid.y.mean()

    # Calculate scale factor (distortion) at given latitude
    scale_factor = np.cos(np.radians(lat))

    # Adjust the effective resolution
    effective_resolution = resolution * scale_factor

    # Compute number of pixels per side
    pixels = bbox_size / effective_resolution

    return int(round(pixels))
