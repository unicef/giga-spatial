"""Offline domain implementations for GigaSpatial MCP tools.

This module never imports the optional ``mcp`` SDK package and contains no
network or download code.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Literal, Optional, Sequence, TypeVar, Union

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import pyproj
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry

import gigaspatial
from gigaspatial.core.io.readers import read_dataset
from gigaspatial.generators.poi import PoiViewGenerator
from gigaspatial.generators.zonal.base import ZonalViewGenerator
from gigaspatial.generators.zonal.h3 import H3ViewGenerator
from gigaspatial.grid.h3 import H3Hexagons
from gigaspatial.mcp.artifacts import (
    DATA_PARQUET_FILENAME,
    SCRIPT_FILENAME,
    collect_added_columns,
    collect_column_name_map,
    compute_artifact_id,
    compute_artifact_uri,
    format_artifact_uri,
    is_artifact_uri,
    is_derived_private,
    parse_artifact_uri,
    walk_lineage_records,
)
from gigaspatial.mcp.boundaries import MAX_SUGGESTIONS, IndexedBoundary
from gigaspatial.mcp.centroids import (
    count_buildings,
    load_centroid_coords,
    nearest_building_distances,
)
from gigaspatial.mcp.crs import (
    WGS84,
    buffer_geometries_meters,
    fits_utm_extent,
    geodesic_area_km2,
    normalize_csv_points,
    normalize_geodataframe_crs,
)
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.manifest import (
    DataManifestStore,
    LoadedDataset,
    check_buffer_coverage,
)
from gigaspatial.mcp.models import (
    MAX_GRID_CELLS,
    MAX_ORIGINS,
    MIN_VALUES_FOR_STATS,
    AreaTotal,
    ArtifactKind,
    ArtifactSummary,
    CatalogResult,
    DatasetKind,
    DatasetUsed,
    EnrichPointsResult,
    GridMetric,
    H3ViewResult,
    InspectResult,
    Model,
    PointMetric,
    RfLinkResult,
    RoadNetworkResult,
    SelectedBoundary,
    StepRecord,
    ToolWarning,
    sanitize_column_names,
)
from gigaspatial.mcp.paths import (
    ValidatedInputFile,
    check_confined_entry,
    validate_relative_path,
)
from gigaspatial.mcp.scripts import (
    MAX_ROAD_INSERT_DISTANCE_M,
    P1812_FIXED_LOCATION_PCT,
    P1812_FIXED_SIGMA_LOCATION_DB,
    P1812_FIXED_TIME_PCT,
    ROAD_CONNECTION_SPEED_KPH,
    format_radius_label,
    population_radius_column,
    render_step_script,
)
from gigaspatial.mcp.summaries import (
    build_artifact_summary,
    compute_top_cells,
    round_bbox_outwards,
)
from gigaspatial.mcp.workspace import Workspace
from gigaspatial.processing.elevation import SRTMManager
from gigaspatial.processing.geo import detect_coordinate_columns
from gigaspatial.processing.network.core import SpatialNetwork
from gigaspatial.processing.rf import LinkBudgetAnalyzer, LinkBudgetConfig, RadioConfig
from gigaspatial.processing.tif_processor import TifProcessor

__all__ = [
    "run_analyze_road_network",
    "run_build_h3_view",
    "run_enrich_points",
    "run_evaluate_rf_link",
    "run_inspect_dataset",
    "run_list_catalog",
]

_MIN_H3_RESOLUTION = 4
_MAX_H3_RESOLUTION = 9
_POPULATION_1KM_MAX_H3_RES = 6
_MAX_BOUNDARY_NAME_INPUT = 100
_MAX_BOUNDARIES_LISTED_IN_ERROR = 20
_MAX_COUNTRIES_IN_ERROR = 3
_CELL_EXTENSION_WARN_THRESHOLD = 0.01
_MIN_RADIUS_M = 100.0
_MAX_RADIUS_M = 20_000.0
_MIN_NEAREST_K = 1
_MAX_NEAREST_K = 5
_MAX_DISTANCE_KM = 500.0
_MAX_TRAVEL_TIME_MIN = 600.0
_MIN_DEFAULT_SPEED_KPH = 3.0
_MAX_DEFAULT_SPEED_KPH = 130.0
_ROAD_NETWORK_SUBDIR = "network"
_MIN_LAT_DEG = -90.0
_MAX_LAT_DEG = 90.0
_MIN_LON_DEG = -180.0
_MAX_LON_DEG = 180.0
_P1812_MAX_LAT_DEG = 80.0
_MIN_ANTENNA_HEIGHT_M = 1.0
_MAX_ANTENNA_HEIGHT_M = 300.0
_MIN_FREQ_MHZ = 30.0
_MAX_FREQ_MHZ = 100_000.0
_P1812_MAX_FREQ_MHZ = 6_000.0
_MIN_TX_POWER_DBM = -30.0
_MAX_TX_POWER_DBM = 80.0
_MIN_ANTENNA_GAIN_DBI = -10.0
_MAX_ANTENNA_GAIN_DBI = 60.0
_MIN_RX_SENSITIVITY_DBM = -150.0
_MAX_RX_SENSITIVITY_DBM = 0.0
_RF_PROFILE_UNITS: dict[str, str] = {
    "distance_km": "km",
    "elevation": "m",
    "los_height_m": "m",
    "earth_correction_median_m": "m",
    "earth_correction_worst_case_m": "m",
    "effective_terrain_median_m": "m",
    "effective_terrain_worst_case_m": "m",
    "clearance_median_m": "m",
    "clearance_worst_case_m": "m",
    "fresnel_radius_m": "m",
    "fresnel_margin_median_m": "m",
    "fresnel_margin_worst_case_m": "m",
}
_POINT_METRIC_ROLES: dict[PointMetric, Literal["population", "buildings"]] = {
    "population_in_radius": "population",
    "nearest_building": "buildings",
}
_TModel = TypeVar("_TModel", bound=Model)


@dataclass(frozen=True)
class _GridMetricSpec:
    dataset_role: Literal["population", "buildings"]
    dataset_kind: DatasetKind
    unit: Literal["people", "buildings"]


_GRID_METRIC_SPECS: dict[GridMetric, _GridMetricSpec] = {
    "population": _GridMetricSpec("population", "population", "people"),
    "building_count": _GridMetricSpec("buildings", "buildings", "buildings"),
}

_FORMAT_LABELS: dict[str, str] = {
    ".csv": "CSV",
    ".geojson": "GeoJSON",
    ".gpkg": "GeoPackage",
    ".parquet": "Parquet",
    ".shp": "Shapefile",
}


def run_list_catalog(
    manifest: DataManifestStore,
    *,
    kind: Optional[DatasetKind] = None,
) -> CatalogResult:
    """List the offline data manifest snapshot loaded at server startup."""
    return manifest.to_catalog_result(kind=kind)


def _read_validated_shapefile(
    workspace: Workspace,
    validated: ValidatedInputFile,
) -> gpd.GeoDataFrame:
    """Read a validated Shapefile from ``inputs/`` using only its checked sidecars."""
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            shp_local_path: Optional[str] = None
            for sidecar in validated.sidecar_paths:
                ext_lower = PurePosixPath(sidecar).suffix.lower()
                dest = os.path.join(tmp_dir, f"input{ext_lower}")
                data = workspace.inputs_store.read_file(sidecar)
                if not isinstance(data, (bytes, bytearray)):
                    data = str(data).encode("utf-8")
                with open(dest, "wb") as handle:
                    handle.write(data)
                if ext_lower == ".shp":
                    shp_local_path = dest

            if shp_local_path is None:
                raise McpToolError(
                    "invalid_file",
                    "Input Shapefile could not be staged for reading",
                    "Verify the .shp file and its companion files are readable inside inputs/.",
                )
            return gpd.read_file(shp_local_path)
    except McpToolError:
        raise
    except Exception as err:
        raise McpToolError(
            "invalid_file",
            "Could not read the input Shapefile",
            "Verify the Shapefile and its .shx, .dbf, and .prj companion files are valid.",
        ) from err


def _geojson_declares_crs(workspace: Workspace, relative_path: str) -> bool:
    """Return True if a GeoJSON file explicitly includes a non-null ``crs`` member."""
    try:
        raw_text = workspace.inputs_store.read_file(relative_path, encoding="utf-8")
        parsed = json.loads(str(raw_text))
    except Exception:
        return True
    return isinstance(parsed, dict) and parsed.get("crs") is not None


def _read_validated_input(
    workspace: Workspace,
    validated: ValidatedInputFile,
) -> Union[pd.DataFrame, gpd.GeoDataFrame]:
    """Read a validated user file from ``inputs/`` without leaking raw errors or paths."""
    if validated.suffix == ".shp":
        return _read_validated_shapefile(workspace, validated)

    label = _FORMAT_LABELS.get(validated.suffix, "input")
    try:
        return read_dataset(
            validated.relative_path,
            data_store=workspace.inputs_store,
            validate_crs=False,
        )
    except McpToolError:
        raise
    except Exception as err:
        raise McpToolError(
            "invalid_file",
            f"Could not read the input {label} file",
            f"Verify the file is a valid {label} dataset inside inputs/.",
        ) from err


def _classify_geodataframe_kind(gdf: gpd.GeoDataFrame) -> ArtifactKind:
    valid = gdf.geometry[~(gdf.geometry.isna() | gdf.geometry.is_empty)]
    if valid.empty:
        return "table"
    geom_types = set(valid.geom_type.unique())
    if geom_types <= {"Point", "MultiPoint"}:
        return "points"
    if geom_types <= {"Polygon", "MultiPolygon"}:
        return "zones"
    return "table"


def _load_cached_result(
    workspace: Workspace,
    uri: str,
    model_cls: type[_TModel],
) -> Optional[_TModel]:
    if not workspace.artifacts.exists(uri):
        return None
    cached = workspace.artifacts.read_result(uri)
    if cached is not None:
        return model_cls.model_validate(cached)
    return None


def _load_cached_inspect_result(
    workspace: Workspace,
    uri: str,
) -> Optional[InspectResult]:
    cached = _load_cached_result(workspace, uri, InspectResult)
    if cached is not None:
        return cached
    if workspace.artifacts.exists(uri):
        return InspectResult(artifact=workspace.artifacts.read_summary(uri))
    return None


def _attribute_columns(df: Union[pd.DataFrame, gpd.GeoDataFrame]) -> list[str]:
    active_geom = df.active_geometry_name if isinstance(df, gpd.GeoDataFrame) else None
    return [str(col) for col in df.columns if col != active_geom]


def _check_input_file_exists(
    workspace: Workspace,
    manifest: DataManifestStore,
    file_name: str,
) -> None:
    """Explain a missing input file, above all when a dataset was passed instead of a file."""
    rel = validate_relative_path(file_name)
    check_confined_entry(workspace.inputs_store, rel)
    if workspace.inputs_store.is_file(rel.as_posix()):
        return

    for dataset in manifest.list_datasets():
        if file_name in (dataset.dataset_id, dataset.path):
            hint = "Call list_catalog to see datasets."
            if dataset.kind == "boundary":
                hint += (
                    " To count inside a boundary, pass its dataset_id as area to build_h3_view."
                )
            raise McpToolError(
                "invalid_file",
                f"'{dataset.dataset_id}' is a dataset, and inspect_dataset reads only files "
                "uploaded to inputs/",
                hint,
            )
    raise McpToolError(
        "invalid_file",
        "Input file was not found in inputs/",
        "inspect_dataset reads only files uploaded to inputs/. For datasets, call list_catalog.",
    )


def run_inspect_dataset(
    workspace: Workspace,
    *,
    file_name: str,
    latitude_column: Optional[str] = None,
    longitude_column: Optional[str] = None,
    crs: Optional[str] = None,
    manifest: Optional[DataManifestStore] = None,
) -> InspectResult:
    """Read one user file from ``inputs/`` and register it as a private artifact.

    ``manifest`` is used only to explain a missing file that is really a dataset.
    """
    if manifest is not None:
        _check_input_file_exists(workspace, manifest, file_name)
    validated = workspace.validate_input_file(file_name, crs=crs)

    if validated.suffix != ".csv" and (
        latitude_column is not None or longitude_column is not None
    ):
        raise McpToolError(
            "invalid_argument",
            "latitude_column and longitude_column are only valid for CSV files",
            "Omit latitude_column and longitude_column when inspecting geospatial vector files.",
        )

    file_hash = workspace.hash_input_file(validated)

    step_arguments: dict[str, Any] = {"file_name": validated.relative_path}
    if latitude_column is not None:
        step_arguments["latitude_column"] = latitude_column
    if longitude_column is not None:
        step_arguments["longitude_column"] = longitude_column
    if crs is not None:
        step_arguments["crs"] = crs

    base_step = StepRecord(
        tool="inspect_dataset",
        arguments=step_arguments,
        inputs={"file": file_hash},
        library_version=gigaspatial.__version__,
    )
    base_uri = compute_artifact_uri(base_step)
    cached_base = _load_cached_inspect_result(workspace, base_uri)
    if cached_base is not None:
        return cached_base

    raw = _read_validated_input(workspace, validated)
    if not raw.columns.is_unique:
        raise McpToolError(
            "invalid_file",
            "Input file contains duplicate column names",
            "Rename duplicate columns so every column name is unique.",
        )

    # Check cache before running geometry creation/reprojection when private
    # column-name sanitization alters step.json.
    _, column_name_map = sanitize_column_names(_attribute_columns(raw), private=True)
    step = (
        base_step.model_copy(update={"column_name_map": column_name_map})
        if column_name_map
        else base_step
    )
    artifact_id = compute_artifact_id(step)
    uri = format_artifact_uri(artifact_id)
    if column_name_map:
        cached_renamed = _load_cached_inspect_result(workspace, uri)
        if cached_renamed is not None:
            return cached_renamed

    warnings_list: list[ToolWarning] = []
    coord_columns: tuple[str, ...] = ()
    resolved_crs: Optional[str] = None
    data: Union[pd.DataFrame, gpd.GeoDataFrame]
    kind: ArtifactKind

    if validated.suffix == ".csv":
        if not isinstance(raw, pd.DataFrame):
            raise McpToolError(
                "invalid_file",
                "Could not read the input CSV as a table",
                "Verify the file is a valid UTF-8 CSV.",
            )
        normalized = normalize_csv_points(
            raw,
            latitude_column=latitude_column,
            longitude_column=longitude_column,
            crs=crs,
        )
        data = normalized.gdf
        kind = "points"
        warnings_list = list(normalized.warnings)
        coord_columns = normalized.coordinate_columns
        resolved_crs = normalized.crs
    elif isinstance(raw, gpd.GeoDataFrame) and raw.active_geometry_name is not None:
        # GDAL assigns RFC 7946 EPSG:4326 to GeoJSON files that omit a "crs"
        # member. If the caller explicitly passes crs for a projected GeoJSON
        # with no declared crs member, clear GDAL's default so normalize can
        # apply and reproject the caller's CRS.
        gdf_in = raw
        if (
            validated.suffix == ".geojson"
            and crs is not None
            and not _geojson_declares_crs(workspace, validated.relative_path)
        ):
            gdf_in = raw.set_crs(None, allow_override=True)
        normalized = normalize_geodataframe_crs(gdf_in, crs=crs)
        data = normalized.gdf
        kind = _classify_geodataframe_kind(data)
        warnings_list = list(normalized.warnings)
        resolved_crs = normalized.crs
    else:
        if crs is not None:
            raise McpToolError(
                "invalid_argument",
                "The file has no geometry column, so crs cannot be applied",
                "Omit crs when inspecting a non-spatial table.",
            )
        data = raw
        kind = "table"

    built = build_artifact_summary(
        data,
        uri=uri,
        kind=kind,
        title=validated.relative_path,
        private=True,
        data_path=f"artifacts/{artifact_id}/{DATA_PARQUET_FILENAME}",
        script_path=f"artifacts/{artifact_id}/{SCRIPT_FILENAME}",
        derived_from=[],
        coordinate_columns=coord_columns,
        crs=resolved_crs,
    )
    script_text = render_step_script(
        workspace,
        None,
        step=step,
        summary=built.summary,
    )
    result = InspectResult(artifact=built.summary, warnings=warnings_list)

    saved = workspace.artifacts.save_table_artifact(
        step=step,
        df=data,
        summary=built.summary,
        result=result,
        script=script_text,
    )
    if saved != built.summary:
        stored_res = _load_cached_inspect_result(workspace, uri)
        if stored_res is not None:
            return stored_res
        return InspectResult(artifact=saved, warnings=warnings_list)
    return result


def _collect_polygons(geom: BaseGeometry, out: list[Polygon]) -> None:
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        out.append(geom)
    elif hasattr(geom, "geoms"):
        for part in geom.geoms:
            _collect_polygons(part, out)


def _extract_polygonal_area(gdf: gpd.GeoDataFrame) -> Union[Polygon, MultiPolygon]:
    """Return the validated WGS84 union of polygonal geometries in ``gdf``."""
    if not isinstance(gdf, gpd.GeoDataFrame) or gdf.active_geometry_name is None:
        raise McpToolError(
            "invalid_argument",
            "Area dataset does not contain polygon geometries",
            "Pass a boundary dataset from list_catalog or a zones artifact.",
        )

    valid_mask = ~(gdf.geometry.isna() | gdf.geometry.is_empty)
    valid = gdf.loc[valid_mask]
    if valid.empty:
        raise McpToolError(
            "invalid_argument",
            "Area dataset contains no valid polygon geometries",
            "Provide a non-empty boundary dataset or zones artifact.",
        )

    if valid.crs is not None and pyproj.CRS.from_user_input(valid.crs) != WGS84:
        valid = valid.to_crs(WGS84)

    polygons: list[Polygon] = []
    for geom in valid.geometry:
        fixed = geom if geom.is_valid else shapely.make_valid(geom)
        _collect_polygons(fixed, polygons)

    if not polygons:
        raise McpToolError(
            "invalid_argument",
            "Area dataset contains no polygon geometries",
            "Pass a boundary dataset or a zones artifact containing polygons.",
        )

    merged = shapely.unary_union(polygons)
    if not merged.is_valid:
        merged = shapely.make_valid(merged)
        recollected: list[Polygon] = []
        _collect_polygons(merged, recollected)
        if not recollected:
            raise McpToolError(
                "invalid_argument",
                "Area geometry could not be resolved to valid polygons",
                "Check the boundary or zones file for invalid geometries.",
            )
        merged = shapely.unary_union(recollected)

    if not isinstance(merged, (Polygon, MultiPolygon)) or merged.is_empty:
        raise McpToolError(
            "invalid_argument",
            "Area geometry must be a non-empty Polygon or MultiPolygon",
            "Pass a valid boundary dataset or zones artifact.",
        )
    return merged


def _estimate_h3_cells(area_km2: float, resolution: int) -> int:
    avg_area = h3.average_hexagon_area(resolution, unit="km^2")
    return max(1, math.ceil(area_km2 / avg_area))


def _finest_fitting_h3_resolution(
    area_km2: float,
    *,
    max_resolution: int = _MAX_H3_RESOLUTION,
) -> Optional[int]:
    for res in range(min(max_resolution, _MAX_H3_RESOLUTION), _MIN_H3_RESOLUTION - 1, -1):
        if _estimate_h3_cells(area_km2, res) <= MAX_GRID_CELLS:
            return res
    return None


def _too_many_cells_hint(finest_res: Optional[int]) -> str:
    if finest_res is not None:
        return (
            f"The limit is {MAX_GRID_CELLS:,} cells. "
            f"Use h3_resolution={finest_res} or coarser, or choose a smaller area."
        )
    return f"The limit is {MAX_GRID_CELLS:,} cells. Choose a smaller area."


def _build_h3_view_title(
    metrics: Sequence[GridMetric],
    area_label: str,
    h3_resolution: int,
) -> str:
    if list(metrics) == ["population"]:
        metric_phrase = "Population"
    elif list(metrics) == ["building_count"]:
        metric_phrase = "Building counts"
    else:
        metric_phrase = "Population and building counts"
    return f"{metric_phrase} of {area_label} on H3 cells (res {h3_resolution})"


def _quote_name(name: str) -> str:
    # A cleaned name can contain an apostrophe but never a double quote.
    return f'"{name}"' if "'" in name else f"'{name}'"


def _get_area_dataset(manifest: DataManifestStore, area: str) -> LoadedDataset:
    """Look up the boundary dataset ``area``, with errors that say what to pass instead."""
    try:
        dataset = manifest.get(area)
    except McpToolError as err:
        found = manifest.find_boundary_name(area)[:_MAX_COUNTRIES_IN_ERROR]
        if not found:
            raise
        name = _quote_name(str(found[0][1].name))
        ids = [f"'{ds.dataset_id}'" for ds, _ in found]
        if len(ids) == 1:
            hint = (
                "That looks like a boundary name. "
                f"Call build_h3_view with area={ids[0]} and boundary_name={name}."
            )
        else:
            comma = "," if len(ids) > 2 else ""
            hint = (
                "That looks like a boundary name, found in "
                f"{', '.join(ids[:-1])}{comma} and {ids[-1]}. "
                f"Call build_h3_view with one of these as area and boundary_name={name}."
            )
        raise McpToolError(err.code, err.message, hint) from None

    if dataset.kind != "boundary":
        ids = [ds.dataset_id for ds in manifest.list_datasets(kind="boundary")]
        options = f" Use one of: {', '.join(ids[:MAX_SUGGESTIONS])}." if ids else ""
        raise McpToolError(
            "invalid_argument",
            f"Dataset '{dataset.dataset_id}' has kind '{dataset.kind}', expected 'boundary'",
            f"area is the place to count in; the data is chosen from metrics.{options}",
        )
    return dataset


def _select_boundary(
    manifest: DataManifestStore,
    dataset: LoadedDataset,
    boundary_gdf: gpd.GeoDataFrame,
    boundary_name: str,
) -> IndexedBoundary:
    """Find the one boundary that ``boundary_name`` names. Errors never repeat that input."""
    index = manifest.boundary_index(dataset, boundary_gdf)
    if index is None:
        raise McpToolError(
            "invalid_argument",
            f"Dataset '{dataset.dataset_id}' has no named boundaries",
            "The area cannot be selected by name in this dataset. Tell the user and ask "
            "before changing the area, or pick a dataset with named boundaries from "
            "list_catalog(kind='boundary').",
        )

    matches = index.find(boundary_name)
    if len(matches) == 1:
        return matches[0]

    if matches:
        areas = [(geodesic_area_km2(boundary_gdf.geometry.iloc[b.row]), b) for b in matches]
        areas.sort(key=lambda item: -item[0])
        options = ", ".join(
            f"{b.boundary_id} ({area_km2:,.0f} km2)" for area_km2, b in areas[:MAX_SUGGESTIONS]
        )
        raise McpToolError(
            "invalid_argument",
            f"{len(matches)} boundaries in '{dataset.dataset_id}' have that name",
            f"Pass one boundary_id as boundary_name: {options}.",
        )

    message = f"No boundary with that name or id in '{dataset.dataset_id}'"
    if index.country_iso is not None:
        found = manifest.find_boundary_name(boundary_name, country_iso=index.country_iso)
        if found:
            other, match = found[0]
            raise McpToolError(
                "invalid_argument",
                message,
                f"'{other.dataset_id}' has {match.name}. Pass that dataset_id as area.",
            )

    # Names can contain commas, so a semicolon separates them.
    closest = index.closest_names(boundary_name)
    if closest:
        hint = (
            f"Closest: {'; '.join(closest)}. Pass one of these as boundary_name, "
            "or call list_catalog(kind='boundary') for the full list."
        )
    elif len(index.boundaries) <= _MAX_BOUNDARIES_LISTED_IN_ERROR:
        hint = f"Boundaries: {'; '.join(index.names())}. Pass one of these as boundary_name."
    else:
        hint = "Call list_catalog(kind='boundary') to see the names."
    raise McpToolError("invalid_argument", message, hint)


def run_build_h3_view(
    workspace: Workspace,
    manifest: DataManifestStore,
    *,
    area: str,
    h3_resolution: int,
    metrics: Sequence[GridMetric],
    boundary_name: Optional[str] = None,
) -> H3ViewResult:
    """Compute population and/or building counts for an area and map them onto H3 cells.

    ``boundary_name`` limits the area to one boundary of a boundary dataset (ADR 0025).
    """
    if not isinstance(area, str) or not area.strip():
        raise McpToolError(
            "invalid_argument",
            "area must be a boundary dataset_id or a zones artifact URI",
            "Call list_catalog(kind='boundary') or inspect_dataset first.",
        )

    if isinstance(h3_resolution, bool) or not isinstance(h3_resolution, int) or not (
        _MIN_H3_RESOLUTION <= h3_resolution <= _MAX_H3_RESOLUTION
    ):
        raise McpToolError(
            "invalid_argument",
            f"h3_resolution must be an integer between {_MIN_H3_RESOLUTION} and {_MAX_H3_RESOLUTION}",
            "The requested H3 resolution is not available. If the user chose it, "
            "tell them and ask instead of using the nearest one. Supported resolutions "
            "are 4 to 9 (6 is 36 km2, 7 is 5 km2, 8 is 0.7 km2, 9 is 0.1 km2).",
        )

    metric_list = list(metrics)
    if not (1 <= len(metric_list) <= len(_GRID_METRIC_SPECS)):
        raise McpToolError(
            "invalid_argument",
            "metrics must contain 1 or 2 grid metrics",
            "Pass one or both of 'population' and 'building_count'.",
        )
    if any(m not in _GRID_METRIC_SPECS for m in metric_list):
        raise McpToolError(
            "invalid_argument",
            "Unsupported metric requested for build_h3_view",
            "Supported metrics are 'population' and 'building_count'.",
        )
    if len(set(metric_list)) != len(metric_list):
        raise McpToolError(
            "invalid_argument",
            "Duplicate metrics are not allowed",
            "Pass each requested metric once ('population', 'building_count').",
        )

    if boundary_name is not None:
        if (
            not isinstance(boundary_name, str)
            or not boundary_name.strip()
            or len(boundary_name) > _MAX_BOUNDARY_NAME_INPUT
        ):
            raise McpToolError(
                "invalid_argument",
                f"boundary_name must be 1 to {_MAX_BOUNDARY_NAME_INPUT} characters",
                "Pass one name or boundary_id from list_catalog(kind='boundary').",
            )
        if is_artifact_uri(area):
            raise McpToolError(
                "invalid_argument",
                "boundary_name works only with a boundary dataset",
                "The area cannot be selected by name in a zones artifact. Tell the user and ask "
                "before changing the area, or pick a dataset with named boundaries from "
                "list_catalog(kind='boundary').",
            )

    boundary_dataset: Optional[LoadedDataset] = None
    boundary: Optional[IndexedBoundary] = None
    if is_artifact_uri(area):
        area_artifact_id = parse_artifact_uri(area)
        area_summary = workspace.artifacts.read_summary(area)
        if area_summary.kind != "zones":
            raise McpToolError(
                "invalid_argument",
                f"Artifact has kind '{area_summary.kind}', expected 'zones'",
                "Pass a boundary dataset_id from list_catalog, or inspect a polygon file to create a zones artifact.",
            )
        is_private = is_derived_private(workspace.artifacts, [area])
        area_table = workspace.artifacts.read_table(area)
        if not isinstance(area_table, gpd.GeoDataFrame):
            raise McpToolError(
                "invalid_argument",
                "Zones artifact does not contain geometries",
                "Inspect a polygon file to create a valid zones artifact.",
            )
        area_geom = _extract_polygonal_area(area_table)
        area_input_hash = area_artifact_id
        area_label = area_summary.title
    else:
        boundary_dataset = _get_area_dataset(manifest, area)
        is_private = False
        boundary_gdf = manifest.read_vector(boundary_dataset)
        area_label = boundary_dataset.entry.title
        if boundary_name is not None:
            boundary = _select_boundary(manifest, boundary_dataset, boundary_gdf, boundary_name)
            boundary_gdf = boundary_gdf.iloc[[boundary.row]]
            area_label = boundary.name or f"boundary {boundary.boundary_id} of {area_label}"
        area_geom = _extract_polygonal_area(boundary_gdf)
        area_input_hash = boundary_dataset.sha256

    # Resolve metric datasets and check polygon coverage BEFORE computing.
    selected_datasets: dict[str, LoadedDataset] = {}
    if boundary_dataset is not None:
        selected_datasets["area"] = boundary_dataset

    for metric in metric_list:
        spec = _GRID_METRIC_SPECS[metric]
        target_res_m = (
            (1000.0 if h3_resolution <= _POPULATION_1KM_MAX_H3_RES else 100.0)
            if metric == "population"
            else None
        )
        selected_datasets[spec.dataset_role] = manifest.select_covering_dataset(
            spec.dataset_kind,
            area_geom,
            target_resolution_m=target_res_m,
        )

    # Enforce 50,000-cell cap from geodesic area BEFORE generating cells or reading data.
    area_km2 = geodesic_area_km2(area_geom)
    estimated_cells = _estimate_h3_cells(area_km2, h3_resolution)
    if estimated_cells > MAX_GRID_CELLS:
        finest = _finest_fitting_h3_resolution(area_km2, max_resolution=h3_resolution - 1)
        raise McpToolError(
            "too_many_cells",
            f"Estimated {estimated_cells:,} H3 cells at resolution {h3_resolution}, "
            f"exceeding the {MAX_GRID_CELLS:,}-cell limit",
            _too_many_cells_hint(finest),
        )

    step_inputs: dict[str, str] = {"area": area_input_hash}
    step_datasets: dict[str, str] = {}
    if boundary_dataset is not None:
        step_datasets["area"] = boundary_dataset.dataset_id
    if "population" in selected_datasets:
        step_inputs["population"] = selected_datasets["population"].sha256
        step_datasets["population"] = selected_datasets["population"].dataset_id
    if "buildings" in selected_datasets:
        step_inputs["buildings"] = selected_datasets["buildings"].sha256
        step_datasets["buildings"] = selected_datasets["buildings"].dataset_id

    step_arguments: dict[str, Any] = {
        "area": area,
        "h3_resolution": h3_resolution,
        "metrics": metric_list,
    }
    if boundary is not None:
        step_arguments["boundary_id"] = boundary.boundary_id

    step = StepRecord(
        tool="build_h3_view",
        arguments=step_arguments,
        inputs=step_inputs,
        datasets=step_datasets or None,
        library_version=gigaspatial.__version__,
    )
    artifact_id = compute_artifact_id(step)
    uri = format_artifact_uri(artifact_id)

    cached = _load_cached_result(workspace, uri, H3ViewResult)
    if cached is not None:
        return cached

    # Safety check on actual H3 overlap cell count before building polygons or reading data.
    hex_preview = H3Hexagons.from_geometry(
        area_geom,
        resolution=h3_resolution,
        contain="overlap",
    )
    actual_cell_count = len(hex_preview)
    if actual_cell_count == 0:
        raise McpToolError(
            "invalid_argument",
            "No H3 cells overlap the requested area",
            "Provide a valid non-empty area geometry.",
        )
    if actual_cell_count > MAX_GRID_CELLS:
        finest: Optional[int] = None
        for res in range(h3_resolution - 1, _MIN_H3_RESOLUTION - 1, -1):
            if (
                _estimate_h3_cells(area_km2, res) <= MAX_GRID_CELLS
                and len(H3Hexagons.from_geometry(area_geom, resolution=res, contain="overlap"))
                <= MAX_GRID_CELLS
            ):
                finest = res
                break
        raise McpToolError(
            "too_many_cells",
            f"{actual_cell_count:,} H3 cells overlap the area at resolution {h3_resolution}, "
            f"exceeding the {MAX_GRID_CELLS:,}-cell limit",
            _too_many_cells_hint(finest),
        )

    area_gen = ZonalViewGenerator({"area": area_geom}, data_store=manifest.data_store)
    cells = H3ViewGenerator(
        area_geom,
        resolution=h3_resolution,
        contain="overlap",
        data_store=manifest.data_store,
    )

    totals: list[AreaTotal] = []
    warnings_list: list[ToolWarning] = []
    extension_notes: list[str] = []

    for metric in metric_list:
        if metric == "population":
            pop_ds = selected_datasets["population"]
            try:
                pop_tif = TifProcessor(pop_ds.path, data_store=manifest.data_store)
            except Exception as err:
                raise McpToolError(
                    "invalid_file",
                    f"Could not open population raster '{pop_ds.dataset_id}'",
                    "Verify the GeoTIFF file in the data directory is readable.",
                ) from err
            try:
                area_gen.map_rasters(pop_tif, stat="sum", output_column="population")
                cells.map_rasters(pop_tif, stat="sum", output_column="population")
            finally:
                pop_tif.cleanup()

            in_area = float(area_gen.view["population"].sum())
            in_cells = float(cells.view["population"].sum())
            totals.append(
                AreaTotal(
                    metric="population",
                    unit=_GRID_METRIC_SPECS["population"].unit,
                    in_area=in_area,
                    in_cells=in_cells,
                )
            )
            null_cells = int(cells.view["population"].isna().sum())
            if null_cells > 0:
                noun = "cell has" if null_cells == 1 else "cells have"
                warnings_list.append(
                    ToolWarning(
                        code="cells_without_data",
                        message=(
                            f"{null_cells} of {len(cells.view)} H3 {noun} no population "
                            "pixels and remain null."
                        ),
                    )
                )
        elif metric == "building_count":
            bld_ds = selected_datasets["buildings"]
            coords = load_centroid_coords(manifest, bld_ds)
            counts = count_buildings(coords, [area_gen.zone_gdf, cells.zone_gdf])
            for gen in (area_gen, cells):
                gen.add_variable_to_view(counts.loc[gen.zone_gdf["zone_id"]], "building_count")

            in_area = float(area_gen.view["building_count"].sum())
            in_cells = float(cells.view["building_count"].sum())
            totals.append(
                AreaTotal(
                    metric="building_count",
                    unit=_GRID_METRIC_SPECS["building_count"].unit,
                    in_area=in_area,
                    in_cells=in_cells,
                )
            )

        if in_area > 0:
            rel_diff = abs(in_cells - in_area) / in_area
            if rel_diff > _CELL_EXTENSION_WARN_THRESHOLD:
                direction = "higher" if in_cells >= in_area else "lower"
                extension_notes.append(
                    f"{metric} is {rel_diff * 100.0:.1f}% {direction} in cells than in the area"
                )
        elif in_cells > 0:
            extension_notes.append(
                f"{metric} has {in_cells:,.0f} in overlapping cells outside the area (0 in the area)"
            )

    if extension_notes:
        warnings_list.append(
            ToolWarning(
                code="cells_extend_beyond_area",
                message=(
                    "Overlapping H3 cells extend beyond the area boundary: "
                    f"{'; '.join(extension_notes)}. "
                    "Use totals[*].in_area for totals inside the area."
                ),
            )
        )

    h3_view = cells.view[["zone_id", *metric_list]].copy()
    cell_count = len(h3_view)
    bounds = cells.zone_gdf.total_bounds
    raw_bbox = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))

    derived_from: list[str] = [area]
    datasets_used: list[DatasetUsed] = []
    if boundary_dataset is not None:
        datasets_used.append(boundary_dataset.to_dataset_used())
    for metric in metric_list:
        ds = selected_datasets[_GRID_METRIC_SPECS[metric].dataset_role]
        derived_from.append(ds.dataset_id)
        datasets_used.append(ds.to_dataset_used())

    title = _build_h3_view_title(metric_list, area_label, h3_resolution)
    units = {metric: _GRID_METRIC_SPECS[metric].unit for metric in metric_list}
    built = build_artifact_summary(
        h3_view,
        uri=uri,
        kind="h3_view",
        title=title,
        private=is_private,
        data_path=f"artifacts/{artifact_id}/{DATA_PARQUET_FILENAME}",
        script_path=f"artifacts/{artifact_id}/{SCRIPT_FILENAME}",
        derived_from=derived_from,
        units=units,
        id_columns=("zone_id",),
        geometry_type="H3",
        crs="EPSG:4326",
        bbox=raw_bbox,
    )
    script_text = render_step_script(
        workspace,
        manifest,
        step=step,
        summary=built.summary,
    )
    top_cells = compute_top_cells(h3_view, metric_list, private=is_private)
    result = H3ViewResult(
        artifact=built.summary,
        h3_resolution=h3_resolution,
        area_km2=area_km2,
        cell_count=cell_count,
        totals=totals,
        top_cells=top_cells,
        datasets=datasets_used,
        boundary=(
            SelectedBoundary(boundary_id=boundary.boundary_id, name=boundary.name)
            if boundary is not None
            else None
        ),
        warnings=warnings_list,
    )

    saved = workspace.artifacts.save_table_artifact(
        step=step,
        df=h3_view,
        summary=built.summary,
        result=result,
        script=script_text,
    )
    if saved != built.summary:
        stored_res = _load_cached_result(workspace, uri, H3ViewResult)
        if stored_res is not None:
            return stored_res
        return result.model_copy(update={"artifact": saved})
    return result


def _points_source_label(
    workspace: Workspace,
    points_uri: str,
    points_summary: ArtifactSummary,
) -> str:
    lineage = walk_lineage_records(workspace.artifacts, [points_uri])
    if lineage and lineage[0][1].tool == "inspect_dataset":
        return lineage[0][2].title
    return points_summary.title


def _collect_lineage_coordinate_columns(
    workspace: Workspace,
    points_uri: str,
    points_table: gpd.GeoDataFrame,
) -> tuple[str, ...]:
    coords: list[str] = []
    needs_csv_detect = False
    for _, step, _ in walk_lineage_records(workspace.artifacts, [points_uri]):
        if step.tool != "inspect_dataset":
            continue
        explicit_lat = step.arguments.get("latitude_column")
        explicit_lon = step.arguments.get("longitude_column")
        for col in (explicit_lat, explicit_lon):
            if isinstance(col, str) and col not in coords:
                coords.append(col)
        file_name = step.arguments.get("file_name")
        if (
            isinstance(file_name, str)
            and PurePosixPath(file_name).suffix.lower() == ".csv"
            and explicit_lat is None
            and explicit_lon is None
        ):
            needs_csv_detect = True

    if needs_csv_detect:
        attr_df = points_table.drop(columns=[points_table.active_geometry_name])
        try:
            detected_lat, detected_lon = detect_coordinate_columns(attr_df)
        except Exception:
            detected_lat, detected_lon = None, None
        for col in (detected_lat, detected_lon):
            if isinstance(col, str) and col not in coords:
                coords.append(col)

    return tuple(coords)


def _collect_existing_units(
    points_summary: ArtifactSummary,
    column_name_map: dict[str, str],
) -> dict[str, str]:
    units: dict[str, str] = {}
    for col in points_summary.columns:
        if col.unit is not None:
            real_name = column_name_map.get(col.name, col.name)
            units[real_name] = col.unit
    return units


def _build_enrich_points_title(
    source_label: str,
    metrics: Sequence[PointMetric],
    radius_m: Optional[float],
) -> str:
    parts: list[str] = []
    for metric in metrics:
        if metric == "population_in_radius":
            assert radius_m is not None
            parts.append(f"population within {format_radius_label(radius_m)} m")
        elif metric == "nearest_building":
            parts.append("distance to nearest building centroid")
    return f"{source_label} enriched with {' and '.join(parts)}"


def run_enrich_points(
    workspace: Workspace,
    manifest: DataManifestStore,
    *,
    points: str,
    metrics: Sequence[PointMetric],
    radius_m: Optional[float] = None,
) -> EnrichPointsResult:
    """Enrich a points artifact with population in radius and/or nearest building centroid distance."""
    points_artifact_id = parse_artifact_uri(points)
    points_summary = workspace.artifacts.read_summary(points)
    if points_summary.kind != "points":
        raise McpToolError(
            "invalid_argument",
            f"Artifact has kind '{points_summary.kind}', expected 'points'",
            f"This artifact has kind '{points_summary.kind}'. "
            "Pass a file of points through inspect_dataset first.",
        )

    metric_list = list(metrics)
    if not (1 <= len(metric_list) <= len(_POINT_METRIC_ROLES)):
        raise McpToolError(
            "invalid_argument",
            "metrics must contain 1 or 2 point metrics",
            "Pass one or both of 'population_in_radius' and 'nearest_building'.",
        )
    if any(m not in _POINT_METRIC_ROLES for m in metric_list):
        raise McpToolError(
            "invalid_argument",
            "Unsupported metric requested for enrich_points",
            "Supported metrics are 'population_in_radius' and 'nearest_building'.",
        )
    if len(set(metric_list)) != len(metric_list):
        raise McpToolError(
            "invalid_argument",
            "Duplicate metrics are not allowed",
            "Pass each requested metric once ('population_in_radius', 'nearest_building').",
        )

    needs_radius = "population_in_radius" in metric_list
    resolved_radius_m: Optional[float]
    if needs_radius:
        if radius_m is None:
            raise McpToolError(
                "invalid_argument",
                "radius_m is required when requesting population_in_radius",
                "Pass radius_m in metres between 100 and 20,000.",
            )
        if (
            isinstance(radius_m, bool)
            or not isinstance(radius_m, (int, float))
            or not math.isfinite(float(radius_m))
            or not (_MIN_RADIUS_M <= float(radius_m) <= _MAX_RADIUS_M)
        ):
            raise McpToolError(
                "invalid_argument",
                f"radius_m must be between {int(_MIN_RADIUS_M)} and {int(_MAX_RADIUS_M):,} metres",
                "Pass radius_m in metres from 100 to 20,000.",
            )
        resolved_radius_m = float(radius_m)
    else:
        if radius_m is not None:
            raise McpToolError(
                "invalid_argument",
                "radius_m is only used with population_in_radius",
                "Omit radius_m when requesting nearest_building alone, or include population_in_radius.",
            )
        resolved_radius_m = None

    points_table = workspace.artifacts.read_table(points)
    if not isinstance(points_table, gpd.GeoDataFrame) or points_table.active_geometry_name is None:
        raise McpToolError(
            "invalid_argument",
            "Points artifact does not contain point geometries",
            "Pass a file of points through inspect_dataset first.",
        )
    if points_table.crs is None:
        raise McpToolError(
            "crs_missing",
            "Points artifact does not declare a CRS",
            "Pass the input file through inspect_dataset with its CRS first.",
        )
    if pyproj.CRS.from_user_input(points_table.crs) != WGS84:
        points_table = points_table.to_crs(WGS84)

    valid_mask = ~(points_table.geometry.isna() | points_table.geometry.is_empty)
    valid_count = int(valid_mask.sum())
    missing_coord_count = len(points_table) - valid_count
    if valid_count == 0:
        raise McpToolError(
            "invalid_argument",
            "Points artifact contains no rows with valid coordinates",
            "Provide a points file with at least one row that has valid coordinates.",
        )

    valid_points = points_table.loc[valid_mask]
    if not set(valid_points.geometry.geom_type.unique()) <= {"Point"}:
        raise McpToolError(
            "invalid_argument",
            "Points artifact contains MultiPoint or non-Point geometries",
            "Provide single Point features before running enrich_points.",
        )

    # Check chaining Table 2 (overwrite previously added columns; refuse user column collisions)
    existing_attr_cols = _attribute_columns(points_table)
    existing_attr_set = set(existing_attr_cols)
    existing_all_cols = {str(col) for col in points_table.columns}
    previously_added = collect_added_columns(workspace.artifacts, points)

    metric_columns: list[tuple[PointMetric, str]] = []
    target_columns: list[str] = []
    overwrite_map: dict[str, bool] = {}
    for metric in metric_list:
        if metric == "population_in_radius":
            assert resolved_radius_m is not None
            col_name = population_radius_column(resolved_radius_m)
        else:
            col_name = "nearest_building_distance"

        if col_name in existing_all_cols:
            if col_name in previously_added and col_name in existing_attr_set:
                overwrite_map[col_name] = True
            else:
                raise McpToolError(
                    "invalid_argument",
                    f"Column '{col_name}' already exists in the input file",
                    f"Rename '{col_name}' in the input file before running enrich_points so existing data is not replaced.",
                )
        else:
            overwrite_map[col_name] = False
        metric_columns.append((metric, col_name))
        target_columns.append(col_name)

    # Select covering datasets and check point/buffer coverage BEFORE computing.
    selected_datasets: dict[str, LoadedDataset] = {}
    warnings_list: list[ToolWarning] = []
    if missing_coord_count > 0:
        warnings_list.append(
            ToolWarning(
                code="rows_without_coordinates",
                message=(
                    f"{missing_coord_count} row(s) have missing coordinates and "
                    "were skipped; their enriched values are null."
                ),
            )
        )

    for metric in metric_list:
        if metric == "population_in_radius":
            assert resolved_radius_m is not None
            pop_ds = manifest.select_covering_dataset_for_points(
                "population",
                valid_points,
                prefer_finest=True,
            )
            selected_datasets["population"] = pop_ds
            buf_warning = check_buffer_coverage(valid_points, resolved_radius_m, pop_ds)
            if buf_warning is not None:
                warnings_list.append(buf_warning)
        elif metric == "nearest_building":
            bld_ds = manifest.select_covering_dataset_for_points("buildings", valid_points)
            selected_datasets["buildings"] = bld_ds

    is_private = is_derived_private(workspace.artifacts, [points])
    final_attr_cols = list(existing_attr_cols) + [
        c for c in target_columns if c not in existing_attr_set
    ]
    _, column_name_map = sanitize_column_names(final_attr_cols, private=is_private)

    step_arguments: dict[str, Any] = {
        "points": points,
        "metrics": metric_list,
    }
    if resolved_radius_m is not None:
        step_arguments["radius_m"] = resolved_radius_m

    step_inputs: dict[str, str] = {"points": points_artifact_id}
    step_datasets: dict[str, str] = {}
    if "population" in selected_datasets:
        step_inputs["population"] = selected_datasets["population"].sha256
        step_datasets["population"] = selected_datasets["population"].dataset_id
    if "buildings" in selected_datasets:
        step_inputs["buildings"] = selected_datasets["buildings"].sha256
        step_datasets["buildings"] = selected_datasets["buildings"].dataset_id

    step = StepRecord(
        tool="enrich_points",
        arguments=step_arguments,
        inputs=step_inputs,
        datasets=step_datasets or None,
        library_version=gigaspatial.__version__,
        column_name_map=column_name_map or None,
        added_columns=target_columns,
    )
    artifact_id = compute_artifact_id(step)
    uri = format_artifact_uri(artifact_id)

    cached = _load_cached_result(workspace, uri, EnrichPointsResult)
    if cached is not None:
        return cached

    # Run enrichment on valid points only, keeping all user columns and IDs intact.
    work_data: dict[str, Any] = {"_row": list(range(valid_count))}
    for col_name in target_columns:
        if overwrite_map[col_name]:
            work_data[col_name] = points_table.loc[valid_mask, col_name].to_numpy()

    work_gdf = gpd.GeoDataFrame(
        work_data,
        geometry=valid_points.geometry.to_numpy(),
        crs=WGS84,
    )
    pois = PoiViewGenerator(
        work_gdf,
        poi_id_column="_row",
        data_store=manifest.data_store,
    )
    enriched = points_table.copy()

    minx, miny, maxx, maxy = valid_points.total_bounds
    raw_bbox = (float(minx), float(miny), float(maxx), float(maxy))
    effective_bbox = round_bbox_outwards(raw_bbox) if is_private else raw_bbox
    fits_utm = fits_utm_extent(*effective_bbox)

    for metric, col_name in metric_columns:
        if metric == "population_in_radius":
            assert resolved_radius_m is not None
            pop_ds = selected_datasets["population"]
            try:
                pop_tif = TifProcessor(pop_ds.path, data_store=manifest.data_store)
            except Exception as err:
                raise McpToolError(
                    "invalid_file",
                    f"Could not open population raster '{pop_ds.dataset_id}'",
                    "Verify the GeoTIFF file in the data directory is readable.",
                ) from err
            try:
                if fits_utm:
                    pois.map_rasters(
                        pop_tif,
                        stat="sum",
                        output_column=col_name,
                        map_radius_meters=resolved_radius_m,
                        all_touched=True,
                        overwrite=overwrite_map[col_name],
                    )
                    pop_vals = pois.view[col_name].to_numpy(dtype=float)
                else:
                    buffered = buffer_geometries_meters(
                        work_gdf[["_row", "geometry"]],
                        resolved_radius_m,
                        force_local_aeqd=True,
                    )
                    zones = ZonalViewGenerator(
                        buffered,
                        zone_id_column="_row",
                        data_store=manifest.data_store,
                    )
                    zones.map_rasters(
                        pop_tif,
                        stat="sum",
                        output_column=col_name,
                        all_touched=True,
                    )
                    pop_vals = zones.view[col_name].to_numpy(dtype=float)
            finally:
                pop_tif.cleanup()

            enriched[col_name] = np.nan
            enriched.loc[valid_mask, col_name] = pop_vals
        elif metric == "nearest_building":
            bld_ds = selected_datasets["buildings"]
            coords = load_centroid_coords(manifest, bld_ds)
            dist_vals = nearest_building_distances(coords, work_gdf.geometry)
            enriched[col_name] = np.nan
            enriched.loc[valid_mask, col_name] = dist_vals

    datasets_used = [
        selected_datasets[_POINT_METRIC_ROLES[m]].to_dataset_used()
        for m in metric_list
    ]
    derived_from = [points, *(d.dataset_id for d in datasets_used)]

    prior_name_map = collect_column_name_map(workspace.artifacts, points)
    units = _collect_existing_units(points_summary, prior_name_map)
    for metric, col_name in metric_columns:
        if metric == "population_in_radius":
            pop_ds = selected_datasets["population"]
            units[col_name] = pop_ds.entry.unit or "people"
        elif metric == "nearest_building":
            units[col_name] = "m"

    source_label = _points_source_label(workspace, points, points_summary)
    title = _build_enrich_points_title(source_label, metric_list, resolved_radius_m)
    coord_cols = _collect_lineage_coordinate_columns(workspace, points, points_table)

    built = build_artifact_summary(
        enriched,
        uri=uri,
        kind="points",
        title=title,
        private=is_private,
        data_path=f"artifacts/{artifact_id}/{DATA_PARQUET_FILENAME}",
        script_path=f"artifacts/{artifact_id}/{SCRIPT_FILENAME}",
        derived_from=derived_from,
        units=units,
        coordinate_columns=coord_cols,
        geometry_type="Point",
        crs="EPSG:4326",
    )
    script_text = render_step_script(
        workspace,
        manifest,
        step=step,
        summary=built.summary,
    )
    result = EnrichPointsResult(
        artifact=built.summary,
        point_count=valid_count,
        radius_m=resolved_radius_m,
        datasets=datasets_used,
        warnings=warnings_list,
    )

    saved = workspace.artifacts.save_table_artifact(
        step=step,
        df=enriched,
        summary=built.summary,
        result=result,
        script=script_text,
    )
    if saved != built.summary:
        stored_res = _load_cached_result(workspace, uri, EnrichPointsResult)
        if stored_res is not None:
            return stored_res
        return result.model_copy(update={"artifact": saved})
    return result


@dataclass(frozen=True)
class _ValidatedPointsArtifact:
    artifact_id: str
    summary: ArtifactSummary
    table: gpd.GeoDataFrame
    valid_mask: np.ndarray
    valid_points: gpd.GeoDataFrame


def _load_validated_points_artifact(
    workspace: Workspace,
    uri: str,
    *,
    role_label: str,
) -> _ValidatedPointsArtifact:
    """Read and validate a ``points`` artifact, returning valid single-Point rows in WGS84."""
    artifact_id = parse_artifact_uri(uri)
    summary = workspace.artifacts.read_summary(uri)
    if summary.kind != "points":
        raise McpToolError(
            "invalid_argument",
            f"{role_label.capitalize()} artifact has kind '{summary.kind}', expected 'points'",
            f"This artifact has kind '{summary.kind}'. "
            "Pass a file of points through inspect_dataset first.",
        )

    table = workspace.artifacts.read_table(uri)
    if not isinstance(table, gpd.GeoDataFrame) or table.active_geometry_name is None:
        raise McpToolError(
            "invalid_argument",
            f"{role_label.capitalize()} artifact does not contain point geometries",
            "Pass a file of points through inspect_dataset first.",
        )
    if table.crs is None:
        raise McpToolError(
            "crs_missing",
            f"{role_label.capitalize()} artifact does not declare a CRS",
            "Pass the input file through inspect_dataset with its CRS first.",
        )
    if pyproj.CRS.from_user_input(table.crs) != WGS84:
        table = table.to_crs(WGS84)

    valid_mask = (~(table.geometry.isna() | table.geometry.is_empty)).to_numpy(dtype=bool)
    if not valid_mask.any():
        raise McpToolError(
            "invalid_argument",
            f"{role_label.capitalize()} artifact contains no rows with valid coordinates",
            f"Provide a {role_label} file with at least one row that has valid coordinates.",
        )

    valid_points = table.loc[valid_mask]
    if not set(valid_points.geometry.geom_type.unique()) <= {"Point"}:
        raise McpToolError(
            "invalid_argument",
            f"{role_label.capitalize()} artifact contains MultiPoint or non-Point geometries",
            "Provide single Point features before running analyze_road_network.",
        )

    return _ValidatedPointsArtifact(
        artifact_id=artifact_id,
        summary=summary,
        table=table,
        valid_mask=valid_mask,
        valid_points=valid_points,
    )


def _insert_point_set(
    network: SpatialNetwork,
    points: _ValidatedPointsArtifact,
    *,
    id_prefix: str,
) -> tuple[SpatialNetwork, list[str], list[str], int]:
    """Insert valid points with deterministic ``{id_prefix}_{row}`` IDs into ``network``."""
    point_ids = [f"{id_prefix}_{idx}" for idx, ok in enumerate(points.valid_mask) if ok]
    point_gdf = gpd.GeoDataFrame(
        {"_node_id": point_ids},
        geometry=points.valid_points.geometry.to_numpy(),
        crs=WGS84,
    )
    updated, skipped = network.insert_points(
        point_gdf,
        id_column="_node_id",
        max_distance=MAX_ROAD_INSERT_DISTANCE_M,
        return_skipped=True,
    )
    skipped_set = set(skipped["_node_id"].tolist())
    connected_ids = [pid for pid in point_ids if pid not in skipped_set]
    return updated, point_ids, connected_ids, len(skipped_set)


def _validate_positive_bound(
    value: Any,
    *,
    name: str,
    upper: float,
    unit: str,
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not (0.0 < float(value) <= upper)
    ):
        raise McpToolError(
            "invalid_argument",
            f"{name} must be a number greater than 0 and at most {upper:g} {unit}",
            f"Pass {name} in {unit} within (0, {upper:g}].",
        )
    return float(value)


def _build_road_network_titles(
    origins_label: str,
    targets_label: str,
    *,
    minimise: Literal["distance", "travel_time"],
) -> tuple[str, str]:
    metric_phrase = "travel time" if minimise == "travel_time" else "distance"
    routes_title = f"Nearest routes from {origins_label} to {targets_label} by {metric_phrase}"
    network_title = f"Road subnetwork from {origins_label} to {targets_label} by {metric_phrase}"
    return routes_title, network_title


def run_analyze_road_network(
    workspace: Workspace,
    manifest: DataManifestStore,
    *,
    origins: str,
    targets: str,
    minimise: Literal["distance", "travel_time"],
    nearest_k: int = 1,
    max_distance_km: Optional[float] = None,
    max_travel_time_min: Optional[float] = None,
    default_speed_kph: float = 30,
) -> RoadNetworkResult:
    """Find each origin's nearest targets by road using a pre-saved SpatialNetwork."""
    if minimise not in ("distance", "travel_time"):
        raise McpToolError(
            "invalid_argument",
            "minimise must be 'distance' or 'travel_time'",
            "Pass minimise='distance' or minimise='travel_time'.",
        )

    if (
        isinstance(nearest_k, bool)
        or not isinstance(nearest_k, int)
        or not (_MIN_NEAREST_K <= nearest_k <= _MAX_NEAREST_K)
    ):
        raise McpToolError(
            "invalid_argument",
            f"nearest_k must be an integer between {_MIN_NEAREST_K} and {_MAX_NEAREST_K}",
            f"Pass nearest_k from {_MIN_NEAREST_K} to {_MAX_NEAREST_K}.",
        )

    resolved_max_distance_km: Optional[float] = None
    if max_distance_km is not None:
        if minimise != "distance":
            raise McpToolError(
                "invalid_argument",
                "max_distance_km can only be used with minimise='distance'",
                "max_distance_km cannot be combined with minimise='travel_time'. "
                "Switching minimise changes the question, so tell the user and ask first. "
                "Valid combinations are max_travel_time_min with minimise='travel_time', "
                "or max_distance_km with minimise='distance'.",
            )
        resolved_max_distance_km = _validate_positive_bound(
            max_distance_km,
            name="max_distance_km",
            upper=_MAX_DISTANCE_KM,
            unit="km",
        )

    resolved_max_travel_time_min: Optional[float] = None
    if max_travel_time_min is not None:
        if minimise != "travel_time":
            raise McpToolError(
                "invalid_argument",
                "max_travel_time_min can only be used with minimise='travel_time'",
                "max_travel_time_min cannot be combined with minimise='distance'. "
                "Switching minimise changes the question, so tell the user and ask first. "
                "Valid combinations are max_distance_km with minimise='distance', "
                "or max_travel_time_min with minimise='travel_time'.",
            )
        resolved_max_travel_time_min = _validate_positive_bound(
            max_travel_time_min,
            name="max_travel_time_min",
            upper=_MAX_TRAVEL_TIME_MIN,
            unit="minutes",
        )

    if (
        isinstance(default_speed_kph, bool)
        or not isinstance(default_speed_kph, (int, float))
        or not math.isfinite(float(default_speed_kph))
        or not (_MIN_DEFAULT_SPEED_KPH <= float(default_speed_kph) <= _MAX_DEFAULT_SPEED_KPH)
    ):
        raise McpToolError(
            "invalid_argument",
            f"default_speed_kph must be between {int(_MIN_DEFAULT_SPEED_KPH)} and "
            f"{int(_MAX_DEFAULT_SPEED_KPH)} km/h",
            f"Pass default_speed_kph from {int(_MIN_DEFAULT_SPEED_KPH)} to "
            f"{int(_MAX_DEFAULT_SPEED_KPH)} km/h.",
        )
    resolved_default_speed_kph = float(default_speed_kph)

    loaded_origins = _load_validated_points_artifact(workspace, origins, role_label="origins")
    same_points = origins == targets
    loaded_targets = (
        loaded_origins
        if same_points
        else _load_validated_points_artifact(workspace, targets, role_label="targets")
    )

    origin_count = len(loaded_origins.valid_points)
    if origin_count > MAX_ORIGINS:
        raise McpToolError(
            "too_many_origins",
            f"Requested {origin_count:,} origins, exceeding the {MAX_ORIGINS:,}-origin limit",
            f"The limit is {MAX_ORIGINS:,} origins. Split the origins into batches of at most "
            f"{MAX_ORIGINS:,} points.",
        )

    # Check road dataset polygon coverage for every origin and target BEFORE loading roads.
    if same_points:
        roads_ds = manifest.select_covering_dataset_for_points(
            "roads", loaded_origins.valid_points
        )
    else:
        combined_geoms = np.concatenate(
            [
                loaded_origins.valid_points.geometry.to_numpy(),
                loaded_targets.valid_points.geometry.to_numpy(),
            ]
        )
        combined_points = gpd.GeoDataFrame(geometry=combined_geoms, crs=WGS84)
        roads_ds = manifest.select_covering_dataset_for_points("roads", combined_points)

    step_arguments: dict[str, Any] = {
        "origins": origins,
        "targets": targets,
        "minimise": minimise,
        "nearest_k": nearest_k,
    }
    if resolved_max_distance_km is not None:
        step_arguments["max_distance_km"] = resolved_max_distance_km
    if resolved_max_travel_time_min is not None:
        step_arguments["max_travel_time_min"] = resolved_max_travel_time_min
    if minimise == "travel_time":
        step_arguments["default_speed_kph"] = resolved_default_speed_kph

    step_inputs: dict[str, str] = {
        "origins": loaded_origins.artifact_id,
        "targets": loaded_targets.artifact_id,
        "roads": roads_ds.sha256,
    }
    step_datasets = {"roads": roads_ds.dataset_id}

    routes_step = StepRecord(
        tool="analyze_road_network",
        arguments=step_arguments,
        inputs=step_inputs,
        datasets=step_datasets,
        output_role="routes",
        library_version=gigaspatial.__version__,
    )
    network_step = StepRecord(
        tool="analyze_road_network",
        arguments=step_arguments,
        inputs=step_inputs,
        datasets=step_datasets,
        output_role="network",
        library_version=gigaspatial.__version__,
    )
    routes_artifact_id = compute_artifact_id(routes_step)
    routes_uri = format_artifact_uri(routes_artifact_id)
    network_artifact_id = compute_artifact_id(network_step)
    network_uri = format_artifact_uri(network_artifact_id)

    if workspace.artifacts.exists(routes_uri) and workspace.artifacts.exists(network_uri):
        cached = _load_cached_result(workspace, routes_uri, RoadNetworkResult)
        if cached is not None:
            return cached

    # Load saved SpatialNetwork exclusively by explicit path from manifest.json.
    try:
        roads = SpatialNetwork.load(roads_ds.path, data_store=manifest.data_store)
    except Exception as err:
        raise McpToolError(
            "invalid_file",
            f"Could not load road network '{roads_ds.dataset_id}' from the data directory",
            "Verify the saved SpatialNetwork directory matches manifest.json.",
        ) from err

    if len(roads.edges) == 0:
        raise McpToolError(
            "invalid_file",
            f"Road network '{roads_ds.dataset_id}' contains no road edges",
            "Verify the saved SpatialNetwork in the data directory is non-empty.",
        )

    warnings_list: list[ToolWarning] = []
    missing_origin_coords = len(loaded_origins.table) - origin_count
    missing_target_coords = (
        0 if same_points else (len(loaded_targets.table) - len(loaded_targets.valid_points))
    )
    total_missing_coords = missing_origin_coords + missing_target_coords
    if total_missing_coords > 0:
        warnings_list.append(
            ToolWarning(
                code="rows_without_coordinates",
                message=(
                    f"{total_missing_coords} row(s) have missing coordinates and were skipped."
                ),
            )
        )

    roads_with_points, origin_ids, connected_origin_ids, origins_not_connected = (
        _insert_point_set(roads, loaded_origins, id_prefix="origin")
    )
    if same_points:
        connected_target_ids = connected_origin_ids
    else:
        roads_with_points, _, connected_target_ids, _ = _insert_point_set(
            roads_with_points, loaded_targets, id_prefix="target"
        )

    if origins_not_connected > 0:
        noun = "origin is" if origins_not_connected == 1 else "origins are"
        max_insert_km = MAX_ROAD_INSERT_DISTANCE_M / 1000.0
        warnings_list.append(
            ToolWarning(
                code="origins_not_connected",
                message=(
                    f"{origins_not_connected} of {origin_count} {noun} more than "
                    f"{max_insert_km:g} km from any road and could not be connected."
                ),
            )
        )

    speed_sources: Optional[dict[str, int]] = None
    if minimise == "travel_time":
        routed_net = roads_with_points.add_edge_speeds(
            fallback=resolved_default_speed_kph,
            connection_speed=ROAD_CONNECTION_SPEED_KPH,
        ).add_edge_travel_times()
        raw_counts = routed_net.metadata.get("speeds", {}).get("counts", {})
        speed_sources = {str(k): int(v) for k, v in raw_counts.items()}

        road_edge_count = sum(
            count for rule, count in speed_sources.items() if rule != "connection_speed"
        )
        posted_count = speed_sources.get("maxspeed", 0)
        assumed_count = road_edge_count - posted_count
        if road_edge_count > 0 and assumed_count * 2 > road_edge_count:
            assumed_pct = (assumed_count / road_edge_count) * 100.0
            warnings_list.append(
                ToolWarning(
                    code="speeds_mostly_assumed",
                    message=(
                        f"{assumed_count:,} of {road_edge_count:,} road edges ({assumed_pct:.1f}%) "
                        "had no posted maxspeed tag and used imputed or default speeds."
                    ),
                )
            )

        max_time_s = (
            resolved_max_travel_time_min * 60.0
            if resolved_max_travel_time_min is not None
            else None
        )
        subnetwork, pairs = routed_net.nearest_targets_subnetwork(
            connected_origin_ids,
            connected_target_ids,
            k=nearest_k,
            max_distance=max_time_s,
            weight="travel_time",
            return_pairs=True,
        )
        if pairs.empty:
            pair_lengths_m = np.empty(0, dtype=float)
            pair_times_min = np.empty(0, dtype=float)
        else:
            pair_lengths_m = subnetwork.shortest_paths(
                pairs["origin"].tolist(),
                pairs["target"].tolist(),
                pairwise=True,
                weight="travel_time",
                geometry=True,
            )["length"].to_numpy(dtype=float)
            pair_times_min = pairs["distance"].to_numpy(dtype=float) / 60.0
    else:
        max_dist_m = (
            resolved_max_distance_km * 1000.0 if resolved_max_distance_km is not None else None
        )
        subnetwork, pairs = roads_with_points.nearest_targets_subnetwork(
            connected_origin_ids,
            connected_target_ids,
            k=nearest_k,
            max_distance=max_dist_m,
            weight="length",
            return_pairs=True,
        )
        pair_lengths_m = pairs["distance"].to_numpy(dtype=float)
        pair_times_min = np.full(len(pairs), np.nan, dtype=float)

    by_origin: dict[str, list[tuple[str, float, float]]] = {}
    for oid, tid, dist_m, time_min in zip(
        pairs["origin"].tolist(),
        pairs["target"].tolist(),
        pair_lengths_m.tolist(),
        pair_times_min.tolist(),
    ):
        by_origin.setdefault(str(oid), []).append((str(tid), float(dist_m), float(time_min)))

    route_origins: list[str] = []
    route_targets: list[Optional[str]] = []
    route_ranks: list[Any] = []
    route_distances: list[float] = []
    route_times: list[float] = []
    origins_without_target = 0

    for oid in origin_ids:
        matches = by_origin.get(oid)
        if matches:
            for rank, (tid, dist_m, time_min) in enumerate(matches, start=1):
                route_origins.append(oid)
                route_targets.append(tid)
                route_ranks.append(rank)
                route_distances.append(dist_m)
                route_times.append(time_min)
        else:
            origins_without_target += 1
            route_origins.append(oid)
            route_targets.append(None)
            route_ranks.append(pd.NA)
            route_distances.append(np.nan)
            route_times.append(np.nan)

    if origins_without_target > 0:
        noun = "origin" if origins_without_target == 1 else "origins"
        detail = (
            f" (including {origins_not_connected} not connected to a road)"
            if origins_not_connected > 0
            else ""
        )
        warnings_list.append(
            ToolWarning(
                code="origins_without_target",
                message=(
                    f"{origins_without_target} of {origin_count} {noun} reached no target{detail}."
                ),
            )
        )

    routes_df = pd.DataFrame(
        {
            "origin": pd.Series(route_origins, dtype="string"),
            "target": pd.Series(route_targets, dtype="string"),
            "rank": pd.array(route_ranks, dtype="Int64"),
            "distance_m": np.array(route_distances, dtype="float64"),
            "travel_time_min": np.array(route_times, dtype="float64"),
        }
    )

    nearest_rows = routes_df.loc[(routes_df["rank"] == 1).fillna(False)]
    if len(nearest_rows) >= MIN_VALUES_FOR_STATS:
        median_distance_m: Optional[float] = float(
            np.median(nearest_rows["distance_m"].to_numpy(dtype=float))
        )
        median_travel_time_min: Optional[float] = (
            float(np.median(nearest_rows["travel_time_min"].to_numpy(dtype=float)))
            if minimise == "travel_time"
            else None
        )
    else:
        median_distance_m = None
        median_travel_time_min = None

    derived_inputs = [origins] if same_points else [origins, targets]
    derived_from = [*derived_inputs, roads_ds.dataset_id]
    is_private = is_derived_private(workspace.artifacts, derived_inputs)

    origins_label = _points_source_label(workspace, origins, loaded_origins.summary)
    targets_label = (
        origins_label
        if same_points
        else _points_source_label(workspace, targets, loaded_targets.summary)
    )
    routes_title, network_title = _build_road_network_titles(
        origins_label,
        targets_label,
        minimise=minimise,
    )

    network_edges = subnetwork.edges_gdf
    network_units: dict[str, str] = {"length": "m"}
    if "speed_kph" in network_edges.columns:
        network_units["speed_kph"] = "km/h"
    if "travel_time" in network_edges.columns:
        network_units["travel_time"] = "s"
    net_bounds = subnetwork.bounds
    raw_network_bbox = (
        (
            float(net_bounds[0]),
            float(net_bounds[1]),
            float(net_bounds[2]),
            float(net_bounds[3]),
        )
        if all(math.isfinite(v) for v in net_bounds)
        else None
    )

    network_built = build_artifact_summary(
        network_edges,
        uri=network_uri,
        kind="network",
        title=network_title,
        private=is_private,
        data_path=f"artifacts/{network_artifact_id}/{_ROAD_NETWORK_SUBDIR}",
        script_path=f"artifacts/{network_artifact_id}/{SCRIPT_FILENAME}",
        media_type="inode/directory",
        derived_from=derived_from,
        units=network_units,
        id_columns=("u", "v", "key", "osmid"),
        geometry_type="LineString",
        crs="EPSG:4326",
        bbox=raw_network_bbox,
    )
    routes_built = build_artifact_summary(
        routes_df,
        uri=routes_uri,
        kind="table",
        title=routes_title,
        private=is_private,
        data_path=f"artifacts/{routes_artifact_id}/{DATA_PARQUET_FILENAME}",
        script_path=f"artifacts/{routes_artifact_id}/{SCRIPT_FILENAME}",
        media_type="application/vnd.apache.parquet",
        derived_from=derived_from,
        units={"distance_m": "m", "travel_time_min": "min"},
        id_columns=("origin", "target"),
    )

    network_script = render_step_script(
        workspace,
        manifest,
        step=network_step,
        summary=network_built.summary,
    )
    routes_script = render_step_script(
        workspace,
        manifest,
        step=routes_step,
        summary=routes_built.summary,
    )

    result = RoadNetworkResult(
        routes=routes_built.summary,
        network=network_built.summary,
        minimise=minimise,
        origin_count=origin_count,
        origins_without_target=origins_without_target,
        median_distance_m=median_distance_m,
        median_travel_time_min=median_travel_time_min,
        speed_sources=speed_sources,
        datasets=[roads_ds.to_dataset_used()],
        warnings=warnings_list,
    )

    saved_network = workspace.artifacts.save_directory_artifact(
        step=network_step,
        write_data=lambda store, subdir: subnetwork.save(subdir, data_store=store),
        summary=network_built.summary,
        script=network_script,
        data_subdir=_ROAD_NETWORK_SUBDIR,
    )
    saved_routes = workspace.artifacts.save_table_artifact(
        step=routes_step,
        df=routes_df,
        summary=routes_built.summary,
        result=result,
        script=routes_script,
    )
    if saved_routes != routes_built.summary or saved_network != network_built.summary:
        stored_res = _load_cached_result(workspace, routes_uri, RoadNetworkResult)
        if stored_res is not None:
            return stored_res
        return result.model_copy(update={"routes": saved_routes, "network": saved_network})
    return result


def _validate_finite_range(
    value: Any,
    *,
    name: str,
    low: float,
    high: float,
    unit: str,
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not (low <= float(value) <= high)
    ):
        raise McpToolError(
            "invalid_argument",
            f"{name} must be a finite number between {low:g} and {high:g} {unit}",
            f"Pass {name} in {unit} within [{low:g}, {high:g}].",
        )
    return float(value)


def _detect_itur_state() -> str:
    """Return a deterministic token describing optional ``itur`` availability."""
    try:
        itur_pkg = importlib.import_module("itur")
    except ImportError:
        return "absent"
    if itur_pkg is None:
        return "absent"

    models = getattr(itur_pkg, "models", None)
    available: list[str] = []
    for model_name in ("itu453", "itu676", "itu837"):
        if models is not None and hasattr(models, model_name):
            available.append(model_name)
            continue
        try:
            if importlib.import_module(f"itur.models.{model_name}") is not None:
                available.append(model_name)
        except ImportError:
            pass

    if not available:
        return "absent"
    version = getattr(itur_pkg, "__version__", "unknown")
    return f"installed:{version}:{','.join(available)}"


def _build_rf_link_title(
    propagation_model: Literal["itu_p526", "p1812"],
    frequency_mhz: float,
    polarization: Literal["H", "V"],
) -> str:
    freq_label = f"{int(frequency_mhz)}" if frequency_mhz.is_integer() else f"{frequency_mhz:g}"
    return (
        f"RF link elevation profile ({propagation_model}, {freq_label} MHz, "
        f"{polarization}, no clutter)"
    )


def run_evaluate_rf_link(
    workspace: Workspace,
    manifest: DataManifestStore,
    *,
    tx_lat: float,
    tx_lon: float,
    rx_lat: float,
    rx_lon: float,
    tx_height_m: float,
    rx_height_m: float,
    frequency_mhz: float,
    tx_power_dbm: float,
    tx_gain_dbi: float,
    rx_gain_dbi: float,
    rx_sensitivity_dbm: float,
    propagation_model: Literal["itu_p526", "p1812"] = "itu_p526",
    polarization: Literal["H", "V"] = "V",
) -> RfLinkResult:
    """Evaluate one point-to-point radio link over offline SRTM terrain (no clutter)."""
    tx_lat_val = _validate_finite_range(
        tx_lat, name="tx_lat", low=_MIN_LAT_DEG, high=_MAX_LAT_DEG, unit="degrees"
    )
    tx_lon_val = _validate_finite_range(
        tx_lon, name="tx_lon", low=_MIN_LON_DEG, high=_MAX_LON_DEG, unit="degrees"
    )
    rx_lat_val = _validate_finite_range(
        rx_lat, name="rx_lat", low=_MIN_LAT_DEG, high=_MAX_LAT_DEG, unit="degrees"
    )
    rx_lon_val = _validate_finite_range(
        rx_lon, name="rx_lon", low=_MIN_LON_DEG, high=_MAX_LON_DEG, unit="degrees"
    )
    if tx_lat_val == rx_lat_val and tx_lon_val == rx_lon_val:
        raise McpToolError(
            "invalid_argument",
            "Transmitter and receiver coordinates must be distinct",
            "Provide two different WGS84 coordinates for tx and rx.",
        )

    tx_h = _validate_finite_range(
        tx_height_m,
        name="tx_height_m",
        low=_MIN_ANTENNA_HEIGHT_M,
        high=_MAX_ANTENNA_HEIGHT_M,
        unit="m",
    )
    rx_h = _validate_finite_range(
        rx_height_m,
        name="rx_height_m",
        low=_MIN_ANTENNA_HEIGHT_M,
        high=_MAX_ANTENNA_HEIGHT_M,
        unit="m",
    )
    freq_mhz = _validate_finite_range(
        frequency_mhz,
        name="frequency_mhz",
        low=_MIN_FREQ_MHZ,
        high=_MAX_FREQ_MHZ,
        unit="MHz",
    )
    tx_pwr = _validate_finite_range(
        tx_power_dbm,
        name="tx_power_dbm",
        low=_MIN_TX_POWER_DBM,
        high=_MAX_TX_POWER_DBM,
        unit="dBm",
    )
    tx_gain = _validate_finite_range(
        tx_gain_dbi,
        name="tx_gain_dbi",
        low=_MIN_ANTENNA_GAIN_DBI,
        high=_MAX_ANTENNA_GAIN_DBI,
        unit="dBi",
    )
    rx_gain = _validate_finite_range(
        rx_gain_dbi,
        name="rx_gain_dbi",
        low=_MIN_ANTENNA_GAIN_DBI,
        high=_MAX_ANTENNA_GAIN_DBI,
        unit="dBi",
    )
    rx_sens = _validate_finite_range(
        rx_sensitivity_dbm,
        name="rx_sensitivity_dbm",
        low=_MIN_RX_SENSITIVITY_DBM,
        high=_MAX_RX_SENSITIVITY_DBM,
        unit="dBm",
    )

    if propagation_model not in ("itu_p526", "p1812"):
        raise McpToolError(
            "invalid_argument",
            "propagation_model must be 'itu_p526' or 'p1812'",
            "Pass propagation_model='itu_p526' or propagation_model='p1812'.",
        )
    if polarization not in ("H", "V"):
        raise McpToolError(
            "invalid_argument",
            "polarization must be 'H' or 'V'",
            "Pass polarization='H' (horizontal) or polarization='V' (vertical).",
        )

    if propagation_model == "p1812":
        if not (_MIN_FREQ_MHZ <= freq_mhz <= _P1812_MAX_FREQ_MHZ):
            raise McpToolError(
                "invalid_argument",
                f"propagation_model='p1812' accepts 30 to 6,000 MHz only (got {freq_mhz:g} MHz)",
                "P.1812 cannot be used at this frequency. If the user chose P.1812, "
                "tell them and ask before switching models. propagation_model='itu_p526' "
                "covers frequencies above 6,000 MHz.",
            )
        if not (-_P1812_MAX_LAT_DEG <= tx_lat_val <= _P1812_MAX_LAT_DEG) or not (
            -_P1812_MAX_LAT_DEG <= rx_lat_val <= _P1812_MAX_LAT_DEG
        ):
            raise McpToolError(
                "invalid_argument",
                "propagation_model='p1812' requires endpoint latitudes within [-80, 80] degrees",
                "P.1812 cannot be used at latitudes beyond 80 degrees. If the user chose P.1812, "
                "tell them and ask before switching models. propagation_model='itu_p526' "
                "covers latitudes beyond 80 degrees.",
            )

    # Check elevation polygon coverage for both ends BEFORE opening SRTM files.
    endpoints = gpd.GeoDataFrame(
        geometry=[Point(tx_lon_val, tx_lat_val), Point(rx_lon_val, rx_lat_val)],
        crs=WGS84,
    )
    elev_ds = manifest.select_covering_dataset_for_points(
        "elevation",
        endpoints,
        prefer_finest=True,
        point_label="endpoint",
    )
    if not manifest.data_store.is_dir(elev_ds.path):
        raise McpToolError(
            "invalid_file",
            f"Elevation dataset '{elev_ds.dataset_id}' must be a directory of SRTM .hgt.zip tiles",
            "Verify the elevation path in manifest.json points to a tile folder.",
        )

    step_arguments: dict[str, Any] = {
        "tx_lat": tx_lat_val,
        "tx_lon": tx_lon_val,
        "rx_lat": rx_lat_val,
        "rx_lon": rx_lon_val,
        "tx_height_m": tx_h,
        "rx_height_m": rx_h,
        "frequency_mhz": freq_mhz,
        "tx_power_dbm": tx_pwr,
        "tx_gain_dbi": tx_gain,
        "rx_gain_dbi": rx_gain,
        "rx_sensitivity_dbm": rx_sens,
        "propagation_model": propagation_model,
        "polarization": polarization,
    }
    step = StepRecord(
        tool="evaluate_rf_link",
        arguments=step_arguments,
        inputs={
            "elevation": elev_ds.sha256,
            "itur": _detect_itur_state(),
        },
        datasets={"elevation": elev_ds.dataset_id},
        library_version=gigaspatial.__version__,
    )
    artifact_id = compute_artifact_id(step)
    uri = format_artifact_uri(artifact_id)

    cached = _load_cached_result(workspace, uri, RfLinkResult)
    if cached is not None:
        return cached

    # Load SRTM strictly from manifest.json without creating NasaSRTMDownloader.
    manager = SRTMManager(
        srtm_directory=elev_ds.path,
        downloader=False,  # type: ignore[arg-type]
        data_store=manifest.data_store,
    )
    try:
        if not manager.tile_index:
            raise McpToolError(
                "invalid_file",
                f"Elevation dataset '{elev_ds.dataset_id}' contains no SRTM .hgt.zip tiles",
                "Verify the elevation directory in the data bundle contains .hgt.zip files.",
            )

        radio = RadioConfig(
            frequency_mhz=freq_mhz,
            tx_power_dbm=tx_pwr,
            tx_gain_dbi=tx_gain,
            rx_gain_dbi=rx_gain,
            rx_sensitivity_dbm=rx_sens,
            polarization=polarization,
        )
        if propagation_model == "p1812":
            link_config = LinkBudgetConfig(
                propagation_model="p1812",
                p1812_time_pct=P1812_FIXED_TIME_PCT,
                p1812_location_pct=P1812_FIXED_LOCATION_PCT,
                p1812_sigma_location_db=P1812_FIXED_SIGMA_LOCATION_DB,
            )
        else:
            link_config = LinkBudgetConfig(propagation_model="itu_p526")

        analyzer = LinkBudgetAnalyzer.from_manager(manager, config=link_config)
        with warnings.catch_warnings():
            # Library UserWarnings for missing itur (>= 10 GHz) and no clutter (>= 3 GHz)
            # are represented structurally via ToolWarning and the profile title/description.
            warnings.simplefilter("ignore", UserWarning)
            link_result = analyzer.analyze(
                start_lat=tx_lat_val,
                start_lon=tx_lon_val,
                end_lat=rx_lat_val,
                end_lon=rx_lon_val,
                radio=radio,
                tx_height_m=tx_h,
                rx_height_m=rx_h,
            )
    except McpToolError:
        raise
    except FileNotFoundError as err:
        raise McpToolError(
            "out_of_coverage",
            f"The link path crosses an area without an SRTM tile in '{elev_ds.dataset_id}'",
            "Call list_catalog to see what elevation coverage is available.",
        ) from err
    except ValueError as err:
        raise McpToolError(
            "invalid_argument",
            "Could not evaluate the radio link for the requested coordinates and parameters",
            "Verify both endpoints lie on valid elevation data without voids and satisfy model bounds.",
        ) from err
    finally:
        manager._temp_dir.cleanup()

    meta = link_result.metadata
    warnings_list: list[ToolWarning] = []

    if meta.get("gas_skipped"):
        if propagation_model == "p1812":
            gas_msg = (
                "ITU-R P.676 gaseous attenuation was skipped because the optional 'itur' "
                "package is unavailable; no gas loss was added (P.1812 basic transmission "
                "loss omits gas loss, so the P.1812 path loss is not partial)."
            )
        else:
            gas_msg = (
                "ITU-R P.676 gaseous attenuation was skipped because the optional 'itur' "
                "package is unavailable; no gas loss is included in path_loss_db."
            )
        warnings_list.append(ToolWarning(code="gas_loss_not_modelled", message=gas_msg))

    multipath_only = bool(
        meta.get("rain_skipped") or meta.get("availability_multipath_only")
    )
    availability_scope: Literal["multipath_and_rain", "multipath_only"] = (
        "multipath_only" if multipath_only else "multipath_and_rain"
    )
    if multipath_only:
        warnings_list.append(
            ToolWarning(
                code="rain_not_modelled",
                message=(
                    "ITU-R P.837/P.530 rain attenuation was skipped because the optional "
                    "'itur' package is unavailable; availability_pct counts multipath fading only."
                ),
            )
        )

    dn_source = meta.get("dn_source")
    geoclimatic_source = meta.get("geoclimatic_source")
    dn_fallback = dn_source == "climate_zone_fallback"
    geo_fallback = geoclimatic_source == "climate_zone_fallback"

    refractivity_source: Optional[Literal["itu-r-p453", "climate_zone_fallback"]] = None
    if dn_fallback or geo_fallback:
        refractivity_source = "climate_zone_fallback"
        if dn_fallback and geo_fallback:
            ref_msg = (
                "ITU-R P.453 refractivity maps were unavailable; used the climate-zone "
                "fallback for dn_source and geoclimatic_source, which affects P.1812 "
                "path_loss_db and availability_pct."
            )
        elif dn_fallback:
            ref_msg = (
                "ITU-R P.453 refractivity maps were unavailable; used the climate-zone "
                "fallback for dn_source, which affects P.1812 path_loss_db."
            )
        else:
            ref_msg = (
                "ITU-R P.453 refractivity maps were unavailable; used the climate-zone "
                "fallback for geoclimatic_source, which affects availability_pct."
            )
        warnings_list.append(ToolWarning(code="refractivity_fallback", message=ref_msg))
    elif dn_source == "itu-r-p453" or geoclimatic_source == "itu-r-p453":
        refractivity_source = "itu-r-p453"

    profile_df = link_result.los_result.profile.copy()
    lats = profile_df["latitude"].to_numpy(dtype=float)
    lons = profile_df["longitude"].to_numpy(dtype=float)
    raw_bbox = (
        float(np.min(lons)),
        float(np.min(lats)),
        float(np.max(lons)),
        float(np.max(lats)),
    )

    title = _build_rf_link_title(propagation_model, freq_mhz, polarization)
    built = build_artifact_summary(
        profile_df,
        uri=uri,
        kind="profile",
        title=title,
        private=False,
        data_path=f"artifacts/{artifact_id}/{DATA_PARQUET_FILENAME}",
        script_path=f"artifacts/{artifact_id}/{SCRIPT_FILENAME}",
        media_type="application/vnd.apache.parquet",
        derived_from=[elev_ds.dataset_id],
        units=_RF_PROFILE_UNITS,
        coordinate_columns=("latitude", "longitude"),
        geometry_type=None,
        crs="EPSG:4326",
        bbox=raw_bbox,
    )
    script_text = render_step_script(
        workspace,
        manifest,
        step=step,
        summary=built.summary,
    )

    result = RfLinkResult(
        profile=built.summary,
        status=link_result.status,
        propagation_model=propagation_model,
        distance_km=float(meta["distance_km"]),
        fspl_db=float(link_result.fspl_db),
        path_loss_db=float(link_result.path_loss_db),
        rx_power_dbm=float(link_result.rx_power_dbm),
        fade_margin_db=float(link_result.fade_margin_db),
        gas_loss_db=(
            float(link_result.gas_loss_db)
            if link_result.gas_loss_db is not None
            else None
        ),
        rain_loss_001_db=(
            float(link_result.rain_loss_001_db)
            if link_result.rain_loss_001_db is not None
            else None
        ),
        availability_pct=float(link_result.availability_pct),
        availability_scope=availability_scope,
        refractivity_source=refractivity_source,
        line_of_sight=bool(link_result.los_result.is_visual_los),
        datasets=[elev_ds.to_dataset_used()],
        warnings=warnings_list,
    )

    saved = workspace.artifacts.save_table_artifact(
        step=step,
        df=profile_df,
        summary=built.summary,
        result=result,
        script=script_text,
    )
    if saved != built.summary:
        stored_res = _load_cached_result(workspace, uri, RfLinkResult)
        if stored_res is not None:
            return stored_res
        return result.model_copy(update={"profile": saved})
    return result
