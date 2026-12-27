"""Offline domain implementations for GigaSpatial MCP tools.

This module never imports the optional ``mcp`` SDK package and contains no
network or download code.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Literal, Optional, Sequence, TypeVar, Union

import geopandas as gpd
import h3
import pandas as pd
import pyproj
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

import gigaspatial
from gigaspatial.core.io.readers import read_dataset
from gigaspatial.generators.zonal.base import ZonalViewGenerator
from gigaspatial.generators.zonal.h3 import H3ViewGenerator
from gigaspatial.grid.h3 import H3Hexagons
from gigaspatial.mcp.artifacts import (
    DATA_PARQUET_FILENAME,
    SCRIPT_FILENAME,
    compute_artifact_id,
    compute_artifact_uri,
    format_artifact_uri,
    is_artifact_uri,
    is_derived_private,
    parse_artifact_uri,
)
from gigaspatial.mcp.crs import (
    WGS84,
    geodesic_area_km2,
    normalize_csv_points,
    normalize_geodataframe_crs,
)
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.manifest import DataManifestStore, LoadedDataset
from gigaspatial.mcp.models import (
    MAX_GRID_CELLS,
    AreaTotal,
    ArtifactKind,
    CatalogResult,
    DatasetKind,
    DatasetUsed,
    GridMetric,
    H3ViewResult,
    InspectResult,
    Model,
    StepRecord,
    ToolWarning,
    sanitize_column_names,
)
from gigaspatial.mcp.paths import ValidatedInputFile
from gigaspatial.mcp.scripts import render_step_script
from gigaspatial.mcp.summaries import build_artifact_summary, compute_top_cells
from gigaspatial.mcp.workspace import Workspace
from gigaspatial.processing.tif_processor import TifProcessor

__all__ = ["run_build_h3_view", "run_inspect_dataset", "run_list_catalog"]

_MIN_H3_RESOLUTION = 4
_MAX_H3_RESOLUTION = 9
_POPULATION_1KM_MAX_H3_RES = 6
_CELL_EXTENSION_WARN_THRESHOLD = 0.01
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


def run_inspect_dataset(
    workspace: Workspace,
    *,
    file_name: str,
    latitude_column: Optional[str] = None,
    longitude_column: Optional[str] = None,
    crs: Optional[str] = None,
) -> InspectResult:
    """Read one user file from ``inputs/`` and register it as a private artifact."""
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


def _read_manifest_vector(
    manifest: DataManifestStore,
    dataset: LoadedDataset,
) -> gpd.GeoDataFrame:
    """Read a vector dataset from the read-only manifest store by explicit path."""
    try:
        loaded = read_dataset(
            dataset.path,
            data_store=manifest.data_store,
            validate_crs=False,
        )
    except McpToolError:
        raise
    except Exception as err:
        raise McpToolError(
            "invalid_file",
            f"Could not read dataset '{dataset.dataset_id}' from the data directory",
            "Verify the dataset file is readable and matches manifest.json.",
        ) from err

    if not isinstance(loaded, gpd.GeoDataFrame) or loaded.active_geometry_name is None:
        raise McpToolError(
            "invalid_file",
            f"Dataset '{dataset.dataset_id}' is not a readable vector dataset",
            "Verify the dataset file in the data directory has a geometry column.",
        )

    if loaded.crs is None:
        loaded = loaded.set_crs(dataset.entry.crs)
    if pyproj.CRS.from_user_input(loaded.crs) != WGS84:
        loaded = loaded.to_crs(WGS84)
    return loaded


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


def run_build_h3_view(
    workspace: Workspace,
    manifest: DataManifestStore,
    *,
    area: str,
    h3_resolution: int,
    metrics: Sequence[GridMetric],
) -> H3ViewResult:
    """Compute population and/or building counts for an area and map them onto H3 cells."""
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
            "Choose a resolution from 4 to 9 (6 is 36 km2, 7 is 5 km2, 8 is 0.7 km2, 9 is 0.1 km2).",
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

    boundary_dataset: Optional[LoadedDataset] = None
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
        boundary_dataset = manifest.get(area)
        if boundary_dataset.kind != "boundary":
            raise McpToolError(
                "invalid_argument",
                f"Dataset '{area}' has kind '{boundary_dataset.kind}', expected 'boundary'",
                "Call list_catalog(kind='boundary') to see available boundary datasets.",
            )
        is_private = False
        boundary_gdf = _read_manifest_vector(manifest, boundary_dataset)
        area_geom = _extract_polygonal_area(boundary_gdf)
        area_input_hash = boundary_dataset.sha256
        area_label = boundary_dataset.entry.title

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

    step = StepRecord(
        tool="build_h3_view",
        arguments={
            "area": area,
            "h3_resolution": h3_resolution,
            "metrics": metric_list,
        },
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
            buildings_gdf = _read_manifest_vector(manifest, bld_ds)
            buildings_geom = buildings_gdf[[buildings_gdf.active_geometry_name]]
            area_gen.map_points(buildings_geom, output_column="building_count")
            cells.map_points(buildings_geom, output_column="building_count")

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
