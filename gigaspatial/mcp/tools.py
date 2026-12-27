"""Offline domain implementations for GigaSpatial MCP tools.

This module never imports the optional ``mcp`` SDK package and contains no
network or download code.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import PurePosixPath
from typing import Any, Optional, Union

import geopandas as gpd
import pandas as pd

import gigaspatial
from gigaspatial.core.io.readers import read_dataset
from gigaspatial.mcp.artifacts import (
    DATA_PARQUET_FILENAME,
    compute_artifact_id,
    compute_artifact_uri,
    format_artifact_uri,
)
from gigaspatial.mcp.crs import normalize_csv_points, normalize_geodataframe_crs
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.manifest import DataManifestStore
from gigaspatial.mcp.models import (
    ArtifactKind,
    CatalogResult,
    DatasetKind,
    InspectResult,
    StepRecord,
    ToolWarning,
    sanitize_column_names,
)
from gigaspatial.mcp.paths import ValidatedInputFile
from gigaspatial.mcp.summaries import build_artifact_summary
from gigaspatial.mcp.workspace import Workspace

__all__ = ["run_inspect_dataset", "run_list_catalog"]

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


def _load_cached_inspect_result(
    workspace: Workspace,
    uri: str,
) -> Optional[InspectResult]:
    if not workspace.artifacts.exists(uri):
        return None
    cached = workspace.artifacts.read_result(uri)
    if cached is not None:
        return InspectResult.model_validate(cached)
    return InspectResult(artifact=workspace.artifacts.read_summary(uri))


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
        script_path=None,
        derived_from=[],
        coordinate_columns=coord_columns,
        crs=resolved_crs,
    )
    result = InspectResult(artifact=built.summary, warnings=warnings_list)

    saved = workspace.artifacts.save_table_artifact(
        step=step,
        df=data,
        summary=built.summary,
        result=result,
        script=None,
    )
    if saved != built.summary:
        stored_res = _load_cached_inspect_result(workspace, uri)
        if stored_res is not None:
            return stored_res
        return InspectResult(artifact=saved, warnings=warnings_list)
    return result
