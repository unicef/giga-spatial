"""Contract models, bounds, and annotations for GigaSpatial MCP v1.

All models in this module use Pydantic only and never import the optional
``mcp`` package.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1"
MAX_GRID_CELLS = 50_000
MAX_ORIGINS = 1_000
MIN_VALUES_FOR_STATS = 5
MAX_DISTINCT_VALUES = 20
MIN_ROWS_FOR_PRIVATE_VALUE = 5
MAX_PRIVATE_COLUMN_NAME_LENGTH = 64
TOP_CELL_COUNT = 5
ARTIFACT_URI_PATTERN = r"^gigaspatial://artifacts/[0-9a-f]{16}$"
AUTHORITY_CODE_PATTERN = r"^[A-Za-z][A-Za-z0-9_]*:[A-Za-z0-9_]+$"

RASTER_DATASET_KINDS: frozenset[str] = frozenset({"population", "elevation"})
RASTER_SUFFIXES: frozenset[str] = frozenset(
    {".tif", ".tiff", ".img", ".vrt", ".nc", ".jp2", ".hgt", ".asc"}
)
CENTROIDS_SUFFIX = ".npz"


def has_control_chars(text: str) -> bool:
    """Return True if ``text`` contains any Unicode control/format character."""
    return any(unicodedata.category(ch).startswith("C") for ch in text)


def _needs_private_rename(name: str) -> bool:
    return len(name) > MAX_PRIVATE_COLUMN_NAME_LENGTH or has_control_chars(name)


def sanitize_column_names(
    names: Sequence[str],
    *,
    private: bool,
) -> tuple[list[str], dict[str, str]]:
    """Sanitize private column names longer than 64 chars or with control chars.

    Returns ``(display_names, column_name_map)`` where ``column_name_map`` maps
    each generated ``column_<n>`` display name back to its real column name.
    """
    if not private:
        return list(names), {}

    reserved = {name for name in names if not _needs_private_rename(name)}
    display_names: list[str] = []
    name_map: dict[str, str] = {}
    counter = 1

    for name in names:
        if not _needs_private_rename(name):
            display_names.append(name)
            continue
        while f"column_{counter}" in reserved:
            counter += 1
        alias = f"column_{counter}"
        counter += 1
        reserved.add(alias)
        display_names.append(alias)
        name_map[alias] = name

    return display_names, name_map


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ----- shared outputs

WarningCode = Literal[
    "cells_extend_beyond_area",
    "cells_without_data",
    "buffer_crosses_coverage",
    "rows_without_coordinates",
    "crs_assumed",
    "speeds_mostly_assumed",
    "origins_not_connected",
    "origins_without_target",
    "gas_loss_not_modelled",
    "rain_not_modelled",
    "refractivity_fallback",
]


class ToolWarning(Model):
    code: WarningCode
    message: str


class ColumnStats(Model):
    """Statistics of a column's non-null values.

    `median` is null for fewer than 5 values. In private artifacts `sum` and
    `mean` are too, and `min` and `max` are always null.
    """

    sum: Optional[float] = None
    mean: Optional[float] = None
    median: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None


class ColumnInfo(Model):
    name: str
    dtype: str
    null_count: int = Field(ge=0)
    unit: Optional[str] = None
    values: Optional[dict[str, int]] = Field(
        default=None,
        description="Distinct values and their row counts, when they may be shown.",
    )
    stats: Optional[ColumnStats] = None


ArtifactKind = Literal["points", "zones", "table", "h3_view", "network", "profile"]


class ArtifactSummary(Model):
    schema_version: Literal["1"] = SCHEMA_VERSION
    uri: str = Field(pattern=ARTIFACT_URI_PATTERN)
    kind: ArtifactKind
    title: str
    private: bool = Field(description="True if any input came from the user's files.")
    data_path: str = Field(description="Path of the data, relative to the workspace.")
    script_path: Optional[str] = Field(
        default=None,
        description="Python script that reproduces this artifact, relative to the workspace.",
    )
    media_type: Literal["application/vnd.apache.parquet", "inode/directory"]
    row_count: int = Field(ge=0)
    geometry_type: Optional[Literal["Point", "LineString", "Polygon", "H3"]] = None
    crs: Optional[str] = Field(default=None, description="Authority code, such as EPSG:4326.")
    bbox: Optional[tuple[float, float, float, float]] = Field(
        default=None,
        description="West, south, east, north in WGS84 degrees. Rounded outwards to 0.1 in private artifacts.",
    )
    columns: list[ColumnInfo]
    derived_from: list[str] = Field(
        default_factory=list,
        description="Catalog IDs and artifact URIs used.",
    )

    @model_validator(mode="after")
    def _check_privacy_and_stats(self) -> "ArtifactSummary":
        for column in self.columns:
            if column.null_count > self.row_count:
                raise ValueError(
                    f"null_count ({column.null_count}) cannot exceed row_count ({self.row_count}) "
                    f"for column {column.name}"
                )
            if column.values is not None:
                if len(column.values) > MAX_DISTINCT_VALUES:
                    raise ValueError(
                        f"values must have at most {MAX_DISTINCT_VALUES} entries for column {column.name}"
                    )
                if self.private and any(
                    count < MIN_ROWS_FOR_PRIVATE_VALUE for count in column.values.values()
                ):
                    raise ValueError(
                        f"private values must each appear in at least {MIN_ROWS_FOR_PRIVATE_VALUE} "
                        f"rows for column {column.name}"
                    )
            if column.stats is None:
                continue
            few = self.row_count - column.null_count < MIN_VALUES_FOR_STATS
            hidden = {"median"} if few else set()
            if self.private:
                hidden |= {"min", "max"} | ({"sum", "mean"} if few else set())
            shown = sorted(name for name in hidden if getattr(column.stats, name) is not None)
            if shown:
                raise ValueError(f"{', '.join(shown)} must be null for column {column.name}")
        return self


class DatasetUsed(Model):
    dataset_id: str
    year: Optional[int] = None
    resolution_m: Optional[float] = None
    attribution: str


class ToolResult(Model):
    schema_version: Literal["1"] = SCHEMA_VERSION
    warnings: list[ToolWarning] = Field(default_factory=list)


# ----- list_catalog

DatasetKind = Literal["boundary", "population", "buildings", "roads", "elevation"]


class CatalogEntry(Model):
    dataset_id: str
    kind: DatasetKind
    title: str
    coverage: str
    coverage_bbox: tuple[float, float, float, float]
    year: Optional[int] = None
    resolution_m: Optional[float] = None
    crs: str
    unit: Optional[str] = None
    nodata: Optional[float] = None
    licence: str
    attribution: str
    boundary_names: Optional[list[str]] = Field(
        default=None,
        description=(
            "Boundaries inside the dataset, sorted, at most 100. An ID stands in for a name "
            "that is not unique or cannot be shown. Null unless there are two or more."
        ),
    )
    boundary_count: Optional[int] = None
    boundaries_truncated: Optional[bool] = Field(
        default=None,
        description="True if boundary_names leaves some out. Those can still be selected.",
    )


class CatalogResult(ToolResult):
    datasets: list[CatalogEntry]


# ----- inspect_dataset


class InspectResult(ToolResult):
    artifact: ArtifactSummary


# ----- build_h3_view

GridMetric = Literal["population", "building_count"]


class AreaTotal(Model):
    metric: GridMetric
    unit: Literal["people", "buildings"]
    in_area: float = Field(
        description="Total inside the area itself. Use this to answer 'how many in X'."
    )
    in_cells: float = Field(
        description="Total over all cells, including parts outside the area."
    )


class TopCell(Model):
    zone_id: str
    value: float


class TopCells(Model):
    metric: GridMetric
    cells: list[TopCell] = Field(
        max_length=TOP_CELL_COUNT,
        description="Highest value first, ties by zone_id.",
    )


class SelectedBoundary(Model):
    boundary_id: str
    name: Optional[str] = Field(description="Null if the name in the file cannot be shown.")


class H3ViewResult(ToolResult):
    artifact: ArtifactSummary
    h3_resolution: int
    area_km2: float
    cell_count: int
    totals: list[AreaTotal]
    top_cells: Optional[list[TopCells]] = Field(
        default=None,
        description="The 5 cells with the highest values, per metric. Null if the artifact is private.",
    )
    datasets: list[DatasetUsed]
    boundary: Optional[SelectedBoundary] = Field(
        default=None,
        description="The one boundary counted. Null if the whole area was used.",
    )

    @model_validator(mode="after")
    def _check_top_cells(self) -> "H3ViewResult":
        if self.artifact.private and self.top_cells is not None:
            raise ValueError("top_cells must be null for a private artifact")
        return self


# ----- enrich_points

PointMetric = Literal["population_in_radius", "nearest_building"]


class EnrichPointsResult(ToolResult):
    artifact: ArtifactSummary
    point_count: int
    radius_m: Optional[float] = None
    datasets: list[DatasetUsed]


# ----- analyze_road_network


class RoadNetworkResult(ToolResult):
    routes: ArtifactSummary = Field(description="One row per origin and selected target.")
    network: ArtifactSummary = Field(description="The roads those routes use.")
    minimise: Literal["distance", "travel_time"]
    origin_count: int
    origins_without_target: int = Field(
        description="Origins with no target within the limit, including those not connected to a road."
    )
    median_distance_m: Optional[float] = Field(
        default=None,
        description="To each origin's nearest target. Null for fewer than 5 origins with a target.",
    )
    median_travel_time_min: Optional[float] = Field(
        default=None,
        description="As median_distance_m. Also null with minimise=distance.",
    )
    speed_sources: Optional[dict[str, int]] = Field(
        default=None,
        description="Number of roads whose speed came from each rule.",
    )
    datasets: list[DatasetUsed]


# ----- evaluate_rf_link


class RfLinkResult(ToolResult):
    profile: ArtifactSummary
    status: Literal["clear", "marginal", "blocked"]
    propagation_model: Literal["itu_p526", "p1812"]
    distance_km: float
    fspl_db: float
    path_loss_db: float
    rx_power_dbm: float
    fade_margin_db: float
    gas_loss_db: Optional[float]
    rain_loss_001_db: Optional[float]
    availability_pct: float
    availability_scope: Literal["multipath_and_rain", "multipath_only"]
    refractivity_source: Optional[Literal["itu-r-p453", "climate_zone_fallback"]] = None
    line_of_sight: bool
    datasets: list[DatasetUsed]


# ----- manifest and step records


class ManifestEntry(Model):
    """Single dataset entry in a data bundle's ``manifest.json``."""

    dataset_id: str = Field(min_length=1)
    kind: DatasetKind
    title: str = Field(min_length=1)
    licence: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    crs: str = Field(pattern=AUTHORITY_CODE_PATTERN)
    unit: Optional[str] = None
    nodata: Optional[float] = None
    year: Optional[int] = None
    resolution_m: Optional[float] = Field(default=None, gt=0)
    coverage_path: str = Field(min_length=1)
    coverage_label: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check_raster_unit(self) -> "ManifestEntry":
        is_raster = (
            self.kind in RASTER_DATASET_KINDS
            or Path(self.path).suffix.lower() in RASTER_SUFFIXES
        )
        if is_raster and (self.unit is None or not self.unit.strip()):
            raise ValueError(f"unit is required for raster dataset '{self.dataset_id}'")
        return self

    @model_validator(mode="after")
    def _check_centroids_file(self) -> "ManifestEntry":
        # An .npz file cannot state its CRS, so the manifest may only claim WGS84.
        is_npz = Path(self.path).suffix.lower() == CENTROIDS_SUFFIX
        if self.kind == "buildings" and not (is_npz and self.crs == "EPSG:4326"):
            raise ValueError(
                f"buildings dataset '{self.dataset_id}' must be an {CENTROIDS_SUFFIX} "
                "centroid file with crs 'EPSG:4326'; remove its entry from "
                "manifest.json and fetch buildings again"
            )
        if is_npz and self.kind != "buildings":
            raise ValueError(
                f"{CENTROIDS_SUFFIX} dataset '{self.dataset_id}' must have kind 'buildings'"
            )
        return self


class DataManifest(Model):
    """Parsed data manifest listing offline datasets available to the workspace."""

    schema_version: Literal["1"] = SCHEMA_VERSION
    datasets: list[ManifestEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_unique_dataset_ids(self) -> "DataManifest":
        seen: set[str] = set()
        for entry in self.datasets:
            if entry.dataset_id in seen:
                raise ValueError(f"Duplicate dataset_id '{entry.dataset_id}' in manifest")
            seen.add(entry.dataset_id)
        return self


class StepRecord(Model):
    """Deterministic record saved to ``step.json`` inside each artifact folder.

    The artifact ID is the first 16 hex characters of the SHA-256 digest over
    the canonical JSON of ``to_canonical_dict()``, which is the exact object
    written to ``step.json``.
    """

    schema_version: Literal["1"] = SCHEMA_VERSION
    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, str] = Field(default_factory=dict)
    library_version: str = Field(min_length=1)
    datasets: Optional[dict[str, str]] = None
    output_role: Optional[str] = None
    column_name_map: Optional[dict[str, str]] = None
    added_columns: Optional[list[str]] = None

    def to_canonical_dict(self) -> dict[str, Any]:
        """Return the exact dict written to ``step.json`` and hashed for the ID."""
        payload = self.model_dump(mode="json", exclude_none=True)
        if payload.get("datasets") == {}:
            payload.pop("datasets", None)
        if payload.get("column_name_map") == {}:
            payload.pop("column_name_map", None)
        if payload.get("added_columns") == []:
            payload.pop("added_columns", None)
        return payload


# ----- shared input parameter annotations and tool hints

Lat = Annotated[float, Field(ge=-90, le=90, description="Latitude, WGS84 degrees.")]
Lon = Annotated[float, Field(ge=-180, le=180, description="Longitude, WGS84 degrees.")]
Height = Annotated[float, Field(ge=1, le=300, description="Antenna height above ground, m.")]
Gain = Annotated[float, Field(ge=-10, le=60, description="Antenna gain, dBi.")]
PointsUri = Annotated[str, Field(pattern=ARTIFACT_URI_PATTERN, description="Points artifact URI.")]

# MCP tool annotations. Every tool but list_catalog writes an artifact to the
# workspace, so it is not read-only. It never changes or deletes a file, and
# repeating a call gives the same artifact. No tool uses the network.
_WRITES_ARTIFACT = {
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}
TOOL_ANNOTATIONS: dict[str, dict[str, bool]] = {
    "list_catalog": {**_WRITES_ARTIFACT, "readOnlyHint": True},
    "inspect_dataset": _WRITES_ARTIFACT,
    "build_h3_view": _WRITES_ARTIFACT,
    "enrich_points": _WRITES_ARTIFACT,
    "analyze_road_network": _WRITES_ARTIFACT,
    "evaluate_rf_link": _WRITES_ARTIFACT,
}
