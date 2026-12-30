"""Deterministic Python script renderer for GigaSpatial MCP artifacts.

Walks an artifact's ``derived_from`` lineage and renders one standalone Python
script from the typed ``StepRecord`` (``step.json``) records:
- one contiguous import block using public ADR 0003 import paths,
- one constants block with workspace-relative paths and real column names,
- one named variable per artifact in topological order.

No LLM output is interpolated; scripts never embed absolute paths or private
row values.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import PurePosixPath
from typing import Any, Optional

from gigaspatial.mcp.artifacts import is_artifact_uri, walk_lineage_records
from gigaspatial.mcp.boundaries import BOUNDARY_ID_COLUMN
from gigaspatial.mcp.centroids import COORDS_KEY
from gigaspatial.mcp.crs import fits_utm_extent
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.manifest import DataManifestStore, LoadedDataset
from gigaspatial.mcp.models import MIN_VALUES_FOR_STATS, ArtifactSummary, StepRecord
from gigaspatial.mcp.workspace import Workspace

__all__ = [
    "LineageNode",
    "MAX_ROAD_INSERT_DISTANCE_M",
    "P1812_FIXED_LOCATION_PCT",
    "P1812_FIXED_SIGMA_LOCATION_DB",
    "P1812_FIXED_TIME_PCT",
    "ROAD_CONNECTION_SPEED_KPH",
    "ScriptBuilder",
    "format_radius_label",
    "population_radius_column",
    "render_artifact_script",
    "render_step_script",
]

MAX_ROAD_INSERT_DISTANCE_M = 2_000.0
ROAD_CONNECTION_SPEED_KPH = 5.0
P1812_FIXED_TIME_PCT = 50.0
P1812_FIXED_LOCATION_PCT = 50.0
P1812_FIXED_SIGMA_LOCATION_DB = 0.0


def format_radius_label(radius_m: float) -> str:
    """Format a radius in metres without trailing '.0', truncation, or scientific notation."""
    val = float(radius_m)
    if val.is_integer():
        return str(int(val))
    return format(Decimal(str(val)).normalize(), "f")


def population_radius_column(radius_m: float) -> str:
    """Return the canonical ``population_<radius>m`` output column name."""
    return f"population_{format_radius_label(radius_m)}m"

_RESERVED_VAR_NAMES: frozenset[str] = frozenset(
    {
        "analyzer",
        "area",
        "area_geometry",
        "boundary",
        "buildings",
        "cells",
        "config",
        "data",
        "elevation",
        "inputs",
        "link",
        "population",
        "radio",
        "roads",
    }
)


@dataclass(frozen=True)
class LineageNode:
    """One artifact in a ``derived_from`` chain ready for script rendering."""

    uri: str
    step: StepRecord
    summary: ArtifactSummary


def _py_literal(value: Any) -> str:
    """Format a scalar constant as a valid Python literal with double-quoted strings."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, (bool, int, float)) or value is None:
        return repr(value)
    raise McpToolError(
        "invalid_argument",
        f"Unsupported constant type '{type(value).__name__}' in script renderer",
        "Script constants must be scalar strings, numbers, booleans, or None.",
    )


def _format_docstring(title: str, library_version: str) -> str:
    clean_title = " ".join(title.replace('"""', "'\"'").split()).rstrip(".")
    if not clean_title:
        clean_title = "GigaSpatial MCP artifact"
    return f'"""{clean_title}. Made with giga-spatial {library_version}."""'


def _relative_data_dir(workspace: Workspace) -> str:
    """Return a workspace-relative POSIX path to ``workspace.data_dir``."""
    try:
        rel = os.path.relpath(workspace.data_dir, workspace.root)
    except ValueError:
        return "data"
    return rel.replace(os.sep, "/")


class ScriptBuilder:
    """Accumulates imports, constants, shared stores, and artifact steps into one script."""

    def __init__(self, *, title: str, library_version: str, data_dir_rel: str) -> None:
        self.title: str = title
        self.library_version: str = library_version
        self._data_dir_rel: str = data_dir_rel

        self._plain_imports: set[str] = set()
        self._third_party_from: dict[str, set[str]] = {}
        self._gigaspatial_from: dict[str, set[str]] = {}

        self._constants: list[tuple[str, Any]] = []
        self._const_values: dict[str, Any] = {}

        self._setup_lines: list[str] = []
        self._has_inputs_store: bool = False
        self._has_data_store: bool = False
        self._loaded_buildings_const: Optional[str] = None

        self._sections: list[list[str]] = []
        self._uri_vars: dict[str, str] = {}
        self._used_vars: set[str] = set(_RESERVED_VAR_NAMES)

    def add_import(self, statement: str) -> None:
        """Add a plain module import line such as ``import pandas as pd``."""
        self._plain_imports.add(statement)

    def add_third_party_from(self, module: str, name: str) -> None:
        """Add a third-party ``from <module> import <name>`` import."""
        self._third_party_from.setdefault(module, set()).add(name)

    def add_gigaspatial_import(self, name: str, *, module: str = "gigaspatial") -> None:
        """Add a public ADR 0003 GigaSpatial import."""
        self._gigaspatial_from.setdefault(module, set()).add(name)

    def add_constant(self, preferred_name: str, value: Any) -> str:
        """Add or reuse an uppercase constant in the single constants block."""
        if preferred_name in self._const_values:
            if self._const_values[preferred_name] == value:
                return preferred_name
            suffix = 2
            while True:
                candidate = f"{preferred_name}_{suffix}"
                if candidate not in self._const_values:
                    self._const_values[candidate] = value
                    self._constants.append((candidate, value))
                    return candidate
                if self._const_values[candidate] == value:
                    return candidate
                suffix += 1

        self._const_values[preferred_name] = value
        self._constants.append((preferred_name, value))
        return preferred_name

    def ensure_inputs_store(self) -> str:
        """Ensure ``INPUTS_DIR`` and ``inputs = LocalDataStore(...)`` exist once."""
        if not self._has_inputs_store:
            self.add_gigaspatial_import("LocalDataStore")
            const = self.add_constant("INPUTS_DIR", "inputs")
            self._setup_lines.append(f"inputs = LocalDataStore(base_path={const})")
            self._has_inputs_store = True
        return "inputs"

    def ensure_data_store(self) -> str:
        """Ensure ``DATA_DIR`` and ``data = LocalDataStore(...)`` exist once."""
        if not self._has_data_store:
            self.add_gigaspatial_import("LocalDataStore")
            const = self.add_constant("DATA_DIR", self._data_dir_rel)
            self._setup_lines.append(f"data = LocalDataStore(base_path={const})")
            self._has_data_store = True
        return "data"

    def mark_buildings_loaded(self, const_name: str) -> bool:
        """Record ``const_name`` as the loaded buildings dataset; return True if already loaded."""
        if self._loaded_buildings_const == const_name:
            return True
        self._loaded_buildings_const = const_name
        return False

    def allocate_var(self, uri: str, preferred_name: str) -> str:
        """Allocate one unique variable name for ``uri``."""
        if uri in self._uri_vars:
            return self._uri_vars[uri]
        candidate = preferred_name
        if candidate in self._used_vars:
            suffix = 2
            while f"{preferred_name}_{suffix}" in self._used_vars:
                suffix += 1
            candidate = f"{preferred_name}_{suffix}"
        self._used_vars.add(candidate)
        self._uri_vars[uri] = candidate
        return candidate

    def var_for(self, uri: str) -> str:
        """Look up the variable name previously allocated for ancestor ``uri``."""
        if uri not in self._uri_vars:
            raise McpToolError(
                "internal_error",
                "Could not resolve parent artifact variable while rendering script",
            )
        return self._uri_vars[uri]

    def add_section(self, lines: list[str]) -> None:
        if lines:
            self._sections.append(lines)

    def _render_imports(self) -> list[str]:
        lines: list[str] = []
        for stmt in sorted(self._plain_imports):
            lines.append(stmt)
        for module in sorted(self._third_party_from):
            names = ", ".join(sorted(self._third_party_from[module]))
            lines.append(f"from {module} import {names}")
        for module in sorted(self._gigaspatial_from, key=lambda m: (m != "gigaspatial", m)):
            names = ", ".join(sorted(self._gigaspatial_from[module]))
            lines.append(f"from {module} import {names}")
        return lines

    def render(self) -> str:
        blocks: list[list[str]] = [
            [_format_docstring(self.title, self.library_version)],
        ]
        import_lines = self._render_imports()
        if import_lines:
            blocks.append(import_lines)
        if self._constants:
            blocks.append(
                [f"{name} = {_py_literal(val)}" for name, val in self._constants]
            )
        if self._setup_lines:
            blocks.append(list(self._setup_lines))
        blocks.extend(self._sections)
        return "\n\n".join("\n".join(block) for block in blocks) + "\n"


def _preferred_inspect_var(kind: str) -> str:
    if kind in ("points", "zones", "table"):
        return kind
    return "dataset"


def _render_inspect_dataset(
    builder: ScriptBuilder,
    node: LineageNode,
    manifest: Optional[DataManifestStore],
    *,
    is_final: bool,
) -> None:
    del manifest  # inspect_dataset only reads from workspace inputs/
    args = node.step.arguments
    file_name = str(args["file_name"])
    lat_arg = args.get("latitude_column")
    lon_arg = args.get("longitude_column")
    crs_arg = args.get("crs")

    inputs_var = builder.ensure_inputs_store()
    builder.add_gigaspatial_import("read_dataset")

    var = builder.allocate_var(node.uri, _preferred_inspect_var(node.summary.kind))
    prefix = var.upper()
    file_const = builder.add_constant(f"{prefix}_FILE", file_name)

    suffix = PurePosixPath(file_name).suffix.lower()
    lines: list[str] = []

    if suffix == ".csv":
        builder.add_import("import geopandas as gpd")
        builder.add_import("import pandas as pd")
        builder.add_third_party_from("shapely.geometry", "Point")

        raw_var = f"_{var}_raw"
        lat_var = f"_{var}_lat"
        lon_var = f"_{var}_lon"
        lines.append(f"{raw_var} = read_dataset({file_const}, data_store={inputs_var})")

        if lat_arg is not None and lon_arg is not None:
            lat_const = builder.add_constant(f"{prefix}_LATITUDE_COLUMN", str(lat_arg))
            lon_const = builder.add_constant(f"{prefix}_LONGITUDE_COLUMN", str(lon_arg))
            lines.append(f"{lat_var} = pd.to_numeric({raw_var}[{lat_const}], errors=\"coerce\")")
            lines.append(f"{lon_var} = pd.to_numeric({raw_var}[{lon_const}], errors=\"coerce\")")
        else:
            builder.add_gigaspatial_import(
                "detect_coordinate_columns",
                module="gigaspatial.processing",
            )
            lat_col_var = f"_{var}_lat_col"
            lon_col_var = f"_{var}_lon_col"
            lines.append(
                f"{lat_col_var}, {lon_col_var} = detect_coordinate_columns({raw_var})"
            )
            lines.append(
                f"{lat_var} = pd.to_numeric({raw_var}[{lat_col_var}], errors=\"coerce\")"
            )
            lines.append(
                f"{lon_var} = pd.to_numeric({raw_var}[{lon_col_var}], errors=\"coerce\")"
            )

        if crs_arg is not None:
            crs_const = builder.add_constant(f"{prefix}_CRS", str(crs_arg))
            crs_expr = crs_const
        else:
            crs_expr = '"EPSG:4326"'

        lines.extend(
            [
                f"{var} = gpd.GeoDataFrame(",
                f"    {raw_var},",
                "    geometry=[",
                "        Point(float(x), float(y)) if pd.notna(x) and pd.notna(y) else None",
                f"        for x, y in zip({lon_var}, {lat_var})",
                "    ],",
                f"    crs={crs_expr},",
                ")",
            ]
        )
        if crs_arg is not None and str(crs_arg) != "EPSG:4326":
            lines.append(f'{var} = {var}.to_crs("EPSG:4326")')
    else:
        lines.append(f"{var} = read_dataset({file_const}, data_store={inputs_var})")
        if crs_arg is not None:
            crs_const = builder.add_constant(f"{prefix}_CRS", str(crs_arg))
            if suffix == ".geojson":
                lines.append(
                    f'{var} = {var}.set_crs({crs_const}, allow_override=True).to_crs("EPSG:4326")'
                )
            else:
                lines.append(f"if {var}.crs is None:")
                lines.append(f"    {var} = {var}.set_crs({crs_const})")
                lines.append(f'{var} = {var}.to_crs("EPSG:4326")')
        elif node.summary.crs is not None:
            lines.append(f'if hasattr({var}, "to_crs") and {var}.crs is not None:')
            lines.append(f'    {var} = {var}.to_crs("EPSG:4326")')

    if is_final:
        lines.append(f'{var}.to_parquet("{var}.parquet")')
        builder.add_section(lines)
        builder.add_section([f'print(f"Loaded {{len({var})}} rows from {{{file_const}}}")'])
    else:
        builder.add_section(lines)


def _resolve_manifest_dataset(
    node: LineageNode,
    manifest: Optional[DataManifestStore],
    *,
    role: str,
) -> LoadedDataset:
    if manifest is None:
        raise McpToolError(
            "unknown_dataset",
            f"Data manifest is required to render script for dataset role '{role}'",
            "Load the workspace data manifest before rendering scripts.",
        )
    if node.step.datasets and role in node.step.datasets:
        return manifest.get(node.step.datasets[role])
    raise McpToolError(
        "unknown_dataset",
        f"Could not resolve manifest dataset for role '{role}' while rendering script",
        "Ensure the dataset listed in step.json is present in manifest.json.",
    )


def _emit_manifest_crs_lines(var: str, entry_crs: str) -> list[str]:
    if entry_crs in ("EPSG:4326", "OGC:CRS84"):
        return []
    return [
        f"if {var}.crs is None:",
        f"    {var} = {var}.set_crs({_py_literal(entry_crs)})",
        f'{var} = {var}.to_crs("EPSG:4326")',
    ]


def _emit_centroids_load_lines(builder: ScriptBuilder, bld_const: str, data_var: str) -> list[str]:
    """Load an ``.npz`` centroid file into ``buildings`` with public libraries only."""
    builder.add_import("import geopandas as gpd")
    builder.add_import("import numpy as np")
    return [
        f'with {data_var}.open({bld_const}, "rb") as _file:',
        f'    _lonlat = np.load(_file, allow_pickle=False)["{COORDS_KEY}"]',
        "buildings = gpd.GeoDataFrame(",
        '    geometry=gpd.points_from_xy(_lonlat[:, 0], _lonlat[:, 1]), crs="EPSG:4326"',
        ")",
    ]


def _boundary_selection_line(
    builder: ScriptBuilder,
    manifest: Optional[DataManifestStore],
    dataset: LoadedDataset,
    boundary_id: str,
) -> str:
    """Keep only the row of ``boundary`` that the tool selected (ADR 0025)."""
    index = manifest.boundary_index(dataset) if manifest is not None else None
    selected = index.find_by_id(boundary_id) if index is not None else None
    if index is None or selected is None:
        raise McpToolError(
            "unknown_dataset",
            f"Could not find the selected boundary in '{dataset.dataset_id}' while rendering script",
            "Ensure the data directory still has the file this artifact was made from.",
        )
    if index.has_row_ids:
        row_const = builder.add_constant("BOUNDARY_ROW", selected.row)
        return f"boundary = boundary.iloc[[{row_const}]]"
    id_const = builder.add_constant("BOUNDARY_ID", selected.boundary_id)
    return f'boundary = boundary[boundary["{BOUNDARY_ID_COLUMN}"].astype(str) == {id_const}]'


def _render_build_h3_view(
    builder: ScriptBuilder,
    node: LineageNode,
    manifest: Optional[DataManifestStore],
    *,
    is_final: bool,
) -> None:
    args = node.step.arguments
    area_ref = str(args["area"])
    h3_resolution = int(args["h3_resolution"])
    metrics = [str(m) for m in args["metrics"]]

    data_var = builder.ensure_data_store()
    builder.add_gigaspatial_import("H3ViewGenerator")

    load_lines: list[str] = []
    if is_artifact_uri(area_ref):
        area_source_var = builder.var_for(area_ref)
    else:
        boundary_ds = _resolve_manifest_dataset(node, manifest, role="area")
        builder.add_gigaspatial_import("read_dataset")
        boundary_const = builder.add_constant("BOUNDARY_FILE", boundary_ds.path)
        load_lines.append(f"boundary = read_dataset({boundary_const}, data_store={data_var})")
        load_lines.extend(_emit_manifest_crs_lines("boundary", boundary_ds.entry.crs))
        if args.get("boundary_id") is not None:
            load_lines.append(
                _boundary_selection_line(builder, manifest, boundary_ds, str(args["boundary_id"]))
            )
        area_source_var = "boundary"

    has_population = "population" in metrics
    has_buildings = "building_count" in metrics

    if has_population:
        pop_ds = _resolve_manifest_dataset(node, manifest, role="population")
        builder.add_gigaspatial_import("TifProcessor")
        pop_const = builder.add_constant("POPULATION_FILE", pop_ds.path)
        load_lines.append(f"population = TifProcessor({pop_const}, data_store={data_var})")

    if has_buildings:
        bld_ds = _resolve_manifest_dataset(node, manifest, role="buildings")
        bld_const = builder.add_constant("BUILDINGS_FILE", bld_ds.path)
        load_lines.extend(_emit_centroids_load_lines(builder, bld_const, data_var))

    res_const = builder.add_constant("H3_RESOLUTION", h3_resolution)

    if load_lines:
        builder.add_section(load_lines)

    # Buildings are counted through one spatial index of the centroids, as the tool's
    # engine does. map_points() cannot replace it: "within" skips centroids on an edge,
    # and "intersects" takes many minutes for a country with a detailed border.
    area_lines = [f"area_geometry = {area_source_var}.make_valid().union_all()"]
    if has_population:
        builder.add_gigaspatial_import("ZonalViewGenerator")
        area_lines.append('area = ZonalViewGenerator({"area": area_geometry})')
    for metric in metrics:
        if metric == "population":
            area_lines.append(
                'area.map_rasters(population, stat="sum", output_column="population")'
            )
            area_lines.append('population_in_area = area.view["population"].sum()')
        elif metric == "building_count":
            area_lines.append(
                "building_count_in_area = "
                'len(buildings.sindex.query(area_geometry, predicate="intersects"))'
            )
    builder.add_section(area_lines)

    var = builder.allocate_var(node.uri, "h3_view")
    cols_literal = ", ".join(_py_literal(c) for c in ("zone_id", *metrics))
    cell_lines = [f"cells = H3ViewGenerator(area_geometry, resolution={res_const})"]
    for metric in metrics:
        if metric == "population":
            cell_lines.append(
                'cells.map_rasters(population, stat="sum", output_column="population")'
            )
        elif metric == "building_count":
            builder.add_import("import pandas as pd")
            cell_lines.extend(
                [
                    "_cell_rows, _ = buildings.sindex.query("
                    'cells.zone_gdf.geometry, predicate="intersects")',
                    "_counts = np.bincount(_cell_rows, minlength=len(cells.zone_gdf))",
                    "cells.add_variable_to_view("
                    'pd.Series(_counts, index=cells.zone_gdf["zone_id"]), "building_count")',
                ]
            )
    cell_lines.append(f"{var} = cells.view[[{cols_literal}]]")
    if is_final:
        cell_lines.append(f'{var}.to_parquet("{var}.parquet")')
    builder.add_section(cell_lines)

    if has_population:
        builder.add_section(["population.cleanup()"])

    if is_final:
        print_lines: list[str] = []
        for metric in metrics:
            if metric == "population":
                print_lines.append(
                    'print(f"Population in the area: {population_in_area:,.0f}")'
                )
                print_lines.append(
                    f'print(f"Population in all {{len({var})}} cells: {{{var}[\'population\'].sum():,.0f}}")'
                )
            elif metric == "building_count":
                print_lines.append(
                    'print(f"Buildings in the area: {building_count_in_area:,.0f}")'
                )
                print_lines.append(
                    f'print(f"Buildings in all {{len({var})}} cells: {{{var}[\'building_count\'].sum():,.0f}}")'
                )
        builder.add_section(print_lines)


def _render_enrich_points(
    builder: ScriptBuilder,
    node: LineageNode,
    manifest: Optional[DataManifestStore],
    *,
    is_final: bool,
) -> None:
    args = node.step.arguments
    points_ref = str(args["points"])
    metrics = [str(m) for m in args["metrics"]]
    radius_m = float(args["radius_m"]) if args.get("radius_m") is not None else None

    parent_var = builder.var_for(points_ref)
    data_var = builder.ensure_data_store()

    builder.add_import("import geopandas as gpd")
    builder.add_import("import numpy as np")

    has_population = "population_in_radius" in metrics
    has_buildings = "nearest_building" in metrics

    use_aeqd_buffer = False
    if has_population and node.summary.bbox is not None:
        west, south, east, north = node.summary.bbox
        use_aeqd_buffer = not fits_utm_extent(west, south, east, north)

    needs_poi_gen = has_buildings or (has_population and not use_aeqd_buffer)
    if needs_poi_gen:
        builder.add_gigaspatial_import("PoiViewGenerator")

    load_lines: list[str] = []
    pop_radius_const: Optional[str] = None
    pop_col: Optional[str] = None

    if has_population:
        if radius_m is None:
            raise McpToolError(
                "invalid_argument",
                "step.json is missing radius_m for population_in_radius",
                "Verify step.json was created by enrich_points.",
            )
        pop_ds = _resolve_manifest_dataset(node, manifest, role="population")
        builder.add_gigaspatial_import("TifProcessor")
        pop_const = builder.add_constant("POPULATION_FILE", pop_ds.path)
        pop_radius_const = builder.add_constant("POPULATION_RADIUS_M", radius_m)
        pop_col = population_radius_column(radius_m)
        load_lines.append(f"population = TifProcessor({pop_const}, data_store={data_var})")
        if use_aeqd_buffer:
            builder.add_import("import pyproj")
            builder.add_third_party_from("shapely.ops", "transform")
            builder.add_gigaspatial_import("ZonalViewGenerator")

    if has_buildings:
        bld_ds = _resolve_manifest_dataset(node, manifest, role="buildings")
        bld_const = builder.add_constant("BUILDINGS_FILE", bld_ds.path)
        if not builder.mark_buildings_loaded(bld_const):
            load_lines.extend(_emit_centroids_load_lines(builder, bld_const, data_var))

    if load_lines:
        builder.add_section(load_lines)

    var = builder.allocate_var(node.uri, "enriched_points")
    valid_var = f"_{var}_valid"
    work_var = f"_{var}_work"
    pois_var = f"_{var}_pois"

    step_lines: list[str] = [
        f"{valid_var} = ~({parent_var}.geometry.isna() | {parent_var}.geometry.is_empty)",
        f"{work_var} = gpd.GeoDataFrame(",
        f'    {{"_row": list(range(int({valid_var}.sum())))}},',
        f"    geometry={parent_var}.loc[{valid_var}].geometry.to_numpy(),",
        '    crs="EPSG:4326",',
        ")",
    ]
    if needs_poi_gen:
        step_lines.append(
            f'{pois_var} = PoiViewGenerator({work_var}, poi_id_column="_row", data_store={data_var})'
        )
    step_lines.append(f"{var} = {parent_var}.copy()")

    for metric in metrics:
        if metric == "population_in_radius":
            assert pop_col is not None and pop_radius_const is not None
            col_lit = _py_literal(pop_col)
            if use_aeqd_buffer:
                buf_var = f"_{var}_buffers"
                zones_var = f"_{var}_zones"
                step_lines.extend(
                    [
                        f"{buf_var} = []",
                        f"for _geom in {work_var}.geometry:",
                        '    _aeqd = pyproj.CRS.from_proj4(f"+proj=aeqd +lat_0={_geom.y:.8f} +lon_0={_geom.x:.8f} +datum=WGS84 +units=m +no_defs")',
                        '    _to_local = pyproj.Transformer.from_crs("EPSG:4326", _aeqd, always_xy=True).transform',
                        '    _to_wgs84 = pyproj.Transformer.from_crs(_aeqd, "EPSG:4326", always_xy=True).transform',
                        f"    {buf_var}.append(transform(_to_wgs84, transform(_to_local, _geom).buffer({pop_radius_const})))",
                        f'{zones_var} = ZonalViewGenerator(gpd.GeoDataFrame({{"_row": {work_var}["_row"].to_numpy()}}, geometry={buf_var}, crs="EPSG:4326"), zone_id_column="_row", data_store={data_var})',
                        f'{zones_var}.map_rasters(population, stat="sum", output_column={col_lit}, all_touched=True)',
                        f"{var}[{col_lit}] = np.nan",
                        f"{var}.loc[{valid_var}, {col_lit}] = {zones_var}.view[{col_lit}].to_numpy(dtype=float)",
                    ]
                )
            else:
                step_lines.extend(
                    [
                        f'{pois_var}.map_rasters(population, stat="sum", output_column={col_lit}, map_radius_meters={pop_radius_const}, all_touched=True)',
                        f"{var}[{col_lit}] = np.nan",
                        f"{var}.loc[{valid_var}, {col_lit}] = {pois_var}.view[{col_lit}].to_numpy(dtype=float)",
                    ]
                )
        elif metric == "nearest_building":
            step_lines.extend(
                [
                    f'{pois_var}.map_nearest_points(buildings, output_prefix="nearest_building")',
                    f'{var}["nearest_building_distance"] = np.nan',
                    f'{var}.loc[{valid_var}, "nearest_building_distance"] = {pois_var}.view["nearest_building_distance"].to_numpy(dtype=float)',
                ]
            )

    if is_final:
        step_lines.append(f'{var}.to_parquet("{var}.parquet")')
    builder.add_section(step_lines)

    if has_population:
        builder.add_section(["population.cleanup()"])

    if is_final:
        builder.add_section(
            [f'print(f"Enriched {{int({valid_var}.sum())}} points into {var}.parquet")']
        )


def _emit_point_insertion_lines(
    source_var: str,
    *,
    role: str,
    network_in_var: str,
    max_insert_const: str,
) -> list[str]:
    return [
        f"_{role}_valid = ~({source_var}.geometry.isna() | {source_var}.geometry.is_empty)",
        f'_{role}_ids = [f"{role}_{{idx}}" for idx, ok in enumerate(_{role}_valid) if ok]',
        f"_{role}_points = gpd.GeoDataFrame(",
        f'    {{"_node_id": _{role}_ids}},',
        f"    geometry={source_var}.loc[_{role}_valid].geometry.to_numpy(),",
        '    crs="EPSG:4326",',
        ")",
        f"_roads_with_points, _skipped_{role}s = {network_in_var}.insert_points(",
        f"    _{role}_points,",
        '    id_column="_node_id",',
        f"    max_distance={max_insert_const},",
        "    return_skipped=True,",
        ")",
        f'_skipped_{role}_ids = set(_skipped_{role}s["_node_id"].tolist())',
        f"_connected_{role}s = [pid for pid in _{role}_ids if pid not in _skipped_{role}_ids]",
    ]


def _render_analyze_road_network(
    builder: ScriptBuilder,
    node: LineageNode,
    manifest: Optional[DataManifestStore],
    *,
    is_final: bool,
) -> None:
    args = node.step.arguments
    origins_ref = str(args["origins"])
    targets_ref = str(args["targets"])
    minimise = str(args["minimise"])
    nearest_k = int(args.get("nearest_k", 1))
    max_distance_km = (
        float(args["max_distance_km"]) if args.get("max_distance_km") is not None else None
    )
    max_travel_time_min = (
        float(args["max_travel_time_min"])
        if args.get("max_travel_time_min") is not None
        else None
    )
    default_speed_kph = (
        float(args["default_speed_kph"])
        if args.get("default_speed_kph") is not None
        else 30.0
    )

    same_points = origins_ref == targets_ref
    origins_var = builder.var_for(origins_ref)
    targets_var = origins_var if same_points else builder.var_for(targets_ref)

    data_var = builder.ensure_data_store()
    roads_ds = _resolve_manifest_dataset(node, manifest, role="roads")

    builder.add_import("import geopandas as gpd")
    builder.add_import("import numpy as np")
    builder.add_import("import pandas as pd")
    builder.add_gigaspatial_import("SpatialNetwork")

    roads_const = builder.add_constant("ROADS_PATH", roads_ds.path)
    k_const = builder.add_constant("NEAREST_K", nearest_k)
    insert_const = builder.add_constant("MAX_INSERT_DISTANCE_M", MAX_ROAD_INSERT_DISTANCE_M)

    max_dist_const: Optional[str] = None
    max_time_const: Optional[str] = None
    speed_const: Optional[str] = None
    conn_speed_const: Optional[str] = None

    if minimise == "distance":
        if max_distance_km is not None:
            max_dist_const = builder.add_constant("MAX_DISTANCE_KM", max_distance_km)
    elif minimise == "travel_time":
        speed_const = builder.add_constant("DEFAULT_SPEED_KPH", default_speed_kph)
        conn_speed_const = builder.add_constant(
            "CONNECTION_SPEED_KPH", ROAD_CONNECTION_SPEED_KPH
        )
        if max_travel_time_min is not None:
            max_time_const = builder.add_constant("MAX_TRAVEL_TIME_MIN", max_travel_time_min)
    else:
        raise McpToolError(
            "invalid_argument",
            f"Unsupported minimise value '{minimise}' in step.json",
            "minimise must be 'distance' or 'travel_time'.",
        )

    builder.add_section([f"roads = SpatialNetwork.load({roads_const}, data_store={data_var})"])

    insert_lines = _emit_point_insertion_lines(
        origins_var,
        role="origin",
        network_in_var="roads",
        max_insert_const=insert_const,
    )
    if same_points:
        insert_lines.append("_connected_targets = _connected_origins")
    else:
        insert_lines.extend(
            _emit_point_insertion_lines(
                targets_var,
                role="target",
                network_in_var="_roads_with_points",
                max_insert_const=insert_const,
            )
        )
    builder.add_section(insert_lines)

    if node.step.output_role == "network":
        network_var = builder.allocate_var(node.uri, "network")
        routes_var = "routes"
    else:
        routes_var = builder.allocate_var(node.uri, "routes")
        network_var = "network"

    route_lines: list[str] = []
    if minimise == "travel_time":
        assert speed_const is not None and conn_speed_const is not None
        limit_expr = f"{max_time_const} * 60.0" if max_time_const is not None else "None"
        route_lines.extend(
            [
                "_roads_routed = _roads_with_points.add_edge_speeds(",
                f"    fallback={speed_const},",
                f"    connection_speed={conn_speed_const},",
                ").add_edge_travel_times()",
                f"{network_var}, _pairs = _roads_routed.nearest_targets_subnetwork(",
                "    _connected_origins,",
                "    _connected_targets,",
                f"    k={k_const},",
                f"    max_distance={limit_expr},",
                '    weight="travel_time",',
                "    return_pairs=True,",
                ")",
                "if _pairs.empty:",
                "    _pair_lengths_m = np.empty(0, dtype=float)",
                "    _pair_times_min = np.empty(0, dtype=float)",
                "else:",
                f"    _pair_lengths_m = {network_var}.shortest_paths(",
                '        _pairs["origin"].tolist(),',
                '        _pairs["target"].tolist(),',
                "        pairwise=True,",
                '        weight="travel_time",',
                "        geometry=True,",
                '    )["length"].to_numpy(dtype=float)',
                '    _pair_times_min = _pairs["distance"].to_numpy(dtype=float) / 60.0',
            ]
        )
    else:
        limit_expr = f"{max_dist_const} * 1000.0" if max_dist_const is not None else "None"
        route_lines.extend(
            [
                f"{network_var}, _pairs = _roads_with_points.nearest_targets_subnetwork(",
                "    _connected_origins,",
                "    _connected_targets,",
                f"    k={k_const},",
                f"    max_distance={limit_expr},",
                '    weight="length",',
                "    return_pairs=True,",
                ")",
                '_pair_lengths_m = _pairs["distance"].to_numpy(dtype=float)',
                "_pair_times_min = np.full(len(_pairs), np.nan, dtype=float)",
            ]
        )

    route_lines.extend(
        [
            "_by_origin = {}",
            "for _oid, _tid, _dist_m, _time_min in zip(",
            '    _pairs["origin"].tolist(),',
            '    _pairs["target"].tolist(),',
            "    _pair_lengths_m.tolist(),",
            "    _pair_times_min.tolist(),",
            "):",
            "    _by_origin.setdefault(_oid, []).append((_tid, _dist_m, _time_min))",
            "_route_origins, _route_targets, _route_ranks, _route_distances, _route_times = [], [], [], [], []",
            "for _oid in _origin_ids:",
            "    _matches = _by_origin.get(_oid)",
            "    if _matches:",
            "        for _rank, (_tid, _dist_m, _time_min) in enumerate(_matches, start=1):",
            "            _route_origins.append(_oid)",
            "            _route_targets.append(_tid)",
            "            _route_ranks.append(_rank)",
            "            _route_distances.append(_dist_m)",
            "            _route_times.append(_time_min)",
            "    else:",
            "        _route_origins.append(_oid)",
            "        _route_targets.append(None)",
            "        _route_ranks.append(pd.NA)",
            "        _route_distances.append(np.nan)",
            "        _route_times.append(np.nan)",
            f"{routes_var} = pd.DataFrame(",
            "    {",
            '        "origin": pd.Series(_route_origins, dtype="string"),',
            '        "target": pd.Series(_route_targets, dtype="string"),',
            '        "rank": pd.array(_route_ranks, dtype="Int64"),',
            '        "distance_m": np.array(_route_distances, dtype="float64"),',
            '        "travel_time_min": np.array(_route_times, dtype="float64"),',
            "    }",
            ")",
        ]
    )
    if is_final:
        route_lines.append(f'{routes_var}.to_parquet("{routes_var}.parquet")')
        route_lines.append(f'{network_var}.save("{network_var}")')
    builder.add_section(route_lines)

    if is_final:
        print_lines = [
            f'_nearest = {routes_var}.loc[({routes_var}["rank"] == 1).fillna(False)]',
            'print(f"Origins: {len(_origin_ids)}, without target: {len(_origin_ids) - len(_nearest)}")',
            f"if len(_nearest) >= {MIN_VALUES_FOR_STATS}:",
            "    print(f\"Median distance (m): {_nearest['distance_m'].median():.1f}\")",
        ]
        if minimise == "travel_time":
            print_lines.append(
                "    print(f\"Median travel time (min): {_nearest['travel_time_min'].median():.2f}\")"
            )
        builder.add_section(print_lines)


def _render_evaluate_rf_link(
    builder: ScriptBuilder,
    node: LineageNode,
    manifest: Optional[DataManifestStore],
    *,
    is_final: bool,
) -> None:
    args = node.step.arguments
    tx_lat = float(args["tx_lat"])
    tx_lon = float(args["tx_lon"])
    rx_lat = float(args["rx_lat"])
    rx_lon = float(args["rx_lon"])
    tx_height_m = float(args["tx_height_m"])
    rx_height_m = float(args["rx_height_m"])
    frequency_mhz = float(args["frequency_mhz"])
    tx_power_dbm = float(args["tx_power_dbm"])
    tx_gain_dbi = float(args["tx_gain_dbi"])
    rx_gain_dbi = float(args["rx_gain_dbi"])
    rx_sensitivity_dbm = float(args["rx_sensitivity_dbm"])
    propagation_model = str(args.get("propagation_model", "itu_p526"))
    polarization = str(args.get("polarization", "V"))

    if propagation_model not in ("itu_p526", "p1812"):
        raise McpToolError(
            "invalid_argument",
            f"Unsupported propagation_model '{propagation_model}' in step.json",
            "propagation_model must be 'itu_p526' or 'p1812'.",
        )

    data_var = builder.ensure_data_store()
    elev_ds = _resolve_manifest_dataset(node, manifest, role="elevation")

    builder.add_gigaspatial_import(
        "SRTMManager",
        module="gigaspatial.processing.elevation",
    )
    builder.add_gigaspatial_import(
        "LinkBudgetAnalyzer",
        module="gigaspatial.processing.rf",
    )
    builder.add_gigaspatial_import(
        "LinkBudgetConfig",
        module="gigaspatial.processing.rf",
    )
    builder.add_gigaspatial_import(
        "RadioConfig",
        module="gigaspatial.processing.rf",
    )

    elev_const = builder.add_constant("ELEVATION_PATH", elev_ds.path)
    tx_lat_const = builder.add_constant("TX_LAT", tx_lat)
    tx_lon_const = builder.add_constant("TX_LON", tx_lon)
    rx_lat_const = builder.add_constant("RX_LAT", rx_lat)
    rx_lon_const = builder.add_constant("RX_LON", rx_lon)
    tx_h_const = builder.add_constant("TX_HEIGHT_M", tx_height_m)
    rx_h_const = builder.add_constant("RX_HEIGHT_M", rx_height_m)
    freq_const = builder.add_constant("FREQUENCY_MHZ", frequency_mhz)
    tx_pwr_const = builder.add_constant("TX_POWER_DBM", tx_power_dbm)
    tx_gain_const = builder.add_constant("TX_GAIN_DBI", tx_gain_dbi)
    rx_gain_const = builder.add_constant("RX_GAIN_DBI", rx_gain_dbi)
    rx_sens_const = builder.add_constant("RX_SENSITIVITY_DBM", rx_sensitivity_dbm)
    model_const = builder.add_constant("PROPAGATION_MODEL", propagation_model)
    pol_const = builder.add_constant("POLARIZATION", polarization)

    config_lines = [
        "config = LinkBudgetConfig(",
        f"    propagation_model={model_const},",
    ]
    if propagation_model == "p1812":
        p1812_time_const = builder.add_constant("P1812_TIME_PCT", P1812_FIXED_TIME_PCT)
        p1812_loc_const = builder.add_constant("P1812_LOCATION_PCT", P1812_FIXED_LOCATION_PCT)
        p1812_sigma_const = builder.add_constant(
            "P1812_SIGMA_LOCATION_DB", P1812_FIXED_SIGMA_LOCATION_DB
        )
        config_lines.append(f"    p1812_time_pct={p1812_time_const},")
        config_lines.append(f"    p1812_location_pct={p1812_loc_const},")
        config_lines.append(f"    p1812_sigma_location_db={p1812_sigma_const},")
    config_lines.append(")")

    profile_var = builder.allocate_var(node.uri, "profile")

    lines = [
        "elevation = SRTMManager(",
        f"    srtm_directory={elev_const},",
        "    downloader=False,",
        f"    data_store={data_var},",
        ")",
        "radio = RadioConfig(",
        f"    frequency_mhz={freq_const},",
        f"    tx_power_dbm={tx_pwr_const},",
        f"    tx_gain_dbi={tx_gain_const},",
        f"    rx_gain_dbi={rx_gain_const},",
        f"    rx_sensitivity_dbm={rx_sens_const},",
        f"    polarization={pol_const},",
        ")",
        *config_lines,
        "analyzer = LinkBudgetAnalyzer.from_manager(elevation, config=config)",
        "link = analyzer.analyze(",
        f"    start_lat={tx_lat_const},",
        f"    start_lon={tx_lon_const},",
        f"    end_lat={rx_lat_const},",
        f"    end_lon={rx_lon_const},",
        "    radio=radio,",
        f"    tx_height_m={tx_h_const},",
        f"    rx_height_m={rx_h_const},",
        ")",
        f"{profile_var} = link.los_result.profile",
    ]
    if is_final:
        lines.append(f'{profile_var}.to_parquet("{profile_var}.parquet")')
    builder.add_section(lines)

    if is_final:
        builder.add_section(
            [
                'print(f"Status: {link.status} (line of sight: {link.los_result.is_visual_los})")',
                'print(f"Distance (km): {link.metadata[\'distance_km\']:.3f}")',
                'print(f"FSPL (dB): {link.fspl_db:.2f}")',
                'print(f"Path loss (dB): {link.path_loss_db:.2f}")',
                'print(f"RX power (dBm): {link.rx_power_dbm:.2f}")',
                'print(f"Fade margin (dB): {link.fade_margin_db:.2f}")',
                'print(f"Availability (%): {link.availability_pct:.5f}")',
            ]
        )


def _render_node(
    builder: ScriptBuilder,
    node: LineageNode,
    manifest: Optional[DataManifestStore],
    *,
    is_final: bool,
) -> None:
    if node.step.tool == "inspect_dataset":
        _render_inspect_dataset(builder, node, manifest, is_final=is_final)
        return
    if node.step.tool == "build_h3_view":
        _render_build_h3_view(builder, node, manifest, is_final=is_final)
        return
    if node.step.tool == "enrich_points":
        _render_enrich_points(builder, node, manifest, is_final=is_final)
        return
    if node.step.tool == "analyze_road_network":
        _render_analyze_road_network(builder, node, manifest, is_final=is_final)
        return
    if node.step.tool == "evaluate_rf_link":
        _render_evaluate_rf_link(builder, node, manifest, is_final=is_final)
        return
    raise McpToolError(
        "invalid_argument",
        f"No script template is registered for tool '{node.step.tool}'",
        "Exported scripts are available for supported MCP tools only.",
    )


def _collect_lineage_nodes(
    workspace: Workspace,
    *,
    target: LineageNode,
) -> list[LineageNode]:
    """Walk ``derived_from`` recursively in post-order (ancestors first, target last)."""
    ancestors = [
        LineageNode(uri=uri, step=step, summary=summary)
        for uri, step, summary in walk_lineage_records(
            workspace.artifacts, target.summary.derived_from
        )
    ]
    if any(node.uri == target.uri for node in ancestors):
        return ancestors
    return [*ancestors, target]


def render_step_script(
    workspace: Workspace,
    manifest: Optional[DataManifestStore],
    *,
    step: StepRecord,
    summary: ArtifactSummary,
) -> str:
    """Render a deterministic standalone Python script for ``(step, summary)`` and its lineage."""
    target = LineageNode(uri=summary.uri, step=step, summary=summary)
    nodes = _collect_lineage_nodes(workspace, target=target)
    builder = ScriptBuilder(
        title=summary.title,
        library_version=step.library_version,
        data_dir_rel=_relative_data_dir(workspace),
    )
    last_idx = len(nodes) - 1
    for idx, node in enumerate(nodes):
        _render_node(builder, node, manifest, is_final=(idx == last_idx))
    return builder.render()


def render_artifact_script(
    workspace: Workspace,
    manifest: Optional[DataManifestStore],
    uri: str,
) -> str:
    """Re-render the deterministic Python script from stored ``step.json`` and ``summary.json``."""
    summary = workspace.artifacts.read_summary(uri)
    step = workspace.artifacts.read_step(uri)
    return render_step_script(workspace, manifest, step=step, summary=summary)
