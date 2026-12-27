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
from pathlib import PurePosixPath
from typing import Any, Optional

from gigaspatial.mcp.artifacts import is_artifact_uri, walk_lineage_records
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.manifest import DataManifestStore, LoadedDataset
from gigaspatial.mcp.models import ArtifactSummary, StepRecord
from gigaspatial.mcp.workspace import Workspace

__all__ = [
    "LineageNode",
    "ScriptBuilder",
    "render_artifact_script",
    "render_step_script",
]

_RESERVED_VAR_NAMES: frozenset[str] = frozenset(
    {
        "area",
        "area_geometry",
        "boundary",
        "buildings",
        "cells",
        "data",
        "inputs",
        "population",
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


def _emit_manifest_crs_lines(var: str, entry_crs: str, *, require_wgs84: bool) -> list[str]:
    lines: list[str] = []
    if require_wgs84 or entry_crs not in ("EPSG:4326", "OGC:CRS84"):
        lines.append(f"if {var}.crs is None:")
        lines.append(f"    {var} = {var}.set_crs({_py_literal(entry_crs)})")
    if entry_crs not in ("EPSG:4326", "OGC:CRS84"):
        lines.append(f'{var} = {var}.to_crs("EPSG:4326")')
    return lines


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
    builder.add_gigaspatial_import("ZonalViewGenerator")
    builder.add_gigaspatial_import("H3ViewGenerator")

    load_lines: list[str] = []
    if is_artifact_uri(area_ref):
        area_source_var = builder.var_for(area_ref)
    else:
        boundary_ds = _resolve_manifest_dataset(node, manifest, role="area")
        builder.add_gigaspatial_import("read_dataset")
        boundary_const = builder.add_constant("BOUNDARY_FILE", boundary_ds.path)
        load_lines.append(f"boundary = read_dataset({boundary_const}, data_store={data_var})")
        load_lines.extend(
            _emit_manifest_crs_lines("boundary", boundary_ds.entry.crs, require_wgs84=False)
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
        builder.add_gigaspatial_import("read_dataset")
        bld_const = builder.add_constant("BUILDINGS_FILE", bld_ds.path)
        load_lines.append(f"buildings = read_dataset({bld_const}, data_store={data_var})")
        load_lines.extend(
            _emit_manifest_crs_lines("buildings", bld_ds.entry.crs, require_wgs84=True)
        )
        load_lines.append("buildings = buildings[[buildings.active_geometry_name]]")

    res_const = builder.add_constant("H3_RESOLUTION", h3_resolution)

    if load_lines:
        builder.add_section(load_lines)

    area_lines = [
        f"area_geometry = {area_source_var}.make_valid().union_all()",
        'area = ZonalViewGenerator({"area": area_geometry})',
    ]
    for metric in metrics:
        if metric == "population":
            area_lines.append(
                'area.map_rasters(population, stat="sum", output_column="population")'
            )
            area_lines.append('population_in_area = area.view["population"].sum()')
        elif metric == "building_count":
            area_lines.append(
                'area.map_points(buildings, output_column="building_count")'
            )
            area_lines.append('building_count_in_area = area.view["building_count"].sum()')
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
            cell_lines.append(
                'cells.map_points(buildings, output_column="building_count")'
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
