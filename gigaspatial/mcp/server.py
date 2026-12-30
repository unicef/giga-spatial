"""Offline STDIO MCP server for GigaSpatial.

This is the only module in ``gigaspatial.mcp`` that imports the optional
``mcp`` SDK. All blocking geospatial work executes on a worker thread, one
tool call at a time, while OS file descriptor 1 is duplicated for the JSON-RPC
protocol wire and redirected to stderr so GDAL, rasterio, or stray prints
cannot corrupt protocol framing.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Union

import anyio
from mcp.server import MCPServer
from mcp.server.caching import CacheHint
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.server.mcpserver.context import Context
from mcp.server.mcpserver.exceptions import (
    ResourceError,
    ResourceNotFoundError,
    ToolError,
    UnexpectedResourceError,
)
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import MCPError
from mcp.types import INTERNAL_ERROR, CallToolResult, TextContent, ToolAnnotations
from mcp.types import Resource as MCPResource
from pydantic import AnyUrl, Field

import gigaspatial
from gigaspatial.mcp._stdio import divert_stdio_stdout
from gigaspatial.mcp.artifacts import parse_artifact_uri
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.manifest import DataManifestStore
from gigaspatial.mcp.models import (
    TOOL_ANNOTATIONS,
    DatasetKind,
    Gain,
    GridMetric,
    Height,
    Lat,
    Lon,
    PointMetric,
    PointsUri,
    ToolResult,
)
from gigaspatial.mcp.tools import (
    run_analyze_road_network,
    run_build_h3_view,
    run_enrich_points,
    run_evaluate_rf_link,
    run_inspect_dataset,
    run_list_catalog,
)
from gigaspatial.mcp.workspace import Workspace

__all__ = [
    "GigaSpatialMCPServer",
    "create_mcp_server",
    "protect_stdio_stdout",
    "run_stdio_server",
]

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def protect_stdio_stdout() -> Iterator[anyio.AsyncFile[str]]:
    """Duplicate OS fd 1 for the MCP protocol stream and divert fd 1 to stderr."""
    with divert_stdio_stdout() as text_stream:
        yield anyio.wrap_file(text_stream)


def _to_call_tool_result(result: ToolResult) -> CallToolResult:
    """Serialize a contract ``ToolResult`` to both text content and structured content."""
    payload = result.model_dump(mode="json")
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload))],
        structured_content=payload,
    )


class GigaSpatialMCPServer(MCPServer):
    """Offline GigaSpatial MCP server exposing task tools and artifact summary resources."""

    def __init__(
        self,
        workspace: Workspace,
        manifest: DataManifestStore,
    ) -> None:
        self.workspace: Workspace = workspace
        self.manifest: DataManifestStore = manifest
        self._tool_limiter: anyio.CapacityLimiter = anyio.CapacityLimiter(1)

        super().__init__(
            name="gigaspatial",
            version=gigaspatial.__version__,
            subscriptions=False,
            cache_hints={
                "resources/list": CacheHint(scope="private"),
                "resources/read": CacheHint(scope="private"),
            },
        )
        self._register_tools()

    async def _run_tool_sync(
        self,
        tool_name: str,
        fn: Callable[[], ToolResult],
    ) -> CallToolResult:
        """Execute blocking tool work on a worker thread, serialized one at a time."""
        try:
            result = await anyio.to_thread.run_sync(fn, limiter=self._tool_limiter)
        except McpToolError as err:
            raise ToolError(err.format_text()) from err
        except (ToolError, ResourceError, MCPError):
            raise
        except Exception as exc:
            logger.exception("Unexpected error in tool %r", tool_name)
            raise ToolError(
                McpToolError(
                    "internal_error",
                    "An unexpected internal error occurred.",
                ).format_text()
            ) from exc
        return _to_call_tool_result(result)

    def _register_tools(self) -> None:
        async def list_catalog(
            kind: Annotated[
                Optional[DatasetKind],
                Field(description="Only datasets of this kind."),
            ] = None,
        ) -> CallToolResult:
            """List the datasets available here, with coverage, year, resolution, licence, and the boundaries inside each boundary dataset. Call this first."""
            return await self._run_tool_sync(
                "list_catalog",
                lambda: run_list_catalog(self.manifest, kind=kind),
            )

        async def inspect_dataset(
            file_name: Annotated[
                str,
                Field(
                    min_length=1,
                    max_length=255,
                    description="Uploaded file in the workspace's inputs folder, such as schools.csv. Not a dataset_id.",
                ),
            ],
            latitude_column: Annotated[
                Optional[str],
                Field(description="CSV only, if not detected."),
            ] = None,
            longitude_column: Annotated[
                Optional[str],
                Field(description="CSV only, if not detected."),
            ] = None,
            crs: Annotated[
                Optional[str],
                Field(
                    pattern=r"^EPSG:\d{4,6}$",
                    description="Only if the file does not state its CRS.",
                ),
            ] = None,
        ) -> CallToolResult:
            """Read one file the user uploaded to inputs/ and register it as an artifact. Returns its schema, row count, and CRS, never its rows. For datasets, use list_catalog."""
            return await self._run_tool_sync(
                "inspect_dataset",
                lambda: run_inspect_dataset(
                    self.workspace,
                    file_name=file_name,
                    latitude_column=latitude_column,
                    longitude_column=longitude_column,
                    crs=crs,
                    manifest=self.manifest,
                ),
            )

        async def build_h3_view(
            area: Annotated[
                str,
                Field(
                    description="Where to count: a dataset_id of kind boundary from list_catalog, or a zones artifact URI. All its boundaries are merged into one area.",
                ),
            ],
            h3_resolution: Annotated[
                int,
                Field(
                    ge=4,
                    le=9,
                    description="Cell area: 6 is 36 km2, 7 is 5 km2, 8 is 0.7 km2, 9 is 0.1 km2. Population prefers 1 km pixels up to 6 and 100 m from 7; datasets in the result says which was used.",
                ),
            ],
            metrics: Annotated[
                list[GridMetric],
                Field(min_length=1, max_length=2),
            ],
            boundary_name: Annotated[
                Optional[str],
                Field(
                    min_length=1,
                    max_length=100,
                    description="Only one boundary of the area dataset, by name or boundary_id from list_catalog.",
                ),
            ] = None,
        ) -> CallToolResult:
            """Total population or building counts for an area, and map them on H3 hexagons. For points such as schools, use enrich_points."""
            return await self._run_tool_sync(
                "build_h3_view",
                lambda: run_build_h3_view(
                    self.workspace,
                    self.manifest,
                    area=area,
                    h3_resolution=h3_resolution,
                    metrics=metrics,
                    boundary_name=boundary_name,
                ),
            )

        async def enrich_points(
            points: PointsUri,
            metrics: Annotated[
                list[PointMetric],
                Field(min_length=1, max_length=2),
            ],
            radius_m: Annotated[
                Optional[float],
                Field(
                    ge=100,
                    le=20_000,
                    description="Metres. Required for population_in_radius.",
                ),
            ] = None,
        ) -> CallToolResult:
            """Add to each point the population within a radius, or the straight-line distance to the nearest building."""
            return await self._run_tool_sync(
                "enrich_points",
                lambda: run_enrich_points(
                    self.workspace,
                    self.manifest,
                    points=points,
                    metrics=metrics,
                    radius_m=radius_m,
                ),
            )

        async def analyze_road_network(
            origins: PointsUri,
            targets: PointsUri,
            minimise: Annotated[
                Literal["distance", "travel_time"],
                Field(description="What the routes minimise."),
            ],
            nearest_k: Annotated[
                int,
                Field(ge=1, le=5, description="Targets per origin."),
            ] = 1,
            max_distance_km: Annotated[
                Optional[float],
                Field(gt=0, le=500, description="Only with minimise=distance."),
            ] = None,
            max_travel_time_min: Annotated[
                Optional[float],
                Field(gt=0, le=600, description="Only with minimise=travel_time."),
            ] = None,
            default_speed_kph: Annotated[
                float,
                Field(ge=3, le=130, description="For roads with no known speed."),
            ] = 30,
        ) -> CallToolResult:
            """Find each origin's nearest targets by road, such as each school's nearest clinic. At most 1,000 origins."""
            return await self._run_tool_sync(
                "analyze_road_network",
                lambda: run_analyze_road_network(
                    self.workspace,
                    self.manifest,
                    origins=origins,
                    targets=targets,
                    minimise=minimise,
                    nearest_k=nearest_k,
                    max_distance_km=max_distance_km,
                    max_travel_time_min=max_travel_time_min,
                    default_speed_kph=default_speed_kph,
                ),
            )

        async def evaluate_rf_link(
            tx_lat: Lat,
            tx_lon: Lon,
            rx_lat: Lat,
            rx_lon: Lon,
            tx_height_m: Height,
            rx_height_m: Height,
            frequency_mhz: Annotated[float, Field(ge=30, le=100_000, description="MHz.")],
            tx_power_dbm: Annotated[float, Field(ge=-30, le=80, description="dBm.")],
            tx_gain_dbi: Gain,
            rx_gain_dbi: Gain,
            rx_sensitivity_dbm: Annotated[float, Field(ge=-150, le=0, description="dBm.")],
            propagation_model: Annotated[
                Literal["itu_p526", "p1812"],
                Field(
                    description="p1812 is for 30 to 6000 MHz only; itu_p526 for microwave links."
                ),
            ] = "itu_p526",
            polarization: Literal["H", "V"] = "V",
        ) -> CallToolResult:
            """Check one radio link over terrain: line of sight, path loss, fade margin, and availability. Clutter is not modelled."""
            return await self._run_tool_sync(
                "evaluate_rf_link",
                lambda: run_evaluate_rf_link(
                    self.workspace,
                    self.manifest,
                    tx_lat=tx_lat,
                    tx_lon=tx_lon,
                    rx_lat=rx_lat,
                    rx_lon=rx_lon,
                    tx_height_m=tx_height_m,
                    rx_height_m=rx_height_m,
                    frequency_mhz=frequency_mhz,
                    tx_power_dbm=tx_power_dbm,
                    tx_gain_dbi=tx_gain_dbi,
                    rx_gain_dbi=rx_gain_dbi,
                    rx_sensitivity_dbm=rx_sensitivity_dbm,
                    propagation_model=propagation_model,
                    polarization=polarization,
                ),
            )

        self.add_tool(
            list_catalog,
            annotations=ToolAnnotations.model_validate(TOOL_ANNOTATIONS["list_catalog"]),
            structured_output=False,
        )
        self.add_tool(
            inspect_dataset,
            annotations=ToolAnnotations.model_validate(TOOL_ANNOTATIONS["inspect_dataset"]),
            structured_output=False,
        )
        self.add_tool(
            build_h3_view,
            annotations=ToolAnnotations.model_validate(TOOL_ANNOTATIONS["build_h3_view"]),
            structured_output=False,
        )
        self.add_tool(
            enrich_points,
            annotations=ToolAnnotations.model_validate(TOOL_ANNOTATIONS["enrich_points"]),
            structured_output=False,
        )
        self.add_tool(
            analyze_road_network,
            annotations=ToolAnnotations.model_validate(
                TOOL_ANNOTATIONS["analyze_road_network"]
            ),
            structured_output=False,
        )
        self.add_tool(
            evaluate_rf_link,
            annotations=ToolAnnotations.model_validate(
                TOOL_ANNOTATIONS["evaluate_rf_link"]
            ),
            structured_output=False,
        )

    async def list_resources(self) -> list[MCPResource]:
        """List completed workspace artifacts newest first (summary metadata only)."""
        try:
            summaries = await anyio.to_thread.run_sync(self.workspace.artifacts.list_summaries)
        except McpToolError as err:
            raise MCPError(code=INTERNAL_ERROR, message=err.format_text()) from err
        except MCPError:
            raise
        except Exception as exc:
            logger.exception("Unexpected error listing workspace resources")
            raise MCPError(
                code=INTERNAL_ERROR,
                message=McpToolError(
                    "internal_error",
                    "Could not list workspace artifact resources.",
                ).format_text(),
            ) from exc

        return [
            MCPResource(
                uri=summary.uri,
                name=parse_artifact_uri(summary.uri),
                title=summary.title,
                description=f"{summary.kind} artifact summary ({summary.row_count} rows)",
                mime_type="application/json",
            )
            for summary in summaries
        ]

    async def read_resource(
        self,
        uri: AnyUrl | str,
        context: Context[Any, Any] | None = None,
    ) -> Iterable[ReadResourceContents]:
        """Return ``summary.json`` for an artifact URI; never returns raw data rows."""
        uri_str = str(uri)

        def _read_summary_json() -> str:
            parse_artifact_uri(uri_str)
            if not self.workspace.artifacts.exists(uri_str):
                raise McpToolError(
                    "unknown_dataset",
                    "No artifact with that URI exists in the workspace",
                    "Call resources/list to see available artifacts.",
                )
            summary = self.workspace.artifacts.read_summary(uri_str)
            return json.dumps(summary.model_dump(mode="json"), indent=2, sort_keys=True)

        try:
            payload = await anyio.to_thread.run_sync(_read_summary_json)
        except McpToolError as err:
            if err.code == "unknown_dataset":
                raise ResourceNotFoundError("Unknown artifact resource") from err
            raise ResourceError(err.format_text()) from err
        except (ResourceError, MCPError):
            raise
        except Exception as exc:
            raise UnexpectedResourceError(f"Error reading resource {uri_str}") from exc

        return [ReadResourceContents(content=payload, mime_type="application/json")]

    async def run_streams(self, read_stream: Any, write_stream: Any) -> None:
        """Serve MCP requests over an explicit pair of transport streams."""
        await self._lowlevel_server.run(
            read_stream,
            write_stream,
            self._lowlevel_server.create_initialization_options(),
        )

    async def serve_stdio(
        self,
        *,
        stdout: Optional[anyio.AsyncFile[str]] = None,
    ) -> None:
        """Serve MCP JSON-RPC over STDIO using an already-protected stdout stream."""
        async with stdio_server(stdout=stdout) as (read_stream, write_stream):
            await self.run_streams(read_stream, write_stream)


def create_mcp_server(
    workspace_dir: Union[str, Path],
    *,
    data_dir: Optional[Union[str, Path]] = None,
    verify_checksums: bool = False,
) -> GigaSpatialMCPServer:
    """Initialize a workspace, load its read-only manifest, and build the MCP server."""
    workspace = Workspace(workspace_dir, data_dir=data_dir)
    manifest = workspace.load_manifest(verify_checksums=verify_checksums)
    return GigaSpatialMCPServer(workspace=workspace, manifest=manifest)


def run_stdio_server(
    workspace_dir: Union[str, Path],
    *,
    data_dir: Optional[Union[str, Path]] = None,
    verify_checksums: bool = False,
    protocol_stream: Optional[io.TextIOWrapper] = None,
) -> None:
    """Protect fd 1 (if not already diverted), initialize the server, and serve STDIO."""
    if protocol_stream is not None:
        server = create_mcp_server(
            workspace_dir,
            data_dir=data_dir,
            verify_checksums=verify_checksums,
        )
        wrapped = anyio.wrap_file(protocol_stream)
        anyio.run(lambda: server.serve_stdio(stdout=wrapped))
        return

    with protect_stdio_stdout() as protocol_stdout:
        server = create_mcp_server(
            workspace_dir,
            data_dir=data_dir,
            verify_checksums=verify_checksums,
        )
        anyio.run(lambda: server.serve_stdio(stdout=protocol_stdout))
