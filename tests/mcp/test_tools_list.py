"""Snapshot and token-budget tests for MCP tools/list."""

from __future__ import annotations

import json
from pathlib import Path

import anyio
import pytest
from shapely.geometry import Polygon

pytest.importorskip("mcp.server")

from mcp.client.session import ClientSession  # noqa: E402
from mcp.shared.memory import create_client_server_memory_streams  # noqa: E402

from gigaspatial.mcp.models import TOOL_ANNOTATIONS  # noqa: E402
from gigaspatial.mcp.server import create_mcp_server  # noqa: E402
from tests.mcp.conftest import write_sample_data_bundle  # noqa: E402

SNAPSHOT_PATH = Path(__file__).resolve().parent / "snapshots" / "tools_list.json"
TOKEN_BUDGET = 2_000


@pytest.fixture(scope="session")
def o200k_encoding():
    """Load tiktoken o200k_base once per session (before function-scoped socket blocking)."""
    tiktoken = pytest.importorskip("tiktoken")
    return tiktoken.get_encoding("o200k_base")


def _dump_tools_list(server) -> list[dict]:
    async def _fetch() -> list[dict]:
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            async with anyio.create_task_group() as tg:
                tg.start_soon(server.run_streams, server_streams[0], server_streams[1])
                async with ClientSession(client_streams[0], client_streams[1]) as client:
                    await client.initialize()
                    listed = await client.list_tools()
                    result = [
                        tool.model_dump(mode="json", by_alias=True, exclude_none=True)
                        for tool in listed.tools
                    ]
                tg.cancel_scope.cancel()
        return result

    return anyio.run(_fetch)


def test_tools_list_matches_snapshot_and_omits_output_schema(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_sample_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    server = create_mcp_server(tmp_path / "ws", data_dir=data_dir)

    actual = _dump_tools_list(server)
    expected = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    assert actual == expected
    assert [t["name"] for t in actual] == [
        "list_catalog",
        "inspect_dataset",
        "build_h3_view",
        "enrich_points",
        "analyze_road_network",
        "evaluate_rf_link",
    ]

    for tool in actual:
        assert "outputSchema" not in tool
        assert tool["annotations"] == TOOL_ANNOTATIONS[tool["name"]]


def test_tools_list_stays_under_token_budget(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    o200k_encoding,
):
    data_dir = write_sample_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    server = create_mcp_server(tmp_path / "ws", data_dir=data_dir)

    tools = _dump_tools_list(server)

    def _tokens(obj: object) -> int:
        return len(o200k_encoding.encode(json.dumps(obj, separators=(",", ":"))))

    per_tool_total = sum(_tokens(tool) for tool in tools)
    payload_total = _tokens({"tools": tools})

    assert per_tool_total < TOKEN_BUDGET
    assert payload_total < TOKEN_BUDGET
