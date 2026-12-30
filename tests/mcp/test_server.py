"""Protocol, resource, error-handling, threading, and subprocess tests for the MCP server."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import anyio
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon

pytest.importorskip("mcp.server")

from mcp import types  # noqa: E402
from mcp.client.session import ClientSession  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402
from mcp.shared.exceptions import MCPError  # noqa: E402
from mcp.shared.memory import create_client_server_memory_streams  # noqa: E402

from gigaspatial.mcp.errors import McpToolError  # noqa: E402
from gigaspatial.mcp.server import create_mcp_server  # noqa: E402
from tests.mcp.conftest import (  # noqa: E402
    PRIVATE_MARKERS,
    SUBPROCESS_ROADS_DEPS_BLOCKER,
    SUBPROCESS_SOCKET_BLOCKER,
    add_boundary_dataset,
    block_itur_optional_dep,
    block_roads_optional_deps,
    boundary_frame,
    install_fake_itur,
    readonly_tree,
    write_elevation_data_bundle,
    write_h3_data_bundle,
    write_manifest_json,
    write_private_marker_csv,
    write_roads_data_bundle,
    write_sample_data_bundle,
)

SNAPSHOT_PATH = Path(__file__).resolve().parent / "snapshots" / "tools_list.json"


def _write_sitecustomize(directory: Path, extra_code: str = "") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sitecustomize.py").write_text(
        SUBPROCESS_SOCKET_BLOCKER + "\n" + extra_code,
        encoding="utf-8",
    )
    return directory


def _subprocess_env(site_dir: Path) -> dict[str, str]:
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    parts = [str(site_dir), str(repo_root)]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _run_in_memory_session(server, fn):
    async def _runner():
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            async with anyio.create_task_group() as tg:
                tg.start_soon(server.run_streams, server_streams[0], server_streams[1])
                async with ClientSession(client_streams[0], client_streams[1]) as client:
                    await client.initialize()
                    result = await fn(client)
                tg.cancel_scope.cancel()
        return result

    return anyio.run(_runner)


def test_startup_uses_verify_checksums_false_by_default(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_sample_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    # Tamper data file after manifest was written
    (data_dir / "population" / "worldpop.tif").write_bytes(b"tampered-after-manifest")

    # Default startup skips checksum hashing for fast startup
    server = create_mcp_server(tmp_path / "ws", data_dir=data_dir)
    assert len(server.manifest.list_datasets()) == 2

    # Explicit verify_checksums=True catches tampering
    with pytest.raises(McpToolError) as exc_info:
        create_mcp_server(tmp_path / "ws2", data_dir=data_dir, verify_checksums=True)
    assert exc_info.value.code == "invalid_file"


def test_in_memory_session_tools_resources_privacy_and_ordering(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_sample_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws_dir = tmp_path / "ws"
    server = create_mcp_server(ws_dir, data_dir=data_dir)

    write_private_marker_csv(ws_dir / "inputs" / "facilities.csv")
    zones_gdf = gpd.GeoDataFrame(
        {"district": ["Kigali"]},
        geometry=[Polygon([(30.0, -2.0), (30.2, -2.0), (30.2, -1.8), (30.0, -1.8)])],
        crs="EPSG:4326",
    )
    zones_gdf.to_file(ws_dir / "inputs" / "zones.geojson", driver="GeoJSON")

    # Mutate manifest on disk after startup -> server keeps startup snapshot
    write_manifest_json(data_dir, [])

    async def _exercise(client: ClientSession) -> None:
        # 1. list_catalog returns startup snapshot with matching text & structuredContent
        cat_call = await client.call_tool("list_catalog", {})
        assert not cat_call.is_error
        assert cat_call.structured_content is not None
        assert json.loads(cat_call.content[0].text) == cat_call.structured_content
        assert [d["dataset_id"] for d in cat_call.structured_content["datasets"]] == [
            "geoboundaries-rwa-adm0",
            "worldpop-rwa-2025-100m",
        ]

        pop_call = await client.call_tool("list_catalog", {"kind": "population"})
        assert not pop_call.is_error
        assert [d["dataset_id"] for d in pop_call.structured_content["datasets"]] == [
            "worldpop-rwa-2025-100m"
        ]

        # 2. Empty resources/list still sets cacheScope="private"
        empty_res = await client.list_resources()
        assert empty_res.resources == []
        assert empty_res.cache_scope == "private"

        # 3. inspect_dataset on private CSV
        insp_csv = await client.call_tool("inspect_dataset", {"file_name": "facilities.csv"})
        assert not insp_csv.is_error
        assert insp_csv.structured_content is not None
        assert json.loads(insp_csv.content[0].text) == insp_csv.structured_content
        csv_uri = insp_csv.structured_content["artifact"]["uri"]
        assert insp_csv.structured_content["artifact"]["kind"] == "points"
        assert insp_csv.structured_content["artifact"]["private"] is True

        # Make first artifact strictly older so newest-first order is deterministic
        csv_aid = csv_uri.rsplit("/", 1)[-1]
        csv_summary_path = ws_dir / "artifacts" / csv_aid / "summary.json"
        older_ns = csv_summary_path.stat().st_mtime_ns - 5_000_000_000
        os.utime(csv_summary_path, ns=(older_ns, older_ns))

        # 4. inspect_dataset on GeoJSON polygons -> zones
        insp_zones = await client.call_tool("inspect_dataset", {"file_name": "zones.geojson"})
        assert not insp_zones.is_error
        zones_uri = insp_zones.structured_content["artifact"]["uri"]
        assert insp_zones.structured_content["artifact"]["kind"] == "zones"

        # 5. resources/list returns newest first with cacheScope="private"
        listed = await client.list_resources()
        assert listed.cache_scope == "private"
        assert [str(r.uri) for r in listed.resources] == [zones_uri, csv_uri]
        assert all(r.mime_type == "application/json" for r in listed.resources)

        # 6. resources/read returns summary.json only (never raw rows) with cacheScope="private"
        read_res = await client.read_resource(csv_uri)
        assert read_res.cache_scope == "private"
        assert len(read_res.contents) == 1
        content = read_res.contents[0]
        assert content.mime_type == "application/json"
        summary_data = json.loads(content.text)
        assert summary_data == insp_csv.structured_content["artifact"]

        # Zero privacy markers leak into tool results, resources/list, or resources/read
        combined = "\n".join(
            [
                insp_csv.content[0].text,
                json.dumps(listed.model_dump(mode="json")),
                content.text,
            ]
        )
        for marker in (*PRIVATE_MARKERS, str(tmp_path)):
            assert marker not in combined

        # 7. Unknown and malformed URIs return MCP protocol resource-not-found error (-32602)
        for bad_uri in (
            "gigaspatial://artifacts/ffffffffffffffff",
            "gigaspatial://artifacts/not-valid",
            "file:///etc/passwd",
        ):
            with pytest.raises(MCPError) as exc_info:
                await client.read_resource(bad_uri)
            assert exc_info.value.code == types.INVALID_PARAMS

    _run_in_memory_session(server, _exercise)


def test_client_selects_one_boundary_by_name(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    dataset_id = add_boundary_dataset(
        data_dir,
        "geoboundaries-rwa-adm1",
        boundary_frame(["City of Kigali", "Northern Province"], ids=["B1", "B2"]),
    )
    server = create_mcp_server(tmp_path / "ws", data_dir=data_dir)
    args = {"area": dataset_id, "h3_resolution": 7, "metrics": ["population"]}

    async def _exercise(client: ClientSession) -> None:
        catalog = await client.call_tool("list_catalog", {"kind": "boundary"})
        assert catalog.structured_content["datasets"][-1]["boundary_names"] == [
            "City of Kigali",
            "Northern Province",
        ]

        view = await client.call_tool("build_h3_view", {**args, "boundary_name": "city of kigali"})
        assert view.structured_content["boundary"] == {
            "boundary_id": "B1",
            "name": "City of Kigali",
        }

        too_long = await client.call_tool("build_h3_view", {**args, "boundary_name": "Zz" * 51})
        assert too_long.is_error is True
        assert "ZzZz" not in too_long.content[0].text

        wrong_tool = await client.call_tool("inspect_dataset", {"file_name": dataset_id})
        assert wrong_tool.is_error is True
        assert f"'{dataset_id}' is a dataset" in wrong_tool.content[0].text

    _run_in_memory_session(server, _exercise)


def test_error_handling_domain_schema_and_unexpected_errors(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    data_dir = write_sample_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    server = create_mcp_server(tmp_path / "ws", data_dir=data_dir)

    async def _exercise(client: ClientSession) -> None:
        # 1. Domain McpToolError -> isError=True with SDK prefix + code: message. hint
        bad_file = await client.call_tool("inspect_dataset", {"file_name": "../secret.csv"})
        assert bad_file.is_error is True
        text = bad_file.content[0].text
        assert text.startswith("Error executing tool inspect_dataset: invalid_file:")
        assert str(tmp_path) not in text

        # 2. Schema violation -> isError=True without leaking bad value
        bad_crs = await client.call_tool(
            "inspect_dataset",
            {"file_name": "schools.csv", "crs": "SECRET_BAD_CRS_VALUE"},
        )
        assert bad_crs.is_error is True
        assert "SECRET_BAD_CRS_VALUE" not in bad_crs.content[0].text

        # 3. Unexpected exception -> fixed internal_error text, never leaks raw exception text
        def _boom(*args: Any, **kwargs: Any):
            raise RuntimeError("SECRET_CELL_VALUE_999 /abs/secret/path")

        monkeypatch.setattr("gigaspatial.mcp.server.run_list_catalog", _boom)
        crash = await client.call_tool("list_catalog", {})
        assert crash.is_error is True
        crash_text = crash.content[0].text
        assert "internal_error:" in crash_text
        assert "SECRET_CELL_VALUE_999" not in crash_text
        assert "/abs/secret/path" not in crash_text

        # 4. Unexpected OSError in resources/list never leaks absolute workspace paths
        def _broken_list():
            raise OSError(f"Permission denied: {tmp_path}/ws/artifacts")

        monkeypatch.setattr(server.workspace.artifacts, "list_summaries", _broken_list)
        with pytest.raises(MCPError) as list_exc:
            await client.list_resources()
        assert str(tmp_path) not in str(list_exc.value)
        assert "internal_error:" in str(list_exc.value)

    _run_in_memory_session(server, _exercise)


def test_read_only_data_dir_produces_identical_tool_results(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    block_roads_optional_deps(monkeypatch)
    data_dir = write_h3_data_bundle(
        tmp_path / "data",
        l_shaped_coverage_polygon,
        include_roads=True,
        include_elevation=True,
    )

    def _write_inputs(ws_dir: Path) -> None:
        write_private_marker_csv(ws_dir / "inputs" / "schools.csv")
        pd.DataFrame(
            {
                "clinic_id": ["C0", "C1", "C2"],
                "latitude": [-1.9490, -1.9450, -1.9550],
                "longitude": [30.0610, 30.0680, 30.0650],
            }
        ).to_csv(ws_dir / "inputs" / "clinics.csv", index=False)

    ws_rw = tmp_path / "ws_rw"
    server_rw = create_mcp_server(ws_rw, data_dir=data_dir)
    _write_inputs(ws_rw)

    async def _run_tools(client: ClientSession) -> tuple[dict, dict, dict, dict, dict, dict]:
        cat = await client.call_tool("list_catalog", {})
        insp = await client.call_tool("inspect_dataset", {"file_name": "schools.csv"})
        insp_clinics = await client.call_tool("inspect_dataset", {"file_name": "clinics.csv"})
        h3 = await client.call_tool(
            "build_h3_view",
            {
                "area": "geoboundaries-rwa-sector",
                "h3_resolution": 7,
                "metrics": ["population", "building_count"],
            },
        )
        enriched = await client.call_tool(
            "enrich_points",
            {
                "points": insp.structured_content["artifact"]["uri"],
                "metrics": ["population_in_radius", "nearest_building"],
                "radius_m": 1000,
            },
        )
        roads = await client.call_tool(
            "analyze_road_network",
            {
                "origins": insp.structured_content["artifact"]["uri"],
                "targets": insp_clinics.structured_content["artifact"]["uri"],
                "minimise": "travel_time",
                "nearest_k": 2,
                "default_speed_kph": 30,
            },
        )
        rf = await client.call_tool(
            "evaluate_rf_link",
            {
                "tx_lat": -1.9658,
                "tx_lon": 30.0392,
                "rx_lat": -1.9500,
                "rx_lon": 30.0600,
                "tx_height_m": 20.0,
                "rx_height_m": 15.0,
                "frequency_mhz": 5800.0,
                "tx_power_dbm": 23.0,
                "tx_gain_dbi": 25.0,
                "rx_gain_dbi": 25.0,
                "rx_sensitivity_dbm": -80.0,
                "propagation_model": "itu_p526",
                "polarization": "V",
            },
        )
        assert (
            not cat.is_error
            and not insp.is_error
            and not insp_clinics.is_error
            and not h3.is_error
            and not enriched.is_error
            and not roads.is_error
            and not rf.is_error
        )
        return (
            cat.structured_content,
            insp.structured_content,
            h3.structured_content,
            enriched.structured_content,
            roads.structured_content,
            rf.structured_content,
        )

    rw_results = _run_in_memory_session(server_rw, _run_tools)

    with readonly_tree(data_dir):
        ws_ro = tmp_path / "ws_ro"
        server_ro = create_mcp_server(ws_ro, data_dir=data_dir)
        _write_inputs(ws_ro)
        ro_results = _run_in_memory_session(server_ro, _run_tools)

    assert ro_results == rw_results


def test_build_h3_view_mcp_tool_public_private_and_refusals(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws_dir = tmp_path / "ws"
    server = create_mcp_server(ws_dir, data_dir=data_dir)

    inside_zones = gpd.GeoDataFrame(
        {"label": ["MARKER_NAME_INSIDE"]},
        geometry=[Polygon([(30.05, -1.95), (30.14, -1.95), (30.14, -1.86), (30.05, -1.86)])],
        crs="EPSG:4326",
    )
    inside_zones.to_file(ws_dir / "inputs" / "inside.geojson", driver="GeoJSON")

    outside_zones = gpd.GeoDataFrame(
        {"label": ["outside"]},
        geometry=[Polygon([(30.25, -1.75), (30.35, -1.75), (30.35, -1.65), (30.25, -1.65)])],
        crs="EPSG:4326",
    )
    outside_zones.to_file(ws_dir / "inputs" / "outside.geojson", driver="GeoJSON")

    async def _exercise(client: ClientSession) -> None:
        # 1. Public boundary returns top_cells and matching text/structuredContent
        pub = await client.call_tool(
            "build_h3_view",
            {
                "area": "geoboundaries-rwa-sector",
                "h3_resolution": 7,
                "metrics": ["population", "building_count"],
            },
        )
        assert not pub.is_error
        assert pub.structured_content is not None
        assert json.loads(pub.content[0].text) == pub.structured_content
        assert pub.structured_content["artifact"]["private"] is False
        assert pub.structured_content["artifact"]["script_path"].endswith("/script.py")
        assert pub.structured_content["top_cells"] is not None
        assert len(pub.structured_content["top_cells"]) == 2

        # 2. User-uploaded zones artifact -> private=True and top_cells is None
        insp_in = await client.call_tool("inspect_dataset", {"file_name": "inside.geojson"})
        assert not insp_in.is_error
        priv = await client.call_tool(
            "build_h3_view",
            {
                "area": insp_in.structured_content["artifact"]["uri"],
                "h3_resolution": 7,
                "metrics": ["population"],
            },
        )
        assert not priv.is_error
        assert priv.structured_content is not None
        assert priv.structured_content["artifact"]["private"] is True
        assert priv.structured_content["top_cells"] is None
        assert "MARKER_NAME_INSIDE" not in priv.content[0].text

        # 3. Out-of-coverage user polygon -> isError=True with out_of_coverage
        insp_out = await client.call_tool("inspect_dataset", {"file_name": "outside.geojson"})
        assert not insp_out.is_error
        refused = await client.call_tool(
            "build_h3_view",
            {
                "area": insp_out.structured_content["artifact"]["uri"],
                "h3_resolution": 7,
                "metrics": ["population"],
            },
        )
        assert refused.is_error is True
        assert refused.content[0].text.startswith(
            "Error executing tool build_h3_view: out_of_coverage:"
        )

    _run_in_memory_session(server, _exercise)


def test_enrich_points_mcp_tool_chaining_privacy_and_refusals(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws_dir = tmp_path / "ws"
    server = create_mcp_server(ws_dir, data_dir=data_dir)

    write_private_marker_csv(ws_dir / "inputs" / "facilities.csv", include_long_column=True)
    (ws_dir / "inputs" / "outside_pts.csv").write_text(
        "facility_id,latitude,longitude\nMARKER_ID_9,-1.70,30.30\n",
        encoding="utf-8",
    )
    inside_zones = gpd.GeoDataFrame(
        {"label": ["sector"]},
        geometry=[Polygon([(30.05, -1.95), (30.14, -1.95), (30.14, -1.86), (30.05, -1.86)])],
        crs="EPSG:4326",
    )
    inside_zones.to_file(ws_dir / "inputs" / "zones.geojson", driver="GeoJSON")

    async def _exercise(client: ClientSession) -> None:
        # 1. 3-step chain: inspect_dataset -> enrich_points(pop) -> enrich_points(nearest_building)
        insp = await client.call_tool("inspect_dataset", {"file_name": "facilities.csv"})
        assert not insp.is_error
        pts_uri = insp.structured_content["artifact"]["uri"]

        pop_call = await client.call_tool(
            "enrich_points",
            {
                "points": pts_uri,
                "metrics": ["population_in_radius"],
                "radius_m": 1000,
            },
        )
        assert not pop_call.is_error
        assert pop_call.structured_content is not None
        assert json.loads(pop_call.content[0].text) == pop_call.structured_content
        pop_uri = pop_call.structured_content["artifact"]["uri"]
        assert pop_call.structured_content["point_count"] == 6
        assert pop_call.structured_content["radius_m"] == 1000.0
        assert pop_call.structured_content["artifact"]["private"] is True

        bld_call = await client.call_tool(
            "enrich_points",
            {
                "points": pop_uri,
                "metrics": ["nearest_building"],
            },
        )
        assert not bld_call.is_error
        assert bld_call.structured_content is not None
        assert json.loads(bld_call.content[0].text) == bld_call.structured_content
        bld_uri = bld_call.structured_content["artifact"]["uri"]
        assert bld_call.structured_content["radius_m"] is None
        assert "centroid" in bld_call.structured_content["artifact"]["title"].lower()
        assert bld_call.structured_content["artifact"]["script_path"].endswith("/script.py")

        # Privacy: zero markers leak in tool outputs or resources/read
        read_res = await client.read_resource(bld_uri)
        assert read_res.cache_scope == "private"
        combined = "\n".join(
            [pop_call.content[0].text, bld_call.content[0].text, read_res.contents[0].text]
        )
        for marker in (*PRIVATE_MARKERS, str(tmp_path)):
            assert marker not in combined

        # 2. Wrong artifact kind -> isError=True with invalid_argument + hint
        insp_zones = await client.call_tool("inspect_dataset", {"file_name": "zones.geojson"})
        assert not insp_zones.is_error
        wrong_kind = await client.call_tool(
            "enrich_points",
            {
                "points": insp_zones.structured_content["artifact"]["uri"],
                "metrics": ["nearest_building"],
            },
        )
        assert wrong_kind.is_error is True
        wrong_text = wrong_kind.content[0].text
        assert wrong_text.startswith("Error executing tool enrich_points: invalid_argument:")
        assert "zones" in wrong_text
        assert "inspect_dataset" in wrong_text

        # 3. Unknown artifact URI -> isError=True with unknown_dataset
        unknown = await client.call_tool(
            "enrich_points",
            {
                "points": "gigaspatial://artifacts/ffffffffffffffff",
                "metrics": ["nearest_building"],
            },
        )
        assert unknown.is_error is True
        assert unknown.content[0].text.startswith(
            "Error executing tool enrich_points: unknown_dataset:"
        )

        # 4. Out-of-coverage point -> isError=True with out_of_coverage and no markers
        insp_out = await client.call_tool("inspect_dataset", {"file_name": "outside_pts.csv"})
        assert not insp_out.is_error
        refused = await client.call_tool(
            "enrich_points",
            {
                "points": insp_out.structured_content["artifact"]["uri"],
                "metrics": ["population_in_radius"],
                "radius_m": 1000,
            },
        )
        assert refused.is_error is True
        refused_text = refused.content[0].text
        assert refused_text.startswith("Error executing tool enrich_points: out_of_coverage:")
        assert "1 point" in refused_text
        assert "MARKER_ID_9" not in refused_text

        # 5. Schema validation rejects out-of-bounds radius_m
        bad_schema = await client.call_tool(
            "enrich_points",
            {
                "points": pts_uri,
                "metrics": ["population_in_radius"],
                "radius_m": 50,
            },
        )
        assert bad_schema.is_error is True

    _run_in_memory_session(server, _exercise)


def test_analyze_road_network_mcp_tool_offline_privacy_and_refusals(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    block_roads_optional_deps(monkeypatch)
    data_dir = write_roads_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws_dir = tmp_path / "ws"
    server = create_mcp_server(ws_dir, data_dir=data_dir)

    pd.DataFrame(
        {
            "facility_id": [f"MARKER_ID_{i}" for i in range(6)],
            "facility_name": [f"MARKER_NAME_{i}" for i in range(6)],
            "tier": ["public", "public", "public", "public", "public", "MARKER_RARE"],
            "budget": [10111, 20222, 30333, 40444, 50555, 60666],
            "latitude": [-1.9445, -1.9465, -1.9485, -1.9515, -1.9535, -1.9565],
            "longitude": [30.0585, 30.0625, 30.0665, 30.0605, 30.0695, 30.0645],
        }
    ).to_csv(ws_dir / "inputs" / "origins.csv", index=False)
    pd.DataFrame(
        {
            "clinic_id": ["CLN_0", "CLN_1", "CLN_2"],
            "latitude": [-1.9490, -1.9450, -1.9550],
            "longitude": [30.0610, 30.0680, 30.0650],
        }
    ).to_csv(ws_dir / "inputs" / "targets.csv", index=False)
    pd.DataFrame(
        {
            "facility_id": ["MARKER_ID_9"],
            "latitude": [-1.70],
            "longitude": [30.30],
        }
    ).to_csv(ws_dir / "inputs" / "outside.csv", index=False)
    pd.DataFrame(
        {
            "school_id": [f"S{i}" for i in range(1_001)],
            "latitude": [-1.950] * 1_001,
            "longitude": [30.060] * 1_001,
        }
    ).to_csv(ws_dir / "inputs" / "too_many.csv", index=False)

    async def _exercise(client: ClientSession) -> None:
        o_insp = await client.call_tool("inspect_dataset", {"file_name": "origins.csv"})
        t_insp = await client.call_tool("inspect_dataset", {"file_name": "targets.csv"})
        assert not o_insp.is_error and not t_insp.is_error
        o_uri = o_insp.structured_content["artifact"]["uri"]
        t_uri = t_insp.structured_content["artifact"]["uri"]

        # 1. Travel-time routing returns both routes and network artifacts + speed_sources
        call = await client.call_tool(
            "analyze_road_network",
            {
                "origins": o_uri,
                "targets": t_uri,
                "minimise": "travel_time",
                "nearest_k": 2,
                "default_speed_kph": 30,
            },
        )
        assert not call.is_error
        assert call.structured_content is not None
        assert json.loads(call.content[0].text) == call.structured_content
        routes_uri = call.structured_content["routes"]["uri"]
        net_uri = call.structured_content["network"]["uri"]
        assert call.structured_content["origin_count"] == 6
        assert call.structured_content["origins_without_target"] == 0
        assert call.structured_content["median_distance_m"] is not None
        assert call.structured_content["median_travel_time_min"] is not None
        assert call.structured_content["speed_sources"] is not None
        assert any(
            w["code"] == "speeds_mostly_assumed" for w in call.structured_content["warnings"]
        )

        # 2. Both artifacts appear in resources/list and resources/read with cacheScope="private"
        res_list = await client.list_resources()
        assert res_list.cache_scope == "private"
        listed_uris = {str(r.uri) for r in res_list.resources}
        assert {o_uri, t_uri, routes_uri, net_uri}.issubset(listed_uris)

        read_routes = await client.read_resource(routes_uri)
        read_net = await client.read_resource(net_uri)
        assert read_routes.cache_scope == "private"
        assert read_net.cache_scope == "private"
        assert json.loads(read_routes.contents[0].text) == call.structured_content["routes"]
        assert json.loads(read_net.contents[0].text) == call.structured_content["network"]

        combined = "\n".join(
            [call.content[0].text, read_routes.contents[0].text, read_net.contents[0].text]
        )
        assert str(tmp_path) not in combined
        for marker in PRIVATE_MARKERS:
            if marker.isdigit():
                assert not re.search(rf"(?<![\d.]){re.escape(marker)}(?!\d)", combined)
            else:
                assert marker not in combined

        # 3. Domain refusal: out_of_coverage (no markers leaked)
        out_insp = await client.call_tool("inspect_dataset", {"file_name": "outside.csv"})
        refused_cov = await client.call_tool(
            "analyze_road_network",
            {
                "origins": out_insp.structured_content["artifact"]["uri"],
                "targets": t_uri,
                "minimise": "distance",
            },
        )
        assert refused_cov.is_error is True
        cov_text = refused_cov.content[0].text
        assert cov_text.startswith(
            "Error executing tool analyze_road_network: out_of_coverage:"
        )
        assert "1 point" in cov_text
        assert "MARKER_ID_9" not in cov_text

        # 4. Domain refusal: too_many_origins (> 1,000)
        many_insp = await client.call_tool("inspect_dataset", {"file_name": "too_many.csv"})
        refused_cap = await client.call_tool(
            "analyze_road_network",
            {
                "origins": many_insp.structured_content["artifact"]["uri"],
                "targets": t_uri,
                "minimise": "distance",
            },
        )
        assert refused_cap.is_error is True
        assert refused_cap.content[0].text.startswith(
            "Error executing tool analyze_road_network: too_many_origins:"
        )
        assert "1,000" in refused_cap.content[0].text

        # 5. Domain refusal: mismatched limit (max_distance_km with minimise=travel_time)
        refused_mismatch = await client.call_tool(
            "analyze_road_network",
            {
                "origins": o_uri,
                "targets": t_uri,
                "minimise": "travel_time",
                "max_distance_km": 5.0,
            },
        )
        assert refused_mismatch.is_error is True
        assert refused_mismatch.content[0].text.startswith(
            "Error executing tool analyze_road_network: invalid_argument:"
        )

        # 6. Schema refusal: nearest_k out of bounds (without leaking bad value)
        bad_schema = await client.call_tool(
            "analyze_road_network",
            {
                "origins": o_uri,
                "targets": t_uri,
                "minimise": "distance",
                "nearest_k": 99,
            },
        )
        assert bad_schema.is_error is True
        assert "99" not in bad_schema.content[0].text

    _run_in_memory_session(server, _exercise)


def test_evaluate_rf_link_mcp_tool_session_with_and_without_itur_and_refusals(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    data_dir = write_elevation_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    server = create_mcp_server(tmp_path / "ws", data_dir=data_dir)

    base_args: dict[str, Any] = {
        "tx_lat": -1.9658,
        "tx_lon": 30.0392,
        "rx_lat": -1.9500,
        "rx_lon": 30.0600,
        "tx_height_m": 20.0,
        "rx_height_m": 15.0,
        "frequency_mhz": 2400.0,
        "tx_power_dbm": 23.0,
        "tx_gain_dbi": 25.0,
        "rx_gain_dbi": 25.0,
        "rx_sensitivity_dbm": -80.0,
        "propagation_model": "p1812",
        "polarization": "V",
    }

    # 1. Without itur -> all three expected warnings and multipath_only scope
    block_itur_optional_dep(monkeypatch)

    async def _exercise_without_itur(client: ClientSession) -> str:
        call = await client.call_tool("evaluate_rf_link", base_args)
        assert not call.is_error
        assert call.structured_content is not None
        assert json.loads(call.content[0].text) == call.structured_content
        assert call.structured_content["propagation_model"] == "p1812"
        assert call.structured_content["line_of_sight"] is True
        assert call.structured_content["gas_loss_db"] is None
        assert call.structured_content["rain_loss_001_db"] is None
        assert call.structured_content["availability_scope"] == "multipath_only"
        assert call.structured_content["refractivity_source"] == "climate_zone_fallback"
        assert {w["code"] for w in call.structured_content["warnings"]} == {
            "gas_loss_not_modelled",
            "rain_not_modelled",
            "refractivity_fallback",
        }
        profile_uri = call.structured_content["profile"]["uri"]
        assert "clutter" in call.structured_content["profile"]["title"].lower()

        # Resource list & read return profile summary only with cacheScope="private"
        res_list = await client.list_resources()
        assert res_list.cache_scope == "private"
        assert profile_uri in {str(r.uri) for r in res_list.resources}

        read_prof = await client.read_resource(profile_uri)
        assert read_prof.cache_scope == "private"
        assert read_prof.contents[0].mime_type == "application/json"
        assert json.loads(read_prof.contents[0].text) == call.structured_content["profile"]

        # Domain refusal: out_of_coverage (cutout inside bbox, outside polygon)
        refused_cov = await client.call_tool(
            "evaluate_rf_link",
            {**base_args, "rx_lat": -1.70, "rx_lon": 30.30},
        )
        assert refused_cov.is_error is True
        assert refused_cov.content[0].text.startswith(
            "Error executing tool evaluate_rf_link: out_of_coverage:"
        )
        assert "1 endpoint" in refused_cov.content[0].text

        # Domain refusal: p1812 frequency above 6,000 MHz suggests itu_p526
        refused_freq = await client.call_tool(
            "evaluate_rf_link",
            {**base_args, "frequency_mhz": 7500.0, "propagation_model": "p1812"},
        )
        assert refused_freq.is_error is True
        assert refused_freq.content[0].text.startswith(
            "Error executing tool evaluate_rf_link: invalid_argument:"
        )
        assert "itu_p526" in refused_freq.content[0].text

        # Schema refusal: antenna height out of bounds (without leaking bad value)
        bad_schema = await client.call_tool(
            "evaluate_rf_link",
            {**base_args, "tx_height_m": 999.0},
        )
        assert bad_schema.is_error is True
        assert "999" not in bad_schema.content[0].text

        return profile_uri

    no_itur_uri = _run_in_memory_session(server, _exercise_without_itur)

    # 2. With itur present (real package when installed, deterministic stub otherwise)
    monkeypatch.undo()
    try:
        import itur  # noqa: F401
    except ImportError:
        install_fake_itur(monkeypatch)

    async def _exercise_with_itur(client: ClientSession) -> None:
        call = await client.call_tool("evaluate_rf_link", base_args)
        assert not call.is_error
        assert call.structured_content is not None
        assert call.structured_content["profile"]["uri"] != no_itur_uri
        assert call.structured_content["warnings"] == []
        assert call.structured_content["gas_loss_db"] is not None
        assert call.structured_content["rain_loss_001_db"] is not None
        assert call.structured_content["availability_scope"] == "multipath_and_rain"
        assert call.structured_content["refractivity_source"] == "itu-r-p453"

    _run_in_memory_session(server, _exercise_with_itur)


def test_tools_run_on_worker_thread_one_at_a_time(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    data_dir = write_sample_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    server = create_mcp_server(tmp_path / "ws", data_dir=data_dir)

    event_loop_tid = threading.get_ident()
    worker_tids: list[int] = []
    active = 0
    max_active = 0
    state_lock = threading.Lock()
    from gigaspatial.mcp import tools as mcp_tools

    real_list_catalog = mcp_tools.run_list_catalog

    def _slow_list_catalog(manifest, *, kind=None):
        nonlocal active, max_active
        worker_tids.append(threading.get_ident())
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.08)
            return real_list_catalog(manifest, kind=kind)
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr("gigaspatial.mcp.server.run_list_catalog", _slow_list_catalog)

    async def _exercise(client: ClientSession) -> None:
        results: list[types.CallToolResult] = []

        async def _call() -> None:
            results.append(await client.call_tool("list_catalog", {}))

        async with anyio.create_task_group() as tg:
            tg.start_soon(_call)
            tg.start_soon(_call)

        assert len(results) == 2
        assert all(not r.is_error for r in results)

    _run_in_memory_session(server, _exercise)

    assert len(worker_tids) == 2
    assert all(tid != event_loop_tid for tid in worker_tids)
    assert max_active == 1


def test_subprocess_mcp_session_with_blocked_sockets(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(
        tmp_path / "data",
        l_shaped_coverage_polygon,
        include_roads=True,
        include_elevation=True,
    )
    ws_dir = tmp_path / "ws"
    (ws_dir / "inputs").mkdir(parents=True)
    write_private_marker_csv(ws_dir / "inputs" / "schools.csv")
    pd.DataFrame(
        {
            "clinic_id": ["C0", "C1", "C2"],
            "latitude": [-1.9490, -1.9450, -1.9550],
            "longitude": [30.0610, 30.0680, 30.0650],
        }
    ).to_csv(ws_dir / "inputs" / "clinics.csv", index=False)

    site_dir = _write_sitecustomize(tmp_path / "site", extra_code=SUBPROCESS_ROADS_DEPS_BLOCKER)
    errlog_path = tmp_path / "server.stderr.log"

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "gigaspatial.mcp",
            "--workspace",
            str(ws_dir),
            "--data-dir",
            str(data_dir),
        ],
        env=_subprocess_env(site_dir),
    )

    async def _run() -> None:
        with errlog_path.open("w", encoding="utf-8") as errlog:
            async with stdio_client(server_params, errlog=errlog) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as client:
                    init = await client.initialize()
                    assert init.server_info.name == "gigaspatial"

                    # 1. tools/list matches committed snapshot
                    listed_tools = await client.list_tools()
                    dumped = [
                        t.model_dump(mode="json", by_alias=True, exclude_none=True)
                        for t in listed_tools.tools
                    ]
                    assert dumped == json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

                    # 2. list_catalog works completely offline
                    cat = await client.call_tool("list_catalog", {})
                    assert not cat.is_error
                    assert len(cat.structured_content["datasets"]) == 6

                    # 3. inspect_dataset creates private artifact without leaking markers
                    insp = await client.call_tool("inspect_dataset", {"file_name": "schools.csv"})
                    assert not insp.is_error
                    uri = insp.structured_content["artifact"]["uri"]
                    assert insp.structured_content["artifact"]["kind"] == "points"
                    assert "MARKER_ID_" not in insp.content[0].text
                    assert "MARKER_RARE" not in insp.content[0].text

                    # 4. build_h3_view runs offline with blocked sockets and populates top_cells
                    h3_call = await client.call_tool(
                        "build_h3_view",
                        {
                            "area": "geoboundaries-rwa-sector",
                            "h3_resolution": 7,
                            "metrics": ["population", "building_count"],
                        },
                    )
                    assert not h3_call.is_error
                    h3_uri = h3_call.structured_content["artifact"]["uri"]
                    assert h3_call.structured_content["artifact"]["kind"] == "h3_view"
                    assert h3_call.structured_content["top_cells"] is not None

                    # 5. enrich_points 2-step chain runs offline with blocked sockets without leaking markers
                    pop_call = await client.call_tool(
                        "enrich_points",
                        {
                            "points": uri,
                            "metrics": ["population_in_radius"],
                            "radius_m": 1000,
                        },
                    )
                    assert not pop_call.is_error
                    pop_uri = pop_call.structured_content["artifact"]["uri"]
                    bld_call = await client.call_tool(
                        "enrich_points",
                        {
                            "points": pop_uri,
                            "metrics": ["nearest_building"],
                        },
                    )
                    assert not bld_call.is_error
                    bld_uri = bld_call.structured_content["artifact"]["uri"]
                    for marker in PRIVATE_MARKERS:
                        assert marker not in pop_call.content[0].text
                        assert marker not in bld_call.content[0].text

                    # 5b. analyze_road_network runs offline with blocked sockets and no osmnx/osmium
                    clinics_insp = await client.call_tool(
                        "inspect_dataset", {"file_name": "clinics.csv"}
                    )
                    assert not clinics_insp.is_error
                    clinics_uri = clinics_insp.structured_content["artifact"]["uri"]
                    road_call = await client.call_tool(
                        "analyze_road_network",
                        {
                            "origins": uri,
                            "targets": clinics_uri,
                            "minimise": "travel_time",
                            "nearest_k": 1,
                        },
                    )
                    assert not road_call.is_error
                    routes_uri = road_call.structured_content["routes"]["uri"]
                    net_uri = road_call.structured_content["network"]["uri"]
                    for marker in PRIVATE_MARKERS:
                        if marker.isdigit():
                            assert not re.search(
                                rf"(?<![\d.]){re.escape(marker)}(?!\d)",
                                road_call.content[0].text,
                            )
                        else:
                            assert marker not in road_call.content[0].text

                    # 5c. evaluate_rf_link runs offline with blocked sockets
                    rf_call = await client.call_tool(
                        "evaluate_rf_link",
                        {
                            "tx_lat": -1.9658,
                            "tx_lon": 30.0392,
                            "rx_lat": -1.9500,
                            "rx_lon": 30.0600,
                            "tx_height_m": 20.0,
                            "rx_height_m": 15.0,
                            "frequency_mhz": 5800.0,
                            "tx_power_dbm": 23.0,
                            "tx_gain_dbi": 25.0,
                            "rx_gain_dbi": 25.0,
                            "rx_sensitivity_dbm": -80.0,
                            "propagation_model": "itu_p526",
                            "polarization": "V",
                        },
                    )
                    assert not rf_call.is_error
                    rf_uri = rf_call.structured_content["profile"]["uri"]
                    assert rf_call.structured_content["line_of_sight"] is True

                    # 6. resources/list & resources/read have cacheScope="private" and summary only
                    res_list = await client.list_resources()
                    assert res_list.cache_scope == "private"
                    assert set(str(r.uri) for r in res_list.resources) == {
                        uri,
                        clinics_uri,
                        h3_uri,
                        pop_uri,
                        bld_uri,
                        routes_uri,
                        net_uri,
                        rf_uri,
                    }

                    res_read = await client.read_resource(bld_uri)
                    assert res_read.cache_scope == "private"
                    assert res_read.contents[0].mime_type == "application/json"
                    assert json.loads(res_read.contents[0].text) == bld_call.structured_content["artifact"]
                    assert "MARKER_NAME_" not in res_read.contents[0].text

                    # 7. Unknown resource URI returns protocol resource-not-found error
                    with pytest.raises(MCPError) as exc_info:
                        await client.read_resource("gigaspatial://artifacts/0000000000000000")
                    assert exc_info.value.code == types.INVALID_PARAMS

                    # 8. Domain tool error returns isError=True cleanly
                    bad = await client.call_tool("inspect_dataset", {"file_name": "../escape.csv"})
                    assert bad.is_error is True
                    assert "invalid_file:" in bad.content[0].text

    anyio.run(_run)


def test_subprocess_fd1_protection_keeps_protocol_clean_under_stdout_noise(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_sample_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws_dir = tmp_path / "ws"
    (ws_dir / "inputs").mkdir(parents=True)
    write_private_marker_csv(ws_dir / "inputs" / "schools.csv")

    # Inject both import-time fd 1 noise (when geopandas/pyogrio loads) and
    # tool-execution fd 1 + print() noise to verify framing stays intact.
    noise_hook = """\
import builtins as _builtins
import os as _os

_orig_import = _builtins.__import__
_geopandas_noisy = False

def _noisy_import(name, *args, **kwargs):
    global _geopandas_noisy
    mod = _orig_import(name, *args, **kwargs)
    if not _geopandas_noisy and (name == "geopandas" or name.startswith("geopandas.")):
        _geopandas_noisy = True
        _os.write(1, b"NOISY_IMPORT_TIME_GDAL_FD1\\n")
    return mod

_builtins.__import__ = _noisy_import

import pandas as _pd

_orig_read_csv = _pd.read_csv

def _noisy_read_csv(*args, **kwargs):
    _os.write(1, b"NOISY_GDAL_FD1_OUTPUT\\n")
    print("NOISY_PYTHON_STDOUT_OUTPUT", flush=True)
    return _orig_read_csv(*args, **kwargs)

_pd.read_csv = _noisy_read_csv
"""
    site_dir = _write_sitecustomize(tmp_path / "site_noise", extra_code=noise_hook)
    errlog_path = tmp_path / "server_noise.stderr.log"

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "gigaspatial.mcp",
            "--workspace",
            str(ws_dir),
            "--data-dir",
            str(data_dir),
        ],
        env=_subprocess_env(site_dir),
    )

    async def _run() -> None:
        with errlog_path.open("w", encoding="utf-8") as errlog:
            async with stdio_client(server_params, errlog=errlog) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as client:
                    await client.initialize()
                    insp = await client.call_tool("inspect_dataset", {"file_name": "schools.csv"})
                    assert not insp.is_error
                    uri = insp.structured_content["artifact"]["uri"]

                    # Subsequent RPCs stay readable and valid
                    read_res = await client.read_resource(uri)
                    assert json.loads(read_res.contents[0].text)["uri"] == uri

    anyio.run(_run)

    stderr_text = errlog_path.read_text(encoding="utf-8")
    assert "NOISY_IMPORT_TIME_GDAL_FD1" in stderr_text
    assert "NOISY_GDAL_FD1_OUTPUT" in stderr_text
    assert "NOISY_PYTHON_STDOUT_OUTPUT" in stderr_text
