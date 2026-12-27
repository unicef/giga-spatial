"""Tests for deterministic artifact IDs, URI resolution, atomic writes, and lineage."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional, Union

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon

from gigaspatial.core.io.data_store import DataStore
from gigaspatial.mcp.artifacts import (
    ArtifactStore,
    canonical_json_bytes,
    collect_added_columns,
    collect_column_name_map,
    compute_artifact_id,
    compute_artifact_uri,
    format_artifact_uri,
    is_artifact_uri,
    is_derived_private,
    parse_artifact_uri,
    walk_lineage_steps,
)
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.manifest import check_points_coverage
from gigaspatial.mcp.models import ArtifactSummary, InspectResult, Model, StepRecord
from gigaspatial.mcp.paths import hash_path_in_store
from gigaspatial.mcp.summaries import build_artifact_summary
from gigaspatial.mcp.workspace import Workspace
from tests.mcp.conftest import write_coverage_geojson, write_manifest_json


def test_artifact_uri_parsing_and_formatting():
    aid = "0123456789abcdef"
    uri = format_artifact_uri(aid)
    assert uri == "gigaspatial://artifacts/0123456789abcdef"
    assert is_artifact_uri(uri) is True
    assert is_artifact_uri("worldpop-rwa-2025-100m") is False
    assert parse_artifact_uri(uri) == aid

    for bad in (
        "gigaspatial://artifacts/../../etc/passwd",
        "gigaspatial://artifacts/0123456789ABCDEF",  # uppercase hex
        "gigaspatial://artifacts/0123",  # too short
        "gigaspatial://artifacts/0123456789abcdef0",  # too long
        "file:///tmp/artifact",
        "not-a-uri",
    ):
        with pytest.raises(McpToolError) as exc_info:
            parse_artifact_uri(bad)
        assert exc_info.value.code == "unknown_dataset"
        assert "/etc/passwd" not in str(exc_info.value)


def test_deterministic_artifact_id_canonical_json_and_sensitivity():
    step_a = StepRecord(
        tool="enrich_points",
        arguments={"radius_m": 1000, "metrics": ["population_in_radius"]},
        inputs={"dataset": "b" * 64, "points": "0123456789abcdef"},
        library_version="0.15.0",
    )
    step_b = StepRecord(
        tool="enrich_points",
        arguments={"metrics": ["population_in_radius"], "radius_m": 1000},
        inputs={"points": "0123456789abcdef", "dataset": "b" * 64},
        library_version="0.15.0",
    )
    id_a = compute_artifact_id(step_a)
    id_b = compute_artifact_id(step_b)
    assert len(id_a) == 16
    assert id_a == id_b

    # Empty optional containers omit cleanly and match None
    step_empty_opts = step_a.model_copy(update={"column_name_map": {}, "added_columns": []})
    assert compute_artifact_id(step_empty_opts) == id_a

    # Changing tool, arguments, inputs, library_version, or output_role changes the ID
    variants = [
        step_a.model_copy(update={"tool": "build_h3_view"}),
        step_a.model_copy(
            update={"arguments": {"radius_m": 2000, "metrics": ["population_in_radius"]}}
        ),
        step_a.model_copy(
            update={"inputs": {"dataset": "c" * 64, "points": "0123456789abcdef"}}
        ),
        step_a.model_copy(update={"library_version": "0.16.0"}),
        step_a.model_copy(update={"output_role": "routes"}),
        step_a.model_copy(update={"output_role": "network"}),
    ]
    ids = [compute_artifact_id(v) for v in variants]
    assert len(set([id_a, *ids])) == len(variants) + 1


def test_local_artifact_store_atomic_write_step_hash_and_immutability(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    store = ws.artifacts

    gdf = gpd.GeoDataFrame(
        {"district": ["Gasabo"] * 6, "students": [10, 20, 30, 40, 50, 60]},
        geometry=[Point(30.05 + i * 0.01, -1.95) for i in range(6)],
        crs="EPSG:4326",
    )
    step = StepRecord(
        tool="inspect_dataset",
        arguments={"file_name": "schools.csv"},
        inputs={"file": "a" * 64},
        library_version="0.15.0",
    )
    aid = compute_artifact_id(step)
    uri = compute_artifact_uri(step)
    built = build_artifact_summary(
        gdf,
        uri=uri,
        kind="points",
        title="Schools",
        private=True,
        data_path=f"artifacts/{aid}/data.parquet",
        script_path=f"artifacts/{aid}/script.py",
    )
    result = InspectResult(artifact=built.summary)

    saved = store.save_table_artifact(
        step=step,
        df=gdf,
        summary=built.summary,
        result=result,
        script="# reproducible script\n",
    )
    assert saved == built.summary
    assert store.exists(uri)
    assert store.read_summary(uri) == built.summary
    assert store.read_step(uri) == step
    assert store.read_result(uri) == result.model_dump(mode="json")
    assert store.read_script(uri) == "# reproducible script\n"

    # Invariant from spec.md: <id> equals SHA-256[:16] of canonical JSON of step.json on disk
    step_json_path = tmp_path / "ws" / "artifacts" / aid / "step.json"
    on_disk_step = json.loads(step_json_path.read_text(encoding="utf-8"))
    disk_digest = hashlib.sha256(canonical_json_bytes(on_disk_step)).hexdigest()[:16]
    assert disk_digest == aid

    loaded_gdf = store.read_table(uri)
    assert isinstance(loaded_gdf, gpd.GeoDataFrame)
    assert len(loaded_gdf) == 6
    assert list(loaded_gdf["students"]) == [10, 20, 30, 40, 50, 60]

    # No leftover .tmp-* directories
    artifacts_root = tmp_path / "ws" / "artifacts"
    assert [p.name for p in artifacts_root.iterdir()] == [aid]

    # Re-saving same artifact does not modify existing files (immutability / cache hit)
    summary_file = artifacts_root / aid / "summary.json"
    orig_bytes = summary_file.read_bytes()
    orig_inode = summary_file.stat().st_ino
    again = store.save_table_artifact(
        step=step,
        df=gdf,
        summary=built.summary,
        result={"should_not_overwrite": True},
        script="# different script\n",
    )
    assert again == built.summary
    assert summary_file.stat().st_ino == orig_inode
    assert summary_file.read_bytes() == orig_bytes
    assert store.read_result(uri) == result.model_dump(mode="json")


def test_local_artifact_store_rejects_mismatched_paths_and_escaping_symlinks(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    store = ws.artifacts

    df = pd.DataFrame({"v": [1, 2, 3, 4, 5]})
    step = StepRecord(
        tool="inspect_dataset",
        arguments={"file_name": "t.csv"},
        inputs={"file": "1" * 64},
        library_version="0.15.0",
    )
    aid = compute_artifact_id(step)
    uri = compute_artifact_uri(step)

    # Wrong data_path is rejected
    bad_data_path = build_artifact_summary(
        df,
        uri=uri,
        kind="table",
        title="Bad data_path",
        private=False,
        data_path=f"artifacts/{aid}/wrong.parquet",
    ).summary
    with pytest.raises(McpToolError) as exc_info:
        store.save_table_artifact(step=step, df=df, summary=bad_data_path)
    assert exc_info.value.code == "invalid_argument"

    # script_path set without passing script is rejected
    bad_script_path = build_artifact_summary(
        df,
        uri=uri,
        kind="table",
        title="Bad script_path",
        private=False,
        data_path=f"artifacts/{aid}/data.parquet",
        script_path=f"artifacts/{aid}/script.py",
    ).summary
    with pytest.raises(McpToolError) as exc_info:
        store.save_table_artifact(step=step, df=df, summary=bad_script_path, script=None)
    assert exc_info.value.code == "invalid_argument"

    # Escaping symlink inside artifacts/<id>/summary.json raises McpToolError without leaking path
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    rogue_dir = tmp_path / "ws" / "artifacts" / aid
    rogue_dir.mkdir(parents=True)
    (rogue_dir / "summary.json").symlink_to(outside)

    with pytest.raises(McpToolError) as exc_info:
        store.exists(uri)
    assert exc_info.value.code == "invalid_file"
    assert str(tmp_path) not in str(exc_info.value)

    with pytest.raises(McpToolError) as exc_info:
        store.list_summaries()
    assert exc_info.value.code == "invalid_file"
    assert str(tmp_path) not in str(exc_info.value)


def test_atomic_write_failure_leaves_no_partial_artifact_or_tmp_dir(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    store = ws.artifacts

    step = StepRecord(
        tool="analyze_road_network",
        arguments={"minimise": "distance"},
        inputs={"roads": "d" * 64},
        library_version="0.15.0",
        output_role="network",
    )
    aid = compute_artifact_id(step)
    uri = compute_artifact_uri(step)
    summary = ArtifactSummary(
        uri=uri,
        kind="network",
        title="Road subnetwork",
        private=False,
        data_path=f"artifacts/{aid}/network",
        media_type="inode/directory",
        row_count=0,
        geometry_type="LineString",
        crs="EPSG:4326",
        columns=[],
    )

    def _failing_writer(stage_store: DataStore, subdir: str) -> None:
        stage_store.write_file(f"{subdir}/partial.txt", b"incomplete")
        raise RuntimeError("Simulated disk failure mid-write")

    with pytest.raises(RuntimeError, match="Simulated disk failure"):
        store.save_directory_artifact(
            step=step,
            write_data=_failing_writer,
            summary=summary,
        )

    assert not store.exists(uri)
    artifacts_root = tmp_path / "ws" / "artifacts"
    assert list(artifacts_root.iterdir()) == []


def test_directory_artifact_round_trip_and_newest_first_listing(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    store = ws.artifacts

    # Artifact 1: plain DataFrame (h3_view)
    df1 = pd.DataFrame({"zone_id": ["876ad8135ffffff"], "population": [1000.0]})
    step1 = StepRecord(
        tool="build_h3_view",
        arguments={"area": "rwa", "h3_resolution": 7, "metrics": ["population"]},
        inputs={"population": "1" * 64},
        library_version="0.15.0",
    )
    aid1 = compute_artifact_id(step1)
    uri1 = compute_artifact_uri(step1)
    s1 = build_artifact_summary(
        df1,
        uri=uri1,
        kind="h3_view",
        title="First",
        private=False,
        data_path=f"artifacts/{aid1}/data.parquet",
    ).summary
    store.save_table_artifact(step=step1, df=df1, summary=s1)

    # Set explicit older mtime on artifact 1 so ordering is deterministic without sleeping
    old_time = time.time() - 60
    os.utime(tmp_path / "ws" / "artifacts" / aid1 / "summary.json", (old_time, old_time))

    # Artifact 2: directory artifact (network/)
    step2 = StepRecord(
        tool="analyze_road_network",
        arguments={"minimise": "distance"},
        inputs={"roads": "2" * 64},
        library_version="0.15.0",
        output_role="network",
    )
    aid2 = compute_artifact_id(step2)
    uri2 = compute_artifact_uri(step2)
    s2 = ArtifactSummary(
        uri=uri2,
        kind="network",
        title="Second",
        private=False,
        data_path=f"artifacts/{aid2}/network",
        media_type="inode/directory",
        row_count=2,
        geometry_type="LineString",
        crs="EPSG:4326",
        columns=[],
    )

    def _write_network(stage_store: DataStore, subdir: str) -> None:
        stage_store.write_file(f"{subdir}/edges.parquet", b"edge-bytes")

    store.save_directory_artifact(step=step2, write_data=_write_network, summary=s2)

    # Plant an ignored .tmp-stale dir to verify list_summaries ignores staging folders
    (tmp_path / "ws" / "artifacts" / ".tmp-ignored").mkdir()

    listed = store.list_summaries()
    assert [item.uri for item in listed] == [uri2, uri1]

    # Plain DataFrame table reads back cleanly
    loaded_df1 = store.read_table(uri1)
    assert list(loaded_df1.columns) == ["zone_id", "population"]
    assert store.read_result(uri2) is None

    # Reading a directory artifact as a table raises invalid_argument
    with pytest.raises(McpToolError) as exc_info:
        store.read_table(uri2)
    assert exc_info.value.code == "invalid_argument"


def test_derived_from_chain_propagates_privacy_added_columns_and_name_map(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    store = ws.artifacts

    long_col = "c_" + "x" * 70
    df0 = pd.DataFrame({long_col: [1, 2, 3, 4, 5, 6]})
    step0 = StepRecord(
        tool="inspect_dataset",
        arguments={"file_name": "schools.csv"},
        inputs={"file": "f" * 64},
        library_version="0.15.0",
        column_name_map={"column_1": long_col},
    )
    uri0 = compute_artifact_uri(step0)
    aid0 = compute_artifact_id(step0)
    built0 = build_artifact_summary(
        df0,
        uri=uri0,
        kind="points",
        title="Raw schools",
        private=True,
        data_path=f"artifacts/{aid0}/data.parquet",
    )
    assert built0.column_name_map == {"column_1": long_col}
    store.save_table_artifact(step=step0, df=df0, summary=built0.summary)

    # Verify step.json hash invariant holds even with column_name_map set
    on_disk_0 = json.loads(
        (tmp_path / "ws" / "artifacts" / aid0 / "step.json").read_text(encoding="utf-8")
    )
    assert hashlib.sha256(canonical_json_bytes(on_disk_0)).hexdigest()[:16] == aid0

    # Step 1 derives from step 0 + public catalog dataset -> MUST inherit private=True
    derived_1 = [uri0, "worldpop-rwa-2025-100m"]
    assert is_derived_private(store, derived_1) is True
    assert is_derived_private(store, ["worldpop-rwa-2025-100m"]) is False

    df1 = df0.assign(population_1000m=[100, 200, 300, 400, 500, 600])
    step1 = StepRecord(
        tool="enrich_points",
        arguments={"points": uri0, "metrics": ["population_in_radius"], "radius_m": 1000},
        inputs={"points": aid0, "population": "e" * 64},
        library_version="0.15.0",
        added_columns=["population_1000m"],
    )
    uri1 = compute_artifact_uri(step1)
    aid1 = compute_artifact_id(step1)
    built1 = build_artifact_summary(
        df1,
        uri=uri1,
        kind="points",
        title="Enriched schools",
        private=is_derived_private(store, derived_1),
        data_path=f"artifacts/{aid1}/data.parquet",
        derived_from=derived_1,
    )
    store.save_table_artifact(step=step1, df=df1, summary=built1.summary)

    # Step 2 derives from step 1 -> inherits privacy, added columns, and column_name_map
    assert is_derived_private(store, [uri1]) is True
    lineage = walk_lineage_steps(store, uri1)
    assert [s.tool for s in lineage] == ["inspect_dataset", "enrich_points"]
    assert collect_added_columns(store, uri1) == {"population_1000m"}
    assert collect_column_name_map(store, uri1) == {"column_1": long_col}


def test_out_of_coverage_refusal_writes_no_artifact(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    """Refusal check before computation leaves the artifacts folder untouched."""
    ws = Workspace(tmp_path / "ws")
    data_dir = tmp_path / "ws" / "data"
    pop_file = data_dir / "pop.tif"
    pop_file.parent.mkdir(parents=True)
    pop_file.write_bytes(b"fake-tif")
    write_coverage_geojson(data_dir / "cov.geojson", l_shaped_coverage_polygon)
    pop_sha = hash_path_in_store(ws.data_store, "pop.tif")
    write_manifest_json(
        data_dir,
        [
            {
                "dataset_id": "worldpop-rwa",
                "kind": "population",
                "title": "WorldPop",
                "licence": "CC-BY-4.0",
                "attribution": "WorldPop",
                "source_url": "https://example.org",
                "path": "pop.tif",
                "sha256": pop_sha,
                "crs": "EPSG:4326",
                "unit": "people",
                "coverage_path": "cov.geojson",
                "coverage_label": "Rwanda",
            }
        ],
    )
    manifest = ws.load_manifest()
    pop = manifest.get("worldpop-rwa")

    outside_pts = gpd.GeoDataFrame(
        {"val": [1]},
        geometry=[Point(30.3, -1.7)],  # inside bbox, outside L-polygon
        crs="EPSG:4326",
    )

    with pytest.raises(McpToolError) as exc_info:
        check_points_coverage(outside_pts, pop)
    assert exc_info.value.code == "out_of_coverage"
    assert ws.artifacts.list_summaries() == []
    assert list((tmp_path / "ws" / "artifacts").iterdir()) == []


def test_artifact_uri_resolution_is_decoupled_from_local_filesystem(tmp_path: Path):
    """A pure in-memory ArtifactStore adapter satisfies the protocol with zero local paths."""

    class InMemoryArtifactStore:
        def __init__(self) -> None:
            self._summaries: dict[str, ArtifactSummary] = {}
            self._steps: dict[str, StepRecord] = {}
            self._tables: dict[str, Union[pd.DataFrame, gpd.GeoDataFrame]] = {}
            self._results: dict[str, dict[str, Any]] = {}
            self._scripts: dict[str, str] = {}

        def exists(self, uri: str) -> bool:
            return parse_artifact_uri(uri) in self._summaries

        def read_summary(self, uri: str) -> ArtifactSummary:
            aid = parse_artifact_uri(uri)
            if aid not in self._summaries:
                raise McpToolError("unknown_dataset", "Unknown artifact")
            return self._summaries[aid]

        def read_result(self, uri: str) -> Optional[dict[str, Any]]:
            return self._results.get(parse_artifact_uri(uri))

        def read_step(self, uri: str) -> StepRecord:
            aid = parse_artifact_uri(uri)
            if aid not in self._steps:
                raise McpToolError("unknown_dataset", "Unknown artifact")
            return self._steps[aid]

        def read_table(self, uri: str) -> Union[pd.DataFrame, gpd.GeoDataFrame]:
            return self._tables[parse_artifact_uri(uri)]

        def read_script(self, uri: str) -> Optional[str]:
            return self._scripts.get(parse_artifact_uri(uri))

        def list_summaries(self) -> list[ArtifactSummary]:
            return list(reversed(self._summaries.values()))

        def save_table_artifact(
            self,
            *,
            step: StepRecord,
            df: Union[pd.DataFrame, gpd.GeoDataFrame],
            summary: ArtifactSummary,
            result: Optional[Union[Model, dict[str, Any]]] = None,
            script: Optional[str] = None,
        ) -> ArtifactSummary:
            aid = compute_artifact_id(step)
            self._summaries[aid] = summary
            self._steps[aid] = step
            self._tables[aid] = df
            if result is not None:
                self._results[aid] = (
                    result.model_dump(mode="json") if isinstance(result, Model) else dict(result)
                )
            if script is not None:
                self._scripts[aid] = script
            return summary

        def save_directory_artifact(
            self,
            *,
            step: StepRecord,
            write_data: Callable[[DataStore, str], None],
            summary: ArtifactSummary,
            result: Optional[Union[Model, dict[str, Any]]] = None,
            script: Optional[str] = None,
            data_subdir: str = "network",
        ) -> ArtifactSummary:
            aid = compute_artifact_id(step)
            self._summaries[aid] = summary
            self._steps[aid] = step
            return summary

    mem = InMemoryArtifactStore()
    assert isinstance(mem, ArtifactStore)

    ws = Workspace(tmp_path / "ws", artifact_store=mem)
    df = pd.DataFrame({"val": [1, 2, 3, 4, 5]})
    step = StepRecord(
        tool="inspect_dataset",
        arguments={"file_name": "a.csv"},
        inputs={"file": "a" * 64},
        library_version="0.15.0",
        added_columns=["col_x"],
    )
    uri = compute_artifact_uri(step)
    aid = compute_artifact_id(step)
    summary = build_artifact_summary(
        df,
        uri=uri,
        kind="table",
        title="In-memory",
        private=True,
        data_path=f"artifacts/{aid}/data.parquet",
    ).summary
    ws.artifacts.save_table_artifact(step=step, df=df, summary=summary)

    assert is_derived_private(ws.artifacts, [uri]) is True
    assert collect_added_columns(ws.artifacts, uri) == {"col_x"}
    # Nothing was written to local disk under artifacts/
    assert list((tmp_path / "ws" / "artifacts").iterdir()) == []
