"""Deterministic artifact IDs, URI resolution, and atomic artifact storage.

``gigaspatial://artifacts/<id>`` URI resolution goes through the
``ArtifactStore`` protocol rather than local filesystem paths so remote
``DataStore`` backends can implement the same interface cleanly.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, Sequence, Union, runtime_checkable

import geopandas as gpd
import pandas as pd
from pydantic import ValidationError

from gigaspatial.core.io.data_store import DataStore
from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.core.io.readers import read_dataset
from gigaspatial.core.io.writers import write_dataset
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.models import ARTIFACT_URI_PATTERN, ArtifactSummary, Model, StepRecord
from gigaspatial.mcp.paths import validate_relative_path

ARTIFACT_URI_PREFIX = "gigaspatial://artifacts/"
_ARTIFACT_URI_RE = re.compile(ARTIFACT_URI_PATTERN)
_ARTIFACT_ID_RE = re.compile(r"^[0-9a-f]{16}$")

SUMMARY_FILENAME = "summary.json"
RESULT_FILENAME = "result.json"
STEP_FILENAME = "step.json"
SCRIPT_FILENAME = "script.py"
DATA_PARQUET_FILENAME = "data.parquet"


def is_artifact_uri(value: str) -> bool:
    """Return True if ``value`` starts with the artifact URI prefix."""
    return isinstance(value, str) and value.startswith(ARTIFACT_URI_PREFIX)


def parse_artifact_uri(uri: str) -> str:
    """Parse an artifact ``gigaspatial://artifacts/<16-hex>`` URI and return its ID."""
    if not isinstance(uri, str) or not _ARTIFACT_URI_RE.match(uri):
        raise McpToolError(
            "unknown_dataset",
            "Artifact URI is invalid or unknown",
            "Pass a valid gigaspatial://artifacts/<id> URI returned by an earlier tool call.",
        )
    return uri[len(ARTIFACT_URI_PREFIX) :]


def format_artifact_uri(artifact_id: str) -> str:
    """Format a 16-character lowercase hex artifact ID into its URI."""
    if not isinstance(artifact_id, str) or not _ARTIFACT_ID_RE.match(artifact_id):
        raise McpToolError(
            "invalid_argument",
            "Artifact ID must be 16 lowercase hexadecimal characters",
            "Compute artifact IDs with compute_artifact_id().",
        )
    return f"{ARTIFACT_URI_PREFIX}{artifact_id}"


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize ``obj`` to deterministic UTF-8 JSON bytes."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def compute_artifact_id(step: StepRecord) -> str:
    """Compute the deterministic 16-hex SHA-256 artifact ID over ``step.json``."""
    digest = hashlib.sha256(canonical_json_bytes(step.to_canonical_dict())).hexdigest()
    return digest[:16]


def compute_artifact_uri(step: StepRecord) -> str:
    """Compute the deterministic artifact URI from ``step``."""
    return format_artifact_uri(compute_artifact_id(step))


@runtime_checkable
class ArtifactStore(Protocol):
    """Backend-agnostic protocol for resolving and storing artifact URIs."""

    def exists(self, uri: str) -> bool: ...

    def read_summary(self, uri: str) -> ArtifactSummary: ...

    def read_result(self, uri: str) -> Optional[dict[str, Any]]: ...

    def read_step(self, uri: str) -> StepRecord: ...

    def read_table(self, uri: str) -> Union[pd.DataFrame, gpd.GeoDataFrame]: ...

    def read_script(self, uri: str) -> Optional[str]: ...

    def list_summaries(self) -> list[ArtifactSummary]: ...

    def save_table_artifact(
        self,
        *,
        step: StepRecord,
        df: Union[pd.DataFrame, gpd.GeoDataFrame],
        summary: ArtifactSummary,
        result: Optional[Union[Model, dict[str, Any]]] = None,
        script: Optional[str] = None,
    ) -> ArtifactSummary: ...

    def save_directory_artifact(
        self,
        *,
        step: StepRecord,
        write_data: Callable[[DataStore, str], None],
        summary: ArtifactSummary,
        result: Optional[Union[Model, dict[str, Any]]] = None,
        script: Optional[str] = None,
        data_subdir: str = "network",
    ) -> ArtifactSummary: ...


def is_derived_private(
    store: ArtifactStore,
    derived_from: Sequence[str],
    *,
    explicit_private: bool = False,
) -> bool:
    """Return True if ``explicit_private`` or any ancestor artifact in ``derived_from`` is private."""
    if explicit_private:
        return True

    visited: set[str] = set()
    stack = [ref for ref in derived_from if is_artifact_uri(ref)]
    while stack:
        uri = stack.pop()
        if uri in visited:
            continue
        visited.add(uri)
        summary = store.read_summary(uri)
        if summary.private:
            return True
        for parent in summary.derived_from:
            if is_artifact_uri(parent) and parent not in visited:
                stack.append(parent)
    return False


def walk_lineage_records(
    store: ArtifactStore,
    root_uris: Sequence[str],
) -> list[tuple[str, StepRecord, ArtifactSummary]]:
    """Return ``(uri, step, summary)`` along ``root_uris`` in post-order (ancestors first)."""
    visited: set[str] = set()
    ordered: list[tuple[str, StepRecord, ArtifactSummary]] = []

    def _visit(current_uri: str) -> None:
        if current_uri in visited:
            return
        visited.add(current_uri)
        summary = store.read_summary(current_uri)
        step = store.read_step(current_uri)
        for parent in summary.derived_from:
            if is_artifact_uri(parent):
                _visit(parent)
        ordered.append((current_uri, step, summary))

    for root in root_uris:
        if is_artifact_uri(root):
            _visit(root)
    return ordered


def walk_lineage_steps(store: ArtifactStore, uri: str) -> list[StepRecord]:
    """Return ``StepRecord`` objects along ``uri``'s ``derived_from`` chain (ancestors first)."""
    return [step for _, step, _ in walk_lineage_records(store, [uri])]


def collect_added_columns(store: ArtifactStore, uri: str) -> set[str]:
    """Collect all columns added by tools along ``uri``'s ``derived_from`` chain."""
    added: set[str] = set()
    for step in walk_lineage_steps(store, uri):
        if step.added_columns:
            added.update(step.added_columns)
    return added


def collect_column_name_map(store: ArtifactStore, uri: str) -> dict[str, str]:
    """Collect sanitized display-name to real-column-name mappings along ``uri``'s chain."""
    mapping: dict[str, str] = {}
    for step in walk_lineage_steps(store, uri):
        if step.column_name_map:
            mapping.update(step.column_name_map)
    return mapping


def _json_text(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def _normalize_result_payload(result: Union[Model, dict[str, Any]]) -> dict[str, Any]:
    if isinstance(result, Model):
        return result.model_dump(mode="json")
    return dict(result)


class LocalArtifactStore:
    """Atomic filesystem artifact store confined to ``workspace_store`` under ``artifacts/``."""

    def __init__(self, workspace_store: LocalDataStore) -> None:
        self.workspace_store: LocalDataStore = workspace_store
        base = workspace_store.base_path.resolve()
        artifacts_dir = (base / "artifacts").resolve()
        if not artifacts_dir.is_relative_to(base):
            raise McpToolError(
                "invalid_file",
                "Artifacts directory resolves outside the workspace",
                "Use a regular 'artifacts' folder inside the workspace.",
            )
        self._artifacts_dir: Path = artifacts_dir

    def _rel(self, artifact_id: str, filename: str) -> str:
        return f"artifacts/{artifact_id}/{filename}"

    def _safe_is_file(self, rel: str) -> bool:
        try:
            return self.workspace_store.is_file(rel)
        except (ValueError, OSError) as err:
            raise McpToolError(
                "invalid_file",
                "Artifact file resolves outside the workspace or cannot be accessed",
                "Verify the workspace artifacts folder contains no escaping symlinks.",
            ) from err

    def _safe_read_text(self, rel: str, label: str) -> str:
        try:
            content = self.workspace_store.read_file(rel, encoding="utf-8")
            return str(content)
        except (ValueError, OSError) as err:
            raise McpToolError(
                "invalid_file",
                f"Artifact file '{label}' could not be read safely",
                "Verify the artifact folder is intact and stays inside the workspace.",
            ) from err

    def exists(self, uri: str) -> bool:
        artifact_id = parse_artifact_uri(uri)
        return self._safe_is_file(self._rel(artifact_id, SUMMARY_FILENAME))

    def _read_json(
        self,
        uri: str,
        filename: str,
        *,
        required: bool = True,
    ) -> Optional[dict[str, Any]]:
        artifact_id = parse_artifact_uri(uri)
        rel = self._rel(artifact_id, filename)
        if not self._safe_is_file(rel):
            if required:
                raise McpToolError(
                    "unknown_dataset",
                    "No artifact with that URI exists in the workspace",
                    "Pass an artifact URI returned by an earlier tool call.",
                )
            return None
        raw = self._safe_read_text(rel, filename)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as err:
            raise McpToolError(
                "invalid_file",
                f"Artifact metadata '{filename}' is not valid JSON",
                "The artifact folder may be corrupted.",
            ) from err
        if not isinstance(parsed, dict):
            raise McpToolError(
                "invalid_file",
                f"Artifact metadata '{filename}' is not a JSON object",
                "The artifact folder may be corrupted.",
            )
        return parsed

    def read_summary(self, uri: str) -> ArtifactSummary:
        data = self._read_json(uri, SUMMARY_FILENAME, required=True)
        try:
            return ArtifactSummary.model_validate(data)
        except ValidationError as err:
            raise McpToolError(
                "invalid_file",
                "Stored artifact summary failed validation",
                "The artifact metadata may be incompatible or corrupted.",
            ) from err

    def read_result(self, uri: str) -> Optional[dict[str, Any]]:
        self.read_summary(uri)
        return self._read_json(uri, RESULT_FILENAME, required=False)

    def read_step(self, uri: str) -> StepRecord:
        data = self._read_json(uri, STEP_FILENAME, required=True)
        try:
            return StepRecord.model_validate(data)
        except ValidationError as err:
            raise McpToolError(
                "invalid_file",
                "Stored artifact step metadata failed validation",
                "The artifact metadata may be incompatible or corrupted.",
            ) from err

    def read_table(self, uri: str) -> Union[pd.DataFrame, gpd.GeoDataFrame]:
        summary = self.read_summary(uri)
        if summary.media_type != "application/vnd.apache.parquet":
            raise McpToolError(
                "invalid_argument",
                f"Artifact has kind '{summary.kind}' and is not a Parquet table",
                "Pass a table, points, zones, h3_view, or profile artifact URI.",
            )
        artifact_id = parse_artifact_uri(uri)
        rel = self._rel(artifact_id, DATA_PARQUET_FILENAME)
        if not self._safe_is_file(rel):
            raise McpToolError(
                "invalid_file",
                "Artifact data file is missing",
                "Re-run the tool that produced this artifact.",
            )
        try:
            return read_dataset(rel, data_store=self.workspace_store, validate_crs=False)
        except Exception as err:
            raise McpToolError(
                "invalid_file",
                "Could not read artifact Parquet data",
                "Verify the artifact file is intact.",
            ) from err

    def read_script(self, uri: str) -> Optional[str]:
        self.read_summary(uri)
        artifact_id = parse_artifact_uri(uri)
        rel = self._rel(artifact_id, SCRIPT_FILENAME)
        if not self._safe_is_file(rel):
            return None
        return self._safe_read_text(rel, SCRIPT_FILENAME)

    def list_summaries(self) -> list[ArtifactSummary]:
        """List completed artifacts ordered newest first, ignoring ``.tmp-*`` folders."""
        if not self._artifacts_dir.is_dir():
            return []

        entries: list[tuple[int, str, ArtifactSummary]] = []
        for child in self._artifacts_dir.iterdir():
            name = child.name
            if name.startswith(".tmp-") or not _ARTIFACT_ID_RE.match(name):
                continue
            resolved_child = child.resolve()
            if not resolved_child.is_relative_to(self._artifacts_dir) or not resolved_child.is_dir():
                continue
            summary_path = child / SUMMARY_FILENAME
            if not os.path.lexists(summary_path):
                continue
            if not summary_path.resolve().is_relative_to(self._artifacts_dir):
                raise McpToolError(
                    "invalid_file",
                    "Artifact summary resolves outside the workspace",
                    "Remove escaping symlinks from the workspace artifacts folder.",
                )
            if not summary_path.is_file():
                continue
            uri = format_artifact_uri(name)
            summary = self.read_summary(uri)
            mtime_ns = summary_path.stat().st_mtime_ns
            entries.append((mtime_ns, name, summary))

        entries.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in entries]

    def _publish_atomically(
        self,
        *,
        step: StepRecord,
        summary: ArtifactSummary,
        expected_data_path: str,
        write_payload: Callable[[LocalDataStore], None],
        result: Optional[Union[Model, dict[str, Any]]] = None,
        script: Optional[str] = None,
    ) -> ArtifactSummary:
        artifact_id = compute_artifact_id(step)
        expected_uri = format_artifact_uri(artifact_id)
        if summary.uri != expected_uri:
            raise McpToolError(
                "invalid_argument",
                "Artifact summary URI does not match the deterministic step ID",
                "Build the summary using compute_artifact_uri(step).",
            )
        data_rel = validate_relative_path(summary.data_path).as_posix()
        if data_rel != expected_data_path:
            raise McpToolError(
                "invalid_argument",
                f"Artifact summary data_path must be '{expected_data_path}'",
                f"Set data_path to '{expected_data_path}'.",
            )
        expected_script_path = (
            f"artifacts/{artifact_id}/{SCRIPT_FILENAME}" if script is not None else None
        )
        if summary.script_path != expected_script_path:
            raise McpToolError(
                "invalid_argument",
                "Artifact summary script_path does not match whether script.py was provided",
                "Set script_path to artifacts/<id>/script.py when saving a script, or null otherwise.",
            )

        if self.exists(expected_uri):
            return self.read_summary(expected_uri)

        try:
            self.workspace_store.mkdir("artifacts", exist_ok=True)
            stage_dir = self._artifacts_dir / f".tmp-{secrets.token_hex(8)}"
            target_dir = self._artifacts_dir / artifact_id
            stage_dir.mkdir(parents=False, exist_ok=False)
        except (ValueError, OSError) as err:
            raise McpToolError(
                "invalid_file",
                "Could not prepare staging folder inside workspace artifacts",
                "Check workspace permissions and ensure no escaping symlinks exist.",
            ) from err

        try:
            stage_store = LocalDataStore(base_path=stage_dir)
            write_payload(stage_store)
            stage_store.write_file(
                STEP_FILENAME,
                _json_text(step.to_canonical_dict()),
                encoding="utf-8",
            )
            if result is not None:
                stage_store.write_file(
                    RESULT_FILENAME,
                    _json_text(_normalize_result_payload(result)),
                    encoding="utf-8",
                )
            if script is not None:
                stage_store.write_file(SCRIPT_FILENAME, script, encoding="utf-8")
            # Write summary.json last inside the stage folder before atomic rename.
            stage_store.write_file(
                SUMMARY_FILENAME,
                _json_text(summary.model_dump(mode="json")),
                encoding="utf-8",
            )
            try:
                os.rename(stage_dir, target_dir)
            except OSError as err:
                if target_dir.is_dir() and (target_dir / SUMMARY_FILENAME).is_file():
                    shutil.rmtree(stage_dir, ignore_errors=True)
                    return self.read_summary(expected_uri)
                raise McpToolError(
                    "invalid_file",
                    "Could not finalize artifact folder in workspace",
                    "Verify the workspace artifacts directory is writable.",
                ) from err
        except BaseException:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

        return summary

    def save_table_artifact(
        self,
        *,
        step: StepRecord,
        df: Union[pd.DataFrame, gpd.GeoDataFrame],
        summary: ArtifactSummary,
        result: Optional[Union[Model, dict[str, Any]]] = None,
        script: Optional[str] = None,
    ) -> ArtifactSummary:
        """Atomically save a Parquet table artifact and its metadata."""
        if summary.media_type != "application/vnd.apache.parquet":
            raise McpToolError(
                "invalid_argument",
                "Table artifacts must use media_type 'application/vnd.apache.parquet'",
                "Set media_type='application/vnd.apache.parquet' on ArtifactSummary.",
            )

        artifact_id = compute_artifact_id(step)

        def _write(stage_store: LocalDataStore) -> None:
            write_dataset(df, data_store=stage_store, path=DATA_PARQUET_FILENAME)

        return self._publish_atomically(
            step=step,
            summary=summary,
            expected_data_path=f"artifacts/{artifact_id}/{DATA_PARQUET_FILENAME}",
            write_payload=_write,
            result=result,
            script=script,
        )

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
        """Atomically save a directory-backed artifact (such as a saved SpatialNetwork)."""
        if summary.media_type != "inode/directory":
            raise McpToolError(
                "invalid_argument",
                "Directory artifacts must use media_type 'inode/directory'",
                "Set media_type='inode/directory' on ArtifactSummary.",
            )

        subdir_rel = validate_relative_path(data_subdir).as_posix()
        artifact_id = compute_artifact_id(step)

        def _write(stage_store: LocalDataStore) -> None:
            stage_store.mkdir(subdir_rel, exist_ok=True)
            write_data(stage_store, subdir_rel)

        return self._publish_atomically(
            step=step,
            summary=summary,
            expected_data_path=f"artifacts/{artifact_id}/{subdir_rel}",
            write_payload=_write,
            result=result,
            script=script,
        )
