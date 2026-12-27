"""Workspace facade tying together confined inputs, artifacts, and read-only data.

Every ``LocalDataStore`` created here passes an explicit ``base_path``.
Error messages never embed absolute filesystem paths.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.mcp.artifacts import ArtifactStore, LocalArtifactStore
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.manifest import DataManifestStore
from gigaspatial.mcp.paths import ValidatedInputFile, hash_input_file, validate_input_file

__all__ = ["Workspace", "validate_workspace_dir"]


def _check_workspace_subfolders(resolved: Path) -> None:
    """Verify existing ``inputs`` / ``artifacts`` subfolders stay inside ``resolved``."""
    for subdir in ("inputs", "artifacts"):
        candidate = resolved / subdir
        if not os.path.lexists(candidate):
            continue
        sub_resolved = candidate.resolve()
        if not sub_resolved.is_relative_to(resolved):
            raise McpToolError(
                "invalid_file",
                f"Workspace subfolder '{subdir}' resolves outside the workspace",
                f"Remove the symlink and use a regular '{subdir}' directory.",
            )
        if not sub_resolved.is_dir():
            raise McpToolError(
                "invalid_file",
                f"Workspace entry '{subdir}' is not a directory",
                f"Ensure '{subdir}' is a directory inside the workspace.",
            )


def validate_workspace_dir(
    workspace_path: Union[str, Path],
    *,
    create: bool = True,
) -> Path:
    """Validate and optionally initialize a workspace folder.

    Refuses a filesystem root, the user's home directory, or the root of a git
    repository because those directories often hold credentials. Also refuses
    existing ``inputs`` or ``artifacts`` symlinks that point outside the
    workspace regardless of ``create``.
    """
    resolved = Path(workspace_path).expanduser().resolve()

    if resolved == resolved.parent:
        raise McpToolError(
            "invalid_file",
            "A filesystem root cannot be used as a workspace",
            "Choose a dedicated empty or project-specific workspace folder.",
        )

    home_resolved = Path.home().resolve()
    if resolved == home_resolved:
        raise McpToolError(
            "invalid_file",
            "A home directory cannot be used as a workspace",
            "Choose a dedicated subfolder as the workspace.",
        )

    if os.path.lexists(resolved / ".git"):
        raise McpToolError(
            "invalid_file",
            "The root of a git repository cannot be used as a workspace",
            "Choose a dedicated workspace folder outside the repository root.",
        )

    if resolved.exists() and not resolved.is_dir():
        raise McpToolError(
            "invalid_file",
            "Workspace path points to an existing file, not a directory",
            "Provide a directory path for the workspace.",
        )

    _check_workspace_subfolders(resolved)

    if create:
        resolved.mkdir(parents=True, exist_ok=True)
        ws_store = LocalDataStore(base_path=resolved)
        for subdir in ("inputs", "artifacts"):
            ws_store.mkdir(subdir, exist_ok=True)

    return resolved


class Workspace:
    """Confined workspace holding user inputs, artifacts, and a read-only data store.

    Always instantiates every ``LocalDataStore`` with an explicit ``base_path``.
    Never creates or writes into ``data_dir``.
    """

    def __init__(
        self,
        workspace_dir: Union[str, Path],
        *,
        data_dir: Optional[Union[str, Path]] = None,
        create: bool = True,
        artifact_store: Optional[ArtifactStore] = None,
    ) -> None:
        self.root: Path = validate_workspace_dir(workspace_dir, create=create)
        self.data_dir: Path = (
            Path(data_dir).expanduser().resolve()
            if data_dir is not None
            else (self.root / "data").resolve()
        )
        self.workspace_store: LocalDataStore = LocalDataStore(base_path=self.root)
        self.inputs_store: LocalDataStore = LocalDataStore(base_path=self.root / "inputs")
        self.data_store: LocalDataStore = LocalDataStore(base_path=self.data_dir)
        self.artifacts: ArtifactStore = (
            artifact_store
            if artifact_store is not None
            else LocalArtifactStore(self.workspace_store)
        )

    def validate_input_file(
        self,
        file_name: str,
        *,
        crs: Optional[str] = None,
    ) -> ValidatedInputFile:
        """Validate a user file inside ``inputs/``."""
        return validate_input_file(self.inputs_store, file_name, crs=crs)

    def hash_input_file(self, validated: ValidatedInputFile) -> str:
        """Compute the content SHA-256 of a validated user input file."""
        return hash_input_file(self.inputs_store, validated)

    def load_manifest(self, *, verify_checksums: bool = False) -> DataManifestStore:
        """Load the read-only ``manifest.json`` from ``data_dir``."""
        return DataManifestStore.from_data_store(
            self.data_store,
            verify_checksums=verify_checksums,
        )
