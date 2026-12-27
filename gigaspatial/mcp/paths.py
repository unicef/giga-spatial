"""Confined relative path, symlink, Shapefile sidecar, and SHA-256 helpers.

Error messages never include absolute filesystem paths.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Optional

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.core.io.readers import SHAPEFILE_SIDECAR_EXTENSIONS
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.models import RASTER_SUFFIXES, has_control_chars

SUPPORTED_INPUT_FORMATS: frozenset[str] = frozenset(
    {".csv", ".geojson", ".gpkg", ".parquet", ".shp"}
)
RASTER_INPUT_FORMATS: frozenset[str] = RASTER_SUFFIXES
REQUIRED_SHAPEFILE_SIDECARS: tuple[str, ...] = (".shx", ".dbf")
_SHAPEFILE_SIDECAR_SET: frozenset[str] = frozenset(ext.lower() for ext in SHAPEFILE_SIDECAR_EXTENSIONS)

_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:")
_HASH_CHUNK_BYTES = 65_536


@dataclass(frozen=True)
class ValidatedInputFile:
    """Checked user input file confined to ``workspace/inputs/``."""

    relative_path: str
    suffix: str
    sidecar_paths: tuple[str, ...]


def validate_relative_path(
    raw_path: str,
    *,
    allow_dot: bool = False,
) -> PurePosixPath:
    """Validate that ``raw_path`` is a clean relative POSIX path.

    Rejects URLs, GDAL ``/vsi`` virtual paths, absolute paths, Windows drive
    paths, backslashes, control characters, and any ``..`` traversal segment.
    """
    if not isinstance(raw_path, str) or not raw_path or not raw_path.strip():
        raise McpToolError(
            "invalid_file",
            "File path must be a non-empty relative name",
            "Pass a relative file name inside the workspace inputs folder.",
        )

    if has_control_chars(raw_path):
        raise McpToolError(
            "invalid_file",
            "File path contains disallowed control characters",
            "Pass a plain relative file name inside the workspace inputs folder.",
        )

    lowered = raw_path.lower()
    if (
        _URL_SCHEME_RE.match(raw_path)
        or lowered.startswith("file:")
        or "/vsi" in lowered
    ):
        raise McpToolError(
            "invalid_file",
            "URLs and virtual filesystem paths are not allowed",
            "Place the file locally inside the workspace inputs folder and pass its relative name.",
        )

    if "\\" in raw_path or _WINDOWS_DRIVE_RE.match(raw_path):
        raise McpToolError(
            "invalid_file",
            "Absolute paths and backslashes are not allowed",
            "Pass a relative POSIX-style file name inside the workspace inputs folder.",
        )

    if raw_path.startswith("/") or Path(raw_path).is_absolute():
        raise McpToolError(
            "invalid_file",
            "Absolute paths are not allowed",
            "Pass a relative file name inside the workspace inputs folder.",
        )

    raw_segments = raw_path.split("/")
    if any(seg == ".." for seg in raw_segments):
        raise McpToolError(
            "invalid_file",
            "Parent directory references ('..') are not allowed",
            "Pass a relative file name inside the workspace inputs folder.",
        )

    normalized = PurePosixPath(raw_path)
    if normalized.is_absolute() or ".." in normalized.parts:
        raise McpToolError(
            "invalid_file",
            "Path must stay within the allowed directory",
            "Pass a relative file name inside the workspace inputs folder.",
        )

    if normalized == PurePosixPath("."):
        if allow_dot:
            return normalized
        raise McpToolError(
            "invalid_file",
            "File path must name a file, not the directory itself",
            "Pass a relative file name inside the workspace inputs folder.",
        )

    return normalized


def check_confined_entry(store: LocalDataStore, rel_path: PurePosixPath) -> None:
    """Verify ``rel_path`` and every parent component resolve inside ``store.base_path``."""
    base = store.base_path.resolve()
    current = base
    for part in rel_path.parts:
        if part in ("", "."):
            continue
        current = current / part
        if os.path.lexists(current):
            resolved = current.resolve()
            if not resolved.is_relative_to(base):
                raise McpToolError(
                    "invalid_file",
                    "Path resolves outside the allowed directory",
                    "Use a file located inside the allowed folder without symlinks leaving it.",
                )

    rel_str = rel_path.as_posix()
    try:
        store.exists(rel_str)
    except ValueError as err:
        raise McpToolError(
            "invalid_file",
            "Path resolves outside the allowed directory",
            "Use a file located inside the allowed folder without symlinks leaving it.",
        ) from err


def validate_input_file(
    inputs_store: LocalDataStore,
    file_name: str,
    *,
    crs: Optional[str] = None,
) -> ValidatedInputFile:
    """Validate a user input file inside ``inputs/`` including Shapefile sidecars."""
    rel = validate_relative_path(file_name)
    check_confined_entry(inputs_store, rel)

    rel_posix = rel.as_posix()
    if not inputs_store.is_file(rel_posix):
        raise McpToolError(
            "invalid_file",
            "Input file was not found in inputs/",
            "Place the file inside the workspace inputs folder and pass its relative name.",
        )

    suffix = rel.suffix.lower()
    if suffix in RASTER_INPUT_FORMATS:
        raise McpToolError(
            "invalid_file",
            "Raster files are not accepted as user inputs",
            "Provide a CSV, GeoJSON, GeoPackage, GeoParquet, or Shapefile in inputs/.",
        )

    if suffix not in SUPPORTED_INPUT_FORMATS:
        raise McpToolError(
            "invalid_file",
            f"Unsupported input file format '{suffix or '(none)'}'",
            "Supported formats are CSV, GeoJSON, GeoPackage, GeoParquet, and Shapefile.",
        )

    if suffix != ".shp":
        return ValidatedInputFile(
            relative_path=rel_posix,
            suffix=suffix,
            sidecar_paths=(rel_posix,),
        )

    # Scan parent directory for matching sidecars (case-insensitive extensions
    # so uppercase sidecars like .DBF / .SHX / .PRJ work on Linux too).
    present_sidecars: list[str] = []
    present_exts: set[str] = set()
    base = inputs_store.base_path.resolve()
    parent_rel = rel.parent
    parent_dir = (base / parent_rel).resolve()

    for entry in sorted(parent_dir.iterdir(), key=lambda p: p.name):
        entry_ext_lower = entry.suffix.lower()
        if entry.stem != rel.stem or entry_ext_lower not in _SHAPEFILE_SIDECAR_SET:
            continue
        sidecar_rel = (
            PurePosixPath(entry.name)
            if parent_rel == PurePosixPath(".")
            else parent_rel / entry.name
        )
        check_confined_entry(inputs_store, sidecar_rel)
        sidecar_posix = sidecar_rel.as_posix()
        if not inputs_store.is_file(sidecar_posix):
            raise McpToolError(
                "invalid_file",
                f"Shapefile companion '{entry_ext_lower}' is not a readable regular file",
                "Ensure all Shapefile companion files are regular files inside inputs/.",
            )
        present_sidecars.append(sidecar_posix)
        present_exts.add(entry_ext_lower)

    missing_required = [ext for ext in REQUIRED_SHAPEFILE_SIDECARS if ext not in present_exts]
    if missing_required:
        raise McpToolError(
            "invalid_file",
            f"Shapefile is incomplete: missing {', '.join(missing_required)}",
            "Place matching .shp, .shx, .dbf, and .prj files together in inputs/.",
        )

    if ".prj" not in present_exts and crs is None:
        raise McpToolError(
            "crs_missing",
            "Shapefile does not have a .prj companion file and no CRS was provided",
            "Add the matching .prj file to inputs/ or pass crs (for example EPSG:4326).",
        )

    return ValidatedInputFile(
        relative_path=rel_posix,
        suffix=suffix,
        sidecar_paths=tuple(sorted(present_sidecars)),
    )


def hash_file_in_store(store: LocalDataStore, relative_path: str) -> str:
    """Return the lowercase SHA-256 hex digest of a file inside ``store``."""
    rel = validate_relative_path(relative_path)
    check_confined_entry(store, rel)
    rel_posix = rel.as_posix()
    if not store.is_file(rel_posix):
        raise McpToolError(
            "invalid_file",
            "Expected a readable file when computing checksum",
            "Verify the file exists inside the allowed directory.",
        )

    digest = hashlib.sha256()
    with store.open(rel_posix, "rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def hash_directory_in_store(store: LocalDataStore, relative_path: str) -> str:
    """Return the SHA-256 hex digest over sorted file hashes inside a directory."""
    rel = validate_relative_path(relative_path, allow_dot=True)
    check_confined_entry(store, rel)
    rel_posix = "" if rel == PurePosixPath(".") else rel.as_posix()

    if not store.is_dir(rel_posix):
        raise McpToolError(
            "invalid_file",
            "Expected a directory when computing folder checksum",
            "Verify the directory exists inside the allowed store.",
        )

    base = store.base_path.resolve()
    root_dir = (base / rel).resolve()
    entries: list[tuple[str, str]] = []

    for walk_root, dirnames, filenames in os.walk(root_dir, followlinks=False):
        walk_path = Path(walk_root)
        for dirname in list(dirnames):
            sub_path = walk_path / dirname
            if sub_path.is_symlink() and not sub_path.resolve().is_relative_to(base):
                raise McpToolError(
                    "invalid_file",
                    "Directory contains a symlink pointing outside the allowed folder",
                    "Remove escaping symlinks from the directory.",
                )
        for filename in filenames:
            file_path = walk_path / filename
            resolved_file = file_path.resolve()
            if not resolved_file.is_relative_to(base):
                raise McpToolError(
                    "invalid_file",
                    "Directory contains a file symlink pointing outside the allowed folder",
                    "Remove escaping symlinks from the directory.",
                )
            if not resolved_file.is_file():
                continue
            store_rel = file_path.relative_to(base).as_posix()
            sub_rel = file_path.relative_to(root_dir).as_posix()
            entries.append((sub_rel, hash_file_in_store(store, store_rel)))

    entries.sort(key=lambda item: item[0])
    folder_digest = hashlib.sha256()
    for sub_rel, file_hex in entries:
        folder_digest.update(f"{sub_rel}:{file_hex}\n".encode("utf-8"))
    return folder_digest.hexdigest()


def hash_path_in_store(store: LocalDataStore, relative_path: str) -> str:
    """Return the SHA-256 hex digest for either a file or a directory in ``store``."""
    rel = validate_relative_path(relative_path, allow_dot=True)
    check_confined_entry(store, rel)
    rel_posix = "" if rel == PurePosixPath(".") else rel.as_posix()
    if store.is_file(rel_posix):
        return hash_file_in_store(store, rel.as_posix())
    if store.is_dir(rel_posix):
        return hash_directory_in_store(store, rel.as_posix())
    raise McpToolError(
        "invalid_file",
        "Target path was not found in the data store",
        "Verify the path exists inside the allowed directory.",
    )


def hash_input_file(
    inputs_store: LocalDataStore,
    validated: ValidatedInputFile,
) -> str:
    """Hash a validated user input file by content (including Shapefile sidecars)."""
    if validated.suffix != ".shp":
        return hash_file_in_store(inputs_store, validated.relative_path)

    digest = hashlib.sha256()
    for sidecar_path in sorted(validated.sidecar_paths, key=lambda p: PurePosixPath(p).suffix.lower()):
        ext = PurePosixPath(sidecar_path).suffix.lower()
        file_hex = hash_file_in_store(inputs_store, sidecar_path)
        digest.update(f"{ext}:{file_hex}\n".encode("utf-8"))
    return digest.hexdigest()
