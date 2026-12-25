"""
Module for local filesystem DataStore implementation.
Provides access to local files and directories using a consistent DataStore interface.
"""

from pathlib import Path
import os
import shutil
from typing import Any, List, Generator, Tuple, Union, IO, Optional
from os import PathLike
from typing import Union

from gigaspatial.core.io.data_store import DataStore

Pathish = Union[str, PathLike[str]]


class LocalDataStore(DataStore):
    """
    Implementation for local filesystem storage.

    A store given a ``base_path`` is confined to it: every method raises
    ``ValueError`` for a path that resolves outside, whether through ``..``,
    an absolute path, or a symlink. Without a ``base_path``, relative paths
    start at the current directory and any local path is allowed, so pass one
    whenever paths come from untrusted input.
    """

    def __init__(self, base_path: Optional[Union[str, Path]] = None):
        """
        Initialize the local data store.

        Args:
            base_path: Directory the store is confined to, and the start of
                relative paths. Any value confines the store, including ``""``
                and ``"."``, which mean the current directory. None, the
                default, starts relative paths at the current directory
                without confining the store.
        """
        super().__init__()
        self._confined = base_path is not None
        self.base_path = Path(base_path if self._confined else "").resolve()

    def _resolve_path(self, path: Pathish) -> Path:
        """Resolve a path from ``base_path``, following ``..`` and symlinks.

        Raises:
            ValueError: If the store is confined and the path is outside ``base_path``.
        """
        # Joining an absolute path discards base_path
        resolved = (self.base_path / path).resolve()
        if self._confined and not resolved.is_relative_to(self.base_path):
            raise ValueError(
                f"Path {str(path)!r} is outside the data store's base_path "
                f"'{self.base_path}'."
            )
        return resolved

    def read_file(self, path: str, encoding: Optional[str] = None) -> Union[str, bytes]:
        """
        Read contents of a file. Returns bytes unless `encoding` is given.
        """
        full_path = self._resolve_path(path)
        with open(full_path, "rb") as f:
            data = f.read()
        return data.decode(encoding) if encoding else data

    def write_file(
        self,
        path: str,
        data: Union[bytes, str, IO[bytes]],
        encoding: Optional[str] = None,
    ) -> None:
        """
        Write data (str, bytes, or a readable binary stream) to a file.
        Automatically creates parent directories if they don't exist.
        """
        full_path = self._resolve_path(path)
        self.mkdir(str(full_path.parent), exist_ok=True)

        if isinstance(data, str):
            with open(full_path, "w", encoding=encoding or self.DEFAULT_ENCODING) as f:
                f.write(data)
        elif hasattr(data, "read"):
            with open(full_path, "wb") as f:
                shutil.copyfileobj(data, f)
        elif isinstance(data, bytes):
            with open(full_path, "wb") as f:
                f.write(data)
        else:
            raise ValueError(
                "Unsupported data type. Accepted: 'str', 'bytes', or a readable binary stream."
            )

    def file_exists(self, path: str) -> bool:
        """Checks if file exists at path."""
        return self._resolve_path(path).is_file()

    def list_files(self, path: str) -> List[str]:
        """
        List all files in a directory, returning relative paths from base_path.

        Args:
            path: Directory to list.

        Returns:
            List of relative file paths.
        """
        full_path = self._resolve_path(path)
        return [
            str(f.relative_to(self.base_path))
            for f in full_path.iterdir()
            if f.is_file()
        ]

    def walk(self, top: str) -> Generator[Tuple[str, List[str], List[str]], None, None]:
        """
        Walk through directory tree.

        Args:
            top: Starting directory.

        Yields:
            Tuple of (relative_root, dirnames, filenames).
        """
        full_path = self._resolve_path(top)
        for root, dirs, files in os.walk(full_path):
            rel_root = str(Path(root).relative_to(self.base_path))
            yield rel_root, dirs, files

    def list_directories(self, path: str) -> List[str]:
        """
        List immediate subdirectories in path.

        Args:
            path: Directory to list.

        Returns:
            List of subdirectory names.
        """
        full_path = self._resolve_path(path)

        if not full_path.exists():
            return []

        if not full_path.is_dir():
            return []

        return [d.name for d in full_path.iterdir() if d.is_dir()]

    def open(self, path: str, mode: str = "r", encoding: Optional[str] = None) -> IO:
        """
        Open a file-like object using the local filesystem.
        """
        full_path = self._resolve_path(path)
        self.mkdir(str(full_path.parent), exist_ok=True)
        if "b" in mode:
            return open(full_path, mode)
        return open(full_path, mode, encoding=encoding or self.DEFAULT_ENCODING)

    def is_file(self, path: str) -> bool:
        """Checks if path is a file."""
        return self._resolve_path(path).is_file()

    def is_dir(self, path: str) -> bool:
        """Checks if path is a directory."""
        return self._resolve_path(path).is_dir()

    def remove(self, path: str) -> None:
        """Removes a file."""
        full_path = self._resolve_path(path)
        if full_path.is_file():
            os.remove(full_path)

    def copy_file(self, src: str, dst: str) -> None:
        """Copy a file from src to dst."""
        src_path = self._resolve_path(src)
        dst_path = self._resolve_path(dst)
        self.mkdir(str(dst_path.parent), exist_ok=True)
        shutil.copy2(src_path, dst_path)

    def rmdir(self, directory: str) -> None:
        """Removes a directory."""
        full_path = self._resolve_path(directory)
        if full_path.is_dir():
            os.rmdir(full_path)

    def mkdir(self, path: str, exist_ok: bool = False) -> None:
        """Creates a directory and its parents."""
        full_path = self._resolve_path(path)
        full_path.mkdir(parents=True, exist_ok=exist_ok)

    def exists(self, path: str) -> bool:
        """Checks if path exists."""
        return self._resolve_path(path).exists()
