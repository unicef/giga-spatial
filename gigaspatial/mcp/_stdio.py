"""Stdlib-only OS fd 1 protection for the STDIO MCP server.

This module uses only the Python standard library so ``python -m gigaspatial.mcp``
can claim file descriptor 1 and divert stdout to stderr before importing
``mcp``, ``geopandas``, ``pyogrio`` (GDAL), or any other dependency.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
from collections.abc import Iterator
from typing import BinaryIO, Optional

__all__ = ["UnownedTextWrapper", "divert_stdio_stdout"]


class UnownedTextWrapper(io.TextIOWrapper):
    """Text wrapper that detaches rather than closing its borrowed binary stream."""

    def close(self) -> None:
        if not self.closed:
            with contextlib.suppress(Exception):
                self.flush()
            with contextlib.suppress(Exception):
                self.detach()


def _dup_above_std(fd: int) -> int:
    """Duplicate ``fd`` to a non-inheritable descriptor >= 3."""
    try:
        import fcntl
    except ImportError:
        fcntl = None  # type: ignore[assignment]

    if fcntl is not None:
        cmd = getattr(fcntl, "F_DUPFD_CLOEXEC", fcntl.F_DUPFD)
        new_fd = fcntl.fcntl(fd, cmd, 3)
        if cmd == fcntl.F_DUPFD:
            with contextlib.suppress(OSError):
                os.set_inheritable(new_fd, False)
        return new_fd

    extras: list[int] = []
    try:
        while True:
            candidate = os.dup(fd)
            if candidate >= 3:
                with contextlib.suppress(OSError):
                    os.set_inheritable(candidate, False)
                return candidate
            extras.append(candidate)
    finally:
        for extra in extras:
            with contextlib.suppress(OSError):
                os.close(extra)


@contextlib.contextmanager
def divert_stdio_stdout() -> Iterator[io.TextIOWrapper]:
    """Claim OS fd 1 for the protocol wire and redirect fd 1 + ``sys.stdout`` to stderr.

    Yields a UTF-8 ``io.TextIOWrapper`` bound to a private non-inheritable copy
    of the original fd 1. Restores fd 1 and ``sys.stdout`` on exit.
    """
    with contextlib.suppress(Exception):
        sys.stdout.flush()
    with contextlib.suppress(Exception):
        sys.stderr.flush()

    protocol_fd = _dup_above_std(1)
    saved_stdout = sys.stdout
    raw_stream: Optional[BinaryIO] = None
    text_stream: Optional[io.TextIOWrapper] = None
    try:
        try:
            os.dup2(2, 1)
        except OSError:
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            try:
                os.dup2(devnull_fd, 1)
            finally:
                os.close(devnull_fd)
        sys.stdout = sys.stderr

        raw_stream = os.fdopen(protocol_fd, "wb", closefd=False)
        text_stream = UnownedTextWrapper(raw_stream, encoding="utf-8", newline="\n")
        yield text_stream
    finally:
        if text_stream is not None:
            with contextlib.suppress(Exception):
                text_stream.flush()
            with contextlib.suppress(Exception):
                text_stream.detach()
        if raw_stream is not None:
            with contextlib.suppress(Exception):
                raw_stream.flush()
            with contextlib.suppress(Exception):
                raw_stream.close()
        with contextlib.suppress(Exception):
            sys.stdout.flush()
        sys.stdout = saved_stdout
        try:
            os.dup2(protocol_fd, 1)
        finally:
            os.close(protocol_fd)
