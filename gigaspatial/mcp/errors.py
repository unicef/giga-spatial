"""Structured error codes and exceptions for GigaSpatial MCP operations.

Error messages formatted for clients never include cell values or absolute paths.
"""

from __future__ import annotations

from typing import Literal, Optional

ErrorCode = Literal[
    "out_of_coverage",
    "unknown_dataset",
    "invalid_file",
    "crs_missing",
    "coordinates_not_found",
    "too_many_cells",
    "too_many_origins",
    "invalid_argument",
    "internal_error",
]


class McpToolError(Exception):
    """Domain error mapped to an MCP tool error with text ``code: message. hint``.

    Callers must keep ``message`` and ``hint`` free of row cell values and
    absolute filesystem paths.
    """

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        hint: Optional[str] = None,
    ) -> None:
        self.code: ErrorCode = code
        self.message: str = message
        self.hint: Optional[str] = hint
        super().__init__(self.format_text())

    def format_text(self) -> str:
        """Render the wire text ``code: message. hint``."""
        msg = self.message.strip()
        hint = self.hint.strip() if self.hint else ""
        if not hint:
            return f"{self.code}: {msg}"
        base = msg.rstrip(".")
        return f"{self.code}: {base}. {hint}"
