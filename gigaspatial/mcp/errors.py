"""Structured error codes and exceptions for GigaSpatial MCP operations.

Error messages formatted for clients never include cell values or absolute paths.
The one exception is the cleaned names and IDs of boundaries in manifest datasets of
kind ``boundary``, which are public (ADR 0025).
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
    absolute filesystem paths. Cleaned names and IDs of manifest boundaries are allowed.
    Hints may suggest a fix for malformed input, but must not tell the agent to replace
    a value the user chose; they should tell it to explain why and ask.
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
