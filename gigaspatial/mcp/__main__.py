"""CLI entry point for ``python -m gigaspatial.mcp``."""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import Optional, Sequence, get_args

from gigaspatial.mcp._stdio import divert_stdio_stdout
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.models import DatasetKind

MCP_INSTALL_HINT = (
    "The GigaSpatial MCP server requires the optional 'mcp' extra. Install it with:\n"
    '    pip install "giga-spatial[mcp]"'
)
FETCHABLE_KINDS: tuple[str, ...] = tuple(get_args(DatasetKind))


def _has_mcp_sdk() -> bool:
    """Return True if the required ``mcp>=2.4,<3`` server SDK is installed."""
    try:
        server_mod = importlib.import_module("mcp.server")
    except ImportError:
        return False
    return hasattr(server_mod, "MCPServer")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the offline STDIO MCP server."""
    parser = argparse.ArgumentParser(
        prog="python -m gigaspatial.mcp",
        description="Run the offline GigaSpatial MCP STDIO server.",
        epilog=(
            "To download offline datasets into a data directory (does not require the 'mcp' extra):\n"
            "  python -m gigaspatial.mcp fetch COUNTRY --kind KIND --data-dir DIR"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--workspace",
        required=True,
        help="Folder for user inputs and artifacts (created if needed).",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Read-only offline data bundle folder (default: <workspace>/data).",
    )
    return parser


def build_fetch_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``python -m gigaspatial.mcp fetch``."""
    parser = argparse.ArgumentParser(
        prog="python -m gigaspatial.mcp fetch",
        description="Download offline datasets for a country and update manifest.json.",
    )
    parser.add_argument(
        "country",
        help="ISO 3166-1 alpha-3 country code (for example RWA).",
    )
    parser.add_argument(
        "--kind",
        dest="kinds",
        action="append",
        required=True,
        choices=FETCHABLE_KINDS,
        help="Dataset kind to download (repeatable).",
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Folder whose manifest.json gets the new entries.",
    )
    return parser


def _run_fetch(argv: Sequence[str]) -> int:
    """Parse arguments and run ``python -m gigaspatial.mcp fetch`` without requiring ``mcp``."""
    parser = build_fetch_parser()
    args = parser.parse_args(list(argv))

    from gigaspatial.mcp.fetch import FetchError, fetch_datasets

    try:
        result = fetch_datasets(
            args.country,
            args.kinds,
            args.data_dir,
        )
    except FetchError as err:
        print(str(err), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130

    for entry in result.added:
        print(f"Added {entry.dataset_id} ({entry.kind}) -> {entry.path}")
    for dataset_id in result.skipped:
        print(f"Skipped {dataset_id} (already in manifest.json)")
    if result.added:
        print("Restart the MCP server to load the updated manifest.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for ``python -m gigaspatial.mcp``."""
    args_list = list(sys.argv[1:] if argv is None else argv)

    if args_list and args_list[0] == "fetch":
        return _run_fetch(args_list[1:])

    if not any(arg in ("-h", "--help") for arg in args_list):
        if not _has_mcp_sdk():
            print(MCP_INSTALL_HINT, file=sys.stderr)
            return 1

    parser = build_parser()
    args = parser.parse_args(args_list)

    # Divert OS fd 1 -> stderr BEFORE importing server.py / geospatial / GDAL
    # modules so import-time C or Python output cannot corrupt JSON-RPC framing.
    try:
        with divert_stdio_stdout() as protocol_stream:
            try:
                from gigaspatial.mcp.server import run_stdio_server
            except ImportError:
                print(MCP_INSTALL_HINT, file=sys.stderr)
                return 1

            run_stdio_server(
                args.workspace,
                data_dir=args.data_dir,
                verify_checksums=False,
                protocol_stream=protocol_stream,
            )
    except McpToolError as err:
        print(err.format_text(), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
