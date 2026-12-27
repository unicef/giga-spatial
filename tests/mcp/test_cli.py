"""Tests for the python -m gigaspatial.mcp CLI entrypoint."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from gigaspatial.mcp import __main__ as mcp_cli


def test_cli_prints_install_hint_when_mcp_extra_is_absent(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    monkeypatch.setattr(mcp_cli, "_has_mcp_sdk", lambda: False)

    exit_code = mcp_cli.main([])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert 'pip install "giga-spatial[mcp]"' in captured.err
    assert "Traceback" not in captured.err


def test_cli_prints_install_hint_even_with_workspace_flag_when_mcp_absent(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
):
    monkeypatch.setattr(mcp_cli, "_has_mcp_sdk", lambda: False)

    exit_code = mcp_cli.main(["--workspace", str(tmp_path / "ws")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert 'pip install "giga-spatial[mcp]"' in captured.err


def test_subprocess_cli_when_mcp_not_installed():
    if mcp_cli._has_mcp_sdk():
        pytest.skip("mcp extra is installed in this environment")

    proc = subprocess.run(
        [sys.executable, "-m", "gigaspatial.mcp"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert 'pip install "giga-spatial[mcp]"' in proc.stderr
    assert "Traceback" not in proc.stderr


def test_cli_parser_has_workspace_and_data_dir_and_no_allow_downloads():
    parser = mcp_cli.build_parser()

    parsed = parser.parse_args(["--workspace", "./ws", "--data-dir", "./bundle"])
    assert parsed.workspace == "./ws"
    assert parsed.data_dir == "./bundle"

    parsed_default = parser.parse_args(["--workspace", "./ws"])
    assert parsed_default.data_dir is None

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--workspace", "./ws", "--allow-downloads"])
    assert exc_info.value.code == 2


def test_cli_reports_startup_error_cleanly_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
):
    pytest.importorskip("mcp.server")

    # Workspace missing manifest.json fails cleanly without traceback or absolute path leak
    exit_code = mcp_cli.main(["--workspace", str(tmp_path / "ws")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "invalid_file:" in captured.err
    assert "manifest.json" in captured.err
    assert "Traceback" not in captured.err
    assert str(tmp_path) not in captured.err
