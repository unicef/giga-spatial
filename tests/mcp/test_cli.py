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


def test_fetch_parser_arguments_and_repeatable_kind():
    parser = mcp_cli.build_fetch_parser()
    parsed = parser.parse_args(
        [
            "RWA",
            "--kind",
            "population",
            "--kind",
            "buildings",
            "--data-dir",
            "./data",
        ]
    )
    assert parsed.country == "RWA"
    assert parsed.kinds == ["population", "buildings"]
    assert parsed.data_dir == "./data"

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["RWA", "--data-dir", "./data"])
    assert exc_info.value.code == 2

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["RWA", "--kind", "unknown", "--data-dir", "./data"])
    assert exc_info.value.code == 2


def test_fetch_cli_works_without_mcp_extra_installed(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
):
    monkeypatch.setattr(mcp_cli, "_has_mcp_sdk", lambda: False)

    # Bad country code exercises the real fetch command path without touching network or requiring mcp
    exit_code = mcp_cli.main(
        ["fetch", "ZZZ", "--kind", "boundary", "--data-dir", str(tmp_path / "data")]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Unknown ISO 3166-1 alpha-3 country code" in captured.err
    assert 'pip install "giga-spatial[mcp]"' not in captured.err
    assert "Traceback" not in captured.err


def test_subprocess_fetch_help_and_validation_without_mcp(tmp_path: Path):
    help_proc = subprocess.run(
        [sys.executable, "-m", "gigaspatial.mcp", "fetch", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "python -m gigaspatial.mcp fetch" in help_proc.stdout
    assert "--kind" in help_proc.stdout
    assert "--data-dir" in help_proc.stdout
    assert 'pip install "giga-spatial[mcp]"' not in help_proc.stderr

    err_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "gigaspatial.mcp",
            "fetch",
            "INVALID",
            "--kind",
            "boundary",
            "--data-dir",
            str(tmp_path / "data"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert err_proc.returncode == 1
    assert "Invalid country code" in err_proc.stderr
    assert 'pip install "giga-spatial[mcp]"' not in err_proc.stderr
    assert "Traceback" not in err_proc.stderr
