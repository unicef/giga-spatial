"""Tests for workspace folder guards and input path, symlink, and sidecar checks."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.paths import (
    hash_input_file,
    hash_path_in_store,
    validate_input_file,
)
from gigaspatial.mcp.workspace import Workspace, validate_workspace_dir


def _write_minimal_shapefile(directory: Path, stem: str = "sites", *, with_prj: bool = True) -> Path:
    gdf = gpd.GeoDataFrame(
        {"name": ["alpha"]},
        geometry=[Point(30.1, -1.9)],
        crs="EPSG:4326" if with_prj else None,
    )
    shp_path = directory / f"{stem}.shp"
    gdf.to_file(shp_path)
    if not with_prj:
        prj = directory / f"{stem}.prj"
        if prj.exists():
            prj.unlink()
    return shp_path


def test_workspace_refuses_filesystem_root():
    root = Path(Path.cwd().anchor)
    with pytest.raises(McpToolError) as exc_info:
        validate_workspace_dir(root)
    assert exc_info.value.code == "invalid_file"
    assert str(root) not in str(exc_info.value)


def test_workspace_refuses_home_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    with pytest.raises(McpToolError) as exc_info:
        validate_workspace_dir(fake_home)
    assert exc_info.value.code == "invalid_file"
    assert str(fake_home) not in str(exc_info.value)


@pytest.mark.parametrize("git_as_file", [False, True], ids=["git_dir", "git_worktree_file"])
def test_workspace_refuses_git_repository_root(tmp_path: Path, git_as_file: bool):
    repo = tmp_path / "repo"
    repo.mkdir()
    git_marker = repo / ".git"
    if git_as_file:
        git_marker.write_text("gitdir: ../real/.git/worktrees/wt\n", encoding="utf-8")
    else:
        git_marker.mkdir()

    with pytest.raises(McpToolError) as exc_info:
        validate_workspace_dir(repo)
    assert exc_info.value.code == "invalid_file"
    assert str(repo) not in str(exc_info.value)


def test_workspace_creates_inputs_and_artifacts_without_creating_data_dir(tmp_path: Path):
    ws_dir = tmp_path / "new-workspace"
    ws = Workspace(ws_dir)

    assert ws_dir.is_dir()
    assert (ws_dir / "inputs").is_dir()
    assert (ws_dir / "artifacts").is_dir()
    # data_dir is read-only and must not be created automatically
    assert not (ws_dir / "data").exists()
    assert ws.inputs_store.base_path == (ws_dir / "inputs").resolve()
    assert ws.workspace_store.base_path == ws_dir.resolve()
    assert ws.data_store.base_path == (ws_dir / "data").resolve()


@pytest.mark.parametrize("create", [True, False], ids=["create_true", "create_false"])
@pytest.mark.parametrize("subdir", ["inputs", "artifacts"])
def test_workspace_refuses_escaping_subfolder_symlink(
    tmp_path: Path,
    create: bool,
    subdir: str,
):
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (ws_dir / subdir).symlink_to(outside, target_is_directory=True)

    with pytest.raises(McpToolError) as exc_info:
        Workspace(ws_dir, create=create)
    assert exc_info.value.code == "invalid_file"
    assert str(outside) not in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_name",
    [
        "../secret.csv",
        "sub/../../secret.csv",
        "sub/../schools.csv",
        "/etc/passwd",
        "/vsicurl/https://example.org/schools.csv",
        "/vsizip/archive.zip/schools.csv",
        "/VSIMEM/schools.csv",
        "https://example.org/schools.csv",
        "http://example.org/schools.csv",
        "s3://bucket/schools.csv",
        "file:///etc/passwd",
        "C:\\secret\\schools.csv",
        "bad\x00name.csv",
        "",
        "   ",
    ],
)
def test_input_file_refuses_traversal_absolute_urls_and_vsi(tmp_path: Path, bad_name: str):
    ws = Workspace(tmp_path / "ws")
    (tmp_path / "ws" / "inputs" / "schools.csv").write_text("lat,lon\n-1.9,30.1\n", encoding="utf-8")
    (tmp_path / "secret.csv").write_text("lat,lon\n-1.9,30.1\n", encoding="utf-8")

    with pytest.raises(McpToolError) as exc_info:
        ws.validate_input_file(bad_name)
    assert exc_info.value.code == "invalid_file"
    assert str(tmp_path) not in str(exc_info.value)
    assert "/etc/passwd" not in str(exc_info.value)


def test_input_file_refuses_absolute_path_even_inside_inputs(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    inside = tmp_path / "ws" / "inputs" / "schools.csv"
    inside.write_text("lat,lon\n-1.9,30.1\n", encoding="utf-8")

    with pytest.raises(McpToolError) as exc_info:
        ws.validate_input_file(str(inside))
    assert exc_info.value.code == "invalid_file"
    assert str(inside) not in str(exc_info.value)


def test_input_file_refuses_escaping_symlink_and_dir_symlink(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    outside_file = tmp_path / "outside.csv"
    outside_file.write_text("lat,lon\n-1.9,30.1\n", encoding="utf-8")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "nested.csv").write_text("lat,lon\n-1.9,30.1\n", encoding="utf-8")

    inputs_dir = tmp_path / "ws" / "inputs"
    (inputs_dir / "escape.csv").symlink_to(outside_file)
    (inputs_dir / "escape_dir").symlink_to(outside_dir, target_is_directory=True)
    (inputs_dir / "dangling.csv").symlink_to(tmp_path / "nonexistent.csv")

    for name in ("escape.csv", "escape_dir/nested.csv", "dangling.csv"):
        with pytest.raises(McpToolError) as exc_info:
            ws.validate_input_file(name)
        assert exc_info.value.code == "invalid_file"
        assert str(tmp_path) not in str(exc_info.value)


@pytest.mark.parametrize("raster_name", ["dem.tif", "pop.tiff", "grid.vrt", "tile.hgt"])
def test_input_file_refuses_rasters(tmp_path: Path, raster_name: str):
    ws = Workspace(tmp_path / "ws")
    (tmp_path / "ws" / "inputs" / raster_name).write_bytes(b"not a real raster")

    with pytest.raises(McpToolError) as exc_info:
        ws.validate_input_file(raster_name)
    assert exc_info.value.code == "invalid_file"


def test_shapefile_sidecar_checks(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    inputs_dir = tmp_path / "ws" / "inputs"

    # Complete shapefile passes
    _write_minimal_shapefile(inputs_dir, "complete", with_prj=True)
    validated = ws.validate_input_file("complete.shp")
    assert validated.relative_path == "complete.shp"
    assert {"complete.shp", "complete.shx", "complete.dbf", "complete.prj"}.issubset(
        set(validated.sidecar_paths)
    )

    # Missing .dbf fails with invalid_file
    _write_minimal_shapefile(inputs_dir, "no_dbf", with_prj=True)
    (inputs_dir / "no_dbf.dbf").unlink()
    with pytest.raises(McpToolError) as exc_info:
        ws.validate_input_file("no_dbf.shp")
    assert exc_info.value.code == "invalid_file"
    assert ".dbf" in str(exc_info.value)

    # Missing .shx fails with invalid_file
    _write_minimal_shapefile(inputs_dir, "no_shx", with_prj=True)
    (inputs_dir / "no_shx.shx").unlink()
    with pytest.raises(McpToolError) as exc_info:
        ws.validate_input_file("no_shx.shp")
    assert exc_info.value.code == "invalid_file"
    assert ".shx" in str(exc_info.value)

    # Missing .prj without crs fails with crs_missing; succeeds when crs is provided
    _write_minimal_shapefile(inputs_dir, "no_prj", with_prj=False)
    with pytest.raises(McpToolError) as exc_info:
        ws.validate_input_file("no_prj.shp")
    assert exc_info.value.code == "crs_missing"

    ok_with_crs = ws.validate_input_file("no_prj.shp", crs="EPSG:4326")
    assert ok_with_crs.relative_path == "no_prj.shp"

    # Escaping symlink on sidecar (.dbf) fails with invalid_file
    _write_minimal_shapefile(inputs_dir, "sym_dbf", with_prj=True)
    outside_dbf = tmp_path / "stolen.dbf"
    outside_dbf.write_bytes((inputs_dir / "sym_dbf.dbf").read_bytes())
    (inputs_dir / "sym_dbf.dbf").unlink()
    (inputs_dir / "sym_dbf.dbf").symlink_to(outside_dbf)

    with pytest.raises(McpToolError) as exc_info:
        ws.validate_input_file("sym_dbf.shp")
    assert exc_info.value.code == "invalid_file"
    assert str(tmp_path) not in str(exc_info.value)

    # Uppercase Shapefile extensions (.SHP / .SHX / .DBF / .PRJ) are recognised
    upper_dir = inputs_dir / "upper"
    upper_dir.mkdir()
    _write_minimal_shapefile(upper_dir, "SITES", with_prj=True)
    for ext in (".shp", ".shx", ".dbf", ".prj"):
        src = upper_dir / f"SITES{ext}"
        if src.exists():
            tmp_target = upper_dir / f"SITES_tmp{ext}"
            src.rename(tmp_target)
            tmp_target.rename(upper_dir / f"SITES{ext.upper()}")
    upper_valid = ws.validate_input_file("upper/SITES.SHP")
    assert upper_valid.suffix == ".shp"
    assert len(upper_valid.sidecar_paths) >= 4


def test_hashing_files_directories_and_shapefile_sidecars(tmp_path: Path):
    ws = Workspace(tmp_path / "ws")
    inputs_dir = tmp_path / "ws" / "inputs"

    _write_minimal_shapefile(inputs_dir, "sites", with_prj=True)
    v1 = validate_input_file(ws.inputs_store, "sites.shp")
    h1 = hash_input_file(ws.inputs_store, v1)
    assert len(h1) == 64

    # Modifying a sidecar (.prj) must change the Shapefile hash
    (inputs_dir / "sites.prj").write_text("modified-prj-content", encoding="utf-8")
    v2 = validate_input_file(ws.inputs_store, "sites.shp")
    h2 = hash_input_file(ws.inputs_store, v2)
    assert h1 != h2

    # Folder hash is deterministic over sorted file hashes
    folder_a = tmp_path / "dir_a"
    folder_b = tmp_path / "dir_b"
    (folder_a / "sub").mkdir(parents=True)
    (folder_b / "sub").mkdir(parents=True)
    (folder_a / "b.txt").write_bytes(b"two")
    (folder_a / "sub" / "a.txt").write_bytes(b"one")
    (folder_b / "sub" / "a.txt").write_bytes(b"one")
    (folder_b / "b.txt").write_bytes(b"two")

    store_a = LocalDataStore(base_path=folder_a)
    store_b = LocalDataStore(base_path=folder_b)
    assert hash_path_in_store(store_a, ".") == hash_path_in_store(store_b, ".")

    (folder_b / "b.txt").write_bytes(b"changed")
    assert hash_path_in_store(store_a, ".") != hash_path_in_store(store_b, ".")
