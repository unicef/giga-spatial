"""Tests for deterministic exported Python scripts and tool-script agreement."""

from __future__ import annotations

import ast
import re
import shutil
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyproj
import pytest
from shapely.geometry import Point, Polygon

import gigaspatial
from gigaspatial.mcp.scripts import render_artifact_script
from gigaspatial.mcp.tools import (
    run_analyze_road_network,
    run_build_h3_view,
    run_enrich_points,
    run_evaluate_rf_link,
    run_inspect_dataset,
)
from gigaspatial.mcp.workspace import Workspace
from gigaspatial.processing.network import SpatialNetwork
from tests.mcp.conftest import (
    PRIVATE_MARKERS,
    block_itur_optional_dep,
    block_roads_optional_deps,
    readonly_tree,
    run_exported_script,
    write_elevation_data_bundle,
    write_h3_data_bundle,
    write_private_marker_csv,
    write_roads_data_bundle,
)

ALLOWED_GIGASPATIAL_IMPORT_ROOTS = {
    "gigaspatial",
    "gigaspatial.handlers",
    "gigaspatial.fetchers",
    "gigaspatial.image_downloaders",
    "gigaspatial.generators",
    "gigaspatial.grid",
    "gigaspatial.processing",
    "gigaspatial.processing.elevation",
    "gigaspatial.processing.rf",
    "gigaspatial.core.io",
    "gigaspatial.core.http",
    "gigaspatial.core.schemas",
}


def _is_scalar_constant_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
    ):
        return True
    return False


def _assert_script_structure(script_text: str, *, workspace_root: Path) -> ast.Module:
    """Verify ADR 0023 structural invariants: docstring, single import block, public paths, no abs paths."""
    assert str(workspace_root) not in script_text
    assert f"giga-spatial {gigaspatial.__version__}" in script_text

    tree = ast.parse(script_text)
    docstring = ast.get_docstring(tree)
    assert docstring is not None and gigaspatial.__version__ in docstring

    # Imports must form one contiguous block immediately after the docstring
    body = tree.body
    assert len(body) >= 3
    idx = 1  # skip docstring Expr
    import_nodes: list[ast.AST] = []
    while idx < len(body) and isinstance(body[idx], (ast.Import, ast.ImportFrom)):
        import_nodes.append(body[idx])
        idx += 1
    assert import_nodes, "Expected at least one import statement"

    # No imports anywhere after the single top import block
    for later in body[idx:]:
        for sub in ast.walk(later):
            assert not isinstance(sub, (ast.Import, ast.ImportFrom)), (
                "All imports must belong to the single top import block"
            )

    # Every gigaspatial import must use a public ADR 0003 import path
    for node in import_nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("gigaspatial"):
                    assert alias.name in ALLOWED_GIGASPATIAL_IMPORT_ROOTS
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("gigaspatial"):
                assert node.module in ALLOWED_GIGASPATIAL_IMPORT_ROOTS, (
                    f"Non-public gigaspatial import path: {node.module}"
                )

    # Constants block immediately follows the import block: uppercase scalar assignments
    const_count = 0
    while idx < len(body):
        stmt = body[idx]
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id.isupper()
            and _is_scalar_constant_expr(stmt.value)
        ):
            const_count += 1
            idx += 1
        else:
            break
    assert const_count >= 1, "Expected a constants block after the imports"

    # No uppercase constant assignments scattered later in the script body
    for later in body[idx:]:
        if (
            isinstance(later, ast.Assign)
            and len(later.targets) == 1
            and isinstance(later.targets[0], ast.Name)
            and later.targets[0].id.isupper()
        ):
            raise AssertionError(f"Constant {later.targets[0].id} defined outside constants block")

    return tree


def _extract_printed_number(stdout: str, prefix: str) -> float:
    match = re.search(
        rf"^{re.escape(prefix)}\s*(-?[0-9,]+(?:\.[0-9]+)?)$",
        stdout,
        flags=re.MULTILINE,
    )
    assert match is not None, f"Could not find {prefix!r} in stdout:\n{stdout}"
    return float(match.group(1).replace(",", ""))


def test_build_h3_view_catalog_boundary_script_executes_and_agrees(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    ws_dir = tmp_path / "ws"
    # Default data layout (<workspace>/data) -> DATA_DIR = "data"
    data_dir = write_h3_data_bundle(ws_dir / "data", l_shaped_coverage_polygon)
    ws = Workspace(ws_dir)
    manifest = ws.load_manifest()

    res = run_build_h3_view(
        ws,
        manifest,
        area="geoboundaries-rwa-sector",
        h3_resolution=7,
        metrics=["population", "building_count"],
    )

    aid = res.artifact.uri.rsplit("/", 1)[-1]
    assert res.artifact.script_path == f"artifacts/{aid}/script.py"

    script_text = ws.artifacts.read_script(res.artifact.uri)
    assert script_text is not None
    assert 'DATA_DIR = "data"' in script_text
    _assert_script_structure(script_text, workspace_root=ws.root)

    # Re-rendering from stored step.json + summary.json is byte-for-byte deterministic
    assert render_artifact_script(ws, manifest, res.artifact.uri) == script_text

    # Execute script.py with external sockets blocked and read-only data_dir
    script_file = ws.root / res.artifact.script_path
    with readonly_tree(data_dir):
        proc = run_exported_script(script_file, cwd=ws.root, site_dir=tmp_path / "site")

    script_df = pd.read_parquet(ws.root / "h3_view.parquet")
    tool_df = ws.artifacts.read_table(res.artifact.uri)
    pd.testing.assert_frame_equal(script_df, tool_df)

    pop_total = next(t for t in res.totals if t.metric == "population")
    bld_total = next(t for t in res.totals if t.metric == "building_count")
    assert _extract_printed_number(proc.stdout, "Population in the area:") == pytest.approx(
        round(pop_total.in_area), abs=1.0
    )
    assert _extract_printed_number(
        proc.stdout, f"Population in all {res.cell_count} cells:"
    ) == pytest.approx(round(pop_total.in_cells), abs=1.0)
    assert _extract_printed_number(proc.stdout, "Buildings in the area:") == pytest.approx(
        bld_total.in_area, abs=1e-6
    )
    assert _extract_printed_number(
        proc.stdout, f"Buildings in all {res.cell_count} cells:"
    ) == pytest.approx(bld_total.in_cells, abs=1e-6)


def test_build_h3_view_res6_1km_script_executes_with_external_data_dir(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    # Separate --data-dir outside workspace -> relative DATA_DIR = "../data"
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    res = run_build_h3_view(
        ws,
        manifest,
        area="geoboundaries-rwa-sector",
        h3_resolution=6,
        metrics=["population"],
    )

    script_text = ws.artifacts.read_script(res.artifact.uri)
    assert script_text is not None
    assert 'DATA_DIR = "../data"' in script_text
    assert "worldpop_2025_1km.tif" in script_text
    assert "buildings" not in script_text
    _assert_script_structure(script_text, workspace_root=ws.root)

    script_file = ws.root / res.artifact.script_path
    run_exported_script(script_file, cwd=ws.root, site_dir=tmp_path / "site")

    script_df = pd.read_parquet(ws.root / "h3_view.parquet")
    tool_df = ws.artifacts.read_table(res.artifact.uri)
    pd.testing.assert_frame_equal(script_df, tool_df)


def test_two_step_lineage_inspect_then_build_h3_view_exports_single_runnable_script(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    # User uploads a projected zones GeoParquet with private marker attributes
    poly_a = Polygon([(30.05, -1.95), (30.10, -1.95), (30.10, -1.86), (30.05, -1.86)])
    poly_b = Polygon([(30.10, -1.95), (30.15, -1.95), (30.15, -1.86), (30.10, -1.86)])
    zones_utm = gpd.GeoDataFrame(
        {"district": ["MARKER_NAME_0", "MARKER_NAME_1"]},
        geometry=[poly_a, poly_b],
        crs="EPSG:4326",
    ).to_crs("EPSG:32736")
    zones_utm.to_parquet(ws.root / "inputs" / "my_zones.parquet")

    insp = run_inspect_dataset(ws, file_name="my_zones.parquet")
    res = run_build_h3_view(
        ws,
        manifest,
        area=insp.artifact.uri,
        h3_resolution=7,
        metrics=["population", "building_count"],
    )

    script_text = ws.artifacts.read_script(res.artifact.uri)
    assert script_text is not None
    tree = _assert_script_structure(script_text, workspace_root=ws.root)

    # Contains file name, zero private row values, and one named variable per artifact
    assert "my_zones.parquet" in script_text
    assert "MARKER_NAME_0" not in script_text
    assert "MARKER_NAME_1" not in script_text
    assigned_names = {
        node.targets[0].id
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    }
    assert "zones" in assigned_names
    assert "h3_view" in assigned_names

    # Re-rendering from stored step.json + summary.json matches saved script.py
    assert render_artifact_script(ws, manifest, res.artifact.uri) == script_text

    # Running the single combined script from workspace root reproduces h3_view.parquet
    # without writing intermediate zones.parquet
    run_exported_script(
        ws.root / res.artifact.script_path,
        cwd=ws.root,
        site_dir=tmp_path / "site",
    )
    assert not (ws.root / "zones.parquet").exists()
    script_df = pd.read_parquet(ws.root / "h3_view.parquet")
    tool_df = ws.artifacts.read_table(res.artifact.uri)
    pd.testing.assert_frame_equal(script_df, tool_df)


def test_inspect_dataset_scripts_execute_and_agree_across_formats_and_real_column_names(
    tmp_path: Path,
):
    ws = Workspace(tmp_path / "ws")
    inputs_dir = ws.root / "inputs"

    # 1. CSV with missing coordinate row and private marker values
    csv_path = inputs_dir / "schools.csv"
    csv_path.write_text(
        "\n".join(
            [
                "school_id,students,latitude,longitude",
                "MARKER_ID_0,100,-1.912,30.012",
                "MARKER_ID_1,200,-1.923,30.023",
                "MARKER_ID_2,300,,30.034",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    insp_csv = run_inspect_dataset(ws, file_name="schools.csv")
    csv_script = ws.artifacts.read_script(insp_csv.artifact.uri)
    assert csv_script is not None
    _assert_script_structure(csv_script, workspace_root=ws.root)
    assert "MARKER_ID_0" not in csv_script

    run_exported_script(ws.root / insp_csv.artifact.script_path, cwd=ws.root, site_dir=tmp_path / "site1")
    script_pts = gpd.read_parquet(ws.root / "points.parquet")
    tool_pts = ws.artifacts.read_table(insp_csv.artifact.uri)
    assert len(script_pts) == len(tool_pts) == 3
    assert script_pts.crs == tool_pts.crs
    assert script_pts.geometry.isna().tolist() == tool_pts.geometry.isna().tolist() == [False, False, True]
    pd.testing.assert_frame_equal(
        script_pts.drop(columns=["geometry"]),
        tool_pts.drop(columns=["geometry"]),
    )
    (ws.root / "points.parquet").unlink()

    # 2. Projected CSV with explicit >64-char coordinate column names (script uses real names!)
    long_lat = "lat_" + "a" * 70
    long_lon = "lon_" + "b" * 70
    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32736", always_xy=True)
    easting, northing = transformer.transform(30.06, -1.95)
    (inputs_dir / "proj_long.csv").write_text(
        f"name,{long_lat},{long_lon}\nsite1,{northing},{easting}\n",
        encoding="utf-8",
    )
    insp_proj = run_inspect_dataset(
        ws,
        file_name="proj_long.csv",
        latitude_column=long_lat,
        longitude_column=long_lon,
        crs="EPSG:32736",
    )
    proj_script = ws.artifacts.read_script(insp_proj.artifact.uri)
    assert proj_script is not None
    _assert_script_structure(proj_script, workspace_root=ws.root)
    # summary.json sanitized the long names, but script.py MUST use the real names
    summary_col_names = {c.name for c in insp_proj.artifact.columns}
    assert long_lat not in summary_col_names
    assert long_lat in proj_script
    assert long_lon in proj_script

    run_exported_script(ws.root / insp_proj.artifact.script_path, cwd=ws.root, site_dir=tmp_path / "site2")
    script_proj = gpd.read_parquet(ws.root / "points.parquet")
    tool_proj = ws.artifacts.read_table(insp_proj.artifact.uri)
    assert script_proj.crs == tool_proj.crs
    assert script_proj.geometry.iloc[0].x == pytest.approx(tool_proj.geometry.iloc[0].x, abs=1e-6)
    assert script_proj.geometry.iloc[0].y == pytest.approx(tool_proj.geometry.iloc[0].y, abs=1e-6)
    (ws.root / "points.parquet").unlink()

    # 3. Non-spatial Parquet table
    plain_df = pd.DataFrame({"region": ["North"] * 5, "count": [1, 2, 3, 4, 5]})
    plain_df.to_parquet(inputs_dir / "metrics.parquet")
    insp_tbl = run_inspect_dataset(ws, file_name="metrics.parquet")
    tbl_script = ws.artifacts.read_script(insp_tbl.artifact.uri)
    assert tbl_script is not None
    _assert_script_structure(tbl_script, workspace_root=ws.root)

    run_exported_script(ws.root / insp_tbl.artifact.script_path, cwd=ws.root, site_dir=tmp_path / "site3")
    script_tbl = pd.read_parquet(ws.root / "table.parquet")
    tool_tbl = ws.artifacts.read_table(insp_tbl.artifact.uri)
    pd.testing.assert_frame_equal(script_tbl, tool_tbl)

    # 4. Private marker CSV leaks zero marker values into script.py
    write_private_marker_csv(inputs_dir / "private_markers.csv")
    insp_priv = run_inspect_dataset(ws, file_name="private_markers.csv")
    priv_script = ws.artifacts.read_script(insp_priv.artifact.uri)
    assert priv_script is not None
    for marker in PRIVATE_MARKERS:
        assert marker not in priv_script

    # 5. Projected GeoJSON without crs member and GeoPackage without CRS
    proj_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "site_utm"},
                "geometry": {"type": "Point", "coordinates": [easting, northing]},
            }
        ],
    }
    import json

    (inputs_dir / "proj_no_crs.geojson").write_text(json.dumps(proj_geojson), encoding="utf-8")
    insp_gj = run_inspect_dataset(ws, file_name="proj_no_crs.geojson", crs="EPSG:32736")
    gj_script = ws.artifacts.read_script(insp_gj.artifact.uri)
    assert gj_script is not None
    _assert_script_structure(gj_script, workspace_root=ws.root)
    run_exported_script(ws.root / insp_gj.artifact.script_path, cwd=ws.root, site_dir=tmp_path / "site4")
    script_gj = gpd.read_parquet(ws.root / "points.parquet")
    tool_gj = ws.artifacts.read_table(insp_gj.artifact.uri)
    assert script_gj.geometry.iloc[0].x == pytest.approx(tool_gj.geometry.iloc[0].x, abs=1e-6)
    assert script_gj.geometry.iloc[0].y == pytest.approx(tool_gj.geometry.iloc[0].y, abs=1e-6)
    (ws.root / "points.parquet").unlink()

    no_crs_gpkg = gpd.GeoDataFrame({"name": ["p1"]}, geometry=[Point(30.05, -1.95)])
    no_crs_gpkg.to_file(inputs_dir / "no_crs.gpkg", driver="GPKG")
    insp_gpkg = run_inspect_dataset(ws, file_name="no_crs.gpkg", crs="EPSG:4326")
    gpkg_script = ws.artifacts.read_script(insp_gpkg.artifact.uri)
    assert gpkg_script is not None
    _assert_script_structure(gpkg_script, workspace_root=ws.root)
    run_exported_script(ws.root / insp_gpkg.artifact.script_path, cwd=ws.root, site_dir=tmp_path / "site5")
    script_gpkg = gpd.read_parquet(ws.root / "points.parquet")
    tool_gpkg = ws.artifacts.read_table(insp_gpkg.artifact.uri)
    assert script_gpkg.crs == tool_gpkg.crs
    assert script_gpkg.geometry.iloc[0].x == pytest.approx(tool_gpkg.geometry.iloc[0].x, abs=1e-6)
    (ws.root / "points.parquet").unlink()


def test_build_h3_view_buildings_only_script_omits_tif_processor_and_agrees(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    res = run_build_h3_view(
        ws,
        manifest,
        area="geoboundaries-rwa-sector",
        h3_resolution=7,
        metrics=["building_count"],
    )
    script_text = ws.artifacts.read_script(res.artifact.uri)
    assert script_text is not None
    assert "TifProcessor" not in script_text
    assert "POPULATION_FILE" not in script_text
    _assert_script_structure(script_text, workspace_root=ws.root)

    run_exported_script(ws.root / res.artifact.script_path, cwd=ws.root, site_dir=tmp_path / "site")
    script_df = pd.read_parquet(ws.root / "h3_view.parquet")
    tool_df = ws.artifacts.read_table(res.artifact.uri)
    pd.testing.assert_frame_equal(script_df, tool_df)


def test_script_and_tool_agree_on_naive_projected_buildings_zone_id_and_bowtie_polygon(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    from gigaspatial.core.io.local_data_store import LocalDataStore
    from gigaspatial.mcp.paths import hash_path_in_store
    from tests.mcp.conftest import write_coverage_geojson, write_manifest_json

    data_dir = tmp_path / "data"
    write_coverage_geojson(data_dir / "coverage" / "rwanda.geojson", l_shaped_coverage_polygon)

    # Buildings in UTM (EPSG:32736) with NO embedded CRS metadata AND a colliding 'zone_id' column
    pts_utm = gpd.GeoDataFrame(
        {"zone_id": ["collide_1", "collide_2", "collide_3"]},
        geometry=[Point(30.06, -1.90), Point(30.07, -1.90), Point(30.14, -1.90)],
        crs="EPSG:4326",
    ).to_crs("EPSG:32736")
    pts_naive = pts_utm.set_crs(None, allow_override=True)
    bld_path = data_dir / "buildings" / "naive_utm.parquet"
    bld_path.parent.mkdir(parents=True, exist_ok=True)
    pts_naive.to_parquet(bld_path)

    store = LocalDataStore(base_path=data_dir)
    write_manifest_json(
        data_dir,
        [
            {
                "dataset_id": "naive-utm-buildings",
                "kind": "buildings",
                "title": "Naive UTM Buildings",
                "licence": "ODbL-1.0",
                "attribution": "Test",
                "source_url": "https://example.org",
                "path": "buildings/naive_utm.parquet",
                "sha256": hash_path_in_store(store, "buildings/naive_utm.parquet"),
                "crs": "EPSG:32736",
                "year": 2024,
                "coverage_path": "coverage/rwanda.geojson",
                "coverage_label": "Rwanda",
            }
        ],
    )

    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    # Self-intersecting bowtie user polygon inside coverage
    bowtie = Polygon([(30.05, -1.95), (30.15, -1.85), (30.15, -1.95), (30.05, -1.85), (30.05, -1.95)])
    gpd.GeoDataFrame({"name": ["bowtie"]}, geometry=[bowtie], crs="EPSG:4326").to_file(
        ws.root / "inputs" / "bowtie.geojson", driver="GeoJSON"
    )
    insp = run_inspect_dataset(ws, file_name="bowtie.geojson")
    res = run_build_h3_view(
        ws,
        manifest,
        area=insp.artifact.uri,
        h3_resolution=7,
        metrics=["building_count"],
    )
    assert res.totals[0].in_area == 3.0
    assert res.top_cells is None

    run_exported_script(ws.root / res.artifact.script_path, cwd=ws.root, site_dir=tmp_path / "site")
    script_df = pd.read_parquet(ws.root / "h3_view.parquet")
    tool_df = ws.artifacts.read_table(res.artifact.uri)
    pd.testing.assert_frame_equal(script_df, tool_df)


def _assert_geodataframes_equal(actual: gpd.GeoDataFrame, expected: gpd.GeoDataFrame) -> None:
    assert list(actual.columns) == list(expected.columns)
    assert actual.crs == expected.crs
    assert actual.active_geometry_name == expected.active_geometry_name
    geom_col = expected.active_geometry_name
    pd.testing.assert_frame_equal(
        actual.drop(columns=[geom_col]),
        expected.drop(columns=[geom_col]),
    )
    assert actual.geometry.isna().tolist() == expected.geometry.isna().tolist()
    valid = ~expected.geometry.isna()
    for a_geom, e_geom in zip(actual.loc[valid].geometry, expected.loc[valid].geometry):
        assert a_geom.equals_exact(e_geom, tolerance=1e-9)


def test_three_step_chain_inspect_population_nearest_building_exports_one_runnable_script(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    ws_dir = tmp_path / "ws"
    data_dir = write_h3_data_bundle(ws_dir / "data", l_shaped_coverage_polygon)
    ws = Workspace(ws_dir)
    manifest = ws.load_manifest()

    # Private CSV with marker values, a >64-char column, and one missing-coordinate row
    long_col = "x_" + "MARKER_LONG_" * 6
    pd.DataFrame(
        {
            "school_id": [f"MARKER_ID_{i}" for i in range(6)],
            "school_name": [f"MARKER_NAME_{i}" for i in range(6)],
            "tier": ["public", "public", "public", "public", "public", "MARKER_RARE"],
            "budget": [10111, 20222, 30333, 40444, 50555, 60666],
            long_col: [1, 2, 3, 4, 5, 6],
            "latitude": [-1.905, -1.895, -1.885, -1.875, -1.915, None],
            "longitude": [30.085, 30.095, 30.105, 30.115, 30.125, 30.135],
        }
    ).to_csv(ws.root / "inputs" / "schools.csv", index=False)

    # Step 1: inspect_dataset
    step1 = run_inspect_dataset(ws, file_name="schools.csv")
    # Step 2: enrich_points with population_in_radius
    step2 = run_enrich_points(
        ws,
        manifest,
        points=step1.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=1000,
    )
    # Step 3: enrich_points with nearest_building
    step3 = run_enrich_points(
        ws,
        manifest,
        points=step2.artifact.uri,
        metrics=["nearest_building"],
    )

    script_text = ws.artifacts.read_script(step3.artifact.uri)
    assert script_text is not None
    tree = _assert_script_structure(script_text, workspace_root=ws.root)
    assert 'DATA_DIR = "data"' in script_text
    assert "schools.csv" in script_text
    assert "worldpop_2025_100m.tif" in script_text
    assert "rwa_centroids.parquet" in script_text
    assert "centroid" in (ast.get_docstring(tree) or "").lower()

    # Zero private row markers leak into the exported script
    for marker in PRIVATE_MARKERS:
        assert marker not in script_text

    # One named variable per artifact in topological order
    assigned_names = [
        node.targets[0].id
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    ]
    assert "points" in assigned_names
    assert "enriched_points" in assigned_names
    assert "enriched_points_2" in assigned_names

    # Re-rendering from stored step.json + summary.json is byte-for-byte deterministic
    assert render_artifact_script(ws, manifest, step3.artifact.uri) == script_text

    # Run the single exported script with external sockets blocked and read-only data_dir
    script_file = ws.root / step3.artifact.script_path
    with readonly_tree(data_dir):
        run_exported_script(script_file, cwd=ws.root, site_dir=tmp_path / "site")

    # Only the final artifact table is written; intermediate steps stay in memory
    assert not (ws.root / "points.parquet").exists()
    assert not (ws.root / "enriched_points.parquet").exists()
    script_gdf = gpd.read_parquet(ws.root / "enriched_points_2.parquet")
    tool_gdf = ws.artifacts.read_table(step3.artifact.uri)
    _assert_geodataframes_equal(script_gdf, tool_gdf)


def test_enrich_points_multi_radius_and_reenrich_chain_script_agrees(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    data_dir = write_h3_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    pd.DataFrame(
        {
            "school_id": [f"S{i}" for i in range(6)],
            "latitude": [-1.905, -1.895, -1.885, -1.875, -1.915, -1.925],
            "longitude": [30.085, 30.095, 30.105, 30.115, 30.125, 30.135],
        }
    ).to_csv(ws.root / "inputs" / "schools.csv", index=False)

    insp = run_inspect_dataset(ws, file_name="schools.csv")
    e1 = run_enrich_points(
        ws,
        manifest,
        points=insp.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=1000,
    )
    e2 = run_enrich_points(
        ws,
        manifest,
        points=e1.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=500,
    )
    e3 = run_enrich_points(
        ws,
        manifest,
        points=e2.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=1000,
    )

    script_text = ws.artifacts.read_script(e3.artifact.uri)
    assert script_text is not None
    _assert_script_structure(script_text, workspace_root=ws.root)
    assert "POPULATION_RADIUS_M = 1000.0" in script_text
    assert "POPULATION_RADIUS_M_2 = 500.0" in script_text
    # POPULATION_FILE is defined once and reused
    assert script_text.count("POPULATION_FILE =") == 1

    run_exported_script(
        ws.root / e3.artifact.script_path,
        cwd=ws.root,
        site_dir=tmp_path / "site",
    )
    script_gdf = gpd.read_parquet(ws.root / "enriched_points_3.parquet")
    tool_gdf = ws.artifacts.read_table(e3.artifact.uri)
    _assert_geodataframes_equal(script_gdf, tool_gdf)
    assert list(script_gdf.columns).count("population_1000m") == 1
    assert list(script_gdf.columns).count("population_500m") == 1


def test_enrich_points_wide_extent_avoids_epsg3857_and_script_agrees(
    tmp_path: Path,
):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    from gigaspatial.core.io.local_data_store import LocalDataStore
    from gigaspatial.mcp.paths import hash_path_in_store
    from tests.mcp.conftest import write_coverage_geojson, write_manifest_json

    # Wide 10-degree longitude coverage (> 6 deg UTM threshold)
    wide_poly = Polygon([(20.0, -2.0), (30.0, -2.0), (30.0, 0.0), (20.0, 0.0), (20.0, -2.0)])
    data_dir = tmp_path / "data"
    write_coverage_geojson(data_dir / "coverage" / "wide.geojson", wide_poly)
    pop_path = data_dir / "population" / "wide_pop.tif"
    pop_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((20, 100), 25.0, dtype=np.float32)
    with rasterio.open(
        pop_path,
        "w",
        driver="GTiff",
        height=20,
        width=100,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(20.0, 0.0, 0.1, 0.1),
        nodata=-99999.0,
    ) as dst:
        dst.write(arr, 1)

    store = LocalDataStore(base_path=data_dir)
    write_manifest_json(
        data_dir,
        [
            {
                "dataset_id": "wide-pop",
                "kind": "population",
                "title": "Wide Population",
                "licence": "CC-BY-4.0",
                "attribution": "Test",
                "source_url": "https://example.org",
                "path": "population/wide_pop.tif",
                "sha256": hash_path_in_store(store, "population/wide_pop.tif"),
                "crs": "EPSG:4326",
                "unit": "people",
                "nodata": -99999.0,
                "year": 2025,
                "resolution_m": 100.0,
                "coverage_path": "coverage/wide.geojson",
                "coverage_label": "WideRegion",
            }
        ],
    )

    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()
    pd.DataFrame(
        {
            "site_id": ["W1", "W2", "W3", "W4", "W5"],
            "latitude": [-1.0, -1.0, -1.0, -1.0, -1.0],
            "longitude": [21.0, 23.0, 25.0, 27.0, 29.0],
        }
    ).to_csv(ws.root / "inputs" / "wide_pts.csv", index=False)

    insp = run_inspect_dataset(ws, file_name="wide_pts.csv")
    res = run_enrich_points(
        ws,
        manifest,
        points=insp.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=5000,
    )

    script_text = ws.artifacts.read_script(res.artifact.uri)
    assert script_text is not None
    _assert_script_structure(script_text, workspace_root=ws.root)
    assert "3857" not in script_text
    assert "+proj=aeqd" in script_text

    run_exported_script(
        ws.root / res.artifact.script_path,
        cwd=ws.root,
        site_dir=tmp_path / "site",
    )
    script_gdf = gpd.read_parquet(ws.root / "enriched_points.parquet")
    tool_gdf = ws.artifacts.read_table(res.artifact.uri)
    _assert_geodataframes_equal(script_gdf, tool_gdf)

    # Also test private bbox rounding boundary (raw span 5.92 deg <= 6.0, rounded 6.1 deg > 6.0):
    # tool and script must both select AEQD and agree identically.
    pd.DataFrame(
        {
            "site_id": ["B1", "B2", "B3", "B4", "B5"],
            "latitude": [-1.0, -1.0, -1.0, -1.0, -1.0],
            "longitude": [20.09, 21.5, 23.0, 24.5, 26.01],
        }
    ).to_csv(ws.root / "inputs" / "boundary_pts.csv", index=False)
    insp_b = run_inspect_dataset(ws, file_name="boundary_pts.csv")
    res_b = run_enrich_points(
        ws,
        manifest,
        points=insp_b.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=5000,
    )
    script_b = ws.artifacts.read_script(res_b.artifact.uri)
    assert script_b is not None
    assert "+proj=aeqd" in script_b
    (ws.root / "enriched_points.parquet").unlink()
    run_exported_script(
        ws.root / res_b.artifact.script_path,
        cwd=ws.root,
        site_dir=tmp_path / "site2",
    )
    _assert_geodataframes_equal(
        gpd.read_parquet(ws.root / "enriched_points.parquet"),
        ws.artifacts.read_table(res_b.artifact.uri),
    )


def _assert_networks_equal(actual: SpatialNetwork, expected: SpatialNetwork) -> None:
    assert actual.directed == expected.directed
    assert actual.crs == expected.crs
    assert actual.weight == expected.weight
    pd.testing.assert_frame_equal(actual.nodes, expected.nodes)
    pd.testing.assert_frame_equal(
        actual.edges.drop(columns=["geometry"], errors="ignore"),
        expected.edges.drop(columns=["geometry"], errors="ignore"),
    )
    actual_geoms = actual.edges_gdf.geometry
    expected_geoms = expected.edges_gdf.geometry
    assert actual_geoms.isna().tolist() == expected_geoms.isna().tolist()
    valid = ~expected_geoms.isna()
    for a_geom, e_geom in zip(actual_geoms.loc[valid], expected_geoms.loc[valid]):
        assert a_geom.equals_exact(e_geom, tolerance=1e-9)


def test_analyze_road_network_travel_time_script_executes_and_agrees(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    block_roads_optional_deps(monkeypatch)

    ws_dir = tmp_path / "ws"
    data_dir = write_roads_data_bundle(ws_dir / "data", l_shaped_coverage_polygon)
    ws = Workspace(ws_dir)
    manifest = ws.load_manifest()

    # Private origins CSV with markers, 1 far point (> 2 km from road), and 1 missing coord
    pd.DataFrame(
        {
            "school_id": [f"MARKER_ID_{i}" for i in range(8)],
            "school_name": [f"MARKER_NAME_{i}" for i in range(8)],
            "tier": ["public"] * 7 + ["MARKER_RARE"],
            "latitude": [
                -1.9445,
                -1.9465,
                -1.9485,
                -1.9515,
                -1.9535,
                -1.9565,
                -1.9500,
                None,
            ],
            "longitude": [
                30.0585,
                30.0625,
                30.0665,
                30.0605,
                30.0695,
                30.0645,
                30.1500,
                30.0625,
            ],
        }
    ).to_csv(ws.root / "inputs" / "schools.csv", index=False)
    pd.DataFrame(
        {
            "clinic_id": ["CLN_0", "CLN_1", "CLN_2"],
            "latitude": [-1.9490, -1.9450, -1.9550],
            "longitude": [30.0610, 30.0680, 30.0650],
        }
    ).to_csv(ws.root / "inputs" / "clinics.csv", index=False)

    orig = run_inspect_dataset(ws, file_name="schools.csv")
    targ = run_inspect_dataset(ws, file_name="clinics.csv")
    res = run_analyze_road_network(
        ws,
        manifest,
        origins=orig.artifact.uri,
        targets=targ.artifact.uri,
        minimise="travel_time",
        nearest_k=2,
        max_travel_time_min=10.0,
        default_speed_kph=25.0,
    )

    routes_script = ws.artifacts.read_script(res.routes.uri)
    network_script = ws.artifacts.read_script(res.network.uri)
    assert routes_script is not None and network_script is not None

    tree = _assert_script_structure(routes_script, workspace_root=ws.root)
    _assert_script_structure(network_script, workspace_root=ws.root)
    assert 'DATA_DIR = "data"' in routes_script
    assert 'ROADS_PATH = "roads/kigali"' in routes_script
    assert "MAX_INSERT_DISTANCE_M = 2000.0" in routes_script
    assert "DEFAULT_SPEED_KPH = 25.0" in routes_script
    assert "CONNECTION_SPEED_KPH = 5.0" in routes_script
    assert "MAX_TRAVEL_TIME_MIN = 10.0" in routes_script

    for marker in PRIVATE_MARKERS:
        assert marker not in routes_script
        assert marker not in network_script

    # Re-rendering from stored step.json + summary.json is byte-for-byte deterministic
    assert render_artifact_script(ws, manifest, res.routes.uri) == routes_script
    assert render_artifact_script(ws, manifest, res.network.uri) == network_script

    assigned_names = {
        node.targets[0].id
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    }
    assert {"points", "points_2", "roads", "routes"}.issubset(assigned_names)

    # Execute BOTH exported scripts (routes and network) with sockets blocked,
    # osmnx/osmium blocked, and read-only data_dir.
    tool_routes = ws.artifacts.read_table(res.routes.uri)
    tool_net = SpatialNetwork.load(ws.root / res.network.data_path)
    with readonly_tree(data_dir):
        proc = run_exported_script(
            ws.root / res.routes.script_path,
            cwd=ws.root,
            site_dir=tmp_path / "site",
        )
        assert not (ws.root / "points.parquet").exists()
        assert not (ws.root / "points_2.parquet").exists()
        pd.testing.assert_frame_equal(pd.read_parquet(ws.root / "routes.parquet"), tool_routes)
        _assert_networks_equal(SpatialNetwork.load(ws.root / "network"), tool_net)

        (ws.root / "routes.parquet").unlink()
        shutil.rmtree(ws.root / "network")
        run_exported_script(
            ws.root / res.network.script_path,
            cwd=ws.root,
            site_dir=tmp_path / "site_net",
        )
        pd.testing.assert_frame_equal(pd.read_parquet(ws.root / "routes.parquet"), tool_routes)
        _assert_networks_equal(SpatialNetwork.load(ws.root / "network"), tool_net)

    assert f"Origins: {res.origin_count}, without target: {res.origins_without_target}" in proc.stdout
    assert res.median_distance_m is not None
    assert res.median_travel_time_min is not None
    assert _extract_printed_number(proc.stdout, "Median distance (m):") == pytest.approx(
        round(res.median_distance_m, 1), abs=0.11
    )
    assert _extract_printed_number(proc.stdout, "Median travel time (min):") == pytest.approx(
        round(res.median_travel_time_min, 2), abs=0.011
    )


def test_analyze_road_network_distance_same_uri_and_enriched_chain_scripts_agree(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    block_roads_optional_deps(monkeypatch)

    # Separate --data-dir outside workspace with population + buildings + roads
    data_dir = write_h3_data_bundle(
        tmp_path / "data",
        l_shaped_coverage_polygon,
        include_roads=True,
    )
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    pd.DataFrame(
        {
            "school_id": [f"S{i}" for i in range(6)],
            "latitude": [-1.9445, -1.9465, -1.9485, -1.9515, -1.9535, -1.9565],
            "longitude": [30.0585, 30.0625, 30.0665, 30.0605, 30.0695, 30.0645],
        }
    ).to_csv(ws.root / "inputs" / "schools.csv", index=False)
    pd.DataFrame(
        {
            "clinic_id": ["C0", "C1", "C2"],
            "latitude": [-1.9490, -1.9450, -1.9550],
            "longitude": [30.0610, 30.0680, 30.0650],
        }
    ).to_csv(ws.root / "inputs" / "clinics.csv", index=False)

    orig = run_inspect_dataset(ws, file_name="schools.csv")
    targ = run_inspect_dataset(ws, file_name="clinics.csv")

    # 1. minimise="distance" with max_distance_km and same URI (origins == targets)
    same_res = run_analyze_road_network(
        ws,
        manifest,
        origins=orig.artifact.uri,
        targets=orig.artifact.uri,
        minimise="distance",
        nearest_k=2,
        max_distance_km=1.2,
    )
    same_script = ws.artifacts.read_script(same_res.routes.uri)
    assert same_script is not None
    _assert_script_structure(same_script, workspace_root=ws.root)
    assert 'DATA_DIR = "../data"' in same_script
    assert "MAX_DISTANCE_KM = 1.2" in same_script
    assert "DEFAULT_SPEED_KPH" not in same_script
    assert "_connected_targets = _connected_origins" in same_script

    run_exported_script(
        ws.root / same_res.routes.script_path,
        cwd=ws.root,
        site_dir=tmp_path / "site_same",
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(ws.root / "routes.parquet"),
        ws.artifacts.read_table(same_res.routes.uri),
    )
    _assert_networks_equal(
        SpatialNetwork.load(ws.root / "network"),
        SpatialNetwork.load(ws.root / same_res.network.data_path),
    )

    # 2. Multi-step chain: inspect -> enrich_points -> analyze_road_network
    enriched = run_enrich_points(
        ws,
        manifest,
        points=orig.artifact.uri,
        metrics=["population_in_radius"],
        radius_m=500,
    )
    chained = run_analyze_road_network(
        ws,
        manifest,
        origins=enriched.artifact.uri,
        targets=targ.artifact.uri,
        minimise="distance",
        nearest_k=1,
    )
    chain_script = ws.artifacts.read_script(chained.routes.uri)
    assert chain_script is not None
    _assert_script_structure(chain_script, workspace_root=ws.root)
    assert chain_script.count("DATA_DIR =") == 1
    assert render_artifact_script(ws, manifest, chained.routes.uri) == chain_script

    run_exported_script(
        ws.root / chained.routes.script_path,
        cwd=ws.root,
        site_dir=tmp_path / "site_chain",
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(ws.root / "routes.parquet"),
        ws.artifacts.read_table(chained.routes.uri),
    )
    _assert_networks_equal(
        SpatialNetwork.load(ws.root / "network"),
        SpatialNetwork.load(ws.root / chained.network.data_path),
    )


def _assert_rf_script_matches_result(
    *,
    ws: Workspace,
    res,
    stdout: str,
) -> None:
    pd.testing.assert_frame_equal(
        pd.read_parquet(ws.root / "profile.parquet"),
        ws.artifacts.read_table(res.profile.uri),
    )
    assert f"Status: {res.status} (line of sight: {res.line_of_sight})" in stdout
    assert _extract_printed_number(stdout, "Distance (km):") == pytest.approx(
        round(res.distance_km, 3), abs=0.0011
    )
    assert _extract_printed_number(stdout, "FSPL (dB):") == pytest.approx(
        round(res.fspl_db, 2), abs=0.011
    )
    assert _extract_printed_number(stdout, "Path loss (dB):") == pytest.approx(
        round(res.path_loss_db, 2), abs=0.011
    )
    assert _extract_printed_number(stdout, "RX power (dBm):") == pytest.approx(
        round(res.rx_power_dbm, 2), abs=0.011
    )
    assert _extract_printed_number(stdout, "Fade margin (dB):") == pytest.approx(
        round(res.fade_margin_db, 2), abs=0.011
    )
    assert _extract_printed_number(stdout, "Availability (%):") == pytest.approx(
        round(res.availability_pct, 5), abs=0.000011
    )


def test_evaluate_rf_link_scripts_execute_and_agree_without_itur(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
):
    block_itur_optional_dep(monkeypatch)

    ws_dir = tmp_path / "ws"
    data_dir = write_elevation_data_bundle(ws_dir / "data", l_shaped_coverage_polygon)
    ws = Workspace(ws_dir)
    manifest = ws.load_manifest()

    # 1. itu_p526 with default workspace/data layout
    p526_res = run_evaluate_rf_link(
        ws,
        manifest,
        tx_lat=-1.9658,
        tx_lon=30.0392,
        rx_lat=-1.9500,
        rx_lon=30.0600,
        tx_height_m=20.0,
        rx_height_m=15.0,
        frequency_mhz=5800.0,
        tx_power_dbm=23.0,
        tx_gain_dbi=25.0,
        rx_gain_dbi=25.0,
        rx_sensitivity_dbm=-80.0,
        propagation_model="itu_p526",
        polarization="V",
    )

    p526_script = ws.artifacts.read_script(p526_res.profile.uri)
    assert p526_script is not None
    _assert_script_structure(p526_script, workspace_root=ws.root)
    assert 'DATA_DIR = "data"' in p526_script
    assert 'ELEVATION_PATH = "elevation/srtm"' in p526_script
    assert "downloader=False" in p526_script
    assert 'PROPAGATION_MODEL = "itu_p526"' in p526_script
    assert "P1812_TIME_PCT" not in p526_script
    assert render_artifact_script(ws, manifest, p526_res.profile.uri) == p526_script

    with readonly_tree(data_dir):
        proc = run_exported_script(
            ws.root / p526_res.profile.script_path,
            cwd=ws.root,
            site_dir=tmp_path / "site_p526",
            block_itur=True,
        )
    _assert_rf_script_matches_result(ws=ws, res=p526_res, stdout=proc.stdout)

    # 2. p1812 with separate --data-dir outside workspace
    sep_data_dir = write_elevation_data_bundle(tmp_path / "ext_data", l_shaped_coverage_polygon)
    sep_ws = Workspace(tmp_path / "ws_p1812", data_dir=sep_data_dir)
    sep_manifest = sep_ws.load_manifest()
    p1812_res = run_evaluate_rf_link(
        sep_ws,
        sep_manifest,
        tx_lat=-1.9658,
        tx_lon=30.0392,
        rx_lat=-1.9500,
        rx_lon=30.0600,
        tx_height_m=20.0,
        rx_height_m=15.0,
        frequency_mhz=2400.0,
        tx_power_dbm=23.0,
        tx_gain_dbi=20.0,
        rx_gain_dbi=20.0,
        rx_sensitivity_dbm=-85.0,
        propagation_model="p1812",
        polarization="H",
    )

    p1812_script = sep_ws.artifacts.read_script(p1812_res.profile.uri)
    assert p1812_script is not None
    _assert_script_structure(p1812_script, workspace_root=sep_ws.root)
    assert 'DATA_DIR = "../ext_data"' in p1812_script
    assert 'PROPAGATION_MODEL = "p1812"' in p1812_script
    assert "P1812_TIME_PCT = 50.0" in p1812_script
    assert "P1812_LOCATION_PCT = 50.0" in p1812_script
    assert "P1812_SIGMA_LOCATION_DB = 0.0" in p1812_script
    assert render_artifact_script(sep_ws, sep_manifest, p1812_res.profile.uri) == p1812_script

    with readonly_tree(sep_data_dir):
        proc_p1812 = run_exported_script(
            sep_ws.root / p1812_res.profile.script_path,
            cwd=sep_ws.root,
            site_dir=tmp_path / "site_p1812",
            block_itur=True,
        )
    _assert_rf_script_matches_result(ws=sep_ws, res=p1812_res, stdout=proc_p1812.stdout)


def test_evaluate_rf_link_scripts_execute_and_agree_with_itur(
    tmp_path: Path,
    l_shaped_coverage_polygon: Polygon,
):
    pytest.importorskip("itur")

    data_dir = write_elevation_data_bundle(tmp_path / "data", l_shaped_coverage_polygon)
    ws = Workspace(tmp_path / "ws", data_dir=data_dir)
    manifest = ws.load_manifest()

    for model, freq in (("itu_p526", 18_000.0), ("p1812", 2400.0)):
        res = run_evaluate_rf_link(
            ws,
            manifest,
            tx_lat=-1.9658,
            tx_lon=30.0392,
            rx_lat=-1.9500,
            rx_lon=30.0600,
            tx_height_m=20.0,
            rx_height_m=15.0,
            frequency_mhz=freq,
            tx_power_dbm=23.0,
            tx_gain_dbi=25.0,
            rx_gain_dbi=25.0,
            rx_sensitivity_dbm=-80.0,
            propagation_model=model,  # type: ignore[arg-type]
            polarization="V",
        )
        script_text = ws.artifacts.read_script(res.profile.uri)
        assert script_text is not None
        _assert_script_structure(script_text, workspace_root=ws.root)

        if (ws.root / "profile.parquet").exists():
            (ws.root / "profile.parquet").unlink()

        with readonly_tree(data_dir):
            proc = run_exported_script(
                ws.root / res.profile.script_path,
                cwd=ws.root,
                site_dir=tmp_path / f"site_itur_{model}",
                block_itur=False,
            )
        _assert_rf_script_matches_result(ws=ws, res=res, stdout=proc.stdout)
