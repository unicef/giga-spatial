"""Tests for MCP error formatting and contract models (without the mcp package)."""

from __future__ import annotations

import ast
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

import gigaspatial.mcp as mcp_pkg
from gigaspatial.mcp.errors import McpToolError
from gigaspatial.mcp.models import (
    ARTIFACT_URI_PATTERN,
    MAX_GRID_CELLS,
    MAX_ORIGINS,
    MIN_VALUES_FOR_STATS,
    SCHEMA_VERSION,
    TOOL_ANNOTATIONS,
    TOP_CELL_COUNT,
    AreaTotal,
    ArtifactSummary,
    CatalogEntry,
    CatalogResult,
    ColumnInfo,
    ColumnStats,
    DataManifest,
    DatasetUsed,
    EnrichPointsResult,
    H3ViewResult,
    InspectResult,
    ManifestEntry,
    RfLinkResult,
    RoadNetworkResult,
    StepRecord,
    ToolWarning,
    TopCell,
    TopCells,
)


def _sample_summary(*, private: bool, row_count: int = 10, columns: list[ColumnInfo] | None = None) -> ArtifactSummary:
    return ArtifactSummary(
        uri="gigaspatial://artifacts/0123456789abcdef",
        kind="h3_view",
        title="Population on H3 cells",
        private=private,
        data_path="artifacts/0123456789abcdef/data.parquet",
        media_type="application/vnd.apache.parquet",
        row_count=row_count,
        geometry_type="H3",
        crs="EPSG:4326",
        bbox=(30.0, -2.0, 30.2, -1.8),
        columns=columns if columns is not None else [],
        derived_from=["worldpop-rwa-2025-100m"],
    )


def _imported_module_names(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


def test_mcp_package_is_not_imported():
    pkg_dir = Path(mcp_pkg.__file__).parent
    for py_file in sorted(pkg_dir.glob("*.py")):
        if py_file.name == "server.py":
            continue
        for mod in _imported_module_names(py_file):
            assert mod != "mcp" and not mod.startswith("mcp."), (
                f"{py_file.name} imports {mod}"
            )

    code = (
        "import sys; import gigaspatial.mcp as m; "
        "[getattr(m, name) for name in m.__all__]; "
        "print('mcp' in sys.modules, 'gigaspatial.mcp.fetch' in sys.modules)"
    )
    proc = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "False False"


def test_mcp_optional_extra_registered_in_pyproject():
    pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    extras = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    assert "mcp" in extras
    assert extras["mcp"] == ["mcp>=2.4,<3"]
    assert "giga-spatial[mcp]" in extras["all"]


def _imports_fetch_module(py_file: Path) -> bool:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "gigaspatial.mcp.fetch" or alias.name.startswith(
                    "gigaspatial.mcp.fetch."
                ):
                    return True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "gigaspatial.mcp.fetch" or mod.startswith("gigaspatial.mcp.fetch."):
                return True
            if node.level > 0 and (mod == "fetch" or mod.startswith("fetch.")):
                return True
            if mod in ("", "gigaspatial.mcp") and any(
                alias.name == "fetch" for alias in node.names
            ):
                return True
        elif isinstance(node, ast.Call):
            func = node.func
            fn_name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else None
            )
            if fn_name in ("import_module", "__import__") and node.args:
                arg0 = node.args[0]
                if (
                    isinstance(arg0, ast.Constant)
                    and isinstance(arg0.value, str)
                    and "fetch" in arg0.value.split(".")
                ):
                    return True
    return False


def test_mcp_package_has_no_download_or_handler_imports():
    pkg_dir = Path(mcp_pkg.__file__).parent
    forbidden = (
        "gigaspatial.handlers",
        "gigaspatial.fetchers",
        "gigaspatial.image_downloaders",
        "requests",
        "httpx",
        "urllib",
    )
    for py_file in sorted(pkg_dir.glob("*.py")):
        if py_file.name == "fetch.py":
            continue
        for mod in _imported_module_names(py_file):
            for bad in forbidden:
                assert not mod.startswith(bad), f"{py_file.name} imports {mod}"
        if py_file.name != "__main__.py":
            assert not _imports_fetch_module(py_file), (
                f"{py_file.name} must not import gigaspatial.mcp.fetch"
            )

    # Explicitly verify server.py and tools.py stay isolated from fetch.py
    assert not _imports_fetch_module(pkg_dir / "server.py")
    assert not _imports_fetch_module(pkg_dir / "tools.py")

    # _stdio.py must stay stdlib-only so __main__.py can protect fd 1 before geospatial imports
    stdio_imports = set(_imported_module_names(pkg_dir / "_stdio.py"))
    assert stdio_imports <= sys.stdlib_module_names | {"__future__", "collections.abc"}


def test_mcp_lazy_exports_and_type_checking_match():
    tree = ast.parse(Path(mcp_pkg.__file__).read_text(encoding="utf-8"))
    type_checking_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING":
            for stmt in node.body:
                type_checking_names.update(alias.name for alias in stmt.names)
    assert type_checking_names == set(mcp_pkg.__all__)
    for name in mcp_pkg.__all__:
        assert getattr(mcp_pkg, name) is not None


def test_contract_constants_and_tool_annotations():
    assert SCHEMA_VERSION == "1"
    assert MAX_GRID_CELLS == 50_000
    assert MAX_ORIGINS == 1_000
    assert MIN_VALUES_FOR_STATS == 5
    assert TOP_CELL_COUNT == 5
    assert ARTIFACT_URI_PATTERN == r"^gigaspatial://artifacts/[0-9a-f]{16}$"

    assert set(TOOL_ANNOTATIONS) == {
        "list_catalog",
        "inspect_dataset",
        "build_h3_view",
        "enrich_points",
        "analyze_road_network",
        "evaluate_rf_link",
    }
    assert TOOL_ANNOTATIONS["list_catalog"]["readOnlyHint"] is True
    for name, hints in TOOL_ANNOTATIONS.items():
        assert hints["destructiveHint"] is False
        assert hints["idempotentHint"] is True
        assert hints["openWorldHint"] is False
        if name != "list_catalog":
            assert hints["readOnlyHint"] is False


def test_mcp_tool_error_formatting():
    err = McpToolError(
        "out_of_coverage",
        "The area is outside Rwanda, the only place with population data here",
        "Call list_catalog to see what is available.",
    )
    assert (
        str(err)
        == "out_of_coverage: The area is outside Rwanda, the only place with population data here. "
        "Call list_catalog to see what is available."
    )

    err_with_dot = McpToolError("invalid_file", "File is missing.", "Place it in inputs/.")
    assert str(err_with_dot) == "invalid_file: File is missing. Place it in inputs/."

    err_no_hint = McpToolError("internal_error", "An unexpected error occurred.")
    assert str(err_no_hint) == "internal_error: An unexpected error occurred."


def test_models_forbid_extra_fields():
    with pytest.raises(ValidationError):
        ToolWarning(code="crs_assumed", message="Assumed EPSG:4326", extra_field=1)  # type: ignore[call-arg]


def test_artifact_summary_rejects_invalid_uri():
    with pytest.raises(ValidationError):
        ArtifactSummary(
            uri="gigaspatial://artifacts/not-hex",
            kind="table",
            title="Bad URI",
            private=False,
            data_path="artifacts/not-hex/data.parquet",
            media_type="application/vnd.apache.parquet",
            row_count=1,
            columns=[],
        )


def test_artifact_summary_enforces_median_for_public_with_fewer_than_5_values():
    col = ColumnInfo(
        name="population",
        dtype="float64",
        null_count=1,
        stats=ColumnStats(sum=100.0, mean=25.0, median=20.0, min=10.0, max=40.0),
    )
    with pytest.raises(ValidationError, match="median must be null"):
        _sample_summary(private=False, row_count=5, columns=[col])

    # Allowed when median is null for 4 non-null values
    ok_col = ColumnInfo(
        name="population",
        dtype="float64",
        null_count=1,
        stats=ColumnStats(sum=100.0, mean=25.0, median=None, min=10.0, max=40.0),
    )
    summary = _sample_summary(private=False, row_count=5, columns=[ok_col])
    assert summary.columns[0].stats is not None
    assert summary.columns[0].stats.median is None


def test_artifact_summary_enforces_private_stats_rules():
    # Private min/max forbidden even with >= 5 values
    with pytest.raises(ValidationError, match="max, min must be null"):
        _sample_summary(
            private=True,
            row_count=10,
            columns=[
                ColumnInfo(
                    name="students",
                    dtype="int64",
                    null_count=0,
                    stats=ColumnStats(sum=500.0, mean=50.0, median=48.0, min=10.0, max=90.0),
                )
            ],
        )

    # Private sum/mean/median forbidden with < 5 non-null values
    with pytest.raises(ValidationError, match="mean, median, sum must be null"):
        _sample_summary(
            private=True,
            row_count=6,
            columns=[
                ColumnInfo(
                    name="students",
                    dtype="int64",
                    null_count=2,
                    stats=ColumnStats(sum=100.0, mean=25.0, median=25.0),
                )
            ],
        )

    # Private sum/mean/median allowed with >= 5 non-null values and null min/max
    ok = _sample_summary(
        private=True,
        row_count=5,
        columns=[
            ColumnInfo(
                name="students",
                dtype="int64",
                null_count=0,
                stats=ColumnStats(sum=250.0, mean=50.0, median=45.0),
            )
        ],
    )
    assert ok.columns[0].stats == ColumnStats(sum=250.0, mean=50.0, median=45.0)


def test_artifact_summary_enforces_values_k_anonymity_and_cardinality():
    # More than 20 distinct values rejected
    too_many = {f"v{i}": 5 for i in range(21)}
    with pytest.raises(ValidationError, match="at most 20"):
        _sample_summary(
            private=False,
            row_count=105,
            columns=[ColumnInfo(name="cat", dtype="string", null_count=0, values=too_many)],
        )

    # Private value with count < 5 rejected
    with pytest.raises(ValidationError, match="at least 5"):
        _sample_summary(
            private=True,
            row_count=14,
            columns=[ColumnInfo(name="cat", dtype="string", null_count=0, values={"a": 10, "b": 4})],
        )

    # Public value with count < 5 allowed
    pub = _sample_summary(
        private=False,
        row_count=14,
        columns=[ColumnInfo(name="cat", dtype="string", null_count=0, values={"a": 10, "b": 4})],
    )
    assert pub.columns[0].values == {"a": 10, "b": 4}


def test_h3_view_result_rejects_top_cells_when_private():
    private_summary = _sample_summary(private=True)
    top = [TopCells(metric="population", cells=[TopCell(zone_id="876ad8135ffffff", value=1000.0)])]
    totals = [AreaTotal(metric="population", unit="people", in_area=1000.0, in_cells=1050.0)]
    datasets = [DatasetUsed(dataset_id="worldpop-rwa-2025-100m", year=2025, resolution_m=100.0, attribution="WorldPop")]

    with pytest.raises(ValidationError, match="top_cells must be null for a private artifact"):
        H3ViewResult(
            artifact=private_summary,
            h3_resolution=7,
            area_km2=10.0,
            cell_count=2,
            totals=totals,
            top_cells=top,
            datasets=datasets,
        )

    # Allowed when top_cells is None for private, or non-None for public
    H3ViewResult(
        artifact=private_summary,
        h3_resolution=7,
        area_km2=10.0,
        cell_count=2,
        totals=totals,
        top_cells=None,
        datasets=datasets,
    )
    public_result = H3ViewResult(
        artifact=_sample_summary(private=False),
        h3_resolution=7,
        area_km2=10.0,
        cell_count=2,
        totals=totals,
        top_cells=top,
        datasets=datasets,
    )
    assert public_result.top_cells is not None


def test_other_contract_result_models_construct():
    summary = _sample_summary(private=True)
    datasets = [DatasetUsed(dataset_id="rwa-roads", attribution="OSM")]

    InspectResult(artifact=summary)
    EnrichPointsResult(artifact=summary, point_count=10, radius_m=1000.0, datasets=datasets)
    RoadNetworkResult(
        routes=summary,
        network=summary.model_copy(update={"kind": "network", "media_type": "inode/directory"}),
        minimise="distance",
        origin_count=10,
        origins_without_target=1,
        median_distance_m=500.0,
        datasets=datasets,
    )
    RfLinkResult(
        profile=summary.model_copy(update={"kind": "profile"}),
        status="clear",
        propagation_model="itu_p526",
        distance_km=5.0,
        fspl_db=110.0,
        path_loss_db=112.0,
        rx_power_dbm=-60.0,
        fade_margin_db=20.0,
        gas_loss_db=0.1,
        rain_loss_001_db=0.2,
        availability_pct=99.99,
        availability_scope="multipath_and_rain",
        refractivity_source="itu-r-p453",
        line_of_sight=True,
        datasets=datasets,
    )
    CatalogResult(
        datasets=[
            CatalogEntry(
                dataset_id="worldpop-rwa-2025-100m",
                kind="population",
                title="WorldPop Rwanda 2025",
                coverage="Rwanda",
                coverage_bbox=(28.86, -2.84, 30.90, -1.05),
                year=2025,
                resolution_m=100.0,
                crs="EPSG:4326",
                unit="people",
                nodata=-99999.0,
                licence="CC-BY-4.0",
                attribution="WorldPop",
            )
        ]
    )


def test_manifest_entry_and_step_record_models():
    entry = ManifestEntry(
        dataset_id="worldpop-rwa-2025-100m",
        kind="population",
        title="WorldPop Rwanda 2025",
        licence="CC-BY-4.0",
        attribution="WorldPop",
        source_url="https://example.org/worldpop.tif",
        path="population/worldpop.tif",
        sha256="a" * 64,
        crs="EPSG:4326",
        unit="people",
        nodata=-99999.0,
        year=2025,
        resolution_m=100.0,
        coverage_path="coverage/rwanda.geojson",
        coverage_label="Rwanda",
    )
    manifest = DataManifest(datasets=[entry])
    assert manifest.datasets[0].dataset_id == "worldpop-rwa-2025-100m"

    # Non-numeric authority codes such as OGC:CRS84 are valid authority codes
    ogc_entry = entry.model_copy(update={"dataset_id": "rwa-adm0", "kind": "boundary", "crs": "OGC:CRS84"})
    assert ogc_entry.crs == "OGC:CRS84"

    # Raster without unit is rejected
    with pytest.raises(ValidationError, match="unit"):
        ManifestEntry(
            dataset_id="srtm-rwa",
            kind="elevation",
            title="SRTM Rwanda",
            licence="Public domain",
            attribution="NASA JPL",
            source_url="https://example.org/srtm.tif",
            path="elevation/srtm.tif",
            sha256="b" * 64,
            crs="EPSG:4326",
            coverage_path="coverage/rwanda.geojson",
            coverage_label="Rwanda",
        )

    # Buildings must be .npz centroids in WGS84, and nothing else may be .npz
    npz_fields = {
        **entry.model_dump(),
        "dataset_id": "vida-rwa-buildings",
        "kind": "buildings",
        "path": "buildings/rwa_centroids.npz",
    }
    assert ManifestEntry(**npz_fields).path.endswith(".npz")
    for bad, problem in (
        ({"path": "buildings/rwa_centroids.parquet"}, "fetch buildings again"),
        ({"crs": "EPSG:32736"}, "with crs 'EPSG:4326'"),
        ({"kind": "boundary"}, "must have kind 'buildings'"),
    ):
        with pytest.raises(ValidationError, match=problem):
            ManifestEntry(**{**npz_fields, **bad})

    # Duplicate dataset_id rejected
    with pytest.raises(ValidationError, match="Duplicate dataset_id"):
        DataManifest(datasets=[entry, entry])

    step = StepRecord(
        tool="inspect_dataset",
        arguments={"file_name": "schools.csv"},
        inputs={"file": "c" * 64},
        library_version="0.15.0",
    )
    assert step.tool == "inspect_dataset"
