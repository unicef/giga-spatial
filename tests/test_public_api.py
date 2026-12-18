import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

PUBLIC_PACKAGES = [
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
]

LAZY_PACKAGES = [
    "gigaspatial",
    "gigaspatial.handlers",
    "gigaspatial.fetchers",
    "gigaspatial.fetchers.osm",
    "gigaspatial.processing.elevation",
    "gigaspatial.processing.rf",
]


@pytest.mark.parametrize("package", PUBLIC_PACKAGES)
def test_every_public_name_resolves(package):
    module = importlib.import_module(package)
    for name in module.__all__:
        assert getattr(module, name) is not None, f"{package}.{name}"


@pytest.mark.parametrize("package", LAZY_PACKAGES)
def test_type_checking_imports_match_lazy_exports(package):
    module = importlib.import_module(package)
    tree = ast.parse(Path(module.__file__).read_text())
    type_checking_names = set()
    for node in tree.body:
        if isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING":
            for stmt in node.body:
                type_checking_names.update(alias.name for alias in stmt.names)
    assert type_checking_names == set(module.__all__) - {"__version__"}


def test_unknown_attribute_raises_attribute_error():
    import gigaspatial

    with pytest.raises(AttributeError):
        gigaspatial.NotAThing


@pytest.mark.parametrize("alias", ["gigaspatial.io", "gigaspatial.elevation", "gigaspatial.algorithms"])
def test_removed_aliases_are_gone(alias):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(alias)


def test_the_old_osm_fetcher_path_still_works_without_loading_roads():
    code = (
        "import sys; from gigaspatial.fetchers.osm import OSMLocationFetcher; "
        "import gigaspatial.fetchers.osm.pois as pois; "
        "assert OSMLocationFetcher is pois.OSMLocationFetcher; "
        "print('gigaspatial.fetchers.osm.roads' in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


def test_bare_import_does_not_load_optional_or_heavy_dependencies():
    # Snapshot sys.modules first. snowflake-connector-python ships a .pth that
    # imports the snowflake namespace at interpreter startup, before any user
    # code. Fail only on names that appear because of import gigaspatial.
    # snowflake.connector is the heavy module; the .pth never loads it.
    code = (
        "import sys; before = set(sys.modules); import gigaspatial; "
        "heavy = ['ee', 'geemap', 'snowflake', 'snowflake.connector', "
        "'google.cloud.bigquery', 'azure.storage.blob', 'duckdb', "
        "'geopandas', 'rasterio', 'osmnx', 'osmium', 'pandana', "
        "'itur', 'gigaspatial.processing.elevation', 'gigaspatial.processing.rf']; "
        "print(','.join(m for m in heavy if m in sys.modules and m not in before))"
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == ""


def test_rf_bare_import_is_lazy_and_isolated():
    code = (
        "import sys; before = set(sys.modules); "
        "import gigaspatial.processing.rf; "
        "forbidden = ['itur', 'gigaspatial.processing.elevation', "
        "'gigaspatial.processing.rf.free_space', 'gigaspatial.processing.rf.diffraction', "
        "'gigaspatial.processing.rf.rain', 'gigaspatial.processing.rf.multipath', "
        "'gigaspatial.processing.rf.atmosphere', 'gigaspatial.processing.rf._batch', "
        "'gigaspatial.processing.rf.link_budget', 'gigaspatial.processing.rf.p1812', "
        "'gigaspatial.processing.rf.clutter', 'gigaspatial.processing.rf.profile']; "
        "print(','.join(m for m in forbidden if m in sys.modules and m not in before))"
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == ""


def test_rf_atmosphere_and_propagation_submodules_do_not_eagerly_import_itur():
    code = (
        "import sys; before = set(sys.modules); "
        "from gigaspatial.processing.rf import "
        "rain_specific_attenuation, rain_outage_probability, "
        "multipath_outage_probability, resolve_gaseous_attenuation, resolve_rain_outage, "
        "RadioConfig, LinkBudgetConfig, LinkBudgetResult, LinkBudgetAnalyzer, "
        "P1812Result, p1812_path_loss, "
        "ClutterSample, ClutterSource, GlobalStackClutterSource, "
        "RasterClutterSource, CallableClutterSource, PathProfileBuilder; "
        "print('itur' in sys.modules and 'itur' not in before)"
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False"


def test_rf_symbols_not_exported_at_top_level():
    import gigaspatial
    import gigaspatial.processing.rf as rf

    top_level = set(gigaspatial.__all__)
    overlap = top_level & set(rf.__all__)
    assert overlap == set()


def test_elevation_fresnel_radius_lazy_export_and_not_top_level():
    import gigaspatial
    import gigaspatial.processing.elevation as elevation

    assert "fresnel_radius" in elevation.__all__
    assert "fresnel_radius" not in gigaspatial.__all__
    assert not hasattr(gigaspatial, "fresnel_radius")

    code = (
        "import sys; before = set(sys.modules); "
        "import gigaspatial.processing.elevation; "
        "forbidden = ["
        "'gigaspatial.processing.elevation.los_analyzer', "
        "'gigaspatial.processing.elevation.srtm_manager', "
        "'gigaspatial.processing.elevation.refractivity', "
        "'gigaspatial.processing.elevation.viewshed']; "
        "print(','.join(m for m in forbidden if m in sys.modules and m not in before))"
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == ""


def test_elevation_viewshed_lazy_export_and_no_clutter_handlers():
    import gigaspatial
    import gigaspatial.processing.elevation as elevation

    for symbol in ("ViewshedConfig", "ViewshedResult", "ViewshedAnalyzer"):
        assert symbol in elevation.__all__
        assert symbol not in gigaspatial.__all__
        assert not hasattr(gigaspatial, symbol)

    elev_dir = Path(elevation.__file__).parent
    forbidden_fragments = (
        "esa_worldcover",
        "eth_canopy_height",
        "ghsl",
        "processing.rf",
        "clutter",
    )
    for py_path in sorted(elev_dir.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for frag in forbidden_fragments:
                        assert frag not in alias.name, (
                            f"{py_path.name} imports {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for frag in forbidden_fragments:
                    assert frag not in module, (
                        f"{py_path.name} imports from {module}"
                    )

    code = (
        "import sys; before = set(sys.modules); "
        "from gigaspatial.processing.elevation import "
        "ViewshedConfig, ViewshedResult, ViewshedAnalyzer; "
        "forbidden = ['itur', 'gigaspatial.processing.rf', "
        "'gigaspatial.handlers.esa_worldcover', "
        "'gigaspatial.handlers.eth_canopy_height', "
        "'gigaspatial.handlers.ghsl']; "
        "print(','.join(m for m in forbidden if m in sys.modules and m not in before))"
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == ""


def test_rf_pure_propagation_modules_do_not_import_elevation():
    rf_dir = Path(importlib.import_module("gigaspatial.processing.rf").__file__).parent
    for module_name in (
        "_validation.py",
        "free_space.py",
        "diffraction.py",
        "rain.py",
        "multipath.py",
        "atmosphere.py",
        "p1812.py",
        "clutter.py",
    ):
        tree = ast.parse((rf_dir / module_name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "elevation" not in alias.name, f"{module_name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert "elevation" not in module, f"{module_name} imports from {module}"


def test_rf_optional_extra_registered_in_pyproject():
    import tomllib

    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    extras = tomllib.loads(pyproject_path.read_text())["project"]["optional-dependencies"]
    assert "rf" in extras
    assert any(dep.startswith("itur>=0.4.0") for dep in extras["rf"])
    assert "giga-spatial[rf]" in extras["all"]


def test_every_public_handler_and_fetcher_is_in_data_catalog():
    import gigaspatial

    catalog_path = Path(__file__).resolve().parents[1] / "docs" / "datasets" / "index.md"
    catalog = catalog_path.read_text(encoding="utf-8")
    expected = [
        name
        for name in gigaspatial.__all__
        if (name.endswith(("Handler", "Fetcher")) or name in {"AdminBoundaries", "GEEProfiler"})
        and getattr(gigaspatial, name).__name__ == name
    ]
    missing = [name for name in expected if f"`{name}`" not in catalog]
    assert missing == [], f"Missing from docs/datasets/index.md: {missing}"
