"""Tests for GHSLDataConfig.compute_dataset_url."""

from pathlib import Path

import geopandas as gpd
import pytest
import requests
from shapely.geometry import box

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.handlers.ghsl import CoordSystem, GHSLDataConfig


@pytest.fixture(autouse=True)
def _block_live_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if any test attempts a live network call."""

    def _no_network(*args, **kwargs):
        raise RuntimeError("GHSL tests must not make live network calls")

    monkeypatch.setattr(requests.Session, "request", _no_network)
    monkeypatch.setattr(requests, "get", _no_network)


def _seed_tile_cache(base_path: Path, tile_id: str = "R10_C22") -> None:
    """Write WGS84 and Mollweide tile grid caches so config stays offline."""
    cache_dir = base_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tiles_4326 = gpd.GeoDataFrame(
        {"tile_id": [tile_id]},
        geometry=[box(0, 0, 10, 10)],
        crs="EPSG:4326",
    )
    tiles_4326.to_file(cache_dir / "tiles_4326.geojson", driver="GeoJSON")
    tiles_4326.to_crs("ESRI:54009").to_file(
        cache_dir / "tiles_54009.geojson", driver="GeoJSON"
    )


@pytest.fixture
def make_ghsl_config(tmp_path: Path):
    """Build an offline GHSLDataConfig backed by a local cached tile grid."""
    _seed_tile_cache(tmp_path)
    store = LocalDataStore()

    def _factory(**kwargs) -> GHSLDataConfig:
        defaults = {
            "product": "GHS_POP",
            "year": 2020,
            "resolution": 100,
            "coord_system": CoordSystem.Mollweide,
            "base_path": tmp_path,
            "data_store": store,
            "n_workers": 1,
        }
        defaults.update(kwargs)
        return GHSLDataConfig(**defaults)

    return _factory


def _assert_no_double_slash_in_path(url: str) -> None:
    assert "://" in url
    assert "//" not in url.split("://", 1)[1]


@pytest.mark.parametrize(
    ("base_url", "expected_tiled", "expected_untiled"),
    [
        (
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/",
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_POP_GLOBE_R2023A/GHS_POP_E2020_GLOBE_R2023A_54009_100/V1-0/"
            "tiles/GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0_R10_C22.zip",
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_POP_GLOBE_R2023A/GHS_POP_E2020_GLOBE_R2023A_54009_100/V1-0/"
            "GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0.zip",
        ),
        (
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL",
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_POP_GLOBE_R2023A/GHS_POP_E2020_GLOBE_R2023A_54009_100/V1-0/"
            "tiles/GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0_R10_C22.zip",
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_POP_GLOBE_R2023A/GHS_POP_E2020_GLOBE_R2023A_54009_100/V1-0/"
            "GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0.zip",
        ),
        (
            "https://example.com",
            "https://example.com/"
            "GHS_POP_GLOBE_R2023A/GHS_POP_E2020_GLOBE_R2023A_54009_100/V1-0/"
            "tiles/GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0_R10_C22.zip",
            "https://example.com/"
            "GHS_POP_GLOBE_R2023A/GHS_POP_E2020_GLOBE_R2023A_54009_100/V1-0/"
            "GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0.zip",
        ),
    ],
    ids=["trailing-slash", "no-trailing-slash", "root-host-normalized-by-httpurl"],
)
def test_compute_dataset_url_base_url_variations(
    make_ghsl_config, base_url, expected_tiled, expected_untiled
):
    config = make_ghsl_config(GHSL_DB_BASE_URL=base_url)

    tiled_url = config.compute_dataset_url(tile_id="R10_C22")
    untiled_url = config.compute_dataset_url(tile_id=None)

    assert tiled_url == expected_tiled
    assert untiled_url == expected_untiled
    _assert_no_double_slash_in_path(tiled_url)
    _assert_no_double_slash_in_path(untiled_url)


@pytest.mark.parametrize(
    ("product", "year", "resolution", "coord_system", "expected_tiled", "expected_untiled"),
    [
        (
            "GHS_POP",
            2020,
            100,
            CoordSystem.Mollweide,
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_POP_GLOBE_R2023A/GHS_POP_E2020_GLOBE_R2023A_54009_100/V1-0/"
            "tiles/GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0_R10_C22.zip",
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_POP_GLOBE_R2023A/GHS_POP_E2020_GLOBE_R2023A_54009_100/V1-0/"
            "GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0.zip",
        ),
        (
            "GHS_BUILT_S",
            2020,
            100,
            CoordSystem.WGS84,
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2020_GLOBE_R2023A_4326_3ss/V1-0/"
            "tiles/GHS_BUILT_S_E2020_GLOBE_R2023A_4326_3ss_V1_0_R10_C22.zip",
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2020_GLOBE_R2023A_4326_3ss/V1-0/"
            "GHS_BUILT_S_E2020_GLOBE_R2023A_4326_3ss_V1_0.zip",
        ),
        (
            "GHS_BUILT_H_AGBH",
            2018,
            100,
            CoordSystem.Mollweide,
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_BUILT_H_AGBH_GLOBE_R2023A/GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100/V1-0/"
            "tiles/GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100_V1_0_R10_C22.zip",
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_BUILT_H_AGBH_GLOBE_R2023A/GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100/V1-0/"
            "GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100_V1_0.zip",
        ),
        (
            "GHS_BUILT_H_ANBH",
            2018,
            100,
            CoordSystem.Mollweide,
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_BUILT_H_ANBH_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/"
            "tiles/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R10_C22.zip",
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_BUILT_H_ANBH_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/"
            "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0.zip",
        ),
        (
            "GHS_BUILT_V",
            2020,
            100,
            CoordSystem.WGS84,
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_BUILT_V_GLOBE_R2023A/GHS_BUILT_V_E2020_GLOBE_R2023A_4326_3ss/V1-0/"
            "tiles/GHS_BUILT_V_E2020_GLOBE_R2023A_4326_3ss_V1_0_R10_C22.zip",
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_BUILT_V_GLOBE_R2023A/GHS_BUILT_V_E2020_GLOBE_R2023A_4326_3ss/V1-0/"
            "GHS_BUILT_V_E2020_GLOBE_R2023A_4326_3ss_V1_0.zip",
        ),
        (
            "GHS_SMOD",
            2020,
            1000,
            CoordSystem.Mollweide,
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_SMOD_GLOBE_R2023A/GHS_SMOD_E2020_GLOBE_R2023A_54009_1000/V2-0/"
            "tiles/GHS_SMOD_E2020_GLOBE_R2023A_54009_1000_V2_0_R10_C22.zip",
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_SMOD_GLOBE_R2023A/GHS_SMOD_E2020_GLOBE_R2023A_54009_1000/V2-0/"
            "GHS_SMOD_E2020_GLOBE_R2023A_54009_1000_V2_0.zip",
        ),
    ],
    ids=[
        "GHS_POP",
        "GHS_BUILT_S",
        "GHS_BUILT_H_AGBH",
        "GHS_BUILT_H_ANBH",
        "GHS_BUILT_V",
        "GHS_SMOD",
    ],
)
def test_compute_dataset_url_all_supported_products(
    make_ghsl_config,
    product,
    year,
    resolution,
    coord_system,
    expected_tiled,
    expected_untiled,
):
    config = make_ghsl_config(
        product=product,
        year=year,
        resolution=resolution,
        coord_system=coord_system,
    )

    tiled_url = config.compute_dataset_url(tile_id="R10_C22")
    untiled_url = config.compute_dataset_url(tile_id=None)

    assert tiled_url == expected_tiled
    assert untiled_url == expected_untiled
    _assert_no_double_slash_in_path(tiled_url)
    _assert_no_double_slash_in_path(untiled_url)
