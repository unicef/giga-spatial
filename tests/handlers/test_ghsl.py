"""Offline tests for GHSL dataset URLs and cropped tile loads."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import requests
from pydantic import ValidationError
from rasterio.transform import from_bounds
from shapely.geometry import box

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.handlers.ghsl import CoordSystem, GHSLDataConfig, GHSLDataHandler
from gigaspatial.processing.tif_processor import TifProcessor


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


def test_crop_to_source_crops_each_tile_of_a_geometry_across_two_tiles(tmp_path):
    tiles = {"R1_C1": box(0, 0, 1, 1), "R1_C2": box(1, 0, 2, 1)}
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    gpd.GeoDataFrame(
        {"tile_id": list(tiles)}, geometry=list(tiles.values()), crs="EPSG:4326"
    ).to_file(cache_dir / "tiles_4326.geojson", driver="GeoJSON")
    handler = GHSLDataHandler(
        product="GHS_BUILT_S",
        base_path=tmp_path,
        coord_system=CoordSystem.WGS84,
        data_store=LocalDataStore(),
        n_workers=1,
    )
    for tile_id, tile in tiles.items():
        path = handler.config.get_data_unit_path(tile_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=100,
            width=100,
            count=1,
            dtype="uint8",
            crs="EPSG:4326",
            transform=from_bounds(*tile.bounds, 100, 100),
        ) as dataset:
            dataset.write(np.ones((1, 100, 100), dtype="uint8"))

    data = handler.load_data(
        box(0.5, 0.25, 1.5, 0.75), crop_to_source=True, merge_rasters=False
    )

    assert [type(item) for item in data] == [TifProcessor, TifProcessor]
    for item in data:
        assert item.width < 100
        assert item.height < 100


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
            "GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100/V1-0/"
            "tiles/GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100_V1_0_R10_C22.zip",
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100/V1-0/"
            "GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100_V1_0.zip",
        ),
        (
            "GHS_BUILT_H_ANBH",
            2018,
            100,
            CoordSystem.Mollweide,
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/"
            "tiles/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R10_C22.zip",
            "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
            "GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/"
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


@pytest.mark.parametrize("product", ["GHS_BUILT_H_AGBH", "GHS_BUILT_H_ANBH"])
def test_built_h_rejects_resolution_10(make_ghsl_config, product):
    """JRC R2023A publishes GHS_BUILT_H only at 100 m (3 arc-seconds)."""
    with pytest.raises(ValidationError, match=f"{product} product is not available at 10"):
        make_ghsl_config(product=product, year=2018, resolution=10)


@pytest.mark.parametrize("product", ["GHS_BUILT_H_AGBH", "GHS_BUILT_H_ANBH"])
def test_built_h_accepts_resolution_100(make_ghsl_config, product):
    config = make_ghsl_config(product=product, year=2018, resolution=100)

    assert config.resolution == 100
    assert "_100" in config.compute_dataset_url(tile_id="R10_C22")


def test_built_s_still_accepts_resolution_10(make_ghsl_config):
    config = make_ghsl_config(
        product="GHS_BUILT_S",
        year=2018,
        resolution=10,
        coord_system=CoordSystem.Mollweide,
    )

    assert config.resolution == 10


def test_load_tiles_raises_clear_error_when_download_is_not_a_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An HTML maintenance page served with HTTP 200 raises a clear ValueError."""
    response = requests.Response()
    response.status_code = 200
    response._content = b"<html><body>Service temporarily unavailable</body></html>"
    response.headers["content-type"] = "text/html; charset=utf-8"
    response.url = "https://ghsl.jrc.ec.europa.eu/maintenance.html"
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: response)

    with pytest.raises(ValueError, match="did not return a valid zip archive") as exc:
        GHSLDataConfig(
            product="GHS_POP",
            year=2020,
            resolution=100,
            coord_system=CoordSystem.Mollweide,
            base_path=tmp_path,
            data_store=LocalDataStore(),
            n_workers=1,
        )
    assert "https://ghsl.jrc.ec.europa.eu/maintenance.html" in str(exc.value)
    assert "text/html" in str(exc.value)
