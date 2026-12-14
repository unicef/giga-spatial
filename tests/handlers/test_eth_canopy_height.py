"""
Tests for the ETH Global Canopy Height 2020 handler.

Offline tests use an explicit geometry and a stand-in for the published tile
list. The live tests resolve a small area near Merthyr Tydfil, Wales, against
the real share, check its tiles exist, then download and read both layers.

Run with:
    pytest tests/handlers/test_eth_canopy_height.py -v
    pytest tests/handlers/test_eth_canopy_height.py -m live -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
import requests
from rasterio.transform import from_bounds
from shapely.geometry import box

from gigaspatial.handlers.esa_worldcover import tile_bounds
from gigaspatial.handlers.eth_canopy_height import (
    ETHCanopyHeightConfig,
    ETHCanopyHeightDownloader,
    ETHCanopyHeightHandler,
    ETHCanopyHeightReader,
)
from gigaspatial.processing.tif_processor import TifProcessor
import gigaspatial.handlers.esa_worldcover as worldcover
import gigaspatial.handlers.eth_canopy_height as module

# About 2 km across, around Merthyr Tydfil town centre; inside tile N51W006.
MERTHYR_TYDFIL = box(-3.40, 51.74, -3.36, 51.76)
SHARE = "https://libdrive.ethz.ch/public.php/dav/files/cO8or7iOe5dT2Rt/3deg_cogs/"
HEIGHT_URL = SHARE + "ETH_GlobalCanopyHeight_10m_2020_N51W006_Map.tif"
SD_URL = SHARE + "ETH_GlobalCanopyHeight_10m_2020_N51W006_Map_SD.tif"


def make_handler(tmp_path, **config):
    built = ETHCanopyHeightHandler(
        base_path=tmp_path / "eth_canopy_height", n_workers=1, **config
    )
    # Stand-in for the published tile list: the Merthyr Tydfil tile and its
    # eastern neighbour.
    built.config.tile_names = frozenset({"N51W006", "N51W003"})
    return built


@pytest.fixture
def handler(tmp_path):
    return make_handler(tmp_path)


def test_small_source_resolves_to_the_height_tile_by_default(handler):
    units = handler.config.get_relevant_data_units(MERTHYR_TYDFIL)

    assert units == [{"tile": "N51W006", "layer": "height", "url": HEIGHT_URL}]


def test_layer_sd_resolves_to_the_standard_deviation_tile(handler):
    units = handler.config.get_relevant_data_units(MERTHYR_TYDFIL, layer="sd")

    assert units == [{"tile": "N51W006", "layer": "sd", "url": SD_URL}]


def test_an_unknown_layer_is_rejected(handler):
    with pytest.raises(ValueError):
        handler.config.get_relevant_data_units(MERTHYR_TYDFIL, layer="variance")


def test_the_layer_shows_in_the_stored_path(handler):
    (height,) = handler.config.get_relevant_data_units(MERTHYR_TYDFIL)
    (sd,) = handler.config.get_relevant_data_units(MERTHYR_TYDFIL, layer="sd")

    base = handler.config.base_path
    assert handler.config.get_data_unit_path(height) == (
        base / "height" / "ETH_GlobalCanopyHeight_10m_2020_N51W006_Map.tif"
    )
    assert handler.config.get_data_unit_path(sd) == (
        base / "sd" / "ETH_GlobalCanopyHeight_10m_2020_N51W006_Map_SD.tif"
    )


def test_a_mirror_base_url_moves_the_tiles_and_the_tile_list(tmp_path):
    handler = make_handler(tmp_path, base_url="https://mirror.test/eth/3deg_cogs")

    (unit,) = handler.config.get_relevant_data_units(MERTHYR_TYDFIL)

    assert unit["url"] == (
        "https://mirror.test/eth/3deg_cogs/ETH_GlobalCanopyHeight_10m_2020_N51W006_Map.tif"
    )
    assert handler.config.vrt_url == (
        "https://mirror.test/eth/ETH_GlobalCanopyHeight_10m_2020_mosaic_Map.vrt"
    )


def test_the_default_tile_list_is_the_vrt_above_the_share_folder(handler):
    assert handler.config.vrt_url == (
        "https://libdrive.ethz.ch/public.php/dav/files/cO8or7iOe5dT2Rt/"
        "ETH_GlobalCanopyHeight_10m_2020_mosaic_Map.vrt"
    )


# Two sources, as they appear in the published mosaic VRT.
VRT = b"""<VRTDataset rasterXSize="4320000" rasterYSize="1728000">
  <VRTRasterBand dataType="Byte" band="1">
    <NoDataValue>255</NoDataValue>
    <ComplexSource>
      <SourceFilename relativeToVRT="1">3deg_cogs/ETH_GlobalCanopyHeight_10m_2020_N51W006_Map.tif</SourceFilename>
    </ComplexSource>
    <ComplexSource>
      <SourceFilename relativeToVRT="1">3deg_cogs/ETH_GlobalCanopyHeight_10m_2020_S03E036_Map.tif</SourceFilename>
    </ComplexSource>
  </VRTRasterBand>
</VRTDataset>
"""


@pytest.fixture
def stub_vrt(monkeypatch):
    """Serve the stand-in VRT wherever the tile list is fetched from."""
    fetched = []

    def fake_stream_to_store(url, path, store, **kwargs):
        fetched.append(url)
        store.write_file(str(path), VRT)
        return Path(path)

    monkeypatch.setattr(worldcover, "stream_to_store", fake_stream_to_store)
    return fetched


def test_the_tile_list_is_read_from_the_vrt_once_and_kept_in_the_store(tmp_path, stub_vrt):
    base_path = tmp_path / "eth_canopy_height"
    across = box(-3.5, 51.5, -2.5, 51.9)

    first = ETHCanopyHeightHandler(base_path=base_path)
    second = ETHCanopyHeightHandler(base_path=base_path)

    assert [u["tile"] for u in first.config.get_relevant_data_units(across)] == ["N51W006"]
    assert [u["tile"] for u in second.config.get_relevant_data_units(across)] == ["N51W006"]
    assert stub_vrt == [first.config.vrt_url]


def test_an_unreadable_cached_tile_list_is_downloaded_again(tmp_path, stub_vrt):
    handler = ETHCanopyHeightHandler(base_path=tmp_path / "eth_canopy_height")
    cache = (
        tmp_path / "eth_canopy_height" / "cache"
        / "ETH_GlobalCanopyHeight_10m_2020_mosaic_Map.vrt"
    )
    handler.data_store.write_file(str(cache), "<html>Sign in</html>")

    units = handler.config.get_relevant_data_units(MERTHYR_TYDFIL)

    assert [u["tile"] for u in units] == ["N51W006"]
    assert len(stub_vrt) == 1


@pytest.fixture
def stub_download(monkeypatch):
    """Write a coarse tile instead of fetching it: 12 m canopy, a built-up block of 255."""
    fetched = []

    def fake_stream_to_store(url, path, store, **kwargs):
        fetched.append(url)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tile = path.stem.split("_")[4]
        size = 300
        values = np.full((1, size, size), 12, dtype="uint8")
        values[:, :, : size // 2] = 255
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=size,
            width=size,
            count=1,
            dtype="uint8",
            crs="EPSG:4326",
            transform=from_bounds(*tile_bounds(tile), size, size),
            nodata=255,
        ) as dataset:
            dataset.write(values)
        return path

    monkeypatch.setattr(module, "stream_to_store", fake_stream_to_store)
    return fetched


def test_load_data_downloads_and_crops(handler, stub_download):
    data = handler.load_data(MERTHYR_TYDFIL, crop_to_source=True, show_progress=False)

    assert stub_download == [HEIGHT_URL]
    assert isinstance(data, TifProcessor)
    assert data.width < 30
    assert data.height < 30


def test_255_reads_as_nodata_not_as_a_height(handler, stub_download):
    data = handler.load_data(box(-6.0, 51.0, -3.0, 54.0), show_progress=False)

    assert data.nodata == 255
    with data.open_dataset() as dataset:
        heights = dataset.read(1, masked=True)
    assert heights.mask.mean() == pytest.approx(0.5)
    assert set(heights.compressed().tolist()) == {12}


def test_height_and_sd_are_stored_side_by_side(handler, stub_download):
    handler.load_data(MERTHYR_TYDFIL, show_progress=False)
    handler.load_data(MERTHYR_TYDFIL, layer="sd", show_progress=False)

    assert stub_download == [HEIGHT_URL, SD_URL]


def test_an_area_across_two_tiles_loads_one_processor_per_tile(handler, stub_download):
    across = box(-3.5, 51.5, -2.5, 51.9)

    data = handler.load_data(across, crop_to_source=True, show_progress=False)

    assert len(stub_download) == 2
    assert [type(item) for item in data] == [TifProcessor, TifProcessor]


def test_a_source_over_open_sea_loads_nothing(handler, stub_download):
    mid_atlantic = box(-40.0, 31.0, -39.0, 32.0)

    assert handler.config.get_relevant_data_units(mid_atlantic) == []
    assert handler.load_data(mid_atlantic, show_progress=False) is None
    assert stub_download == []


def test_stored_units_are_not_downloaded_again(handler, stub_download):
    handler.load_data(MERTHYR_TYDFIL, show_progress=False)
    handler.load_data(MERTHYR_TYDFIL, show_progress=False)

    assert len(stub_download) == 1


def test_unknown_keyword_raises(handler):
    with pytest.raises(TypeError):
        handler.load_data(MERTHYR_TYDFIL, not_an_option=True)


def test_downloader_and_reader_declare_config_type():
    assert ETHCanopyHeightDownloader.config_type is ETHCanopyHeightConfig
    assert ETHCanopyHeightReader.config_type is ETHCanopyHeightConfig


def test_attribution_is_the_article_and_doi_is_the_dataset(handler):
    assert handler.config.attribution == (
        "Lang, N., Jetz, W., Schindler, K. & Wegner, J. D. (2023). A high-resolution "
        "canopy height model of the Earth. Nature Ecology & Evolution 7, 1778–1789. "
        "https://doi.org/10.1038/s41559-023-02206-6"
    )
    assert handler.config.doi == "10.3929/ethz-b-000609802"


@pytest.mark.live
def test_resolved_units_exist_remotely(tmp_path):
    """
    Resolve both layers against the real tile list and check each tile answers.

    This is the test that catches the default ``base_url`` breaking, for
    example if ETH moves the share or puts it behind a login: the VRT download
    or the HEAD request fails here first.
    """
    handler = ETHCanopyHeightHandler(base_path=tmp_path / "eth_canopy_height", n_workers=1)

    for layer, url in (("height", HEIGHT_URL), ("sd", SD_URL)):
        units = handler.config.get_relevant_data_units(MERTHYR_TYDFIL, layer=layer)
        assert [u["url"] for u in units] == [url]
        response = requests.head(url, allow_redirects=True, timeout=60)
        assert response.status_code == 200, url
        assert response.headers["Content-Type"] == "image/tiff", url


@pytest.mark.live
@pytest.mark.parametrize("layer, top", [("height", 65), ("sd", 254)])
def test_a_real_tile_downloads_and_reads_in_metres(tmp_path, layer, top):
    handler = ETHCanopyHeightHandler(base_path=tmp_path / "eth_canopy_height", n_workers=1)

    data = handler.load_data(
        MERTHYR_TYDFIL, crop_to_source=True, layer=layer, show_progress=False
    )

    assert isinstance(data, TifProcessor)
    assert data.nodata == 255
    with data.open_dataset() as dataset:
        assert dataset.res == pytest.approx((1 / 12000, 1 / 12000))
        assert dataset.dtypes == ("uint8",)
        values = dataset.read(1, masked=True)
    assert values.mask.any(), "the town centre is built-up, so some pixels are nodata"
    assert 0 < values.compressed().max() <= top
