"""
Tests for the ESA WorldCover handler and its 3x3 degree tile helpers.

Offline tests use an explicit geometry and a stand-in for the published tile
grid. The live tests resolve a small area near Merthyr Tydfil, Wales, against
the real grid, check its tile exists, then download and read it.

Run with:
    pytest tests/handlers/test_esa_worldcover.py -v
    pytest tests/handlers/test_esa_worldcover.py -m live -v
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
import requests
from rasterio.transform import from_bounds
from shapely.geometry import Point, box

from gigaspatial.handlers.esa_worldcover import (
    ESAWorldCoverClass,
    ESAWorldCoverConfig,
    ESAWorldCoverDownloader,
    ESAWorldCoverHandler,
    ESAWorldCoverReader,
    tile_bounds,
    tile_name,
    tiles_for_geometry,
)
from gigaspatial.processing.tif_processor import TifProcessor
import gigaspatial.handlers.esa_worldcover as module

# About 2 km across, around Merthyr Tydfil town centre; inside tile N51W006.
MERTHYR_TYDFIL = box(-3.40, 51.74, -3.36, 51.76)
TILE_URL_2021 = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
    "v200/2021/map/ESA_WorldCover_10m_2021_v200_N51W006_Map.tif"
)


def make_handler(tmp_path, **config):
    built = ESAWorldCoverHandler(
        base_path=tmp_path / "esa_worldcover", n_workers=1, **config
    )
    # Stand-in for the published grid: the Merthyr Tydfil tile and its
    # eastern neighbour.
    built.config.tile_names = frozenset({"N51W006", "N51W003"})
    return built


@pytest.fixture
def handler(tmp_path):
    return make_handler(tmp_path)


@pytest.fixture
def stub_download(monkeypatch):
    """Write a coarse built-up map over the unit's tile instead of fetching it."""
    fetched = []

    def fake_stream_to_store(url, path, store, **kwargs):
        fetched.append(url)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tile = path.name.split("_")[-2]
        size = 300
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
            nodata=0,
        ) as dataset:
            dataset.write(np.full((1, size, size), 50, dtype="uint8"))
        return path

    monkeypatch.setattr(module, "stream_to_store", fake_stream_to_store)
    return fetched


@pytest.mark.parametrize(
    "lat, lon, expected",
    [
        (51.75, -3.38, "N51W006"),
        (-46.5, 37.2, "S48E036"),
        (0.0, 0.0, "N00E000"),
        (-0.1, -0.1, "S03W003"),
        (82.7, 179.9, "N81E177"),
    ],
)
def test_tile_name_is_the_lower_left_corner_floored_to_three_degrees(lat, lon, expected):
    assert tile_name(lat, lon) == expected


def test_tile_bounds_cover_three_degrees_from_the_named_corner():
    assert tile_bounds("N51W006") == (-6.0, 51.0, -3.0, 54.0)
    assert tile_bounds("S48E036") == (36.0, -48.0, 39.0, -45.0)


def test_a_small_area_resolves_to_the_one_tile_that_holds_it():
    assert tiles_for_geometry(MERTHYR_TYDFIL) == ["N51W006"]
    assert tiles_for_geometry(Point(-3.38, 51.75)) == ["N51W006"]


def test_an_area_across_a_tile_edge_resolves_to_both_tiles():
    across = box(-3.5, 51.5, -2.5, 51.9)

    assert tiles_for_geometry(across) == ["N51W006", "N51W003"]


def test_a_tile_that_only_shares_an_edge_with_the_area_is_not_selected():
    on_the_edge = box(-4.0, 51.0, -3.5, 54.0)

    assert tiles_for_geometry(on_the_edge) == ["N51W006"]


def test_a_point_on_a_tile_edge_still_selects_a_tile():
    assert "N51W006" in tiles_for_geometry(Point(-3.0, 51.75))


def test_tiles_missing_from_the_grid_are_dropped():
    across = box(-3.5, 51.5, -2.5, 51.9)

    assert tiles_for_geometry(across, available={"N51W003"}) == ["N51W003"]


def test_small_source_resolves_to_the_2021_tile_by_default(handler):
    units = handler.config.get_relevant_data_units(MERTHYR_TYDFIL)

    assert units == [
        {"tile": "N51W006", "year": 2021, "version": "v200", "url": TILE_URL_2021}
    ]


def test_year_2020_resolves_to_the_v100_tile(tmp_path):
    handler = make_handler(tmp_path, year=2020)

    (unit,) = handler.config.get_relevant_data_units(MERTHYR_TYDFIL)

    assert unit["version"] == "v100"
    assert unit["url"] == (
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
        "v100/2020/map/ESA_WorldCover_10m_2020_v100_N51W006_Map.tif"
    )


def test_a_year_with_no_map_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        make_handler(tmp_path, year=2022)


def test_year_and_version_show_in_the_stored_path(tmp_path):
    paths = {}
    for year in (2020, 2021):
        handler = make_handler(tmp_path, year=year)
        (unit,) = handler.config.get_relevant_data_units(MERTHYR_TYDFIL)
        paths[year] = handler.config.get_data_unit_path(unit)

    assert paths[2021] == (
        tmp_path / "esa_worldcover" / "v200" / "2021"
        / "ESA_WorldCover_10m_2021_v200_N51W006_Map.tif"
    )
    assert paths[2020] == (
        tmp_path / "esa_worldcover" / "v100" / "2020"
        / "ESA_WorldCover_10m_2020_v100_N51W006_Map.tif"
    )


def test_the_published_grid_is_downloaded_once_and_read_from_the_store(
    tmp_path, monkeypatch
):
    fetched = []

    def fake_stream_to_store(url, path, store, **kwargs):
        fetched.append(url)
        grid = {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "properties": {"ll_tile": "N51W006"}, "geometry": None}
            ],
        }
        store.write_file(str(path), json.dumps(grid))
        return Path(path)

    monkeypatch.setattr(module, "stream_to_store", fake_stream_to_store)
    base_path = tmp_path / "esa_worldcover"
    across = box(-3.5, 51.5, -2.5, 51.9)

    first = ESAWorldCoverHandler(base_path=base_path)
    second = ESAWorldCoverHandler(base_path=base_path)

    assert [u["tile"] for u in first.config.get_relevant_data_units(across)] == ["N51W006"]
    assert [u["tile"] for u in second.config.get_relevant_data_units(across)] == ["N51W006"]
    assert fetched == [
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/esa_worldcover_grid.geojson"
    ]


def test_an_unreadable_cached_grid_is_downloaded_again(tmp_path, monkeypatch):
    def fake_stream_to_store(url, path, store, **kwargs):
        grid = {"features": [{"properties": {"ll_tile": "N51W006"}}]}
        store.write_file(str(path), json.dumps(grid))
        return Path(path)

    monkeypatch.setattr(module, "stream_to_store", fake_stream_to_store)
    handler = ESAWorldCoverHandler(base_path=tmp_path / "esa_worldcover")
    cache = tmp_path / "esa_worldcover" / "cache" / "esa_worldcover_grid.geojson"
    handler.data_store.write_file(str(cache), '{"features": [')

    units = handler.config.get_relevant_data_units(MERTHYR_TYDFIL)

    assert [u["tile"] for u in units] == ["N51W006"]


def test_load_data_downloads_and_crops(handler, stub_download):
    data = handler.load_data(MERTHYR_TYDFIL, crop_to_source=True, show_progress=False)

    assert stub_download == [TILE_URL_2021]
    assert isinstance(data, TifProcessor)
    assert data.width < 30
    assert data.height < 30


def test_an_area_across_two_tiles_loads_one_processor_per_tile(handler, stub_download):
    across = box(-3.5, 51.5, -2.5, 51.9)

    data = handler.load_data(across, crop_to_source=True, show_progress=False)

    assert len(stub_download) == 2
    assert [type(item) for item in data] == [TifProcessor, TifProcessor]


def test_stored_units_are_not_downloaded_again(handler, stub_download):
    handler.load_data(MERTHYR_TYDFIL, show_progress=False)
    handler.load_data(MERTHYR_TYDFIL, show_progress=False)

    assert len(stub_download) == 1


def test_unknown_keyword_raises(handler):
    with pytest.raises(TypeError):
        handler.load_data(MERTHYR_TYDFIL, not_an_option=True)


def test_downloader_and_reader_declare_config_type():
    assert ESAWorldCoverDownloader.config_type is ESAWorldCoverConfig
    assert ESAWorldCoverReader.config_type is ESAWorldCoverConfig


def test_class_codes_and_labels_match_the_product_user_manual():
    assert {c.value: c.label for c in ESAWorldCoverClass} == {
        10: "Tree cover",
        20: "Shrubland",
        30: "Grassland",
        40: "Cropland",
        50: "Built-up",
        60: "Bare/sparse vegetation",
        70: "Snow and ice",
        80: "Permanent water bodies",
        90: "Herbaceous wetland",
        95: "Mangroves",
        100: "Moss and lichen",
    }
    assert ESAWorldCoverClass(50) is ESAWorldCoverClass.BUILT_UP


def test_attribution_and_doi_follow_the_configured_year(tmp_path):
    assert make_handler(tmp_path).config.attribution == (
        "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel "
        "data (2021) processed by ESA WorldCover consortium"
    )
    assert make_handler(tmp_path).config.doi == "10.5281/zenodo.7254221"
    assert make_handler(tmp_path, year=2020).config.doi == "10.5281/zenodo.5571936"


@pytest.mark.live
def test_resolved_units_exist_remotely(tmp_path):
    handler = ESAWorldCoverHandler(base_path=tmp_path / "esa_worldcover", n_workers=1)
    units = handler.config.get_relevant_data_units(MERTHYR_TYDFIL)

    assert [u["url"] for u in units] == [TILE_URL_2021]
    response = requests.head(units[0]["url"], allow_redirects=True, timeout=60)
    assert response.status_code == 200, units[0]["url"]


@pytest.mark.live
def test_a_real_tile_downloads_and_reads_as_land_cover(tmp_path):
    handler = ESAWorldCoverHandler(base_path=tmp_path / "esa_worldcover", n_workers=1)

    data = handler.load_data(MERTHYR_TYDFIL, crop_to_source=True, show_progress=False)

    assert isinstance(data, TifProcessor)
    with data.open_dataset() as dataset:
        assert dataset.res == pytest.approx((1 / 12000, 1 / 12000))
        values = set(np.unique(dataset.read(1)).tolist()) - {0}
    assert ESAWorldCoverClass.BUILT_UP in values
    assert values <= {c.value for c in ESAWorldCoverClass}
