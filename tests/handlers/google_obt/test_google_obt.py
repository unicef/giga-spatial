"""
Tests for the Google OBT building-stock handler.

Offline tests use country names and codes. Resolving those goes through
pycountry and does not fetch a boundary. The live test checks that the
Gibraltar count file for 2023 exists.

Run with:
    pytest tests/handlers/google_obt/test_google_obt.py -v
    pytest tests/handlers/google_obt/test_google_obt.py -m live -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
import requests
from pydantic import ValidationError
from rasterio.transform import from_bounds
from shapely.geometry import box

from gigaspatial.handlers.google_obt import GoogleOBTHandler
from gigaspatial.processing.tif_processor import TifProcessor
import gigaspatial.handlers.google_obt as module

RWA_URL = (
    "https://data.worldpop.org/repo/prj/Google_OBT_v2_5/v1_2_S/T_0_5/"
    "RWA/count/rwa_buildings_count_2023_glv2_5_t0_5_S_C_100m_v1_2.tif"
)
RWA_NAME = "rwa_buildings_count_2023_glv2_5_t0_5_S_C_100m_v1_2.tif"
GIB_URL = (
    "https://data.worldpop.org/repo/prj/Google_OBT_v2_5/v1_2_S/T_0_5/"
    "GIB/count/gib_buildings_count_2023_glv2_5_t0_5_S_C_100m_v1_2.tif"
)


@pytest.fixture
def handler(tmp_path):
    return GoogleOBTHandler(
        layer="count", year=2023, base_path=tmp_path / "google_obt", n_workers=1
    )


@pytest.fixture
def stub_download(monkeypatch):
    """Write a one-band GeoTIFF instead of fetching the unit."""
    fetched = []

    def fake_stream_to_store(url, path, store, **kwargs):
        fetched.append(url)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        transform = from_bounds(28.86, -2.84, 30.90, -1.05, 2, 2)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=2,
            width=2,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
            nodata=-99999.0,
        ) as dataset:
            dataset.write(np.ones((1, 2, 2), dtype="float32"))
        return path

    monkeypatch.setattr(module, "stream_to_store", fake_stream_to_store)
    return fetched


def test_rwanda_resolves_to_the_count_file(handler):
    by_code = handler.config.get_relevant_data_units("RWA")
    by_name = handler.config.get_relevant_data_units("Rwanda")

    assert by_code == by_name
    assert by_code == [
        {"iso3": "RWA", "layer": "count", "year": 2023, "url": RWA_URL}
    ]


def test_file_choices_show_in_the_stored_path(handler):
    (unit,) = handler.config.get_relevant_data_units("RWA")
    path = handler.config.get_data_unit_path(unit)

    assert path.name == RWA_NAME
    assert {"v1_2_S", "T_0_5", "count", "2023"} <= set(path.parts)

    other = GoogleOBTHandler(
        layer="volume", year=2016, base_path=handler.config.base_path, n_workers=1
    )
    (volume,) = other.config.get_relevant_data_units("RWA")
    assert handler.config.get_data_unit_path(unit) != other.config.get_data_unit_path(
        volume
    )


def test_year_outside_the_release_raises():
    with pytest.raises(ValidationError):
        GoogleOBTHandler(layer="count", year=2015)


def test_missing_layer_raises():
    with pytest.raises(TypeError):
        GoogleOBTHandler()


def test_geometry_source_raises(handler):
    with pytest.raises(ValueError):
        handler.config.get_relevant_data_units(box(29.0, -2.0, 30.0, -1.5))


def test_xib_is_not_a_country(handler):
    with pytest.raises(ValueError):
        handler.config.get_relevant_data_units("XIB")


def test_unknown_keyword_raises(handler):
    with pytest.raises(TypeError):
        handler.load_data("RWA", not_an_option=True)


def test_load_data_downloads_once_and_returns_a_processor(handler, stub_download):
    loaded = handler.load_data("RWA", show_progress=False)
    again = handler.load_data("RWA", show_progress=False)

    assert stub_download == [RWA_URL]
    assert isinstance(loaded, TifProcessor)
    assert isinstance(again, TifProcessor)
    assert loaded.width == 2
    assert loaded.height == 2


@pytest.mark.live
def test_resolved_units_exist_remotely(tmp_path):
    handler = GoogleOBTHandler(
        layer="count", year=2023, base_path=tmp_path / "google_obt", n_workers=1
    )
    (unit,) = handler.config.get_relevant_data_units("GIB")

    assert unit["url"] == GIB_URL
    response = requests.head(unit["url"], allow_redirects=True, timeout=30)
    assert response.status_code == 200
    assert int(response.headers["Content-Length"]) == 4970
