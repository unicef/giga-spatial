"""
Typed options of the migrated handlers: each keyword reaches the component
that declares it, and unknown keywords raise ``TypeError``.

All tests run offline: network calls are replaced with fakes.
"""

import gzip
import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon, box, mapping

from gigaspatial.core.io.local_data_store import LocalDataStore


class _FakeResponse:
    def __init__(self, content=b"data", payload=None):
        self._content = content
        self._payload = payload
        self.headers = {"content-length": str(len(content))}

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload

    def iter_content(self, chunk_size=8192):
        yield self._content


@pytest.fixture
def ghsl(tmp_path):
    from gigaspatial.handlers.ghsl import GHSLDataConfig, GHSLDataHandler

    store = LocalDataStore()
    tiles = gpd.GeoDataFrame(
        {"tile_id": ["R1_C1"]}, geometry=[box(0, 0, 10, 10)], crs="EPSG:4326"
    )
    (tmp_path / "cache").mkdir()
    tiles.to_file(tmp_path / "cache" / "tiles_4326.geojson", driver="GeoJSON")
    config = GHSLDataConfig(
        product="GHS_POP",
        year=2020,
        resolution=100,
        base_path=tmp_path,
        data_store=store,
        n_workers=1,
    )
    handler = GHSLDataHandler(
        product="GHS_POP", year=2020, resolution=100, config=config, data_store=store
    )
    return SimpleNamespace(handler=handler, config=config, store=store)


@pytest.fixture
def worldpop(tmp_path, monkeypatch):
    from gigaspatial.handlers.worldpop import WPPopulationConfig, WPPopulationHandler

    files = [
        "https://data.worldpop.org/GIS/AgeSex_structures/ken_f_5_2020.tif",
        "https://data.worldpop.org/GIS/AgeSex_structures/ken_m_5_2020.tif",
        "https://data.worldpop.org/GIS/AgeSex_structures/ken_f_10_2020.tif",
    ]
    searches = []

    def _search(*args):
        searches.append(args)
        return [{"files": files}]

    config = WPPopulationConfig(
        release="GR1",
        project="age_structures",
        year=2020,
        resolution=1000,
        school_age=False,
        under_18=False,
        un_adjusted=False,
        constrained=False,
        base_path=tmp_path / "worldpop",
        data_store=LocalDataStore(base_path=tmp_path),
        n_workers=1,
    )
    monkeypatch.setattr(config.client, "search_datasets", _search)
    handler = WPPopulationHandler(config=config, data_store=config.data_store)
    return SimpleNamespace(handler=handler, config=config, searches=searches)


@pytest.fixture
def srtm(tmp_path):
    from gigaspatial.handlers.nasa.srtm import NasaSRTMConfig, NasaSRTMHandler

    config = NasaSRTMConfig(
        base_path=tmp_path, earthdata_username="u", earthdata_password="p"
    )
    return NasaSRTMHandler(config=config)


@pytest.fixture
def aqueduct(tmp_path):
    from gigaspatial.handlers.wri.aqueduct_flood import (
        AqueductFloodConfig,
        AqueductFloodHandler,
    )

    return AqueductFloodHandler(config=AqueductFloodConfig(base_path=tmp_path))


@pytest.fixture
def google_open_buildings(tmp_path, monkeypatch):
    from gigaspatial.handlers import google_open_buildings as gob

    tiles = {
        "features": [
            {
                "type": "Feature",
                "geometry": mapping(box(0, 0, 1, 1)),
                "properties": {
                    "tile_id": "abc",
                    "tile_url": "https://example.test/polygons_abc.csv.gz",
                    "size_mb": 1.0,
                },
            }
        ]
    }
    urls = []

    def _get(url, **kwargs):
        urls.append(url)
        return _FakeResponse(payload=tiles)

    monkeypatch.setattr(gob.requests, "get", _get)
    store = LocalDataStore()
    config = gob.GoogleOpenBuildingsConfig(
        base_path=tmp_path, n_workers=1, data_store=store
    )
    handler = gob.GoogleOpenBuildingsHandler(config=config, data_store=store)
    return SimpleNamespace(handler=handler, config=config, store=store, urls=urls)


@pytest.fixture
def google_ms(tmp_path):
    from gigaspatial.handlers.google_ms_combined_buildings import (
        GoogleMSBuildingsConfig,
        GoogleMSBuildingsHandler,
    )

    store = LocalDataStore()
    config = GoogleMSBuildingsConfig(base_path=tmp_path, data_store=store)
    return GoogleMSBuildingsHandler(config=config, data_store=store)


@pytest.fixture
def ms_buildings(tmp_path, monkeypatch):
    from gigaspatial.handlers.microsoft_global_buildings import (
        MSBuildingsConfig,
        MSBuildingsHandler,
    )

    def _load_tile_urls(self, url):
        self.df_tiles = pd.DataFrame(
            {
                "location": ["Fakeland"],
                "quadkey": ["122"],
                "url": ["https://example.test/tile.csv.gz"],
                "size": ["1KB"],
                "upload_date": ["2024-01-01"],
            }
        )

    def _setup_location_mapping(self):
        self.df_tiles["country"] = "FAK"

    monkeypatch.setattr(MSBuildingsConfig, "_load_tile_urls", _load_tile_urls)
    monkeypatch.setattr(
        MSBuildingsConfig, "_setup_location_mapping", _setup_location_mapping
    )
    store = LocalDataStore()
    config = MSBuildingsConfig(
        MANIFEST_URL="https://bfppub.blob.core.windows.net/$web/2024-01-01/dataset-links.csv",
        base_path=tmp_path,
        data_store=store,
    )
    return MSBuildingsHandler(config=config, data_store=store)


@pytest.fixture
def ookla(tmp_path):
    from gigaspatial.handlers.ookla_speedtest import (
        OoklaSpeedtestConfig,
        OoklaSpeedtestHandler,
    )

    store = LocalDataStore()
    config = OoklaSpeedtestConfig(
        type="fixed",
        year=2023,
        quarter=1,
        base_path=tmp_path,
        data_store=store,
        n_workers=1,
    )
    return OoklaSpeedtestHandler(
        type="fixed", year=2023, quarter=1, config=config, data_store=store
    )


@pytest.fixture
def opencellid(tmp_path):
    from gigaspatial.handlers.opencellid import OpenCellIDConfig, OpenCellIDHandler

    store = LocalDataStore()
    config = OpenCellIDConfig(base_path=tmp_path, api_token="token", data_store=store)
    return OpenCellIDHandler(config=config, data_store=store)


@pytest.fixture
def hdx(tmp_path, monkeypatch):
    pytest.importorskip("hdx")
    from gigaspatial.handlers.hdx import HDXConfig, HDXHandler

    seen = {}

    def _resources(self, filter=None, exact_match=False, token_match=False):
        seen.update(filter=filter, exact_match=exact_match, token_match=token_match)
        return [{"name": "ken.csv"}]

    monkeypatch.setattr(HDXConfig, "configure_hdx", lambda self: None)
    monkeypatch.setattr(HDXConfig, "fetch_dataset", lambda self: None)
    monkeypatch.setattr(HDXConfig, "get_dataset_resources", _resources)
    store = LocalDataStore()
    config = HDXConfig(dataset_name="fake", base_path=tmp_path, data_store=store)
    handler = HDXHandler(dataset_name="fake", config=config, data_store=store)
    handler.seen = seen
    return handler


@pytest.fixture
def rwi(tmp_path, monkeypatch):
    pytest.importorskip("hdx")
    from gigaspatial.handlers.hdx import HDXConfig
    from gigaspatial.handlers.rwi import RWIConfig, RWIHandler

    monkeypatch.setattr(HDXConfig, "configure_hdx", lambda self: None)
    monkeypatch.setattr(HDXConfig, "fetch_dataset", lambda self: None)
    store = LocalDataStore()
    config = RWIConfig(base_path=tmp_path, data_store=store)
    return RWIHandler(config=config, data_store=store)


@pytest.mark.parametrize(
    "name",
    [
        "hdx",
        "rwi",
        "ghsl",
        "worldpop",
        "srtm",
        "aqueduct",
        "google_open_buildings",
        "google_ms",
        "ms_buildings",
        "ookla",
        "opencellid",
    ],
)
def test_unknown_option_raises_before_any_work(name, request):
    handler = request.getfixturevalue(name)
    handler = getattr(handler, "handler", handler)

    with pytest.raises(TypeError, match="'colour'"):
        handler.load_data(box(1, 1, 2, 2), colour="red")


# ─────────────────────────────────────────────────────────────────────────────
# GHSL
# ─────────────────────────────────────────────────────────────────────────────


def _zip_with(name: str) -> bytes:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(name, b"raster")
    return archive.getvalue()


def _tile_grid_zip(tmp_path) -> bytes:
    grid_dir = tmp_path / "grid"
    grid_dir.mkdir()
    gpd.GeoDataFrame(
        {"tile_id": ["R1_C1"]}, geometry=[box(0, 0, 10, 10)], crs="EPSG:4326"
    ).to_file(grid_dir / "tiles.shp")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for part in grid_dir.iterdir():
            archive.write(part, part.name)
    return buffer.getvalue()


@pytest.fixture
def ghsl_tile_requests(tmp_path, monkeypatch):
    import requests

    calls = []
    content = _tile_grid_zip(tmp_path)

    def _get(url, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(content=content, raise_for_status=lambda: None)

    monkeypatch.setattr(requests, "get", _get)
    return calls


def _ghsl_config(base_path, **kwargs):
    from gigaspatial.handlers.ghsl import GHSLDataConfig

    return GHSLDataConfig(
        product="GHS_POP", base_path=base_path, data_store=LocalDataStore(), **kwargs
    )


def test_ghsl_tile_grid_download_verifies_certificates(tmp_path, ghsl_tile_requests):
    import ssl
    import warnings

    context, filters = ssl._create_default_https_context, list(warnings.filters)

    config = _ghsl_config(tmp_path / "data")

    assert list(config.tiles_gdf["tile_id"]) == ["R1_C1"]
    assert ghsl_tile_requests[0]["verify"] is True
    assert ghsl_tile_requests[0]["timeout"]
    assert ssl._create_default_https_context is context
    assert warnings.filters == filters
    assert (tmp_path / "data" / "cache" / "tiles_4326.geojson").exists()


def test_ghsl_tile_grid_skips_verification_only_when_asked(
    tmp_path, ghsl_tile_requests
):
    import warnings

    filters = list(warnings.filters)

    config = _ghsl_config(tmp_path / "data", verify_tiles_ssl=False)

    assert list(config.tiles_gdf["tile_id"]) == ["R1_C1"]
    assert ghsl_tile_requests[0]["verify"] is False
    assert warnings.filters == filters


def test_ghsl_tile_grid_certificate_failure_names_the_opt_out(tmp_path, monkeypatch):
    import requests

    def _get(url, **kwargs):
        raise requests.exceptions.SSLError("certificate verify failed")

    monkeypatch.setattr(requests, "get", _get)

    with pytest.raises(ValueError, match="verify_tiles_ssl=False"):
        _ghsl_config(tmp_path / "data")


def _build_handler(name, **config_fields):
    if name == "ghsl":
        from gigaspatial.handlers.ghsl import GHSLDataHandler

        return GHSLDataHandler(product="GHS_POP", **config_fields)
    if name == "ookla":
        from gigaspatial.handlers.ookla_speedtest import OoklaSpeedtestHandler

        return OoklaSpeedtestHandler(type="fixed", year=2023, quarter=1, **config_fields)
    if name == "aqueduct":
        from gigaspatial.handlers.wri.aqueduct_flood import AqueductFloodHandler

        return AqueductFloodHandler(**config_fields)
    if name == "worldpop":
        from gigaspatial.handlers.worldpop import WPPopulationHandler

        return WPPopulationHandler(**config_fields)
    if name == "google_ms":
        from gigaspatial.handlers.google_ms_combined_buildings import (
            GoogleMSBuildingsHandler,
        )

        return GoogleMSBuildingsHandler(**config_fields)
    if name == "hdx":
        from gigaspatial.handlers.hdx import HDXHandler

        return HDXHandler(dataset_name="fake", **config_fields)
    if name == "rwi":
        from gigaspatial.handlers.rwi import RWIHandler

        return RWIHandler(**config_fields)


CONFIG_FIELD_HANDLERS = ["ghsl", "ookla", "aqueduct", "worldpop", "google_ms", "hdx", "rwi"]


@pytest.fixture
def offline_handler_setup(request):
    def _setup(name):
        if name in ("hdx", "rwi"):
            request.getfixturevalue(name)
        if name == "ghsl":
            request.getfixturevalue("ghsl_tile_requests")

    return _setup


@pytest.mark.parametrize("name", CONFIG_FIELD_HANDLERS)
def test_handler_passes_config_fields_to_its_config(
    name, offline_handler_setup, tmp_path
):
    offline_handler_setup(name)

    handler = _build_handler(name, base_path=tmp_path / "data", n_workers=3)

    assert handler.config.base_path == tmp_path / "data"
    assert handler.config.n_workers == 3


def test_ghsl_handler_passes_the_tile_certificate_opt_out(tmp_path, ghsl_tile_requests):
    handler = _build_handler("ghsl", base_path=tmp_path / "data", verify_tiles_ssl=False)

    assert handler.config.verify_tiles_ssl is False
    assert ghsl_tile_requests[0]["verify"] is False


@pytest.mark.parametrize("name", CONFIG_FIELD_HANDLERS)
def test_handler_rejects_an_unknown_config_field(name, offline_handler_setup, tmp_path):
    offline_handler_setup(name)

    with pytest.raises(TypeError, match="'base_pth'"):
        _build_handler(name, base_pth=tmp_path / "data")


def test_ghsl_merge_rasters_reaches_the_reader(ghsl, monkeypatch):
    ghsl.store.write_file(str(ghsl.config.get_data_unit_path("R1_C1")), b"tif")
    seen = []
    monkeypatch.setattr(
        ghsl.handler.reader,
        "_load_raster_data",
        lambda raster_paths, merge_rasters=False: seen.append(merge_rasters),
    )

    ghsl.handler.load_data(box(1, 1, 2, 2), merge_rasters=True)

    assert seen == [True]


def test_ghsl_extract_option_reaches_the_downloader(ghsl, monkeypatch):
    from gigaspatial.handlers import ghsl as ghsl_module

    stored = ghsl.config.get_data_unit_path("R1_C1")
    monkeypatch.setattr(
        ghsl_module.requests,
        "get",
        lambda *a, **k: _FakeResponse(_zip_with(stored.name)),
    )

    paths = ghsl.handler.downloader.download(box(1, 1, 2, 2), extract=False)

    assert paths == [stored.with_suffix(".zip")]
    assert ghsl.store.file_exists(str(stored.with_suffix(".zip")))
    assert not ghsl.store.file_exists(str(stored))


def test_ghsl_download_by_country_uses_the_given_boundary(ghsl, monkeypatch):
    from gigaspatial.handlers import boundaries
    from gigaspatial.handlers import ghsl as ghsl_module

    calls = []

    class _Boundary:
        def to_geoms(self):
            return [box(1, 1, 2, 2)]

    def _create(country_code=None, **kwargs):
        calls.append((country_code, kwargs))
        return _Boundary()

    monkeypatch.setattr(boundaries.AdminBoundaries, "create", staticmethod(_create))
    stored = ghsl.config.get_data_unit_path("R1_C1")
    monkeypatch.setattr(
        ghsl_module.requests,
        "get",
        lambda *a, **k: _FakeResponse(_zip_with(stored.name)),
    )

    ghsl.handler.downloader.download_by_country(
        "FAK", data_store=ghsl.store, country_geom_path="fak.geojson"
    )

    assert calls == [("FAK", {"path": "fak.geojson", "data_store": ghsl.store})]
    assert ghsl.store.file_exists(str(stored))


def test_ghsl_load_into_dataframe_splits_options_from_frame_kwargs(ghsl, monkeypatch):
    load_calls, frame_calls = [], []

    class _Raster:
        def to_dataframe(self, **kwargs):
            frame_calls.append(kwargs)
            return pd.DataFrame({"pixel_value": [1]})

    def _load_data(**kwargs):
        load_calls.append(kwargs)
        return [_Raster()]

    monkeypatch.setattr(ghsl.handler, "load_data", _load_data)

    data = ghsl.handler.load_into_dataframe(
        box(1, 1, 2, 2), merge_rasters=False, band_number=2
    )

    assert len(data) == 1
    assert load_calls[0]["merge_rasters"] is False
    assert "band_number" not in load_calls[0]
    assert frame_calls == [{"band_number": 2}]


# ─────────────────────────────────────────────────────────────────────────────
# WorldPop
# ─────────────────────────────────────────────────────────────────────────────


def test_worldpop_demographic_options_select_the_files_to_fetch(worldpop):
    names = lambda units: [u.rsplit("/", 1)[1] for u in units]

    everything = worldpop.config.get_relevant_data_units("KEN")
    female = worldpop.config.get_relevant_data_units("KEN", sex="F")
    young = worldpop.config.get_relevant_data_units("KEN", sex=["F"], max_age=5)

    assert names(everything) == [
        "ken_f_5_2020.tif",
        "ken_m_5_2020.tif",
        "ken_f_10_2020.tif",
    ]
    assert names(female) == ["ken_f_5_2020.tif", "ken_f_10_2020.tif"]
    assert names(young) == ["ken_f_5_2020.tif"]
    assert len(worldpop.searches) == 3


def test_worldpop_only_downloads_the_selected_cohort(worldpop, monkeypatch):
    fetched = []

    def _download(url, options):
        fetched.append(url.rsplit("/", 1)[1])
        path = worldpop.config.get_data_unit_path(url)
        worldpop.config.data_store.write_file(str(path), b"tif")
        return path

    monkeypatch.setattr(worldpop.handler.downloader, "download_data_unit", _download)

    assert worldpop.handler.ensure_data_available("KEN", sex="M") is True
    assert fetched == ["ken_m_5_2020.tif"]


def test_worldpop_config_has_no_demographic_side_channel(worldpop):
    assert not hasattr(worldpop.config, "demographic_filter")


def test_select_options_keeps_only_handler_options(worldpop):
    shared = {"sex": "F", "merge_rasters": True, "project": "pop", "stat": "sum"}

    assert worldpop.handler.select_options(shared) == {
        "sex": "F",
        "merge_rasters": True,
    }


def test_select_options_can_keep_one_components_options(worldpop):
    shared = {"sex": "F", "merge_rasters": True, "show_progress": False}

    assert worldpop.handler.select_options(shared, worldpop.config) == {"sex": "F"}


# ─────────────────────────────────────────────────────────────────────────────
# SRTM
# ─────────────────────────────────────────────────────────────────────────────


def test_srtm_read_options_reach_the_reader(srtm, tmp_path):
    missing = [str(tmp_path / "N00E000.SRTMGL1.hgt.zip")]

    assert srtm.reader.load(missing, as_dataframe=False) == []
    assert isinstance(srtm.reader.load(missing), pd.DataFrame)


# ─────────────────────────────────────────────────────────────────────────────
# Google Open Buildings
# ─────────────────────────────────────────────────────────────────────────────

AOI = box(0.2, 0.2, 0.4, 0.4)


def test_google_open_buildings_data_type_is_stored_on_the_unit(google_open_buildings):
    config = google_open_buildings.config

    points = config.get_relevant_data_units(AOI, data_type="points")
    polygons = config.get_relevant_data_units(AOI)

    assert [u["data_type"] for u in points] == ["points"]
    assert [u["data_type"] for u in polygons] == ["polygons"]
    assert config.get_data_unit_path(points[0]).name == (
        "points_s2_level_4_abc_buildings.csv.gz"
    )


def test_google_open_buildings_downloads_the_requested_data_type(
    google_open_buildings,
):
    gob = google_open_buildings

    assert gob.handler.ensure_data_available(AOI, data_type="points") is True

    assert [u for u in gob.urls if u.endswith(".csv.gz")] == [
        "https://example.test/points_abc.csv.gz"
    ]
    stored = gob.config.base_path / "points_s2_level_4_abc_buildings.csv.gz"
    assert gob.store.file_exists(str(stored))


def test_google_open_buildings_points_and_polygons_read_their_own_files(
    google_open_buildings, monkeypatch
):
    gob = google_open_buildings
    for data_type in ("polygons", "points"):
        name = f"{data_type}_s2_level_4_abc_buildings.csv.gz"
        gob.store.write_file(str(gob.config.base_path / name), b"csv")
    read = []

    def _load_tabular_data(file_paths):
        read.append([Path(p).name for p in file_paths])
        return pd.DataFrame()

    monkeypatch.setattr(gob.handler.reader, "_load_tabular_data", _load_tabular_data)

    gob.handler.load_polygons(AOI, ensure_available=False)
    gob.handler.load_points(AOI, ensure_available=False)

    assert read == [
        ["polygons_s2_level_4_abc_buildings.csv.gz"],
        ["points_s2_level_4_abc_buildings.csv.gz"],
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Google-Microsoft combined buildings
# ─────────────────────────────────────────────────────────────────────────────


def test_google_ms_source_and_confidence_filters_are_applied(google_ms, tmp_path):
    path = tmp_path / "KEN.parquet"
    gpd.GeoDataFrame(
        {"source": ["google", "microsoft", "google"], "confidence": [0.9, 0.9, 0.3]},
        geometry=[Point(0, 0)] * 3,
        crs="EPSG:4326",
    ).to_parquet(path)

    data = google_ms.load_data([str(path)], source_filter="google", min_confidence=0.5)

    assert list(data["source"]) == ["google"]
    assert list(data["confidence"]) == [0.9]


def test_google_ms_lists_the_units_of_every_available_country(google_ms, monkeypatch):
    from gigaspatial.handlers import google_ms_combined_buildings as module

    formats = []

    def _iso3s(data_format="geoparquet", **kwargs):
        formats.append(data_format)
        return ["KEN", "RWA"]

    monkeypatch.setattr(module, "get_available_iso3s", _iso3s)
    monkeypatch.setattr(
        module, "get_available_s2_files", lambda iso3, data_format: ["1.parquet"]
    )

    units = google_ms.config.get_available_units()

    assert formats == [google_ms.config.data_format]
    assert [u for u in units if "KEN" in u] and [u for u in units if "RWA" in u]


def test_google_ms_rejects_geometry_source(google_ms):
    geometry = Polygon([(30.0, -2.0), (30.2, -2.0), (30.2, -1.8), (30.0, -1.8)])
    pattern = r"Unsupported source type: .*\. Please use country-based \(str\) filtering\."

    with pytest.raises(ValueError, match=pattern):
        google_ms.config.get_relevant_data_units(geometry)

    with pytest.raises(ValueError, match=pattern):
        google_ms.load_data(geometry, ensure_available=False)


# ─────────────────────────────────────────────────────────────────────────────
# Microsoft Global Buildings
# ─────────────────────────────────────────────────────────────────────────────


def test_ms_buildings_unmapped_country_uses_the_given_boundary(
    ms_buildings, monkeypatch
):
    from gigaspatial.handlers import microsoft_global_buildings as msb

    calls = []

    def _create(country, zoom_level, **kwargs):
        calls.append((country, kwargs))
        return SimpleNamespace(
            filter_quadkeys=lambda quadkeys: SimpleNamespace(quadkeys=[])
        )

    monkeypatch.setattr(msb.CountryMercatorTiles, "create", staticmethod(_create))

    units = ms_buildings.config.get_relevant_data_units(
        "KEN", country_geom_path="ken.geojson"
    )

    assert units == []
    assert calls == [("KEN", {"data_store": None, "country_geom_path": "ken.geojson"})]


# ─────────────────────────────────────────────────────────────────────────────
# Ookla
# ─────────────────────────────────────────────────────────────────────────────


def test_ookla_show_progress_reaches_the_progress_bar(ookla, monkeypatch):
    from gigaspatial.handlers import ookla_speedtest
    from gigaspatial.handlers.base import fetch

    disabled = []
    real_tqdm = fetch.tqdm

    def _tqdm(*args, **kwargs):
        disabled.append(kwargs["disable"])
        return real_tqdm(*args, **kwargs)

    monkeypatch.setattr(ookla_speedtest.requests, "get", lambda *a, **k: _FakeResponse())
    monkeypatch.setattr(fetch, "tqdm", _tqdm)

    ookla.downloader.download_data_units(
        [ookla.config.DATASET_URL], show_progress=False
    )

    assert disabled == [True]


# ─────────────────────────────────────────────────────────────────────────────
# OpenCellID
# ─────────────────────────────────────────────────────────────────────────────


def test_opencellid_read_options_reach_the_reader(opencellid, tmp_path):
    created_2010, created_2020 = 1262304000, 1577836800
    rows = [
        f"GSM,1,1,1,1,0,10.0,1.0,100,1,1,{created_2010},{created_2010},0",
        f"GSM,1,1,1,2,0,11.0,1.0,100,1,1,{created_2020},{created_2020},0",
    ]
    path = tmp_path / "ke" / "MCC-639.csv.gz"
    path.parent.mkdir()
    path.write_bytes(gzip.compress("\n".join(rows).encode()))

    everything = opencellid.load_data([str(path)])
    recent = opencellid.load_data(
        [str(path)], created_newer=2015, as_geodataframe=True
    )

    assert len(everything) == 2
    assert not isinstance(everything, gpd.GeoDataFrame)
    assert isinstance(recent, gpd.GeoDataFrame)
    assert list(recent["lon"]) == [11.0]


def _opencellid_regions_html(link: str, country: str = "KE") -> str:
    return (
        "<table id='regions'>"
        "<thead><tr><th>Country</th><th>Country code</th><th>Files by MCC</th></tr></thead>"
        f"<tbody><tr><td>Kenya</td><td>{country}</td><td><a href='{link}'>639</a></td></tr></tbody>"
        "</table>"
    )


def _capture_logger(name: str):
    import logging

    stream = io.StringIO()
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))
    logger.addHandler(handler)
    return logger, stream


def test_opencellid_download_logs_redact_access_token(tmp_path, monkeypatch):
    from gigaspatial.handlers import opencellid as ocid_module
    from gigaspatial.handlers.opencellid import OpenCellIDHandler

    secret = "secret-ocid-token-123"
    download_link = (
        f"https://opencellid.org/ocid/downloads?token={secret}&type=mcc&file=639.csv.gz"
    )
    seen_calls = []

    def _fake_post(url, data=None, **kwargs):
        seen_calls.append((url, data))
        return SimpleNamespace(
            text=_opencellid_regions_html(download_link),
            raise_for_status=lambda: None,
        )

    def _fake_stream(url, path, store, **kwargs):
        seen_calls.append(url)
        store.write_file(str(path), b"payload")
        return Path(path)

    monkeypatch.setattr(ocid_module.requests, "post", _fake_post)
    monkeypatch.setattr(ocid_module, "stream_to_store", _fake_stream)

    logger, stream = _capture_logger("test.opencellid.info")
    handler = OpenCellIDHandler(
        base_path=tmp_path, api_token=secret, n_workers=1, logger=logger
    )

    assert handler.ensure_data_available("KEN") is True
    assert seen_calls == [
        ("https://opencellid.org/downloads.php", {"token": secret}),
        download_link,
    ]
    logs = stream.getvalue()
    assert secret not in logs
    assert (
        "INFO:Downloading OpenCellID data from "
        "https://opencellid.org/ocid/downloads?token=***&type=mcc&file=639.csv.gz"
    ) in logs


def test_opencellid_error_logs_and_exceptions_redact_access_token(
    tmp_path, monkeypatch
):
    import requests
    import urllib3
    from gigaspatial.handlers import opencellid as ocid_module
    from gigaspatial.handlers.opencellid import OpenCellIDHandler

    secret = "secret-ocid-token-123"
    download_link = (
        f"https://opencellid.org/ocid/downloads?token={secret}&type=mcc&file=639.csv.gz"
    )

    # 1. Discovery failure (HTTPError carrying tokenized URL)
    resp = requests.Response()
    resp.status_code = 403
    resp.url = f"https://opencellid.org/downloads.php?token={secret}"

    def _fail_discovery(url, **kwargs):
        return SimpleNamespace(
            raise_for_status=lambda: resp.raise_for_status(),
            text="",
        )

    monkeypatch.setattr(ocid_module.requests, "post", _fail_discovery)

    logger, stream = _capture_logger("test.opencellid.errors")
    handler = OpenCellIDHandler(
        base_path=tmp_path, api_token=secret, n_workers=1, logger=logger
    )

    with pytest.raises(requests.HTTPError) as exc_info:
        handler.config.get_relevant_data_units("KEN")

    assert secret not in str(exc_info.value)
    assert "token=***" in str(exc_info.value)
    assert secret not in exc_info.value.response.url
    assert secret not in handler.get_available_data_info("KEN")["error"]
    assert secret not in stream.getvalue()

    # 2. Download failure (chained MaxRetryError + BaseHandlerDownloader unit repr/exc_info)
    stream.seek(0)
    stream.truncate(0)

    monkeypatch.setattr(
        ocid_module.requests,
        "post",
        lambda url, **kwargs: SimpleNamespace(
            text=_opencellid_regions_html(download_link),
            raise_for_status=lambda: None,
        ),
    )

    def _fail_stream(url, path, store, **kwargs):
        max_retry = urllib3.exceptions.MaxRetryError(
            None, f"/ocid/downloads?token={secret}&type=mcc&file=639.csv.gz"
        )
        try:
            raise max_retry
        except urllib3.exceptions.MaxRetryError as inner:
            raise requests.ConnectionError(inner)

    monkeypatch.setattr(ocid_module, "stream_to_store", _fail_stream)

    assert handler.ensure_data_available("KEN") is False
    logs = stream.getvalue()
    assert secret not in logs
    assert "token=***" in logs


def test_opencellid_config_repr_masks_api_token(tmp_path):
    from gigaspatial.handlers.opencellid import OpenCellIDConfig

    secret = "secret-ocid-token-123"
    with_token = OpenCellIDConfig(
        base_path=tmp_path,
        api_token=secret,
        download_url="https://opencellid.org/downloads.php?token=inline-secret&next=",
    )
    rendered = repr(with_token)
    assert secret not in rendered
    assert "inline-secret" not in rendered
    assert "api_token='***'" in rendered

    without_token = OpenCellIDConfig(base_path=tmp_path, api_token="")
    assert "api_token=''" in repr(without_token)


# ─────────────────────────────────────────────────────────────────────────────
# HDX
# ─────────────────────────────────────────────────────────────────────────────


def test_hdx_resolve_options_shape_the_resource_filter(hdx):
    hdx.config.get_relevant_data_units("KEN", key="name", exact_match=True)

    assert hdx.seen == {
        "filter": {"name": ["KEN", "KE", "Kenya"]},
        "exact_match": True,
        "token_match": False,
    }


def test_hdx_matching_options_are_part_of_the_cache_key(hdx):
    hdx.config.get_relevant_data_units("KEN")
    hdx.config.get_relevant_data_units("KEN", token_match=True)

    assert hdx.seen["token_match"] is True


def test_hdx_read_kwargs_reach_read_dataset(hdx, tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a;b\n1;2\n")

    data = hdx.load_data([str(path)], read_kwargs={"sep": ";"})

    assert list(data.columns) == ["a", "b"]


@pytest.mark.parametrize(
    "resource, filename",
    [
        (
            {
                "name": "Health Facilities (OSM), GeoJSON",
                "download_url": "https://data.hdx.org/d/r/ken%20health.geojson.zip?dl=1",
            },
            "ken health.geojson.zip",
        ),
        ({"name": "Kenya", "url": "https://example.org/files/ken.csv"}, "ken.csv"),
        ({"name": "ken.csv", "download_url": "https://example.org/files/"}, "ken.csv"),
    ],
)
def test_hdx_stores_resources_under_the_download_file_name(hdx, resource, filename):
    assert hdx.config.get_data_unit_path(resource) == hdx.config.output_dir_path / filename


def test_hdx_is_unit_available_requires_non_empty_content(hdx):
    unit = {"name": "ken.csv", "url": "https://example.org/files/ken.csv"}
    target = hdx.config.get_data_unit_path(unit)

    # File does not exist yet
    assert hdx.config.is_unit_available(unit, [target]) is False

    # 0-byte file (e.g. left by a WAF challenge) must not count as available
    hdx.data_store.write_file(str(target), b"")
    assert hdx.config.is_unit_available(unit, [target]) is False

    # Non-empty file counts as available
    hdx.data_store.write_file(str(target), b"col1,col2\n1,2\n")
    assert hdx.config.is_unit_available(unit, [target]) is True


def test_hdx_config_authentication_and_repr(tmp_path, monkeypatch):
    pytest.importorskip("hdx")
    from gigaspatial.handlers.hdx import HDXConfig
    from gigaspatial.config import config as global_config

    monkeypatch.setattr(HDXConfig, "configure_hdx", lambda self: None)
    monkeypatch.setattr(HDXConfig, "fetch_dataset", lambda self: None)
    monkeypatch.setattr(global_config, "HDX_KEY", "")

    # hdx_key is masked in repr
    config_with_key = HDXConfig(
        dataset_name="fake",
        base_path=tmp_path,
        hdx_key="secret-api-token-xyz",
    )
    assert "secret-api-token-xyz" not in repr(config_with_key)
    assert "hdx_key=***" in repr(config_with_key)

    # Without key, repr shows None
    config_no_key = HDXConfig(
        dataset_name="fake",
        base_path=tmp_path,
        hdx_key=None,
    )
    assert "hdx_key=None" in repr(config_no_key)


def test_hdx_configure_passes_auth_parameters(tmp_path, monkeypatch):
    pytest.importorskip("hdx")
    from hdx.api.configuration import Configuration
    from gigaspatial.handlers.hdx import HDXConfig
    from gigaspatial.config import config as global_config

    monkeypatch.setattr(HDXConfig, "fetch_dataset", lambda self: None)
    monkeypatch.setattr(global_config, "HDX_KEY", "")

    captured = []

    def _fake_create(**kwargs):
        captured.append(kwargs)

    def _fake_read():
        raise Exception("not configured")

    monkeypatch.setattr(Configuration, "create", _fake_create)
    monkeypatch.setattr(Configuration, "read", _fake_read)

    # 1. With explicit hdx_key -> hdx_read_only=False and key passed
    HDXConfig(
        dataset_name="fake",
        base_path=tmp_path,
        hdx_key="my-key",
        user_agent="custom-agent/1.0",
    )
    assert len(captured) == 1
    assert captured[0]["hdx_key"] == "my-key"
    assert captured[0]["hdx_read_only"] is False
    assert captured[0]["user_agent"] == "custom-agent/1.0"

    # 2. Without key -> hdx_read_only=True and no hdx_key passed
    captured.clear()
    HDXConfig(
        dataset_name="fake",
        base_path=tmp_path,
        hdx_key=None,
    )
    assert len(captured) == 1
    assert "hdx_key" not in captured[0]
    assert captured[0]["hdx_read_only"] is True


def test_hdx_downloader_retries_and_diagnoses_empty_downloads(hdx, monkeypatch):
    import time
    from gigaspatial.handlers.hdx import HDXDownloader, DownloadOptions

    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

    attempts = []

    class _FakeResource(dict):
        def download(self, folder):
            attempts.append(folder)
            empty_file = Path(folder) / "test.csv"
            empty_file.write_bytes(b"")
            return "https://example.test/test.csv", str(empty_file)

    downloader = HDXDownloader(config=hdx.config, data_store=hdx.data_store)

    monkeypatch.setattr(
        downloader,
        "_probe_download",
        lambda url: (202, 0, "challenge"),
    )

    fake_resource = _FakeResource(
        name="test.csv",
        url="https://example.test/test.csv",
    )

    with pytest.raises(RuntimeError) as exc_info:
        downloader.download_data_unit(fake_resource, DownloadOptions())

    # Retried 3 times with exponential backoff (2^1 = 2, 2^2 = 4)
    assert len(attempts) == 3
    assert sleeps == [2, 4]

    # Error message contains WAF diagnostics and actionable remedies
    msg = str(exc_info.value)
    assert "HTTP 202 with 0 bytes, WAF action challenge" in msg
    assert "The file was not stored" in msg
    assert "Consider setting an 'hdx_key'" in msg


def test_hdx_downloader_succeeds_after_retry(hdx, monkeypatch):
    import time
    from gigaspatial.handlers.hdx import HDXDownloader, DownloadOptions

    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

    attempts = []

    class _FakeResource(dict):
        def download(self, folder):
            attempts.append(folder)
            file_path = Path(folder) / "test.csv"
            # First attempt returns 0 bytes, second attempt succeeds with data
            if len(attempts) == 1:
                file_path.write_bytes(b"")
            else:
                file_path.write_bytes(b"data,content\n1,2\n")
            return "https://example.test/test.csv", str(file_path)

    downloader = HDXDownloader(config=hdx.config, data_store=hdx.data_store)
    fake_resource = _FakeResource(
        name="test.csv",
        url="https://example.test/test.csv",
    )

    target_path = downloader.download_data_unit(fake_resource, DownloadOptions())
    assert len(attempts) == 2
    assert sleeps == [2]
    assert hdx.data_store.read_file(target_path) == b"data,content\n1,2\n"


def test_google_open_buildings_failed_download_leaves_no_file(
    google_open_buildings, monkeypatch
):
    import requests

    gob = google_open_buildings
    gob.config.tiles_gdf

    class _Broken(_FakeResponse):
        def iter_content(self, chunk_size=8192):
            yield b"partial"
            raise requests.ConnectionError("connection reset")

    monkeypatch.setattr(requests, "get", lambda url, **kwargs: _Broken())

    assert gob.handler.ensure_data_available(AOI) is False
    stored = gob.config.base_path / "polygons_s2_level_4_abc_buildings.csv.gz"
    assert not gob.store.file_exists(str(stored))


def test_srtm_downloader_without_a_config_uses_the_defaults(tmp_path):
    from gigaspatial.handlers.nasa.srtm import NasaSRTMConfig, NasaSRTMDownloader

    store = LocalDataStore(base_path=tmp_path)
    downloader = NasaSRTMDownloader(data_store=store)

    assert isinstance(downloader.config, NasaSRTMConfig)
    assert downloader.data_store is store


def test_ookla_reader_builds_its_config_from_a_dict(tmp_path):
    from gigaspatial.handlers.ookla_speedtest import (
        OoklaSpeedtestConfig,
        OoklaSpeedtestReader,
    )

    reader = OoklaSpeedtestReader(
        {"type": "fixed", "year": 2023, "quarter": 1, "base_path": tmp_path}
    )

    assert isinstance(reader.config, OoklaSpeedtestConfig)
    assert reader.config.type == "fixed"
