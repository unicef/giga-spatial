"""Regression tests for RWIHandler quadkey generation and PoiViewGenerator.map_rwi."""

import mercantile
import pandas as pd
import pytest

from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.generators import PoiViewGenerator


def _make_rwi_handler(tmp_path, monkeypatch, csv_path):
    pytest.importorskip("hdx")
    from gigaspatial.handlers.hdx import HDXConfig, HDXHandler
    from gigaspatial.handlers.rwi import RWIConfig, RWIHandler

    monkeypatch.setattr(HDXConfig, "configure_hdx", lambda self: None)
    monkeypatch.setattr(HDXConfig, "fetch_dataset", lambda self: None)
    monkeypatch.setattr(
        RWIConfig,
        "get_relevant_data_units",
        lambda self, source, **kwargs: [{"name": csv_path.name}],
    )
    monkeypatch.setattr(
        HDXHandler,
        "load_data",
        lambda self, source, crop_to_source=False, ensure_available=True, **kwargs: (
            pd.read_csv(csv_path)
        ),
    )

    store = LocalDataStore(base_path=tmp_path)
    config = RWIConfig(base_path=tmp_path, data_store=store)
    return RWIHandler(config=config, data_store=store)


def test_rwi_load_data_computes_quadkey_from_lon_lat_and_maps_to_poi(
    tmp_path, monkeypatch
):
    # Kigali, Rwanda: longitude=30.0619, latitude=-1.9441
    lon, lat = 30.0619, -1.9441
    expected_quadkey = mercantile.quadkey(mercantile.tile(lon, lat, 14))

    csv_path = tmp_path / "rwa_relative_wealth_index.csv"
    pd.DataFrame(
        {"latitude": [lat], "longitude": [lon], "rwi": [0.75], "error": [0.12]}
    ).to_csv(csv_path, index=False)

    handler = _make_rwi_handler(tmp_path, monkeypatch, csv_path)

    loaded = handler.load_data("RWA", ensure_available=False)
    assert loaded.loc[0, "quadkey"] == expected_quadkey

    pois = pd.DataFrame(
        {"school_id": ["s1"], "latitude": [lat], "longitude": [lon]}
    )
    pvg = PoiViewGenerator(
        points=pois,
        poi_id_column="school_id",
        data_store=LocalDataStore(base_path=tmp_path),
    )
    view = pvg.map_rwi(country="RWA", handler=handler, ensure_available=False)
    assert view.loc[0, "rwi_mean"] == pytest.approx(0.75)
