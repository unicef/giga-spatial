import types

import pytest

import gigaspatial.fetchers.osm.pois as osm_pois
from gigaspatial import OSMLocationFetcher
from gigaspatial.config import config


def _fake_response(payload):
    resp = types.SimpleNamespace()
    resp.raise_for_status = lambda: None
    resp.json = lambda: payload
    return resp


@pytest.fixture
def capture_requests(monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(("GET", url, kwargs))
        return _fake_response({"elements": []})

    def fake_post(url, **kwargs):
        calls.append(("POST", url, kwargs))
        return _fake_response({"elements": []})

    monkeypatch.setattr(osm_pois.requests, "get", fake_get)
    monkeypatch.setattr(osm_pois.requests, "post", fake_post)
    return calls


def test_fetch_locations_uses_configured_overpass_url_on_get(monkeypatch, capture_requests):
    monkeypatch.setattr(config, "OVERPASS_URL", "https://overpass.example.test/api/interpreter")
    fetcher = OSMLocationFetcher(country="RWA", location_types=["school"])
    assert fetcher.base_url == "https://overpass.example.test/api/interpreter"
    fetcher.fetch_locations()

    assert len(capture_requests) == 2
    assert all(method == "GET" for method, _, _ in capture_requests)
    assert all(url == "https://overpass.example.test/api/interpreter" for _, url, _ in capture_requests)


def test_fetch_locations_uses_configured_overpass_url_on_post(monkeypatch, capture_requests):
    monkeypatch.setattr(config, "OVERPASS_URL", "https://overpass.example.test/api/interpreter")
    monkeypatch.setattr(osm_pois, "MAX_GET_QUERY_LENGTH", 1)
    fetcher = OSMLocationFetcher(country="RWA", location_types=["school"])
    assert fetcher.base_url == "https://overpass.example.test/api/interpreter"
    fetcher.fetch_locations()

    assert len(capture_requests) == 2
    assert all(method == "POST" for method, _, _ in capture_requests)
    assert all(url == "https://overpass.example.test/api/interpreter" for _, url, _ in capture_requests)


def test_base_url_resolves_at_construction(monkeypatch, capture_requests):
    monkeypatch.setattr(config, "OVERPASS_URL", "https://overpass.example.test/api/interpreter")
    fetcher = OSMLocationFetcher(country="RWA", location_types=["school"])
    assert fetcher.base_url == "https://overpass.example.test/api/interpreter"

    monkeypatch.setattr(config, "OVERPASS_URL", "https://later.example.test/api/interpreter")
    fetcher.fetch_locations()

    assert fetcher.base_url == "https://overpass.example.test/api/interpreter"
    assert len(capture_requests) == 2
    assert all(url == "https://overpass.example.test/api/interpreter" for _, url, _ in capture_requests)


def test_explicit_base_url_overrides_overpass_url(monkeypatch, capture_requests):
    monkeypatch.setattr(config, "OVERPASS_URL", "https://overpass.example.test/api/interpreter")
    fetcher = OSMLocationFetcher(
        country="RWA",
        location_types=["school"],
        base_url="https://custom.example.test/api/interpreter",
    )
    assert fetcher.base_url == "https://custom.example.test/api/interpreter"
    fetcher.fetch_locations()

    assert len(capture_requests) == 2
    assert all(url == "https://custom.example.test/api/interpreter" for _, url, _ in capture_requests)


def test_get_admin_names_uses_configured_overpass_url(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append(("POST", url, kwargs))
        return _fake_response({"elements": [{"tags": {"name": "Kigali"}}]})

    monkeypatch.setattr(osm_pois.requests, "post", fake_post)
    monkeypatch.setattr(config, "OVERPASS_URL", "https://overpass.example.test/api/interpreter")

    names = OSMLocationFetcher.get_admin_names(admin_level=4, country="RWA")

    assert names == ["Kigali"]
    assert len(calls) == 1
    assert calls[0][1] == "https://overpass.example.test/api/interpreter"


def test_get_osm_countries_uses_configured_overpass_url(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append(("POST", url, kwargs))
        return _fake_response(
            {
                "elements": [
                    {
                        "tags": {
                            "name": "Rwanda",
                            "name:en": "Rwanda",
                            "ISO3166-1:alpha3": "RWA",
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(osm_pois.requests, "post", fake_post)
    monkeypatch.setattr(config, "OVERPASS_URL", "https://overpass.example.test/api/interpreter")

    result = OSMLocationFetcher.get_osm_countries(iso3_code="RWA")

    assert result["ISO3166-1:alpha3"] == "RWA"
    assert len(calls) == 1
    assert calls[0][1] == "https://overpass.example.test/api/interpreter"
