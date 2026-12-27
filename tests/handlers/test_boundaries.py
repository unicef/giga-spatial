"""Offline unit tests for AdminBoundaries.from_geoboundaries()."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from gigaspatial.handlers.boundaries import AdminBoundaries
from gigaspatial.handlers.hdx import HDXConfig


def _sample_geoboundaries_geojson(
    *,
    shape_id: str = "RWA-ADM1-1",
    shape_name: str = "Kigali",
    shape_group: str = "RWA",
) -> dict[str, Any]:
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "shapeID": shape_id,
                    "shapeName": shape_name,
                    "shapeGroup": shape_group,
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [30.0, -2.0],
                            [30.2, -2.0],
                            [30.2, -1.8],
                            [30.0, -1.8],
                            [30.0, -2.0],
                        ]
                    ],
                },
            }
        ],
    }


class _FakeHDXResource:
    def __init__(self, name: str, payload: dict[str, Any]) -> None:
        self.data = {"name": name}
        self._payload = payload

    def download(self, folder: str) -> tuple[str, str]:
        target = Path(folder) / self.data["name"]
        target.write_text(json.dumps(self._payload), encoding="utf-8")
        return f"https://data.humdata.org/{self.data['name']}", str(target)


class _FakeHDXDataset:
    def __init__(self, resources: list[_FakeHDXResource]) -> None:
        self._resources = resources

    def get_resources(self) -> list[_FakeHDXResource]:
        return self._resources


def test_from_geoboundaries_uses_hdx_organization_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Primary HDX lookup uses organization:'geoboundaries' and does not hit the API."""
    queries: list[tuple[str, int | None]] = []
    payload = _sample_geoboundaries_geojson()

    def _fake_search_datasets(query: str, rows: int | None = None, **_kwargs: Any):
        queries.append((query, rows))
        return [
            _FakeHDXDataset(
                [
                    _FakeHDXResource("geoBoundaries-RWA-ADM0.geojson", payload),
                    _FakeHDXResource("geoBoundaries-RWA-ADM1.geojson", payload),
                ]
            )
        ]

    def _fail_urlopen(*_args: Any, **_kwargs: Any):
        raise AssertionError("geoBoundaries API fallback should not be called when HDX succeeds")

    monkeypatch.setattr(HDXConfig, "search_datasets", staticmethod(_fake_search_datasets))
    monkeypatch.setattr(urllib.request, "urlopen", _fail_urlopen)

    result = AdminBoundaries.from_geoboundaries("RWA", admin_level=1)

    assert queries == [('organization:"geoboundaries" AND groups:"rwa"', 1)]
    assert len(result.entities) == 1
    entity = result.entities[0]
    assert entity.boundary_id == "RWA-ADM1-1"
    assert entity.name == "Kigali"
    assert entity.country_iso == "RWA"
    assert int(entity.admin_level) == 1


class _FakeHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def _install_fake_geoboundaries_api(
    monkeypatch: pytest.MonkeyPatch,
    *,
    iso3: str = "RWA",
    admin_level: int = 1,
    payload: dict[str, Any] | None = None,
) -> list[tuple[str, float | None]]:
    """Stub urllib.request.urlopen for the geoBoundaries metadata and GeoJSON URLs."""
    geojson_payload = payload or _sample_geoboundaries_geojson(
        shape_id=f"{iso3}-ADM{admin_level}-1",
        shape_name="Kigali",
        shape_group=iso3,
    )
    meta_url = f"https://www.geoboundaries.org/api/current/gbOpen/{iso3}/ADM{admin_level}/"
    gj_url = f"https://github.com/wmgeolab/geoBoundaries/raw/main/releaseData/gbOpen/{iso3}/ADM{admin_level}/geoBoundaries-{iso3}-ADM{admin_level}.geojson"
    requests_seen: list[tuple[str, float | None]] = []

    def _fake_urlopen(req: Any, timeout: float | None = None) -> _FakeHTTPResponse:
        url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
        requests_seen.append((url, timeout))
        if url == meta_url:
            return _FakeHTTPResponse(
                json.dumps({"gjDownloadURL": gj_url}).encode("utf-8")
            )
        if url == gj_url:
            return _FakeHTTPResponse(json.dumps(geojson_payload).encode("utf-8"))
        raise AssertionError(f"Unexpected URL requested: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    return requests_seen


def test_from_geoboundaries_falls_back_to_api_when_hdx_returns_no_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When HDX returns no datasets, fall back to the official geoBoundaries API."""
    monkeypatch.setattr(HDXConfig, "search_datasets", staticmethod(lambda **_kw: []))
    requests_seen = _install_fake_geoboundaries_api(monkeypatch, iso3="RWA", admin_level=1)

    result = AdminBoundaries.from_geoboundaries("rwa", admin_level=1)

    assert len(requests_seen) == 2
    assert requests_seen[0][0] == "https://www.geoboundaries.org/api/current/gbOpen/RWA/ADM1/"
    assert requests_seen[0][1] is not None and requests_seen[0][1] > 0
    assert requests_seen[1][0].endswith("geoBoundaries-RWA-ADM1.geojson")
    assert requests_seen[1][1] is not None and requests_seen[1][1] > 0

    assert len(result.entities) == 1
    entity = result.entities[0]
    assert entity.boundary_id == "RWA-ADM1-1"
    assert entity.name == "Kigali"
    assert entity.country_iso == "RWA"
    assert int(entity.admin_level) == 1


def test_from_geoboundaries_falls_back_to_api_when_hdx_missing_resource(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When HDX has a dataset but lacks the requested ADM level, fall back to the API."""
    payload = _sample_geoboundaries_geojson()
    monkeypatch.setattr(
        HDXConfig,
        "search_datasets",
        staticmethod(
            lambda **_kw: [_FakeHDXDataset([_FakeHDXResource("geoBoundaries-RWA-ADM0.geojson", payload)])]
        ),
    )
    requests_seen = _install_fake_geoboundaries_api(monkeypatch, iso3="RWA", admin_level=1)

    result = AdminBoundaries.from_geoboundaries("RWA", admin_level=1)

    assert len(requests_seen) == 2
    assert len(result.entities) == 1
    assert result.entities[0].boundary_id == "RWA-ADM1-1"


@pytest.mark.parametrize(
    "hdx_error",
    [
        RuntimeError("HDX search failed"),
        ImportError("HDX operations require 'hdx-python-api'."),
    ],
)
def test_from_geoboundaries_falls_back_to_api_when_hdx_search_raises(
    monkeypatch: pytest.MonkeyPatch,
    hdx_error: Exception,
) -> None:
    """When HDX lookup raises an error, fall back to the official geoBoundaries API."""
    def _raise_search(**_kw: Any):
        raise hdx_error

    monkeypatch.setattr(HDXConfig, "search_datasets", staticmethod(_raise_search))
    requests_seen = _install_fake_geoboundaries_api(monkeypatch, iso3="RWA", admin_level=0)

    result = AdminBoundaries.from_geoboundaries("RWA", admin_level=0)

    assert len(requests_seen) == 2
    assert requests_seen[0][0] == "https://www.geoboundaries.org/api/current/gbOpen/RWA/ADM0/"
    assert len(result.entities) == 1
    assert result.entities[0].boundary_id == "RWA-ADM0-1"
    assert int(result.entities[0].admin_level) == 0


def test_from_geoboundaries_falls_back_to_api_when_hdx_download_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When HDX resource download fails, fall back to the official geoBoundaries API."""
    class _FailingResource:
        data = {"name": "geoBoundaries-RWA-ADM1.geojson"}

        def download(self, folder: str):
            raise OSError("HDX download failed")

    monkeypatch.setattr(
        HDXConfig,
        "search_datasets",
        staticmethod(lambda **_kw: [_FakeHDXDataset([_FailingResource()])]),
    )
    requests_seen = _install_fake_geoboundaries_api(monkeypatch, iso3="RWA", admin_level=1)

    result = AdminBoundaries.from_geoboundaries("RWA", admin_level=1)

    assert len(requests_seen) == 2
    assert len(result.entities) == 1
    assert result.entities[0].boundary_id == "RWA-ADM1-1"


def test_from_geoboundaries_raises_value_error_when_both_sources_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raise ValueError with both causes when HDX and geoBoundaries API both fail."""
    monkeypatch.setattr(HDXConfig, "search_datasets", staticmethod(lambda **_kw: []))

    def _fail_urlopen(*_args: Any, **_kwargs: Any):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", _fail_urlopen)

    with pytest.raises(ValueError, match="No geoBoundaries resource for RWA ADM1") as exc_info:
        AdminBoundaries.from_geoboundaries("RWA", admin_level=1)

    message = str(exc_info.value)
    assert "HDX:" in message
    assert "geoBoundaries API:" in message


def test_from_geoboundaries_raises_value_error_when_api_missing_download_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raise ValueError when the geoBoundaries API response omits gjDownloadURL."""
    monkeypatch.setattr(HDXConfig, "search_datasets", staticmethod(lambda **_kw: []))
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: _FakeHTTPResponse(json.dumps({"boundaryISO": "RWA"}).encode("utf-8")),
    )

    with pytest.raises(ValueError, match="missing gjDownloadURL"):
        AdminBoundaries.from_geoboundaries("RWA", admin_level=1)


def test_from_geoboundaries_rejects_non_http_download_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject non-HTTP(S) gjDownloadURL values from the geoBoundaries API."""
    monkeypatch.setattr(HDXConfig, "search_datasets", staticmethod(lambda **_kw: []))
    calls = 0

    def _fake_urlopen(*_args: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        nonlocal calls
        calls += 1
        return _FakeHTTPResponse(
            json.dumps({"gjDownloadURL": "file:///etc/passwd"}).encode("utf-8")
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    with pytest.raises(ValueError, match="Unsupported geoBoundaries download URL scheme"):
        AdminBoundaries.from_geoboundaries("RWA", admin_level=1)

    assert calls == 1


def test_from_geoboundaries_raises_value_error_when_api_geojson_download_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raise ValueError when metadata succeeds but downloading gjDownloadURL fails."""
    monkeypatch.setattr(HDXConfig, "search_datasets", staticmethod(lambda **_kw: []))
    meta_url = "https://www.geoboundaries.org/api/current/gbOpen/RWA/ADM1/"
    gj_url = "https://example.com/geoBoundaries-RWA-ADM1.geojson"

    def _fake_urlopen(req: Any, timeout: float | None = None) -> _FakeHTTPResponse:
        url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
        if url == meta_url:
            return _FakeHTTPResponse(json.dumps({"gjDownloadURL": gj_url}).encode("utf-8"))
        raise urllib.error.HTTPError(url, 502, "Bad Gateway", hdrs=None, fp=None)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    with pytest.raises(ValueError, match="No geoBoundaries resource for RWA ADM1"):
        AdminBoundaries.from_geoboundaries("RWA", admin_level=1)


