"""Offline regression tests for OpenCellIDHandler using the sanitized HTML fixture."""

import gzip
from pathlib import Path
from types import SimpleNamespace

import pytest

from gigaspatial.handlers import opencellid as ocid_module
from gigaspatial.handlers.base import fetch as fetch_module
from gigaspatial.handlers.opencellid import OpenCellIDConfig, OpenCellIDHandler


FIXTURE_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "opencellid" / "downloads.html"
)


def _load_fixture_html() -> str:
    return FIXTURE_PATH.read_text(encoding="utf-8")


def _fake_response(text: str, status_code: int = 200, url: str = "https://opencellid.org/downloads.php"):
    def _raise_for_status():
        if status_code >= 400:
            import requests

            resp = requests.Response()
            resp.status_code = status_code
            resp.url = url
            resp.reason = "Error"
            resp.raise_for_status()

    return SimpleNamespace(text=text, status_code=status_code, url=url, raise_for_status=_raise_for_status)


def test_resolve_single_mcc_country_posts_token_and_parses_fixture(tmp_path, monkeypatch):
    calls = []
    fixture_html = _load_fixture_html()

    def fake_post(url, data=None, timeout=None, **kwargs):
        calls.append({"url": url, "data": data, "timeout": timeout})
        return _fake_response(fixture_html)

    monkeypatch.setattr(ocid_module.requests, "post", fake_post)

    handler = OpenCellIDHandler(base_path=tmp_path, api_token="test-token-abc")
    units = handler.config.get_relevant_data_units("ZW")

    assert len(calls) == 1
    assert calls[0]["url"] == "https://opencellid.org/downloads.php"
    assert calls[0]["data"] == {"token": "test-token-abc"}
    assert len(units) == 1
    assert units[0]["country"] == "ZW"
    assert units[0]["url"] == (
        "https://opencellid.org/ocid/downloads?token=REDACTED&type=mcc&file=648.csv.gz"
    )
    assert handler.config.get_data_unit_path(units[0]) == tmp_path / "zw" / "648.csv.gz"


def test_resolve_multi_mcc_country_returns_all_links(tmp_path, monkeypatch):
    fixture_html = _load_fixture_html()
    monkeypatch.setattr(
        ocid_module.requests,
        "post",
        lambda url, data=None, timeout=None, **kwargs: _fake_response(fixture_html),
    )

    handler = OpenCellIDHandler(base_path=tmp_path, api_token="test-token-abc")
    units = handler.config.get_relevant_data_units("ZA")

    assert [u["country"] for u in units] == ["ZA", "ZA"]
    assert [u["url"] for u in units] == [
        "https://opencellid.org/ocid/downloads?token=REDACTED&type=mcc&file=651.csv.gz",
        "https://opencellid.org/ocid/downloads?token=REDACTED&type=mcc&file=655.csv.gz",
    ]
    assert [handler.config.get_data_unit_path(u) for u in units] == [
        tmp_path / "za" / "651.csv.gz",
        tmp_path / "za" / "655.csv.gz",
    ]


@pytest.mark.parametrize(
    ("legacy_url", "expected_post_url"),
    [
        (
            "https://opencellid.org/downloads.php?token=",
            "https://opencellid.org/downloads.php",
        ),
        (
            "https://opencellid.org/downloads.php?foo=1&token=old-secret",
            "https://opencellid.org/downloads.php?foo=1",
        ),
    ],
)
def test_legacy_download_url_strips_token_query_param(
    tmp_path, monkeypatch, legacy_url, expected_post_url
):
    fixture_html = _load_fixture_html()
    posted_urls = []

    def fake_post(url, data=None, timeout=None, **kwargs):
        posted_urls.append(url)
        return _fake_response(fixture_html)

    monkeypatch.setattr(ocid_module.requests, "post", fake_post)

    config = OpenCellIDConfig(
        base_path=tmp_path, api_token="test-token-abc", download_url=legacy_url
    )
    units = config.get_relevant_data_units("ZW")

    assert posted_urls == [expected_post_url]
    assert config.download_url == legacy_url
    assert len(units) == 1


def test_loose_table_and_header_matching_with_relative_hrefs(tmp_path, monkeypatch):
    html = """
    <html><body>
      <table><tr><th>Summary</th><th>Value</th></tr><tr><td>Total</td><td>1</td></tr></table>
      <table id="renamed-table">
        <tr><th>Country</th><th>  COUNTRY\n  CODE </th><th>Available Files</th></tr>
        <tr>
          <td>Zimbabwe</td>
          <td>zw</td>
          <td><a href="/ocid/downloads?token=REDACTED&amp;type=mcc&amp;file=648.csv.gz">648</a></td>
        </tr>
      </table>
    </body></html>
    """
    monkeypatch.setattr(
        ocid_module.requests,
        "post",
        lambda url, data=None, timeout=None, **kwargs: _fake_response(html),
    )

    config = OpenCellIDConfig(base_path=tmp_path, api_token="test-token-abc")
    units = config.get_relevant_data_units("ZW")

    assert len(units) == 1
    assert units[0]["url"] == (
        "https://opencellid.org/ocid/downloads?token=REDACTED&type=mcc&file=648.csv.gz"
    )
    assert config.get_data_unit_path(units[0]) == tmp_path / "zw" / "648.csv.gz"


@pytest.mark.parametrize("blank_token", ["", "   "])
def test_empty_api_token_fails_fast_without_http_request(tmp_path, monkeypatch, blank_token):
    def unexpected_post(*args, **kwargs):
        raise AssertionError("requests.post should not be called when api_token is blank")

    monkeypatch.setattr(ocid_module.requests, "post", unexpected_post)

    config = OpenCellIDConfig(base_path=tmp_path, api_token=blank_token)
    with pytest.raises(ValueError, match="OpenCellID API token is not set"):
        config.get_relevant_data_units("ZW")


@pytest.mark.parametrize(
    "html",
    [
        '<html><body><form id="show-files" action="/downloads.php" method="post"></form></body></html>',
        "<html><body><table><tr><th>Name</th><th>Other</th></tr><tr><td>X</td><td>Y</td></tr></table></body></html>",
    ],
)
def test_missing_table_raises_clear_error_without_raw_html(tmp_path, monkeypatch, html):
    monkeypatch.setattr(
        ocid_module.requests,
        "post",
        lambda url, data=None, timeout=None, **kwargs: _fake_response(html),
    )

    config = OpenCellIDConfig(base_path=tmp_path, api_token="test-token-abc")
    with pytest.raises(
        ValueError,
        match="OpenCellID returned no download table; the token may be invalid or the page layout changed.",
    ) as exc_info:
        config.get_relevant_data_units("ZW")

    assert "<" not in str(exc_info.value)


def test_country_with_zero_files_raises_clear_error(tmp_path, monkeypatch):
    fixture_html = _load_fixture_html()
    monkeypatch.setattr(
        ocid_module.requests,
        "post",
        lambda url, data=None, timeout=None, **kwargs: _fake_response(fixture_html),
    )

    config = OpenCellIDConfig(base_path=tmp_path, api_token="test-token-abc")
    with pytest.raises(
        ValueError, match="OpenCellID lists KN but has no files for it right now."
    ):
        config.get_relevant_data_units("KN")


def test_unknown_country_raises_clear_error(tmp_path, monkeypatch):
    fixture_html = _load_fixture_html()
    monkeypatch.setattr(
        ocid_module.requests,
        "post",
        lambda url, data=None, timeout=None, **kwargs: _fake_response(fixture_html),
    )

    config = OpenCellIDConfig(base_path=tmp_path, api_token="test-token-abc")
    with pytest.raises(
        ValueError, match="Country code US not found in OpenCellID database."
    ):
        config.get_relevant_data_units("US")


def _fake_download_response(payload: bytes):
    return SimpleNamespace(
        headers={"content-length": str(len(payload))},
        raise_for_status=lambda: None,
        iter_content=lambda chunk_size=1024: iter([payload]),
        close=lambda: None,
    )


@pytest.mark.parametrize(
    "payload",
    [
        b"INVALID_TOKEN\n",
        gzip.compress(b"INVALID_TOKEN\n"),
    ],
)
def test_invalid_token_download_body_raises_clear_error_without_echoing_token(
    tmp_path, monkeypatch, payload
):
    secret = "bogus-secret-token-999"
    html_with_bogus_token = _load_fixture_html().replace("REDACTED", secret)
    monkeypatch.setattr(
        ocid_module.requests,
        "post",
        lambda url, data=None, timeout=None, **kwargs: _fake_response(
            html_with_bogus_token
        ),
    )
    monkeypatch.setattr(
        fetch_module.requests,
        "get",
        lambda url, stream=True, timeout=None, **kwargs: _fake_download_response(
            payload
        ),
    )

    handler = OpenCellIDHandler(base_path=tmp_path, api_token=secret, n_workers=1)
    with pytest.raises(RuntimeError, match="invalid") as exc_info:
        handler.load_data("ZW")

    assert secret not in str(exc_info.value)


def test_rate_limited_download_body_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ocid_module.requests,
        "post",
        lambda url, data=None, timeout=None, **kwargs: _fake_response(
            _load_fixture_html()
        ),
    )
    monkeypatch.setattr(
        fetch_module.requests,
        "get",
        lambda url, stream=True, timeout=None, **kwargs: _fake_download_response(
            b"RATE_LIMITED\n"
        ),
    )

    handler = OpenCellIDHandler(
        base_path=tmp_path, api_token="test-token-abc", n_workers=1
    )
    with pytest.raises(RuntimeError, match="rate limit"):
        handler.load_data("ZW")
