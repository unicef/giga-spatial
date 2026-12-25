"""Classes that take credentials from Config read them when called and never show them."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gigaspatial.config import Config, config

REPO_ROOT = Path(__file__).resolve().parents[2]

SWEEP = """
import importlib, inspect, json, pkgutil, sys
import gigaspatial

skipped = []
for info in pkgutil.walk_packages(gigaspatial.__path__, "gigaspatial."):
    try:
        importlib.import_module(info.name)
    except ImportError as error:
        skipped.append(f"{info.name}: {error}")

def shown(cls_or_function):
    try:
        yield "signature", str(inspect.signature(cls_or_function))
    except (TypeError, ValueError):
        pass
    if inspect.isclass(cls_or_function):
        for name, value in vars(cls_or_function).items():
            if inspect.isfunction(value):
                yield name, str(inspect.signature(value))
            elif not name.startswith("__"):
                yield name, repr(value)

checked, leaks = set(), set()
for module_name, module in list(sys.modules.items()):
    if not module_name.startswith("gigaspatial"):
        continue
    for item in vars(module).values():
        if not (inspect.isclass(item) or inspect.isfunction(item)):
            continue
        if not item.__module__.startswith("gigaspatial"):
            continue
        label = f"{item.__module__}.{item.__qualname__}"
        checked.add(label)
        leaks.update(f"{label} ({where})" for where, text in shown(item) if "s3cr3t" in text)

print(json.dumps({"checked": sorted(checked), "leaks": sorted(leaks), "skipped": skipped}))
"""


def test_no_signature_or_class_attribute_holds_a_credential(tmp_path):
    secrets = {
        name: f"s3cr3t-{name}"
        for name in Config.model_fields
        if name.endswith(("KEY", "TOKEN", "PASSWORD", "CONNECTION_STRING"))
    }
    secrets["DB_CONFIG"] = json.dumps({"host": "s3cr3t-host", "password": "s3cr3t-db"})

    result = subprocess.run(
        [sys.executable, "-c", SWEEP],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "GIGASPATIAL_ENV_FILE": "", **secrets},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.splitlines()[-1])
    assert "gigaspatial.handlers.opencellid.OpenCellIDConfig" in report["checked"]
    assert "gigaspatial.core.io.snowflake_data_store.SnowflakeDataStore" in report["checked"]
    assert report["leaks"] == []


def _opencellid():
    from gigaspatial.handlers.opencellid import OpenCellIDConfig

    return OpenCellIDConfig(), "api_token"


def _nasa_srtm():
    from gigaspatial.handlers.nasa.srtm import NasaSRTMConfig

    return NasaSRTMConfig(), "earthdata_password"


def _maxar():
    from gigaspatial.image_downloaders.maxar_image import MaxarConfig

    return MaxarConfig(), "api_key"


def _mapbox():
    from gigaspatial import MapboxImageDownloader

    return MapboxImageDownloader(), "access_token"


def _healthsites():
    from gigaspatial import HealthSitesFetcher

    return HealthSitesFetcher(country="Kenya"), "api_key"


def _peeringdb():
    from gigaspatial import PeeringDBFetcher

    return PeeringDBFetcher(), "api_key"


def _school_locations():
    from gigaspatial import GigaSchoolLocationFetcher

    return GigaSchoolLocationFetcher(country="KEN"), "api_key"


def _school_profile():
    from gigaspatial import GigaSchoolProfileFetcher

    return GigaSchoolProfileFetcher(country="KEN"), "api_key"


def _school_measurements():
    from gigaspatial import GigaSchoolMeasurementsFetcher

    fetcher = GigaSchoolMeasurementsFetcher(
        country="KEN", start_date="2026-01-01", end_date="2026-01-02"
    )
    return fetcher, "api_key"


def _countries():
    from gigaspatial import GigaCountriesFetcher

    return GigaCountriesFetcher(), "api_key"


def _snowflake():
    pytest.importorskip("snowflake.connector")
    from gigaspatial import SnowflakeDataStore

    store = SnowflakeDataStore(
        account="a", user="u", warehouse="w", database="d", schema="s", stage_name="t"
    )
    return store, "password"


@pytest.mark.parametrize(
    "field, build",
    [
        ("OPENCELLID_ACCESS_TOKEN", _opencellid),
        ("EARTHDATA_PASSWORD", _nasa_srtm),
        ("MAXAR_API_KEY", _maxar),
        ("MAPBOX_ACCESS_TOKEN", _mapbox),
        ("HEALTHSITES_API_KEY", _healthsites),
        ("PEERINGDB_API_KEY", _peeringdb),
        ("GIGA_SCHOOL_LOCATION_API_KEY", _school_locations),
        ("GIGA_SCHOOL_PROFILE_API_KEY", _school_profile),
        ("GIGA_SCHOOL_MEASUREMENTS_API_KEY", _school_measurements),
        ("GIGA_COUNTRIES_API_KEY", _countries),
        ("SNOWFLAKE_PASSWORD", _snowflake),
    ],
)
def test_a_configured_credential_reaches_the_instance_but_not_its_repr(
    monkeypatch, field, build
):
    monkeypatch.setattr(config, field, "s3cr3t-value")

    instance, attribute = build()

    assert getattr(instance, attribute) == "s3cr3t-value"
    assert "s3cr3t-value" not in repr(instance)


def test_an_explicit_empty_credential_is_not_replaced(monkeypatch):
    from gigaspatial import MapboxImageDownloader

    monkeypatch.setattr(config, "MAPBOX_ACCESS_TOKEN", "s3cr3t-value")

    assert MapboxImageDownloader(access_token="").access_token == ""


def test_adls_reads_its_credentials_from_config(monkeypatch):
    pytest.importorskip("azure.storage.blob")
    from gigaspatial import ADLSDataStore

    monkeypatch.setattr(
        config,
        "ADLS_CONNECTION_STRING",
        "DefaultEndpointsProtocol=https;AccountName=fromconfig;"
        "AccountKey=czNjcjN0;EndpointSuffix=core.windows.net",
    )
    assert ADLSDataStore(container="c").blob_service_client.account_name == "fromconfig"

    monkeypatch.setattr(config, "ADLS_SAS_TOKEN", "sig=s3cr3t")
    store = ADLSDataStore(
        container="c",
        connection_string="",
        account_url="https://fromsas.blob.core.windows.net",
    )
    assert store.blob_service_client.account_name == "fromsas"


def test_db_connection_reads_db_config_and_arguments_win(monkeypatch):
    pytest.importorskip("sqlalchemy")
    from gigaspatial.core.io import database

    monkeypatch.setattr(database, "create_engine", lambda url, **kwargs: url)
    monkeypatch.setattr(
        config,
        "DB_CONFIG",
        {"host": "db.internal", "port": 5432, "user": "u", "password": "p@ss", "database": "d"},
    )

    configured = database.DBConnection()
    overridden = database.DBConnection(host="other", schema="giga")

    assert configured.get_connection_string() == (
        "postgresql://u:p%40ss@db.internal:5432/d?sslmode=require"
    )
    assert configured.default_schema == "public"
    assert "@other:5432/" in overridden.get_connection_string()
    assert overridden.default_schema == "giga"
