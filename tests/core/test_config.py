"""Config masks its secrets when printed or dumped, and reads .env only when asked."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from gigaspatial.config import Config

REPO_ROOT = Path(__file__).resolve().parents[2]

SECRET_FIELDS = [
    "ADLS_CONNECTION_STRING",
    "ADLS_SAS_TOKEN",
    "MAPBOX_ACCESS_TOKEN",
    "MAXAR_API_KEY",
    "EARTHDATA_PASSWORD",
    "OPENCELLID_ACCESS_TOKEN",
    "GEOREPO_API_KEY",
    "GIGA_SCHOOL_LOCATION_API_KEY",
    "GIGA_SCHOOL_PROFILE_API_KEY",
    "GIGA_SCHOOL_MEASUREMENTS_API_KEY",
    "GIGA_COUNTRIES_API_KEY",
    "HEALTHSITES_API_KEY",
    "PEERINGDB_API_KEY",
    "HDX_KEY",
    "SNOWFLAKE_PASSWORD",
]

RENDERINGS = {
    "repr": repr,
    "str": str,
    "model_dump": lambda config: str(config.model_dump()),
    "model_dump_by_alias": lambda config: str(config.model_dump(by_alias=True)),
    "model_dump_json_mode": lambda config: str(config.model_dump(mode="json")),
    "model_dump_json": lambda config: config.model_dump_json(),
}


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    monkeypatch.delenv("GIGASPATIAL_ENV_FILE", raising=False)
    for name in Config.model_fields:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("render", RENDERINGS.values(), ids=RENDERINGS.keys())
@pytest.mark.parametrize("field", SECRET_FIELDS)
def test_a_secret_is_masked_but_still_readable_as_str(field, render):
    config = Config(**{field: "s3cr3t-value"})

    assert "s3cr3t-value" not in render(config)
    assert "***" in render(config)
    assert getattr(config, field) == "s3cr3t-value"


@pytest.mark.parametrize("render", RENDERINGS.values(), ids=RENDERINGS.keys())
def test_db_config_is_masked_whole(render):
    config = Config(DB_CONFIG={"host": "db.internal", "password": "s3cr3t-value"})

    assert "s3cr3t-value" not in render(config)
    assert "db.internal" not in render(config)
    assert config.DB_CONFIG["password"] == "s3cr3t-value"


@pytest.mark.parametrize("render", RENDERINGS.values(), ids=RENDERINGS.keys())
def test_undeclared_settings_are_masked(render):
    config = Config(SOME_OTHER_SERVICE="s3cr3t-value")

    assert "s3cr3t-value" not in render(config)
    assert "SOME_OTHER_SERVICE" in render(config)
    assert config.SOME_OTHER_SERVICE == "s3cr3t-value"


def test_every_field_named_like_a_credential_is_masked():
    markers = ("KEY", "TOKEN", "PASSWORD", "SECRET", "CONNECTION_STRING")
    names = [n for n in Config.model_fields if n.endswith(markers)]

    dumped = Config(**dict.fromkeys(names, "s3cr3t-value")).model_dump(include=set(names))

    assert dumped == dict.fromkeys(names, "***")


def test_a_secret_assigned_later_is_masked():
    config = Config()
    config.HDX_KEY = "s3cr3t-value"

    assert "s3cr3t-value" not in repr(config)
    assert config.model_dump()["HDX_KEY"] == "***"


def test_unset_secrets_and_ordinary_settings_stay_visible():
    dumped = Config(EARTHDATA_USERNAME="utku", ROOT_DATA_DIR="/data").model_dump()

    assert dumped["HDX_KEY"] == ""
    assert dumped["DB_CONFIG"] is None
    assert dumped["EARTHDATA_USERNAME"] == "utku"
    assert dumped["ROOT_DATA_DIR"] == Path("/data")
    assert dumped["OVERPASS_URL"] == "https://overpass-api.de/api/interpreter"


def test_dump_filters_still_apply():
    config = Config(HDX_KEY="s3cr3t-value")

    assert config.model_dump(include={"HDX_KEY"}) == {"HDX_KEY": "***"}
    assert "HDX_KEY" not in config.model_dump(exclude={"HDX_KEY"})
    assert json.loads(config.model_dump_json(include={"HDX_KEY"})) == {"HDX_KEY": "***"}


def test_validation_errors_do_not_show_the_input():
    with pytest.raises(ValidationError) as error:
        Config(DB_CONFIG="s3cr3t-value")

    assert "s3cr3t-value" not in str(error.value)
    assert "DB_CONFIG" in str(error.value)


def _import_config(cwd, code="", **env):
    """Import gigaspatial.config in a new interpreter, as a user's script would."""
    clean = {k: v for k, v in os.environ.items() if k not in Config.model_fields}
    clean.pop("GIGASPATIAL_ENV_FILE", None)
    clean.pop("PYTHONWARNINGS", None)
    clean["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        [sys.executable, "-c", f"from gigaspatial.config import Config, config\n{code}"],
        cwd=cwd,
        env={**clean, **env},
        capture_output=True,
        text=True,
    )


PRINT_KEY = "print(repr(config.HDX_KEY))"


@pytest.fixture
def project(tmp_path):
    (tmp_path / ".env").write_text("HDX_KEY=from-dotenv\n")
    return tmp_path


def test_a_dotenv_in_the_current_directory_is_ignored_with_a_warning(project):
    result = _import_config(project, PRINT_KEY)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "''"
    assert result.stderr.count("UserWarning") == 1
    assert "GIGASPATIAL_ENV_FILE" in result.stderr
    assert "from-dotenv" not in result.stderr


def test_no_warning_without_a_dotenv(tmp_path):
    result = _import_config(tmp_path, PRINT_KEY)

    assert result.returncode == 0, result.stderr
    assert "GIGASPATIAL_ENV_FILE" not in result.stderr


def test_an_empty_env_file_variable_counts_as_unset(project):
    result = _import_config(project, PRINT_KEY, GIGASPATIAL_ENV_FILE="")

    assert result.stdout.strip() == "''"
    assert "GIGASPATIAL_ENV_FILE" in result.stderr


@pytest.mark.parametrize("form", ["relative", "absolute", "home"])
def test_the_env_file_variable_opts_in(project, form):
    value = {"relative": ".env", "absolute": str(project / ".env"), "home": "~/.env"}[form]

    result = _import_config(
        project,
        PRINT_KEY,
        GIGASPATIAL_ENV_FILE=value,
        HOME=str(project),
        USERPROFILE=str(project),
    )

    assert result.stdout.strip() == "'from-dotenv'", result.stderr
    assert "UserWarning" not in result.stderr


def test_environment_variables_win_over_the_env_file(project):
    result = _import_config(
        project, PRINT_KEY, GIGASPATIAL_ENV_FILE=".env", HDX_KEY="from-environment"
    )

    assert result.stdout.strip() == "'from-environment'"


def test_a_missing_env_file_raises(tmp_path):
    result = _import_config(tmp_path, GIGASPATIAL_ENV_FILE="missing.env")

    assert result.returncode != 0
    assert "FileNotFoundError" in result.stderr
    assert "missing.env" in result.stderr


def test_the_env_file_argument_overrides_the_variable(project, monkeypatch):
    other = project / "other.env"
    other.write_text("HDX_KEY=from-other\n")
    monkeypatch.setenv("GIGASPATIAL_ENV_FILE", str(project / ".env"))

    assert Config().HDX_KEY == "from-dotenv"
    assert Config(_env_file=other).HDX_KEY == "from-other"
    assert Config(_env_file=None).HDX_KEY == ""


def test_a_subclass_can_name_its_own_env_file(project, monkeypatch):
    class ProjectConfig(Config):
        model_config = {"env_file": str(project / ".env")}

    assert ProjectConfig().HDX_KEY == "from-dotenv"

    (project / "other.env").write_text("HDX_KEY=from-other\n")
    monkeypatch.setenv("GIGASPATIAL_ENV_FILE", str(project / "other.env"))
    assert ProjectConfig().HDX_KEY == "from-other"
