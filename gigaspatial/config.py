from pathlib import Path
from pydantic import Field, field_validator, model_serializer
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional, Union, Literal, Dict, Any
import io
import os
import uuid
import warnings
from functools import lru_cache
import logging

ENV_FILE_VARIABLE = "GIGASPATIAL_ENV_FILE"

# Masked in repr() and model_dump(). Add every new credential field here.
_SECRET_FIELDS = frozenset(
    {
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
        "DB_CONFIG",
    }
)


def _env_file_from_environment() -> Optional[Path]:
    """Return the file named by ``GIGASPATIAL_ENV_FILE``, or None when it is unset or empty."""
    value = os.environ.get(ENV_FILE_VARIABLE)
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{ENV_FILE_VARIABLE} names a missing file: {path}")
    return path


class Config(BaseSettings):
    """
    Unified configuration with environment variable loading.
    Manages file system paths for different data tiers (bronze, silver, gold)
    and their subpaths. All paths can be overridden through environment variables.

    A ``.env`` file is read only when ``GIGASPATIAL_ENV_FILE`` names it or it is
    passed as ``_env_file``. Environment variables win over the file.

    Credentials, and settings this class does not declare, show as ``***`` in
    ``repr()``, ``model_dump()``, and ``model_dump_json()``. Reading the
    attribute returns the value.
    """

    # Azure Data Lake Storage (ADLS) configuration
    # Used for accessing and storing data in Azure Data Lake Storage
    ADLS_CONNECTION_STRING: str = Field(default="", alias="ADLS_CONNECTION_STRING")
    ADLS_CONTAINER_NAME: str = Field(default="", alias="ADLS_CONTAINER_NAME")
    ADLS_ACCOUNT_URL: str = Field(default="", alias="ADLS_ACCOUNT_URL")
    ADLS_SAS_TOKEN: str = Field(default="", alias="ADLS_SAS_TOKEN")

    # Google Cloud Platform (GCP) configuration
    # Used for accessing Google Cloud services and APIs
    GOOGLE_CLOUD_PROJECT: str = Field(default="", alias="GOOGLE_CLOUD_PROJECT")
    GOOGLE_SERVICE_ACCOUNT: str = Field(default="", alias="GOOGLE_SERVICE_ACCOUNT")
    GOOGLE_SERVICE_ACCOUNT_KEY_PATH: str = Field(
        "", alias="GOOGLE_SERVICE_ACCOUNT_KEY_PATH"
    )

    # API configuration
    # Used for accessing internal APIs and data sharing services
    API_PROFILE_FILE_PATH: Path = Field(
        default=Path("profile.share"), alias="API_PROFILE_FILE_PATH"
    )
    API_SHARE_NAME: str = Field(default="", alias="API_SHARE_NAME")
    API_SCHEMA_NAME: str = Field(default="", alias="API_SCHEMA_NAME")

    # Mapbox configuration
    # Used for accessing Mapbox imagery and mapping services
    MAPBOX_ACCESS_TOKEN: str = Field(default="", alias="MAPBOX_ACCESS_TOKEN")

    # Maxar configuration
    # Used for accessing Maxar satellite imagery and services
    MAXAR_API_KEY: str = Field("", alias="MAXAR_API_KEY")

    # NASA Earthdata configuration
    # Used for accessing NASA Earthdata services (e.g., SRTM elevation data)
    EARTHDATA_USERNAME: str = Field(default="", alias="EARTHDATA_USERNAME")
    EARTHDATA_PASSWORD: str = Field(default="", alias="EARTHDATA_PASSWORD")

    # OpenCellID configuration
    # Used for accessing OpenCellID mobile network cell tower data
    OPENCELLID_ACCESS_TOKEN: str = Field(default="", alias="OPENCELLID_ACCESS_TOKEN")

    # GeoRepo configuration
    # Used for accessing UNICEF GeoRepo administrative boundaries API
    GEOREPO_API_KEY: str = Field(default="", alias="GEOREPO_API_KEY")
    GEOREPO_USER_EMAIL: str = Field(default="", alias="GEOREPO_USER_EMAIL")

    # GIGA School APIs configuration
    # Used for accessing GIGA school location, profile, and measurements APIs
    GIGA_SCHOOL_LOCATION_API_KEY: str = Field(
        default="", alias="GIGA_SCHOOL_LOCATION_API_KEY"
    )
    GIGA_SCHOOL_PROFILE_API_KEY: str = Field(
        default="", alias="GIGA_SCHOOL_PROFILE_API_KEY"
    )
    GIGA_SCHOOL_MEASUREMENTS_API_KEY: str = Field(
        default="", alias="GIGA_SCHOOL_MEASUREMENTS_API_KEY"
    )
    GIGA_COUNTRIES_API_KEY: str = Field(default="", alias="GIGA_COUNTRIES_API_KEY")

    # Healthsites configuration
    # Used for accessing Healthsites global health facility data
    HEALTHSITES_API_KEY: str = Field(default="", alias="HEALTHSITES_API_KEY")

    # PeeringDB configuration
    # Used for higher rate limits on the PeeringDB API. Empty means anonymous.
    PEERINGDB_API_KEY: str = Field(default="", alias="PEERINGDB_API_KEY")

    # Humanitarian Data Exchange (HDX) configuration
    # Used for accessing HDX datasets and humanitarian indicators
    HDX_KEY: str = Field(default="", alias="HDX_KEY")
    HDX_USER_AGENT: str = Field(
        default="giga-spatial/1.0", alias="HDX_USER_AGENT"
    )

    # Overpass API configuration
    # Used for fetching OpenStreetMap POIs and road networks; set a mirror when the main server is down
    OVERPASS_URL: str = Field(
        default="https://overpass-api.de/api/interpreter", alias="OVERPASS_URL"
    )

    # Snowflake configuration
    # Used for connecting to Snowflake data warehouse
    SNOWFLAKE_ACCOUNT: str = Field(default="", alias="SNOWFLAKE_ACCOUNT")
    SNOWFLAKE_USER: str = Field(default="", alias="SNOWFLAKE_USER")
    SNOWFLAKE_PASSWORD: str = Field(default="", alias="SNOWFLAKE_PASSWORD")
    SNOWFLAKE_WAREHOUSE: str = Field(default="", alias="SNOWFLAKE_WAREHOUSE")
    SNOWFLAKE_DATABASE: str = Field(default="", alias="SNOWFLAKE_DATABASE")
    SNOWFLAKE_SCHEMA: str = Field(default="", alias="SNOWFLAKE_SCHEMA")
    SNOWFLAKE_STAGE_NAME: str = Field(default="", alias="SNOWFLAKE_STAGE_NAME")

    ROOT_DATA_DIR: Path = Field(
        default=Path("."),
        description="Root directory for all data tiers",
        alias="ROOT_DATA_DIR",
    )

    BRONZE_DATA_DIR: Path = Field(
        default=Path("bronze"),
        description="Root directory for raw/bronze tier data",
        alias="BRONZE_DIR",
    )
    SILVER_DATA_DIR: Path = Field(
        default=Path("silver"),
        description="Root directory for processed/silver tier data",
        alias="SILVER_DIR",
    )
    GOLD_DATA_DIR: Path = Field(
        default=Path("gold"),
        description="Root directory for final/gold tier data",
        alias="GOLD_DIR",
    )
    VIEWS_DATA_DIR: Path = Field(
        default=Path("views"),
        description="Root directory for views data",
        alias="VIEWS_DIR",
    )
    CACHE_DIR: Path = Field(
        default=Path("cache"),
        description="Directory for temporary/cache files",
        alias="CACHE_DIR",
    )
    ADMIN_BOUNDARIES_DATA_DIR: Optional[Path] = Field(
        default=None,
        description="Root directory for administrative boundary data",
        alias="ADMIN_BOUNDARIES_DIR",
    )
    DB_CONFIG: Optional[Dict] = Field(default=None, alias="DB_CONFIG")
    ENTITY_ID_NAMESPACE: str = Field(
        default=str(uuid.NAMESPACE_DNS), alias="ENTITY_ID_NAMESPACE"
    )

    DATA_TYPES: Dict[str, str] = Field(
        default={
            "google_open_buildings": "google_open_buildings",
            "google_obt": "google_obt",
            "mapbox_image": "mapbox_images",
            "microsoft_global_buildings": "microsoft_global_buildings",
            "google_microsoft_buildings": "google_microsoft_buildings",
            "ookla_speedtest": "ookla",
            "srtm": "srtm",
            "worldpop": "worldpop",
            "ghsl": "ghsl",
            "gshm": "gshm",
            "cems": "cems",
            "opencellid": "opencellid",
            "hdx": "hdx",
            "poi": "poi",
            "zonal": "zonal",
            "nasa_srtm": "nasa_srtm",
            "esa_worldcover": "esa_worldcover",
            "eth_canopy_height": "eth_canopy_height",
            "transmission_node": "transmission_node",
            "wireless_site": "wireless_site",
            "wireless_access_service": "wireless_access_service",
            "mobile_coverage": "mobile_coverage",
            "wri": "wri",
            "osm": "osm",
        },
        description="Mapping of data types to directory names",
    )

    def __init__(self, **values: Any) -> None:
        if "_env_file" not in values and (env_file := _env_file_from_environment()):
            values["_env_file"] = env_file
        super().__init__(**values)

    def _mask(self, name: Optional[str], value: Any) -> Any:
        """Return ``***`` for a set credential or undeclared setting, else the value."""
        is_secret = name in _SECRET_FIELDS or name in (self.model_extra or {})
        return "***" if is_secret and value else value

    def __repr_args__(self):
        for name, value in super().__repr_args__():
            yield name, self._mask(name, value)

    @model_serializer(mode="wrap")
    def _serialize_masked(self, handler) -> Dict[str, Any]:
        return {name: self._mask(name, value) for name, value in handler(self).items()}

    def get_logger(
        self, name="GigaSpatial", logger_level=logging.INFO, console_level=logging.INFO
    ):
        logger = logging.getLogger(name)
        logger.setLevel(logger_level)

        # Prevent duplicate logs in Jupyter/Notebook environments
        logger.propagate = False

        if not logger.hasHandlers():
            console_handler = logging.StreamHandler()
            # Set the specific handler level
            console_handler.setLevel(console_level)

            LOG_FORMAT = (
                "%(levelname) -10s  %(name) -10s %(asctime) " "-30s: %(message)s"
            )
            formatter = logging.Formatter(LOG_FORMAT)
            console_handler.setFormatter(formatter)

            logger.addHandler(console_handler)

        return logger

    def get_tqdm_logger_stream(self, logger: logging.Logger, level=logging.INFO):
        return TqdmToLogger(logger, level=level)

    def set_path(
        self,
        tier: Literal["root", "bronze", "silver", "gold", "views"],
        path: Union[str, Path],
    ) -> None:
        """Dynamically set the base path for a given tier."""
        if tier not in ["root", "bronze", "silver", "gold", "views"]:
            raise ValueError(
                f"Invalid tier: {tier}. Must be one of 'bronze', 'silver', 'gold', or 'views'."
            )

        if isinstance(path, str):
            path = Path(path)

        setattr(self, f"{tier.upper()}_DATA_DIR", path)

    def get_path(
        self,
        data_type: str,
        tier: Literal["bronze", "silver", "gold", "views"],
        version: Optional[str] = None,
    ) -> Path:
        """Dynamic path construction based on data type and tier."""
        if tier not in ["bronze", "silver", "gold", "views"]:
            raise ValueError(
                f"Invalid tier: {tier}. Must be one of 'bronze', 'silver', 'gold', or 'views'."
            )

        tier_dir = getattr(self, f"{tier.upper()}_DATA_DIR")
        type_dir = self.DATA_TYPES[data_type]
        if version:
            return self.ROOT_DATA_DIR / tier_dir / type_dir / version
        else:
            return self.ROOT_DATA_DIR / tier_dir / type_dir

    def get_admin_path(
        self,
        country_code,
        admin_level: Literal[0, 1, 2, 3, 4],
        file_suffix: str = ".geojson",
    ) -> Path:
        """Dynamic path construction for administrative boundary data based on admin level."""
        base_dir = getattr(self, "ADMIN_BOUNDARIES_DATA_DIR")
        if base_dir is None:
            raise ValueError(
                "ADMIN_BOUNDARIES_DATA_DIR is not configured. "
                "Please set the ADMIN_BOUNDARIES_DIR environment variable."
            )
        level_dir = f"admin{admin_level}"
        file = f"{country_code}_{level_dir}{file_suffix}"

        return base_dir / level_dir / file

    model_config = SettingsConfigDict(
        env_prefix="",
        validate_assignment=True,
        case_sensitive=True,
        extra="allow",
        hide_input_in_errors=True,
    )

    @field_validator(
        "BRONZE_DATA_DIR",
        "SILVER_DATA_DIR",
        "GOLD_DATA_DIR",
        "CACHE_DIR",
        mode="before",
    )
    def resolve_and_validate_paths(
        cls, value: Union[str, Path], resolve=False
    ) -> Union[Path, Any]:
        """Smart validator that only processes Path fields"""

        if isinstance(value, str):
            path = Path(value)
        elif isinstance(value, Path):
            path = value
        else:
            raise ValueError(f"Invalid path type: {type(value)}")

        resolved = path.expanduser().resolve()
        return resolved if resolve else path

    @field_validator("ADMIN_BOUNDARIES_DATA_DIR", mode="before")
    def validate_admin_boundaries_dir(
        cls, value: Union[str, Path, None]
    ) -> Optional[Path]:
        """Validator for ADMIN_BOUNDARIES_DATA_DIR that handles None and string values."""
        if value is None:
            return None
        if isinstance(value, str):
            return Path(value)
        elif isinstance(value, Path):
            return value
        else:
            raise ValueError(
                f"Invalid path type for ADMIN_BOUNDARIES_DATA_DIR: {type(value)}"
            )

    def ensure_directories_exist(self, create: bool = False) -> None:
        """Ensures all configured directories exist."""
        for field_name, field_value in self.__dict__.items():
            if (
                isinstance(field_value, Path)
                and field_value is not None
                and not field_value.exists()
            ):
                if create:
                    field_value.mkdir(parents=True, exist_ok=True)
                else:
                    raise FileNotFoundError(f"Directory does not exist: {field_value}")


class TqdmToLogger(io.StringIO):
    """
    File-like object to redirect tqdm output to a logger.
    """

    def __init__(self, logger, level=logging.INFO):
        super().__init__()
        self.logger = logger
        self.level = level
        self.buf = ""  # To store partial writes

    def write(self, buf):
        # tqdm often writes partial lines, and then a full line with \r
        # We accumulate buffer and only log when a full line (or significant update) is received
        self.buf += buf
        if "\r" in buf or "\n" in buf:  # Heuristic for a "full" update
            self.logger.log(self.level, self.buf.strip("\r\n"))
            self.buf = ""  # Reset buffer after logging

    def flush(self):
        # Ensure any remaining buffer is logged on flush
        if self.buf:
            self.logger.log(self.level, self.buf.strip("\r\n"))
            self.buf = ""


@lru_cache()
def get_default_config() -> Config:
    """Returns a singleton instance of Config."""
    if not os.environ.get(ENV_FILE_VARIABLE) and Path(".env").is_file():
        warnings.warn(
            "Found a .env file in the current directory, but gigaspatial no longer "
            f"reads it by default. To load it, set {ENV_FILE_VARIABLE}=.env before "
            "importing gigaspatial.",
            UserWarning,
            stacklevel=2,
        )
    return Config()


# Singleton instance
config = get_default_config()
