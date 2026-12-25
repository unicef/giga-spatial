"""
OpenCellID data handler for cell tower locations.

This module provides handlers for interacting with OpenCellID's crowd-sourced 
database of cell tower locations. It supports:
- Automated discovery of country-specific download links.
- Parallelized acquisition of MCC-grouped CSV files.
- Filtering by creation date, provider, and network type.
- Spatial deduplication and GeoPandas integration.
"""
import pandas as pd
import geopandas as gpd
import requests
import logging
import dataclasses
from typing import List, Optional, Tuple, Union
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl, urlencode, urljoin, urlparse, urlunparse
from bs4 import BeautifulSoup
import pycountry
from pydantic.dataclasses import dataclass
from pydantic import Field, ConfigDict
import os

from gigaspatial.core.http.redaction import (
    redact_url as _redact_url,
    sanitize_exception as _sanitize_exception,
)
from gigaspatial.core.io.data_store import DataStore
from gigaspatial.core.io.readers import read_dataset
from gigaspatial.handlers.base import (
    BaseHandlerConfig,
    BaseHandlerDownloader,
    BaseHandlerReader,
    BaseHandler,
    DownloadOptions,
    ReadOptions,
    ResolveOptions,
)
from gigaspatial.handlers.base.fetch import stream_to_store
from gigaspatial.config import config as global_config

def _unmasked_url_variants(url: str, token: str) -> Tuple[str, ...]:
    """Return URL forms that still expose ``token`` after query-param redaction."""
    if not token:
        return ()
    if _redact_url(url) != url or token not in url:
        return ()
    parsed = urlparse(url)
    path_and_query = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    variants = [url]
    if path_and_query and path_and_query != url:
        variants.append(path_and_query)
    return tuple(variants)


def _normalize_download_url(download_url: str) -> str:
    """Strip any legacy ``token`` query parameter from ``download_url``."""
    parsed = urlparse(download_url)
    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() != "token"
    ]
    return urlunparse(parsed._replace(query=urlencode(filtered_params)))


def _normalize_header(text: str) -> str:
    """Normalize an HTML table header for case- and whitespace-insensitive matching."""
    return " ".join(text.split()).lower()


def _table_column_indices(table) -> Optional[Tuple[int, int]]:
    """Return ``(country_code_idx, files_idx)`` if ``table`` has both columns."""
    header_row = table.find("thead")
    if header_row is not None:
        header_cells = header_row.find_all("th")
    else:
        first_tr = next((tr for tr in table.find_all("tr") if tr.find("th")), None)
        header_cells = first_tr.find_all("th") if first_tr is not None else []
    headers = [_normalize_header(th.get_text(" ", strip=True)) for th in header_cells]
    code_idx = next((i for i, h in enumerate(headers) if h == "country code"), None)
    files_idx = next((i for i, h in enumerate(headers) if "files" in h), None)
    if code_idx is None or files_idx is None:
        return None
    return code_idx, files_idx


def _find_downloads_table(soup: BeautifulSoup):
    """Find the OpenCellID downloads table and its (country_code, files) column indices."""
    preferred = soup.find("table", {"id": "regions"})
    if preferred is not None:
        indices = _table_column_indices(preferred)
        if indices is not None:
            return preferred, indices[0], indices[1]

    for table in soup.find_all("table"):
        indices = _table_column_indices(table)
        if indices is not None:
            return table, indices[0], indices[1]
    return None


def _extract_table_rows(table) -> list:
    """Return data rows from ``table``, with or without a ``<tbody>`` element."""
    container = table.tbody if table.tbody is not None else table
    return [tr for tr in container.find_all("tr") if tr.find("td")]


def _check_api_error_text(text: str, cause: Optional[BaseException] = None) -> None:
    """Raise a clear RuntimeError if ``text`` carries an OpenCellID error marker."""
    if "RATE_LIMITED" in text:
        raise RuntimeError("OpenCellID API rate limit exceeded.") from cause
    if "INVALID_TOKEN" in text:
        raise RuntimeError("OpenCellID rejected the API token as invalid.") from cause


class _OpenCellIDUnit(dict):
    """Data unit dict whose string forms redact query tokens from its URL."""

    def __repr__(self) -> str:
        redacted = {
            k: (_redact_url(v) if k == "url" and isinstance(v, str) else v)
            for k, v in self.items()
        }
        return repr(redacted)

    def __str__(self) -> str:
        return self.__repr__()


@dataclasses.dataclass(frozen=True)
class OpenCellIDReadOptions(ReadOptions):
    """
    Read options of OpenCellID.

    Attributes:
        created_newer: Keep towers created in or after this year.
        created_before: Keep towers created before this year; None means the
            current year.
        drop_duplicates: If True, keeps the latest update of each tower.
        as_geodataframe: If True, returns a GeoDataFrame with point geometries.
    """

    created_newer: int = 2003
    created_before: Optional[int] = None
    drop_duplicates: bool = True
    as_geodataframe: bool = False


@dataclass(config=ConfigDict(arbitrary_types_allowed=True, extra="forbid"))
class OpenCellIDConfig(BaseHandlerConfig):
    """
    Configuration for OpenCellID dataset access.

    Attributes:
        base_path: Root directory for local CSV storage.
        api_token: OpenCellID access token (required for downloads).
        download_url: Base endpoint for the OpenCellID download page.
    """

    base_path: Path = Field(default=global_config.get_path("opencellid", "bronze"))
    api_token: str = Field(
        default_factory=lambda: global_config.OPENCELLID_ACCESS_TOKEN, repr=False
    )
    download_url: str = "https://opencellid.org/downloads.php"

    units_match_country = True
    options_type = ResolveOptions

    def get_search_key(self, source, options: ResolveOptions) -> str:
        """
        Identify the country alpha-2 code from a geographic source.

        Args:
            source: Country name or ISO code.
            options: The resolve options (unused).

        Returns:
            The ISO 3166-1 alpha-2 country code.
        """
        if not isinstance(source, str):
            raise ValueError(
                f"Unsupported source type: {type(source)}. "
                "Please use country name or ISO code (str)."
            )

        try:
            return pycountry.countries.lookup(source).alpha_2
        except LookupError:
            raise ValueError(f"Invalid country provided: {source}")

    def get_relevant_data_units_by_key(
        self, search_key: str, options: ResolveOptions
    ) -> List[dict]:
        """
        Discover download links for a specific country by screen-scraping.

        Args:
            search_key: ISO 3166-1 alpha-2 country code.
            options: The resolve options (unused).

        Returns:
            A list of dictionaries containing 'url' and 'country'.
        """
        if not self.api_token or not self.api_token.strip():
            raise ValueError(
                "OpenCellID API token is not set; set OPENCELLID_ACCESS_TOKEN or pass api_token."
            )

        endpoint_url = _normalize_download_url(self.download_url)
        country_alpha2 = search_key.upper()
        secrets = tuple(
            dict.fromkeys(
                (
                    *_unmasked_url_variants(self.download_url, self.api_token),
                    *_unmasked_url_variants(endpoint_url, self.api_token),
                    self.api_token,
                )
            )
        )

        try:
            self.logger.info(f"Fetching download links for country: {country_alpha2}")
            response = requests.post(
                endpoint_url,
                data={"token": self.api_token},
                timeout=30,
            )
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "lxml")
            found = _find_downloads_table(soup)

            if found is None:
                raise ValueError(
                    "OpenCellID returned no download table; the token may be invalid or the page layout changed."
                )

            table, code_idx, files_idx = found
            min_cols = max(code_idx, files_idx) + 1
            for tr in _extract_table_rows(table):
                tds = tr.find_all("td")
                if len(tds) < min_cols:
                    continue
                row_code = tds[code_idx].get_text(strip=True).upper()
                if row_code == country_alpha2:
                    links = [
                        urljoin(endpoint_url, href.strip())
                        for a in tds[files_idx].find_all("a")
                        for href in [a.get("href")]
                        if isinstance(href, str) and href.strip()
                    ]
                    if not links:
                        raise ValueError(
                            f"OpenCellID lists {country_alpha2} but has no files for it right now."
                        )
                    return [
                        _OpenCellIDUnit({"url": link, "country": country_alpha2})
                        for link in links
                    ]

            raise ValueError(
                f"Country code {country_alpha2} not found in OpenCellID database."
            )

        except Exception as e:
            _sanitize_exception(e, secrets)
            self.logger.error(f"Error fetching download links: {e}")
            raise

    def get_data_unit_path(self, unit: dict, options=None) -> Path:
        """
        Determine the local storage path for an OpenCellID data unit.

        Args:
            unit: Dictionary containing 'url' and 'country' metadata.
            options: The resolve options (unused).

        Returns:
            Absolute local path for the CSV file.
        """
        url = unit["url"]
        country = unit["country"].lower()

        # Extract filename from URL parameters if possible, otherwise use a hash or parts of the URL
        # OpenCellID link example: https://opencellid.org/ocid/downloads?token=...&type=mcc&file=648.csv.gz
        parsed_url = urlparse(url)
        params = parse_qs(parsed_url.query)

        filename = params.get("file", [None])[0]
        if not filename:
            # Fallback filename if 'file' param is missing
            filename = os.path.basename(parsed_url.path) or "data.csv.gz"
            if not filename.endswith(".gz"):
                filename += ".gz"

        return self.base_path / country / filename

    def __repr__(self) -> str:
        masked_token = "'***'" if self.api_token else "''"
        return (
            f"OpenCellIDConfig(\n"
            f"  base_path='{self.base_path}'\n"
            f"  download_url='{_redact_url(self.download_url)}'\n"
            f"  api_token={masked_token}\n"
            f")"
        )


class OpenCellIDDownloader(BaseHandlerDownloader):
    """
    Downloader for OpenCellID CSV exports.

    Handles authenticated requests to the OpenCellID website and persists
    streaming responses to local storage.
    """

    options_type = DownloadOptions
    config_type = OpenCellIDConfig

    def download_data_unit(self, unit: dict, options: DownloadOptions) -> Path:
        """
        Acquire a single OpenCellID data unit.

        Args:
            unit: Dictionary containing 'url' and 'country' metadata.
            options: The download options.

        Returns:
            The stored file path.

        Raises:
            requests.RequestException: If the download fails.
        """
        url = unit["url"]
        secrets = _unmasked_url_variants(url, self.config.api_token)
        self.logger.info(f"Downloading OpenCellID data from {_redact_url(url, secrets)}")
        try:
            return stream_to_store(
                url,
                self.config.get_data_unit_path(unit),
                self.data_store,
                show_progress=options.show_progress,
            )
        except Exception as e:
            _sanitize_exception(e, secrets)
            raise


class OpenCellIDReader(BaseHandlerReader):
    """
    Reader for OpenCellID CSV exports.

    Parses raw cell tower data, applies temporal filters, and aggregates 
    results into tabular or geospatial objects.
    """

    options_type = OpenCellIDReadOptions
    config_type = OpenCellIDConfig

    def load_from_paths(
        self,
        source_data_path: List[Union[str, Path]],
        options: OpenCellIDReadOptions,
    ) -> Union[pd.DataFrame, gpd.GeoDataFrame]:
        """
        Load cell tower data from one or more local CSV paths.

        Args:
            source_data_path: List of local paths to OpenCellID files.
            options: The creation year, deduplication and output filters.

        Returns:
            A pandas DataFrame or geopandas GeoDataFrame of processed cell data.
        """
        created_newer = options.created_newer
        created_before = options.created_before or pd.Timestamp.now().year
        drop_duplicates = options.drop_duplicates
        as_geodataframe = options.as_geodataframe

        dfs = []

        # Official OpenCellID column sequence
        ocid_columns = [
            "radio",
            "mcc",
            "net",
            "area",
            "cell",
            "unit",
            "lon",
            "lat",
            "range",
            "samples",
            "changeable",
            "created",
            "updated",
            "average_signal",
        ]

        for path in source_data_path:
            self.logger.info(f"Loading data from {path}")
            try:
                df = read_dataset(
                    path,
                    data_store=self.data_store,
                    header=None,
                    names=ocid_columns,
                    low_memory=False,
                )
            except Exception as e:
                self.logger.error(f"Error reading file {path}: {e}")
                # Check if an API error marker was written instead of a gzipped CSV
                snippet = ""
                try:
                    with self.data_store.open(str(path), "rb") as ef:
                        snippet = ef.read(1024).decode("utf-8", errors="replace")
                except Exception:
                    pass
                if snippet:
                    _check_api_error_text(
                        (snippet.splitlines() or [""])[0], cause=e
                    )
                raise
            if not df.empty:
                _check_api_error_text(str(df.iat[0, 0]))
            dfs.append(df)

        if not dfs:
            return gpd.GeoDataFrame() if as_geodataframe else pd.DataFrame()

        df_cell = pd.concat(dfs, ignore_index=True)

        # Process the data
        if not df_cell.empty:
            # Convert timestamps to datetime
            df_cell["created"] = pd.to_datetime(
                df_cell["created"], unit="s", origin="unix"
            )
            df_cell["updated"] = pd.to_datetime(
                df_cell["updated"], unit="s", origin="unix"
            )

            # Filter by year
            df_cell = df_cell[
                (df_cell.created.dt.year >= created_newer)
                & (df_cell.created.dt.year < created_before)
            ]

            # Drop duplicates if configured
            if drop_duplicates:
                df_cell = (
                    df_cell.sort_values("updated", ascending=False)
                    .groupby(["radio", "lon", "lat"])
                    .first()
                    .reset_index()
                )

            if not as_geodataframe:
                return df_cell

            # Convert to GeoDataFrame
            gdf = gpd.GeoDataFrame(
                df_cell,
                geometry=gpd.points_from_xy(df_cell.lon, df_cell.lat),
                crs="EPSG:4326",
            )
            return gdf

        return gpd.GeoDataFrame() if as_geodataframe else pd.DataFrame()


class OpenCellIDHandler(BaseHandler):
    """
    Unified handler for OpenCellID data.

    Coordinates automated link discovery, coordinated downloads, and
    standardized reading of cell tower datasets.
    """

    def create_config(
        self, data_store: DataStore, logger: logging.Logger, **kwargs
    ) -> OpenCellIDConfig:
        """
        Create an OpenCellID configuration instance.

        Args:
            data_store: Storage backend for local files.
            logger: Component logger.
            **kwargs: Configuration overrides.

        Returns:
            A configured OpenCellIDConfig.
        """
        return OpenCellIDConfig(data_store=data_store, logger=logger, **kwargs)

    def create_downloader(
        self,
        config: OpenCellIDConfig,
        data_store: DataStore,
        logger: logging.Logger,
        **kwargs,
    ) -> OpenCellIDDownloader:
        """
        Create an OpenCellID downloader instance.

        Args:
            config: Handler configuration.
            data_store: Storage backend for local files.
            logger: Component logger.
            **kwargs: Downloader parameters.

        Returns:
            A configured OpenCellIDDownloader.
        """
        return OpenCellIDDownloader(config=config, data_store=data_store, logger=logger)

    def create_reader(
        self,
        config: OpenCellIDConfig,
        data_store: DataStore,
        logger: logging.Logger,
        **kwargs,
    ) -> OpenCellIDReader:
        """
        Create an OpenCellID reader instance.

        Args:
            config: Handler configuration.
            data_store: Storage backend for local files.
            logger: Component logger.
            **kwargs: Reader parameters.

        Returns:
            A configured OpenCellIDReader.
        """
        return OpenCellIDReader(config=config, data_store=data_store, logger=logger)

    def load_as_geodataframe(
        self,
        source,
        crop_to_source: bool = False,
        ensure_available: bool = True,
        **kwargs,
    ) -> gpd.GeoDataFrame:
        """
        Acquire OpenCellID data and load it as a geospatial GeoDataFrame.

        Args:
            source: Geographic filter (country ISO) or direct file paths.
            crop_to_source: If True, clips data to the source boundary.
            ensure_available: If True, executes download if data is missing locally.
            **kwargs: Additional parameters passed to `load_data`.

        Returns:
            A GeoDataFrame containing cell tower locations.
        """
        return self.load_data(
            source,
            crop_to_source=crop_to_source,
            ensure_available=ensure_available,
            as_geodataframe=True,
            **kwargs,
        )
