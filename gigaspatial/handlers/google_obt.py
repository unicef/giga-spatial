"""
Google Open Buildings Temporal (OBT) building-stock handler.

WorldPop publishes 100 m GeoTIFFs of building count, perimeter, surface,
height variance, and volume for the Global South, one file per country, for
each year from 2016 to 2023. This handler covers release ``v1_2_S`` at
building-presence threshold ``T_0_5``.

A data unit is one country file of the configured layer and year. A source
is a country name or code, resolved to its ISO3 code. The reader returns a
``TifProcessor``.

Licence: CC BY 4.0. https://dx.doi.org/10.5258/SOTON/WP00887
"""

from pathlib import Path
from typing import List, Literal, Union

import pycountry
from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass

from gigaspatial.config import config as global_config
from gigaspatial.handlers.base import (
    BaseHandler,
    BaseHandlerConfig,
    BaseHandlerDownloader,
    BaseHandlerReader,
    DownloadOptions,
    RasterReadOptions,
    ResolveOptions,
)
from gigaspatial.handlers.base.fetch import stream_to_store
from gigaspatial.processing.tif_processor import TifProcessor

LayerName = Literal["count", "perimeter", "surface", "varh", "volume"]

_BASE_URL = "https://data.worldpop.org/repo/prj/Google_OBT_v2_5/v1_2_S/T_0_5"


def _raster_name(iso3: str, layer: str, year: int) -> str:
    return f"{iso3.lower()}_buildings_{layer}_{year}_glv2_5_t0_5_S_C_100m_v1_2.tif"


@dataclass(config=ConfigDict(arbitrary_types_allowed=True, extra="forbid"), kw_only=True)
class GoogleOBTConfig(BaseHandlerConfig):
    """
    Configuration for one Google OBT layer and year.

    Attributes:
        base_path: Directory of the stored files.
        layer: Building measurement this handler fetches.
        year: Year of the grids, from 2016 to 2023.
    """

    units_match_country = True
    options_type = ResolveOptions

    base_path: Path = Field(default=global_config.get_path("google_obt", "bronze"))
    layer: LayerName
    year: int = Field(default=2023, ge=2016, le=2023)

    def get_search_key(self, source, options: ResolveOptions) -> str:
        """
        Return the ISO3 code of a country name or code.

        Args:
            source: Country name or ISO code.
            options: The resolve options (unused).

        Returns:
            The ISO 3166-1 alpha-3 country code.

        Raises:
            ValueError: If ``source`` is not a country name or code.
        """
        if not isinstance(source, str):
            raise ValueError(
                f"Unsupported source type: {type(source)}. "
                "Please use a country name or ISO code."
            )
        try:
            return pycountry.countries.lookup(source).alpha_3
        except LookupError as error:
            raise ValueError(f"Invalid country: {source}") from error

    def get_relevant_data_units_by_key(
        self, search_key: str, options: ResolveOptions
    ) -> List[dict]:
        """
        Return the country file for the configured layer and year.

        Args:
            search_key: ISO 3166-1 alpha-3 country code.
            options: The resolve options (unused).

        Returns:
            One dict, with the country, layer, year, and file URL.
        """
        iso3 = search_key.upper()
        name = _raster_name(iso3, self.layer, self.year)
        return [
            {
                "iso3": iso3,
                "layer": self.layer,
                "year": self.year,
                "url": f"{_BASE_URL}/{iso3}/{self.layer}/{name}",
            }
        ]

    def get_data_unit_path(self, unit: dict, options=None) -> Path:
        """
        Return the stored GeoTIFF of a country file.

        Args:
            unit: A unit from ``get_relevant_data_units_by_key``.
            options: Unused. The unit carries the layer and year.

        Returns:
            The path of the GeoTIFF in the data store.
        """
        name = _raster_name(unit["iso3"], unit["layer"], unit["year"])
        return (
            self.base_path
            / "v1_2_S"
            / "T_0_5"
            / unit["layer"]
            / str(unit["year"])
            / name
        )


class GoogleOBTDownloader(BaseHandlerDownloader):
    """Downloads one Google OBT country GeoTIFF into the data store."""

    options_type = DownloadOptions
    config_type = GoogleOBTConfig

    def download_data_unit(self, unit: dict, options: DownloadOptions) -> Path:
        """
        Download one country file.

        Args:
            unit: A unit from the config, including its URL.
            options: ``show_progress`` controls the byte progress bar.

        Returns:
            The stored file path.

        Raises:
            requests.RequestException: If the download fails.
        """
        return stream_to_store(
            unit["url"],
            self.config.get_data_unit_path(unit),
            self.data_store,
            show_progress=options.show_progress,
        )


class GoogleOBTReader(BaseHandlerReader):
    """Loads a stored Google OBT GeoTIFF."""

    options_type = RasterReadOptions
    config_type = GoogleOBTConfig

    def load_from_paths(
        self, source_data_path: List[str], options: RasterReadOptions
    ) -> Union[List[TifProcessor], TifProcessor]:
        """
        Load stored GeoTIFFs.

        Args:
            source_data_path: Stored file paths.
            options: ``merge_rasters`` merges every file into one processor.

        Returns:
            A ``TifProcessor`` for one file, or a list when several are loaded
            separately.
        """
        return self._load_raster_data(
            raster_paths=source_data_path, merge_rasters=options.merge_rasters
        )


class GoogleOBTHandler(BaseHandler):
    """
    Handler for WorldPop's Google OBT building-stock grids, release v1.2.

    Args:
        layer: Building measurement to fetch. One of ``count``, ``perimeter``,
            ``surface``, ``varh``, and ``volume``.
        year: Grid year, from 2016 to 2023. Defaults to 2023.
    """

    def __init__(self, layer: LayerName, year: int = 2023, **kwargs):
        self._layer = layer
        self._year = year
        super().__init__(**kwargs)

    def create_config(self, data_store, logger, **kwargs) -> GoogleOBTConfig:
        return GoogleOBTConfig(
            layer=self._layer,
            year=self._year,
            data_store=data_store,
            logger=logger,
            **kwargs,
        )

    def create_downloader(self, config, data_store, logger) -> GoogleOBTDownloader:
        return GoogleOBTDownloader(config=config, data_store=data_store, logger=logger)

    def create_reader(self, config, data_store, logger) -> GoogleOBTReader:
        return GoogleOBTReader(config=config, data_store=data_store, logger=logger)
