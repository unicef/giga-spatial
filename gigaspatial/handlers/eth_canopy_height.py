"""
ETH Global Canopy Height 2020 at 10 m, version 1.

Publisher: EcoVision Lab, ETH Zurich. Licence: CC BY 4.0.
Landing page: https://langnico.github.io/globalcanopyheight/
Data: https://doi.org/10.3929/ethz-b-000609802

Canopy top height for 2020, estimated from Sentinel-2 images with a model
trained on GEDI lidar, and the standard deviation of each estimate. Both
layers are split into the 3x3 degree tiles of ESA WorldCover, named by their
lower-left corner, as single-band ``uint8`` Cloud Optimized GeoTIFFs in
EPSG:4326 at 1/12000 degree (about 10 m). Values are whole metres.

255 is nodata. The publisher set built-up areas, snow and ice, permanent
water, and pixels without a WorldCover 2020 class to 255, so a clinic in a
town centre reads as nodata. A value of 0 is an estimate of no canopy.

A data unit is one tile of one layer. Tiles exist only over land; the
publisher's mosaic VRT, in the folder above the tiles, lists the 2,651 that
do, and every height tile has a standard deviation tile. The base turns a
country or a geometry into the search geometry, and the config keeps the
listed tiles that geometry intersects. A source over open sea resolves to no
tiles: ``load_data`` logs a warning and returns None. The reader returns a
``TifProcessor`` per stored tile.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import ClassVar, FrozenSet, List, Literal, Optional, Union, get_args
from urllib.parse import urljoin

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass
from shapely.geometry.base import BaseGeometry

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
from gigaspatial.handlers.esa_worldcover import load_tile_names, tiles_for_geometry
from gigaspatial.processing.tif_processor import TifProcessor

BASE_URL = "https://libdrive.ethz.ch/public.php/dav/files/cO8or7iOe5dT2Rt/3deg_cogs/"
VRT_NAME = "ETH_GlobalCanopyHeight_10m_2020_mosaic_Map.vrt"
DOI = "10.3929/ethz-b-000609802"
CITATION = (
    "Lang, N., Jetz, W., Schindler, K. & Wegner, J. D. (2023). A high-resolution "
    "canopy height model of the Earth. Nature Ecology & Evolution 7, 1778–1789. "
    "https://doi.org/10.1038/s41559-023-02206-6"
)

LayerName = Literal["height", "sd"]
LAYERS = get_args(LayerName)
_SUFFIXES = {"height": "Map", "sd": "Map_SD"}
_VRT_TILE = re.compile(rb"_([NS]\d{2}[EW]\d{3})_Map\.tif")


@dataclasses.dataclass(frozen=True)
class ETHCanopyHeightResolveOptions(ResolveOptions):
    """
    Resolve options for one ETH canopy height load.

    Attributes:
        layer: ``"height"`` for canopy top height, or ``"sd"`` for the
            standard deviation of each height estimate. Both are in metres.
    """

    layer: LayerName = "height"

    def __post_init__(self):
        if self.layer not in LAYERS:
            raise ValueError(f"layer must be one of {LAYERS}, got {self.layer!r}")


@dataclass(config=ConfigDict(arbitrary_types_allowed=True, extra="forbid"))
class ETHCanopyHeightConfig(BaseHandlerConfig):
    """
    Configuration for ETH Global Canopy Height tiles.

    Attributes:
        base_path: Directory of the stored files.
        base_url: Folder that holds the tiles. A mirror must keep the share's
            layout, with the mosaic VRT in the folder above the tiles.
        n_workers: Parallel downloads. Tiles reach 112 MB, and the share is a
            university file server with no published rate limit.
    """

    options_type = ETHCanopyHeightResolveOptions

    base_path: Path = Field(default=global_config.get_path("eth_canopy_height", "bronze"))
    base_url: str = BASE_URL
    n_workers: int = 2
    tile_names: Optional[FrozenSet[str]] = Field(default=None, init=False)

    @property
    def vrt_url(self) -> str:
        """The publisher's mosaic VRT, which lists every tile."""
        return urljoin(self._folder_url, f"../{VRT_NAME}")

    @property
    def attribution(self) -> str:
        """The article the licence asks publications and products to cite."""
        return CITATION

    @property
    def doi(self) -> str:
        """The DOI of the dataset, cited next to the article."""
        return DOI

    def get_relevant_data_units_by_key(
        self, search_key: BaseGeometry, options: ETHCanopyHeightResolveOptions
    ) -> List[dict]:
        """
        Return one unit per listed tile that the search geometry intersects.

        Args:
            search_key: The search geometry, in EPSG:4326.
            options: ``layer`` picks height or standard deviation.

        Returns:
            One dict per tile with its name, layer and URL.
        """
        return [
            {
                "tile": name,
                "layer": options.layer,
                "url": self._folder_url + _filename(name, options.layer),
            }
            for name in tiles_for_geometry(search_key, self._tile_names())
        ]

    def get_data_unit_path(self, unit: dict, options=None) -> Path:
        """
        Return the stored GeoTIFF of one tile, under its layer.

        Args:
            unit: A tile from `get_relevant_data_units_by_key`.
            options: Unused; the unit carries the layer.
        """
        return self.base_path / unit["layer"] / _filename(unit["tile"], unit["layer"])

    @property
    def _folder_url(self) -> str:
        return self.base_url.rstrip("/") + "/"

    def _tile_names(self) -> FrozenSet[str]:
        if self.tile_names is None:
            self.tile_names = load_tile_names(
                self.data_store,
                self.base_path / "cache" / VRT_NAME,
                url=self.vrt_url,
                read=_vrt_tile_names,
            )
        return self.tile_names


class ETHCanopyHeightDownloader(BaseHandlerDownloader):
    """Downloads ETH canopy height tiles into the data store."""

    options_type = DownloadOptions
    config_type: ClassVar[type] = ETHCanopyHeightConfig

    def download_data_unit(self, unit: dict, options: DownloadOptions) -> Path:
        """
        Download one tile.

        Args:
            unit: A tile from the config. The URL is on the unit.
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


class ETHCanopyHeightReader(BaseHandlerReader):
    """Loads stored ETH canopy height tiles as ``TifProcessor`` objects."""

    options_type = RasterReadOptions
    config_type: ClassVar[type] = ETHCanopyHeightConfig

    def load_from_paths(
        self, source_data_path: List[str], options: RasterReadOptions
    ) -> Union[TifProcessor, List[TifProcessor]]:
        """
        Load stored tiles.

        Args:
            source_data_path: Stored GeoTIFF paths.
            options: ``merge_rasters`` merges every path into one processor.

        Returns:
            One ``TifProcessor``, or a list of them when several tiles are
            loaded separately. Values are whole metres as stored, with 255 as
            nodata.
        """
        return self._load_raster_data(
            source_data_path, merge_rasters=options.merge_rasters
        )


class ETHCanopyHeightHandler(BaseHandler):
    """
    Handler for the ETH Global Canopy Height 2020 map.

    A geometry or a country selects the intersecting 3x3 degree tiles. One
    load fetches one layer: canopy top height by default, or its standard
    deviation with ``layer="sd"``. Canopy height around a tower site near
    Merthyr Tydfil:

        handler = ETHCanopyHeightHandler()
        site = Point(-3.38, 51.75).buffer(0.01)
        height = handler.load_data(site, crop_to_source=True)
        sd = handler.load_data(site, crop_to_source=True, layer="sd")

    Values are whole metres in ``uint8``, with 255 as nodata (see the module
    docstring for what the publisher masked). A source over open sea loads
    None.

    Publications and products cite ``config.attribution`` (the article) and
    ``config.doi`` (the dataset).
    """

    def create_config(self, data_store, logger, **kwargs) -> ETHCanopyHeightConfig:
        return ETHCanopyHeightConfig(data_store=data_store, logger=logger, **kwargs)

    def create_downloader(self, config, data_store, logger) -> ETHCanopyHeightDownloader:
        return ETHCanopyHeightDownloader(config=config, data_store=data_store, logger=logger)

    def create_reader(self, config, data_store, logger) -> ETHCanopyHeightReader:
        return ETHCanopyHeightReader(config=config, data_store=data_store, logger=logger)


def _filename(tile: str, layer: str) -> str:
    return f"ETH_GlobalCanopyHeight_10m_2020_{tile}_{_SUFFIXES[layer]}.tif"


def _vrt_tile_names(content: bytes) -> FrozenSet[str]:
    names = frozenset(name.decode() for name in _VRT_TILE.findall(content))
    if not names:
        raise ValueError("is not a mosaic VRT of canopy height tiles")
    return names
