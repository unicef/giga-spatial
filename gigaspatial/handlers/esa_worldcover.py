"""
ESA WorldCover 10 m land cover maps, 2020 (v100) and 2021 (v200).

Publisher: European Space Agency, produced by the WorldCover consortium led by
VITO. Licence: CC BY 4.0.
Landing page: https://registry.opendata.aws/esa-worldcover-vito/

The map is split into 3x3 degree tiles, each a single-band ``uint8`` Cloud
Optimized GeoTIFF in EPSG:4326 at 1/12000 degree (about 10 m), with 0 as
nodata. A data unit is the ``Map`` tile of one year. Tiles exist only over
land; the published ``esa_worldcover_grid.geojson`` lists the ones that do.
The base turns a country or a geometry into the search geometry, and the
config keeps the listed tiles that geometry intersects.

Each year was made with a different algorithm version, so most differences
between the 2020 and 2021 maps come from the algorithm, not from change on
the ground. The reader returns a ``TifProcessor`` per stored tile.

The tile naming and lookup are module-level functions (`tile_name`,
`tile_bounds`, `tiles_for_geometry`, `load_tile_names`), so other datasets on
the same 3x3 degree grid can import them.
"""

from __future__ import annotations

import json
import math
import re
from enum import IntEnum
from pathlib import Path
from typing import Callable, ClassVar, Collection, FrozenSet, List, Literal, Optional, Tuple, Union

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from gigaspatial.config import config as global_config
from gigaspatial.core.io.data_store import DataStore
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

TILE_DEGREES = 3

BASE_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
GRID_URL = f"{BASE_URL}/esa_worldcover_grid.geojson"
VERSIONS = {2020: "v100", 2021: "v200"}
DOIS = {"v100": "10.5281/zenodo.5571936", "v200": "10.5281/zenodo.7254221"}

_TILE_NAME = re.compile(r"^([NS])(\d{2})([EW])(\d{3})$")


class ESAWorldCoverClass(IntEnum):
    """
    Land cover classes of the WorldCover map, by pixel value.

    Members compare equal to the raw values, so
    ``array == ESAWorldCoverClass.BUILT_UP`` masks built-up pixels. ``label``
    is the class name in the Product User Manual. Pixels with value 0 are
    nodata and have no class.
    """

    TREE_COVER = 10
    SHRUBLAND = 20
    GRASSLAND = 30
    CROPLAND = 40
    BUILT_UP = 50
    BARE_SPARSE_VEGETATION = 60
    SNOW_AND_ICE = 70
    PERMANENT_WATER_BODIES = 80
    HERBACEOUS_WETLAND = 90
    MANGROVES = 95
    MOSS_AND_LICHEN = 100

    @property
    def label(self) -> str:
        """The class name in the Product User Manual."""
        return _CLASS_LABELS[self]


_CLASS_LABELS = {
    ESAWorldCoverClass.TREE_COVER: "Tree cover",
    ESAWorldCoverClass.SHRUBLAND: "Shrubland",
    ESAWorldCoverClass.GRASSLAND: "Grassland",
    ESAWorldCoverClass.CROPLAND: "Cropland",
    ESAWorldCoverClass.BUILT_UP: "Built-up",
    ESAWorldCoverClass.BARE_SPARSE_VEGETATION: "Bare/sparse vegetation",
    ESAWorldCoverClass.SNOW_AND_ICE: "Snow and ice",
    ESAWorldCoverClass.PERMANENT_WATER_BODIES: "Permanent water bodies",
    ESAWorldCoverClass.HERBACEOUS_WETLAND: "Herbaceous wetland",
    ESAWorldCoverClass.MANGROVES: "Mangroves",
    ESAWorldCoverClass.MOSS_AND_LICHEN: "Moss and lichen",
}


def tile_name(lat: float, lon: float) -> str:
    """
    Return the name of the 3x3 degree tile that holds a point.

    A tile is named by its lower-left corner, with latitude and longitude
    floored to multiples of 3: ``N51W006`` covers 51N to 54N and 6W to 3W.

    Args:
        lat: Latitude in degrees.
        lon: Longitude in degrees.

    Returns:
        The tile name, such as ``N51W006``.
    """
    south = math.floor(lat / TILE_DEGREES) * TILE_DEGREES
    west = math.floor(lon / TILE_DEGREES) * TILE_DEGREES
    ns = "N" if south >= 0 else "S"
    ew = "E" if west >= 0 else "W"
    return f"{ns}{abs(south):02d}{ew}{abs(west):03d}"


def tile_bounds(name: str) -> Tuple[float, float, float, float]:
    """
    Return the bounds of a named 3x3 degree tile.

    Args:
        name: A tile name such as ``N51W006``.

    Returns:
        ``(minx, miny, maxx, maxy)`` in degrees.

    Raises:
        ValueError: If the name is not a tile name.
    """
    match = _TILE_NAME.match(name)
    if match is None:
        raise ValueError(f"Not a 3x3 degree tile name: {name!r}")
    ns, lat, ew, lon = match.groups()
    south = int(lat) * (1 if ns == "N" else -1)
    west = int(lon) * (1 if ew == "E" else -1)
    return (
        float(west),
        float(south),
        float(west + TILE_DEGREES),
        float(south + TILE_DEGREES),
    )


def tiles_for_geometry(
    geometry: BaseGeometry, available: Optional[Collection[str]] = None
) -> List[str]:
    """
    Return the names of the 3x3 degree tiles a geometry intersects.

    Tiles are named from the geometry's bounds, then kept when their box
    intersects the geometry. An area that only shares an edge with a tile
    does not select it; a point or line on an edge selects the tiles on both
    sides. Grids that publish only some tiles (land, for WorldCover) pass the
    published names as ``available``.

    Args:
        geometry: A geometry in EPSG:4326.
        available: Names of the tiles that exist; None keeps every tile.

    Returns:
        Tile names ordered south to north, then west to east.
    """
    minx, miny, maxx, maxy = geometry.bounds
    has_area = geometry.area > 0
    names = []
    for row in range(math.ceil(miny / TILE_DEGREES) - 1, math.floor(maxy / TILE_DEGREES) + 1):
        for col in range(math.ceil(minx / TILE_DEGREES) - 1, math.floor(maxx / TILE_DEGREES) + 1):
            name = tile_name(row * TILE_DEGREES, col * TILE_DEGREES)
            if available is not None and name not in available:
                continue
            tile = box(*tile_bounds(name))
            if tile.intersects(geometry) and not (has_area and tile.touches(geometry)):
                names.append(name)
    return names


def load_tile_names(
    data_store: DataStore,
    cache_path: Union[str, Path],
    url: str = GRID_URL,
    read: Optional[Callable[[bytes], FrozenSet[str]]] = None,
) -> FrozenSet[str]:
    """
    Return the tile names listed in a published 3x3 degree tile list.

    By default the list is a GeoJSON grid whose features carry the tile name
    in an ``ll_tile`` property, as WorldCover publishes it. It is downloaded
    into the data store on first use and read from there afterwards. A cached
    file that cannot be read is downloaded again.

    Args:
        data_store: Data store that keeps the tile list.
        cache_path: Where the tile list is kept.
        url: The published tile list.
        read: Turns the file's bytes into tile names, raising ``ValueError``
            when it cannot. None reads an ``ll_tile`` GeoJSON grid.

    Returns:
        The tile names.

    Raises:
        requests.RequestException: If the tile list cannot be downloaded.
        ValueError: If the downloaded file holds no tile names.
    """
    read = read or _ll_tile_names
    if data_store.file_exists(str(cache_path)):
        try:
            return _read_tile_names(data_store, cache_path, read)
        except ValueError:
            pass
    stream_to_store(url, cache_path, data_store)
    return _read_tile_names(data_store, cache_path, read)


def _read_tile_names(
    data_store: DataStore,
    path: Union[str, Path],
    read: Callable[[bytes], FrozenSet[str]],
) -> FrozenSet[str]:
    try:
        return read(data_store.read_file(str(path)))
    except ValueError as error:
        raise ValueError(f"{path} {error}") from error


def _ll_tile_names(content: bytes) -> FrozenSet[str]:
    try:
        grid = json.loads(content)
        return frozenset(f["properties"]["ll_tile"] for f in grid["features"])
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("is not a tile grid with ll_tile names") from error


@dataclass(config=ConfigDict(arbitrary_types_allowed=True, extra="forbid"))
class ESAWorldCoverConfig(BaseHandlerConfig):
    """
    Configuration for ESA WorldCover map tiles.

    Attributes:
        base_path: Directory of the stored files.
        year: Map year: 2020 (algorithm v100) or 2021 (v200).
        n_workers: Parallel downloads. Tiles reach 134 MB.
    """

    options_type = ResolveOptions

    base_path: Path = Field(default=global_config.get_path("esa_worldcover", "bronze"))
    year: Literal[2020, 2021] = 2021
    n_workers: int = 4
    tile_names: Optional[FrozenSet[str]] = Field(default=None, init=False)

    @property
    def version(self) -> str:
        """The algorithm version of the configured year."""
        return VERSIONS[self.year]

    @property
    def attribution(self) -> str:
        """The attribution text the Product User Manual asks published maps to carry."""
        return (
            f"© ESA WorldCover project {self.year} / Contains modified Copernicus "
            f"Sentinel data ({self.year}) processed by ESA WorldCover consortium"
        )

    @property
    def doi(self) -> str:
        """The DOI to cite for the configured year's map."""
        return DOIS[self.version]

    def get_relevant_data_units_by_key(
        self, search_key: BaseGeometry, options: ResolveOptions
    ) -> List[dict]:
        """
        Return one unit per listed tile that the search geometry intersects.

        Args:
            search_key: The search geometry, in EPSG:4326.
            options: Unused; the base resolve options only shape the search
                geometry.

        Returns:
            One dict per tile with its name, year, version and URL.
        """
        return [
            {
                "tile": name,
                "year": self.year,
                "version": self.version,
                "url": _remote_url(name, self.year, self.version),
            }
            for name in tiles_for_geometry(search_key, self._tile_names())
        ]

    def get_data_unit_path(self, unit: dict, options=None) -> Path:
        """
        Return the stored GeoTIFF of one tile, under its version and year.

        Args:
            unit: A tile from `get_relevant_data_units_by_key`.
            options: Unused; the unit carries the year and version.
        """
        return (
            self.base_path
            / unit["version"]
            / str(unit["year"])
            / _filename(unit["tile"], unit["year"], unit["version"])
        )

    def _tile_names(self) -> FrozenSet[str]:
        if self.tile_names is None:
            self.tile_names = load_tile_names(
                self.data_store, self.base_path / "cache" / "esa_worldcover_grid.geojson"
            )
        return self.tile_names


class ESAWorldCoverDownloader(BaseHandlerDownloader):
    """Downloads ESA WorldCover map tiles into the data store."""

    options_type = DownloadOptions
    config_type: ClassVar[type] = ESAWorldCoverConfig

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


class ESAWorldCoverReader(BaseHandlerReader):
    """Loads stored ESA WorldCover tiles as ``TifProcessor`` objects."""

    options_type = RasterReadOptions
    config_type: ClassVar[type] = ESAWorldCoverConfig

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
            loaded separately.
        """
        return self._load_raster_data(
            source_data_path, merge_rasters=options.merge_rasters
        )


class ESAWorldCoverHandler(BaseHandler):
    """
    Handler for ESA WorldCover 10 m land cover maps.

    A geometry or a country selects the intersecting 3x3 degree tiles of one
    year. ``year`` defaults to 2021 (algorithm v200); pass ``year=2020`` for
    the v100 map. Land cover at a tower site near Merthyr Tydfil:

        handler = ESAWorldCoverHandler()
        tile = handler.load_data(Point(-3.38, 51.75).buffer(0.01), crop_to_source=True)
        handler.config.attribution

    Maps built from this data must carry ``config.attribution``, and
    publications cite ``config.doi``.
    """

    def create_config(self, data_store, logger, **kwargs) -> ESAWorldCoverConfig:
        return ESAWorldCoverConfig(data_store=data_store, logger=logger, **kwargs)

    def create_downloader(self, config, data_store, logger) -> ESAWorldCoverDownloader:
        return ESAWorldCoverDownloader(config=config, data_store=data_store, logger=logger)

    def create_reader(self, config, data_store, logger) -> ESAWorldCoverReader:
        return ESAWorldCoverReader(config=config, data_store=data_store, logger=logger)


def _filename(tile: str, year: int, version: str) -> str:
    return f"ESA_WorldCover_10m_{year}_{version}_{tile}_Map.tif"


def _remote_url(tile: str, year: int, version: str) -> str:
    return f"{BASE_URL}/{version}/{year}/map/{_filename(tile, year, version)}"
