"""
OpenStreetMap road networks from Geofabrik extracts.

``OSMRoadsHandler`` stores Geofabrik's ``.osm.pbf`` extracts in a data store
and builds a ``SpatialNetwork`` from them, for areas up to whole countries.
For cities, districts, and areas around schools, ``OSMRoadsFetcher`` queries
Overpass instead and returns the same network.

Choosing extracts is in ``geofabrik``, and building a network from one in
``pbf``. The design is in ``docs/design/osm-roads-handler.md``, with ADRs
0006 (storage) and 0007 (choosing extracts). Needs
``pip install 'giga-spatial[roads]'``.
"""

import contextlib
import dataclasses
import datetime
import hashlib
import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pycountry
import requests
import shapely
from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass

from gigaspatial.config import config as global_config
from gigaspatial.core.io.data_store import DataStore
from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.handlers.base import (
    BaseHandler,
    BaseHandlerConfig,
    BaseHandlerDownloader,
    BaseHandlerReader,
    DownloadOptions,
    ReadOptions,
    ResolveOptions,
)
from gigaspatial.handlers.base.fetch import stream_to_store
from gigaspatial.handlers.base.options import sort_options
from gigaspatial.handlers.base.source import SourceKind, classify_source, is_path_source
from gigaspatial.handlers.osm.geofabrik import (
    EXTRACT_SUFFIX,
    GEOFABRIK_URL,
    ISO_DATE,
    LATEST,
    GeofabrikIndex,
    dated_url,
    latest_date,
)
from gigaspatial.handlers.osm.pbf import (
    BUILD_VERSION,
    build_road_network,
    combine_road_networks,
    count_streets,
    simplify_road_network,
    with_metadata,
)
from gigaspatial.processing.network import SpatialNetwork

# Geofabrik often accepts the connection and then waits before the first byte.
# A single 60s read timeout fails the extract; a browser keeps waiting.
_DOWNLOAD_ATTEMPTS = 3
_DOWNLOAD_TIMEOUT = (10, 180)


@dataclasses.dataclass(frozen=True)
class OSMRoadsResolveOptions(ResolveOptions):
    """
    Options that choose the extracts for a source.

    Attributes:
        regions: For a country source, use the country's sub-region extracts
            instead of its country extract.
        extracts: Geofabrik extract IDs to use, overriding the choice.
        date: Use the extracts of this date (``YYYY-MM-DD``), stored or
            downloaded, instead of the newest stored ones. Geofabrik keeps
            daily files for about a week, then those of the 1st of each
            month and of January 1st.
        refresh: Use Geofabrik's latest extracts even when older ones are
            stored, and download Geofabrik's index again.
        max_age_days: Use Geofabrik's latest extracts when the newest stored
            one is older than this many days. Never, by default.
        buffer: Meters around point and line sources.
        area: How points become an area: ``"hull"``, ``"bbox"``, or ``"buffers"``.
    """

    regions: bool = False
    extracts: Optional[Tuple[str, ...]] = None
    date: Optional[str] = None
    refresh: bool = False
    max_age_days: Optional[int] = None
    buffer: float = 2000.0
    area: Literal["hull", "bbox", "buffers"] = "hull"

    def __post_init__(self):
        # Resolve options key the unit cache, so a list of extracts becomes a tuple.
        if self.extracts is not None and not isinstance(self.extracts, tuple):
            object.__setattr__(self, "extracts", tuple(self.extracts))
        if self.date is not None:
            try:
                date = self.date if isinstance(self.date, datetime.date) else datetime.date.fromisoformat(self.date)
            except (TypeError, ValueError) as error:
                raise ValueError(f"date must be YYYY-MM-DD, got {self.date!r}") from error
            object.__setattr__(self, "date", date.isoformat())
            if self.refresh or self.max_age_days is not None:
                raise ValueError("date= pins the extracts' date; refresh and max_age_days choose the newest")


@dataclasses.dataclass(frozen=True)
class OSMRoadsReadOptions(ReadOptions):
    """
    Options for building and loading road networks.

    Attributes:
        network_type: osmnx network type, such as ``"drive_service"``,
            ``"drive"``, ``"walk"``, ``"bike"``, ``"all_public"``, or ``"all"``.
        tags: Allowed values per OSM key, such as
            ``{"highway": ["primary", "secondary"]}``, replacing ``network_type``.
            A way must match every key; ``None`` allows any value of a key.
        simplify: Join edges between junctions, as osmnx does.
        retain_all: Keep every disconnected part, not only the largest.
        truncate_by_edge: Keep edges that leave the area at one end.
        node_index: pyosmium node location index, such as ``"flex_mem"`` or
            ``"sparse_file_array"``. Chosen from the extract's size otherwise.
    """

    network_type: str = "drive_service"
    tags: Optional[Dict[str, Optional[Sequence[str]]]] = None
    simplify: bool = True
    retain_all: bool = False
    truncate_by_edge: bool = False
    node_index: Optional[str] = None


@dataclass(config=ConfigDict(arbitrary_types_allowed=True, extra="forbid"))
class OSMRoadsConfig(BaseHandlerConfig):
    """
    Configuration for Geofabrik extracts.

    Attributes:
        base_path: Root of the stored extracts, laid out by date and then by
            Geofabrik's own folders (ADR 0006).
        index_url: Geofabrik's index of extracts, with their polygons.
    """

    base_path: Path = Field(default=global_config.get_path("osm", "bronze") / "geofabrik")
    index_url: str = f"{GEOFABRIK_URL}/index-v1.json"

    options_type = OSMRoadsResolveOptions

    def get_search_key(self, source, options: OSMRoadsResolveOptions) -> Dict[str, Any]:
        """
        A country's ISO code, or the area roads are wanted for.

        Args:
            source: Country name or code, geometry, frame, or points.
            options: ``buffer`` and ``area`` shape the area of point and line sources.

        Returns:
            ``{"country": "RW"}`` for a country source, ``{"area": polygon}`` otherwise,
            with the area built exactly as ``OSMRoadsFetcher`` builds it.

        Raises:
            ValueError: If the country is unknown or the source has no area.
        """
        if classify_source(source) is SourceKind.COUNTRY:
            try:
                return {"country": pycountry.countries.lookup(source).alpha_2}
            except LookupError as error:
                raise ValueError(f"Unknown country: {source}") from error
        return {"area": self.source_area(source, options)}

    def source_area(self, source, options: Optional[OSMRoadsResolveOptions] = None):
        """
        The area roads are wanted for, in EPSG:4326, built as ``OSMRoadsFetcher`` builds it.

        A country is its boundary (the base's search geometry), a geometry is
        used as given, a frame of polygons is their union, and points and
        lines become their hull, bounding box, or buffers, widened by
        ``buffer`` meters.
        """
        from gigaspatial.fetchers.osm.roads import query_area

        options = options or OSMRoadsResolveOptions()
        if classify_source(source) is SourceKind.COUNTRY:
            return self._search_geometry(source, options)
        return query_area(source, buffer=options.buffer, area=options.area, logger=self.logger)

    def get_relevant_data_units_by_key(self, search_key: Dict[str, Any], options: OSMRoadsResolveOptions) -> List[dict]:
        """
        The Geofabrik extracts for a search key (ADR 0007).

        A country source uses its own extract, or with ``regions`` its
        sub-region extracts, and otherwise the extracts covering its boundary.
        Any other source uses the smallest extracts that together cover its
        area. Continents are used only when named in ``extracts``.

        Args:
            search_key: ``{"country": code}`` or ``{"area": polygon}``.
            options: The extract choice options.

        Returns:
            Data units ``{"id", "date", "url", "path", "matches_country"}``,
            one per extract. ``date`` is the extract's date (see
            ``choose_date``) and ``url`` its dated file. ``matches_country``
            is true when the extract is the country's own file or one of its
            regions, so it needs no crop.

        Raises:
            ValueError: If a named extract is unknown, or no extract covers the area.
            requests.RequestException: If Geofabrik is needed for the latest
                date and cannot be reached.
        """
        index = self.geofabrik_index(options)
        country = search_key.get("country")
        own = index.own_extract(country) if country else None
        regions = index.regions(country, own) if country else []
        if options.extracts:
            chosen = index.require(options.extracts)
        elif country and options.regions and regions:
            chosen = regions
        elif own is not None:
            if options.regions:
                self.logger.info(f"{country} has no sub-region extracts; using its country extract")
            chosen = [own]
        else:
            area = search_key.get("area")
            if area is None:
                area = self._search_geometry(country, options)
            chosen = index.cover(area)
        matching = set(regions) | ({own} if own else set())
        units = []
        for extract in chosen:
            unit = index.unit(extract, matches_country=extract in matching)
            date = self.choose_date(unit, options)
            units.append({**unit, "date": date, "url": dated_url(unit["url"], date)})
        self.logger.info("Geofabrik extracts: " + ", ".join(f"{u['id']} ({u['date']})" for u in units))
        return units

    def get_data_unit_path(self, unit: dict, options: Optional[OSMRoadsResolveOptions] = None) -> Path:
        """An extract's stored file: ``base_path / date / path.osm.pbf``, as in ``2026-10-27/africa/rwanda.osm.pbf``."""
        return self.base_path / unit["date"] / f"{unit['path']}{EXTRACT_SUFFIX}"

    def extract_of_path(self, path: Union[str, Path]) -> Optional[Dict[str, str]]:
        """
        The extract a stored file holds, read from its place in the layout.

        Returns:
            ``{"id", "date", "url", "path"}``, as in the file's data unit, or
            None for a file outside ``base_path / date /``.
        """
        try:
            relative = Path(path).relative_to(self.base_path)
        except ValueError:
            return None
        date, *rest = relative.parts
        if not rest or not ISO_DATE.fullmatch(date) or not relative.name.endswith(EXTRACT_SUFFIX):
            return None
        extract_path = "/".join(rest)[: -len(EXTRACT_SUFFIX)]
        return {
            "id": extract_path.rsplit("/", 1)[-1],
            "date": date,
            "url": dated_url(f"{GEOFABRIK_URL}/{extract_path}{LATEST}", date),
            "path": extract_path,
        }

    def choose_date(self, unit: dict, options: OSMRoadsResolveOptions) -> str:
        """
        The date of the extract to use, as ``YYYY-MM-DD``.

        ``date=`` when given; otherwise the newest stored date, unless
        ``refresh`` is set or that date is more than ``max_age_days`` old, in
        which case Geofabrik's latest. Geofabrik is asked only then; if it
        cannot be reached when ``max_age_days`` asked, the stored extract is
        used with a warning.
        """
        if options.date:
            return options.date
        stored = self.stored_dates(unit["path"])
        newest = stored[-1] if stored else None
        if newest is None or options.refresh:
            return latest_date(unit["url"])
        if options.max_age_days is None or _age_days(newest) <= options.max_age_days:
            return newest
        try:
            return latest_date(unit["url"])
        except requests.RequestException as error:
            self.logger.warning(f"Cannot reach Geofabrik ({error}); using {unit['id']} of {newest}")
            return newest

    def stored_dates(self, path: str) -> List[str]:
        """The dates an extract is stored for, oldest first; ``path`` is its Geofabrik path, such as ``africa/rwanda``."""
        if not self.data_store.is_dir(str(self.base_path)):
            return []
        dates = [Path(name).name for name in self.data_store.list_directories(str(self.base_path))]
        return sorted(
            date
            for date in dates
            if ISO_DATE.fullmatch(date)
            and self.data_store.file_exists(str(self.base_path / date / f"{path}{EXTRACT_SUFFIX}"))
        )

    def geofabrik_index(self, options: Optional[OSMRoadsResolveOptions] = None) -> "GeofabrikIndex":
        """
        Geofabrik's index of extracts, from the data store, downloading it when missing or stale.

        The index is stored at ``base_path / "index-v1.json"``, with the time
        it was downloaded beside it, and kept in memory after the first read.
        ``refresh`` downloads it again; ``max_age_days`` does when it is older.
        """
        options = options or OSMRoadsResolveOptions()
        path = self.base_path / "index-v1.json"
        stamp = self.base_path / "index-v1.json.downloaded"
        stale = options.refresh or not self.data_store.file_exists(str(path))
        if not stale and options.max_age_days is not None:
            downloaded = _read_stamp(self.data_store, stamp)
            age = datetime.datetime.now(datetime.timezone.utc) - downloaded if downloaded else None
            stale = age is None or age > datetime.timedelta(days=options.max_age_days)
        cached = self.__dict__.get("_geofabrik_index")
        if stale:
            self.logger.info(f"Downloading Geofabrik's index from {self.index_url}")
            stream_to_store(self.index_url, path, self.data_store)
            now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
            self.data_store.write_file(str(stamp), now)
            cached = None
        if cached is None:
            cached = GeofabrikIndex(json.loads(self.data_store.read_file(str(path))))
            object.__setattr__(self, "_geofabrik_index", cached)
        return cached


NETWORK_MANIFEST = "network.json"
# osmnx's graph_from_polygon simplifies the area widened by this much, then cuts it to the area,
# so roads that leave the area end at their true junctions.
OSMNX_POLYGON_BUFFER_M = 500.0


def _widened(area, meters: float, logger: Any):
    """An area in EPSG:4326 widened by ``meters``, through its UTM zone as the fetcher buffers."""
    import geopandas as gpd

    from gigaspatial.processing.geo import estimate_utm_crs_with_fallback

    series = gpd.GeoSeries([area], crs="EPSG:4326")
    utm = estimate_utm_crs_with_fallback(gpd.GeoDataFrame(geometry=series), logger=logger)
    return series.to_crs(utm).buffer(meters).to_crs("EPSG:4326").iloc[0]


def _network_folder_of(path: Union[str, Path]) -> Path:
    """A saved network's folder, from the folder or its ``network.json``."""
    path = Path(path)
    return path.parent if path.name == NETWORK_MANIFEST else path


def _variant(options: "OSMRoadsReadOptions") -> str:
    """A network variant's name: the network type, or ``tags-`` and a hash of the tags filter."""
    if options.tags is None:
        return options.network_type
    canonical = json.dumps({k: None if v is None else sorted(v) for k, v in options.tags.items()}, sort_keys=True)
    return "tags-" + hashlib.sha1(canonical.encode()).hexdigest()[:10]


def _age_days(date: str) -> int:
    return (datetime.datetime.now(datetime.timezone.utc).date() - datetime.date.fromisoformat(date)).days


@contextlib.contextmanager
def _local_file(data_store: DataStore, path: Union[str, Path]):
    """A local path for a stored file, which pyosmium needs: in place on a local store, else a temporary copy."""
    if isinstance(data_store, LocalDataStore):
        path = Path(path)
        yield path if path.is_absolute() else data_store.base_path / path
        return
    with tempfile.TemporaryDirectory(prefix="gigaspatial-osm-") as scratch:
        local = Path(scratch) / Path(path).name
        with data_store.open(str(path), "rb") as source, open(local, "wb") as target:
            shutil.copyfileobj(source, target, 16 * 1024 * 1024)
        yield local


def _read_stamp(data_store: DataStore, path: Path) -> Optional[datetime.datetime]:
    if not data_store.file_exists(str(path)):
        return None
    text = data_store.read_file(str(path), encoding="utf-8").strip()
    try:
        return datetime.datetime.fromisoformat(text)
    except ValueError:
        return None


class OSMRoadsDownloader(BaseHandlerDownloader):
    """Downloads Geofabrik extracts into the data store, checked against Geofabrik's checksums."""

    options_type = DownloadOptions
    config_type = OSMRoadsConfig
    # download_data_unit already retries stalled downloads up to _DOWNLOAD_ATTEMPTS times.
    TRANSIENT_RETRIES = 0

    def download_data_unit(self, unit: dict, options: DownloadOptions) -> Path:
        """
        Download one extract's dated file, checked against Geofabrik's ``.md5``.

        Args:
            unit: A unit from ``OSMRoadsConfig.get_relevant_data_units``.
            options: The download options.

        Returns:
            The stored ``.osm.pbf`` path.

        Raises:
            FileNotFoundError: If Geofabrik no longer keeps the extract of that date.
            ValueError: If the download does not match its checksum; nothing is stored.
            requests.RequestException: If the download fails; nothing is stored.
        """
        path = self.config.get_data_unit_path(unit)
        url = unit["url"]
        for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
            try:
                checksum = requests.get(f"{url}.md5", timeout=_DOWNLOAD_TIMEOUT)
                checksum.raise_for_status()
                self.logger.info(f"Downloading {unit['id']} of {unit['date']} from {url}")
                stream_to_store(
                    url,
                    path,
                    self.data_store,
                    show_progress=options.show_progress,
                    desc=f"{unit['id']} {unit['date']}",
                    md5=checksum.text.split()[0],
                    timeout=_DOWNLOAD_TIMEOUT,
                )
                return path
            except requests.HTTPError as error:
                if error.response is not None and error.response.status_code == 404:
                    raise FileNotFoundError(
                        f"Geofabrik no longer keeps {unit['id']} of {unit['date']} ({url}). Daily files are "
                        "kept for about a week, then those of the 1st of each month and of January 1st."
                    ) from error
                raise
            except (requests.Timeout, requests.ConnectionError) as error:
                if attempt == _DOWNLOAD_ATTEMPTS:
                    raise
                self.logger.info(
                    f"Download of {unit['id']} stalled ({type(error).__name__}); retrying, attempt {attempt + 1} of {_DOWNLOAD_ATTEMPTS}"
                )


class OSMRoadsReader(BaseHandlerReader):
    """
    Builds or loads the road network of each stored extract and combines them for a source.

    Each extract's networks are saved beside it, one folder per variant, as
    ``rwanda.networks/drive_service-simplified/``; a missing one is built from
    the extract and saved, never downloaded. A stored network covers its whole
    extract with every connected part (ADR 0006). Loading for a source then
    follows ``osmnx.graph_from_polygon``, step by step: keep the raw
    network's nodes in the source's area widened by 500 m, keep its largest
    connected part, simplify, then keep the nodes in the area itself and the
    largest connected part again.
    """

    options_type = OSMRoadsReadOptions
    config_type = OSMRoadsConfig

    def load(self, source: Any, crop_to_source: bool = True, **kwargs: Any) -> Optional[SpatialNetwork]:
        """
        The road network of a source.

        The network is cropped to the source's area, as ``OSMRoadsFetcher``
        builds it, except for path sources, and for a country source whose
        extracts are all its own file or its regions (ADR 0007), which are
        used whole.

        Args:
            source: Country, geometry, frame, points, or paths of stored
                ``.osm.pbf`` files or saved network folders.
            crop_to_source: Crop to the source's area. True by default.
            **kwargs: Resolve and read options.

        Returns:
            A directed ``SpatialNetwork``, or None when no extract is resolved.

        Raises:
            TypeError: If a keyword is neither a resolve nor a read option.
            ValueError: If the area has no matching roads.
        """
        resolve, read = sort_options(kwargs, self.config, self, entry="load")
        if is_path_source(source):
            return self.load_from_paths([str(p) for p in self.resolve_by_paths(source)], read)
        units = self.config._resolve_units(source, resolve)
        if not units:
            self.logger.warning("No extract matches the source")
            return None
        paths = [str(self.config.get_data_unit_path(unit, resolve)) for unit in units]
        whole_country = classify_source(source) is SourceKind.COUNTRY and all(u["matches_country"] for u in units)
        if not crop_to_source or whole_country:
            if crop_to_source:
                self.logger.info("The extracts are the country's own files: not cropped")
            return self.load_from_paths(paths, read)
        area = self.config.source_area(source, resolve)
        widened = _widened(area, OSMNX_POLYGON_BUFFER_M, self.logger)
        parts, counted = [], []
        for path in paths:
            whole = self.stored_network(path, read, simplified=False)
            part = self.crop_to_geometry(whole, widened, truncate_by_edge=read.truncate_by_edge)
            parts.append(part)
            if len(paths) > 1:
                edges = whole.edges
                touching = edges["u"].isin(part.node_index) | edges["v"].isin(part.node_index)
                counted.append(edges.loc[np.asarray(touching), ["u", "v", "osmid", "reversed"]])
        network = parts[0] if len(parts) == 1 else combine_road_networks(parts, pd.concat(counted))
        network = self._finish([network], read, combine_raw=True)
        streets = count_streets(network)
        network = self.crop_to_geometry(network, area, truncate_by_edge=read.truncate_by_edge)
        if len(network.nodes) == 0:
            raise ValueError(f"No {read.tags or read.network_type} roads in the area")
        if not read.retain_all:
            network = network.largest_component()
        network = network.set_node_attribute("street_count", streets.reindex(network.node_index).to_numpy())
        return with_metadata(
            network,
            load={**network.metadata.get("load", {}), "cropped": True, "area_bounds": [float(v) for v in area.bounds]},
        )

    def load_from_paths(self, source_data_path: List[Union[str, Path]], options: OSMRoadsReadOptions) -> SpatialNetwork:
        """
        The road networks of stored extracts or saved network folders, combined.

        A network folder is loaded as it is. An extract's network is its
        stored variant, built when missing; several extracts' raw networks
        are combined before simplifying, so roads crossing between them are
        joined once. The largest connected part is kept unless ``retain_all``.

        Args:
            source_data_path: Stored ``.osm.pbf`` paths, or saved network folders.
            options: The network options.

        Returns:
            A directed ``SpatialNetwork``.
        """
        extracts = [p for p in source_data_path if str(p).endswith(EXTRACT_SUFFIX)]
        folders = [_network_folder_of(p) for p in source_data_path if not str(p).endswith(EXTRACT_SUFFIX)]
        networks = [SpatialNetwork.load(folder, data_store=self.data_store) for folder in folders]
        if not extracts:
            return networks[0] if len(networks) == 1 else SpatialNetwork.concat(networks)
        if len(extracts) == 1:
            parts = [self.stored_network(extracts[0], options, simplified=options.simplify)]
            network = self._finish(parts, options, combine_raw=False)
        else:
            parts = [self.stored_network(path, options, simplified=False) for path in extracts]
            network = self._finish(parts, options, combine_raw=True)
        network = with_metadata(network, load={**network.metadata.get("load", {}), "cropped": False})
        return SpatialNetwork.concat([network, *networks]) if networks else network

    def resolve_by_paths(self, paths: Union[Path, str, List[Union[str, Path]]]) -> List[Union[str, Path]]:
        """
        The stored files path sources name: ``.osm.pbf`` extracts as given,
        and a saved network folder as its ``network.json``, so the handler's
        availability check finds a file.
        """
        resolved = []
        for path in super().resolve_by_paths(paths):
            if not str(path).endswith(EXTRACT_SUFFIX) and Path(path).name != NETWORK_MANIFEST:
                path = Path(path) / NETWORK_MANIFEST
            resolved.append(path)
        return resolved

    def crop_to_geometry(self, data, geometry, truncate_by_edge: bool = False, **kwargs):
        """
        Keep a network's nodes in an area and the edges between them, as osmnx's ``truncate_graph_polygon`` does.

        Args:
            data: A ``SpatialNetwork``; anything else is cropped as the base does.
            geometry: The area.
            truncate_by_edge: Also keep the nodes just outside that share an
                edge with a node inside.
            **kwargs: ``crs`` of the area, EPSG:4326 by default.
        """
        if not isinstance(data, SpatialNetwork):
            return super().crop_to_geometry(data, geometry, **kwargs)
        crs = kwargs.get("crs", "EPSG:4326")
        if crs and str(crs).upper() != "EPSG:4326":
            import geopandas as gpd

            geometry = gpd.GeoSeries([geometry], crs=crs).to_crs("EPSG:4326").iloc[0]
        shapely.prepare(geometry)
        nodes = data.nodes
        inside = shapely.intersects_xy(geometry, nodes["x"].to_numpy(), nodes["y"].to_numpy())
        if truncate_by_edge:
            pu, pv = data._edge_positions
            touching = inside[pu] | inside[pv]
            inside[pu[touching]] = True
            inside[pv[touching]] = True
        return data.filter_nodes(mask=inside)

    def stored_network(self, path: Union[str, Path], options: OSMRoadsReadOptions, simplified: bool) -> SpatialNetwork:
        """
        The saved network of a stored extract for these options, built and saved first when missing.

        Only the network asked for is built and saved. A simplified one is
        built from the extract, or from the raw network when that is already
        saved; the raw one is saved the first time a load needs it: a cropped
        load, one that combines extracts, or ``simplify=False``. A network
        saved by an older build is built again.
        """
        folder = self.network_folder(path, options, simplified)
        if self._is_current(folder):
            return SpatialNetwork.load(folder, data_store=self.data_store)
        raw_folder = self.network_folder(path, options, simplified=False)
        if simplified and self._is_current(raw_folder):
            network = simplify_road_network(SpatialNetwork.load(raw_folder, data_store=self.data_store))
        else:
            network = self.build_network(path, dataclasses.replace(options, simplify=simplified))
        network.save(folder, data_store=self.data_store)
        return network

    def network_folder(self, path: Union[str, Path], options: OSMRoadsReadOptions, simplified: bool) -> Path:
        """
        Where an extract's network variant is saved: ``rwanda.networks/drive_service-simplified`` beside ``rwanda.osm.pbf``.

        The variant is the network type, or ``tags-`` and a hash of a
        ``tags`` filter, then ``simplified`` or ``raw``.
        """
        path = Path(path)
        name = path.name[: -len(EXTRACT_SUFFIX)] if path.name.endswith(EXTRACT_SUFFIX) else path.stem
        return path.parent / f"{name}.networks" / f"{_variant(options)}-{'simplified' if simplified else 'raw'}"

    def build_network(
        self, path: Union[str, Path], options: Optional[OSMRoadsReadOptions] = None
    ) -> SpatialNetwork:
        """
        The road network of one stored extract, as osmnx builds it (``pbf.build_road_network``).

        The network covers the whole extract, with every connected part
        (ADR 0006); cropping and keeping the largest part happen at load.
        A remote data store's extract is read from a local copy.

        Args:
            path: A stored ``.osm.pbf`` file.
            options: ``network_type``, ``tags``, ``simplify``, and ``node_index``.

        Returns:
            A directed network whose metadata records the extract's ID, date,
            URL, and replication timestamp.
        """
        options = options or OSMRoadsReadOptions()
        with _local_file(self.data_store, path) as local:
            return build_road_network(
                local,
                network_type=options.network_type,
                tags=options.tags,
                simplify=options.simplify,
                node_index=options.node_index,
                extract=self.config.extract_of_path(path),
                logger=self.logger,
            )

    def _is_current(self, folder: Path) -> bool:
        manifest = folder / NETWORK_MANIFEST
        if not self.data_store.file_exists(str(manifest)):
            return False
        saved = json.loads(self.data_store.read_file(str(manifest), encoding="utf-8"))
        version = saved.get("metadata", {}).get("build", {}).get("version")
        if version != BUILD_VERSION:
            self.logger.info(f"Rebuilding {folder}: saved by build {version}, now {BUILD_VERSION}")
            return False
        return True

    def _finish(
        self,
        parts: List[SpatialNetwork],
        options: OSMRoadsReadOptions,
        combine_raw: bool,
        counted_edges: Optional[pd.DataFrame] = None,
    ) -> SpatialNetwork:
        """Combine raw networks, keep the largest connected part unless ``retain_all``, and simplify."""
        network = parts[0] if len(parts) == 1 else combine_road_networks(parts, counted_edges)
        if len(network.nodes) == 0:
            raise ValueError(f"No {options.tags or options.network_type} roads in the area")
        if not options.retain_all:
            anchor = network.metadata.get("build", {}).get("largest_component_node")
            if anchor is not None and anchor in network.node_index:
                components = network.connected_components()
                network = network.filter_nodes(mask=components == components.loc[anchor])
            else:
                network = network.largest_component()
        if combine_raw and options.simplify:
            network = simplify_road_network(network)
        return with_metadata(network, load={"retain_all": options.retain_all, "truncate_by_edge": options.truncate_by_edge})


class OSMRoadsHandler(BaseHandler):
    """
    OpenStreetMap road networks from Geofabrik extracts.

    Stores each extract once and returns a ``SpatialNetwork`` for a country,
    a geometry, a frame, or points, the same network ``OSMRoadsFetcher``
    returns for the same area. Suited to whole countries and regions; for a
    city or the area around a few schools, the fetcher downloads less.

    Options, passed as keywords to ``load_data`` and the other entries:

    - choosing extracts: ``regions``, ``extracts``, ``date``, ``refresh``,
      ``max_age_days``, ``buffer``, ``area`` (``OSMRoadsResolveOptions``);
    - the network: ``network_type``, ``tags``, ``simplify``, ``retain_all``,
      ``truncate_by_edge``, ``node_index`` (``OSMRoadsReadOptions``).

    Example:
        >>> from gigaspatial import OSMRoadsHandler
        >>> handler = OSMRoadsHandler()
        >>> rwanda = handler.load_data("RWA")
        >>> around_schools = handler.load_data([(-1.9441, 30.0619), (-1.9536, 30.0588)], buffer=2000)

    Needs ``pip install 'giga-spatial[roads]'``.
    """

    def load_data(
        self, source: Any, crop_to_source: bool = True, ensure_available: bool = True, **kwargs: Any
    ) -> Optional[SpatialNetwork]:
        """
        The road network of a source, downloading its extracts first when they are not stored.

        Args:
            source: Country name or code, shapely geometry, GeoDataFrame,
                DataFrame with latitude and longitude columns, list of
                ``(lat, lon)`` tuples or Points, or paths of stored
                ``.osm.pbf`` files or saved network folders.
            crop_to_source: Crop to the source's area, as ``OSMRoadsFetcher``
                does. True by default. A country whose extracts are its own
                file or its regions is used whole.
            ensure_available: Download missing extracts first.
            **kwargs: Resolve, download, and read options.

        Returns:
            A directed ``SpatialNetwork`` in EPSG:4326 with lengths in meters.

        Raises:
            TypeError: If a keyword is not an option.
            RuntimeError: If an extract could not be downloaded.
            ValueError: If no extract covers the source, or the area has no matching roads.
        """
        return super().load_data(source, crop_to_source=crop_to_source, ensure_available=ensure_available, **kwargs)

    def download_and_load(
        self, source: Any, crop_to_source: bool = True, force_download: bool = False, **kwargs: Any
    ) -> Optional[SpatialNetwork]:
        """
        Download the source's extracts when missing, or always with ``force_download``, then load its road network.

        Args:
            source: As for ``load_data``.
            crop_to_source: Crop to the source's area. True by default.
            force_download: Download the extracts again even when stored.
            **kwargs: Resolve, download, and read options.
        """
        return super().download_and_load(source, crop_to_source=crop_to_source, force_download=force_download, **kwargs)

    def create_config(self, data_store: DataStore, logger: logging.Logger, **kwargs) -> OSMRoadsConfig:
        return OSMRoadsConfig(data_store=data_store, logger=logger, **kwargs)

    def create_downloader(
        self, config: OSMRoadsConfig, data_store: DataStore, logger: logging.Logger, **kwargs
    ) -> OSMRoadsDownloader:
        return OSMRoadsDownloader(config=config, data_store=data_store, logger=logger)

    def create_reader(
        self, config: OSMRoadsConfig, data_store: DataStore, logger: logging.Logger, **kwargs
    ) -> OSMRoadsReader:
        return OSMRoadsReader(config=config, data_store=data_store, logger=logger)
