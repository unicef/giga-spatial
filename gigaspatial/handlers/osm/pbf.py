"""
Road networks read from OpenStreetMap ``.osm.pbf`` files with pyosmium.

``build_road_network`` returns the network osmnx 2.0.6 builds for the same
ways, without osmnx or networkx: the same ways for each ``network_type``, the
same nodes, edges, keys, one-way rules, kept tags, lengths, and
``street_count``. The rules reproduced here are in
``docs/design/osm-roads-handler.md``, section 7.

The file is read once. pyosmium keeps a node location index while it reads,
and writes each kept way's line in C++, so Python touches each way but no
node coordinate; the edges are then cut and measured in numpy. A simplified
network is cut only where ways meet, end, or turn back, so almost no node that
only bends a road becomes a row, and ``simplify`` has little left to join.
"""

import dataclasses
import datetime
import re
import tempfile
import time
from array import array
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from gigaspatial.config import config as global_config
from gigaspatial.core.io.data_store import DataStore
from gigaspatial.core.io.local_data_store import LocalDataStore
from gigaspatial.processing.geodesy import haversine
from gigaspatial.processing.network import SpatialNetwork
from gigaspatial.processing.network.attributes import normalize_attributes
from gigaspatial.processing.network.reduction import _interstitial

# osmnx 2.0.6 settings.useful_tags_way and useful_tags_node.
USEFUL_TAGS_WAY = (
    "access",
    "area",
    "bridge",
    "est_width",
    "highway",
    "junction",
    "landuse",
    "lanes",
    "maxspeed",
    "name",
    "oneway",
    "ref",
    "service",
    "tunnel",
    "width",
)
USEFUL_TAGS_NODE = ("highway", "junction", "railway", "ref")
# osmnx 2.0.6 graph._add_paths.
ONEWAY_VALUES = frozenset({"yes", "true", "1", "-1", "reverse", "T", "F"})
REVERSED_VALUES = frozenset({"-1", "reverse", "T"})
BIDIRECTIONAL_NETWORK_TYPES = frozenset({"walk"})

_PRIVATE = ("access", "private")
_NOT_AREA = ("area", "yes")
# osmnx 2.0.6 _overpass._get_network_filter: every preset needs a highway tag,
# then excludes ways whose key matches the pattern, as Overpass "!~" does: an
# unanchored regular expression, which a way without the key passes.
NETWORK_FILTERS: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "drive": (
        _NOT_AREA,
        _PRIVATE,
        (
            "highway",
            "abandoned|bridleway|bus_guideway|construction|corridor|cycleway|elevator|escalator|footway|no|path|"
            "pedestrian|planned|platform|proposed|raceway|razed|rest_area|service|services|steps|track",
        ),
        ("motor_vehicle", "no"),
        ("motorcar", "no"),
        ("service", "alley|driveway|emergency_access|parking|parking_aisle|private"),
    ),
    "drive_service": (
        _NOT_AREA,
        _PRIVATE,
        (
            "highway",
            "abandoned|bridleway|bus_guideway|construction|corridor|cycleway|elevator|escalator|footway|no|path|"
            "pedestrian|planned|platform|proposed|raceway|razed|rest_area|services|steps|track",
        ),
        ("motor_vehicle", "no"),
        ("motorcar", "no"),
        ("service", "emergency_access|parking|parking_aisle|private"),
    ),
    "walk": (
        _NOT_AREA,
        _PRIVATE,
        (
            "highway",
            "abandoned|bus_guideway|construction|cycleway|motor|no|planned|platform|proposed|raceway|razed|"
            "rest_area|services",
        ),
        ("foot", "no"),
        ("service", "private"),
        ("sidewalk", "separate"),
        ("sidewalk:both", "separate"),
        ("sidewalk:left", "separate"),
        ("sidewalk:right", "separate"),
    ),
    "bike": (
        _NOT_AREA,
        _PRIVATE,
        (
            "highway",
            "abandoned|bus_guideway|construction|corridor|elevator|escalator|footway|motor|no|planned|platform|"
            "proposed|raceway|razed|rest_area|services|steps",
        ),
        ("bicycle", "no"),
        ("service", "private"),
    ),
    "all_public": (
        _NOT_AREA,
        _PRIVATE,
        ("highway", "abandoned|construction|no|planned|platform|proposed|raceway|razed|rest_area|services"),
        ("service", "private"),
    ),
    "all": (
        _NOT_AREA,
        ("highway", "abandoned|construction|no|planned|platform|proposed|raceway|razed|rest_area|services"),
    ),
}

# A file's header block sits in its first bytes, so its timestamp is read without the rest.
HEADER_BYTES = 64 * 1024
# Raised when the builder's output changes, so networks stored by an older build are built again.
BUILD_VERSION = 2
# A way crossing between extracts is in each of them; these columns tell that its edges are the same.
_SAME_EDGE = ["u", "v", "osmid", "reversed"]
# The in-memory index takes about 16 bytes per node in the file; above this
# extract size (Nigeria is 680 MiB, about 2 GB of index) it moves to disk.
IN_MEMORY_INDEX_MAX_BYTES = 1 << 30
# Edge column holding each edge's row while a cut network is simplified; never in a returned network.
_ROW = "_row"


def way_filter(network_type: str = "drive_service", tags: Optional[Dict[str, Optional[Sequence[str]]]] = None):
    """
    The test a way's tags must pass, and the keys pyosmium preselects ways by.

    Args:
        network_type: An osmnx network type.
        tags: Allowed values per key, such as ``{"highway": ["primary"]}``,
            replacing ``network_type``. A way must match every key; ``None``
            as the values allows any value of that key.

    Returns:
        ``(passes, keys)``: ``passes(get)`` takes a tag lookup such as
        ``dict.get``; a way must carry one of ``keys`` to be tested at all.

    Raises:
        ValueError: If the network type is unknown or ``tags`` is empty.
    """
    if tags is not None:
        if not tags:
            raise ValueError("tags must name at least one key")
        allowed = [(key, None if values is None else frozenset(values)) for key, values in tags.items()]

        def passes(get: Callable[[str], Optional[str]]) -> bool:
            for key, values in allowed:
                value = get(key)
                if value is None or (values is not None and value not in values):
                    return False
            return True

        return passes, tuple(tags)

    if network_type not in NETWORK_FILTERS:
        raise ValueError(f"Unknown network_type {network_type!r}; use one of {sorted(NETWORK_FILTERS)}")
    excluded = [(key, re.compile(pattern).search) for key, pattern in NETWORK_FILTERS[network_type]]

    def passes(get: Callable[[str], Optional[str]]) -> bool:
        for key, search in excluded:
            value = get(key)
            if value is not None and search(value):
                return False
        return True

    return passes, ("highway",)


def node_index_for(size_bytes: int, requested: Optional[str] = None) -> str:
    """
    The pyosmium node location index for an extract of this size.

    ``flex_mem`` in memory up to ``IN_MEMORY_INDEX_MAX_BYTES``, and the
    disk-backed ``sparse_file_array`` above it.

    Raises:
        ValueError: For a dense index, which on 64-bit node IDs needs about
            100 GB even for a small country, or an unknown index.
    """
    name = requested or ("flex_mem" if size_bytes <= IN_MEMORY_INDEX_MAX_BYTES else "sparse_file_array")
    kind = name.split(",", 1)[0]
    if kind.startswith("dense"):
        raise ValueError(f"{kind} needs memory or disk for every possible node ID (about 100 GB); use flex_mem or sparse_file_array")
    known = ("flex_mem", "sparse_file_array", "sparse_mem_array", "sparse_mem_map")
    if kind not in known:
        raise ValueError(f"Unknown node_index {name!r}; use one of {list(known)}")
    return name


def build_road_network(
    path: Union[str, Path],
    *,
    network_type: str = "drive_service",
    tags: Optional[Dict[str, Optional[Sequence[str]]]] = None,
    simplify: bool = True,
    node_index: Optional[str] = None,
    extract: Optional[Dict[str, Any]] = None,
    logger: Any = None,
) -> SpatialNetwork:
    """
    The road network of a local ``.osm.pbf`` file, as osmnx builds it.

    Every connected part is kept: choosing the largest happens at load.

    Args:
        path: A local ``.osm.pbf`` file; pyosmium reads no file objects.
        network_type: An osmnx network type: ``"drive_service"``, ``"drive"``,
            ``"walk"``, ``"bike"``, ``"all_public"``, or ``"all"``.
        tags: Allowed values per OSM key, replacing ``network_type``.
        simplify: Join edges between junctions, as osmnx does.
        node_index: pyosmium node location index; chosen from the file's size otherwise.
        extract: What the file is, such as a Geofabrik extract's ``id``,
            ``date``, and ``url``. The file's name and header otherwise.
        logger: Logger for progress.

    Returns:
        A directed network in EPSG:4326 with lengths in meters. Its metadata
        records the extract, with its replication timestamp, under
        ``"extract"``, and the build options under ``"build"``.

    Raises:
        ImportError: If pyosmium is not installed.
        ValueError: If no way passes the filter.
    """
    logger = logger or global_config.get_logger("OSMRoadsHandler")
    path = Path(path)
    passes, keys = way_filter(network_type, tags)
    bidirectional = tags is None and network_type in BIDIRECTIONAL_NETWORK_TYPES
    index = node_index_for(path.stat().st_size, node_index)
    started = time.perf_counter()
    ways = _read(path, passes, keys, index)
    if not ways.ids:
        raise ValueError(f"No ways in {path.name} match {tags or network_type}")
    if ways.skipped:
        logger.warning(f"Skipped {ways.skipped:,} ways with nodes missing from {path.name}")
    stamp = ways.replication_timestamp
    described = {"id": path.name.split(".", 1)[0], "date": stamp[:10] if stamp else None, "url": None}
    built = {
        "extract": {**described, **(extract or {}), "replication_timestamp": stamp},
        "build": {
            "builder": "OSMRoadsHandler",
            "version": BUILD_VERSION,
            "network_type": None if tags is not None else network_type,
            "tags": None if tags is None else {k: None if v is None else list(v) for k, v in tags.items()},
            "simplified": False,
            "retain_all": True,
            "node_index": index.split(",", 1)[0],
            "pyosmium": _osmium_version(),
            "osmnx_rules": "2.0.6",
        },
    }
    if simplify:
        network, raw_size = _assemble_simplified(ways, bidirectional, built)
    else:
        network = _assemble(ways, bidirectional, built)
        raw_size = (len(network.nodes), len(network.edges))
    logger.info(
        f"Built {network_type if tags is None else 'tagged'} roads of {path.name}: {raw_size[0]:,} nodes and "
        f"{raw_size[1]:,} edges"
        + (f", simplified to {len(network.nodes):,} and {len(network.edges):,}" if simplify else "")
        + f", in {time.perf_counter() - started:.1f} s"
    )
    return network


def combine_road_networks(
    networks: Sequence[SpatialNetwork], counted_edges: Optional[pd.DataFrame] = None
) -> SpatialNetwork:
    """
    Raw road networks of overlapping extracts as one, as if built from one file.

    Extracts share the ways that cross between them, with the same node and
    way IDs. A node is kept once, and an edge once per ``(u, v)``, way, and
    direction; parallel edges are keyed again in way order, and
    ``street_count`` is counted again, as osmnx would for the combined ways.

    Args:
        networks: Unsimplified networks from ``build_road_network``.
        counted_edges: The edges to count streets from (``u``, ``v``,
            ``osmid``, ``reversed``), for networks already cropped: osmnx
            counts streets before cropping. The combined edges otherwise.

    Returns:
        The combined network; its metadata lists each part's ``extract``.
    """
    nodes = pd.concat([n.nodes for n in networks])
    nodes = normalize_attributes(nodes[~nodes.index.duplicated(keep="first")], skip=("x", "y", "kind"))
    edges = pd.concat([n.edges for n in networks], ignore_index=True)
    edges = edges[~edges.duplicated(subset=_SAME_EDGE, keep="first")]
    edges = normalize_attributes(edges, skip=("u", "v", "key", "length", "kind", "osmid", "geometry"))
    edges = edges.iloc[np.argsort(edges["osmid"].to_numpy(), kind="stable")].reset_index(drop=True)
    pu = nodes.index.get_indexer(edges["u"])
    pv = nodes.index.get_indexer(edges["v"])
    edges["key"] = _insertion_keys(pu, pv, len(nodes))
    nodes = nodes.copy()
    nodes["street_count"] = _street_counts_of(nodes.index, edges if counted_edges is None else counted_edges)
    first = networks[0].metadata
    metadata = {
        "extracts": [n.metadata.get("extract") for n in networks],
        "build": {**first.get("build", {}), "simplified": False},
    }
    return SpatialNetwork(nodes, edges, directed=True, metadata=metadata)


def count_streets(network: SpatialNetwork) -> pd.Series:
    """osmnx's ``count_streets_per_node`` for every node of a network, indexed by node ID."""
    pu, pv = network._edge_positions
    key = network.edges["key"].to_numpy()
    counts = _street_counts(pu.astype(np.int64), pv.astype(np.int64), key, len(network.nodes))
    return pd.Series(counts, index=network.node_index, name="street_count")


def simplify_road_network(
    network: SpatialNetwork, keep: Any = None, largest: Optional[pd.Index] = None
) -> SpatialNetwork:
    """
    ``network.simplify()``, with ``metadata["build"]["simplified"]`` and ``largest_component_node`` set.

    Args:
        network: The network to simplify.
        keep: Node IDs ``simplify`` must keep.
        largest: Node IDs of the largest connected part, for a network that
            already lacks some of its raw nodes. Counted from ``network`` otherwise.
    """
    if largest is None:
        index = network.nodes.index
        largest = index[network._component_labels() == 0] if len(index) else index
    simplified = network.simplify(keep=keep)
    kept = simplified.nodes.index.intersection(largest)
    node = int(kept[0]) if len(kept) else None
    return with_metadata(
        simplified,
        build={**network.metadata.get("build", {}), "simplified": True, "largest_component_node": node},
    )


def with_metadata(network: SpatialNetwork, **changes: Any) -> SpatialNetwork:
    """The same network with some metadata entries replaced."""
    return SpatialNetwork._from_tables(
        network._nodes,
        network._edges,
        directed=network.directed,
        weight=network.weight,
        metadata={**network.metadata, **changes},
        positions=network._edge_positions,
    )


class _Ways:
    """What one read of a file keeps: the passing ways, their nodes' coordinates, and tagged nodes."""

    def __init__(self):
        # Typed arrays hold a node ID in 8 bytes, a Python list in about 40.
        self.ids = array("q")
        self.counts = array("q")
        self.refs = array("q")
        self.tags: List[Dict[str, str]] = []
        self.lines: List[bytes] = []
        self.node_tags: Dict[int, Dict[str, str]] = {}
        self.skipped = 0
        self.replication_timestamp: Optional[str] = None


def _read(path: Path, passes, keys: Tuple[str, ...], node_index: str) -> _Ways:
    osmium = import_osmium()
    ways = _Ways()
    factory = osmium.geom.WKBFactory()
    every_node = osmium.geom.ALL
    with tempfile.TemporaryDirectory(prefix="gigaspatial-osm-") as scratch:
        if node_index == "sparse_file_array":
            node_index = f"sparse_file_array,{Path(scratch) / 'nodes.idx'}"
        processor = (
            osmium.FileProcessor(str(path), osmium.osm.NODE | osmium.osm.WAY)
            .with_locations(node_index)
            .with_filter(osmium.filter.KeyFilter(*keys).enable_for(osmium.osm.WAY))
            .with_filter(osmium.filter.KeyFilter(*USEFUL_TAGS_NODE).enable_for(osmium.osm.NODE))
        )
        ways.replication_timestamp = processor.header.get("osmosis_replication_timestamp") or None
        ids, counts, refs, kept, lines = ways.ids, ways.counts, ways.refs, ways.tags, ways.lines
        for entity in processor:
            if entity.is_node():
                found = {k: v for k in USEFUL_TAGS_NODE if (v := entity.tags.get(k)) is not None}
                ways.node_tags[entity.id] = found
                continue
            get = entity.tags.get
            if not passes(get):
                continue
            nodes = entity.nodes
            if len(nodes) < 2:
                continue
            try:
                line = factory.create_linestring(nodes, every_node)
            except osmium.InvalidLocationError:
                ways.skipped += 1
                continue
            way_refs = [n.ref for n in nodes]
            ids.append(entity.id)
            counts.append(len(way_refs))
            refs.extend(way_refs)
            kept.append({k: v for k in USEFUL_TAGS_WAY if (v := get(k)) is not None})
            lines.append(line)
    return ways


@dataclasses.dataclass
class _Paths:
    """Every kept way's nodes in travel order, one entry per visit, and the distinct nodes they visit."""

    way: np.ndarray
    xy: np.ndarray
    position: np.ndarray
    one_way: np.ndarray
    node_ids: np.ndarray
    first: np.ndarray
    visits: np.ndarray


def _travel_paths(ways: _Ways, bidirectional: bool) -> _Paths:
    n_ways = len(ways.ids)
    refs = np.frombuffer(ways.refs, dtype=np.int64).copy()
    way = np.repeat(np.arange(n_ways), np.frombuffer(ways.counts, dtype=np.int64))
    xy = shapely.get_coordinates(shapely.from_wkb(ways.lines))
    ways.refs, ways.lines = array("q"), []

    # osmnx drops consecutive repeats of a node within a way.
    keep = np.ones(len(refs), dtype=bool)
    keep[1:] = (refs[1:] != refs[:-1]) | (way[1:] != way[:-1])
    refs, way, xy = refs[keep], way[keep], xy[keep]

    oneway_tag = [t.get("oneway") for t in ways.tags]
    if bidirectional:
        one_way = np.zeros(n_ways, dtype=bool)
    else:
        one_way = np.array(
            [o in ONEWAY_VALUES or t.get("junction") == "roundabout" for o, t in zip(oneway_tag, ways.tags)], dtype=bool
        )
    flipped = one_way & np.array([o in REVERSED_VALUES for o in oneway_tag], dtype=bool)

    # A one-way way against its node order is read backwards.
    if flipped.any():
        counts = np.bincount(way, minlength=n_ways)
        starts = np.cumsum(counts) - counts
        offset = np.arange(len(refs)) - starts[way]
        source = np.where(flipped[way], starts[way] + counts[way] - 1 - offset, np.arange(len(refs)))
        refs, xy = refs[source], xy[source]

    node_ids, first, visits = np.unique(refs, return_index=True, return_counts=True)
    return _Paths(way, xy, np.searchsorted(node_ids, refs), one_way, node_ids, first, visits)


def _assemble(ways: _Ways, bidirectional: bool, metadata: Dict[str, Any]) -> SpatialNetwork:
    paths = _travel_paths(ways, bidirectional)
    way, position, node_ids = paths.way, paths.position, paths.node_ids
    same_way = way[1:] == way[:-1]
    pu, pv, owner, is_reverse, _ = _both_directions(
        position[:-1][same_way], position[1:][same_way], way[:-1][same_way], paths.one_way
    )
    key = _insertion_keys(pu, pv, len(node_ids))
    x, y = paths.xy[paths.first, 0], paths.xy[paths.first, 1]
    nodes = _node_table(paths, _street_counts(pu, pv, key, len(node_ids)), ways.node_tags)
    edges = {
        "u": node_ids[pu],
        "v": node_ids[pv],
        "key": key,
        "length": haversine(y[pu], x[pu], y[pv], x[pv]),
        **_way_columns(ways, paths.one_way, owner, is_reverse),
    }
    return SpatialNetwork(nodes, pd.DataFrame(edges, copy=False), directed=True, metadata=metadata)


def _assemble_simplified(
    ways: _Ways, bidirectional: bool, metadata: Dict[str, Any]
) -> Tuple[SpatialNetwork, Tuple[int, int]]:
    """
    ``simplify_road_network(_assemble(...))``, without making a row for every node, and the raw network's size.

    A node visited once, inside a way, only continues that way, so ways are
    cut into pieces at the other nodes and ``simplify`` joins what is left.
    It must give what it would on the raw network, so what cutting hides from
    it is worked out here: which nodes it may remove, ``street_count``, the
    largest connected part, and the order that keys parallel edges.
    """
    paths = _travel_paths(ways, bidirectional)
    way, position, node_ids, one_way = paths.way, paths.position, paths.node_ids, paths.one_way
    n = len(node_ids)
    begins = np.r_[True, way[1:] != way[:-1]]
    ends = np.r_[begins[1:], True]
    cut = (paths.visits[position] > 1) | begins | ends
    # A way that turns straight back at a node (1, 2, 1) gives it one neighbour, so it is not removed.
    cut[1:-1] |= (position[2:] == position[:-2]) & ~begins[1:-1] & ~ends[1:-1]
    start, end = _pieces(cut, ends)
    kept = np.zeros(n, dtype=bool)
    kept[position[cut]] = True

    # The segments touching kept nodes are enough to judge those nodes as the raw network would.
    near = np.flatnonzero((cut[:-1] | cut[1:]) & ~ends[:-1])
    pu, pv, *_ = _both_directions(position[near], position[near + 1], way[near], one_way)
    removable = _interstitial(pu, pv, n)[0] & kept
    # A node inside a way joins its two sides; those kept below for simplify need the count too.
    streets = np.where(kept, _street_counts(pu, pv, _insertion_keys(pu, pv, n), n), 2)

    label = _component_of_nodes(position, cut, start, end, n)
    sizes = np.bincount(label)
    # Parts of the same size rank by their lowest node ID, as in SpatialNetwork.connected_components.
    largest = label == label[np.flatnonzero(sizes[label] == sizes.max())[0]]

    # simplify tells a node's neighbours apart by ID. Where cutting made two of them the same, as on a
    # loop road of two ways, the pieces around the node keep all their nodes. So do those of a ring
    # without a junction, of which simplify keeps the lowest node ID.
    pu, pv, *_ = _both_directions(position[start], position[end], way[start], one_way)
    hidden = removable & ~_interstitial(pu, pv, n)[0]
    has_junction = np.zeros(len(sizes), dtype=bool)
    has_junction[label[kept & ~removable]] = True
    whole = hidden[position[start]] | hidden[position[end]] | ~has_junction[label[position[start]]]
    if whole.any():
        cut |= _inside(start[whole], end[whole], len(cut))
        start, end = _pieces(cut, ends)
    junctions = node_ids[kept & ~removable]
    kept[position[cut]] = True

    pu, pv, owner, is_reverse, piece = _both_directions(position[start], position[end], way[start], one_way)
    length, geometry = _measure(paths.xy, start[piece], end[piece], is_reverse)
    edges = {
        "u": node_ids[pu],
        "v": node_ids[pv],
        "key": _insertion_keys(pu, pv, n),
        "length": length,
        **_way_columns(ways, one_way, owner, is_reverse),
    }
    has_bends = geometry is not None
    if has_bends:
        edges[_ROW] = np.arange(len(pu))
        edges["geometry"] = geometry
    edges = pd.DataFrame(edges, copy=False)
    if has_bends:
        edges = normalize_attributes(edges, int_lists=("osmid", _ROW), skip=("u", "v", "key", "length", "geometry"))
    nodes = _node_table(paths, streets, ways.node_tags, kept)
    network = SpatialNetwork(nodes, edges, directed=True, metadata=metadata)
    network = simplify_road_network(network, keep=junctions, largest=pd.Index(node_ids[largest]))
    segments = ~ends
    raw_size = (n, int(segments.sum() + (segments & ~one_way[way]).sum()))
    return (_in_raw_order(network) if has_bends else network), raw_size


def _pieces(cut: np.ndarray, ends: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The visits where each piece of a way starts and ends, for ways cut at the ``cut`` visits."""
    at = np.flatnonzero(cut)
    opens = ~ends[at[:-1]]
    return at[:-1][opens], at[1:][opens]


def _inside(start: np.ndarray, end: np.ndarray, n_visits: int) -> np.ndarray:
    """The visits strictly between the start and the end of any of these pieces."""
    change = np.zeros(n_visits + 1, dtype=np.int64)
    np.add.at(change, start + 1, 1)
    np.add.at(change, end, -1)
    return np.cumsum(change)[:-1] > 0


def _component_of_nodes(
    position: np.ndarray, cut: np.ndarray, start: np.ndarray, end: np.ndarray, n_nodes: int
) -> np.ndarray:
    """A connected part's label for every raw node, those inside pieces included."""
    a, b = position[start], position[end]
    links = csr_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n_nodes, n_nodes))
    label = connected_components(links, directed=False)[1].astype(np.int64)
    label[position[~cut]] = np.repeat(label[a], end - start - 1)
    return label


def _measure(
    xy: np.ndarray, start: np.ndarray, end: np.ndarray, is_reverse: np.ndarray
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Each edge's length and its line, in its direction; None for a straight edge, and for all when all are."""
    n_points = end - start + 1
    offset = np.cumsum(n_points) - n_points
    along = np.arange(int(n_points.sum())) - np.repeat(offset, n_points)
    backward = np.repeat(is_reverse, n_points)
    point = np.where(backward, np.repeat(end, n_points) - along, np.repeat(start, n_points) + along)

    # Segment i runs from visit i to i + 1, and has the same length both ways.
    segment = haversine(xy[:-1, 1], xy[:-1, 0], xy[1:, 1], xy[1:, 0])
    arrives = along > 0
    steps = segment[point[arrives] - ~backward[arrives]]
    length = np.add.reduceat(steps, offset - np.arange(len(offset))) if len(steps) else np.empty(0)

    bent = n_points > 2
    if not bent.any():
        return length, None
    lines = np.full(len(n_points), None, dtype=object)
    lines[bent] = shapely.linestrings(
        xy[point[np.repeat(bent, n_points)]], indices=np.repeat(np.arange(int(bent.sum())), n_points[bent])
    )
    return length, lines


def _in_raw_order(network: SpatialNetwork) -> SpatialNetwork:
    """Edges in the order, and with the keys, that ``simplify`` gives on the raw network.

    It puts the edges it leaves alone first, the straight ones here, then
    joined edges by the row of their first part. ``_ROW`` lists an edge's parts.
    """
    edges = network._edges
    row = pc.list_element(pa.array(edges[_ROW].array), 0).to_numpy()
    order = np.lexsort((row, edges["geometry"].notna().to_numpy()))
    edges = edges.drop(columns=_ROW).iloc[order].reset_index(drop=True)
    pu, pv = (positions[order] for positions in network._edge_positions)
    edges["key"] = _insertion_keys(pu, pv, len(network._nodes))
    return SpatialNetwork._from_tables(
        network._nodes,
        edges,
        directed=network.directed,
        weight=network.weight,
        metadata=network._metadata,
        positions=(pu, pv),
    )


def _both_directions(
    a: np.ndarray, b: np.ndarray, way: np.ndarray, one_way: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Directed edges for the stretches ``a`` to ``b`` of each way, in the order osmnx adds them.

    osmnx adds each way's edges in node order, then for a two-way way the
    same edges reversed; parallel edges are keyed in that order.

    Returns:
        Each edge's start, end, way, whether it is reversed, and its stretch.
    """
    back = ~one_way[way]
    is_reverse = np.concatenate([np.zeros(len(a), dtype=bool), np.ones(int(back.sum()), dtype=bool)])
    stretch = np.concatenate([np.arange(len(a)), np.flatnonzero(back)])
    order = np.lexsort((stretch, is_reverse, way[stretch]))
    is_reverse, stretch = is_reverse[order], stretch[order]
    pu = np.where(is_reverse, b[stretch], a[stretch])
    pv = np.where(is_reverse, a[stretch], b[stretch])
    return pu, pv, way[stretch], is_reverse, stretch


def _node_table(
    paths: _Paths, streets: np.ndarray, node_tags: Dict[int, Dict[str, str]], kept: Any = slice(None)
) -> pd.DataFrame:
    """The nodes at ``kept``; a tag has its column when any raw node carries it, as after ``simplify``."""
    xy = paths.xy[paths.first[kept]]
    nodes = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1]}, index=pd.Index(paths.node_ids[kept], name="node_id"))
    nodes["street_count"] = streets[kept]
    for name, column in _node_tag_columns(paths.node_ids, node_tags).items():
        nodes[name] = column[kept]
    return nodes


def _way_columns(ways: _Ways, one_way: np.ndarray, owner: np.ndarray, is_reverse: np.ndarray) -> Dict[str, Any]:
    """The columns an edge takes from its way."""
    columns = {
        "osmid": np.frombuffer(ways.ids, dtype=np.int64)[owner],
        "oneway": one_way[owner],
        "reversed": is_reverse,
    }
    for name in USEFUL_TAGS_WAY:
        if name == "oneway":
            continue
        values = [t.get(name) for t in ways.tags]
        if any(v is not None for v in values):
            per_way = pd.Categorical(values)
            columns[name] = pd.Categorical.from_codes(per_way.codes[owner], categories=per_way.categories)
    return columns


def _insertion_keys(pu: np.ndarray, pv: np.ndarray, n_nodes: int) -> np.ndarray:
    """Edge keys as networkx gives them: 0, 1, ... per (u, v), in insertion order."""
    pair = pu.astype(np.int64) * n_nodes + pv
    order = np.argsort(pair, kind="stable")
    sorted_pair = pair[order]
    starts = np.r_[True, sorted_pair[1:] != sorted_pair[:-1]]
    first = np.maximum.accumulate(np.where(starts, np.arange(len(pair)), 0))
    key = np.empty(len(pair), dtype=np.int16)
    key[order] = np.arange(len(pair)) - first
    return key


def _street_counts_of(node_ids: pd.Index, edges: pd.DataFrame) -> np.ndarray:
    """``street_count`` of ``node_ids`` from edges of one or more extracts, a way counted once."""
    edges = edges[~edges.duplicated(subset=_SAME_EDGE, keep="first")]
    edges = edges.iloc[np.argsort(edges["osmid"].to_numpy(), kind="stable")]
    ends = pd.Index(np.unique(np.concatenate([edges["u"].to_numpy(), edges["v"].to_numpy(), node_ids.to_numpy()])))
    pu, pv = ends.get_indexer(edges["u"]), ends.get_indexer(edges["v"])
    counts = _street_counts(pu, pv, _insertion_keys(pu, pv, len(ends)), len(ends))
    return counts[ends.get_indexer(node_ids)]


def _street_counts(pu: np.ndarray, pv: np.ndarray, key: np.ndarray, n_nodes: int) -> np.ndarray:
    """osmnx's count_streets_per_node: undirected (u, v, key) edges per node, a self-loop counting 2 once."""
    loop = pu == pv
    a = np.minimum(pu, pv)[~loop]
    b = np.maximum(pu, pv)[~loop]
    k = key[~loop]
    order = np.lexsort((k, b, a))
    a, b, k = a[order], b[order], k[order]
    unique = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1]) | (k[1:] != k[:-1])]
    counts = np.bincount(a[unique], minlength=n_nodes) + np.bincount(b[unique], minlength=n_nodes)
    counts[np.unique(pu[loop])] += 2
    return counts.astype(np.int64)


def _node_tag_columns(node_ids: np.ndarray, node_tags: Dict[int, Dict[str, str]]) -> Dict[str, pd.Categorical]:
    tagged = np.array(sorted(node_tags), dtype=np.int64)
    rows = np.searchsorted(node_ids, tagged)
    inside = rows < len(node_ids)
    inside[inside] = node_ids[rows[inside]] == tagged[inside]
    tags = [node_tags[int(node)] for node in tagged[inside]]
    columns = {}
    for name in USEFUL_TAGS_NODE:
        values = np.array([t.get(name) for t in tags], dtype=object)
        if any(v is not None for v in values):
            found = pd.Categorical(values)
            codes = np.full(len(node_ids), -1, dtype=found.codes.dtype)
            codes[rows[inside]] = found.codes
            columns[name] = pd.Categorical.from_codes(codes, categories=found.categories)
    return columns


def replication_timestamp(path: Union[str, Path], data_store: Optional[DataStore] = None) -> Optional[datetime.datetime]:
    """
    The time a file's data was taken from OpenStreetMap, from its header.

    Reads only the file's first bytes, so it works offline and on remote data
    stores. For a Geofabrik extract, its UTC date is the extract's date.

    Args:
        path: A stored ``.osm.pbf`` file.
        data_store: The store holding it; a local one by default.

    Returns:
        The timestamp, in UTC, or None if the header has none.
    """
    osmium = import_osmium()
    with (data_store or LocalDataStore()).open(str(path), "rb") as file:
        head = file.read(HEADER_BYTES)
    reader = osmium.io.Reader(osmium.io.FileBuffer(head, "pbf"), osmium.osm.osm_entity_bits.NOTHING)
    try:
        stamp = reader.header().get("osmosis_replication_timestamp")
    finally:
        reader.close()
    if not stamp:
        return None
    return datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def import_osmium():
    try:
        import osmium
    except ImportError as error:
        raise ImportError(
            "OSMRoadsHandler requires 'osmium' (pyosmium). Install it with: pip install 'giga-spatial[roads]'"
        ) from error
    return osmium


def _osmium_version() -> Optional[str]:
    try:
        return version("osmium")
    except PackageNotFoundError:
        return None
