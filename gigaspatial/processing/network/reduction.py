"""Reducing spatial networks: joining chains of edges, and keeping only what joins points or leads to them."""

from typing import Any, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from gigaspatial.processing.network._arrays import as_positions, next_keys
from gigaspatial.processing.network._edge_columns import (
    SPEED,
    TRAVEL_TIME,
    additive_columns,
    average_speed,
    travel_seconds,
)
from gigaspatial.processing.network.algorithms import Graph, _dijkstra_blocks
from gigaspatial.processing.network.attributes import _BOOLEAN_RULES, normalize_attributes
from gigaspatial.processing.network.editing import _concat_tables, _with_columns
from gigaspatial.processing.network.planning import ConnectionPlanner, _forest_edges

_PROTECTED_KINDS = ("point", "split")
_GAP_KINDS = ("component_link", "bridge")
_STRUCTURAL = ("u", "v", "key", "kind", "geometry")


class ReductionMixin:
    """Reduction methods of ``SpatialNetwork``."""

    def simplify(self, keep: Any = None, sum_columns: Iterable[str] = ("length",)) -> "SpatialNetwork":
        """Remove nodes that only continue a road, joining the edges on either side.

        A node is removed when it has exactly two neighbours and its edges
        continue through it: one edge in and one out of a one-way road, or both
        directions of a two-way road (in an undirected network, exactly two
        edges). This is the rule osmnx uses, except that osmnx also removes
        nodes between duplicated parallel ways and drops one of the ways, and
        deletes rings with no junction at all; here those nodes stay, and a
        ring keeps one node. Nodes of kind ``point`` or ``split`` and nodes in
        ``keep`` are never removed.

        Joined edges get:

        - the sum of ``sum_columns``, of the network's weight column, and of
          ``travel_time`` (seconds), whether or not it is named;
        - a ``speed_kph`` of their length divided by their time. Without a
          ``travel_time`` column, the time comes from each part's length and
          speed. Parts that all have zero length give the mean of their speeds;
        - one geometry along the joined edges;
        - text joined with ``;`` where values differ, without repeats;
        - ``osmid`` and other list columns concatenated, without repeats;
        - ``oneway`` true only if every part is one-way, ``reversed`` true if
          any part is, other booleans true only if all parts are;
        - the length-weighted mean of other numeric columns;
        - the kind of their longest part.

        If a part has no ``travel_time``, the joined edge has no ``travel_time``
        or ``speed_kph``. Without a ``travel_time`` column, a part with no
        ``speed_kph`` leaves the joined edge without one.

        Each direction of a two-way road is joined separately, so it stays
        two-way when both directions can be joined. Joined edges always get a
        geometry, as in osmnx, so a network without edge geometry gains a
        ``geometry`` column that is missing for the edges left as they were.

        Args:
            keep: Node IDs to keep.
            sum_columns: Edge columns to add up, besides ``length``,
                ``travel_time``, and the weight. ``speed_kph`` is never added
                up, even when named here.

        Returns:
            The simplified network, or the same network when no node can be removed.
        """
        n = len(self._nodes)
        m = len(self._edges)
        if m == 0:
            return self
        protected = np.array(self._nodes["kind"].isin(_PROTECTED_KINDS), dtype=bool)
        if keep is not None:
            protected[self._positions(keep)] = True
        pu, pv = self._edge_positions
        rows = np.arange(m)
        if self._directed:
            hu, hv, hrow, flipped = pu.astype(np.int64), pv.astype(np.int64), rows, np.zeros(m, dtype=bool)
        else:
            hu = np.concatenate([pu, pv]).astype(np.int64)
            hv = np.concatenate([pv, pu]).astype(np.int64)
            hrow = np.concatenate([rows, rows])
            flipped = np.concatenate([np.zeros(m, dtype=bool), np.ones(m, dtype=bool)])

        removable, out_first, out_second = _interstitial(hu, hv, n)
        removable &= ~protected
        removable = _break_rings(hu, hv, removable, n)
        if not removable.any():
            return self

        chain_edges, starts = _chains(hu, hv, removable, out_first, out_second)
        if not self._directed:
            first_row = hrow[chain_edges[starts]]
            last_row = hrow[chain_edges[np.r_[starts[1:], len(chain_edges)] - 1]]
            keep_chain = first_row < last_row
            chain_edges, starts = _select_chains(chain_edges, starts, keep_chain)

        in_chain = np.zeros(m, dtype=bool)
        in_chain[hrow[chain_edges]] = True
        untouched = np.flatnonzero(~in_chain)

        edges = self._edges
        if "osmid" in edges.columns and not isinstance(edges["osmid"].dtype, pd.ArrowDtype):
            int_lists = ("osmid",)
        else:
            int_lists = ()
        edges = normalize_attributes(edges, int_lists=int_lists, skip=("u", "v", "key", "length", "kind", "geometry"))
        if "geometry" not in edges.columns:
            edges = _with_columns(edges, {"geometry": np.full(m, None, dtype=object)})
        summed = set(sum_columns) | additive_columns(self._weight)

        chain_rows = hrow[chain_edges]
        ends = np.r_[starts[1:], len(chain_edges)] - 1
        first_node, last_node = hu[chain_edges[starts]], hv[chain_edges[ends]]
        lengths = edges["length"].to_numpy(dtype=np.float64)[chain_rows]
        joined = {}
        for name in edges.columns:
            if name in ("u", "v", "key"):
                continue
            if name == "geometry":
                xy = self._nodes[["x", "y"]].to_numpy()
                joined[name] = _joined_geometry(
                    edges["geometry"].to_numpy(dtype=object)[chain_rows],
                    flipped[chain_edges],
                    xy[hu[chain_edges]],
                    xy[hv[chain_edges]],
                    starts,
                )
            elif name == "kind":
                joined[name] = _longest_value(edges[name], chain_rows, lengths, starts)
            elif name == SPEED:
                joined[name] = _joined_speed(edges, chain_rows, lengths, starts)
            else:
                joined[name] = _aggregate(name, edges[name], chain_rows, lengths, starts, name in summed)

        keep_nodes = ~removable
        position = np.cumsum(keep_nodes) - 1
        old_a, old_b = pu[untouched], pv[untouched]
        new_a, new_b = first_node, last_node
        if not self._directed:
            old_a, old_b = np.minimum(old_a, old_b), np.maximum(old_a, old_b)
            new_a, new_b = np.minimum(new_a, new_b), np.maximum(new_a, new_b)
        keys = next_keys(old_a, old_b, edges["key"].to_numpy()[untouched], new_a, new_b)
        ids = self._nodes.index
        new_edges = pd.DataFrame(
            {
                "u": ids.take(first_node),
                "v": ids.take(last_node),
                "key": keys.astype(np.int16),
                **joined,
            },
            copy=False,
        )[list(edges.columns)]
        old_edges = edges.iloc[untouched]
        table = _concat_tables([old_edges, new_edges], ignore_index=True)
        table["key"] = table["key"].to_numpy().astype(np.int16)
        nodes = self._nodes[keep_nodes]
        n_kept = len(nodes)
        positions = (
            as_positions(np.concatenate([position[pu[untouched]], position[first_node]]), n_kept),
            as_positions(np.concatenate([position[pv[untouched]], position[last_node]]), n_kept),
        )
        return self._derive(nodes, table, positions)

    def connecting_subnetwork(
        self,
        terminals: Any,
        roots: Any = None,
        method: str = "shortest_path",
        weight: Optional[str] = None,
    ) -> "SpatialNetwork":
        """The part of the network that joins a set of points, contracted to the points and branching nodes.

        The network of :meth:`ConnectionPlanner.plan`. Directions are ignored.
        The result is undirected; it keeps the terminals, the roots, and the
        nodes where paths branch, with joined edges as :meth:`simplify` makes
        them, so lengths and ``travel_time`` are added up and geometries
        joined. Use :class:`ConnectionPlanner` for each terminal's status, its
        distance to a root, and the plan's cost.

        Args:
            terminals: Node IDs to join, such as schools.
            roots: Node IDs already connected to each other, such as fibre
                nodes. Reaching any root is enough.
            method: ``"shortest_path"`` (the default): terminals connected
                one at a time, nearest first, to everything connected so far
                (Takahashi and Matsuyama). ``"steiner"``: Mehlhorn's
                approximation, faster and on roads a few percent longer. Both
                are Steiner tree approximations: with ``roots``, a forest whose
                every tree reaches a root, so a terminal may connect through
                other terminals. ``"nearest_root"``: each terminal's shortest
                path to its nearest root. ``"all_pairs"``: the shortest paths
                between every terminal and every terminal and root; their
                number grows with the square of the terminals.
            weight: Edge column to minimise. The network's weight otherwise.

        Returns:
            An undirected network. Terminals that cannot be connected are kept
            without edges.
        """
        planner = ConnectionPlanner(self, terminals, roots=roots, weight=weight)
        return planner.plan(method).network

    def nearest_targets_subnetwork(
        self,
        origins: Any,
        targets: Any,
        k: Optional[int] = 1,
        max_distance: Optional[float] = None,
        weight: Optional[str] = None,
        directed: Optional[bool] = None,
        simplify: bool = True,
        return_pairs: bool = False,
    ) -> Any:
        """The part of the network that takes each origin to its nearest targets.

        For example, the roads from each school to its 3 nearest clinics. The
        result is the union of one shortest path from each origin to each of
        its ``k`` nearest targets, so every selected pair keeps its network
        distance. Each origin selects for itself, and the result may have
        separate parts. To join points at the smallest shared cost, use
        :meth:`connecting_subnetwork`.

        Each origin takes one search, which stops at ``max_distance``; set it
        on large networks.

        Args:
            origins: Origin node IDs. All are kept, even when no target is
                within reach.
            targets: Target node IDs. Those that no origin selects are left
                out. An origin is never its own target, unlike in
                :meth:`nearest_by_network`.
            k: Number of targets per origin, fewer where fewer are within
                reach. Ties go to the target that comes first in the network's
                nodes. ``None`` selects every target within ``max_distance``.
            max_distance: Ignore targets farther than this, in the units of
                the weight: meters only when the weight is a length. A target
                at exactly this distance counts. ``np.inf`` with ``k=None``
                selects every reachable target.
            weight: Edge column that paths minimise, that ranks the targets,
                and that ``max_distance`` limits. The network's weight otherwise.
            directed: ``False`` ignores one-way restrictions, and makes the
                result undirected. Paths run from origin to target.
            simplify: Contract the result to the origins, the selected targets,
                the ends of component links and bridges, and the nodes where
                paths branch, adding up lengths, ``travel_time``, and the
                weight. Inserted points and split nodes on the way also stay,
                as in :meth:`simplify`. ``False`` keeps the edges as they are.
            return_pairs: Also return the selected pairs.

        Returns:
            The network, directed when the search was. With ``return_pairs``,
            a tuple of the network and a table with ``origin``, ``target``,
            and ``distance``, sorted by origin and distance, without rows for
            origins that reach no target.

        Raises:
            KeyError: If a node ID is not in the network.
            ValueError: If ``k`` is below 1, ``max_distance`` is negative or
                NaN, or both are ``None``.
        """
        if k is None and max_distance is None:
            raise ValueError("k=None needs max_distance; pass np.inf to select every reachable target")
        if k is not None and k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        limit = np.inf if max_distance is None else float(max_distance)
        if not limit >= 0:
            raise ValueError(f"max_distance must be a number of at least 0, got {max_distance!r}")
        origin = np.unique(self._positions(origins))
        target = np.unique(self._positions(targets))
        directed = self._directed and (directed is None or bool(directed))
        graph = self._graph(weight, directed)
        rows, pair_origin, pair_target, distance = _nearest_target_paths(graph, origin, target, k, limit, directed)
        kept = np.union1d(origin, pair_target)
        ids = self._nodes.index
        network = self._path_subnetwork(rows, kept, directed)
        if simplify:
            links = rows[self._edges["kind"].iloc[rows].isin(_GAP_KINDS).to_numpy()]
            pu, pv = self._edge_positions
            keep = np.union1d(kept, np.concatenate([pu[links], pv[links]]))
            network = network.simplify(keep=ids.take(keep), sum_columns=("length", weight or self._weight))
        if not return_pairs:
            return network
        pairs = pd.DataFrame({"origin": ids.take(pair_origin), "target": ids.take(pair_target), "distance": distance})
        return network, pairs

    def _path_subnetwork(self, rows: np.ndarray, kept: np.ndarray, directed: bool) -> "SpatialNetwork":
        """The network of the edges at ``rows``, with their ends and the nodes at ``kept``.

        ``rows`` holds at most one edge per pair of nodes, so keys stay as they are.
        """
        pu, pv = self._edge_positions
        a, b = pu[rows], pv[rows]
        members = np.union1d(np.union1d(a, b), kept)
        edges = self._edges.iloc[rows].reset_index(drop=True)
        positions = (
            as_positions(np.searchsorted(members, a), len(members)),
            as_positions(np.searchsorted(members, b), len(members)),
        )
        return self._derive(self._nodes.iloc[members], edges, positions, directed=directed)


# ----- nearest-targets helpers


def _nearest_target_paths(
    graph: Graph, origin: np.ndarray, target: np.ndarray, k: Optional[int], limit: float, directed: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Edge rows on a shortest path from each origin to each of its nearest targets, and those pairs.

    ``origin`` and ``target`` are sorted node positions, so a stable sort by
    distance breaks ties by node order.

    Returns:
        The edge rows, and each pair's origin, target, and distance, by origin
        and then nearest first.
    """
    empty = np.empty(0, dtype=np.int64)
    steps, pairs = [empty], [(empty, empty, np.empty(0))]
    for start, block, predecessors in _dijkstra_blocks(graph.matrix, origin, limit=limit, predecessors=True):
        to_targets = block[:, target]
        to_targets[origin[start : start + len(block), None] == target] = np.inf
        nearest = np.argsort(to_targets, axis=1, kind="stable")[:, :k]
        distance = np.take_along_axis(to_targets, nearest, axis=1)
        row, rank = np.nonzero(np.isfinite(distance))
        chosen = target[nearest[row, rank]]
        pairs.append((origin[start + row], chosen, distance[row, rank]))
        for i in np.unique(row):
            # _forest_edges walks back from the targets, so it gives each edge's end before its start.
            b, a = _forest_edges(predecessors[i], chosen[row == i])
            if not directed:
                # Either direction of a road is the same edge.
                a, b = np.minimum(a, b), np.maximum(a, b)
            steps.append(a.astype(np.int64) * graph.n + b)
    entries = np.searchsorted(graph.entry_keys, np.unique(np.concatenate(steps)))
    rows = np.unique(graph.entry_rows[entries])
    return (rows, *(np.concatenate(column) for column in zip(*pairs)))


# ----- simplify helpers


def _nth(order: np.ndarray, start: np.ndarray, degree: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(degree), -1, dtype=np.int64)
    has = degree > k
    out[has] = order[start[has] + k]
    return out


def _interstitial(hu: np.ndarray, hv: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nodes that only continue a road, and their first and second outgoing edges."""
    out_degree = np.bincount(hu, minlength=n)
    in_degree = np.bincount(hv, minlength=n)
    loops = np.zeros(n, dtype=bool)
    loops[hu[hu == hv]] = True
    in_order = np.argsort(hv, kind="stable")
    out_order = np.argsort(hu, kind="stable")
    in_start = np.concatenate([[0], np.cumsum(in_degree)[:-1]])
    out_start = np.concatenate([[0], np.cumsum(out_degree)[:-1]])
    in1, in2 = _nth(in_order, in_start, in_degree, 0), _nth(in_order, in_start, in_degree, 1)
    out1, out2 = _nth(out_order, out_start, out_degree, 0), _nth(out_order, out_start, out_degree, 1)
    pred1, pred2 = np.where(in1 >= 0, hu[in1], -1), np.where(in2 >= 0, hu[in2], -2)
    succ1, succ2 = np.where(out1 >= 0, hv[out1], -3), np.where(out2 >= 0, hv[out2], -4)
    one_way = (in_degree == 1) & (out_degree == 1) & (pred1 != succ1)
    two_way = (
        (in_degree == 2)
        & (out_degree == 2)
        & (pred1 != pred2)
        & (((pred1 == succ1) & (pred2 == succ2)) | ((pred1 == succ2) & (pred2 == succ1)))
    )
    return (one_way | two_way) & ~loops, out1, out2


def _break_rings(hu: np.ndarray, hv: np.ndarray, removable: np.ndarray, n: int) -> np.ndarray:
    """Keep one node of every ring made only of removable nodes."""
    inner = removable[hu] & removable[hv]
    if not inner.any():
        return removable
    links = csr_matrix((np.ones(int(inner.sum())), (hu[inner], hv[inner])), shape=(n, n))
    count, label = connected_components(links, directed=True, connection="weak")
    touches = np.zeros(count, dtype=bool)
    boundary = removable[hu] != removable[hv]
    touches[label[np.where(removable[hu], hu, hv)[boundary]]] = True
    candidates = np.flatnonzero(removable)
    first = np.full(count, n, dtype=np.int64)
    np.minimum.at(first, label[candidates], candidates)
    rings = np.flatnonzero(~touches & (first < n))
    removable = removable.copy()
    removable[first[rings]] = False
    return removable


def _chains(
    hu: np.ndarray, hv: np.ndarray, removable: np.ndarray, out1: np.ndarray, out2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Edges of every chain through removable nodes, ordered along each chain, and where each chain starts."""
    h = len(hu)
    following = np.full(h, -1, dtype=np.int64)
    into = np.flatnonzero(removable[hv])
    node = hv[into]
    first, second = out1[node], out2[node]
    following[into] = np.where((second < 0) | (hv[first] != hu[into]), first, second)
    previous = np.full(h, -1, dtype=np.int64)
    linked = following >= 0
    previous[following[linked]] = np.flatnonzero(linked)

    head = np.where(previous >= 0, previous, np.arange(h))
    while True:
        jumped = head[head]
        if np.array_equal(jumped, head):
            break
        head = jumped
    rank = (previous >= 0).astype(np.int64)
    pointer = previous.copy()
    while True:
        active = np.flatnonzero(pointer >= 0)
        if not len(active):
            break
        target = pointer[active]
        rank_next = rank.copy()
        rank_next[active] += rank[target]
        pointer_next = pointer.copy()
        pointer_next[active] = pointer[target]
        rank, pointer = rank_next, pointer_next

    in_chain = np.flatnonzero(removable[hu] | removable[hv])
    order = in_chain[np.lexsort((rank[in_chain], head[in_chain]))]
    starts = np.flatnonzero(np.r_[True, head[order][1:] != head[order][:-1]])
    return order, starts


def _select_chains(edges: np.ndarray, starts: np.ndarray, keep: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sizes = np.diff(np.r_[starts, len(edges)])
    chosen = np.repeat(keep, sizes)
    kept_sizes = sizes[keep]
    return edges[chosen], np.concatenate([[0], np.cumsum(kept_sizes)[:-1]]).astype(np.int64)


def _joined_geometry(
    geoms: np.ndarray, flipped: np.ndarray, start_xy: np.ndarray, end_xy: np.ndarray, starts: np.ndarray
) -> np.ndarray:
    """One line per chain: each piece's own geometry, or its two endpoints when it has none."""
    pieces = len(geoms)
    has = ~pd.isna(geoms)
    oriented = geoms[has]
    reverse = flipped[has]
    if reverse.any():
        oriented = oriented.copy()
        oriented[reverse] = shapely.reverse(oriented[reverse])
    counts = np.full(pieces, 2, dtype=np.int64)
    counts[has] = shapely.get_num_coordinates(oriented)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    coords = np.empty((offsets[-1], 2))
    straight = np.flatnonzero(~has)
    coords[offsets[straight]] = start_xy[straight]
    coords[offsets[straight] + 1] = end_xy[straight]
    if len(oriented):
        values, which = shapely.get_coordinates(oriented, return_index=True)
        first_of_piece = np.searchsorted(which, which)
        coords[offsets[np.flatnonzero(has)[which]] + np.arange(len(values)) - first_of_piece] = values
    chain = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, pieces]))
    piece = np.repeat(np.arange(pieces), counts)
    drop = np.zeros(len(coords), dtype=bool)
    not_first = np.ones(pieces, dtype=bool)
    not_first[starts] = False
    drop[offsets[:-1][not_first]] = True
    return shapely.linestrings(coords[~drop], indices=chain[piece[~drop]])


def _longest_value(column: pd.Series, rows: np.ndarray, lengths: np.ndarray, starts: np.ndarray) -> pd.Categorical:
    chain = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(rows)]))
    order = np.lexsort((-lengths, chain))
    first = order[np.r_[0, np.flatnonzero(chain[order][1:] != chain[order][:-1]) + 1]]
    if isinstance(column.dtype, pd.CategoricalDtype):
        return pd.Categorical.from_codes(column.cat.codes.to_numpy()[rows[first]], dtype=column.dtype)
    return pd.Categorical(column.to_numpy()[rows[first]])


def _joined_speed(edges: pd.DataFrame, rows: np.ndarray, lengths: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Each chain's length over its time in km/h, or the mean speed of a chain of zero length."""
    speeds = edges[SPEED].to_numpy(dtype=np.float64, na_value=np.nan)[rows]
    with np.errstate(invalid="ignore", divide="ignore"):
        if TRAVEL_TIME in edges.columns:
            seconds = edges[TRAVEL_TIME].to_numpy(dtype=np.float64, na_value=np.nan)[rows]
        else:
            seconds = travel_seconds(lengths, speeds)
        length, time = np.add.reduceat(lengths, starts), np.add.reduceat(seconds, starts)
        mean = np.add.reduceat(speeds, starts) / np.diff(np.r_[starts, len(rows)])
        return np.where(length > 0, average_speed(length, time), np.where(np.isnan(time), np.nan, mean))


def _aggregate(
    name: str, column: pd.Series, rows: np.ndarray, lengths: np.ndarray, starts: np.ndarray, summed: bool
) -> Any:
    dtype = column.dtype
    if summed:
        return np.add.reduceat(column.to_numpy(dtype=np.float64, na_value=np.nan)[rows], starts)
    if isinstance(dtype, pd.ArrowDtype) and pa.types.is_list(dtype.pyarrow_dtype):
        return _joined_lists(column, rows, starts)
    if pd.api.types.is_bool_dtype(dtype) and not pd.api.types.is_extension_array_dtype(dtype):
        values = column.to_numpy()[rows].astype(np.int8)
        rule = _BOOLEAN_RULES.get(name, all)
        reduce = np.maximum.reduceat if rule is any else np.minimum.reduceat
        return reduce(values, starts).astype(bool)
    if pd.api.types.is_numeric_dtype(dtype) and not isinstance(dtype, pd.CategoricalDtype):
        values = pd.to_numeric(column, errors="coerce").to_numpy(dtype=np.float64)[rows]
        present = ~np.isnan(values)
        weighted = np.add.reduceat(np.where(present, values * lengths, 0.0), starts)
        total = np.add.reduceat(np.where(present, lengths, 0.0), starts)
        plain = np.add.reduceat(np.where(present, values, 0.0), starts)
        count = np.add.reduceat(present.astype(np.int64), starts)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(total > 0, weighted / total, np.where(count > 0, plain / np.maximum(count, 1), np.nan))
    if isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(dtype):
        return _joined_text(column, rows, starts)
    return column.to_numpy()[rows[starts]]


def _joined_text(column: pd.Series, rows: np.ndarray, starts: np.ndarray) -> pd.Categorical:
    if isinstance(column.dtype, pd.CategoricalDtype):
        codes = column.cat.codes.to_numpy()[rows].astype(np.int64)
        uniques = column.cat.categories
    else:
        codes, uniques = pd.factorize(column.to_numpy(dtype=object)[rows])
    if len(uniques) == 0:
        return pd.Categorical([None] * len(starts))
    low = np.minimum.reduceat(codes, starts)
    high = np.maximum.reduceat(codes, starts)
    values = np.asarray(uniques, dtype=object)
    out = np.where(low >= 0, values[np.maximum(low, 0)], None).astype(object)
    out[high < 0] = None
    ends = np.r_[starts[1:], len(rows)]
    for i in np.flatnonzero(low != high):
        parts = [values[c] for c in codes[starts[i] : ends[i]] if c >= 0]
        out[i] = ";".join(dict.fromkeys(t for p in parts for t in str(p).split(";")))
    return pd.Categorical(out)


def _joined_lists(column: pd.Series, rows: np.ndarray, starts: np.ndarray) -> Any:
    lists = pa.array(column.array).take(pa.array(rows))
    if isinstance(lists, pa.ChunkedArray):
        lists = lists.combine_chunks()
    values = pc.list_flatten(lists).to_numpy(zero_copy_only=False)
    parent = pc.list_parent_indices(lists).to_numpy()
    chain = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(rows)]))[parent]
    unique = ~pd.DataFrame({"chain": chain, "value": values}).duplicated().to_numpy()
    counts = np.bincount(chain[unique], minlength=len(starts))
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    joined = pa.ListArray.from_arrays(pa.array(offsets), pa.array(values[unique], type=lists.type.value_type))
    return pd.arrays.ArrowExtensionArray(joined)

