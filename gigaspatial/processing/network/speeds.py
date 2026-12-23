"""Edge speeds and travel times of spatial networks."""

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from gigaspatial.processing.network._country_limits import COUNTRY_LIMITS
from gigaspatial.processing.network._edge_columns import SPEED, TRAVEL_TIME, travel_seconds
from gigaspatial.processing.network.editing import LOGGER, _with_columns

# Where an edge's speed can come from. The first five are in order of precedence for a road type;
# the last is for connections without one.
_RULES = ("maxspeed", "hwy_speeds", "type_mean", "fallback", "overall_mean", "connection_speed")
_NO_RULE = -1
# Edges that join points or separate parts to the network, which connection_speed applies to.
_CONNECTION_KINDS = ("connection", "point_link", "component_link")

# km/h per unit of maxspeed. The factor for mph is osmnx's, so that speeds agree with it.
_UNITS = {"km/h": 1.0, "kmh": 1.0, "kph": 1.0, "mph": 1.60934, "knots": 1.852}
_MAXSPEED = re.compile(rf"([0-9]+(?:[.,][0-9]+)?)\s*({'|'.join(_UNITS)})?", re.IGNORECASE)


class SpeedsMixin:
    """Edge speeds and travel times of ``SpatialNetwork``."""

    def add_edge_speeds(
        self,
        hwy_speeds: Optional[Dict[str, float]] = None,
        fallback: Optional[float] = None,
        use_maxspeed: bool = True,
        connection_speed: Optional[float] = None,
    ) -> "SpatialNetwork":
        """Give every edge a speed in ``speed_kph`` (km/h), from its OSM tags or from speeds you choose.

        An edge gets the first of these that exists:

        1. the posted limit in its ``maxspeed`` tag;
        2. the speed of its road type (its ``highway`` tag) in ``hwy_speeds``;
        3. the mean ``maxspeed`` of the edges of its road type;
        4. ``fallback``;
        5. the mean of the speeds that rules 2 and 3 give the road types.

        ``maxspeed`` is read as km/h unless it ends in ``mph`` or ``knots``. A
        decimal comma is read too: ``50,5`` is 50.5. Values joined with ``;`` or
        ``|`` are averaged. Values without a speed, such as ``signals``,
        ``none``, or 0, count as missing.

        Country-specific values such as ``DE:urban`` are read as the limit they
        stand for (50 km/h), from a table copied from osmnx 2.2.0. Codes must
        match the table exactly, capitals included: ``RW:urban``, which it
        lacks, and ``de:urban`` count as missing.

        An edge with several road types, such as ``residential;service``, gets
        the mean of their speeds under rules 2 to 5. An edge without a road
        type uses rules 1, 4, and 5.

        For walking or cycling, ``use_maxspeed=False`` leaves out rules 1, 3,
        and 5, so every speed is one you gave. On a network built for driving,
        route with ``directed=False`` to walk against one-way streets.

        ``connection_speed`` comes before all of these rules on edges of kind
        ``connection``, ``point_link``, or ``component_link`` that have no road
        type. Use it to walk from a school to the road and drive from there.
        Add speeds and travel times before :meth:`simplify`, which can join a
        connection or component link to the road it meets. The joined edge has
        the road's type, so ``connection_speed`` no longer applies to it.

        ``metadata["speeds"]`` records how the speeds were chosen:
        ``"arguments"`` holds the arguments, and ``"counts"`` the number of
        edges under each rule: ``maxspeed``, ``hwy_speeds``, ``type_mean``,
        ``fallback``, ``overall_mean``, and ``connection_speed``. An edge with
        several road types counts under the last rule that any of them needed.

        Running it again replaces ``speed_kph`` but not ``travel_time``; run
        :meth:`add_edge_travel_times` again to update that.

        Args:
            hwy_speeds: Speed in km/h for each road type, such as
                ``{"residential": 30}``. Types that the network does not have
                are ignored.
            fallback: Speed in km/h for edges that rules 1 to 3 leave without one.
            use_maxspeed: ``False`` ignores the ``maxspeed`` tags and the
                averages taken from them.
            connection_speed: Speed in km/h for connections without a road
                type. Without it, they are treated like any other edge.

        Returns:
            A new network with the ``speed_kph`` column.

        Raises:
            ValueError: If a given speed is not a positive, finite number, or
                an edge is left without a speed. That happens when the network
                has no readable ``maxspeed`` and you give no speeds, or, with
                ``use_maxspeed=False``, when there is no ``fallback`` and
                ``hwy_speeds`` lacks a road type. The message lists the road
                types and edge kinds without a speed.

        Examples:
            >>> timed = roads.add_edge_speeds(fallback=30).add_edge_travel_times()
            >>> timed.metadata["speeds"]["counts"]
            >>> timed.reachable(school_ids, max_distance=900, weight="travel_time")  # within 15 minutes

            Everything within a 15-minute walk of each school in the table
            ``schools``, at 4.5 km/h:

            >>> walk = roads.insert_points(schools, id_column="school_id")
            >>> walk = walk.add_edge_speeds(fallback=4.5, use_maxspeed=False).add_edge_travel_times()
            >>> walk.reachable(schools["school_id"], 900, weight="travel_time", directed=False)
        """
        if hwy_speeds is not None:
            hwy_speeds = {str(name): _checked_speed(f"hwy_speeds[{name!r}]", v) for name, v in hwy_speeds.items()}
        if fallback is not None:
            fallback = _checked_speed("fallback", fallback)
        if connection_speed is not None:
            connection_speed = _checked_speed("connection_speed", connection_speed)
        types = _RoadTypes(self._edges)
        posted = self._posted_speeds() if use_maxspeed else np.full(len(self._edges), np.nan)
        speeds = _Speeds(np.full(len(self._edges), np.nan))
        if connection_speed is not None:
            connections = self._edges["kind"].isin(_CONNECTION_KINDS).to_numpy() & ~types.typed
            speeds.fill("connection_speed", np.where(connections, connection_speed, np.nan))
        speeds.fill("maxspeed", posted)

        by_type = _Speeds(np.full(len(types.names), np.nan))
        by_type.fill("hwy_speeds", [(hwy_speeds or {}).get(name, np.nan) for name in types.names])
        by_type.fill("type_mean", types.means(posted))
        known = by_type.values[~np.isnan(by_type.values)]
        overall_mean = known.mean() if use_maxspeed and len(known) else None
        by_type.fill("fallback", fallback)
        by_type.fill("overall_mean", overall_mean)

        speeds.fill_from(types.edge_speeds(by_type))
        speeds.fill("fallback", fallback)
        speeds.fill("overall_mean", overall_mean)
        self._check_all_have_speeds(speeds, types, by_type)

        counts = speeds.counts()
        by_rule = ", ".join(f"{rule} {n:,}" for rule, n in counts.items())
        LOGGER.info(f"Speeds of {len(self._edges):,} edges by rule: {by_rule}")
        arguments = {
            "hwy_speeds": hwy_speeds,
            "fallback": fallback,
            "use_maxspeed": bool(use_maxspeed),
            "connection_speed": connection_speed,
        }
        return self._derive(
            self._nodes,
            _with_columns(self._edges, {SPEED: speeds.values}),
            self._edge_positions,
            metadata={**self._metadata, "speeds": {"arguments": arguments, "counts": counts}},
        )

    def add_edge_travel_times(self) -> "SpatialNetwork":
        """Give every edge a travel time in ``travel_time`` (seconds), from its ``length`` and ``speed_kph``.

        A 1 km edge at 60 km/h takes 60 seconds. Times leave out traffic,
        turns, and waiting at signals. The network's weight stays as it is, so
        pass ``weight="travel_time"`` to route by time; ``max_distance`` and
        the distances returned are then in seconds.

        Run :meth:`add_edge_speeds` first. To use speeds of your own, set
        ``speed_kph`` with :meth:`set_edge_attribute` or :meth:`update_edges`
        before this. Running it again replaces ``travel_time``.

        Returns:
            A new network with the ``travel_time`` column.

        Raises:
            ValueError: If the network has no ``speed_kph``, or it is missing
                or not positive on some edge.

        Examples:
            >>> timed = roads.add_edge_speeds(hwy_speeds={"residential": 30}).add_edge_travel_times()
            >>> timed.nearest_by_network(school_ids, clinic_ids, weight="travel_time")  # distance in seconds
        """
        if SPEED not in self._edges.columns:
            raise ValueError(f"The network has no {SPEED!r} column; run add_edge_speeds() first")
        speed = pd.to_numeric(self._edges[SPEED], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        unusable = int((~(speed > 0)).sum())
        if unusable:
            raise ValueError(
                f"{unusable:,} edges have a {SPEED!r} that is missing or not positive; "
                f"run add_edge_speeds(), or set it with set_edge_attribute()"
            )
        seconds = travel_seconds(self._edges["length"].to_numpy(dtype=np.float64), speed)
        return self._derive(self._nodes, _with_columns(self._edges, {TRAVEL_TIME: seconds}), self._edge_positions)

    def _check_all_have_speeds(self, speeds: "_Speeds", types: "_RoadTypes", by_type: "_Speeds") -> None:
        missing = np.isnan(speeds.values)
        if not missing.any():
            return
        without, options = [], ["fallback"]
        names = sorted(name for name, speed in zip(types.names, by_type.values) if np.isnan(speed))
        if names:
            without.append(f"road types {', '.join(names)}")
            options.insert(0, "hwy_speeds")
        kinds = sorted(map(str, self._edges["kind"][missing & ~types.typed].unique()))
        if kinds:
            without.append(f"edges without a road type, of kind {', '.join(kinds)}")
        if not set(kinds).isdisjoint(_CONNECTION_KINDS):
            options.append("connection_speed")
        raise ValueError(
            f"{int(missing.sum()):,} edges have no speed: {'; '.join(without)}. "
            f"Pass {' or '.join(options)} to give them one"
        )

    def _posted_speeds(self) -> np.ndarray:
        """Each edge's ``maxspeed`` in km/h, NaN where it is missing or cannot be read."""
        codes, values = _distinct(self._edges, "maxspeed")
        speeds = _take(np.array([_read_maxspeed(v) for v in values], dtype=np.float64), codes)
        unread = int((np.isnan(speeds) & (codes >= 0)).sum())
        if unread:
            LOGGER.warning(f"{unread:,} edges have a maxspeed that could not be read; it counts as missing")
        return speeds


class _Speeds:
    """Speeds in km/h, NaN where missing, and the rule each came from as a position in ``_RULES``."""

    def __init__(self, values: np.ndarray, rule: Optional[str] = None):
        self.values = values
        self.rules = np.full(len(values), _NO_RULE, dtype=np.int8)
        if rule is not None:
            self.rules[~np.isnan(values)] = _RULES.index(rule)

    def fill(self, rule: str, values: Any) -> None:
        """Fill missing speeds under ``rule``, from one value per row or one for all. None fills nothing."""
        values = np.asarray(np.nan if values is None else values, dtype=np.float64)
        self.fill_from(_Speeds(np.broadcast_to(values, self.values.shape), rule))

    def fill_from(self, other: "_Speeds") -> None:
        """Fill missing speeds from the same rows of ``other``, with their rules."""
        gaps = np.isnan(self.values) & ~np.isnan(other.values)
        self.values[gaps] = other.values[gaps]
        self.rules[gaps] = other.rules[gaps]

    def counts(self) -> Dict[str, int]:
        """The number of rows under each rule."""
        return {rule: int((self.rules == i).sum()) for i, rule in enumerate(_RULES)}


class _RoadTypes:
    """The road types on the edges. An edge can have several, joined as in ``residential;service``."""

    def __init__(self, edges: pd.DataFrame):
        self._codes, values = _distinct(edges, "highway")
        # Categories can outlive their edges, and a type without edges must not affect the means.
        used = np.bincount(self._codes[self._codes >= 0], minlength=len(values)) > 0
        parts = [_split_types(value) if in_use else [] for value, in_use in zip(values, used)]
        self.names = list(dict.fromkeys(name for names in parts for name in names))
        position = {name: i for i, name in enumerate(self.names)}
        self._n_values = len(values)
        self._types_per_value = np.array([len(names) for names in parts], dtype=np.int64)
        # One entry for each road type of each distinct highway value: which value, and which type.
        self._entry_value = np.repeat(np.arange(self._n_values), self._types_per_value)
        self._entry_type = np.array([position[name] for names in parts for name in names], dtype=np.int64)

    @property
    def typed(self) -> np.ndarray:
        """Whether each edge has a road type."""
        return np.append(self._types_per_value > 0, False)[self._codes]

    def means(self, speeds: np.ndarray) -> np.ndarray:
        """The mean speed of the edges of each type, NaN where none has a speed."""
        present = (self._codes >= 0) & ~np.isnan(speeds)
        codes = self._codes[present]
        totals = np.bincount(codes, weights=speeds[present], minlength=self._n_values)
        counts = np.bincount(codes, minlength=self._n_values)
        n = len(self.names)
        return _ratio(
            np.bincount(self._entry_type, weights=totals[self._entry_value], minlength=n),
            np.bincount(self._entry_type, weights=counts[self._entry_value], minlength=n),
        )

    def edge_speeds(self, by_type: _Speeds) -> _Speeds:
        """Each edge's mean over its types, under the last rule any of them needed."""
        totals = np.bincount(self._entry_value, weights=by_type.values[self._entry_type], minlength=self._n_values)
        rules = np.full(self._n_values + 1, _NO_RULE, dtype=np.int8)
        np.maximum.at(rules, self._entry_value, by_type.rules[self._entry_type])
        speeds = _Speeds(_take(_ratio(totals, self._types_per_value), self._codes))
        speeds.rules = rules[self._codes]
        return speeds


def _checked_speed(name: str, value: Any) -> float:
    try:
        speed = float(value)
    except (TypeError, ValueError):
        speed = np.nan
    if not 0 < speed < np.inf:
        raise ValueError(f"{name} must be a positive, finite speed in km/h, got {value!r}")
    return speed


# ----- reading tags


def _distinct(edges: pd.DataFrame, name: str) -> Tuple[np.ndarray, Any]:
    """Each edge's position among the distinct values of a tag, -1 where it is missing, and those values."""
    if name not in edges.columns:
        return np.full(len(edges), -1), []
    column = edges[name]
    if isinstance(column.dtype, pd.CategoricalDtype):
        return column.cat.codes.to_numpy(), column.cat.categories
    values = [
        ";".join(map(str, v)) if isinstance(v, (list, tuple, np.ndarray)) else v for v in column.to_numpy(dtype=object)
    ]
    return pd.factorize(pd.Series(values, dtype=object))


def _take(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """``values`` at ``codes``, NaN where the code is -1."""
    return np.append(values, np.nan)[codes]


def _ratio(totals: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """``totals / counts``, NaN where the count is 0."""
    return np.divide(totals, counts, out=np.full(len(totals), np.nan), where=counts > 0)


def _split_types(value: Any) -> List[str]:
    return list(dict.fromkeys(name for name in map(str.strip, str(value).split(";")) if name))


def _read_maxspeed(value: Any) -> float:
    """The mean of the speeds in a ``maxspeed`` value in km/h, NaN if none can be read.

    ``;`` separates the values of joined ways, and ``|`` those of lanes.
    """
    speeds = [_read_speed(part.strip()) for part in re.split(r"[;|]", str(value))]
    readable = [speed for speed in speeds if speed is not None]
    return float(np.mean(readable)) if readable else np.nan


def _read_speed(text: str) -> Optional[float]:
    """One speed in km/h, or None if it cannot be read or is 0."""
    match = _MAXSPEED.fullmatch(text)
    if match is None:
        return COUNTRY_LIMITS.get(text)
    number, unit = match.groups()
    speed = float(number.replace(",", ".")) * _UNITS[(unit or "km/h").lower()]
    return speed if 0 < speed < np.inf else None
