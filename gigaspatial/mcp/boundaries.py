"""Names and IDs of the boundaries inside one boundary dataset (ADR 0025).

Boundary names come from outside data and reach the model, so every name this
module returns has been cleaned. Lookups compare whole strings: a name given by
the model never becomes a query, a regular expression, or a path.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Optional

import geopandas as gpd
import pandas as pd

from gigaspatial.mcp.models import has_control_chars

BOUNDARY_ID_COLUMN = "boundary_id"
BOUNDARY_NAME_COLUMN = "name"
MAX_LISTED_BOUNDARIES = 100
MAX_BOUNDARY_NAME_LENGTH = 64
MAX_SUGGESTIONS = 5
COUNTRY_COLUMN = "country_iso"
ADMIN_LEVEL_COLUMN = "admin_level"
_BOUNDARY_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,100}")
_NAME_PUNCTUATION: frozenset[str] = frozenset(" -'().,/&\u2013\u2018\u2019")


def _repair_encoding(text: str) -> str:
    """Undo UTF-8 text that was read as Latin-1, or return ``text`` unchanged."""
    try:
        raw = text.encode("latin-1")
        repaired = raw.decode("utf-8")
    except UnicodeError:
        return text
    if repaired.encode("utf-8") != raw or has_control_chars(repaired):
        return text
    return repaired


def _tidy(text: str) -> str:
    # Repair comes first: a soft hyphen can be half of a garbled letter.
    repaired = _repair_encoding(text)
    visible = "".join(ch for ch in repaired if unicodedata.category(ch) != "Cf")
    return " ".join(visible.split())


def _is_name_char(ch: str) -> bool:
    category = unicodedata.category(ch)
    return category[0] in "LM" or category == "Nd" or ch in _NAME_PUNCTUATION


def clean_boundary_name(value: Any) -> Optional[str]:
    """Return ``value`` as a name that is safe to show, or None if it cannot be."""
    if pd.isna(value):
        return None
    name = _tidy(str(value))
    if not name or len(name) > MAX_BOUNDARY_NAME_LENGTH:
        return None
    return name if all(_is_name_char(ch) for ch in name) else None


def _match_key(text: str) -> str:
    """Reduce a name to what must be equal: letters without case, accents, or extra spaces."""
    decomposed = unicodedata.normalize("NFKD", _tidy(text))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def _words(key: str) -> frozenset[str]:
    # Marks stay inside words, as in Devanagari or Thai.
    spaced = "".join(ch if unicodedata.category(ch)[0] in "LMN" else " " for ch in key)
    return frozenset(spaced.split())


def _sort_labels(labels: Iterable[str]) -> list[str]:
    return sorted(labels, key=lambda label: (_match_key(label), label))


@dataclass(frozen=True)
class IndexedBoundary:
    """One selectable boundary: its safe ID, cleaned name, and row position in the file."""

    boundary_id: str
    name: Optional[str]
    key: Optional[str]
    row: int


@dataclass(frozen=True)
class BoundaryIndex:
    """The selectable boundaries of one dataset, in file order."""

    boundaries: tuple[IndexedBoundary, ...]
    has_row_ids: bool
    """True if the file has no usable IDs, so ``row_1``, ``row_2``, ... stand in for them."""
    country_iso: Optional[str]
    admin_level: Optional[int]

    def find_by_name(self, text: str) -> list[IndexedBoundary]:
        """Return every boundary whose name equals ``text`` apart from case, accents, and spacing."""
        key = _match_key(text)
        return [b for b in self.boundaries if b.key == key]

    def find_by_id(self, boundary_id: str) -> Optional[IndexedBoundary]:
        """Return the boundary with exactly this ID, or None."""
        return next((b for b in self.boundaries if b.boundary_id == boundary_id), None)

    def find(self, text: str) -> list[IndexedBoundary]:
        """Return the boundary with the ID ``text``, or else every boundary with that name."""
        by_id = self.find_by_id(text)
        return [by_id] if by_id is not None else self.find_by_name(text)

    def closest_names(self, text: str) -> list[str]:
        """Return up to 5 names that share all words with ``text``, or else are spelt like it."""
        key = _match_key(text)
        names = {b.key: b.name for b in self.boundaries if b.key and b.name}
        words = _words(key)
        shared = [
            candidate
            for candidate in names
            if (other := _words(candidate)) and words and (words <= other or other <= words)
        ]
        matches = difflib.get_close_matches(
            key, shared or list(names), n=MAX_SUGGESTIONS, cutoff=0.0 if shared else 0.6
        )
        return [names[match] for match in matches]

    def labels(self) -> list[str]:
        """Return one sorted label per boundary: its name, or its ID if the name is not unique."""
        counts = Counter(b.key for b in self.boundaries)
        labels = [
            b.name if b.name is not None and counts[b.key] == 1 else b.boundary_id
            for b in self.boundaries
        ]
        return _sort_labels(labels)

    def names(self) -> list[str]:
        """Return each name once, sorted, with an ID for a boundary whose name cannot be shown."""
        return _sort_labels({b.key or b.boundary_id: b.name or b.boundary_id for b in self.boundaries}.values())


def _single_value(gdf: gpd.GeoDataFrame, column: str) -> Any:
    """Return the only value in ``column``, or None if it is absent, incomplete, or mixed."""
    if column not in gdf.columns or gdf[column].isna().any():
        return None
    values = gdf[column].unique()
    return values[0] if len(values) == 1 else None


def _ids_are_usable(ids: list[str], keys: list[Optional[str]]) -> bool:
    """Return True if every row has a well-formed ID that means no other row."""
    if len(set(ids)) != len(keys) or not all(map(_BOUNDARY_ID_RE.fullmatch, ids)):
        return False
    # If the ID of one boundary is the name of another, the name would select the wrong one.
    named: dict[str, set[int]] = {}
    for row, key in enumerate(keys):
        if key is not None:
            named.setdefault(key, set()).add(row)
    return all(named.get(_match_key(id_), {row}) == {row} for row, id_ in enumerate(ids))


def index_boundaries(gdf: gpd.GeoDataFrame) -> Optional[BoundaryIndex]:
    """Index the boundaries of ``gdf`` that have a geometry, or return None without names."""
    if BOUNDARY_NAME_COLUMN not in gdf.columns:
        return None

    has_geometry = ~(gdf.geometry.isna() | gdf.geometry.is_empty)
    rows = [row for row, ok in enumerate(has_geometry) if ok]
    if not rows:
        return None

    names = [clean_boundary_name(value) for value in gdf[BOUNDARY_NAME_COLUMN]]
    keys = [_match_key(name) if name is not None else None for name in names]
    ids: list[str] = []
    if BOUNDARY_ID_COLUMN in gdf.columns:
        ids = ["" if pd.isna(value) else str(value) for value in gdf[BOUNDARY_ID_COLUMN]]
    has_row_ids = not _ids_are_usable(ids, keys)
    if has_row_ids:
        ids = [f"row_{row + 1}" for row in range(len(gdf))]

    country = _single_value(gdf, COUNTRY_COLUMN)
    level = pd.to_numeric(_single_value(gdf, ADMIN_LEVEL_COLUMN), errors="coerce")
    return BoundaryIndex(
        boundaries=tuple(
            IndexedBoundary(
                boundary_id=ids[row],
                name=names[row],
                key=keys[row],
                row=row,
            )
            for row in rows
        ),
        has_row_ids=has_row_ids,
        country_iso=str(country).upper() if country is not None else None,
        admin_level=int(level) if pd.notna(level) else None,
    )
